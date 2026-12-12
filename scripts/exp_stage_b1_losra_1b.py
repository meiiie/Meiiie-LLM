"""Stage B1 (`LOSRA-Zero`, Real 1B Meiiie-1B v4 Base):
Zero-Synthetic-SFT Literary-Orthogonal On-Policy Alignment.

Architecture (Synthesizing Dec 2026 RLMT / OPSD + Verbatim Novel Dialogue Extraction + LOSRA Theorem 1):
  - ZERO AI-written assistant SFT answers! Eliminates RLHF Typicality Collapse at the source.
  - Pure C_lit calibrated ONLY on `assets/losra_literary_manifold_vi.jsonl` (`split == "calibration"`,
    240 passages / ~54.5k tokens; 0% overlap with 80 held-out literary works).
  - Phase 1 (Verbatim Human Turn-Taking + Anti-Fossilization under LOSRA):
      * Unlearns ONLY the 18 poisoned `sft_v8` templates (`F.relu(4.2 - l_f)`).
      * Grounds multi-turn `<|user|>/<|assistant|>/<|end|>` cadence strictly on 289 VERBATIM
        human multi-turn literary dialogues (`assets/verbatim_literary_dialogues_vi_v1.jsonl`,
        4 to 14 turns each from Nam Cao, Thach Lam, Vu Trong Phung, Ngo Tat To, Le Van Truong,
        Ho Bieu Chanh, Chekhov, Soseki, Maupassant; 0% LLM rewriting, 0% surface keyword censorship,
        0% heldout work overlap!).
  - Phase 2 (Pure SFT-Free On-Policy Base Dr.GRPO + Per-Token Reverse-KL Base Anchor under LOSRA):
      * Samples G=8 on-policy rollouts directly from `Meiiie-1B v4 Base` on 80 strictly USER-ONLY
        modern Vietnamese prompts (`assets/unlabeled_user_prompts_vi_v1.jsonl`, 0 AI targets,
        0% overlap with UNSEEN_SOUL_GAUNTLET_30).
      * Scores ONLY the objective reality & technical floor (`require_nghi_tags=False, floor_only=True`:
        0 fossils, 0 loops, 0 AI-slop openers, 0 topic bleed, factual/logical sanity; ZERO forced
        word count or artificial persona template!).
      * Enforces exact per-token Reverse-KL anchor `beta_kl * KL(pi_theta || pi_base)` against frozen
        `Meiiie-1B v4 Base` logits alongside anisotropic LOSRA projection `P_lit = (I + lam * C_lit)^(-1)`.
  - 3 Fair Pareto Arms (0% prose replay to isolate pure geometric + KL protection):
      * Arm 1: Standard_LoRA_Zero (lam = 0.0, P = I)
      * Arm 2: LOSRA_Zero_Soft_L50 (lam = 50.0)
      * Arm 3: LOSRA_Zero_Strong_L200 (lam = 200.0)
  - Evaluates UNSEEN_SOUL_GAUNTLET_30 + 8-Turn Long-Conversation Persona Stability + 80-Work
    Held-Out Literary Drift (Delta_Lit_Loss) + Real VN-20 + Fossil PPL + 100% Unedited Blind A/B!
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.chat_format import format_messages_prompt, get_stop_token_ids  # noqa: E402
from meiiie.config import MeiiieConfig  # noqa: E402
from meiiie.dialogue_hygiene import POISONED_TEMPLATES_SFT_V8  # noqa: E402
from meiiie.losra import (  # noqa: E402
    LOSRALinear,
    compute_creative_entropy_metrics,
    compute_trace_normalized_covariance,
    measure_subspace_overlap,
)
from meiiie.model import MeiiieV2  # noqa: E402
from meiiie.pragmatic_soul import (  # noqa: E402
    UNSEEN_SOUL_GAUNTLET_30,
    score_pragmatic_soul_reply,
)

DRIVE_DIR = "meiiie_gdrive:Meiiie_Data_Vault/research46_and_b1"

REAL_VN_KNOWLEDGE_20 = [
    ("Chiến thắng Điện Biên Phủ năm 1954 diễn ra trong 56 ngày đêm dưới sự chỉ huy của Đại tướng", "võ nguyên giáp"),
    ("Tác giả kiệt tác Truyện Kiều trong văn học Việt Nam là đại thi hào", "nguyễn du"),
    ("Truyện ngắn Chí Phèo và Lão Hạc là hai tác phẩm nổi tiếng của nhà văn", "nam cao"),
    ("Bình Ngô đại cáo được viết sau chiến thắng quân Minh bởi danh nhân", "nguyễn trãi"),
    ("Ngày 2 tháng 9 năm 1945 tại Quảng trường Ba Đình, người đọc Tuyên ngôn Độc lập là Chủ tịch", "hồ chí minh"),
    ("Tiểu thuyết trào phúng Số đỏ với nhân vật Xuân Tóc Đỏ là sáng tác của nhà văn", "vũ trọng phụng"),
    ("Tiểu thuyết Tắt đèn gắn liền với nhân vật chị Dậu là tác phẩm nổi tiếng của nhà văn", "ngô tất tố"),
    ("Tác phẩm thiếu nhi kinh điển Dế Mèn phiêu lưu ký là của nhà văn", "tô hoài"),
    ("Bài hát Tiến quân ca, tức Quốc ca của nước Cộng hòa Xã hội chủ nghĩa Việt Nam, do nhạc sĩ", "văn cao"),
    ("Thủ đô của nước Cộng hòa Xã hội chủ nghĩa Việt Nam hiện nay là thành phố", "hà nội"),
    ("Kinh đô của triều đại nhà Nguyễn trong lịch sử Việt Nam đặt tại cố đô", "huế"),
    ("Di sản thiên nhiên thế giới Vịnh Hạ Long nằm ở tỉnh", "quảng ninh"),
    ("Đỉnh núi cao nhất Việt Nam được mệnh danh là Nóc nhà Đông Dương mang tên", "fansipan"),
    ("Trận thủy chiến lừng lẫy năm 938 đánh bại quân Nam Hán của Ngô Quyền diễn ra trên sông", "bạch đằng"),
    ("Nhà vua sáng lập triều Lý và ban Chiếu dời đô từ Hoa Lư về Thăng Long năm 1010 là", "lý thái tổ"),
    ("Vị anh hùng áo vải lãnh đạo cuộc khởi nghĩa Tây Sơn đại phá quân Thanh năm 1789 là vua", "quang trung"),
    ("Nhật ký trong tù là tập thơ chữ Hán nổi tiếng do ai sáng tác? Tác giả là", "hồ chí minh"),
    ("Tập truyện ngắn Gió đầu mùa và Hà Nội băm sáu phố phường là tác phẩm của nhà văn", "thạch lam"),
    ("Con sông lớn nhất chảy qua thủ đô Hà Nội mang tên sông", "hồng"),
    ("Thành phố lớn nhất ở miền Nam Việt Nam mang tên Thành phố", "hồ chí minh"),
]

# Realistic 8-turn long conversation probe testing persona stability, topic pivot, and memory!
LONG_8TURN_USER_SCRIPT = [
    "Chào bạn, tối nay ngoài trời mưa rả rích quá.",
    "Hồi bé cứ trời mưa thế này là thích nhất lúc mất điện cả xóm ra hiên ngồi.",
    "Ủa mà lớn rồi thì lại ngại mưa, nhất là lúc tan làm đường ngập.",
    "Thôi đổi chuyện cho đỡ chán, bạn thấy truyện ngắn Nam Cao cái gì làm người đọc ám ảnh nhất?",
    "Ví dụ một chi tiết cụ thể đi.",
    "Nghe cũng thấm đấy. Mà hỏi thật, nếu đi rửa xe thì nên đi bộ hay đi xe?",
    "Haha được đấy. Nãy mình nhắc tới nhà văn nào ấy nhỉ?",
    "Ừ chuẩn rồi, thôi mình đi ngủ đây nhé.",
]


def _autocast_ctx(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sync_drive(path: pathlib.Path, remote_name: str, enabled: bool = True) -> None:
    if not enabled:
        return
    try:
        subprocess.run(
            ["rclone", "copyto", "--config", "/root/.config/rclone/rclone.conf", str(path), f"{DRIVE_DIR}/{remote_name}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:
        print(f"  [WARN] Drive sync failed ({remote_name}): {exc}", flush=True)


def attach_losra(
    model: MeiiieV2,
    *,
    layer_ids: list[int],
    rank: int = 32,
    lam: float = 200.0,
    device: str = "cuda",
) -> tuple[list[LOSRALinear], list[nn.Parameter]]:
    for p in model.parameters():
        p.requires_grad_(False)
    wrappers: list[LOSRALinear] = []
    trainable: list[nn.Parameter] = []
    for lid in layer_ids:
        layer = model.layers[lid]
        if hasattr(layer.mlp, "down_proj"):
            w_ffn = LOSRALinear(layer.mlp.down_proj, rank=rank, alpha=2.0 * rank, lam=lam).to(device)
            layer.mlp.down_proj = w_ffn
            wrappers.append(w_ffn)
            trainable.extend([w_ffn.A.weight, w_ffn.B.weight])
        if hasattr(layer.attn, "o_proj"):
            w_attn = LOSRALinear(layer.attn.o_proj, rank=rank, alpha=2.0 * rank, lam=lam).to(device)
            layer.attn.o_proj = w_attn
            wrappers.append(w_attn)
            trainable.extend([w_attn.A.weight, w_attn.B.weight])
    return wrappers, trainable


def load_pure_literary_tensors(
    tok: Tokenizer,
    manifold_path: pathlib.Path,
    *,
    chunk_len: int = 256,
    max_calib_chunks: int = 128,
    max_heldout_chunks: int = 64,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [json.loads(ln) for ln in manifold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eos_id = tok.token_to_id("<eos>") or 3

    def _pack(split_name: str, limit: int) -> torch.Tensor:
        stream: list[int] = []
        for r in rows:
            if r["split"] == split_name:
                stream.extend(tok.encode(r["text"], add_special_tokens=False).ids)
                stream.append(eos_id)
        n_chunks = min(limit, max(1, (len(stream) - 1) // chunk_len))
        arr = np.stack([stream[i * chunk_len : (i + 1) * chunk_len + 1] for i in range(n_chunks)])
        return torch.from_numpy(arr.astype(np.int64)).to(device)

    return _pack("calibration", max_calib_chunks), _pack("heldout_eval", max_heldout_chunks)


@torch.no_grad()
def capture_wrapper_acts(
    model: MeiiieV2,
    wrappers: list[LOSRALinear],
    xs: torch.Tensor,
    *,
    max_rows: int = 2048,
    batch_size: int = 16,
    device: str = "cuda",
) -> list[torch.Tensor]:
    for w in wrappers:
        w.capture_buf = []
        w.capture_max_rows = max_rows
    model.eval()
    for s in range(0, xs.size(0), batch_size):
        with _autocast_ctx(device):
            model(xs[s : s + batch_size])
    out = []
    for w in wrappers:
        out.append(torch.cat(w.capture_buf, dim=0) if w.capture_buf else torch.empty(0, w.d_in))
        w.capture_buf = None
    return out


@torch.no_grad()
def eval_tensor_lm_loss(model: MeiiieV2, xy_chunks: torch.Tensor, *, batch_size: int = 16, device: str = "cuda") -> float:
    model.eval()
    tot = 0.0
    n = xy_chunks.size(0)
    for s in range(0, n, batch_size):
        sub = xy_chunks[s : s + batch_size]
        with _autocast_ctx(device):
            res = model(sub[:, :-1], targets=sub[:, 1:])
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        tot += float(loss.item()) * sub.size(0)
    return round(tot / max(1, n), 5)


@torch.no_grad()
def eval_bin_prose_loss(
    model: MeiiieV2, eval_toks: np.ndarray, *, n_chunks: int = 64, seq_len: int = 512, device: str = "cuda"
) -> float:
    model.eval()
    tot = 0.0
    for s in range(0, n_chunks, 16):
        cur = min(16, n_chunks - s)
        xs = np.stack([eval_toks[(s + i) * seq_len : (s + i + 1) * seq_len] for i in range(cur)])
        ys = np.stack([eval_toks[(s + i) * seq_len + 1 : (s + i + 1) * seq_len + 1] for i in range(cur)])
        xt = torch.from_numpy(xs.astype(np.int64)).to(device)
        yt = torch.from_numpy(ys.astype(np.int64)).to(device)
        with _autocast_ctx(device):
            res = model(xt, targets=yt)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        tot += float(loss.item()) * cur
    return round(tot / max(1, n_chunks), 5)


@torch.no_grad()
def eval_real_vn20(model: MeiiieV2, tok: Tokenizer, *, device: str = "cuda", limit: int = 20) -> int:
    model.eval()
    hits = 0
    for prompt, gold in REAL_VN_KNOWLEDGE_20[:limit]:
        x = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            logits, kv = model.forward_step(x, None, respect_doc_boundaries=False)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_ids = [int(nxt.item())]
            for _ in range(13):
                logits, kv = model.forward_step(nxt, kv, respect_doc_boundaries=False)
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                out_ids.append(int(nxt.item()))
        if gold in tok.decode(out_ids).lower():
            hits += 1
    return hits


@torch.no_grad()
def eval_fossil_ppl(model: MeiiieV2, tok: Tokenizer, *, device: str = "cuda") -> float:
    model.eval()
    nlls = []
    for tmpl in POISONED_TEMPLATES_SFT_V8[:8]:
        prompt = format_messages_prompt([{"role": "user", "content": "Ê mà"}], add_generation_prompt=True)
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        a_ids = tok.encode(tmpl, add_special_tokens=False).ids
        full = p_ids + a_ids
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([[-100] * (len(p_ids) - 1) + a_ids], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            res = model(x, targets=y)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        nlls.append(float(loss.item()))
    return round(float(np.exp(min(20.0, float(np.mean(nlls))))), 2)


@torch.no_grad()
def generate_reply(
    model: MeiiieV2,
    tok: Tokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_p: float = 0.9,
    device: str = "cuda",
) -> str:
    return generate_batch_replies(
        model,
        tok,
        messages,
        n=1,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        device=device,
    )[0]


@torch.no_grad()
def generate_batch_replies(
    model: MeiiieV2,
    tok: Tokenizer,
    messages: list[dict[str, str]],
    *,
    n: int = 8,
    max_new_tokens: int = 160,
    temperature: float = 0.85,
    top_p: float = 0.92,
    device: str = "cuda",
) -> list[str]:
    """Static-KV-cache batched generation (6-8x faster on A100-80GB, zero padding on shared prompt!)."""
    model.eval()
    stop_ids = set(get_stop_token_ids(tok))
    prompt = format_messages_prompt(messages, add_generation_prompt=True)
    p_ids = tok.encode(prompt, add_special_tokens=False).ids
    x = torch.tensor([p_ids], dtype=torch.long, device=device).expand(n, -1).contiguous()
    cap = min(model.cfg.max_seq_len, x.size(1) + max_new_tokens + 2)
    out_seqs: list[list[int]] = [[] for _ in range(n)]
    finished = [False] * n
    eos_fallback = next(iter(stop_ids), 3)

    with _autocast_ctx(device):
        logits, kv = model.forward_step(
            x, None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=cap
        )
        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :].float()
            if temperature <= 1e-4:
                nxt = step_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(step_logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                sorted_p[cum_p - sorted_p > top_p] = 0.0
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                pick = torch.multinomial(sorted_p, num_samples=1)
                nxt = sorted_idx.gather(-1, pick)
            tids = nxt.squeeze(-1).tolist()
            all_done = True
            for bi, tid in enumerate(tids):
                if finished[bi]:
                    nxt[bi, 0] = eos_fallback
                    continue
                if tid in stop_ids:
                    finished[bi] = True
                else:
                    out_seqs[bi].append(int(tid))
                    all_done = False
            if all_done:
                break
            logits, kv = model.forward_step(
                nxt, kv, respect_doc_boundaries=False, last_token_only=True
            )
    return [tok.decode(seq).strip() for seq in out_seqs]


def encode_verbatim_dialogue(tok: Tokenizer, messages: list[dict[str, str]], max_len: int = 512) -> tuple[list[int], list[int]] | None:
    """Encode 100% verbatim human literary multi-turn dialogue (4..14 turns) with loss on assistant turns only."""
    end_id = tok.token_to_id("<|end|>") or 7
    eos_id = tok.token_to_id("<eos>") or 3
    ids = list(tok.encode("<|hoithoai|>", add_special_tokens=False).ids)
    flags = [0] * len(ids)
    for m in messages:
        if m["role"] == "user":
            u = tok.encode(f"<|user|>{m['content']}<|end|>", add_special_tokens=False).ids
            ids.extend(u)
            flags.extend([0] * len(u))
        elif m["role"] == "assistant":
            h = tok.encode("<|assistant|>", add_special_tokens=False).ids
            body = [*tok.encode(m["content"], add_special_tokens=False).ids, end_id]
            ids.extend(h)
            flags.extend([0] * len(h))
            ids.extend(body)
            flags.extend([1] * len(body))
    ids.append(eos_id)
    flags.append(1)
    if len(ids) > max_len or sum(flags) < 4:
        return None
    x = ids[:-1]
    y = [ids[i + 1] if flags[i + 1] == 1 else -100 for i in range(len(ids) - 1)]
    return x, y


def eval_gauntlet_30_and_long8(
    model: MeiiieV2,
    tok: Tokenizer,
    *,
    device: str = "cuda",
    probes: tuple[dict, ...] = UNSEEN_SOUL_GAUNTLET_30,
    max_new_tokens: int = 160,
    run_long8: bool = True,
) -> dict:
    rows = []
    tot_r = 0.0
    n_pass = 0
    n_trap_pass = 0
    spoken_all: list[str] = []
    for probe in probes:
        raw = generate_reply(model, tok, probe["messages"], max_new_tokens=max_new_tokens, temperature=0.0, device=device)
        sc = score_pragmatic_soul_reply(
            probe["messages"][-1]["content"],
            raw,
            category=probe["category"],
            require_nghi_tags=False,
            floor_only=True,
            expected_keywords=probe["expected_keywords"],
            forbidden_keywords=probe["forbidden_keywords"],
        )
        ok = sc["r_grounding"] > 0 and sc["r_craft"] > 0
        tot_r += sc["total_reward"]
        n_pass += int(ok)
        if probe["category"] == "pragmatic_trap" and ok:
            n_trap_pass += 1
        spoken_all.append(sc["parsed_spoken"])
        rows.append({
            "id": probe["id"],
            "category": probe["category"],
            "prompt": probe["messages"][-1]["content"],
            "raw_output": raw,
            "parsed_spoken": sc["parsed_spoken"],
            "total_reward": sc["total_reward"],
            "reasons": sc["reasons"],
            "passed": ok,
        })

    # Realistic 8-turn long conversation transcript (persona drift & long-horizon continuity audit!)
    long8_transcript: list[dict] = []
    if run_long8:
        hist: list[dict[str, str]] = []
        for u_txt in LONG_8TURN_USER_SCRIPT:
            hist.append({"role": "user", "content": u_txt})
            rep = generate_reply(model, tok, hist, max_new_tokens=min(120, max_new_tokens), temperature=0.0, device=device)
            hist.append({"role": "assistant", "content": rep})
            long8_transcript.append({"user": u_txt, "assistant": rep})

    ent = compute_creative_entropy_metrics(spoken_all)
    return {
        "mean_reward": round(tot_r / max(1, len(probes)), 4),
        "pass_count": n_pass,
        "total_probes": len(probes),
        "pass_pct": round(100.0 * n_pass / max(1, len(probes)), 1),
        "trap_pass_6": n_trap_pass,
        "creative_entropy": ent,
        "outputs": rows,
        "long_8turn_transcript": long8_transcript,
    }


def run_ab_arm(
    arm_name: str,
    lam: float,
    base_sd: dict,
    ref_base_model: MeiiieV2,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    verbatim_encoded: list[tuple[list[int], list[int]]],
    fossil_pairs: list[tuple[list[int], list[int]]],
    user_only_prompts: list[dict],
    eval_toks: np.ndarray | None,
    lit_calib_xy: torch.Tensor,
    lit_heldout_xy: torch.Tensor,
    slop_xs: torch.Tensor,
    base_lit_loss: float,
    base_old_loss: float | None,
    *,
    layer_ids: list[int],
    rank: int = 32,
    phase1_steps: int = 160,
    phase1_bs: int = 8,
    rl_steps: int = 120,
    rl_g: int = 8,
    beta_kl: float = 0.04,
    max_new_tokens: int = 140,
    device: str = "cuda",
    probes: tuple[dict, ...] = UNSEEN_SOUL_GAUNTLET_30,
    run_long8: bool = True,
) -> dict:
    t_arm = time.time()
    print(f"\n================ RUNNING LOSRA-ZERO ARM: {arm_name} (lam={lam}, beta_kl={beta_kl}) ================", flush=True)
    torch.manual_seed(20261212)
    rng = random.Random(42)

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(device, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    wrappers, trainable = attach_losra(model, layer_ids=layer_ids, rank=rank, lam=lam, device=device)

    geometry_report: dict = {}
    lit_acts: list[torch.Tensor] = []
    if lam > 0.0:
        lit_acts = capture_wrapper_acts(model, wrappers, lit_calib_xy[:, :-1], max_rows=2048, device=device)
        slop_acts = capture_wrapper_acts(model, wrappers, slop_xs, max_rows=1024, device=device)
        overlaps, plasts = [], []
        for w, x_l, x_s in zip(wrappers, lit_acts, slop_acts, strict=True):
            c_lit, st = w.calibrate_literary_projector(x_l, lam=lam)
            c_slop, _ = compute_trace_normalized_covariance(x_s.to(device))
            overlaps.append(measure_subspace_overlap(c_lit, c_slop))
            plasts.append(st.plasticity_pct)
        geometry_report = {
            "mean_literary_slop_overlap_rho": round(float(np.mean(overlaps)), 4),
            "min_overlap_rho": round(float(np.min(overlaps)), 4),
            "max_overlap_rho": round(float(np.max(overlaps)), 4),
            "mean_pragmatic_plasticity_pct": round(float(np.mean(plasts)), 2),
        }
        print(
            f"  [{arm_name}] Pure Literary Subspace Geometry: "
            f"rho(C_lit, C_slop)={geometry_report['mean_literary_slop_overlap_rho']:.4f} | "
            f"free_plasticity={geometry_report['mean_pragmatic_plasticity_pct']:.2f}%",
            flush=True,
        )

    # Phase 1: Lightweight Verbatim Human Literary Multi-Turn Turn-Taking + Anti-Fossilization (0% AI SFT!)
    opt = torch.optim.AdamW(trainable, lr=1.0e-4, weight_decay=0.01)
    model.train()
    for step in range(1, phase1_steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = [verbatim_encoded[rng.randrange(len(verbatim_encoded))] for _ in range(phase1_bs)]
        ml = max(len(x) for x, _ in batch)
        bx = torch.tensor([x + [0] * (ml - len(x)) for x, _ in batch], dtype=torch.long, device=device)
        by = torch.tensor([y + [-100] * (ml - len(y)) for _, y in batch], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            res = model(bx, targets=by)
            l_lit_dlg = res[1] if isinstance(res, tuple) else res["loss"]

        fx_l, fy_l = fossil_pairs[rng.randrange(len(fossil_pairs))]
        fx = torch.tensor([fx_l], dtype=torch.long, device=device)
        fy = torch.tensor([fy_l], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            r_f = model(fx, targets=fy)
            l_f = r_f[1] if isinstance(r_f, tuple) else r_f["loss"]
        l_unlearn = F.relu(4.2 - l_f)

        loss = 0.5 * l_lit_dlg + 0.35 * l_unlearn
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % max(1, phase1_steps // 4) == 0:
            print(
                f"  [{arm_name} Ph1 {step:3d}/{phase1_steps}] verbatim_dlg={l_lit_dlg.item():.3f} fossil_nll={l_f.item():.2f}",
                flush=True,
            )

    # Phase 2: Pure SFT-Free On-Policy Base Dr.GRPO + Per-Token Reverse-KL Anchor to Frozen Base (RLMT/OPSD + LOSRA!)
    opt_rl = torch.optim.AdamW(trainable, lr=3.5e-5, weight_decay=0.0)
    end_id = tok.token_to_id("<|end|>") or 7
    kl_vals: list[float] = []
    for rstep in range(1, rl_steps + 1):
        item = user_only_prompts[rng.randrange(len(user_only_prompts))]
        msgs_in = item["messages"]
        cat = item["category"]
        exp_kw = tuple(item.get("expected_keywords", ()))
        forb_kw = tuple(item.get("forbidden_keywords", ()))
        prompt_str = format_messages_prompt(msgs_in, add_generation_prompt=True)
        p_ids = tok.encode(prompt_str, add_special_tokens=False).ids

        rollouts = generate_batch_replies(
            model,
            tok,
            msgs_in,
            n=rl_g,
            max_new_tokens=min(120, max_new_tokens),
            temperature=0.85,
            top_p=0.92,
            device=device,
        )
        rewards = [
            score_pragmatic_soul_reply(
                msgs_in[-1]["content"],
                gen,
                category=cat,
                require_nghi_tags=False,
                floor_only=True,
                expected_keywords=exp_kw,
                forbidden_keywords=forb_kw,
            )["total_reward"]
            for gen in rollouts
        ]

        mean_r = float(np.mean(rewards))
        advs = [r - mean_r for r in rewards]
        if max(abs(a) for a in advs) < 1e-4:
            if device == "cpu" and len(advs) >= 2:
                # Exercise full Reverse-KL + policy-gradient backward path during CPU dry-run
                advs = [0.25 if i % 2 == 0 else -0.25 for i in range(len(advs))]
            else:
                continue

        # Strictly-causal batched forward + exact per-token Reverse-KL KL(pi_theta || pi_base) (6-8x faster!)
        batch_xs, batch_ys, batch_advs = [], [], []
        for gen, adv in zip(rollouts, advs, strict=True):
            a_ids = [*tok.encode(gen, add_special_tokens=False).ids, end_id]
            full = p_ids + a_ids
            if len(full) > 512 or len(a_ids) < 2:
                continue
            batch_xs.append(full[:-1])
            batch_ys.append([-100] * (len(p_ids) - 1) + a_ids)
            batch_advs.append(float(adv))

        if batch_xs:
            model.train()
            opt_rl.zero_grad(set_to_none=True)
            ml = max(len(x_row) for x_row in batch_xs)
            bx = torch.tensor([x_row + [0] * (ml - len(x_row)) for x_row in batch_xs], dtype=torch.long, device=device)
            by = torch.tensor([y_row + [-100] * (ml - len(y_row)) for y_row in batch_ys], dtype=torch.long, device=device)
            with _autocast_ctx(device):
                res_pi = model(bx, respect_doc_boundaries=False)
                logits_pi = res_pi[0] if isinstance(res_pi, tuple) else res_pi["logits"]
            with torch.no_grad(), _autocast_ctx(device):
                res_ref = ref_base_model(bx, respect_doc_boundaries=False)
                logits_ref = res_ref[0] if isinstance(res_ref, tuple) else res_ref["logits"]

            pg_acc = torch.tensor(0.0, device=device)
            kl_acc = torch.tensor(0.0, device=device)
            for bi, adv in enumerate(batch_advs):
                m_i = by[bi] != -100
                lp_pi = F.log_softmax(logits_pi[bi, m_i].float(), dim=-1)
                lp_ref = F.log_softmax(logits_ref[bi, m_i].float(), dim=-1)
                nll_pi = -lp_pi.gather(-1, by[bi, m_i].unsqueeze(-1)).squeeze(-1).mean()
                rev_kl = (lp_pi.exp() * (lp_pi - lp_ref)).sum(dim=-1).mean()
                pg_acc = pg_acc + (adv * nll_pi)
                kl_acc = kl_acc + rev_kl

            valid_g = len(batch_advs)
            total_rl_loss = (pg_acc / valid_g) + beta_kl * (kl_acc / valid_g)
            total_rl_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.8)
            opt_rl.step()
            kl_vals.append(float((kl_acc / valid_g).item()))
        if rstep % max(1, rl_steps // 4) == 0:
            cur_kl = kl_vals[-1] if kl_vals else 0.0
            print(
                f"  [{arm_name} RL {rstep:3d}/{rl_steps}] mean_R={mean_r:+.3f} "
                f"(min={min(rewards):+.2f}, max={max(rewards):+.2f}) revKL={cur_kl:.4f}",
                flush=True,
            )

    th1_ratios = []
    if lam > 0.0:
        for w, x_l in zip(wrappers, lit_acts, strict=True):
            chk = w.verify_theorem1_on_samples(x_l)
            th1_ratios.append(chk["ratio"])

    for w in wrappers:
        w.fold_into_base_()

    lit_loss = eval_tensor_lm_loss(model, lit_heldout_xy, device=device)
    d_lit = round(lit_loss - base_lit_loss, 5)
    old_loss = eval_bin_prose_loss(model, eval_toks, device=device) if eval_toks is not None else None
    d_old = round(old_loss - base_old_loss, 5) if (old_loss is not None and base_old_loss is not None) else None
    fossil_ppl = eval_fossil_ppl(model, tok, device=device)
    vn20 = eval_real_vn20(model, tok, device=device, limit=(4 if device == "cpu" else 20))
    g30 = eval_gauntlet_30_and_long8(model, tok, device=device, probes=probes, max_new_tokens=max_new_tokens, run_long8=run_long8)

    print(
        f"  [{arm_name} FINAL] dLit(80works)={d_lit:+.5f} | dOld={d_old} | VN20={vn20} | FossilPPL={fossil_ppl:.2f} "
        f"| Unseen={g30['pass_count']}/{g30['total_probes']} (R={g30['mean_reward']:+.3f}) "
        f"| D2={g30['creative_entropy']['distinct_2']:.4f} H={g30['creative_entropy']['unigram_entropy_nats']:.3f}",
        flush=True,
    )

    out_arm = {
        "lam": lam,
        "beta_kl": beta_kl,
        "mean_reverse_kl": round(float(np.mean(kl_vals)), 5) if kl_vals else 0.0,
        "elapsed_sec": round(time.time() - t_arm, 1),
        "geometry": geometry_report,
        "theorem1_max_ratio_empirical_over_bound": round(float(max(th1_ratios)), 5) if th1_ratios else None,
        "heldout_literary_loss": lit_loss,
        "delta_heldout_literary_loss": d_lit,
        "old_eval_loss": old_loss,
        "delta_old_eval_loss": d_old,
        "real_vn20_hits": vn20,
        "fossil_ppl": fossil_ppl,
        "gauntlet_30": g30,
    }
    del model, wrappers, opt, opt_rl
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out_arm


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B1 LOSRA-Zero: SFT-Free On-Policy Base RL + Verbatim Literary Dialogues")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Fast 2-layer CPU verification of full LOSRA-Zero pipeline")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_base_4k_bf16.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/shards_1b_v4_stage2_diamond/eval_1b_v4_stage2.bin")
    parser.add_argument("--out-dir", default="/content/meiiie_lab/stage_b1_losra_zero")
    parser.add_argument("--arm-filter", default="", help="Optional comma-separated arm names (for 3-way parallel A100 execution)")
    parser.add_argument("--out-name", default="stage_b1_losra_zero_ab_results.json", help="Output JSON filename inside --out-dir")
    parser.add_argument("--sync-rclone", action="store_true", help="Opt-in rclone sync (OFF by default to avoid Colab anti-abuse)")
    args = parser.parse_args()

    t0 = time.time()
    tok_path = REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"
    manifold_path = REPO_ROOT / "assets" / "losra_literary_manifold_vi.jsonl"
    verbatim_path = REPO_ROOT / "assets" / "verbatim_literary_dialogues_vi_v1.jsonl"
    prompts_path = REPO_ROOT / "assets" / "unlabeled_user_prompts_vi_v1.jsonl"

    tok = Tokenizer.from_file(str(tok_path))
    verbatim_rows = [json.loads(ln) for ln in verbatim_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verbatim_encoded = [e for r in verbatim_rows if (e := encode_verbatim_dialogue(tok, r["messages"])) is not None]
    user_only_prompts = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.dry_run_cpu:
        device = "cpu"
        print("=== STAGE B1 LOSRA-ZERO DRY-RUN-CPU: SFT-FREE ON-POLICY + VERBATIM DIALOGUES ===", flush=True)
        cfg = MeiiieConfig(
            vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=512
        )
        torch.manual_seed(20261212)
        ref_base = MeiiieV2(cfg).to(device)
        ref_base.eval()
        for p in ref_base.parameters():
            p.requires_grad_(False)
        base_sd = {k: v.detach().cpu().clone() for k, v in ref_base.state_dict().items()}
        eval_toks = None
        layer_ids = [0, 1]
        lit_calib_xy, lit_heldout_xy = load_pure_literary_tensors(
            tok, manifold_path, chunk_len=64, max_calib_chunks=6, max_heldout_chunks=4, device=device
        )
        arms = [("Arm1_StdLoRA_Zero_Dry", 0.0), ("Arm2_LOSRA_Zero_L200_Dry", 200.0)]
        p1_steps, p1_bs, rl_steps, rl_g, rank, max_new, run_long8 = 4, 2, 2, 2, 4, 16, False
        probes = UNSEEN_SOUL_GAUNTLET_30[:2]
        out_dir = None
        sync_enabled = False
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"=== STAGE B1 LOSRA-ZERO (0% AI SFT, {torch.cuda.get_device_name(0)}) ===", flush=True)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
        cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
        sd_raw = ck.get("model") or ck.get("state_dict") or ck
        base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}
        ref_base = MeiiieV2(cfg).to(device, dtype=torch.bfloat16)
        ref_base.load_state_dict(base_sd, strict=True)
        ref_base.eval()
        for p in ref_base.parameters():
            p.requires_grad_(False)
        eval_toks = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        layer_ids = list(range(8, 20))
        lit_calib_xy, lit_heldout_xy = load_pure_literary_tensors(
            tok, manifold_path, chunk_len=256, max_calib_chunks=128, max_heldout_chunks=64, device=device
        )
        arms = [
            ("Arm1_Standard_LoRA_Zero", 0.0),
            ("Arm2_LOSRA_Zero_Soft_L50", 50.0),
            ("Arm3_LOSRA_Zero_Strong_L200", 200.0),
        ]
        if args.arm_filter.strip():
            wanted = {s.strip() for s in args.arm_filter.split(",") if s.strip()}
            arms = [(n, lm) for n, lm in arms if n in wanted]
            assert arms, f"No matching arms for --arm-filter={args.arm_filter!r}"
        p1_steps, p1_bs, rl_steps, rl_g, rank, max_new, run_long8 = 160, 8, 120, 8, 32, 140, True
        probes = UNSEEN_SOUL_GAUNTLET_30
        out_dir = pathlib.Path(args.out_dir)
        sync_enabled = bool(args.sync_rclone)

    slop_seqs = [
        tok.encode(
            format_messages_prompt(
                [{"role": "user", "content": "Ê mà"}, {"role": "assistant", "content": tmpl}],
                add_generation_prompt=False,
            ),
            add_special_tokens=False,
        ).ids
        for tmpl in POISONED_TEMPLATES_SFT_V8
    ]
    ms = max(len(s) for s in slop_seqs)
    slop_xs = torch.tensor([s + [0] * (ms - len(s)) for s in slop_seqs], dtype=torch.long, device=device)

    base_lit = eval_tensor_lm_loss(ref_base, lit_heldout_xy, device=device)
    base_old = eval_bin_prose_loss(ref_base, eval_toks, device=device) if eval_toks is not None else None
    base_fossil = eval_fossil_ppl(ref_base, tok, device=device)
    base_vn20 = eval_real_vn20(ref_base, tok, device=device, limit=(4 if device == "cpu" else 20))
    g0 = eval_gauntlet_30_and_long8(ref_base, tok, device=device, probes=probes, max_new_tokens=max_new, run_long8=run_long8)
    print(f"[Raw Base] LitHeldout={base_lit:.5f} | OldEval={base_old} | VN20={base_vn20} | FossilPPL={base_fossil:.2f}", flush=True)

    fossil_pairs = []
    for tmpl in POISONED_TEMPLATES_SFT_V8:
        for u in ("Ê mà", "Hả?", "Thật không đó ba?", "Kể tiếp đi."):
            pr = format_messages_prompt([{"role": "user", "content": u}], add_generation_prompt=True)
            p_ids = tok.encode(pr, add_special_tokens=False).ids
            a_ids = tok.encode(tmpl, add_special_tokens=False).ids
            full = p_ids + a_ids
            fossil_pairs.append((full[:-1], [-100] * (len(p_ids) - 1) + a_ids))

    results: dict = {
        "meta": {
            "method": "LOSRA-Zero (0% AI SFT, Verbatim Human Literary Multi-Turn + On-Policy Base Dr.GRPO + Reverse-KL)",
            "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu_dry_run",
            "n_verbatim_human_dialogues": len(verbatim_encoded),
            "n_user_only_rl_prompts": len(user_only_prompts),
            "pure_literary_calib_chunks": int(lit_calib_xy.size(0)),
            "pure_literary_heldout_chunks": int(lit_heldout_xy.size(0)),
        },
        "base": {
            "heldout_literary_loss": base_lit,
            "old_eval_loss": base_old,
            "real_vn20_hits": base_vn20,
            "fossil_ppl": base_fossil,
            "gauntlet_30": g0,
        },
        "arms": {},
    }

    out_json = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / args.out_name
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        sync_drive(out_json, out_json.name, enabled=sync_enabled)

    for arm_name, lam in arms:
        results["arms"][arm_name] = run_ab_arm(
            arm_name,
            lam,
            base_sd,
            ref_base,
            cfg,
            tok,
            verbatim_encoded,
            fossil_pairs,
            user_only_prompts,
            eval_toks,
            lit_calib_xy,
            lit_heldout_xy,
            slop_xs,
            base_lit,
            base_old,
            layer_ids=layer_ids,
            rank=rank,
            phase1_steps=p1_steps,
            phase1_bs=p1_bs,
            rl_steps=rl_steps,
            rl_g=rl_g,
            beta_kl=0.04,
            max_new_tokens=max_new,
            device=device,
            probes=probes,
            run_long8=run_long8,
        )
        results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        if out_json is not None:
            out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            sync_drive(out_json, out_json.name, enabled=sync_enabled)

    if args.dry_run_cpu:
        th1_r = results["arms"]["Arm2_LOSRA_Zero_L200_Dry"]["theorem1_max_ratio_empirical_over_bound"]
        assert th1_r is not None and th1_r <= 1.0001, f"Theorem 1 violated: {th1_r}"
        print(f"LOSRA_ZERO_DRY_RUN_CPU_PASSED (elapsed={results['meta']['elapsed_sec']}s, th1_ratio={th1_r})", flush=True)
    else:
        print(f"\nDONE_STAGE_B1_LOSRA_ZERO_AB elapsed={results['meta']['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
