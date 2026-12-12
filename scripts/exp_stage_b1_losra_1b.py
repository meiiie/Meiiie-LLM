"""Stage B1 (Real 1B Meiiie-1B v4 Base): Fair 3-Arm Pareto A/B Test of LOSRA
("Literary-Orthogonal Spectral-Ridge Alignment").

Upgraded v2 (100% Pure Literary Manifold + 250 Golden Pragmatic Seeds + CPU Dry-Run):
  - Pure C_lit calibrated ONLY on `assets/losra_literary_manifold_vi.jsonl` (`split == "calibration"`,
    240 passages / ~54.5k tokens of Nam Cao, Ngo Tat To, Thach Lam, Vu Trong Phung, Phan Khoi,
    Ho Bieu Chanh, Chekhov, Soseki, Maupassant; ZERO sft_v10 / chat boilerplate!).
  - Strictly held-out Literary Soul Eval (`split == "heldout_eval"`, 80 unseen works including
    Lao Hac, Tu cach mo, Pham Duy Ton, Dostoevsky, O. Henry) measuring true out-of-distribution
    literary drift Delta_Lit_Loss alongside general eval_1b_v4_stage2.bin Delta_Old_Loss.
  - 250 hand-crafted, 5-layer-verified Pragmatic `<nghi>` golden seeds (`assets/pragmatic_nghi_seeds_vi_v1.jsonl`)
    for both SFT cold-start and On-Policy Dr.GRPO Online RL (`floor_only=True`).
  - 3 Fair Pareto Arms (identical seed, data, steps, 0% prose replay to isolate pure geometry):
      * Arm 1: Standard_LoRA_FloorRL (lam = 0.0, P = I)
      * Arm 2: LOSRA_Soft_L50_FloorRL (lam = 50.0)
      * Arm 3: LOSRA_Strong_L200_FloorRL (lam = 200.0)
  - Supports `--dry-run-cpu` to verify the entire pipeline end-to-end on local CPU in seconds.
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

from meiiie.chat_format import format_messages_prompt, get_stop_token_ids
from meiiie.config import MeiiieConfig
from meiiie.dialogue_hygiene import POISONED_TEMPLATES_SFT_V8, scan_dialogue_row
from meiiie.losra import (
    LOSRALinear,
    compute_creative_entropy_metrics,
    compute_trace_normalized_covariance,
    measure_subspace_overlap,
)
from meiiie.model import MeiiieV2
from meiiie.pragmatic_soul import (
    UNSEEN_SOUL_GAUNTLET_30,
    build_pragmatic_nghi_seed_dialogues,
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
    """Pack pure Vietnamese literature into calibration (`C_lit`) and disjoint held-out eval tensors."""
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
    """Evaluate causal LM cross-entropy on packed `[N, L+1]` token chunks."""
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
def eval_bin_prose_loss(model: MeiiieV2, eval_toks: np.ndarray, *, n_chunks: int = 64, seq_len: int = 512, device: str = "cuda") -> float:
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
    model.eval()
    stop_ids = set(get_stop_token_ids(tok))
    prompt = format_messages_prompt(messages, add_generation_prompt=True)
    x = torch.tensor([tok.encode(prompt, add_special_tokens=False).ids], dtype=torch.long, device=device)
    out_ids: list[int] = []
    with _autocast_ctx(device):
        logits, kv = model.forward_step(x, None, respect_doc_boundaries=False)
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
            tid = int(nxt.item())
            if tid in stop_ids:
                break
            out_ids.append(tid)
            logits, kv = model.forward_step(nxt, kv, respect_doc_boundaries=False)
    return tok.decode(out_ids).strip()


def load_golden_seeds_250(seeds_path: pathlib.Path) -> list[dict]:
    if seeds_path.exists():
        return [json.loads(ln) for ln in seeds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return build_pragmatic_nghi_seed_dialogues()


def load_clean_b1_corpus(seeds_250: list[dict], astra_dir: pathlib.Path) -> list[dict]:
    eval_u = {
        m["content"].strip().lower()
        for row in UNSEEN_SOUL_GAUNTLET_30
        for m in row["messages"]
        if m["role"] == "user"
    }
    rows: list[dict] = []
    # Upsample our 250 verified pragmatic <nghi> seeds 4x so Adaptive <nghi> is rock-solid
    for _ in range(4):
        for s in seeds_250:
            rows.append({"messages": s["messages"], "category": s["category"], "source": "pragmatic_seed_250"})

    clean_files = [
        "vn_natural_dialogue_v1.jsonl",
        "vn_everyday_wisdom_v1.jsonl",
        "vn_literary_craft_v2.jsonl",
        "vn_multiturn_grounding_v1.jsonl",
        "vn_multiturn_recovery_v1.jsonl",
        "vn_creative_craft_v3.jsonl",
    ]
    for fn in clean_files:
        p = astra_dir / fn
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            msgs = obj.get("messages") or []
            if not msgs or any(m.get("role") == "user" and m.get("content", "").strip().lower() in eval_u for m in msgs):
                continue
            if scan_dialogue_row(obj, check_naturalness=False):
                continue
            wrapped = []
            for m in msgs:
                if m.get("role") == "assistant":
                    txt = m["content"].strip()
                    if "\u2014" in txt:
                        wrapped = []
                        break
                    wrapped.append({"role": "assistant", "content": f"<nghi></nghi>{txt}"})
                elif m.get("role") == "user":
                    wrapped.append({"role": "user", "content": m["content"].strip()})
            if wrapped and any(m["role"] == "assistant" for m in wrapped):
                rows.append({"messages": wrapped, "category": "astra_clean", "source": fn})
    random.Random(20261212).shuffle(rows)
    return rows


def encode_sft_example(tok: Tokenizer, messages: list[dict[str, str]], max_len: int = 512) -> tuple[list[int], list[int]] | None:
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
            body = tok.encode(m["content"], add_special_tokens=False).ids + [end_id]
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


def eval_gauntlet_30(
    model: MeiiieV2,
    tok: Tokenizer,
    tag: str,
    *,
    device: str = "cuda",
    probes: tuple[dict, ...] = UNSEEN_SOUL_GAUNTLET_30,
    max_new_tokens: int = 160,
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
            require_nghi_tags=(tag != "raw_base"),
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
            "parsed_nghi": sc["parsed_nghi"],
            "parsed_spoken": sc["parsed_spoken"],
            "total_reward": sc["total_reward"],
            "reasons": sc["reasons"],
            "passed": ok,
        })
    ent = compute_creative_entropy_metrics(spoken_all)
    return {
        "mean_reward": round(tot_r / max(1, len(probes)), 4),
        "pass_count": n_pass,
        "total_probes": len(probes),
        "pass_pct": round(100.0 * n_pass / max(1, len(probes)), 1),
        "trap_pass_6": n_trap_pass,
        "creative_entropy": ent,
        "outputs": rows,
    }


def run_ab_arm(
    arm_name: str,
    lam: float,
    base_sd: dict,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    encoded: list[tuple[list[int], list[int]]],
    fossil_pairs: list[tuple[list[int], list[int]]],
    seeds_250: list[dict],
    eval_toks: np.ndarray | None,
    lit_calib_xy: torch.Tensor,
    lit_heldout_xy: torch.Tensor,
    slop_xs: torch.Tensor,
    base_lit_loss: float,
    base_old_loss: float | None,
    *,
    layer_ids: list[int],
    rank: int = 32,
    sft_steps: int = 400,
    sft_bs: int = 8,
    rl_steps: int = 80,
    rl_g: int = 6,
    max_new_tokens: int = 160,
    device: str = "cuda",
    probes: tuple[dict, ...] = UNSEEN_SOUL_GAUNTLET_30,
) -> dict:
    t_arm = time.time()
    print(f"\n================ RUNNING ARM: {arm_name} (lam={lam}) ================", flush=True)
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
        overlaps = []
        plasts = []
        for w, x_l, x_s in zip(wrappers, lit_acts, slop_acts):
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

    # Phase 1: Anti-Fossilization Unlearning + Clean Adaptive <nghi> SFT Cold-Start (0% prose replay!)
    opt = torch.optim.AdamW(trainable, lr=2.0e-4, weight_decay=0.01)
    model.train()
    for step in range(1, sft_steps + 1):
        opt.zero_grad(set_to_none=True)
        batch = [encoded[rng.randrange(len(encoded))] for _ in range(sft_bs)]
        ml = max(len(x) for x, _ in batch)
        bx = torch.tensor([x + [0] * (ml - len(x)) for x, _ in batch], dtype=torch.long, device=device)
        by = torch.tensor([y + [-100] * (ml - len(y)) for _, y in batch], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            res = model(bx, targets=by)
            l_chat = res[1] if isinstance(res, tuple) else res["loss"]

        fx_l, fy_l = fossil_pairs[rng.randrange(len(fossil_pairs))]
        fx = torch.tensor([fx_l], dtype=torch.long, device=device)
        fy = torch.tensor([fy_l], dtype=torch.long, device=device)
        with _autocast_ctx(device):
            r_f = model(fx, targets=fy)
            l_f = r_f[1] if isinstance(r_f, tuple) else r_f["loss"]
        l_unlearn = F.relu(3.8 - l_f)

        loss = l_chat + 0.25 * l_unlearn
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % max(1, sft_steps // 4) == 0:
            print(f"  [{arm_name} SFT {step:3d}/{sft_steps}] chat={l_chat.item():.3f} fossil_nll={l_f.item():.2f}", flush=True)

    # Phase 2: True On-Policy Dr.GRPO Online RL across ALL 250 Golden Seeds (Floor-Only, 0% style checklist!)
    rl_prompts = [(s["messages"][:-1], s["category"]) for s in seeds_250]
    opt_rl = torch.optim.AdamW(trainable, lr=3.5e-5, weight_decay=0.0)
    end_id = tok.token_to_id("<|end|>") or 7
    for rstep in range(1, rl_steps + 1):
        msgs_in, cat = rl_prompts[rng.randrange(len(rl_prompts))]
        prompt_str = format_messages_prompt(msgs_in, add_generation_prompt=True)
        p_ids = tok.encode(prompt_str, add_special_tokens=False).ids

        rollouts, rewards = [], []
        for _ in range(rl_g):
            gen = generate_reply(
                model, tok, msgs_in, max_new_tokens=min(130, max_new_tokens), temperature=0.82, top_p=0.92, device=device
            )
            sc = score_pragmatic_soul_reply(
                msgs_in[-1]["content"], gen, category=cat, require_nghi_tags=True, floor_only=True
            )
            rollouts.append(gen)
            rewards.append(sc["total_reward"])

        mean_r = float(np.mean(rewards))
        advs = [r - mean_r for r in rewards]
        if max(abs(a) for a in advs) < 1e-4:
            continue

        model.train()
        opt_rl.zero_grad(set_to_none=True)
        pg_acc = torch.tensor(0.0, device=device)
        valid_g = 0
        for gen, adv in zip(rollouts, advs):
            if abs(adv) < 1e-4:
                continue
            a_ids = tok.encode(gen, add_special_tokens=False).ids + [end_id]
            full = p_ids + a_ids
            if len(full) > 512 or len(a_ids) < 2:
                continue
            x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([[-100] * (len(p_ids) - 1) + a_ids], dtype=torch.long, device=device)
            with _autocast_ctx(device):
                res = model(x, targets=y)
                nll = res[1] if isinstance(res, tuple) else res["loss"]
            pg_acc = pg_acc + (float(adv) * nll)
            valid_g += 1

        if valid_g > 0:
            (pg_acc / valid_g).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 0.8)
            opt_rl.step()
        if rstep % max(1, rl_steps // 4) == 0:
            print(f"  [{arm_name} RL  {rstep:2d}/{rl_steps}] mean_R={mean_r:+.3f} (min={min(rewards):+.2f}, max={max(rewards):+.2f})", flush=True)

    # Verify Theorem 1 empirically on pure literary activations BEFORE folding!
    th1_ratios = []
    if lam > 0.0:
        for w, x_l in zip(wrappers, lit_acts):
            chk = w.verify_theorem1_on_samples(x_l)
            th1_ratios.append(chk["ratio"])

    # Exact zero-error weight folding (0 extra inference params!)
    for w in wrappers:
        w.fold_into_base_()

    lit_loss = eval_tensor_lm_loss(model, lit_heldout_xy, device=device)
    d_lit = round(lit_loss - base_lit_loss, 5)
    old_loss = eval_bin_prose_loss(model, eval_toks, device=device) if eval_toks is not None else None
    d_old = round(old_loss - base_old_loss, 5) if (old_loss is not None and base_old_loss is not None) else None
    fossil_ppl = eval_fossil_ppl(model, tok, device=device)
    vn20 = eval_real_vn20(model, tok, device=device, limit=(4 if device == "cpu" else 20))
    g30 = eval_gauntlet_30(model, tok, tag=arm_name, device=device, probes=probes, max_new_tokens=max_new_tokens)

    print(
        f"  [{arm_name} FINAL] dLit(80works)={d_lit:+.5f} | dOld={d_old} | VN20={vn20} | FossilPPL={fossil_ppl:.2f} "
        f"| Unseen={g30['pass_count']}/{g30['total_probes']} (R={g30['mean_reward']:+.3f}) "
        f"| D2={g30['creative_entropy']['distinct_2']:.4f} H={g30['creative_entropy']['unigram_entropy_nats']:.3f}",
        flush=True,
    )

    out_arm = {
        "lam": lam,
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
    parser = argparse.ArgumentParser(description="Stage B1: 3-Arm LOSRA Pareto A/B Runner")
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run fast 2-layer CPU verification of full pipeline")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_base_4k_bf16.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/shards_1b_v4_stage2_diamond/eval_1b_v4_stage2.bin")
    parser.add_argument("--out-dir", default="/content/meiiie_lab/stage_b1_losra")
    args = parser.parse_args()

    t0 = time.time()
    tok_path = REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"
    manifold_path = REPO_ROOT / "assets" / "losra_literary_manifold_vi.jsonl"
    seeds_path = REPO_ROOT / "assets" / "pragmatic_nghi_seeds_vi_v1.jsonl"
    astra_dir = REPO_ROOT / "assets" / "astra_curriculum"

    tok = Tokenizer.from_file(str(tok_path))
    seeds_250 = load_golden_seeds_250(seeds_path)

    if args.dry_run_cpu:
        device = "cpu"
        print("=== STAGE B1 DRY-RUN-CPU: END-TO-END LOSRA PIPELINE SMOKE TEST ===", flush=True)
        cfg = MeiiieConfig(
            vocab_size=tok.get_vocab_size(),
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden=128,
            max_seq_len=512,
        )
        torch.manual_seed(20261212)
        base_model = MeiiieV2(cfg)
        base_sd = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        del base_model
        eval_toks = None
        layer_ids = [0, 1]
        lit_calib_xy, lit_heldout_xy = load_pure_literary_tensors(
            tok, manifold_path, chunk_len=64, max_calib_chunks=6, max_heldout_chunks=4, device=device
        )
        arms = [("Arm1_StdLoRA_DryRun", 0.0), ("Arm2_LOSRA_L200_DryRun", 200.0)]
        sft_steps, sft_bs, rl_steps, rl_g, rank, max_new = 4, 2, 2, 2, 4, 16
        probes = UNSEEN_SOUL_GAUNTLET_30[:2]
        out_dir = REPO_ROOT / "runs" / "stage_b1_dryrun_verify"
        sync_enabled = False
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"=== STAGE B1 3-ARM LOSRA PARETO A/B ({torch.cuda.get_device_name(0)}) ===", flush=True)
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
        cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
        sd_raw = ck.get("model") or ck.get("state_dict") or ck
        base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}
        eval_toks = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        layer_ids = list(range(8, 20))
        lit_calib_xy, lit_heldout_xy = load_pure_literary_tensors(
            tok, manifold_path, chunk_len=256, max_calib_chunks=128, max_heldout_chunks=64, device=device
        )
        arms = [
            ("Arm1_Standard_LoRA_FloorRL", 0.0),
            ("Arm2_LOSRA_Soft_L50_FloorRL", 50.0),
            ("Arm3_LOSRA_Strong_L200_FloorRL", 200.0),
        ]
        sft_steps, sft_bs, rl_steps, rl_g, rank, max_new = 400, 8, 80, 6, 32, 160
        probes = UNSEEN_SOUL_GAUNTLET_30
        out_dir = pathlib.Path(args.out_dir)
        sync_enabled = True

    slop_seqs = [
        tok.encode(
            format_messages_prompt([{"role": "user", "content": "Ê mà"}, {"role": "assistant", "content": tmpl}], add_generation_prompt=False),
            add_special_tokens=False,
        ).ids
        for tmpl in POISONED_TEMPLATES_SFT_V8
    ]
    ms = max(len(s) for s in slop_seqs)
    slop_xs = torch.tensor([s + [0] * (ms - len(s)) for s in slop_seqs], dtype=torch.long, device=device)

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    base_model = MeiiieV2(cfg).to(device, dtype=dtype)
    base_model.load_state_dict(base_sd, strict=True)
    base_lit = eval_tensor_lm_loss(base_model, lit_heldout_xy, device=device)
    base_old = eval_bin_prose_loss(base_model, eval_toks, device=device) if eval_toks is not None else None
    base_fossil = eval_fossil_ppl(base_model, tok, device=device)
    base_vn20 = eval_real_vn20(base_model, tok, device=device, limit=(4 if device == "cpu" else 20))
    g0 = eval_gauntlet_30(base_model, tok, tag="raw_base", device=device, probes=probes, max_new_tokens=max_new)
    print(f"[Base] LitHeldout={base_lit:.5f} | OldEval={base_old} | VN20={base_vn20} | FossilPPL={base_fossil:.2f}", flush=True)
    del base_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    corpus = load_clean_b1_corpus(seeds_250, astra_dir)
    encoded = [e for r in corpus if (e := encode_sft_example(tok, r["messages"])) is not None]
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
            "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu_dry_run",
            "model": "Meiiie-1B v4 Base" if not args.dry_run_cpu else "DryRun-2L",
            "n_golden_seeds": len(seeds_250),
            "n_clean_dialogues": len(encoded),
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

    if not args.dry_run_cpu:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "stage_b1_losra_ab_results.json"
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        sync_drive(out_json, out_json.name, enabled=sync_enabled)
    else:
        out_json = None

    for arm_name, lam in arms:
        results["arms"][arm_name] = run_ab_arm(
            arm_name,
            lam,
            base_sd,
            cfg,
            tok,
            encoded,
            fossil_pairs,
            seeds_250,
            eval_toks,
            lit_calib_xy,
            lit_heldout_xy,
            slop_xs,
            base_lit,
            base_old,
            layer_ids=layer_ids,
            rank=rank,
            sft_steps=sft_steps,
            sft_bs=sft_bs,
            rl_steps=rl_steps,
            rl_g=rl_g,
            max_new_tokens=max_new,
            device=device,
            probes=probes,
        )
        results["meta"]["elapsed_sec"] = round(time.time() - t0, 1)
        if out_json is not None:
            out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            sync_drive(out_json, out_json.name, enabled=sync_enabled)

    if args.dry_run_cpu:
        th1_r = results["arms"]["Arm2_LOSRA_L200_DryRun"]["theorem1_max_ratio_empirical_over_bound"]
        assert th1_r is not None and th1_r <= 1.0001, f"Theorem 1 violated in dry run: {th1_r}"
        print(f"DRY_RUN_CPU_PASSED (elapsed={results['meta']['elapsed_sec']}s, th1_ratio={th1_r})", flush=True)
    else:
        print(f"\nDONE_STAGE_B1_LOSRA_AB elapsed={results['meta']['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
