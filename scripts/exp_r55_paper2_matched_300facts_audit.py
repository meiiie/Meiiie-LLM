"""Research #55 (Paper 2 Priority #1 Reviewer Falsification Experiment):
Matched-Budget 300-Fact Memorization-vs-Generalization Audit & Valid Baseline Controls.

Directly answers EVERY Area-Chair critique on Paper 2:
  1. Removes the B3-vs-B4 token/step confound completely:
       - `C2_SpectralRidge_1View_Repeat3x`: repeats the SAME phrasing 3x per cycle
         (EXACT 30 rows/cycle, EXACT fixed 60 AdamW steps/cycle, NO early-stop asymmetry!)
       - `C3_SpectralRidge_MultiView3x`: 3 DIVERSE declarative phrasings per fact
         (EXACT 30 rows/cycle, EXACT fixed 60 AdamW steps/cycle!)
       - `C4_SpectralRidge_CrossFormat3x`: 2 declarative + 1 Q&A phrasing per fact
         (EXACT 30 rows/cycle, EXACT fixed 60 AdamW steps/cycle — tests P2 Q&A shift!)
     If C3 beats C2 on unseen P1 at matched tokens & steps, linguistic diversity (NOT repetition)
     is causally established!
  2. Fixes baseline validity:
       - `C0_Standard_LoRA_12L_r16`: true protocol-matched 12L r=16 LoRA (replacing 6L r=32 ref!)
       - `C1_AlphaEdit_WithCacheC_12L`: combines frozen base null-space projector P_0 with
         cumulative prior-edit covariance `cache_c` (matching AlphaEdit_main.py's cache_c penalty!)
  3. Saves PER-FACT binary outcomes (`[0/1]` for all 300 facts on Exact, unseen P1, unseen P2),
     computes exact paired McNemar's test & 95% bootstrap CIs, and logs exact measured GPU VRAM
     plus covariance-state memory (`12 * 5632^2 * 4 B = 1.42 GiB`).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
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

from meiiie.config import MeiiieConfig  # noqa: E402
from meiiie.model import MeiiieV2  # noqa: E402
from meiiie.model_v5 import NullSpaceSleepAdapter, SpectralRidgeSleepAdapter  # noqa: E402


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_locked_300_facts(n_cycles: int = 30, facts_per_cycle: int = 10) -> list[list[dict]]:
    """Deterministic, pre-locked 300 Vietnamese 2027 facts with 3 declarative views, 1 Q&A train view,
    and 2 strictly disjoint held-out queries (P1 narrative paraphrase, P2 unseen Q&A wording)."""
    role_prefixes = [
        "viện trưởng Viện Nghiên cứu", "giám đốc Trung tâm", "chủ nhiệm Phòng thí nghiệm",
        "trưởng ban Điều phối", "chánh văn phòng Hội đồng", "tổng biên tập Tạp chí",
        "chỉ huy trưởng Đội cứu hộ", "kỹ sư trưởng Nhà máy", "điều phối viên Mạng lưới",
        "chủ tịch Quỹ Phát triển", "giám đốc Đài Quan trắc", "trưởng nhóm Dự án",
        "phó giám đốc Phân viện", "cố vấn trưởng Chương trình",
    ]
    domains = [
        "Vật liệu Lượng tử", "Năng lượng Biển", "Sinh học Nhiệt đới", "Khí hậu Ven biển",
        "Hàng hải Xanh", "Nông nghiệp Tuần hoàn", "Thủy văn Đồng bằng", "Địa chất Biển sâu",
        "Rừng ngập mặn", "Quang học Tự động", "Điện tử Sinh học", "Hóa học Xúc tác",
        "Văn hóa Dân gian", "Lịch sử Đô thị", "Kiến trúc Bền vững",
    ]
    roles = [f"{p} {d}" for p in role_prefixes for d in domains][:n_cycles]
    places = [
        "Hồng Hà", "Sông Đà", "Thạch Hãn", "Cửu Long", "Hương Giang", "Vàm Cỏ", "Thu Bồn", "Sao Mai",
        "Hoa Sữa", "Bến Nghé", "Tràng An", "Đồi Thông", "Bình Minh", "Cố Đô", "Sóng Biếc", "Gió Bắc",
        "Hạ Long", "Tây Hồ", "Cầu Giấy", "Thủ Thiêm", "Sơn Trà", "Cần Thơ", "Quy Nhơn", "Vinh Tân",
    ]
    ho = ["Trần", "Nguyễn", "Lê", "Phạm", "Hoàng", "Đỗ", "Vũ", "Bùi", "Đặng", "Ngô", "Phan", "Tạ", "Trịnh", "Lý", "Dương"]
    dem = ["Hải", "Bảo", "Quốc", "Thu", "Minh", "Khánh", "Đức", "Thanh", "Gia", "Phương", "Văn", "Ngọc", "Quang", "Mỹ", "Chí"]
    ten = ["Đăng", "Ngọc", "Tuấn", "Hà", "Triết", "Linh", "Mạnh", "Thảo", "Huy", "Khải", "Diệp", "Vinh", "Hạnh", "Dũng", "Nhung"]

    rng = np.random.default_rng(20272500)
    names: list[str] = []
    seen: set[str] = set()
    while len(names) < n_cycles * facts_per_cycle:
        cand = f"{ho[int(rng.integers(0, len(ho)))]} {dem[int(rng.integers(0, len(dem)))]} {ten[int(rng.integers(0, len(ten)))]}"
        if cand not in seen:
            seen.add(cand)
            names.append(cand)

    days: list[list[dict]] = []
    idx = 0
    for d in range(n_cycles):
        role_q = roles[d]
        rows = []
        for k in range(facts_per_cycle):
            ent = f"{places[(d * 7 + k * 11) % len(places)]} {100 * (d + 1) + k + 1}"
            person = names[idx]
            idx += 1
            ans = f" {person}."
            p_main = f"Hồ sơ năm 2027 ghi nhận {role_q} {ent} chính là"
            p_v2 = f"Tại cơ sở {ent} năm 2027, chức danh {role_q} thuộc về"
            p_v3 = f"Quyết định năm 2027 bổ nhiệm cương vị {role_q} của đơn vị {ent} cho ông/bà"
            p_qa_train = f"Câu hỏi: Ai giữ chức {role_q} của {ent} trong năm 2027? Trả lời:"
            # Strictly held-out P1 (narrative paraphrase) & P2 (disjoint Q&A wording)
            p_unseen1 = f"Theo danh sách nhân sự năm 2027, người giữ vị trí {role_q} {ent} mang tên"
            p_unseen2 = f"Hỏi: Năm 2027, ai đảm nhiệm {role_q} tại {ent}? Đáp:"
            rows.append({
                "fact_id": d * facts_per_cycle + k,
                "day": d + 1,
                "entity": ent,
                "person": person,
                "prompt": p_main,
                "repeat3_views": [p_main, p_main, p_main],
                "multiview3_views": [p_main, p_v2, p_v3],
                "crossformat3_views": [p_main, p_v2, p_qa_train],
                "unseen_p1": p_unseen1,
                "unseen_p2": p_unseen2,
                "answer": ans,
            })
        days.append(rows)
    return days


def exact_mcnemar_test(hits_a: list[int], hits_b: list[int]) -> dict[str, float | int]:
    """Compute exact two-sided McNemar test + paired difference and 95% bootstrap CI."""
    assert len(hits_a) == len(hits_b) and len(hits_a) > 0
    b_only = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 1 and b == 0)
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(a_only, b_only)
        # Exact binomial two-sided tail sum(C(n, i) * 0.5^n for i=0..k_min) * 2
        tail = sum(math.comb(n_disc, i) for i in range(k_min + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    rng = np.random.default_rng(42)
    arr_a = np.asarray(hits_a, dtype=np.float64)
    arr_b = np.asarray(hits_b, dtype=np.float64)
    diffs = []
    n = len(arr_a)
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        diffs.append(float((arr_b[idx] - arr_a[idx]).mean() * 100.0))
    return {
        "n_facts": n,
        "a_pct": round(float(arr_a.mean() * 100.0), 2),
        "b_pct": round(float(arr_b.mean() * 100.0), 2),
        "delta_pp": round(float((arr_b.mean() - arr_a.mean()) * 100.0), 2),
        "a_only": a_only,
        "b_only": b_only,
        "mcnemar_exact_p": float(f"{p_val:.4e}"),
        "ci95_low_pp": round(float(np.percentile(diffs, 2.5)), 2),
        "ci95_high_pp": round(float(np.percentile(diffs, 97.5)), 2),
    }


class MatchedConsolidationWrapper(nn.Module):
    """Supports LoRA (unconstrained), AlphaEdit-with-cache_c (P_0 null-space + cumulative cache_c ridge penalty),
    and Spectral-Ridge P_l = (I + lam C_l)^(-1)."""

    def __init__(self, base_down: nn.Linear, mode: str, rank: int = 16, scale: float = 2.0, lam: float = 500.0):
        super().__init__()
        self.base_down = base_down
        self.mode = mode
        self.scale = scale
        self.capture_buf: list[torch.Tensor] | None = None
        self.capture_max_rows: int = 0
        d_in, d_out = base_down.in_features, base_down.out_features
        if mode == "lora":
            self.adapter: nn.Module = NullSpaceSleepAdapter(d_in, d_out, rank=rank)
        elif mode == "alphaedit_cache_c":
            self.adapter = NullSpaceSleepAdapter(d_in, d_out, rank=rank)
            # Cumulative prior-edit covariance cache_c (matching AlphaEdit_main.py's cache_c!)
            self.register_buffer("cache_c", torch.zeros(d_in, d_in, dtype=torch.float32))
            self.cache_scale: float = 1.0
        elif mode == "spectral_ridge":
            self.adapter = SpectralRidgeSleepAdapter(d_in, d_out, rank=rank, lam=lam)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, h_ffn: torch.Tensor) -> torch.Tensor:
        if self.capture_buf is not None:
            flat = h_ffn.detach().float().reshape(-1, h_ffn.size(-1))
            if self.capture_max_rows > 0 and flat.size(0) > self.capture_max_rows:
                idx = torch.linspace(0, flat.size(0) - 1, self.capture_max_rows, device=flat.device).long()
                flat = flat[idx]
            if flat.numel() > 0:
                self.capture_buf.append(flat.cpu())
        out = F.linear(h_ffn.to(self.base_down.weight.dtype), self.base_down.weight, self.base_down.bias).to(h_ffn.dtype)
        with _autocast(h_ffn.device.type) if False else contextlib.nullcontext():
            ad_out = self.adapter(h_ffn.float()) * self.scale
        return out + ad_out.to(out.dtype)

    def cache_c_penalty(self) -> torch.Tensor:
        """Exact quadratic penalty tr(Delta_W * cache_c * Delta_W^T) / d_out via low-rank trace identity:
        tr((B A_proj) C (B A_proj)^T) = tr((B^T B) (A_proj C A_proj^T)) — 128x faster & exact."""
        a = self.adapter.A.weight.float()  # [r, d_in]
        b = self.adapter.B.weight.float()  # [d_out, r]
        q = self.adapter.q_basis.float()
        a_proj = (a - (a @ q) @ q.T) if q.numel() > 0 else a
        gram_b = b.T @ b  # [r, r]
        gram_a = (a_proj @ self.cache_c) @ a_proj.T  # [r, r]
        return (self.scale ** 2) * (gram_b * gram_a).sum() / max(1.0, float(b.size(0)))


@torch.no_grad()
def _seed_q0(adapter: NullSpaceSleepAdapter, x_old: torch.Tensor, energy_threshold: float = 0.88, max_basis: int = 1600) -> int:
    x = x_old.detach().float().reshape(-1, adapter.d_in)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    energy = s.square()
    tot = energy.sum()
    if tot <= 1e-12:
        return 0
    cum = torch.cumsum(energy, dim=0) / tot
    k = min(int((cum < energy_threshold).sum().item()) + 1, vh.size(0), max_basis, adapter.d_in - 1)
    q_orth, _ = torch.linalg.qr(vh[:k].T, mode="reduced")
    adapter.q_basis = q_orth.to(adapter.A.weight.device, dtype=torch.float32)
    return int(adapter.q_basis.size(1))


def make_batch(tok: Tokenizer, pairs: list[tuple[str, str]], device: str) -> tuple[torch.Tensor, torch.Tensor, int]:
    seqs, tgts = [], []
    tot_supervised = 0
    for pr, ans in pairs:
        p_ids = tok.encode(pr, add_special_tokens=False).ids
        a_ids = tok.encode(ans, add_special_tokens=False).ids
        full = p_ids + a_ids
        seqs.append(full[:-1])
        tgts.append([-100] * (len(p_ids) - 1) + a_ids)
        tot_supervised += len(a_ids)
    ml = max(len(s) for s in seqs)
    bx = torch.tensor([s + [0] * (ml - len(s)) for s in seqs], dtype=torch.long, device=device)
    by = torch.tensor([t + [-100] * (ml - len(t)) for t in tgts], dtype=torch.long, device=device)
    return bx, by, tot_supervised


@torch.no_grad()
def eval_per_fact_binary(model: MeiiieV2, tok: Tokenizer, facts: list[dict], prompt_key: str, device: str) -> list[int]:
    """Return exact [0/1] greedy match vector aligned 1-to-1 with `facts` for McNemar paired testing."""
    model.eval()
    hits = [0] * len(facts)
    groups: dict[int, list[tuple[int, list[int], list[int]]]] = {}
    for fi, row in enumerate(facts):
        p_ids = tok.encode(row[prompt_key], add_special_tokens=False).ids
        a_ids = tok.encode(row["answer"], add_special_tokens=False).ids
        groups.setdefault(len(p_ids), []).append((fi, p_ids, a_ids))

    for _plen, items in groups.items():
        for s in range(0, len(items), 64):
            chunk = items[s : s + 64]
            max_a = max(len(a) for _, _, a in chunk)
            x0 = torch.tensor([p for _, p, _ in chunk], dtype=torch.long, device=device)
            with _autocast(device):
                lg, kv = model.forward_step(x0, None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=x0.size(1) + max_a + 1)
            nxt = lg[:, -1].argmax(dim=-1)
            gens = [[int(v)] for v in nxt.tolist()]
            for _ in range(max_a - 1):
                with _autocast(device):
                    lg, kv = model.forward_step(nxt.unsqueeze(1), kv, respect_doc_boundaries=False, last_token_only=True)
                nxt = lg[:, -1].argmax(dim=-1)
                for bi, v in enumerate(nxt.tolist()):
                    gens[bi].append(int(v))
            for bi, (fi, _, a_ids) in enumerate(chunk):
                if gens[bi][: len(a_ids)] == a_ids:
                    hits[fi] = 1
    return hits


@torch.no_grad()
def eval_prose_loss(model: MeiiieV2, eval_xs: torch.Tensor, device: str) -> float:
    model.eval()
    losses = []
    for s in range(0, eval_xs.size(0), 4):
        bx = eval_xs[s : s + 4]
        with _autocast(device):
            res = model(bx[:, :-1], targets=bx[:, 1:], respect_doc_boundaries=False)
            loss = res[1] if isinstance(res, tuple) else res["loss"]
        losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def run_matched_regime(
    name: str,
    mode: str,
    view_key: str,
    base_sd: dict,
    cfg: MeiiieConfig,
    tok: Tokenizer,
    days: list[list[dict]],
    anchor_xs: torch.Tensor,
    eval_prose_xs: torch.Tensor,
    base_prose_loss: float,
    *,
    layer_ids: list[int],
    fixed_steps_per_cycle: int = 60,
    rank: int = 16,
    lam: float = 500.0,
    cache_c_weight: float = 50.0,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(20261212)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = MeiiieV2(cfg).to(device=device, dtype=dtype)
    model.load_state_dict(base_sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    wrappers: list[MatchedConsolidationWrapper] = []
    for lid in layer_ids:
        bd = model.layers[lid].mlp.down_proj.to(dtype=torch.float32)
        w = MatchedConsolidationWrapper(bd, mode=mode, rank=rank, scale=2.0, lam=lam).to(device)
        w.adapter.to(dtype=torch.float32)
        model.layers[lid].mlp.down_proj = w
        wrappers.append(w)
    train_params = [p for w in wrappers for p in w.adapter.parameters()]

    # Exact offline consolidation state memory (FP32 covariance/basis buffers)
    d_ffn = wrappers[0].base_down.in_features
    cov_state_gib = round((len(wrappers) * d_ffn * d_ffn * 4) / (1024 ** 3), 4) if mode in {"spectral_ridge", "alphaedit_cache_c"} else 0.0

    # Anchor base prose covariance (0% raw text retained!)
    if mode in {"spectral_ridge", "alphaedit_cache_c"}:
        model.eval()
        for w in wrappers:
            w.capture_buf = []
            w.capture_max_rows = 64
        with torch.no_grad(), _autocast(device):
            for s in range(0, anchor_xs.size(0), 4):
                model(anchor_xs[s : s + 4], respect_doc_boundaries=False)
        for w in wrappers:
            x_old = torch.cat(w.capture_buf, dim=0).to(device)
            w.capture_buf = None
            if mode == "spectral_ridge":
                w.adapter.init_from_anchor(x_old, weight_old=80.0)
            else:
                _seed_q0(w.adapter, x_old, energy_threshold=0.88, max_basis=min(1600, d_ffn // 2))

    total_steps = 0
    total_supervised_tokens = 0
    for day_rows in days:
        train_pairs = [(v, r["answer"]) for r in day_rows for v in r[view_key]]
        bx, by, n_sup = make_batch(tok, train_pairs, device)
        for w in wrappers:
            nn.init.normal_(w.adapter.A.weight, std=0.02)
            nn.init.zeros_(w.adapter.B.weight)
        opt = torch.optim.AdamW(train_params, lr=1.5e-3, weight_decay=0.01)
        model.train()
        # STRICTLY FIXED step budget across ALL arms (zero early-stopping budget confound!)
        for _ in range(fixed_steps_per_cycle):
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                res = model(bx, targets=by, respect_doc_boundaries=False)
                loss = res[1] if isinstance(res, tuple) else res["loss"]
            if mode == "alphaedit_cache_c":
                pen = sum(w.cache_c_penalty() for w in wrappers)
                loss = loss + cache_c_weight * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            total_steps += 1
            total_supervised_tokens += n_sup

        # Fold with exact zero inference overhead & update consolidation statistics
        model.eval()
        with torch.no_grad():
            for w in wrappers:
                if mode == "spectral_ridge":
                    dw = w.adapter.compute_folded_delta(scale=w.scale)
                elif mode == "alphaedit_cache_c":
                    ba = (w.adapter.B.weight.float() @ w.adapter.A.weight.float()) * w.scale
                    q = w.adapter.q_basis.float()
                    dw = (ba - (ba @ q) @ q.T) if q.numel() > 0 else ba
                else:
                    dw = (w.adapter.B.weight.float() @ w.adapter.A.weight.float()) * w.scale
                w.base_down.weight.data.add_(dw.to(w.base_down.weight.dtype))
                nn.init.zeros_(w.adapter.B.weight)

            if mode in {"spectral_ridge", "alphaedit_cache_c"}:
                for w in wrappers:
                    w.capture_buf = []
                    w.capture_max_rows = 0
                with _autocast(device):
                    model(bx, respect_doc_boundaries=False)
                for w in wrappers:
                    x_day = torch.cat(w.capture_buf, dim=0).to(device)
                    w.capture_buf = None
                    if mode == "spectral_ridge":
                        w.adapter.accumulate_cycle(x_day, n_facts=len(day_rows))
                    else:
                        v_sc = max(1e-6, float(x_day.square().mean().item()) * d_ffn)
                        w.cache_c.add_((x_day.T @ x_day) / (max(1.0, float(x_day.size(0))) * v_sc))

    all_facts = [r for d in days for r in d]
    exact_bin = eval_per_fact_binary(model, tok, all_facts, "prompt", device)
    p1_bin = eval_per_fact_binary(model, tok, all_facts, "unseen_p1", device)
    p2_bin = eval_per_fact_binary(model, tok, all_facts, "unseen_p2", device)
    final_prose_loss = eval_prose_loss(model, eval_prose_xs, device)
    d_old = round(final_prose_loss - base_prose_loss, 5)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device.startswith("cuda") else 0.0

    out = {
        "mode": mode,
        "view_key": view_key,
        "total_facts": len(all_facts),
        "total_grad_steps": total_steps,
        "total_supervised_tokens": total_supervised_tokens,
        "offline_cov_state_gib": cov_state_gib,
        "peak_vram_gb": peak_vram_gb,
        "base_prose_loss": round(base_prose_loss, 5),
        "final_prose_loss": round(final_prose_loss, 5),
        "d_old_nats": d_old,
        "exact_pct": round(100.0 * sum(exact_bin) / len(exact_bin), 2),
        "unseen_p1_pct": round(100.0 * sum(p1_bin) / len(p1_bin), 2),
        "unseen_p2_pct": round(100.0 * sum(p2_bin) / len(p2_bin), 2),
        "per_fact_exact": exact_bin,
        "per_fact_p1": p1_bin,
        "per_fact_p2": p2_bin,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [{name}] steps={total_steps} sup_tok={total_supervised_tokens} | "
        f"Exact={out['exact_pct']:.1f}% | P1={out['unseen_p1_pct']:.1f}% | P2={out['unseen_p2_pct']:.1f}% "
        f"| dOld={d_old:+.5f} | VRAM={peak_vram_gb:.2f}GB | CovState={cov_state_gib:.3f} GiB | {out['elapsed_sec']}s",
        flush=True,
    )
    del model, wrappers
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #55 Paper 2 Matched-Budget 300-Fact Falsification Audit")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--ckpt", default="/content/meiiie_lab/meiiie_1b_v4_base_4k_bf16.pt")
    parser.add_argument("--eval-bin", default="/content/meiiie_lab/shards_1b_v4_stage2_diamond/anneal_1b_v4_stage2_diamond.bin")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research55_paper2_matched_300facts.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    if args.dry_run_cpu:
        device = "cpu"
        cfg = MeiiieConfig(vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=256)
        torch.manual_seed(42)
        ref = MeiiieV2(cfg)
        base_sd = {k: v.detach().cpu().clone() for k, v in ref.state_dict().items()}
        days = build_locked_300_facts(n_cycles=2, facts_per_cycle=4)
        anchor_xs = torch.randint(4, 500, (4, 32), dtype=torch.long)
        eval_prose_xs = torch.randint(4, 500, (4, 32), dtype=torch.long)
        base_prose_loss = eval_prose_loss(ref, eval_prose_xs, device)
        layer_ids = [0, 1]
        fixed_steps = 4
        regimes = [
            ("C0_LoRA_Matched", "lora", "repeat3_views"),
            ("C1_AlphaEdit_WithCacheC", "alphaedit_cache_c", "repeat3_views"),
            ("C2_SpectralRidge_Repeat3x", "spectral_ridge", "repeat3_views"),
            ("C3_SpectralRidge_MultiView3x", "spectral_ridge", "multiview3_views"),
            ("C4_SpectralRidge_CrossFormat3x", "spectral_ridge", "crossformat3_views"),
        ]
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
        cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
        sd_raw = ck.get("model") or ck.get("state_dict") or ck
        base_sd = {k.replace("_orig_mod.", ""): v.cpu() for k, v in sd_raw.items()}
        days = build_locked_300_facts(n_cycles=30, facts_per_cycle=10)
        mm = np.memmap(args.eval_bin, dtype=np.uint16, mode="r")
        anchor_xs = torch.from_numpy(np.stack([mm[i * 512 : (i + 1) * 512] for i in range(64)]).astype(np.int64)).to(device)
        eval_prose_xs = torch.from_numpy(np.stack([mm[i * 512 : (i + 1) * 512] for i in range(64, 96)]).astype(np.int64)).to(device)
        ref_m = MeiiieV2(cfg).to(device=device, dtype=torch.bfloat16)
        ref_m.load_state_dict(base_sd, strict=True)
        base_prose_loss = eval_prose_loss(ref_m, eval_prose_xs, device)
        print(f"BASE_UNSEEN_VN_PROSE_LOSS: {base_prose_loss:.5f}", flush=True)
        del ref_m
        torch.cuda.empty_cache()
        layer_ids = list(range(cfg.n_layers - 12, cfg.n_layers))
        fixed_steps = 60
        regimes = [
            ("C0_LoRA_12L_r16_Repeat3x", "lora", "repeat3_views"),
            ("C1_AlphaEdit_WithCacheC_12L", "alphaedit_cache_c", "repeat3_views"),
            ("C2_SpectralRidge_1View_Repeat3x", "spectral_ridge", "repeat3_views"),
            ("C3_SpectralRidge_MultiView3x", "spectral_ridge", "multiview3_views"),
            ("C4_SpectralRidge_CrossFormat3x", "spectral_ridge", "crossformat3_views"),
        ]

    out_p = pathlib.Path(args.out_json)
    res: dict = {"base_prose_loss": round(base_prose_loss, 5), "regimes": {}, "paired_stats": {}}
    for rname, mode, vkey in regimes:
        res["regimes"][rname] = run_matched_regime(
            rname, mode, vkey, base_sd, cfg, tok, days, anchor_xs, eval_prose_xs, base_prose_loss,
            layer_ids=layer_ids, fixed_steps_per_cycle=fixed_steps, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    c2 = res["regimes"][regimes[2][0]]
    c3 = res["regimes"][regimes[3][0]]
    c4 = res["regimes"][regimes[4][0]]
    res["paired_stats"]["P1_MultiView3x_vs_Repeat3x"] = exact_mcnemar_test(c2["per_fact_p1"], c3["per_fact_p1"])
    res["paired_stats"]["P2_CrossFormat3x_vs_MultiView3x"] = exact_mcnemar_test(c3["per_fact_p2"], c4["per_fact_p2"])

    if args.dry_run_cpu:
        assert c2["total_grad_steps"] == c3["total_grad_steps"] == c4["total_grad_steps"]
        assert c2["total_supervised_tokens"] == c3["total_supervised_tokens"] == c4["total_supervised_tokens"]
        print("PAPER2_MATCHED_AUDIT_DRY_RUN_PASSED", res["paired_stats"]["P1_MultiView3x_vs_Repeat3x"], flush=True)
    else:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"DONE_RESEARCH55_PAPER2 -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
