"""Research #55 (Paper 1 Priority #2 Reviewer Falsification Suite):
Exact-architecture, parameter-matched falsification of BOTH core mechanistic claims in Paper 1:

1. Stack vs. Capacity Falsification (EXACT 8-layer RealGDN + DiffAttn(0,7) architecture of Table 1):
     `ParallelElasto2_L0_DiffAttn07` (`cascade=False`, 2 independent EMA slots, EXACT same params & O(2d) state)
     vs `StackElasto2_L0_DiffAttn07` (`cascade=True`, push-down c_{t-1}^(0) -> Slot 1)
   Tested across 3 seeds (42, 137, 2026) on BOTH:
     (A1) Exact Nested Depth-2 Interleaved Gap-MQAR (`KEY_A ... KEY_B ... VAL_B ... VAL_A`, 4 blocks = 8 pairs,
          NO LINK_TOK, train g in [1,6], zero-shot OOD g in {6, 12, 16, 20}) — directly testing `89.03% -> 96.06%`.
     (A2) Order-Swap LIFO vs FIFO Twins: IDENTICAL keys, IDENTICAL payload positions, IDENTICAL fillers,
          toggling ONLY token 0 (`MODE_LIFO` vs `MODE_FIFO`), reporting both token accuracy and strict
          paired Twin-Consistency (BOTH LIFO and FIFO twins simultaneously correct!).

2. Controlled 2x2 Initialization Scaling Factorial (Sandwich-Norm 8L Hybrid):
     `emb_scale in {False, True}` x `post_norm_scale in {False, True}` holding EVERY other layer identical,
     measuring BOTH step-0 magnitude ratio `||x_0|| / ||z_0||` AND directional cosine `cos(x_0, z_0)`
     (directly testing the reviewer's directional-alignment counterexample!) plus downstream accuracy.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.elasto_canon import StackElastoCanon  # noqa: E402
from meiiie.model_v5 import _gdn_pytorch_reference  # noqa: E402

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn

    _HAS_FLA = True
except Exception:
    _fla_chunk_gdn = None
    _HAS_FLA = False

N_KEYS = 16
N_VALS = 16
N_FILL = 32
MODE_LIFO = N_KEYS + N_VALS + N_FILL      # 64
MODE_FIFO = MODE_LIFO + 1                 # 65
QUERY_TOK = MODE_FIFO + 1                 # 66
PAD_TOK = QUERY_TOK + 1                   # 67
VOCAB_SIZE = PAD_TOK + 1                  # 68


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sample_nested_depth2_batch(
    batch_size: int,
    g_min: int,
    g_max: int,
    *,
    n_blocks: int = 4,
    fixed_g: int | None = None,
    device: str = "cpu",
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Paper 1 Nested Depth-2 Interleaved Gap-MQAR (fast NumPy CPU build + single H2D transfer)."""
    if rng is None:
        rng = np.random.default_rng()
    max_g = fixed_g if fixed_g is not None else g_max
    max_len = n_blocks * (4 + 4 * max_g) + 4 * n_blocks
    bx_np = np.full((batch_size, max_len), PAD_TOK, dtype=np.int64)
    by_np = np.full((batch_size, max_len), -100, dtype=np.int64)
    bo_np = np.full((batch_size, max_len), -1, dtype=np.int8)
    real_max = 0
    for i in range(batch_size):
        keys = rng.permutation(N_KEYS)[: 2 * n_blocks]
        vals = rng.permutation(N_VALS)[: 2 * n_blocks] + N_KEYS
        pos = 0
        pairs: list[tuple[int, int, int]] = []
        for b in range(n_blocks):
            ka, kb = int(keys[2 * b]), int(keys[2 * b + 1])
            va, vb = int(vals[2 * b]), int(vals[2 * b + 1])
            gs = (fixed_g, fixed_g, fixed_g, fixed_g) if fixed_g is not None else tuple(rng.integers(g_min, g_max + 1, size=4).tolist())
            bx_np[i, pos] = ka
            pos += 1
            if gs[0]:
                bx_np[i, pos : pos + gs[0]] = rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[0])
                pos += gs[0]
            bx_np[i, pos] = kb
            pos += 1
            if gs[1]:
                bx_np[i, pos : pos + gs[1]] = rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[1])
                pos += gs[1]
            bx_np[i, pos] = vb
            pos += 1
            if gs[2]:
                bx_np[i, pos : pos + gs[2]] = rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[2])
                pos += gs[2]
            bx_np[i, pos] = va
            pos += 1
            if gs[3]:
                bx_np[i, pos : pos + gs[3]] = rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[3])
                pos += gs[3]
            pairs.append((ka, va, 1))
            pairs.append((kb, vb, 0))
        for idx in rng.permutation(len(pairs)):
            k, v, is_out = pairs[int(idx)]
            bx_np[i, pos] = QUERY_TOK
            bx_np[i, pos + 1] = k
            by_np[i, pos + 1] = v
            bo_np[i, pos + 1] = is_out
            pos += 2
        if pos > real_max:
            real_max = pos

    bx = torch.from_numpy(bx_np[:, :real_max]).to(device, non_blocking=True)
    by = torch.from_numpy(by_np[:, :real_max]).to(device, non_blocking=True)
    bo = torch.from_numpy(bo_np[:, :real_max]).to(device, non_blocking=True)
    return bx, by, bo


def sample_order_swap_batch(
    batch_size: int,
    g_min: int,
    g_max: int,
    *,
    n_blocks: int = 3,
    fixed_g: int | None = None,
    device: str = "cpu",
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paired Order-Swap Twins: fast NumPy CPU build + single H2D transfer."""
    if rng is None:
        rng = np.random.default_rng()
    n_pairs = max(1, batch_size // 2)
    n_rows = 2 * n_pairs
    max_g = fixed_g if fixed_g is not None else g_max
    max_len = 1 + n_blocks * (4 + 4 * max_g) + 4 * n_blocks
    bx_np = np.full((n_rows, max_len), PAD_TOK, dtype=np.int64)
    by_np = np.full((n_rows, max_len), -100, dtype=np.int64)
    modes_np = np.empty(n_rows, dtype=np.int8)
    real_max = 0
    for p_i in range(n_pairs):
        keys = rng.permutation(N_KEYS)[: 2 * n_blocks]
        vals = rng.permutation(N_VALS)[: 2 * n_blocks] + N_KEYS
        body: list[int] = []
        lifo_pairs: list[tuple[int, int]] = []
        fifo_pairs: list[tuple[int, int]] = []
        for b in range(n_blocks):
            ka, kb = int(keys[2 * b]), int(keys[2 * b + 1])
            v1, v2 = int(vals[2 * b]), int(vals[2 * b + 1])
            gs = (fixed_g, fixed_g, fixed_g, fixed_g) if fixed_g is not None else tuple(rng.integers(g_min, g_max + 1, size=4).tolist())
            body.append(ka)
            if gs[0]:
                body.extend(rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[0]).tolist())
            body.append(kb)
            if gs[1]:
                body.extend(rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[1]).tolist())
            body.append(v1)
            if gs[2]:
                body.extend(rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[2]).tolist())
            body.append(v2)
            if gs[3]:
                body.extend(rng.integers(N_KEYS + N_VALS, N_KEYS + N_VALS + N_FILL, size=gs[3]).tolist())
            lifo_pairs.append((kb, v1))
            lifo_pairs.append((ka, v2))
            fifo_pairs.append((ka, v1))
            fifo_pairs.append((kb, v2))
        body_arr = np.asarray(body, dtype=np.int64)
        blen = len(body_arr)
        perm = rng.permutation(2 * n_blocks).tolist()
        for off, (mode_tok, pair_list, m_flag) in enumerate(((MODE_LIFO, lifo_pairs, 1), (MODE_FIFO, fifo_pairs, 0))):
            r = 2 * p_i + off
            bx_np[r, 0] = mode_tok
            bx_np[r, 1 : 1 + blen] = body_arr
            pos = 1 + blen
            for idx in perm:
                k, v = pair_list[idx]
                bx_np[r, pos] = QUERY_TOK
                bx_np[r, pos + 1] = k
                by_np[r, pos + 1] = v
                pos += 2
            modes_np[r] = m_flag
            if pos > real_max:
                real_max = pos

    bx = torch.from_numpy(bx_np[:, :real_max]).to(device, non_blocking=True)
    by = torch.from_numpy(by_np[:, :real_max]).to(device, non_blocking=True)
    bm = torch.from_numpy(modes_np).to(device, non_blocking=True)
    return bx, by, bm


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.w, self.eps)


def build_rope(max_len: int, head_dim: int, theta: float = 10000.0, device: str = "cpu"):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos[None, None, : x.size(2), :].to(x.dtype)
    s = sin[None, None, : x.size(2), :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class DiffGQAMixer(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, n_kv: int = 2):
        super().__init__()
        self.nh = n_heads
        self.nkv = n_kv
        self.hd = d // n_heads
        self.q_proj = nn.Linear(d, d * 2, bias=False)
        self.k_proj = nn.Linear(d, n_kv * self.hd * 2, bias=False)
        self.v_proj = nn.Linear(d, n_kv * self.hd, bias=False)
        self.g_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.lam = nn.Parameter(torch.full((n_heads,), 0.4))
        self.subnorm = RMSNorm(self.hd)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        rep = self.nh // self.nkv
        q1, q2 = self.q_proj(x).chunk(2, dim=-1)
        k1, k2 = self.k_proj(x).chunk(2, dim=-1)
        q1 = apply_rope(q1.view(B, T, self.nh, self.hd).transpose(1, 2), cos, sin)
        q2 = apply_rope(q2.view(B, T, self.nh, self.hd).transpose(1, 2), cos, sin)
        k1 = apply_rope(k1.view(B, T, self.nkv, self.hd).transpose(1, 2), cos, sin).repeat_interleave(rep, 1)
        k2 = apply_rope(k2.view(B, T, self.nkv, self.hd).transpose(1, 2), cos, sin).repeat_interleave(rep, 1)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2).repeat_interleave(rep, 1)
        a1 = F.scaled_dot_product_attention(q1, k1, v, is_causal=True)
        a2 = F.scaled_dot_product_attention(q2, k2, v, is_causal=True)
        lam = torch.sigmoid(self.lam)[None, :, None, None].to(a1.dtype)
        diff = self.subnorm((a1 - lam * a2).transpose(1, 2)).contiguous().view(B, T, D)
        return self.o_proj(diff * torch.sigmoid(self.g_proj(x)))


class RealGDNMixer(nn.Module):
    """Exact RealGDN (ShortConv4 + L2-norm Q/K + Gated Delta Rule) with FLA fast path & PyTorch CPU fallback."""

    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.g_proj = nn.Linear(d, n_heads, bias=True)
        self.b_proj = nn.Linear(d, n_heads, bias=True)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.subnorm = RMSNorm(self.hd)
        nn.init.constant_(self.g_proj.bias, -3.0)
        nn.init.constant_(self.b_proj.bias, -1.0)
        self.qc = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)
        self.kc = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)
        self.vc = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)

    def _sc(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        return F.silu(conv(x.transpose(1, 2))[..., : x.size(1)].transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self._sc(self.q_proj(x), self.qc)
        k = self._sc(self.k_proj(x), self.kc)
        v = self._sc(self.v_proj(x), self.vc).view(B, T, self.nh, self.hd)
        q = F.normalize(q.view(B, T, self.nh, self.hd), p=2, dim=-1).to(v.dtype)
        k = F.normalize(k.view(B, T, self.nh, self.hd), p=2, dim=-1).to(v.dtype)
        g = -F.softplus(self.g_proj(x).float())
        beta = torch.sigmoid(self.b_proj(x).float())
        if _HAS_FLA and x.is_cuda:
            out, _ = _fla_chunk_gdn(q, k, v, g=g, beta=beta)
        else:
            out = _gdn_pytorch_reference(q, k, v, g, beta)
        out = self.subnorm(out.to(x.dtype)).contiguous().view(B, T, D)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


class HybridBlock(nn.Module):
    def __init__(
        self,
        d: int,
        mixer_kind: str,
        *,
        latch_cascade: bool | None = None,
        use_triton: bool = False,
        sandwich_post_scale: float | None = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.latch = (
            StackElastoCanon(d, n_slots=2, rank=min(32, d // 4), include_local=False, use_triton=use_triton, cascade=latch_cascade)
            if latch_cascade is not None
            else None
        )
        self.mixer_kind = mixer_kind
        self.mixer = DiffGQAMixer(d, n_heads=4, n_kv=2) if mixer_kind == "diff_attn" else RealGDNMixer(d, n_heads=4)
        hidden = round((d * 688) / 256)
        self.w12 = nn.Linear(d, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        if sandwich_post_scale is not None:
            self.post1: RMSNorm | None = RMSNorm(d)
            self.post2: RMSNorm | None = RMSNorm(d)
            with torch.no_grad():
                self.post1.w.fill_(sandwich_post_scale)
                self.post2.w.fill_(sandwich_post_scale)
        else:
            self.post1 = None
            self.post2 = None

    def mixer_branch(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.latch is not None:
            h = self.latch(h)
        out = self.mixer(h, cos, sin) if self.mixer_kind == "diff_attn" else self.mixer(h)
        if self.post1 is not None:
            out = self.post1(out)
        return out

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer_branch(x, cos, sin)
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        m = self.w3(F.silu(a) * b)
        if self.post2 is not None:
            m = self.post2(m)
        return x + m


class Paper1FalsificationHybrid(nn.Module):
    """Exact 8-layer RealGDN + DiffAttn(0,7) architecture matching M5_StackElasto2_L0_DiffAttn07."""

    def __init__(
        self,
        *,
        d: int = 256,
        n_layers: int = 8,
        cascade: bool = True,
        sandwich_norm: bool = False,
        emb_scale: bool = False,
        post_norm_scale: bool = False,
        use_triton: bool = False,
        device: str = "cpu",
    ):
        super().__init__()
        self.d = d
        self.emb_scale = emb_scale
        self.emb = nn.Embedding(VOCAB_SIZE, d)
        nn.init.normal_(self.emb.weight, std=0.02 if sandwich_norm else 1.0)
        p_scale = ((1.0 / math.sqrt(2.0 * n_layers)) if post_norm_scale else 1.0) if sandwich_norm else None
        attn_layers = {0, n_layers - 1}
        self.blocks = nn.ModuleList([
            HybridBlock(
                d,
                "diff_attn" if i in attn_layers else "gdn",
                latch_cascade=(cascade if i == 0 else None),
                use_triton=use_triton,
                sandwich_post_scale=p_scale,
            )
            for i in range(n_layers)
        ])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB_SIZE, bias=False)
        self.head.weight = self.emb.weight
        cos, sin = build_rope(640, d // 4, device=device)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def measure_init_branch_geometry(self, x_ids: torch.Tensor) -> dict[str, float]:
        x0 = self.emb(x_ids) * (math.sqrt(self.d) if self.emb_scale else 1.0)
        z0 = self.blocks[0].mixer_branch(x0, self.cos, self.sin)
        mag_ratio = float((x0.norm(dim=-1) / z0.norm(dim=-1).clamp_min(1e-8)).mean().item())
        dir_cos = float(F.cosine_similarity(x0.reshape(-1, self.d), z0.reshape(-1, self.d), dim=-1).mean().item())
        return {"init_mag_ratio_x0_over_z0": round(mag_ratio, 4), "init_directional_cos_x0_z0": round(dir_cos, 5)}

    def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(x_ids) * (math.sqrt(self.d) if self.emb_scale else 1.0)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        return self.head(self.norm_f(x))


@torch.no_grad()
def eval_nested_ood(model: nn.Module, gaps: tuple[int, ...], n_seqs: int, device: str) -> dict:
    model.eval()
    out = {}
    for g in gaps:
        tot_c = tot_n = in_c = in_n = out_c = out_n = 0
        for s in range(0, n_seqs, 64):
            bs = min(64, n_seqs - s)
            bx, by, bo = sample_nested_depth2_batch(bs, g, g, fixed_g=g, device=device)
            with _autocast(device):
                pred = model(bx).argmax(dim=-1)
            mask = by != -100
            corr = (pred == by) & mask
            in_m, out_m = mask & (bo == 0), mask & (bo == 1)
            tot_c += int(corr.sum().item())
            tot_n += int(mask.sum().item())
            in_c += int((corr & in_m).sum().item())
            in_n += int(in_m.sum().item())
            out_c += int((corr & out_m).sum().item())
            out_n += int(out_m.sum().item())
        out[f"g{g}"] = {
            "total": round(100.0 * tot_c / max(1, tot_n), 2),
            "inner": round(100.0 * in_c / max(1, in_n), 2),
            "outer": round(100.0 * out_c / max(1, out_n), 2),
        }
    return out


@torch.no_grad()
def eval_order_swap(model: nn.Module, gaps: tuple[int, ...], n_seqs: int, device: str) -> dict:
    model.eval()
    out = {}
    for g in gaps:
        tot_c = tot_n = twin_ok = twin_n = 0
        for s in range(0, n_seqs, 64):
            bs = max(2, (min(64, n_seqs - s) // 2) * 2)
            bx, by, _ = sample_order_swap_batch(bs, g, g, fixed_g=g, device=device)
            with _autocast(device):
                pred = model(bx).argmax(dim=-1)
            mask = by != -100
            corr = (pred == by) & mask
            tot_c += int(corr.sum().item())
            tot_n += int(mask.sum().item())
            # Paired Twin-Consistency: for each (LIFO, FIFO) twin pair, BOTH rows must match at queried slots!
            for p_i in range(0, bx.size(0), 2):
                m0, m1 = mask[p_i], mask[p_i + 1]
                c0 = (pred[p_i][m0] == by[p_i][m0])
                c1 = (pred[p_i + 1][m1] == by[p_i + 1][m1])
                k = min(int(c0.numel()), int(c1.numel()))
                twin_ok += int((c0[:k] & c1[:k]).sum().item())
                twin_n += k
        out[f"g{g}"] = {
            "tok_acc": round(100.0 * tot_c / max(1, tot_n), 2),
            "twin_both_acc": round(100.0 * twin_ok / max(1, twin_n), 2),
        }
    return out


def run_task_arm(
    name: str,
    *,
    task: str,
    cascade: bool,
    sandwich_norm: bool,
    emb_scale: bool,
    post_norm_scale: bool,
    steps: int,
    d: int,
    n_layers: int,
    batch_size: int,
    n_eval_seqs: int,
    device: str,
    seed: int,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    m = Paper1FalsificationHybrid(
        d=d, n_layers=n_layers, cascade=cascade, sandwich_norm=sandwich_norm,
        emb_scale=emb_scale, post_norm_scale=post_norm_scale,
        use_triton=device.startswith("cuda"), device=device,
    ).to(device)
    n_params = sum(p.numel() for p in m.parameters())
    probe_x, _, _ = sample_order_swap_batch(8, 2, 4, device=device)
    init_geom = m.measure_init_branch_geometry(probe_x)

    rng = np.random.default_rng(seed + 10007)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1.5e-4)
    m.train()
    for step_i in range(1, steps + 1):
        if task == "nested_depth2":
            bx, by, _ = sample_nested_depth2_batch(batch_size, 1, 6, device=device, rng=rng)
        else:
            bx, by, _ = sample_order_swap_batch(batch_size, 1, 6, device=device, rng=rng)
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            logits = m(bx)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), by.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if steps >= 500 and (step_i == 500 or step_i == steps):
            dt = time.perf_counter() - t0
            print(f"    [{name}|s{seed}] step {step_i}/{steps} loss={float(loss.item()):.4f} ({step_i / max(dt, 1e-3):.1f} step/s)", flush=True)

    if task == "nested_depth2":
        ev = eval_nested_ood(m, (6, 12, 16, 20), n_eval_seqs, device)
    else:
        ev = eval_order_swap(m, (4, 12, 20), n_eval_seqs, device)

    out = {
        "name": name,
        "task": task,
        "seed": seed,
        "params": n_params,
        "cascade": cascade,
        "sandwich_norm": sandwich_norm,
        "emb_scale": emb_scale,
        "post_norm_scale": post_norm_scale,
        **init_geom,
        "eval": ev,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [{name}|s{seed}] params={n_params} mag={init_geom['init_mag_ratio_x0_over_z0']:.3f} "
        f"cos={init_geom['init_directional_cos_x0_z0']:+.4f} | {ev} ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def _agg_nested(runs: list[dict]) -> dict:
    agg = {}
    for g in ("g6", "g12", "g16", "g20"):
        agg[g] = {
            "outer_mean": round(float(np.mean([r["eval"][g]["outer"] for r in runs])), 2),
            "outer_std": round(float(np.std([r["eval"][g]["outer"] for r in runs])), 2),
            "inner_mean": round(float(np.mean([r["eval"][g]["inner"] for r in runs])), 2),
            "total_mean": round(float(np.mean([r["eval"][g]["total"] for r in runs])), 2),
        }
    return agg


def _agg_swap(runs: list[dict]) -> dict:
    agg = {}
    for g in ("g4", "g12", "g20"):
        agg[g] = {
            "tok_acc_mean": round(float(np.mean([r["eval"][g]["tok_acc"] for r in runs])), 2),
            "tok_acc_std": round(float(np.std([r["eval"][g]["tok_acc"] for r in runs])), 2),
            "twin_both_mean": round(float(np.mean([r["eval"][g]["twin_both_acc"] for r in runs])), 2),
            "twin_both_std": round(float(np.std([r["eval"][g]["twin_both_acc"] for r in runs])), 2),
        }
    return agg


def _worker_entry(job: dict) -> tuple[str, str, dict]:
    """Top-level spawn-safe worker to run one independent arm on GPU/CPU in parallel."""
    if str(job["device"]).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = run_task_arm(
        job["name"],
        task=job["task"],
        cascade=job["cascade"],
        sandwich_norm=job["sandwich_norm"],
        emb_scale=job["emb_scale"],
        post_norm_scale=job["post_norm_scale"],
        steps=job["steps"],
        d=job["d"],
        n_layers=job["n_layers"],
        batch_size=job["batch_size"],
        n_eval_seqs=job["n_eval_seqs"],
        device=job["device"],
        seed=job["seed"],
    )
    return job["section"], job["bucket"], out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #55 Paper 1 Exact-Architecture Falsification Suite")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CUDA workers sharing A100-80GB (1 on CPU)")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research55_paper1_falsification.json")
    args = parser.parse_args()

    device = "cpu" if args.dry_run_cpu else "cuda"
    workers = 1 if args.dry_run_cpu else max(1, int(args.workers))
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.dry_run_cpu:
        d, nl, steps_n, steps_s, steps_f, bs, n_ev, seeds = 64, 2, 4, 4, 4, 8, 8, (42,)
    else:
        d, nl, steps_n, steps_s, steps_f, bs, n_ev, seeds = 256, 8, 3500, 2500, 2000, 64, 256, (42, 137, 2026)

    out_p = pathlib.Path(args.out_json)
    res: dict = {
        "meta": {"has_fla": _HAS_FLA, "d": d, "n_layers": nl, "seeds": list(seeds), "device": device, "workers": workers},
        "A1_nested_depth2_parallel_vs_stack": {"parallel": [], "stack": []},
        "A2_order_swap_lifo_fifo_parallel_vs_stack": {"parallel": [], "stack": []},
        "B_init_2x2_sandwich_factorial": [],
    }

    def _save():
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    jobs: list[dict] = []
    for sd in seeds:
        jobs.append(dict(section="A1", bucket="parallel", name="A1_ParallelElasto2_L0_DiffAttn07", task="nested_depth2", cascade=False, sandwich_norm=False, emb_scale=False, post_norm_scale=False, steps=steps_n, d=d, n_layers=nl, batch_size=bs, n_eval_seqs=n_ev, device=device, seed=sd))
        jobs.append(dict(section="A1", bucket="stack", name="A1_StackElasto2_L0_DiffAttn07", task="nested_depth2", cascade=True, sandwich_norm=False, emb_scale=False, post_norm_scale=False, steps=steps_n, d=d, n_layers=nl, batch_size=bs, n_eval_seqs=n_ev, device=device, seed=sd))
    for sd in seeds:
        jobs.append(dict(section="A2", bucket="parallel", name="A2_OrderSwap_ParallelElasto2", task="order_swap", cascade=False, sandwich_norm=False, emb_scale=False, post_norm_scale=False, steps=steps_s, d=d, n_layers=nl, batch_size=bs, n_eval_seqs=n_ev, device=device, seed=sd))
        jobs.append(dict(section="A2", bucket="stack", name="A2_OrderSwap_StackElasto2", task="order_swap", cascade=True, sandwich_norm=False, emb_scale=False, post_norm_scale=False, steps=steps_s, d=d, n_layers=nl, batch_size=bs, n_eval_seqs=n_ev, device=device, seed=sd))
    for es in (False, True):
        for ps in (False, True):
            jobs.append(dict(section="B", bucket="factorial", name=f"B_Sandwich2x2_emb{int(es)}_post{int(ps)}", task="nested_depth2", cascade=True, sandwich_norm=True, emb_scale=es, post_norm_scale=ps, steps=steps_f, d=d, n_layers=nl, batch_size=bs, n_eval_seqs=n_ev, device=device, seed=42))

    def _record(section: str, bucket: str, out: dict) -> None:
        if section == "A1":
            res["A1_nested_depth2_parallel_vs_stack"][bucket].append(out)
        elif section == "A2":
            res["A2_order_swap_lifo_fifo_parallel_vs_stack"][bucket].append(out)
        else:
            res["B_init_2x2_sandwich_factorial"].append(out)
        _save()

    t_all = time.perf_counter()
    if workers == 1:
        for job in jobs:
            sec, bkt, out = _worker_entry(job)
            _record(sec, bkt, out)
    else:
        # Pre-warm Triton kernels ONCE in parent process so 4 spawn workers never contend on ~/.triton/cache!
        print(f"PREWARMING TRITON KERNELS (has_fla={_HAS_FLA})...", flush=True)
        tw0 = time.perf_counter()
        wm = Paper1FalsificationHybrid(d=d, n_layers=nl, cascade=True, use_triton=True, device=device).to(device)
        wx, wy, _ = sample_nested_depth2_batch(8, 2, 4, device=device)
        with _autocast(device):
            F.cross_entropy(wm(wx).reshape(-1, VOCAB_SIZE), wy.reshape(-1), ignore_index=-100).backward()
        del wm, wx, wy
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(f"PREWARM_DONE in {time.perf_counter() - tw0:.1f}s. LAUNCHING {len(jobs)} ARMS ACROSS {workers} PARALLEL A100 WORKERS...", flush=True)
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_entry, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                sec, bkt, out = fut.result()
                _record(sec, bkt, out)

    # Sort deterministically by seed / name & assert exact parameter parity
    for sec_key in ("A1_nested_depth2_parallel_vs_stack", "A2_order_swap_lifo_fifo_parallel_vs_stack"):
        res[sec_key]["parallel"].sort(key=lambda r: r["seed"])
        res[sec_key]["stack"].sort(key=lambda r: r["seed"])
        for rp, rs in zip(res[sec_key]["parallel"], res[sec_key]["stack"], strict=True):
            assert rp["params"] == rs["params"], f"Parameter mismatch: {rp['params']} vs {rs['params']}"
    res["B_init_2x2_sandwich_factorial"].sort(key=lambda r: (int(r["emb_scale"]), int(r["post_norm_scale"])))

    res["A1_summary"] = {
        "parallel": _agg_nested(res["A1_nested_depth2_parallel_vs_stack"]["parallel"]),
        "stack": _agg_nested(res["A1_nested_depth2_parallel_vs_stack"]["stack"]),
    }
    res["A2_summary"] = {
        "parallel": _agg_swap(res["A2_order_swap_lifo_fifo_parallel_vs_stack"]["parallel"]),
        "stack": _agg_swap(res["A2_order_swap_lifo_fifo_parallel_vs_stack"]["stack"]),
    }
    res["meta"]["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    _save()

    if args.dry_run_cpu:
        p0 = res["A1_nested_depth2_parallel_vs_stack"]["parallel"][0]["params"]
        print(f"PAPER1_EXACT_FALSIFICATION_DRY_RUN_PASSED (matched_params={p0})", flush=True)
    else:
        print(f"DONE_RESEARCH55_PAPER1 ({res['meta']['total_wall_sec']}s wall, {workers} workers) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
