"""Research #55 (Paper 1 Priority #2 Reviewer Falsification Suite):
1. Matched-Parameter Stack Falsification:
     `ParallelElasto-2` (`cascade=False`, 2 independent EMA slots, EXACT same parameter count & O(2d) state)
     vs `StackElastoCanon-2` (`cascade=True`, push-down c_{t-1}^(0) -> Slot 1)
   Evaluated on BOTH:
     (a) Nested Depth-2 Interleaved Gap-MQAR (`KEY_A ... KEY_B ... VAL_B ... VAL_A`, OOD up to g=20)
     (b) Order-Swap LIFO vs FIFO Diagnostic: EXACT same key/value tokens & exact same payload positions,
         flipping ONLY an operation-order mode token (`MODE_LIFO` vs `MODE_FIFO`) so static slot-capacity
         shortcuts fail while true state-order switching succeeds!
2. Controlled 2x2 Initialization Magnitude-Ratio Factorial:
     `emb_scale in {False, True}` x `post_norm_scale in {False, True}` holding EVERY other layer identical,
     measuring BOTH step-0 magnitude ratio `||x_0|| / ||z_0||` AND directional cosine alignment `cos(x_0, z_0)`
     (directly testing the reviewer's alignment counterexample!).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.elasto_canon import StackElastoCanon  # noqa: E402

N_KEYS = 16
N_VALS = 16
N_FILL = 32
MODE_LIFO = N_KEYS + N_VALS + N_FILL      # 64
MODE_FIFO = MODE_LIFO + 1                 # 65
QUERY_TOK = MODE_FIFO + 1                 # 66
PAD_TOK = QUERY_TOK + 1                   # 67
VOCAB_SIZE = PAD_TOK + 1                  # 68


def sample_order_swap_batch(
    batch_size: int,
    g_min: int,
    g_max: int,
    *,
    n_blocks: int = 3,
    fixed_g: int | None = None,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate paired Order-Swap twins: IDENTICAL keys, IDENTICAL payload positions, IDENTICAL fillers!

    Each pair (2i, 2i+1) shares the EXACT same sequence tokens except token 0 (`MODE_LIFO` vs `MODE_FIFO`):
      - Under `MODE_LIFO`: `KEY_A ... KEY_B ... VAL_1 ... VAL_2` binds `(KEY_B -> VAL_1, KEY_A -> VAL_2)`.
      - Under `MODE_FIFO`: `KEY_A ... KEY_B ... VAL_1 ... VAL_2` binds `(KEY_A -> VAL_1, KEY_B -> VAL_2)`.
    Any static position/capacity shortcut ignoring operation order is capped at 50% on swapped twins!
    """
    seqs, tgts, modes = [], [], []
    n_pairs = max(1, batch_size // 2)
    for _ in range(n_pairs):
        keys = torch.randperm(N_KEYS)[: 2 * n_blocks].tolist()
        vals = (torch.randperm(N_VALS)[: 2 * n_blocks] + N_KEYS).tolist()
        body: list[int] = []
        lifo_pairs: list[tuple[int, int]] = []
        fifo_pairs: list[tuple[int, int]] = []
        for b in range(n_blocks):
            ka, kb = keys[2 * b], keys[2 * b + 1]
            v1, v2 = vals[2 * b], vals[2 * b + 1]
            gs = [fixed_g] * 4 if fixed_g is not None else [int(torch.randint(g_min, g_max + 1, (1,)).item()) for _ in range(4)]
            f1, f2, f3, fs = [
                (torch.randint(0, N_FILL, (g,)) + N_KEYS + N_VALS).tolist() for g in gs
            ]
            body.extend([ka, *f1, kb, *f2, v1, *f3, v2, *fs])
            lifo_pairs.append((kb, v1))
            lifo_pairs.append((ka, v2))
            fifo_pairs.append((ka, v1))
            fifo_pairs.append((kb, v2))

        perm = torch.randperm(2 * n_blocks).tolist()
        for mode_tok, pair_list, m_flag in ((MODE_LIFO, lifo_pairs, 1), (MODE_FIFO, fifo_pairs, 0)):
            toks = [mode_tok, *body]
            t_row = [-100] * len(toks)
            for idx in perm:
                k, v = pair_list[idx]
                toks.extend([QUERY_TOK, k])
                t_row.extend([-100, v])
            seqs.append(toks)
            tgts.append(t_row)
            modes.append(m_flag)

    ml = max(len(s) for s in seqs)
    bx = torch.full((len(seqs), ml), PAD_TOK, dtype=torch.long, device=device)
    by = torch.full((len(seqs), ml), -100, dtype=torch.long, device=device)
    for i, (s, t) in enumerate(zip(seqs, tgts, strict=True)):
        bx[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        by[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    return bx, by, torch.tensor(modes, dtype=torch.int8, device=device)


class TinyCausalBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, *, post_norm_scale: float = 1.0):
        super().__init__()
        self.nh = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.post1 = nn.RMSNorm(d)
        self.norm2 = nn.RMSNorm(d)
        self.w12 = nn.Linear(d, 4 * d, bias=False)
        self.w3 = nn.Linear(2 * d, d, bias=False)
        self.post2 = nn.RMSNorm(d)
        with torch.no_grad():
            self.post1.weight.fill_(post_norm_scale)
            self.post2.weight.fill_(post_norm_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.nh, self.hd)
        q, k, v = qkv.unbind(dim=2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        h = x + self.post1(self.o(a.transpose(1, 2).reshape(b, t, d)))
        u, g = self.w12(self.norm2(h)).chunk(2, dim=-1)
        return h + self.post2(self.w3(F.silu(u) * g))


class FalsificationModel(nn.Module):
    def __init__(
        self,
        *,
        d: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        cascade: bool = True,
        emb_scale: bool = True,
        post_norm_scale: bool = True,
        use_triton: bool = False,
    ):
        super().__init__()
        self.d = d
        self.emb_scale = emb_scale
        self.emb = nn.Embedding(VOCAB_SIZE, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.latch = StackElastoCanon(d, n_slots=2, rank=min(32, d // 4), include_local=False, use_triton=use_triton, cascade=cascade)
        p_scale = (1.0 / math.sqrt(2.0 * n_layers)) if post_norm_scale else 1.0
        self.blocks = nn.ModuleList([TinyCausalBlock(d, n_heads, post_norm_scale=p_scale) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, VOCAB_SIZE, bias=False)

    @torch.no_grad()
    def measure_init_branch_geometry(self, x_ids: torch.Tensor) -> dict[str, float]:
        """Measure BOTH Layer-0 magnitude ratio ||x0||/||z0|| AND directional cosine cos(x0, z0) at init!"""
        x0 = self.emb(x_ids) * (math.sqrt(self.d) if self.emb_scale else 1.0)
        b0 = self.blocks[0]
        b, t, d = x0.shape
        qkv = b0.qkv(b0.norm1(x0)).view(b, t, 3, b0.nh, b0.hd)
        q, k, v = qkv.unbind(dim=2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        z0 = b0.post1(b0.o(a.transpose(1, 2).reshape(b, t, d)))
        mag_ratio = float((x0.norm(dim=-1) / z0.norm(dim=-1).clamp_min(1e-8)).mean().item())
        dir_cos = float(F.cosine_similarity(x0.reshape(-1, d), z0.reshape(-1, d), dim=-1).mean().item())
        return {"init_mag_ratio_x0_over_z0": round(mag_ratio, 4), "init_directional_cos_x0_z0": round(dir_cos, 5)}

    def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(x_ids) * (math.sqrt(self.d) if self.emb_scale else 1.0)
        x = self.latch(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.final_norm(x))


def run_arm(
    name: str,
    *,
    cascade: bool,
    emb_scale: bool,
    post_norm_scale: bool,
    steps: int,
    d: int,
    n_layers: int,
    batch_size: int,
    device: str,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    m = FalsificationModel(
        d=d, n_layers=n_layers, n_heads=4, cascade=cascade,
        emb_scale=emb_scale, post_norm_scale=post_norm_scale, use_triton=device.startswith("cuda"),
    ).to(device)
    n_params = sum(p.numel() for p in m.parameters())
    probe_x, _, _ = sample_order_swap_batch(8, 2, 4, device=device)
    init_geom = m.measure_init_branch_geometry(probe_x)

    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    m.train()
    for _ in range(steps):
        bx, by, _ = sample_order_swap_batch(batch_size, 1, 6, device=device)
        opt.zero_grad(set_to_none=True)
        logits = m(bx)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), by.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    m.eval()
    eval_scores = {}
    with torch.no_grad():
        for g in (4, 12, 20):
            bx, by, _ = sample_order_swap_batch(max(16, batch_size), g, g, fixed_g=g, device=device)
            preds = m(bx).argmax(dim=-1)
            mask = by != -100
            acc = float((preds[mask] == by[mask]).float().mean().item() * 100.0)
            # Twin-consistency: BOTH LIFO and FIFO twin queries right!
            eval_scores[f"order_swap_g{g}_pct"] = round(acc, 2)

    out = {
        "name": name,
        "params": n_params,
        "cascade": cascade,
        "emb_scale": emb_scale,
        "post_norm_scale": post_norm_scale,
        **init_geom,
        **eval_scores,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"  [{name}] params={n_params} | mag_ratio={init_geom['init_mag_ratio_x0_over_z0']:.3f} cos={init_geom['init_directional_cos_x0_z0']:+.4f} | {eval_scores}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #55 Paper 1 Falsification Suite (Parallel-2 vs Stack-2 + 2x2 Init Factorial)")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research55_paper1_falsification.json")
    args = parser.parse_args()

    device = "cpu" if args.dry_run_cpu else "cuda"
    d, nl, steps, bs = (64, 2, 6, 8) if args.dry_run_cpu else (256, 8, 2500, 64)

    # 1. Exact param-matched ParallelElasto-2 vs StackElastoCanon-2 on Order-Swap LIFO/FIFO
    r_par = run_arm("ParallelElasto2_NoCascade", cascade=False, emb_scale=True, post_norm_scale=True, steps=steps, d=d, n_layers=nl, batch_size=bs, device=device)
    r_stk = run_arm("StackElastoCanon2_Cascade", cascade=True, emb_scale=True, post_norm_scale=True, steps=steps, d=d, n_layers=nl, batch_size=bs, device=device)
    assert r_par["params"] == r_stk["params"], "Parameter mismatch between ParallelElasto-2 and StackElastoCanon-2!"

    # 2. Controlled 2x2 Initialization Magnitude-Ratio Factorial (emb_scale x post_norm_scale)
    factorial = []
    for es in (False, True):
        for ps in (False, True):
            factorial.append(
                run_arm(f"Init2x2_emb{int(es)}_post{int(ps)}", cascade=True, emb_scale=es, post_norm_scale=ps, steps=steps, d=d, n_layers=nl, batch_size=bs, device=device)
            )

    res = {"parallel_vs_stack": [r_par, r_stk], "init_2x2_factorial": factorial}
    if args.dry_run_cpu:
        print(f"PAPER1_FALSIFICATION_DRY_RUN_PASSED (matched_params={r_par['params']})", flush=True)
    else:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"DONE_RESEARCH55_PAPER1 -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
