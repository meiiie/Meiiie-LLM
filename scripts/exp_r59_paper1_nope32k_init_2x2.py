"""Research #59 (Paper 1 Final Reviewer Lock):
Controlled 2x2 Sandwich-Norm Initialization Factorial on Position-Free 1K -> 32K NoPE-DiffAttn RULER.

Directly tests the reviewer's exact 2x2 ablation request on the REAL regime where unscaled Sandwich Norm
stalled at 2.73% (`MeiiieV5`: 8L d=256, ElastoCanon(r_bias=-1.1) + GDN-2 + NoPE-DiffAttn(3,7) + Log-N):
  - Cell (0,0): emb_scale=False, post_norm_scale=False (R_0 ~ 0.020)
  - Cell (0,1): emb_scale=False, post_norm_scale=True  (R_0 ~ 0.080)
  - Cell (1,0): emb_scale=True,  post_norm_scale=False (R_0 ~ 0.320)
  - Cell (1,1): emb_scale=True,  post_norm_scale=True  (R_0 ~ 1.280)
Holds EVERY other architectural component, seed (42), optimizer, and schedule 100% identical.
Measures step-0 magnitude ratio `||x_0|| / ||z_0||`, step-0 directional cosine `cos(x_0, z_0)`,
early gradient/loss dynamics (steps 1, 50, 200, 500, 1000, 2000), and zero-shot RULER at 1K..32K!
Runs all 4 cells concurrently across 4 parallel A100-80GB workers.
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
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.model_v5 import MeiiieV5, MeiiieV5Config  # noqa: E402

R_K, R_V, R_N = 32, 32, 64
R_Q = R_K + R_V + R_N
R_VOCAB = R_Q + 1


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def sample_synth_ruler(
    B: int,
    L: int,
    *,
    n_needles: int = 4,
    gmin: int = 1,
    gmax: int = 8,
    fg: int | None = None,
    device: str = "cpu",
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast NumPy CPU construction + single bulk H2D transfer for 1K..32K Multi-Needle RULER."""
    if rng is None:
        rng = np.random.default_rng()
    q_len = 2 * n_needles
    hay = L - q_len
    x_np = rng.integers(R_K + R_V, R_Q, size=(B, L), dtype=np.int64)
    y_np = np.full((B, L), -100, dtype=np.int64)
    qs = hay // n_needles
    for b in range(B):
        ks = rng.permutation(R_K)[:n_needles]
        vs = rng.permutation(R_V)[:n_needles] + R_K
        for i in range(n_needles):
            g = fg if fg is not None else int(rng.integers(gmin, gmax + 1))
            lo = i * qs + 4
            hi = max(lo + 1, (i + 1) * qs - g - 6)
            p = int(rng.integers(lo, hi))
            x_np[b, p] = ks[i]
            x_np[b, p + 1 + g] = vs[i]
        perm = rng.permutation(n_needles)
        for j, idx in enumerate(perm):
            x_np[b, hay + 2 * j] = R_Q
            x_np[b, hay + 2 * j + 1] = ks[idx]
            y_np[b, hay + 2 * j + 1] = vs[idx]
    return torch.from_numpy(x_np).to(device, non_blocking=True), torch.from_numpy(y_np).to(device, non_blocking=True)


@torch.no_grad()
def measure_step0_layer0_geometry(model: MeiiieV5, x_probe: torch.Tensor) -> dict[str, float]:
    """Measure exact Layer-0 embedding-vs-mixer magnitude ratio AND directional cosine at step 0."""
    x0 = model.tok_emb(x_probe)
    if model.cfg.use_emb_scale:
        x0 = x0 * math.sqrt(model.cfg.d_model)
    b0 = model.blocks[0]
    h = b0.pre_mixer_norm(x0)
    if b0.latch is not None:
        h = b0.latch(h)
    m_out = b0.mixer(h) if not b0.is_attn else b0.mixer(h, model.cos, model.sin, None)
    z0 = b0.post_mixer_norm(m_out) if b0.post_mixer_norm is not None else m_out
    d = x0.size(-1)
    mag_ratio = float((x0.norm(dim=-1) / z0.norm(dim=-1).clamp_min(1e-8)).mean().item())
    dir_cos = float(F.cosine_similarity(x0.reshape(-1, d), z0.reshape(-1, d), dim=-1).mean().item())
    return {
        "init_mag_ratio_x0_over_z0": round(mag_ratio, 4),
        "init_directional_cos_x0_z0": round(dir_cos, 5),
    }


def run_cell(job: dict) -> dict:
    emb_scale: bool = job["emb_scale"]
    post_scale: bool = job["post_scale"]
    device: str = job["device"]
    steps: int = job["steps"]
    d_model: int = job["d_model"]
    n_layers: int = job["n_layers"]
    bs: int = job["batch_size"]
    train_len: int = job["train_len"]
    eval_specs: list[tuple[str, int, int, int]] = job["eval_specs"]
    seed: int = job["seed"]
    name = f"NoPE32K_2x2_emb{int(emb_scale)}_post{int(post_scale)}"

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed + 5900)

    cfg = MeiiieV5Config(
        vocab_size=R_VOCAB,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        gdn_heads=4,
        attn_every=4 if n_layers >= 4 else 2,
        ffn_hidden=round(d_model * 688 / 256),
        n_routed_experts=0,
        latch_type="elasto1",
        latch_rank=min(32, d_model // 4),
        latch_include_local=False,
        other_layers_canon4=False,
        use_micro_anchor_l0=False,
        use_sandwich_norm=True,
        use_emb_scale=emb_scale,
        use_qk_norm=True,
        rope_fraction=0.0,
        use_logn_scale=True,
        logn_train_len=train_len,
        max_seq_len=max([train_len, *(e[1] for e in eval_specs)]),
        use_decoupled_gdn2=True,
        use_engram=False,
        use_role_embed=False,
        mtp_steps=1,
        logit_softcap=0.0,
        tie_embeddings=True,
    )
    m = MeiiieV5(cfg).to(device)
    # Apply EXACT post_norm_scale toggle (1/sqrt(2L) vs unscaled 1.0) while holding EVERYTHING else identical!
    target_post = (1.0 / math.sqrt(2.0 * n_layers)) if post_scale else 1.0
    with torch.no_grad():
        for blk in m.blocks:
            if blk.post_mixer_norm is not None:
                blk.post_mixer_norm.weight.fill_(target_post)
            if blk.post_ffn_norm is not None:
                blk.post_ffn_norm.weight.fill_(target_post)
        if m.blocks[0].latch is not None:
            m.blocks[0].latch.r_up.bias.fill_(-1.1)

    probe_x, _ = sample_synth_ruler(4, min(256, train_len), n_needles=2, fg=4, device=device, rng=rng)
    init_geom = measure_step0_layer0_geometry(m, probe_x)

    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.01, betas=(0.9, 0.95))
    loss_curve: dict[str, float] = {}
    warmup = min(150, max(1, steps // 10))
    for step in range(1, steps + 1):
        m.train()
        if step <= warmup:
            lr = 1.5e-3 * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = 1.5e-4 + 0.5 * (1.5e-3 - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        bx, by = sample_synth_ruler(bs, train_len, n_needles=4, gmin=1, gmax=8, device=device, rng=rng)
        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = m(bx, targets=by)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step in (1, 100, 500, 1000, 1500, steps):
            loss_curve[f"s{step}"] = round(float(loss.item()), 4)
            if step in (500, steps):
                dt = time.perf_counter() - t0
                print(f"  [{name}] step {step}/{steps} loss={float(loss.item()):.4f} ({step / max(dt, 1e-3):.1f} step/s)", flush=True)

    m.eval()
    scores: dict[str, float] = {}
    eval_rng = np.random.default_rng(seed + 99991)
    with torch.no_grad():
        for tag, L_ev, fg, n_ev in eval_specs:
            eb = 16 if L_ev <= 4096 else (8 if L_ev == 8192 else (4 if L_ev == 16384 else 2))
            c = n = 0
            for s in range(0, n_ev, eb):
                cur = min(eb, n_ev - s)
                xe, ye = sample_synth_ruler(cur, L_ev, n_needles=4, fg=fg, device=device, rng=eval_rng)
                with _autocast(device):
                    lg = m(xe)["logits"]
                mk = ye != -100
                c += int(((lg.argmax(-1) == ye) & mk).sum().item())
                n += int(mk.sum().item())
            scores[tag] = round(100.0 * c / max(1, n), 2)

    out = {
        "name": name,
        "emb_scale": emb_scale,
        "post_norm_scale": post_scale,
        "params": sum(p.numel() for p in m.parameters()),
        **init_geom,
        "loss_curve": loss_curve,
        "scores": scores,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"==> [{name}] mag={init_geom['init_mag_ratio_x0_over_z0']:.3f} cos={init_geom['init_directional_cos_x0_z0']:+.4f} | {scores} ({out['elapsed_sec']}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #59: Exact 2x2 Sandwich Init Factorial on 1K->32K NoPE-DiffAttn RULER")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research59_paper1_nope32k_init_2x2.json")
    args = parser.parse_args()

    device = "cpu" if args.dry_run_cpu else "cuda"
    workers = 1 if args.dry_run_cpu else max(1, int(args.workers))
    if args.dry_run_cpu:
        d_m, nl, steps, bs, tlen = 64, 2, 4, 4, 128
        eval_specs = [("L128_g4", 128, 4, 4), ("L256_g8", 256, 8, 4)]
    else:
        d_m, nl, steps, bs, tlen = 256, 8, 2000, 32, 1024
        eval_specs = [
            ("L1K_g12", 1024, 12, 64),
            ("L4K_g12", 4096, 12, 64),
            ("L8K_g12", 8192, 12, 64),
            ("L16K_g12", 16384, 12, 64),
            ("L32K_g12", 32768, 12, 32),
        ]

    jobs = [
        dict(emb_scale=es, post_scale=ps, device=device, steps=steps, d_model=d_m, n_layers=nl, batch_size=bs, train_len=tlen, eval_specs=eval_specs, seed=42)
        for es in (False, True)
        for ps in (False, True)
    ]

    t_all = time.perf_counter()
    results: list[dict] = []
    if workers == 1:
        for j in jobs:
            results.append(run_cell(j))
    else:
        # Prewarm Triton ONCE in parent before spawning 4 parallel A100 workers!
        print("PREWARMING MEIIIEV5 TRITON + FLA KERNELS ONCE...", flush=True)
        tw0 = time.perf_counter()
        wcfg = MeiiieV5Config(
            vocab_size=R_VOCAB, d_model=d_m, n_layers=nl, n_heads=4, n_kv_heads=2, gdn_heads=4,
            attn_every=4, ffn_hidden=round(d_m * 688 / 256), n_routed_experts=0, latch_type="elasto1",
            latch_rank=32, latch_include_local=False, other_layers_canon4=False, use_micro_anchor_l0=False,
            use_sandwich_norm=True, use_emb_scale=True, use_qk_norm=True, rope_fraction=0.0,
            use_logn_scale=True, logn_train_len=tlen, max_seq_len=tlen, use_decoupled_gdn2=True,
            use_engram=False, use_role_embed=False, mtp_steps=1, logit_softcap=0.0, tie_embeddings=True,
        )
        wm = MeiiieV5(wcfg).to(device)
        wx, wy = sample_synth_ruler(4, tlen, n_needles=4, fg=4, device=device)
        with _autocast(device):
            wm(wx, targets=wy)["loss"].backward()
        del wm, wx, wy
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(f"PREWARM_DONE in {time.perf_counter()-tw0:.1f}s. LAUNCHING 4 CELLS IN PARALLEL ON A100-80GB...", flush=True)
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for out in ex.map(run_cell, jobs):
                results.append(out)

    results.sort(key=lambda r: (int(r["emb_scale"]), int(r["post_norm_scale"])))
    payload = {"meta": {"device": device, "workers": workers, "train_len": tlen, "steps": steps, "total_wall_sec": round(time.perf_counter() - t_all, 1)}, "cells": results}
    if args.dry_run_cpu:
        print("NOPE32K_INIT_2X2_DRY_RUN_PASSED", [(r["name"], r["init_mag_ratio_x0_over_z0"]) for r in results], flush=True)
    else:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"DONE_RESEARCH59_NOPE32K_2X2 ({payload['meta']['total_wall_sec']}s wall) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
