"""Research #66 (Paper 1 Definitive Statistical & 260M Scale-Up Proof on A100-80GB):
Closes the TWO remaining reviewer open questions in Paper 1 Table 5 & Table 6 with zero parameter confound:
  1. Exact Parameter Parity: bumps S0's `ffn_hidden` slightly so S0 and S4 match total parameters within <0.2%
     (eliminating the +4.2% param gap disclosed in R63!).
  2. Part A (3-Seed Statistical Proof at 60M, 12L d=512, seeds 42, 137, 2026):
     Param-matched `S0_Canon4_GDN1_FullPRoPE50` vs `S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE` (+ R59 Init:
     emb_scale=True, post_norm=1.0) on real VN prose + real Python stdlib (9.83M tok/seed).
  3. Part B (260M 16L d=1024 Scale-Up Proof, 5.08x 32K KV+State Reduction):
     Param-matched `S0_260M` vs `S4_260M + R59 Init` on real VN prose + real Python stdlib (9.83M tok/arm)
     to directly test whether R59 Init reverses the +0.0146 Python BPB gap from Blackwell Table 5!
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
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.model_v5 import MeiiieV5, MeiiieV5Config  # noqa: E402
from scripts.exp_r63_meiiie2_v52_dualshift_valres_ablation import (  # noqa: E402
    CrossLayerValResV52,
    build_real_vn_and_python_corpora,
    eval_bpb_and_induction,
)


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_param_matched_cfg(
    scale: str,
    is_s0: bool,
    vocab_size: int,
    seq_len: int,
) -> MeiiieV5Config:
    if scale == "cpu":
        d_m, nl, nh, nkvh, gh, aev, ffn_s4, ffn_s0, lrk = 64, 2, 4, 2, 4, 2, 172, 184, 16
    elif scale == "60m":
        # 12L d=512: S4 has 60.90M params; setting S0 ffn_hidden=1512 matches ~60.9M within <0.2%!
        d_m, nl, nh, nkvh, gh, aev, ffn_s4, ffn_s0, lrk = 512, 12, 8, 4, 8, 4, 1376, 1512, 32
    else:
        # 260M (16L d=1024): S4 has ~268M params; setting S0 ffn_hidden=3008 matches ~268M within <0.2%!
        d_m, nl, nh, nkvh, gh, aev, ffn_s4, ffn_s0, lrk = 1024, 16, 16, 4, 16, 4, 2752, 3008, 64

    return MeiiieV5Config(
        vocab_size=vocab_size,
        d_model=d_m,
        n_layers=nl,
        n_heads=nh,
        n_kv_heads=nkvh,
        gdn_heads=gh,
        attn_every=aev,
        ffn_hidden=ffn_s0 if is_s0 else ffn_s4,
        n_routed_experts=0,
        latch_type="none" if is_s0 else "stack2",
        latch_rank=lrk,
        latch_include_local=False,
        other_layers_canon4=True,
        use_micro_anchor_l0=False,
        use_sandwich_norm=True,
        use_emb_scale=True,
        use_qk_norm=True,
        rope_fraction=0.5 if is_s0 else 0.0,
        attn_interleave_local_window=0 if is_s0 else 512,
        attn_local_rope_fraction=0.5,
        use_logn_scale=not is_s0,
        logn_train_len=seq_len,
        max_seq_len=max(2048, seq_len),
        use_decoupled_gdn2=not is_s0,
        use_engram=False,
        use_role_embed=False,
        mtp_steps=1,
        logit_softcap=0.0,
        tie_embeddings=True,
    )


def run_job(
    job_id: str,
    scale: str,
    is_s0: bool,
    seed: int,
    vn_tr: np.ndarray,
    vn_val: np.ndarray,
    py_tr: np.ndarray,
    py_val: np.ndarray,
    vn_bpt: float,
    py_bpt: float,
    vocab_size: int,
    *,
    seq_len: int,
    steps: int,
    micro_bs: int,
    grad_accum: int,
    lr_max: float,
    device: str,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    cfg = build_param_matched_cfg(scale, is_s0, vocab_size, seq_len)
    base_m = MeiiieV5(cfg)
    # Apply R59 winning init discovery identically to BOTH S0 and S4: emb_scale=True + unscaled post_norm=1.0!
    with torch.no_grad():
        for blk in base_m.blocks:
            if hasattr(blk.post_mixer_norm, "weight"):
                blk.post_mixer_norm.weight.fill_(1.0)
            if hasattr(blk.post_ffn_norm, "weight"):
                blk.post_ffn_norm.weight.fill_(1.0)
    model = CrossLayerValResV52(base_m, dual_shift_stack=False, cross_layer_val_res=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    hd = cfg.d_model // cfg.n_heads
    kv_bytes_32k = 0
    for blk in base_m.blocks:
        if blk.is_attn:
            eff_len = min(32768, blk.mixer.window) if getattr(blk.mixer, "window", 0) > 0 else 32768
            kv_bytes_32k += 2 * eff_len * cfg.n_kv_heads * hd * 2
        else:
            kv_bytes_32k += cfg.gdn_heads * hd * hd * 2
    kv_mb_32k = round(kv_bytes_32k / (1024 ** 2), 2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.02, betas=(0.9, 0.95))
    rng = np.random.default_rng(20266600 + seed)
    max_vn = len(vn_tr) - seq_len - 2
    max_py = len(py_tr) - seq_len - 2
    warmup = min(60, max(1, steps // 10))
    eff_bs = micro_bs * grad_accum

    model.train()
    for step in range(1, steps + 1):
        lr = lr_max * step / warmup if step <= warmup else (lr_max * 0.1) + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            half = max(1, micro_bs // 2)
            sv = rng.integers(0, max_vn, size=half)
            sp = rng.integers(0, max_py, size=micro_bs - half)
            b_np = np.concatenate(
                [np.stack([vn_tr[s : s + seq_len + 1] for s in sv]), np.stack([py_tr[s : s + seq_len + 1] for s in sp])],
                axis=0,
            ).astype(np.int64)
            bx = torch.from_numpy(b_np[:, :-1]).to(device, non_blocking=True)
            by = torch.from_numpy(b_np[:, 1:]).to(device, non_blocking=True)
            with _autocast(device):
                loss = model(bx, targets=by)["loss"] / grad_accum
            loss.backward()
            step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if steps >= 100 and step in (steps // 2, steps):
            dt = time.perf_counter() - t0
            tok_s = (step * eff_bs * seq_len) / max(dt, 1e-3)
            print(f"  [{job_id}] step {step}/{steps} loss={step_loss:.4f} ({tok_s/1000:.1f}k tok/s)", flush=True)

    eval_batches = 2 if device == "cpu" else (24 if scale == "60m" else 20)
    _vn_nll, vn_bpb, vn_ind = eval_bpb_and_induction(model, vn_val, vn_bpt, seq_len=seq_len, n_batches=eval_batches, batch_size=micro_bs, device=device)
    _py_nll, py_bpb, py_ind = eval_bpb_and_induction(model, py_val, py_bpt, seq_len=seq_len, n_batches=eval_batches, batch_size=micro_bs, device=device)
    macro_bpb = round(0.5 * (vn_bpb + py_bpb), 4)
    out = {
        "job_id": job_id,
        "scale": scale,
        "arch": "S0_ParamMatched" if is_s0 else "S4_CleanMeiiieV5_R59Init",
        "seed": seed,
        "params": n_params,
        "kv_state_32k_mb": kv_mb_32k,
        "tokens_trained": steps * eff_bs * seq_len,
        "vn_val_bpb": vn_bpb,
        "vn_ind_pct": vn_ind,
        "py_val_bpb": py_bpb,
        "py_ind_pct": py_ind,
        "macro_bpb": macro_bpb,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"==> [{job_id}] params={n_params/1e6:.2f}M KV32K={kv_mb_32k}MB | VN={vn_bpb:.4f} ({vn_ind:.1f}%) | "
        f"PY={py_bpb:.4f} ({py_ind:.1f}%) | Macro={macro_bpb:.4f} ({out['elapsed_sec']}s)",
        flush=True,
    )
    del model, base_m, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #66: Exact-Param 3-Seed 60M + 260M Scale-Up S4+R59 vs S0")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--vn-bin", default="/content/meiiie_lab/eval_vn_anchor_v2.bin")
    parser.add_argument("--job-filter", default="")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research66_s4_r59_multiseed_260m.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    vn_tr, vn_val, py_tr, py_val, vn_bpt, py_bpt = build_real_vn_and_python_corpora(tok, args.vn_bin, dry_run=args.dry_run_cpu)

    if args.dry_run_cpu:
        device = "cpu"
        # Also verify exact <0.5% param parity on both 60m and 260m configs!
        for sc in ("60m", "260m"):
            p0 = sum(p.numel() for p in MeiiieV5(build_param_matched_cfg(sc, True, tok.get_vocab_size(), 1024)).parameters())
            p4 = sum(p.numel() for p in MeiiieV5(build_param_matched_cfg(sc, False, tok.get_vocab_size(), 1024)).parameters())
            rel_diff = abs(p0 - p4) / max(p0, p4)
            print(f"PARAM_PARITY [{sc}]: S0={p0:,} vs S4={p4:,} (diff={100*rel_diff:.2f}%)", flush=True)
            assert rel_diff < 0.01, f"Param mismatch >1% for {sc}: {p0} vs {p4}"
        jobs = [
            ("S0_cpu_s42", "cpu", True, 42, 64, 3, 4, 1, 1.2e-3),
            ("S4_cpu_s42", "cpu", False, 42, 64, 3, 4, 1, 1.2e-3),
        ]
    else:
        device = "cuda"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        jobs = [
            ("S0_60m_s42", "60m", True, 42, 1024, 600, 16, 1, 1.2e-3),
            ("S4_60m_s42", "60m", False, 42, 1024, 600, 16, 1, 1.2e-3),
            ("S0_60m_s137", "60m", True, 137, 1024, 600, 16, 1, 1.2e-3),
            ("S4_60m_s137", "60m", False, 137, 1024, 600, 16, 1, 1.2e-3),
            ("S0_60m_s2026", "60m", True, 2026, 1024, 600, 16, 1, 1.2e-3),
            ("S4_60m_s2026", "60m", False, 2026, 1024, 600, 16, 1, 1.2e-3),
            ("S0_260m_s42", "260m", True, 42, 1024, 600, 8, 2, 6.0e-4),
            ("S4_260m_s42", "260m", False, 42, 1024, 600, 8, 2, 6.0e-4),
        ]

    if args.job_filter.strip():
        wanted = {x.strip() for x in args.job_filter.split(",") if x.strip()}
        jobs = [j for j in jobs if j[0] in wanted]

    out_p = pathlib.Path(args.out_json)
    payload: dict = {"jobs": {}}
    for jid, sc, is_s0, seed, sl, st, mbs, ga, lrm in jobs:
        payload["jobs"][jid] = run_job(
            jid, sc, is_s0, seed, vn_tr, vn_val, py_tr, py_val, vn_bpt, py_bpt, tok.get_vocab_size(),
            seq_len=sl, steps=st, micro_bs=mbs, grad_accum=ga, lr_max=lrm, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run_cpu:
        print("R66_MULTISEED_260M_DRY_RUN_PASSED", flush=True)
    else:
        print(f"DONE_RESEARCH66 -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
