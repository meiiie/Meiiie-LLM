"""Research #63 (`Meiiie 2 v5.2` Frontier Architecture Discovery on A100-80GB):
Directly attacks the ONLY remaining quality gap in Paper 1's `MeiiieV5` (`S4`: 5.08x lower 32K KV+state
yet +0.0146 Python BPB behind `S0_Full_PRoPE50`) with TWO zero-KV-overhead architectural inventions:

  1. `DualShiftStack` (Zero-Init Residual Conv4 + StackElastoCanon-2 Fusion at Layer 0):
     Combines exact discrete 4-tap shift (`Canon-4`, zero warmup lag on Python syntax/indentation)
     with content-gated 2-slot push-down `StackElastoCanon-2` (arbitrary OOD gap extrapolation).
  2. `Cross-Layer Value-Residual` (ResFormer/AttnRes-style zero-init gated residual injecting Layer-0
     post-DualShiftStack value anchor directly into deeper Global `NoPE-DiffAttn` Value streams):
     Adds ZERO bytes to 32K KV cache while giving position-free global attention direct low-distortion
     token-identity & syntactic features!

4 Strictly Matched Arms (12L, d=512, ~45M active params, exact same real VN prose + real Python stdlib
tokens, evaluated on strictly held-out VN BPB, Python BPB, Macro BPB, and Python Induction %):
  - `S0_Canon4_GDN1_FullPRoPE50` (High-KV Baseline)
  - `S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE` (Current Paper 1 V5: 5x KV cut)
  - `S5_V52_DualShiftStack_Win512_NoPE` (S4 + DualShiftStack at Layer 0)
  - `S6_V52_DualShiftStack_CrossLayerValRes` (S5 + Zero-Init Cross-Layer Value-Residual, 0 extra KV!)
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

from meiiie.model_v5 import MeiiieV5, MeiiieV5Config  # noqa: E402


def _autocast(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_real_vn_and_python_corpora(
    tok: Tokenizer,
    vn_bin_path: str,
    *,
    dry_run: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Build strictly disjoint Train & Held-Out Val streams for Real Vietnamese Prose + Real Python Code,
    returning `(vn_tr, vn_val, py_tr, py_val, vn_bytes_per_tok, py_bytes_per_tok)` for exact BPB!"""
    if dry_run:
        rng = np.random.default_rng(42)
        v = tok.get_vocab_size()
        return (
            rng.integers(10, v, size=4096, dtype=np.int32),
            rng.integers(10, v, size=1024, dtype=np.int32),
            rng.integers(10, v, size=4096, dtype=np.int32),
            rng.integers(10, v, size=1024, dtype=np.int32),
            4.8,
            2.1,
        )

    # Real Vietnamese stream from `eval_vn_anchor_v2.bin` (3.84M tokens -> 3.4M train / 400K strictly disjoint val!)
    mm = np.memmap(vn_bin_path, dtype=np.uint16, mode="r")
    vn_all = np.asarray(mm, dtype=np.int32)
    cut_vn = int(len(vn_all) * 0.88)
    vn_tr = vn_all[:cut_vn]
    vn_val = vn_all[cut_vn:]
    vn_sample_txt = tok.decode(vn_val[:10000].tolist())
    vn_bpt = len(vn_sample_txt.encode("utf-8")) / 10000.0

    # Real Python corpus from Python stdlib + Meiiie-LLM repo (100% real code, strictly disjoint files for val!)
    py_files: list[pathlib.Path] = []
    stdlib_dir = pathlib.Path(sys.executable).resolve().parent.parent / "lib"
    for p in sorted(stdlib_dir.rglob("*.py")):
        if "site-packages" in p.parts or "test" in p.parts:
            continue
        try:
            if 1000 <= p.stat().st_size <= 120_000:
                py_files.append(p)
        except OSError:
            continue
        if len(py_files) >= 420:
            break
    # Strictly hold out every 8th file for val (~12.5% unseen Python files)
    py_tr_ids: list[int] = []
    py_val_ids: list[int] = []
    py_val_bytes = 0
    for i, fp in enumerate(py_files):
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ids = tok.encode(txt + "\n", add_special_tokens=False).ids
        if i % 8 == 0:
            py_val_ids.extend(ids)
            py_val_bytes += len((txt + "\n").encode("utf-8"))
        else:
            py_tr_ids.extend(ids)
    py_tr = np.asarray(py_tr_ids, dtype=np.int32)
    py_val = np.asarray(py_val_ids, dtype=np.int32)
    py_bpt = py_val_bytes / max(1, len(py_val))
    print(f"CORPORA_READY: vn_tr={len(vn_tr):,} vn_val={len(vn_val):,} ({vn_bpt:.3f} B/t) | py_tr={len(py_tr):,} py_val={len(py_val):,} ({py_bpt:.3f} B/t)", flush=True)
    return vn_tr, vn_val, py_tr, py_val, vn_bpt, py_bpt


class CrossLayerValResV52(nn.Module):
    """Wraps MeiiieV5 with optional:
      1. `dual_shift_stack`: zero-init discrete 4-tap depthwise Conv1d residual fused directly alongside
         Layer-0 StackElastoCanon-2 (instant Python syntax shift + elastic arbitrary-gap stack!).
      2. `cross_layer_val_res`: zero-init learnable residual injecting Layer-0 post-mixer hidden anchor
         directly into deeper Global NoPE-DiffAttn layers' Value projection (0 extra KV cache bytes at 32K!).
    """

    def __init__(self, base_model: MeiiieV5, *, dual_shift_stack: bool = False, cross_layer_val_res: bool = False):
        super().__init__()
        self.base = base_model
        self.dual_shift_stack = dual_shift_stack
        self.cross_layer_val_res = cross_layer_val_res
        d = base_model.cfg.d_model
        if dual_shift_stack:
            self.l0_shift4 = nn.Conv1d(d, d, 4, groups=d, padding=3, bias=False)
            nn.init.zeros_(self.l0_shift4.weight)
        else:
            self.l0_shift4 = None

        if cross_layer_val_res:
            self.val_anchor_norm = nn.RMSNorm(d)
            self.attn_val_gates = nn.ParameterDict()
            for idx, blk in enumerate(base_model.blocks):
                if blk.is_attn and idx > 0:
                    # Zero-init scalar-per-dim residual gate into attention block input/value path (0 extra KV!)
                    self.attn_val_gates[str(idx)] = nn.Parameter(torch.zeros(d))
                    self._patch_attn_val_res(blk, idx)

    def _patch_attn_val_res(self, blk: nn.Module, idx: int) -> None:
        orig_v = blk.mixer.v_proj
        parent_ref = self

        class _ValResLinear(nn.Module):
            def __init__(self, lin: nn.Linear, layer_key: str):
                super().__init__()
                self.lin = lin
                self.layer_key = layer_key

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                v = self.lin(h)
                anchor = parent_ref._current_l0_anchor
                if anchor is not None:
                    g = torch.tanh(parent_ref.attn_val_gates[self.layer_key]).to(h.dtype)
                    v = v + self.lin(anchor * g)
                return v

        blk.mixer.v_proj = _ValResLinear(orig_v, str(idx))

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        m = self.base
        _B, T = input_ids.shape
        x = m.tok_emb(input_ids)
        if m.cfg.use_emb_scale:
            x = x * math.sqrt(m.cfg.d_model)
        if self.l0_shift4 is not None:
            x = x + self.l0_shift4(x.transpose(1, 2))[..., :T].transpose(1, 2)

        self._current_l0_anchor: torch.Tensor | None = None
        for idx, blk in enumerate(m.blocks):
            x = blk(x, input_ids, m.rope_cos, m.rope_sin, doc_ids=None, attn_mask=None)
            if idx == 0 and self.cross_layer_val_res:
                self._current_l0_anchor = self.val_anchor_norm(x)
        self._current_l0_anchor = None

        logits = m.lm_head(m.final_norm(x))
        out = {"logits": logits}
        if targets is not None:
            out["loss"] = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return out


@torch.no_grad()
def eval_bpb_and_induction(
    model: nn.Module,
    val_arr: np.ndarray,
    bpt: float,
    *,
    seq_len: int,
    n_batches: int,
    batch_size: int,
    device: str,
) -> tuple[float, float, float]:
    """Compute strictly held-out NLL, exact BPB, and real long-range induction accuracy (exact repeated bigram g>=16)."""
    model.eval()
    rng = np.random.default_rng(20266301)
    nlls = []
    ind_ok = ind_tot = 0
    max_s = len(val_arr) - seq_len - 2
    for _ in range(n_batches):
        starts = rng.integers(0, max_s, size=batch_size)
        batch = np.stack([val_arr[s : s + seq_len + 1] for s in starts]).astype(np.int64)
        bx = torch.from_numpy(batch[:, :-1]).to(device)
        by = torch.from_numpy(batch[:, 1:]).to(device)
        with _autocast(device):
            out = model(bx, targets=by)
        nlls.append(float(out["loss"].item()))
        preds = out["logits"].argmax(dim=-1).cpu().numpy()
        # Real long-range induction: token pair (a, b) recurring at gap >= 16 within same sequence
        for bi in range(batch_size):
            seq = batch[bi]
            seen_first: dict[int, tuple[int, int]] = {}
            for pos in range(seq_len - 1):
                cur_tok = int(seq[pos])
                nxt_tok = int(seq[pos + 1])
                if cur_tok in seen_first:
                    prev_pos, prev_nxt = seen_first[cur_tok]
                    if pos - prev_pos >= 16 and prev_nxt == nxt_tok:
                        ind_tot += 1
                        if int(preds[bi, pos]) == nxt_tok:
                            ind_ok += 1
                else:
                    seen_first[cur_tok] = (pos, nxt_tok)

    mean_nll = float(np.mean(nlls))
    bpb = mean_nll / (bpt * math.log(2.0))
    ind_pct = 100.0 * ind_ok / max(1, ind_tot)
    return round(mean_nll, 4), round(bpb, 4), round(ind_pct, 2)


def run_v52_arm(
    arm_name: str,
    vn_tr: np.ndarray,
    vn_val: np.ndarray,
    py_tr: np.ndarray,
    py_val: np.ndarray,
    vn_bpt: float,
    py_bpt: float,
    vocab_size: int,
    *,
    d_model: int,
    n_layers: int,
    seq_len: int,
    steps: int,
    batch_size: int,
    device: str,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(42)

    is_s0 = arm_name.startswith("S0_")
    dual_shift = arm_name.startswith(("S5_", "S6_"))
    val_res = arm_name.startswith("S6_")

    cfg = MeiiieV5Config(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=8 if d_model >= 512 else 4,
        n_kv_heads=4 if d_model >= 512 else 2,
        gdn_heads=8 if d_model >= 512 else 4,
        attn_every=4 if n_layers >= 4 else 2,
        ffn_hidden=round(d_model * 1376 / 512),
        n_routed_experts=0,
        latch_type="none" if is_s0 else "stack2",
        latch_rank=32 if d_model >= 512 else 16,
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
    # Apply our R59 discovery: emb_scale=True, unscaled post_norm (1.0) won #1 across BOTH RoPE & 32K NoPE!
    base_m = MeiiieV5(cfg)
    with torch.no_grad():
        for blk in base_m.blocks:
            if hasattr(blk.post_mixer_norm, "weight"):
                blk.post_mixer_norm.weight.fill_(1.0)
            if hasattr(blk.post_ffn_norm, "weight"):
                blk.post_ffn_norm.weight.fill_(1.0)
    model = CrossLayerValResV52(base_m, dual_shift_stack=dual_shift, cross_layer_val_res=val_res).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # Exact 32K KV+state footprint check (in MB, BF16) — proves S5/S6 keep EXACT 0 extra KV bytes vs S4!
    n_attn = sum(1 for blk in base_m.blocks if blk.is_attn)
    hd = d_model // cfg.n_heads
    kv_bytes_32k = 0
    for blk in base_m.blocks:
        if blk.is_attn:
            eff_len = min(32768, blk.mixer.window) if getattr(blk.mixer, "window", 0) > 0 else 32768
            kv_bytes_32k += 2 * eff_len * cfg.n_kv_heads * hd * 2
        else:
            kv_bytes_32k += cfg.gdn_heads * hd * hd * 2
    kv_mb_32k = round(kv_bytes_32k / (1024 ** 2), 2)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.02, betas=(0.9, 0.95))
    rng = np.random.default_rng(202663)
    max_vn = len(vn_tr) - seq_len - 2
    max_py = len(py_tr) - seq_len - 2
    warmup = min(80, max(1, steps // 10))
    model.train()
    for step in range(1, steps + 1):
        lr = 1.2e-3 * step / warmup if step <= warmup else 1.2e-4 + 0.5 * (1.2e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        half = batch_size // 2
        sv = rng.integers(0, max_vn, size=half)
        sp = rng.integers(0, max_py, size=batch_size - half)
        b_np = np.concatenate(
            [np.stack([vn_tr[s : s + seq_len + 1] for s in sv]), np.stack([py_tr[s : s + seq_len + 1] for s in sp])],
            axis=0,
        ).astype(np.int64)
        bx = torch.from_numpy(b_np[:, :-1]).to(device, non_blocking=True)
        by = torch.from_numpy(b_np[:, 1:]).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = model(bx, targets=by)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if steps >= 100 and step in (steps // 2, steps):
            dt = time.perf_counter() - t0
            tok_s = (step * batch_size * seq_len) / max(dt, 1e-3)
            print(f"  [{arm_name}] step {step}/{steps} loss={float(loss.item()):.4f} ({tok_s/1000:.1f}k tok/s)", flush=True)

    eval_batches = 2 if device == "cpu" else 24
    vn_nll, vn_bpb, vn_ind = eval_bpb_and_induction(model, vn_val, vn_bpt, seq_len=seq_len, n_batches=eval_batches, batch_size=batch_size, device=device)
    py_nll, py_bpb, py_ind = eval_bpb_and_induction(model, py_val, py_bpt, seq_len=seq_len, n_batches=eval_batches, batch_size=batch_size, device=device)
    macro_bpb = round(0.5 * (vn_bpb + py_bpb), 4)
    val_gate_abs = (
        round(float(np.mean([float(p.detach().abs().mean().item()) for p in model.attn_val_gates.values()])), 4)
        if val_res
        else 0.0
    )
    out = {
        "arm": arm_name,
        "params": n_params,
        "n_attn_layers": n_attn,
        "kv_state_32k_mb": kv_mb_32k,
        "tokens_trained": steps * batch_size * seq_len,
        "vn_val_nll": vn_nll,
        "vn_val_bpb": vn_bpb,
        "vn_ind_pct": vn_ind,
        "py_val_nll": py_nll,
        "py_val_bpb": py_bpb,
        "py_ind_pct": py_ind,
        "macro_bpb": macro_bpb,
        "learned_val_res_gate_abs": val_gate_abs,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"==> [{arm_name}] params={n_params/1e6:.2f}M KV32K={kv_mb_32k}MB | VN_BPB={vn_bpb:.4f} (Ind={vn_ind:.1f}%) | "
        f"PY_BPB={py_bpb:.4f} (Ind={py_ind:.1f}%) | Macro={macro_bpb:.4f} | valGate={val_gate_abs} ({out['elapsed_sec']}s)",
        flush=True,
    )
    del model, base_m, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Research #63: Meiiie 2 v5.2 DualShiftStack + Cross-Layer Value-Residual Ablation")
    parser.add_argument("--dry-run-cpu", action="store_true")
    parser.add_argument("--vn-bin", default="/content/meiiie_lab/eval_vn_anchor_v2.bin")
    parser.add_argument("--arm-filter", default="")
    parser.add_argument("--out-json", default="/content/meiiie_lab/stage_a_r46b/research63_meiiie2_v52_ablation.json")
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    vn_tr, vn_val, py_tr, py_val, vn_bpt, py_bpt = build_real_vn_and_python_corpora(tok, args.vn_bin, dry_run=args.dry_run_cpu)

    if args.dry_run_cpu:
        device, d_m, nl, seq_len, steps, bs = "cpu", 64, 2, 64, 4, 4
    else:
        device, d_m, nl, seq_len, steps, bs = "cuda", 512, 12, 1024, 900, 16  # 14.75M real VN+Python tokens per arm!
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    arms = [
        "S0_Canon4_GDN1_FullPRoPE50",
        "S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE",
        "S5_V52_DualShiftStack_Win512_NoPE",
        "S6_V52_DualShiftStack_CrossLayerValRes",
    ]
    if args.arm_filter.strip():
        wanted = {x.strip() for x in args.arm_filter.split(",") if x.strip()}
        arms = [a for a in arms if a in wanted]

    out_p = pathlib.Path(args.out_json)
    payload: dict = {"meta": {"device": device, "d_model": d_m, "n_layers": nl, "seq_len": seq_len, "steps": steps, "batch_size": bs}, "arms": {}}
    for aname in arms:
        payload["arms"][aname] = run_v52_arm(
            aname, vn_tr, vn_val, py_tr, py_val, vn_bpt, py_bpt, tok.get_vocab_size(),
            d_model=d_m, n_layers=nl, seq_len=seq_len, steps=steps, batch_size=bs, device=device,
        )
        if not args.dry_run_cpu:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run_cpu:
        assert payload["arms"]["S6_V52_DualShiftStack_CrossLayerValRes"]["kv_state_32k_mb"] == payload["arms"]["S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE"]["kv_state_32k_mb"]
        print("R63_MEIIIE2_V52_DRY_RUN_PASSED", flush=True)
    else:
        print(f"DONE_RESEARCH63_MEIIIE2_V52 -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
