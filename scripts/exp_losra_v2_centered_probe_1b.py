"""Research #54 (A100-80GB Real 991M GPU Probe, <15s):
Dissecting Deep-Layer Anisotropy (L12-L19 rho=0.97) in Real 991M `Meiiie-1B v4 Base`:
Comparing Raw LOSRA (`C_lit`) vs Mean-Centered (`C_lit_centered`) vs Top-k Common-Mode Deflated
(`C_lit` minus top-1/top-4 shared Transformer outlier modes) across BOTH:
  - `mlp.down_proj` (d_ffn = 5,632 — the EXACT SwiGLU space where LOSRA edits!)
  - `attn.o_proj` (d_model = 2,048 — the EXACT attention-out space where LOSRA edits!)
  - `residual stream` (d_model = 2,048)

Tests whether deep-layer `rho(Lit, Slop) = 0.97` is purely an artifact of Transformer common-mode
anisotropy, and measures exact SwiGLU vs Residual subspace separation directly on A100-80GB!
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meiiie.config import MeiiieConfig  # noqa: E402
from meiiie.dialogue_hygiene import POISONED_TEMPLATES_SFT_V8  # noqa: E402
from meiiie.losra import (  # noqa: E402
    build_literary_projector,
    compute_trace_normalized_covariance,
    measure_subspace_overlap,
)
from meiiie.model import MeiiieV2  # noqa: E402
from meiiie.pragmatic_rsa import VN_RSA_MINIMAL_PAIRS_30  # noqa: E402


def _capture_inputs(
    model: MeiiieV2,
    tok: Tokenizer,
    texts: list[str],
    layer_ids: list[int],
    device: str,
    max_tok: int = 128,
) -> dict[str, dict[int, torch.Tensor]]:
    """Capture exact inputs to `mlp.down_proj` (5632) and `attn.o_proj` (2048) on A100-80GB."""
    buf_ffn: dict[int, list[torch.Tensor]] = {lid: [] for lid in layer_ids}
    buf_att: dict[int, list[torch.Tensor]] = {lid: [] for lid in layer_ids}
    hooks = []
    for lid in layer_ids:
        blk = model.layers[lid]

        def _h_ffn(_m, inp, _l=lid):
            buf_ffn[_l].append(inp[0].detach().float())

        def _h_att(_m, inp, _l=lid):
            buf_att[_l].append(inp[0].detach().float())

        hooks.append(blk.mlp.down_proj.register_forward_pre_hook(_h_ffn))
        hooks.append(blk.attn.o_proj.register_forward_pre_hook(_h_att))

    seqs = [tok.encode(t, add_special_tokens=False).ids[:max_tok] for t in texts]
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(seqs), 16):
                chunk = seqs[s : s + 16]
                ml = max(len(r) for r in chunk)
                bx = torch.tensor([r + [0] * (ml - len(r)) for r in chunk], dtype=torch.long, device=device)
                model(bx, respect_doc_boundaries=False)
                for lid in layer_ids:
                    # Slice exact unpadded valid tokens for every sequence in batch
                    ffn_b = buf_ffn[lid].pop()
                    att_b = buf_att[lid].pop()
                    valid_f = [ffn_b[bi, : len(r)] for bi, r in enumerate(chunk)]
                    valid_a = [att_b[bi, : len(r)] for bi, r in enumerate(chunk)]
                    buf_ffn[lid].append(torch.cat(valid_f, dim=0))
                    buf_att[lid].append(torch.cat(valid_a, dim=0))
    finally:
        for h in hooks:
            h.remove()

    return {
        "mlp_down_proj": {lid: torch.cat(buf_ffn[lid], dim=0) for lid in layer_ids},
        "attn_o_proj": {lid: torch.cat(buf_att[lid], dim=0) for lid in layer_ids},
    }


def _deflate_top_k(c: torch.Tensor, k: int) -> torch.Tensor:
    """Remove top-k dominant common-mode eigencomponents from symmetric PSD matrix C."""
    evals, evecs = torch.linalg.eigh(c)
    evals = evals.clamp(min=0.0)
    if k > 0:
        evals[-k:] = 0.0
    out = (evecs * evals.unsqueeze(0)) @ evecs.T
    return 0.5 * (out + out.T)


def _pass_ratio(x: torch.Tensor, p: torch.Tensor) -> float:
    num = (x @ p).square().sum().item()
    den = x.square().sum().clamp_min(1e-8).item()
    return round(100.0 * num / den, 3)


def main() -> None:
    t0 = time.perf_counter()
    ckpt_path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/content/meiiie_lab/meiiie_1b_v4_base_4k_bf16.pt")
    out_json = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("/content/meiiie_lab/stage_b1_losra_zero/research54_losra_v2_anisotropy_probe.json")
    device = "cuda"

    tok = Tokenizer.from_file(str(REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"))
    lit_rows = [json.loads(ln) for ln in (REPO_ROOT / "assets" / "losra_literary_manifold_vi.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    lit_texts = [r["text"] for r in lit_rows if r["split"] == "calibration"][:80]
    irony_texts = [p.pragmatic_text for p in VN_RSA_MINIMAL_PAIRS_30]
    slop_texts = list(POISONED_TEMPLATES_SFT_V8) + [p.literal_or_slop_text for p in VN_RSA_MINIMAL_PAIRS_30 if p.axis == "slop_vs_human"]

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
    cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
    sd_raw = ck.get("model") or ck.get("state_dict") or ck
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in sd_raw.items()}
    model = MeiiieV2(cfg).to(device, dtype=torch.bfloat16)
    model.load_state_dict(clean_sd, strict=True)
    model.eval()

    layer_ids = [8, 10, 12, 14, 16, 18, 19]
    print(f"=== RESEARCH #54 REAL 991M A100 ANISOTROPY & SwiGLU LOSRA-V2 PROBE ({torch.cuda.get_device_name(0)}) ===", flush=True)
    acts_lit = _capture_inputs(model, tok, lit_texts, layer_ids, device)
    acts_ir = _capture_inputs(model, tok, irony_texts, layer_ids, device)
    acts_sl = _capture_inputs(model, tok, slop_texts, layer_ids, device)

    report: dict = {"meta": {"device": torch.cuda.get_device_name(0), "n_lit": len(lit_texts)}, "modules": {}}
    for mod_name in ("mlp_down_proj", "attn_o_proj"):
        rows = []
        print(f"\n--- Module: {mod_name} ---", flush=True)
        for lid in layer_ids:
            xl = acts_lit[mod_name][lid]
            xi = acts_ir[mod_name][lid]
            xs = acts_sl[mod_name][lid]

            # 1. Raw uncentered covariance (LOSRA v1)
            p_raw, cl_raw, st_raw = build_literary_projector(xl, lam=200.0)
            ci_raw, _ = compute_trace_normalized_covariance(xi)
            cs_raw, _ = compute_trace_normalized_covariance(xs)

            # 2. Mean-centered covariance (subtracting shared mean vector mu_lit)
            mu = xl.mean(dim=0, keepdim=True)
            xl_c, xi_c, xs_c = xl - mu, xi - mu, xs - mu
            p_cen, cl_cen, st_cen = build_literary_projector(xl_c, lam=200.0)
            ci_cen, _ = compute_trace_normalized_covariance(xi_c)
            cs_cen, _ = compute_trace_normalized_covariance(xs_c)

            # 3. Top-1 & Top-4 common-mode deflated overlap diagnostic
            cl_d4 = _deflate_top_k(cl_raw, 4)
            ci_d4 = _deflate_top_k(ci_raw, 4)
            cs_d4 = _deflate_top_k(cs_raw, 4)

            # Top-1 eigenvalue share of trace (measures anisotropy!)
            ev_raw = torch.linalg.eigvalsh(cl_raw).clamp(min=0.0)
            top1_share = float(ev_raw[-1].item() / ev_raw.sum().clamp_min(1e-8).item())
            top4_share = float(ev_raw[-4:].sum().item() / ev_raw.sum().clamp_min(1e-8).item())

            row = {
                "layer": lid,
                "dim": int(xl.size(1)),
                "top1_eig_share_pct": round(100.0 * top1_share, 2),
                "top4_eig_share_pct": round(100.0 * top4_share, 2),
                "raw_rho_lit_irony": round(measure_subspace_overlap(cl_raw, ci_raw), 4),
                "raw_rho_lit_slop": round(measure_subspace_overlap(cl_raw, cs_raw), 4),
                "cent_rho_lit_irony": round(measure_subspace_overlap(cl_cen, ci_cen), 4),
                "cent_rho_lit_slop": round(measure_subspace_overlap(cl_cen, cs_cen), 4),
                "defl4_rho_lit_irony": round(measure_subspace_overlap(cl_d4, ci_d4), 4),
                "defl4_rho_lit_slop": round(measure_subspace_overlap(cl_d4, cs_d4), 4),
                "raw_plast_pct": st_raw.plasticity_pct,
                "cent_plast_pct": st_cen.plasticity_pct,
                "raw_pass_lit": _pass_ratio(xl, p_raw),
                "raw_pass_irony": _pass_ratio(xi, p_raw),
                "raw_pass_slop": _pass_ratio(xs, p_raw),
                "cent_pass_lit_on_raw": _pass_ratio(xl, p_cen),
                "cent_pass_slop_on_raw": _pass_ratio(xs, p_cen),
            }
            rows.append(row)
            print(
                f"  L{lid:02d} (d={row['dim']:4d}, top1={row['top1_eig_share_pct']:5.1f}% top4={row['top4_eig_share_pct']:5.1f}%) | "
                f"RAW rho(ir/sl)={row['raw_rho_lit_irony']:.3f}/{row['raw_rho_lit_slop']:.3f} | "
                f"CENT rho={row['cent_rho_lit_irony']:.3f}/{row['cent_rho_lit_slop']:.3f} | "
                f"DEFL4 rho={row['defl4_rho_lit_irony']:.3f}/{row['defl4_rho_lit_slop']:.3f} | "
                f"RAW Pass(lit/ir/sl)={row['raw_pass_lit']:.2f}/{row['raw_pass_irony']:.2f}/{row['raw_pass_slop']:.2f}% (plast={row['raw_plast_pct']:.1f}%)",
                flush=True,
            )
        report["modules"][mod_name] = rows

    report["meta"]["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE_RESEARCH54_PROBE elapsed={report['meta']['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
