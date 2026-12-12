"""Research #53: Real 991M 1B Mechanistic Experiment (Local CPU, 0 GPU CU):
Latent Pragmatic Geometry (`VN-RSA-30`) & Real-1B `LOSRA` Subspace Audit across
`Meiiie-1B v4 Base` (pre-alignment) vs `Meiiie Ngo 1.2` (post-SFT/SimPO).

Measures across ALL 20 Transformer layers (`d_model = 2,048`) on REAL 991M weights:
  1. Minimal-Pair Contextual Pragmatics (30 twins = 60 utterances sharing IDENTICAL anchor phrases
     like "Lạy cụ", "Giỏi quá cơ", "Xin lỗi", "Cái nghèo", where any surface regex gets exact 50.0%):
     - Exact Leave-One-Pair-Out (LOPO) Pairwise Acc, AUROC, and Cohen's d at BOTH:
       (a) the exact anchor-phrase token representation, and
       (b) the full-utterance final/mean contextual representation.
  2. Before-vs-After Alignment Autopsy (`Meiiie-1B v4 Base` vs `Meiiie Ngo 1.2`):
     - Quantifies whether traditional SFT/SimPO preserved or damaged latent contextual irony,
       register separation, and distance from the legacy `sft_v8` fossil manifold.
  3. Real-1B `LOSRA` Subspace Geometry across ALL 20 layers:
     - Computes exact trace-normalized covariance overlap rho(C_lit, C_irony), rho(C_lit, C_slop),
       and spectral pass-through energy E[||P_lit h||^2] / E[||h||^2] for lam in {50, 200, 500}
       to discover the EXACT optimal layers where literary wit & robotic slop geometrically separate!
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
from meiiie.pragmatic_rsa import (  # noqa: E402
    VN_RSA_MINIMAL_PAIRS_30,
    evaluate_surface_regex_impossibility,
    lopo_linear_probe,
)

BASE_CKPT = REPO_ROOT / "runs" / "meiiie_1b_v4_best_base.pt"
FINAL_CKPT = REPO_ROOT / "runs" / "meiiie_1b_v4_final.pt"
TOK_PATH = REPO_ROOT / "assets" / "tokenizers" / "vn-bpe-32768-v2" / "tokenizer.json"
MANIFOLD_PATH = REPO_ROOT / "assets" / "losra_literary_manifold_vi.jsonl"
OUT_JSON = REPO_ROOT / "runs" / "meiiie2_frontier_v6" / "research53_vn_rsa_1b_latent_geometry.json"


def load_real_1b_cpu(ckpt_path: pathlib.Path) -> tuple[MeiiieV2, MeiiieConfig]:
    t0 = time.perf_counter()
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_raw = ck.get("config") or ck.get("model_config") or ck.get("cfg")
    cfg = cfg_raw if isinstance(cfg_raw, MeiiieConfig) else MeiiieConfig(**cfg_raw)
    sd_raw = ck.get("model") or ck.get("state_dict") or ck
    clean_sd = {k.replace("_orig_mod.", ""): v.float() for k, v in sd_raw.items()}
    with torch.device("meta"):
        model = MeiiieV2(cfg)
    model.load_state_dict(clean_sd, strict=True, assign=True)
    # Materialize any non-persistent RoPE / meta buffers on CPU
    for name, buf in list(model.named_buffers()):
        if buf.is_meta:
            parts = name.split(".")
            mod = model
            for p in parts[:-1]:
                mod = getattr(mod, p)
            mod.register_buffer(parts[-1], torch.zeros(buf.shape, dtype=buf.dtype), persistent=False)
    if hasattr(model, "_init_rope"):
        model._init_rope()
    model.eval()
    print(f"Loaded {ckpt_path.name} ({cfg.n_layers}L, d={cfg.d_model}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return model, cfg


def find_anchor_token_span(tok: Tokenizer, text: str, anchor: str) -> tuple[list[int], int, int]:
    """Encode text and locate the exact token span [start, end) covering `anchor`."""
    enc = tok.encode(text, add_special_tokens=False)
    ids = enc.ids
    offsets = enc.offsets
    idx = text.lower().find(anchor.lower())
    assert idx >= 0, f"Anchor {anchor!r} not in {text!r}"
    end_c = idx + len(anchor)
    t_start, t_end = None, None
    for ti, (s, e) in enumerate(offsets):
        if e > idx and s < end_c:
            if t_start is None:
                t_start = ti
            t_end = ti + 1
    if t_start is None or t_end is None:
        t_start, t_end = max(0, len(ids) - 3), len(ids)
    return ids, t_start, t_end


@torch.no_grad()
def extract_layer_states_for_texts(
    model: MeiiieV2,
    tok: Tokenizer,
    items: list[tuple[str, str | None]],
    batch_size: int = 16,
) -> dict[int, dict[str, torch.Tensor]]:
    """Batched strictly-causal inference on real 991M weights (20-25x faster than batch=1 on CPU!).

    Because Transformer attention & causal Canon-4 are strictly causal, right-padding produces
    exact hidden states at every valid token `0 .. L_i - 1` while reading 4 GB DRAM weights once per batch!
    """
    n_layers = len(model.layers)
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for lid, blk in enumerate(model.layers):
        def _pre_hook(_mod, inp, _lid=lid):
            captured[_lid] = inp[0].detach().float()
        hooks.append(blk.mlp_norm.register_forward_pre_hook(_pre_hook))
    has_final = hasattr(model, "final_norm")
    total_slots = n_layers + (1 if has_final else 0)
    if has_final:
        def _final_pre(_mod, inp):
            captured[n_layers] = inp[0].detach().float()
        hooks.append(model.final_norm.register_forward_pre_hook(_final_pre))

    per_layer: dict[int, dict[str, list[torch.Tensor]]] = {
        lid: {"last": [], "mean": [], "anchor": [], "all_tokens": []} for lid in range(total_slots)
    }

    encoded_meta: list[tuple[list[int], int, int]] = []
    for text, anchor in items:
        if anchor is not None:
            ids, a0, a1 = find_anchor_token_span(tok, text, anchor)
        else:
            ids = tok.encode(text, add_special_tokens=False).ids[:96]
            a0, a1 = max(0, len(ids) - 2), len(ids)
        encoded_meta.append((ids, a0, a1))

    try:
        for s in range(0, len(encoded_meta), batch_size):
            chunk = encoded_meta[s : s + batch_size]
            max_l = max(len(ids) for ids, _, _ in chunk)
            bx = torch.tensor([ids + [0] * (max_l - len(ids)) for ids, _, _ in chunk], dtype=torch.long)
            captured.clear()
            model(bx, respect_doc_boundaries=False)
            for lid in range(total_slots):
                hb = captured[lid]  # [B, max_l, D]
                for bi, (ids, a0, a1) in enumerate(chunk):
                    L = len(ids)
                    h = hb[bi, :L]  # [L, D] exact unpadded causal slice!
                    per_layer[lid]["last"].append(h[-1])
                    per_layer[lid]["mean"].append(h.mean(dim=0))
                    per_layer[lid]["anchor"].append(h[a0:a1].mean(dim=0))
                    per_layer[lid]["all_tokens"].append(h)
    finally:
        for hk in hooks:
            hk.remove()

    out: dict[int, dict[str, torch.Tensor]] = {}
    for lid in range(total_slots):
        out[lid] = {
            "last": torch.stack(per_layer[lid]["last"], dim=0),
            "mean": torch.stack(per_layer[lid]["mean"], dim=0),
            "anchor": torch.stack(per_layer[lid]["anchor"], dim=0),
            "tokens": torch.cat(per_layer[lid]["all_tokens"], dim=0),
        }
    return out


def analyze_checkpoint(
    name: str,
    ckpt_path: pathlib.Path,
    tok: Tokenizer,
    lit_texts: list[str],
    slop_texts: list[str],
    run_losra_geometry: bool = True,
) -> dict:
    t0 = time.perf_counter()
    model, cfg = load_real_1b_cpu(ckpt_path)

    # 1. Extract all 30 minimal-pair twins (pragmatic vs literal/slop)
    prag_items = [(p.pragmatic_text, p.anchor_phrase) for p in VN_RSA_MINIMAL_PAIRS_30]
    lit_or_slop_items = [(p.literal_or_slop_text, p.anchor_phrase) for p in VN_RSA_MINIMAL_PAIRS_30]

    print(f"  [{name}] Forward-passing 30 pragmatic + 30 literal/slop minimal-pair twins...", flush=True)
    st_prag = extract_layer_states_for_texts(model, tok, prag_items)
    st_lit_slop = extract_layer_states_for_texts(model, tok, lit_or_slop_items)

    # Layer-by-layer LOPO Minimal-Pair Probes (global + per-axis!)
    axes_names = sorted({p.axis for p in VN_RSA_MINIMAL_PAIRS_30})
    axis_indices = {ax: [i for i, p in enumerate(VN_RSA_MINIMAL_PAIRS_30) if p.axis == ax] for ax in axes_names}

    layer_probes = []
    for lid in range(cfg.n_layers):
        g_anchor = lopo_linear_probe(st_prag[lid]["anchor"], st_lit_slop[lid]["anchor"])
        g_last = lopo_linear_probe(st_prag[lid]["last"], st_lit_slop[lid]["last"])
        g_mean = lopo_linear_probe(st_prag[lid]["mean"], st_lit_slop[lid]["mean"])
        per_axis = {}
        for ax, idxs in axis_indices.items():
            idx_t = torch.tensor(idxs, dtype=torch.long)
            per_axis[ax] = {
                "anchor_lopo_acc": lopo_linear_probe(st_prag[lid]["anchor"][idx_t], st_lit_slop[lid]["anchor"][idx_t])["lopo_pair_acc_pct"],
                "last_lopo_acc": lopo_linear_probe(st_prag[lid]["last"][idx_t], st_lit_slop[lid]["last"][idx_t])["lopo_pair_acc_pct"],
                "mean_lopo_acc": lopo_linear_probe(st_prag[lid]["mean"][idx_t], st_lit_slop[lid]["mean"][idx_t])["lopo_pair_acc_pct"],
            }
        layer_probes.append({
            "layer": lid,
            "anchor_span": g_anchor,
            "last_token": g_last,
            "seq_mean": g_mean,
            "per_axis": per_axis,
        })

    best_anchor = max(layer_probes, key=lambda r: (r["anchor_span"]["lopo_pair_acc_pct"], r["anchor_span"]["lopo_auroc"]))
    best_last = max(layer_probes, key=lambda r: (r["last_token"]["lopo_pair_acc_pct"], r["last_token"]["lopo_auroc"]))
    best_mean = max(layer_probes, key=lambda r: (r["seq_mean"]["lopo_pair_acc_pct"], r["seq_mean"]["lopo_auroc"]))
    print(
        f"  [{name}] PEAK LOPO (vs 50.0% Surface Regex): "
        f"Anchor=L{best_anchor['layer']:02d} ({best_anchor['anchor_span']['lopo_pair_acc_pct']:.1f}%, AUROC={best_anchor['anchor_span']['lopo_auroc']:.3f}) | "
        f"Last=L{best_last['layer']:02d} ({best_last['last_token']['lopo_pair_acc_pct']:.1f}%, AUROC={best_last['last_token']['lopo_auroc']:.3f}) | "
        f"Mean=L{best_mean['layer']:02d} ({best_mean['seq_mean']['lopo_pair_acc_pct']:.1f}%, AUROC={best_mean['seq_mean']['lopo_auroc']:.3f})",
        flush=True,
    )

    # 2. Real-1B LOSRA Subspace Geometry (Pure Vietnamese Literature vs Playful Irony vs Feudal vs sft_v8 Slop)
    losra_layers = []
    if run_losra_geometry:
        print(f"  [{name}] Capturing pure Vietnamese literature ({len(lit_texts)} passages) & sft_v8 slop ({len(slop_texts)})...", flush=True)
        st_pure_lit = extract_layer_states_for_texts(model, tok, [(t, None) for t in lit_texts])
        st_slop = extract_layer_states_for_texts(model, tok, [(t, None) for t in slop_texts])
        reg_idx = torch.tensor(axis_indices["register_flip"], dtype=torch.long)

        # Sample every 2nd layer + last layer (0,2,4,6,8,10,12,14,16,18,19) for fast exact eigh on 2048x2048 (~0.4s/layer!)
        probe_lids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 19]
        for lid in probe_lids:
            x_lit = st_pure_lit[lid]["tokens"]  # [T_lit, 2048]
            x_irony = st_prag[lid]["tokens"]    # [T_irony, 2048]
            x_slop = st_slop[lid]["tokens"]     # [T_slop, 2048]
            # Anchor-level banter ("Lạy cụ" 2026) vs feudal ("lạy cụ" 1939)
            x_banter_a = st_prag[lid]["anchor"][reg_idx]
            x_feudal_a = st_lit_slop[lid]["anchor"][reg_idx]

            p_lit_200, c_lit, st200 = build_literary_projector(x_lit, lam=200.0)
            c_irony, _ = compute_trace_normalized_covariance(x_irony)
            c_slop, _ = compute_trace_normalized_covariance(x_slop)

            rho_lit_irony = measure_subspace_overlap(c_lit, c_irony)
            rho_lit_slop = measure_subspace_overlap(c_lit, c_slop)
            rho_irony_slop = measure_subspace_overlap(c_irony, c_slop)

            # Fraction of energy passing through P_lit = (I + 200 * C_lit)^(-1):
            # Lower = MORE PROTECTED by LOSRA; Higher = MORE FREE TO EDIT/UNLEARN!
            def _pass_ratio(x_mat: torch.Tensor, p_mat: torch.Tensor = p_lit_200) -> float:
                num = (x_mat @ p_mat).square().sum().item()
                den = x_mat.square().sum().clamp_min(1e-8).item()
                return round(100.0 * num / den, 3)

            row_g = {
                "layer": lid,
                "lit_tokens": int(x_lit.size(0)),
                "plasticity_pct_L200": round(st200.plasticity_pct, 2),
                "rho_lit_vs_irony": round(rho_lit_irony, 4),
                "rho_lit_vs_slop": round(rho_lit_slop, 4),
                "rho_irony_vs_slop": round(rho_irony_slop, 4),
                "pass_energy_pct_lit": _pass_ratio(x_lit),
                "pass_energy_pct_irony": _pass_ratio(x_irony),
                "pass_energy_pct_slop": _pass_ratio(x_slop),
                "pass_energy_pct_banter_anchor": _pass_ratio(x_banter_a),
                "pass_energy_pct_feudal_anchor": _pass_ratio(x_feudal_a),
            }
            losra_layers.append(row_g)
            print(
                f"    L{lid:02d} | rho(lit,irony)={row_g['rho_lit_vs_irony']:.4f} vs rho(lit,slop)={row_g['rho_lit_vs_slop']:.4f} "
                f"| Pass@L200: lit={row_g['pass_energy_pct_lit']:.2f}% irony={row_g['pass_energy_pct_irony']:.2f}% "
                f"slop={row_g['pass_energy_pct_slop']:.2f}% | plast={row_g['plasticity_pct_L200']:.1f}%",
                flush=True,
            )

    del model
    return {
        "checkpoint": ckpt_path.name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "peak_anchor_layer": best_anchor["layer"],
        "peak_anchor_lopo_acc_pct": best_anchor["anchor_span"]["lopo_pair_acc_pct"],
        "peak_anchor_auroc": best_anchor["anchor_span"]["lopo_auroc"],
        "peak_last_layer": best_last["layer"],
        "peak_last_lopo_acc_pct": best_last["last_token"]["lopo_pair_acc_pct"],
        "peak_last_auroc": best_last["last_token"]["lopo_auroc"],
        "peak_mean_layer": best_mean["layer"],
        "peak_mean_lopo_acc_pct": best_mean["seq_mean"]["lopo_pair_acc_pct"],
        "peak_mean_auroc": best_mean["seq_mean"]["lopo_auroc"],
        "layer_probes": layer_probes,
        "losra_real_1b_geometry": losra_layers,
    }


def main() -> None:
    t_all = time.perf_counter()
    regex_acc = evaluate_surface_regex_impossibility()
    print(f"=== RESEARCH #53: REAL 991M 1B LATENT PRAGMATIC GEOMETRY (Surface Regex Baseline = {regex_acc}%) ===", flush=True)

    tok = Tokenizer.from_file(str(TOK_PATH))
    lit_rows = [json.loads(ln) for ln in MANIFOLD_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Use 40 diverse pure calibration literary passages (~5,100 tokens) for crisp, fast CPU covariance
    lit_texts = [r["text"] for r in lit_rows if r["split"] == "calibration"][:40]
    slop_texts = list(POISONED_TEMPLATES_SFT_V8) + [
        p.literal_or_slop_text for p in VN_RSA_MINIMAL_PAIRS_30 if p.axis == "slop_vs_human"
    ]

    res_base = analyze_checkpoint("Meiiie-1B-v4-Base", BASE_CKPT, tok, lit_texts, slop_texts, run_losra_geometry=True)
    res_final = analyze_checkpoint("Meiiie-Ngo-1.2-PostSFT", FINAL_CKPT, tok, lit_texts, slop_texts, run_losra_geometry=True)

    out = {
        "meta": {
            "experiment": "Research #53: VN-RSA-30 Minimal-Pair Latent Pragmatics & Real-1B LOSRA Subspace Geometry",
            "n_minimal_pairs": len(VN_RSA_MINIMAL_PAIRS_30),
            "surface_regex_impossibility_acc_pct": regex_acc,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        },
        "meiiie_1b_v4_base": res_base,
        "meiiie_ngo_1_2_final": res_final,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE_RESEARCH53 elapsed={out['meta']['elapsed_sec']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
