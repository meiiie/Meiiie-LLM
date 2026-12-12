"""Generate publication-grade 300-DPI Figure 10 directly from LIVE real-991M results
(`runs/meiiie2_frontier_v6/research53_vn_rsa_1b_latent_geometry.json`):
  - Panel A: Layer-by-Layer VN-RSA-30 Minimal-Pair Pragmatic Separation (Anchor Span vs Full Seq)
             comparing REAL 991M `Meiiie-1B v4 Base` vs `Meiiie Ngo 1.2 (Post-SFT/SimPO)` vs 50.0% Surface Regex!
  - Panel B: Real-1B Subspace Overlap across Layers 0..19: rho(C_lit, C_irony) vs rho(C_lit, C_slop)
             (testing whether living Vietnamese wit lives closer to Literary Soul than robotic slop!).
  - Panel C: Real-1B LOSRA Spectral Filter Pass-Through Energy E[||P_lit h||^2]/E[||h||^2] at lam=200
             across Pure Literature, Playful Irony, and Robotic sft_v8 Slop!
"""
from __future__ import annotations

import json
import pathlib
import shutil

import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "runs" / "meiiie2_frontier_v6" / "research53_vn_rsa_1b_latent_geometry.json"
OUT_PNG = ROOT / "paper" / "figures" / "fig10_vn_rsa_1b_latent_pragmatics.png"
ARTIFACT_PNG = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe"
    r"\fig10_vn_rsa_1b_latent_pragmatics.png"
)


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    base = d["meiiie_1b_v4_base"]
    fin = d["meiiie_ngo_1_2_final"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------- Panel A: Layer-by-Layer VN-RSA-30 Minimal-Pair LOPO Accuracy ----------------
    ax = axes[0]
    layers = [r["layer"] for r in base["layer_probes"]]
    b_last = [r["last_token"]["lopo_pair_acc_pct"] for r in base["layer_probes"]]
    f_last = [r["last_token"]["lopo_pair_acc_pct"] for r in fin["layer_probes"]]
    b_reg_anc = [r["per_axis"]["register_flip"]["anchor_lopo_acc"] for r in base["layer_probes"]]
    b_anc = [r["anchor_span"]["lopo_pair_acc_pct"] for r in base["layer_probes"]]

    ax.axhline(50.0, color="#DC2626", linestyle=":", linewidth=1.8, label="Any Surface Regex (Exact 50.0%)")
    ax.axvline(4, color="#94A3B8", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.plot(layers, b_last, color="#0F766E", linewidth=2.3, marker="o", markersize=4.0, label="Base Full Readout (Peak 100.0%)")
    ax.plot(layers, f_last, color="#2563EB", linewidth=1.8, linestyle="--", marker="s", markersize=3.5, label="Ngo 1.2 Post-SFT (Peak 100.0%)")
    ax.plot(layers, b_reg_anc, color="#D97706", linewidth=2.0, marker="^", markersize=4.2, label='Base "Lay cu" Anchor (100% L04-L19)')
    ax.plot(layers, b_anc, color="#9333EA", linewidth=1.6, linestyle=":", marker="v", markersize=3.5, label="Base All-30 Anchor (Peak 76.7%)")

    ax.annotate(
        "L04 Phase Jump\n100% Register Flip",
        xy=(4, 100.0),
        xytext=(5.2, 82.0),
        fontsize=7.3,
        fontweight="bold",
        color="#B45309",
        arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.0},
    )

    ax.set_xlabel("Transformer Layer (Real 991M Meiiie-1B v4)")
    ax.set_ylabel("LOPO Minimal-Pair Accuracy (%)")
    ax.set_ylim(10, 108)
    ax.set_xticks(layers[::2])
    ax.set_title("(A) VN-RSA-30: Identical Words, Opposite Intent")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=6.9)

    # ---------------- Panel B: Real-1B Subspace Overlap rho(C_lit, .) ----------------
    ax = axes[1]
    gb = base["losra_real_1b_geometry"]
    gf = fin["losra_real_1b_geometry"]
    gl = [r["layer"] for r in gb]
    rho_li = [r["rho_lit_vs_irony"] for r in gb]
    rho_ls = [r["rho_lit_vs_slop"] for r in gb]
    rho_ls_fin = [r["rho_lit_vs_slop"] for r in gf]

    ax.plot(gl, rho_li, color="#0F766E", linewidth=2.3, marker="o", markersize=4.8, label="Base: rho(Pure Lit, Playful Irony)")
    ax.plot(gl, rho_ls, color="#DC2626", linewidth=2.2, linestyle="--", marker="s", markersize=4.4, label="Base: rho(Pure Lit, Robotic Slop)")
    ax.plot(gl, rho_ls_fin, color="#9333EA", linewidth=1.7, linestyle=":", marker="d", markersize=4.0, label="Ngo 1.2: rho(Lit, Slop) [Drifts Up]")
    ax.fill_between(gl, rho_ls, rho_li, where=[a >= b for a, b in zip(rho_li, rho_ls, strict=True)], color="#CCFBF1", alpha=0.5)

    ax.annotate(
        "L04-L10: Irony > Slop\n(+0.077 to +0.087)",
        xy=(4, 0.9495),
        xytext=(0.15, 0.965),
        fontsize=7.2,
        fontweight="bold",
        color="#0F766E",
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.0},
    )

    ax.set_xlabel("Transformer Layer (Real 991M Weights)")
    ax.set_ylabel("Normalized Subspace Overlap rho")
    ax.set_ylim(0.46, 1.07)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 19])
    ax.set_title("(B) Real-1B Geometry: Lit-Irony vs Lit-Slop")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=7.1)

    # ---------------- Panel C: Real-1B LOSRA Spectral Pass-Through Energy @ lam=200 ----------------
    ax = axes[2]
    p_lit = [r["pass_energy_pct_lit"] for r in gb]
    p_ir = [r["pass_energy_pct_irony"] for r in gb]
    p_sl = [r["pass_energy_pct_slop"] for r in gb]

    ax.plot(gl, p_sl, color="#DC2626", linewidth=2.3, marker="s", markersize=4.6, label="Robotic sft_v8 Slop (More Editable)")
    ax.plot(gl, p_ir, color="#2563EB", linewidth=2.0, linestyle="--", marker="^", markersize=4.5, label="Living Vietnamese Irony")
    ax.plot(gl, p_lit, color="#0F766E", linewidth=2.3, marker="o", markersize=4.6, label="Pure Vietnamese Lit (99.93% Shielded)")

    ax.annotate(
        "L14: Slop 3.35%\n(42x Pure Lit)",
        xy=(14, 3.35),
        xytext=(9.0, 4.55),
        fontsize=7.3,
        fontweight="bold",
        color="#DC2626",
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.0},
    )

    ax.set_xlabel("Transformer Layer (Meiiie-1B v4 Base)")
    ax.set_ylabel("Energy Passing P_lit @ lam=200 (%)")
    ax.set_ylim(-0.2, 6.9)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16, 19])
    ax.set_title("(C) Real-1B LOSRA Shielding vs Slop Editability")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=7.1)

    fig.suptitle(
        "Research #53 (Real 991M Meiiie-1B v4 Weights): Contextual Pragmatic Irony & Empirical LOSRA Subspace Separation",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="#FFFFFF")
    shutil.copy2(OUT_PNG, ARTIFACT_PNG)
    print(f"SAVED 300-DPI FIG 10 -> {OUT_PNG} & {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
