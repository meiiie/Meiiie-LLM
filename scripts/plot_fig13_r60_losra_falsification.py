"""Generate 300-DPI Figure 13 for Research #60 (Feynman Self-Falsification of LOSRA on Real 1B Base).
Proves anisotropic literary-manifold projection beats Isotropic Matched-Trace (14.1x lower dLit),
Iso-Spectral Random-Basis (140x lower dLit), and Standard LoRA (12.1x lower dLit even at LARGER ||Delta W||_F!).
"""
from __future__ import annotations

import json
import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(r"d:\Meiiie")
DATA_JSON = REPO / "paper" / "results" / "research60_losra_isotropic_falsification_merged.json"
OUT_REPO = REPO / "paper" / "figures" / "fig13_r60_losra_isotropic_falsification.png"
OUT_ART = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe\fig13_r60_losra_isotropic_falsification.png"
)


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    arms = d["arms"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Research #60: Feynman Self-Falsification of LOSRA on Real 1B Base (0% Regex, 0% Prose Replay, 12L r=32)",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )

    order = [
        ("M0_StdLoRA_BaseLR", "M0 StdLoRA\n(P = I,\n||dW||=72.6)", "#dc2626"),
        ("M1_Isotropic_MatchedTrace_L50", "M1 Isotropic\n(0.635*I,\n||dW||=60.0)", "#d97706"),
        ("M2_RandomBasis_IsoSpectrum_L50", "M2 RandomBasis\n(Q P_lit Q^T,\n||dW||=55.3)", "#64748b"),
        ("M3_LOSRA_Raw_L50", "M3 LOSRA Raw\n(P_lit L50,\n||dW||=65.1)", "#059669"),
        ("M4_LOSRA_TraceNorm_PureAniso_L50", "M4 LOSRA Norm\n(tr=1.0 PureAniso,\n||dW||=81.6)", "#2563eb"),
    ]

    x = np.arange(len(order))
    dlit_milli = [arms[k]["delta_lit_80works"] * 1000.0 for k, _, _ in order]
    cols = [c for _, _, c in order]

    bars = ax1.bar(x, dlit_milli, width=0.56, color=cols, edgecolor="#0f172a", linewidth=0.75)
    ax1.set_yscale("log")
    for bar, val, (k, _, _) in zip(bars, dlit_milli, order, strict=True):
        acc_l = arms[k]["heldout_logic_exact_pct"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.18,
            f"+{val:.2f}e-3\nLogic {acc_l:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.annotate(
        "Refutes LR-shrink illusion:\n14.1x LOWER dLit vs M1 Isotropic\n(despite LARGER ||dW||=65.1 vs 60.0!)\n140x LOWER vs M2 RandomBasis",
        xy=(3.0, dlit_milli[3] * 1.1),
        xytext=(0.15, 0.85),
        fontsize=7.5,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor="#10b981"),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )
    ax1.set_title("(A) 80-Work Literary Damage dLit (x10^-3 nats, Log Scale, Lower = Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.6)
    ax1.set_ylabel("Held-Out 80-Work Literary Loss Drift dLit (x10^-3 nats)")
    ax1.set_ylim(0.5, 950)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.65)

    # Panel B: Hard Task Pareto Efficiency = (Hard Logic + Code NLL Drop) / dLit
    effs = [arms[k]["pareto_gain_per_dlit"] for k, _, _ in order]
    bars2 = ax2.bar(x, effs, width=0.56, color=cols, edgecolor="#0f172a", linewidth=0.75)
    for bar, val in zip(bars2, effs, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 28.0,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
        )
    ax2.annotate(
        "M4 Pure-Aniso (tr=1.0):\nLARGEST ||dW||=81.6 & #1 Logic 60.9%\nyet 12.1x higher efficiency than StdLoRA!",
        xy=(4.0, effs[4] + 15.0),
        xytext=(0.12, 1080.0),
        fontsize=7.4,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#eff6ff", edgecolor="#3b82f6"),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_title("(B) Hard-Skill Gain per Unit Literary Drift (Higher = Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["M0\nStdLoRA", "M1\nIsotropic", "M2\nRandBasis", "M3\nLOSRA L50", "M4\nLOSRA Norm"], fontsize=8.0)
    ax2.set_ylabel("Pareto Efficiency: (Hard NLL Drop) / dLit")
    ax2.set_ylim(0, 1520)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.65)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=300)
    shutil.copy2(OUT_REPO, OUT_ART)
    print("SAVED_FIG13:", OUT_REPO, OUT_REPO.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
