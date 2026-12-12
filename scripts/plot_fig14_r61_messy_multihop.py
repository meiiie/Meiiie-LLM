"""Generate 300-DPI Figure 14 for Paper 2 (R61 Non-Synthetic Messy Real-World Facts & Cross-Cycle 2-Hop Composition).
Reads strictly from `paper/results/research61_messy_multihop_merged.json` (live A100-80GB data).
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
DATA_JSON = REPO / "paper" / "results" / "research61_messy_multihop_merged.json"
OUT_REPO = REPO / "paper" / "figures" / "fig14_r61_messy_multihop.png"
OUT_ART = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe\fig14_r61_messy_multihop.png"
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Non-Synthetic Reality Check on 1B Base: 60 Messy Real-Style Facts + 20 Cross-Cycle 2-Hop Chains (0% Replay)",
        fontsize=11.1,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )

    order = [
        ("H0_LoRA_12L_r16", "H0 LoRA 12L r=16\n(dOld = +0.5550)", "#dc2626"),
        ("H1_AlphaEdit_WithCacheC_12L", "H1 AlphaEdit + cache_c\n(dOld = +0.0394)", "#d97706"),
        ("H2_SpectralRidge_CrossFormat_12L", "H2 Spectral-Ridge CF\n(dOld = +0.0372)", "#059669"),
    ]

    metrics = [
        ("all60_exact_pct", "All 60\nExact"),
        ("all60_unseen_p1_pct", "All 60\nUnseen P1"),
        ("all60_unseen_p2_pct", "All 60\nUnseen P2"),
        ("messy20_unseen_p1_pct", "Messy 20\nUnseen P1"),
    ]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, (ak, lbl, col) in enumerate(order):
        vals = [arms[ak][mk] for mk, _ in metrics]
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor="#0f172a", linewidth=0.7, label=lbl)
        for b, v in zip(bars, vals, strict=True):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f172a")

    ax1.set_title("(A) Heterogeneous Real-Style Facts (Dates, Units, Numbers, 0% Shared Boilerplate)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ml for _, ml in metrics], fontsize=8.4)
    ax1.set_ylabel("Greedy Recall Accuracy (%)")
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # Panel B: Cross-Cycle 2-Hop (A->B in Cycles 0..3, B->C in Cycles 6..9, Test A->C Zero-Shot!)
    m2 = [("multihop20_direct_zero_shot_pct", "Direct 1-Step\n(A -> C without bridge)"), ("multihop20_cot_2hop_end2end_pct", "2-Step CoT\n(A -> B, then B -> C)")]
    x2 = np.arange(len(m2))
    for idx, (ak, lbl, col) in enumerate(order):
        vals = [arms[ak][mk] for mk, _ in m2]
        bars = ax2.bar(x2 + (idx - 1) * w, vals, width=w, color=col, edgecolor="#0f172a", linewidth=0.7, label=lbl.split("\n")[0])
        for b, v in zip(bars, vals, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax2.annotate(
        "Honest limit: direct 1-step\n2-hop stays low (5-30%),\nwhile 2-step CoT reaches\n100% (20/20) under Ridge!",
        xy=(1.25, 100.0),
        xytext=(-0.38, 66.0),
        fontsize=7.5,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#10b981"),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_title("(B) Cross-Cycle 2-Hop Composition (6 Cycles Apart)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([ml for _, ml in m2], fontsize=8.3)
    ax2.set_ylabel("End-to-End 2-Hop Accuracy (%)")
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=300)
    shutil.copy2(OUT_REPO, OUT_ART)
    print("SAVED_FIG14:", OUT_REPO, OUT_REPO.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
