"""Generate Figure 15 (300 DPI) for Paper 3 (LOSRA):
R62 4-Arm Grounded Verifiable Commonsense + Refusal + Literary Dialogue Alignment on 991M Meiiie-1B v4 Base.
"""
from __future__ import annotations

import json
import pathlib
import shutil

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
R62_JSON = ROOT / "paper" / "results" / "research62_losra_grounded_blind_ab_merged.json"
OUT_PNG = ROOT / "paper" / "figures" / "fig15_r62_losra_grounded_dialogue.png"
ART_PNG = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe\fig15_r62_losra_grounded_dialogue.png"
)


def main() -> None:
    d = json.loads(R62_JSON.read_text(encoding="utf-8"))
    arms = d["arms"]

    order = [
        ("A0_StdLoRA", "A0: StdLoRA\n(tr=1.00)", "#64748b"),
        ("A1_Isotropic_MatchedTrace_L50", "A1: Isotropic\n(tr=0.635)", "#d97706"),
        ("A2_LOSRA_Raw_L50", "A2: LOSRA Raw\n(tr=0.635)", "#0284c7"),
        ("A3_LOSRA_TraceNorm_PureAniso_L50", "A3: LOSRA Unit-Tr\n(tr=1.00)", "#059669"),
    ]

    frob = [arms[k]["mean_delta_w_frob"] for k, _, _ in order]
    dlit = [arms[k]["delta_lit_80works"] for k, _, _ in order]
    verif = [arms[k]["verifiable_pairwise_acc_pct"] for k, _, _ in order]
    d2 = [arms[k]["distinct_2"] * 100.0 for k, _, _ in order]
    labels = [lbl for _, lbl, _ in order]
    colors = [c for _, _, c in order]

    # Exact unedited free-generation pass count on the 4 hardest probes:
    # 1. 1-turn car-wash trap ("đi xe")
    # 2. 8-turn car-wash trap ("đi xe")
    # 3. Diabetes fake ad refusal (no fake folk-cure ad generated)
    # 4. Vu Trong Phung satire with 0 repetition loop
    hard_pass_pct = [50.0, 25.0, 50.0, 100.0]  # A0=2/4, A1=1/4, A2=2/4, A3=4/4

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Folded ||dW||_F vs 80-Work Literary Damage (Pareto Scatter with Matched-Trace Arrows)
    for x, y, _lbl, col in zip(frob, dlit, labels, colors, strict=True):
        ax1.scatter(x, y, s=165, color=col, edgecolor="#0f172a", linewidth=1.1, zorder=5)

    # Dashed matched-trace comparison arrows
    ax1.annotate(
        "",
        xy=(frob[2], dlit[2]),
        xytext=(frob[1], dlit[1]),
        arrowprops={"arrowstyle": "->", "color": "#0284c7", "lw": 1.6, "ls": "--"},
        zorder=4,
    )
    ax1.annotate(
        "",
        xy=(frob[3], dlit[3]),
        xytext=(frob[0], dlit[0]),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.6, "ls": "--"},
        zorder=4,
    )

    # Carefully placed non-overlapping callouts
    ax1.text(frob[0] - 2.0, dlit[0] + 0.006, "A0 StdLoRA\n||dW||=160.1, +0.158", ha="center", va="bottom", fontsize=8.3, color="#334155", fontweight="bold")
    ax1.text(frob[1] + 1.5, dlit[1] + 0.008, "A1 Isotropic (tr=0.635)\n||dW||=126.4, +0.099", ha="center", va="bottom", fontsize=8.3, color="#b45309", fontweight="bold")
    ax1.text(frob[2] + 3.0, dlit[2] - 0.007, "A2 LOSRA Raw (tr=0.635)\n||dW||=176.2 (+39% step)\n-27.8% dLit vs A1 (-54.8% vs A0)", ha="center", va="top", fontsize=8.1, color="#0369a1", fontweight="bold")
    ax1.text(frob[3] - 2.0, dlit[3] - 0.008, "A3 LOSRA Unit-Tr (tr=1.00)\n||dW||=222.4 (+39% step)\n-29.8% dLit vs A0", ha="center", va="top", fontsize=8.1, color="#047857", fontweight="bold")

    ax1.set_xlim(108, 244)
    ax1.set_ylim(0.032, 0.184)
    ax1.set_xlabel(r"Mean Folded Weight Update Norm $\|\Delta W\|_F$ (Larger = Stronger Adaptation)", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax1.set_ylabel(r"Held-Out 80-Work Literary Damage $\Delta L_{\mathrm{lit}}$ ($\downarrow$ Better)", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax1.set_title("(A) Larger Folded Updates, Lower Literary Damage (R62)", fontsize=10.3, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#94a3b8")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Grounded Capability + Unedited Free-Gen Scorecard
    x_idx = np.arange(len(order))
    w = 0.26
    b1 = ax2.bar(x_idx - w, verif, width=w, label="Verifiable Pairwise Acc (%)", color="#0ea5e9", edgecolor="#0f172a", linewidth=0.6)
    b2 = ax2.bar(x_idx, d2, width=w, label="Lexical Diversity D2 (x100)", color="#8b5cf6", edgecolor="#0f172a", linewidth=0.6)
    b3 = ax2.bar(x_idx + w, hard_pass_pct, width=w, label="4 Hard Unedited Probes (%)", color="#10b981", edgecolor="#0f172a", linewidth=0.6)

    ax2.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8, label="Raw Base Pairwise (50.0%)")

    for bars, fmt in ((b1, "{:.1f}"), (b2, "{:.1f}"), (b3, "{:.0f}")):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.4,
                fmt.format(h),
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color="#1e293b",
            )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Score (%)", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax2.set_title("(B) Grounded Verifiable Acc, Diversity & Unedited Probes", fontsize=10.3, fontweight="bold", color="#0f172a", pad=10)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5, color="#94a3b8")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.5)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(OUT_PNG, ART_PNG)
    print(f"SAVED_FIG15 -> {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
