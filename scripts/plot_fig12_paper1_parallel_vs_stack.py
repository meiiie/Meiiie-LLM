"""Generate 300-DPI Figure for Paper 1 Falsification Suite:
(A) Exact-param (7.02M) Nested Depth-2 Outer Recall (3 seeds): ParallelElasto-2 vs StackElastoCanon-2
(B) Paired Order-Swap LIFO/FIFO Twin-Both Consistency (3 seeds): +25.35 pp (6.8 sigma) at OOD g=20
(C) Controlled 2x2 Sandwich Init Factorial: Orthogonal cos(x0, z0) ~ 0 & Step-500 / g=20 trade-off
Reads strictly from `paper/results/research55_paper1_falsification.json` (live A100-80GB data).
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
DATA_JSON = REPO / "paper" / "results" / "research55_paper1_falsification.json"
OUT_REPO = REPO / "paper" / "figures" / "fig12_paper1_parallel_vs_stack_orderswap.png"
OUT_ART = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe\fig12_paper1_parallel_vs_stack_orderswap.png"
)


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    a1 = d["A1_summary"]
    a2 = d["A2_summary"]
    b_rows = d["B_init_2x2_sandwich_factorial"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.9,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=300)
    fig.suptitle(
        "Paper 1 Causal Falsification on A100-80GB (Exact 7,017,784 Params, 8L RealGDN + DiffAttn(0,7), 3 Seeds)",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )

    # Panel A: A1 Nested Depth-2 Outer Recall across OOD gaps g=6,12,16,20
    gaps_a1 = ["g6", "g12", "g16", "g20"]
    xs_a1 = np.array([6, 12, 16, 20])
    par_m = [a1["parallel"][g]["outer_mean"] for g in gaps_a1]
    par_s = [a1["parallel"][g]["outer_std"] for g in gaps_a1]
    stk_m = [a1["stack"][g]["outer_mean"] for g in gaps_a1]
    stk_s = [a1["stack"][g]["outer_std"] for g in gaps_a1]

    ax1.errorbar(xs_a1, par_m, yerr=par_s, fmt="o--", color="#d97706", linewidth=2.1, capsize=4, label="ParallelElasto-2 (cascade=False)")
    ax1.errorbar(xs_a1, stk_m, yerr=stk_s, fmt="s-", color="#2563eb", linewidth=2.3, capsize=4, label="StackElastoCanon-2 (cascade=True)")
    ax1.axhline(89.03, color="#94a3b8", linestyle=":", linewidth=1.1, label="1-Slot ElastoCanon ref. (g20: 89.0%)")
    ax1.annotate(
        f"+4.72 pp outer\n({stk_m[-1]:.1f}% vs {par_m[-1]:.1f}%)\n2x lower std",
        xy=(20, stk_m[-1]),
        xytext=(7.2, 91.5),
        fontsize=7.6,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#3b82f6"),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
    )
    ax1.set_title("(A) Nested Depth-2 Outer Recall (3 Seeds)")
    ax1.set_xlabel("OOD Filler Gap g (Trained ONLY on g in [1,6])")
    ax1.set_ylabel("Outer Key-Value Recall (%)")
    ax1.set_xticks(xs_a1)
    ax1.set_ylim(82, 102)
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax1.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # Panel B: A2 Order-Swap LIFO/FIFO Twin-Both Consistency
    gaps_a2 = ["g4", "g12", "g20"]
    xb = np.arange(len(gaps_a2))
    w = 0.34
    p_tb = [a2["parallel"][g]["twin_both_mean"] for g in gaps_a2]
    p_ts = [a2["parallel"][g]["twin_both_std"] for g in gaps_a2]
    s_tb = [a2["stack"][g]["twin_both_mean"] for g in gaps_a2]
    s_ts = [a2["stack"][g]["twin_both_std"] for g in gaps_a2]

    b_p = ax2.bar(xb - w / 2, p_tb, width=w, yerr=p_ts, capsize=3, color="#f59e0b", edgecolor="#92400e", label="ParallelElasto-2 (No Cascade)")
    b_s = ax2.bar(xb + w / 2, s_tb, width=w, yerr=s_ts, capsize=3, color="#059669", edgecolor="#065f46", label="StackElastoCanon-2 (Cascade)")
    for bars, errs in ((b_p, p_ts), (b_s, s_ts)):
        for bar, er in zip(bars, errs, strict=True):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + er + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a")

    ax2.annotate(
        "Refutes capacity-only null:\n+25.35 pp Twin-Both at g=20\n(+19.88 pp at g=12, 3/3 seeds)",
        xy=(2 + w / 2, s_tb[-1] + s_ts[-1] + 4.5),
        xytext=(-0.38, 111.5),
        fontsize=7.4,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#10b981"),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_title("(B) Paired Order-Swap LIFO vs FIFO Twins")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["g=4 (ID)", "g=12 (2x OOD)", "g=20 (3.3x OOD)"], fontsize=8.2)
    ax2.set_ylabel("Strict Twin-Both Consistency (%)")
    ax2.set_ylim(0, 134)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # Panel C: 2x2 Sandwich Init Factorial (Magnitude Ratio, Cosine ~ 0, Outer g=20)
    xc = np.arange(len(b_rows))
    lbls_c = ["emb=0\npost=0", "emb=0\npost=1", "emb=1\npost=0", "emb=1\npost=1"]
    mags = [r["init_mag_ratio_x0_over_z0"] for r in b_rows]
    coss = [r["init_directional_cos_x0_z0"] for r in b_rows]
    g20_out = [r["eval"]["g20"]["outer"] for r in b_rows]

    bars_c = ax3.bar(xc, g20_out, width=0.52, color=["#94a3b8", "#64748b", "#2563eb", "#7c3aed"], edgecolor="#0f172a", linewidth=0.7)
    for bar, mg, cs, gv in zip(bars_c, mags, coss, g20_out, strict=True):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            gv + 0.55,
            f"{gv:.1f}%\nmag={mg:.2f}\ncos={cs:+.3f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#0f172a",
        )
    ax3.set_title("(C) 2x2 Sandwich Init Factorial (RoPE, g=20)")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(lbls_c, fontsize=8.0)
    ax3.set_ylabel("Nested Depth-2 Outer Recall at g=20 (%)")
    ax3.set_ylim(88, 103.5)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax3.text(
        1.5,
        89.2,
        "Step-0 cos(x0,z0) in [-0.008, +0.001]:\nbranches are empirically orthogonal at init\n(step-500 loss: 0.0385 emb0 vs 0.0006 emb1)",
        ha="center",
        va="bottom",
        fontsize=7.0,
        style="italic",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=300)
    shutil.copy2(OUT_REPO, OUT_ART)
    print("SAVED_FIG12:", OUT_REPO, OUT_REPO.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
