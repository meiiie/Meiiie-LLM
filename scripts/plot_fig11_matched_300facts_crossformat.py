"""Generate 300-DPI Figure 2 for Paper 2 (Matched-Budget 300-Fact Causal Audit & Cross-Format Discovery).
Reads directly from `paper/results/research55_paper2_matched_300facts.json` (100% live A100-80GB data).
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
DATA_JSON = REPO / "paper" / "results" / "research55_paper2_matched_300facts.json"
OUT_REPO = REPO / "paper" / "figures" / "fig11_matched_300facts_crossformat_causal.png"
OUT_ART = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe\fig11_matched_300facts_crossformat_causal.png"
)


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    regs = d["regimes"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle(
        "Matched-Budget 300-Fact Causal Audit on Real 1B Base (12L r=16, 1,800 Steps, 216,000 Supervised Tokens, 0% Replay)",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )

    order = [
        ("C0_LoRA_12L_r16_Repeat3x", "C0 LoRA\n12L r=16\n(Repeat 3x)"),
        ("C1_AlphaEdit_WithCacheC_12L", "C1 AlphaEdit\n+ cache_c\n(Repeat 3x)"),
        ("C2_SpectralRidge_1View_Repeat3x", "C2 Ridge\n1-View\n(Repeat 3x)"),
        ("C3_SpectralRidge_MultiView3x", "C3 Ridge\nMulti-View\n(3 Decl.)"),
        ("C4_SpectralRidge_CrossFormat3x", "C4 Ridge\nCross-Format\n(2 Decl + 1 Q&A)"),
    ]

    x = np.arange(len(order))
    w = 0.255
    ex = [regs[k]["exact_pct"] for k, _ in order]
    p1 = [regs[k]["unseen_p1_pct"] for k, _ in order]
    p2 = [regs[k]["unseen_p2_pct"] for k, _ in order]

    b1 = ax1.bar(x - w, ex, width=w, label="Exact Prompt Recall (300)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    b2 = ax1.bar(x, p1, width=w, label="Unseen Narrative Paraphrase P1 (300)", color="#10b981", edgecolor="#065f46", linewidth=0.7)
    b3 = ax1.bar(x + w, p2, width=w, label="Unseen Q&A Format Shift P2 (300)", color="#f59e0b", edgecolor="#92400e", linewidth=0.7)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.3:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.5,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#0f172a",
                )

    ax1.annotate(
        "Causal diversity gain (matched tokens):\n+48.3 pp P1 (McNemar p = 3.25e-35)",
        xy=(3.0, 66.8),
        xytext=(-0.36, 46.0),
        fontsize=7.7,
        fontweight="bold",
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor="#10b981"),
        arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.annotate(
        "Cross-format breakthrough:\nP2: 4.0% -> 59.7% (p = 4.54e-49)\nP1: +9.7 pp higher too (p = 0.0025)",
        xy=(4.25, 62.5),
        xytext=(2.30, 108.5),
        fontsize=7.6,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fffbeb", edgecolor="#f59e0b"),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )

    ax1.set_title("(A) Recall & Generalization at Identical Step/Token Budget")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax1.set_ylabel("Greedy Exact-Match Accuracy (%)")
    ax1.set_ylim(0, 130)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.7)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # Panel B: Usability (Mean of P1 & P2) vs Collateral Unseen VN Prose Drift dOld
    colors = ["#dc2626", "#d97706", "#2563eb", "#059669", "#7c3aed"]
    markers = ["X", "s", "D", "o", "*"]
    specs_b = [
        ("C0 LoRA 12L r=16", (0.128, 13.5)),
        ("C1 AlphaEdit + cache_c", (0.068, 4.0)),
        ("C2 Ridge Repeat3x", (0.068, 22.0)),
        ("C3 Ridge MultiView3x", (0.068, 43.0)),
        ("C4 Ridge CrossFormat3x", (0.068, 68.0)),
    ]

    for (k, _), col, mk, (sn, xy_txt) in zip(order, colors, markers, specs_b, strict=True):
        r = regs[k]
        usability = 0.5 * (r["unseen_p1_pct"] + r["unseen_p2_pct"])
        d_old = r["d_old_nats"]
        sz = 230 if mk == "*" else 95
        ax2.scatter([d_old], [usability], c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.8, zorder=5)
        ax2.annotate(
            f"{sn}\nMean(P1,P2)={usability:.1f}% | dOld={d_old:+.4f}",
            xy=(d_old, usability),
            xytext=xy_txt,
            fontsize=7.3,
            fontweight="bold",
            color=col,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=col, alpha=0.92, lw=0.8),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
        )

    ax2.axvline(0.020, color="#64748b", linestyle=":", linewidth=1.0)
    ax2.text(0.024, 80.5, "0.020 low-drift line", fontsize=7.4, color="#475569", style="italic")
    ax2.set_title("(B) Usability vs. Unseen Prose Drift Pareto")
    ax2.set_xlabel("Unseen VN Prose Loss Drift dOld (nats, lower = safer)")
    ax2.set_ylabel("Mean Unseen Usability: (P1 + P2) / 2 (%)")
    ax2.set_xlim(-0.008, 0.300)
    ax2.set_ylim(-5, 86)
    ax2.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=300)
    shutil.copy2(OUT_REPO, OUT_ART)
    print("SAVED_FIG11:", OUT_REPO, OUT_REPO.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
