"""Generate publication-grade 300-DPI Figure 9 for Papers 1 & 2 (100% live-computed, zero hardcoded numbers):
  - Panel A: VN-Unified-32k (True 2-Phase Complete-BiWord) vs Legacy VN-BPE-32k (real held-out B/tok)
  - Panel B: LOSRA Theorem 1 exact analytical perturbation envelope s/(1+lam*s)^2 <= 1/(4*lam)
  - Panel C: Controlled Typicality-Bias A/B Pareto Frontier live-computed via `meiiie.losra`
"""
from __future__ import annotations

import json
import pathlib
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meiiie.losra import LOSRALinear

OUT_PNG = ROOT / "paper" / "figures" / "fig9_vn_unified_32k_and_losra_proof.png"
ARTIFACT_PNG = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe"
    r"\fig9_vn_unified_32k_and_losra_proof.png"
)
AUDIT_JSON = ROOT / "assets" / "tokenizers" / "vn-unified-32768-v5" / "tokenizer_audit_report.json"


def compute_live_losra_pareto() -> list[tuple[str, float, float]]:
    """Run the exact controlled Typicality-Bias A/B from tests/test_losra.py to get 100% reproducible live values."""
    import torch.nn.functional as F

    torch.manual_seed(42)
    d = 64
    q, _ = torch.linalg.qr(torch.randn(d, d))
    x_lit = torch.randn(512, 24) @ q[:24, :]
    x_prag = (torch.randn(512, 40) @ q[24:, :]) + 0.35 * (torch.randn(512, 24) @ q[:24, :])

    w_base = nn.Linear(d, d, bias=False)
    with torch.no_grad():
        y_lit_target = w_base(x_lit).clone()
        p_orth = q[24:, :].T @ q[24:, :]
        p_lit_sub = q[:24, :].T @ q[:24, :]
        delta_prag = (p_orth @ (torch.randn(d, 12) * 0.35)) @ (torch.randn(12, d) * 0.35)
        delta_bias = (p_lit_sub @ (torch.randn(d, 6) * 0.40)) @ (torch.randn(6, d) * 0.40)
        y_prag_true = w_base(x_prag) + (x_prag @ delta_prag)
        y_prag_biased = y_prag_true + (x_prag @ delta_bias) + 0.30 * torch.randn_like(y_prag_true)

    def _run(mode: str, lam: float) -> tuple[float, float]:
        torch.manual_seed(7)
        base = nn.Linear(d, d, bias=False)
        base.load_state_dict(w_base.state_dict())
        base.weight.requires_grad_(False)
        arm = LOSRALinear(base, rank=16, alpha=32.0, lam=(lam if mode == "fwd" else 0.0))
        p_mat = None
        if lam > 0.0:
            arm.calibrate_literary_projector(x_lit, lam=lam)
            if mode == "delta":
                p_mat = arm.P_lit.clone()
                arm.P_lit.copy_(torch.eye(d))
        opt = torch.optim.AdamW([arm.A.weight, arm.B.weight], lr=2e-2)
        for _ in range(250):
            a_prev = arm.A.weight.detach().clone()
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(arm(x_prag), y_prag_biased)
            loss.backward()
            opt.step()
            if mode == "delta" and p_mat is not None:
                with torch.no_grad():
                    delta_a = arm.A.weight.data - a_prev
                    arm.A.weight.data.copy_(a_prev + delta_a @ p_mat)
        arm.fold_into_base_()
        with torch.no_grad():
            prag_mse = float(F.mse_loss(base(x_prag), y_prag_true).item())
            lit_drift = float(F.mse_loss(base(x_lit), y_lit_target).item())
        return prag_mse, lit_drift

    return [
        ("Standard LoRA (lam=0)", *_run("fwd", 0.0)),
        ("LOSRA DeltaProj (lam=50)", *_run("delta", 50.0)),
        ("LOSRA DeltaProj (lam=200)", *_run("delta", 200.0)),
        ("LOSRA DeltaProj (lam=500)", *_run("delta", 500.0)),
        ("LOSRA Fwd (lam=500)", *_run("fwd", 500.0)),
    ]


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    bench = audit["benchmarks_vs_vn_bpe_32k_v2"]
    pareto = compute_live_losra_pareto()
    for name, pmse, ldrift in pareto:
        print(f"  LIVE PARETO | {name:28s}: prag_MSE={pmse:.5f} | lit_drift={ldrift:.8f}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # ---------------- Panel A: Tokenizer Compression ----------------
    ax = axes[0]
    dom_keys = [
        ("heldout_vn_general_1.16MB", "VN General\n(1.16 MB)"),
        ("heldout_vn_literature_80works", "VN Literature\n(80 Works)"),
        ("unseen_gauntlet30_dialogue", "VN Dialogue\n(Unseen-30)"),
        ("vn_slang_chat", "VN Slang\nChat"),
        ("heldout_python_stdlib", "Python\nStdlib"),
    ]
    labels = [lbl for _, lbl in dom_keys]
    v4_vals = [bench[k]["v4_bytes_per_tok"] for k, _ in dom_keys]
    v5_vals = [bench[k]["v5_bytes_per_tok"] for k, _ in dom_keys]
    sav_vals = [bench[k]["token_savings_pct"] for k, _ in dom_keys]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v4_vals, width=w, color="#94A3B8", label="Legacy VN-BPE-32k (v4)")
    b2 = ax.bar(x + w / 2, v5_vals, width=w, color="#0F766E", label="VN-Unified-32k (v5 BiWord)")

    for rect, val, sav in zip(b2, v5_vals, sav_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.10,
            f"{val:.2f}\n({sav:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#0F766E",
        )
    for rect, val in zip(b1, v4_vals):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + 0.08,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#475569",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Bytes per Token (Higher = Better)")
    ax.set_ylim(0, 7.25)
    ax.set_title("(A) VN-Unified-32k vs Legacy (0 Domain Tags)")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=7.6)

    # ---------------- Panel B: Theorem 1 Analytical Envelope ----------------
    ax = axes[1]
    s = np.logspace(-3.5, 1.5, 400)
    ax.loglog(s, s, color="#DC2626", linestyle="--", linewidth=2.0, label="Standard LoRA (lam=0): f(s)=s")
    for lam, col in [(50.0, "#D97706"), (200.0, "#2563EB"), (500.0, "#0F766E")]:
        env = s / ((1.0 + lam * s) ** 2)
        peak = 1.0 / (4.0 * lam)
        ax.loglog(s, env, color=col, linewidth=2.1, label=f"LOSRA lam={int(lam)} (max={peak:.4f})")
        ax.axhline(peak, color=col, linestyle=":", linewidth=1.0, alpha=0.65)

    ax.set_xlabel("Normalized Literary Eigenvalue s_i")
    ax.set_ylabel("Spectral Leak s_i / (1 + lam * s_i)^2")
    ax.set_ylim(1e-6, 30.0)
    ax.set_title("(B) Theorem 1 Uniform Literary Bound 1/(4*lam)")
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, fontsize=7.7)

    # ---------------- Panel C: Live-Computed Typicality-Bias Pareto Frontier ----------------
    ax = axes[2]
    styles = [
        ("Standard LoRA\n(lam=0)", "#DC2626", "o", (-64, -22)),
        ("DeltaProj (lam=50)", "#D97706", "s", (10, 5)),
        ("DeltaProj (lam=200)", "#2563EB", "s", (10, -2)),
        ("DeltaProj (lam=500)", "#7C3AED", "s", (10, -11)),
        ("LOSRA Fwd\n(lam=500)", "#0F766E", "*", (11, -3)),
    ]
    xs_p = [p[1] for p in pareto]
    ys_p = [max(p[2], 1e-8) for p in pareto]
    ax.plot(xs_p, ys_p, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.65, zorder=2)

    for (_, pmse, ldrift), (lbl, col, mk, offset) in zip(pareto, styles):
        sz = 200 if mk == "*" else 82
        ax.scatter([pmse], [max(ldrift, 1e-8)], c=col, marker=mk, s=sz, zorder=5, edgecolors="#0F172A", linewidths=0.7)
        ax.annotate(
            lbl,
            xy=(pmse, max(ldrift, 1e-8)),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if mk == "*" else "normal",
            color=col,
        )

    std_p, std_l = pareto[0][1], pareto[0][2]
    fwd_p, fwd_l = pareto[-1][1], pareto[-1][2]
    prag_gain = std_p / max(fwd_p, 1e-12)
    lit_gain = std_l / max(fwd_l, 1e-12)

    ax.set_yscale("log")
    ax.set_xlim(-0.02, max(xs_p) * 1.18)
    ax.set_ylim(min(ys_p) * 0.25, max(ys_p) * 6.0)
    ax.set_xlabel("Pragmatic Error (True MSE, Lower = Better)")
    ax.set_ylabel("Pure Literary Drift (Log MSE, Lower = Better)")
    ax.set_title(f"(C) Typicality-Bias A/B ({prag_gain:.1f}x Better, {lit_gain/1e6:.2f}M x Safer)")
    ax.text(
        0.52,
        0.16,
        f"Bottom-Left = Ideal\nLOSRA Fwd (lam=500):\n{prag_gain:.1f}x lower Prag MSE\n{lit_gain/1e6:.2f}M x lower Lit Drift",
        transform=ax.transAxes,
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F0FDFA", "edgecolor": "#0F766E", "alpha": 0.96},
        color="#0F172A",
    )

    fig.suptitle(
        "Meiiie 2 (v5) Foundations: True BiWord VN-Unified-32k Tokenizer & LOSRA Literary-Orthogonal Alignment",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="#FFFFFF")
    shutil.copy2(OUT_PNG, ARTIFACT_PNG)
    print(f"SAVED POLISHED 300-DPI FIG 9 -> {OUT_PNG} & {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
