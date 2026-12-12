"""LOSRA: Literary-Orthogonal Spectral-Ridge Alignment ("Căn Chỉnh Trực Giao Bảo Toàn Linh Hồn").

Resolves the Alignment-Soul Paradox (RLHF Mode Collapse vs Pragmatic Intelligence) via
data-dependent continuous Tikhonov projection onto the complement of the Base model's
high-entropy literary & cultural voice manifold C_lit:

    P_lit = (I + lam * C_tilde_lit)^(-1),    C_tilde_lit = C_lit / (tr(C_lit) / d)
    y(h)  = W h + s * (B A)(P_lit h)

Theorem 1 (Exact Literary-Manifold First-Order Invariance):
    For any alignment matrix M = s * B A (across SFT, Unlearning, SimPO, or On-Policy RL),
    because sup_{s >= 0} s / (1 + lam * s)^2 = 1 / (4 * lam) (attained at s = 1 / lam),
    the expected squared perturbation on the protected literary distribution satisfies:
        E_{h ~ D_lit}[ || (M P_lit) h ||_2^2 ] <= (v_scale / (4 * lam)) * ||M||_F^2,
    universally for EVERY positive semidefinite covariance C_lit, while preserving full
    plasticity along orthogonal pragmatic/conversational directions and folding into W
    with exact zero algebraic error and 0 extra inference parameters!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LiterarySubspaceStats:
    """Telemetry describing the spectral geometry of a layer's literary projector."""

    d_in: int
    lam: float
    v_scale: float
    effective_locked_dims: float
    plasticity_pct: float
    theorem1_coeff: float  # exact v_scale / (4 * lam)


def compute_trace_normalized_covariance(x_samples: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Compute C = (X^T X) / N and trace scale v_scale = tr(C) / d_in in FP32."""
    X = x_samples.detach().float().reshape(-1, x_samples.size(-1))
    if X.size(0) == 0:
        raise ValueError("x_samples must contain at least 1 activation row")
    d = X.size(1)
    C = (X.T @ X) / float(X.size(0))
    C = 0.5 * (C + C.T)
    v_scale = float(torch.trace(C).item()) / float(d)
    if v_scale <= 1e-12:
        raise ValueError("Activation covariance has near-zero trace; cannot build literary projector")
    return C, v_scale


def build_literary_projector(
    x_lit_samples: torch.Tensor,
    *,
    lam: float = 200.0,
) -> tuple[torch.Tensor, torch.Tensor, LiterarySubspaceStats]:
    """Build continuous Tikhonov literary complement projector P_lit = (I + lam * C_tilde)^(-1).

    Returns `(P_lit, C_raw, stats)` all in FP32 on the device of `x_lit_samples`.
    """
    if lam < 0.0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    C_raw, v_scale = compute_trace_normalized_covariance(x_lit_samples)
    d = C_raw.size(0)
    C_tilde = C_raw / v_scale
    eigvals, eigvecs = torch.linalg.eigh(C_tilde)
    eigvals = eigvals.clamp(min=0.0)
    damp = 1.0 / (1.0 + float(lam) * eigvals)
    P_lit = (eigvecs * damp.unsqueeze(0)) @ eigvecs.T
    P_lit = 0.5 * (P_lit + P_lit.T)

    plast = float(damp.mean().item())
    locked = float(d) * (1.0 - plast)
    coeff = (v_scale / (4.0 * float(lam))) if lam > 0.0 else float("inf")
    stats = LiterarySubspaceStats(
        d_in=d,
        lam=float(lam),
        v_scale=v_scale,
        effective_locked_dims=round(locked, 2),
        plasticity_pct=round(100.0 * plast, 2),
        theorem1_coeff=coeff,
    )
    return P_lit, C_raw, stats


def measure_subspace_overlap(c_a: torch.Tensor, c_b: torch.Tensor) -> float:
    """Compute Frobenius cosine overlap rho(C_a, C_b) in [0, 1] between two activation manifolds.

    Small overlap between `C_lit` (Vietnamese literary soul) and `C_slop` (robotic fossils)
    implies fossil unlearning inside P_lit can amputate slop with minimal literary collateral!
    """
    a = c_a.detach().float()
    b = c_b.detach().float()
    denom = float(a.norm().item() * b.norm().item())
    if denom <= 1e-12:
        return 0.0
    return float(torch.sum(a * b).item() / denom)


class LOSRALinear(nn.Module):
    """Literary-Orthogonal Spectral-Ridge Alignment LoRA wrapper over any `nn.Linear`.

    Forward computes:
        out = base(x) + scale * B(A(x @ P_lit))
    and folds with exact zero error via `fold_into_base_()` so inference has 0 extra params!
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 32,
        alpha: float = 64.0,
        lam: float = 200.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be > 0")
        self.base = base
        self.d_in = base.in_features
        self.d_out = base.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lam = float(lam)

        self.A = nn.Linear(self.d_in, rank, bias=False)
        self.B = nn.Linear(rank, self.d_out, bias=False)
        self.reset_lora()

        # Default P_lit = I (exact Standard LoRA until calibrated on literary activations)
        self.register_buffer("P_lit", torch.eye(self.d_in, dtype=torch.float32))
        self.last_stats: LiterarySubspaceStats | None = None
        self.capture_buf: list[torch.Tensor] | None = None
        self.capture_max_rows: int = 0

    def reset_lora(self) -> None:
        nn.init.normal_(self.A.weight, std=0.02)
        nn.init.zeros_(self.B.weight)

    @torch.no_grad()
    def calibrate_literary_projector(self, x_lit_samples: torch.Tensor, *, lam: float | None = None) -> tuple[torch.Tensor, LiterarySubspaceStats]:
        use_lam = self.lam if lam is None else float(lam)
        self.lam = use_lam
        P_lit, C_raw, stats = build_literary_projector(x_lit_samples.to(self.P_lit.device), lam=use_lam)
        self.P_lit.copy_(P_lit.to(dtype=torch.float32, device=self.P_lit.device))
        self.last_stats = stats
        return C_raw, stats

    def effective_delta_weight(self) -> torch.Tensor:
        """Return exact projected delta matrix Delta_W = (scale * B @ A) @ P_lit in FP32."""
        M = self.scale * (self.B.weight.float() @ self.A.weight.float())
        return M @ self.P_lit.float()

    def unprojected_matrix_norm_sq(self) -> float:
        """Return ||M||_F^2 = ||scale * B @ A||_F^2 for Theorem-1 bound verification."""
        M = self.scale * (self.B.weight.detach().float() @ self.A.weight.detach().float())
        return float(M.square().sum().item())

    @torch.no_grad()
    def verify_theorem1_on_samples(self, x_lit_samples: torch.Tensor) -> dict[str, float]:
        """Empirically verify Theorem 1: E[||Delta_W h||_2^2] <= (v_scale / (4*lam)) * ||M||_F^2."""
        if self.last_stats is None:
            raise RuntimeError("Call calibrate_literary_projector() before verifying Theorem 1")
        X = x_lit_samples.detach().float().reshape(-1, self.d_in).to(self.P_lit.device)
        dW = self.effective_delta_weight()
        pert = (X @ dW.T).square().sum(dim=-1).mean().item()
        bound = self.last_stats.theorem1_coeff * self.unprojected_matrix_norm_sq()
        return {
            "empirical_perturbation": float(pert),
            "theorem1_upper_bound": float(bound),
            "ratio": float(pert / max(1e-18, bound)) if math.isfinite(bound) else 0.0,
        }

    @torch.no_grad()
    def project_step_delta_(self, a_prev: torch.Tensor) -> None:
        """Non-compounding post-step delta projection: A <- A_prev + (A_new - A_prev) @ P_lit.

        Unlike naive repeated `A <- A @ P_lit` (which exponentially collapses to P^T -> 0 on noisy
        orthogonal directions), projecting ONLY the optimizer step delta preserves exact membership
        in Image(P_lit) without compounding across steps.
        """
        delta = (self.A.weight.detach().float() - a_prev.detach().float()) @ self.P_lit.float()
        self.A.weight.copy_((a_prev.detach().float() + delta).to(dtype=self.A.weight.dtype))

    @torch.no_grad()
    def fold_into_base_(self) -> None:
        """Fold projected LoRA delta into `base.weight` with zero algebraic error and zero out LoRA."""
        dW = self.effective_delta_weight()
        self.base.weight.add_(dW.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        self.B.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.capture_buf is not None:
            flat = x.detach().float().reshape(-1, self.d_in)
            if self.capture_max_rows > 0 and flat.size(0) > self.capture_max_rows:
                idx = torch.linspace(0, flat.size(0) - 1, self.capture_max_rows, device=flat.device).long()
                flat = flat[idx]
            if flat.numel() > 0:
                self.capture_buf.append(flat.cpu())
        out = F.linear(x.to(self.base.weight.dtype), self.base.weight, self.base.bias).to(x.dtype)
        with torch.amp.autocast(x.device.type, enabled=False):
            x_proj = x.float() @ self.P_lit.float()
            delta = self.B(self.A(x_proj)) * self.scale
        return out + delta.to(out.dtype)


def compute_creative_entropy_metrics(texts: list[str]) -> dict[str, float]:
    """Quantify RLHF Mode Collapse / lexical diversity across a batch of Vietnamese generations."""
    all_words: list[str] = []
    bigrams: list[tuple[str, str]] = []
    trigrams: list[tuple[str, str, str]] = []
    for txt in texts:
        ws = re.findall(r"\w+", str(txt or "").lower())
        all_words.extend(ws)
        for i in range(len(ws) - 1):
            bigrams.append((ws[i], ws[i + 1]))
        for i in range(len(ws) - 2):
            trigrams.append((ws[i], ws[i + 1], ws[i + 2]))

    def _ratio(seq: list) -> float:
        return round(len(set(seq)) / max(1, len(seq)), 4)

    # Unigram Shannon entropy (nats) over generated vocabulary
    counts: dict[str, int] = {}
    for w in all_words:
        counts[w] = counts.get(w, 0) + 1
    n_tot = max(1, len(all_words))
    entropy = -sum((c / n_tot) * math.log(c / n_tot) for c in counts.values()) if counts else 0.0

    return {
        "total_words": float(len(all_words)),
        "distinct_1": _ratio(all_words),
        "distinct_2": _ratio(bigrams),
        "distinct_3": _ratio(trigrams),
        "unigram_entropy_nats": round(entropy, 4),
    }
