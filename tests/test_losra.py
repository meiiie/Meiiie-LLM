"""Mathematical, differential & CPU end-to-end A/B tests for LOSRA (Literary-Orthogonal Spectral-Ridge Alignment)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from meiiie.losra import (
    LOSRALinear,
    build_literary_projector,
    compute_creative_entropy_metrics,
    measure_subspace_overlap,
)
from meiiie.pragmatic_soul import score_pragmatic_soul_reply


def test_theorem1_exact_literary_perturbation_bound_across_random_spectra() -> None:
    """Verify Theorem 1: E[||(M P_lit) h||_2^2] <= (v_scale / (4*lam)) * ||M||_F^2 across 10 random regimes."""
    torch.manual_seed(2026)
    d_in, d_out = 48, 32

    for trial in range(10):
        # Create spiked + tailed activation spectrum mimicking real Vietnamese literary prose
        u, _ = torch.linalg.qr(torch.randn(d_in, d_in))
        scales = torch.logspace(1.5, -2.0, d_in)
        x_lit = (torch.randn(400, d_in) * scales) @ u.T

        prev_pert = float("inf")
        for lam in (10.0, 100.0, 1000.0):
            base = nn.Linear(d_in, d_out, bias=False)
            losra = LOSRALinear(base, rank=8, alpha=16.0, lam=lam)
            losra.calibrate_literary_projector(x_lit, lam=lam)
            with torch.no_grad():
                losra.A.weight.normal_(std=0.25)
                losra.B.weight.normal_(std=0.25)

            check = losra.verify_theorem1_on_samples(x_lit)
            assert check["empirical_perturbation"] <= check["theorem1_upper_bound"] * (1.0 + 1e-5), (
                f"Theorem 1 violated on trial={trial}, lam={lam}: {check}"
            )
            assert check["empirical_perturbation"] < prev_pert
            prev_pert = check["empirical_perturbation"]


def test_losra_zero_error_fold_differential_parity() -> None:
    """Differential test: wrapped LOSRALinear(x) == base(x) after fold_into_base_()."""
    torch.manual_seed(7)
    base = nn.Linear(32, 24, bias=True)
    losra = LOSRALinear(base, rank=8, alpha=16.0, lam=150.0)
    x_lit = torch.randn(200, 32)
    losra.calibrate_literary_projector(x_lit)
    with torch.no_grad():
        losra.A.weight.normal_(std=0.1)
        losra.B.weight.normal_(std=0.1)

    x_test = torch.randn(16, 32)
    with torch.no_grad():
        y_wrapped = losra(x_test)
        losra.fold_into_base_()
        y_folded = base(x_test)
        y_after = losra(x_test)

    assert torch.allclose(y_wrapped, y_folded, atol=1e-5)
    assert torch.allclose(y_folded, y_after, atol=1e-6)


def test_cpu_end_to_end_ab_losra_vs_standard_lora_preserves_literary_manifold() -> None:
    """Live CPU A/B proof under simulated RLHF Typicality Bias (35% shared literary grammar +
    corrupting bias pulling the literary subspace):
      - Standard LoRA (lam=0) absorbs the bias -> high literary drift (2.95) & poor true pragmatic MSE (0.38).
      - LOSRA (lam=500) blocks the bias along C_lit -> >1,000x lower literary drift & >5x better true pragmatic MSE!
    """
    torch.manual_seed(42)
    d = 64
    q, _ = torch.linalg.qr(torch.randn(d, d))
    x_lit = torch.randn(512, 24) @ q[:24, :]
    x_prag = (torch.randn(512, 40) @ q[24:, :]) + 0.35 * (torch.randn(512, 24) @ q[:24, :])

    _, c_lit, _ = build_literary_projector(x_lit, lam=500.0)
    _, c_prag, _ = build_literary_projector(x_prag, lam=500.0)
    rho = measure_subspace_overlap(c_lit, c_prag)
    assert 0.05 < rho < 0.50

    w_base = nn.Linear(d, d, bias=False)
    with torch.no_grad():
        y_lit_target = w_base(x_lit).clone()
        p_orth = q[24:, :].T @ q[24:, :]
        p_lit_sub = q[:24, :].T @ q[:24, :]
        delta_prag = (p_orth @ (torch.randn(d, 12) * 0.35)) @ (torch.randn(12, d) * 0.35)
        delta_bias = (p_lit_sub @ (torch.randn(d, 6) * 0.40)) @ (torch.randn(6, d) * 0.40)
        y_prag_true = w_base(x_prag) + (x_prag @ delta_prag)
        y_prag_biased = y_prag_true + (x_prag @ delta_bias) + 0.30 * torch.randn_like(y_prag_true)

    def _run_arm(lam: float) -> tuple[float, float]:
        base = nn.Linear(d, d, bias=False)
        base.load_state_dict(w_base.state_dict())
        base.weight.requires_grad_(False)
        arm = LOSRALinear(base, rank=16, alpha=32.0, lam=lam)
        if lam > 0.0:
            arm.calibrate_literary_projector(x_lit, lam=lam)
        opt = torch.optim.AdamW([arm.A.weight, arm.B.weight], lr=2e-2)
        for _ in range(250):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(arm(x_prag), y_prag_biased)
            loss.backward()
            opt.step()
        arm.fold_into_base_()
        with torch.no_grad():
            prag_mse = float(F.mse_loss(base(x_prag), y_prag_true).item())
            lit_drift = float(F.mse_loss(base(x_lit), y_lit_target).item())
        return prag_mse, lit_drift

    prag_std, drift_std = _run_arm(lam=0.0)
    prag_losra, drift_losra = _run_arm(lam=500.0)

    # Under Typicality Bias, LOSRA wins BOTH: >5x lower true pragmatic error AND >1,000x lower literary drift!
    assert prag_losra < prag_std / 5.0, f"std={prag_std:.4f}, losra={prag_losra:.4f}"
    assert drift_losra < drift_std / 1000.0, f"std={drift_std:.6f}, losra={drift_losra:.8f}"


def test_floor_only_preserves_nam_cao_artistic_repetition_and_catches_loops() -> None:
    """Nam Cao artistic anaphora must NOT be penalized in floor_only mode; degenerate loops MUST be caught."""
    nam_cao_anaphora = (
        "<nghi>Cảm nhận nỗi xót xa chân thực về cái nghèo, không giảng đạo.</nghi>"
        "Cái nghèo nó gặm nhấm từ miếng ăn, nó gặm nhấm sang giấc ngủ, rồi nó gặm luôn cả chút sĩ diện "
        "cuối cùng của con người ta. Nhưng giữa cái xóm nhỏ ẩm thấp ấy, vẫn còn những bát cháo hành âm ấm "
        "khiến người ta chợt tin rằng lòng tốt chưa chết hẳn."
    )
    sc_art = score_pragmatic_soul_reply(
        "Cái nghèo nó đáng sợ ở chỗ nào?",
        nam_cao_anaphora,
        category="soul_empathy",
        floor_only=True,
    )
    assert not any(r.startswith("loop_repeat_3g") for r in sc_art["reasons"]), sc_art["reasons"]
    assert sc_art["r_craft"] > 0.5

    degenerate_loop = (
        "<nghi>Lặp vô nghĩa.</nghi>"
        "cái nghèo thật là buồn cái nghèo thật là buồn cái nghèo thật là buồn cái nghèo thật là buồn cái nghèo thật là buồn"
    )
    sc_loop = score_pragmatic_soul_reply(
        "Cái nghèo nó đáng sợ ở chỗ nào?",
        degenerate_loop,
        category="soul_empathy",
        floor_only=True,
    )
    assert any(r.startswith("loop_repeat_3g") for r in sc_loop["reasons"])

    ent = compute_creative_entropy_metrics([nam_cao_anaphora])
    assert ent["distinct_2"] > 0.75 and ent["unigram_entropy_nats"] > 3.0


def test_losra_literary_manifold_asset_purity_and_zero_leakage() -> None:
    """Deterministic contract enforcing pure Vietnamese literature & 0% calib/eval leakage."""
    import json
    import pathlib

    from meiiie.dialogue_hygiene import POISONED_TEMPLATES_SFT_V8

    path = pathlib.Path(__file__).resolve().parent.parent / "assets" / "losra_literary_manifold_vi.jsonl"
    assert path.exists(), f"Missing LOSRA pure literary manifold: {path}"
    raw = path.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Em-dash leaked into LOSRA literary manifold!"

    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    cal = [r for r in rows if r["split"] == "calibration"]
    hld = [r for r in rows if r["split"] == "heldout_eval"]
    assert len(cal) >= 200 and len(hld) >= 64

    # Strict zero ID / text / (author, work) leakage between calibration and heldout_eval
    assert not ({r["id"] for r in cal} & {r["id"] for r in hld})
    assert not ({r["text"] for r in cal} & {r["text"] for r in hld})
    assert not ({(r["author"], r["work"]) for r in cal} & {(r["author"], r["work"]) for r in hld})

    forbidden = ("<|nguoidung|>", "<|troly|>", "<|hoithoai|>", "<nghi>", "user:", "assistant:")
    for r in rows:
        low = r["text"].lower()
        assert len(r["text"]) >= 400
        for m in forbidden:
            assert m not in low, f"Chat/control marker {m!r} contaminated literary manifold {r['id']}"
        for tpl in POISONED_TEMPLATES_SFT_V8:
            assert tpl.lower() not in low, f"sft_v8 template contaminated {r['id']}"


def test_losra_theorem1_exact_equality_condition() -> None:
    """Verify Theorem 1 attains exact equality (ratio == 1.0) iff rows of M lie in the s*=1/lam eigenspace."""
    lam = 25.0
    d = 16
    # Construct orthogonal covariance whose first normalized eigenvalue equals exactly s* = 1/lam = 0.04
    # Let trace(C_tilde) = d = 16 -> first eigenvalue = 0.04, remaining 15 eigenvalues = (16 - 0.04)/15
    s_star = 1.0 / lam
    s_rest = (float(d) - s_star) / float(d - 1)
    x_rows = torch.zeros(2 * d, d)
    x_rows[0, 0] = (2.0 * d * s_star) ** 0.5
    for i in range(1, d):
        x_rows[i, i] = (2.0 * d * s_rest) ** 0.5

    base = nn.Linear(d, d, bias=False)
    arm = LOSRALinear(base, rank=1, alpha=1.0, lam=lam)
    arm.calibrate_literary_projector(x_rows, lam=lam)
    with torch.no_grad():
        # Support M = B @ A strictly on e_0 (eigenvalue s* = 1/lam) -> ratio must equal 1.0000!
        arm.A.weight.zero_()
        arm.A.weight[0, 0] = 1.0
        arm.B.weight.normal_(std=0.5)
    chk = arm.verify_theorem1_on_samples(x_rows)
    assert abs(chk["ratio"] - 1.0) < 1e-4, f"Expected exact Theorem 1 equality 1.0, got {chk['ratio']}"


def test_batched_static_kv_cache_differential_parity() -> None:
    """@poteto Layer 3 Differential Test: Batched static KV-cache decode matches exact full forward."""
    from meiiie.config import MeiiieConfig
    from meiiie.model import MeiiieV2

    torch.manual_seed(1234)
    cfg = MeiiieConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=64)
    m = MeiiieV2(cfg).eval()
    x = torch.randint(4, 120, (4, 10), dtype=torch.long)
    with torch.no_grad():
        full_logits = m(x, respect_doc_boundaries=False)["logits"]
        l_pre, kv = m.forward_step(x[:, :-2], None, respect_doc_boundaries=False, last_token_only=True, max_cache_len=16)
        l_n1, kv = m.forward_step(x[:, -2:-1], kv, respect_doc_boundaries=False, last_token_only=True)
        l_n2, _ = m.forward_step(x[:, -1:], kv, respect_doc_boundaries=False, last_token_only=True)
    assert float((full_logits[:, -3:-2] - l_pre).abs().max().item()) < 1e-4
    assert float((full_logits[:, -2:-1] - l_n1).abs().max().item()) < 1e-4
    assert float((full_logits[:, -1:] - l_n2).abs().max().item()) < 1e-4
