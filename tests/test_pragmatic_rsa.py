"""Unit & contract tests for VN-RSA minimal-pair pragmatic irony benchmark and latent geometry probes."""
from __future__ import annotations

import json
import pathlib

import torch

from meiiie.pragmatic_rsa import (
    VN_RSA_MINIMAL_PAIRS_30,
    evaluate_surface_regex_impossibility,
    lopo_linear_probe,
    rsa_irony_utility,
)


def test_vn_rsa_surface_regex_impossibility_and_asset_purity() -> None:
    """Every minimal-pair twin MUST contain its exact anchor phrase so any surface regex gets 50.0%."""
    assert len(VN_RSA_MINIMAL_PAIRS_30) == 30
    assert len({t.id for t in VN_RSA_MINIMAL_PAIRS_30}) == 30
    assert evaluate_surface_regex_impossibility() == 50.0

    asset = pathlib.Path(__file__).resolve().parent.parent / "assets" / "vn_rsa_pragmatic_irony_bench_v1.jsonl"
    assert asset.exists()
    raw = asset.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Em-dash leaked into VN-RSA benchmark!"
    rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    assert len(rows) == 30


def test_rsa_irony_utility_separates_banter_from_literal_penalty() -> None:
    """Verify RSA utility rewards contextual incongruity ("Lạy cụ!" in banter) while literal reward punishes it."""
    banter_lay_cu = rsa_irony_utility(literal_prob=0.02, contextual_intent_prob=0.92)
    literal_flat = rsa_irony_utility(literal_prob=0.90, contextual_intent_prob=0.90)
    assert banter_lay_cu["u_literal_only"] < -3.0
    assert banter_lay_cu["u_pragmatic_rsa"] > literal_flat["u_pragmatic_rsa"]
    assert banter_lay_cu["incongruity_nats"] > 3.5


def test_lopo_linear_probe_recovers_latent_pragmatic_direction() -> None:
    """Leave-One-Pair-Out probe achieves 100% accuracy on linearly separable twins and ~50% on pure noise."""
    torch.manual_seed(123)
    d = 64
    n = 30
    v_true = torch.randn(d)
    v_true = v_true / v_true.norm()
    base = torch.randn(n, d)
    h_pos = base + 1.5 * v_true
    h_neg = base - 1.5 * v_true
    res_sep = lopo_linear_probe(h_pos, h_neg)
    assert res_sep["lopo_pair_acc_pct"] == 100.0
    assert res_sep["lopo_auroc"] >= 0.95
    assert res_sep["cohen_d"] > 3.0

    # Pure isotropic noise: must not overfit!
    res_null = lopo_linear_probe(torch.randn(n, d), torch.randn(n, d))
    assert 20.0 <= res_null["lopo_pair_acc_pct"] <= 80.0
