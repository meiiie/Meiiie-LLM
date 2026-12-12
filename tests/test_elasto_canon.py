"""Deterministic unit tests for ElastoCanon (elastic content-gated horizontal latch)."""
from __future__ import annotations

import torch

from meiiie.elasto_canon import ElastoCanon, MicroAnchorDiffAttn, StackElastoCanon, selective_ema_scan_pytorch


def test_selective_ema_matches_sequential_reference() -> None:
    torch.manual_seed(7)
    B, T, D = 2, 33, 16
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    alpha = torch.sigmoid(torch.randn(B, T, D, dtype=torch.float64)).detach().requires_grad_(True)

    # Exact sequential reference
    c = torch.zeros(B, D, dtype=torch.float64)
    ys = []
    for t in range(T):
        ys.append(c)
        c = (1.0 - alpha[:, t]) * c + alpha[:, t] * x[:, t]
    y_seq = torch.stack(ys, dim=1)

    y_par = selective_ema_scan_pytorch(x.float(), alpha.float()).double()
    assert (y_seq - y_par).abs().max().item() < 1e-5


def test_doc_boundary_zero_leakage() -> None:
    torch.manual_seed(11)
    B, T, D = 2, 20, 12
    x = torch.randn(B, T, D)
    alpha = torch.full((B, T, D), 0.5)
    doc_ids = torch.tensor([[0] * 10 + [1] * 10, [0] * 6 + [1] * 14])

    # Modify doc 0 arbitrarily; doc 1 outputs MUST be bitwise identical!
    x_mod = x.clone()
    x_mod[0, :10] += 100.0
    x_mod[1, :6] -= 50.0

    y1 = selective_ema_scan_pytorch(x, alpha, doc_ids=doc_ids)
    y2 = selective_ema_scan_pytorch(x_mod, alpha, doc_ids=doc_ids)
    assert torch.allclose(y1[0, 10:], y2[0, 10:], atol=1e-6)
    assert torch.allclose(y1[1, 6:], y2[1, 6:], atol=1e-6)
    # First token of every new document must see zero carry
    assert y1[0, 10].abs().max().item() == 0.0
    assert y1[1, 6].abs().max().item() == 0.0


def test_streaming_decode_exact_parity() -> None:
    torch.manual_seed(21)
    ec = ElastoCanon(d_model=32, rank=8, include_local=False, use_triton=False).eval()
    x = torch.randn(2, 19, 32)
    with torch.no_grad():
        y_full = ec(x)
        state = torch.zeros(2, 1, 32)
        outs = []
        for t in range(x.size(1)):
            yt, state = ec(x[:, t : t + 1, :], state=state)
            outs.append(yt)
        y_stream = torch.cat(outs, dim=1)
    assert (y_full - y_stream).abs().max().item() < 1e-5


def test_elastocanon_finite_gradients() -> None:
    torch.manual_seed(99)
    ec = ElastoCanon(d_model=64, rank=16, include_local=True, use_triton=False)
    x = torch.randn(3, 25, 64, requires_grad=True)
    y = ec(x)
    loss = (y ** 2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # Non-zero gradient into alpha latch gate from step 0 (zero saddle point invariant!)
    assert ec.a_up.weight.grad.abs().sum().item() > 0.0
    assert ec.a_down.weight.grad.abs().sum().item() > 0.0


def test_elastocanon_v2_dynamic_local_doc_boundary_zero_leakage() -> None:
    torch.manual_seed(101)
    ec = ElastoCanon(d_model=32, rank=8, dynamic_local=True, use_triton=False)
    with torch.no_grad():
        ec.loc_up.weight.normal_(0.0, 0.2)
    x = torch.randn(2, 16, 32)
    doc_ids = torch.tensor([[0] * 8 + [1] * 8, [0] * 5 + [1] * 11])
    x_mod = x.clone()
    x_mod[0, :8] += 50.0
    x_mod[1, :5] -= 50.0
    y1 = ec(x, doc_ids=doc_ids)
    y2 = ec(x_mod, doc_ids=doc_ids)
    assert torch.allclose(y1[0, 8:], y2[0, 8:], atol=1e-5)
    assert torch.allclose(y1[1, 5:], y2[1, 5:], atol=1e-5)


def test_micro_anchor_diff_attn_finite_and_causal() -> None:
    torch.manual_seed(123)
    B, T, D = 2, 24, 64
    ma = MicroAnchorDiffAttn(d_model=D, micro_heads=2, micro_kv_heads=1, head_dim=16, init_scale=0.25)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2).float() / 16))
    freqs = torch.outer(torch.arange(T).float(), inv)
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    x = torch.randn(B, T, D, requires_grad=True)
    y = ma(x, cos, sin)
    assert y.shape == (B, T, D)
    assert torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Strict causality check: perturbing future token T-1 must not alter outputs at 0..T-2
    x2 = x.detach().clone()
    x2[:, -1] += 100.0
    with torch.no_grad():
        ya = ma(x.detach(), cos, sin)
        yb = ma(x2, cos, sin)
    assert torch.allclose(ya[:, :-1], yb[:, :-1], atol=1e-5)


def test_stack_elastocanon_streaming_and_doc_boundary_zero_leakage() -> None:
    torch.manual_seed(2026)
    sc = StackElastoCanon(d_model=32, n_slots=3, rank=8, include_local=False, use_triton=False).eval()
    x = torch.randn(2, 20, 32)
    # 1. Exact streaming parity across all 3 push-down stack slots
    with torch.no_grad():
        y_full = sc(x)
        states = [torch.zeros(2, 1, 32) for _ in range(3)]
        outs = []
        for t in range(x.size(1)):
            yt, states = sc(x[:, t : t + 1, :], states=states)
            outs.append(yt)
        y_stream = torch.cat(outs, dim=1)
    assert (y_full - y_stream).abs().max().item() < 1e-5

    # 2. Zero cross-document leakage across all 3 stack slots (even with non-zero local_conv!)
    sc_loc = StackElastoCanon(d_model=32, n_slots=3, rank=8, include_local=True, use_triton=False).eval()
    with torch.no_grad():
        sc_loc.local_conv.weight.normal_(0.0, 0.25)
    # Single-doc parity between doc_ids=None and doc_ids=zeros
    with torch.no_grad():
        y_none = sc_loc(x, doc_ids=None)
        y_zero = sc_loc(x, doc_ids=torch.zeros(2, 20, dtype=torch.long))
    assert (y_none - y_zero).abs().max().item() < 1e-5

    doc_ids = torch.tensor([[0] * 9 + [1] * 11, [0] * 6 + [1] * 14])
    x_mod = x.clone()
    x_mod[0, :9] += 80.0
    x_mod[1, :6] -= 80.0
    with torch.no_grad():
        y1 = sc_loc(x, doc_ids=doc_ids)
        y2 = sc_loc(x_mod, doc_ids=doc_ids)
    assert torch.allclose(y1[0, 9:], y2[0, 9:], atol=1e-5)
    assert torch.allclose(y1[1, 6:], y2[1, 6:], atol=1e-5)



