"""Unit tests for Blackwell SOTA Liger CE fallback, 30-min save flag, and MuLoCo Drive coordinator."""

from __future__ import annotations

import torch

from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2
from meiiie.muloco_drive_sync import apply_outer_nesterov_step, compute_weight_delta


def test_muloco_delta_and_outer_nesterov_math() -> None:
    from meiiie.muloco_drive_sync import pack_transport_state_dict

    base = {
        "w": torch.tensor([[10.0, 20.0]], dtype=torch.float32),
        "norm": torch.tensor([1.000123, 0.999877], dtype=torch.float32),
        "int_buf": torch.tensor([7], dtype=torch.long),
    }
    w0 = {
        "w": torch.tensor([[9.0, 18.0]], dtype=torch.float32),
        "norm": torch.tensor([1.000000, 0.999800], dtype=torch.float32),
        "int_buf": torch.tensor([7], dtype=torch.long),
    }
    w1 = {
        "w": torch.tensor([[7.0, 16.0]], dtype=torch.float32),
        "norm": torch.tensor([1.000100, 0.999700], dtype=torch.float32),
        "int_buf": torch.tensor([7], dtype=torch.long),
    }

    d0 = compute_weight_delta(base, w0)
    d1 = compute_weight_delta(base, w1)
    assert "int_buf" not in d0
    # 2D matrices transport in BF16, 1D norms/gates preserve full FP32 precision!
    assert d0["w"].dtype == torch.bfloat16
    assert d0["norm"].dtype == torch.float32
    assert torch.allclose(d0["w"].float(), torch.tensor([[1.0, 2.0]]), atol=1e-2)
    assert torch.allclose(d1["w"].float(), torch.tensor([[3.0, 4.0]]), atol=1e-2)

    packed = pack_transport_state_dict(base)
    assert packed["w"].dtype == torch.bfloat16
    assert packed["norm"].dtype == torch.float32
    assert torch.equal(packed["norm"], base["norm"])

    # Round 1: avg_g = [2.0, 3.0], v1 = avg_g = [2.0, 3.0], nesterov_g = (1 + 0.7) * avg_g = [3.4, 5.1]
    # next_w = [10, 20] - 0.7 * [3.4, 5.1] = [7.62, 16.43]
    next_sd, buf1 = apply_outer_nesterov_step(base, [d0, d1], None, outer_lr=0.7, outer_momentum=0.7)
    assert torch.allclose(next_sd["w"], torch.tensor([[7.62, 16.43]]), atol=2e-2)
    assert torch.equal(next_sd["int_buf"], torch.tensor([7], dtype=torch.long))
    assert torch.allclose(buf1["w"], torch.tensor([[2.0, 3.0]]), atol=2e-2)

    # Weighted outer average for heterogeneous local_steps (e.g. H=300 vs H=100 -> 3:1 weight)
    next_w, buf_w = apply_outer_nesterov_step(base, [d0, d1], None, outer_lr=0.7, outer_momentum=0.0, delta_weights=[300.0, 100.0])
    # weighted avg = 0.75 * [1, 2] + 0.25 * [3, 4] = [1.5, 2.5]; next = [10, 20] - 0.7 * [1.5, 2.5] = [8.95, 18.25]
    assert torch.allclose(buf_w["w"], torch.tensor([[1.5, 2.5]]), atol=2e-2)
    assert torch.allclose(next_w["w"], torch.tensor([[8.95, 18.25]]), atol=2e-2)

    # Round 2 with carried momentum buffer accumulates smoothly
    next_sd2, buf2 = apply_outer_nesterov_step(next_sd, [d0], buf1, outer_lr=0.5, outer_momentum=0.7)
    assert torch.isfinite(next_sd2["w"]).all()
    assert torch.allclose(buf2["w"], 0.7 * buf1["w"] + d0["w"].float(), atol=2e-2)

    # Exact FedNova unbiased aggregation across heterogeneous GPU local steps (A100 H=150, G4 H=230, H100 H=315)
    # True per-step gradients: g0=1.0, g1=3.0, g2=2.0 -> raw deltas delta_i = H_i * g_i
    steps_het = [150, 230, 315]
    raw_het = [
        {"w": torch.tensor([[150.0 * 1.0, 150.0 * 2.0]])},
        {"w": torch.tensor([[230.0 * 3.0, 230.0 * 2.0]])},
        {"w": torch.tensor([[315.0 * 2.0, 315.0 * 2.0]])},
    ]
    _, buf_fn = apply_outer_nesterov_step(
        base, raw_het, None, outer_lr=0.5, outer_momentum=0.0, fednova_step_counts=steps_het
    )
    mean_h = sum(steps_het) / len(steps_het)
    expected_col0 = mean_h * (150.0 * 1.0 + 230.0 * 3.0 + 315.0 * 2.0) / sum(steps_het)
    expected_col1 = mean_h * 2.0  # Constant gradient must have ZERO H_i^2 norm inflation!
    assert torch.allclose(buf_fn["w"], torch.tensor([[expected_col0, expected_col1]]), atol=1e-3)


def test_model_liger_flag_falls_back_cleanly_on_cpu() -> None:
    cfg = MeiiieConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=128,
        max_seq_len=32,
        use_engram=False,
    )
    m = MeiiieV2(cfg)
    assert m.use_liger_ce is False
    # Even if enabled on CPU, h.is_cuda is False so it uses chunked CE cleanly without error
    m.use_liger_ce = True
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    out = m(x, y, return_logits=False)
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["ce_loss"])


def test_triton_canon4_cpu_fallback_and_inplace_weight_sync() -> None:
    from meiiie.run_muloco_worker import load_weights_inplace
    from meiiie.triton_ops import canon4_reference, triton_canon4

    torch.manual_seed(42)
    x = torch.randn(2, 16, 32, requires_grad=True)
    w = torch.randn(32, 4, requires_grad=True)
    b = torch.randn(32, requires_grad=True)

    y_ref = canon4_reference(x, w, b)
    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    y_op = triton_canon4(x2, w2, b2)
    assert torch.allclose(y_ref, y_op, atol=1e-5)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_op.backward(grad_out)
    assert torch.allclose(x.grad, x2.grad, atol=1e-5)
    assert torch.allclose(w.grad, w2.grad, atol=1e-5)
    assert torch.allclose(b.grad, b2.grad, atol=1e-5)

    cfg = MeiiieConfig(
        vocab_size=128, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_hidden=64, max_seq_len=16, use_engram=False,
    )
    m = MeiiieV2(cfg)
    m.use_triton_canon = True
    assert all(layer.canon_attn.use_triton_canon for layer in m.layers)
    old_ptr = m.embed.weight.data_ptr()
    new_sd = {k: torch.full_like(v, 0.25) if v.is_floating_point() else v for k, v in m.state_dict().items()}
    copied = load_weights_inplace(m, new_sd)
    assert copied > 0
    assert m.embed.weight.data_ptr() == old_ptr
    assert torch.allclose(m.embed.weight, torch.full_like(m.embed.weight, 0.25))


def test_muloco_http_hub_auth_put_get(tmp_path) -> None:
    import urllib.error
    import urllib.request

    from meiiie.run_muloco_worker import start_muloco_http_hub

    work = tmp_path / "work"
    deltas = work / "deltas"
    work.mkdir()
    deltas.mkdir()
    (work / "round_0002_global.pt").write_bytes(b"GLOBAL_WEIGHTS_BYTES")

    srv = start_muloco_http_hub(work, deltas, port=0, token="secret-tok-123")
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # Unauthorized must be rejected with 403
        try:
            urllib.request.urlopen(f"{base}/list", timeout=5)
            raise AssertionError("Expected 403 for unauthorized request")
        except urllib.error.HTTPError as e:
            assert e.code == 403

        hdr = {"Authorization": "Bearer secret-tok-123"}
        req_get = urllib.request.Request(f"{base}/file/round_0002_global.pt", headers=hdr)
        with urllib.request.urlopen(req_get, timeout=5) as r:
            assert r.read() == b"GLOBAL_WEIGHTS_BYTES"

        req_put = urllib.request.Request(
            f"{base}/delta/round_0002_delta_w0.pt",
            data=b"DELTA_W0_BYTES",
            headers={**hdr, "Content-Length": str(len(b"DELTA_W0_BYTES"))},
            method="PUT",
        )
        with urllib.request.urlopen(req_put, timeout=5) as r:
            assert r.status == 200
        assert (deltas / "round_0002_delta_w0.pt").read_bytes() == b"DELTA_W0_BYTES"
    finally:
        srv.shutdown()
