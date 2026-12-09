"""Unit tests for MeiiieV2 architecture invariants, document isolation, and presets."""

import torch

from meiiie.config import get_preset
from meiiie.model import MeiiieV2


def test_preset_parameter_budgets() -> None:
    with torch.device("meta"):
        p60 = MeiiieV2(get_preset("meiiie-60m")).count_parameters()["total"]
        p160 = MeiiieV2(get_preset("meiiie-160m")).count_parameters()["total"]
        p500 = MeiiieV2(get_preset("meiiie-500m")).count_parameters()["total"]
        p1b = MeiiieV2(get_preset("meiiie-1b")).count_parameters()["total"]
    assert 55_000_000 <= p60 <= 75_000_000, f"Unexpected 60m param count: {p60}"
    assert 135_000_000 <= p160 <= 180_000_000, f"Unexpected 160m param count: {p160}"
    assert 420_000_000 <= p500 <= 520_000_000, f"Unexpected 500m param count: {p500}"
    assert 900_000_000 <= p1b <= 1_100_000_000, f"Unexpected 1b param count: {p1b}"


def test_document_boundary_isolation_all_modules() -> None:
    """Mutating tokens in Doc 1 must produce ZERO change in Doc 2 logits (and vice versa),
    proving Attention, CanonLayer, SmearGate, and EngramLite never leak across EOS.
    """
    torch.manual_seed(0)
    cfg = get_preset(
        "meiiie-micro",
        vocab_size=128,
        max_seq_len=32,
        eos_token_id=3,
        use_smear_gate=True,
        use_canon=True,
        use_engram=True,
        use_attnres=True,
        use_value_residual=True,
        use_qk_norm=True,
    )
    model = MeiiieV2(cfg).eval()
    # Non-zero init for Canon / Smear / Engram so any cross-doc leak would be immediately visible
    with torch.no_grad():
        model.smear.gate.fill_(0.5)
        model.engram.mem_proj.weight.normal_(0.0, 0.2)
        model.engram.gate_proj.bias.fill_(2.0)
        for layer in model.layers:
            layer.canon_attn.weight.fill_(0.2)
            layer.canon_mlp.weight.fill_(0.2)

    # Sequence = [Doc A (len 8, ends with EOS=3)] + [Doc B (len 8)]
    seq_a = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 3, 20, 21, 22, 23, 24, 25, 26, 27]])
    seq_b = torch.tensor([[50, 51, 52, 53, 54, 55, 56, 3, 20, 21, 22, 23, 24, 25, 26, 27]])

    with torch.no_grad():
        logits_a = model(seq_a, respect_doc_boundaries=True)["logits"]
        logits_b = model(seq_b, respect_doc_boundaries=True)["logits"]

    # Doc B occupies indices 8..15 and must be bit-identical (within fp32 eps) regardless of Doc A
    max_diff = (logits_a[:, 8:, :] - logits_b[:, 8:, :]).abs().max().item()
    assert max_diff < 1e-5, f"Cross-document leak detected across EOS: max_diff={max_diff}"


def test_looped_depth_and_relu2_forward_backward() -> None:
    torch.manual_seed(1)
    cfg = get_preset("meiiie-micro", vocab_size=128, max_seq_len=32, num_loops=2, mlp_type="relu2")
    model = MeiiieV2(cfg)
    x = torch.randint(4, 120, (2, 16))
    y = torch.randint(4, 120, (2, 16))
    out = model(x, y)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads_present = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grads_present == sum(1 for _ in model.parameters())


def test_generate_greedy_and_nucleus() -> None:
    torch.manual_seed(2)
    cfg = get_preset("meiiie-micro", vocab_size=128, max_seq_len=32)
    model = MeiiieV2(cfg)
    prompt = torch.tensor([[10, 20, 30]])
    g1 = model.generate(prompt, max_new_tokens=6, temperature=0.0, eos_token_id=None)
    g2 = model.generate(prompt, max_new_tokens=6, temperature=0.0, eos_token_id=None)
    assert g1.shape == (1, 9)
    assert torch.equal(g1, g2)
    gs = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_p=0.9, repetition_penalty=1.1, eos_token_id=None)
    assert gs.shape == (1, 8)


def test_fused_projections_exact_parity_and_blackwell_1b_v4_preset() -> None:
    torch.manual_seed(99)
    base_cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=3, fused_projections=False)
    fused_cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=3, fused_projections=True)

    m_base = MeiiieV2(base_cfg).eval()
    m_fused = MeiiieV2(fused_cfg).eval()

    # Copy exact weights from unfused -> fused
    with torch.no_grad():
        sd = m_base.state_dict()
        fsd = m_fused.state_dict()
        for k, v in sd.items():
            if k in fsd:
                fsd[k].copy_(v)
        for i in range(base_cfg.n_layers):
            fsd[f"layers.{i}.attn.qkv_proj.weight"].copy_(
                torch.cat([
                    sd[f"layers.{i}.attn.q_proj.weight"],
                    sd[f"layers.{i}.attn.k_proj.weight"],
                    sd[f"layers.{i}.attn.v_proj.weight"],
                ], dim=0)
            )
            fsd[f"layers.{i}.mlp.gate_up_proj.weight"].copy_(
                torch.cat([
                    sd[f"layers.{i}.mlp.gate_proj.weight"],
                    sd[f"layers.{i}.mlp.up_proj.weight"],
                ], dim=0)
            )
        m_fused.load_state_dict(fsd)

    x = torch.randint(4, 60, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    out_b = m_base(x, y, return_logits=True)
    out_f = m_fused(x, y, return_logits=True)
    assert (out_b["logits"] - out_f["logits"]).abs().max().item() < 1e-5
    assert (out_b["loss"] - out_f["loss"]).abs().item() < 1e-6

    # Verify meiiie-1b-v4 Blackwell Tensor Core & FlashAttention-4 alignment
    c1b = get_preset("meiiie-1b-v4")
    assert c1b.head_dim == 128
    assert c1b.d_model % 256 == 0 and c1b.ffn_hidden % 256 == 0
    assert c1b.fused_projections is True


def test_attnres_partial_survives_fp16_massive_activations() -> None:
    """Block AttnRes sums several branch outputs; in FP16 ~2e4 per branch overflows 65504."""
    from meiiie.model import _start_partial

    deltas = [torch.full((1, 2, 4), 21_000.0, dtype=torch.float16) for _ in range(4)]
    naive = deltas[0]
    for d in deltas[1:]:
        naive = naive + d
    assert not torch.isfinite(naive).all()  # the failure seen at step 398 on Kaggle T4

    partial = _start_partial(deltas[0])
    for d in deltas[1:]:
        partial = partial + d
    assert partial.dtype == torch.float32
    # 21000 rounds to 20992 in FP16; FP32 accumulation then sums it exactly.
    assert torch.isfinite(partial).all() and partial.max().item() == 4 * deltas[0].max().item()


def test_attnres_partial_keeps_bf16_and_fp32_dtypes() -> None:
    from meiiie.model import _start_partial

    for dtype in (torch.bfloat16, torch.float32):
        assert _start_partial(torch.ones(2, dtype=dtype)).dtype == dtype


def test_attnres_fp32_scores_survive_fp16_autocast() -> None:
    """Under FP16 autocast an FP32 partial above 65504 must not be downcast in the score matmul."""
    from meiiie.model import BlockAttnRes

    mod = BlockAttnRes(4)
    with torch.no_grad():
        mod.query.fill_(1.0)
    blocks = [torch.full((1, 2, 4), 1.0)]
    partial = torch.full((1, 2, 4), 70_000.0)
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        out = mod(blocks, partial)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_branch_out_proj_survives_fp16_autocast_overflow() -> None:
    """o_proj/down_proj outputs beyond 65504 must stay finite and correct under FP16 autocast."""
    from torch import nn

    from meiiie.model import _branch_out_proj

    torch.manual_seed(0)
    proj = nn.Linear(8, 4, bias=False)
    with torch.no_grad():
        proj.weight.fill_(1.0)
    x = torch.full((2, 8), 10_000.0)  # true output 80000 > fp16 max
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        naive = proj(x.half())
        safe = _branch_out_proj(proj, x.half())
    assert not torch.isfinite(naive).all()
    assert safe.dtype == torch.float32 and torch.isfinite(safe).all()
    assert torch.allclose(safe, torch.full_like(safe, 80_000.0), rtol=1e-3)


def test_branch_out_proj_is_identity_outside_fp16_autocast() -> None:
    from torch import nn

    from meiiie.model import _branch_out_proj

    proj = nn.Linear(8, 4, bias=False)
    x = torch.randn(3, 8)
    assert torch.equal(_branch_out_proj(proj, x), proj(x))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert torch.equal(_branch_out_proj(proj, x.bfloat16()), proj(x.bfloat16()))


def test_full_model_fp16_autocast_survives_branch_outputs_beyond_fp16_range() -> None:
    """End-to-end: every unnormalized residual write exceeds 65504, loss and grads stay finite."""
    torch.manual_seed(3)
    cfg = get_preset("meiiie-micro", vocab_size=128, max_seq_len=32)
    model = MeiiieV2(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight", "mem_proj.weight")):
                p.normal_(0.0, 1.0).mul_(6000.0)  # fails without the fix, passes with it
    ids = torch.randint(0, 128, (2, 16))
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        out = model(ids, targets=ids)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
