"""Deterministic unit tests for unified production MeiiieV5 (Meiiie 2)."""
from __future__ import annotations

import torch

from meiiie.model_v5 import (
    AuxLossFreeFineMoE,
    MeiiieV5,
    MeiiieV5Config,
    NullSpaceSleepAdapter,
    OrthogonalVoiceAttractor,
    get_v5_preset,
)


def test_v5_micro_finite_forward_backward_and_mtp() -> None:
    torch.manual_seed(42)
    cfg = get_v5_preset("meiiie2-micro")
    model = MeiiieV5(cfg)
    B, T = 2, 24
    x = torch.randint(0, cfg.vocab_size, (B, T))
    y = torch.randint(0, cfg.vocab_size, (B, T))
    roles = torch.randint(0, 3, (B, T))
    doc_ids = torch.tensor([[0] * 12 + [1] * 12, [0] * 8 + [1] * 16])

    out = model(x, targets=y, doc_ids=doc_ids, role_ids=roles, return_mtp_logits=True)
    assert out["logits"].shape == (B, T, cfg.vocab_size)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    assert out["main_loss"] is not None and torch.isfinite(out["main_loss"])
    assert out["mtp_loss"] is not None and torch.isfinite(out["mtp_loss"])
    assert len(out["mtp_logits"]) == cfg.mtp_steps - 1

    out["loss"].backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
    # Verify Layer-0 StackElastoCanon received non-zero gradients (zero saddle point)
    assert model.blocks[0].latch.a_up.weight.grad.abs().sum().item() > 0.0


def test_v5_strict_causality() -> None:
    torch.manual_seed(7)
    cfg = get_v5_preset("meiiie2-micro")
    model = MeiiieV5(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 18))
    x_mod = x.clone()
    x_mod[:, -1] = (x_mod[:, -1] + 7) % cfg.vocab_size
    with torch.no_grad():
        y1 = model(x)["logits"]
        y2 = model(x_mod)["logits"]
    assert torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-4)


def test_v5_zero_cross_document_leakage_across_all_layers() -> None:
    torch.manual_seed(19)
    cfg = get_v5_preset("meiiie2-micro")
    model = MeiiieV5(cfg).eval()
    # Populate local conv and engram v_proj with non-zero weights so leakage would be immediately visible!
    with torch.no_grad():
        if model.blocks[0].latch.local_conv is not None:
            model.blocks[0].latch.local_conv.weight.normal_(0.0, 0.2)
        for blk in model.blocks:
            if blk.engram is not None:
                blk.engram.v_proj.weight.normal_(0.0, 0.2)

    x = torch.randint(0, cfg.vocab_size, (2, 20))
    doc_ids = torch.tensor([[0] * 9 + [1] * 11, [0] * 6 + [1] * 14])
    x_mod = x.clone()
    x_mod[0, :9] = (x_mod[0, :9] + 13) % cfg.vocab_size
    x_mod[1, :6] = (x_mod[1, :6] + 17) % cfg.vocab_size

    with torch.no_grad():
        y1 = model(x, doc_ids=doc_ids)["logits"]
        y2 = model(x_mod, doc_ids=doc_ids)["logits"]
    assert torch.allclose(y1[0, 9:], y2[0, 9:], atol=1e-4)
    assert torch.allclose(y1[1, 6:], y2[1, 6:], atol=1e-4)


def test_v5_zero_init_ise_exact_step0_parity() -> None:
    torch.manual_seed(101)
    cfg = get_v5_preset("meiiie2-micro")
    model = MeiiieV5(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    roles = torch.randint(0, 3, (2, 16))
    with torch.no_grad():
        y_none = model(x, role_ids=None)["logits"]
        y_roles = model(x, role_ids=roles)["logits"]
    assert torch.equal(y_none, y_roles)


def test_v5_flagship_3b_a08b_param_and_kv_budget() -> None:
    cfg = get_v5_preset("meiiie2-3b-a08b")
    with torch.device("meta"):
        model = MeiiieV5(cfg)
    counts = model.param_counts()
    # Verify flagship lands cleanly in ~0.7B-1.0B active / ~2.5B-3.5B total band
    assert 650_000_000 <= counts["active"] <= 1_050_000_000, counts
    assert 2_500_000_000 <= counts["total"] <= 3_500_000_000, counts
    mem_32k = model.estimate_inference_memory_mb(seq_len=32768)
    assert mem_32k["kv_reduction_factor"] >= 2.0, mem_32k


def test_v5_dense_fallback_works() -> None:
    cfg = MeiiieV5Config(
        vocab_size=256, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, gdn_heads=4,
        attn_every=4, ffn_hidden=320, n_routed_experts=0, latch_type="elasto1", latch_rank=16,
        engram_layers=(), use_engram=False, mtp_steps=1,
    )
    model = MeiiieV5(cfg)
    x = torch.randint(0, 256, (2, 12))
    out = model(x, targets=x)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_orthogonal_voice_attractor_zero_init_causality_and_orthogonality() -> None:
    torch.manual_seed(303)
    B, T, D = 2, 16, 64
    va = OrthogonalVoiceAttractor(d_model=D, rank=8)
    h = torch.randn(B, T, D)
    roles = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2]] * B)
    # 1. Zero-init step-0 exact parity
    assert torch.equal(va(h, role_ids=roles), h)

    # 2. After weights become non-zero: user tokens (role=1) untouched, assistant delta strictly orthogonal to user mean!
    with torch.no_grad():
        va.up.weight.normal_(0.0, 0.2)
    out = va(h, role_ids=roles)
    assert torch.equal(out[:, :4], h[:, :4])  # user tokens untouched
    delta_asst = out[0, 5] - h[0, 5]
    u_mean = h[0, :4].mean(dim=0)
    dot = (delta_asst * (u_mean / u_mean.norm())).sum().abs().item()
    assert dot < 1e-5, f"Voice attractor not orthogonal to user drift: dot={dot}"

    # 3. Strict causality: perturbing future token T-1 must not alter outputs at 0..T-2
    h_mod = h.clone()
    h_mod[:, -1] += 50.0
    assert torch.allclose(va(h, role_ids=roles)[:, :-1], va(h_mod, role_ids=roles)[:, :-1], atol=1e-5)


def test_nullspace_sleep_adapter_exact_zero_forgetting_on_protected_subspace() -> None:
    torch.manual_seed(404)
    D = 64
    ad = NullSpaceSleepAdapter(D, D, rank=8)
    # Old knowledge occupies an exact rank-12 subspace
    U_old = torch.linalg.qr(torch.randn(D, 12))[0]
    x_old = torch.randn(40, 12) @ U_old.T
    k = ad.expand_protected_subspace(x_old, energy_threshold=0.9999)
    assert k == 12
    # Train adapter aggressively (non-zero B and A!)
    with torch.no_grad():
        ad.B.weight.normal_(0.0, 0.5)
    # Mathematical guarantee: for ANY vector in span(x_old), Delta_y MUST be ~0!
    delta_old = ad(x_old)
    assert delta_old.abs().max().item() < 1e-5, f"Leaked into protected subspace: {delta_old.abs().max().item()}"
    # Meanwhile novel orthogonal inputs get full non-zero adaptation!
    x_new = torch.randn(10, D)
    assert ad(x_new).abs().max().item() > 0.05


def test_moe_load_balance_monitor_contract() -> None:
    cfg = get_v5_preset("meiiie2-micro")
    moe = AuxLossFreeFineMoE(cfg)
    _ = moe(torch.randn(2, 16, cfg.d_model))
    stats = moe.get_load_balance_stats()
    assert 0.0 <= stats["min_frac"] <= stats["max_frac"] <= 1.0
    assert 0.0 <= stats["norm_entropy"] <= 1.01


def test_meiiie_v5_layer0_token_identity_snr_and_init_loss() -> None:
    """@poteto Layer-3 guard: prevents Sandwich-Norm Layer-0 token-identity SNR collapse & tied logit blowup."""
    import math
    torch.manual_seed(77)
    cfg = get_v5_preset("meiiie2-micro")
    m = MeiiieV5(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    with torch.no_grad():
        x0 = m.tok_emb(x) * math.sqrt(cfg.d_model)
        cos, sin = m.rope_cos, m.rope_sin
        x1 = m.blocks[0](x0, x, cos, sin)
        cos_sim = torch.nn.functional.cosine_similarity(x0.reshape(-1, cfg.d_model), x1.reshape(-1, cfg.d_model), dim=-1).mean().item()
        out = m(x, targets=y)
    # Token identity must remain dominant (cos_sim > 0.5) after Layer 0, and init loss must stay near ln(V)!
    assert cos_sim > 0.5, f"Layer-0 token-identity SNR collapsed: cos(x0, x1)={cos_sim:.4f}"
    expected_ce = math.log(cfg.vocab_size)
    assert abs(float(out["main_loss"].item()) - expected_ce) < 0.8, (
        f"Init CE loss {out['main_loss'].item():.3f} drifted far from ln(V)={expected_ce:.3f}"
    )


def test_selective_local_window_rope_micro_anchor_causality_and_window_bound() -> None:
    """@poteto Layer-3 guard: Local-Window RoPE MicroAnchor cannot attend beyond W tokens and keeps O(1) KV."""
    torch.manual_seed(91)
    cfg = get_v5_preset("meiiie2-micro")
    cfg.rope_fraction = 0.0
    cfg.micro_anchor_rope_fraction = 0.5
    cfg.micro_anchor_window = 8
    cfg.micro_anchor_zero_init = False
    m = MeiiieV5(cfg)
    assert m.cfg.rope_dim == 0
    assert m.cfg.micro_rope_dim > 0
    ma = m.blocks[0].micro_anchor
    assert ma is not None
    x1 = torch.randn(1, 20, cfg.d_model)
    x2 = x1.clone()
    x2[:, 0, :] += 10.0  # Perturb token 0 (distance >= 8 from positions 8..19!)
    with torch.no_grad():
        y1 = ma(x1, m.rope_cos, m.rope_sin)
        y2 = ma(x2, m.rope_cos, m.rope_sin)
    # Positions 0..7 MUST see token 0; positions 8..19 MUST have exact 0.0 leakage from token 0!
    assert (y1[:, :8] - y2[:, :8]).abs().max().item() > 1e-4
    assert (y1[:, 8:] - y2[:, 8:]).abs().max().item() < 1e-6
    mem = m.estimate_inference_memory_mb(seq_len=32768)
    assert mem["kv_reduction_factor"] > 2.0


def test_interleaved_local_window_rope_and_global_nope_kv_and_causality() -> None:
    """@poteto Layer-3 guard: Interleaved 50% Local-Window RoPE / 50% Global NoPE preserves window bound & 4x+ KV cut."""
    torch.manual_seed(92)
    cfg = get_v5_preset("meiiie2-micro")
    cfg.rope_fraction = 0.0
    cfg.micro_anchor_window = 16
    cfg.attn_interleave_local_window = 16
    cfg.attn_local_rope_fraction = 0.5
    m = MeiiieV5(cfg)
    # Layer 3 = attn_ord 0 (local window + RoPE); Layer 7 = attn_ord 1 (global Pure NoPE!)
    assert m.blocks[3].mixer.is_local_interleaved is True
    assert m.blocks[3].mixer.rope_dim > 0
    assert m.blocks[7].mixer.is_local_interleaved is False
    assert m.blocks[7].mixer.rope_dim == 0
    x1 = torch.randn(1, 24, cfg.d_model)
    x2 = x1.clone()
    x2[:, 0, :] += 10.0
    with torch.no_grad():
        y1 = m.blocks[3].mixer(x1, m.rope_cos, m.rope_sin)
        y2 = m.blocks[3].mixer(x2, m.rope_cos, m.rope_sin)
    assert (y1[:, 16:] - y2[:, 16:]).abs().max().item() < 1e-6
    mem = m.estimate_inference_memory_mb(seq_len=32768)
    assert mem["kv_reduction_factor"] >= 4.0, f"Expected >=4x KV reduction, got {mem}"


def test_spectral_ridge_sleep_adapter_exact_fold_and_subspace_attenuation() -> None:
    """@poteto Layer-3 guard: SpectralRidgeSleepAdapter folds with 0 error, locks strong memory dirs, stays plastic."""
    from meiiie.model_v5 import SpectralRidgeSleepAdapter

    torch.manual_seed(93)
    d_in, d_out = 64, 32
    adapter = SpectralRidgeSleepAdapter(d_in, d_out, rank=8, lam=500.0)
    torch.nn.init.normal_(adapter.B.weight, std=0.05)

    # Protected directions live strictly in the first 12 coordinates
    x_old = torch.zeros(120, d_in)
    x_old[:, :12] = torch.randn(120, 12)
    locked, plast = adapter.init_from_anchor(x_old, weight_old=80.0)
    assert locked > 10.0 and plast > 0.70

    # Accumulate 5 cycles of facts on coords 12..24
    for _ in range(5):
        x_day = torch.zeros(40, d_in)
        x_day[:, 12:24] = torch.randn(40, 12)
        locked, plast = adapter.accumulate_cycle(x_day, n_facts=10)
    assert plast > 0.50, f"Expected remaining continuous plasticity > 50%, got {plast:.3f}"

    # 1. Exact zero-error fold parity
    x_probe = torch.randn(16, d_in)
    scale = 2.0
    with torch.no_grad():
        y_live = adapter(x_probe) * scale
        delta_w = adapter.compute_folded_delta(scale=scale)
        y_folded = x_probe @ delta_w.T
    assert (y_live - y_folded).abs().max().item() < 1e-5

    # 2. Protected subspace attenuation vs orthogonal plasticity (>50x ratio!)
    x_prot = torch.zeros(32, d_in)
    x_prot[:, :12] = torch.randn(32, 12)
    x_free = torch.zeros(32, d_in)
    x_free[:, 32:] = torch.randn(32, 32)
    with torch.no_grad():
        norm_prot = adapter(x_prot).norm(dim=-1).mean().item()
        norm_free = adapter(x_free).norm(dim=-1).mean().item()
    assert norm_free / max(norm_prot, 1e-8) > 50.0, f"Weak spectral separation: free={norm_free}, prot={norm_prot}"
