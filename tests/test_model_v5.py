"""Deterministic unit tests for unified production MeiiieV5 (Meiiie 2)."""
from __future__ import annotations

import torch

from meiiie.model_v5 import MeiiieV5, MeiiieV5Config, get_v5_preset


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
