"""Deterministic contract & property-based tests for Meiiie 2 (v5) 10-Token Unified-Mind schema."""

from __future__ import annotations

import random

import pytest

from meiiie.v5_tokens import (
    LEGACY_BANNED_DOMAIN_TAGS,
    V5_TOKENS,
    V5SpecialTokens,
    V5StreamThoughtFilter,
    assert_no_legacy_domain_tags,
    format_v5_chat_prompt,
    format_v5_pretrain_document,
)


def test_v5_special_tokens_invariants() -> None:
    assert len(V5_TOKENS.ordered_tokens()) == 10
    assert V5_TOKENS.ordered_ids() == tuple(range(10))
    for tok in V5_TOKENS.ordered_tokens():
        assert tok.isascii()
        assert tok not in LEGACY_BANNED_DOMAIN_TAGS

    # Illegal state must be unrepresentable at construction time
    with pytest.raises(ValueError):
        V5SpecialTokens(assistant_tok="<|hoithoai|>")
    with pytest.raises(ValueError):
        V5SpecialTokens(think_start_tok="<|nghĩ|>")  # non-ASCII forbidden


def test_v5_blocks_all_legacy_domain_tags() -> None:
    for bad in LEGACY_BANNED_DOMAIN_TAGS:
        with pytest.raises(ValueError):
            assert_no_legacy_domain_tags(f"{bad}Xin chào")
        with pytest.raises(ValueError):
            format_v5_pretrain_document(f"{bad}Một buổi chiều mưa Nam Cao.")
        with pytest.raises(ValueError):
            format_v5_chat_prompt([{"role": "user", "content": f"Chào {bad}"}])


def test_v5_dual_mode_adaptive_thinking_and_silent_memory() -> None:
    msgs = [{"role": "user", "content": "Tối nay ăn gì cho nhẹ bụng?"}]

    p_think = format_v5_chat_prompt(
        msgs,
        silent_memory_facts=["Người dùng ăn chay trường"],
        enable_thinking=True,
    )
    assert p_think.startswith("<|bos|><|hethong|>")
    assert "ăn chay trường" in p_think
    assert p_think.endswith("<|meiiie|><|nghi|>")
    assert "<|hoithoai|>" not in p_think

    p_fast = format_v5_chat_prompt(msgs, enable_thinking=False)
    assert p_fast.endswith("<|meiiie|><|nghi|><|/nghi|>")


def test_v5_stream_thought_filter_property_batch_vs_stream_parity() -> None:
    """Property test over 200 randomized token streams: streaming == batch, zero leaked controls."""
    rng = random.Random(20261212)
    controls = V5_TOKENS.control_id_set()

    for _ in range(200):
        starts_in = rng.choice([True, False])
        seq: list[int] = []
        for _ in range(rng.randint(1, 60)):
            r = rng.random()
            if r < 0.08:
                seq.append(V5_TOKENS.think_start_id)
            elif r < 0.18:
                seq.append(V5_TOKENS.think_end_id)
            elif r < 0.24:
                seq.append(rng.choice(list(V5_TOKENS.stop_ids())))
            elif r < 0.30:
                seq.append(rng.choice(list(controls)))
            else:
                seq.append(rng.randint(10, 32767))

        # Stream token-by-token
        f_stream = V5StreamThoughtFilter(starts_in_thought=starts_in)
        s_th: list[int] = []
        s_sp: list[int] = []
        for tid in seq:
            ch, val = f_stream.push(tid)
            if ch == "thought" and val is not None:
                s_th.append(val)
            elif ch == "spoken" and val is not None:
                s_sp.append(val)
            elif ch == "stop":
                break

        # Batch decode
        f_batch = V5StreamThoughtFilter(starts_in_thought=starts_in)
        b_th, b_sp = f_batch.push_many(seq)

        assert s_th == b_th
        assert s_sp == b_sp
        assert controls.isdisjoint(s_th)
        assert controls.isdisjoint(s_sp)
