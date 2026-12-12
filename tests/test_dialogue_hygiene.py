"""Deterministic `@poteto` Layer-3 contract tests for `meiiie/dialogue_hygiene.py`.

Prevents legacy `build_sft_v8.py` fillers, `simpo_v6` canned empathy replies,
suffix-tag prefix loopholes, prompt echoes, and held-out leakage from ever
re-entering Meiiie 2 (v5) post-training datasets.
"""
from __future__ import annotations

from meiiie.dialogue_hygiene import (
    ALL_POISONED_TEMPLATES,
    POISONED_TEMPLATES_SFT_V8,
    POISONED_TEMPLATES_SIMPO_V6,
    audit_dialogue_dataset,
    audit_preference_pairs,
    purge_dialogue_dataset,
    scan_assistant_turn,
    scan_dialogue_row,
)


def _row(user: str, asst: str, source: str = "clean_vn_test") -> dict:
    return {
        "source": source,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst},
        ],
    }


def test_every_legacy_sft_v8_and_simpo_v6_template_is_caught() -> None:
    assert len(POISONED_TEMPLATES_SFT_V8) == 18
    assert len(POISONED_TEMPLATES_SIMPO_V6) == 5
    for tpl in ALL_POISONED_TEMPLATES:
        flags = scan_assistant_turn(tpl, prev_user="thế hả?")
        assert flags, f"Failed to flag poisoned template: {tpl!r}"
        assert "poisoned_exact_template" in flags


def test_paraphrased_sft_v8_stem_and_ai_slop_are_caught() -> None:
    # Even if punctuation/ending is mutated slightly, stem rule catches it!
    mutated = "Đúng rồi, phần lớn mọi người cũng bất ngờ khi nghe giải thích như thế này luôn!"
    assert scan_assistant_turn(mutated, prev_user="ê mà")
    slop = "Với tư cách là một AI, tôi hy vọng điều này giúp ích cho bạn."
    assert scan_assistant_turn(slop, prev_user="bạn nghĩ sao?")


def test_prefix55_clone_loophole_is_caught_even_when_exact_unique() -> None:
    # 8 rows with distinct suffix tags but identical 60-char prefix must be capped!
    base = "Nghe chuyện bạn kể thấy ấm lòng thật sự luôn đó, chiều mưa ngồi uống trà nóng"
    rows = [
        _row(f"Hôm nay trời mưa số {i}", f"{base} kể thêm chút nữa đi nhé số {i}!")
        for i in range(8)
    ]
    raw_audit = audit_dialogue_dataset(rows, max_exact_repeat=3, max_prefix55_repeat=4)
    assert not raw_audit.passed
    assert any("prefix55_clone_repeat" in v for v in raw_audit.violations)

    cleaned, rep = purge_dialogue_dataset(rows, max_exact_repeat=3, max_prefix55_repeat=4)
    assert len(cleaned) == 4
    assert rep.drop_reasons.get("prefix55_clone_cap") == 4
    assert audit_dialogue_dataset(cleaned, max_exact_repeat=3, max_prefix55_repeat=4).passed


def test_prompt_echo_role_alternation_and_held_out_leak_guards() -> None:
    echo_row = _row(
        "Chào Meiiie, kể cho mình nghe một chuyện nhỏ về chiều mưa Hà Nội nhé.",
        "Chào Meiiie, kể cho mình nghe một chuyện nhỏ về chiều mưa Hà Nội nhé.",
    )
    assert "exact_prompt_echo" in scan_dialogue_row(echo_row)

    bad_roles = {
        "source": "clean_vn_test",
        "messages": [
            {"role": "assistant", "content": "Chào bạn trước nhé, trời hôm nay đẹp lắm."},
            {"role": "user", "content": "Ừ chào bạn"},
        ],
    }
    rflags = scan_dialogue_row(bad_roles)
    assert "broken_role_alternation" in rflags
    assert "dangling_user_turn" in rflags

    # Held-out prompt leak check
    held_out = ["Nếu một con gà và một con mèo cùng trốn mưa dưới hiên nhà, chuyện gì xảy ra?"]
    leaked = _row(
        held_out[0],
        "Con gà thường nép sát vách cho khỏi ướt lông, còn con mèo hay nhảy lên bậc cao hơn.",
    )
    rep = audit_dialogue_dataset([leaked], held_out_prompts=held_out)
    assert not rep.passed
    assert "held_out_prompt_leak" in rep.drop_reasons

    # Held-out ISE name leak check (only in ISE role-binding rows)
    ise_leak = _row(
        "Chào Meiiie, mình là Hoàng nha!",
        "Chào Hoàng, mình là Meiiie, rất vui trò chuyện cùng bạn tối nay.",
        source="sft_v14_ise_role_binding",
    )
    rep_ise = audit_dialogue_dataset([ise_leak])
    assert not rep_ise.passed
    assert "held_out_ise_name_leak" in rep_ise.drop_reasons


def test_natural_nam_cao_vietnamese_dialogue_passes_with_zero_false_positives() -> None:
    clean_rows = [
        {
            "source": "vn_literary_dialogue_clean",
            "messages": [
                {"role": "user", "content": "Kể một cảnh sáng sớm ở quán nước đầu ngõ đi Meiiie."},
                {
                    "role": "assistant",
                    "content": (
                        "Hồi nhỏ, sáng sớm tôi hay ra quán bà Tư đầu ngõ ngồi. "
                        "Bà rót cho ly trà nóng bốc khói, cái bàn gỗ thấp cũ mòn, mấy ông hàng xóm ngồi bàn chuyện gạo nước râm ran."
                    ),
                },
                {"role": "user", "content": "Nghe đời thật, thế buổi chiều quán bà Tư có khác không?"},
                {
                    "role": "assistant",
                    "content": (
                        "Chiều xuống thì thưa khách hơn, chỉ còn bác xe ôm ghé uống cốc nước chè đợi cuốc muộn, "
                        "nắng xiên qua mái tôn rọi thành vệt dài trên nền gạch ẩm."
                    ),
                },
            ],
        },
        _row(
            "Đi rửa xe thì nên đi bộ hay đi xe?",
            "Phải đi xe chứ, vì thứ cần rửa là chiếc xe! Nếu bạn đi bộ tới tiệm rồi để xe ở nhà thì thợ lấy gì mà rửa.",
        ),
    ]
    audit_rep = audit_dialogue_dataset(clean_rows)
    assert audit_rep.passed, f"Unexpected false positive: {audit_rep.violations}"
    assert audit_rep.kept_rows == 2


def test_purge_then_audit_is_idempotent_on_mixed_dirty_batch() -> None:
    dirty = [
        _row("thế hả?", POISONED_TEMPLATES_SFT_V8[8], source="vn_multiturn_natural_synth_v81"),
        _row("tạm biệt", POISONED_TEMPLATES_SFT_V8[13], source="clean_chat"),
        _row("mưa quá", POISONED_TEMPLATES_SIMPO_V6[4], source="entity_correction"),
        _row("hỏi thật nè", "Cơm nguội rang trứng hành lá thêm chút nước mắm là món cứu đói khuya ngon nhất rồi.", source="clean_chat"),
        _row("trời nóng ghê", "Trưa hè oi bức thế này chỉ thèm cốc nước mía đá lạnh ngồi dưới tán cây sấu thôi.", source="clean_chat"),
    ]
    cleaned, purge_rep = purge_dialogue_dataset(dirty)
    assert len(cleaned) == 2
    assert purge_rep.dropped_rows == 3
    final_audit = audit_dialogue_dataset(cleaned)
    assert final_audit.passed
    assert final_audit.kept_rows == 2


def test_preference_pair_audit_blocks_poisoned_chosen_and_accepts_clean_pairs() -> None:
    good_pair = {
        "prompt": "thật không đó ba?",
        "chosen": "Thật chứ đùa đâu, nếu bạn thấy chỗ nào cấn cứ chỉ thẳng ra để mình kiểm lại ngay.",
        "rejected": POISONED_TEMPLATES_SFT_V8[8],
    }
    bad_pair = {
        "prompt": "thật không đó ba?",
        "chosen": POISONED_TEMPLATES_SFT_V8[8],
        "rejected": "Thật đó bạn.",
    }
    assert audit_preference_pairs([good_pair]).passed
    rep_bad = audit_preference_pairs([bad_pair])
    assert not rep_bad.passed
    assert "poisoned_exact_template" in rep_bad.drop_reasons


def test_stage2_pretraining_packer_blocks_legacy_sft_v8_fossilization() -> None:
    """Research #45 regression lock: pretraining/annealing packer MUST reject sft_v8 templates."""
    from meiiie.pack_meiiie_1b_v4_stage2_corpus import format_direct_chat_document

    poisoned_row = _row("hả?", POISONED_TEMPLATES_SFT_V8[8], source="vn_multiturn_natural_synth_v81")
    assert format_direct_chat_document(poisoned_row) == ""

    poisoned_qa = {"question_vi": "thế hả?", "answer_vi": POISONED_TEMPLATES_SFT_V8[10]}
    assert format_direct_chat_document(poisoned_qa) == ""

    clean_row = _row(
        "Chiều mưa ở xóm nhỏ có gì đáng nhớ?",
        "Mùi đất ẩm bốc lên sau cơn rào đầu mùa và tiếng chén trà đặt khẽ xuống bàn gỗ cũ.",
        source="vn_literary_clean",
    )
    packed = format_direct_chat_document(clean_row)
    assert packed.startswith("<|hoithoai|><|user|>") and "<|assistant|>" in packed
