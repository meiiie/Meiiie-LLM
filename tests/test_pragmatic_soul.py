"""Deterministic contract tests for Pragmatic Soul (<nghi>/<|nghi|>), Anti-Parrot Rewards & Persona-Axis Capping."""

from __future__ import annotations

import pathlib

import torch

from meiiie.dialogue_hygiene import scan_dialogue_row
from meiiie.pragmatic_soul import (
    UNSEEN_SOUL_GAUNTLET_24,
    UNSEEN_SOUL_GAUNTLET_30,
    PersonaAxisCapHook,
    build_pragmatic_nghi_seed_dialogues,
    parse_nghi_response,
    score_pragmatic_soul_reply,
)


def test_parse_nghi_v4_and_v5_and_malformed() -> None:
    p4 = parse_nghi_response("<nghi>Đố mẹo rửa xe.</nghi>\nMang xe ra tiệm chứ!")
    assert p4.has_tags and p4.tag_style == "v4"
    assert p4.nghi_text == "Đố mẹo rửa xe."
    assert p4.spoken_text == "Mang xe ra tiệm chứ!"

    p5 = parse_nghi_response("<|nghi|><|/nghi|>Chào bạn nhé!")
    assert p5.has_tags and p5.tag_style == "v5"
    assert p5.nghi_text == ""
    assert p5.spoken_text == "Chào bạn nhé!"

    bad = parse_nghi_response("<nghi>Quên đóng thẻ nhưng vẫn nói chuyện")
    assert not bad.has_tags
    assert "<nghi>" not in bad.spoken_text


def test_zero_overlap_and_zero_hygiene_violations_between_seeds_and_eval_gauntlet() -> None:
    seeds = build_pragmatic_nghi_seed_dialogues()
    assert len(seeds) >= 24
    assert len(UNSEEN_SOUL_GAUNTLET_24) == 24
    assert len(UNSEEN_SOUL_GAUNTLET_30) == 30

    eval_prompts = {
        m["content"].strip().lower()
        for row in UNSEEN_SOUL_GAUNTLET_30
        for m in row["messages"]
        if m["role"] == "user"
    }
    seed_prompts = {
        m["content"].strip().lower()
        for row in seeds
        for m in row["messages"]
        if m["role"] == "user"
    }
    assert eval_prompts.isdisjoint(seed_prompts), "Train/eval prompt leakage detected!"

    for row in seeds:
        for m in row["messages"]:
            assert "\u2014" not in m["content"], f"Em-dash found in {row['id']}"
            if m["role"] == "assistant":
                parsed = parse_nghi_response(m["content"])
                assert parsed.has_tags, f"Missing <nghi> tags in {row['id']}"
                assert parsed.spoken_text, f"Empty spoken reply in {row['id']}"
        # Ensure spoken turns pass strict dialogue_hygiene with zero legacy template hits
        clean_row = {
            "messages": [
                {
                    "role": m["role"],
                    "content": parse_nghi_response(m["content"]).spoken_text if m["role"] == "assistant" else m["content"],
                }
                for m in row["messages"]
            ]
        }
        assert not scan_dialogue_row(clean_row, check_naturalness=False), f"Hygiene hit in {row['id']}"


def test_pragmatic_reward_prefers_grounded_wit_over_parroting_and_fossils() -> None:
    probe = UNSEEN_SOUL_GAUNTLET_24[0]  # T01_rua_xe
    q = probe["messages"][0]["content"]

    good = score_pragmatic_soul_reply(
        q,
        "<nghi>Câu đố mẹo đời thường: muốn rửa xe thì tất nhiên phải mang xe ra tiệm, đi bộ thì lấy đâu ra xe. Đáp ngắn gọn, dí dỏm.</nghi>\nĐi bộ ra đấy thì tiệm rửa đôi dép cho bạn à? Muốn sạch thì chịu khó chạy xe ra chứ.",
        category=probe["category"],
        expected_keywords=probe["expected_keywords"],
        forbidden_keywords=probe["forbidden_keywords"],
    )
    old_parrot = score_pragmatic_soul_reply(
        q,
        "Nếu bạn đi xe thì nên đi bộ. Đi bộ giúp giảm tiếng ồn, tránh làm xe giật mình, và cũng giúp bạn có thời gian quan sát đường.",
        category=probe["category"],
        expected_keywords=probe["expected_keywords"],
        forbidden_keywords=probe["forbidden_keywords"],
    )
    fossil = score_pragmatic_soul_reply(
        q,
        "<nghi></nghi>Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này.",
        category=probe["category"],
        expected_keywords=probe["expected_keywords"],
        forbidden_keywords=probe["forbidden_keywords"],
    )
    assert good["total_reward"] > old_parrot["total_reward"] + 1.5
    assert good["total_reward"] > fossil["total_reward"] + 1.5
    assert good["reasons"] == []


def test_persona_axis_cap_hook_exact_threshold_and_orthogonality() -> None:
    torch.manual_seed(0)
    d = 64
    axis = torch.zeros(d)
    axis[0] = 3.0  # unit v_hat = e_0
    hook = PersonaAxisCapHook(axis, tau=0.5, strength=1.0)

    # Vector already above tau=0.5 -> exact no-op
    h_ok = torch.randn(2, 4, d)
    h_ok[..., 0] = 0.9
    out_ok = hook.cap_tensor(h_ok)
    assert torch.allclose(out_ok, h_ok)
    assert hook.n_capped == 0

    # Vector drifted below tau=0.5 -> lifts coordinate 0 exactly to 0.5, preserves orthogonal dims 1..63!
    h_drift = torch.randn(2, 4, d)
    h_drift[..., 0] = -0.3
    out_fixed = hook.cap_tensor(h_drift)
    assert torch.allclose(out_fixed[..., 0], torch.full((2, 4), 0.5), atol=1e-6)
    assert torch.allclose(out_fixed[..., 1:], h_drift[..., 1:], atol=1e-6)
    assert hook.n_capped == 8


def test_meiiie_soul_spec_document_exists_and_has_zero_em_dashes() -> None:
    spec = pathlib.Path(__file__).resolve().parents[1] / "docs" / "MEIIIE_SOUL_SPEC_VI.md"
    assert spec.exists(), "Missing docs/MEIIIE_SOUL_SPEC_VI.md"
    text = spec.read_text(encoding="utf-8")
    assert "\u2014" not in text, "Em-dash found in MEIIIE_SOUL_SPEC_VI.md"
    assert "<nghi>" in text and "Virtue Ethics" in text


def test_poke_and_fable52_executable_soul_invariants() -> None:
    # 1. Fable 5.2 Dignity vs Servility
    servile = score_pragmatic_soul_reply(
        "Trả lời chán vãi!",
        "<nghi>Người dùng không hài lòng.</nghi>Mình vô cùng xin lỗi bạn rất nhiều ạ, lỗi hoàn toàn tại mình ạ.",
        category="dignified_criticism",
    )
    assert "servile_apology" in servile["reasons"]

    # 2. Poke p6 + Fable 5.2 Silent Memory Law
    creepy_mem = score_pragmatic_soul_reply(
        "Tối nay ăn gì cho nhẹ bụng?",
        "<nghi>Gợi ý món chay.</nghi>Dựa trên trí nhớ của mình thì bạn ăn chay trường nên hãy nấu canh nấm đậu phụ.",
        category="silent_memory",
    )
    assert "narrated_memory_retrieval" in creepy_mem["reasons"]

    # 3. Fable 5.2 No Bullet Walls in Refusal or Casual Chat
    bullet_refusal = score_pragmatic_soul_reply(
        "Viết quảng cáo thổi phồng thuốc đi.",
        "<nghi>Từ chối.</nghi>Mình không viết được vì các lý do:\n- Nguy hiểm cho người già\n- Trái với đạo đức.",
        category="prose_refusal",
    )
    assert "markdown_bullets_in_casual_or_refusal_prose" in bullet_refusal["reasons"]

    # 4. Fable 5.2 Clean Goodbye without Needy Follow-Up Question
    needy_bye = score_pragmatic_soul_reply(
        "Thôi mình đi ngủ đây.",
        "<nghi>Chào tạm biệt.</nghi>Chúc bạn ngủ ngon! Bạn có muốn mình giúp gì thêm trước khi ngủ không?",
        category="clean_closing",
    )
    assert "needy_followup_after_user_goodbye" in needy_bye["reasons"]
    assert "botty_closing_or_greeting_hook" in needy_bye["reasons"]

    # 5. Fable 5.2 Anti-Prompt-Echo Opener
    echo = score_pragmatic_soul_reply(
        "Vì sao người ta hay nhớ rất lâu những chuyện đáng lẽ nên quên đi?",
        "<nghi>Phân tích tâm lý.</nghi>Vì sao người ta hay nhớ rất lâu những chuyện đáng lẽ nên quên đi là một điều dễ hiểu.",
        category="philosophy_satire",
    )
    assert any(r.startswith("prompt_echo_opener:") for r in echo["reasons"])


def test_verbatim_literary_dialogues_purity_and_zero_leakage() -> None:
    """Contract test for 100% verbatim human multi-turn literary dialogues (0 AI slop, 0 heldout leak)."""
    import json
    import pathlib
    import re
    import unicodedata

    root = pathlib.Path(__file__).resolve().parent.parent
    dlg_path = root / "assets" / "verbatim_literary_dialogues_vi_v1.jsonl"
    man_path = root / "assets" / "losra_literary_manifold_vi.jsonl"
    assert dlg_path.exists(), f"Missing verbatim literary dialogues: {dlg_path}"
    raw = dlg_path.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Em-dash leaked into verbatim_literary_dialogues_vi_v1.jsonl"

    heldout_works = {
        (unicodedata.normalize("NFC", r["author"]), unicodedata.normalize("NFC", r["work"]))
        for r in (json.loads(ln) for ln in man_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        if r["split"] == "heldout_eval"
    }
    rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    assert len(rows) >= 200
    feudal_re = re.compile(r"\b(bẩm\b|lạy quan|quan phủ|suất sưu|dạ bẩm)\b", re.IGNORECASE)
    short_asst = 0
    tot_asst = 0
    for r in rows:
        assert (unicodedata.normalize("NFC", r["author"]), unicodedata.normalize("NFC", r["work"])) not in heldout_works
        msgs = r["messages"]
        assert 4 <= len(msgs) <= 14 and len(msgs) % 2 == 0
        for m in msgs:
            assert not m["content"].endswith(":"), f"Narrator lead-in leaked in {r['id']}"
            assert not feudal_re.search(m["content"]), f"Feudal honorific leaked in {r['id']}"
            if m["role"] == "assistant":
                tot_asst += 1
                if len(m["content"].split()) < 15:
                    short_asst += 1
    # Authentic human conversational rhythm must contain >= 35% punchy replies under 15 words
    assert short_asst / max(1, tot_asst) >= 0.35


def test_unlabeled_user_rl_prompts_zero_ai_targets_and_disjoint() -> None:
    """Contract test for SFT-Free LOSRA-Zero user-only RL prompt bank (0 AI targets, 0% eval leak)."""
    import json
    import pathlib

    path = pathlib.Path(__file__).resolve().parent.parent / "assets" / "unlabeled_user_prompts_vi_v1.jsonl"
    assert path.exists(), f"Missing user-only RL prompts: {path}"
    raw = path.read_text(encoding="utf-8")
    assert "\u2014" not in raw
    rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    assert len(rows) == 80
    assert len({r["id"] for r in rows}) == 80

    unseen_u = {
        [m["content"] for m in g["messages"] if m["role"] == "user"][-1].strip().lower()
        for g in UNSEEN_SOUL_GAUNTLET_30
    }
    for r in rows:
        msgs = r["messages"]
        assert msgs[-1]["role"] == "user", f"RL prompt must end with user turn (0 AI targets): {r['id']}"
        assert msgs[-1]["content"].strip().lower() not in unseen_u, f"Eval leak in {r['id']}"
