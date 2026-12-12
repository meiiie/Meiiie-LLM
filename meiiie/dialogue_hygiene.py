"""Deterministic dialogue & preference-pair hygiene gate for Meiiie 2 (v5).

Encodes every forensic lesson from Research #39 and Research #44 directly into
executable contracts (zero prose-only rules):
  1. Purges 100% of legacy synthetic multi-turn boilerplate from `build_sft_v8.py`
     (18 canned ack/close replies repeated 106x-221x) and `simpo_v6` `entity_correction`
     (5 canned empathy replies repeated 27x-28x).
  2. Blocks English-translated AI slop, fake persona/bio leaks, corrupted tokens,
     user-prompt echoes, and broken speaker alternation.
  3. Enforces BOTH exact-reply deduplication (`max_exact_reply_repeat`) AND
     normalized 55-character prefix deduplication (`max_prefix55_repeat`) so
     suffix-tag variants cannot sneak cloned templates past exact counting.
  4. Enforces strict zero-leakage against held-out evaluation prompts and
     held-out Zero-Init ISE test names.
"""
from __future__ import annotations

import collections
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from meiiie.vn_naturalness_gate import logic_flags

BANNED_SOURCES: frozenset[str] = frozenset({
    "vn_multiturn_natural_synth_v81",
    "viquad2_unanswerable",
    "vn_public_books_sft_v1",
    "vn_geo_2025_2026_v1",
    "vn_core_math_v10",
    "vn_practical_writing_v1",
})

# All 18 exact legacy build_sft_v8.py multi-turn ack/close templates
POISONED_TEMPLATES_SFT_V8: tuple[str, ...] = (
    "Đúng rồi đó bạn, ngoài điểm đó ra thực tế còn phụ thuộc thêm vào từng hoàn cảnh cụ thể nữa.",
    "Ừ, hiểu được mấu chốt đó sẽ thấy chuyện này khá đơn giản và dễ nhớ.",
    "Đúng vậy đó bạn. Điểm thú vị là nhiều người hay bỏ qua chi tiết nhỏ này.",
    "Chuẩn rồi bạn nhé, nắm nguyên lý chính là áp dụng được ngay trong đời sống.",
    "Ừ đúng rồi, nghe qua có vẻ nhỏ nhưng lại tạo khác biệt khá rõ khi làm thực tế.",
    "Đúng thế bạn, có dịp để ý thử ngoài đời là thấy ngay.",
    "Chính xác đó bạn. Nhiều khi chỉ cần chỉnh một bước nhỏ như vậy thôi là kết quả đã khác hẳn.",
    "Ừ bạn nhé, nắm ý chính đó trước là ổn rồi.",
    "Đúng rồi, phần lớn mọi người cũng bất ngờ khi lần đầu nghe giải thích theo cách này.",
    "Ừ, nhớ mẹo gọn vậy là đủ dùng rồi bạn.",
    "Đúng vậy, cứ giữ đúng nguyên tắc đó là ít bị nhầm lẫn hơn hẳn.",
    "Chuẩn luôn bạn! Thử áp dụng vài lần sẽ thấy quen tay ngay.",
    "Không có gì đâu bạn! Lúc nào cần trao đổi thêm hay muốn viết vài dòng tiếng Việt cứ nhắn Meiiie nhé.",
    "Rất vui được hỗ trợ bạn! Chúc bạn một ngày nhẹ nhàng và nhiều niềm vui.",
    "Không có chi bạn nhé! Khi nào có câu hỏi mới cứ quay lại trò chuyện cùng mình.",
    "Cảm ơn bạn đã trò chuyện cùng Meiiie nhé. Cần giúp gì thêm cứ gọi mình bất cứ lúc nào!",
    "Ổn áp luôn bạn! Chúc bạn mọi việc suôn sẻ, hẹn gặp lại bạn ở câu hỏi tới nhé.",
    "Luôn sẵn sàng hỗ trợ bạn nhé! Nếu cần tra cứu, giải thích hay làm vài câu thơ cứ nhắn mình.",
)

# All 5 canned filler replies caught by forensic census in simpo_v6 entity_correction (27x-28x each)
POISONED_TEMPLATES_SIMPO_V6: tuple[str, ...] = (
    "Nghe tả thôi đã thấy sinh động và vui cửa vui nhà rồi.",
    "Nghe mát lòng quá, nhâm nhi cà phê sữa đá lúc nghỉ tay thì tuyệt.",
    "Ừ, thời tiết oi bức thật, bạn nhớ uống đủ nước cho đỡ mệt nhé.",
    "Cố gắng sắp xếp nghỉ xen kẽ kẻo quá sức bạn nhé.",
    "Đúng rồi, ra ngoài bạn nhớ mang theo áo mưa cho yên tâm nhé.",
)

# Hollow/legacy hallucination replies observed on live Meiiie Ngo 1.2 chat
POISONED_TEMPLATES_MISC: tuple[str, ...] = (
    "Đúng vậy, chúng tôi được biên soạn để hỗ trợ việc đọc và ghi chú. Nếu bạn muốn đưa nội dung, hình ảnh hoặc âm thanh về sau, vui lòng liên hệ nhé.",
    "Không có gì đâu! Bạn cứ thoải mái sử dụng ngôn ngữ của bạn!",
    "Mình là mô hình ngôn ngữ tiếng Việt được team Neko Core xây dựng từ năm 2017.",
)

ALL_POISONED_TEMPLATES: tuple[str, ...] = (
    POISONED_TEMPLATES_SFT_V8 + POISONED_TEMPLATES_SIMPO_V6 + POISONED_TEMPLATES_MISC
)

BANNED_ASSISTANT_SUBSTRINGS: tuple[str, ...] = (
    # sft_v8 ack/close stems
    "phần lớn mọi người cũng bất ngờ",
    "nhiều người hay bỏ qua chi tiết nhỏ",
    "ngoài điểm đó ra thực tế còn phụ thuộc",
    "hiểu được mấu chốt đó sẽ thấy chuyện này",
    "nắm nguyên lý chính là áp dụng được ngay",
    "tạo khác biệt khá rõ khi làm thực tế",
    "có dịp để ý thử ngoài đời là thấy ngay",
    "chỉ cần chỉnh một bước nhỏ như vậy thôi",
    "nắm ý chính đó trước là ổn rồi",
    "nhớ mẹo gọn vậy là đủ dùng rồi",
    "cứ giữ đúng nguyên tắc đó là ít bị nhầm lẫn",
    "thử áp dụng vài lần sẽ thấy quen tay ngay",
    "một ngày nhẹ nhàng và nhiều niềm vui",
    "không có gì đâu bạn",
    "không có chi bạn nhé",
    "rất vui được hỗ trợ bạn",
    "luôn sẵn sàng hỗ trợ bạn nhé",
    "ổn áp luôn bạn",
    "hẹn gặp lại bạn ở câu hỏi tới",
    "cảm ơn bạn đã trò chuyện cùng meiiie nhé",
    "cần giúp gì thêm cứ gọi mình bất cứ lúc nào",
    # simpo_v6 entity_correction stems
    "nghe tả thôi đã thấy sinh động và vui cửa vui nhà",
    "nhâm nhi cà phê sữa đá lúc nghỉ tay thì tuyệt",
    "thời tiết oi bức thật, bạn nhớ uống đủ nước",
    "cố gắng sắp xếp nghỉ xen kẽ kẻo quá sức",
    "ra ngoài bạn nhớ mang theo áo mưa cho yên tâm",
    # generic AI slop & legacy corpus leaks
    "chúng tôi được biên soạn để hỗ trợ",
    "biên soạn để hỗ trợ việc đọc",
    "đoạn trích không nêu chi tiết này",
    "đoạn văn không đề cập đến thông tin này",
    "trong đoạn văn trên không có thông tin để trả lời",
    "như một trợ lý ai",
    "là một trợ lý ai",
    "với tư cách là một ai",
    "với tư cách là ai",
    "là một mô hình ngôn ngữ",
    "mô hình ngôn ngữ lớn",
    "tôi là trí tuệ nhân tạo",
    "dưới góc độ là một ai",
    "hy vọng điều này giúp ích",
    "hi vọng điều này giúp ích",
    "xây dựng từ năm 2017",
    "xây dựng từ năm 2018",
    "xây dựng từ năm 2019",
    "cộng đồng mô hình ngôn ngữ tiếng việt tự do",
)

DEFAULT_HELD_OUT_ISE_NAMES: tuple[str, ...] = ("Hoàng", "Lan", "Tuấn", "An", "Mèo Béo", "Kiệt")

CORRUPT_TOKEN_RE = re.compile(
    r"\.[a-z]{5,}|namespace|__\w+__|\\u[0-9a-f]{4}|[\u200b\ufeff]",
    re.IGNORECASE,
)
WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Unicode NFC + lowercase + collapsed whitespace for deterministic matching."""
    return WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def prefix_signature(text: str, length: int = 55) -> str:
    """Normalized prefix key to catch suffix-tag template clones."""
    normed = normalize_text(text)
    return normed[:length]


def build_name_regex(names: Iterable[str]) -> re.Pattern[str] | None:
    cleaned = [re.escape(n.strip()) for n in names if n and n.strip()]
    if not cleaned:
        return None
    return re.compile(
        r"(?<![A-Za-zÀ-ỹĐđ])(?:" + "|".join(cleaned) + r")(?![A-Za-zÀ-ỹĐđ])",
        re.IGNORECASE,
    )


_POISONED_EXACT_SET: frozenset[str] = frozenset(normalize_text(t) for t in ALL_POISONED_TEMPLATES)
_BANNED_SUBS_NORM: tuple[str, ...] = tuple(normalize_text(s) for s in BANNED_ASSISTANT_SUBSTRINGS)


@dataclass
class HygieneReport:
    total_rows: int
    kept_rows: int
    dropped_rows: int
    total_assistant_turns: int
    max_exact_reply_repeat: int
    max_prefix55_repeat: int
    drop_reasons: dict[str, int] = field(default_factory=dict)
    top_exact_repeats: list[tuple[str, int]] = field(default_factory=list)
    top_prefix55_repeats: list[tuple[str, int]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def scan_assistant_turn(
    content: str,
    prev_user: str = "",
    *,
    min_chars: int = 16,
    allow_short: bool = False,
    check_naturalness: bool = True,
) -> tuple[str, ...]:
    """Return deterministic hygiene violation tags for a single assistant reply."""
    raw = str(content or "").strip()
    if not raw:
        return ("empty_assistant",)
    flags: list[str] = []
    if CORRUPT_TOKEN_RE.search(raw):
        flags.append("corrupt_token")
    normed = normalize_text(raw)
    if normed in _POISONED_EXACT_SET:
        flags.append("poisoned_exact_template")
    for sub in _BANNED_SUBS_NORM:
        if sub in normed:
            flags.append(f"banned_substring:{sub[:32]}")
            break
    if not allow_short and len(raw) < min_chars:
        flags.append("too_short_reply")
    if prev_user:
        u_norm = normalize_text(prev_user)
        if len(u_norm) >= 16 and normed == u_norm:
            flags.append("exact_prompt_echo")
    if check_naturalness:
        nat = logic_flags(raw, prev_user)
        for nf in nat:
            if nf in {"canned_open", "translationese", "short_cycle", "repeat_3gram", "repeat_4gram", "stuck_stem", "prompt_echo"}:
                flags.append(f"naturalness:{nf}")
    return tuple(flags)


def scan_dialogue_row(
    row: dict[str, Any],
    *,
    min_asst_chars: int = 16,
    held_out_exact: set[str] | None = None,
    held_out_ise_re: re.Pattern[str] | None = None,
    check_naturalness: bool = True,
) -> tuple[str, ...]:
    """Audit a single chat JSONL row for source, role, template, slop, and leak violations."""
    flags: list[str] = []
    src = str(row.get("source") or "unknown")
    if src in BANNED_SOURCES:
        flags.append(f"banned_source:{src}")
    msgs = row.get("messages") or []
    if len(msgs) < 2:
        return (*flags, "too_few_messages")

    expected_role = "user"
    prev_user = ""
    has_asst = False
    allow_short = src in {"verified_luc_bat", "vn_strict_luc_bat_4line_v81", "curated_identity"}

    for m in msgs:
        role = str(m.get("role") or "")
        if role not in {"user", "assistant"}:
            flags.append(f"invalid_role:{role}")
            continue
        if role != expected_role:
            flags.append("broken_role_alternation")
        expected_role = "assistant" if role == "user" else "user"

        content = str(m.get("content") or "").strip()
        if not content:
            flags.append(f"empty_{role}")
            continue
        if CORRUPT_TOKEN_RE.search(content):
            flags.append("corrupt_token")

        normed = normalize_text(content)
        if held_out_exact and normed in held_out_exact:
            flags.append("held_out_prompt_leak")

        if role == "user":
            prev_user = content
        else:
            has_asst = True
            t_flags = scan_assistant_turn(
                content,
                prev_user,
                min_chars=min_asst_chars,
                allow_short=allow_short,
                check_naturalness=check_naturalness,
            )
            flags.extend(t_flags)

    if not has_asst:
        flags.append("no_assistant_turn")
    if msgs[-1].get("role") != "assistant":
        flags.append("dangling_user_turn")

    if held_out_ise_re is not None and ("ise" in src.lower() or "role_binding" in src.lower()):
        joined = " ".join(str(m.get("content") or "") for m in msgs)
        if held_out_ise_re.search(joined):
            flags.append("held_out_ise_name_leak")

    # Deduplicate flags preserving order
    return tuple(dict.fromkeys(flags))


def purge_dialogue_dataset(
    rows: Iterable[dict[str, Any]],
    *,
    max_exact_repeat: int = 3,
    max_prefix55_repeat: int = 6,
    min_asst_chars: int = 16,
    held_out_prompts: Iterable[str] = (),
    held_out_ise_names: Iterable[str] = DEFAULT_HELD_OUT_ISE_NAMES,
    check_naturalness: bool = True,
) -> tuple[list[dict[str, Any]], HygieneReport]:
    """Deterministically purge contaminated rows and enforce exact + prefix frequency caps."""
    held_out_exact = {normalize_text(p) for p in held_out_prompts if p and len(normalize_text(p)) >= 10}
    held_out_ise_re = build_name_regex(held_out_ise_names)

    kept: list[dict[str, Any]] = []
    drop_reasons: collections.Counter[str] = collections.Counter()
    exact_counts: collections.Counter[str] = collections.Counter()
    prefix_counts: collections.Counter[str] = collections.Counter()
    total_rows = 0

    for row in rows:
        total_rows += 1
        flags = scan_dialogue_row(
            row,
            min_asst_chars=min_asst_chars,
            held_out_exact=held_out_exact,
            held_out_ise_re=held_out_ise_re,
            check_naturalness=check_naturalness,
        )
        if flags:
            drop_reasons[flags[0]] += 1
            continue

        asst_normed = [
            normalize_text(str(m.get("content") or ""))
            for m in row["messages"]
            if m.get("role") == "assistant"
        ]
        asst_prefixes = [prefix_signature(a, 55) for a in asst_normed if len(a) >= 24]

        if any(exact_counts[a] >= max_exact_repeat for a in asst_normed):
            drop_reasons["exact_reply_repeat_cap"] += 1
            continue
        if any(prefix_counts[p] >= max_prefix55_repeat for p in asst_prefixes):
            drop_reasons["prefix55_clone_cap"] += 1
            continue

        for a in asst_normed:
            exact_counts[a] += 1
        for p in asst_prefixes:
            prefix_counts[p] += 1
        kept.append(row)

    total_asst = sum(exact_counts.values())
    max_exact = exact_counts.most_common(1)[0][1] if exact_counts else 0
    max_pref = prefix_counts.most_common(1)[0][1] if prefix_counts else 0

    report = HygieneReport(
        total_rows=total_rows,
        kept_rows=len(kept),
        dropped_rows=total_rows - len(kept),
        total_assistant_turns=total_asst,
        max_exact_reply_repeat=max_exact,
        max_prefix55_repeat=max_pref,
        drop_reasons=dict(drop_reasons.most_common()),
        top_exact_repeats=exact_counts.most_common(5),
        top_prefix55_repeats=prefix_counts.most_common(5),
        violations=[],
    )
    return kept, report


def audit_dialogue_dataset(
    rows: Iterable[dict[str, Any]],
    *,
    max_exact_repeat: int = 3,
    max_prefix55_repeat: int = 6,
    min_asst_chars: int = 16,
    held_out_prompts: Iterable[str] = (),
    held_out_ise_names: Iterable[str] = DEFAULT_HELD_OUT_ISE_NAMES,
    check_naturalness: bool = True,
) -> HygieneReport:
    """Strictly verify a dialogue dataset; populates `report.violations` on any breach."""
    held_out_exact = {normalize_text(p) for p in held_out_prompts if p and len(normalize_text(p)) >= 10}
    held_out_ise_re = build_name_regex(held_out_ise_names)

    total_rows = 0
    bad_rows = 0
    drop_reasons: collections.Counter[str] = collections.Counter()
    exact_counts: collections.Counter[str] = collections.Counter()
    prefix_counts: collections.Counter[str] = collections.Counter()
    violations: list[str] = []

    for idx, row in enumerate(rows):
        total_rows += 1
        flags = scan_dialogue_row(
            row,
            min_asst_chars=min_asst_chars,
            held_out_exact=held_out_exact,
            held_out_ise_re=held_out_ise_re,
            check_naturalness=check_naturalness,
        )
        if flags:
            bad_rows += 1
            for f in flags:
                drop_reasons[f] += 1
            if len(violations) < 25:
                violations.append(f"row[{idx}] ({row.get('source', 'unknown')}): {flags[0]}")
        for m in row.get("messages") or []:
            if m.get("role") == "assistant":
                a = normalize_text(str(m.get("content") or ""))
                if a:
                    exact_counts[a] += 1
                    if len(a) >= 24:
                        prefix_counts[prefix_signature(a, 55)] += 1

    max_exact = exact_counts.most_common(1)[0][1] if exact_counts else 0
    max_pref = prefix_counts.most_common(1)[0][1] if prefix_counts else 0
    if max_exact > max_exact_repeat:
        txt, cnt = exact_counts.most_common(1)[0]
        violations.append(f"exact_reply_repeat={cnt} > {max_exact_repeat}: {txt[:80]!r}")
    if max_pref > max_prefix55_repeat:
        txt, cnt = prefix_counts.most_common(1)[0]
        violations.append(f"prefix55_clone_repeat={cnt} > {max_prefix55_repeat}: {txt!r}")

    return HygieneReport(
        total_rows=total_rows,
        kept_rows=total_rows - bad_rows,
        dropped_rows=bad_rows,
        total_assistant_turns=sum(exact_counts.values()),
        max_exact_reply_repeat=max_exact,
        max_prefix55_repeat=max_pref,
        drop_reasons=dict(drop_reasons.most_common()),
        top_exact_repeats=exact_counts.most_common(5),
        top_prefix55_repeats=prefix_counts.most_common(5),
        violations=violations,
    )


def audit_preference_pairs(
    pairs: Iterable[dict[str, Any]],
    *,
    max_exact_chosen_repeat: int = 4,
    max_prefix55_chosen_repeat: int = 8,
    held_out_prompts: Iterable[str] = (),
) -> HygieneReport:
    """Audit SimPO/DPO preference pairs: `chosen` must be 100% clean, `rejected` must differ."""
    held_out_exact = {normalize_text(p) for p in held_out_prompts if p and len(normalize_text(p)) >= 10}
    total_rows = 0
    bad_rows = 0
    drop_reasons: collections.Counter[str] = collections.Counter()
    exact_chosen: collections.Counter[str] = collections.Counter()
    prefix_chosen: collections.Counter[str] = collections.Counter()
    violations: list[str] = []

    for idx, pair in enumerate(pairs):
        total_rows += 1
        prompt = str(pair.get("prompt") or "")
        msgs = pair.get("messages") or []
        if not prompt and msgs:
            prompt = str(msgs[-1].get("content") or "")
        chosen = str(pair.get("chosen") or "").strip()
        rejected = str(pair.get("rejected") or "").strip()

        row_flags: list[str] = []
        if held_out_exact and normalize_text(prompt) in held_out_exact:
            row_flags.append("held_out_prompt_leak")
        if not chosen or not rejected:
            row_flags.append("empty_chosen_or_rejected")
        elif normalize_text(chosen) == normalize_text(rejected):
            row_flags.append("identical_chosen_rejected")
        else:
            row_flags.extend(scan_assistant_turn(chosen, prompt, min_chars=16))

        # Also check prior assistant turns inside multi-turn context if present
        prev_u = ""
        for m in msgs:
            if m.get("role") == "user":
                prev_u = str(m.get("content") or "")
            elif m.get("role") == "assistant":
                row_flags.extend(scan_assistant_turn(str(m.get("content") or ""), prev_u, min_chars=12))

        if row_flags:
            bad_rows += 1
            drop_reasons[row_flags[0]] += 1
            if len(violations) < 25:
                violations.append(f"pair[{idx}]: {row_flags[0]}")

        cn = normalize_text(chosen)
        if cn:
            exact_chosen[cn] += 1
            if len(cn) >= 24:
                prefix_chosen[prefix_signature(cn, 55)] += 1

    max_exact = exact_chosen.most_common(1)[0][1] if exact_chosen else 0
    max_pref = prefix_chosen.most_common(1)[0][1] if prefix_chosen else 0
    if max_exact > max_exact_chosen_repeat:
        txt, cnt = exact_chosen.most_common(1)[0]
        violations.append(f"chosen_exact_repeat={cnt} > {max_exact_chosen_repeat}: {txt[:80]!r}")
    if max_pref > max_prefix55_chosen_repeat:
        txt, cnt = prefix_chosen.most_common(1)[0]
        violations.append(f"chosen_prefix55_repeat={cnt} > {max_prefix55_chosen_repeat}: {txt!r}")

    return HygieneReport(
        total_rows=total_rows,
        kept_rows=total_rows - bad_rows,
        dropped_rows=bad_rows,
        total_assistant_turns=sum(exact_chosen.values()),
        max_exact_reply_repeat=max_exact,
        max_prefix55_repeat=max_pref,
        drop_reasons=dict(drop_reasons.most_common()),
        top_exact_repeats=exact_chosen.most_common(5),
        top_prefix55_repeats=prefix_chosen.most_common(5),
        violations=violations,
    )
