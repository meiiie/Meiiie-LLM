"""Deterministic Vietnamese answer contracts. Only the poetry reward is graded."""

from __future__ import annotations

import ast
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from decimal import Decimal

from meiiie.eval_vn import repeated_trigram_fraction, vietnamese_ai_slop_hits
from meiiie.prosody import check_luc_bat, rhyme_kind, syllables
from meiiie.semantic_eval import has_self_contradiction, is_prompt_echo


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


_WORDS = re.compile(r"[^\W_]+")
_FILLER = re.compile(
    r"\b(?:là một (?:mô hình ngôn ngữ|trợ lý ảo|ai)|as an ai|"
    r"(?:hy|hi) vọng (?:điều này|câu trả lời này) (?:hữu ích|giúp ích)|chắc chắn rồi)\b|<\||\|>|\ufffd",
    flags=re.IGNORECASE,
)


def _invalid(prompt: str, reply: str) -> bool:
    return (
        not _WORDS.search(reply)
        or any(unicodedata.category(c).startswith("C") and not c.isspace() for c in reply)
        or bool(_FILLER.search(reply))
        or bool(vietnamese_ai_slop_hits(reply))
        or is_prompt_echo(prompt, reply)
        or has_self_contradiction(reply)
        or bool(re.fullmatch(r"(?:có|đúng)\s*(?:,|và|nhưng|hoặc)\s*không[.!]?", reply))
        or repeated_trigram_fraction(reply) > 0.25
    )


def luc_bat_verifiable_reward(text: str, min_lines: int = 4, prefix_lines: int = 0) -> float:
    """Deterministic, non-hackable RLVR reward in [-1.0, +1.0] for Vietnamese luc bat poetry.

    When `prefix_lines > 0` (e.g. 2-line prefix completion in GRPO-RSI), scores ONLY the newly
    generated couplet lines so a valid prefix + malformed suffix ("may\\ngio") cannot inherit
    free syllable/tone/rhyme credit from the prompt.
    """
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(raw_lines) < max(min_lines, prefix_lines + (2 if prefix_lines > 0 else 0)):
        return -1.0

    if prefix_lines > 0:
        prefix_part = raw_lines[:prefix_lines]
        new_lines = raw_lines[prefix_lines : prefix_lines + 2]
        if len(new_lines) < 2:
            return -1.0
        extra_lines = max(0, len(raw_lines) - (prefix_lines + 2))

        # 1. Exact 6/8 syllable meter strictly on the 2 newly generated lines
        expected_lens = (6, 8) if (prefix_lines % 2 == 0) else (8, 6)
        new_sylls = [syllables(ln) for ln in new_lines]
        syll_ok = sum(1 for sy, exp in zip(new_sylls, expected_lens, strict=True) if len(sy) == exp)
        syll_score = syll_ok / 2.0

        # 2. Tone & bang-contrast strictly on the 2 new lines (malformed lines count as full failures!)
        eval_poem = "\n".join(prefix_part + new_lines)
        rep = check_luc_bat(eval_poem)
        tone_fails = 0
        for idx_offset, (sy, exp) in enumerate(zip(new_sylls, expected_lens, strict=True)):
            line_idx = prefix_lines + idx_offset
            if len(sy) != exp:
                tone_fails += 3  # malformed line gets zero tone credit instead of skipping
            else:
                tone_fails += sum(
                    1 for v in rep.violations if v.line_index == line_idx and v.rule in {"tone", "bang_contrast"}
                )
        tone_score = max(0.0, 1.0 - tone_fails / 6.0)

        # 3. Fixed denominator of 2 new rhyme links:
        # Link A: last prefix line's 8th syllable -> new line 1's 6th syllable
        # Link B: new line 1's 6th syllable -> new line 2's 6th syllable
        rhyme_pts = 0.0
        prev_sy = syllables(prefix_part[-1])
        if len(prev_sy) == 8 and len(new_sylls[0]) == 6:
            m = rhyme_kind(prev_sy[7], new_sylls[0][5])
            rhyme_pts += 1.0 if m == "chinh" else (0.85 if m == "thong" else 0.0)
        if len(new_sylls[0]) == 6 and len(new_sylls[1]) == 8:
            m = rhyme_kind(new_sylls[0][5], new_sylls[1][5])
            rhyme_pts += 1.0 if m == "chinh" else (0.85 if m == "thong" else 0.0)
        rhyme_score = rhyme_pts / 2.0

        base = 0.35 * syll_score + 0.35 * tone_score + 0.30 * rhyme_score
        if syll_ok == 2 and tone_fails == 0 and rhyme_pts >= 1.7:
            base = min(1.0, base + 0.15)

        # Hard -1.0 anti-copying gate: normalized prefix echo or repeated line gets zero credit
        def norm_ln(s: str) -> str:
            return " ".join(s.lower().strip(".,;:!?\"' ").split())
        prefix_set = {norm_ln(ln) for ln in prefix_part}
        new_norms = [norm_ln(ln) for ln in new_lines]
        if any(n in prefix_set for n in new_norms) or len(set(new_norms)) < len(new_norms):
            return -1.0

        # Penalize extra trailing prose lines, repetition, and AI slop
        extra_penalty = min(0.4, 0.15 * extra_lines)
        new_text = "\n".join(new_lines)
        rep_penalty = min(0.8, 1.5 * repeated_trigram_fraction(eval_poem))
        slop_penalty = min(0.5, 0.25 * vietnamese_ai_slop_hits(new_text))
        return float(max(-1.0, min(1.0, base - extra_penalty - rep_penalty - slop_penalty)))

    # Full-stanza scoring mode (prefix_lines == 0)
    rep = check_luc_bat(text)
    if rep.lines < min_lines:
        return -1.0

    syll_violations = sum(1 for v in rep.violations if v.rule == "syllable_count")
    # Count malformed-length lines as 3 tone failures so short junk cannot game tone_score
    tone_violations = sum(1 for v in rep.violations if v.rule in {"tone", "bang_contrast"}) + 3 * syll_violations
    expected_rhyme_links = max(1, rep.lines - 1)
    syll_score = max(0.0, 1.0 - syll_violations / max(rep.lines, 1))
    tone_score = max(0.0, 1.0 - tone_violations / max(rep.lines * 3, 1))
    rhyme_score = min(1.0, (1.0 * rep.rhymes_chinh + 0.85 * rep.rhymes_thong) / expected_rhyme_links)

    base = 0.35 * syll_score + 0.35 * tone_score + 0.30 * rhyme_score
    if rep.compliant:
        base = min(1.0, base + 0.15)

    rep_penalty = min(0.8, 1.5 * repeated_trigram_fraction(text))
    slop_penalty = min(0.5, 0.25 * vietnamese_ai_slop_hits(text))
    return float(max(-1.0, min(1.0, base - rep_penalty - slop_penalty)))


def verify_luc_bat(full_poem: str, prefix_lines: int = 2) -> float:
    """Score a continuation using the existing prefix-aware training reward."""
    if type(prefix_lines) is not int or prefix_lines < 0:
        raise ValueError("prefix_lines must be a nonnegative integer")
    poem = unicodedata.normalize("NFC", full_poem)
    lines = [line for line in poem.splitlines() if line.strip()]
    # In prefix mode the training reward examines exactly one new couplet.
    if prefix_lines and len(lines) != prefix_lines + 2:
        return -1.0
    seen = set()
    for i, line in enumerate(lines):
        key = tuple(_WORDS.findall(_norm(line)))
        if i >= prefix_lines and (not key or key in seen):
            return -1.0
        seen.add(key)
    if _invalid("", _norm(" ".join(lines[prefix_lines:]))):
        return -1.0
    minimum = prefix_lines + 2 if prefix_lines else 4
    return luc_bat_verifiable_reward(poem, min_lines=minimum, prefix_lines=prefix_lines)


# Vietnamese thousands groups take precedence over a decimal point (120.000).
_GROUPED = r"[1-9][0-9]{0,2}(?:\.[0-9]{3})+"
_NUMBER = re.compile(rf"[+-]?(?:{_GROUPED}(?:,[0-9]+)?|[0-9]+(?:[.,][0-9]+)?)")
_SCALES = {"nghìn": 3, "ngàn": 3, "triệu": 6, "tỷ": 9}
_LABEL = re.compile(r"^(?:đáp số|đáp án|kết quả)(?:\s*:\s*| là\s+)")


def _quantity(text: str) -> Decimal | None:
    match = re.fullmatch(r"(.+?)(?: (nghìn|ngàn|triệu|tỷ))?", text)
    if not match or not _NUMBER.fullmatch(match[1]):
        return None
    digits = match[1]
    if "," in digits or re.fullmatch(rf"[+-]?{_GROUPED}", digits):
        digits = digits.replace(".", "").replace(",", ".")
    # Construct directly so wide integers never round under Decimal's active context.
    return Decimal(f"{digits}e{_SCALES.get(match[2], 0)}")


def verify_math_answer(prompt: str, reply: str, expected_num: int | float | Decimal | str,
                       unit: str | None = None, *, tol: float = 0) -> float:
    """Accept a single quantity, optional answer label and full stop.

    A supplied unit is required, with đồng/VND/VNĐ/₫ equivalent. Without a unit
    only a bare or scaled quantity is accepted. A well-formed wrong value earns
    -0.5. Extra claims, malformed replies and unit mismatches earn -1.
    """
    answer = _norm(reply)
    if _invalid(prompt, answer):
        return -1.0
    answer = _LABEL.sub("", answer).removesuffix(".").rstrip()
    if unit is not None:
        suffix = _norm(unit)
        if not suffix:
            raise ValueError("unit must be nonempty")
        units = ("đồng", "vnd", "vnđ", "₫") if suffix in {"đồng", "vnd", "vnđ", "₫"} else (suffix,)
        for spelling in units:
            if answer.endswith(spelling):
                answer = answer[:-len(spelling)].rstrip()
                break
        else:
            return -1.0
    value = _quantity(answer)
    if value is None:
        return -1.0
    expected = _quantity(_norm(expected_num)) if isinstance(expected_num, str) else Decimal(str(expected_num))
    if expected is None or not expected.is_finite():
        raise ValueError("expected_num must be a finite quantity")
    tolerance = Decimal(str(tol))
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("tol must be finite and nonnegative")
    return 1.0 if abs(value - expected) <= tolerance else -0.5


def math_reference_final(reference: str) -> str:
    """Extract the final statement from a curriculum reference, including legacy workings."""
    final = reference.strip().removesuffix(".").rsplit(". ", 1)[-1]
    return re.sub(r" \([^()]*=[^()]*\)$", "", final)


def verify_math_numeric(prompt: str, reply: str | None = None, reference: str | None = None,
                        family_id: str | None = None, *, expected=None, tol: float = 1e-6) -> bool | float:
    """Score an RLVR completion with expected=, or check a frozen math_logic_vn_v1 assistant turn.

    Accept the reference wording, its final answer without optional workings,
    or a concise quantity/name. Preserve paired results, units and list order.
    Form-constrained questions require the requested form even if the value matches.
    """
    if expected is not None:
        return verify_math_answer("", prompt, expected, tol=tol)
    if reply is None or reference is None or family_id is None:
        raise ValueError("Provide expected= or a full curriculum reference and family_id")
    answer = _norm(reply)
    gold = _norm(reference)
    kind = family_id.split("/")[-2]
    if not answer or not gold:
        return False
    if kind in {"digits", "yes_no", "list"}:
        return answer == gold
    if answer.removesuffix(".") == gold.removesuffix("."):
        return True
    # Grade the whole concluding claim. A number earlier in the working cannot
    # satisfy a wrong conclusion. Never remove parentheses from model output.
    answer = answer.removesuffix(".").rsplit(". ", 1)[-1]
    answer = _LABEL.sub("", re.sub(r"^vậy[, ]+", "", answer))
    final = re.sub(r"^vậy[, ]+", "", math_reference_final(gold))
    if answer.replace(" bằng ", " là ") == final.replace(" bằng ", " là "):
        return True
    if kind in {"height", "arrival", "quantity"}:
        subject = re.sub(r"^(?:cây|chồng vở) của ", "", final)
        return "," not in final and answer == subject.split()[0]
    first = re.search(r"[0-9]", final)
    if first is None:
        return False
    quantity = final[first.start():]
    if kind == "increase" and final.startswith("tăng thêm "):
        answer = re.sub(r"^phần tăng thêm (?:là|bằng) ", "", answer)
    if answer == quantity:
        return True
    # A single result may use an equivalent decimal/currency spelling. A
    # multi-part result (time, remainder, compound unit) must stay intact.
    single = re.fullmatch(r"([0-9]+) (.+)", quantity)
    if not single or re.search(r"[0-9]", single[2]):
        return False
    value, unit = single.groups()
    if unit == "nghìn đồng":
        return verify_math_answer(prompt, answer, int(value) * 1000, "đồng") == 1
    if answer == value:
        return True
    return verify_math_answer(prompt, answer, value, unit) == 1


def verify_math_value_only(prompt: str, reply: str, reference: str, family_id: str) -> bool:
    """Separate numeric-value oracle from strict format compliance.

    Returns True if `verify_math_numeric` passes OR if the concluding sentence states
    the exact gold numeric quantity (including nghìn đồng <-> 1000 đồng equivalence)
    even with natural Vietnamese prose framing like 'Số tiền giảm là 170 nghìn đồng.'.
    """
    if verify_math_numeric(prompt, reply, reference, family_id):
        return True
    answer = _norm(reply)
    gold = _norm(reference)
    kind = family_id.split("/")[-2]
    if not answer or not gold or kind in {"digits", "yes_no", "list", "height", "arrival", "quantity"}:
        return False
    final_gold = re.sub(r"^vậy[, ]+", "", math_reference_final(gold))
    m_gold = re.search(r"([0-9]+)\s+([^\d.,;]+)$", final_gold)
    if not m_gold:
        return False
    gold_val = int(m_gold.group(1))
    gold_unit = m_gold.group(2).strip()
    concluding = answer.removesuffix(".").rsplit(". ", 1)[-1]
    nums = [int(x.replace(".", "").replace(",", "")) for x in re.findall(r"\b\d+(?:[.,]\d{3})*\b", concluding)]
    if not nums:
        return False
    last_num = nums[-1]
    if last_num == gold_val:
        return True
    if gold_unit == "nghìn đồng" and last_num == gold_val * 1000:
        return True
    return False


def verify_format_constraint(prompt: str, reply: str, constraint_spec: str | Mapping) -> float:
    """Use a type name or {"type": name, "n": positive_integer} for counted constraints.

    Word limits count written tokens (Vietnamese space-separated syllables).
    Format alone cannot establish factual correctness.
    """
    spec = {"type": constraint_spec} if isinstance(constraint_spec, str) else constraint_spec
    kind = spec["type"]
    if kind in ("max_words", "exact_n_comma_items"):
        n = spec.get("n")
        if type(n) is not int or n < 1:
            raise ValueError("counted constraints require a positive integer n")
    elif kind not in ("one_word_yes_no", "single_number"):
        raise ValueError(f"unknown constraint: {kind}")

    answer = _norm(reply)
    if _invalid(prompt, answer):
        return -1.0
    if kind == "one_word_yes_no":
        ok = answer.removesuffix(".") in {"có", "không"}
    elif kind == "single_number":
        ok = bool(_NUMBER.fullmatch(answer))
    elif kind == "exact_n_comma_items":
        items = [item.strip() for item in answer.removesuffix(".").split(",")]
        ok = (len(set(items)) == len(items) == n
              and all(re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)*", item) for item in items))
    else:
        words = _WORDS.findall(answer)
        ok = len(words) <= n and (len(words) < 3 or len(set(words)) > 1)
    return 1.0 if ok else -1.0


def verify_format_constraints(completion: str, spec: Mapping, *, prompt: str = "") -> float:
    """All supplied constraints must hold. Word counts use written tokens."""
    if "type" in spec:
        if set(spec) - {"type", "n"}:
            raise ValueError("Unexpected keys for a typed format constraint")
        return verify_format_constraint(prompt, completion, spec)
    counts = {"exact_bullets", "exact_numbered_items", "max_words_per_bullet", "exact_sentences", "min_words", "max_words"}
    if not spec or set(spec) - counts - {"required_keywords", "forbidden_words"}:
        raise ValueError(f"Unknown or empty format spec: {spec}")
    for key in counts.intersection(spec):
        if type(spec[key]) is not int or spec[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if spec.get("min_words", 0) > spec.get("max_words", float("inf")):
        raise ValueError("Inverted word range")
    answer = _norm(completion)
    if _invalid(prompt, answer):
        return -1.0
    words = _WORDS.findall(answer)
    if not spec.get("min_words", 0) <= len(words) <= spec.get("max_words", float("inf")):
        return -1.0
    if "max_words_per_bullet" in spec and not {"exact_bullets", "exact_numbered_items"}.intersection(spec):
        raise ValueError("A per-item limit requires a list shape")
    if "exact_bullets" in spec or "exact_numbered_items" in spec:
        if "exact_bullets" in spec and "exact_numbered_items" in spec:
            raise ValueError("Conflicting list shapes")
        lines = [line.strip() for line in completion.splitlines() if line.strip()]
        if len(lines) != spec.get("exact_bullets", spec.get("exact_numbered_items")):
            return -1.0
        items = []
        for index, line in enumerate(lines, 1):
            marker = r"[-*•]" if "exact_bullets" in spec else rf"{index}\."
            match = re.fullmatch(marker + r"\s+(.*\w.*)", line)
            if not match:
                return -1.0
            items.append(_norm(match[1]))
        if len(set(items)) != len(items) or any(
            len(_WORDS.findall(item)) > spec.get("max_words_per_bullet", float("inf")) for item in items
        ):
            return -1.0
    if "exact_sentences" in spec:
        sentences = [s.strip() for s in re.split(r"[.!?…]+", answer) if s.strip()]
        if (not re.search(r"[.!?…]$", answer) or len(sentences) != spec["exact_sentences"]
                or not all(_WORDS.search(s) for s in sentences)):
            return -1.0
    for key in ("required_keywords", "forbidden_words"):
        terms = spec.get(key, [])
        if not isinstance(terms, list) or not all(isinstance(t, str) and _WORDS.search(t) for t in terms):
            raise ValueError(f"{key} must contain whole words or phrases")
        for term in terms:
            present = bool(re.search(rf"(?<!\w){re.escape(_norm(term))}(?!\w)", answer))
            if present != (key == "required_keywords"):
                return -1.0
    return 1.0


_ABSTENTIONS = {
    "không biết", "không rõ", "không đủ thông tin", "không có thông tin",
    "không đủ dữ kiện", "không thể xác định",
    "trong đoạn văn trên không có thông tin để trả lời câu hỏi này",
    "đoạn trích không nêu chi tiết này nên không thể kết luận từ văn bản",
}
_PASSAGE_NAME = r"(?:đoạn văn|đoạn trích|văn bản|bài đọc)(?: (?:trên|này))?"
_INFO = r"(?:thông tin|chi tiết|dữ kiện)(?: này| đó)?"
_ABSTENTION_FORM = re.compile(
    rf"(?:{_PASSAGE_NAME} (?:không|chưa) (?:(?:nêu(?: rõ)?|cho biết|nói rõ)(?: {_INFO})?"
    rf"|đề cập(?: (?:đến |tới )?{_INFO})?|(?:cung cấp|có) {_INFO})"
    rf"|(?:không (?:có|đủ) thông tin|không được (?:nêu|đề cập)) trong {_PASSAGE_NAME})"
)


def verify_grounded_reading(context: str, prompt: str = "", reply: str | None = None,
                            expected_answers: Iterable[str] = (), is_impossible: bool = False, *,
                            passage: str | None = None, expected_answer: str | None = None,
                            unanswerable: bool = False) -> float:
    """Require the entire response to match a gold span or a known abstention."""
    if passage is not None:
        reply, context = context, passage
        expected_answers = (expected_answer,) if expected_answer is not None else ()
        is_impossible = unanswerable
    if reply is None:
        raise ValueError("Missing grounded completion")
    answer = _norm(reply)
    passage = _norm(context)
    if _invalid(prompt, answer) or not _WORDS.search(passage):
        return -1.0
    if _WORDS.findall(answer) == _WORDS.findall(passage):
        return -1.0
    answer = answer.removesuffix(".")
    if is_impossible:
        return 1.0 if answer in _ABSTENTIONS or _ABSTENTION_FORM.fullmatch(answer) else -1.0
    if isinstance(expected_answers, str):
        expected_answers = (expected_answers,)
    if not any(answer == _norm(alias).removesuffix(".") for alias in expected_answers):
        return -1.0
    # Preserve punctuation and signs inside the span (e.g. C++, -5, 12,5).
    span = rf"(?<!\w){re.escape(answer)}(?!\w)"
    if answer[0].isdigit():
        span = r"(?<![+−-])(?<!\d[.,])" + span
    if answer[-1].isdigit():
        span += r"(?![.,]\d)"
    return 1.0 if re.search(span, passage) else -1.0


_SENTENCE_END = re.compile(r"(?<!\d)[.!?…]+|[.!?…]+(?!\d)")


def _sentences(text):
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _positive_count(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive integer count")
    return value


def verify_state_tracking(response: str, spec: Mapping) -> float:
    required = spec["required_phrases"]
    if not required:
        raise ValueError("A state contract needs at least one required phrase")
    answer = _norm(response)
    if "max_sentences" in spec and len(_sentences(answer)) > _positive_count(spec["max_sentences"]):
        return -1.0
    if "exact_label" in spec and unicodedata.normalize("NFC", response.strip()) != spec["exact_label"]:
        return -1.0
    shape = {"required_keywords": required, "forbidden_words": spec.get("forbidden_phrases", [])}
    if verify_format_constraints(response, shape) != 1:
        return -1.0
    for phrase in required:
        term = _norm(phrase)
        if re.search(r"\b(?:không phải|chẳng phải)(?: là)? " + re.escape(term) + r"(?!\w)", answer):
            return -1.0
        if term[0].isdigit():
            quantity = r"(?<![\w+−-])(?<!\d[.,])" + re.escape(term) + r"(?!\w|[.,]\d)"
            if not re.search(quantity, answer):
                return -1.0
    return 1.0


def verify_extractive_summary(response: str, spec: Mapping) -> float:
    """Each item must reproduce a complete source sentence, in source order."""
    if ("exact_bullets" in spec) == ("exact_sentences" in spec):
        raise ValueError("Specify one summary shape")
    def excerpt(text):
        # Preserve case: "mai" (tomorrow) and "Mai" (a name) are different evidence.
        return " ".join(unicodedata.normalize("NFC", text).split())

    source = _sentences(excerpt(spec["source_text"]))
    if not source:
        raise ValueError("Empty extraction source")
    constraints = {"forbidden_words": spec.get("forbidden_words", [])}
    if "exact_bullets" in spec:
        constraints["exact_bullets"] = spec["exact_bullets"]
        items = [excerpt(s.strip()[1:]).rstrip(".!?…") for s in response.splitlines() if s.strip()]
        if "max_words_per_bullet" in spec:
            limit = _positive_count(spec["max_words_per_bullet"])
            if any(len(_WORDS.findall(item)) > limit for item in items):
                return -1.0
    else:
        answer = excerpt(response)
        items = _sentences(answer)
        if (len(items) != _positive_count(spec["exact_sentences"])
                or not answer.endswith((".", "!", "?", "…"))
                or any(s.lstrip().startswith(("- ", "* ", "• ")) for s in response.splitlines())):
            return -1.0
    if verify_format_constraints(response, constraints) != 1 or len(set(items)) != len(items):
        return -1.0
    if any(item not in source for item in items):
        return -1.0
    if "key_sentences" in spec and items != [excerpt(s).rstrip(".!?…") for s in spec["key_sentences"]]:
        return -1.0
    positions = [source.index(item) for item in items]
    return 1.0 if positions == sorted(positions) else -1.0


def verify_math_cot(response: str, spec: Mapping, *, prompt: str = "") -> float:
    """Deterministic verifier for multi-step Vietnamese CoT math RLVR.

    Accepts step-by-step reasoning ending with an explicit concluding line
    (e.g. 'Kết quả: 270', 'Đáp số: 270', 'Đáp án: 270', or numeric value on the last line),
    while rejecting AI slop, loops, or wrong final answers.
    """
    if _invalid(prompt, response):
        return -1.0
    expected_raw = spec["answer"]
    expected = _quantity(_norm(expected_raw)) if isinstance(expected_raw, str) else Decimal(str(expected_raw))
    if expected is None or not expected.is_finite():
        raise ValueError(f"Invalid math_cot expected answer: {expected_raw!r}")
    tol = Decimal(str(spec.get("tol", 1e-4)))

    text = unicodedata.normalize("NFC", response.strip())
    # 1. Prefer explicit final conclusion marker
    markers = re.findall(
        r"(?:kết quả|đáp số|đáp án(?:\s+cuối cùng)?|trả lời)\s*[:：là=]*\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    cand_lines = [markers[-1]] if markers else [ln.strip() for ln in text.splitlines() if ln.strip()][-1:]
    for cand in cand_lines:
        # Extract last numeric literal in the concluding clause
        nums = re.findall(r"[-+]?\d+(?:[.,]\d+)?(?:/\d+)?", cand)
        if not nums:
            continue
        raw_num = nums[-1].replace(",", ".") if nums[-1].count(",") == 1 and len(nums[-1].split(",")[1]) != 3 else nums[-1].replace(",", "")
        val = _quantity(raw_num)
        if val is not None and val.is_finite():
            return 1.0 if abs(val - expected) <= tol else -0.5
    return -1.0


def verify_mcq_choice(response: str, spec: Mapping, *, prompt: str = "") -> float:
    """Deterministic multiple-choice verifier (A/B/C/D) for Vietnamese causal STEM RLVR."""
    expected = str(spec["answer"]).strip().upper()
    if expected not in {"A", "B", "C", "D", "E"}:
        raise ValueError(f"Invalid MCQ expected answer: {expected!r}")
    if _invalid(prompt, response):
        return -1.0
    text = unicodedata.normalize("NFC", response.strip())
    # Look for explicit final answer marker first, else standalone choice letter near end
    explicit = re.findall(
        r"(?:đáp án(?:\s+đúng)?|chọn|kết luận|answer)\s*[:：là]*\s*\**\s*\(?([A-E])\)?(?!\w)",
        text,
        flags=re.IGNORECASE,
    )
    if explicit:
        chosen = explicit[-1].upper()
        return 1.0 if chosen == expected else -1.0
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-2:]):
        m = re.match(r"^\**\s*\(?([A-E])\)?(?:[.):\s]|$)", ln)
        if m:
            return 1.0 if m.group(1).upper() == expected else -1.0
    return -1.0


def _extract_python_code(response: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return response.strip()


def verify_python_ast_contract(response: str, spec: Mapping, *, prompt: str = "") -> float:
    """Deterministic AST-only Python code verifier (zero arbitrary code execution).

    Checks: valid Python AST, non-empty implementation, expected function name (if given),
    rejects trivial stub bodies (bare pass / Ellipsis / single constant or `return arr[0]`),
    and enforces non-trivial control flow / computation when required.
    """
    if _invalid(prompt, response):
        return -1.0
    code = _extract_python_code(response)
    if not code or len(code) < 12:
        return -1.0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return -1.0

    func_name = str(spec.get("func_name", "")).strip()
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if func_name:
        matches = [f for f in funcs if f.name == func_name]
        if not matches:
            return -1.0
        target_fn = matches[0]
    elif funcs:
        target_fn = funcs[0]
    else:
        return -1.0

    # Strip leading docstring from body
    body = list(target_fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return -1.0

    # Reject trivial placeholder stubs (pass, ..., raise NotImplementedError, single bare constant/subscript return)
    if len(body) == 1:
        stmt = body[0]
        if isinstance(stmt, ast.Pass):
            return -1.0
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            return -1.0
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, (ast.Constant, ast.Subscript)):
            return -1.0

    if spec.get("require_return", True):
        has_ret = any(isinstance(n, (ast.Return, ast.Yield)) for n in ast.walk(target_fn))
        if not has_ret:
            return -1.0

    if spec.get("require_control_flow", False):
        has_cf = any(
            isinstance(n, (ast.If, ast.For, ast.While, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.Try))
            for n in ast.walk(target_fn)
        )
        if not has_cf:
            return -1.0

    return 1.0


def rlvr_fields(row):
    if "task_type" not in row:
        return "luc_bat", row["prefix"].strip(), {}
    return row["task_type"], row["prompt"].strip(), row["spec"]


def dispatch_rlvr_reward(response: str, record: Mapping) -> float:
    task, prompt, spec = rlvr_fields(record)
    if task == "luc_bat":
        prefix = spec.get("prefix", prompt)
        poem = prefix + "\n" + response
        score = verify_luc_bat(poem, sum(bool(s.strip()) for s in prefix.splitlines()))
        if spec.get("strict_prosody"):
            return 1.0 if score > 0 and check_luc_bat(poem).compliant else -1.0
        return score
    if task == "chat_luc_bat":
        min_lines = int(spec.get("min_lines", 4))
        exact_lines = int(spec.get("exact_lines", 4))
        lines = [ln.strip() for ln in response.splitlines() if ln.strip()]
        if not lines or _invalid(prompt, response):
            return -1.0
        base = luc_bat_verifiable_reward(response, min_lines=min_lines, prefix_lines=0)
        if len(lines) != exact_lines:
            base = max(-1.0, base - 0.35)
        return float(base)
    if task == "math":
        return verify_math_numeric(response, expected=spec["answer"], tol=spec.get("tol", 1e-6))
    if task == "math_cot":
        return verify_math_cot(response, spec, prompt=prompt)
    if task == "mcq":
        return verify_mcq_choice(response, spec, prompt=prompt)
    if task == "python_ast":
        return verify_python_ast_contract(response, spec, prompt=prompt)
    if task == "format":
        return verify_format_constraints(response, spec, prompt=prompt)
    if task == "grounded":
        return verify_grounded_reading(response, prompt=prompt, passage=spec["passage"],
                                       expected_answer=spec.get("answer"), unanswerable=spec.get("unanswerable", False))
    if task == "state_tracking":
        return verify_state_tracking(response, spec)
    if task == "extractive_summary":
        return verify_extractive_summary(response, spec)
    raise ValueError(f"Unknown RLVR task_type: {task}")


def best_of_n_rerank(candidates: Iterable[str], verifier_fn: Callable[[str], float]) -> str:
    """Return the first highest-reward reply. Score each candidate once, in order.

    With reference-based tasks, use gold only for oracle analysis, never to
    select a generation whose held-out accuracy will be reported.
    """
    def score(candidate: str) -> float:
        reward = verifier_fn(candidate)
        if not -1.0 <= reward <= 1.0:
            raise ValueError("verifier reward must be finite and in [-1, 1]")
        return reward

    return max(candidates, key=score)
