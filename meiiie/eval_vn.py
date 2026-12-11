"""Three-pillar evaluation metrics for Meiiie v2: BPC, structure/prosody, paired bootstrap."""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from meiiie.prosody import check_luc_bat

INVISIBLE_CHAR_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\ufffd]")
MARKDOWN_SLOP_RE = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s+|\*\*[^*\n]{2,40}:\*\*)", re.MULTILINE)
_SENT_SPLIT_PROSE_RE = re.compile(r"(?<!\d)[.!?…]+|\n+")
_PROSE_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•–]|\d+[.)]|[a-zA-Z][.)])\s+")
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_KV_LINE_RE = re.compile(r"^\s*[^.!?\n]{1,40}:\s+\S")
_VN_SUBJECT_UNIGRAMS = frozenset({
    "tôi", "mình", "ta", "em", "anh", "chị", "ông", "bà", "lão", "hắn", "y", "nó",
    "họ", "cô", "chú", "bác", "cậu", "mợ", "nàng", "chàng", "bạn",
})

VN_AI_SLOP_PATTERNS = (
    re.compile(r"không chỉ\s+(?:là\s+)?[^.!?]{2,60},?\s*mà còn", re.IGNORECASE),
    re.compile(r"một cách (?:đáng kể|sâu sắc|tinh tế|toàn diện|hiệu quả)", re.IGNORECASE),
    re.compile(r"bức tranh (?:toàn cảnh|đa sắc màu|sống động)", re.IGNORECASE),
    re.compile(r"đóng vai trò (?:quan trọng|then chốt|cốt lõi) trong việc", re.IGNORECASE),
    re.compile(r"trong bối cảnh (?:hiện đại|ngày nay|hiện nay)", re.IGNORECASE),
    re.compile(r"qua đó,?\s*chúng ta (?:có thể thấy|nhận ra) rằng", re.IGNORECASE),
)


def vietnamese_ai_slop_hits(text: str) -> int:
    """Count stiff English-to-Vietnamese AI translationese cliches."""
    return sum(len(pat.findall(text)) for pat in VN_AI_SLOP_PATTERNS)


def sentence_length_stats(text: str) -> tuple[float, float]:
    """Return (mean_words, std_words) across sentences to measure prose rhythm variation."""
    sents = [s.strip() for s in re.split(r"[.!?…\n]+", text) if s.strip()]
    lens = [len(s.split()) for s in sents if len(s.split()) >= 2]
    if not lens:
        return 0.0, 0.0
    mean_len = sum(lens) / len(lens)
    var = sum((x - mean_len) ** 2 for x in lens) / len(lens)
    return mean_len, math.sqrt(var)


def repeated_trigram_fraction(text: str) -> float:
    words = " ".join(text.casefold().split()).split()
    if len(words) < 3:
        return 0.0
    tris = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
    return 1.0 - (len(set(tris)) / len(tris))


def distinct_n(text: str, n: int = 2) -> float:
    words = " ".join(text.casefold().split()).split()
    if len(words) < n:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams)


def _is_mechanical_tricolon(run_words: list[list[str]]) -> bool:
    """Distinguish mechanical 3-sentence LLM opener collapse from intentional literary anaphora.

    Preserves Vietnamese literary tricolon (e.g. Nam Cao, Thach Lam, Vu Trong Phung, Xuan Dieu)
    where 3 consecutive sentences share an opener but carry varied cadence and fresh predicates,
    while catching flat choppy loops ('Tôi ngồi... Tôi nhìn... Tôi thấy...') or copied clauses.
    """
    lens = [len(w) for w in run_words]
    mean_w = sum(lens) / len(lens)
    var_w = sum((x - mean_w) ** 2 for x in lens) / len(lens)
    std_w = math.sqrt(var_w)
    # 1. Short staccato monotonous skeleton (e.g. 6-10 word flat beats, std <= 1.6)
    if mean_w <= 10.5 and std_w <= 1.6:
        return True
    # 2. High clause/trigram copying across the 3 sentences
    joined = " ".join(" ".join(w) for w in run_words)
    if repeated_trigram_fraction(joined) >= 0.12:
        return True
    # 3. High predicate overlap after stripping the shared 2-word opener
    bodies = [set(w[2:]) for w in run_words]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        union = len(bodies[a] | bodies[b])
        if union > 0 and (len(bodies[a] & bodies[b]) / union) >= 0.40:
            return True
    return False


def detect_subject_opener_repetition(text: str, *, min_consec: int = 3) -> bool:
    """Detect mechanical sentence-initial subject/pronoun repetition in Vietnamese prose.

    Preserves artistic Vietnamese literary anaphora (tam điệp with varied cadence and fresh
    predicates), 2-sentence anaphora, numbered lists, code blocks, and speaker switches ('Anh A'/'Anh B'),
    while flagging >=4 consecutive identical openers or mechanically flat/copied 3-sentence loops.
    """
    norm = _CODE_FENCE_RE.sub(" ", unicodedata.normalize("NFC", text or ""))
    sent_words: list[list[str]] = []
    openers_1: list[str] = []
    openers_2: list[tuple[str, str]] = []
    for raw in _SENT_SPLIT_PROSE_RE.split(norm):
        s = raw.strip()
        if not s or _LIST_PREFIX_RE.match(s) or _KV_LINE_RE.match(s):
            continue
        words = _PROSE_WORD_RE.findall(s.casefold())
        if len(words) < 4:
            continue
        sent_words.append(words)
        openers_1.append(words[0])
        openers_2.append((words[0], words[1]))
    # 1. Consecutive prose sentences opening with the exact same 2-word phrase
    i = 0
    while i < len(openers_2):
        j = i + 1
        while j < len(openers_2) and openers_2[j] == openers_2[i]:
            j += 1
        run_len = j - i
        if run_len >= max(4, min_consec + 1):
            return True
        if run_len >= min_consec and _is_mechanical_tricolon(sent_words[i:j]):
            return True
        i = j
    # 2. Consecutive prose sentences opening with the same Vietnamese subject pronoun
    #    (excluding alternating single-letter speaker labels like 'Anh A ... Anh B ...')
    i = 0
    while i < len(openers_1):
        w = openers_1[i]
        j = i + 1
        while j < len(openers_1) and openers_1[j] == w:
            j += 1
        run_len = j - i
        if w in _VN_SUBJECT_UNIGRAMS and run_len >= min_consec:
            seconds = [openers_2[k][1] for k in range(i, j)]
            if len(set(seconds)) > 1 and all(len(tok) == 1 and tok.isalpha() for tok in seconds):
                i = j
                continue
            if run_len >= max(4, min_consec + 1):
                return True
            if _is_mechanical_tricolon(sent_words[i:j]):
                return True
        i = j
    # 3. Dominant subject-pronoun opener across >= 5 prose sentences (>= 4 hits and >= 60% share)
    n = len(openers_1)
    if n >= 5:
        for w in set(openers_1):
            if w in _VN_SUBJECT_UNIGRAMS:
                cnt = openers_1.count(w)
                if cnt >= 4 and (cnt / n) >= 0.60:
                    return True
    return False


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    samples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) for candidate - baseline."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("baseline and candidate must be non-empty and equal length")
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    mean_delta = sum(diffs) / n
    lo = means[int(0.025 * (samples - 1))]
    hi = means[int(0.975 * (samples - 1))]
    return mean_delta, lo, hi


@torch.no_grad()
def evaluate_bpc(
    model: torch.nn.Module,
    token_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    total_chars: int,
    total_bytes: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute exact NLL, BPC (bits per character), and BPB (bits per byte)."""
    model.eval()
    total_nll_nats = 0.0
    total_tokens = 0
    for x_batch, y_batch in token_batches:
        bx = x_batch.to(device)
        by = y_batch.to(device)
        logits = model(bx)["logits"].float()
        loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1), ignore_index=-100, reduction="sum")
        total_nll_nats += float(loss_sum.item())
        total_tokens += int((by != -100).sum().item())
    total_bits = total_nll_nats / math.log(2.0)
    return {
        "nll_per_token": total_nll_nats / max(total_tokens, 1),
        "bpc": total_bits / max(total_chars, 1),
        "bpb": total_bits / max(total_bytes, 1),
        "tokens": float(total_tokens),
    }


def evaluate_generation_surface(texts: Sequence[str], poem_texts: Sequence[str] = ()) -> dict[str, float]:
    if not texts:
        return {}
    rep3 = [repeated_trigram_fraction(t) for t in texts]
    d2 = [distinct_n(t, 2) for t in texts]
    d3 = [distinct_n(t, 3) for t in texts]
    slop = [vietnamese_ai_slop_hits(t) for t in texts]
    subj_rep = [float(detect_subject_opener_repetition(t)) for t in texts]
    sent_stds = [sentence_length_stats(t)[1] for t in texts]
    utf8_bad = sum("\ufffd" in t for t in texts)
    result = {
        "count": float(len(texts)),
        "utf8_replacement_rate": utf8_bad / len(texts),
        "mean_repeated_trigram": sum(rep3) / len(rep3),
        "mean_distinct_2": sum(d2) / len(d2),
        "mean_distinct_3": sum(d3) / len(d3),
        "mean_ai_slop_hits": sum(slop) / len(slop),
        "subject_opener_rep_rate": sum(subj_rep) / len(subj_rep),
        "mean_sentence_len_std": sum(sent_stds) / len(sent_stds),
    }
    if poem_texts:
        passed = sum(1 for p in poem_texts if check_luc_bat(p).compliant)
        result["luc_bat_pass_rate"] = passed / len(poem_texts)
    return result


def cadence_byte_and_slop_audit(text: str, *, allow_markdown: bool = False) -> dict[str, Any]:
    """Cadence-9B style deterministic byte-level & anti-AI-slop gate for Vietnamese SFT/SimPO targets.

    Catches invisible/zero-width Unicode poisoning, U+FFFD corruption, em-dash AI tells,
    Vietnamese translationese cliches, trigram loops, and unwanted markdown boilerplate.
    """
    issues: list[str] = []
    inv_hits = INVISIBLE_CHAR_RE.findall(text)
    if inv_hits:
        issues.append(f"invisible_chars:{len(inv_hits)}")
    em_dash_hits = text.count("\u2014")
    if em_dash_hits > 0:
        issues.append(f"em_dash:{em_dash_hits}")
    slop_hits = vietnamese_ai_slop_hits(text)
    if slop_hits > 0:
        issues.append(f"ai_slop:{slop_hits}")
    md_hits = 0 if allow_markdown else len(MARKDOWN_SLOP_RE.findall(text))
    if md_hits >= 2:
        issues.append(f"markdown_boilerplate:{md_hits}")
    rep3 = repeated_trigram_fraction(text)
    if len(text.split()) >= 24 and rep3 >= 0.22:
        issues.append(f"trigram_loop:{rep3:.2f}")
    mean_sent, std_sent = sentence_length_stats(text)
    sanitized = INVISIBLE_CHAR_RE.sub("", text).replace("\u00a0", " ")
    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "invisible_count": len(inv_hits),
        "em_dash_count": em_dash_hits,
        "ai_slop_hits": slop_hits,
        "markdown_hits": md_hits,
        "repeated_trigram": round(rep3, 4),
        "sentence_len_mean": round(mean_sent, 2),
        "sentence_len_std": round(std_sent, 2),
        "sanitized": sanitized,
    }


@torch.no_grad()
def evaluate_cross_lab_bpb_texts(
    model: torch.nn.Module,
    encode_fn: Callable[[str], list[int]],
    texts: Sequence[str],
    device: torch.device,
    *,
    max_seq_len: int = 2048,
    bos_token_id: int | None = None,
) -> dict[str, float]:
    """Tokenizer-agnostic cross-lab Bits-Per-Byte (BPB) evaluator (Meiiie-1B v4 vs Qwen3.5-4B).

    Normalizes total cross-entropy bits by exact UTF-8 byte length of the evaluated text so models
    with completely different vocabularies (e.g. VN-BPE-32k vs Qwen 151k) compare on one fair axis.
    Supports both native MeiiieV2 (`out["logits"]`) and HuggingFace CausalLM (`out.logits`).
    """
    model.eval()
    total_nll_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    total_chars = 0

    for raw in texts:
        text = raw.strip()
        if not text:
            continue
        ids = list(encode_fn(text))
        if bos_token_id is not None and (not ids or ids[0] != bos_token_id):
            ids = [int(bos_token_id), *ids]
        if len(ids) < 2:
            continue
        total_bytes += len(text.encode("utf-8"))
        total_chars += len(text)

        # Non-overlapping windows over the token stream (with 1-token overlap for exact boundary prediction)
        stride = max(2, int(max_seq_len))
        pos = 0
        while pos < len(ids) - 1:
            chunk = ids[pos : pos + stride + 1]
            if len(chunk) < 2:
                break
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out.logits
            loss_sum = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_nll_nats += float(loss_sum.item())
            total_tokens += int(y.numel())
            pos += stride

    total_bits = total_nll_nats / math.log(2.0)
    return {
        "bpb": total_bits / max(total_bytes, 1),
        "bpc": total_bits / max(total_chars, 1),
        "nll_per_token": total_nll_nats / max(total_tokens, 1),
        "bytes_per_token": total_bytes / max(total_tokens, 1),
        "total_bytes": float(total_bytes),
        "total_tokens": float(total_tokens),
    }
