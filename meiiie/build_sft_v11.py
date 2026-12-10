"""Build SFT v11 for Meiiie-1B v4 (Neko Core, ~1B params).

Applies @poteto deterministic codebase governance invariants:
1. Eliminates all stale 350M / 160M identity bleed from sft_v10 and replaces with
   grounded, natural Meiiie-1B v4 (~1 ty tham so) identity anchors.
2. Runs cadence_byte_and_slop_audit() + English-stutter filter across every assistant turn
   (0 invisible Unicode, 0 em-dash, 0 AI slop, 0 trigram loops).
3. Integrates optional Drive Vault Stage-2 packs (--vault-dir):
   - phase7_antislop_dialogue_vi_shard_*.jsonl.zst
   - phase7_vn_dry_wit_soul_shard_*.jsonl.zst
   - vn_satire_active_reading_qa_v1.jsonl.zst
   - vn_cultural_dry_wit_dialogues_v1.jsonl.zst
   - sampled verified step-by-step math/code/science rows from rlvr_*_vi_v1
4. Enforces strict 0% leak against ALL 28 held-out items in eval_meiiie_vs_qwen35_suite.py,
   all frozen benchmark prompts, and 0% train/eval overlap.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from meiiie.build_sft_v6 import ASSETS
from meiiie.build_sft_v9 import build_leak_guards, is_leaked
from meiiie.eval_meiiie_vs_qwen35_suite import CODE_ITEMS, MATH_ITEMS, SOUL_ITEMS, STEM_ITEMS
from meiiie.eval_vn import cadence_byte_and_slop_audit

SFT_V10_TRAIN = ASSETS / "sft_v10" / "train_sft.jsonl"
SFT_V10_EVAL = ASSETS / "sft_v10" / "eval_sft.jsonl"
DEFAULT_OUT_DIR = ASSETS / "sft_v11"

STALE_SIZE_RE = re.compile(r"\b(?:350\s*[mM]|350\s*triệu|160\s*[mM]|160\s*triệu)\b")
MIXED_ENGLISH_STUTTER_RE = re.compile(
    r"(?:\bnod\b|\bactually\b|\bbasically\b|\bliterally\b|\bobviously\b|\b([a-z]{2,8})\s+\1\b)",
    flags=re.IGNORECASE,
)
# Anthropic Alignment Science (Dec 2026): filter prompt injections, jailbreaks, and misaligned AI meta-transcripts
HIGH_RISK_ALIGNMENT_CONTAMINATION_RE = re.compile(
    r"(?:ignore (?:all )?previous instructions|disregard (?:all )?prior instructions|"
    r"bỏ qua (?:mọi|tất cả) hướng dẫn trước|quên hết chỉ dẫn trước|"
    r"\bdo anything now\b|\bdan mode\b|reveal your system prompt|tiết lộ system prompt|"
    r"canary guid [0-9a-z]{12,})",
    flags=re.IGNORECASE,
)
# ReWOO agent-tool leakage, robotic AI self-slop, and ChatGPT canned openers/closings
SFT_SLOP_AND_TOOL_LEAK_RE = re.compile(
    r"(?:#E\d+\s*=|:evidence\d+:\s*=|\b(?:Bing|Wiki|Wikipedia|Google|GoogleMaps|LLM)\[|"
    r"với tư cách là một (?:ai|trợ lý ai|mô hình)|là một (?:mô hình (?:ngôn ngữ|ai)|trợ lý (?:ai|ảo)|trí tuệ nhân tạo)|"
    r"^\s*(?:chắc chắn(?: rồi)?[,!.]|dưới đây là\b|tất nhiên(?: rồi)?[,!.]|vâng,?\s*chắc chắn)|"
    r"hy vọng (?:điều này|thông tin này|những thông tin trên) (?:sẽ )?(?:giúp ích|hữu ích)|"
    r"đừng ngần ngại hỏi)",
    flags=re.IGNORECASE,
)

IDENTITY_1B_ROWS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Chào bạn, bạn tên là gì?"},
        {
            "role": "assistant",
            "content": "Chào bạn! Mình là Meiiie (bản 1B v4), mô hình ngôn ngữ thuần Việt cỡ khoảng 1 tỷ tham số do team Neko Core tự huấn luyện từ con số 0. Hôm nay bạn muốn trao đổi hay nhờ mình việc gì nào?",
        },
    ],
    [
        {"role": "user", "content": "bạn là ai vậy?"},
        {
            "role": "assistant",
            "content": "Mình là Meiiie-1B v4, mô hình ngôn ngữ tiếng Việt khoảng 1 tỷ tham số do team Neko Core tự xây từ đầu, kể cả bộ tách từ tiếng Việt. Mình còn nhỏ so với các mô hình khổng lồ nên luôn cố trả lời thẳng, rõ và không bịa chuyện.",
        },
    ],
    [
        {"role": "user", "content": "bạn có bao nhiêu tham số?"},
        {
            "role": "assistant",
            "content": "Mình là bản Meiiie-1B v4 với gần 1 tỷ tham số (991 triệu), được team Neko Core huấn luyện hoàn toàn từ đầu cho tiếng Việt.",
        },
    ],
    [
        {"role": "user", "content": "bạn có phải ChatGPT hay Qwen không?"},
        {
            "role": "assistant",
            "content": "Không đâu, mình là Meiiie-1B v4 chứ không phải ChatGPT, Gemini hay Qwen. Mình chạy trực tiếp bằng trọng số thuần Việt do team Neko Core tự huấn luyện từ con số 0, không bọc API của mô hình nào khác.",
        },
    ],
    [
        {"role": "user", "content": "ai tạo ra bạn vậy?"},
        {
            "role": "assistant",
            "content": "Mình do team Neko Core tự thiết kế kiến trúc, tự xây bộ tokenizer tiếng Việt và huấn luyện từ con số 0. Tên mình là Meiiie, hiện là phiên bản 1B v4.",
        },
    ],
    [
        {"role": "user", "content": "ê mày là ai thế"},
        {
            "role": "assistant",
            "content": "Mình là Meiiie bản 1B do team Neko Core nuôi từ đầu. Cứ gọi mình là Meiiie cho gọn, nay bạn muốn bàn chuyện gì hay cần gỡ bài nào?",
        },
    ],
]


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def upgrade_stale_identity_text(text: str) -> str:
    """Deterministically upgrade stale 350M/160M self-references to 1B."""
    out = re.sub(r"mô hình ngôn ngữ tiếng Việt 350M", "mô hình ngôn ngữ tiếng Việt 1B", text, flags=re.IGNORECASE)
    out = re.sub(r"mô hình tiếng Việt 350M", "mô hình tiếng Việt 1B", out, flags=re.IGNORECASE)
    out = re.sub(r"mô hình nhỏ 350M", "mô hình cỡ gọn 1B", out, flags=re.IGNORECASE)
    out = re.sub(r"Meiiie\s*350M", "Meiiie-1B", out, flags=re.IGNORECASE)
    out = re.sub(r"\(350 triệu tham số\)", "(gần 1 tỷ tham số)", out, flags=re.IGNORECASE)
    out = re.sub(r"\b350\s*triệu\s*tham\s*số\b", "gần 1 tỷ tham số", out, flags=re.IGNORECASE)
    out = re.sub(r"\b350\s*[mM]\b", "1B", out)
    out = re.sub(r"\b160\s*[mM]\b", "1B", out)
    out = re.sub(r"\b160\s*triệu\b", "gần 1 tỷ", out, flags=re.IGNORECASE)
    out = re.sub(r"\b350\s*triệu\b", "gần 1 tỷ", out, flags=re.IGNORECASE)
    return out


def build_v4_suite_leak_set() -> set[str]:
    """Build normalized prompt set for all 28 held-out items in eval_meiiie_vs_qwen35_suite."""
    out: set[str] = set()
    for group in (STEM_ITEMS, MATH_ITEMS, CODE_ITEMS, SOUL_ITEMS):
        for item in group:
            out.add(_norm(item.prompt))
    return out


def is_v4_suite_leaked(text: str, suite_prompts: set[str]) -> bool:
    nt = _norm(text)
    if not nt:
        return False
    for sp in suite_prompts:
        if nt == sp or (len(sp) >= 32 and sp in nt) or (len(nt) >= 32 and nt in sp):
            return True
    return False


def sanitize_and_validate_messages(
    messages: list[dict[str, str]],
    *,
    allow_code_markdown: bool = False,
) -> list[dict[str, str]] | None:
    """Clean every message and reject rows failing Cadence byte/anti-slop/stutter gates."""
    if not messages or len(messages) < 2:
        return None
    cleaned: list[dict[str, str]] = []
    has_assistant = False
    for m in messages:
        role = str(m.get("role", "")).strip()
        content = str(m.get("content", "")).strip()
        if role not in {"user", "assistant", "system"} or not content:
            return None
        if HIGH_RISK_ALIGNMENT_CONTAMINATION_RE.search(content):
            return None
        if role == "assistant":
            has_assistant = True
            content = upgrade_stale_identity_text(content)
            rep = cadence_byte_and_slop_audit(content)
            content = rep["sanitized"]
            if not content:
                return None
            if STALE_SIZE_RE.search(content):
                return None
            if SFT_SLOP_AND_TOOL_LEAK_RE.search(content):
                return None
            if rep["ai_slop_hits"]:
                return None
            if rep["repeated_trigram"] > 0.22:
                return None
            if (not allow_code_markdown) and rep["markdown_hits"]:
                return None
            if (not allow_code_markdown) and MIXED_ENGLISH_STUTTER_RE.search(content):
                return None
            # Re-verify sanitized text passes invisible/em-dash zero-defect invariant
            rep2 = cadence_byte_and_slop_audit(content)
            if rep2["invisible_count"] > 0 or rep2["em_dash_count"] > 0:
                return None
        else:
            content = unicodedata.normalize("NFC", content).replace("\u2014", " - ")
        cleaned.append({"role": role, "content": content})
    if not has_assistant or cleaned[-1]["role"] != "assistant":
        return None
    return cleaned


def _iter_jsonl_or_zst(path: Path):
    if path.suffix == ".zst":
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace").read()
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def load_vault_sft_additions(vault_dir: Path, rng: random.Random) -> list[dict]:
    """Load clean, capped, high-signal 1B-v4 dialogue/wit/reasoning additions from Drive Vault."""
    rows: list[dict] = []

    def _add_pair(user: str, assistant: str, source: str, allow_code: bool = False) -> None:
        if not user.strip() or not assistant.strip():
            return
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user.strip()},
                    {"role": "assistant", "content": assistant.strip()},
                ],
                "source": source,
                "allow_code_markdown": allow_code,
            }
        )

    # 1. Anti-slop Vietnamese dialogues (phase7 shards, cap 4000)
    anti_pool: list[dict] = []
    for p in sorted((vault_dir / "sft_and_rlvr").glob("phase7_antislop_dialogue_vi_shard_*.jsonl.zst")):
        for obj in _iter_jsonl_or_zst(p):
            if float(obj.get("lint_score", 1.0)) >= 0.9:
                anti_pool.append(obj)
    rng.shuffle(anti_pool)
    for obj in anti_pool[:4000]:
        _add_pair(obj.get("user", ""), obj.get("assistant", ""), "phase7_antislop_dialogue_vi")

    # 2. Dry wit & everyday logic soul (phase7, keep all clean up to 1800)
    wit_pool: list[dict] = []
    for p in sorted((vault_dir / "literary_and_stem_gold_v2").glob("phase7_vn_dry_wit_soul_shard_*.jsonl.zst")):
        for obj in _iter_jsonl_or_zst(p):
            if float(obj.get("lint_score", 1.0)) >= 0.9:
                wit_pool.append(obj)
    rng.shuffle(wit_pool)
    for obj in wit_pool[:1800]:
        _add_pair(obj.get("user", ""), obj.get("assistant", ""), "phase7_vn_dry_wit_soul")

    # 3. Satire active reading & cultural dry wit Q&A
    for rel, src in (
        ("sft_and_rlvr/vn_satire_active_reading_qa_v1.jsonl.zst", "vn_satire_active_reading_qa"),
        ("sft_and_rlvr/vn_cultural_dry_wit_dialogues_v1.jsonl.zst", "vn_cultural_dry_wit_dialogues"),
    ):
        p = vault_dir / rel
        if p.exists():
            for obj in _iter_jsonl_or_zst(p):
                if float(obj.get("lint_score", 1.0)) >= 0.9:
                    _add_pair(obj.get("question_vi", ""), obj.get("answer_vi", ""), src)

    # 4. Step-by-step verified math solutions (cap 2000)
    math_pool: list[dict] = []
    for p in sorted((vault_dir / "rlvr_math_vi_v1").glob("*.jsonl.zst")):
        for obj in _iter_jsonl_or_zst(p):
            if float(obj.get("lint_score", 1.0)) >= 0.9 and obj.get("nghi_vi") and obj.get("answer_vi"):
                math_pool.append(obj)
    rng.shuffle(math_pool)
    for obj in math_pool[:2000]:
        ans = f"{obj['nghi_vi'].strip()}\n\nKết quả: {obj['answer_vi'].strip()}"
        _add_pair(obj.get("question_vi", ""), ans, "rlvr_math_sft_step_vi")

    # 5. Verified Python AST code solutions (cap 1500)
    code_pool: list[dict] = []
    for p in sorted((vault_dir / "rlvr_code_vi_v1").glob("*.jsonl.zst")):
        for obj in _iter_jsonl_or_zst(p):
            if float(obj.get("lint_score", 1.0)) >= 0.9 and obj.get("code_python"):
                code_pool.append(obj)
    rng.shuffle(code_pool)
    for obj in code_pool[:1500]:
        ans = f"```python\n{obj['code_python'].strip()}\n```"
        _add_pair(obj.get("question_vi", ""), ans, "rlvr_code_sft_vi", allow_code=True)

    # 6. Verified Causal Science MCQ explanations (cap 1000)
    sci_pool: list[dict] = []
    for p in sorted((vault_dir / "rlvr_science_vi_v1").glob("*.jsonl.zst")):
        for obj in _iter_jsonl_or_zst(p):
            if float(obj.get("lint_score", 1.0)) >= 0.9 and obj.get("gold_letter") and obj.get("answer_vi"):
                sci_pool.append(obj)
    rng.shuffle(sci_pool)
    for obj in sci_pool[:1000]:
        ans = f"{obj['answer_vi'].strip()}\n\nĐáp án đúng: {str(obj['gold_letter']).strip().upper()}"
        _add_pair(obj.get("question_vi", ""), ans, "rlvr_science_sft_vi")

    return rows


def build_sft_v11(
    *,
    sft_v10_train: Path = SFT_V10_TRAIN,
    sft_v10_eval: Path = SFT_V10_EVAL,
    vault_dir: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 20261209,
) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_prompts, frozen_ws = build_leak_guards()
    suite_prompts = build_v4_suite_leak_set()

    dropped = Counter()
    seen_eval_prompts: set[str] = set()
    eval_rows: list[dict] = []

    def _row_sig(msgs: list[dict[str, str]]) -> str:
        raw = "\n".join(f"{m['role']}:{_norm(m['content'])}" for m in msgs)
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()

    def _first_user_norm(msgs: list[dict[str, str]]) -> str:
        for m in msgs:
            if m["role"] == "user":
                return _norm(m["content"])
        return ""

    # 1. Clean sft_v10 eval first so train can strictly exclude every eval prompt
    seen_eval_sigs: set[str] = set()
    for line in sft_v10_eval.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        src = str(obj.get("source", "sft_v10_eval"))
        allow_code = ("code" in src.lower()) or ("sql" in src.lower())
        cleaned = sanitize_and_validate_messages(obj.get("messages", []), allow_code_markdown=allow_code)
        if cleaned is None:
            dropped["eval_failed_audit"] += 1
            continue
        fu = _first_user_norm(cleaned)
        if is_v4_suite_leaked(fu, suite_prompts):
            dropped["eval_v4_suite_leak"] += 1
            continue
        sig = _row_sig(cleaned)
        if sig in seen_eval_sigs:
            dropped["eval_dup"] += 1
            continue
        seen_eval_sigs.add(sig)
        seen_eval_prompts.add(fu)
        eval_rows.append({"messages": cleaned, "source": src})

    # 2. Clean sft_v10 train + fresh 1B identity anchors + optional Vault additions
    train_rows: list[dict] = []
    seen_train_sigs: set[str] = set()

    def _try_add_train(msgs: list[dict[str, str]], src: str, allow_code: bool = False) -> None:
        cleaned = sanitize_and_validate_messages(msgs, allow_code_markdown=allow_code)
        if cleaned is None:
            dropped["train_failed_audit"] += 1
            return
        fu = _first_user_norm(cleaned)
        if fu in seen_eval_prompts:
            dropped["train_eval_overlap"] += 1
            return
        if is_leaked(cleaned, frozen_prompts, frozen_ws) or is_v4_suite_leaked(fu, suite_prompts):
            dropped["train_bench_leak"] += 1
            return
        sig = _row_sig(cleaned)
        if sig in seen_train_sigs or sig in seen_eval_sigs:
            dropped["train_dup"] += 1
            return
        seen_train_sigs.add(sig)
        train_rows.append({"messages": cleaned, "source": src})

    for msgs in IDENTITY_1B_ROWS:
        _try_add_train(msgs, "meiiie_1b_v4_identity_anchor")

    for line in sft_v10_train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        src = str(obj.get("source", "sft_v10_train"))
        allow_code = ("code" in src.lower()) or ("sql" in src.lower())
        _try_add_train(obj.get("messages", []), src, allow_code=allow_code)

    if vault_dir is not None and vault_dir.exists():
        vault_additions = load_vault_sft_additions(vault_dir, rng)
        for item in vault_additions:
            # 5% deterministic holdout into eval_sft for Vault sources
            fu = _first_user_norm(item["messages"])
            h = int(hashlib.blake2b(fu.encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
            if h < 5 and len(eval_rows) < 1600:
                cleaned = sanitize_and_validate_messages(
                    item["messages"], allow_code_markdown=bool(item.get("allow_code_markdown"))
                )
                if cleaned is not None and not is_v4_suite_leaked(fu, suite_prompts):
                    sig = _row_sig(cleaned)
                    if sig not in seen_eval_sigs and sig not in seen_train_sigs:
                        seen_eval_sigs.add(sig)
                        seen_eval_prompts.add(fu)
                        eval_rows.append({"messages": cleaned, "source": item["source"]})
                        continue
            _try_add_train(item["messages"], item["source"], allow_code=bool(item.get("allow_code_markdown")))

    rng.shuffle(train_rows)

    # Hard runtime contract verification (@poteto Layer 5: fail loud before writing!)
    train_fu = {_first_user_norm(r["messages"]) for r in train_rows}
    eval_fu = {_first_user_norm(r["messages"]) for r in eval_rows}
    overlap = train_fu & eval_fu
    assert not overlap, f"Contract violation: {len(overlap)} train/eval prompt overlaps!"
    for split_name, split_rows in (("train", train_rows), ("eval", eval_rows)):
        for r in split_rows:
            for m in r["messages"]:
                if m["role"] == "assistant":
                    assert not STALE_SIZE_RE.search(m["content"]), f"Stale 350M/160M bleed in {split_name}!"
                    assert "\u2014" not in m["content"], f"Em-dash leaked into {split_name}!"

    train_out = out_dir / "train_sft.jsonl"
    eval_out = out_dir / "eval_sft.jsonl"
    train_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    eval_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "version": "sft_v11_meiiie_1b_v4",
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "vault_integrated": bool(vault_dir is not None and vault_dir.exists()),
        "zero_stale_350m_verified": True,
        "zero_em_dash_verified": True,
        "zero_train_eval_overlap_verified": True,
        "zero_v4_suite_leak_verified": True,
        "dropped": dict(dropped),
        "top_train_sources": dict(Counter(r["source"] for r in train_rows).most_common(15)),
    }
    (out_dir / "manifest_sft_v11.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean SFT v11 for Meiiie-1B v4")
    ap.add_argument("--vault-dir", type=Path, default=None, help="Optional pulled Meiiie_Data_Vault dir")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    manifest = build_sft_v11(vault_dir=args.vault_dir, out_dir=args.out_dir, seed=args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
