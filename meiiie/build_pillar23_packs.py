"""Build Pillar 2 (Cadence SimPO v6) & Pillar 3 (CISPO Verifier RLVR v1) packs for Meiiie-1B v4.

Applies @poteto deterministic codebase governance invariants:
1. SimPO v6 (`assets/simpo_v6/`):
   - Merges audited `simpo_v5` + `dpo_literary_v1` (Nam Cao restraint & anti-slop pairs) with
     all stale 350M references upgraded to 1B and 0% em-dash / invisible Unicode / AI slop.
   - Builds `onpolicy_chosen_seeds.jsonl`: pure Vietnamese literary, dry-wit, and satire
     `chosen` targets (0% Qwen prose) ready for Cadence-9B on-policy SFT negative mining.
2. CISPO Verifier RLVR v1 (`assets/rlvr_cispo_v1/`):
   - Unifies `rlvr_multitask_v2` (luc_bat, chat_luc_bat, math, format, grounded, state_tracking,
     extractive_summary) with optional Drive Vault `--vault-dir` packs:
     * `rlvr_math_vi_v1` -> `task_type="math"`
     * `rlvr_code_vi_v1` -> `task_type="python_ast"`
     * `rlvr_science_vi_v1` -> `task_type="mcq"`
   - Enforces runtime contract check: EVERY generated RLVR record with a reference answer MUST
     pass `dispatch_rlvr_reward(reference, row) > 0` before being written (catches schema or
     verifier drift immediately).
   - Enforces strict 0% leak against ALL 28 held-out items in `eval_meiiie_vs_qwen35_suite.py`
     and 0% train/eval overlap.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

from meiiie.build_sft_v6 import ASSETS
from meiiie.build_sft_v11 import (
    MIXED_ENGLISH_STUTTER_RE,
    STALE_SIZE_RE,
    build_v4_suite_leak_set,
    is_v4_suite_leaked,
    upgrade_stale_identity_text,
)
from meiiie.eval_vn import cadence_byte_and_slop_audit
from meiiie.verifiers_vn import dispatch_rlvr_reward

SIMPO_V5_TRAIN = ASSETS / "simpo_v5" / "train_simpo.jsonl"
SIMPO_V5_EVAL = ASSETS / "simpo_v5" / "eval_simpo.jsonl"
DPO_LIT_V1 = ASSETS / "dpo_literary_v1" / "train_dpo_literary_v1.jsonl"
RLVR_V2 = ASSETS / "simpo_v5" / "rlvr_multitask_v2.jsonl"

DEFAULT_SIMPO_OUT = ASSETS / "simpo_v6"
DEFAULT_RLVR_OUT = ASSETS / "rlvr_cispo_v1"


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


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


def _clean_chosen_text(text: str) -> str | None:
    text = upgrade_stale_identity_text(text.strip())
    if not text:
        return None
    rep = cadence_byte_and_slop_audit(text)
    cleaned = rep["sanitized"]
    if not cleaned:
        return None
    if STALE_SIZE_RE.search(cleaned):
        return None
    if rep["ai_slop_hits"] or rep["repeated_trigram"] > 0.22:
        return None
    if MIXED_ENGLISH_STUTTER_RE.search(cleaned):
        return None
    rep2 = cadence_byte_and_slop_audit(cleaned)
    if rep2["invisible_count"] > 0 or rep2["em_dash_count"] > 0:
        return None
    return cleaned


def _extract_first_func_name(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return ""


def build_simpo_v6(
    *,
    vault_dir: Path | None = None,
    out_dir: Path = DEFAULT_SIMPO_OUT,
    seed: int = 20261209,
) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_prompts = build_v4_suite_leak_set()
    dropped = Counter()

    def _clean_pair(obj: dict, source: str) -> dict | None:
        msgs = obj.get("messages") or []
        if not msgs or msgs[-1].get("role") != "user":
            return None
        user_p = str(msgs[-1].get("content", "")).strip()
        if is_v4_suite_leaked(user_p, suite_prompts):
            dropped["v4_suite_leak"] += 1
            return None
        chosen = _clean_chosen_text(str(obj.get("chosen", "")))
        rejected = upgrade_stale_identity_text(str(obj.get("rejected", "")).strip()).replace("\u2014", " - ")
        if not chosen or not rejected or _norm(chosen) == _norm(rejected):
            dropped["invalid_pair"] += 1
            return None
        clean_msgs = [
            {
                "role": m["role"],
                "content": upgrade_stale_identity_text(str(m["content"]).strip()).replace("\u2014", " - "),
            }
            for m in msgs
        ]
        return {
            "domain_tag": obj.get("domain_tag", "<|hoithoai|>"),
            "messages": clean_msgs,
            "chosen": chosen,
            "rejected": rejected,
            "source": source,
        }

    def _conv_key(msgs: list[dict]) -> str:
        return "\n".join(f"{m.get('role', '')}:{_norm(str(m.get('content', '')))}" for m in msgs)

    eval_pairs: list[dict] = []
    seen_eval_prompts: set[str] = set()
    if SIMPO_V5_EVAL.exists():
        for obj in _iter_jsonl_or_zst(SIMPO_V5_EVAL):
            p = _clean_pair(obj, str(obj.get("category", "simpo_v5_eval")))
            if p is not None:
                key = _conv_key(p["messages"])
                if key not in seen_eval_prompts:
                    seen_eval_prompts.add(key)
                    eval_pairs.append(p)

    train_pairs: list[dict] = []
    seen_train_prompts: set[str] = set()
    for src_path, default_src in ((SIMPO_V5_TRAIN, "simpo_v5"), (DPO_LIT_V1, "antigravity_nam_cao_dpo_v1")):
        if not src_path.exists():
            continue
        for obj in _iter_jsonl_or_zst(src_path):
            p = _clean_pair(obj, str(obj.get("source", obj.get("category", default_src))))
            if p is None:
                continue
            key = _conv_key(p["messages"])
            if key in seen_eval_prompts or key in seen_train_prompts:
                dropped["overlap_or_dup"] += 1
                continue
            seen_train_prompts.add(key)
            train_pairs.append(p)

    # Pure Vietnamese chosen seeds for Cadence-9B On-Policy SFT negative mining
    chosen_seeds: list[dict] = []
    seen_seed_prompts: set[str] = set()

    def _add_seed(prompt: str, chosen: str, domain_tag: str, source: str) -> None:
        prompt = unicodedata.normalize("NFC", prompt.strip()).replace("\u2014", " - ")
        if not prompt or is_v4_suite_leaked(prompt, suite_prompts):
            return
        nk = _norm(prompt)
        if nk in seen_seed_prompts or nk in seen_eval_prompts:
            return
        clean_c = _clean_chosen_text(chosen)
        if not clean_c or len(clean_c) < 40:
            return
        seen_seed_prompts.add(nk)
        chosen_seeds.append(
            {
                "domain_tag": domain_tag,
                "messages": [{"role": "user", "content": prompt}],
                "chosen": clean_c,
                "source": source,
            }
        )

    # Always include Nam Cao literary DPO chosen targets as on-policy seeds too
    for p in train_pairs:
        if p["source"] == "antigravity_nam_cao_dpo_v1":
            _add_seed(p["messages"][-1]["content"], p["chosen"], p["domain_tag"], "nam_cao_seed")

    if vault_dir is not None and vault_dir.exists():
        # Dry wit & everyday soul (cap 800)
        wit_rows: list[dict] = []
        for f in sorted((vault_dir / "literary_and_stem_gold_v2").glob("phase7_vn_dry_wit_soul_shard_*.jsonl.zst")):
            wit_rows.extend(_iter_jsonl_or_zst(f))
        rng.shuffle(wit_rows)
        for obj in wit_rows[:800]:
            if float(obj.get("lint_score", 1.0)) >= 0.9:
                _add_seed(obj.get("user", ""), obj.get("assistant", ""), "<|hoithoai|>", "phase7_vn_dry_wit_soul")

        # Satire active reading Q&A (cap 450)
        sat_p = vault_dir / "sft_and_rlvr" / "vn_satire_active_reading_qa_v1.jsonl.zst"
        if sat_p.exists():
            for obj in _iter_jsonl_or_zst(sat_p):
                if float(obj.get("lint_score", 1.0)) >= 0.9:
                    _add_seed(obj.get("question_vi", ""), obj.get("answer_vi", ""), "<|vanhoc|>", "vn_satire_active_reading_qa")

    rng.shuffle(train_pairs)
    rng.shuffle(chosen_seeds)

    # Runtime contract assertions (@poteto Layer 5)
    assert not (seen_train_prompts & seen_eval_prompts), "SimPO train/eval prompt overlap!"
    for r in train_pairs + eval_pairs:
        assert not STALE_SIZE_RE.search(r["chosen"])
        assert "\u2014" not in r["chosen"]

    (out_dir / "train_simpo.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_pairs) + "\n", encoding="utf-8"
    )
    (out_dir / "eval_simpo.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_pairs) + "\n", encoding="utf-8"
    )
    (out_dir / "onpolicy_chosen_seeds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in chosen_seeds) + "\n", encoding="utf-8"
    )

    manifest = {
        "version": "simpo_v6_cadence_meiiie_1b_v4",
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "onpolicy_chosen_seeds": len(chosen_seeds),
        "vault_integrated": bool(vault_dir is not None and vault_dir.exists()),
        "dropped": dict(dropped),
    }
    (out_dir / "manifest_simpo_v6.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_rlvr_cispo_v1(
    *,
    vault_dir: Path | None = None,
    out_dir: Path = DEFAULT_RLVR_OUT,
    seed: int = 20261209,
) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_prompts = build_v4_suite_leak_set()
    dropped = Counter()
    all_rows: list[dict] = []
    seen_prompts: set[str] = set()

    def _try_add(row: dict, reference: str | None = None) -> None:
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            dropped["empty_prompt"] += 1
            return
        if is_v4_suite_leaked(prompt, suite_prompts):
            dropped["v4_suite_leak"] += 1
            return
        np = _norm(prompt)
        if np in seen_prompts:
            dropped["dup_prompt"] += 1
            return
        # Executable verifier contract check: gold reference MUST score > 0!
        if reference is not None:
            try:
                rw = float(dispatch_rlvr_reward(reference, row))
            except Exception:
                dropped["verifier_exception"] += 1
                return
            if rw <= 0.0:
                dropped[f"ref_failed_{row['task_type']}"] += 1
                return
        seen_prompts.add(np)
        all_rows.append(row)

    # 1. Existing verified multitask v2 pack (luc_bat, math, format, grounded, state_tracking, extractive_summary)
    if RLVR_V2.exists():
        for obj in _iter_jsonl_or_zst(RLVR_V2):
            row = {
                "task_type": obj["task_type"],
                "prompt": obj["prompt"],
                "spec": obj["spec"],
                "source_id": obj.get("source_id", "rlvr_v2"),
            }
            if "messages" in obj:
                row["messages"] = obj["messages"]
            if "domain_tag" in obj:
                row["domain_tag"] = obj["domain_tag"]
            ref = obj.get("reference")
            _try_add(row, reference=ref if isinstance(ref, str) and ref.strip() else None)

    # 2. Optional Drive Vault high-volume verifiable math, Python AST code, and causal STEM MCQ
    if vault_dir is not None and vault_dir.exists():
        # Math (cap 2500)
        math_pool: list[dict] = []
        for f in sorted((vault_dir / "rlvr_math_vi_v1").glob("*.jsonl.zst")):
            math_pool.extend(_iter_jsonl_or_zst(f))
        rng.shuffle(math_pool)
        added_math = 0
        for obj in math_pool:
            if added_math >= 2500:
                break
            q = str(obj.get("question_vi", "")).strip()
            gold = str(obj.get("gold_number", "")).strip()
            if not q or not gold:
                continue
            row = {
                "task_type": "math_cot",
                "prompt": f"{q}\nHãy giải ngắn gọn từng bước và chốt dòng cuối: Kết quả: <số>",
                "spec": {"answer": gold, "tol": 1e-4},
                "source_id": str(obj.get("id", "vault_math")),
            }
            ref = f"{obj.get('nghi_vi', '')}\nKết quả: {gold}"
            before = len(all_rows)
            _try_add(row, reference=ref)
            if len(all_rows) > before:
                added_math += 1

        # Python AST Code (cap 1500)
        code_pool: list[dict] = []
        for f in sorted((vault_dir / "rlvr_code_vi_v1").glob("*.jsonl.zst")):
            code_pool.extend(_iter_jsonl_or_zst(f))
        rng.shuffle(code_pool)
        added_code = 0
        for obj in code_pool:
            if added_code >= 1500:
                break
            q = str(obj.get("question_vi", "")).strip()
            code = str(obj.get("code_python", "")).strip()
            fn = _extract_first_func_name(code)
            if not q or not fn:
                continue
            row = {
                "task_type": "python_ast",
                "prompt": f"{q}\nHãy viết hàm Python `{fn}` đầy đủ trong khối mã ```python ... ```.",
                "spec": {"func_name": fn, "require_return": True, "require_control_flow": False},
                "source_id": str(obj.get("id", "vault_code")),
            }
            ref = f"```python\n{code}\n```"
            before = len(all_rows)
            _try_add(row, reference=ref)
            if len(all_rows) > before:
                added_code += 1

        # Causal Science MCQ (cap 1200)
        sci_pool: list[dict] = []
        for f in sorted((vault_dir / "rlvr_science_vi_v1").glob("*.jsonl.zst")):
            sci_pool.extend(_iter_jsonl_or_zst(f))
        rng.shuffle(sci_pool)
        added_sci = 0
        for obj in sci_pool:
            if added_sci >= 1200:
                break
            q = str(obj.get("question_vi", "")).strip()
            letter = str(obj.get("gold_letter", "")).strip().upper()
            if not q or letter not in {"A", "B", "C", "D"}:
                continue
            row = {
                "task_type": "mcq",
                "prompt": f"{q}\nGiải thích ngắn gọn nguyên nhân và chốt dòng cuối: Đáp án đúng: X",
                "spec": {"answer": letter},
                "source_id": str(obj.get("id", "vault_sci")),
            }
            ref = f"Đáp án đúng: {letter}"
            before = len(all_rows)
            _try_add(row, reference=ref)
            if len(all_rows) > before:
                added_sci += 1

    # Deterministic 90/10 hash split by prompt -> zero overlap guaranteed
    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    for row in all_rows:
        h = int(hashlib.blake2b(_norm(row["prompt"]).encode("utf-8"), digest_size=4).hexdigest(), 16) % 100
        if h < 10:
            eval_rows.append(row)
        else:
            train_rows.append(row)

    rng.shuffle(train_rows)
    assert not ({_norm(r["prompt"]) for r in train_rows} & {_norm(r["prompt"]) for r in eval_rows})

    (out_dir / "train_prompts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "eval_prompts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )
    manifest = {
        "version": "rlvr_cispo_v1_meiiie_1b_v4",
        "train_prompts": len(train_rows),
        "eval_prompts": len(eval_rows),
        "vault_integrated": bool(vault_dir is not None and vault_dir.exists()),
        "train_by_task": dict(Counter(r["task_type"] for r in train_rows)),
        "eval_by_task": dict(Counter(r["task_type"] for r in eval_rows)),
        "dropped": dict(dropped),
        "zero_v4_suite_leak_verified": True,
    }
    (out_dir / "manifest_rlvr_cispo_v1.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build SimPO v6 & CISPO RLVR v1 packs for Meiiie-1B v4")
    ap.add_argument("--vault-dir", type=Path, default=None)
    ap.add_argument("--simpo-out", type=Path, default=DEFAULT_SIMPO_OUT)
    ap.add_argument("--rlvr-out", type=Path, default=DEFAULT_RLVR_OUT)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    simpo_m = build_simpo_v6(vault_dir=args.vault_dir, out_dir=args.simpo_out, seed=args.seed)
    rlvr_m = build_rlvr_cispo_v1(vault_dir=args.vault_dir, out_dir=args.rlvr_out, seed=args.seed)
    print(json.dumps({"simpo_v6": simpo_m, "rlvr_cispo_v1": rlvr_m}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
