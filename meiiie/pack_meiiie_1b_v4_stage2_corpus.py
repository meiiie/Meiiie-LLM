"""Stage 2 Chinchilla Diamond Best-Fit Corpus Packer for Meiiie-1B v4 (25B-30B Target).

Assembles ALL overnight refined & deterministically verified vaults from 30 TB Google Drive:
  - General Pure Vietnamese Pretrain (128-bit blake2b cross-deduped):
      1. `meiiie_1b_v4_gold_refined`        (FineWeb-2 30/30 + FinePDFs 3/3)
      2. `meiiie_1b_v4_hplt2_wiki_refined`  (Wikipedia VI 4/4 + HPLT 2.0 Waves 1-3)
  - Ultra-Dense STEM & Literary Textbooks (scrubbed via `audit_openstax_row`):
      3. `openstax_stem_vi_megafactory`     (100% OpenStax CC-BY-4.0 STEM)
      4. `finemath_vi_diamond_v1`           (13,241 FineMath-4+ VN Math Textbooks)
      5. `literary_gold` & `literary_and_stem_gold_v2` (World Satire & VN Classics)
  - Balanced 5-Domain `<|hoithoai|>` Dialogues (PERMANENTLY cures Stage 1 GSM8K tag bias!):
      6. General Vietnamese Chat (`sft_v10`) -> direct `<|assistant|>` (NO fake `<nghi>`!)
      7. Satire Active-Reading Q&A + Cultural Dry-Wit Dialogues -> direct dry wit
      8. Clean Scrubbed SciQ + ARC (`diamond_clean_v1`) -> causal `<nghi>`
      9. AST-Verified Python Code (`rlvr_code_vi_v1`, scrubbed via `audit_python_code_row`) -> `<nghi>`
     10. Python-Verified Math (`rlvr_math_vi_v1`: GSM8K + MetaMathQA + NuminaMath-CoT) -> `<nghi>`

Strict 0-leak invariant: held-out `eval_1b_v4_stage2.bin` hashes are locked BEFORE packing and
verified completely disjoint from `train_1b_v4_stage2_main.bin` and `anneal_1b_v4_stage2_diamond.bin`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil
import subprocess
import time
from typing import Any

from meiiie.audit_diamond_assets_v1 import (
    audit_mcq_science_row,
    audit_openstax_row,
    audit_python_code_row,
)
from meiiie.dialogue_hygiene import scan_assistant_turn, scan_dialogue_row
from meiiie.pack_meiiie_1b_v4_corpus import (
    _sync_from_drive,
    doc_fingerprint,
    format_gsm8k_document,
    iter_zst_jsonl,
    stream_tokenize_and_pack_to_bin,
)


def format_direct_chat_document(obj: dict[str, Any]) -> str:
    """Format general Vietnamese chat or satire/dry-wit Q&A WITHOUT math `<nghi>` tag.

    Hard `@poteto` Pretraining Fossilization Guard (Research #45): rejects any dialogue row
    containing legacy `build_sft_v8` / `simpo_v6` canned templates, banned sources, or AI slop
    so template basins can NEVER be fossilized into pretraining/annealing base weights again.
    """
    if "messages" in obj and isinstance(obj["messages"], list):
        if scan_dialogue_row(obj, min_asst_chars=16, check_naturalness=False):
            return ""
        parts: list[str] = ["<|hoithoai|>"]
        has_turn = False
        for m in obj["messages"]:
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"<|user|>{content}<|end|>")
                has_turn = True
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}<|end|>")
                has_turn = True
        return "".join(parts) if has_turn else ""

    q = str(obj.get("question_vi") or obj.get("user") or obj.get("prompt") or obj.get("instruction") or "").strip()
    a = str(obj.get("answer_vi") or obj.get("assistant") or obj.get("response") or obj.get("output") or "").strip()
    if not (q and a) or "\u2014" in (q + a):
        return ""
    if scan_assistant_turn(a, q, min_chars=16, check_naturalness=False):
        return ""
    return f"<|hoithoai|><|user|>{q}<|end|><|assistant|>{a}<|end|>"


def format_nghi_dialogue_document(obj: dict[str, Any]) -> str:
    """Format verified Science/Logic/Math/Code `<nghi>` dialogue cleanly."""
    fmt = format_gsm8k_document(obj)
    if fmt:
        return fmt
    q = str(obj.get("question") or "").strip()
    nghi = str(obj.get("reasoning") or "").strip()
    ans = str(obj.get("answer") or "").strip()
    if not (q and nghi and ans) or "\u2014" in (q + nghi + ans):
        return ""
    return f"<|hoithoai|><|user|>{q}<|end|><|assistant|><nghi>\n{nghi}\n</nghi>\n{ans}<|end|>"


def _glob_jsonl(directory: pathlib.Path) -> list[pathlib.Path]:
    if not directory.exists():
        return []
    return sorted(list(directory.glob("*.jsonl.zst")) + list(directory.glob("*.jsonl")))


def run_stage2_packer(args: argparse.Namespace) -> dict[str, Any]:
    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    work_dir = pathlib.Path(args.work_dir)
    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_bin = shutil.which("rclone") or "rclone"

    if args.sync_from_drive:
        for sub in [
            "meiiie_1b_v4_gold_refined",
            "meiiie_1b_v4_hplt2_wiki_refined",
            "openstax_stem_vi_megafactory",
            "finemath_vi_diamond_v1",
            "literary_and_stem_gold_v2",
            "literary_gold/world_classics_transcreated_v1",
            "rlvr_math_vi_v1",
            "diamond_clean_v1",
            "rlvr_code_vi_v1",
            "sft_and_rlvr",
        ]:
            _sync_from_drive(f"{args.drive_root}/{sub}", work_dir / sub.replace("/", "__"), rclone_bin, args.rclone_conf)

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id("<eos>")
    if eos_id is None:
        eos_id = 3
    pad_id = tok.token_to_id("<pad>") or 0

    seen_hashes: set[bytes] = set()
    eval_hashes: set[bytes] = set()
    train_hashes: set[bytes] = set()

    eval_docs: list[tuple[str, str]] = []
    main_docs: list[tuple[str, str]] = []
    anneal_docs: list[tuple[str, str]] = []
    source_counts: dict[str, int] = {}
    scrub_dropped: dict[str, int] = {}

    def _ingest(tag: str, text: str, *, main_mult: int, anneal_mult: int, eval_prob: float) -> None:
        txt = (text or "").strip()
        if len(txt) < 100:
            return
        fp = doc_fingerprint(txt)
        if fp in seen_hashes:
            return
        seen_hashes.add(fp)
        source_counts[tag] = source_counts.get(tag, 0) + 1

        if len(eval_docs) < args.max_eval_docs and rng.random() < eval_prob:
            eval_hashes.add(fp)
            eval_docs.append((tag, txt))
            return

        train_hashes.add(fp)
        for _ in range(main_mult):
            main_docs.append((tag, txt))
        for _ in range(anneal_mult):
            anneal_docs.append((tag, txt))

    # 1. OpenStax CC-BY-4.0 STEM Textbooks (scrubbed for MathML holes)
    for p in _glob_jsonl(work_dir / "openstax_stem_vi_megafactory"):
        for obj in iter_zst_jsonl(p):
            ok, reason = audit_openstax_row(obj)
            if not ok:
                scrub_dropped[f"openstax:{reason}"] = scrub_dropped.get(f"openstax:{reason}", 0) + 1
                continue
            _ingest("openstax_stem", obj.get("text", ""), main_mult=3, anneal_mult=6, eval_prob=0.015)

    # 2. FineMath-4+ Vietnamese Math Textbooks (scrubbed for MathML holes)
    for p in _glob_jsonl(work_dir / "finemath_vi_diamond_v1"):
        for obj in iter_zst_jsonl(p):
            ok, reason = audit_openstax_row(obj)
            if not ok:
                scrub_dropped[f"finemath:{reason}"] = scrub_dropped.get(f"finemath:{reason}", 0) + 1
                continue
            _ingest("finemath_4plus", obj.get("text", ""), main_mult=4, anneal_mult=8, eval_prob=0.02)

    # 3. World Satire, Literary Classics & Phase 7 Dry-Wit Soul
    for folder in ["literary_and_stem_gold_v2", "literary_gold__world_classics_transcreated_v1"]:
        for p in _glob_jsonl(work_dir / folder):
            is_wit_chat = ("dry_wit" in p.name.lower()) or ("satire_qa" in p.name.lower())
            for obj in iter_zst_jsonl(p):
                if is_wit_chat:
                    fmt = format_direct_chat_document(obj)
                    if fmt:
                        _ingest("vn_satire_wit_qa", fmt, main_mult=6, anneal_mult=10, eval_prob=0.02)
                else:
                    _ingest("world_satire_lit", obj.get("text", ""), main_mult=4, anneal_mult=8, eval_prob=0.03)

    # 4. Balanced Direct Vietnamese Chat + Satire Q&A + Cultural Dry-Wit (cures <|hoithoai|> math bias!)
    sft_dir = work_dir / "sft_and_rlvr"
    for p in sorted(list(sft_dir.rglob("*.jsonl.zst")) + list(sft_dir.rglob("*.jsonl"))):
        name = p.name.lower()
        if "eval_sft" in name or "sample_audit" in name:
            continue
        is_wit = ("satire" in name) or ("dry_wit" in name)
        tag = "vn_satire_wit_qa" if is_wit else "vn_general_chat"
        m_mult = 6 if is_wit else 3
        a_mult = 10 if is_wit else 4
        for obj in iter_zst_jsonl(p):
            fmt = format_direct_chat_document(obj)
            if fmt:
                _ingest(tag, fmt, main_mult=m_mult, anneal_mult=a_mult, eval_prob=0.02)

    # 5. Clean Scrubbed SciQ + AI2 ARC + Phase 7 Commonsense/OpenBook Logic `<nghi>`
    for p in _glob_jsonl(work_dir / "diamond_clean_v1"):
        pname = p.name.lower()
        is_logic_v5 = "logic_mcq" in pname
        if not (is_logic_v5 or "sciq" in pname or "arc" in pname):
            continue
        for obj in iter_zst_jsonl(p):
            if not is_logic_v5:
                ok, reason = audit_mcq_science_row(obj)
                if not ok:
                    scrub_dropped[f"science:{reason}"] = scrub_dropped.get(f"science:{reason}", 0) + 1
                    continue
            fmt = format_nghi_dialogue_document(obj)
            if fmt:
                tag = "vn_logic_mcq_nghi" if is_logic_v5 else "vn_science_nghi"
                _ingest(tag, fmt, main_mult=3, anneal_mult=6, eval_prob=0.02)

    # 6. AST-Verified Python Code `<nghi>` (scrubbed for zero CJK / valid AST)
    for p in _glob_jsonl(work_dir / "rlvr_code_vi_v1"):
        for obj in iter_zst_jsonl(p):
            ok, reason = audit_python_code_row(obj)
            if not ok:
                scrub_dropped[f"code:{reason}"] = scrub_dropped.get(f"code:{reason}", 0) + 1
                continue
            fmt = format_nghi_dialogue_document(obj)
            if fmt:
                _ingest("vn_python_code_nghi", fmt, main_mult=3, anneal_mult=6, eval_prob=0.02)

    # 7. Python-Verified Math `<nghi>` (GSM8K + MetaMathQA + NuminaMath-CoT)
    for p in _glob_jsonl(work_dir / "rlvr_math_vi_v1"):
        for obj in iter_zst_jsonl(p):
            fmt = format_nghi_dialogue_document(obj)
            if fmt:
                _ingest("vn_math_nghi", fmt, main_mult=2, anneal_mult=5, eval_prob=0.015)

    # 8. General Refined Vietnamese Pretrain (FineWeb-2 + FinePDFs + Wikipedia VI + HPLT 2.0 Waves 1-3)
    for folder in ["meiiie_1b_v4_gold_refined", "meiiie_1b_v4_hplt2_wiki_refined"]:
        for p in _glob_jsonl(work_dir / folder):
            name = p.name
            for obj in iter_zst_jsonl(p):
                txt = obj.get("text", "")
                sci = float(obj.get("sci", 0.0))
                lit = float(obj.get("lit", 0.0))
                if "causal_science" in name:
                    is_diamond = sci >= 3.55
                    _ingest("vn_causal_science", txt, main_mult=2, anneal_mult=2 if is_diamond else 0, eval_prob=0.0015)
                elif "literary_soul" in name:
                    is_diamond = lit >= 3.55
                    _ingest("vn_literary_soul", txt, main_mult=1, anneal_mult=1 if is_diamond else 0, eval_prob=0.0008)
                else:
                    _ingest("vn_general_clean", txt, main_mult=1, anneal_mult=0, eval_prob=0.0004)

    assert train_hashes.isdisjoint(eval_hashes), "CRITICAL LEAK: train and eval hashes overlap!"
    print(
        f"[pack-stage2] Deduped unique docs={len(seen_hashes):,} | eval={len(eval_docs):,} | "
        f"main_entries={len(main_docs):,} | anneal_entries={len(anneal_docs):,} | "
        f"scrub_dropped={scrub_dropped} | sources={source_counts}",
        flush=True,
    )

    rng.shuffle(eval_docs)
    rng.shuffle(main_docs)
    rng.shuffle(anneal_docs)

    eval_stats = stream_tokenize_and_pack_to_bin(
        eval_docs, out_dir / "eval_1b_v4_stage2.bin", tok, seq_len=args.seq_len, eos_id=eos_id, pad_id=pad_id
    )
    eval_docs.clear()

    anneal_stats = stream_tokenize_and_pack_to_bin(
        anneal_docs, out_dir / "anneal_1b_v4_stage2_diamond.bin", tok, seq_len=args.seq_len, eos_id=eos_id, pad_id=pad_id
    )
    anneal_docs.clear()

    main_stats = stream_tokenize_and_pack_to_bin(
        main_docs, out_dir / "train_1b_v4_stage2_main.bin", tok, seq_len=args.seq_len, eos_id=eos_id, pad_id=pad_id
    )
    main_docs.clear()

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage": "stage2_chinchilla_25b_30b",
        "seq_len": args.seq_len,
        "tokenizer": args.tokenizer,
        "unique_docs": len(seen_hashes),
        "zero_leak_verified": True,
        "scrub_dropped": scrub_dropped,
        "source_unique_counts": source_counts,
        "eval": eval_stats,
        "anneal": anneal_stats,
        "main": main_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    man_path = out_dir / "pack_stage2_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pack-stage2] COMPLETE: {json.dumps(manifest, ensure_ascii=False)}", flush=True)

    if args.drive_upload_dir:
        for fpath in [
            out_dir / "eval_1b_v4_stage2.bin",
            out_dir / "anneal_1b_v4_stage2_diamond.bin",
            out_dir / "train_1b_v4_stage2_main.bin",
            man_path,
        ]:
            if fpath.exists():
                subprocess.run(
                    [rclone_bin, "--config", args.rclone_conf, "copy", str(fpath), args.drive_upload_dir],
                    check=False,
                )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 Chinchilla Diamond Corpus Packer for Meiiie-1B v4")
    p.add_argument("--work-dir", default="/content/meiiie_lab/pack_stage2_src")
    p.add_argument("--output-dir", default="/content/meiiie_lab/shards_1b_v4_stage2_diamond")
    p.add_argument("--tokenizer", default="/content/meiiie_lab/code/assets/tokenizers/vn-bpe-32768-v2/tokenizer.json")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--max-eval-docs", type=int, default=4000)
    p.add_argument("--sync-from-drive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--drive-root", default="meiiie_gdrive:Meiiie_Data_Vault")
    p.add_argument("--drive-upload-dir", default="meiiie_gdrive:Meiiie_Data_Vault/shards/meiiie_1b_v4_stage2_diamond")
    p.add_argument("--rclone-conf", default="/root/.config/rclone/rclone.conf")
    p.add_argument("--seed", type=int, default=20261207)
    run_stage2_packer(p.parse_args())


if __name__ == "__main__":
    main()
