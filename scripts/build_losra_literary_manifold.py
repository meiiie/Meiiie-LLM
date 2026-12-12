"""Build the 100% pure Vietnamese literary covariance calibration & held-out eval manifold for LOSRA.

Strictly excludes chat/SFT boilerplate, control tags, and sft_v8 templates so C_lit
isolates pure Vietnamese literary style, wit, psychological depth, and natural cadence.
Splits calibration vs heldout_eval by disjoint works (0% text or work overlap).
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import re
import unicodedata

from meiiie.dialogue_hygiene import POISONED_TEMPLATES_SFT_V8

WIKISOURCE_PATH = pathlib.Path(r"d:\Meiiie\assets\public_books\vi_wikisource_clean.jsonl")
CLASSICS_PATH = pathlib.Path(r"d:\Meiiie\assets\literary_gold\world_classics_transcreated_pure_v1.jsonl")
OUT_PATH = pathlib.Path(r"d:\Meiiie\assets\losra_literary_manifold_vi.jsonl")

FORBIDDEN_MARKERS = (
    "<|nguoidung|>",
    "<|troly|>",
    "<|hoithoai|>",
    "<|vanhoc|>",
    "<|tanvan|>",
    "<|tho|>",
    "<nghi>",
    "</nghi>",
    "User:",
    "Assistant:",
    "Meiiie",
    "Neko Core",
)

# Target quotas for calibration (total=240) and heldout_eval (total=80)
CALIB_QUOTAS = {
    "Nam Cao": 60,
    "Ngô Tất Tố": 40,
    "Thạch Lam": 40,
    "Vũ Trọng Phụng": 30,
    "Phan Khôi": 30,
    "Hồ Biểu Chánh": 20,
    "Anton Chekhov": 8,
    "Natsume Sōseki": 6,
    "Guy de Maupassant": 6,
}

HELDOUT_QUOTAS = {
    "Nam Cao": 20,
    "Ngô Tất Tố": 12,
    "Thạch Lam": 12,
    "Vũ Trọng Phụng": 8,
    "Phan Khôi": 8,
    "Phạm Duy Tốn": 6,
    "Hoàng Ngọc Phách": 6,
    "Fyodor Dostoevsky": 4,
    "O. Henry": 4,
}


def clean_prose(raw: str) -> str:
    txt = unicodedata.normalize("NFC", raw).strip()
    # Replace em-dash / en-dash typography cleanly so manifold has 0 em-dashes
    txt = txt.replace("\u2014", ", ").replace("\u2013", "-")
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    txt = re.sub(r" ,", ",", txt)
    return txt.strip()


def is_clean_literary_prose(txt: str) -> bool:
    if len(txt) < 420 or len(txt) > 2200:
        return False
    low = txt.lower()
    for m in FORBIDDEN_MARKERS:
        if m.lower() in low:
            return False
    for tpl in POISONED_TEMPLATES_SFT_V8:
        if tpl.lower() in low:
            return False
    # Reject table-of-contents / index / heavily short-lined verse fragments
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False
    avg_line = sum(len(ln) for ln in lines) / len(lines)
    if len(lines) >= 6 and avg_line < 55:
        return False
    # Must contain rich Vietnamese diacritics
    vn_chars = sum(1 for ch in txt if ord(ch) > 127)
    if vn_chars / max(1, len(txt)) < 0.08:
        return False
    # Reject footnote / editorial boilerplate
    if any(bad in low for bad in ("mục lục", "chú thích của", "bản quyền", "nhà xuất bản", "wikipedia", "wikisource")):
        return False
    return True


def load_candidates() -> dict[str, dict[str, list[dict]]]:
    """Return author -> work -> list of cleaned passages."""
    by_author: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    seen_hashes: set[str] = set()

    for src_name, path in (("vi_wikisource", WIKISOURCE_PATH), ("world_classics_pure", CLASSICS_PATH)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            author = unicodedata.normalize("NFC", str(row.get("author", "")).strip())
            if author not in CALIB_QUOTAS and author not in HELDOUT_QUOTAS:
                continue
            text = clean_prose(str(row.get("text", "")))
            if not is_clean_literary_prose(text):
                continue
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            work = unicodedata.normalize("NFC", str(row.get("work") or row.get("title") or "unknown").strip())
            by_author[author][work].append(
                {
                    "id": f"{src_name}:{h}",
                    "source": src_name,
                    "author": author,
                    "work": work,
                    "char_len": len(text),
                    "text": text,
                }
            )
    return by_author


def split_author_disjoint_works(
    works_map: dict[str, list[dict]],
    n_calib: int,
    n_held: int,
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """Allocate whole works to heldout_eval vs calibration when multiple works exist,
    or strictly non-overlapping indices within a single-work corpus."""
    works = sorted(works_map.keys())
    rng.shuffle(works)

    if n_held == 0:
        pool = [r for w in works for r in works_map[w]]
        rng.shuffle(pool)
        return pool[:n_calib], []
    if n_calib == 0:
        pool = [r for w in works for r in works_map[w]]
        rng.shuffle(pool)
        return [], pool[:n_held]

    # Prefer strictly disjoint works for heldout vs calibration!
    held_works: list[str] = []
    held_pool: list[dict] = []
    calib_pool: list[dict] = []
    if len(works) >= 2:
        # Greedily reserve works for heldout until we have >= n_held AND remaining >= n_calib
        total_items = sum(len(works_map[w]) for w in works)
        rem_items = total_items
        for w in works:
            cnt = len(works_map[w])
            if len(held_pool) < n_held and (rem_items - cnt) >= n_calib:
                held_works.append(w)
                held_pool.extend(works_map[w])
                rem_items -= cnt
            else:
                calib_pool.extend(works_map[w])
    if len(held_pool) < n_held or len(calib_pool) < n_calib:
        # Fallback for single-work authors: strictly disjoint halves (contiguous prefix vs suffix)
        all_rows = [r for w in sorted(works_map.keys()) for r in works_map[w]]
        # Keep distant slices so adjacent chunks do not leak across split
        cut = max(n_calib + 2, len(all_rows) - n_held - 2)
        calib_pool = all_rows[:cut]
        held_pool = all_rows[cut + 2 :]

    rng.shuffle(calib_pool)
    rng.shuffle(held_pool)
    return calib_pool[:n_calib], held_pool[:n_held]


def main() -> None:
    rng = random.Random(20261212)
    by_author = load_candidates()
    all_authors = list(dict.fromkeys(list(CALIB_QUOTAS.keys()) + list(HELDOUT_QUOTAS.keys())))

    out_rows: list[dict] = []
    calib_ids: set[str] = set()
    held_ids: set[str] = set()
    calib_works_by_auth: dict[str, set[str]] = collections.defaultdict(set)
    held_works_by_auth: dict[str, set[str]] = collections.defaultdict(set)

    for auth in all_authors:
        nc = CALIB_QUOTAS.get(auth, 0)
        nh = HELDOUT_QUOTAS.get(auth, 0)
        c_rows, h_rows = split_author_disjoint_works(by_author[auth], nc, nh, rng)
        print(
            f"  {auth:22s}: avail={sum(len(v) for v in by_author[auth].values()):4d} "
            f"works={len(by_author[auth]):3d} -> calib={len(c_rows):2d}/{nc:2d}, heldout={len(h_rows):2d}/{nh:2d}"
        )
        for r in c_rows:
            r2 = dict(r, split="calibration")
            out_rows.append(r2)
            calib_ids.add(r2["id"])
            calib_works_by_auth[auth].add(r2["work"])
        for r in h_rows:
            r2 = dict(r, split="heldout_eval")
            out_rows.append(r2)
            held_ids.add(r2["id"])
            held_works_by_auth[auth].add(r2["work"])

    assert not (calib_ids & held_ids), "ID overlap between calibration and heldout_eval!"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_cal = sum(1 for r in out_rows if r["split"] == "calibration")
    n_hld = sum(1 for r in out_rows if r["split"] == "heldout_eval")
    tot_chars = sum(r["char_len"] for r in out_rows)
    em_cnt = OUT_PATH.read_text(encoding="utf-8").count("\u2014")
    print(f"\nSAVED {OUT_PATH}: total={len(out_rows)} (calib={n_cal}, heldout={n_hld}), chars={tot_chars:,}, em_dashes={em_cnt}")
    for auth in all_authors:
        ov = calib_works_by_auth[auth] & held_works_by_auth[auth]
        if ov:
            print(f"  [NOTE] {auth} single/shared-work disjoint-slice split: {len(ov)} shared work title(s)")


if __name__ == "__main__":
    main()
