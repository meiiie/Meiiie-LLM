"""Extract 100% VERBATIM non-feudal multi-turn Vietnamese human dialogues (4 to 14 turns)
directly from classic Vietnamese literature (Nam Cao, Vu Trong Phung, Thach Lam, Ngo Tat To,
Le Van Truong, Ho Bieu Chanh, Phan Khoi) and transcreated world classics (Chekhov, Soseki,
Dostoevsky, Maupassant, O. Henry).

Strict anti-slop & anti-leakage invariants:
  - ZERO LLM rewriting. Every word is verbatim human literary speech.
  - ZERO 3rd-person narrator lead-in/action bleed (rejects trailing ':', narrator verbs, etc.).
  - ZERO feudal court honorifics ("bẩm cụ", "lạy quan", "suất sưu", ...).
  - ZERO overlap with the 80 `heldout_eval` works in `assets/losra_literary_manifold_vi.jsonl`.
  - ZERO em-dashes (`\u2014`).
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
WIKISOURCE_PATH = ROOT / "assets" / "public_books" / "vi_wikisource_clean.jsonl"
CLASSICS_PATH = ROOT / "assets" / "literary_gold" / "world_classics_transcreated_pure_v1.jsonl"
MANIFOLD_PATH = ROOT / "assets" / "losra_literary_manifold_vi.jsonl"
OUT_PATH = ROOT / "assets" / "verbatim_literary_dialogues_vi_v1.jsonl"

FEUDAL_RE = re.compile(
    r"\b(bẩm\b|lạy ông|lạy bà|lạy cụ|lạy quan|quan lớn|quan phủ|quan huyện|quan trên|"
    r"nhà cháu|chúng con|suất sưu|lý trưởng|tuần đinh|cai lệ|chánh tổng|thầy đề|ông tuần|"
    r"cụ tuần|ông đốc|bà nghị|cụ nghị|công đường|tiểu nhân|dạ bẩm)\b",
    re.IGNORECASE,
)

# Reject 3rd-person narrator sentences masquerading as spoken dialogue turns
NARRATOR_BLEED_RE = re.compile(
    r"(:$|\b(tức khắc|lon ton|ngửa cổ ra cười|bế cháu|xoa đầu rồi|nhìn chăm chăm|"
    r"cười nói|khẽ nói|nói tiếp|quay lại bảo|lẩm bẩm|thầm nghĩ|nhủ thầm|"
    r"hắn nói|hắn nghĩ|hắn cười|y nói|y cười|nàng nói|chàng nói|ông giáo bảo|"
    r"bà hỏi|cụ hỏi|chị hỏi|anh hỏi|ông hỏi|lão nói|lão cười|gã nói)\b)",
    re.IGNORECASE,
)

INNER_DASH_NARRATOR_RE = re.compile(r"\s+[-–—]\s+[^.!?]{2,65}$")

AUTHOR_CAPS = {
    "Nam Cao": 120,
    "Thạch Lam": 80,
    "Vũ Trọng Phụng": 80,
    "Ngô Tất Tố": 80,
    "Lê Văn Trương": 60,
    "Phan Khôi": 40,
    "Hoàng Ngọc Phách": 40,
    "Hồ Biểu Chánh": 140,
    "Anton Chekhov": 40,
    "Natsume Sōseki": 40,
    "Fyodor Dostoevsky": 40,
    "Guy de Maupassant": 40,
    "O. Henry": 40,
}


def _clean_utterance(raw: str) -> str:
    txt = unicodedata.normalize("NFC", raw).strip()
    txt = re.sub(r"^[-–—]\s*", "", txt).strip()
    txt = INNER_DASH_NARRATOR_RE.sub("", txt).strip()
    txt = txt.replace("\u2014", ", ").replace("\u2013", "-")
    txt = re.sub(r"[ \t]+", " ", txt).strip()
    return txt


def _is_pure_spoken_turn(u: str) -> bool:
    if len(u) < 2 or len(u) > 340:
        return False
    if u.endswith(":"):
        return False
    if NARRATOR_BLEED_RE.search(u):
        return False
    if any(m in u.lower() for m in ("<|", "wikipedia", "wikisource", "chú thích")):
        return False
    return True


def extract_dash_chains(text: str) -> list[list[str]]:
    """Extract continuous within-scene `- ` spoken dialogue chains (strictly pure spoken turns)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    chains: list[list[str]] = []
    cur: list[str] = []
    beats_since_turn = 0

    for ln in lines:
        if re.match(r"^[-–—]\s+\S", ln):
            u = _clean_utterance(ln)
            if _is_pure_spoken_turn(u):
                cur.append(u)
                beats_since_turn = 0
                continue
            # Narrator-polluted dash line breaks chain cleanly
            if len(cur) >= 4:
                chains.append(cur)
            cur = []
            beats_since_turn = 0
            continue
        # Allow at most 1 brief narrator beat between adjacent spoken turns WITHOUT adding it to turns!
        if cur and beats_since_turn == 0 and len(ln) <= 110 and not ln.isupper():
            beats_since_turn += 1
            continue
        if len(cur) >= 4:
            chains.append(cur)
        cur = []
        beats_since_turn = 0

    if len(cur) >= 4:
        chains.append(cur)
    return chains


def extract_quoted_chains(text: str) -> list[list[str]]:
    """Extract consecutive `"..."` spoken dialogue chains from transcreated world classics."""
    # Split into paragraphs; extract standalone/primary quoted speech per paragraph
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chains: list[list[str]] = []
    cur: list[str] = []
    beats = 0
    for p in paras:
        qs = re.findall(r'"([^"]{3,320})"', p)
        if len(qs) == 1 and p.startswith('"'):
            u = _clean_utterance(qs[0])
            if _is_pure_spoken_turn(u):
                cur.append(u)
                beats = 0
                continue
        if cur and beats == 0 and len(p) <= 110:
            beats += 1
            continue
        if len(cur) >= 4:
            chains.append(cur)
        cur = []
        beats = 0
    if len(cur) >= 4:
        chains.append(cur)
    return chains


def main() -> None:
    rng = random.Random(20261212)
    heldout_works = {
        (unicodedata.normalize("NFC", r["author"]), unicodedata.normalize("NFC", r["work"]))
        for r in (json.loads(ln) for ln in MANIFOLD_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
        if r["split"] == "heldout_eval"
    }

    by_auth: dict[str, list[dict]] = collections.defaultdict(list)
    seen_hashes: set[str] = set()

    for src_name, path in (("vi_wikisource", WIKISOURCE_PATH), ("world_classics_pure", CLASSICS_PATH)):
        if not path.exists():
            continue
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            auth = unicodedata.normalize("NFC", str(row.get("author", "")).strip())
            work = unicodedata.normalize("NFC", str(row.get("work") or row.get("title") or "").strip())
            if auth not in AUTHOR_CAPS or (auth, work) in heldout_works:
                continue

            txt = str(row.get("text", ""))
            found = extract_dash_chains(txt) if src_name == "vi_wikisource" else extract_quoted_chains(txt)
            for ch in found:
                n_even = min(14, (len(ch) // 2) * 2)
                if n_even < 4:
                    continue
                turns = ch[:n_even]
                joined = " ".join(turns)
                if FEUDAL_RE.search(joined):
                    continue
                avg_words = sum(len(t.split()) for t in turns) / len(turns)
                if avg_words < 4.5:
                    continue

                h = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                msgs = [
                    {"role": ("user" if i % 2 == 0 else "assistant"), "content": u}
                    for i, u in enumerate(turns)
                ]
                by_auth[auth].append({
                    "id": f"litdlg_{src_name}_{h}",
                    "source": src_name,
                    "author": auth,
                    "work": work,
                    "n_turns": len(msgs),
                    "messages": msgs,
                })

    selected: list[dict] = []
    print("=== PURE VERBATIM NON-FEUDAL MULTI-TURN HUMAN LITERARY DIALOGUES ===")
    for auth, cap in AUTHOR_CAPS.items():
        pool = by_auth[auth]
        rng.shuffle(pool)
        pool.sort(key=lambda r: -min(r["n_turns"], 12))
        pick = pool[:cap]
        selected.extend(pick)
        n_long = sum(1 for r in pick if r["n_turns"] >= 6)
        print(f"  {auth:22s}: avail={len(pool):4d} -> picked={len(pick):3d} (6+ turns: {n_long:3d})")

    rng.shuffle(selected)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    raw_out = OUT_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw_out, "Em-dash leaked!"
    tot_turns = sum(r["n_turns"] for r in selected)
    word_lens = [len(m["content"].split()) for r in selected for m in r["messages"] if m["role"] == "assistant"]
    short_pct = 100.0 * sum(1 for w in word_lens if w < 15) / max(1, len(word_lens))
    print(
        f"\nSAVED {len(selected)} PURE VERBATIM DIALOGUES ({tot_turns:,} turns) -> {OUT_PATH}\n"
        f"Assistant reply word stats: min={min(word_lens)}, median={sorted(word_lens)[len(word_lens)//2]}, "
        f"max={max(word_lens)}, short(<15w)={short_pct:.1f}%"
    )
    print("\n=== INSPECT REAL SAMPLES (ZERO NARRATOR BLEED) ===")
    shown = 0
    for r in selected:
        if r["author"] in ("Nam Cao", "Vũ Trọng Phụng", "Thạch Lam", "Anton Chekhov", "Fyodor Dostoevsky") and r["n_turns"] >= 6:
            print(f"\n[{r['author']} | {r['work']} | {r['n_turns']} turns]")
            for m in r["messages"]:
                print(f"  {m['role'][:1].upper()}: {m['content']}")
            shown += 1
            if shown >= 4:
                break


if __name__ == "__main__":
    main()
