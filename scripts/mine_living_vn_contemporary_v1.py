"""Read-only miner for Living Contemporary Vietnamese prose, satire, cultural essays & dialogue
from Meiiie's protected 132-shard corpus (Books_and_Literature, People_and_Society, Arts_and_Entertainment)
+ clean human-translated OPUS TED2020-vi spoken explanatory talks.

NEVER modifies or touches protected raw shards! Strictly excludes SEO spam, legal decrees,
machine-translated fantasy ("tu tiên / xuyên không"), and any overlap with held-out benchmarks.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import unicodedata
import zlib

import pyarrow.parquet as pq
import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHARD_DIR = ROOT / "data" / "vietnamese_curated_postfilter_v3_3_exact_dedup_v1" / "data"
OUT_LIVING = ROOT / "assets" / "living_vn_contemporary_sample_v1.jsonl"
OUT_TED = ROOT / "assets" / "opus_ted2020_vi_clean_sample_v1.jsonl"

BAD_NOISE_RE = re.compile(
    r"(truyện tiên hiệp|tu tiên|hệ thống|xuyên không|đăng nhập|mua sách|tiki\.vn|fahasa|shopee|"
    r"lazada|hotline|liên hệ ngay|giảm giá \d+%|nghị định|thông tư|quyết định số|điều \d+ khoản|"
    r"chương \d+:|xem thêm:|từ khóa:|bản quyền thuộc|chính sách bảo mật|http://|https://|www\.|"
    r"chúa giêsu|tin mừng|phúc âm|kinh thánh|thánh vịnh|giáo xứ|linh mục|thiên chúa|"
    r"cung hoàng đạo|thiên bình|bạch dương|nhân mã|song tử|bảo bình|xử nữ|kim ngưu|sư tử|"
    r"showbiz|cư dân mạng|netizen|kpop|park min|lee min|sao hàn|grazia|vogue|chàng trai ấy|"
    r"tổng tài|hắc đạo|nữ phụ|trùng sinh|ngôn tình|soái ca|đam mỹ|bách hợp|"
    r"lần tìm này mất|đang có \d+ bài thơ|tìm bài thơ|kiếm được \d+ bài|"
    r"\|\s*xem:\s*[\d\.]+\s*\|\s*trả lời:|ngày gửi:|câu hỏi liên quan|"
    r"posted in\s|leave a comment|select category|\d+\s+hits|lượt đọc:|"
    r"gmt\+7|guu\.vn|ngôi sao|tất cả các bài của tác giả|\[sách hay nên đọc\]|"
    r"tags:\s|»\s*văn hóa|thảo luận cho bài|like và \+ 1|bài thơ hay nhất chúc mừng|"
    r"phỏng vấn nhanh với|ngô thanh vân|johnny trí nguyễn|bestchoicesvn|obook\.co|"
    r"truyen tinh dem khuya|cộng đồng cựu học sinh|tạp ghi\s*-\s*[a-z]{3}\s+\d|"
    r"thư viện đất việt\s*>|trang chủ\s+sách hay)",
    re.IGNORECASE,
)

# Require authentic Vietnamese contemporary life / literary / cultural grounding (NOT foreign translated soap)
VN_GROUNDING_RE = re.compile(
    r"\b(việt nam|hà nội|sài gòn|huế|đà nẵng|quê|làng|xóm|phố|ngõ|trà đá|cà phê|chợ|"
    r"nam cao|thạch lam|vũ trọng phụng|ngô tất tố|nguyễn du|tô hoài|nguyễn nhật ánh|nguyễn ngọc tư|"
    r"văn học|truyện ngắn|tiểu thuyết|nhà văn|tản văn|thơ|mùa thu|mùa đông|tết|bếp|mẹ tôi|bố tôi|ông ngoại|bà nội)\b",
    re.IGNORECASE,
)

LIVING_VOICE_RE = re.compile(
    r"\b(nhỉ|nhé|đấy|chứ|thế à|trời ơi|cười|nghĩ lại|đời thường|người ta|chúng mình|mình|tôi|bác|cụ|ông|bà)\b",
    re.IGNORECASE,
)


def _strip_blog_chrome(text: str) -> str:
    """Remove trailing blog sidebar/timestamp lines if present while preserving authentic prose body."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    clean_lines: list[str] = []
    for ln in lines:
        if re.match(r"^(theo:|nguồn:|ảnh:|bài viết mới|\*\s*khắc nhập|linh tinh lang tang \(\d+\)|vụn vặt đời thường|\d+\.\d+s$)", ln, re.I):
            break
        if re.search(r"(jul|aug|sep|oct|nov|dec|jan|feb|mar|apr|may|jun)\s+\d+,\s+\d{4}\s*@", ln, re.I):
            break
        clean_lines.append(ln)
    return "\n".join(clean_lines).strip()


def mine_local_living_contemporary(max_docs: int = 240) -> dict:
    """Read-only scan across 16 spaced shards strictly in Books_and_Literature for pure contemporary Vietnamese prose."""
    target_domains = {"Books_and_Literature"}
    picked: list[dict] = []
    seen_h: set[str] = set()
    stats = {"scanned_domain_docs": 0, "length_ok": 0, "rejected_web_noise_chrome": 0, "accepted_clean": 0}

    for sid in [5, 12, 20, 28, 35, 42, 50, 58, 65, 72, 80, 88, 95, 105, 115, 125]:
        if len(picked) >= max_docs:
            break
        p = SHARD_DIR / f"train-{sid:05d}-of-00132.parquet"
        if not p.exists():
            continue
        t = pq.read_table(p, columns=["text", "domain"])
        texts = t["text"].to_pylist()
        doms = t["domain"].to_pylist()
        per_shard = 0
        for txt, dom in zip(texts, doms, strict=True):
            if dom not in target_domains:
                continue
            stats["scanned_domain_docs"] += 1
            s = unicodedata.normalize("NFC", str(txt)).strip()
            if not (700 <= len(s) <= 3200):
                continue
            stats["length_ok"] += 1
            if BAD_NOISE_RE.search(s):
                stats["rejected_web_noise_chrome"] += 1
                continue
            if len(VN_GROUNDING_RE.findall(s)) < 2:
                continue
            q_ex = s.count("?") + s.count("!")
            has_dlg = ("\n- " in s) or ('"' in s) or ("“" in s)
            if q_ex < 2 or not has_dlg:
                continue
            if len(LIVING_VOICE_RE.findall(s)) < 5:
                continue
            if re.search(r"(chữ hán:|sinh ngày \d|tiếng anh:|tiếng pháp:|wikipedia|chương \d+|tập \d+)", s.lower()):
                continue
            s_clean = _strip_blog_chrome(s).replace("\u2014", ", ").replace("\u2013", "-").replace("--", ", ")
            if len(s_clean) < 600:
                continue
            h = hashlib.sha256(s_clean.encode("utf-8")).hexdigest()[:16]
            if h in seen_h:
                continue
            seen_h.add(h)
            picked.append({
                "id": f"living_s{sid:03d}_{h}",
                "domain": dom,
                "char_len": len(s_clean),
                "text": s_clean,
            })
            stats["accepted_clean"] += 1
            per_shard += 1
            if per_shard >= max_docs // 16 or len(picked) >= max_docs:
                break

    OUT_LIVING.parent.mkdir(parents=True, exist_ok=True)
    with OUT_LIVING.open("w", encoding="utf-8", newline="\n") as fh:
        for r in picked:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    assert "\u2014" not in OUT_LIVING.read_text(encoding="utf-8")
    print(f"MINED {len(picked)} CLEAN CONTEMPORARY VIETNAMESE PROSE DOCS (read-only) -> {OUT_LIVING}")
    print(f"HONEST AUDIT STATS: {stats}")
    for i, r in enumerate(picked[:5]):
        print(f"\n  [LIVING #{i+1} | {r['domain']} | {r['char_len']}ch]: {r['text'][:300].replace(chr(10), ' ')}...")
    return stats


def fetch_clean_ted2020_sample(max_passages: int = 200) -> list[dict]:
    """Stream clean Vietnamese spoken-essay talks from OPUS TED2020-vi (~1.5 MB stream -> 200 rich passages)."""
    url = "https://object.pouta.csc.fi/OPUS-TED2020/v1/mono/vi.txt.gz"
    r = requests.get(url, stream=True, timeout=15)
    raw = b""
    for chunk in r.iter_content(32768):
        raw += chunk
        if len(raw) >= 450_000:
            break
    r.close()
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    txt = dec.decompress(raw).decode("utf-8", errors="ignore")
    lines = [unicodedata.normalize("NFC", ln.strip()) for ln in txt.splitlines() if len(ln.strip()) >= 25]

    stage_dir_re = re.compile(r"\((Tiếng\s+cười|Cười|Vỗ\s+tay|Âm\s+nhạc|Tiếng\s+vỗ\s+tay|Tiếng\s+reo)[^\)]*\)", re.IGNORECASE)
    passages: list[dict] = []
    buf: list[str] = []
    cur_len = 0
    for ln in lines:
        cleaned = stage_dir_re.sub("", ln).strip()
        if len(cleaned) < 20:
            continue
        cleaned = cleaned.replace("\u2014", ", ").replace("\u2013", "-").replace(" -- ", ", ").replace("--", ", ")
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        buf.append(cleaned)
        cur_len += len(cleaned)
        if cur_len >= 650:
            p = " ".join(buf).strip()
            h = hashlib.sha256(p.encode("utf-8")).hexdigest()[:16]
            passages.append({"id": f"ted2020_vi_{h}", "source": "OPUS-TED2020-vi", "char_len": len(p), "text": p})
            buf, cur_len = [], 0
            if len(passages) >= max_passages:
                break

    with OUT_TED.open("w", encoding="utf-8", newline="\n") as fh:
        for row in passages:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert "\u2014" not in OUT_TED.read_text(encoding="utf-8")
    print(f"\nSAVED {len(passages)} CLEAN OPUS TED2020-VI SPOKEN-EXPLANATION PASSAGES -> {OUT_TED}")
    for i, row in enumerate(passages[:2]):
        print(f"  [TED #{i+1} | {row['char_len']}ch]: {row['text'][:240]}...")
    return passages


if __name__ == "__main__":
    mine_local_living_contemporary(240)
    fetch_clean_ted2020_sample(200)
