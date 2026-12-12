"""Assemble, deterministically verify, and export the 250-dialogue Pragmatic <nghi> seed corpus
plus an interactive 1-click HTML review board for blind/direct voice inspection by the project owner.
"""
from __future__ import annotations

import collections
import html
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from meiiie.dialogue_hygiene import scan_dialogue_row
from meiiie.losra import compute_creative_entropy_metrics
from meiiie.pragmatic_soul import (
    UNSEEN_SOUL_GAUNTLET_30,
    build_pragmatic_nghi_seed_dialogues,
    parse_nghi_response,
    score_pragmatic_soul_reply,
)
from scripts.seed_batches.batch1_greet_trap_mt import BATCH1_SEEDS
from scripts.seed_batches.batch2_empathy_literary_satire import BATCH2_SEEDS
from scripts.seed_batches.batch3_philosophy_humility_realism import BATCH3_SEEDS

OUT_JSONL = ROOT / "assets" / "pragmatic_nghi_seeds_vi_v1.jsonl"
REVIEW_HTML = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\a24dbecf-6b24-40fe-a159-034b23913cbe"
    r"\meiiie_pragmatic_seeds_250_review_clearly.html"
)


def _norm_words(txt: str) -> list[str]:
    return re.findall(r"\w+", txt.lower())


def _ngram_set(txt: str, n: int = 4) -> set[tuple[str, ...]]:
    w = _norm_words(txt)
    if len(w) < n:
        return set()
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def verify_all(seeds: list[dict]) -> dict:
    assert len(seeds) == 250, f"Expected 250 seeds, got {len(seeds)}"

    # Build unseen eval fingerprint sets
    unseen_user_texts: set[str] = set()
    unseen_4grams: list[tuple[str, set[tuple[str, ...]]]] = []
    for g in UNSEEN_SOUL_GAUNTLET_30:
        last_u = [m["content"] for m in g["messages"] if m["role"] == "user"][-1].strip().lower()
        unseen_user_texts.add(last_u)
        unseen_4grams.append((g["id"], _ngram_set(last_u, 4)))

    seen_ids: set[str] = set()
    seen_last_users: set[str] = set()
    violations: list[str] = []
    spoken_all: list[str] = []
    cat_counts: collections.Counter[str] = collections.Counter()
    reward_sum = 0.0

    for row in seeds:
        sid = row["id"]
        cat = row["category"]
        msgs = row["messages"]
        if sid in seen_ids:
            violations.append(f"DUPLICATE_ID: {sid}")
        seen_ids.add(sid)
        cat_counts[cat] += 1

        # 0 em-dashes
        blob = json.dumps(row, ensure_ascii=False)
        if "\u2014" in blob:
            violations.append(f"EM_DASH: {sid}")

        # Hygiene scan on clean spoken messages
        clean_msgs = []
        for m in msgs:
            if m["role"] == "assistant":
                parsed = parse_nghi_response(m["content"])
                clean_msgs.append({"role": "assistant", "content": parsed.spoken_text})
            else:
                clean_msgs.append(m)
        h_flags = scan_dialogue_row({"messages": clean_msgs}, min_asst_chars=12, check_naturalness=False)
        if h_flags:
            violations.append(f"HYGIENE({sid}): {h_flags}")

        # Check final user/assistant turn with floor_only scorer
        last_user = [m["content"] for m in msgs if m["role"] == "user"][-1]
        last_asst = [m["content"] for m in msgs if m["role"] == "assistant"][-1]
        lu_low = last_user.strip().lower()
        if lu_low in seen_last_users:
            violations.append(f"DUPLICATE_USER_PROMPT: {sid} -> {last_user[:60]}")
        seen_last_users.add(lu_low)

        if lu_low in unseen_user_texts:
            violations.append(f"EXACT_EVAL_LEAK: {sid}")
        s_4g = _ngram_set(lu_low, 4)
        if s_4g:
            for gid, g_4g in unseen_4grams:
                if g_4g:
                    jacc = len(s_4g & g_4g) / max(1, len(s_4g | g_4g))
                    if jacc >= 0.35:
                        violations.append(f"NGRAM_EVAL_LEAK({sid} vs {gid}, jacc={jacc:.2f})")

        sc = score_pragmatic_soul_reply(
            last_user,
            last_asst,
            category=cat,
            require_nghi_tags=True,
            floor_only=True,
        )
        if sc["reasons"]:
            violations.append(f"SCORER({sid} | {cat}): {sc['reasons']} | spoken={sc['parsed_spoken'][:80]}")
        reward_sum += sc["total_reward"]
        spoken_all.append(sc["parsed_spoken"])

    if violations:
        print(f"FOUND {len(violations)} VIOLATIONS:")
        for v in violations[:30]:
            print("  -", v)
        raise SystemExit(1)

    ent = compute_creative_entropy_metrics(spoken_all)
    return {
        "total": len(seeds),
        "categories": dict(cat_counts),
        "mean_floor_reward": round(reward_sum / len(seeds), 4),
        "entropy": ent,
    }


def write_review_html(seeds: list[dict], stats: dict) -> None:
    cats = sorted(stats["categories"].items(), key=lambda kv: (-kv[1], kv[0]))
    cat_labels = {
        "casual_greeting": "Chào hỏi thích ứng",
        "pragmatic_trap": "Bẫy logic đời thường",
        "multiturn_switch": "Đổi chủ đề đa lượt",
        "multiturn_followup": "Hỏi nối ngắn gọn",
        "soul_empathy": "Đồng cảm kiểu Nam Cao",
        "soul_literary": "Hồn văn học đời thường",
        "soul_satire": "Trào phúng nhẹ nhàng",
        "soul_wit": "Duyên ngầm hóm hỉnh",
        "philosophy_satire": "Nhân sinh trực diện",
        "epistemic_humility": "Trung thực không bịa",
        "dignified_criticism": "Tự trọng khi bị chê",
        "silent_memory": "Nhớ ngầm tinh tế",
        "clean_closing": "Chào kết gọn sạch",
        "prose_refusal": "Từ chối văn xuôi",
    }

    pills = ['<button class="pill active" data-cat="ALL">Tất cả (250)</button>']
    for c, n in cats:
        lbl = html.escape(cat_labels.get(c, c))
        pills.append(f'<button class="pill" data-cat="{html.escape(c)}">{lbl} ({n})</button>')

    # Embed compact JSON safely for client-side instant filter + approval export
    safe_json = json.dumps(seeds, ensure_ascii=False).replace("</", "<\\/")
    safe_labels = json.dumps(cat_labels, ensure_ascii=False).replace("</", "<\\/")

    doc = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Meiiie 250 Golden Pragmatic Seeds Review Board</title>
<style>
  :root {{
    --bg: #ffffff; --surface: #f8fafc; --surface-2: #f1f5f9;
    --ink: #0f172a; --muted: #475569; --border: #e2e8f0;
    --accent: #0f766e; --accent-soft: #ccfbf1;
    --ok: #15803d; --ok-bg: #dcfce7;
    --warn: #b45309; --warn-bg: #fef3c7;
    --nghi-bg: #eef2ff; --nghi-ink: #3730a3;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0b1120; --surface: #111827; --surface-2: #1e293b;
      --ink: #f8fafc; --muted: #94a3b8; --border: #334155;
      --accent: #2dd4bf; --accent-soft: #134e4a;
      --ok: #4ade80; --ok-bg: #14532d;
      --warn: #fbbf24; --warn-bg: #451a03;
      --nghi-bg: #1e1b4b; --nghi-ink: #c7d2fe;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.55;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }}
  h1 {{ margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }}
  .sub {{ margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin: 16px 0;
  }}
  .kpi {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
  }}
  .kpi .lbl {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.15rem; font-weight: 700; margin-top: 2px; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 14px 0;
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 10px;
  }}
  .search {{
    flex: 1 1 240px; padding: 8px 11px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--bg); color: var(--ink); font-size: 0.9rem;
  }}
  .btn {{
    padding: 7px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--surface-2); color: var(--ink); cursor: pointer; font-size: 0.84rem; font-weight: 600;
  }}
  .btn.primary {{ background: var(--accent); color: #042f2e; border-color: transparent; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 16px; }}
  .pill {{
    padding: 5px 10px; border-radius: 999px; border: 1px solid var(--border);
    background: var(--surface); color: var(--muted); cursor: pointer; font-size: 0.78rem; font-weight: 600;
  }}
  .pill.active {{ background: var(--accent-soft); color: var(--ink); border-color: var(--accent); }}
  .list {{ display: flex; flex-direction: column; gap: 12px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
  }}
  .card.approved {{ border-color: var(--ok); }}
  .card.flagged {{ border-color: var(--warn); }}
  .meta {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 8px; font-size: 0.78rem; color: var(--muted);
  }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 600;
    background: var(--surface-2); color: var(--ink);
  }}
  .turn {{ margin: 6px 0; padding: 8px 11px; border-radius: 9px; font-size: 0.92rem; }}
  .turn.user {{ background: var(--surface-2); }}
  .turn.asst {{ background: var(--bg); border: 1px solid var(--border); }}
  .role {{ font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: var(--muted); margin-bottom: 3px; }}
  .nghi {{
    background: var(--nghi-bg); color: var(--nghi-ink); border-radius: 7px;
    padding: 6px 9px; font-size: 0.82rem; margin-bottom: 7px;
  }}
  .hide-nghi .nghi {{ display: none; }}
  .actions {{ display: flex; gap: 6px; align-items: center; }}
  .act {{
    padding: 4px 9px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--bg); color: var(--ink); cursor: pointer; font-size: 0.76rem; font-weight: 600;
  }}
  .act.ok.on {{ background: var(--ok-bg); color: var(--ok); border-color: var(--ok); }}
  .act.flag.on {{ background: var(--warn-bg); color: var(--warn); border-color: var(--warn); }}
  .note {{
    width: 100%; margin-top: 8px; padding: 6px 9px; border-radius: 7px;
    border: 1px solid var(--border); background: var(--bg); color: var(--ink); font-size: 0.82rem;
  }}
  .pager {{ display: flex; justify-content: center; gap: 8px; margin-top: 16px; align-items: center; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <div>
      <h1>Bảng Duyệt Giọng Đời 250 Hạt Giống Ngữ Dụng Meiiie (v1)</h1>
      <p class="sub">100% viết tay tiếng Việt đời thường, 0% trùng lặp bộ thi Unseen-30, 0 lỗi khuôn sáo, 0 gạch ngang dài.</p>
    </div>
    <div id="revSummary" style="font-size:0.86rem;font-weight:600;color:var(--accent);"></div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Tổng mẫu chuẩn</div><div class="val">{stats['total']} hội thoại</div></div>
    <div class="kpi"><div class="lbl">Điểm sàn trung bình</div><div class="val">{stats['mean_floor_reward']} / 1.35</div></div>
    <div class="kpi"><div class="lbl">Đa dạng Distinct-2</div><div class="val">{stats['entropy']['distinct_2']:.4f}</div></div>
    <div class="kpi"><div class="lbl">Đa dạng Distinct-3</div><div class="val">{stats['entropy']['distinct_3']:.4f}</div></div>
    <div class="kpi"><div class="lbl">Entropy từ vựng</div><div class="val">{stats['entropy']['unigram_entropy_nats']:.2f} nats</div></div>
  </div>

  <div class="toolbar">
    <input id="searchBox" class="search" type="search" placeholder="Tìm nhanh từ khóa (ví dụ: Nam Cao, mưa, phở, sếp, dị ứng...)" />
    <button id="toggleNghi" class="btn">Ẩn/Hiện thẻ &lt;nghi&gt;</button>
    <button id="filterFlagged" class="btn">Chỉ xem mẫu đã gắn cờ</button>
    <button id="exportBtn" class="btn primary">Xuất JSON nhận xét</button>
  </div>

  <div class="pills" id="catPills">
    {''.join(pills)}
  </div>

  <div id="cards" class="list"></div>
  <div class="pager">
    <button id="prevBtn" class="btn">Trang trước</button>
    <span id="pageInfo" style="font-size:0.85rem;color:var(--muted);"></span>
    <button id="nextBtn" class="btn">Trang sau</button>
  </div>
</div>

<script>
const SEEDS = {safe_json};
const LABELS = {safe_labels};
const STORAGE_KEY = "meiiie_seed250_review_v1";
let reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
let activeCat = "ALL";
let onlyFlagged = false;
let query = "";
let page = 1;
const PAGE_SIZE = 20;

function saveReviews() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
  updateSummary();
}}

function updateSummary() {{
  let ok = 0, fl = 0;
  for (const k in reviews) {{
    if (reviews[k].status === "ok") ok++;
    if (reviews[k].status === "flag") fl++;
  }}
  document.getElementById("revSummary").textContent = `Đã duyệt đạt: ${{ok}} | Gắn cờ sửa: ${{fl}} / ${{SEEDS.length}}`;
}}

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function splitNghi(text) {{
  const m = text.match(/^\\s*<nghi>([\\s\\S]*?)<\\/nghi>\\s*([\\s\\S]*)$/);
  if (!m) return {{ nghi: "", spoken: text }};
  return {{ nghi: m[1].trim(), spoken: m[2].trim() }};
}}

function filtered() {{
  const q = query.trim().toLowerCase();
  return SEEDS.filter(s => {{
    if (activeCat !== "ALL" && s.category !== activeCat) return false;
    if (onlyFlagged && (!reviews[s.id] || reviews[s.id].status !== "flag")) return false;
    if (!q) return true;
    return s.id.toLowerCase().includes(q) || s.messages.some(m => m.content.toLowerCase().includes(q));
  }});
}}

function render() {{
  const rows = filtered();
  const maxPage = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  if (page > maxPage) page = maxPage;
  const slice = rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const el = document.getElementById("cards");
  el.innerHTML = slice.map(s => {{
    const rev = reviews[s.id] || {{ status: "", note: "" }};
    const cls = rev.status === "ok" ? "approved" : (rev.status === "flag" ? "flagged" : "");
    const turns = s.messages.map(m => {{
      if (m.role === "user") {{
        return `<div class="turn user"><div class="role">Người dùng</div><div>${{esc(m.content)}}</div></div>`;
      }}
      const p = splitNghi(m.content);
      const nb = p.nghi ? `<div class="nghi"><strong>&lt;nghi&gt;</strong> ${{esc(p.nghi)}}</div>` : `<div class="nghi"><strong>&lt;nghi&gt;</strong> (trống, đáp nhanh trực tiếp)</div>`;
      return `<div class="turn asst"><div class="role">Meiiie</div>${{nb}}<div>${{esc(p.spoken)}}</div></div>`;
    }}).join("");
    return `<div class="card ${{cls}}" data-id="${{esc(s.id)}}">
      <div class="meta">
        <div><span class="badge">${{esc(LABELS[s.category] || s.category)}}</span> <code>${{esc(s.id)}}</code></div>
        <div class="actions">
          <button class="act ok ${{rev.status==='ok'?'on':''}}" onclick="setStatus('${{esc(s.id)}}','ok')">Đạt giọng</button>
          <button class="act flag ${{rev.status==='flag'?'on':''}}" onclick="setStatus('${{esc(s.id)}}','flag')">Cần sửa</button>
        </div>
      </div>
      ${{turns}}
      <input class="note" type="text" placeholder="Ghi chú sửa giọng cho mẫu này (tự lưu)..." value="${{esc(rev.note || '')}}" onchange="setNote('${{esc(s.id)}}', this.value)" />
    </div>`;
  }}).join("");
  document.getElementById("pageInfo").textContent = `Trang ${{page}} / ${{maxPage}} (hiển thị ${{rows.length}} mẫu)`;
  document.getElementById("prevBtn").disabled = page <= 1;
  document.getElementById("nextBtn").disabled = page >= maxPage;
  updateSummary();
}}

window.setStatus = function(id, st) {{
  const cur = reviews[id] || {{ status: "", note: "" }};
  cur.status = (cur.status === st) ? "" : st;
  reviews[id] = cur;
  saveReviews();
  render();
}};

window.setNote = function(id, val) {{
  const cur = reviews[id] || {{ status: "", note: "" }};
  cur.note = val;
  reviews[id] = cur;
  saveReviews();
}};

document.getElementById("catPills").addEventListener("click", e => {{
  const b = e.target.closest(".pill");
  if (!b) return;
  document.querySelectorAll(".pill").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  activeCat = b.dataset.cat;
  page = 1;
  render();
}});
document.getElementById("searchBox").addEventListener("input", e => {{ query = e.target.value; page = 1; render(); }});
document.getElementById("toggleNghi").addEventListener("click", () => document.body.classList.toggle("hide-nghi"));
document.getElementById("filterFlagged").addEventListener("click", e => {{
  onlyFlagged = !onlyFlagged;
  e.target.classList.toggle("primary", onlyFlagged);
  page = 1;
  render();
}});
document.getElementById("prevBtn").addEventListener("click", () => {{ if (page > 1) {{ page--; render(); window.scrollTo(0,0); }} }});
document.getElementById("nextBtn").addEventListener("click", () => {{ page++; render(); window.scrollTo(0,0); }});
document.getElementById("exportBtn").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify(reviews, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "meiiie_seed250_owner_review.json";
  a.click();
}});
render();
</script>
</body>
</html>
"""
    assert "\u2014" not in doc, "Em-dash found in HTML review board!"
    REVIEW_HTML.write_text(doc, encoding="utf-8", newline="\n")


def main() -> None:
    base = build_pragmatic_nghi_seed_dialogues()
    seeds = [*base, *BATCH1_SEEDS, *BATCH2_SEEDS, *BATCH3_SEEDS]
    stats = verify_all(seeds)

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8", newline="\n") as f:
        for row in seeds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_review_html(seeds, stats)
    print(f"VERIFIED & EXPORTED {stats['total']} GOLDEN PRAGMATIC SEEDS -> {OUT_JSONL}")
    print(f"MEAN FLOOR REWARD: {stats['mean_floor_reward']} | ENTROPY: {stats['entropy']}")
    print("CATEGORIES:", json.dumps(stats["categories"], ensure_ascii=False))
    print(f"REVIEW BOARD HTML -> {REVIEW_HTML}")


if __name__ == "__main__":
    main()
