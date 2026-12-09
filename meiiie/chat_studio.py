"""Local interactive Chat & Blind A/B Evaluation Studio for Meiiie v2 checkpoints.

Zero external web dependencies (Python stdlib http.server + clean responsive UI).
Supports single-checkpoint interactive testing AND side-by-side Blind A/B Arena
that saves human preference votes directly into SimPO-ready JSONL (`human_votes.jsonl`).

Run:
    py -m meiiie.chat_studio --checkpoint D:\Meiiie\runs\meiiie_60m_v2_kaggle_s1\latest.pt
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import time

import torch
from tokenizers import Tokenizer

from meiiie.chat_format import (
    decode_assistant_reply,
    format_messages_prompt,
    get_stop_token_ids,
    trim_messages_for_budget,
)
from meiiie.config import MeiiieConfig
from meiiie.eval_vn import cadence_byte_and_slop_audit, evaluate_generation_surface
from meiiie.fact_edit_layer import FactBank, generate_with_fact_bank
from meiiie.model import MeiiieV2
from meiiie.prosody import check_luc_bat


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Meiiie v2 · Xưởng thử nghiệm &amp; Chấm mù A/B</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --err:#f85149; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }
    .wrap { max-width: 1020px; margin: 0 auto; padding: 20px 16px 40px; }
    header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-end; gap:12px; border-bottom:1px solid var(--border); padding-bottom:14px; margin-bottom:18px; }
    h1 { margin:0; font-size:20px; font-weight:600; }
    .sub { font-size:12px; color:var(--muted); margin-top:4px; }
    .badge { font-family:ui-monospace,Consolas,monospace; font-size:12px; padding:4px 10px; border-radius:999px; border:1px solid var(--border); background:var(--card); color:var(--ok); }
    .tabs { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }
    .tab { padding:7px 14px; border-radius:8px; border:1px solid var(--border); background:var(--card); color:var(--muted); cursor:pointer; font-size:13px; font-weight:500; }
    .tab.active { background:var(--accent); color:#0d1117; border-color:var(--accent); }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:14px; }
    .row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
    .grid2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:12px; }
    .chips { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
    .chip { font-size:12px; padding:4px 10px; border-radius:6px; border:1px solid var(--border); background:var(--bg); color:var(--muted); cursor:pointer; }
    .chip:hover { color:var(--fg); border-color:var(--accent); }
    textarea { width:100%; min-height:76px; resize:vertical; background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-family:inherit; font-size:14px; }
    select, input[type=number] { background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 8px; font-size:12px; }
    button.primary { background:var(--accent); color:#0d1117; border:none; border-radius:8px; padding:8px 16px; font-weight:600; font-size:13px; cursor:pointer; }
    button.secondary { background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:7px 14px; font-size:12px; cursor:pointer; }
    button.secondary:hover { border-color:var(--accent); }
    button:disabled { opacity:0.5; cursor:wait; }
    .out-box { background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:14px; white-space:pre-wrap; font-size:14px; min-height:92px; }
    .metrics { display:flex; flex-wrap:wrap; gap:12px; font-family:ui-monospace,Consolas,monospace; font-size:12px; color:var(--muted); margin-top:10px; }
    .m-ok { color:var(--ok); } .m-warn { color:var(--warn); } .m-err { color:var(--err); }
    .hidden { display:none; }
    label { font-size:12px; color:var(--muted); display:inline-flex; align-items:center; gap:6px; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>Meiiie v2 · Xưởng thử nghiệm &amp; Chấm mù A/B</h1>
        <div class="sub" id="model-info">Đang tải thông tin checkpoint...</div>
      </div>
      <div class="badge" id="status-badge">Sẵn sàng</div>
    </header>

    <div class="tabs">
      <button id="tb-chat" class="tab active" onclick="openTab('chat')">1. Thử sinh &amp; Trò chuyện</button>
      <button id="tb-blind" class="tab" onclick="openTab('blind')">2. Chấm mù A/B (lưu SimPO)</button>
      <button id="tb-eval" class="tab" onclick="openTab('eval')">3. Bộ 24 đề chuẩn (vn_eval_v1)</button>
    </div>

    <!-- TAB 1: SINGLE GENERATE -->
    <section id="panel-chat">
      <div class="card">
        <div class="chips">
          <button class="chip" onclick="fillPrompt('chat','hello tôi nè')">hello tôi nè</button>
          <button class="chip" onclick="fillPrompt('tanvan','Chiều cuối thu, mưa vừa tạnh trên con phố nhỏ Hà Nội,')">Tản văn Hà Nội</button>
          <button class="chip" onclick="fillPrompt('tho','Trăng lên gác mái hiên nhà,\\nGió thu khe khẽ qua tà áo nâu.\\n')">Thơ lục bát</button>
          <button class="chip" onclick="fillPrompt('kienthuc','Hà Nội là thủ đô của Việt Nam, nổi tiếng với')">Kiến thức Việt</button>
          <button class="chip" onclick="fillPrompt('raw','Chào bạn, hôm nay bạn thấy thế nào?')">Chế độ thô (Base)</button>
        </div>
        <textarea id="prompt-in" placeholder="Nhập câu tiếng Việt muốn thử..."></textarea>
        <div class="row" style="margin-top:10px; justify-content:space-between;">
          <div class="row">
            <label>Chế độ
              <select id="mode">
                <option value="chat" selected>Hỏi đáp / Chat (&lt;|hoithoai|&gt;)</option>
                <option value="tanvan">Tản văn · viết tiếp (&lt;|tanvan|&gt;)</option>
                <option value="kienthuc">Kiến thức · viết tiếp (&lt;|kienthuc|&gt;)</option>
                <option value="tho">Thơ lục bát · viết tiếp (&lt;|tho|&gt;)</option>
                <option value="raw">Thô (không gắn thẻ)</option>
              </select>
            </label>
            <label>Nhiệt độ <input id="temp" type="number" value="0.5" step="0.1" min="0" max="1.5" style="width:64px"></label>
            <label>Số token <input id="max-tok" type="number" value="80" step="16" min="16" max="256" style="width:70px"></label>
          </div>
          <div class="row">
            <button id="btn-reset" class="secondary" onclick="resetChat()">Xóa lịch sử (0 lượt)</button>
            <button id="btn-gen" class="primary" onclick="runGenerate()">Gửi / Sinh</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="sub" style="margin-bottom:8px;">Hội thoại đa lượt &amp; Đầu ra nguyên gốc của Meiiie</div>
        <div id="out-text" class="out-box">Bấm "Gửi / Sinh" để trò chuyện nhiều lượt (ở chế độ Hỏi đáp / Chat) hoặc viết tiếp văn bản.</div>
        <div id="out-metrics" class="metrics"></div>
      </div>
    </section>

    <!-- TAB 2: BLIND A/B ARENA -->
    <section id="panel-blind" class="hidden">
      <div class="card">
        <div class="row" style="justify-content:space-between; margin-bottom:8px;">
          <div class="sub" id="arena-desc">So sánh mù 2 cấu hình/checkpoint song song; phiếu chấm lưu thẳng vào human_votes.jsonl cho vòng SimPO.</div>
          <div class="sub" id="vote-count">Phiếu đã lưu: 0</div>
        </div>
        <textarea id="ab-prompt" placeholder="Nhập đề thử hoặc bấm chọn ngẫu nhiên từ 24 đề chuẩn..."></textarea>
        <div class="row" style="margin-top:10px; justify-content:space-between;">
          <div class="row">
            <button class="secondary" onclick="pickRandomEvalForAB()">Lấy ngẫu nhiên 1 đề chuẩn</button>
            <label>Chế độ
              <select id="ab-mode">
                <option value="raw">Thô (giữ nguyên thẻ)</option>
                <option value="tanvan">Tản văn</option>
                <option value="chat">Chat</option>
              </select>
            </label>
          </div>
          <button id="btn-ab" class="primary" onclick="runBlindAB()">Sinh song song A &amp; B</button>
        </div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="row" style="justify-content:space-between; margin-bottom:8px;">
            <strong>Ứng viên A</strong>
            <span id="ab-label-a" class="sub">Ẩn danh tính</span>
          </div>
          <div id="ab-out-a" class="out-box">Chờ sinh...</div>
        </div>
        <div class="card">
          <div class="row" style="justify-content:space-between; margin-bottom:8px;">
            <strong>Ứng viên B</strong>
            <span id="ab-label-b" class="sub">Ẩn danh tính</span>
          </div>
          <div id="ab-out-b" class="out-box">Chờ sinh...</div>
        </div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:center; gap:10px;">
          <button id="v-a" class="primary" disabled onclick="castVote('A')">A hay hơn</button>
          <button id="v-b" class="primary" disabled onclick="castVote('B')">B hay hơn</button>
          <button id="v-tie" class="secondary" disabled onclick="castVote('tie')">Hòa nhau</button>
          <button id="v-bad" class="secondary" disabled onclick="castVote('both_bad')">Cả hai đều yếu</button>
        </div>
        <div id="vote-feedback" class="sub" style="text-align:center; margin-top:8px;"></div>
      </div>
    </section>

    <!-- TAB 3: 24 FROZEN EVAL PROMPTS -->
    <section id="panel-eval" class="hidden">
      <div class="card">
        <div class="row" style="justify-content:space-between; margin-bottom:10px;">
          <div class="sub">Chọn 1 trong 24 đề đánh giá cố định (vn_eval_v1.jsonl) để thử trực tiếp</div>
          <select id="eval-select" onchange="pickEvalPrompt()"></select>
        </div>
        <div id="eval-preview" class="out-box" style="min-height:54px; margin-bottom:10px;"></div>
        <div class="row">
          <button class="primary" onclick="sendEvalToChat()">Thử ở Tab 1</button>
          <button class="secondary" onclick="sendEvalToAB()">Đưa sang Chấm mù A/B</button>
        </div>
      </div>
    </section>
  </div>

  <script>
    let EVAL_PROMPTS = [];
    let LAST_AB = null;
    let CHAT_HISTORY = [];

    function resetChat() {
      CHAT_HISTORY = [];
      document.getElementById("btn-reset").textContent = "Xóa lịch sử (0 lượt)";
      document.getElementById("out-text").textContent = "Đã bắt đầu cuộc trò chuyện mới.";
      document.getElementById("out-metrics").innerHTML = "";
    }
    function renderTranscript() {
      const box = document.getElementById("out-text");
      box.textContent = CHAT_HISTORY.map(m => (m.role === "user" ? "BẠN: " : "MEIIIE: ") + m.content).join("\\n\\n");
      const turns = Math.floor(CHAT_HISTORY.length / 2);
      document.getElementById("btn-reset").textContent = `Xóa lịch sử (${turns} lượt)`;
    }

    async function init() {
      const r = await fetch("/api/health");
      const d = await r.json();
      const bTxt = d.checkpoint_b ? ` · Đối chiếu B: ${d.checkpoint_b} (bước ${d.step_b})` : " · Chấm mù: temp 0,55 vs 0,85";
      document.getElementById("model-info").textContent = `${d.checkpoint} · bước ${d.step} · ${(d.params/1e6).toFixed(2)}M tham số · ${d.device}${bTxt}`;
      document.getElementById("vote-count").textContent = `Phiếu đã lưu: ${d.votes_saved}`;
      const r2 = await fetch("/api/eval_prompts");
      EVAL_PROMPTS = await r2.json();
      const sel = document.getElementById("eval-select");
      sel.innerHTML = EVAL_PROMPTS.map((p, i) => `<option value="${i}">[${p.lane}] ${p.id}</option>`).join("");
      pickEvalPrompt();
    }
    function openTab(k) {
      ["chat","blind","eval"].forEach(t => {
        document.getElementById("panel-" + t).classList.toggle("hidden", t !== k);
        document.getElementById("tb-" + t).classList.toggle("active", t === k);
      });
    }
    function fillPrompt(mode, txt) {
      document.getElementById("mode").value = mode;
      document.getElementById("prompt-in").value = txt;
    }
    function pickEvalPrompt() {
      const idx = parseInt(document.getElementById("eval-select").value || "0", 10);
      if (EVAL_PROMPTS[idx]) document.getElementById("eval-preview").textContent = EVAL_PROMPTS[idx].prompt;
    }
    function sendEvalToChat() {
      const idx = parseInt(document.getElementById("eval-select").value || "0", 10);
      if (!EVAL_PROMPTS[idx]) return;
      document.getElementById("mode").value = "raw";
      document.getElementById("prompt-in").value = EVAL_PROMPTS[idx].prompt;
      openTab("chat");
      runGenerate();
    }
    function sendEvalToAB() {
      const idx = parseInt(document.getElementById("eval-select").value || "0", 10);
      if (!EVAL_PROMPTS[idx]) return;
      document.getElementById("ab-mode").value = "raw";
      document.getElementById("ab-prompt").value = EVAL_PROMPTS[idx].prompt;
      openTab("blind");
      runBlindAB();
    }
    function pickRandomEvalForAB() {
      if (!EVAL_PROMPTS.length) return;
      const item = EVAL_PROMPTS[Math.floor(Math.random() * EVAL_PROMPTS.length)];
      document.getElementById("ab-mode").value = "raw";
      document.getElementById("ab-prompt").value = item.prompt;
    }
    async function runGenerate() {
      const btn = document.getElementById("btn-gen");
      const mode = document.getElementById("mode").value;
      const prompt = document.getElementById("prompt-in").value.trim();
      if (!prompt) return;
      btn.disabled = true;
      document.getElementById("status-badge").textContent = "Đang sinh...";
      try {
        const payload = {
          prompt: prompt,
          mode: mode,
          temperature: parseFloat(document.getElementById("temp").value || "0.5"),
          max_new_tokens: parseInt(document.getElementById("max-tok").value || "80", 10)
        };
        if (mode === "chat") {
          payload.messages = CHAT_HISTORY.concat([{role: "user", content: prompt}]);
        }
        const res = await fetch("/api/generate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload)
        });
        const d = await res.json();
        const reply = d.generation || "(rỗng)";
        if (mode === "chat") {
          CHAT_HISTORY.push({role: "user", content: prompt});
          CHAT_HISTORY.push({role: "assistant", content: reply});
          document.getElementById("prompt-in").value = "";
          renderTranscript();
        } else {
          document.getElementById("out-text").textContent = reply;
        }
        const s = d.surface || {};
        const utfClass = (s.utf8_replacement_rate || 0) === 0 ? "m-ok" : "m-err";
        const repClass = (s.mean_repeated_trigram || 0) < 0.15 ? "m-ok" : "m-err";
        let extra = "";
        if (d.prosody) extra = `<span>Lục bát: <strong class="${d.prosody.compliant ? 'm-ok' : 'm-warn'}">${d.prosody.compliant ? 'Đạt' : 'Chưa đạt'}</strong></span>`;
        document.getElementById("out-metrics").innerHTML = `
          <span>Tốc độ: <strong>${d.tok_s} tok/s</strong> (${d.elapsed_sec}s)</span>
          <span>Lỗi UTF-8: <strong class="${utfClass}">${((s.utf8_replacement_rate||0)*100).toFixed(1)}%</strong></span>
          <span>Lặp cụm 3 từ: <strong class="${repClass}">${((s.mean_repeated_trigram||0)*100).toFixed(1)}%</strong></span>
          <span>AI slop: <strong>${s.mean_ai_slop_hits || 0}</strong></span>
          ${extra}
        `;
        if (d.fact_edit?.triggered) {
          const source = d.fact_edit.evidence;
          const linked = source.startsWith("https://");
          const badge = document.createElement(linked ? "a" : "span");
          badge.className = "badge";
          if (linked) {
            badge.href = source;
            badge.target = "_blank";
            badge.rel = "noopener noreferrer";
          }
          badge.title = source;
          badge.textContent = (d.fact_edit.complete ? "Nguồn · " : "Trích đoạn · ") + (linked ? badge.hostname : source);
          document.getElementById("out-metrics").append(badge);
        }
      } finally {
        btn.disabled = false;
        document.getElementById("status-badge").textContent = "Sẵn sàng";
      }
    }
    async function runBlindAB() {
      const btn = document.getElementById("btn-ab");
      btn.disabled = true;
      ["v-a","v-b","v-tie","v-bad"].forEach(id => document.getElementById(id).disabled = true);
      document.getElementById("ab-label-a").textContent = "Ẩn danh tính";
      document.getElementById("ab-label-b").textContent = "Ẩn danh tính";
      document.getElementById("vote-feedback").textContent = "";
      document.getElementById("status-badge").textContent = "Đang sinh A/B...";
      try {
        const res = await fetch("/api/ab_generate", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            prompt: document.getElementById("ab-prompt").value,
            mode: document.getElementById("ab-mode").value,
            max_new_tokens: 80
          })
        });
        LAST_AB = await res.json();
        document.getElementById("ab-out-a").textContent = LAST_AB.text_a || "(rỗng)";
        document.getElementById("ab-out-b").textContent = LAST_AB.text_b || "(rỗng)";
        ["v-a","v-b","v-tie","v-bad"].forEach(id => document.getElementById(id).disabled = false);
      } finally {
        btn.disabled = false;
        document.getElementById("status-badge").textContent = "Sẵn sàng";
      }
    }
    async function castVote(winner) {
      if (!LAST_AB) return;
      ["v-a","v-b","v-tie","v-bad"].forEach(id => document.getElementById(id).disabled = true);
      const res = await fetch("/api/ab_vote", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ pair_id: LAST_AB.pair_id, winner })
      });
      const d = await res.json();
      document.getElementById("ab-label-a").textContent = d.label_a;
      document.getElementById("ab-label-b").textContent = d.label_b;
      document.getElementById("vote-count").textContent = `Phiếu đã lưu: ${d.votes_saved}`;
      document.getElementById("vote-feedback").textContent = `Đã lưu phiếu (${winner}) vào human_votes.jsonl · A = ${d.label_a} | B = ${d.label_b}`;
    }
    init();
  </script>
</body>
</html>
"""


def _load_model(path: Path, device: torch.device) -> tuple[MeiiieV2, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "compact" in ckpt:
        from meiiie.quant_bench import load_compact_payload
        model = load_compact_payload(ckpt)
        if device.type != "cpu" and ckpt["kind"] in {"dynamic", "int8", "int4-native"}:
            raise ValueError("This checkpoint uses CPU kernels. Launch Studio on CPU.")
        return model.to(device), int(ckpt["step"])
    step = int(ckpt.get("step", 0))
    if device.type == "cpu" and all(w.dtype == torch.float32 for w in ckpt["model"].values()):
        from meiiie.quant_bench import load_fp32_payload
        return load_fp32_payload(ckpt), step
    cfg = MeiiieConfig(**ckpt["config"])
    model = MeiiieV2(cfg)
    model.load_state_dict(ckpt["model"], strict=False)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)
    model.eval()
    return model, step


class StudioRuntime:
    def __init__(
        self,
        checkpoint_path: Path,
        tokenizer_path: Path,
        eval_prompts_path: Path,
        checkpoint_b_path: Path | None = None,
        votes_path: Path = Path(r"D:\Meiiie\assets\sft_v1\human_votes.jsonl"),
        fact_bank_path: Path | None = None,
        prefix_cache: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path
        self.model, self.step = _load_model(checkpoint_path, self.device)
        self.params = (self.model.deployment_parameters if hasattr(self.model, "deployment_parameters")
                       else self.model.count_parameters()["total"])

        self.checkpoint_b_path = checkpoint_b_path if (checkpoint_b_path and checkpoint_b_path.exists()) else None
        self.model_b: MeiiieV2 | None = None
        self.step_b: int | None = None
        if self.checkpoint_b_path is not None:
            self.model_b, self.step_b = _load_model(self.checkpoint_b_path, self.device)

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.fact_bank = FactBank.load(fact_bank_path, checkpoint_path, tokenizer_path) if fact_bank_path else None
        self.prefix_cache = None
        if prefix_cache:
            from meiiie.quant_bench import PrefixCache
            self.prefix_cache = PrefixCache()
        self.eos_id = self.tok.token_to_id("<eos>") or 3
        self.votes_path = votes_path
        self.pending_ab: dict[str, dict] = {}
        self.eval_prompts: list[dict] = []
        if eval_prompts_path.exists():
            self.eval_prompts = [
                json.loads(l) for l in eval_prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()
            ]

    def votes_count(self) -> int:
        if not self.votes_path.exists():
            return 0
        return sum(1 for l in self.votes_path.read_text(encoding="utf-8").splitlines() if l.strip())

    def format_prompt(self, prompt: str, mode: str, messages: list[dict] | None = None, max_new_tokens: int = 80) -> str:
        if mode == "chat":
            if messages:
                budget = max(64, self.model.cfg.max_seq_len - max(8, min(max_new_tokens, 1024)))
                trimmed = trim_messages_for_budget(messages, self.tok, max_prompt_tokens=budget)
                return format_messages_prompt(trimmed, add_generation_prompt=True)
            return format_messages_prompt([{"role": "user", "content": prompt.strip()}], add_generation_prompt=True)
        p = prompt.strip()
        if mode in {"tanvan", "tho", "kienthuc"}:
            return f"<|{mode}|>{p}"
        return prompt

    @torch.no_grad()
    def _run_model(self, model: MeiiieV2, full_prompt: str, temperature: float, max_new_tokens: int,
                   bank: FactBank | None = None) -> tuple[str, int, float, dict]:
        ids = self.tok.encode(full_prompt, add_special_tokens=False).ids or [self.eos_id]
        stop_ids = get_stop_token_ids(self.tok)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        options = dict(
            max_new_tokens=max(8, min(max_new_tokens, 1024)),
            temperature=max(0.0, min(temperature, 1.5)),
            top_p=0.9,
            repetition_penalty=1.12,
            eos_token_id=self.eos_id,
            stop_token_ids=stop_ids,
        )
        trace = {}
        if bank is None:
            cache = getattr(self, "prefix_cache", None)
            if cache is not None and model.cfg.num_loops == 1 and x.size(1) < model.cfg.max_seq_len:
                options["_prefill"] = cache.prepare(model, x)
            out_ids = model.generate(x, **options)
        else:
            out_ids, trace = generate_with_fact_bank(model, x, self.tok, bank, **options)
        dt = max(time.perf_counter() - t0, 1e-6)
        new_ids = out_ids[0, len(ids) :].tolist()
        raw_text = decode_assistant_reply(self.tok, new_ids)
        clean_text = cadence_byte_and_slop_audit(raw_text)["sanitized"]
        return clean_text, len(new_ids), dt, trace

    def generate(
        self,
        prompt: str,
        mode: str = "chat",
        temperature: float = 0.5,
        max_new_tokens: int = 80,
        messages: list[dict] | None = None,
    ) -> dict:
        full_prompt = self.format_prompt(prompt, mode, messages=messages, max_new_tokens=max_new_tokens)
        gen, n_tok, dt, trace = self._run_model(self.model, full_prompt, temperature, max_new_tokens,
                                                self.fact_bank if mode == "chat" else None)
        res = {
            "prompt": full_prompt,
            "generation": gen,
            "new_tokens": n_tok,
            "elapsed_sec": round(dt, 2),
            "tok_s": round(n_tok / dt, 1),
            "surface": evaluate_generation_surface([gen]),
        }
        if mode == "tho":
            res["prosody"] = check_luc_bat(prompt + "\n" + gen).as_dict()
        if trace:
            res["fact_edit"] = trace
        return res

    def ab_generate(self, prompt: str, mode: str = "raw", max_new_tokens: int = 80) -> dict:
        full_prompt = self.format_prompt(prompt, mode)
        if self.model_b is not None and self.checkpoint_b_path is not None:
            g1, _, _, _ = self._run_model(self.model, full_prompt, 0.7, max_new_tokens)
            g2, _, _, _ = self._run_model(self.model_b, full_prompt, 0.7, max_new_tokens)
            cand = [
                (f"{self.checkpoint_path.name} (step {self.step})", g1),
                (f"{self.checkpoint_b_path.name} (step {self.step_b})", g2),
            ]
        else:
            g1, _, _, _ = self._run_model(self.model, full_prompt, 0.55, max_new_tokens)
            g2, _, _, _ = self._run_model(self.model, full_prompt, 0.85, max_new_tokens)
            cand = [
                (f"step {self.step} · temp=0.55", g1),
                (f"step {self.step} · temp=0.85", g2),
            ]
        random.shuffle(cand)
        pair_id = f"ab_{int(time.time() * 1000)}_{random.randint(100,999)}"
        self.pending_ab[pair_id] = {
            "prompt_text": full_prompt,
            "label_a": cand[0][0],
            "text_a": cand[0][1],
            "label_b": cand[1][0],
            "text_b": cand[1][1],
        }
        return {"pair_id": pair_id, "text_a": cand[0][1], "text_b": cand[1][1]}

    def ab_vote(self, pair_id: str, winner: str) -> dict:
        item = self.pending_ab.pop(pair_id, None)
        if item is None:
            return {"error": "unknown pair_id", "votes_saved": self.votes_count()}
        rec = {
            "ts": int(time.time()),
            "prompt_text": item["prompt_text"],
            "winner": winner,
            "label_a": item["label_a"],
            "label_b": item["label_b"],
            "text_a": item["text_a"],
            "text_b": item["text_b"],
        }
        if winner == "A":
            rec["chosen"], rec["rejected"] = item["text_a"], item["text_b"]
        elif winner == "B":
            rec["chosen"], rec["rejected"] = item["text_b"], item["text_a"]
        self.votes_path.parent.mkdir(parents=True, exist_ok=True)
        with self.votes_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {
            "ok": True,
            "label_a": item["label_a"],
            "label_b": item["label_b"],
            "votes_saved": self.votes_count(),
        }


def make_handler(rt: StudioRuntime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj, code: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "checkpoint": rt.checkpoint_path.name,
                        "step": rt.step,
                        "checkpoint_b": rt.checkpoint_b_path.name if rt.checkpoint_b_path else None,
                        "step_b": rt.step_b,
                        "params": rt.params,
                        "device": str(rt.device),
                        "votes_saved": rt.votes_count(),
                    }
                )
            elif self.path == "/api/eval_prompts":
                self._send_json(rt.eval_prompts)
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
            if self.path == "/api/generate":
                out = rt.generate(
                    prompt=payload.get("prompt", ""),
                    mode=payload.get("mode", "chat"),
                    temperature=float(payload.get("temperature", 0.5)),
                    max_new_tokens=int(payload.get("max_new_tokens", 80)),
                    messages=payload.get("messages"),
                )
                self._send_json(out)
            elif self.path == "/api/ab_generate":
                out = rt.ab_generate(
                    prompt=payload.get("prompt", ""),
                    mode=payload.get("mode", "raw"),
                    max_new_tokens=int(payload.get("max_new_tokens", 80)),
                )
                self._send_json(out)
            elif self.path == "/api/ab_vote":
                out = rt.ab_vote(payload.get("pair_id", ""), payload.get("winner", "tie"))
                self._send_json(out)
            else:
                self._send_json({"error": "not found"}, 404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Meiiie v2 Chat & Blind A/B Studio.")
    parser.add_argument("--checkpoint", default=r"D:\Meiiie\runs\meiiie_60m_v2_kaggle_s1\latest.pt")
    parser.add_argument("--checkpoint-b", default=None, help="Optional second checkpoint for true Blind A/B comparison.")
    parser.add_argument("--fact-bank", type=Path, help="Optional checkpoint-specific fact bank for chat.")
    parser.add_argument("--tokenizer", default=r"D:\Meiiie\assets\tokenizers\vn-bpe-32768-v2\tokenizer.json")
    parser.add_argument("--eval-prompts", default=r"D:\Meiiie\assets\eval_prompts\vn_eval_v1.jsonl")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cpu-threads", type=int, help="Intra-op threads for local inference")
    parser.add_argument("--prefix-cache", action="store_true", help="Reuse the last matching chat prefix")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override automatic device selection")
    args = parser.parse_args()
    if args.cpu_threads is not None:
        torch.set_num_interop_threads(1)
        torch.set_num_threads(args.cpu_threads)

    rt = StudioRuntime(
        Path(args.checkpoint),
        Path(args.tokenizer),
        Path(args.eval_prompts),
        checkpoint_b_path=Path(args.checkpoint_b) if args.checkpoint_b else None,
        fact_bank_path=args.fact_bank,
        prefix_cache=args.prefix_cache,
        device=torch.device(args.device) if args.device else None,
    )
    srv = HTTPServer((args.host, args.port), make_handler(rt))
    print(f"Meiiie v2 Chat & Blind A/B Studio running at http://{args.host}:{args.port} (step={rt.step}, params={rt.params:,})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
