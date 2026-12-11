/* Meiiie Local-First Public Demo Bridge for authentic Neko Aurora UI
 * - Keeps 100% of every visitor's bots, settings, and chat history privately in their own browser localStorage.
 * - Streams rich, full-length Vietnamese replies directly from Meiiie Ngo 1.2 on batched A100 GPU (with automatic fallback) and zero serial queue.
 * - Shows an explicit first-visit consent modal for anonymized training-data contribution.
 */
(function () {
  "use strict";

  const STORE_KEY = "meiiie.aurora.workspace.v4";
  const CONSENT_KEY = "meiiie.training_consent.v1";
  const REAL_FETCH = window.fetch.bind(window);
  const REAL_ES = window.EventSource;

  // Default UI language to Vietnamese on first visit (visitors can still switch anytime in Settings)
  try {
    if (!localStorage.getItem("neko-aurora-lang")) {
      localStorage.setItem("neko-aurora-lang", "vi");
    }
  } catch (_) {}

  function uid(prefix) {
    const rnd = (window.crypto && crypto.randomUUID)
      ? crypto.randomUUID().replace(/-/g, "").slice(0, 12)
      : Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
    return `${prefix}_${rnd}`;
  }

  function nowIso() {
    return new Date().toISOString();
  }

  // Catalog of real Meiiie models & modes loaded dynamically from /api/public/models
  let serverModels = [];
  let defaultModelId = "meiiie-1b-v4";
  let gpuAccelerated = false;
  let modelsLoadedPromise = null;

  function hasTrainingConsent() {
    try {
      return localStorage.getItem(CONSENT_KEY) === "accepted";
    } catch (_) {
      return false;
    }
  }

  function grantTrainingConsent() {
    try {
      localStorage.setItem(CONSENT_KEY, "accepted");
    } catch (_) {}
  }

  let consentModalEl = null;

  function renderConsentModal(readOnlyView) {
    if (!document.body) return;
    if (!consentModalEl) {
      const wrap = document.createElement("div");
      wrap.id = "meiiieConsentBackdrop";
      wrap.className = "meiiie-consent-backdrop hidden";
      wrap.setAttribute("role", "dialog");
      wrap.setAttribute("aria-modal", "true");
      wrap.setAttribute("aria-labelledby", "meiiieConsentTitle");
      wrap.innerHTML = `
        <div class="meiiie-consent-card">
          <div class="meiiie-consent-badge"><span class="meiiie-consent-badge-dot"></span>Meiiie Ngo 1.2 · Neko Core Open Demo</div>
          <h2 class="meiiie-consent-title" id="meiiieConsentTitle">Điều khoản trải nghiệm &amp; dữ liệu huấn luyện</h2>
          <p class="meiiie-consent-lead">Chào mừng bạn dùng thử <strong>Meiiie Ngo 1.2</strong>, mô hình ngôn ngữ thuần Việt 1 tỷ tham số do Neko Core huấn luyện từ đầu. Trước khi bắt đầu, vui lòng xác nhận đồng ý với nguyên tắc sau:</p>
          <ul class="meiiie-consent-points">
            <li><strong>Cải thiện mô hình tiếng Việt:</strong> Nội dung hội thoại thử nghiệm của bạn sẽ được lưu trữ ẩn danh để hỗ trợ đánh giá chất lượng và huấn luyện các thế hệ Meiiie tốt hơn trong tương lai.</li>
            <li><strong>Bảo vệ quyền riêng tư:</strong> Dữ liệu lưu ẩn danh không gắn tài khoản cá nhân hay địa chỉ IP. Tuy nhiên, vui lòng <strong>không nhập mật khẩu, thông tin ngân hàng, căn cước hoặc bí mật cá nhân</strong>.</li>
            <li><strong>Bản nghiên cứu đang phát triển:</strong> Meiiie Ngo 1.2 là mô hình 1B mới ra mắt, đôi khi vẫn có thể sai sót về sự kiện hoặc số liệu; hãy kiểm chứng lại thông tin quan trọng.</li>
          </ul>
          <label class="meiiie-consent-check" id="meiiieConsentCheckRow">
            <input type="checkbox" id="meiiieConsentCheckbox">
            <span>Tôi đã đọc và đồng ý cho phép lưu trữ ẩn danh nội dung hội thoại để hỗ trợ cải thiện và huấn luyện các thế hệ Meiiie sau này.</span>
          </label>
          <div class="meiiie-consent-actions">
            <button type="button" class="meiiie-consent-accept" id="meiiieConsentAcceptBtn" disabled>Đồng ý và bắt đầu trò chuyện</button>
          </div>
        </div>
      `;
      document.body.appendChild(wrap);
      consentModalEl = wrap;

      const cb = wrap.querySelector("#meiiieConsentCheckbox");
      const btn = wrap.querySelector("#meiiieConsentAcceptBtn");
      cb.addEventListener("change", () => {
        btn.disabled = !cb.checked;
      });
      btn.addEventListener("click", () => {
        if (!hasTrainingConsent() && !cb.checked) return;
        grantTrainingConsent();
        wrap.classList.add("hidden");
      });
    }

    const cb = consentModalEl.querySelector("#meiiieConsentCheckbox");
    const btn = consentModalEl.querySelector("#meiiieConsentAcceptBtn");
    const already = hasTrainingConsent();
    if (already && readOnlyView) {
      cb.checked = true;
      cb.disabled = true;
      btn.disabled = false;
      btn.textContent = "Đã đồng ý · Tiếp tục trò chuyện";
    } else {
      cb.disabled = false;
      cb.checked = already;
      btn.disabled = !already;
      btn.textContent = "Đồng ý và bắt đầu trò chuyện";
    }
    consentModalEl.classList.remove("hidden");
  }

  function initConsentUi() {
    const termsBtn = document.getElementById("meiiieTermsBtn");
    if (termsBtn && !termsBtn.dataset.boundConsent) {
      termsBtn.dataset.boundConsent = "1";
      termsBtn.addEventListener("click", () => renderConsentModal(true));
    }
    if (!hasTrainingConsent()) {
      renderConsentModal(false);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initConsentUi, { once: true });
  } else {
    setTimeout(initConsentUi, 0);
  }

  const MODE_LABELS = {
    chat: "Trò chuyện",
    poem: "Thơ lục bát",
    essay: "Tản văn",
    continue: "Viết tiếp",
  };

  function encodeSelection(modelId, mode) {
    return `${modelId}::${mode || "chat"}`;
  }

  function decodeSelection(sel) {
    if (!sel || typeof sel !== "string") {
      return { modelId: defaultModelId, mode: "chat" };
    }
    const parts = sel.split("::");
    return {
      modelId: parts[0] || defaultModelId,
      mode: parts[1] || "chat",
    };
  }

  function buildModelMenu() {
    const avail = serverModels.filter((m) => m.available);
    const list = avail.length
      ? avail
      : [{ id: "meiiie-1b-v4", name: "Meiiie Ngo 1.2 · Neko Core", short_name: "Meiiie Ngo 1.2", params_label: "991M" }];

    return list.map((m) => ({
      id: encodeSelection(m.id, "chat"),
      label: m.short_name || m.name,
      provider: "Meiiie",
      modelId: m.id,
      mode: "chat",
    }));
  }

  function aiInfoFor(selection) {
    const { modelId } = decodeSelection(selection);
    const spec = serverModels.find((m) => m.id === modelId) || serverModels[0];
    const shortName = spec ? (spec.short_name || spec.name) : "Meiiie Ngo 1.2";
    const unifiedSel = encodeSelection(spec ? spec.id : (modelId || defaultModelId), "chat");
    return {
      configured: true,
      provider: "Meiiie",
      model: unifiedSel,
      modelLabel: shortName,
      runtime: gpuAccelerated ? "Meiiie A100 GPU · Neko Core" : "Meiiie · Neko Core",
      selection: unifiedSel,
    };
  }

  function defaultBots() {
    const t = nowIso();
    return [
      {
        id: "meiiie-1b-v4",
        name: "Meiiie Ngo 1.2",
        desc: "Mô hình thuần Việt 1 tỷ tham số · 25 tỷ token từ đầu (A100 GPU, trả lời đầy đặn không cắt ngắn)",
        av: { shape: 1, color: 0 },
        pin: true,
        status: "idle",
        t,
        snip: "Sẵn sàng trò chuyện tiếng Việt sâu sắc, tự nhiên cùng bạn.",
        modelSel: encodeSelection("meiiie-1b-v4", "chat"),
        starters: [
          "Chào Meiiie, giới thiệu về bạn và kể một câu chuyện nhỏ về chiều mưa Hà Nội nhé",
          "Giải thích cặn kẽ vì sao trời mưa mùa hạ hay có mùi đất rất đặc trưng",
          "Tối nay hơi mệt sau một ngày dài, ngồi trò chuyện nhẹ nhàng và chân thành với mình nhé",
        ],
      },
      {
        id: "meiiie-lucbat",
        name: "Lục Bát",
        desc: "Meiiie Ngo 1.2 sáng tác thơ lục bát & tự động kiểm tra niêm luật vần điệu",
        av: { shape: 4, color: 3 },
        pin: true,
        status: "idle",
        t,
        snip: "Tự động kiểm tra vần bằng trắc lục bát.",
        modelSel: encodeSelection("meiiie-1b-v4", "poem"),
        starters: [
          "Viết giúp mình 8 câu thơ lục bát về buổi chiều mưa nhỏ bên hiên nhà",
          "Làm 6 câu lục bát về hoa sen mùa hạ",
          "Làm 8 câu thơ lục bát chúc bình an gửi mẹ",
        ],
      },
      {
        id: "meiiie-tanvan",
        name: "Tản Văn",
        desc: "Meiiie Ngo 1.2 viết tản văn sâu lắng, lời chúc ấm áp & đồng sáng tác tiếng Việt",
        av: { shape: 6, color: 5 },
        pin: true,
        status: "idle",
        t,
        snip: "Viết tản văn và lời chúc tự nhiên, giàu chất Việt.",
        modelSel: encodeSelection("meiiie-1b-v4", "essay"),
        starters: [
          "Viết một bài tản văn đầy đặn về mùi hoa sữa và gió heo may cuối thu Hà Nội",
          "Viết một lời chúc sinh nhật ấm áp, chân thành và sâu sắc gửi bạn thân",
          "Viết một bức thư tay cảm ơn người thầy cũ đã dìu dắt năm tháng học trò",
        ],
      },
      {
        id: "meiiie-350m",
        name: "Meiiie 350M v3",
        desc: "Thế hệ 350M v3 Chặng 6B SFT v10 (5,46 tỷ token thuần Việt)",
        av: { shape: 3, color: 1 },
        pin: false,
        status: "idle",
        t,
        snip: "Bản tiền nhiệm 350M v3 gọn nhẹ.",
        modelSel: encodeSelection("meiiie-350m-v3", "chat"),
        starters: [
          "Kể ngắn 3 câu về một sáng uống cà phê vỉa hè",
          "Gợi ý 3 việc nhỏ để bắt đầu buổi sáng thư thả",
        ],
      },
      {
        id: "meiiie-fact-2026",
        name: "Meiiie Tra Cứu 2026",
        desc: "Meiiie 160M tích hợp sổ dữ kiện Việt Nam 2026 có nguồn đối chiếu",
        av: { shape: 2, color: 2 },
        pin: false,
        status: "idle",
        t,
        snip: "Đối chiếu dữ kiện địa lý Việt Nam 2026.",
        modelSel: encodeSelection("meiiie-160m-fact", "chat"),
        starters: [
          "Việt Nam hiện có bao nhiêu tỉnh thành sau sắp xếp năm 2025-2026?",
          "Tỉnh Lào Cai mới được sáp nhập từ những tỉnh nào?",
          "Cho mình biết thông tin về tỉnh Lâm Đồng sau sáp nhập",
        ],
      },
    ];
  }

  function loadStore() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && parsed.workspaceId && Array.isArray(parsed.agents)) {
          // Ensure no stale "working" flag after page reload
          parsed.agents.forEach((a) => {
            a.status = "idle";
            delete a.activeModel;
            if (a.id === "meiiie-350m" && typeof a.desc === "string" && a.desc.includes("Chặng 6A")) {
              a.desc = "Trò chuyện tiếng Việt · 350M v3 Chặng 6B SFT v10 (5,46B token · 86,7% đa lượt)";
            }
            if (typeof a.modelSel === "string" && a.modelSel.includes("::")) {
              const { modelId, mode } = decodeSelection(a.modelSel);
              const keepMode = a.id === "meiiie-lucbat" ? "poem" : a.id === "meiiie-tanvan" ? "essay" : (mode || "chat");
              a.modelSel = encodeSelection(modelId, keepMode);
            }
          });
          return parsed;
        }
      }
    } catch (_) {}
    const fresh = {
      workspaceId: uid("meiiie_local"),
      defaultSelection: encodeSelection(defaultModelId, "chat"),
      agents: defaultBots(),
      messages: {},
      memory: {},
      createdAt: nowIso(),
    };
    saveStore(fresh);
    return fresh;
  }

  function saveStore(db) {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(db));
    } catch (_) {}
  }

  let DB = loadStore();

  function hydrateAgent(a) {
    const sel = a.modelSel || DB.defaultSelection || encodeSelection(defaultModelId, "chat");
    return {
      ...a,
      ai: aiInfoFor(sel),
    };
  }

  async function ensureModelsLoaded() {
    if (modelsLoadedPromise) return modelsLoadedPromise;
    modelsLoadedPromise = REAL_FETCH("/api/public/models", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.models)) {
          serverModels = data.models;
          if (data.default_model_id) defaultModelId = data.default_model_id;
          gpuAccelerated = Boolean(data.gpu_accelerated);
          // Fallback unavailable bot models to default available model
          const availIds = new Set(serverModels.filter((m) => m.available).map((m) => m.id));
          let changed = false;
          for (const a of DB.agents) {
            const { modelId, mode } = decodeSelection(a.modelSel);
            if (availIds.size && !availIds.has(modelId)) {
              a.modelSel = encodeSelection(defaultModelId, mode);
              changed = true;
            }
          }
          if (changed) saveStore(DB);
        }
      })
      .catch(() => {});
    return modelsLoadedPromise;
  }

  // ---------- Local EventSource Bus for Aurora's /app/api/events ----------
  const listeners = new Set();

  function emitSSE(type, payload) {
    const data = JSON.stringify(payload);
    const ev = { type, data };
    listeners.forEach((es) => {
      try {
        es._dispatch(type, ev);
      } catch (_) {}
    });
  }

  class LocalEventSource {
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      this._handlers = new Map();
      this.onopen = null;
      this.onerror = null;
      this.onmessage = null;
      listeners.add(this);
      setTimeout(() => {
        if (this.readyState === 1 && typeof this.onopen === "function") {
          this.onopen({ type: "open" });
        }
      }, 20);
    }
    addEventListener(type, fn) {
      if (!this._handlers.has(type)) this._handlers.set(type, new Set());
      this._handlers.get(type).add(fn);
    }
    removeEventListener(type, fn) {
      this._handlers.get(type)?.delete(fn);
    }
    _dispatch(type, ev) {
      if (this.readyState !== 1) return;
      const set = this._handlers.get(type);
      if (set) set.forEach((fn) => fn(ev));
      if (type === "message" && typeof this.onmessage === "function") this.onmessage(ev);
    }
    close() {
      this.readyState = 2;
      listeners.delete(this);
    }
  }

  window.EventSource = function (url, opts) {
    if (typeof url === "string" && url.startsWith("/app/api/events")) {
      return new LocalEventSource(url);
    }
    return new REAL_ES(url, opts);
  };
  window.EventSource.CONNECTING = 0;
  window.EventSource.OPEN = 1;
  window.EventSource.CLOSED = 2;

  // ---------- Active Stream Controllers per Bot ----------
  const activeRuns = new Map();

  async function runMeiiieReply(agent, userMsg) {
    const agentId = agent.id;
    const taskId = userMsg.taskId || uid("t");
    const { modelId, mode } = decodeSelection(agent.modelSel || DB.defaultSelection);
    const spec = serverModels.find((m) => m.id === modelId);

    // Abort any previous turn on this same bot
    const prev = activeRuns.get(agentId);
    if (prev) {
      prev.controller.abort();
      activeRuns.delete(agentId);
    }

    const controller = new AbortController();
    const runState = { controller, taskId, accumulated: "", stopped: false };
    activeRuns.set(agentId, runState);

    agent.status = "working";
    agent.activeModel = spec ? (spec.short_name || spec.name) : "Meiiie Ngo 1.2";
    saveStore(DB);
    emitSSE("agent", hydrateAgent(agent));

    const history = (DB.messages[agentId] || [])
      .filter((m) => m.role === "user" || m.role === "agent")
      .slice(-14)
      .map((m) => ({
        role: m.role === "user" ? "user" : "assistant",
        content: (m.rawText != null ? m.rawText : String(m.text || "").replace(/\n\n_[^\n]*tok\/s_\s*$/i, "")).trim(),
      }))
      .filter((m) => m.content);

    let finalContent = "";
    let finalSources = undefined;
    let footerNote = "";
    let failedText = "";

    try {
      const resp = await REAL_FETCH("/api/public/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: history,
          model_id: modelId,
          mode,
          fact_bank_enabled: true,
          consent_training: hasTrainingConsent(),
        }),
        signal: controller.signal,
      });

      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        failedText = errData.error || `Máy chủ đang bận (mã ${resp.status}). Vui lòng thử lại sau giây lát.`;
      } else {
        const reader = resp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const blocks = buf.split("\n\n");
          buf = blocks.pop() || "";

          for (const block of blocks) {
            if (!block.trim() || block.trim().startsWith(":")) continue;
            let evName = "message";
            const dataLines = [];
            for (const line of block.split("\n")) {
              if (line.startsWith("event:")) evName = line.slice(6).trim();
              else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
            }
            if (!dataLines.length) continue;
            let data;
            try {
              data = JSON.parse(dataLines.join("\n"));
            } catch (_) {
              continue;
            }

            if (evName === "delta") {
              if (data.text) {
                const isFirst = !runState.accumulated;
                runState.accumulated += data.text;
                emitSSE(
                  "delta",
                  isFirst
                    ? { id: taskId, agentId, from: agentId, text: runState.accumulated }
                    : { id: taskId, agentId, from: agentId, delta: data.text }
                );
              }
            } else if (evName === "done") {
              finalContent = (data.content || runState.accumulated || "").trim();
              const meta = data.metadata || {};
              const notes = [];
              if (meta.luc_bat && meta.luc_bat.lines >= 2) {
                notes.push(
                  meta.luc_bat.compliant
                    ? `✓ Chuẩn lục bát (${meta.luc_bat.lines} câu)`
                    : `Thơ ${meta.luc_bat.lines} câu (${meta.luc_bat.violations} lỗi luật)`
                );
              }
              if (meta.fact_edit && meta.fact_edit.triggered && meta.fact_edit.evidence) {
                const ev = meta.fact_edit.evidence;
                if (ev.startsWith("http://") || ev.startsWith("https://")) {
                  finalSources = [{ title: "Nguồn đối chiếu 2026", url: ev }];
                } else {
                  notes.push(`Nguồn 2026: ${ev}`);
                }
              }
              if (data.completion_tokens > 0 && data.tokens_per_sec > 0) {
                notes.push(`${data.completion_tokens} tok · ${data.tokens_per_sec} tok/s`);
              }
              if (notes.length) {
                footerNote = `\n\n_${notes.join(" · ")}_`;
              }
            } else if (evName === "error") {
              failedText = data.error || "Đã xảy ra lỗi khi sinh câu trả lời.";
            }
          }
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        runState.stopped = true;
      } else {
        failedText = "Mất kết nối tới máy chủ Meiiie. Vui lòng thử gửi lại.";
      }
    } finally {
      if (activeRuns.get(agentId) === runState) {
        activeRuns.delete(agentId);
      }

      const rawOut = failedText
        ? ""
        : (finalContent || runState.accumulated || "(Meiiie chưa có câu trả lời cho lượt này.)");
      const textOut = failedText ? failedText : rawOut + footerNote;

      const botMsg = {
        id: uid("m"),
        agentId,
        role: failedText ? "system" : "agent",
        from: agentId,
        text: textOut,
        rawText: rawOut,
        t: nowIso(),
        taskId,
        sources: finalSources,
        interrupted: runState.stopped || undefined,
      };
      const arr = DB.messages[agentId] || (DB.messages[agentId] = []);
      arr.push(botMsg);
      // Keep per-bot localStorage lean (last 120 msgs per bot)
      if (arr.length > 120) DB.messages[agentId] = arr.slice(-120);

      agent.status = "idle";
      delete agent.activeModel;
      agent.t = botMsg.t;
      agent.snip = (finalContent || runState.accumulated || textOut).replace(/\s+/g, " ").slice(0, 90);
      saveStore(DB);

      // Emit message BEFORE draft_end so Aurora atomically replaces draft in 1 paint (zero blink!)
      emitSSE("message", botMsg);
      emitSSE("draft_end", { id: taskId, agentId });
      emitSSE("agent", hydrateAgent(agent));
    }
  }

  // ---------- JSON Response Helper ----------
  function jsonResponse(obj, status = 200) {
    return new Response(JSON.stringify(obj), {
      status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  function findAgent(id) {
    return DB.agents.find((a) => a.id === id);
  }

  async function handleLocalApi(urlObj, init) {
    await ensureModelsLoaded();
    const method = (init && init.method ? init.method : "GET").toUpperCase();
    let body = {};
    if (init && typeof init.body === "string" && init.body.trim()) {
      try {
        body = JSON.parse(init.body);
      } catch (_) {}
    }

    const p = urlObj.pathname;

    // Auth endpoints (always open per-device local demo)
    if (p === "/app/auth/config") {
      return jsonResponse({ hosted: false, local: true });
    }
    if (p === "/app/auth/me") {
      return jsonResponse({
        name: "Khách · Lưu riêng trên máy bạn",
        email: "meiiie.holilihu.online · Tách phiên trình duyệt",
        plan: "Meiiie Open Demo",
        quota: { used: 0, daily: 0 },
      });
    }
    if (p === "/app/logout") {
      return jsonResponse({ ok: true });
    }

    if (!p.startsWith("/app/api")) return null;
    const sub = p.slice("/app/api".length) || "/";

    // GET /state
    if (sub === "/state" && method === "GET") {
      return jsonResponse({
        workspaceId: DB.workspaceId,
        agents: DB.agents.map(hydrateAgent),
        pending: [],
        brief: null,
        ai: aiInfoFor(DB.defaultSelection),
        vapidPublicKey: "",
        outbound: {},
        secrets: [],
        pushSubscriptions: 0,
      });
    }

    // POST /agents (create custom Meiiie bot locally)
    if (sub === "/agents" && method === "POST") {
      const a = {
        id: uid("bot"),
        name: String(body.name || "Meiiie Mới").trim().slice(0, 40) || "Meiiie Mới",
        desc: String(body.desc || "Trợ lý Meiiie tiếng Việt trên trình duyệt của bạn").trim().slice(0, 120),
        av: body.av || { shape: 0, color: 5 },
        pin: false,
        status: "idle",
        t: nowIso(),
        snip: "Sẵn sàng trò chuyện cùng bạn.",
        modelSel: DB.defaultSelection || encodeSelection(defaultModelId, "chat"),
      };
      DB.agents.push(a);
      saveStore(DB);
      const hydrated = hydrateAgent(a);
      emitSSE("agent", hydrated);
      return jsonResponse(hydrated);
    }

    // Agent-specific routes
    const agentMsgMatch = sub.match(/^\/agents\/([^/]+)\/messages$/);
    if (agentMsgMatch) {
      const id = decodeURIComponent(agentMsgMatch[1]);
      const agent = findAgent(id);
      if (!agent) return jsonResponse({ error: "not_found" }, 404);
      if (method === "GET") {
        return jsonResponse(DB.messages[id] || []);
      }
      if (method === "POST") {
        if (!hasTrainingConsent()) {
          renderConsentModal(false);
          return jsonResponse({ error: "consent_required" }, 403);
        }
        const text = String(body.text || "").trim();
        if (!text) return jsonResponse({ error: "empty" }, 400);
        const arr = DB.messages[id] || (DB.messages[id] = []);
        if (body.clientNonce) {
          const existing = arr.find((m) => m.clientNonce === body.clientNonce);
          if (existing) return jsonResponse(existing);
        }
        let quote;
        if (body.replyTo) {
          const orig = arr.find((m) => m.id === body.replyTo);
          if (orig) {
            quote = {
              id: orig.id,
              author: orig.role === "user" ? "Bạn" : agent.name,
              text: String(orig.text || "").slice(0, 280),
            };
          }
        }
        const taskId = uid("t");
        const userMsg = {
          id: uid("m"),
          agentId: id,
          role: "user",
          text,
          t: nowIso(),
          clientNonce: body.clientNonce || undefined,
          taskId,
          quote,
        };
        arr.push(userMsg);
        agent.t = userMsg.t;
        agent.snip = text.replace(/\s+/g, " ").slice(0, 90);
        saveStore(DB);
        emitSSE("message", userMsg);

        // Kick off real Meiiie streaming asynchronously
        setTimeout(() => void runMeiiieReply(agent, userMsg), 10);
        return jsonResponse(userMsg);
      }
    }

    const agentStopMatch = sub.match(/^\/agents\/([^/]+)\/stop$/);
    if (agentStopMatch && method === "POST") {
      const id = decodeURIComponent(agentStopMatch[1]);
      const run = activeRuns.get(id);
      if (run) {
        run.stopped = true;
        run.controller.abort();
      }
      return jsonResponse({ ok: true });
    }

    const agentClearMatch = sub.match(/^\/agents\/([^/]+)\/clear$/);
    if (agentClearMatch && method === "POST") {
      const id = decodeURIComponent(agentClearMatch[1]);
      const agent = findAgent(id);
      if (!agent) return jsonResponse({ error: "not_found" }, 404);
      const run = activeRuns.get(id);
      if (run) {
        run.stopped = true;
        run.controller.abort();
        activeRuns.delete(id);
        emitSSE("draft_end", { id: run.taskId, agentId: id });
      }
      DB.messages[id] = [];
      agent.status = "idle";
      delete agent.activeModel;
      agent.snip = "Sẵn sàng cho phiên trò chuyện mới.";
      agent.t = nowIso();
      saveStore(DB);
      emitSSE("agent", hydrateAgent(agent));
      return jsonResponse({ ok: true });
    }

    const agentExtMatch = sub.match(/^\/agents\/([^/]+)\/ext$/);
    if (agentExtMatch) {
      const id = decodeURIComponent(agentExtMatch[1]);
      const agent = findAgent(id);
      if (!agent) return jsonResponse({ error: "not_found" }, 404);
      const menu = buildModelMenu();
      if (method === "GET") {
        return jsonResponse({
          workspaceId: DB.workspaceId,
          model: agent.modelSel || DB.defaultSelection,
          menu,
          thinking: false,
          folder: "",
          off: { web: true, computer: true, browser: true, mcp: true, bots: true, skills: true },
          skills: [],
          allSkills: [],
          mcp: [],
          mcpRevision: "0",
        });
      }
      if (method === "POST") {
        if (typeof body.model === "string") {
          agent.modelSel = body.model || DB.defaultSelection;
          saveStore(DB);
          emitSSE("agent", hydrateAgent(agent));
        }
        return jsonResponse({ ok: true, workspaceId: DB.workspaceId });
      }
    }

    const agentMemMatch = sub.match(/^\/agents\/([^/]+)\/memory(?:\/.*)?$/);
    if (agentMemMatch) {
      const id = decodeURIComponent(agentMemMatch[1]);
      const rev = "0".repeat(64);
      const items = DB.memory[id] || [];
      if (method === "GET") {
        return jsonResponse({ workspaceId: DB.workspaceId, revision: rev, teamRevision: rev, items, team: [] });
      }
      if (method === "POST" && body.text) {
        items.push({ text: String(body.text).slice(0, 400), by: "owner", t: nowIso() });
        DB.memory[id] = items;
        saveStore(DB);
      }
      return jsonResponse({ workspaceId: DB.workspaceId, revision: rev, teamRevision: rev, items, team: [] });
    }

    const agentSingleMatch = sub.match(/^\/agents\/([^/]+)$/);
    if (agentSingleMatch && method === "POST") {
      const id = decodeURIComponent(agentSingleMatch[1]);
      const agent = findAgent(id);
      if (!agent) return jsonResponse({ error: "not_found" }, 404);
      if (body.archived) {
        DB.agents = DB.agents.filter((a) => a.id !== id);
        delete DB.messages[id];
        saveStore(DB);
        emitSSE("archived", { id });
        return jsonResponse({ ok: true });
      }
      if (typeof body.name === "string" && body.name.trim()) agent.name = body.name.trim().slice(0, 40);
      if (typeof body.desc === "string") agent.desc = body.desc.trim().slice(0, 120);
      if (body.av && typeof body.av === "object") agent.av = body.av;
      if (typeof body.pin === "boolean") agent.pin = body.pin;
      saveStore(DB);
      const hydrated = hydrateAgent(agent);
      emitSSE("agent", hydrated);
      return jsonResponse(hydrated);
    }

    // GET /models
    if (sub === "/models" && method === "GET") {
      const menu = buildModelMenu();
      return jsonResponse({
        defaultConfigured: true,
        providers: [
          {
            id: "meiiie",
            name: gpuAccelerated ? "Meiiie · Neko Core (A100 GPU)" : "Meiiie · Neko Core",
            base: location.origin + "/api/public",
            models: menu.map((m) => m.label),
            hasKey: true,
          },
        ],
        models: menu,
        vision: "",
        browser: false,
      });
    }

    // GET /quick-setup
    if (sub === "/quick-setup") {
      return jsonResponse({
        workspaceId: DB.workspaceId,
        available: false,
        providers: [],
        effective: aiInfoFor(DB.defaultSelection),
      });
    }

    // GET /search
    if (sub === "/search" && method === "GET") {
      const q = (urlObj.searchParams.get("q") || "").trim().toLowerCase();
      const hits = [];
      if (q) {
        for (const a of DB.agents) {
          const msgs = DB.messages[a.id] || [];
          for (let i = msgs.length - 1; i >= 0; i--) {
            if (String(msgs[i].text || "").toLowerCase().includes(q)) {
              hits.push({ agentId: a.id, messageId: msgs[i].id, text: msgs[i].text.slice(0, 140), t: msgs[i].t });
              break;
            }
          }
        }
      }
      return jsonResponse({ hits });
    }

    // POST /account/delete -> resets visitor's own localStorage cleanly
    if (sub === "/account/delete" && method === "POST") {
      try {
        localStorage.removeItem(STORE_KEY);
      } catch (_) {}
      DB = loadStore();
      return jsonResponse({ ok: true });
    }

    // Quiet empty defaults for unused desktop/cloud features
    if (sub.startsWith("/schedules")) return jsonResponse({ schedules: [] });
    if (sub.startsWith("/pages")) return jsonResponse({ pages: [] });
    if (sub.startsWith("/skills")) return jsonResponse({ skills: [] });
    if (sub.startsWith("/activity")) return jsonResponse([]);
    if (sub.startsWith("/vault")) return jsonResponse({ workspaceId: DB.workspaceId, items: [] });
    if (sub.startsWith("/usage")) return jsonResponse({ workspaceId: DB.workspaceId, range: "7d", days: [], totals: { messages: 0, tokens: 0 } });
    if (sub.startsWith("/network")) return jsonResponse({ sessions: [], messages: [], unread: 0 });
    if (sub.startsWith("/cloud")) return jsonResponse({ available: false });

    return jsonResponse({ ok: true });
  }

  // Intercept ONLY /app/api/* and /app/auth/* (real /api/public/* passes straight through!)
  window.fetch = function (input, init) {
    try {
      const rawUrl = typeof input === "string" ? input : (input && input.url) || "";
      const u = new URL(rawUrl, location.origin);
      if (
        u.origin === location.origin &&
        (u.pathname.startsWith("/app/api") || u.pathname.startsWith("/app/auth") || u.pathname === "/app/logout")
      ) {
        return handleLocalApi(u, init);
      }
    } catch (_) {}
    return REAL_FETCH(input, init);
  };

  window.__MEIIIE_BRIDGE = {
    reset: () => {
      localStorage.removeItem(STORE_KEY);
      location.reload();
    },
    workspaceId: () => DB.workspaceId,
  };
})();
