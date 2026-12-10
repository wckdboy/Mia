/* Mia PWA — ultra-low-latency Gemini-Live / Sesame voice + Grokbot chat */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const PRESETS = {
  abliteration: { name: "Abliteration", base: "https://api.abliteration.ai/v1", model: "abliterated-model" },
  deepseek: { name: "DeepSeek", base: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  custom: { name: "", base: "", model: "" },
};

const SLASH_COMMANDS = [
  { cmd: "/call", desc: "Start full-duplex live voice call" },
  { cmd: "/search ", desc: "Search the web right now" },
  { cmd: "/weather ", desc: "Live weather for a city" },
  { cmd: "/remember ", desc: "Save a fact to Mia's long-term memory" },
  { cmd: "/memories", desc: "View & edit Mia's saved memories" },
  { cmd: "/voice", desc: "Toggle spoken replies" },
  { cmd: "/new", desc: "Start a fresh conversation" },
  { cmd: "/export", desc: "Export conversation as Markdown" },
];

const FALLBACK_VOICES = {
  en: [
    { id: "pocket_alba", label: "Alba · Kyutai neural (~25ms)" },
    { id: "sesame_turbo", label: "Sesame Maya · human breaths (~135ms)" },
    { id: "mia_soft", label: "Mia Soft · Kokoro blend (~60ms)" },
    { id: "mia_warm", label: "Mia Warm · friendly (~60ms)" },
  ],
  da: [
    { id: "da_fast", label: "Danish · instant (~25ms Piper)" },
    { id: "da_natural", label: "Danish · natural clone (slower)" },
  ],
};

const ABBREV = /(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|fx|bl|ca|kl)\.$/i;

const state = {
  convs: [],
  conv: null,
  providers: [],
  localModels: [],
  defaultModel: "qwen3-4b-instruct-4bit",
  voices: FALLBACK_VOICES,
  streaming: false,
  abort: null,
  recording: null,
  recChunks: [],
  recCtx: null,
  recStream: null,
  vadRaf: 0,
  levelHistory: [],
  audioQueue: [],
  playing: false,
  ttsQueue: [],
  ttsBusy: false,
  speakBuffer: "",
  firstClauseSent: false,
  audioUnlocked: false,
  turnLang: "en",
  wakeLock: null,
  timerInterval: null,
  timerEndsAt: 0,
  timerLabel: "",
  cloneRec: null,
  cloneChunks: [],
  cloneStream: null,
  settings: loadSettings(),
};

function loadSettings() {
  const defaults = {
    voice: "sesame_turbo",
    speed: 1,
    speak: true,
    autoSend: true,
    proactive: true,
    studioEq: true,
    theme: "dark",
    language: "auto",
    tone: "warm",
    mode: "companion",
    ambience: "off",
    ambienceVol: 0.12,
  };
  try {
    const saved = JSON.parse(localStorage.getItem("medvoice.settings") || "{}");
    const merged = Object.assign(defaults, saved);
    if (merged.voice === "af_heart" || merged.voice === "pocket_alba") merged.voice = "sesame_turbo";
    return merged;
  } catch {
    return defaults;
  }
}

function saveSettings() {
  localStorage.setItem("medvoice.settings", JSON.stringify(state.settings));
  syncChips();
}

/* --------------------------------------------------------------- api */

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

/* --------------------------------------------------------------- boot */

function applyTheme() {
  const light = state.settings.theme === "light";
  document.documentElement.setAttribute("data-theme", light ? "light" : "dark");
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = light ? "#ffffff" : "#0a0a0b";
}

async function boot() {
  applyTheme();
  bindUI();
  checkHealth();
  await Promise.all([loadProviders(), loadConversations(), loadModels(), loadVoices(), loadCasts()]);
  renderModelSelect();
  renderVoiceOptions();
  if (state.convs.length) await openConversation(state.convs[0].id);
  else await newConversation();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
}

async function loadVoices() {
  try {
    const v = await api("/api/voices");
    if (v && v.en && v.da) state.voices = v;
  } catch {}
}

async function checkHealth() {
  try {
    const h = await api("/api/health");
    const ready = h.models && h.models.medgemma && h.models.asr && h.models.tts;
    $("#statusDot").className = "dot " + (ready ? "ok" : "bad");
    const extras = [];
    if (h.models?.asr_fast) extras.push("52ms ASR");
    if (h.models?.pocket_tts) extras.push("25ms TTS");
    else if (h.models?.sesame_turbo) extras.push("Sesame");
    $("#statusText").textContent = ready
      ? `ready · ${h.active_memory_gb} GB${extras.length ? " · " + extras.join(" · ") : ""}`
      : "loading models…";
    $("#aboutStatus").textContent = ready
      ? `MLX active memory: ${h.active_memory_gb} GB · Loaded: ${(h.loaded_local_models || []).join(", ")}`
      : "Models still loading…";
    if (!ready) setTimeout(checkHealth, 2500);
  } catch {
    $("#statusDot").className = "dot bad";
    $("#statusText").textContent = "server unreachable";
    setTimeout(checkHealth, 4000);
  }
}


/* ------------------------------------------------------------- voice lab */

const VOICE_SAMPLE = "Hey, I've been thinking about you. How was your day, really?";
const voicePreview = { ctx: null, node: null, id: null };

async function renderVoiceLab() {
  const box = $("#voiceLab");
  if (!box) return;
  try {
    const data = await api("/api/voices");
    const list = (data.en || []).concat(data.custom || []);
    const lang = state.settings.language === "da" ? (data.da || []) : [];
    const rows = lang.concat(list);
    box.innerHTML = "";
    for (const v of rows) {
      const row = document.createElement("div");
      row.className = "voice-row-item" + (v.id === state.settings.voice ? " active" : "");
      row.dataset.voice = v.id;
      row.innerHTML = `<span class="vname">${escapeHtml(v.label || v.id)}</span>
        <span class="vtier">${escapeHtml(v.tier || "")}</span>
        <button class="prev">play</button>
        <button class="use">${v.id === state.settings.voice ? "in use" : "use"}</button>`;
      row.querySelector(".prev").addEventListener("click", () => previewVoiceId(v.id, row));
      row.querySelector(".use").addEventListener("click", () => {
        state.settings.voice = v.id;
        saveSettings();
        renderVoiceLab();
        toast(`Voice: ${v.label || v.id}`);
        if (live.active) sendLiveConfig();
      });
      box.appendChild(row);
    }
  } catch (e) {
    box.innerHTML = `<p class="muted">Voice list unavailable.</p>`;
  }
}

async function previewVoiceId(id, row) {
  voicePreview.id = id;
  $$(".voice-row-item").forEach((r) => r.classList.remove("playing"));
  if (row) row.classList.add("playing");
  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: VOICE_SAMPLE, voice: id, speed: Number(state.settings.speed) || 1 }),
    });
    if (!res.ok) return;
    const buf = await res.arrayBuffer();
    if (!voicePreview.ctx) voicePreview.ctx = new AudioContext();
    const ctx = voicePreview.ctx;
    ctx.resume();
    if (voicePreview.node) { try { voicePreview.node.stop(); } catch {} }
    const audio = await ctx.decodeAudioData(buf);
    const src = ctx.createBufferSource();
    src.buffer = audio;
    src.connect(ctx.destination);
    src.onended = () => { if (row) row.classList.remove("playing"); };
    voicePreview.node = src;
    src.start();
  } catch {}
}

/* ------------------------------------------------------ podcast waveform */

async function drawPodcastWave(url) {
  const canvas = $("#podcastWave");
  if (!canvas) return;
  try {
    const buf = await (await fetch(url)).arrayBuffer();
    if (!voicePreview.ctx) voicePreview.ctx = new AudioContext();
    const audio = await voicePreview.ctx.decodeAudioData(buf.slice(0));
    const data = audio.getChannelData(0);
    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = 54 * dpr;
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height, bars = 140;
    const step = Math.floor(data.length / bars);
    ctx.clearRect(0, 0, w, h);
    for (let i = 0; i < bars; i++) {
      let peak = 0;
      for (let j = 0; j < step; j += 64) peak = Math.max(peak, Math.abs(data[i * step + j] || 0));
      const bh = Math.max(2 * dpr, Math.min(1, peak * 2.2) * h);
      ctx.fillStyle = "rgba(237,237,237,0.55)";
      ctx.fillRect(i * (w / bars), (h - bh) / 2, (w / bars) * 0.55, bh);
    }
    canvas._peaks = true;
  } catch {}
}

/* -------------------------------------------------------- conversations */

async function loadConversations() {
  state.convs = await api("/api/conversations");
  renderConvList();
}

function renderConvList() {
  const list = $("#convList");
  list.innerHTML = "";
  for (const c of state.convs) {
    const el = document.createElement("button");
    el.className = "conv" + (state.conv && state.conv.id === c.id ? " active" : "") + (c.pinned ? " pinned" : "");
    el.innerHTML = `<span class="conv-title">${escapeHtml(c.title)}</span>
      <button class="pin" title="${c.pinned ? "Unpin" : "Pin"}" aria-label="Pin conversation">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="${c.pinned ? "currentColor" : "none"}" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V17h14v-1.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V6h1a2 2 0 0 0 0-4H8a2 2 0 0 0 0 4h1z"/></svg>
      </button>
      <button class="ren" title="Rename" aria-label="Rename conversation">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg>
      </button>
      <button class="del" title="Delete conversation" aria-label="Delete conversation">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
      </button>`;
    el.querySelector(".pin").addEventListener("click", async (e) => {
      e.stopPropagation();
      const next = !c.pinned;
      await api(`/api/conversations/${c.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: next }),
      });
      await loadConversations();
    });
    el.querySelector(".ren").addEventListener("click", async (e) => {
      e.stopPropagation();
      const next = prompt("Rename chat:", c.title);
      if (!next || !next.trim()) return;
      await api(`/api/conversations/${c.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: next.trim().slice(0, 60) }),
      });
      c.title = next.trim().slice(0, 60);
      if (state.conv && state.conv.id === c.id) state.conv.title = c.title;
      renderConvList();
    });
    el.querySelector(".del").addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      state.convs = state.convs.filter((x) => x.id !== c.id);
      if (state.conv && state.conv.id === c.id) {
        if (state.convs.length) await openConversation(state.convs[0].id);
        else await newConversation();
      }
      renderConvList();
    });
    el.addEventListener("click", () => openConversation(c.id));
    list.appendChild(el);
  }
}

function currentModelValue() {
  const sel = $("#providerSelect");
  return sel.value || `local:${state.defaultModel}`;
}

async function newConversation() {
  if (state.streaming && state.abort) state.abort.abort();
  stopPlayback();
  const v = currentModelValue();
  const body = {
    voice: state.settings.voice,
    provider_id: v.startsWith("provider:") ? v.slice(9) : null,
    model: v.startsWith("local:") ? v.slice(6) : state.defaultModel,
  };
  const conv = await api("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  state.convs.unshift(conv);
  await openConversation(conv.id);
}

async function openConversation(id) {
  if (state.streaming && state.abort) state.abort.abort();
  stopPlayback();
  state.conv = await api(`/api/conversations/${id}`);
  $("#providerSelect").value = state.conv.provider_id
    ? `provider:${state.conv.provider_id}`
    : `local:${state.conv.model || state.defaultModel}`;
  renderMessages();
  renderConvList();
  closeSidebar();
}

/* ----------------------------------------------------- markdown & msgs */

function toast(text) {
  const el = $("#toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 2600);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderMarkdown(raw) {
  if (!raw) return "";
  const blocks = [];
  let text = String(raw).replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push({ lang: lang || "code", code: code.replace(/\n$/, "") });
    return `\u0000BLOCK${idx}\u0000`;
  });

  const inline = (s) => {
    let out = escapeHtml(s);
    out = out.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    out = out.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    return out;
  };

  const lines = text.split("\n");
  let html = "";
  let inList = false;
  let para = [];
  const flushPara = () => {
    if (!para.length) return;
    html += `<p>${para.map(inline).join("<br>")}</p>`;
    para = [];
  };
  const closeList = () => {
    if (inList) { html += "</ul>"; inList = false; }
  };

  for (const line of lines) {
    const bm = line.trim().match(/^\u0000BLOCK(\d+)\u0000$/);
    if (bm) {
      flushPara();
      closeList();
      const b = blocks[Number(bm[1])];
      html += `<div class="code-block"><div class="code-head"><span>${escapeHtml(b.lang)}</span><button class="code-copy" type="button">copy</button></div><pre><code>${escapeHtml(b.code)}</code></pre></div>`;
      continue;
    }
    const li = line.match(/^\s*[-*•]\s+(.*)$/);
    if (li) {
      flushPara();
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inline(li[1])}</li>`;
      continue;
    }
    if (!line.trim()) {
      flushPara();
      closeList();
      continue;
    }
    closeList();
    para.push(line);
  }
  flushPara();
  closeList();
  return html;
}

function wireCodeCopies(container) {
  container.querySelectorAll(".code-copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const code = btn.closest(".code-block")?.querySelector("code")?.textContent || "";
      try { await navigator.clipboard.writeText(code); btn.textContent = "copied"; setTimeout(() => { btn.textContent = "copy"; }, 1400); }
      catch { toast("Copy failed"); }
    });
  });
}

function renderMessages() {
  const box = $("#messages");
  box.innerHTML = "";
  const msgs = (state.conv && state.conv.messages) || [];
  $("#empty").style.display = msgs.length ? "none" : "";
  msgs.forEach((m, i) => {
    if (m.role === "user") {
      const el = addMessage("user", m.content, m.id);
      addUserMeta(el, m.content, m.id);
    } else {
      const el = addMessage("assistant", m.content, m.id);
      const isLast = i === msgs.length - 1;
      addMeta(el, m.content, null, isLast);
    }
  });
  scrollBottom(true);
}

function addMessage(role, text, msgId = null) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (msgId) el.dataset.id = String(msgId);
  if (role === "assistant") {
    el.innerHTML = `<div class="avatar">M</div><div class="body"><div class="text"></div></div>`;
    const t = el.querySelector(".text");
    t.innerHTML = renderMarkdown(text);
    wireCodeCopies(t);
  } else {
    el.innerHTML = `<div class="body"><div class="text"></div></div>`;
    el.querySelector(".text").textContent = text;
  }
  $("#messages").appendChild(el);
  $("#empty").style.display = "none";
  scrollBottom();
  return el;
}

function addUserMeta(el, text, msgId) {
  if (!msgId) return;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.innerHTML = `<button class="edit-msg" title="Edit &amp; resend">edit</button>`;
  meta.querySelector(".edit-msg").addEventListener("click", async () => {
    if (!state.conv || state.streaming) return;
    await api(`/api/conversations/${state.conv.id}/messages/${msgId}`, { method: "DELETE" });
    state.conv = await api(`/api/conversations/${state.conv.id}`);
    renderMessages();
    $("#input").value = text;
    autoGrow();
    updateSend();
    $("#input").focus();
  });
  el.querySelector(".body").appendChild(meta);
}

function addMeta(el, text, stats, allowRegen = true) {
  const meta = document.createElement("div");
  meta.className = "meta";
  const timing = stats
    ? `<span class="timing">${stats.ttft.toFixed(2)}s first · ${stats.total.toFixed(1)}s total</span>`
    : "";
  meta.innerHTML = `<button class="replay" title="Play again">
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11v-1a8 8 0 1 1 2.3 5.6"/><path d="M3 4v7h7"/></svg> replay</button>
      <button class="copy" title="Copy text">copy</button>
      ${allowRegen ? '<button class="regen" title="Regenerate">again</button>' : ""}${timing}`;
  meta.querySelector(".replay").addEventListener("click", () => replay(el, text));
  meta.querySelector(".regen")?.addEventListener("click", () => {
    if (state.streaming) return;
    el.remove();
    if (state.conv) {
      const idx = state.conv.messages.map((m) => m.role).lastIndexOf("assistant");
      if (idx >= 0) state.conv.messages.splice(idx, 1);
    }
    send({ regenerate: true });
  });
  meta.querySelector(".copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); toast("Copied"); }
    catch { toast("Copy failed"); }
  });
  el.querySelector(".body").appendChild(meta);
}

function scrollBottom(force = false) {
  const chat = $("#chat");
  const near = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 220;
  if (force || near) chat.scrollTop = chat.scrollHeight;
}

/* ----------------------------------------------------------- slash cmds */

function updateSlashMenu() {
  const val = $("#input").value;
  const menu = $("#slashMenu");
  if (!val.startsWith("/") || val.includes("\n")) {
    menu.hidden = true;
    return;
  }
  const q = val.toLowerCase();
  const hits = SLASH_COMMANDS.filter((c) => c.cmd.startsWith(q));
  if (!hits.length) {
    menu.hidden = true;
    return;
  }
  menu.innerHTML = hits
    .map((c) => `<button class="slash-item" type="button" data-cmd="${escapeHtml(c.cmd)}"><code>${escapeHtml(c.cmd.trim())}</code><span>${escapeHtml(c.desc)}</span></button>`)
    .join("");
  menu.querySelectorAll(".slash-item").forEach((b) => {
    b.addEventListener("click", () => {
      const cmd = b.dataset.cmd;
      menu.hidden = true;
      if (cmd.endsWith(" ")) {
        $("#input").value = cmd;
        $("#input").focus();
        updateSend();
      } else {
        $("#input").value = cmd;
        send();
      }
    });
  });
  menu.hidden = false;
}

async function handleSlashCommand(text) {
  const lower = text.toLowerCase();
  if (lower === "/call" || lower === "/live") {
    $("#input").value = ""; autoGrow(); updateSend();
    startLiveCall();
    return true;
  }
  if (lower === "/new") {
    $("#input").value = ""; autoGrow(); updateSend();
    await newConversation();
    toast("New chat");
    return true;
  }
  if (lower === "/export") {
    $("#input").value = ""; autoGrow(); updateSend();
    exportConversation();
    return true;
  }
  if (lower === "/voice") {
    $("#input").value = ""; autoGrow(); updateSend();
    state.settings.speak = !state.settings.speak;
    saveSettings();
    toast(state.settings.speak ? "Voice replies on" : "Voice replies off");
    return true;
  }
  if (lower === "/memories") {
    $("#input").value = ""; autoGrow(); updateSend();
    openSettings();
    return true;
  }
  if (lower.startsWith("/remember ")) {
    const fact = text.slice(10).trim();
    $("#input").value = ""; autoGrow(); updateSend();
    if (fact) {
      await api("/api/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fact }),
      });
      toast("Remembered: " + fact.slice(0, 40));
    }
    return true;
  }
  if (lower.startsWith("/search ")) {
    const q = text.slice(8).trim();
    $("#input").value = `Search the web for: ${q}`;
    return false;
  }
  if (lower.startsWith("/weather ")) {
    const city = text.slice(9).trim();
    $("#input").value = `Check the live weather in ${city}`;
    return false;
  }
  return false;
}

/* --------------------------------------------------------------- timers */

function startTimer(seconds, label) {
  clearInterval(state.timerInterval);
  state.timerEndsAt = Date.now() + seconds * 1000;
  state.timerLabel = label || "Timer";
  $("#timerPill").hidden = false;
  const tick = () => {
    const rem = Math.max(0, Math.ceil((state.timerEndsAt - Date.now()) / 1000));
    const m = String(Math.floor(rem / 60)).padStart(2, "0");
    const s = String(rem % 60).padStart(2, "0");
    $("#timerText").textContent = `${m}:${s} · ${state.timerLabel}`;
    if (rem <= 0) {
      clearInterval(state.timerInterval);
      $("#timerPill").hidden = true;
      playChime();
      toast(`Timer done: ${state.timerLabel}`);
      if (state.settings.speak && !live.active) {
        enqueueTTS(`Hey, your timer for ${state.timerLabel} is done.`, null);
      }
    }
  };
  tick();
  state.timerInterval = setInterval(tick, 500);
}

function playChime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [523.25, 659.25, 783.99].forEach((freq, i) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = freq;
      const t = ctx.currentTime + i * 0.14;
      g.gain.setValueAtTime(0.001, t);
      g.gain.exponentialRampToValueAtTime(0.16, t + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.45);
      o.connect(g); g.connect(ctx.destination);
      o.start(t); o.stop(t + 0.5);
    });
  } catch {}
}

/* ---------------------------------------------------------------- chat */

async function send(opts = {}) {
  const continuation = !!opts.continuation;
  const regenerate = !!opts.regenerate;
  const isUserTurn = !continuation && !regenerate;
  const input = $("#input");
  let text = isUserTurn ? input.value.trim() : "";
  if (state.streaming) return;
  if (isUserTurn && !text) return;
  $("#slashMenu").hidden = true;

  if (isUserTurn && text.startsWith("/")) {
    const handled = await handleSlashCommand(text);
    if (handled) return;
    text = input.value.trim();
  }

  const convId = state.conv.id;
  const t0 = performance.now();
  let ttftMs = 0;
  audioUnlock();
  if (isUserTurn) {
    input.value = "";
    autoGrow();
    updateSend();
    addMessage("user", text);
  }
  const bubble = addMessage("assistant", "");
  const textEl = bubble.querySelector(".text");
  textEl.innerHTML = `<span class="typing"><i></i><i></i><i></i></span>`;
  textEl.classList.add("cursor");
  state.streaming = true;
  state.speakBuffer = "";
  state.firstClauseSent = false;
  bubble._audio = [];
  let full = "";
  let started = false;
  state.abort = new AbortController();
  updateSend();

  try {
    await streamChat(convId, text, continuation, regenerate, state.abort.signal, (ev) => {
      if (ev.type === "delta") {
        if (!started) { started = true; ttftMs = performance.now() - t0; }
        full += ev.text;
        textEl.textContent = full;
        scrollBottom();
        bufferForSpeech(ev.text, bubble);
      } else if (ev.type === "mode") {
        state.turnMode = ev.mode;
        applyModeVisual(ev.mode);
      } else if (ev.type === "status") {
        const st = document.createElement("div");
        st.className = "tool-status";
        st.textContent = ev.label + "…";
        bubble.querySelector(".body").insertBefore(st, textEl);
        scrollBottom();
      } else if (ev.type === "timer") {
        startTimer(ev.seconds, ev.label);
      } else if (ev.type === "memory_saved") {
        toast("Remembered: " + ev.fact.slice(0, 48));
      } else if (ev.type === "title_updated") {
        const c = state.convs.find((x) => x.id === ev.conversation_id);
        if (c) { c.title = ev.title; renderConvList(); }
        if (state.conv && state.conv.id === ev.conversation_id) state.conv.title = ev.title;
      } else if (ev.type === "error") {
        textEl.textContent = full + `\n[error: ${ev.message}]`;
      }
    });
  } catch (e) {
    textEl.textContent = e.name === "AbortError" ? full : full + `\n[error: ${e.message}]`;
  }
  state.abort = null;
  flushSpeech(bubble);
  textEl.classList.remove("cursor");
  if (full) {
    textEl.innerHTML = renderMarkdown(full);
    wireCodeCopies(textEl);
  }
  addMeta(bubble, full, { ttft: ttftMs / 1000, total: (performance.now() - t0) / 1000 }, true);
  state.streaming = false;
  updateSend();
  const conv = state.convs.find((x) => x.id === convId);
  if (state.conv && state.conv.id === convId) {
    if (isUserTurn) state.conv.messages.push({ role: "user", content: text });
    if (full) state.conv.messages.push({ role: "assistant", content: full });
  }
  if (conv && conv.title === "New chat" && text) {
    conv.title = text.slice(0, 60);
    renderConvList();
  }
}

async function streamChat(convId, text, continuation, regenerate, signal, onEvent) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      conversation_id: convId,
      text,
      continuation,
      regenerate,
      tone: state.settings.tone,
      voice: state.settings.voice,
      mode: state.settings.mode,
    }),
  });
  if (!res.ok || !res.body) throw new Error(`chat failed (${res.status})`);
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of chunk.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        try { onEvent(JSON.parse(line.slice(6))); } catch {}
      }
    }
  }
}

/* ------------------------------------------------------------ speech out */

function splitSpeech(buffer, earlyClause) {
  const re = /[.!?](?=\s+[A-ZÆØÅ0-9"'(\[]|\s*$)/g;
  let m;
  while ((m = re.exec(buffer))) {
    const upto = buffer.slice(0, m.index + 1);
    if (ABBREV.test(upto)) continue;
    return [upto, buffer.slice(m.index + 1)];
  }
  if (earlyClause && buffer.length >= 28) {
    const cm = /[,;:—–](?=\s+)/g;
    while ((m = cm.exec(buffer))) {
      if (m.index + 1 >= 26) {
        return [buffer.slice(0, m.index + 1), buffer.slice(m.index + 1)];
      }
    }
  }
  return [null, buffer];
}

function bufferForSpeech(delta, bubble) {
  if (!state.settings.speak) return;
  state.speakBuffer += delta;
  const [piece, rest] = splitSpeech(state.speakBuffer, !state.firstClauseSent);
  if (piece) {
    state.speakBuffer = rest;
    if (piece.trim().length > 2) {
      state.firstClauseSent = true;
      enqueueTTS(piece.trim(), bubble);
    }
  }
  if (state.speakBuffer.length > 200) {
    const cut = state.speakBuffer.lastIndexOf(" ", 190);
    if (cut > 60) {
      state.firstClauseSent = true;
      enqueueTTS(state.speakBuffer.slice(0, cut), bubble);
      state.speakBuffer = state.speakBuffer.slice(cut);
    }
  }
}

function flushSpeech(bubble) {
  const rest = state.speakBuffer.trim();
  state.speakBuffer = "";
  if (rest.length > 1) enqueueTTS(rest, bubble);
}

function cleanForSpeech(t) {
  const keepPara = state.settings.voice === "sesame_turbo";
  let out = t
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/\*\s*[(\[][^)\]]{1,60}[)\]]\s*\*/g, " ");
  if (!keepPara) out = out.replace(/\[(chuckle|laugh|sigh|gasp|cough)\]/gi, " ");
  return out
    .replace(/[*_`#>~|]+/g, "")
    .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

function enqueueTTS(text, bubble) {
  if (!state.settings.speak) return;
  text = cleanForSpeech(text);
  if (!text) return;
  state.ttsQueue.push({ text, bubble });
  pumpTTS();
}

async function pumpTTS() {
  if (state.ttsBusy) return;
  state.ttsBusy = true;
  while (state.ttsQueue.length) {
    const { text, bubble } = state.ttsQueue.shift();
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          voice: state.settings.voice,
          speed: state.settings.tone === "calm" ? Math.min(Number(state.settings.speed), 0.9) : Number(state.settings.speed),
          language: state.settings.language === "auto" ? (state.turnLang || "en") : state.settings.language,
        }),
      });
      if (!res.ok) continue;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      if (bubble) (bubble._audio = bubble._audio || []).push(url);
      enqueueAudio(url);
    } catch {}
  }
  state.ttsBusy = false;
}

function enqueueAudio(url) {
  state.audioQueue.push(url);
  if (!state.playing) playNext();
}

async function playNext() {
  const url = state.audioQueue.shift();
  if (!url) {
    state.playing = false;
    return;
  }
  state.playing = true;
  const player = $("#player");
  player.src = url;
  player.onended = playNext;
  player.onerror = playNext;
  try { await player.play(); } catch { playNext(); }
}

function stopPlayback() {
  state.audioQueue = [];
  state.ttsQueue = [];
  const player = $("#player");
  player.pause();
  player.currentTime = 0;
  state.playing = false;
}

function replay(el, text) {
  audioUnlock();
  stopPlayback();
  if (el._audio && el._audio.length) el._audio.forEach((u) => enqueueAudio(u));
  else enqueueTTS(text, el);
}

async function acquireWakeLock() {
  try {
    if ("wakeLock" in navigator && !state.wakeLock) {
      state.wakeLock = await navigator.wakeLock.request("screen");
      state.wakeLock.addEventListener("release", () => { state.wakeLock = null; });
    }
  } catch {}
}

function releaseWakeLock() {
  if (state.wakeLock) { state.wakeLock.release().catch(() => {}); state.wakeLock = null; }
}

function audioUnlock() {
  if (state.audioUnlocked) return;
  state.audioUnlocked = true;
  const player = $("#player");
  player.muted = true;
  player.play().catch(() => {});
  player.pause();
  player.muted = false;
  if (state.settings.ambience !== "off") startAmbience(state.settings.ambience);
}

/* ----------------------------------------------------- FULL-DUPLEX LIVE */

const live = {
  active: false,
  ws: null,
  ctx: null,
  stream: null,
  processor: null,
  outAnalyser: null,
  outGain: null,
  inAnalyser: null,
  muted: false,
  mode: "connecting", // connecting | listening | thinking | speaking
  speakingIn: false,
  miaSpeaking: false,
  currentTurnId: 0,
  sampleRateOut: 24000,
  nextPlayTime: 0,
  activeSources: [],
  preRoll: [],
  noiseFloor: 0.008,
  bargeFrames: 0,
  silenceSince: 0,
  proactiveTimer: null,
  orbRaf: 0,
  orbPhase: 0,
  smoothIn: 0,
  smoothOut: 0,
  curMiaText: "",
  curUserText: "",
  reconnectTimer: null,
  reconnectDelay: 1000,
  greeted: false,
  lastStats: null,
  latencyExpanded: false,
  softPauseSent: false,
  prepauseSent: false,
  holdExtended: false,
  camStream: null,
  camFacing: "environment",
  particles: Array.from({ length: 24 }, (_, i) => ({
    angle: (i / 24) * Math.PI * 2,
    dist: 1.15 + (i % 5) * 0.16,
    speed: 0.004 + (i % 4) * 0.0025,
    size: 1.1 + (i % 3) * 0.65,
  })),
};

function playLiveCue(kind) {
  try {
    const ctx = live.ctx || new (window.AudioContext || window.webkitAudioContext)();
    const freqs = kind === "connect" ? [440, 587.33] : [440, 329.63];
    freqs.forEach((f, i) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = f;
      const t = ctx.currentTime + i * 0.075;
      g.gain.setValueAtTime(0.0005, t);
      g.gain.exponentialRampToValueAtTime(0.055, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
      o.connect(g); g.connect(ctx.destination);
      o.start(t); o.stop(t + 0.24);
    });
  } catch {}
}

function appendLiveDrawer(who, text) {
  const log = $("#liveDrawerLog");
  if (!log || !text) return;
  const row = document.createElement("div");
  row.className = "live-drawer-row";
  row.innerHTML = `<b>${escapeHtml(who)}</b>${escapeHtml(text)}`;
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
}

function renderLiveLatency() {
  const el = $("#liveLatency");
  const wf = $("#liveWaterfall");
  const s = live.lastStats;
  if (!s || !s.e2e_ms) { el.hidden = true; if (wf) wf.hidden = true; return; }
  el.hidden = false;
  el.textContent = live.latencyExpanded
    ? `${Math.round(s.e2e_ms)}ms · stt ${Math.round(s.stt_ms)} · llm ${Math.round(s.llm_ttft_ms)} · tts ${Math.round(s.tts_ms)}`
    : `${Math.round(s.e2e_ms)} ms`;
  if (wf) {
    const parts = [];
    if (s.stt_ms > 0) parts.push(`<span>STT ${Math.round(s.stt_ms)}ms</span>`);
    parts.push(`<span>LLM ${Math.round(s.llm_ttft_ms)}ms</span>`);
    if (s.clause_ms > 0) parts.push(`<span>CLAUSE ${Math.round(s.clause_ms)}ms</span>`);
    if (s.tts_ms > 0) parts.push(`<span>TTS ${Math.round(s.tts_ms)}ms</span>`);
    parts.push(`<span><b>${Math.round(s.e2e_ms)}ms</b></span>`);
    wf.innerHTML = parts.join("");
    wf.hidden = false;
  }
}

function downsampleTo16kInt16(float32, inputRate) {
  if (inputRate === 16000) {
    const out = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i++) {
      const s = Math.max(-1, Math.min(1, float32[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / 16000;
  const len = Math.max(1, Math.floor(float32.length / ratio));
  const out = new Int16Array(len);
  let pos = 0;
  for (let i = 0; i < len; i++) {
    const next = Math.min(float32.length, Math.round((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = pos; j < next; j++) { sum += float32[j]; count++; }
    const s = Math.max(-1, Math.min(1, count ? sum / count : 0));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    pos = next;
  }
  return out;
}

function liveSendJson(obj) {
  if (live.ws && live.ws.readyState === WebSocket.OPEN) {
    live.ws.send(JSON.stringify(obj));
  }
}

function sendLiveConfig() {
  if (!state.conv) return;
  liveSendJson({
    type: "config",
    conversation_id: state.conv.id,
    voice: state.settings.voice,
    language: state.settings.language,
    tone: state.settings.tone,
    mode: state.settings.mode,
    speed: state.settings.mode === "sleep" ? Math.min(Number(state.settings.speed), 0.85) : Number(state.settings.speed),
    model: state.conv.model || state.defaultModel,
    provider_id: state.conv.provider_id || null,
    tools: true,
    sample_rate: 16000,
  });
}

function setLiveStatus(mode, label) {
  live.mode = mode;
  $("#liveState").textContent = label;
}

function stopLiveAudio() {
  live.activeSources.forEach((s) => { try { s.stop(); } catch {} });
  live.activeSources = [];
  if (live.ctx) live.nextPlayTime = live.ctx.currentTime;
  live.miaSpeaking = false;
}

function scheduleLivePCM(turnId, arrayBuf) {
  if (!live.active || !live.ctx) return;
  if (turnId !== live.currentTurnId) return; // drop stale frames after barge-in
  const pcm16 = new Int16Array(arrayBuf, 4);
  if (!pcm16.length) return;
  const float32 = new Float32Array(pcm16.length);
  for (let i = 0; i < pcm16.length; i++) float32[i] = pcm16[i] / 32768.0;

  const sr = live.sampleRateOut || 24000;
  // 5ms raised-cosine micro-fade at chunk edges for velvety zero-click streaming playback
  const fade = Math.min(Math.floor(sr * 0.005), Math.floor(float32.length / 4));
  for (let i = 0; i < fade; i++) {
    const g = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    float32[i] *= g;
    float32[float32.length - 1 - i] *= g;
  }
  const buf = live.ctx.createBuffer(1, float32.length, sr);
  buf.getChannelData(0).set(float32);

  const src = live.ctx.createBufferSource();
  src.buffer = buf;
  src.connect(live.outAnalyser);

  const now = live.ctx.currentTime;
  const startAt = Math.max(now + 0.008, live.nextPlayTime);
  live.nextPlayTime = startAt + buf.duration;
  live.activeSources.push(src);
  live.miaSpeaking = true;
  setLiveStatus("speaking", "Mia is speaking");

  src.onended = () => {
    const idx = live.activeSources.indexOf(src);
    if (idx >= 0) live.activeSources.splice(idx, 1);
    if (live.activeSources.length === 0 && live.active) {
      live.miaSpeaking = false;
      if (!live.speakingIn && live.mode === "speaking") {
        setLiveStatus("listening", "Listening…");
        scheduleProactiveCheck();
      }
    }
  };
  src.start(startAt);
}

function clearProactiveTimer() {
  clearTimeout(live.proactiveTimer);
  live.proactiveTimer = null;
}

function scheduleProactiveCheck() {
  clearProactiveTimer();
  if (!live.active || !state.settings.proactive || live.muted) return;
  live.proactiveTimer = setTimeout(() => {
    if (!live.active || live.speakingIn || live.miaSpeaking || live.mode === "thinking" || live.muted) return;
    setLiveStatus("thinking", "Mia is thinking…");
    liveSendJson({ type: "proactive", reason: "silence" });
  }, 9000);
}

function liveBargeIn() {
  if (!live.active) return;
  clearProactiveTimer();
  stopLiveAudio();
  live.currentTurnId += 1;
  liveSendJson({ type: "barge_in" });
  $("#liveToolPill").hidden = true;
  setLiveStatus("listening", "Listening…");
}

async function startLiveCall() {
  if (live.active) return;
  if (!window.isSecureContext) {
    toast("Live voice needs HTTPS · open via your Tailscale URL");
    return;
  }
  if (!navigator.mediaDevices) {
    toast("Microphone unavailable in this browser");
    return;
  }
  if (state.recording) stopRecording();
  if (state.streaming && state.abort) state.abort.abort();
  stopPlayback();
  audioUnlock();

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
  } catch {
    toast("Microphone permission denied");
    return;
  }

  live.active = true;
  live.muted = false;
  live.speakingIn = false;
  live.miaSpeaking = false;
  live.preRoll = [];
  live.noiseFloor = 0.008;
  live.bargeFrames = 0;
  live.curMiaText = "";
  live.curUserText = "";
  live.greeted = false;
  live.reconnectDelay = 1000;
  live.lastStats = null;
  live.latencyExpanded = false;

  $("#liveStage").hidden = false;
  $("#liveLatency").hidden = true;
  $("#liveToolPill").hidden = true;
  $("#liveDrawer").hidden = true;
  $("#liveDrawerBtn").classList.remove("on");
  $("#liveDrawerLog").innerHTML = "";
  $("#liveUserCap").textContent = "";
  $("#liveMiaCap").textContent = "Connecting to Mia…";
  $("#liveDot").classList.remove("connected");
  $("#liveMuteBtn").classList.remove("muted");
  $("#liveMicOn").style.display = "";
  $("#liveMicOff").style.display = "none";
  $("#liveProactiveBtn").classList.toggle("on", !!state.settings.proactive);
  $("#liveAmbBtn").classList.toggle("on", state.settings.ambience !== "off");
  $("#liveAmbBtn").textContent = state.settings.ambience === "off" ? "ambience" : state.settings.ambience;
  $("#liveToneSelect").value = state.settings.tone;
  renderLiveVoiceOptions();
  setLiveStatus("connecting", "Connecting…");
  acquireWakeLock();

  // AudioContext for both AEC mic capture and gapless 24kHz PCM playback
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume();
  live.ctx = ctx;
  live.stream = stream;
  live.nextPlayTime = ctx.currentTime;

  const outAnalyser = ctx.createAnalyser();
  outAnalyser.fftSize = 256;
  outAnalyser.smoothingTimeConstant = 0.72;
  const outGain = ctx.createGain();
  outGain.gain.value = 1.0;

  if (state.settings.studioEq) {
    // Subtle studio condenser warmth (+2.2dB @ 180Hz) + airy presence (+1.5dB @ 7.5kHz) + vocal leveler
    const low = ctx.createBiquadFilter();
    low.type = "lowshelf";
    low.frequency.value = 180;
    low.gain.value = 2.2;
    const air = ctx.createBiquadFilter();
    air.type = "highshelf";
    air.frequency.value = 7500;
    air.gain.value = 1.5;
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -18;
    comp.knee.value = 18;
    comp.ratio.value = 2.4;
    comp.attack.value = 0.006;
    comp.release.value = 0.12;
    outAnalyser.connect(low);
    low.connect(air);
    air.connect(comp);
    comp.connect(outGain);
  } else {
    outAnalyser.connect(outGain);
  }
  outGain.connect(ctx.destination);
  live.outAnalyser = outAnalyser;
  live.outGain = outGain;

  if ("mediaSession" in navigator) {
    try {
      navigator.mediaSession.metadata = new MediaMetadata({ title: "Mia · Live Companion", artist: "Local MLX Voice" });
    } catch {}
  }

  const micSrc = ctx.createMediaStreamSource(stream);
  const inAnalyser = ctx.createAnalyser();
  inAnalyser.fftSize = 256;
  inAnalyser.smoothingTimeConstant = 0.65;
  micSrc.connect(inAnalyser);
  live.inAnalyser = inAnalyser;

  // 1024-sample buffer (~21ms capture latency) works reliably across iOS Safari + desktop browsers
  const proc = ctx.createScriptProcessor(1024, 1, 1);
  const zeroGain = ctx.createGain();
  zeroGain.gain.value = 0;
  micSrc.connect(proc);
  proc.connect(zeroGain);
  zeroGain.connect(ctx.destination);
  live.processor = proc;

  proc.onaudioprocess = (ev) => {
    if (!live.active || live.muted) return;
    const input = ev.inputBuffer.getChannelData(0);
    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / input.length);
    const pcm16 = downsampleTo16kInt16(input, ctx.sampleRate);
    const now = performance.now();

    // Update adaptive noise floor only when neither party is speaking
    if (!live.speakingIn && !live.miaSpeaking) {
      live.noiseFloor = live.noiseFloor * 0.96 + Math.min(rms, 0.04) * 0.04;
    }

    const startThresh = live.miaSpeaking
      ? Math.max(0.062, live.noiseFloor * 4.2) // higher while Mia speaks (full-duplex AEC barge-in)
      : Math.max(0.022, live.noiseFloor * 2.7);
    const keepThresh = Math.max(0.015, live.noiseFloor * 2.0);

    if (!live.speakingIn) {
      live.preRoll.push(pcm16);
      if (live.preRoll.length > 14) live.preRoll.shift(); // ~300ms pre-roll @ 1024 samples

      if (rms > startThresh) {
        live.bargeFrames += 1;
        const needed = live.miaSpeaking ? 8 : 3; // ~170ms for barge-in, ~65ms normal
        if (live.bargeFrames >= needed && live.ws && live.ws.readyState === WebSocket.OPEN) {
          live.bargeFrames = 0;
          clearProactiveTimer();
          if (live.miaSpeaking || live.mode === "thinking") {
            stopLiveAudio();
            live.currentTurnId += 1;
          }
          live.speakingIn = true;
          live.silenceSince = 0;
          live.softPauseSent = false;
          live.prepauseSent = false;
          live.holdExtended = false;
          live.curUserText = "";
          $("#liveUserCap").textContent = "Listening…";
          $("#liveToolPill").hidden = true;
          setLiveStatus("listening", "Listening…");
          liveSendJson({ type: "speech_start" });
          for (const chunk of live.preRoll) {
            live.ws.send(chunk.buffer);
          }
          live.preRoll = [];
        }
      } else {
        live.bargeFrames = 0;
      }
    } else {
      if (live.ws && live.ws.readyState === WebSocket.OPEN) {
        live.ws.send(pcm16.buffer);
      }
      if (rms > keepThresh) {
        live.silenceSince = 0;
        live.softPauseSent = false;
        live.prepauseSent = false;
        live.holdExtended = false;
      } else {
        if (!live.silenceSince) live.silenceSince = now;
        const quietMs = now - live.silenceSince;
        if (quietMs > 120 && !live.prepauseSent) {
          live.prepauseSent = true;
          liveSendJson({ type: "prepause" });
        }
        if (!live.softPauseSent && quietMs > 310) {
          live.softPauseSent = true;
          liveSendJson({ type: "soft_pause", silence_ms: Math.round(quietMs) });
        }
        const hardLimit = live.holdExtended ? 1150 : 620;
        if (quietMs > hardLimit) {
          live.speakingIn = false;
          live.silenceSince = 0;
          live.softPauseSent = false;
          live.prepauseSent = false;
          live.prepauseSent = false;
          live.holdExtended = false;
          setLiveStatus("thinking", "Thinking…");
          liveSendJson({ type: "speech_end", silence_ms: Math.round(quietMs) });
        }
      }
    }
  };

  function connectLiveSocket() {
    if (!live.active) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
    ws.binaryType = "arraybuffer";
    live.ws = ws;

    ws.onopen = () => {
      if (!live.active) { ws.close(); return; }
      live.reconnectDelay = 1000;
      $("#liveDot").classList.add("connected");
      sendLiveConfig();
      if (!live.greeted) {
        live.greeted = true;
        playLiveCue("connect");
        if (state.settings.proactive) {
          setLiveStatus("thinking", "Mia is joining…");
          $("#liveMiaCap").textContent = "";
          liveSendJson({ type: "proactive", reason: "greeting" });
        } else {
          setLiveStatus("listening", "Listening…");
          $("#liveMiaCap").textContent = "Say anything — I'm listening.";
        }
      } else {
        setLiveStatus("listening", "Reconnected · Listening…");
        scheduleProactiveCheck();
      }
    };

    ws.onmessage = (ev) => {
      if (!live.active) return;
      if (ev.data instanceof ArrayBuffer) {
        if (ev.data.byteLength > 4) {
          const tid = new DataView(ev.data).getUint32(0, true);
          scheduleLivePCM(tid, ev.data);
        }
        return;
      }
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }

      if (msg.type === "partial") {
        live.curUserText = msg.text;
        $("#liveUserCap").textContent = msg.text;
      } else if (msg.type === "hold_turn") {
        live.holdExtended = true;
        if (msg.text) {
          live.curUserText = msg.text + " …";
          $("#liveUserCap").textContent = live.curUserText;
        }
      } else if (msg.type === "transcript") {
        if (msg.smart_turn) {
          live.speakingIn = false;
          live.silenceSince = 0;
          live.softPauseSent = false;
          live.prepauseSent = false;
          live.holdExtended = false;
        }
        if (msg.language) state.turnLang = msg.language;
        if (msg.text) {
          live.curUserText = msg.text;
          $("#liveUserCap").textContent = msg.text;
          appendLiveDrawer("You", msg.text);
          addMessage("user", msg.text);
          if (state.conv) {
            state.conv.messages.push({ role: "user", content: msg.text });
            const c = state.convs.find((x) => x.id === state.conv.id);
            if (c && c.title === "New chat") { c.title = msg.text.slice(0, 60); renderConvList(); }
          }
        } else {
          setLiveStatus("listening", "Listening…");
          scheduleProactiveCheck();
        }
      } else if (msg.type === "turn_start") {
        live.currentTurnId = msg.turn_id;
        live.curMiaText = "";
        $("#liveMiaCap").textContent = "";
        $("#liveToolPill").hidden = true;
        setLiveStatus("thinking", "Thinking…");
      } else if (msg.type === "status") {
        $("#liveToolPill").textContent = msg.label + "…";
        $("#liveToolPill").hidden = false;
      } else if (msg.type === "timer") {
        startTimer(msg.seconds, msg.label);
      } else if (msg.type === "memory_saved") {
        toast("Remembered: " + msg.fact.slice(0, 48));
      } else if (msg.type === "title_updated") {
        const c = state.convs.find((x) => x.id === msg.conversation_id);
        if (c) { c.title = msg.title; renderConvList(); }
        if (state.conv && state.conv.id === msg.conversation_id) state.conv.title = msg.title;
      } else if (msg.type === "audio_meta") {
        if (msg.turn_id === live.currentTurnId) {
          live.sampleRateOut = msg.sample_rate || 24000;
        }
      } else if (msg.type === "delta") {
        if (msg.turn_id === live.currentTurnId) {
          live.curMiaText += msg.text;
          $("#liveMiaCap").textContent = live.curMiaText;
        }
      } else if (msg.type === "turn_done") {
        $("#liveToolPill").hidden = true;
        if (msg.e2e_ms > 0) {
          live.lastStats = msg;
          renderLiveLatency();
        }
        if (msg.text) {
          appendLiveDrawer("Mia", msg.text);
          const bubble = addMessage("assistant", msg.text);
          addMeta(bubble, msg.text, { ttft: (msg.llm_ttft_ms || 0) / 1000, total: (msg.total_ms || 0) / 1000 }, true);
          if (state.conv) state.conv.messages.push({ role: "assistant", content: msg.text });
        }
        if (!live.miaSpeaking && live.activeSources.length === 0) {
          setLiveStatus("listening", "Listening…");
          scheduleProactiveCheck();
        }
      } else if (msg.type === "error") {
        toast("Live error: " + msg.message);
        setLiveStatus("listening", "Listening…");
      }
    };

    ws.onclose = () => {
      $("#liveDot").classList.remove("connected");
      if (live.active) {
        setLiveStatus("connecting", "Reconnecting…");
        clearTimeout(live.reconnectTimer);
        live.reconnectTimer = setTimeout(connectLiveSocket, live.reconnectDelay);
        live.reconnectDelay = Math.min(5000, Math.round(live.reconnectDelay * 1.6));
      }
    };
  }

  connectLiveSocket();
  drawLiveOrb();
}

function stopLiveCamera() {
  if (live.camStream) {
    live.camStream.getTracks().forEach((t) => t.stop());
    live.camStream = null;
  }
  const pip = $("#liveCamPip");
  if (pip) pip.hidden = true;
  $("#liveCamBtn")?.classList.remove("muted");
}

async function toggleLiveCamera() {
  if (live.camStream) { stopLiveCamera(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("Camera unavailable here");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: live.camFacing, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    live.camStream = stream;
    const vid = $("#liveCamVideo");
    vid.srcObject = stream;
    await vid.play().catch(() => {});
    $("#liveCamPip").hidden = false;
    $("#liveCamBtn").classList.add("muted");
  } catch {
    toast("Camera permission denied");
  }
}

async function flipLiveCamera() {
  live.camFacing = live.camFacing === "environment" ? "user" : "environment";
  if (live.camStream) {
    stopLiveCamera();
    await toggleLiveCamera();
  }
}

function snapLiveCamera() {
  const vid = $("#liveCamVideo");
  if (!live.active || !live.camStream || !vid.videoWidth) return;
  const c = document.createElement("canvas");
  const scale = Math.min(1, 640 / Math.max(vid.videoWidth, vid.videoHeight));
  c.width = Math.round(vid.videoWidth * scale);
  c.height = Math.round(vid.videoHeight * scale);
  c.getContext("2d").drawImage(vid, 0, 0, c.width, c.height);
  const dataUrl = c.toDataURL("image/jpeg", 0.82);
  clearProactiveTimer();
  if (live.miaSpeaking || live.mode === "thinking") {
    stopLiveAudio();
    live.currentTurnId += 1;
  }
  $("#liveUserCap").textContent = "Showing camera to Mia…";
  setLiveStatus("thinking", "Looking…");
  liveSendJson({
    type: "vision",
    image: dataUrl,
    prompt: "Look at what I'm showing you on our live call and react warmly and naturally in 1-2 short spoken sentences.",
  });
}

async function handleChatPhoto(file) {
  if (!file || !state.conv || state.streaming) return;
  const prompt = $("#input").value.trim() || "What do you see in this photo? Reply naturally in 1-3 short sentences.";
  $("#input").value = "";
  autoGrow();
  updateSend();
  audioUnlock();
  addMessage("user", `[Photo] ${prompt}`);
  const bubble = addMessage("assistant", "");
  const textEl = bubble.querySelector(".text");
  textEl.innerHTML = `<span class="typing"><i></i><i></i><i></i></span>`;
  const fd = new FormData();
  fd.append("file", file, file.name || "photo.jpg");
  fd.append("prompt", prompt);
  fd.append("conversation_id", state.conv.id);
  try {
    const res = await fetch("/api/vision", { method: "POST", body: fd });
    const j = await res.json();
    if (!res.ok) throw new Error(j.detail || "Vision failed");
    textEl.innerHTML = renderMarkdown(j.text || "");
    wireCodeCopies(textEl);
    addMeta(bubble, j.text || "", { ttft: (j.latency_ms || 0) / 1000, total: (j.latency_ms || 0) / 1000 }, false);
    if (state.settings.speak && j.text) enqueueTTS(j.text, bubble);
  } catch (e) {
    textEl.textContent = `[vision error: ${e.message}]`;
  }
}

function stopLiveCall() {
  if (!live.active) return;
  playLiveCue("end");
  live.active = false;
  stopLiveCamera();
  clearTimeout(live.reconnectTimer);
  clearProactiveTimer();
  cancelAnimationFrame(live.orbRaf);
  stopLiveAudio();
  if (live.processor) { try { live.processor.disconnect(); } catch {} live.processor = null; }
  if (live.stream) { live.stream.getTracks().forEach((t) => t.stop()); live.stream = null; }
  if (live.ctx) { setTimeout(() => { try { live.ctx && live.ctx.close(); } catch {} live.ctx = null; }, 280); }
  if (live.ws) { try { live.ws.close(); } catch {} live.ws = null; }
  releaseWakeLock();
  $("#liveStage").hidden = true;
  if (state.conv) openConversation(state.conv.id).catch(() => {});
}

function drawLiveOrb() {
  if (!live.active) return;
  const canvas = $("#liveOrbCanvas");
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(canvas.clientWidth * dpr);
  const h = Math.floor(canvas.clientHeight * dpr);
  if (w > 0 && (canvas.width !== w || canvas.height !== h)) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Measure live audio energy from mic and Mia's output
  let inLvl = 0;
  let outLvl = 0;
  if (live.inAnalyser && !live.muted) {
    const d = new Uint8Array(live.inAnalyser.frequencyBinCount);
    live.inAnalyser.getByteTimeDomainData(d);
    let s = 0;
    for (let i = 0; i < d.length; i++) { const v = (d[i] - 128) / 128; s += v * v; }
    inLvl = Math.min(1, Math.sqrt(s / d.length) * 7);
  }
  if (live.outAnalyser && live.miaSpeaking) {
    const d = new Uint8Array(live.outAnalyser.frequencyBinCount);
    live.outAnalyser.getByteTimeDomainData(d);
    let s = 0;
    for (let i = 0; i < d.length; i++) { const v = (d[i] - 128) / 128; s += v * v; }
    outLvl = Math.min(1, Math.sqrt(s / d.length) * 5.5);
  }
  live.smoothIn = live.smoothIn * 0.78 + inLvl * 0.22;
  live.smoothOut = live.smoothOut * 0.72 + outLvl * 0.28;
  live.orbPhase += live.mode === "thinking" ? 0.06 : 0.025;

  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const baseR = Math.min(cx, cy) * 0.44;
  const energy = live.miaSpeaking ? live.smoothOut : live.smoothIn;
  const breath = Math.sin(live.orbPhase) * 3 * dpr;

  const isLight = state.settings.theme === "light";
  const ink = isLight ? "10, 10, 11" : "255, 255, 255";

  // Outer ambient monochrome halo
  const haloR = baseR * (1.55 + energy * 0.45);
  const grad = ctx.createRadialGradient(cx, cy, baseR * 0.4, cx, cy, haloR);
  grad.addColorStop(0, `rgba(${ink}, ${0.12 + energy * 0.14})`);
  grad.addColorStop(1, `rgba(${ink}, 0)`);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, haloR, 0, Math.PI * 2);
  ctx.fill();

  // Subtle monochrome orbital dust particles (alive in idle, tightening on thinking, blooming on voice)
  const pSpeedMul = live.mode === "thinking" ? 2.8 : (1 + energy * 2.2);
  for (const p of live.particles) {
    p.angle += p.speed * pSpeedMul;
    const pr = baseR * p.dist + breath * 0.8 + energy * 22 * dpr;
    const px = cx + Math.cos(p.angle) * pr;
    const py = cy + Math.sin(p.angle) * pr;
    ctx.fillStyle = `rgba(${ink}, ${0.14 + energy * 0.45})`;
    ctx.beginPath();
    ctx.arc(px, py, p.size * dpr, 0, Math.PI * 2);
    ctx.fill();
  }

  // Concentric harmonic monochrome rings
  for (let ring = 0; ring < 3; ring++) {
    const pts = 72;
    const rr = baseR * (1.06 + ring * 0.16) + breath + energy * (14 + ring * 8) * dpr;
    ctx.beginPath();
    for (let i = 0; i <= pts; i++) {
      const a = (i / pts) * Math.PI * 2;
      const wave =
        Math.sin(a * (3 + ring) + live.orbPhase * (1.4 + ring * 0.5)) * (2 + energy * 14) * dpr +
        Math.cos(a * 5 - live.orbPhase * 2.1) * energy * 7 * dpr;
      const r = rr + wave;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = `rgba(${ink}, ${Math.max(0.06, 0.32 - ring * 0.1 + energy * 0.22)})`;
    ctx.lineWidth = (1.3 - ring * 0.25) * dpr;
    ctx.stroke();
  }

  // Thinking orbital arc
  if (live.mode === "thinking" || live.mode === "connecting") {
    ctx.beginPath();
    ctx.arc(cx, cy, baseR * 1.18, live.orbPhase * 2.2, live.orbPhase * 2.2 + Math.PI * 0.65);
    ctx.strokeStyle = `rgba(${ink}, 0.85)`;
    ctx.lineWidth = 2 * dpr;
    ctx.lineCap = "round";
    ctx.stroke();
  }

  // Core sculpted monochrome sphere (adapts to light/dark theme)
  const coreR = baseR * (0.86 + energy * 0.16) + breath * 0.4;
  const sphere = ctx.createRadialGradient(cx - coreR * 0.28, cy - coreR * 0.28, coreR * 0.1, cx, cy, coreR);
  if (isLight) {
    if (live.miaSpeaking) {
      sphere.addColorStop(0, "#3a3a40");
      sphere.addColorStop(0.7, "#141417");
      sphere.addColorStop(1, "#000000");
    } else if (live.speakingIn) {
      sphere.addColorStop(0, "#686870");
      sphere.addColorStop(0.75, "#2b2b30");
      sphere.addColorStop(1, "#111113");
    } else {
      sphere.addColorStop(0, "#e4e4e7");
      sphere.addColorStop(0.8, "#d4d4d8");
      sphere.addColorStop(1, "#b8b8bf");
    }
  } else if (live.miaSpeaking) {
    sphere.addColorStop(0, "#ffffff");
    sphere.addColorStop(0.7, "#d9d9d9");
    sphere.addColorStop(1, "#8c8c8c");
  } else if (live.speakingIn) {
    sphere.addColorStop(0, "#f2f2f2");
    sphere.addColorStop(0.75, "#a6a6a6");
    sphere.addColorStop(1, "#454545");
  } else {
    sphere.addColorStop(0, "#2c2c2c");
    sphere.addColorStop(0.8, "#161616");
    sphere.addColorStop(1, "#0b0b0b");
  }
  ctx.fillStyle = sphere;
  ctx.beginPath();
  ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = live.miaSpeaking || live.speakingIn ? `rgba(${ink}, 0.65)` : `rgba(${ink}, 0.22)`;
  ctx.lineWidth = 1.2 * dpr;
  ctx.stroke();

  live.orbRaf = requestAnimationFrame(drawLiveOrb);
}

/* ----------------------------------------------------- single-turn mic */

async function toggleRecording() {
  if (state.recording) { stopRecording(); return; }
  if (state.streaming && state.abort) state.abort.abort();
  audioUnlock();
  stopPlayback();
  if (!window.isSecureContext) {
    setHint("microphone needs HTTPS · use the Tailscale URL");
    return;
  }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    setHint("voice input unavailable here");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch {
    setHint("microphone permission denied");
    return;
  }
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];
  const mime = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  state.recChunks = [];
  rec.ondataavailable = (e) => { if (e.data && e.data.size) state.recChunks.push(e.data); };
  rec.onstop = async () => {
    cleanupRecording();
    const blob = new Blob(state.recChunks, { type: rec.mimeType || "audio/webm" });
    if (blob.size < 1000) return;
    try {
      setHint("transcribing…");
      const fd = new FormData();
      const ext = (rec.mimeType || "").includes("mp4") ? "m4a" : "webm";
      fd.append("file", blob, `voice.${ext}`);
      fd.append("language", state.settings.language);
      const r = await fetch("/api/stt", { method: "POST", body: fd });
      const j = await r.json();
      if (j.language) state.turnLang = j.language;
      const text = j.text || "";
      if (text) {
        $("#input").value = text;
        autoGrow();
        updateSend();
        if (state.settings.autoSend) send();
      } else setHint("nothing heard · try again");
    } catch {
      setHint("transcription failed");
    }
  };
  rec.start(500); // timeslice so partial transcripts actually receive chunks!
  state.recording = rec;
  state.recStream = stream;
  state.partialTimer = setInterval(capturePartial, 1000);
  acquireWakeLock();
  startVAD(stream, rec);
  setRecordingUI(true);
}

function startVAD(stream, rec) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const src = ctx.createMediaStreamSource(stream);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 1024;
  src.connect(analyser);
  state.recCtx = ctx;
  const data = new Uint8Array(analyser.fftSize);
  const started = performance.now();
  let spoke = false;
  let silenceSince = 0;
  state.levelHistory = [];

  const tick = () => {
    if (!state.recording) return;
    analyser.getByteTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i++) { const v = (data[i] - 128) / 128; sum += v * v; }
    const rms = Math.sqrt(sum / data.length);
    state.levelHistory.push(rms);
    if (state.levelHistory.length > 64) state.levelHistory.shift();
    drawLevel();
    const now = performance.now();
    $("#recTime").textContent = ((now - started) / 1000).toFixed(1) + "s";
    if (rms > 0.032) { spoke = true; silenceSince = 0; }
    else if (spoke) {
      if (!silenceSince) silenceSince = now;
      else if (now - silenceSince > 600) { rec.stop(); return; }
    }
    if (now - started > 60000) { rec.stop(); return; }
    state.vadRaf = requestAnimationFrame(tick);
  };
  state.vadRaf = requestAnimationFrame(tick);
}

function drawLevel() {
  const canvas = $("#levelCanvas");
  const dpr = window.devicePixelRatio || 1;
  if (!canvas) return;
  if (canvas.width !== canvas.clientWidth * dpr) {
    canvas.width = canvas.clientWidth * dpr;
    canvas.height = canvas.clientHeight * dpr;
  }
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const n = state.levelHistory.length;
  const bars = Math.min(40, n);
  const bw = w / 40;
  for (let i = 0; i < bars; i++) {
    const v = Math.min(1, state.levelHistory[n - bars + i] * 9);
    const bh = Math.max(2 * dpr, v * h);
    ctx.fillStyle = `rgba(237, 237, 237, ${0.3 + v * 0.7})`;
    const x = i * bw;
    ctx.beginPath();
    ctx.roundRect(x, (h - bh) / 2, bw * 0.55, bh, bw * 0.3);
    ctx.fill();
  }
}

async function capturePartial() {
  if (!state.recording || state.partialBusy || !state.recChunks.length) return;
  state.partialBusy = true;
  try {
    const type = state.recording.mimeType || "audio/webm";
    if (type.includes("mp4")) { state.partialBusy = false; return; } // Safari mp4 needs finalized atom
    const blob = new Blob(state.recChunks, { type });
    const fd = new FormData();
    fd.append("file", blob, "partial.webm");
    fd.append("language", state.settings.language);
    const r = await fetch("/api/stt", { method: "POST", body: fd });
    const j = await r.json();
    if (j.text && state.recording) {
      if (j.language) state.turnLang = j.language;
      const el = $("#recPartial");
      el.hidden = false;
      el.textContent = j.text;
    }
  } catch {}
  state.partialBusy = false;
}

function stopRecording() {
  if (state.recording && state.recording.state !== "inactive") state.recording.stop();
}

function cleanupRecording() {
  state.recording = null;
  cancelAnimationFrame(state.vadRaf);
  clearInterval(state.partialTimer);
  const partial = $("#recPartial");
  if (partial) { partial.hidden = true; partial.textContent = ""; }
  releaseWakeLock();
  if (state.recCtx) { state.recCtx.close().catch(() => {}); state.recCtx = null; }
  if (state.recStream) { state.recStream.getTracks().forEach((t) => t.stop()); state.recStream = null; }
  setRecordingUI(false);
}

function setRecordingUI(on) {
  const mic = $("#micBtn");
  mic.classList.toggle("recording", on);
  $("#micIcon").style.display = on ? "none" : "";
  $("#stopIcon").style.display = on ? "" : "none";
  $("#recBar").hidden = !on;
  if (on) { $("#recTime").textContent = "0.0s"; setHint("listening… pause to send"); }
  else setHint("tap mic to talk · type / for commands");
}

function setHint(text) { $("#hint").textContent = text; }

/* ------------------------------------------------------------ providers */

async function loadProviders() {
  state.providers = await api("/api/providers");
  renderProviders();
}

async function loadModels() {
  const all = await api("/api/models");
  state.localModels = all.filter((m) => m.available);
  const def = state.localModels.find((m) => m.default) || state.localModels[0];
  if (def) state.defaultModel = def.key;
}

function renderModelSelect() {
  const sel = $("#providerSelect");
  const current = sel.value;
  let html = `<optgroup label="On this Mac">` +
    state.localModels.map((m) => `<option value="local:${m.key}">${escapeHtml(m.label)}</option>`).join("") +
    `</optgroup>`;
  if (state.providers.length) {
    html += `<optgroup label="Remote providers">` +
      state.providers.map((p) => `<option value="provider:${p.id}">${escapeHtml(p.name)} · ${escapeHtml(p.model)}</option>`).join("") +
      `</optgroup>`;
  }
  sel.innerHTML = html;
  if (current) sel.value = current;
}

function renderProviders() {
  const box = $("#providerList");
  box.innerHTML = "";
  if (!state.providers.length) {
    box.innerHTML = `<p class="muted">No remote providers yet.</p>`;
    return;
  }
  for (const p of state.providers) {
    const card = document.createElement("div");
    card.className = "provider-card";
    card.innerHTML = `<div><div class="pname">${escapeHtml(p.name)}</div>
      <div class="pmodel">${escapeHtml(p.model)} · ${escapeHtml(p.base_url)}</div></div>
      <div class="spacer"></div>
      <button class="test">test</button><button class="rm">remove</button>`;
    card.querySelector(".rm").addEventListener("click", async () => {
      await api(`/api/providers/${p.id}`, { method: "DELETE" });
      await loadProviders();
      renderModelSelect();
    });
    card.querySelector(".test").addEventListener("click", async (e) => {
      e.target.textContent = "testing…";
      const r = await api(`/api/providers/${p.id}/test`, { method: "POST" });
      e.target.textContent = r.ok ? "ok ✓" : "failed";
      if (!r.ok) alert(r.error || "provider failed");
    });
    box.appendChild(card);
  }
}

/* ----------------------------------------------------- settings & mem */

async function loadMemories() {
  const box = $("#memoryList");
  try {
    const rows = await api("/api/memories");
    if (!rows.length) {
      box.innerHTML = `<p class="muted">No memories saved yet.</p>`;
      return;
    }
    box.innerHTML = "";
    for (const m of rows) {
      const el = document.createElement("div");
      el.className = "memory-item";
      el.innerHTML = `<span>${escapeHtml(m.fact)}</span><button type="button">forget</button>`;
      el.querySelector("button").addEventListener("click", async () => {
        await api(`/api/memories/${m.id}`, { method: "DELETE" });
        loadMemories();
      });
      box.appendChild(el);
    }
  } catch {
    box.innerHTML = "";
  }
}

function renderCustomVoices() {
  const box = $("#customVoiceList");
  if (!box) return;
  const custom = state.voices.custom || [];
  if (!custom.length) { box.innerHTML = ""; return; }
  box.innerHTML = "";
  for (const v of custom) {
    const el = document.createElement("div");
    el.className = "memory-item";
    el.innerHTML = `<span>${escapeHtml(v.name)} <small style="color:var(--muted)">· cloned</small></span>
      <button type="button" class="use-v">use</button>
      <button type="button" class="rm-v">delete</button>`;
    el.querySelector(".use-v").addEventListener("click", () => {
      state.settings.voice = v.id;
      saveSettings();
      renderVoiceOptions();
      previewVoice();
    });
    el.querySelector(".rm-v").addEventListener("click", async () => {
      await api(`/api/voices/custom/${encodeURIComponent(v.raw_id)}`, { method: "DELETE" });
      await loadVoices();
      renderVoiceOptions();
      renderCustomVoices();
      toast("Voice deleted");
    });
    box.appendChild(el);
  }
}

async function uploadCustomVoice(blob, filename) {
  const name = $("#cloneName").value.trim() || "Custom Voice";
  const fd = new FormData();
  fd.append("file", blob, filename || "sample.webm");
  fd.append("name", name);
  toast("Cloning voice…");
  const res = await fetch("/api/voices/clone", { method: "POST", body: fd });
  if (!res.ok) {
    let msg = "Voice clone failed";
    try { msg = (await res.json()).detail || msg; } catch {}
    toast(msg);
    return;
  }
  const created = await res.json();
  $("#cloneName").value = "";
  await loadVoices();
  state.settings.voice = created.id;
  saveSettings();
  renderVoiceOptions();
  renderCustomVoices();
  toast(`Cloned "${created.name}" — ready!`);
  previewVoice();
}

async function toggleCloneRecord() {
  const btn = $("#cloneRecBtn");
  if (state.cloneRec) {
    state.cloneRec.stop();
    return;
  }
  if (!window.isSecureContext || !navigator.mediaDevices || !window.MediaRecorder) {
    toast("Mic recording needs HTTPS · use file upload instead");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    toast("Microphone permission denied");
    return;
  }
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  const mime = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  state.cloneChunks = [];
  state.cloneStream = stream;
  state.cloneRec = rec;
  rec.ondataavailable = (e) => { if (e.data && e.data.size) state.cloneChunks.push(e.data); };
  rec.onstop = async () => {
    btn.classList.remove("recording");
    btn.textContent = "record sample";
    if (state.cloneStream) { state.cloneStream.getTracks().forEach((t) => t.stop()); state.cloneStream = null; }
    const blob = new Blob(state.cloneChunks, { type: rec.mimeType || "audio/webm" });
    state.cloneRec = null;
    if (blob.size > 1500) {
      const ext = (rec.mimeType || "").includes("mp4") ? "m4a" : "webm";
      await uploadCustomVoice(blob, `clone.${ext}`);
    }
  };
  rec.start();
  btn.classList.add("recording");
  btn.textContent = "stop & clone (6-12s)";
  setTimeout(() => { if (state.cloneRec === rec && rec.state !== "inactive") rec.stop(); }, 12000);
}

function openSettings() {
  $("#speedRange").value = state.settings.speed;
  $("#speakCheck").checked = state.settings.speak;
  $("#autoSendCheck").checked = state.settings.autoSend;
  $("#proactiveCheck").checked = state.settings.proactive;
  $("#studioEqCheck").checked = state.settings.studioEq !== false;
  $("#langSelect").value = state.settings.language;
  $("#toneSelect").value = state.settings.tone;
  renderVoiceOptions();
  renderCustomVoices();
  renderProviders();
  loadMemories();
  $("#settingsDialog").showModal();

  api("/api/metrics/voice").then((rows) => {
    const box = $("#voiceMetricsBox");
    const r = rows && rows[0];
    if (!r || !r.runs) { box.innerHTML = ""; return; }
    box.innerHTML = "<table><tr><th>voice loop</th><th>runs</th><th>STT</th><th>LLM</th><th>TTS</th><th>avg E2E</th><th>best</th></tr>" +
      `<tr><td>Full E2E</td><td>${r.runs}</td><td>${r.avg_stt_ms ?? "–"}ms</td><td>${r.avg_llm_ttft_ms ?? "–"}ms</td><td>${r.avg_tts_ms ?? "–"}ms</td><td>${r.avg_e2e_ms ?? "–"}ms</td><td><b>${r.best_e2e_ms ?? "–"}ms</b></td></tr></table>`;
  }).catch(() => {});

  api("/api/traces").then((rows) => {
    const box = $("#tracesBox");
    if (!box) return;
    if (!rows || !rows.length) { box.innerHTML = ""; return; }
    box.innerHTML = "<table><tr><th>recent live turns</th><th>voice</th><th>STT</th><th>LLM</th><th>TTS</th><th>E2E</th></tr>" +
      rows.slice(0, 6).map((r) => `<tr><td>${r.smart_turn ? "smart" : (r.proactive ? "proactive" : "voice")}</td><td>${escapeHtml(r.voice)}</td><td>${Math.round(r.stt_ms)}ms</td><td>${Math.round(r.llm_ttft_ms)}ms</td><td>${Math.round(r.tts_ms)}ms</td><td><b>${Math.round(r.e2e_ms)}ms</b></td></tr>`).join("") +
      "</table>";
  }).catch(() => {});

  api("/api/metrics").then((rows) => {
    const box = $("#metricsBox");
    if (!rows.length) { box.innerHTML = ""; return; }
    box.innerHTML = "<table><tr><th>model</th><th>turns</th><th>first</th><th>total</th><th>tok/s</th></tr>" +
      rows.map((r) => `<tr><td>${escapeHtml(r.model)}</td><td>${r.turns}</td><td>${(r.avg_ttft_ms / 1000).toFixed(2)}s</td><td>${(r.avg_total_ms / 1000).toFixed(1)}s</td><td>${r.avg_tok_s ?? "–"}</td></tr>`).join("") +
      "</table>";
  }).catch(() => {});
}

function renderSearchResults(r) {
  const box = $("#searchResults");
  box.innerHTML = "";
  const add = (label, sub, id) => {
    const b = document.createElement("button");
    b.className = "sr-item";
    b.innerHTML = `<b>${escapeHtml(label)}</b><span>${escapeHtml(sub)}</span>`;
    b.addEventListener("click", () => {
      openConversation(id);
      box.innerHTML = "";
      $("#convSearch").value = "";
    });
    box.appendChild(b);
  };
  r.conversations.forEach((c) => add(c.title, "conversation", c.id));
  r.messages.forEach((m) => add(m.title, `${m.role}: ${m.snippet}`, m.id));
  if (!r.conversations.length && !r.messages.length) box.innerHTML = `<div class="sr-item">No matches</div>`;
}

function exportConversation() {
  if (!state.conv) return;
  const lines = [`# ${state.conv.title}`, ""];
  for (const m of state.conv.messages) lines.push(`**${m.role}:** ${m.content}`, "");
  const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = (state.conv.title || "chat").replace(/[^\w\- æøåÆØÅ]+/g, "").trim().slice(0, 40) + ".md";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  toast("Exported");
}

function activeVoiceList() {
  return state.settings.language === "da" ? state.voices.da : state.voices.en;
}

function renderVoiceOptions() {
  const sel = $("#voiceSelect");
  const voices = activeVoiceList();
  sel.innerHTML = voices.map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.label)}</option>`).join("");
  if (voices.some((v) => v.id === state.settings.voice)) sel.value = state.settings.voice;
  else if (voices.length) { state.settings.voice = voices[0].id; sel.value = voices[0].id; }
}

function renderLiveVoiceOptions() {
  const sel = $("#liveVoiceSelect");
  const all = [...state.voices.en, ...state.voices.da];
  sel.innerHTML = all.map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.label.split("·")[0].trim())}</option>`).join("");
  if (all.some((v) => v.id === state.settings.voice)) sel.value = state.settings.voice;
}

async function previewVoice() {
  audioUnlock();
  stopPlayback();
  const isDa = state.settings.language === "da" || state.settings.voice.startsWith("da_");
  const sample = isDa
    ? "Hej! Jeg er Mia. Hvordan går det med dig i dag?"
    : "Hey, I'm Mia. Ready whenever you want to talk.";
  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: sample,
      voice: state.settings.voice,
      speed: Number(state.settings.speed),
      language: isDa ? "da" : "en",
    }),
  });
  if (!res.ok) return;
  enqueueAudio(URL.createObjectURL(await res.blob()));
}

/* ------------------------------------------------------------- ambience */

const AMBIENCE_LABELS = {
  off: "ambience off",
  rain: "rain",
  fire: "fireplace",
  brushing: "brushing",
  tapping: "tapping",
};
const amb = { ctx: null, master: null, nodes: [], timers: [] };

function updateAmbienceChip() {
  const chip = $("#ambienceToggle");
  chip.textContent = AMBIENCE_LABELS[state.settings.ambience] || "ambience off";
  chip.classList.toggle("on", state.settings.ambience !== "off");
  const lbtn = $("#liveAmbBtn");
  if (lbtn) {
    lbtn.textContent = state.settings.ambience === "off" ? "ambience" : AMBIENCE_LABELS[state.settings.ambience];
    lbtn.classList.toggle("on", state.settings.ambience !== "off");
  }
}

function stopAmbience() {
  amb.timers.forEach((t) => clearTimeout(t));
  amb.timers = [];
  if (amb.master && amb.ctx) {
    try { amb.master.gain.setTargetAtTime(0, amb.ctx.currentTime, 0.08); } catch {}
  }
  const nodes = amb.nodes;
  amb.nodes = [];
  amb.master = null;
  setTimeout(() => nodes.forEach((n) => { try { n.stop && n.stop(); } catch {} }), 500);
}

function noiseBuffer(ctx, seconds, color) {
  const len = Math.floor(ctx.sampleRate * seconds);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  let last = 0;
  for (let i = 0; i < len; i++) {
    const white = Math.random() * 2 - 1;
    if (color === "brown") { last = (last + 0.02 * white) / 1.02; d[i] = last * 3.5; }
    else if (color === "pink") { last = 0.97 * last + white * 0.22; d[i] = last; }
    else d[i] = white;
  }
  return buf;
}

function crackleBurst(ctx, dest) {
  const len = Math.floor(ctx.sampleRate * 0.03);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 6);
  const s = ctx.createBufferSource();
  s.buffer = buf;
  const bp = ctx.createBiquadFilter();
  bp.type = "bandpass";
  bp.frequency.value = 1200 + Math.random() * 2500;
  const g = ctx.createGain();
  g.gain.value = 0.2 + Math.random() * 0.35;
  s.connect(bp); bp.connect(g); g.connect(dest); s.start();
}

function startAmbience(type) {
  stopAmbience();
  updateAmbienceChip();
  if (type === "off") return;
  if (!amb.ctx) amb.ctx = new (window.AudioContext || window.webkitAudioContext)();
  const ctx = amb.ctx;
  ctx.resume();

  const master = ctx.createGain();
  master.gain.value = 0;
  master.gain.setTargetAtTime(Number(state.settings.ambienceVol) || 0.12, ctx.currentTime, 0.5);
  const nodes = [];
  if (ctx.createStereoPanner) {
    const pan = ctx.createStereoPanner();
    master.connect(pan);
    pan.connect(ctx.destination);
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 0.06;
    const lg = ctx.createGain();
    lg.gain.value = 0.5;
    lfo.connect(lg); lg.connect(pan.pan); lfo.start();
    nodes.push(lfo);
  } else {
    master.connect(ctx.destination);
  }

  if (type === "tapping") {
    const tick = () => {
      const t = ctx.currentTime;
      const o = ctx.createOscillator();
      o.type = "triangle";
      o.frequency.value = 170 + Math.random() * 140;
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.16 * (0.4 + Math.random() * 0.6), t + 0.006);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.08);
      o.connect(g); g.connect(master);
      o.start(t); o.stop(t + 0.1);
      amb.timers.push(setTimeout(tick, 220 + Math.random() * 1300));
    };
    tick();
  } else {
    const src = ctx.createBufferSource();
    src.buffer = noiseBuffer(ctx, 4, type === "fire" ? "brown" : "pink");
    src.loop = true;
    let node = src;
    if (type === "rain") {
      const hp = ctx.createBiquadFilter(); hp.type = "highpass"; hp.frequency.value = 900;
      const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 7500;
      src.connect(hp); hp.connect(lp); node = lp;
    } else if (type === "fire") {
      const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 700;
      src.connect(lp); node = lp;
      const crackle = () => {
        crackleBurst(ctx, master);
        amb.timers.push(setTimeout(crackle, 120 + Math.random() * 900));
      };
      crackle();
    } else if (type === "brushing") {
      const bp = ctx.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 2200; bp.Q.value = 0.6;
      const g = ctx.createGain(); g.gain.value = 0.35;
      const mod = ctx.createOscillator(); mod.frequency.value = 0.8;
      const mg = ctx.createGain(); mg.gain.value = 0.3;
      mod.connect(mg); mg.connect(g.gain); mod.start();
      nodes.push(mod);
      src.connect(bp); bp.connect(g); node = g;
    }
    const g2 = ctx.createGain(); g2.gain.value = 0.55;
    node.connect(g2); g2.connect(master);
    src.start();
    nodes.push(src);
  }
  amb.master = master;
  amb.nodes = nodes;
}

function cycleAmbience() {
  const order = ["off", "rain", "fire", "brushing", "tapping"];
  const next = order[(order.indexOf(state.settings.ambience) + 1) % order.length];
  state.settings.ambience = next;
  saveSettings();
  startAmbience(next);
}

/* ------------------------------------------------------------------ ui */

function bindUI() {
  $("#newChat").addEventListener("click", newConversation);
  $("#menuBtn").addEventListener("click", () => {
    $("#sidebar").classList.add("open");
    $("#backdrop").classList.add("show");
  });
  $("#backdrop").addEventListener("click", closeSidebar);
  $("#openSettings").addEventListener("click", openSettings);
  $("#openSettings2").addEventListener("click", openSettings);
  $("#closeSettings").addEventListener("click", () => $("#settingsDialog").close());
  $("#openLiveBtn").addEventListener("click", startLiveCall);
  $("#themeBtn").addEventListener("click", () => {
    state.settings.theme = state.settings.theme === "light" ? "dark" : "light";
    saveSettings();
    applyTheme();
    toast(state.settings.theme === "light" ? "Light theme" : "Dark theme");
  });
  $("#emptyGlyph").addEventListener("click", startLiveCall);
  $("#callToggle").addEventListener("click", startLiveCall);

  // Live Call Stage controls
  $("#liveCloseBtn").addEventListener("click", stopLiveCall);
  $("#liveEndBtn").addEventListener("click", stopLiveCall);
  $("#liveOrbBtn").addEventListener("click", () => {
    if (live.miaSpeaking || live.mode === "thinking") liveBargeIn();
  });
  $("#liveSkipBtn").addEventListener("click", liveBargeIn);
  $("#liveMuteBtn").addEventListener("click", () => {
    live.muted = !live.muted;
    $("#liveMuteBtn").classList.toggle("muted", live.muted);
    $("#liveMicOn").style.display = live.muted ? "none" : "";
    $("#liveMicOff").style.display = live.muted ? "" : "none";
    if (live.muted) clearProactiveTimer();
    else scheduleProactiveCheck();
  });
  $("#liveProactiveBtn").addEventListener("click", () => {
    state.settings.proactive = !state.settings.proactive;
    saveSettings();
    $("#liveProactiveBtn").classList.toggle("on", state.settings.proactive);
    if (state.settings.proactive) scheduleProactiveCheck();
    else clearProactiveTimer();
  });
  $("#liveAmbBtn").addEventListener("click", cycleAmbience);
  $("#liveVoiceSelect").addEventListener("change", (e) => {
    state.settings.voice = e.target.value;
    saveSettings();
    sendLiveConfig();
    toast("Voice switched");
  });
  $("#liveToneSelect").addEventListener("change", (e) => {
    state.settings.tone = e.target.value;
    saveSettings();
    sendLiveConfig();
    toast(`Mode: ${e.target.value}`);
  });
  $("#liveLatency").addEventListener("click", () => {
    live.latencyExpanded = !live.latencyExpanded;
    renderLiveLatency();
  });
  $("#liveDrawerBtn").addEventListener("click", () => {
    const d = $("#liveDrawer");
    d.hidden = !d.hidden;
    $("#liveDrawerBtn").classList.toggle("on", !d.hidden);
    if (!d.hidden) $("#liveTextInput").focus();
  });
  const sendLiveText = () => {
    const inp = $("#liveTextInput");
    const txt = inp.value.trim();
    if (!txt || !live.active) return;
    inp.value = "";
    clearProactiveTimer();
    if (live.miaSpeaking || live.mode === "thinking") {
      stopLiveAudio();
      live.currentTurnId += 1;
    }
    appendLiveDrawer("You", txt);
    $("#liveUserCap").textContent = txt;
    addMessage("user", txt);
    if (state.conv) state.conv.messages.push({ role: "user", content: txt });
    setLiveStatus("thinking", "Thinking…");
    liveSendJson({ type: "text", text: txt });
  };
  $("#liveTextSend").addEventListener("click", sendLiveText);
  $("#liveTextInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); sendLiveText(); }
  });

  $$(".persona-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.settings.tone = b.dataset.tone;
      saveSettings();
      toast(`Persona: ${b.textContent}`);
    });
  });

  $$(".mode-pill").forEach((b) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
  });
  $("#closePodcast").addEventListener("click", () => $("#podcastDialog").close());
  $("#makePodcast").addEventListener("click", generatePodcast);

  $("#liveCamBtn").addEventListener("click", toggleLiveCamera);
  $("#liveSnapBtn").addEventListener("click", snapLiveCamera);
  $("#liveCamFlip").addEventListener("click", flipLiveCamera);
  $("#chatPhotoInput").addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (f) handleChatPhoto(f);
  });
  $("#studioEqCheck").addEventListener("change", (e) => {
    state.settings.studioEq = e.target.checked;
    saveSettings();
  });
  $("#runBenchBtn").addEventListener("click", async () => {
    const btn = $("#runBenchBtn");
    const out = $("#benchResult");
    btn.disabled = true;
    out.textContent = "measuring STT + LLM + TTS…";
    try {
      const r = await api(`/api/benchmark?voice=${encodeURIComponent(state.settings.voice)}`, { method: "POST" });
      out.textContent = `E2E ${r.e2e_ms}ms (STT ${r.stt_ms} · LLM ${r.llm_ttft_ms} · TTS ${r.tts_ms})`;
    } catch (e) {
      out.textContent = "benchmark failed: " + e.message;
    }
    btn.disabled = false;
  });

  $("#cloneRecBtn").addEventListener("click", toggleCloneRecord);
  $("#cloneFile").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (f) await uploadCustomVoice(f, f.name);
  });

  $("#timerCancel").addEventListener("click", () => {
    clearInterval(state.timerInterval);
    $("#timerPill").hidden = true;
    toast("Timer cancelled");
  });

  $("#convSearch").addEventListener("input", (e) => {
    clearTimeout(state.searchTimer);
    const q = e.target.value.trim();
    if (q.length < 2) { $("#searchResults").innerHTML = ""; return; }
    state.searchTimer = setTimeout(async () => {
      try { renderSearchResults(await api("/api/search?q=" + encodeURIComponent(q))); } catch {}
    }, 220);
  });

  $("#exportBtn").addEventListener("click", exportConversation);
  $("#micBtn").addEventListener("click", toggleRecording);
  $("#sendBtn").addEventListener("click", () => {
    if (state.streaming) { if (state.abort) state.abort.abort(); return; }
    send();
  });
  $("#input").addEventListener("input", () => { autoGrow(); updateSend(); updateSlashMenu(); });
  $("#input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $$(".suggestion").forEach((b) => b.addEventListener("click", () => {
    audioUnlock();
    if (b.dataset.action === "live") { startLiveCall(); return; }
    $("#input").value = b.textContent;
    updateSend();
    send();
  }));
  $("#speakToggle").addEventListener("click", () => {
    state.settings.speak = !state.settings.speak;
    saveSettings();
  });
  $("#ambienceToggle").addEventListener("click", cycleAmbience);

  $("#providerSelect").addEventListener("change", async (e) => {
    if (!state.conv) return;
    const v = e.target.value;
    if (v.startsWith("local:")) {
      await api(`/api/conversations/${state.conv.id}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: v.slice(6), provider_id: null }),
      });
      state.conv.model = v.slice(6);
      state.conv.provider_id = null;
    } else {
      await api(`/api/conversations/${state.conv.id}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider_id: v.slice(9) }),
      });
      state.conv.provider_id = v.slice(9);
    }
    if (live.active) sendLiveConfig();
  });

  $("#langSelect").addEventListener("change", (e) => {
    state.settings.language = e.target.value;
    saveSettings();
    renderVoiceOptions();
  });
  $("#toneSelect").addEventListener("change", (e) => { state.settings.tone = e.target.value; saveSettings(); });
  $("#voiceSelect").addEventListener("change", (e) => { state.settings.voice = e.target.value; saveSettings(); });
  $("#previewVoice").addEventListener("click", previewVoice);
  $("#speedRange").addEventListener("input", (e) => { state.settings.speed = Number(e.target.value); saveSettings(); });
  $("#speakCheck").addEventListener("change", (e) => { state.settings.speak = e.target.checked; saveSettings(); });
  $("#autoSendCheck").addEventListener("change", (e) => { state.settings.autoSend = e.target.checked; saveSettings(); });
  $("#proactiveCheck").addEventListener("change", (e) => { state.settings.proactive = e.target.checked; saveSettings(); });

  $("#addMemoryBtn").addEventListener("click", async () => {
    const inp = $("#memoryInput");
    const fact = inp.value.trim();
    if (!fact) return;
    await api("/api/memories", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fact }),
    });
    inp.value = "";
    loadMemories();
    toast("Memory saved");
  });
  $("#memoryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); $("#addMemoryBtn").click(); }
  });

  $("#presetSelect").addEventListener("change", (e) => {
    const p = PRESETS[e.target.value];
    $("#provName").value = p.name;
    $("#provBase").value = p.base;
    $("#provModel").value = p.model;
  });
  $("#addProvider").addEventListener("click", async () => {
    const body = {
      name: $("#provName").value.trim(),
      base_url: $("#provBase").value.trim(),
      model: $("#provModel").value.trim(),
      api_key: $("#provKey").value.trim(),
    };
    if (!body.name || !body.base_url || !body.model || !body.api_key) {
      alert("Fill in name, base URL, model and API key.");
      return;
    }
    await api("/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    $("#provKey").value = "";
    await loadProviders();
    renderModelSelect();
  });

  // Global keyboard shortcuts (Cmd/Ctrl+K search, Escape close live/dialog)
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      $("#sidebar").classList.add("open");
      $("#convSearch").focus();
    } else if (e.key === "Escape") {
      if (live.active) stopLiveCall();
    }
  });

  syncChips();
  $$(".mode-pill").forEach((b) => b.classList.toggle("on", b.dataset.mode === (state.settings.mode || "companion")));
  $("#modeHint").textContent = MODE_HINTS[state.settings.mode || "companion"] || "";
  applyModeVisual(state.settings.mode || "companion");
  autoGrow();
}


/* ---------------------------------------------------------------- modes */

const MODE_HINTS = {
  companion: "Everyday friend: warm, quick, a little playful.",
  podcast: "Two hosts, one topic. Use Podcast studio for a full episode.",
  sleep: "Slow, quiet, no questions. Good for winding down.",
  auto: "Mia picks from your words and the time of day.",
};

function setMode(mode) {
  state.settings.mode = mode;
  saveSettings();
  $$(".mode-pill").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("#modeHint").textContent = MODE_HINTS[mode] || "";
  applyModeVisual(mode);
  toast(`Mode: ${mode[0].toUpperCase()}${mode.slice(1)}`);
  if (mode === "sleep" && state.settings.tone !== "sleep") {
    state.settings.tone = "sleep";
    saveSettings();
  } else if (mode === "companion" && state.settings.tone === "sleep") {
    state.settings.tone = "warm";
    saveSettings();
  }
  if (live.active) sendLiveConfig();
}

function applyModeVisual(mode) {
  document.body.classList.toggle("mode-sleep", mode === "sleep");
  const stage = $("#liveStage");
  if (stage) stage.dataset.mode = mode || "companion";
}

/* -------------------------------------------------------------- podcast */

async function loadCasts() {
  const sel = $("#podcastCast");
  if (!sel) return;
  try {
    const d = await api("/api/casts");
    const casts = (d && d.casts) || {};
    const cur = sel.value || localStorage.getItem("mia.podcast.cast") || "";
    sel.innerHTML = Object.entries(casts)
      .map(([id, c]) => {
        const names = (c.hosts || []).map((h) => h.name).join(", ");
        return `<option value="${escapeHtml(id)}">${escapeHtml(c.label)}${names ? " · " + escapeHtml(names) : ""}</option>`;
      })
      .join("");
    if (casts[cur]) sel.value = cur;
  } catch {}
}

async function loadRecentPodcasts() {
  const box = $("#podcastRecent");
  const list = $("#podcastRecentList");
  if (!box || !list) return;
  try {
    const d = await api("/api/podcasts?limit=8");
    const eps = (d && d.episodes) || [];
    box.hidden = !eps.length;
    list.innerHTML = eps
      .map((e) => `<button class="recent-ep" data-url="${escapeHtml(e.audio_url)}" data-id="${escapeHtml(e.id)}">
        <b>${escapeHtml(e.topic || "episode")}</b>
        <span>${escapeHtml(e.cast_label || "")} · ${Math.round((e.bytes || 0) / 48000)}s</span></button>`)
      .join("");
    list.querySelectorAll(".recent-ep").forEach((btn) =>
      btn.addEventListener("click", () => openRecentEpisode(btn.dataset.url, btn.dataset.id)));
  } catch {}
}

async function openRecentEpisode(url, id) {
  $("#podcastPlayer").hidden = false;
  const audio = $("#podcastAudio");
  audio.src = url;
  drawPodcastWave(url);
  try {
    const m = await api(`/api/podcast/${id}`);
    $("#podcastScript").innerHTML = (m.turns || [])
      .map((t) => `<div class="podcast-turn"><b>${escapeHtml(t.speaker)}</b>${escapeHtml(t.text)}</div>`)
      .join("");
    $("#podcastStatus").textContent = `${m.cast_label || ""} · ${(m.turns || []).length} turns`;
  } catch {}
  audio.play().catch(() => {});
}

async function openPodcast() {
  $("#podcastDialog").showModal();
  await Promise.all([loadCasts(), loadRecentPodcasts()]);
  const selA = $("#podcastVoiceA");
  const selB = $("#podcastVoiceB");
  if (!selA.options.length) {
    try {
      const v = await api("/api/voices");
      const list = [...(v.en || []), ...(v.da || []), ...(v.custom || [])];
      const opts = list.map((x) => `<option value="${x.id}">${escapeHtml(x.label || x.name || x.id)}</option>`).join("");
      selA.innerHTML = opts; selB.innerHTML = opts;
      selA.value = "sesame_turbo";
      selB.value = "pocket_marius";
    } catch {}
  }
  $("#modeHint").textContent = MODE_HINTS.podcast;
}

async function generatePodcast() {
  const topic = $("#podcastTopic").value.trim() || "why local AI finally feels fast";
  const btn = $("#makePodcast");
  const status = $("#podcastStatus");
  btn.disabled = true;
  status.textContent = "Writing the episode\u2026";
  try {
    const r = await fetch("/api/podcast", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topic,
        style: $("#podcastStyle").value,
        cast: (localStorage.setItem("mia.podcast.cast", $("#podcastCast").value) || $("#podcastCast").value),
        voice_a: $("#podcastVoiceA").value,
        voice_b: $("#podcastVoiceB").value,
      }),
    });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const data = await r.json();
    const audio = $("#podcastAudio");
    audio.src = data.audio_url;
    $("#podcastPlayer").hidden = false;
    drawPodcastWave(data.audio_url);
    $("#podcastScript").innerHTML = data.turns
      .map((t) => `<div class="podcast-turn"><b>${escapeHtml(t.speaker)}</b>${escapeHtml(t.text)}</div>`)
      .join("");
    status.textContent = `${data.cast_label || "Two hosts"} - ${data.turns.length} turns - ${Math.round(data.bytes / 48000)}s of audio`;
    audio.play().catch(() => {});
    loadRecentPodcasts();
    toast("Episode ready");
  } catch (e) {
    status.textContent = `Failed: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

function syncChips() {
  const chip = $("#speakToggle");
  chip.classList.toggle("on", state.settings.speak);
  chip.textContent = state.settings.speak ? "voice on" : "voice off";
  $$(".persona-pill").forEach((b) => b.classList.toggle("on", b.dataset.tone === state.settings.tone));
  updateAmbienceChip();
}

function closeSidebar() {
  $("#sidebar").classList.remove("open");
  $("#backdrop").classList.remove("show");
}

function autoGrow() {
  const el = $("#input");
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 140) + "px";
}

function updateSend() {
  const btn = $("#sendBtn");
  const streaming = state.streaming;
  btn.disabled = !streaming && !$("#input").value.trim();
  btn.classList.toggle("stop", streaming);
  btn.innerHTML = streaming
    ? '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>'
    : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>';
}

boot();
