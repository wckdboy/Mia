/* MedVoice PWA - voice-first chat */
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const PRESETS = {
  abliteration: { name: "Abliteration", base: "https://api.abliteration.ai/v1", model: "abliterated-model" },
  deepseek: { name: "DeepSeek", base: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  custom: { name: "", base: "", model: "" },
};

const EN_VOICES = [
  ["af_heart", "Heart · warm female"],
  ["af_bella", "Bella · expressive female"],
  ["af_nicole", "Nicole · calm female"],
  ["am_michael", "Michael · male"],
  ["am_adam", "Adam · male"],
  ["bf_emma", "Emma · British female"],
  ["sesame", "Sesame · conversational (slower)"],
];
const DA_VOICES = [
  ["da_natural", "Danish · natural (slower)"],
  ["da_fast", "Danish · fast"],
];

const ABBREV = /(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e|fx|bl|ca|kl)\.$/i;

const state = {
  convs: [],
  conv: null,
  providers: [],
  localModels: [],
  streaming: false,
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
  audioUnlocked: false,
  settings: loadSettings(),
};

function loadSettings() {
  const deviceLang = (navigator.language || "en").toLowerCase().startsWith("da") ? "da" : "en";
  const defaults = { voice: "af_heart", speed: 1, speak: true, autoSend: true, callMode: false, continuity: false, language: deviceLang, tone: "warm", ambience: "off", ambienceVol: 0.12 };
  try {
    return Object.assign(defaults, JSON.parse(localStorage.getItem("medvoice.settings") || "{}"));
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

async function boot() {
  bindUI();
  checkHealth();
  await Promise.all([loadProviders(), loadConversations(), loadModels()]);
  renderModelSelect();
  if (state.convs.length) await openConversation(state.convs[0].id);
  else await newConversation();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
}

async function checkHealth() {
  try {
    const h = await api("/api/health");
    const ready = h.models && h.models.medgemma && h.models.asr && h.models.tts;
    $("#statusDot").className = "dot " + (ready ? "ok" : "bad");
    $("#statusText").textContent = ready
      ? `local models ready · ${h.active_memory_gb} GB`
      : "loading models…";
    $("#aboutStatus").textContent = ready
      ? `MLX active memory: ${h.active_memory_gb} GB`
      : "Models still loading…";
    if (!ready) setTimeout(checkHealth, 3000);
  } catch {
    $("#statusDot").className = "dot bad";
    $("#statusText").textContent = "server unreachable";
    setTimeout(checkHealth, 4000);
  }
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
    el.className = "conv" + (state.conv && state.conv.id === c.id ? " active" : "");
    el.innerHTML = `<span>${escapeHtml(c.title)}</span>
      <button class="del" title="Delete conversation" aria-label="Delete conversation">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
      </button>`;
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
  return sel.value || "local:medgemma-27b-4bit";
}

async function newConversation() {
  const v = currentModelValue();
  const body = {
    voice: state.settings.voice,
    provider_id: v.startsWith("provider:") ? v.slice(9) : null,
    model: v.startsWith("local:") ? v.slice(6) : null,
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
  state.conv = await api(`/api/conversations/${id}`);
  $("#providerSelect").value = state.conv.provider_id
    ? `provider:${state.conv.provider_id}`
    : `local:${state.conv.model || "medgemma-27b-4bit"}`;
  renderMessages();
  renderConvList();
  closeSidebar();
}

/* -------------------------------------------------------------- messages */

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

function renderMessages() {
  const box = $("#messages");
  box.innerHTML = "";
  const msgs = (state.conv && state.conv.messages) || [];
  $("#empty").style.display = msgs.length ? "none" : "";
  for (const m of msgs) {
    if (m.role === "user") addMessage("user", m.content);
    else {
      const el = addMessage("assistant", m.content);
      addMeta(el, m.content);
    }
  }
  scrollBottom(true);
}

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (role === "assistant") {
    el.innerHTML = `<div class="avatar">M</div><div class="body"><div class="text"></div></div>`;
  } else {
    el.innerHTML = `<div class="body"><div class="text"></div></div>`;
  }
  el.querySelector(".text").textContent = text;
  $("#messages").appendChild(el);
  $("#empty").style.display = "none";
  scrollBottom();
  return el;
}

function addMeta(el, text, stats) {
  const meta = document.createElement("div");
  meta.className = "meta";
  const timing = stats ? `<span class="timing">${stats.ttft.toFixed(2)}s first · ${stats.total.toFixed(1)}s total</span>` : "";
  meta.innerHTML = `<button class="replay" title="Play again">
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 11v-1a8 8 0 1 1 2.3 5.6"/><path d="M3 4v7h7"/></svg> replay</button>
      <button class="copy" title="Copy text">copy</button>
      ${stats ? '<button class="regen" title="Regenerate">again</button>' : ""}${timing}`;
  meta.querySelector(".replay").addEventListener("click", () => replay(el, text));
  meta.querySelector(".regen")?.addEventListener("click", () => {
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

/* ---------------------------------------------------------------- chat */

async function send(opts = {}) {
  const continuation = !!opts.continuation;
  const regenerate = !!opts.regenerate;
  const isUserTurn = !continuation && !regenerate;
  const input = $("#input");
  const text = isUserTurn ? input.value.trim() : "";
  if (state.streaming) return;
  if (isUserTurn && !text) return;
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
  bubble._audio = [];
  let full = "";
  let started = false;
  state.abort = new AbortController();

  try {
    await streamChat(state.conv.id, text, continuation, regenerate, state.abort.signal, (ev) => {
      if (ev.type === "delta") {
        if (!started) { started = true; textEl.textContent = ""; ttftMs = performance.now() - t0; }
        full += ev.text;
        textEl.textContent = full;
        scrollBottom();
        bufferForSpeech(ev.text, bubble);
      } else if (ev.type === "status") {
        const st = document.createElement("div");
        st.className = "tool-status";
        st.textContent = "🔎 " + ev.label + "…";
        bubble.querySelector(".body").insertBefore(st, textEl);
        scrollBottom();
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
  addMeta(bubble, full, { ttft: ttftMs / 1000, total: (performance.now() - t0) / 1000 });
  state.streaming = false;
  updateSend();
  const conv = state.convs.find((x) => x.id === convId);
  if (state.conv && state.conv.id === convId) {
    if (isUserTurn) state.conv.messages.push({ role: "user", content: text });
    state.conv.messages.push({ role: "assistant", content: full });
  }
  if (conv && conv.title === "New chat" && text) { conv.title = text.slice(0, 60); renderConvList(); }
  if (!state.playing && !state.audioQueue.length) maybeListen();
}

async function streamChat(convId, text, continuation, regenerate, signal, onEvent) {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({ conversation_id: convId, text, continuation, regenerate, tone: state.settings.tone }),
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

function splitSpeech(buffer) {
  // Return [complete, rest]. Avoids splitting after abbreviations.
  const re = /[.!?](?=\s+[A-ZÆØÅ0-9"'(\[]|\s*$)/g;
  let m, end = 0;
  while ((m = re.exec(buffer))) {
    const upto = buffer.slice(0, m.index + 1);
    const last = upto.match(/(\S+)$/);
    if (last && ABBREV.test(upto)) continue;
    end = m.index + 1;
    break;
  }
  return end ? [buffer.slice(0, end), buffer.slice(end)] : [null, buffer];
}

function bufferForSpeech(delta, bubble) {
  if (!state.settings.speak) return;
  state.speakBuffer += delta;
  const [sentence, rest] = splitSpeech(state.speakBuffer);
  if (sentence) {
    state.speakBuffer = rest;
    if (sentence.trim().length > 3) enqueueTTS(sentence.trim(), bubble);
  }
  if (state.speakBuffer.length > 220) {
    const cut = state.speakBuffer.lastIndexOf(" ");
    if (cut > 60) {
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
  return t
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\[(.*?)\]\([^)]*\)/g, "$1")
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
    maybeListen();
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
  if (el._audio && el._audio.length) el._audio.forEach((u) => enqueueAudio(u));
  else enqueueTTS(text, el);
}

function maybeListen() {
  if (!state.settings.callMode && !state.settings.continuity) return;
  if (state.recording || state.streaming || state.ttsBusy || state.ttsQueue.length || state.audioQueue.length) return;
  clearTimeout(state.listenTimer);
  state.listenTimer = setTimeout(() => {
    if ((state.settings.callMode || state.settings.continuity) && !state.recording && !state.playing) toggleRecording();
  }, 350);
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

/* ------------------------------------------------------------- speech in */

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
  const types = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm", "audio/ogg"];
  const mime = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  state.recChunks = [];
  rec.ondataavailable = (e) => { if (e.data && e.data.size) state.recChunks.push(e.data); };
  rec.onstop = async () => {
    cleanupRecording();
    const continuation = state.pendingContinuation;
    state.pendingContinuation = false;
    if (continuation) {
      if (state.settings.continuity) send({ continuation: true });
      return;
    }
    const blob = new Blob(state.recChunks, { type: rec.mimeType || "audio/webm" });
    if (blob.size < 1200) return;
    setHint("transcribing…");
    try {
      const fd = new FormData();
      const ext = (rec.mimeType || "").includes("mp4") ? "m4a" : "webm";
      fd.append("file", blob, `voice.${ext}`);
      fd.append("language", state.settings.language);
      const r = await fetch("/api/stt", { method: "POST", body: fd });
      const j = await r.json();
      if (j.language) state.turnLang = j.language;
      if (j.text) {
        $("#input").value = j.text;
        autoGrow();
        updateSend();
        if (state.settings.autoSend) send();
      } else setHint("nothing heard · try again");
    } catch {
      setHint("transcription failed");
    }
  };
  rec.start();
  state.recording = rec;
  state.recStream = stream;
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
    if (rms > 0.035) { spoke = true; silenceSince = 0; }
    else if (spoke) {
      if (!silenceSince) silenceSince = now;
      else if (now - silenceSince > 700) { rec.stop(); return; }
    }
    if (!spoke && state.settings.continuity && now - started > 9000) {
      state.pendingContinuation = true;
      rec.stop();
      return;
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

function stopRecording() {
  if (state.recording && state.recording.state !== "inactive") state.recording.stop();
}

function cleanupRecording() {
  state.recording = null;
  cancelAnimationFrame(state.vadRaf);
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
  else setHint("tap mic to talk · replies spoken");
}

function setHint(text) { $("#hint").textContent = text; }

/* ------------------------------------------------------------ providers */

async function loadProviders() {
  state.providers = await api("/api/providers");
  renderProviders();
}

async function loadModels() {
  state.localModels = (await api("/api/models")).filter((m) => m.available);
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

/* ------------------------------------------------------------- settings */

function openSettings() {
  $("#voiceSelect").value = state.settings.voice;
  $("#speedRange").value = state.settings.speed;
  $("#speakCheck").checked = state.settings.speak;
  $("#autoSendCheck").checked = state.settings.autoSend;
  $("#langSelect").value = state.settings.language;
  $("#toneSelect").value = state.settings.tone;
  renderVoiceOptions();
  renderProviders();
  $("#settingsDialog").showModal();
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

function renderVoiceOptions() {
  const sel = $("#voiceSelect");
  const voices = state.settings.language === "da" ? DA_VOICES : EN_VOICES;
  sel.innerHTML = voices.map(([id, label]) => `<option value="${id}">${escapeHtml(label)}</option>`).join("");
  if (voices.some(([id]) => id === state.settings.voice)) sel.value = state.settings.voice;
  else { state.settings.voice = voices[0][0]; sel.value = voices[0][0]; }
}

async function previewVoice() {
  audioUnlock();
  const sample = state.settings.language === "da"
    ? "Hej! Jeg er Mia. Hvordan kan jeg hjælpe dig i dag?"
    : "Hi, I'm Mia. How can I help you today?";
  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: sample, voice: state.settings.voice, speed: Number(state.settings.speed), language: state.settings.language }),
  });
  if (!res.ok) return;
  enqueueAudio(URL.createObjectURL(await res.blob()));
}

/* ------------------------------------------------------------- ambience */

const AMBIENCE_LABELS = {
  off: "&#127769; ambience off",
  rain: "&#127783; rain",
  fire: "&#128293; fireplace",
  brushing: "&#129718; brushing",
  tapping: "&#128070; tapping",
};
const amb = { ctx: null, master: null, nodes: [], timers: [] };

function updateAmbienceChip() {
  const chip = $("#ambienceToggle");
  chip.innerHTML = AMBIENCE_LABELS[state.settings.ambience] || AMBIENCE_LABELS.off;
  chip.classList.toggle("on", state.settings.ambience !== "off");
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
  let out = master;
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
  $("#convSearch").addEventListener("input", (e) => {
    clearTimeout(state.searchTimer);
    const q = e.target.value.trim();
    if (q.length < 2) { $("#searchResults").innerHTML = ""; return; }
    state.searchTimer = setTimeout(async () => {
      try { renderSearchResults(await api("/api/search?q=" + encodeURIComponent(q))); } catch {}
    }, 250);
  });
  $("#exportBtn").addEventListener("click", exportConversation);
  $("#micBtn").addEventListener("click", toggleRecording);
  $("#sendBtn").addEventListener("click", () => {
    if (state.streaming) { if (state.abort) state.abort.abort(); return; }
    send();
  });
  $("#input").addEventListener("input", () => { autoGrow(); updateSend(); });
  $("#input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $$(".suggestion").forEach((b) => b.addEventListener("click", () => {
    audioUnlock();
    $("#input").value = b.textContent;
    updateSend();
    send();
  }));
  $("#speakToggle").addEventListener("click", () => {
    state.settings.speak = !state.settings.speak;
    saveSettings();
  });
  $("#callToggle").addEventListener("click", () => {
    state.settings.callMode = !state.settings.callMode;
    saveSettings();
    if (state.settings.callMode && !state.streaming && !state.playing) {
      send({ continuation: true });  // Mia opens the call, then listens
    }
  });
  $("#continuityToggle").addEventListener("click", () => {
    state.settings.continuity = !state.settings.continuity;
    if (state.settings.continuity) state.settings.callMode = true;
    saveSettings();
    if (state.settings.continuity && !state.recording && !state.streaming && !state.playing) toggleRecording();
  });
  $("#ambienceToggle").addEventListener("click", () => {
    const order = ["off", "rain", "fire", "brushing", "tapping"];
    const next = order[(order.indexOf(state.settings.ambience) + 1) % order.length];
    state.settings.ambience = next;
    saveSettings();
    startAmbience(next);
  });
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
  syncChips();
  autoGrow();
}

function syncChips() {
  const chip = $("#speakToggle");
  chip.classList.toggle("on", state.settings.speak);
  chip.innerHTML = state.settings.speak ? "&#128266; voice replies" : "&#128263; voice off";
  $("#callToggle").classList.toggle("on", state.settings.callMode);
  $("#continuityToggle").classList.toggle("on", state.settings.continuity);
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
