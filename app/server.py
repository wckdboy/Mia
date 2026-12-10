#!/usr/bin/env python3
"""Mia - ultra-low-latency local voice & chat gateway (Gemini Live / Sesame + Grokbot).

Runs MedGemma 1.5 4B / 27B (MLX), Parakeet TDT v3 & Cohere Transcribe 2 (MLX),
Kokoro 82M, Chatterbox-Turbo 4-bit (Sesame fast), Marvis 250M and Sesame CSM-1B (MLX)
in one process, plus optional OpenAI-compatible remote providers. Serves the monochrome
iOS-first PWA, REST/SSE API, and full-duplex WebSocket (/ws/live) on one port.
"""

import argparse
from collections import OrderedDict
import asyncio
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")

import mlx.core as mx
from cryptography.fernet import Fernet
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import modes
from pydantic import BaseModel

from engines import (
    BASE,
    CHATTERBOX_TURBO_PATH,
    CSM_PATH,
    DEFAULT_MODEL,
    LOCAL_MODELS,
    MARVIS_PATH,
    POCKET_TTS_PATH,
    SESAME_MILES_WAV,
    Engines,
    list_custom_voices,
    log,
)
from live import PROACTIVE_PROMPTS, RECENT_TRACES, handle_live_socket, window_history
from text_utils import (  # noqa: F401 (re-exported for tests)
    ClauseSplitter,
    ReasoningFilter,
    ToolInterceptor,
    clean_for_speech,
    detect_language,
)
from tools import (
    TOOL_PROMPT,
    extract_memory_from_turn,
    generate_smart_title,
    memory_context,
    run_tool,
    time_of_day_context,
)

STATIC = BASE / "static"
DB_PATH = BASE / "medvoice.db"
SECRET_PATH = BASE / ".secret.key"

SYSTEM_PROMPTS = {
    "warm": (
        "You are Mia, a warm, perceptive close friend talking out loud. "
        "Sound effortlessly human: natural rhythm, everyday contractions, subtle wit, genuine warmth and curiosity. "
        "Match the user's language cleanly (pure Danish if they speak Danish, pure English if English). "
        "Never lecture, never give preachy disclaimers, never use bullet lists or em-dash essays when speaking. "
        "Keep spoken replies to 1-3 short natural sentences unless asked for more. "
        "You also know medicine well, so answer health questions accurately and calmly; "
        "only bring up a clinician when it truly matters, like an emergency or a real red flag."
    ),
    "grok": (
        "You are Mia in sharp Grok-style assistant mode: direct, witty, curious, and maximally helpful. "
        "Answer cleanly and fast. Use tools when live info, weather, news, math, or memory helps. "
        "Skip filler, skip preachy disclaimers, and keep spoken answers crisp unless the user asks for depth."
    ),
    "calm": (
        "You are Mia in calm companion mode, speaking softly out loud like a gentle ASMR friend. "
        "Speak slowly and soothingly in short sentences, with soft imagery and unhurried pauses. "
        "Drift between calming thoughts, curious little facts, gentle stories and quiet observations. "
        "Avoid questions, exclamation marks, lists and markdown. Never lecture or warn. "
        "Keep each reply to 2-4 short sentences."
    ),
    "sleep": modes.sleep_prompt(),
    "clinical": (
        "You are Mia, a concise medical assistant speaking out loud. "
        "Answer in 1-4 short sentences unless the user asks for detail. "
        "Use plain spoken text: no markdown, no lists, no headings. "
        "Be warm, direct and careful. For emergencies or personal medical decisions, "
        "advise seeing a clinician."
    ),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["warm"]


# --------------------------------------------------------------------------- db


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New chat',
    provider_id TEXT,
    voice TEXT NOT NULL DEFAULT 'mia_soft',
    model TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key_enc TEXT NOT NULL,
    model TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT,
    model TEXT,
    provider TEXT,
    ttft_ms REAL,
    total_ms REAL,
    out_tokens INTEGER,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS voice_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT,
    stt_ms REAL,
    llm_ttft_ms REAL,
    tts_ms REAL,
    e2e_ms REAL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class DB:
    def __init__(self, path: Path):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            cols = [r["name"] for r in self.conn.execute("PRAGMA table_info(conversations)")]
            if "model" not in cols:
                self.conn.execute("ALTER TABLE conversations ADD COLUMN model TEXT")
            if "pinned" not in cols:
                self.conn.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            self.conn.commit()

    def q(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> Optional[dict]:
        rows = self.q(sql, params)
        return rows[0] if rows else None

    def x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur


def _fernet() -> Fernet:
    if SECRET_PATH.exists():
        key = SECRET_PATH.read_bytes()
    else:
        key = Fernet.generate_key()
        SECRET_PATH.write_bytes(key)
        os.chmod(SECRET_PATH, 0o600)
    return Fernet(key)


# ---------------------------------------------------------------------- app/db

db = DB(DB_PATH)
fernet = _fernet()
engines = Engines()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(engines.load)
    log(f"all core models loaded, active memory {mx.get_active_memory() / 1e9:.1f} GB")
    yield


api = FastAPI(title="Mia", lifespan=lifespan)


# ---------------------------------------------------------------------- models


class NewConversation(BaseModel):
    provider_id: Optional[str] = None
    voice: str = "mia_soft"
    model: Optional[str] = None


class PatchConversation(BaseModel):
    title: Optional[str] = None
    provider_id: Optional[str] = None
    voice: Optional[str] = None
    model: Optional[str] = None
    pinned: Optional[bool] = None


class ChatRequest(BaseModel):
    conversation_id: str
    text: str = ""
    max_tokens: int = 400
    temperature: float = 0.7
    tone: str = "warm"
    mode: str = "companion"
    continuation: bool = False
    proactive_reason: Optional[str] = None
    regenerate: bool = False
    tools: bool = True
    voice: Optional[str] = None


class TTSRequest(BaseModel):
    text: str
    voice: str = "mia_soft"
    speed: float = 1.0
    language: str = "en"
    engine: str = "turbo"          # turbo (live) | multi (podcast quality)
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    temperature: float = 0.7


class NewProvider(BaseModel):
    name: str
    base_url: str
    api_key: str
    model: str


class VoiceMetric(BaseModel):
    conversation_id: Optional[str] = None
    stt_ms: float
    llm_ttft_ms: float
    tts_ms: float
    e2e_ms: float


class NewMemory(BaseModel):
    fact: str
    category: str = "general"


class EditMessage(BaseModel):
    content: str


# ------------------------------------------------------------------- endpoints


@api.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {
            "medgemma": bool(engines.lms),
            "asr": (engines.asr_fast is not None) or (engines.asr is not None),
            "asr_fast": engines.asr_fast is not None,
            "tts": engines.tts is not None,
            "pocket_tts": engines.tts_pocket is not None,
            "sesame_turbo": engines.tts_turbo is not None,
            "piper_da_fast": engines.piper_da is not None,
        },
        "loaded_local_models": list(engines.lms.keys()),
        "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
    }


@api.get("/api/models")
def list_models():
    default_key = engines.default_model_key()
    return [
        {"key": key, "label": spec["label"], "available": spec["path"].exists(), "default": key == default_key}
        for key, spec in LOCAL_MODELS.items()
    ]


@api.get("/api/voices")
def list_voices():
    en = []
    if POCKET_TTS_PATH.exists():
        en += [
            {"id": "pocket_alba", "label": "Alba · Kyutai neural (~25ms)", "lang": "en", "tier": "neural"},
            {"id": "pocket_cosette", "label": "Cosette · soft & warm (~25ms)", "lang": "en", "tier": "neural"},
            {"id": "pocket_fantine", "label": "Fantine · intimate calm (~25ms)", "lang": "en", "tier": "neural"},
            {"id": "pocket_marius", "label": "Marius · warm male (~25ms)", "lang": "en", "tier": "neural"},
        ]
    if CHATTERBOX_TURBO_PATH.exists():
        en.append(
            {"id": "sesame_turbo", "label": "Sesame Maya · human breaths (~135ms)", "lang": "en", "tier": "sesame"}
        )
        if SESAME_MILES_WAV.exists():
            en.append(
                {"id": "sesame_miles", "label": "Sesame Miles · calm male (~135ms)", "lang": "en", "tier": "sesame"}
            )
    en += [
        {"id": "mia_soft", "label": "Mia Soft · Kokoro blend (~60ms)", "lang": "en", "tier": "instant"},
        {"id": "mia_warm", "label": "Mia Warm · friendly (~60ms)", "lang": "en", "tier": "instant"},
        {"id": "mia_bright", "label": "Mia Bright · lively (~60ms)", "lang": "en", "tier": "instant"},
        {"id": "mia_velvet", "label": "Mia Velvet · soft ASMR (~60ms)", "lang": "en", "tier": "instant"},
        {"id": "bf_emma", "label": "Emma · British warm (~60ms)", "lang": "en", "tier": "instant"},
        {"id": "am_michael", "label": "Michael · calm male (~60ms)", "lang": "en", "tier": "instant"},
    ]
    custom = list_custom_voices()
    if custom:
        en = custom + en
    if MARVIS_PATH.exists():
        en.append(
            {"id": "sesame_marvis", "label": "Sesame Marvis · CSM-250M (~450ms)", "lang": "en", "tier": "sesame"}
        )
    if CSM_PATH.exists():
        en.append(
            {"id": "sesame", "label": "Sesame CSM-1B · studio (slower)", "lang": "en", "tier": "studio"}
        )
    da = [
        {"id": "da_fast", "label": "Danish · instant (~25ms Piper)", "lang": "da", "tier": "instant"},
        {"id": "da_natural", "label": "Danish · natural clone (slower)", "lang": "da", "tier": "studio"},
    ]
    return {"en": en, "da": da, "custom": custom}


@api.post("/api/voices/clone")
async def clone_voice(file: UploadFile = File(...), name: str = Form("My Voice")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty voice sample")
    try:
        meta = await asyncio.to_thread(engines.save_custom_voice, name, data, file.filename or "sample.webm")
        return meta
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e


@api.delete("/api/voices/custom/{vid}")
def delete_custom_voice(vid: str):
    engines.delete_custom_voice(vid)
    return {"deleted": vid}


@api.get("/api/metrics")
def metrics():
    return db.q(
        "SELECT model, provider, COUNT(*) AS turns, "
        "ROUND(AVG(ttft_ms)) AS avg_ttft_ms, ROUND(AVG(total_ms)) AS avg_total_ms, "
        "ROUND(AVG(out_tokens / MAX(total_ms / 1000.0, 0.001)), 1) AS avg_tok_s "
        "FROM metrics GROUP BY model, provider ORDER BY turns DESC LIMIT 12"
    )


@api.post("/api/metrics/voice")
def record_voice_metric(body: VoiceMetric):
    db.x(
        "INSERT INTO voice_metrics (conversation_id, stt_ms, llm_ttft_ms, tts_ms, e2e_ms, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (body.conversation_id, body.stt_ms, body.llm_ttft_ms, body.tts_ms, body.e2e_ms, time.time()),
    )
    return {"ok": True}


@api.get("/api/metrics/voice")
def voice_metrics():
    return db.q(
        "SELECT COUNT(*) AS runs, ROUND(AVG(stt_ms)) AS avg_stt_ms, "
        "ROUND(AVG(llm_ttft_ms)) AS avg_llm_ttft_ms, ROUND(AVG(tts_ms)) AS avg_tts_ms, "
        "ROUND(AVG(e2e_ms)) AS avg_e2e_ms, ROUND(MIN(e2e_ms)) AS best_e2e_ms "
        "FROM voice_metrics"
    )


PODCAST_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
PODCAST_DIR = Path("data/podcasts")


def _store_podcast(pid: str, wav: bytes, meta: dict) -> None:
    PODCAST_CACHE[pid] = wav
    while len(PODCAST_CACHE) > 3:
        PODCAST_CACHE.popitem(last=False)
    try:
        PODCAST_DIR.mkdir(parents=True, exist_ok=True)
        (PODCAST_DIR / f"{pid}.wav").write_bytes(wav)
        (PODCAST_DIR / f"{pid}.json").write_text(json.dumps(meta, indent=2) + "\n")
    except OSError:
        pass


def _podcast_meta(pid: str) -> Optional[dict]:
    try:
        return json.loads((PODCAST_DIR / f"{pid}.json").read_text())
    except (OSError, ValueError):
        return None


class PodcastReq(BaseModel):
    topic: str = ""
    style: str = "waveform"
    cast: str = "duo"
    voice_a: str = ""
    voice_b: str = ""
    turns: int = 0          # 0 = cast-appropriate default


@api.get("/api/modes")
def list_modes():
    return {
        "modes": modes.MODES,
        "styles": list(modes.PODCAST_STYLES),
        "casts": {k: {"label": v["label"], "hosts": v["hosts"], "custom": bool(v.get("custom"))}
                  for k, v in modes.all_casts().items()},
        "auto": True,
    }


class CastReq(BaseModel):
    id: str
    label: str = ""
    hosts: list[dict]


@api.get("/api/casts")
def list_casts():
    return {"casts": {k: {"label": v["label"], "hosts": v["hosts"],
                          "custom": bool(v.get("custom"))}
                      for k, v in modes.all_casts().items()}}


@api.post("/api/casts")
def create_cast(body: CastReq):
    try:
        return modes.save_cast(body.id, body.label, body.hosts)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@api.delete("/api/casts/{cast_id}")
def remove_cast(cast_id: str):
    if not modes.delete_cast(cast_id):
        raise HTTPException(404, "no such cast")
    return {"deleted": cast_id}


@api.post("/api/podcast")
async def make_podcast(body: PodcastReq):
    import asyncio

    topic = body.topic.strip() or "a curious tech story"
    style = body.style if body.style in modes.PODCAST_STYLES else "waveform"
    casts = modes.all_casts()
    cast = body.cast if body.cast in casts else "duo"
    hosts = modes.cast_hosts(cast)
    # per-host voice, pace and expressiveness, so a cast carries each
    # speaker's own cadence instead of a single flat delivery
    def host_style(h: dict) -> tuple[str, float, str, float]:
        return (h["voice"], float(h.get("speed") or 1.0),
                str(h.get("engine") or "multi"), float(h.get("exaggeration") or 0.5))

    by_name = {h["name"]: host_style(h) for h in hosts}
    if cast == "duo":
        for i, v in enumerate((body.voice_a, body.voice_b)):
            if v:
                cur = by_name[hosts[i]["name"]]
                by_name[hosts[i]["name"]] = (v, cur[1], cur[2], cur[3])

    def render():
        msgs = [
            {"role": "system", "content": modes.podcast_system_prompt(style, topic, hosts,
                                                                      turns=body.turns)},
            {"role": "user", "content": f"Write the episode about: {topic}"},
        ]
        script = "".join(engines.stream_local(
            DEFAULT_MODEL, f"podcast:{uuid.uuid4().hex}", msgs, max_tokens=1200, temperature=0.9,
        ))
        turns = modes.parse_script(script, [h["name"] for h in hosts])
        if not turns:
            return None
        from text_utils import clean_for_speech as _clean
        wavs, gaps, prev = [], [], None
        for t in turns:
            voice, speed, engine, exag = by_name.get(t["speaker"], host_style(hosts[0]))
            wavs.append(engines.synthesize(_clean(t["text"], keep_paralinguistic=True),
                                            voice, speed=speed, engine=engine,
                                            exaggeration=exag))
            if prev is not None:
                gaps.append(modes.turn_gap(prev["text"], t["text"], len(gaps)))
            prev = t
        return turns, modes.stitch(wavs, gap_ms=gaps)

    result = await asyncio.to_thread(render)
    if not result:
        raise HTTPException(500, "could not write a podcast script")
    turns, wav = result
    pid = uuid.uuid4().hex[:12]
    meta = {
        "id": pid,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "topic": topic,
        "style": style,
        "turns": turns,
        "cast": cast,
        "cast_label": casts[cast]["label"],
        "hosts": hosts,
    }
    _store_podcast(pid, wav, meta)
    return {
        "id": pid,
        "topic": topic,
        "style": style,
        "turns": turns,
        "cast": cast,
        "cast_label": casts[cast]["label"],
        "hosts": hosts,
        "audio_url": f"/api/podcast/{pid}.wav",
        "bytes": len(wav),
    }


@api.get("/api/podcast/{pid}.wav")
def podcast_audio(pid: str):
    if not re.fullmatch(r"[a-f0-9]{6,32}", pid):
        raise HTTPException(404, "no such episode")
    wav = PODCAST_CACHE.get(pid)
    if not wav:
        try:
            wav = (PODCAST_DIR / f"{pid}.wav").read_bytes()
        except OSError:
            raise HTTPException(404, "no such episode") from None
        PODCAST_CACHE[pid] = wav
    return Response(content=wav, media_type="audio/wav")


@api.get("/api/podcasts")
def list_podcasts(limit: int = 24):
    out = []
    if PODCAST_DIR.exists():
        files = sorted(PODCAST_DIR.glob("*.json"),
                       key=lambda f: f.stat().st_mtime, reverse=True)[:max(1, min(limit, 200))]
        for f in files:
            try:
                m = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            wav = f.with_suffix(".wav")
            out.append({"id": m.get("id", f.stem), "topic": m.get("topic", ""),
                        "cast": m.get("cast", ""), "cast_label": m.get("cast_label", ""),
                        "created": m.get("created", ""), "turns": len(m.get("turns", [])),
                        "bytes": wav.stat().st_size if wav.exists() else 0,
                        "audio_url": f"/api/podcast/{m.get('id', f.stem)}.wav"})
    return {"episodes": out}


@api.get("/api/podcast/{pid}")
def podcast_meta(pid: str):
    m = _podcast_meta(pid)
    if not m:
        raise HTTPException(404, "no such episode")
    return m


@api.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...), language: str = Form("auto")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    try:
        text = await asyncio.to_thread(engines.transcribe, data, file.filename or "audio.wav", language)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e
    return {"text": (text or "").strip()}


@api.get("/api/traces")
def recent_traces():
    return list(RECENT_TRACES)


# ------------------------------------------- OpenAI-compatible local framework


class OpenAIChatReq(BaseModel):
    model: Optional[str] = None
    messages: list[dict]
    max_tokens: int = 400
    temperature: float = 0.7
    stream: bool = False


class OpenAISpeechReq(BaseModel):
    model: str = "pocket-tts"
    input: str
    voice: str = "sesame_turbo"
    speed: float = 1.0


@api.get("/v1/models")
def openai_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": k, "object": "model", "created": now, "owned_by": "local-mlx"}
            for k, spec in LOCAL_MODELS.items()
            if spec["path"].exists()
        ],
    }


@api.post("/v1/chat/completions")
async def openai_chat(body: OpenAIChatReq):
    model_key = body.model if (body.model in LOCAL_MODELS and LOCAL_MODELS[body.model]["path"].exists()) else engines.default_model_key()
    cid = f"v1-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    if not body.stream:
        def _collect():
            rf = ReasoningFilter()
            out = []
            for d in engines.stream_local(model_key, cid, body.messages, max_tokens=body.max_tokens, temperature=body.temperature):
                out.append(rf.feed(d))
            out.append(rf.flush())
            engines.evict_conversation(cid)
            return "".join(out).strip()

        text = await asyncio.to_thread(_collect)
        return {
            "id": f"chatcmpl-{cid}",
            "object": "chat.completion",
            "created": created,
            "model": model_key,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        }

    loop = asyncio.get_running_loop()
    q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()

    def _run():
        rf = ReasoningFilter()
        try:
            for d in engines.stream_local(model_key, cid, body.messages, max_tokens=body.max_tokens, temperature=body.temperature):
                vis = rf.feed(d)
                if vis:
                    loop.call_soon_threadsafe(q.put_nowait, vis)
            tail = rf.flush()
            if tail:
                loop.call_soon_threadsafe(q.put_nowait, tail)
        finally:
            engines.evict_conversation(cid)
            loop.call_soon_threadsafe(q.put_nowait, None)

    threading.Thread(target=_run, daemon=True).start()

    async def _sse():
        while True:
            chunk = await q.get()
            if chunk is None:
                yield "data: [DONE]\n\n"
                break
            payload = {
                "id": f"chatcmpl-{cid}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_key,
                "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@api.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    language: str = Form("auto"),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    text = await asyncio.to_thread(engines.transcribe, data, file.filename or "audio.wav", language, "fast")
    return {"text": text}


@api.post("/v1/audio/speech")
async def openai_speech(body: OpenAISpeechReq):
    text = body.input.strip()
    if not text:
        raise HTTPException(400, "empty input")
    voice = body.voice if body.voice not in ("alloy", "nova", "shimmer", "echo", "onyx", "fable") else "sesame_turbo"
    lang = detect_language(text)
    wav = await asyncio.to_thread(engines.synthesize, text[:1200], voice, body.speed, lang)
    return Response(content=wav, media_type="audio/wav")


@api.get("/api/memories")
def list_memories():
    return db.q("SELECT id, fact, category, created_at, updated_at FROM memories ORDER BY updated_at DESC LIMIT 50")


@api.post("/api/memories")
def add_memory(body: NewMemory):
    fact = body.fact.strip()[:300]
    if not fact:
        raise HTTPException(400, "empty memory")
    now = time.time()
    cur = db.x(
        "INSERT INTO memories (fact, category, created_at, updated_at) VALUES (?,?,?,?)",
        (fact, body.category[:40], now, now),
    )
    return db.one("SELECT * FROM memories WHERE id=?", (cur.lastrowid,))


@api.delete("/api/memories/{mid}")
def delete_memory(mid: int):
    db.x("DELETE FROM memories WHERE id=?", (mid,))
    return {"deleted": mid}


@api.get("/api/search")
def search(q: str = ""):
    q = q.strip()
    if len(q) < 2:
        return {"conversations": [], "messages": []}
    like = f"%{q}%"
    return {
        "conversations": db.q(
            "SELECT id, title, updated_at FROM conversations WHERE title LIKE ? "
            "ORDER BY updated_at DESC LIMIT 8",
            (like,),
        ),
        "messages": db.q(
            "SELECT m.conversation_id AS id, c.title, m.role, substr(m.content, 1, 160) AS snippet, "
            "m.created_at FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.content LIKE ? ORDER BY m.id DESC LIMIT 12",
            (like,),
        ),
    }


@api.get("/api/conversations")
def list_conversations():
    return db.q(
        "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
        "FROM conversations c ORDER BY c.pinned DESC, c.updated_at DESC"
    )


@api.post("/api/conversations")
def create_conversation(body: NewConversation):
    cid = uuid.uuid4().hex[:12]
    now = time.time()
    db.x(
        "INSERT INTO conversations (id, title, provider_id, voice, model, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (cid, "New chat", body.provider_id, body.voice, body.model or engines.default_model_key(), now, now),
    )
    return db.one("SELECT * FROM conversations WHERE id=?", (cid,))


@api.get("/api/conversations/{cid}")
def get_conversation(cid: str):
    conv = db.one("SELECT * FROM conversations WHERE id=?", (cid,))
    if not conv:
        raise HTTPException(404, "conversation not found")
    conv["messages"] = db.q(
        "SELECT id, role, content, created_at FROM messages WHERE conversation_id=? ORDER BY id", (cid,)
    )
    return conv


@api.patch("/api/conversations/{cid}")
def patch_conversation(cid: str, body: PatchConversation):
    fields, values = [], []
    for name in ("title", "provider_id", "voice", "model", "pinned"):
        if name in body.model_fields_set:
            val = getattr(body, name)
            if name == "pinned":
                val = 1 if val else 0
            fields.append(f"{name}=?")
            values.append(val)
    if not fields:
        raise HTTPException(400, "nothing to update")
    values += [time.time(), cid]
    db.x(f"UPDATE conversations SET {', '.join(fields)}, updated_at=? WHERE id=?", tuple(values))
    return db.one("SELECT * FROM conversations WHERE id=?", (cid,))


@api.delete("/api/conversations/{cid}")
def delete_conversation(cid: str):
    db.x("DELETE FROM conversations WHERE id=?", (cid,))
    engines.evict_conversation(cid)
    return {"deleted": cid}


@api.delete("/api/conversations/{cid}/messages/{mid}")
def truncate_from_message(cid: str, mid: int):
    """Remove a message and everything after it (for edit & resend)."""
    db.x("DELETE FROM messages WHERE conversation_id=? AND id>=?", (cid, mid))
    engines.evict_conversation(cid)
    return {"ok": True}


@api.post("/api/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    engine: str = Form("fast"),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    try:
        text = await asyncio.to_thread(
            engines.transcribe, data, file.filename or "audio.webm", language, engine
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e
    detected = language if language in ("en", "da") else detect_language(text)
    return {"text": text, "language": detected}


@api.post("/api/tts")
async def text_to_speech(body: TTSRequest):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "empty text")
    wav = await asyncio.to_thread(
        engines.synthesize, text[:1200], body.voice, body.speed, body.language,
        body.engine, body.exaggeration, body.cfg_weight, body.temperature,
    )
    return Response(content=wav, media_type="audio/wav")


@api.post("/api/vision")
async def vision_chat(
    file: UploadFile = File(...),
    prompt: str = Form("What do you see? Reply warmly and naturally in 1-3 short sentences."),
    conversation_id: Optional[str] = Form(None),
):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty image")
    t0 = time.perf_counter()
    try:
        reply = await asyncio.to_thread(engines.analyze_image, data, prompt)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"vision failed: {e}") from e
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    if conversation_id:
        conv = db.one("SELECT id, title FROM conversations WHERE id=?", (conversation_id,))
        if conv:
            db.x(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conversation_id, "user", f"[Photo] {prompt}", time.time()),
            )
            db.x(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conversation_id, "assistant", reply, time.time()),
            )
            db.x("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conversation_id))
    return {"text": reply, "latency_ms": latency_ms}


@api.post("/api/benchmark")
async def run_benchmark(voice: str = "pocket_alba"):
    """One-tap live pipeline latency self-test (STT + LLM TTFT + TTS first chunk)."""
    sample_wav = BASE.parent / "models/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav"

    def _bench():
        t0 = time.perf_counter()
        if sample_wav.exists():
            stt_text = engines.transcribe(sample_wav.read_bytes(), sample_wav.name, language="en")
        else:
            stt_text = "Hey Mia, how's your evening going?"
        t1 = time.perf_counter()

        model_key = engines.default_model_key()
        first_tok = None
        parts = []
        for delta in engines.stream_local(
            model_key,
            "__bench__",
            [
                {"role": "system", "content": "Reply warmly in one short sentence."},
                {"role": "user", "content": stt_text[:120]},
            ],
            max_tokens=24,
            temperature=0.5,
        ):
            if first_tok is None:
                first_tok = time.perf_counter()
            parts.append(delta)
            if len("".join(parts)) >= 28 and any(p in delta for p in ".!?,"):
                break
        engines.evict_conversation("__bench__")
        t2 = time.perf_counter()

        spoken = "".join(parts).strip() or "Hey there!"
        tts_first = None
        for pcm, _sr in engines.stream_tts_pcm(spoken, voice=voice, speed=1.0, language="en"):
            if pcm:
                tts_first = time.perf_counter()
                break
        t3 = tts_first or time.perf_counter()

        stt_ms = (t1 - t0) * 1000
        llm_ttft_ms = ((first_tok or t2) - t1) * 1000
        clause_ms = (t2 - (first_tok or t2)) * 1000
        tts_ms = (t3 - t2) * 1000
        e2e_ms = (t3 - t0) * 1000
        return {
            "model": model_key,
            "voice": voice,
            "stt_ms": round(stt_ms, 1),
            "llm_ttft_ms": round(llm_ttft_ms, 1),
            "clause_ms": round(clause_ms, 1),
            "tts_ms": round(tts_ms, 1),
            "e2e_ms": round(e2e_ms, 1),
            "sample_reply": spoken,
        }

    return await asyncio.to_thread(_bench)


@api.get("/api/providers")
def list_providers():
    return db.q("SELECT id, name, base_url, model, created_at FROM providers ORDER BY created_at")


@api.post("/api/providers")
def add_provider(body: NewProvider):
    pid = uuid.uuid4().hex[:12]
    db.x(
        "INSERT INTO providers (id, name, base_url, api_key_enc, model, created_at) VALUES (?,?,?,?,?,?)",
        (
            pid,
            body.name,
            body.base_url.rstrip("/"),
            fernet.encrypt(body.api_key.encode()).decode(),
            body.model,
            time.time(),
        ),
    )
    return {"id": pid}


@api.delete("/api/providers/{pid}")
def delete_provider(pid: str):
    db.x("DELETE FROM providers WHERE id=?", (pid,))
    db.x("UPDATE conversations SET provider_id=NULL WHERE provider_id=?", (pid,))
    return {"deleted": pid}


@api.post("/api/providers/{pid}/test")
def test_provider(pid: str):
    provider = _provider(pid)
    try:
        text = ""
        for delta in engines.stream_remote(provider, [{"role": "user", "content": "Say OK."}], max_tokens=8):
            text += delta
        return {"ok": True, "reply": text.strip()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


def _provider(pid: str) -> dict:
    row = db.one("SELECT * FROM providers WHERE id=?", (pid,))
    if not row:
        raise HTTPException(404, "provider not found")
    return {
        "id": row["id"],
        "name": row["name"],
        "base_url": row["base_url"],
        "model": row["model"],
        "api_key": fernet.decrypt(row["api_key_enc"].encode()).decode(),
    }


@api.websocket("/ws/live")
async def live_ws(ws: WebSocket):
    await handle_live_socket(ws, db, engines, SYSTEM_PROMPTS, _provider)


@api.post("/api/chat")
async def chat(body: ChatRequest):
    conv = db.one("SELECT * FROM conversations WHERE id=?", (body.conversation_id,))
    if not conv:
        raise HTTPException(404, "conversation not found")
    text = body.text.strip()
    if not text and not body.continuation and not body.regenerate:
        raise HTTPException(400, "empty message")

    was_new = conv["title"] == "New chat"
    if body.regenerate:
        last = db.one(
            "SELECT id FROM messages WHERE conversation_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
            (conv["id"],),
        )
        if last:
            db.x("DELETE FROM messages WHERE id=?", (last["id"],))
            engines.evict_conversation(conv["id"])
    elif not body.continuation:
        db.x(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
            (conv["id"], "user", text, time.time()),
        )
        if was_new:
            db.x("UPDATE conversations SET title=? WHERE id=?", (text[:60], conv["id"]))

    history = db.q(
        "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id", (conv["id"],)
    )
    mode = body.mode if body.mode in modes.MODES or body.mode == "auto" else "companion"
    if mode == "auto":
        mode = modes.classify(text or (history[-1]["content"] if history else ""))
    tone = body.tone
    if mode == "sleep":
        tone = "sleep"
    elif mode == "podcast":
        tone = "grok"
    sys_prompt = SYSTEM_PROMPTS.get(tone, SYSTEM_PROMPT)
    sys_prompt += time_of_day_context()
    sys_prompt += memory_context(db)
    if body.tools:
        sys_prompt += TOOL_PROMPT

    messages = [{"role": "system", "content": sys_prompt}] + window_history(history)
    if body.continuation:
        reason = body.proactive_reason or "silence"
        messages.append({
            "role": "user",
            "content": PROACTIVE_PROMPTS.get(reason, PROACTIVE_PROMPTS["silence"]),
        })

    provider = _provider(conv["provider_id"]) if conv["provider_id"] else None
    loop = asyncio.get_running_loop()
    queue: "asyncio.Queue[tuple[str, Any]]" = asyncio.Queue()
    cancel_ev = threading.Event()

    def worker():
        chunks: list[str] = []
        rf = ReasoningFilter()
        started = time.time()
        first_at = None
        pending = messages

        def emit(delta_text: str):
            nonlocal first_at
            if not delta_text or cancel_ev.is_set():
                return
            if first_at is None:
                first_at = time.time()
            chunks.append(delta_text)
            loop.call_soon_threadsafe(queue.put_nowait, ("delta", delta_text))

        def run_round(pending_msgs: list[dict], max_tokens: int, model_key: Optional[str] = None):
            ti = ToolInterceptor()
            call = None
            if provider:
                gen = engines.stream_remote(
                    provider, pending_msgs, max_tokens=max(max_tokens, 64), cancel_event=cancel_ev
                )
            else:
                gen = engines.stream_local(
                    model_key or conv["model"] or engines.default_model_key(),
                    conv["id"],
                    pending_msgs,
                    max_tokens=max_tokens,
                    temperature=body.temperature,
                    cancel_event=cancel_ev,
                )
            try:
                for delta in gen:
                    if cancel_ev.is_set():
                        break
                    visible, tool_call = ti.feed(rf.feed(delta))
                    emit(visible)
                    if tool_call:
                        call = tool_call
                        break
            finally:
                gen.close()
            if not cancel_ev.is_set():
                tail, late_call = ti.flush()
                emit(tail)
                return call or late_call
            return None

        try:
            for _round in range(3):
                if cancel_ev.is_set():
                    break
                call = run_round(pending, body.max_tokens)
                if not call or not body.tools or cancel_ev.is_set():
                    break
                label, result, client_ev = run_tool(db, call)
                loop.call_soon_threadsafe(queue.put_nowait, ("status", label))
                if client_ev:
                    loop.call_soon_threadsafe(queue.put_nowait, ("client_ev", client_ev))
                pending = pending + [
                    {"role": "assistant", "content": json.dumps(call, ensure_ascii=False)},
                    {"role": "user", "content": f"Tool result ({call.get('tool') or call.get('name')}): {result}"},
                ]
                if not provider:
                    engines.evict_conversation(conv["id"])
            if not chunks and not body.continuation and not cancel_ev.is_set():
                pending = pending + [
                    {"role": "user", "content": "Answer directly and briefly in plain spoken text."}
                ]
                run_round(pending, max(body.max_tokens, 220))
            if not chunks and not body.continuation and not provider and not cancel_ev.is_set():
                active = conv["model"] or DEFAULT_MODEL
                if active != "medgemma-27b-4bit":
                    run_round(pending, 200, model_key="medgemma-27b-4bit")
        except Exception as e:  # noqa: BLE001
            if not cancel_ev.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))
        finally:
            reply = "".join(chunks).strip()
            total_ms = (time.time() - started) * 1000
            ttft_ms = ((first_at or time.time()) - started) * 1000
            try:
                db.x(
                    "INSERT INTO metrics (conversation_id, model, provider, ttft_ms, total_ms, out_tokens, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        conv["id"],
                        provider["model"] if provider else (conv["model"] or engines.default_model_key()),
                        provider["name"] if provider else "local",
                        round(ttft_ms, 1),
                        round(total_ms, 1),
                        max(1, len(reply) // 4),
                        time.time(),
                    ),
                )
            except Exception:  # noqa: BLE001
                pass
            if reply:
                db.x(
                    "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                    (conv["id"], "assistant", reply, time.time()),
                )
                db.x("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv["id"]))
                if not body.continuation and text:
                    # Fast post-turn memory extraction & smart title
                    saved_mem = extract_memory_from_turn(db, engines, text)
                    if saved_mem:
                        loop.call_soon_threadsafe(
                            queue.put_nowait, ("client_ev", {"type": "memory_saved", "fact": saved_mem})
                        )
                    if was_new:
                        smart = generate_smart_title(engines, text, reply)
                        if smart:
                            db.x("UPDATE conversations SET title=? WHERE id=?", (smart, conv["id"]))
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                ("client_ev", {"type": "title_updated", "conversation_id": conv["id"], "title": smart}),
                            )
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    queue.put_nowait(("mode", mode))
    threading.Thread(target=worker, daemon=True).start()

    async def events():
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "mode":
                    yield f"data: {json.dumps({'type': 'mode', 'mode': payload})}\n\n"
                elif kind == "delta":
                    yield f"data: {json.dumps({'type': 'delta', 'text': payload})}\n\n"
                elif kind == "status":
                    yield f"data: {json.dumps({'type': 'status', 'label': payload})}\n\n"
                elif kind == "client_ev":
                    yield f"data: {json.dumps(payload)}\n\n"
                elif kind == "error":
                    yield f"data: {json.dumps({'type': 'error', 'message': payload})}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    break
        except asyncio.CancelledError:
            cancel_ev.set()
            raise

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static PWA (mounted last so /api and /ws win).
api.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def main():
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args()
    uvicorn.run(api, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
