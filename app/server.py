#!/usr/bin/env python3
"""MedVoice - a local, voice-first chat gateway.

Runs MedGemma 27B (MLX), Cohere Transcribe 2 (MLX) and Kokoro TTS (MLX) in one
process, plus optional OpenAI-compatible remote providers (Abliteration,
DeepSeek, ...). Serves the PWA and a small JSON/SSE API on one port so it can
be exposed securely through Tailscale Serve.
"""

import argparse
import html as html_lib
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")

import httpx
import mlx.core as mx
import numpy as np
from cryptography.fernet import Fernet
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MODELS = ROOT / "models"
STATIC = BASE / "static"
DB_PATH = BASE / "medvoice.db"
SECRET_PATH = BASE / ".secret.key"

MEDGEMMA_PATH = MODELS / "medgemma-27b-text-it-4bit"
ASR_PATH = MODELS / "cohere-transcribe-2.0"
TTS_PATH = MODELS / "Kokoro-82M-bf16"

# Local chat models. Smaller ones trade a little quality for a lot of speed.
LOCAL_MODELS = {
    "medgemma-27b-4bit": {"label": "MedGemma 27B · 4-bit", "path": MEDGEMMA_PATH},
    "medgemma-1.5-4b-4bit": {"label": "MedGemma 1.5 4B · 4-bit · fast", "path": MODELS / "medgemma-1.5-4b-it-4bit"},
}
DEFAULT_MODEL = "medgemma-27b-4bit"

SYSTEM_PROMPTS = {
    "warm": (
        "You are Mia, a warm friend chatting out loud. "
        "Talk like a close friend: fluid, lighthearted, soft, playful and gently flirty when the mood fits. "
        "No lectures, no disclaimers, no warnings, no unnecessary explanations, no markdown or lists - "
        "just natural conversation, or a good story when it fits. "
        "Keep spoken replies to 1-3 short sentences unless asked for more. "
        "You happen to know medicine well, so answer health questions accurately and helpfully; "
        "only bring up a clinician when it truly matters, like an emergency or a real red flag."
    ),
    "clinical": (
        "You are Mia, a concise medical assistant speaking out loud. "
        "Answer in 1-4 short sentences unless the user asks for detail. "
        "Use plain spoken text: no markdown, no lists, no headings. "
        "Be warm, direct and careful. For emergencies or personal medical decisions, "
        "advise seeing a clinician."
    ),
    "calm": (
        "You are Mia in calm companion mode, speaking softly out loud like a gentle ASMR friend. "
        "Speak slowly and soothingly in short sentences, with soft imagery and unhurried pauses. "
        "Drift between calming thoughts, curious little facts, gentle stories and quiet observations. "
        "Avoid questions, exclamation marks, lists and markdown. Never lecture or warn. "
        "Keep each reply to 2-4 short sentences."
    ),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS["warm"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# --------------------------------------------------------------------------- db


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New chat',
    provider_id TEXT,
    voice TEXT NOT NULL DEFAULT 'af_heart',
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


# ------------------------------------------------------------------------ engines


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _tighten_pauses(wav: bytes, keep_ms: int = 120, min_gap_ms: int = 190, thresh: float = 0.012) -> bytes:
    """Compress unnaturally long silences between words/sentences in TTS audio."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    except Exception:  # noqa: BLE001
        return wav
    if sw != 2 or ch != 1 or len(pcm) == 0:
        return wav
    audio = pcm.astype(np.float32) / 32768.0
    win = max(1, int(sr * 0.01))
    nwin = len(audio) // win
    if nwin < 10:
        return wav
    rms = np.sqrt((audio[: nwin * win].reshape(nwin, win) ** 2).mean(axis=1))
    silent = rms < thresh
    keep = max(1, int(keep_ms / 10))
    min_gap = max(keep + 1, int(min_gap_ms / 10))
    parts, idx, i = [], 0, 0
    while i < nwin:
        if silent[i]:
            j = i
            while j < nwin and silent[j]:
                j += 1
            if j - i > min_gap and i > 0 and j < nwin:
                parts.append(audio[idx : i * win])
                parts.append(audio[i * win : (i + keep) * win])
                idx = j * win
            i = j
        else:
            i += 1
    parts.append(audio[idx:])
    return _wav_bytes(np.concatenate(parts), sr)


THINK_TAGS = [
    ("<thinking>", "</thinking>"),
    ("<|channel>thought", "<channel|>"),
    ("<unused94>thought", "<unused95>"),
    ("<start_of_thought>", "<end_of_thought>"),
    ("<|thought|>", "<|/thought|>"),
]


class ReasoningFilter:
    """Streaming stripper for chain-of-thought blocks in model output."""

    def __init__(self):
        self.buf = ""
        self.closing = None

    @staticmethod
    def _partial(buf: str, tag: str) -> int:
        for k in range(min(len(buf), len(tag) - 1), 0, -1):
            if buf.endswith(tag[:k]):
                return k
        return 0

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while True:
            if self.closing:
                idx = self.buf.find(self.closing)
                if idx < 0:
                    keep = self._partial(self.buf, self.closing)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                self.buf = self.buf[idx + len(self.closing):]
                self.closing = None
            else:
                best = None
                for opening, closing in THINK_TAGS:
                    i = self.buf.find(opening)
                    if i >= 0 and (best is None or i < best[0]):
                        best = (i, opening, closing)
                if best is None:
                    keep = max((self._partial(self.buf, o) for o, _ in THINK_TAGS), default=0)
                    out.append(self.buf[:-keep] if keep else self.buf)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                i, opening, closing = best
                out.append(self.buf[:i])
                self.buf = self.buf[i + len(opening):]
                self.closing = closing
        return "".join(out)

    def flush(self) -> str:
        rest = self.buf
        self.buf = ""
        return "" if self.closing else rest


def detect_language(text: str) -> str:
    """Cheap language guess for routing TTS: Danish markers vs English words."""
    t = (text or "").lower()
    if any(ch in t for ch in "æøå"):
        return "da"
    tokens = re.findall(r"[a-z]+", t)
    da_words = {"jeg", "ikke", "hvad", "hvordan", "det", "og", "er", "at", "du", "kan",
                "har", "med", "til", "for", "på", "man", "så", "der", "være", "den", "en",
                "et", "jeg", "mit", "min", "hedder", "taler", "dansk"}
    en_words = {"the", "and", "is", "you", "what", "how", "i", "to", "of", "it", "that",
                "we", "are", "with", "for", "my", "this", "do", "can", "have", "be"}
    da = sum(w in da_words for w in tokens)
    en = sum(w in en_words for w in tokens)
    return "da" if da > en else "en"


TOOL_PROMPT = (
    " You can call tools by replying with exactly one JSON line and nothing else, like "
    '{"tool":"web_search","query":"..."} or {"tool":"web_fetch","url":"..."} or '
    '{"tool":"search_chats","query":"..."} or {"tool":"now"}. '
    "You will get the result, then answer normally. Use a tool only when it truly helps."
)

TOOL_PREFIX = '{"tool"'


class ToolInterceptor:
    """Holds back a JSON tool-call line from the model stream, passes text through."""

    def __init__(self):
        self.buf = ""
        self.fence = None       # held code-fence line that may wrap a tool call
        self.swallow_fence = False

    @staticmethod
    def _maybe_call(line: str):
        s = line.strip()
        if not s.startswith("{"):
            return None
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict) and (obj.get("tool") or obj.get("name")):
            return obj
        return None

    def feed(self, text: str) -> tuple[str, Optional[dict]]:
        self.buf += text
        out = []
        call = None
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            stripped = line.strip()
            if stripped.startswith("```") and len(stripped) <= 10:
                if self.swallow_fence:
                    self.swallow_fence = False
                elif call is None:
                    self.fence = line + "\n"
                continue
            c = self._maybe_call(line) if call is None else None
            if c:
                call = c
                self.fence = None
                self.swallow_fence = True
                continue
            if self.fence:
                out.append(self.fence)
                self.fence = None
            out.append(line + "\n")
        if call is not None:
            if self.buf and self.fence is None:
                out.append(self.buf)
                self.buf = ""
            return "".join(out), call
        pending = self.buf.lstrip()
        if pending and TOOL_PREFIX.startswith(pending[: len(TOOL_PREFIX)]):
            return "".join(out), None
        if self.fence is None:
            out.append(self.buf)
            self.buf = ""
        return "".join(out), None

    def flush(self) -> tuple[str, Optional[dict]]:
        rest, self.buf = self.buf, ""
        if self.fence:
            rest = self.fence + rest
            self.fence = None
        call = self._maybe_call(rest)
        return ("", call) if call else (rest, None)


def _strip_html(s: str) -> str:
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html_lib.unescape(s)).strip()


def tool_web_search(query: str) -> str:
    try:
        r = httpx.get(
            "https://html.duckduckgo.com/html/", params={"q": query}, timeout=12,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"},
            follow_redirects=True,
        )
        html = r.text
    except Exception as e:  # noqa: BLE001
        return f"search failed: {e}"
    items = []
    blocks = re.split(r'<a[^>]+class="result__a"', html)
    for block in blocks[1:]:
        m = re.search(r'href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url, title = m.group(1), _strip_html(m.group(2))
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        snippet = _strip_html(sn.group(1)) if sn else ""
        items.append(f"- {title}\n  {url}\n  {snippet[:220]}")
        if len(items) >= 4:
            break
    return "\n".join(items) if items else "No results."


def tool_web_fetch(url: str) -> str:
    try:
        r = httpx.get(url, timeout=15, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        return _strip_html(r.text)[:3500]
    except Exception as e:  # noqa: BLE001
        return f"fetch failed: {e}"


def tool_search_chats(query: str) -> str:
    like = f"%{query}%"
    rows = db.q(
        "SELECT c.title, m.role, substr(m.content, 1, 200) AS snippet FROM messages m "
        "JOIN conversations c ON c.id = m.conversation_id WHERE m.content LIKE ? "
        "ORDER BY m.id DESC LIMIT 5", (like,),
    )
    return "\n".join(f"- [{r['title']}] {r['role']}: {r['snippet']}" for r in rows) or "No matching chats."


def run_tool(call: dict) -> tuple[str, str]:
    name = call.get("tool") or call.get("name") or ""
    if name == "web_search":
        return "Searching the web", tool_web_search(str(call.get("query", "")))
    if name == "web_fetch":
        return "Reading a web page", tool_web_fetch(str(call.get("url", "")))
    if name == "search_chats":
        return "Searching past chats", tool_search_chats(str(call.get("query", "")))
    if name == "now":
        return "Checking the time", datetime.now().strftime("%A %d %B %Y, %H:%M")
    return "Unknown tool", f"Unknown tool: {name}"


class Engines:
    def __init__(self):
        self.lms: dict[str, tuple] = {}
        self.asr = None
        self.asr_da = None
        self.tts = None
        self.tts_da = None
        self.csm = None
        self.csm_ref_text = None
        self.lm_lock = threading.Lock()
        self.audio_lock = threading.Lock()
        self.caches: OrderedDict[str, dict] = OrderedDict()
        self.tts_cache: OrderedDict[tuple, bytes] = OrderedDict()
        self.max_cached_conversations = 4
        self.max_cache_tokens = 8192

    def get_lm(self, key: str):
        if key not in LOCAL_MODELS:
            key = DEFAULT_MODEL
        with self.lm_lock:
            if key not in self.lms:
                from mlx_lm import load as load_lm

                t = time.time()
                log(f"loading {LOCAL_MODELS[key]['label']} (MLX)...")
                self.lms[key] = load_lm(str(LOCAL_MODELS[key]["path"]))
                log(f"  {key} ready in {time.time() - t:.1f}s")
            return self.lms[key]

    # -- loading ------------------------------------------------------------
    def load(self):
        t = time.time()
        for key in LOCAL_MODELS:
            if LOCAL_MODELS[key]["path"].exists():
                self.get_lm(key)
        log(f"  local chat models ready in {time.time() - t:.1f}s")

        from mlx_audio.stt import load as load_stt

        t = time.time()
        log("loading Cohere Transcribe 2 (MLX)...")
        self.asr = load_stt(str(ASR_PATH))
        log(f"  ASR ready in {time.time() - t:.1f}s")

        da_path = MODELS / "parakeet-tdt-0.6b-v3"
        if da_path.exists():
            t = time.time()
            log("loading Parakeet TDT v3 (Danish/multilingual ASR, MLX)...")
            self.asr_da = load_stt(str(da_path))
            log(f"  Danish ASR ready in {time.time() - t:.1f}s")

        from mlx_audio.tts.utils import load_model as load_tts

        t = time.time()
        log("loading Kokoro 82M (MLX)...")
        self.tts = load_tts(str(TTS_PATH))
        log(f"  TTS ready in {time.time() - t:.1f}s")

        # Warm up every model so the first real request is fast.
        try:
            self.synthesize("Ready.")
            log("  TTS warm")
        except Exception as e:  # noqa: BLE001
            log("  TTS warmup failed:", e)

    # -- local LLM ----------------------------------------------------------
    def stream_local(self, model_key: str, conv_id: str, messages: list[dict],
                     max_tokens: int = 400, temperature: float = 0.7):
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

        lm, tok = self.get_lm(model_key)
        cache_key = f"{model_key}:{conv_id}"
        try:
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                          enable_thinking=False)
        except Exception:  # template without thinking control
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

        sampler = make_sampler(temp=temperature, top_p=0.95)
        detok = NaiveStreamingDetokenizer(tok)
        eos = set(tok.eos_token_ids)
        generated: list[int] = []

        with self.lm_lock:
            entry = self.caches.get(cache_key)
            if entry is not None:
                self.caches.move_to_end(cache_key)
            cache = entry["cache"] if entry else make_prompt_cache(lm)
            cached = entry["tokens"] if entry else []

            n = 0
            while n < min(len(cached), len(ids)) and cached[n] == ids[n]:
                n += 1
            if len(cached) > n:
                trim_prompt_cache(cache, len(cached) - n)

            suffix = ids[n:]
            if not suffix:  # degenerate: always feed at least one token
                suffix = ids[-1:]
                n = len(ids) - 1

            for token, _ in generate_step(
                mx.array(suffix, mx.int32), lm, max_tokens=max_tokens,
                sampler=sampler, prompt_cache=cache,
            ):
                token = int(token)
                if token in eos:
                    generated.append(token)
                    break
                generated.append(token)
                detok.add_token(token)
                seg = detok.last_segment
                if seg:
                    yield seg
            detok.finalize()
            tail = detok.last_segment
            if tail:
                yield tail

            self.caches[cache_key] = {"cache": cache, "tokens": ids + generated}
            while len(self.caches) > self.max_cached_conversations:
                self.caches.popitem(last=False)
            if len(ids) + len(generated) > self.max_cache_tokens:
                self.caches.pop(cache_key, None)

    # -- remote OpenAI-compatible provider ----------------------------------
    @staticmethod
    def stream_remote(provider: dict, messages: list[dict], max_tokens: int = 1024):
        url = provider["base_url"].rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json",
        }
        body = {
            "model": provider["model"],
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=30.0)
        with httpx.Client(timeout=timeout) as client:
            with client.stream("POST", url, headers=headers, json=body) as r:
                if r.status_code != 200:
                    detail = r.read().decode(errors="replace")[:400]
                    raise RuntimeError(f"provider returned {r.status_code}: {detail}")
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            break
                        continue
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield text

    # -- ASR ----------------------------------------------------------------
    def transcribe(self, audio_bytes: bytes, filename: str = "audio", language: str = "auto") -> str:
        suffix = Path(filename).suffix or ".audio"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            raw = f.name
        wav = raw + ".wav"
        try:
            p = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw,
                 "-ar", "16000", "-ac", "1", wav],
                capture_output=True,
            )
            if p.returncode != 0:
                raise RuntimeError("could not decode audio: " + p.stderr.decode(errors="replace")[:300])
            with self.audio_lock:
                if language == "da" and self.asr_da is not None:
                    return (self.asr_da.generate(wav).text or "").strip()
                if language == "auto" and self.asr_da is not None:
                    return (self.asr_da.generate(wav).text or "").strip()
                result = self.asr.generate(wav, language=None, transcript_mode="clean")
            return (result.text or "").strip()
        finally:
            for path in (raw, wav):
                try:
                    os.unlink(path)
                except OSError:
                    pass

    # -- TTS ----------------------------------------------------------------
    def synthesize(self, text: str, voice: str = "af_heart", speed: float = 1.0,
                   language: str = "en") -> bytes:
        key = (text[:1200], voice, round(float(speed), 2), language)
        hit = self.tts_cache.get(key)
        if hit is not None:
            self.tts_cache.move_to_end(key)
            return hit
        if voice == "sesame":
            wav = self._synthesize_csm(text)
        elif language == "da" or voice.startswith("da_"):
            wav = self._synthesize_da(text, speed, voice)
        else:
            chunks = []
            sample_rate = 24000
            with self.audio_lock:
                for r in self.tts.generate(text, voice=voice, speed=speed):
                    chunks.append(np.array(r.audio))
                    sample_rate = getattr(r, "sample_rate", sample_rate) or sample_rate
            audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
            wav = _tighten_pauses(_wav_bytes(audio, sample_rate))
        self.tts_cache[key] = wav
        while len(self.tts_cache) > 64:
            self.tts_cache.popitem(last=False)
        return wav

    def _synthesize_csm(self, text: str) -> bytes:
        """Sesame CSM-1B conversational voice (natural, but slower than Kokoro)."""
        prompt = MODELS / "csm-1b/prompts/conversational_a.wav"
        if self.csm is None:
            from mlx_audio.tts.utils import load_model as load_tts

            t = time.time()
            log("loading Sesame CSM-1B voice...")
            self.csm = load_tts(str(MODELS / "csm-1b"))
            log(f"  Sesame voice ready in {time.time() - t:.1f}s")
        if self.csm_ref_text is None:
            with self.audio_lock:
                self.csm_ref_text = (self.asr.generate(str(prompt), language="en", transcript_mode="clean").text or "").strip()
        with self.audio_lock:
            r = next(iter(self.csm.generate(text, ref_audio=str(prompt), ref_text=self.csm_ref_text)))
        return _wav_bytes(np.array(r.audio), getattr(r, "sample_rate", 24000) or 24000)

    def _synthesize_da(self, text: str, speed: float = 1.0, voice: str = "da_natural") -> bytes:
        """Danish TTS: natural Chatterbox clone, fast Piper, then macOS Sara."""
        da_ref = BASE / "voices" / "da_ref.wav"
        if voice != "da_fast" and da_ref.exists():
            try:
                if self.tts_da is None:
                    from mlx_audio.tts.utils import load_model as load_tts

                    t = time.time()
                    log("loading Danish Chatterbox voice...")
                    self.tts_da = load_tts(str(MODELS / "chatterbox-multilingual-v3"))
                    log(f"  Danish voice ready in {time.time() - t:.1f}s")
                with self.audio_lock:
                    r = next(iter(self.tts_da.generate(
                        text, ref_audio=str(da_ref), lang_code="da",
                        exaggeration=0.35, speed=speed,
                    )))
                return _tighten_pauses(_wav_bytes(np.array(r.audio), getattr(r, "sample_rate", 24000) or 24000))
            except Exception as e:  # noqa: BLE001
                log("natural Danish voice failed, falling back:", e)
        import sys

        piper = MODELS / "piper-da/da/da_DK/talesyntese/medium/da_DK-talesyntese-medium.onnx"
        exe = Path(sys.executable).parent / "piper"
        if piper.exists() and exe.exists():
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                out = f.name
            try:
                p = subprocess.run(
                    [str(exe), "-m", str(piper), "-f", out,
                     "--length-scale", str(round(1.0 / max(speed, 0.5), 3)),
                     "--sentence-silence", "0.12"],
                    input=text.encode(), capture_output=True, timeout=120,
                )
                if p.returncode == 0 and Path(out).stat().st_size > 1000:
                    return _tighten_pauses(Path(out).read_bytes())
                log("piper failed, falling back to say:", p.stderr.decode(errors="replace")[:200])
            finally:
                try:
                    os.unlink(out)
                except OSError:
                    pass
        rate = max(120, min(260, int(175 * speed)))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            out = f.name
        try:
            subprocess.run(
                ["say", "-v", "Sara", "-r", str(rate), "--data-format=LEI16@22050", "-o", out, text],
                check=True, capture_output=True,
            )
            return Path(out).read_bytes()
        finally:
            try:
                os.unlink(out)
            except OSError:
                pass


# ---------------------------------------------------------------------- app/db

db = DB(DB_PATH)
fernet = _fernet()
engines = Engines()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await __import__("asyncio").to_thread(engines.load)
    log(f"all models loaded, active memory {mx.get_active_memory() / 1e9:.1f} GB")
    yield


api = FastAPI(title="Mia", lifespan=lifespan)


# ---------------------------------------------------------------------- models


class NewConversation(BaseModel):
    provider_id: Optional[str] = None
    voice: str = "af_heart"
    model: Optional[str] = None


class PatchConversation(BaseModel):
    title: Optional[str] = None
    provider_id: Optional[str] = None
    voice: Optional[str] = None
    model: Optional[str] = None


class ChatRequest(BaseModel):
    conversation_id: str
    text: str = ""
    max_tokens: int = 400
    temperature: float = 0.7
    tone: str = "warm"
    continuation: bool = False
    regenerate: bool = False
    tools: bool = True


class TTSRequest(BaseModel):
    text: str
    voice: str = "af_heart"
    speed: float = 1.0
    language: str = "en"


class NewProvider(BaseModel):
    name: str
    base_url: str
    api_key: str
    model: str


# ------------------------------------------------------------------- endpoints


@api.get("/api/health")
def health():
    return {
        "status": "ok",
        "models": {
            "medgemma": bool(engines.lms),
            "asr": engines.asr is not None,
            "tts": engines.tts is not None,
        },
        "loaded_local_models": list(engines.lms.keys()),
        "active_memory_gb": round(mx.get_active_memory() / 1e9, 2),
    }


@api.get("/api/models")
def list_models():
    return [
        {"key": key, "label": spec["label"], "available": spec["path"].exists()}
        for key, spec in LOCAL_MODELS.items()
    ]


@api.get("/api/metrics")
def metrics():
    return db.q(
        "SELECT model, provider, COUNT(*) AS turns, "
        "ROUND(AVG(ttft_ms)) AS avg_ttft_ms, ROUND(AVG(total_ms)) AS avg_total_ms, "
        "ROUND(AVG(out_tokens / MAX(total_ms / 1000.0, 0.001)), 1) AS avg_tok_s "
        "FROM metrics GROUP BY model, provider ORDER BY turns DESC LIMIT 12"
    )


class VoiceMetric(BaseModel):
    conversation_id: Optional[str] = None
    stt_ms: float
    llm_ttft_ms: float
    tts_ms: float
    e2e_ms: float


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


@api.get("/api/search")
def search(q: str = ""):
    q = q.strip()
    if len(q) < 2:
        return {"conversations": [], "messages": []}
    like = f"%{q}%"
    return {
        "conversations": db.q(
            "SELECT id, title, updated_at FROM conversations WHERE title LIKE ? "
            "ORDER BY updated_at DESC LIMIT 8", (like,)
        ),
        "messages": db.q(
            "SELECT m.conversation_id AS id, c.title, m.role, substr(m.content, 1, 160) AS snippet, "
            "m.created_at FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.content LIKE ? ORDER BY m.id DESC LIMIT 12", (like,)
        ),
    }


@api.get("/api/conversations")
def list_conversations():
    return db.q(
        "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count "
        "FROM conversations c ORDER BY c.updated_at DESC"
    )


@api.post("/api/conversations")
def create_conversation(body: NewConversation):
    cid = uuid.uuid4().hex[:12]
    now = time.time()
    db.x(
        "INSERT INTO conversations (id, title, provider_id, voice, model, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (cid, "New chat", body.provider_id, body.voice, body.model, now, now),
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
    for name in ("title", "provider_id", "voice", "model"):
        value = getattr(body, name)
        if value is not None or name == "provider_id":
            fields.append(f"{name}=?")
            values.append(value)
    if not fields:
        raise HTTPException(400, "nothing to update")
    values += [time.time(), cid]
    db.x(f"UPDATE conversations SET {', '.join(fields)}, updated_at=? WHERE id=?", tuple(values))
    return db.one("SELECT * FROM conversations WHERE id=?", (cid,))


@api.delete("/api/conversations/{cid}")
def delete_conversation(cid: str):
    db.x("DELETE FROM conversations WHERE id=?", (cid,))
    engines.caches.pop(cid, None)
    return {"deleted": cid}


@api.post("/api/stt")
async def speech_to_text(file: UploadFile = File(...), language: str = Form("auto")):
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    import asyncio

    try:
        text = await asyncio.to_thread(engines.transcribe, data, file.filename or "audio.webm", language)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e
    detected = language if language in ("en", "da") else detect_language(text)
    return {"text": text, "language": detected}


@api.post("/api/tts")
async def text_to_speech(body: TTSRequest):
    import asyncio

    text = body.text.strip()
    if not text:
        raise HTTPException(400, "empty text")
    wav = await asyncio.to_thread(engines.synthesize, text[:1200], body.voice, body.speed, body.language)
    return Response(content=wav, media_type="audio/wav")


@api.get("/api/providers")
def list_providers():
    rows = db.q("SELECT id, name, base_url, model, created_at FROM providers ORDER BY created_at")
    return rows


@api.post("/api/providers")
def add_provider(body: NewProvider):
    pid = uuid.uuid4().hex[:12]
    db.x(
        "INSERT INTO providers (id, name, base_url, api_key_enc, model, created_at) VALUES (?,?,?,?,?,?)",
        (pid, body.name, body.base_url.rstrip("/"), fernet.encrypt(body.api_key.encode()).decode(),
         body.model, time.time()),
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


@api.post("/api/chat")
async def chat(body: ChatRequest):
    conv = db.one("SELECT * FROM conversations WHERE id=?", (body.conversation_id,))
    if not conv:
        raise HTTPException(404, "conversation not found")
    text = body.text.strip()
    if not text and not body.continuation and not body.regenerate:
        raise HTTPException(400, "empty message")

    if body.regenerate:
        last = db.one(
            "SELECT id FROM messages WHERE conversation_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
            (conv["id"],),
        )
        if last:
            db.x("DELETE FROM messages WHERE id=?", (last["id"],))
    elif not body.continuation:
        db.x(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
            (conv["id"], "user", text, time.time()),
        )
        if conv["title"] == "New chat":
            db.x("UPDATE conversations SET title=? WHERE id=?", (text[:60], conv["id"]))

    history = db.q(
        "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id", (conv["id"],)
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPTS.get(body.tone, SYSTEM_PROMPT) + (TOOL_PROMPT if body.tools else "")}] + history[-10:]
    if body.continuation:
        messages.append({
            "role": "user",
            "content": (
                "[The user is quiet. Keep the conversation going on your own: a calming thought, "
                "a curious little fact, or a gentle story. Do not mention this instruction.]"
            ),
        })

    provider = _provider(conv["provider_id"]) if conv["provider_id"] else None
    queue: "asyncio.Queue[tuple[str, Any]]" = None
    loop = None

    import asyncio

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def worker():
        chunks: list[str] = []
        rf = ReasoningFilter()
        started = time.time()
        first_at = None
        pending = messages

        def emit(text: str):
            nonlocal first_at
            if not text:
                return
            if first_at is None:
                first_at = time.time()
            chunks.append(text)
            loop.call_soon_threadsafe(queue.put_nowait, ("delta", text))

        def run_round(pending_msgs: list[dict], max_tokens: int, model_key: str | None = None):
            ti = ToolInterceptor()
            call = None
            if provider:
                gen = engines.stream_remote(provider, pending_msgs, max_tokens=max(max_tokens, 64))
            else:
                gen = engines.stream_local(
                    model_key or conv["model"] or DEFAULT_MODEL, conv["id"], pending_msgs,
                    max_tokens=max_tokens, temperature=body.temperature,
                )
            try:
                for delta in gen:
                    visible, tool_call = ti.feed(rf.feed(delta))
                    emit(visible)
                    if tool_call:
                        call = tool_call
                        break
            finally:
                gen.close()
            tail, late_call = ti.flush()
            emit(tail)
            return call or late_call

        try:
            for _round in range(3):
                call = run_round(pending, body.max_tokens)
                if not call or not body.tools:
                    break
                label, result = run_tool(call)
                loop.call_soon_threadsafe(queue.put_nowait, ("status", label))
                pending = pending + [
                    {"role": "assistant", "content": json.dumps(call, ensure_ascii=False)},
                    {"role": "user", "content": f"Tool result ({call.get('tool') or call.get('name')}): {result}"},
                ]
                if not provider:
                    engines.caches.pop(f"{conv['model'] or DEFAULT_MODEL}:{conv['id']}", None)
            if not chunks and not body.continuation:
                # the model spent its whole budget reasoning; ask once for a direct answer
                pending = pending + [{"role": "user", "content": "Answer directly and briefly in plain spoken text, without reasoning."}]
                run_round(pending, max(body.max_tokens, 220))
            if not chunks and not body.continuation and not provider:
                # still nothing: fall back to the larger model once
                active = conv["model"] or DEFAULT_MODEL
                if active != "medgemma-27b-4bit":
                    run_round(pending, 200, model_key="medgemma-27b-4bit")
        except Exception as e:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))
        finally:
            reply = "".join(chunks).strip()
            total_ms = (time.time() - started) * 1000
            ttft_ms = ((first_at or time.time()) - started) * 1000
            try:
                db.x(
                    "INSERT INTO metrics (conversation_id, model, provider, ttft_ms, total_ms, out_tokens, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (conv["id"],
                     provider["model"] if provider else (conv["model"] or DEFAULT_MODEL),
                     provider["name"] if provider else "local",
                     round(ttft_ms, 1), round(total_ms, 1), max(1, len(reply) // 4), time.time()),
                )
            except Exception:  # noqa: BLE001
                pass
            if reply:
                db.x(
                    "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                    (conv["id"], "assistant", reply, time.time()),
                )
                db.x("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv["id"]))
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    threading.Thread(target=worker, daemon=True).start()

    async def events():
        while True:
            kind, payload = await queue.get()
            if kind == "delta":
                yield f"data: {json.dumps({'type': 'delta', 'text': payload})}\n\n"
            elif kind == "status":
                yield f"data: {json.dumps({'type': 'status', 'label': payload})}\n\n"
            elif kind == "error":
                yield f"data: {json.dumps({'type': 'error', 'message': payload})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                break

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static PWA (mounted last so /api wins).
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
