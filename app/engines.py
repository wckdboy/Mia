"""Local MLX engines for Mia: LLM (Qwen3 / MedGemma), ASR (Parakeet / Cohere), TTS (Kokoro / Sesame Turbo / Marvis / CSM / Custom Clone / Danish)."""

import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Optional

os.environ.setdefault("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data")

import httpx
import mlx.core as mx
import numpy as np

from text_utils import normalize_messages

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
MODELS = ROOT / "models"
CUSTOM_VOICES_DIR = BASE / "voices" / "custom"

QWEN3_4B_PATH = MODELS / "qwen3-4b-instruct-4bit"
QWEN3_30B_PATH = MODELS / "qwen3-30b-a3b-4bit"
MEDGEMMA_PATH = MODELS / "medgemma-27b-text-it-4bit"
MEDGEMMA_4B_PATH = MODELS / "medgemma-1.5-4b-it-4bit"
ASR_PATH = MODELS / "cohere-transcribe-2.0"
PARAKEET_PATH = MODELS / "parakeet-tdt-0.6b-v3"
TTS_PATH = MODELS / "Kokoro-82M-bf16"
POCKET_TTS_PATH = MODELS / "pocket-tts"
CHATTERBOX_TURBO_PATH = MODELS / "chatterbox-turbo-4bit"
CHATTERBOX_MULTI_PATH = MODELS / "chatterbox-multilingual-v3"
MARVIS_PATH = MODELS / "marvis-tts-250m-8bit"
CSM_PATH = MODELS / "csm-1b"
SESAME_PROMPT_WAV = CSM_PATH / "prompts/conversational_a.wav"
SESAME_MILES_WAV = CSM_PATH / "prompts/conversational_b.wav"
PIPER_DA_ONNX = MODELS / "piper-da/da/da_DK/talesyntese/medium/da_DK-talesyntese-medium.onnx"

LOCAL_MODELS = {
    "qwen3-4b-instruct-4bit": {
        "label": "Qwen3 4B · ultra-fast companion",
        "path": QWEN3_4B_PATH,
        "preload": True,
    },
    "qwen3-30b-a3b-4bit": {
        "label": "Qwen3 30B-A3B · MoE genius",
        "path": QWEN3_30B_PATH,
        "preload": False,
    },
    "medgemma-1.5-4b-4bit": {
        "label": "MedGemma 1.5 4B · medical fast",
        "path": MEDGEMMA_4B_PATH,
        "preload": False,
    },
    "medgemma-27b-4bit": {
        "label": "MedGemma 27B · medical deep",
        "path": MEDGEMMA_PATH,
        "preload": False,
    },
}
DEFAULT_MODEL = "qwen3-4b-instruct-4bit" if QWEN3_4B_PATH.exists() else "medgemma-1.5-4b-4bit"

# Friendly voice aliases -> Kokoro voice blends (comma-separated blends averaged natively in Kokoro)
KOKORO_VOICE_MAP = {
    "mia_soft": "af_heart,af_nicole",
    "mia_warm": "af_heart",
    "mia_bright": "af_heart,af_sky",
    "mia_expressive": "af_heart,af_bella",
    "mia_velvet": "af_nicole,af_sarah",
}

POCKET_VOICE_MAP = {
    "pocket_alba": "alba",
    "pocket_cosette": "cosette",
    "pocket_fantine": "fantine",
    "pocket_marius": "marius",
}

SESAME_VOICES = {"sesame_turbo", "sesame_miles", "sesame_marvis", "sesame"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def _float_to_pcm16(audio: np.ndarray) -> bytes:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = _float_to_pcm16(audio)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm16)
    return buf.getvalue()


def _trim_silence(audio: np.ndarray, sr: int, keep_ms: int = 60) -> np.ndarray:
    """Drop leading/trailing silence so joins are controlled by the pause model."""
    win = max(1, int(sr * 0.02))
    n = len(audio) // win
    if n < 4:
        return audio
    rms = np.sqrt((audio[: n * win].reshape(n, win) ** 2).mean(axis=1))
    thr = max(0.008, float(rms.max()) * 0.04)
    voiced = np.flatnonzero(rms >= thr)
    if voiced.size == 0:
        return audio
    keep = int(sr * keep_ms / 1000)
    a = max(0, voiced[0] * win - keep)
    b = min(len(audio), (voiced[-1] + 1) * win + keep)
    return audio[a:b]


def _tighten_pauses_array(
    audio: np.ndarray,
    sr: int = 24000,
    keep_ms: int = 110,
    min_gap_ms: int = 180,
    thresh: float = 0.012,
) -> np.ndarray:
    """Compress unnaturally long internal silences directly on float32 audio."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    win = max(1, int(sr * 0.01))
    nwin = len(audio) // win
    if nwin < 10:
        return audio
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
    return np.concatenate(parts) if parts else audio


def _tighten_pauses(wav: bytes, keep_ms: int = 110, min_gap_ms: int = 180, thresh: float = 0.012) -> bytes:
    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    except Exception:  # noqa: BLE001
        return wav
    if sw != 2 or ch != 1 or len(pcm) == 0:
        return wav
    audio = pcm.astype(np.float32) / 32768.0
    return _wav_bytes(_tighten_pauses_array(audio, sr, keep_ms, min_gap_ms, thresh), sr)


def _resample_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    n_out = max(1, int(round(audio.size * 16000 / sr)))
    x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    try:
        import soxr

        return soxr.resample(audio, sr, target, quality="HQ").astype(np.float32)
    except Exception:  # noqa: BLE001
        n_out = max(1, int(round(audio.size * target / sr)))
        x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM16 WAV at its native rate as float32 mono."""
    with wave.open(str(path), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), sr


def _decode_to_float(audio_bytes: bytes, filename: str = "audio.webm",
                     target_sr: int = 16000) -> np.ndarray:
    """Decode WAV in memory (0ms overhead) or pipe compressed formats via ffmpeg (no temp files)."""
    if len(audio_bytes) >= 44 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                sw = w.getsampwidth()
                raw = w.readframes(w.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return _resample(arr, sr, target_sr)
        except Exception:  # noqa: BLE001
            pass

    ext = Path(filename).suffix.lower()
    if ext in (".m4a", ".mp4", ".mov"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(audio_bytes)
            raw_path = f.name
        try:
            p = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", raw_path,
                    "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "1", "pipe:1",
                ],
                capture_output=True,
                timeout=30,
            )
        finally:
            try:
                os.unlink(raw_path)
            except OSError:
                pass
    else:
        p = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
                "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(target_sr), "-ac", "1", "pipe:1",
            ],
            input=audio_bytes,
            capture_output=True,
            timeout=30,
        )
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError("could not decode audio: " + p.stderr.decode(errors="replace")[:300])
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _decode_to_float16k(audio_bytes: bytes, filename: str = "audio.webm") -> np.ndarray:
    return _decode_to_float(audio_bytes, filename, target_sr=16000)


def list_custom_voices() -> list[dict]:
    CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for meta_path in sorted(CUSTOM_VOICES_DIR.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text())
            wav_path = CUSTOM_VOICES_DIR / f"{meta['id']}.wav"
            if wav_path.exists():
                out.append({
                    "id": f"custom:{meta['id']}",
                    "raw_id": meta["id"],
                    "name": meta["name"],
                    "label": f"{meta['name']} · cloned (~145ms)",
                    "lang": "en",
                    "tier": "custom",
                    "created_at": meta.get("created_at", 0),
                })
        except Exception:  # noqa: BLE001
            continue
    return out


class Engines:
    def __init__(self):
        self.lms: dict[str, tuple] = {}
        self.lm_suppress_ids: dict[str, list[int]] = {}
        self.asr = None          # Cohere Transcribe 2.0 (precision fallback)
        self.asr_fast = None     # Parakeet TDT 0.6B v3 (52ms multilingual EN+DA)
        self.tts = None          # Kokoro 82M (~60ms)
        self.tts_pocket = None   # Kyutai Pocket-TTS (25ms Mimi neural streaming!)
        self.tts_turbo = None    # Chatterbox-Turbo 4-bit (133ms Sesame & custom clone streaming)
        self.tts_multi = None     # full-precision Chatterbox multilingual (podcast quality)
        self.tts_multi_conds: dict[tuple[str, float], object] = {}
        self.tts_turbo_active_ref: Optional[str] = None
        self.tts_turbo_conds: dict[str, object] = {}
        self.tts_marvis = None   # Marvis 250M 8-bit (447ms Sesame CSM streaming)
        self.tts_da = None       # Chatterbox multilingual v3 (Danish)
        self.piper_da = None     # In-process Piper Danish (25ms!)
        self.csm = None          # Sesame CSM-1B (optional)
        self.csm_ref_text: Optional[str] = None
        self.vlm = None          # Lazy-loaded mlx-vlm (MedGemma 1.5 4B vision)

        self.lm_lock = threading.Lock()
        self.audio_lock = threading.Lock()
        self.caches: OrderedDict[str, dict] = OrderedDict()
        self.tts_cache: OrderedDict[tuple, bytes] = OrderedDict()
        self.max_cached_conversations = 6
        self.max_cache_tokens = 8192

    def default_model_key(self) -> str:
        if QWEN3_4B_PATH.exists():
            return "qwen3-4b-instruct-4bit"
        if MEDGEMMA_4B_PATH.exists():
            return "medgemma-1.5-4b-4bit"
        return DEFAULT_MODEL

    def get_lm(self, key: str):
        if key not in LOCAL_MODELS or not LOCAL_MODELS[key]["path"].exists():
            key = self.default_model_key()
        with self.lm_lock:
            if key not in self.lms:
                from mlx_lm import load as load_lm

                t = time.time()
                log(f"loading {LOCAL_MODELS[key]['label']} (MLX)...")
                lm, tok = load_lm(str(LOCAL_MODELS[key]["path"]))
                self.lms[key] = (lm, tok)
                suppress = []
                try:
                    ids = tok.encode("<unused94>", add_special_tokens=False)
                    if len(ids) == 1 and tok.decode(ids) == "<unused94>":
                        suppress.append(ids[0])
                except Exception:  # noqa: BLE001
                    pass
                self.lm_suppress_ids[key] = suppress
                log(f"  {key} ready in {time.time() - t:.1f}s (suppress={suppress})")
            return self.lms[key]

    def _ensure_turbo(self, ref_key: str = "sesame", ref_path: Optional[Path] = None):
        if self.tts_turbo is None and CHATTERBOX_TURBO_PATH.exists():
            from mlx_audio.tts.utils import load_model as load_tts

            t = time.time()
            log("loading Chatterbox-Turbo 4-bit (Sesame & custom clone voice)...")
            m = load_tts(str(CHATTERBOX_TURBO_PATH))
            if SESAME_PROMPT_WAV.exists():
                m.prepare_conditionals(str(SESAME_PROMPT_WAV))
                # Chatterbox stores conditionals on the private `_conds`; the
                # public `conds` attribute is a separate (always None) field and
                # generate()/stream_generate() both read `_conds`. Caching `conds`
                # silently made every cloned voice reuse the last prepared
                # reference.
                self.tts_turbo_conds["sesame"] = m._conds
                self.tts_turbo_active_ref = "sesame"
            self.tts_turbo = m
            log(f"  Sesame Turbo voice ready in {time.time() - t:.1f}s")
        if self.tts_turbo is None:
            return None
        if ref_key != self.tts_turbo_active_ref:
            cached = self.tts_turbo_conds.get(ref_key)
            if cached is not None:
                self.tts_turbo._conds = cached
                self.tts_turbo_active_ref = ref_key
            elif ref_path and ref_path.exists():
                self.tts_turbo.prepare_conditionals(str(ref_path))
                self.tts_turbo_conds[ref_key] = self.tts_turbo._conds
                self.tts_turbo_active_ref = ref_key
        return self.tts_turbo

    def _ensure_multi(self, ref_key: str = "", ref_path: Optional[Path] = None,
                      exaggeration: float = 0.5):
        """Full-precision Chatterbox multilingual: slower than Turbo, but it
        takes emotion exaggeration and classifier-free guidance, which is what
        gives a podcast real intonation and natural pauses."""
        if self.tts_multi is None and CHATTERBOX_MULTI_PATH.exists():
            from mlx_audio.tts.utils import load_model as load_tts

            t = time.time()
            log("loading Chatterbox multilingual 500M (podcast quality)...")
            self.tts_multi = load_tts(str(CHATTERBOX_MULTI_PATH))
            log(f"  podcast voice engine ready in {time.time() - t:.1f}s")
        if self.tts_multi is None:
            return None, None
        if not ref_key:
            return self.tts_multi, None
        key = (ref_key, round(float(exaggeration), 2))
        conds = self.tts_multi_conds.get(key)
        if conds is None and ref_path and ref_path.exists():
            x, sr = read_wav_mono(ref_path)
            # the multilingual builder expects an MLX array, not numpy
            conds = self.tts_multi.prepare_conditionals(mx.array(x), sr, float(exaggeration))
            self.tts_multi_conds[key] = conds
        return self.tts_multi, conds

    def _ensure_marvis(self):
        if self.tts_marvis is None and MARVIS_PATH.exists():
            from mlx_audio.tts.utils import load_model as load_tts

            t = time.time()
            log("loading Marvis 250M 8-bit (Sesame CSM streaming)...")
            self.tts_marvis = load_tts(str(MARVIS_PATH))
            log(f"  Marvis voice ready in {time.time() - t:.1f}s")
        return self.tts_marvis

    def save_custom_voice(self, name: str, audio_bytes: bytes, filename: str = "sample.webm") -> dict:
        clean_name = re.sub(r"[^\w\s\-æøåÆØÅ]", "", (name or "My Voice")).strip()[:36] or "Custom Voice"
        # Chatterbox conditions at 24 kHz; keeping the native rate preserves the
        # upper harmonics that carry timbre and breath.
        arr = _decode_to_float(audio_bytes, filename, target_sr=24000)
        if arr.size < int(4.8 * 24000):  # Chatterbox refuses prompts <= 5 s
            raise ValueError("Voice sample must be at least 5 seconds long (5-12s recommended).")
        # Cap at 18 seconds; Chatterbox reads ~10 s of it for conditioning.
        arr = arr[: 24000 * 18]
        CUSTOM_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        vid = uuid.uuid4().hex[:10]
        wav_path = CUSTOM_VOICES_DIR / f"{vid}.wav"
        wav_path.write_bytes(_wav_bytes(arr, 24000))
        meta = {"id": vid, "name": clean_name, "created_at": time.time()}
        (CUSTOM_VOICES_DIR / f"{vid}.json").write_text(json.dumps(meta))
        # Pre-compute conditionals if Chatterbox-Turbo is available
        if CHATTERBOX_TURBO_PATH.exists():
            with self.audio_lock:
                self._ensure_turbo(ref_key=f"custom:{vid}", ref_path=wav_path)
        return {
            "id": f"custom:{vid}",
            "raw_id": vid,
            "name": clean_name,
            "label": f"{clean_name} · cloned (~145ms)",
            "lang": "en",
            "tier": "custom",
        }

    def delete_custom_voice(self, vid: str):
        vid = vid.removeprefix("custom:")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{4,24}", vid):
            return
        for ext in (".wav", ".json"):
            p = CUSTOM_VOICES_DIR / f"{vid}{ext}"
            try:
                p.unlink()
            except OSError:
                pass
        self.tts_turbo_conds.pop(f"custom:{vid}", None)
        if self.tts_turbo_active_ref == f"custom:{vid}":
            self.tts_turbo_active_ref = None

    # -- loading ------------------------------------------------------------
    def load(self):
        t0 = time.time()
        default_key = self.default_model_key()
        self.get_lm(default_key)

        from mlx_audio.stt import load as load_stt

        if PARAKEET_PATH.exists():
            t = time.time()
            log("loading Parakeet TDT v3 (52ms EN/DA/multilingual ASR, MLX)...")
            self.asr_fast = load_stt(str(PARAKEET_PATH))
            log(f"  Parakeet ASR ready in {time.time() - t:.1f}s")

        if ASR_PATH.exists():
            t = time.time()
            log("loading Cohere Transcribe 2 (precision ASR, MLX)...")
            self.asr = load_stt(str(ASR_PATH))
            log(f"  Cohere ASR ready in {time.time() - t:.1f}s")

        from mlx_audio.tts.utils import load_model as load_tts

        t = time.time()
        log("loading Kokoro 82M (MLX)...")
        self.tts = load_tts(str(TTS_PATH))
        log(f"  Kokoro TTS ready in {time.time() - t:.1f}s")

        if POCKET_TTS_PATH.exists():
            try:
                t = time.time()
                log("loading Kyutai Pocket-TTS (25ms Mimi neural streaming, MLX)...")
                self.tts_pocket = load_tts(str(POCKET_TTS_PATH))
                log(f"  Pocket-TTS ready in {time.time() - t:.1f}s")
            except Exception as e:  # noqa: BLE001
                log("  Pocket-TTS load failed:", e)

        if PIPER_DA_ONNX.exists():
            try:
                from piper import PiperVoice

                t = time.time()
                self.piper_da = PiperVoice.load(str(PIPER_DA_ONNX))
                log(f"  In-process Danish Piper ready in {(time.time() - t)*1000:.0f}ms")
            except Exception as e:  # noqa: BLE001
                log("  In-process Piper load failed:", e)

        if CHATTERBOX_TURBO_PATH.exists():
            try:
                self._ensure_turbo()
            except Exception as e:  # noqa: BLE001
                log("  Sesame Turbo preload failed:", e)

        # Warm up fast path (Parakeet + Pocket-TTS + Kokoro + Sesame Turbo + LLM)
        try:
            if self.asr_fast is not None:
                with self.audio_lock:
                    self.asr_fast.generate(mx.zeros((4800,), dtype=mx.float32))
                log("  Parakeet ASR warm")
        except Exception as e:  # noqa: BLE001
            log("  Parakeet warmup failed:", e)

        try:
            self.synthesize("Ready.", voice="mia_soft")
            if self.tts_pocket is not None:
                with self.audio_lock:
                    for _ in self.tts_pocket.generate("Hi.", voice="alba", stream=True, streaming_interval=0.35):
                        break
            if self.tts_turbo is not None:
                with self.audio_lock:
                    for _ in self.tts_turbo.generate("Hi.", stream=True, streaming_interval=0.25):
                        break
            log("  TTS warm (Pocket 25ms + Kokoro 60ms + Sesame Turbo 135ms)")
        except Exception as e:  # noqa: BLE001
            log("  TTS warmup failed:", e)

        try:
            for _ in self.stream_local(
                default_key,
                "__warmup__",
                [{"role": "user", "content": "Hi"}],
                max_tokens=3,
                temperature=0.0,
            ):
                pass
            self.evict_conversation("__warmup__")
            log("  LLM warm")
        except Exception as e:  # noqa: BLE001
            log("  LLM warmup failed:", e)

        log(f"startup ready in {time.time() - t0:.1f}s (default={default_key})")

    def evict_conversation(self, conv_id: str):
        suffix = f":{conv_id}"
        with self.lm_lock:
            for k in [k for k in self.caches if k.endswith(suffix) or k == conv_id]:
                self.caches.pop(k, None)

    def prewarm_prefix(self, model_key: str, conv_id: str, messages: list[dict]):
        """Pre-fill KV cache for conversation prefix while user is still speaking (0ms user wait)."""
        if not messages:
            return
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        if model_key not in LOCAL_MODELS or not LOCAL_MODELS[model_key]["path"].exists():
            model_key = self.default_model_key()
        if model_key not in self.lms:
            return  # never trigger a lazy model load on prewarm
        lm, tok = self.lms[model_key]
        cache_key = f"{model_key}:{conv_id}"
        norm_msgs = normalize_messages(messages)
        try:
            ids = tok.apply_chat_template(
                norm_msgs, add_generation_prompt=False, tokenize=True, enable_thinking=False
            )
        except Exception:  # noqa: BLE001
            ids = tok.apply_chat_template(norm_msgs, add_generation_prompt=False, tokenize=True)
        if not ids:
            return
        if not self.lm_lock.acquire(blocking=False):
            return  # GPU busy — skip prewarm without ever blocking an active turn
        try:
            entry = self.caches.get(cache_key)
            cached = entry["tokens"] if entry else []
            n = 0
            while n < min(len(cached), len(ids)) and cached[n] == ids[n]:
                n += 1
            if n == len(ids):
                return  # already 100% warm!
            cache = entry["cache"] if entry else make_prompt_cache(lm)
            if len(cached) > n:
                trim_prompt_cache(cache, len(cached) - n)
            suffix = ids[n:]
            if suffix:
                lm(mx.array([suffix], mx.int32), cache=cache)
                mx.eval([c.state for c in cache])
                self.caches[cache_key] = {"cache": cache, "tokens": list(ids)}
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.lm_lock.release()

    def complete_short(self, messages: list[dict], max_tokens: int = 48, temperature: float = 0.2) -> str:
        """Fast stateless completion on the default 4B model (for background titles & memory extraction)."""
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        key = self.default_model_key()
        lm, tok = self.get_lm(key)
        norm_msgs = normalize_messages(messages)
        try:
            ids = tok.apply_chat_template(
                norm_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
            )
        except Exception:  # noqa: BLE001
            ids = tok.apply_chat_template(norm_msgs, add_generation_prompt=True, tokenize=True)
        sampler = make_sampler(temp=temperature, top_p=0.9)
        eos = set(tok.eos_token_ids)
        suppress_ids = self.lm_suppress_ids.get(key, [])
        logits_processors = None
        if suppress_ids:
            sup = suppress_ids

            def _suppress(_tokens, logits):
                for sid in sup:
                    logits = logits.at[..., sid].add(-1e9)
                return logits

            logits_processors = [_suppress]

        out: list[int] = []
        with self.lm_lock:
            for token, _ in generate_step(
                mx.array(ids, mx.int32),
                lm,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
            ):
                tid = int(token)
                if tid in eos:
                    break
                out.append(tid)
        return tok.decode(out).strip()

    # -- local LLM ----------------------------------------------------------
    def stream_local(
        self,
        model_key: str,
        conv_id: str,
        messages: list[dict],
        max_tokens: int = 400,
        temperature: float = 0.7,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_logits_processors, make_sampler
        from mlx_lm.tokenizer_utils import NaiveStreamingDetokenizer

        if model_key not in LOCAL_MODELS or not LOCAL_MODELS[model_key]["path"].exists():
            model_key = self.default_model_key()
        lm, tok = self.get_lm(model_key)
        cache_key = f"{model_key}:{conv_id}"
        norm_msgs = normalize_messages(messages)
        try:
            ids = tok.apply_chat_template(
                norm_msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False
            )
        except Exception:  # noqa: BLE001
            ids = tok.apply_chat_template(norm_msgs, add_generation_prompt=True, tokenize=True)

        sampler = make_sampler(temp=temperature, top_p=0.92)
        detok = NaiveStreamingDetokenizer(tok)
        eos = set(tok.eos_token_ids)
        suppress_ids = self.lm_suppress_ids.get(model_key, [])
        logits_processors = make_logits_processors(repetition_penalty=1.08, repetition_context_size=64)
        if suppress_ids:
            sup = suppress_ids

            def _suppress(_tokens, logits):
                for sid in sup:
                    logits = logits.at[..., sid].add(-1e9)
                return logits

            logits_processors.append(_suppress)

        generated: list[int] = []
        cancelled = False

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
            if not suffix:
                suffix = ids[-1:]
                n = len(ids) - 1

            for token, _ in generate_step(
                mx.array(suffix, mx.int32),
                lm,
                max_tokens=max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_cache=cache,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                token = int(token)
                if token in eos:
                    generated.append(token)
                    break
                generated.append(token)
                detok.add_token(token)
                seg = detok.last_segment
                if seg:
                    yield seg

            if not cancelled:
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
    def stream_remote(
        provider: dict,
        messages: list[dict],
        max_tokens: int = 1024,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[str]:
        url = provider["base_url"].rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json",
        }
        body = {
            "model": provider["model"],
            "messages": normalize_messages(messages),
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
                    if cancel_event is not None and cancel_event.is_set():
                        break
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
    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000, language: str = "auto") -> str:
        """Ultra-low-latency direct in-memory PCM16 -> Parakeet MLX (~52ms, zero ffmpeg/disk)."""
        if not pcm_bytes or len(pcm_bytes) < 640:
            return ""
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        arr = _resample_16k(arr, sample_rate)
        if self.asr_fast is not None:
            with self.audio_lock:
                res = self.asr_fast.generate(mx.array(arr))
            return (res.text or "").strip()
        wav = _wav_bytes(arr, 16000)
        return self.transcribe(wav, "audio.wav", language=language, engine="cohere")

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.webm",
        language: str = "auto",
        engine: str = "fast",
    ) -> str:
        arr = _decode_to_float16k(audio_bytes, filename)
        if arr.size < 320:
            return ""
        if engine != "cohere" and self.asr_fast is not None:
            with self.audio_lock:
                res = self.asr_fast.generate(mx.array(arr))
            return (res.text or "").strip()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(_wav_bytes(arr, 16000))
            wav_path = f.name
        try:
            with self.audio_lock:
                result = self.asr.generate(wav_path, language=None, transcript_mode="clean")
            return (result.text or "").strip()
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    # -- TTS (streaming PCM + buffered WAV) ---------------------------------
    def stream_tts_pcm(
        self,
        text: str,
        voice: str = "mia_soft",
        speed: float = 1.0,
        language: str = "en",
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[tuple[bytes, int]]:
        """Yield (pcm16_bytes, sample_rate) chunks as quickly as possible for WebSocket live playback."""
        text = text.strip()
        if not text:
            return

        # 0. Check TTS cache for instant 0ms playback (great for backchanneling & repeated phrases!)
        cache_key = (text[:1200], voice, round(float(speed), 2), language)
        hit = self.tts_cache.get(cache_key)
        if hit is not None:
            self.tts_cache.move_to_end(cache_key)
            try:
                with wave.open(io.BytesIO(hit), "rb") as w:
                    yield w.readframes(w.getnframes()), w.getframerate()
                    return
            except Exception:  # noqa: BLE001
                pass

        # 1. Danish route (fast in-process 25ms Piper by default during live streaming!)
        if language == "da" or voice.startswith("da_"):
            da_voice = "da_natural" if voice == "da_natural" else "da_fast"
            wav = self._synthesize_da(text, speed, da_voice)
            try:
                with wave.open(io.BytesIO(wav), "rb") as w:
                    yield w.readframes(w.getnframes()), w.getframerate()
            except Exception:  # noqa: BLE001
                pass
            return

        # 2. Kyutai Pocket-TTS (25ms Mimi neural streaming, 16x real-time!)
        if voice in POCKET_VOICE_MAP and self.tts_pocket is not None:
            p_voice = POCKET_VOICE_MAP[voice]
            with self.audio_lock:
                for r in self.tts_pocket.generate(
                    text, voice=p_voice, stream=True, streaming_interval=0.35
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    pcm = _float_to_pcm16(np.array(r.audio))
                    sr = int(getattr(r, "sample_rate", 24000) or 24000)
                    if pcm:
                        yield pcm, sr
            return

        # 3. Custom cloned voice OR Sesame Turbo Maya/Miles (Chatterbox-Turbo 4-bit streaming: ~133ms first audio!)
        if voice in ("sesame_turbo", "sesame_miles") or voice.startswith("custom:"):
            ref_key = "sesame"
            ref_path = SESAME_PROMPT_WAV
            if voice == "sesame_miles" and SESAME_MILES_WAV.exists():
                ref_key = "sesame_miles"
                ref_path = SESAME_MILES_WAV
            elif voice.startswith("custom:"):
                vid = voice.split(":", 1)[1]
                cand = CUSTOM_VOICES_DIR / f"{vid}.wav"
                if cand.exists():
                    ref_key = voice
                    ref_path = cand
            with self.audio_lock:
                model = self._ensure_turbo(ref_key=ref_key, ref_path=ref_path)
                if model is not None:
                    for r in model.generate(text, stream=True, streaming_interval=0.25):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        pcm = _float_to_pcm16(np.array(r.audio))
                        sr = int(getattr(r, "sample_rate", 24000) or 24000)
                        if pcm:
                            yield pcm, sr
            return

        # 3. Marvis 250M 8-bit (distilled Sesame CSM streaming: ~447ms first audio)
        if voice == "sesame_marvis":
            model = self._ensure_marvis()
            if model is not None:
                with self.audio_lock:
                    for r in model.generate(
                        text, voice="conversational_a", stream=True, streaming_interval=0.4
                    ):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        pcm = _float_to_pcm16(np.array(r.audio))
                        sr = int(getattr(r, "sample_rate", 24000) or 24000)
                        if pcm:
                            yield pcm, sr
                return

        # 4. Full Sesame CSM-1B streaming
        if voice == "sesame":
            for pcm, sr in self._stream_csm(text, cancel_event):
                yield pcm, sr
            return

        # 5. Kokoro 82M (~60ms full clause, supports voice blends)
        kokoro_voice = KOKORO_VOICE_MAP.get(voice, voice)
        with self.audio_lock:
            for r in self.tts.generate(text, voice=kokoro_voice, speed=speed):
                if cancel_event is not None and cancel_event.is_set():
                    return
                sr = int(getattr(r, "sample_rate", 24000) or 24000)
                arr = _tighten_pauses_array(np.array(r.audio), sr)
                pcm = _float_to_pcm16(arr)
                if pcm:
                    yield pcm, sr

    def synthesize(
        self,
        text: str,
        voice: str = "mia_soft",
        speed: float = 1.0,
        language: str = "en",
        engine: str = "turbo",
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.7,
    ) -> bytes:
        key = (text[:1200], voice, round(float(speed), 2), language, engine,
               round(float(exaggeration), 2), round(float(cfg_weight), 2),
               round(float(temperature), 2))
        hit = self.tts_cache.get(key)
        if hit is not None:
            self.tts_cache.move_to_end(key)
            return hit

        # Podcast quality path: full-precision multilingual Chatterbox. Slower
        # than Turbo, but exaggeration + guidance give real intonation.
        if engine == "multi" and (voice.startswith("custom:") or voice in SESAME_VOICES
                                  or voice in ("sesame_turbo", "sesame_miles")):
            ref_key, ref_path = "sesame", SESAME_PROMPT_WAV
            if voice.startswith("custom:"):
                vid = voice.split(":", 1)[1]
                cand = CUSTOM_VOICES_DIR / f"{vid}.wav"
                if cand.exists():
                    ref_key, ref_path = voice, cand
            import numpy as _np

            with self.audio_lock:
                model, conds = self._ensure_multi(ref_key, ref_path, exaggeration)
                if model is not None and conds is not None:
                    chunks, sr = [], 24000
                    for r in model.generate(
                        text, conds=conds, lang_code=("da" if language == "da" else "en"),
                        exaggeration=float(exaggeration), cfg_weight=float(cfg_weight),
                        temperature=float(temperature), verbose=False,
                    ):
                        chunks.append(_np.array(r.audio))
                        sr = int(getattr(r, "sample_rate", 24000) or 24000)
                    audio = _np.concatenate(chunks) if chunks else _np.zeros(1, dtype=_np.float32)
                    audio = _trim_silence(audio.astype(_np.float32), sr)
                    # Even mouth-to-mouth level between cloned voices, with a
                    # gentle limiter so no host jumps out of the mix.
                    peak = float(_np.percentile(_np.abs(audio), 99.5)) if audio.size else 0.0
                    if peak > 0:
                        audio = _np.tanh(audio * (0.78 / peak))
                    wav = _wav_bytes(audio.astype(_np.float32), sr)
                    self.tts_cache[key] = wav
                    while len(self.tts_cache) > 128:
                        self.tts_cache.popitem(last=False)
                    return wav

        if language == "da" or voice.startswith("da_"):
            da_voice = "da_natural" if voice == "da_natural" else "da_fast"
            wav = self._synthesize_da(text, speed, da_voice)
        elif voice in POCKET_VOICE_MAP or voice in SESAME_VOICES or voice.startswith("custom:"):
            chunks = []
            sr = 24000
            for pcm, rate in self.stream_tts_pcm(text, voice=voice, speed=speed, language=language):
                chunks.append(pcm)
                sr = rate
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(b"".join(chunks) or b"\x00\x00")
            wav = buf.getvalue()
        else:
            kokoro_voice = KOKORO_VOICE_MAP.get(voice, voice)
            chunks = []
            sample_rate = 24000
            with self.audio_lock:
                for r in self.tts.generate(text, voice=kokoro_voice, speed=speed):
                    chunks.append(np.array(r.audio))
                    sample_rate = int(getattr(r, "sample_rate", sample_rate) or sample_rate)
            audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
            wav = _wav_bytes(_tighten_pauses_array(audio, sample_rate), sample_rate)

        self.tts_cache[key] = wav
        while len(self.tts_cache) > 128:
            self.tts_cache.popitem(last=False)
        return wav

    def _stream_csm(self, text: str, cancel_event: Optional[threading.Event] = None) -> Iterator[tuple[bytes, int]]:
        if self.csm is None:
            from mlx_audio.tts.utils import load_model as load_tts

            t = time.time()
            log("loading Sesame CSM-1B voice...")
            self.csm = load_tts(str(CSM_PATH))
            log(f"  Sesame voice ready in {time.time() - t:.1f}s")
        if self.csm_ref_text is None:
            with self.audio_lock:
                if self.asr_fast is not None:
                    self.csm_ref_text = (self.asr_fast.generate(str(SESAME_PROMPT_WAV)).text or "").strip()
                elif self.asr is not None:
                    self.csm_ref_text = (
                        self.asr.generate(str(SESAME_PROMPT_WAV), language="en", transcript_mode="clean").text or ""
                    ).strip()
        with self.audio_lock:
            for r in self.csm.generate(
                text,
                ref_audio=str(SESAME_PROMPT_WAV),
                ref_text=self.csm_ref_text,
                stream=True,
                streaming_interval=0.5,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    return
                pcm = _float_to_pcm16(np.array(r.audio))
                sr = int(getattr(r, "sample_rate", 24000) or 24000)
                if pcm:
                    yield pcm, sr

    def _synthesize_da(self, text: str, speed: float = 1.0, voice: str = "da_natural") -> bytes:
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
                    r = next(
                        iter(
                            self.tts_da.generate(
                                text,
                                ref_audio=str(da_ref),
                                lang_code="da",
                                exaggeration=0.35,
                                speed=speed,
                            )
                        )
                    )
                sr = int(getattr(r, "sample_rate", 24000) or 24000)
                return _wav_bytes(_tighten_pauses_array(np.array(r.audio), sr), sr)
            except Exception as e:  # noqa: BLE001
                log("natural Danish voice failed, falling back:", e)
        # In-process Piper Danish (~25ms, 8.5x faster than subprocess!)
        if self.piper_da is not None:
            try:
                from piper.config import SynthesisConfig

                syn_cfg = SynthesisConfig(length_scale=round(1.0 / max(speed, 0.5), 3))
                pcm_parts = []
                sr = 22050
                with self.audio_lock:
                    for ch in self.piper_da.synthesize(text, syn_config=syn_cfg):
                        sr = getattr(ch, "sample_rate", sr) or sr
                        pcm_parts.append(ch.audio_int16_bytes)
                raw = b"".join(pcm_parts)
                if raw:
                    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    return _wav_bytes(_tighten_pauses_array(arr, sr), sr)
            except Exception as e:  # noqa: BLE001
                log("in-process piper failed, falling back:", e)

        import sys

        piper = PIPER_DA_ONNX
        exe = Path(sys.executable).parent / "piper"
        if piper.exists() and exe.exists():
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                out = f.name
            try:
                p = subprocess.run(
                    [
                        str(exe), "-m", str(piper), "-f", out,
                        "--length-scale", str(round(1.0 / max(speed, 0.5), 3)),
                        "--sentence-silence", "0.12",
                    ],
                    input=text.encode(),
                    capture_output=True,
                    timeout=120,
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
                check=True,
                capture_output=True,
            )
            return Path(out).read_bytes()
        finally:
            try:
                os.unlink(out)
            except OSError:
                pass

    # -- Local Vision (MedGemma 1.5 4B via mlx-vlm, lazy-loaded) ------------
    def analyze_image(self, image_bytes: bytes, prompt: str = "What do you see? Reply briefly and naturally out loud.") -> str:
        from PIL import Image
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm import load as load_vlm
        from mlx_vlm.prompt_utils import apply_chat_template

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Resize to max 768px for crisp fast local vision (~1.1s)
        img.thumbnail((768, 768))
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img.save(f, format="JPEG", quality=86)
            img_path = f.name

        try:
            with self.lm_lock:
                if self.vlm is None:
                    t = time.time()
                    log("loading MedGemma 1.5 4B vision encoder (mlx-vlm)...")
                    self.vlm = load_vlm(str(MEDGEMMA_4B_PATH))
                    log(f"  vision ready in {time.time() - t:.1f}s")
                vmodel, vproc = self.vlm
                q = (prompt or "Describe what you see warmly and naturally in 1-2 short spoken sentences.").strip()
                formatted = apply_chat_template(vproc, vmodel.config, q, num_images=1)
                res = vlm_generate(vmodel, vproc, formatted, image=[img_path], max_tokens=110, verbose=False)
                text = getattr(res, "text", str(res))
                return (text or "").strip()
        finally:
            try:
                os.unlink(img_path)
            except OSError:
                pass
