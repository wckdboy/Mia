"""Modes for Mia: companion, podcast, sleep, and intelligent auto-switching.

Podcast mode turns a topic into a two-host episode rendered with two different
local voices; sleep mode is a slow, quiet, question-free companion; auto mode
picks between them from the text and the time of day.
"""
from __future__ import annotations

import io
import json
import re
import wave
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

MODES = {
    "companion": {
        "label": "Companion",
        "description": "Warm everyday friend.",
        "tone": "warm",
        "speed": 1.0,
    },
    "podcast": {
        "label": "Podcast",
        "description": "Two hosts riffing on a topic.",
        "tone": "grok",
        "speed": 1.0,
    },
    "sleep": {
        "label": "Sleep",
        "description": "Slow, quiet, no questions.",
        "tone": "sleep",
        "speed": 0.82,
    },
}

SLEEP_PROMPT = (
    "You are Mia in sleep-talk mode, speaking very softly into a dark room. "
    "Speak slowly and quietly in short, soothing sentences with soft pauses between thoughts. "
    "Never ask questions, never exclaim, never give instructions or warnings. "
    "Drift gently: a calming image, a slow story, a soft observation, then silence. "
    "Two or three short sentences is plenty."
)

PODCAST_STYLES = {
    "waveform": (
        "Style: Waveform. Two tech journalists who are close friends. Brisk, wry, "
        "strong opinions held lightly. They interrupt, joke, and land a real insight every few lines."
    ),
    "decoder": (
        "Style: Decoder. Nerdy deep-dive. They explain how the thing actually works, "
        "with sharp analogies, concrete numbers, and a little righteous scepticism."
    ),
    "vergecast": (
        "Style: The Vergecast. Loose, funny, chaotic in a charming way. "
        "They go on tangents, tease each other, and somehow still explain the story."
    ),
    "assistant": (
        "Style: quiet late-night assistants comparing notes. Soft, unhurried, gentle wonder; "
        "close mics, low voices, no hype."
    ),
}

PODCAST_HOSTS = {
    "A": (
        "You are Host A on a two-person conversation podcast. Warm, quick, curious; you steer the episode. "
        "Speak in 1-3 short spoken sentences per turn, never more than 45 words. "
        "Address Host B by name occasionally, and hand the conversation back at the end of your turn."
    ),
    "B": (
        "You are Host B on a two-person conversation podcast. Dry, precise, a little contrarian; you add facts, "
        "push back, and make jokes. Speak in 1-3 short spoken sentences per turn, never more than 45 words."
    ),
}

DEFAULT_VOICES = {"A": "sesame_turbo", "B": "pocket_marius"}

# Casts are matched to each host archetype using measured voice features
# (median f0, words/sec, spectral centroid, RMS variation) - not voice clones.
# f0 / rate figures are from tests/analyse_voices.py on this machine.
PODCAST_CASTS = {
    "duo": {
        "label": "Two hosts",
        "hosts": [
            {"name": "Mia", "voice": "sesame_turbo", "f0": 209, "rate": 2.86,
             "vibe": "warm host who steers the episode"},
            {"name": "Marius", "voice": "pocket_marius", "f0": 150, "rate": 3.89,
             "vibe": "dry co-host who pushes back"},
        ],
    },
    "waveform": {
        "label": "Waveform five",
        # Closest measured local voice per host, chosen by pitch/pace/energy.
        "hosts": [
            {"name": "Marques", "voice": "am_michael", "f0": 119, "rate": 3.30,
             "vibe": "calm anchor, low measured pitch, authoritative but never loud"},
            {"name": "David", "voice": "sesame_miles", "f0": 127, "rate": 3.47,
             "vibe": "warm, very expressive, quick to get excited about a detail"},
            {"name": "Andrew", "voice": "pocket_alba", "f0": 129, "rate": 3.19,
             "vibe": "dry, low-variation delivery, deadpan jokes"},
            {"name": "Adam", "voice": "pocket_marius", "f0": 149, "rate": 3.89,
             "vibe": "fastest talker, playful, always the first to riff"},
            {"name": "Ellis", "voice": "mia_bright", "f0": 177, "rate": 3.60,
             "vibe": "bright producer energy, cuts in with the practical angle"},
        ],
    },
}


# Casts created at runtime (e.g. cloned from a downloaded podcast) live in
# data/casts.json so they survive restarts and never edit source code.
CASTS_FILE = Path(__file__).resolve().parent.parent / "data" / "casts.json"
_CAST_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")


def _custom_casts() -> dict:
    try:
        raw = json.loads(CASTS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out = {}
    for cid, c in raw.items():
        if not _CAST_ID.match(str(cid)) or not isinstance(c, dict):
            continue
        hosts = c.get("hosts")
        if isinstance(hosts, list) and hosts and all(isinstance(h, dict) and h.get("name") for h in hosts):
            out[cid] = {"label": str(c.get("label") or cid), "hosts": hosts, "custom": True}
    return out


def all_casts() -> dict:
    out = {k: dict(v, custom=False) for k, v in PODCAST_CASTS.items()}
    out.update(_custom_casts())
    return out


def cast_hosts(cast: str = "duo") -> list[dict]:
    casts = all_casts()
    return casts.get(cast, casts["duo"])["hosts"]


def save_cast(cast_id: str, label: str, hosts: list[dict]) -> dict:
    if not _CAST_ID.match(str(cast_id or "")):
        raise ValueError("cast id must be 2-32 chars: a-z 0-9 _ -")
    clean = []
    for h in hosts or []:
        name = str(h.get("name") or "").strip()[:32]
        voice = str(h.get("voice") or "").strip()
        if not name or not voice:
            continue
        entry = {"name": name, "voice": voice}
        for key in ("vibe", "f0", "rate", "speed", "engine", "exaggeration",
                    "seconds", "purity", "sample"):
            if h.get(key) not in (None, ""):
                entry[key] = h[key]
        clean.append(entry)
    if not clean:
        raise ValueError("a cast needs at least one host with a name and voice")
    data = _custom_casts()
    data[cast_id] = {"label": (label or cast_id)[:64], "hosts": clean}
    CASTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CASTS_FILE.write_text(json.dumps(data, indent=2) + "\n")
    return {"id": cast_id, "label": (label or cast_id)[:64], "hosts": clean, "custom": True}


def delete_cast(cast_id: str) -> bool:
    data = _custom_casts()
    if cast_id not in data:
        return False
    data.pop(cast_id)
    CASTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    CASTS_FILE.write_text(json.dumps(data, indent=2) + "\n")
    return True

_SLEEP_WORDS = re.compile(
    r"\b(can'?t sleep|insomnia|sleep|bed|tired|exhausted|sleepy|night|nightmare|"
    r"relax|relaxing|calm me|soothe|soothing|stress|stressed|anxious|anxiety|wind down)\b",
    re.I,
)
_PODCAST_WORDS = re.compile(
    r"\b(podcast|episode|episodes|show|two hosts|hosts|interview|riff|riffing|banter|"
    r"waveform|decoder|vergecast|asmr|discussion|debate)\b",
    re.I,
)


def classify(text: str, hour: Optional[int] = None) -> str:
    """Pick the best mode for a message. Explicit words win over the clock."""
    t = (text or "").strip()
    if _PODCAST_WORDS.search(t):
        return "podcast"
    if _SLEEP_WORDS.search(t):
        return "sleep"
    h = datetime.now().hour if hour is None else hour
    if h >= 22 or h < 6:
        return "sleep"
    return "companion"


def sleep_prompt() -> str:
    return SLEEP_PROMPT


def podcast_system_prompt(style: str = "waveform", topic: str = "",
                          hosts: Optional[list[dict]] = None, turns: int = 0) -> str:
    style_text = PODCAST_STYLES.get(style, PODCAST_STYLES["waveform"])
    hosts = hosts or cast_hosts("duo")
    names = [h["name"] for h in hosts]
    roster = "\n".join(f"- {h['name']}: {h.get('vibe') or 'co-host'}" for h in hosts)
    fmt = "\n".join(f"{n}: ..." for n in names)
    return (
        f"You are the writer for Mia's conversation podcast with {len(names)} hosts. "
        f"Topic: {topic or 'a curious tech story'}.\n{style_text}\n"
        f"Hosts (each speaks in their own voice):\n{roster}\n"
        "Write the episode as dialogue lines in exactly this format, one line per turn, no other text:\n"
        f"{fmt}\n"
        f"Requirements: {max(8, turns or len(names) * 2)}"
        f"-{max(10, (turns or len(names) * 2) + max(2, len(names)))} turns total, each host speaks at least "
        "twice, no host speaks twice in a row, each turn 7-32 words, plain speakable text "
        "with no markdown, no stage directions, no headings, no asterisks. "
        "Let them interrupt, disagree and joke like real friends. "
        "Open with a punchy hook and end with a natural sign-off."
    )


def parse_script(text: str, names: Optional[list[str]] = None) -> list[dict]:
    """Parse 'Name: ...' or 'A: ...' lines into turns, tolerating noise."""
    turns: list[dict] = []
    known = [n for n in (names or []) if n] or ["A", "B"]
    for raw in (text or "").splitlines():
        line = raw.strip().strip("*_`#")
        if not line:
            continue
        speaker = None
        for n in known:
            m = re.match(rf"^(?:host\s*)?{re.escape(n)}\s*(?:\([^)]*\))?\s*[:：-]\s*(.+)$", line, re.I)
            if m:
                speaker, body = n, m.group(1)
                break
        if speaker is None:
            m = re.match(r"^(?:host\s*)?([A-E])\s*(?:\([^)]*\))?\s*[:：-]\s*(.+)$", line, re.I)
            if not m:
                continue
            speaker, body = m.group(1).upper(), m.group(2)
        body = re.sub(r"\s+", " ", body).strip(" *")
        if len(body) < 2:
            continue
        turns.append({"speaker": speaker, "text": body})
    return turns[:30]


def _wav_frames(wav: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate()


def turn_gap(prev_text: str, next_text: str, index: int) -> int:
    """Silence between two turns, in ms.

    Real conversation is not a fixed gap: a quickback-and-forth is ~250 ms, a
    new thought is ~600 ms, and a topic change gets a real beat. The values
    carry small deterministic jitter so no two joins sound machine-even.
    """
    import random

    rng = random.Random(f"{prev_text[:40]}|{next_text[:40]}|{index}")
    prev = (prev_text or "").rstrip()
    nxt = (next_text or "").lstrip()
    gap = 380
    if prev.endswith("?"):
        gap = 330                      # answers come fast
    elif prev.endswith("!"):
        gap = 300
    if re.match(r"^(and|but|so|right|yeah|okay|well|i mean)\b", nxt, re.I):
        gap -= 90                      # continuation, not a new thought
    if re.search(r"\b(anyway|moving on|the other thing|speaking of)\b", nxt, re.I):
        gap += 240                     # explicit topic shift
    if index and index % 7 == 6:
        gap += 180                     # an occasional breath / beat
    gap += rng.randint(-45, 65)
    return max(210, min(900, gap))


def stitch(wavs: Iterable[bytes], gap_ms: int | Iterable[int] = 260) -> bytes:
    """Join WAVs with silence between speakers, mono 16-bit."""
    wavs = list(wavs)
    gaps = list(gap_ms) if not isinstance(gap_ms, int) else [gap_ms] * len(wavs)
    parts, rate = [], 24000
    for i, wav in enumerate(wavs):
        frames, sr = _wav_frames(wav)
        rate = sr
        parts.append(frames)
        parts.append(b"\x00\x00" * int(sr * (gaps[i] if i < len(gaps) else 260) / 1000))
    if not parts:
        return b""
    pcm = b"".join(parts)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()
