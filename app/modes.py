"""Modes for Mia: companion, podcast, sleep, and intelligent auto-switching.

Podcast mode turns a topic into a two-host episode rendered with two different
local voices; sleep mode is a slow, quiet, question-free companion; auto mode
picks between them from the text and the time of day.
"""
from __future__ import annotations

import io
import re
import wave
from datetime import datetime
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


def cast_hosts(cast: str = "duo") -> list[dict]:
    return PODCAST_CASTS.get(cast, PODCAST_CASTS["duo"])["hosts"]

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


def podcast_system_prompt(style: str = "waveform", topic: str = "", hosts: Optional[list[dict]] = None) -> str:
    style_text = PODCAST_STYLES.get(style, PODCAST_STYLES["waveform"])
    hosts = hosts or cast_hosts("duo")
    names = [h["name"] for h in hosts]
    roster = "\n".join(f"- {h['name']}: {h['vibe']}" for h in hosts)
    fmt = "\n".join(f"{n}: ..." for n in names)
    return (
        f"You are the writer for Mia's conversation podcast with {len(names)} hosts. "
        f"Topic: {topic or 'a curious tech story'}.\n{style_text}\n"
        f"Hosts (each speaks in their own voice):\n{roster}\n"
        "Write the episode as dialogue lines in exactly this format, one line per turn, no other text:\n"
        f"{fmt}\n"
        f"Requirements: {max(8, len(names) * 2)}-{len(names) * 3} turns total, each host speaks at least "
        "twice, no host speaks twice in a row, each turn 8-35 words, plain speakable text "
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


def stitch(wavs: Iterable[bytes], gap_ms: int = 260) -> bytes:
    """Join WAVs with a short silence between speakers, mono 16-bit."""
    parts, rate = [], 24000
    for wav in wavs:
        frames, sr = _wav_frames(wav)
        rate = sr
        parts.append(frames)
        parts.append(b"\x00\x00" * int(sr * gap_ms / 1000))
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
