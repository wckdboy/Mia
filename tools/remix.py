"""Mixer prototype: turn five stitched reads into a room.

Renders (or reuses) per-turn audio, then applies what a TTS engine does not:

  * per-turn loudness matched before mixing, programme mastered to -16 LUFS / -1 dBTP
  * a continuous room-tone bed at -47 dBFS under the whole episode
  * 20 ms edge fades on zero crossings, so a join is a change of speaker, not of space
  * back-channels ("mm-hm", "right", "yeah") rendered once per host and ducked
    -15 dB under the speaker they answer
  * interrupts: the next turn starts 40-80 ms before the previous one ends when
    the script marks it (a turn that starts with [interrupt]) or the line reads
    like one ("but", "no", "wait", "and", "so")

Everything is in one numpy timeline at 24 kHz; ffmpeg does the final loudness
master and the AAC encode.

    .venv/bin/python tools/remix.py --episode data/podcasts/<id>.json \
        --out samples/remix-<id>.m4a

The episode JSON comes from /api/podcast; it carries the cast and the turns.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

SR = 24000
ROOM_DBFS = -62.0  # only used if data/atmos has not been harvested
TURN_TARGET_LUFS = -20.0
BC_GAIN_DB = -15.0
CROSSFADE_MS = 20
INTERRUPT_RATE = 0.10          # share of joins that get an overlap
INTERRUPT_MS = (40, 80)

BACKCHANNELS = {
    "neutral": ("Mm-hm.", "Right.", "Yeah.", "Sure."),
    "warm": ("Mm.", "Right, right.", "Yeah, exactly.", "Ha."),
}

import modes  # noqa: E402  (app/ is on sys.path)
from text_utils import clean_for_speech  # noqa: E402


# ---------------------------------------------------------------- loudness

def lufs(x: np.ndarray) -> float:
    """Integrated loudness of a float array via ffmpeg's ebur128."""
    if x.size < SR // 4:
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
        return 20 * np.log10(rms) - 3.0        # rough for sub-250 ms fragments
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, x, SR, subtype="PCM_16")
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", f.name,
             "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True)
    m = re.findall(r"I:\s+(-?[0-9.]+) LUFS", p.stderr)
    return float(m[-1]) if m else -70.0


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def fit_to_lufs(x: np.ndarray, target: float) -> np.ndarray:
    cur = lufs(x)
    g = db_to_gain(target - cur)
    return (x * g).astype(np.float32)


# ---------------------------------------------------------------- shaping

def edge_fade(x: np.ndarray, ms: int = CROSSFADE_MS) -> np.ndarray:
    n = max(1, int(SR * ms / 1000))
    if x.size < 2 * n:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def trim_silence(x: np.ndarray, thresh_db: float = -50.0, pad_ms: int = 15) -> np.ndarray:
    if x.size == 0:
        return x
    env = np.abs(x)
    # 10 ms RMS envelope
    k = max(1, int(SR * 0.01))
    env = np.convolve(env, np.ones(k) / k, mode="same")
    idx = np.where(env > db_to_gain(thresh_db))[0]
    if idx.size == 0:
        return x
    pad = int(SR * pad_ms / 1000)
    a = max(0, idx[0] - pad)
    b = min(x.size, idx[-1] + pad)
    return x[a:b]


def room_bed(n: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Room tone: the hosts' own, if tools/atmos.py has harvested it.

    The synthetic version below sits ~7 dB hot at 600-1300 Hz against real
    room tone, which is the band that reads as hiss under speech rather than as
    a room. `atmos.py harvest` cuts 45 s of real silence from real episodes
    and this loops it.

    `sr` must be the rate of the bus this lands in. The tone is stored at
    24 kHz; a mix assembled at 44.1 kHz used to play those samples back
    unchanged, which sped the bed up by 1.84x and shifted it an octave up --
    a thin hiss instead of a room.
    """
    tone = ROOT / "data/atmos/roomtone.wav"
    if tone.exists():
        y, tone_sr = sf.read(str(tone), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if tone_sr != sr:
            import librosa
            y = librosa.resample(y, orig_sr=tone_sr, target_sr=sr,
                                 res_type="soxr_hq")
        y = np.asarray(y, np.float32)
        if n <= len(y):
            a = int(rng.integers(0, max(1, len(y) - n)))
            return y[a:a + n].copy()
        reps = int(np.ceil(n / len(y))) + 1
        return np.tile(y, reps)[:n].astype(np.float32)
    from scipy.signal import lfilter

    white = rng.standard_normal(n).astype(np.float32)
    # one-pole low-pass twice: a plausible small-room hiss
    b, a = [0.06], [1.0, -0.94]
    y = lfilter(b, a, white).astype(np.float32)
    y /= (np.sqrt(np.mean(y ** 2)) + 1e-12)
    return (y * db_to_gain(ROOM_DBFS)).astype(np.float32)


def is_interrupt(prev: dict, nxt: dict) -> bool:
    text = (nxt.get("text") or "").strip()
    if text.lower().startswith("[interrupt]"):
        return True
    if re.match(r"^(but|no|wait|and|so|right|hold on)\b", text, re.I) and \
            (prev.get("text") or "").rstrip()[-1:] not in "?!":
        return True
    return False


# ---------------------------------------------------------------- rendering

def render_turns(eng, turns, by_name, cache_dir: Path, engine_override=None):
    """Per-turn wavs, cached by (text, voice, engine, exaggeration)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for i, t in enumerate(turns):
        voice, speed, engine, exag = by_name.get(t["speaker"], by_name["__first__"])
        engine = engine_override or engine
        import hashlib
        key = hashlib.sha1(
            f"{t['text']}|{voice}|{engine}|{exag}|{speed}".encode()).hexdigest()[:16]
        wav = cache_dir / f"{key}.wav"
        if not wav.exists():
            data = eng.synthesize(clean_for_speech(t["text"], keep_paralinguistic=True),
                                  voice, speed=speed, engine=engine, exaggeration=exag)
            wav.write_bytes(data)
        y, sr = sf.read(wav, dtype="float32")
        if sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        out.append((t, y, voice))
        print(f"  {i + 1}/{len(turns)} {t['speaker']}: {t['text'][:60]}", flush=True)
    return out


def mix(eng, rendered, hosts, seed: int = 7):
    rng = np.random.default_rng(seed)
    # back-channel bank per host
    name_to_voice = {h["name"]: h["voice"] for h in hosts}

    pieces: list[np.ndarray] = []
    cursor = 0.0                            # seconds
    events = []                              # (start, end, speaker)
    for i, (t, y, voice) in enumerate(rendered):
        y = trim_silence(edge_fade(y, ms=8))
        y = fit_to_lufs(y, TURN_TARGET_LUFS)
        if i == 0:
            start = 0.0
        else:
            prev_t, prev_y, _ = rendered[i - 1]
            gap_ms = modes.turn_gap(prev_t["text"], t["text"], i - 1)
            start = cursor + gap_ms / 1000.0
            if is_interrupt(prev_t, t):
                start = max(0.0, cursor - rng.uniform(*INTERRUPT_MS) / 1000.0)
        events.append((start, start + y.size / SR, t["speaker"]))
        pieces.append((start, y))
        cursor = start + y.size / SR

    total = int((cursor + 1.0) * SR)
    bus = np.zeros(total, dtype=np.float32)

    # room bed first, so speech sits in it
    bus += room_bed(total, rng)

    # back-channels: at most one per 8 s, never under the same speaker
    bc_cache: dict[tuple[str, str], np.ndarray] = {}
    t_now = 0.0
    while t_now < cursor:
        t_now += rng.uniform(8, 18)
        ev = next((e for e in events if e[0] <= t_now <= e[1]), None)
        if not ev or (ev[1] - ev[0]) < 1.5:
            continue
        speaker = ev[2]
        others = [n for n in name_to_voice if n != speaker]
        if not others:
            continue
        who = rng.choice(others)
        line = rng.choice(BACKCHANNELS["neutral"])
        key = (who, line)
        if key not in bc_cache:
            raw = eng.synthesize(clean_for_speech(line, keep_paralinguistic=True),
                                  name_to_voice[who], engine="turbo", exaggeration=0.4)
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                f.write(raw)
                y, sr = sf.read(f.name, dtype="float32")
            bc_cache[key] = y * db_to_gain(BC_GAIN_DB)
        bc = bc_cache[key]
        at = int(t_now * SR)
        if at + bc.size < bus.size:
            bus[at:at + bc.size] += bc

    for start, y in pieces:
        at = int(start * SR)
        bus[at:at + y.size] += y

    peak = float(np.max(np.abs(bus)))
    if peak > 0.99:
        bus *= 0.99 / peak
    return bus, cursor


def master(wav: Path, out: Path) -> dict:
    """Two-pass loudnorm to -16 LUFS / -1 dBTP, then AAC."""
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(wav),
         "-af", "loudnorm=I=-16:TP=-1:LRA=11:print_format=json",
         "-f", "null", "-"], capture_output=True, text=True)
    try:
        m = json.loads(p.stderr[p.stderr.rindex("{"):p.stderr.rindex("}") + 1])
    except Exception:
        m = {}
    if m:
        af = (f"loudnorm=I=-16:TP=-1:LRA=11:measured_I={m['input_i']}:"
              f"measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
              f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    else:
        af = "loudnorm=I=-16:TP=-1:LRA=11"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
                    "-af", af, "-ar", "48000", "-c:a", "aac", "-b:a", "256k",
                    str(out)], check=True)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True, help="episode JSON from /api/podcast")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cast", default=None, help="override the cast name")
    ap.add_argument("--engine", default=None, help="override every host's engine")
    ap.add_argument("--cache", default="data/remix_cache")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    ep = json.loads(Path(args.episode).read_text())
    hosts = ep["hosts"] if not args.cast else modes.cast_hosts(args.cast)
    turns = ep["turns"]
    by_name = {h["name"]: (h["voice"], float(h.get("speed") or 1.0),
                           str(h.get("engine") or "multi"),
                           float(h.get("exaggeration") or 0.5)) for h in hosts}
    by_name["__first__"] = next(iter(by_name.values()))

    print(f"{len(turns)} turns, {len(hosts)} hosts, engine={args.engine or 'per-host'}")
    from engines import Engines
    eng = Engines()
    rendered = render_turns(eng, turns, by_name, Path(args.cache), args.engine)
    bus, seconds = mix(eng, rendered, hosts, args.seed)
    raw = Path(tempfile.mkstemp(suffix=".wav")[1])
    sf.write(raw, bus, SR, subtype="PCM_24")
    stats = master(raw, Path(args.out))
    raw.unlink(missing_ok=True)
    print(json.dumps({"out": args.out, "audio_s": round(seconds, 1),
                      "lufs_before": stats.get("input_i"),
                      "true_peak_before": stats.get("input_tp")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
