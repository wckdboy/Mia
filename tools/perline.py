"""Render an episode one line at a time, then put it in a room.

Why not a whole-scene render: Drama 3 loses the cast in a long scene (measured:
39% top-1 over 56 segments, and 20 of 23 "David" turns were David). Each line
solo keeps that host's timbre, and ChatterboxVC on a clean solo source measures
0.80 identity against the host's held-out corpus, versus 0.68 when the source
came out of the five-voice scene.

So: Drama renders one turn with that host's reference -> VC re-voices it with
the same reference -> LTAS match -> per-turn loudness -> a timeline with real
gaps, overlaps on cut-offs, breaths in the quiet, back-channels from the other
hosts, a shared room, and a final -16 LUFS master.

    .venv/bin/python tools/perline.py --episode data/podcasts/m5-real.json \
        --out samples/perline.m4a
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "app"))

SR = 24000
PAN = {"Marques": -0.16, "Andrew": 0.30, "David": -0.34, "Ellis": 0.36, "Adam": 0.02}
REVERB_DB = -18.0  # wet return; set by --wet for A/B
EARLY_DB = -16.0
BLEED = 0.035
FLOOR_SCALE = 1.0  # room bed under speech; set by --floor for A/B
BREATH_DBFS = -34.0
BC_GAIN_DB = -17.0
BC_UNDER_DB = -25.0


# ---------------------------------------------------------------- helpers

def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20.0))


def load_mono(path: Path, sr: int | None = None) -> np.ndarray:
    sr = sr or SR
    import subprocess

    tmp = Path(tempfile.mkdtemp()) / "x.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                    "-ac", "1", "-ar", str(sr), str(tmp)], check=True)
    y, _ = sf.read(str(tmp), dtype="float32")
    return np.asarray(y, dtype=np.float32).reshape(-1)


def trim(x: np.ndarray, thresh_db: float = -46.0, pad_ms: int = 25) -> np.ndarray:
    k = max(1, int(0.01 * SR))
    env = np.convolve(np.abs(x), np.ones(k) / k, mode="same")
    idx = np.where(env > db_to_gain(thresh_db))[0]
    if idx.size == 0:
        return x
    a = max(0, idx[0] - int(pad_ms / 1000 * SR))
    b = min(x.size, idx[-1] + int(pad_ms / 1000 * SR))
    return x[a:b]


def norm_lufs(x: np.ndarray, target: float) -> np.ndarray:
    from remix import fit_to_lufs

    return fit_to_lufs(trim(x), target)


def pan_gains(pos: float) -> tuple[float, float]:
    a = (pos + 1.0) * math.pi / 4
    return math.cos(a), math.sin(a)


def room_ir(seed: int = 3, dur: float = 0.30, predelay: float = 0.012) -> np.ndarray:
    from scipy.signal import lfilter

    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    ir = rng.standard_normal(n) * np.exp(-t / 0.075)
    ir = lfilter([1.0, -0.90], [1.0], ir).astype(np.float32)
    ir[:int(predelay * SR)] = 0.0
    return (ir / (np.sqrt((ir ** 2).sum()) + 1e-9)).astype(np.float32)


def breath(rng: np.random.Generator, dur: float = 0.2) -> np.ndarray:
    from scipy.signal import butter, lfilter

    n = max(1, int(dur * SR))
    t = np.arange(n) / SR
    y = lfilter(*butter(2, [340 / (SR / 2), 2600 / (SR / 2)], btype="band"),
                rng.standard_normal(n)).astype(np.float32)
    env = np.minimum(1.0, t / 0.05) * np.exp(-np.maximum(0.0, t - 0.05) / 0.09)
    y = y * env
    return (y / (np.abs(y).max() + 1e-9) * db_to_gain(BREATH_DBFS)).astype(np.float32)


def cut_off(text: str) -> bool:
    return text.rstrip().endswith(("\u2014", "\u2026", "...", "-"))


# Real words/second per host, median over the labelled corpus (clips > 1.5 s).
# Drama reads ~20-35 % slower than the hosts actually talk, which is the single
# loudest "this is not them" cue after timbre, so each turn is fitted back.
TARGET_WPS = {"Marques": 4.08, "Andrew": 3.87, "David": 3.80,
              "Ellis": 3.85, "Adam": 3.93}

# Real hosts do not hold one rate. Across a host's own corpus the 10th and 90th
# percentile of words/second sit ~20-25 % either side of the median, because a
# reaction is clipped and a careful explanation is not. Fitting every line to
# exactly the median removes that, which reads as a metronome. Each turn gets a
# target drawn from a seeded spread instead, and the strength only shrinks the
# correction, so Drama's own variation survives.
#
# 0.12 was half the corpus spread: the delivered episode ran 3.44-4.22 wps
# against the hosts' 3.08-5.11. 0.22 restores the width the corpus shows.
WPS_SIGMA = 0.17

# The fitted median is still a touch quicker than the hosts sound to a
# listener, because a clipped clip reads faster than a whole sentence. Nudge
# every target down a few percent so the base pace is unhurried and the
# spread above/below it does the emphasis.
PACE_SCALE = 0.94


def turn_target(speaker: str, text: str, index: int) -> float:
    base = TARGET_WPS.get(speaker)
    if not base:
        return 0.0
    words = len(text.split())
    z = np.random.default_rng(1000 + index * 37 + sum(map(ord, speaker))).standard_normal()
    # The pace should follow the line, not a hash: a clipped reaction and an
    # excited question are quick, a long careful explanation is not.
    bias = 0.0
    if words <= 7:
        bias -= 0.07
    if text.rstrip().endswith(("?", "!")):
        bias -= 0.05
    if cut_off(text):
        bias += 0.07
    if text.count(",") >= 3 or words >= 30:
        bias += 0.07
    return base * PACE_SCALE * (1.0 + bias + WPS_SIGMA * float(np.clip(z, -1.9, 1.9)))


def _atempo(y: np.ndarray, rate: float) -> np.ndarray:
    """One constant WSOLA pass, pitch preserved."""
    import subprocess

    d = Path(tempfile.mkdtemp())
    src, dst = d / "in.wav", d / "out.wav"
    sf.write(str(src), y, SR, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                    "-filter:a", f"atempo={rate:.4f}", str(dst)], check=True)
    out, _ = sf.read(str(dst), dtype="float32")
    for p in (src, dst):
        p.unlink(missing_ok=True)
    d.rmdir()
    return np.asarray(out, np.float32).reshape(-1)


def best_pause(y: np.ndarray) -> int:
    """Sample index at the middle of the longest pause inside a turn, or 0.

    Splitting there lets the two halves be fitted at different rates without a
    cut in a word.
    """
    hop = int(0.02 * SR)
    n = len(y) // hop
    if n < 20:
        return 0
    rms = np.sqrt((y[:n * hop].reshape(-1, hop) ** 2).mean(1))
    db = 20 * np.log10(rms + 1e-9)
    quiet = db < (float(np.percentile(db, 90)) - 28.0)
    best, i, at = 0, 0, 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        length = (j - i) * 0.02
        pos = (i + j) / 2 / n
        if 0.10 <= length <= 0.9 and 0.30 <= pos <= 0.85 and j - i > best:
            best = j - i
            at = int((i + j) / 2 * hop)
        i = j
    return at if best else 0


def fit_tempo(y: np.ndarray, words: int, speaker: str, strength: float,
              target: float = 0.0) -> np.ndarray:
    """Speed a rendered turn (pitch preserved) toward this line's target rate.

    ffmpeg's WSOLA (`atempo`) keeps the voice intact far better than a phase
    vocoder: same identity score drop is ~0.03 instead of ~0.10.

    One constant ratio for the whole line is what makes a fitted turn read
    evenly: real speech lengthens its last clause and hurries the run-up. So
    split at the longest internal pause and fit the tail 8 % slower than the
    head, which puts a deceleration back at the end where a listener expects
    one, at no cost to identity.
    """
    tgt = target or TARGET_WPS.get(speaker)
    if not tgt or strength <= 0 or words < 3:
        return y
    dur = len(y) / SR
    if dur <= 0.2:
        return y
    rate = tgt / (words / dur)
    rate = 1.0 + (min(max(rate, 0.90), 1.55) - 1.0) * strength
    if abs(rate - 1.0) < 0.015:
        return y
    cut = best_pause(y)
    if cut and dur > 1.2:
        head, tail = y[:cut], y[cut:]
        r_head = min(1.6, rate * 1.04)
        r_tail = max(0.85, rate * 0.95)
        return np.concatenate([_atempo(head, r_head), _atempo(tail, r_tail)])
    return _atempo(y, rate)


# ---------------------------------------------------------------- rendering

def load_cast() -> dict[str, dict]:
    refs = json.loads((ROOT / "data/refs/refs.json").read_text())
    chosen = json.loads((ROOT / "data/refs/chosen.json").read_text()) \
        if (ROOT / "data/refs/chosen.json").exists() else {}
    out = {}
    for name, rs in refs.items():
        if not rs:
            continue
        tag = chosen.get(name)
        r = next((x for x in rs if Path(x["wav"]).stem == tag), rs[0])
        out[name] = {"wav": ROOT / r["wav"],
                     "text": (ROOT / r["txt"]).read_text().strip()}
    return out


def render_drama(turns: list[dict], cast: dict[str, dict], cache: Path,
                 fresh: bool = False) -> int:
    """Drama, one turn at a time (app venv: needs mlx_audio)."""
    from mlx_audio.tts.utils import load_model

    cache.mkdir(parents=True, exist_ok=True)
    model = load_model(ROOT / "models/drama-3-4bit")
    n = 0
    for i, t in enumerate(turns):
        name = t["speaker"]
        if name not in cast:
            continue
        raw = cache / f"{i:03d}-drama.wav"
        if raw.exists() and not fresh:
            continue
        ref = cast[name]
        pieces = [np.asarray(r.audio, dtype=np.float32).reshape(-1)
                  for r in model.generate(t["text"], ref_audio=str(ref["wav"]),
                                          ref_text=ref["text"])]
        y = np.concatenate(pieces) if pieces else np.zeros(1, np.float32)
        sf.write(str(raw), y, 44100)
        n += 1
        print(f"  drama {i:02d} {name:8} {len(y)/44100:5.1f}s {t['text'][:42]!r}", flush=True)
    return n


def voice_drama(turns: list[dict], cast: dict[str, dict], cache: Path,
                fresh: bool = False) -> int:
    """ChatterboxVC, same reference (throwaway venv: needs chatterbox)."""
    from chatterbox.vc import ChatterboxVC

    vc = ChatterboxVC.from_pretrained("mps")
    n = 0
    for i, t in enumerate(turns):
        name = t["speaker"]
        if name not in cast:
            continue
        raw = cache / f"{i:03d}-drama.wav"
        voc = cache / f"{i:03d}-vc.wav"
        if not raw.exists():
            continue
        if voc.exists() and not fresh:
            continue
        w = vc.generate(str(raw), target_voice_path=str(cast[name]["wav"]))
        sf.write(str(voc), np.asarray(w.squeeze(0).cpu().numpy(), np.float32), vc.sr)
        n += 1
        print(f"  vc    {i:02d} {name:8}", flush=True)
    return n


# ---------------------------------------------------------------- timeline

def build(items: list[dict], seconds: float, rng: np.random.Generator, *,
          overlaps: bool, breaths: float, gap_scale: float = 1.0,
          eq: Path | None = None, eq_amount: float = 1.0,
          shelf: dict[str, list[tuple[float, float]]] | None = None,
          hshelf: tuple[float, float] | None = None) -> tuple[list[dict], int, int]:
    import timbre

    placed, t_now, n_ov, n_br = [], 0.0, 0, 0
    prev = None
    for it in items:
        y = it["y"] if it.get("y") is not None else load_mono(it["wav"])
        y = norm_lufs(y, -20.0)
        gp = Path(str(it["wav"])).with_suffix(".gain")
        if gp.exists():
            y = y * db_to_gain(float(gp.read_text().strip()))
        try:
            y = timbre.match(y, it["speaker"], 1.0)
        except FileNotFoundError:
            pass
        if eq is not None:
            import eqfix

            y = eqfix.apply(y, eqfix.curve(it["speaker"], eq_amount), SR)
        if shelf and it["speaker"] in shelf:
            import eqfix

            for gain_db, fc in shelf[it["speaker"]]:
                y = eqfix.lowshelf(y, SR, fc, gain_db)
        if hshelf:
            import eqfix

            y = eqfix.highshelf(y, SR, hshelf[1], hshelf[0])
        if prev is None:
            gap = 0.12
        else:
            head = re.sub(r"^\[[^\]]*\]\s*", "", it["text"].lstrip()).lower()
            reacts = head.startswith(("no", "right", "yeah", "wait", "sure", "exactly",
                                      "but", "and", "okay", "which", "that's"))
            if overlaps and cut_off(prev["text"]):
                gap = -rng.uniform(0.18, 0.34)
                n_ov += 1
            elif overlaps and reacts and prev["speaker"] != it["speaker"] \
                    and rng.random() < 0.34:
                gap = -rng.uniform(0.08, 0.20)
                n_ov += 1
            elif prev["text"].rstrip().endswith("?") and prev["speaker"] != it["speaker"]:
                # An answer starts on the tail of the question. The old floor
                # of 0.42 s after every speaker change made every reply wait
                # like a turn in a meeting.
                gap = rng.uniform(0.13, 0.34)
            else:
                # Real conversation is not evenly spaced: quick banter, then a
                # beat while someone thinks or the topic turns. Measured on the
                # corpus, gaps between turns have a median near 1 s and a long
                # tail to 3 s; ours used to be a flat 0.2-0.5 s everywhere,
                # which is what made the episode feel rushed.
                u = rng.random()
                if u < 0.24:
                    gap = rng.uniform(0.16, 0.36)
                elif u < 0.74:
                    gap = rng.uniform(0.42, 0.92)
                else:
                    gap = rng.uniform(1.05, 2.30)
                if prev["speaker"] != it["speaker"]:
                    gap = max(gap, 0.42)
                    if len(prev["text"].split()) > 18:
                        gap += rng.uniform(0.10, 0.35)
                if head.startswith(("okay", "so", "now")) and prev["speaker"] != it["speaker"]:
                    gap += rng.uniform(0.20, 0.45)
                gap *= gap_scale
        start = max(t_now + gap, 0.0)
        if breaths > 0 and prev is not None and start - t_now > 0.42 and rng.random() < breaths:
            b = breath(rng, 0.15 + 0.09 * rng.random())
            placed.append({"kind": "breath", "start": start - len(b) / SR - 0.03, "y": b})
            n_br += 1
        if gap < 0 and placed and placed[-1]["kind"] == "turn":
            prev_y = placed[-1]["y"]
            n = min(len(prev_y), int(0.4 * SR))
            ramp = np.linspace(1.0, 0.55, n, dtype=np.float32)
            prev_y = prev_y.copy()
            prev_y[-n:] *= ramp
            placed[-1]["y"] = prev_y
        placed.append({"kind": "turn", "start": start, "speaker": it["speaker"],
                       "turn": it["index"], "y": y})
        t_now = start + len(y) / SR
        prev = it
    return placed, n_ov, n_br


def mix(placed: list[dict], total: int, rng: np.random.Generator, *,
        backchannels: float, cast: dict[str, dict],
        floor_scale: float = FLOOR_SCALE, wet_db: float = REVERB_DB,
        ir_dur: float = 0.30, fade: float = 0.006,
        duck_db: float = -5.5) -> tuple[np.ndarray, int]:
    from scipy.signal import fftconvolve
    from remix import BACKCHANNELS, room_bed

    left = np.zeros(total, np.float32)
    right = np.zeros(total, np.float32)
    send = np.zeros(total, np.float32)
    bleed = np.zeros(total, np.float32)
    ir_l, ir_r = room_ir(seed=3, dur=ir_dur), room_ir(seed=5, dur=ir_dur)
    tap = int(0.009 * SR)
    tap2 = int(0.023 * SR)
    f = int(fade * SR)

    def put(chunk: np.ndarray, at: int, gl: float, gr: float,
            *, wet: float = 0.5, bl: float = 1.0) -> None:
        end = min(at + len(chunk), total)
        if end <= at:
            return
        y = chunk[:end - at]
        left[at:end] += y * gl
        right[at:end] += y * gr
        send[at:end] += y * wet
        bleed[at:end] += y * BLEED * bl

    for p in placed:
        y = p["y"]
        if p["kind"] == "breath":
            put(y, int(p["start"] * SR), 0.7, 0.7)
            continue
        pos = PAN.get(p["speaker"], 0.0)
        gl, gr = pan_gains(pos)
        at = int(p["start"] * SR)
        end = min(at + len(y), total)
        if end <= at:
            continue
        chunk = np.asarray(y[:end - at], np.float32).copy()
        if len(chunk) > 2 * f:
            chunk[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            chunk[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        # A talk-over is not two voices at equal level. When the next turn
        # starts inside this one, this speaker gives way -- 5.5 dB down with a
        # 30 ms ramp -- until they finish. Mixing them flat sounded like two
        # recordings played at once, which is most of the uncanny overlap.
        span = len(chunk) / SR
        duck = db_to_gain(duck_db)
        for q in placed:
            if q["kind"] != "turn" or q is p or q["speaker"] == p["speaker"]:
                continue
            dt = q["start"] - p["start"]
            if 0.02 < dt < span - 0.05:
                i0 = int(dt * SR)
                r = min(int(0.06 * SR), i0)
                if r > 0:
                    chunk[i0 - r:i0] *= np.linspace(1.0, duck, r, dtype=np.float32)
                chunk[i0:] *= duck
        put(chunk, at, gl, gr)
        # two early reflections, offset per speaker: the mic hears the desk
        d1 = tap + int((pos + 1.0) * 0.002 * SR)
        d2 = tap2 + int((pos + 1.0) * 0.003 * SR)
        for d, db in ((d1, EARLY_DB), (d2, EARLY_DB - 6.0)):
            e = min(at + d + len(chunk), total)
            if e > at + d:
                left[at + d:e] += chunk[:e - at - d] * db_to_gain(db) * gl
                right[at + d:e] += chunk[:e - at - d] * db_to_gain(db) * gr
        # each mic carries its own self-noise, so a cut is not a step in the floor
        nz = rng.standard_normal(len(chunk)).astype(np.float32)
        put(nz * db_to_gain(-63.0), at, gl, gr, wet=0.15, bl=0.0)

    mono = 0.5 * (left + right)
    n_bc = 0
    if backchannels > 0:
        import zlib

        # Real interjections, cut from the host's own recordings by
        # tools/atmos.py. These used to be synthesized by the app's TTS in a
        # different voice and EQ'd toward the host, which is the "somebody else
        # is in the room" part of an uncanny conversation.
        bc_root = ROOT / "data/atmos/bc"
        picks: dict[str, list[Path]] = {}
        for h in cast:
            picks[h] = sorted(bc_root.glob(f"{h.lower()}-*.wav"))

        def line_for(who: str, line: str, gain_db: float) -> np.ndarray:
            files = picks.get(who) or []
            if not files:
                return np.zeros(int(0.2 * SR), np.float32)
            # crc32, not hash(): Python salts string hashes per process, and the
            # episode is supposed to be reproducible.
            k = zlib.crc32(f"{who}|{line}".encode()) % len(files)
            y = load_mono(files[k])
            return (y * db_to_gain(gain_db)).astype(np.float32)

        hop = int(0.02 * SR)
        frames = np.sqrt((mono[:mono.size // hop * hop].reshape(-1, hop) ** 2).mean(1))
        db = 20 * np.log10(frames + 1e-9)
        quiet = db < -38.0
        runs, i = [], 0
        while i < len(quiet):
            if quiet[i]:
                j = i
                while j < len(quiet) and quiet[j]:
                    j += 1
                if 0.34 <= (j - i) * 0.02 <= 1.1:
                    runs.append((i * 0.02, j * 0.02))
                i = j
            else:
                i += 1

        rng2 = np.random.default_rng(11)
        cache, last_who = {}, None
        for a, b in runs:
            if rng2.random() > backchannels:
                continue
            others = [n for n in cast if n != last_who] or list(cast)
            who = str(rng2.choice(others))
            last_who = who
            line = str(rng2.choice(BACKCHANNELS["neutral"]))
            key = (who, line, BC_GAIN_DB)
            if key not in cache:
                cache[key] = line_for(who, line, BC_GAIN_DB)
            y = cache[key]
            room = (b - a) * 0.9
            if len(y) > int(room * SR):
                y = y[:int(room * SR)]
            at = int((a + 0.03) * SR)
            end = min(at + len(y), total)
            if end - at > int(0.18 * SR):
                g = pan_gains(PAN.get(who, 0.0) * 0.8)
                put(y[:end - at], at, *g)
                n_bc += 1

        # and the ones that matter: a "mm-hm" while somebody is still talking
        turns = [p for p in placed if p["kind"] == "turn"]
        rng3 = np.random.default_rng(19)
        n_under = 0
        for p in turns:
            dur = len(p["y"]) / SR
            if dur < 4.5 or rng3.random() > 0.55:
                continue
            others = [n for n in cast if n != p["speaker"]]
            who = str(rng3.choice(others))
            line = str(rng3.choice(("Mm-hm.", "Right.", "Yeah.")))
            key = (who, line, BC_UNDER_DB)
            if key not in cache:
                cache[key] = line_for(who, line, BC_UNDER_DB)
            y = cache[key]
            # land it in a phrase gap inside the turn, never on a word
            hop = int(0.02 * SR)
            yy = np.asarray(p["y"], np.float32)
            lo, hi = int(len(yy) * 0.28), int(len(yy) * 0.80)
            n = (hi - lo) // hop
            if n < 4:
                continue
            env = np.sqrt((yy[lo:lo + n * hop].reshape(-1, hop) ** 2).mean(1))
            k = int(np.argmin(env))
            if env[k] > float(np.median(env)) * 0.30:
                continue
            at = int(p["start"] * SR) + lo + k * hop - len(y) // 3
            end = min(at + len(y), total)
            if end - at > int(0.18 * SR):
                g = pan_gains(PAN.get(who, 0.0) * 0.7)
                put(y[:end - at], at, *g)
                n_under += 1
        print(f"back-channels: {n_bc} in gaps, {n_under} under speech", flush=True)

    wet_l = fftconvolve(send, ir_l, mode="full")[:total].astype(np.float32)
    wet_r = fftconvolve(send, ir_r, mode="full")[:total].astype(np.float32)
    g = db_to_gain(wet_db)
    rng4 = np.random.default_rng(41)
    floor_l = room_bed(total, rng4, SR)
    floor_r = room_bed(total, rng4, SR)
    # The bed is what a gap sounds like when nobody is talking. At 0.8 the
    # episode floor sat ~4 dB below a real Waveform episode's, so every pause
    # was a hole rather than room tone -- the "choppy" half of choppy-and-flat.
    left += wet_l * g + floor_l * floor_scale + bleed * 0.25
    right += wet_r * g + floor_r * floor_scale + bleed * 0.25
    return np.stack([left, right], axis=1), n_bc


def cmd_render(args) -> int:
    ep = json.loads(Path(args.episode).read_text())
    turns = ep["turns"]
    if args.limit:
        turns = turns[:args.limit]
    cast = load_cast()
    cache = Path(args.cache)
    print(f"{len(turns)} turns -> {cache}", flush=True)
    render_drama(turns, cast, cache, args.fresh)
    return 0


def cmd_voice(args) -> int:
    ep = json.loads(Path(args.episode).read_text())
    turns = ep["turns"]
    if args.limit:
        turns = turns[:args.limit]
    cast = load_cast()
    cache = Path(args.cache)
    voice_drama(turns, cast, cache, args.fresh)
    return 0


def _one(spec: str | None) -> tuple[float, float] | None:
    """Parse --hshelf DB:HZ into (gain, fc)."""
    if not spec:
        return None
    gain, fc = spec.split(":")
    return float(gain), float(fc)


def _shelf(specs) -> dict[str, list[tuple[float, float]]]:
    """Parse --shelf HOST:GAIN_DB:FC into {host: [(gain, fc), ...]}."""
    out: dict[str, list[tuple[float, float]]] = {}
    for spec in specs or []:
        who, gain, fc = spec.split(":")
        out.setdefault(who, []).append((float(gain), float(fc)))
    return out


def cmd_mix(args) -> int:
    ep = json.loads(Path(args.episode).read_text())
    turns = ep["turns"]
    if args.limit:
        turns = turns[:args.limit]
    cast = load_cast()
    cache = Path(args.cache)
    # The VC stage is optional now that a 44.1 kHz render can carry the timbre
    # itself; a cache with only `-drama.wav` is a finished render.
    items = [{**t, "index": i,
              "wav": (cache / f"{i:03d}-vc.wav") if (cache / f"{i:03d}-vc.wav").exists()
                     else (cache / f"{i:03d}-drama.wav")}
             for i, t in enumerate(turns)]
    missing = [str(it["wav"]) for it in items if not it["wav"].exists()]
    if missing:
        raise SystemExit(f"missing renders: {missing[:3]}")

    if args.tempo > 0:
        for it in items:
            it["y"] = fit_tempo(trim(load_mono(it["wav"])), len(it["text"].split()),
                                it["speaker"], args.tempo,
                                turn_target(it["speaker"], it["text"], it["index"]))

    rng = np.random.default_rng(args.seed)
    placed, n_ov, n_br = build(items, 0.0, rng, overlaps=not args.no_overlaps,
                                breaths=args.breaths, gap_scale=args.gap_scale,
                                eq=(Path(args.eq) if args.eq else None),
                                eq_amount=args.eq_amount,
                                shelf=_shelf(getattr(args, "shelf", None)),
                                hshelf=_one(getattr(args, "hshelf", None)))
    total = max(int((p["start"] + len(p["y"]) / SR) * SR) for p in placed) + int(1.2 * SR)
    print(f"overlaps: {n_ov}, breaths: {n_br}, {total/SR:.1f}s", flush=True)

    segs = [{"start": round(p["start"], 3),
             "end": round(p["start"] + len(p["y"]) / SR, 3),
             "label": p["speaker"], "turn": p["turn"]}
            for p in placed if p["kind"] == "turn"]
    (cache / "plan.json").write_text(json.dumps(
        {"source": args.episode, "seconds": total / SR, "segments": segs}, indent=1))

    bus, _ = mix(placed, total, rng, backchannels=args.backchannels, cast=cast,
                 floor_scale=args.floor, wet_db=args.wet, ir_dur=args.ir,
                 fade=args.fade, duck_db=args.duck)

    from remix import master, room_bed

    if args.pad_to and args.pad_to > total / SR:
        extra = int((args.pad_to - total / SR) * SR)
        rng9 = np.random.default_rng(97)
        pad = room_bed(extra, rng9, SR) * 0.8
        fade_n = min(extra, int(0.4 * SR))
        if fade_n:
            pad[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)
        bus = np.concatenate([bus, np.stack([pad, pad], axis=1)])
        total += extra

    peak = float(np.max(np.abs(bus))) or 1.0
    if peak > 0.99:
        bus *= 0.99 / peak
    raw = Path(args.cache) / "assembled.wav"
    sf.write(str(raw), bus, SR, subtype="PCM_24")
    stats = master(raw, Path(args.out))
    print(json.dumps({"out": args.out, "seconds": round(total / SR, 1),
                      "in_i": stats.get("input_i")}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render", "voice", "mix"):
        p = sub.add_parser(name)
        p.add_argument("--episode", required=True)
        p.add_argument("--cache", default="/tmp/perline")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--seed", type=int, default=23)
        if name in ("render", "voice"):
            p.add_argument("--fresh", action="store_true")
        else:
            p.add_argument("--out", required=True)
            p.add_argument("--backchannels", type=float, default=0.3)
            p.add_argument("--breaths", type=float, default=0.3)
            p.add_argument("--wet", type=float, default=REVERB_DB,
                           help="reverb return level in dB; -18 is the old room")
            p.add_argument("--ir", type=float, default=0.30,
                           help="reverb tail length in seconds")
            p.add_argument("--fade", type=float, default=0.006,
                           help="clip edge fade, seconds; 0.02 is inaudible but safe")
            p.add_argument("--duck", type=float, default=-5.5,
                           help="dB a talk-over speaker gives way")
            p.add_argument("--no-overlaps", action="store_true",
                           help="place every turn after the previous one ends")
            p.add_argument("--floor", type=float, default=FLOOR_SCALE,
                           help="scale on the room bed; 1 = the level cut from "
                                "real episode pauses")
            p.add_argument("--tempo", type=float, default=0.9,
                           help="0 = leave Drama's pace, 1 = fit the host's real words/s")
            p.add_argument("--gap-scale", type=float, default=1.0,
                           help="multiply every pause; 1 is the measured distribution")
            p.add_argument("--pad-to", type=float, default=0.0,
                           help="extend with room tone to this many seconds")
            p.add_argument("--shelf", action="append", default=[], metavar="HOST:DB:HZ",
                           help="low shelf on one host, e.g. Ellis:-4:100")
            p.add_argument("--hshelf", default="", metavar="DB:HZ",
                           help="high shelf on every host, e.g. -2.5:7000")
            p.add_argument("--eq", default="",
                           help="per-host spectral correction (tools/eqfix.py delta)")
            p.add_argument("--eq-amount", type=float, default=1.0,
                           help="scale the correction; 1 cancels the measured delta")
            p.add_argument("--sr", type=int, default=None,
                           help="mix rate; 24000 is ChatterboxVC's ceiling, "
                                "44100 keeps a direct 44.1 kHz render intact")
    args = ap.parse_args()
    global SR
    SR = getattr(args, "sr", None) or SR
    return {"render": cmd_render, "voice": cmd_voice, "mix": cmd_mix}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
