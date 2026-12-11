"""Ambience from the hosts' own recordings: room tone and real back-channels.

Two things in the mix were not the host's: the back-channels were synthesized by
the app's TTS in a *different* voice and EQ'd toward the host, and the room bed
was pink noise from a filter. Both read as "someone else in the room" -- a
hiss in the 500-1300 Hz band and the occasional stranger saying "yeah".

The corpus has both, for free: every clip carries the room it was cut from, and
`sentences` carries word timings, so a 0.3 s "Yeah." can be lifted exactly.

    .venv/bin/python tools/atmos.py harvest      # room tone + back-channels
    .venv/bin/python tools/atmos.py check        # what was harvested
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SR = 24000
CORPUS = ROOT / "data/dataset/clean_fixed.jsonl"
OUT = ROOT / "data/atmos"

# "Yeah." / "Right." / "Mm-hm." -- short, and the kind of thing that lands in
# a phrase gap. Longer reactions ("that's a good point") would need to match
# the sentence they are reacting to.
INTERJECTION = re.compile(
    r"^(yeah|yep|yes|no|nope|right|okay|ok|sure|exactly|wow|oh|ah|mm+|mhm+|hmm+|huh|"
    r"true|definitely|absolutely|for sure|of course|got it|i know)[\s.,!?]*$", re.I)


def rows() -> list[dict]:
    return [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]


def load(p: Path) -> np.ndarray:
    y, sr = sf.read(str(p), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.asarray(y, np.float32)


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def fade(y: np.ndarray, ms: float = 12.0) -> np.ndarray:
    n = max(1, int(ms / 1000 * SR))
    n = min(n, len(y) // 3)
    y = y.copy()
    y[:n] *= np.linspace(0, 1, n, dtype=np.float32)
    y[-n:] *= np.linspace(1, 0, n, dtype=np.float32)
    return y


def harvest_backchannels(per_host: int = 14) -> dict[str, int]:
    out = OUT / "bc"
    out.mkdir(parents=True, exist_ok=True)
    got: dict[str, list[tuple[float, np.ndarray, str]]] = {}
    seen: set[Path] = set()
    for r in rows():
        p = ROOT / "data/dataset" / r["audio"]
        if not p.exists() or p in seen:
            continue
        for s in r.get("sentences") or []:
            text = (s.get("text") or "").strip()
            dur = float(s.get("end", 0)) - float(s.get("start", 0))
            if not INTERJECTION.match(text) or not 0.14 <= dur <= 1.1:
                continue
            y = load(p)
            a = max(0, int((float(s["start"]) - 0.03) * SR))
            b = min(len(y), int((float(s["end"]) + 0.05) * SR))
            if b - a < int(0.12 * SR):
                continue
            seg = y[a:b]
            seg = seg / (rms(seg) + 1e-9) * 10 ** (-22 / 20)
            got.setdefault(r["speaker"], []).append((dur, fade(seg), text))
            seen.add(p)
            break
    counts = {}
    for host, items in got.items():
        # one per clip already, so just prefer mid-length and keep it varied
        items.sort(key=lambda t: abs(t[0] - 0.42))
        for i, (_, seg, _) in enumerate(items[:per_host]):
            sf.write(str(out / f"{host.lower()}-{i:02d}.wav"), seg, SR, subtype="PCM_24")
        counts[host] = len(list(out.glob(f"{host.lower()}-*.wav")))
    return counts


def harvest_roomtone(seconds: float = 45.0, episodes: int = 4,
                     span: float = 0.45) -> float:
    """Room tone from real pauses in the source episodes.

    The 3 s corpus clips are cut tight around speech, so their "quiet" frames
    still carry breath and reverb tail. Measuring those says our floor was
    right when it was 17 dB too loud. The full episodes have the real thing:
    pauses that sit 38-40 dB under speech, and a spectrum that is rumble and
    HVAC, falling ~25 dB from 100 Hz to 1 kHz.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "data/waveform").glob("*.flac"))[:episodes]
    if not files:
        raise SystemExit("no source episodes in data/waveform")
    pieces: list[np.ndarray] = []
    sr = 0
    # One episode, not four: a room tone is one room. Splicing four rooms
    # together gives an 11 dB level spread across the bed, which is audible as
    # the noise floor breathing.
    for f in files:
        info = sf.info(str(f))
        sr = info.samplerate
        y, _ = sf.read(str(f), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        h = int(0.02 * sr)
        n = len(y) // h
        e = np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(axis=1))
        db = 20 * np.log10(e + 1e-9)
        speech = float(np.percentile(db[db > np.median(db) - 30], 60))
        quiet = db < speech - 32.0
        want = int(span * sr)
        i = 0
        while i < len(quiet):
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * h >= want and i * h > 0.06 * len(y):
                # middle of the pause, so no breath or reverb tail on either end
                mid = (i + j) // 2 * h
                pieces.append(y[mid - want // 2: mid + want // 2])
            i = j
        if sum(len(x) for x in pieces) >= 2 * seconds * sr:
            break
    if not pieces:
        raise SystemExit("no pauses found in the source episodes")
    if sr != SR:
        import librosa
        pieces = [librosa.resample(x, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
                  for x in pieces]
    total = int(seconds * SR)
    xf = int(0.05 * SR)
    y = np.zeros(total + xf, np.float32)
    at = 0
    k = 0
    while at < total:
        seg = np.asarray(pieces[k % len(pieces)], np.float32)
        if k >= len(pieces):
            seg = seg[::-1].copy()          # reversed pass: no click on repeat
        n = min(len(seg), len(y) - at)
        if n <= 0:
            break
        fade = np.linspace(0, 1, min(xf, n), dtype=np.float32)
        y[at:at + n] += seg[:n] * np.concatenate(
            [fade, np.ones(n - len(fade), np.float32)]) if n > len(fade) else seg[:n] * fade
        at += n - xf
        k += 1
    y = y[:total]
    y -= float(np.mean(y))
    # -62 dBFS with speech at -20 puts a pause 38 dB under the talking, which
    # is where the real episodes sit (37.6-40.5 dB, measured across 40 files).
    y = y / (rms(y) + 1e-9) * 10 ** (-62 / 20)
    sf.write(str(OUT / "roomtone.wav"), y, SR, subtype="PCM_24")
    return float(len(y) / SR)


def check() -> int:
    bc = sorted((OUT / "bc").glob("*.wav"))
    print(f"back-channels: {len(bc)}")
    for host in ("marques", "andrew", "david", "ellis", "adam"):
        n = len(list((OUT / "bc").glob(f"{host}-*.wav")))
        print(f"  {host:8} {n}")
    rt = OUT / "roomtone.wav"
    if rt.exists():
        y, sr = sf.read(str(rt), dtype="float32")
        print(f"room tone: {len(y)/sr:.1f}s at {sr} Hz, "
              f"{20*np.log10(rms(y)+1e-12):.1f} dBFS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("harvest", "check"))
    args = ap.parse_args()
    if args.stage == "check":
        return check()
    counts = harvest_backchannels()
    secs = harvest_roomtone()
    print(json.dumps({"backchannels": counts, "roomtone_s": round(secs, 1)}, indent=1))
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
