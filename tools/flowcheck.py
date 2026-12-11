#!/usr/bin/env python3
"""Measure delivery, not just identity: pitch shape, pace spread, level.

Round five closed with "four hosts within a semitone of the corpus" and the
listener still heard *flat*. The number was the 10th-to-90th percentile of f0,
which is the width of a voice's range and says nothing about how it moves. This
tool measures the things that decide whether a line reads or talks:

  * line fall     -- distance from the first 250 ms to the last 250 ms. A read
                     ends on a terminal; a person handing back the floor does
                     not.
  * register SD   -- spread of a host's own turns around their own centre. One
                     reference per turn gives every line the same entry pitch.
  * movement      -- median |f0 step| between 10 ms frames. A wide range that
                     moves slowly still sounds flat.
  * pace span     -- words/s p10..p90 against the corpus for the same host.
  * level floor   -- the 20 ms RMS spread, which is what a pause sounds like.

    .venv/bin/python tools/flowcheck.py --renders /tmp/gk-r3b \
        --plan /tmp/gk-r3b/plan.json --audio /tmp/r3-direct.m4a
    .venv/bin/python tools/flowcheck.py --real          # corpus reference

Real corpus figures are computed from the same clips and the same estimator, so
"ours" and "real" are directly comparable.
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import random
import subprocess
import tempfile

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("Marques", "Andrew", "David", "Ellis", "Adam")


def f0_track(y: np.ndarray, sr: int, hop: float = 0.01, win: float = 0.04) -> np.ndarray:
    """Autocorrelation f0, one value per 10 ms. NaN where unvoiced."""
    h, w = int(hop * sr), int(win * sr)
    lo, hi = int(sr / 400), int(sr / 60)
    out = []
    for i in range(0, max(0, len(y) - w), h):
        x = y[i:i + w]
        if np.sqrt((x ** 2).mean()) < 1e-3:
            out.append(np.nan)
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[w - 1:]
        if ac[0] <= 0:
            out.append(np.nan)
            continue
        band = (ac / ac[0])[lo:hi]
        if not len(band) or band.max() < 0.3:
            out.append(np.nan)
            continue
        out.append(sr / (lo + int(np.argmax(band))))
    return np.array(out)


def trim(y: np.ndarray) -> np.ndarray:
    env = np.abs(y)
    idx = np.where(env > env.max() * 10 ** (-45 / 20))[0]
    return y[idx[0]:idx[-1]] if len(idx) > 10 else y


def pitch(y: np.ndarray, sr: int) -> dict | None:
    f = f0_track(y, sr)
    v = f[~np.isnan(f)]
    if len(v) < 20:
        return None
    st = 12 * np.log2(v / np.median(v))
    d = np.abs(np.diff(st))
    d = d[np.isfinite(d)]
    head = f0_track(y[:int(0.25 * sr)], sr)
    tail = f0_track(y[-int(0.25 * sr):] if len(y) > int(0.25 * sr) else y, sr)
    head, tail = head[~np.isnan(head)], tail[~np.isnan(tail)]
    fall = (12 * np.log2(np.median(head) / np.median(tail))
            if len(head) and len(tail) else 0.0)
    return {"med": float(np.median(v)), "range": float(np.percentile(st, 90) - np.percentile(st, 10)),
            "move": float(np.median(d)), "fall": float(fall),
            # dwell: share of voiced frames held within 1 st of the line's own
            # median. This is what the ear calls flat -- a voice can have a
            # wide range and still sit on one note for a clause at a time.
            "dwell": float((np.abs(st) < 1.0).mean())}


def level(y: np.ndarray, sr: int) -> dict:
    h = int(0.02 * sr)
    e = np.array([np.sqrt((y[i:i + h] ** 2).mean()) for i in range(0, len(y) - h, h)])
    db = 20 * np.log10(e + 1e-9)
    med = float(np.median(db))
    act = db[db > med - 30.0]
    return {"floor": float(np.percentile(db, 10)),
            "spread": float(np.percentile(act, 90) - np.percentile(act, 10)),
            "talk": float((db > med - 20).mean())}


def decode(path: pathlib.Path) -> tuple[np.ndarray, int]:
    if path.suffix in (".wav", ".flac"):
        y, sr = sf.read(str(path), dtype="float32")
        return (y.mean(1) if y.ndim > 1 else y), sr
    d = pathlib.Path(tempfile.mkdtemp())
    w = d / "x.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                    "-ac", "1", "-ar", "44100", str(w)], check=True)
    y, sr = sf.read(str(w), dtype="float32")
    return y, sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders", default="", help="dir of NNN-drama.wav")
    ap.add_argument("--pattern", default="{dir}/{i:03d}-drama.wav")
    ap.add_argument("--plan", default="", help="plan.json from perline.py mix")
    ap.add_argument("--audio", default="", help="finished episode, for level/talk")
    ap.add_argument("--episode", default=str(ROOT / "data/hifi/episode.json"))
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean_fixed.jsonl"))
    ap.add_argument("--clips", default=str(ROOT / "data/hifi/clips"))
    ap.add_argument("--real", type=int, default=25, help="clips per host for the reference")
    ap.add_argument("--band", default="", metavar="MIN-MAX",
                    help="restrict both sides to this line length in seconds; "
                         "dwell rises on short lines, so compare like with like")
    args = ap.parse_args()

    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    lo, _, hi = (args.band.partition("-") if args.band else ("", "", ""))
    band = (float(lo), float(hi or 1e9)) if args.band else (0.0, 1e9)

    print("real corpus (same estimator)")
    real = {}
    for h in NAMES:
        fs = glob.glob(str(pathlib.Path(args.clips) / h / "*.wav"))
        random.Random(7).shuffle(fs)
        ps = []
        for p in fs:
            y, sr = decode(pathlib.Path(p))
            if len(y) / sr < 2.5 or not (band[0] <= len(y) / sr <= band[1]):
                continue
            m = pitch(trim(y), sr)
            if m:
                ps.append(m)
            if len(ps) >= args.real:
                break
        real[h] = ps
        print(f"  {h:8} med {np.median([p['med'] for p in ps]):6.1f} Hz  "
              f"range {np.median([p['range'] for p in ps]):5.1f} st  "
              f"move {np.median([p['move'] for p in ps]):5.3f} st  "
              f"|fall| {np.median([abs(p['fall']) for p in ps]):5.1f} st  "
              f"dwell {np.median([p['dwell'] for p in ps]) * 100:4.1f}%  "
              f"SD {np.std([12 * np.log2(p['med'] / np.median([q['med'] for q in ps])) for p in ps]):4.2f} st")

    if args.renders:
        print("\nrenders")
        ps, by, byturn = [], {}, {}
        for i, t in enumerate(turns):
            p = pathlib.Path(args.pattern.format(dir=args.renders, i=i))
            if not p.exists():
                continue
            y, sr = decode(p)
            if not (band[0] <= len(y) / sr <= band[1]):
                continue
            m = pitch(trim(y), sr)
            if not m:
                continue
            wps = len(t["text"].split()) / (len(y) / sr)
            m["wps"] = wps
            by.setdefault(t["speaker"], []).append(m)
            byturn[i] = m
            ps.append(m)
        for h in NAMES:
            v = by.get(h, [])
            if not v:
                continue
            st = np.array([12 * np.log2(p["med"] / np.median([q["med"] for q in v])) for p in v])
            print(f"  {h:8} n {len(v):2d}  med {np.median([p['med'] for p in v]):6.1f} Hz  "
                  f"range {np.median([p['range'] for p in v]):5.1f} st  "
                  f"move {np.median([p['move'] for p in v]):5.3f} st  "
                  f"|fall| {np.median([abs(p['fall']) for p in v]):5.1f} st  "
                  f"dwell {np.median([p['dwell'] for p in v]) * 100:4.1f}%  "
                  f"SD {st.std():4.2f} st  "
                  f"wps {np.percentile([p['wps'] for p in v], 10):.2f}-{np.percentile([p['wps'] for p in v], 90):.2f}")
        allw = np.array([p["wps"] for p in ps])
        print(f"  {'ALL':8} n {len(ps):2d}  wps p10/50/90 "
              f"{np.percentile(allw, 10):.2f}/{np.median(allw):.2f}/{np.percentile(allw, 90):.2f}")

        # The join is where a listener hears a reset. Same speaker means the
        # host should carry their own pitch across the gap; different speakers
        # are two people, and a jump there is normal.
        same, diff = [], []
        for i in range(len(turns) - 1):
            if i not in byturn or i + 1 not in byturn:
                continue
            a, b = byturn[i], byturn[i + 1]
            if not a["med"] or not b["med"]:
                continue
            jump = 12 * np.log2(b["med"] / a["med"])
            (same if turns[i]["speaker"] == turns[i + 1]["speaker"] else diff).append(jump)
        if same:
            print(f"\n  join jump, same speaker: |median| {np.median(np.abs(same)):.2f} st  "
                  f"p90 {np.percentile(np.abs(same), 90):.2f} st  n={len(same)}")
        if diff:
            print(f"  join jump, new speaker:  |median| {np.median(np.abs(diff)):.2f} st  "
                  f"p90 {np.percentile(np.abs(diff), 90):.2f} st  n={len(diff)}")

    if args.plan:
        d = json.loads(pathlib.Path(args.plan).read_text())
        segs = sorted(d["segments"], key=lambda s: s["start"])
        gaps = [segs[i + 1]["start"] - segs[i]["end"] for i in range(len(segs) - 1)]
        talk = sum(s["end"] - s["start"] for s in segs) / d["seconds"]
        print(f"\nplan: {d['seconds']:.1f}s  talk {talk * 100:.1f}%  "
              f"gaps p10/50/90 {np.percentile(gaps, 10):.2f}/{np.median(gaps):.2f}/"
              f"{np.percentile(gaps, 90):.2f}s  overlaps {sum(g < 0 for g in gaps)}")

    if args.audio:
        y, sr = decode(pathlib.Path(args.audio))
        L = level(y, sr)
        print(f"audio: floor {L['floor']:.1f} dBFS  spread {L['spread']:.1f} dB  "
              f"talk {L['talk'] * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
