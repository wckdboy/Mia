#!/usr/bin/env python3
"""Flatten the declination ramp in picked turns, formants intact.

Each S2 turn comes out as one long fall: measured over the whole line the
rendered turns drift 3.4 st downwards, against 1.8-3.1 st for real host clips,
and they *start* 1-4 st above the host's register. So `--alpha` removes that
share of each line's linear pitch drift and `--centre` removes that share of the
line's distance from the host's corpus median.

The edit happens in the WORLD vocoder: f0 is modified, the spectral envelope
and aperiodicity are the original, so formants do not move. That matters --
`asetrate` shifts f0 and formants together and cost 0.19 identity at a 1.9 st
correction, while a 1 st WORLD shift costs 0.054.

Off by default in the mix, because the anchor is ECAPA-VoxCeleb and it counts
pitch as identity: even a correction that a listener would call "more him" makes
the number worse. Listen, then decide.

    .venv/bin/python tools/unwarp.py --src /tmp/gk-r6 --dst /tmp/gk-r6-uw \
        --episode data/hifi/episode.json --alpha 0.5
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pyworld as pw
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

# Median f0 of each host's held-out corpus clips, measured on clip medians.
CENTRE = {"Marques": 109.3, "Andrew": 121.2, "David": 99.3,
          "Ellis": 101.1, "Adam": 113.4}


def unwarp(y: np.ndarray, sr: int, centre: float, alpha: float,
           beta: float, cap: float = 4.0) -> np.ndarray:
    f0, sp, ap = pw.wav2world(y.astype(np.float64), sr, frame_period=10.0)
    voiced = f0 > 0
    if voiced.sum() < 20:
        return y
    frame_t = np.arange(len(f0)) * 0.01
    st = 12 * np.log2(f0[voiced] / np.median(f0[voiced]))
    slope = np.polyfit(frame_t[voiced], st, 1)
    corr = -alpha * np.polyval(slope, frame_t)
    if beta and centre > 0:
        corr -= beta * 12 * np.log2(np.median(f0[voiced]) / centre)
    corr = np.clip(corr, -cap, cap)
    new = f0.copy()
    new[voiced] = f0[voiced] * 2 ** (corr[voiced] / 12)
    return pw.synthesize(new, sp, ap, sr, frame_period=10.0).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="picked dir from tools/pick.py")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--alpha", type=float, default=0.5, help="share of drift removed")
    ap.add_argument("--centre", type=float, default=0.0, help="share of register offset")
    ap.add_argument("--pattern", default="{i:03d}-drama.wav")
    ap.add_argument("--out-pattern", default="{i:03d}-drama.wav")
    args = ap.parse_args()

    src, dst = pathlib.Path(args.src), pathlib.Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    done = 0
    for i, t in enumerate(turns):
        p = src / args.pattern.format(i=i)
        if not p.exists():
            continue
        y, sr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        out = unwarp(y, sr, CENTRE.get(t["speaker"], 0.0), args.alpha, args.centre)
        if len(out) > len(y):
            out = out[:len(y)]
        elif len(out) < len(y):
            out = np.pad(out, (0, len(y) - len(out)))
        sf.write(str(dst / args.out_pattern.format(i=i)), out, sr, subtype="PCM_24")
        done += 1
    print(json.dumps({"out": str(dst), "turns": done,
                      "alpha": args.alpha, "centre": args.centre}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
