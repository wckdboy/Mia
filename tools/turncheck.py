#!/usr/bin/env python3
"""Score a directory of per-turn renders against each host's voice anchor.

The episode mixer works on `NNN-drama.wav` + `NNN-vc.wav` pairs, but the GPU
renderer writes one `NNN.wav` per turn, per host, in its own directory. Before
mixing we want to know, per host, whether those renders actually sound like the
host: S2-Pro zero-shot, S2-Pro + LoRA, and the same through ChatterboxVC are
three different answers, and the answer decides which checkpoint ships.

    .venv/bin/python tools/turncheck.py --root ~/renders --episode data/hifi/episode.json

Identity is the same number `tools/measure.py` reports on a finished episode,
so it is comparable with the corpus and reference figures in the report.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import librosa
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import measure as M


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir holding one dir per render")
    ap.add_argument("--pattern", default="{dir}/{i:03d}.wav")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--dirs", default="", help="comma list; default every subdir")
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean_fixed.jsonl"))
    args = ap.parse_args()

    root = pathlib.Path(args.root).expanduser()
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    names = [d.name for d in sorted(root.iterdir()) if d.is_dir()] if not args.dirs \
        else args.dirs.split(",")
    A = M.anchors(pathlib.Path(args.corpus), ROOT / "data/refs/refs.json")

    print(f"{'render':22} {'host':8} {'n':>3} {'identity':>9} {'min':>6} "
          f"{'f0':>7} {'sec':>6}")
    for d in names:
        per: dict[str, list[float]] = {n: [] for n in M.NAMES}
        f0s: dict[str, list[float]] = {n: [] for n in M.NAMES}
        secs: dict[str, list[float]] = {n: [] for n in M.NAMES}
        miss = 0
        for i, t in enumerate(turns):
            name = t["speaker"]
            p = pathlib.Path(args.pattern.format(dir=str(root / d), i=i))
            if not p.exists():
                miss += 1
                continue
            per[name].append(float(M._emb(p) @ A[name]))
            y, sr = M.sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            secs[name].append(len(y) / sr)
            # Decimating by sr//16000 is not a resample: 44100//16000 is 2, so
            # the signal was 22050 Hz while yin was told 16000, and every f0
            # in this column came out 27.5 % low. Resample for real.
            ys = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
            f = librosa.yin(ys, fmin=60, fmax=400, sr=16000, frame_length=1024)
            f = f[np.isfinite(f) & (f > 0)]
            if f.size:
                f0s[name].append(float(np.median(f)))
        for n in M.NAMES:
            if not per[n]:
                continue
            print(f"{d:22} {n:8} {len(per[n]):3d} {np.mean(per[n]):9.3f} "
                  f"{min(per[n]):6.3f} {np.median(f0s[n]):7.1f} "
                  f"{np.mean(secs[n]):6.1f}")
        allv = [v for n in M.NAMES for v in per[n]]
        if allv:
            print(f"{d:22} {'ALL':8} {len(allv):3d} {np.mean(allv):9.3f} "
                  f"{min(allv):6.3f} {'':7} {sum(sum(v) for v in secs.values()) / len(allv):6.1f}"
                  f"{'  missing ' + str(miss) if miss else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
