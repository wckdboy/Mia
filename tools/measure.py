"""Measure a rendered episode against the corpus: identity, pitch, pace, level.

    .venv/bin/python tools/measure.py --audio /tmp/x.m4a --dir /tmp/perline-v2 \
        --episode data/podcasts/m5-real.json

Identity is the cosine similarity of a turn's speaker embedding to a per-host
anchor built from 20 held-out corpus clips (`random.Random(3)`), skipping any
episode a reference clip came from. Everything is reported per host and pooled.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("Marques", "Andrew", "David", "Ellis", "Adam")


def _emb(path: pathlib.Path) -> np.ndarray:
    import sys
    from scipy.signal import resample_poly

    sys.path.insert(0, str(ROOT / "tools"))
    import diarize as D

    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        y = resample_poly(y, 16000 // g, sr // g)
    e = D.embed(y.astype(np.float32), [(0, len(y) / 16000)], progress=False)[0]
    return e / (np.linalg.norm(e) + 1e-9)


def anchors(corpus: pathlib.Path, refs: pathlib.Path) -> dict[str, np.ndarray]:
    rows = [json.loads(l) for l in corpus.read_text().splitlines() if l.strip()]
    used = set()
    if refs.exists():
        for items in json.loads(refs.read_text()).values():
            for x in items:
                if x.get("episode"):
                    used.add(pathlib.Path(x["episode"]).name)
    out = {}
    for name in NAMES:
        rs = [r for r in rows if r["speaker"] == name
              and r["source_episode"] not in used
              and (ROOT / "data/dataset" / r["audio"]).exists()]
        random.Random(3).shuffle(rs)
        es = [_emb(ROOT / "data/dataset" / r["audio"]) for r in rs[:20]]
        a = np.mean(es, 0)
        out[name] = a / np.linalg.norm(a)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--dir", default="/tmp/perline-v2")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--refs", default=str(ROOT / "data/refs/refs.json"))
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean.jsonl"))
    args = ap.parse_args()

    import librosa

    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    plan = json.loads((pathlib.Path(args.dir) / "plan.json").read_text())
    A = anchors(pathlib.Path(args.corpus), pathlib.Path(args.refs))

    tmp = pathlib.Path("/tmp/measure-turns")
    tmp.mkdir(exist_ok=True)
    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    per: dict[str, list[float]] = {n: [] for n in NAMES}
    f0s: dict[str, list[float]] = {n: [] for n in NAMES}
    lv: dict[str, list[float]] = {n: [] for n in NAMES}
    for s in plan["segments"]:
        name = s.get("label")
        if name not in A or "turn" not in s:
            continue
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        seg = y[a:b]
        if len(seg) < int(0.4 * sr):
            continue
        p = tmp / f'{name}-{s["turn"]}.wav'
        sf.write(str(p), seg, sr, subtype="PCM_16")
        per[name].append(float(_emb(p) @ A[name]))
        f0 = librosa.yin(seg[::max(1, sr // 16000)].astype(np.float32), fmin=60, fmax=400,
                          sr=16000, frame_length=1024)
        f0 = f0[np.isfinite(f0) & (f0 > 0)]
        if f0.size:
            f0s[name].append(float(np.median(f0)))
        lv[name].append(float(20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)))

    allv = [v for n in NAMES for v in per[n]]
    print(f"{'host':8} {'n':>3} {'identity':>9} {'f0':>7} {'rms dB':>7}")
    for n in NAMES:
        if not per[n]:
            continue
        print(f"{n:8} {len(per[n]):3d} {np.mean(per[n]):9.3f} {np.median(f0s[n]):7.1f} "
              f"{np.mean(lv[n]):7.1f}")
    print(f"{'ALL':8} {len(allv):3d} {np.mean(allv):9.3f}")
    print(f"level spread: {np.ptp([np.mean(lv[n]) for n in NAMES if lv[n]]):.1f} dB")

    import subprocess

    info = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                           "-of", "json", str(args.audio)], capture_output=True, text=True)
    d = json.loads(info.stdout)
    print(f"duration: {float(d['format']['duration']):.1f}s  "
          f"sr={d['streams'][0]['sample_rate']} ch={d['streams'][0]['channels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
