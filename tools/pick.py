#!/usr/bin/env python3
"""Choose one take per turn, by voice identity and by pace.

Sampling is the last unchecked variable in the chain. The GPU renderer can
produce several takes of the same line; they differ in timbre *and* in pace,
and the corpus says both matter: hosts average ~3.8-4.1 words/s with real
spread, while unconstrained sampling tends to run fast and flat.

So score every take (`NNN-tK.wav`) on two axes and keep the best:

  * identity -- cosine of the speaker embedding against the host's held-out
    anchor, the same number `tools/measure.py` reports on the finished episode;
  * pace -- distance from `perline.turn_target`'s words/s for that turn, which
    already carries the per-host base, the seeded spread and the short/long
    bias. Takes outside ±25% are only considered if nothing else is available.

Output is the mixer's layout (`NNN-drama.wav`), so the next step is either
ChatterboxVC (`perline voice`) or a straight 44.1 kHz mix.

    .venv/bin/python tools/pick.py --root ~/renders --pick Marques-200 \
        --episode data/hifi/episode.json --cache /tmp/gk-pick
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import sys

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import measure as M
import perline


def _pitch(y: np.ndarray, sr: int, t0: float, t1: float) -> float:
    """Median f0 over a slice, by autocorrelation. 0.0 when unvoiced."""
    a, b = int(t0 * sr), int(t1 * sr)
    seg = y[a:b]
    w = int(0.04 * sr)
    if len(seg) < w:
        return 0.0
    lo, hi = int(sr / 400), int(sr / 60)
    vals = []
    for i in range(0, len(seg) - w, int(0.01 * sr)):
        x = seg[i:i + w]
        if np.sqrt((x ** 2).mean()) < 1e-3:
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, "full")[w - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        band = ac[lo:hi]
        if not len(band):
            continue
        j = int(np.argmax(band))
        if band[j] >= 0.3:
            vals.append(sr / (lo + j))
    return float(np.median(vals)) if vals else 0.0


def _st(a: float, b: float) -> float:
    return 12.0 * math.log2(a / b) if a > 0 and b > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pick", default="200", help="default <host>-<step> suffix")
    ap.add_argument("--dir", action="append", default=[], metavar="HOST=DIR")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--tolerance", type=float, default=0.25)
    ap.add_argument("--decl-weight", type=float, default=0.10,
                    help="identity cost paid per semitone of line fall, capped at 8; "
                         "0 disables the contour term")
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean_fixed.jsonl"))
    args = ap.parse_args()

    root = pathlib.Path(args.root).expanduser()
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    over = dict(d.split("=", 1) for d in args.dir)
    A = M.anchors(pathlib.Path(args.corpus), ROOT / "data/refs/refs.json")

    rows = []
    for i, t in enumerate(turns):
        h = t["speaker"]
        d = root / over.get(h, f"{h}-{args.pick}")
        text = re.sub(r"\[[^\]]*\]", " ", t["text"]).strip()
        words = len(text.split())
        target = perline.turn_target(h, text, i) or 0.0
        cands = []
        for k in range(args.takes):
            p = d / f"{i:03d}-t{k}.wav"
            if not p.exists():
                p = d / f"{i:03d}.wav" if k == 0 else p
            if not p.exists():
                continue
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            dur = len(y) / sr
            wps = words / dur if dur > 0 else 0.0
            st = _pitch(y, sr, 0.0, min(0.25, dur))
            en = _pitch(y, sr, max(0.0, dur - 0.25), dur)
            cands.append({"path": p, "id": float(M._emb(p) @ A[h]),
                          "wps": wps, "dur": dur,
                          "start": st, "end": en,
                          "decl": _st(st, en) if st and en else 0.0})
        if not cands:
            rows.append({"i": i, "host": h, "missing": True})
            continue

        def pace_error(c: dict) -> float:
            return abs(math.log(c["wps"] / target)) if target and c["wps"] > 0 else 0.0

        # Declination: how far the line falls from its first word to its last.
        # Real host clips sit at |fall| 2.0-3.5 st; one reference per turn made
        # David and Ellis land at 4.6 and 5.2, which reads as a terminal at
        # every join rather than a person handing the floor back.
        #
        # There is deliberately no register-continuity term here. An earlier
        # version compared each take's onset to where that host last *ended*,
        # but a line that ends on a terminal fall does not start at the
        # terminal -- the penalty was pulling every onset low. Comparing to the
        # previous line's median instead is physically right but measurably
        # flattens the register (mean SD across hosts 0.98 -> 0.75 st against
        # 1.5 for real speech), because it is a shrink toward the mean. The
        # picker's job is to avoid adding a reset, not to remove variation
        # generation never produced.
        for c in cands:
            c["pen"] = args.decl_weight * min(abs(c["decl"]), 8.0)

        inband = [c for c in cands if pace_error(c) <= math.log1p(args.tolerance)]
        pool = inband or cands
        if inband:
            best = max(pool, key=lambda c: c["id"] - c["pen"])
        else:
            best = min(pool, key=lambda c: pace_error(c) - 0.5 * c["pen"])
        rows.append({"i": i, "host": h, "best": best["id"],
                     "best_wps": best["wps"], "target": target,
                     "pick_id": best["id"], "pick_wps": best["wps"],
                     "decl": best["decl"],
                     "top": max(c["id"] for c in cands),
                     "first": cands[0]["id"], "first_wps": cands[0]["wps"],
                     "n": len(cands), "inband": bool(inband)})
        shutil.copy2(best["path"], cache / f"{i:03d}-drama.wav")

    print(f"{'host':8} {'n':>3} {'pick id':>8} {'best id':>8} {'t0 id':>6} "
          f"{'pick wps':>8} {'t0 wps':>7} {'target':>6} {'|decl| st':>9}")
    for h in M.NAMES:
        rs = [r for r in rows if r["host"] == h and "best" in r]
        if not rs:
            continue
        print(f"{h:8} {len(rs):3d} {np.mean([r['pick_id'] for r in rs]):8.3f} "
              f"{np.mean([r['top'] for r in rs]):8.3f} "
              f"{np.mean([r['first'] for r in rs]):6.3f} "
              f"{np.mean([r['pick_wps'] for r in rs]):8.2f} "
              f"{np.mean([r['first_wps'] for r in rs]):7.2f} "
              f"{np.mean([r['target'] for r in rs]):6.2f} "
              f"{np.mean([abs(r['decl']) for r in rs]):9.2f}")
    allr = [r for r in rows if "best" in r]
    if allr:
        print(f"{'ALL':8} {len(allr):3d} {np.mean([r['pick_id'] for r in allr]):8.3f} "
              f"{np.mean([r['top'] for r in allr]):8.3f} "
              f"{np.mean([r['first'] for r in allr]):6.3f} "
              f"{np.mean([r['pick_wps'] for r in allr]):8.2f} "
              f"{np.mean([r['first_wps'] for r in allr]):7.2f} "
              f"{np.mean([r['target'] for r in allr]):6.2f} "
              f"{np.mean([abs(r['decl']) for r in allr]):9.2f}")
        far = [r for r in allr if not r["inband"]]
        print(f"chosen outside pace band: {len(far)}")
    miss = [r for r in rows if r.get("missing")]
    if miss:
        print(f"missing turns: {len(miss)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
