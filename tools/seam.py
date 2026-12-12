"""Lengthen a one-pass render's turn gaps without cutting the room.

`director.py` cuts at the aligned turn boundary, pads each clip 80-100 ms
either side, and drops a burst of recorded room tone between them. The model's
own gap is only 30-80 ms, so the padding reaches into the neighbouring turn
and the tone sits 20 dB above the model's floor: the join is audible as a
stutter and a room that gets louder for half a second.

This tool finds the actual quiet run at each boundary and cuts there, then
fills the new pause with pieces of the render's own quiet audio. Both sides of
a join are then the same voice in the same room, at the same level.

It is optional. A VibeVoice take already pauses (0.16 s median, 0.40 s p90 on
the 52-turn rewrite), and replacing that with 0.30-0.70 s at every boundary
sounds like a hole after each line. Reach for this when the take is too dense,
not by default.

    tools/seam.py --audio /tmp/vv7/direct.wav --plan /tmp/vv7/plan.json \
        --out /tmp/vv7/seam.wav
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fade(y: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or len(y) < 2 * n:
        return y
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y = y.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def envelope(y: np.ndarray, sr: int, win: float = 0.010, hop: float = 0.005) -> np.ndarray:
    n, h = int(win * sr), int(hop * sr)
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::h]
    rms = np.sqrt((frames.astype(np.float32) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms)


def quiet_run(env: np.ndarray, t: float, reach: float, thresh: float) -> tuple[float, float] | None:
    """Longest sub-threshold run within `reach` of t, in seconds."""
    hop = 0.005
    lo = max(0, int((t - reach) / hop))
    hi = min(len(env), int((t + reach) / hop))
    best, run_start = (0, 0), None
    for i in range(lo, hi):
        if env[i] <= thresh:
            run_start = i if run_start is None else run_start
            if i - run_start + 1 > best[1] - best[0]:
                best = (run_start, i + 1)
        else:
            run_start = None
    if best[1] - best[0] < 4:  # under 20 ms is not a gap
        return None
    return best[0] * hop, min(best[1] * hop, len(env) * hop)


def join(pool: list[np.ndarray], need: int, rng: random.Random, xf: int) -> np.ndarray:
    """Fill `need` samples from shuffled pieces of the render's own silence."""
    out = np.zeros(0, dtype=np.float32)
    while len(out) < need:
        p = pool[rng.randrange(len(pool))]
        if len(out) == 0:
            out = p.copy()
        else:
            tail, head = out[-xf:], p[:xf]
            t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
            out = np.concatenate([out[:-xf], tail * np.cos(t) + head * np.sin(t), p[xf:]])
    return out[:need]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gap", type=float, default=0.30, help="minimum gap, seconds")
    ap.add_argument("--gap-max", type=float, default=0.70)
    ap.add_argument("--reach", type=float, default=0.30, help="search window around a boundary")
    ap.add_argument("--threshold", type=float, default=-42.0, help="dBFS that counts as silence")
    ap.add_argument("--fade", type=float, default=0.006)
    ap.add_argument("--head", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    segs = json.loads(pathlib.Path(args.plan).read_text())["segments"]
    env = envelope(y, sr)
    rng = random.Random(args.seed)

    hop = 0.005
    cuts: list[float] = []
    for s in segs[:-1]:
        b = float(s["end"])
        r = quiet_run(env, b, args.reach, args.threshold)
        if r is None:
            # The turns truly touch: a gap here would open a word. Leave the
            # model's own join alone rather than invent a seam.
            continue
        lo, hi = int(r[0] / hop), int(r[1] / hop)
        cuts.append((lo + int(np.argmin(env[lo:hi]))) * hop)
    # The pool is flat, low-level 60 ms windows from anywhere in the render,
    # at the same level as the cut points: a decaying breath chunk looped every
    # 80 ms pumps, and a louder bed would reopen the room at every join.
    fr = int(0.010 * sr)
    nfr = len(y) // fr
    db = 20 * np.log10(np.sqrt((y[:nfr * fr].reshape(nfr, fr) ** 2).mean(1)) + 1e-12)
    target_db = float(np.median([env[int(c / hop)] for c in cuts]))
    pool, last = [], -99
    for i in range(0, nfr - 6):
        w = db[i:i + 6]
        if w.max() - w.min() <= 4.0 and abs(w.mean() - target_db) <= 4.0 and i - last >= 6:
            pool.append(y[i * fr:(i + 6) * fr].copy())
            last = i
    if not pool:
        raise SystemExit("no stationary quiet audio found; lower --threshold")
    # one room level: pieces come from different pauses and different breaths
    target = float(np.median([np.sqrt((p ** 2).mean()) for p in pool]))
    pool = [p * float(np.clip(target / (np.sqrt((p ** 2).mean()) + 1e-9), 0.5, 2.0))
            for p in pool]
    xf = int(0.010 * sr)

    # clip i runs from the end of the previous quiet run to the start of the
    # next one, so no clip carries a neighbour's words and no gap is cut open
    points = [0.0] + cuts + [len(y) / sr]

    nf = int(args.fade * sr)
    total_gap = 0.0
    join_at: list[float] = []
    pos = int(args.head * sr)
    out = [np.zeros(pos, dtype=np.float32)]
    for i in range(len(points) - 1):
        a, b = int(points[i] * sr), int(points[i + 1] * sr)
        clip = fade(y[a:b].astype(np.float32), nf)
        out.append(clip)
        pos += len(clip)
        if i == len(points) - 2:
            break
        join_at.append(round(pos / sr, 3))
        g = rng.uniform(args.gap, args.gap_max)
        total_gap += g
        tone = join(pool, int(g * sr), rng, xf)
        out.append(tone)
        pos += len(tone)

    mix = np.concatenate(out)
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak * 0.89).astype(np.float32)
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, mix, sr, subtype="PCM_24")
    print(json.dumps({"out": str(path), "seconds": round(len(mix) / sr, 2),
                      "segments": len(segs), "joins": len(cuts), "gaps": round(total_gap, 2), "join_at": join_at,
                      "pool": len(pool)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
