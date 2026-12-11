"""Give a one-pass render the pauses it never takes.

VibeVoice speaks at 98 % talk with 30-80 ms between turns. Real episodes sit
at ~87 % talk with a 0.5-0.7 s median gap, and that gap is what makes a
conversation feel like people rather than a read. This tool cuts the render at
the turn boundaries from `alignplan.py` and lays real room tone into the gaps,
with a short crossfade at every joint.

    tools/director.py --audio /tmp/vv7/direct.wav --plan /tmp/vv7/plan.json \
        --room data/atmos/roomtone.wav --out /tmp/vv7/spaced.wav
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--room", default=str(ROOT / "data/atmos/roomtone.wav"))
    ap.add_argument("--gap", type=float, default=0.30, help="minimum gap, seconds")
    ap.add_argument("--gap-max", type=float, default=0.85)
    ap.add_argument("--head", type=float, default=0.08)
    ap.add_argument("--tail", type=float, default=0.10)
    ap.add_argument("--fade", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    segs = json.loads(pathlib.Path(args.plan).read_text())["segments"]
    room, rsr = sf.read(args.room, dtype="float32")
    if room.ndim > 1:
        room = room.mean(1)
    if rsr != sr:
        import librosa

        room = librosa.resample(room, orig_sr=rsr, target_sr=sr)
    if len(room) == 0:
        room = np.zeros(sr, dtype=np.float32)

    rng = random.Random(args.seed)
    nf = int(args.fade * sr)
    out = [np.zeros(int(0.25 * sr), dtype=np.float32)]
    rpos = rng.randrange(0, max(1, len(room) - sr))

    for i, s in enumerate(segs):
        a = max(0, int((s["start"] - args.head) * sr))
        b = min(len(y), int((s["end"] + args.tail) * sr))
        clip = y[a:b].astype(np.float32)
        if len(clip) == 0:
            continue
        if out[-1] is not None and len(out[-1]) > nf:
            out[-1] = fade(out[-1], nf)
        out.append(clip)
        if i == len(segs) - 1:
            break
        gap = rng.uniform(args.gap, args.gap_max)
        n = int(gap * sr)
        if rpos + n >= len(room):
            rpos = 0
        tone = room[rpos:rpos + n].copy()
        rpos += n
        # room tone recorder level: keep it under the speech, like a real room
        tone *= 10 ** (-34 / 20)
        out.append(fade(tone, nf))

    mix = np.concatenate([x for x in out if x is not None])
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak * 0.89).astype(np.float32)
    path = pathlib.Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, mix, sr, subtype="PCM_24")
    print(json.dumps({"out": str(path), "seconds": round(len(mix) / sr, 2),
                      "segments": len(segs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
