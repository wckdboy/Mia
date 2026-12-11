"""Turn a one-pass render into the plan the other tools measure against.

`perline.py mix` writes `plan.json` itself, because it decided the timings.
A dialogue model decides them, so the timings have to be recovered: align the
script to the audio with Qwen3-ForcedAligner, map each script word to a time,
and cut the episode at turn boundaries.

    tools/alignplan.py --audio /tmp/vv1/direct.wav \
        --episode data/hifi/episode-dam.json --out /tmp/vv1/plan.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import pathlib
import re
import sys

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower().replace("—", " ").replace("-", " "))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-ForcedAligner-0.6B-8bit")
    args = ap.parse_args()

    ep = json.loads(pathlib.Path(args.episode).read_text())
    turns = ep["turns"]
    y, sr = sf.read(args.audio, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)

    from mlx_audio.stt import load

    model = load(args.model)
    script = " ".join(t["text"] for t in turns)
    res = model.generate(args.audio, text=script, language="English")
    items = list(res.items)

    # Script word -> turn, and per-turn word ranges.
    sw: list[str] = []
    owner: list[int] = []
    for i, t in enumerate(turns):
        for w in words(t["text"]):
            sw.append(w)
            owner.append(i)

    iw = [words(it.text) for it in items]
    flat = [w for chunk in iw for w in chunk]
    # One item can hold several words; expand to word-level times.
    times: list[tuple[float, float]] = []
    for it, chunk in zip(items, iw):
        if not chunk:
            continue
        n = len(chunk)
        span = (it.end_time - it.start_time) / max(1, n)
        for k in range(n):
            times.append((it.start_time + k * span, it.start_time + (k + 1) * span))

    sm = difflib.SequenceMatcher(None, sw, flat, autojunk=False)
    mapped: dict[int, tuple[float, float]] = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            mapped[a + k] = times[b + k]

    # Turn spans from mapped words; fill gaps by interpolation from neighbours.
    spans: list[list[float]] = [[-1.0, -1.0] for _ in turns]
    for idx, (s, e) in mapped.items():
        i = owner[idx]
        if spans[i][0] < 0 or s < spans[i][0]:
            spans[i][0] = s
        if e > spans[i][1]:
            spans[i][1] = e

    dur = len(y) / sr
    last = 0.0
    for i, sp in enumerate(spans):
        if sp[0] < 0:
            sp[0] = sp[1] = last
        last = sp[1]
    for i in range(len(spans)):
        if spans[i][1] <= spans[i][0]:
            nxt = next((spans[j][0] for j in range(i + 1, len(spans))
                        if spans[j][0] > spans[i][0]), dur)
            spans[i][1] = max(spans[i][0] + 0.05, nxt)
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            spans[i][0] = spans[i - 1][1]

    matched = len(mapped) / max(1, len(sw))
    segs = [{"start": round(a, 3), "end": round(b, 3), "label": t["speaker"], "turn": i}
            for i, (t, (a, b)) in enumerate(zip(turns, spans))]

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": str(args.episode), "seconds": round(dur, 2),
                               "segments": segs}, indent=1))
    print(json.dumps({"segments": len(segs), "word_match": round(matched, 3),
                      "seconds": round(dur, 1), "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
