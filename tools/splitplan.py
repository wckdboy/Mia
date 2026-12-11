"""Cut a one-pass render into per-turn files so the per-line tools can judge it.

    tools/splitplan.py --audio /tmp/vv1/direct.wav --plan /tmp/vv1/plan.json \
        --out /tmp/vv1/renders
"""
import argparse, json, pathlib
import numpy as np, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--audio", required=True)
ap.add_argument("--plan", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pad", type=float, default=0.02)
a = ap.parse_args()
y, sr = sf.read(a.audio, dtype="float32")
if y.ndim > 1:
    y = y.mean(1)
segs = json.loads(pathlib.Path(a.plan).read_text())["segments"]
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
for s in segs:
    lo = max(0, int((s["start"] - a.pad) * sr)); hi = min(len(y), int((s["end"] + a.pad) * sr))
    sf.write(out / f'{s["turn"]:03d}-drama.wav', y[lo:hi], sr, subtype="PCM_24")
print(f"{len(segs)} segments -> {out}")
