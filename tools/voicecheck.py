"""Build the "real vs clone" check: each host's podcast audio, then our render.

    .venv/bin/python tools/voicecheck.py --audio samples/podcast-5min-mia.m4a \
        --dir /tmp/perline-v2 --episode data/podcasts/m5-real.json \
        --out samples/voice-check-mia.m4a

One pair per host, ~45 s. The real half comes from the labelled corpus (never a
reference clip, never the script), the clone half is the mixed episode.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import subprocess
import tempfile

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("Marques", "Andrew", "David", "Ellis", "Adam")
# the pipeline now renders and mixes at 44.1 kHz; keep the check full-band
SR = 44100


def mono(path: pathlib.Path, seconds: float = 0.0) -> np.ndarray:
    d = pathlib.Path(tempfile.mkdtemp())
    out = d / "x.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-ac", "1",
                    "-ar", str(SR), str(out)], check=True)
    y, _ = sf.read(str(out), dtype="float32")
    y = np.asarray(y, np.float32).reshape(-1)
    out.unlink(missing_ok=True)
    d.rmdir()
    if seconds:
        y = y[:int(seconds * SR)]
    return y


def fit(y: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y)))


def level(y: np.ndarray, target: float = -18.0) -> np.ndarray:
    r = np.sqrt(np.mean(y ** 2)) + 1e-9
    return y * (10 ** (target / 20) / r)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--dir", default="/tmp/perline-v2")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean_fixed.jsonl"))
    ap.add_argument("--refs", default=str(ROOT / "data/refs/refs.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", type=float, default=7.0)
    ap.add_argument("--ours", type=float, default=7.0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(args.corpus).read_text().splitlines()
            if l.strip()]
    used = set()
    for items in json.loads(pathlib.Path(args.refs).read_text()).values():
        for x in items:
            if x.get("episode"):
                used.add(pathlib.Path(x["episode"]).name)
    anchors = set()
    ap_file = ROOT / "data/refs/producer_anchors.json"
    if ap_file.exists():
        for spec in json.loads(ap_file.read_text()).values():
            if isinstance(spec, list):
                for ep, st in spec:
                    if isinstance(ep, str):
                        anchors.add((ep, round(float(st), 1)))

    plan = json.loads((pathlib.Path(args.dir) / "plan.json").read_text())
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    bus = mono(pathlib.Path(args.audio))

    chunks: list[np.ndarray] = []
    order = []
    rng = random.Random(11)
    for name in NAMES:
        pool = [r for r in rows if r["speaker"] == name
                and r["source_episode"] not in used
                and (r["source_episode"], round(float(r["source_start_s"]), 1)) not in anchors
                and 4.5 <= r["duration_s"] <= 9.0
                and (r.get("quality") or 0) >= 0.82
                and (ROOT / "data/dataset" / r["audio"]).exists()]
        rng.shuffle(pool)
        real = mono(ROOT / "data/dataset" / pool[0]["audio"], args.real)
        mine = [s for s in plan["segments"] if s.get("label") == name and "turn" in s]
        s = max(mine, key=lambda x: x["end"] - x["start"])
        clone = bus[int(s["start"] * SR):int(s["end"] * SR)][:int(args.ours * SR)]
        chunks += [level(real), np.zeros(int(0.35 * SR), np.float32),
                   level(clone), np.zeros(int(0.55 * SR), np.float32)]
        order.append(name)
        print(f"{name:8} real={pool[0]['source_episode'][11:40]:30} "
              f"ours=t{turns[s['turn']]['speaker']}{s['turn']:02d}")

    y = np.concatenate(chunks)
    d = pathlib.Path(tempfile.mkdtemp())
    w = d / "check.wav"
    sf.write(str(w), y, SR, subtype="PCM_16")
    from remix import master

    stats = master(w, pathlib.Path(args.out))
    print(json.dumps({"out": args.out, "seconds": round(len(y) / SR, 1),
                      "order": order, "i": stats.get("input_i")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
