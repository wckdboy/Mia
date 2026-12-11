"""Relabel the two producer voices, which diarization could only split by pitch.

`sort_hosts.py` names the producer clusters by median f0, so on episodes with a
guest on the producer mic (a female guest, a visiting YouTuber) the "Adam" and
"Ellis" labels drift onto whoever sat in that chair. That is how the Adam clone
ended up cloning Joanna Stern.

This anchors both voices on clips that identify themselves in the transcript --
"I started working here and I was expecting to just like shadow you" is Adam,
"when I started working here ... I started trying to add cues to the show" is
Ellis -- then reassigns every producer-mic clip by speaker embedding and drops
the ones that match neither (guests).

    .venv/bin/python tools/relabel.py --write data/dataset/clean_fixed.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
ANCHORS = ROOT / "data/refs/producer_anchors.json"
THRESHOLD = 0.40          # same voice ~0.7-0.9, different voice ~0.1


def embed(path: pathlib.Path) -> np.ndarray:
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


def centroid(rows: list[dict], spec: list[list]) -> np.ndarray:
    want = {(ep, round(float(st), 1)) for ep, st in spec}
    picked = []
    for r in rows:
        key = (r["source_episode"], round(float(r["source_start_s"]), 1))
        if key in want:
            picked.append(r)
    missing = want - {(r["source_episode"], round(float(r["source_start_s"]), 1))
                      for r in picked}
    if missing:
        raise SystemExit(f"anchor clips not found: {sorted(missing)}")
    e = np.mean([embed(ROOT / "data/dataset" / r["audio"]) for r in picked], 0)
    return e / np.linalg.norm(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean.jsonl"))
    ap.add_argument("--anchors", default=str(ANCHORS))
    ap.add_argument("--write", default="")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(args.corpus).read_text().splitlines()
            if l.strip()]
    spec = json.loads(pathlib.Path(args.anchors).read_text())
    A = centroid(rows, spec["Adam"])
    E = centroid(rows, spec["Ellis"])
    print(f"anchor similarity Adam/Ellis: {float(A @ E):.2f}")

    out, counts = [], {"Adam": 0, "Ellis": 0, "guest": 0}
    keep_other = 0
    for r in rows:
        prod = r.get("role") == "producer" or r["speaker"] in ("Adam", "Ellis")
        if not prod:
            out.append(r)
            keep_other += 1
            continue
        path = ROOT / "data/dataset" / r["audio"]
        if not path.exists():
            out.append(r)
            keep_other += 1
            continue
        e = embed(path)
        sa, se = float(e @ A), float(e @ E)
        if max(sa, se) < args.threshold:
            counts["guest"] += 1
            continue
        r = dict(r)
        r["speaker"] = "Adam" if sa > se else "Ellis"
        r["cluster_similarity"] = round(max(sa, se), 4)
        counts[r["speaker"]] += 1
        out.append(r)

    print(f"kept {keep_other} host rows, " +
          ", ".join(f"{k} {v}" for k, v in counts.items()))
    if args.write:
        with open(args.write, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {args.write} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
