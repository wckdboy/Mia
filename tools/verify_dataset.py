#!/usr/bin/env python3
"""Check a dataset built by tools/build_dataset.py.

Verifies integrity (every metadata row has real audio, 24 kHz mono PCM16,
3-15 s, non-empty transcript, no duplicate files), then measures speaker
separation: each person's clips should be closer to their own centroid than to
anyone else's. Writes `verify.json` next to the dataset.

    .venv/bin/python tools/verify_dataset.py --dataset data/dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarize as D  # noqa: E402


def norm(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--per-speaker", type=int, default=10, help="clips embedded per voice")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    args = ap.parse_args()

    root = Path(args.dataset)
    rows = [json.loads(l) for l in (root / "all.jsonl").open()]
    problems: list[str] = []
    seen: dict[str, str] = {}
    by_spk: dict[str, list[dict]] = defaultdict(list)
    durs = []

    for r in rows:
        p = root / r["audio"]
        if not p.exists():
            problems.append(f"missing audio: {r['audio']}")
            continue
        info = sf.info(str(p))
        if info.samplerate != 24000 or info.channels != 1:
            problems.append(f"{r['audio']}: {info.samplerate} Hz / {info.channels} ch")
        if not (2.9 <= info.duration <= 15.1):
            problems.append(f"{r['audio']}: {info.duration:.1f} s")
        if len((r.get("text") or "").split()) < 3:
            problems.append(f"{r['audio']}: empty transcript")
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            problems.append(f"duplicate: {r['audio']} == {seen[h]}")
        seen[h] = r["audio"]
        durs.append(info.duration)
        by_spk[r["speaker"]].append(r)

    # speaker separation on a sample
    D.speaker_model(D.pick_device(args.device))
    cent: dict[str, np.ndarray] = {}
    for spk, items in by_spk.items():
        items = sorted(items, key=lambda r: -r["quality"])[: args.per_speaker]
        es = []
        for r in items:
            x, sr = sf.read(root / r["audio"], dtype="float32")
            x16 = D.resample(x, sr, D.SR)
            if len(x16) / D.SR < 2.0:
                continue
            e = D.embed(x16, [(0.0, len(x16) / D.SR)], progress=False)
            if e.size:
                es.append(norm(e[0]))
        if es:
            cent[spk] = norm(np.mean(es, axis=0))

    names = [s["name"] for s in json.loads((root / "dataset.json").read_text())["speakers"]
             if s["name"] in cent]
    mat = {a: {b: round(float(cent[a] @ cent[b]), 2) for b in names} for a in names}
    correct = sum(1 for a in names if max(mat[a], key=mat[a].get) == a)

    report = {
        "dataset": str(root),
        "clips": len(rows),
        "minutes": round(sum(durs) / 60, 1),
        "duration_s": {"min": round(min(durs), 2), "median": round(float(np.median(durs)), 2),
                       "max": round(max(durs), 2)},
        "speakers": {s: len(v) for s, v in by_spk.items()},
        "duplicates": len(rows) - len(seen),
        "problems": problems[:40],
        "problem_count": len(problems),
        "separation": mat,
        "nearest_self": f"{correct}/{len(names)}",
    }
    (root / "verify.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"{report['clips']} clips, {report['minutes']} min, "
          f"{report['problem_count']} problems, {report['duplicates']} duplicates")
    print(f"duration min/median/max: {report['duration_s']['min']}/"
          f"{report['duration_s']['median']}/{report['duration_s']['max']} s")
    print(f"speakers: {report['speakers']}")
    if problems:
        for p in problems[:8]:
            print("  !", p)
    print("\nembedding similarity between voices:")
    print("            " + "".join(f"{n:9s}" for n in names))
    for a in names:
        print(f"  {a:10s}" + "".join(f"{mat[a][b]:9.2f}" for b in names))
    print(f"\nnearest centroid is own voice: {report['nearest_self']}")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
