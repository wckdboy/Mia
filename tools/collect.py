#!/usr/bin/env python3
"""Gather per-host GPU renders into the mixer's per-turn cache layout.

The GPU renderer works one host at a time, so it writes `NNN.wav` into
`<root>/<host>-<step>/` for the turns that host speaks. The mixer instead wants
one flat directory with `NNN-drama.wav` for turn N, in script order, regardless
of who speaks it.

    .venv/bin/python tools/collect.py --root ~/renders --pick 400 \
        --episode data/hifi/episode.json --cache /tmp/gk-400

Per-host overrides are allowed when different hosts ship different checkpoints:

    ... --dir Adam=Adam-200 --dir Marques=Marques-400

Missing turns are an error: the mixer skips turns whose file is absent, and a
silently short episode is a bad way to find out.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir holding <host>-<step>/ dirs")
    ap.add_argument("--pick", default="400", help="default checkpoint suffix")
    ap.add_argument("--dir", action="append", default=[],
                    metavar="HOST=DIR", help="override one host's directory")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    root = pathlib.Path(args.root).expanduser()
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]

    over = dict(d.split("=", 1) for d in args.dir)
    src: dict[str, pathlib.Path] = {}
    for t in turns:
        h = t["speaker"]
        src.setdefault(h, root / over.get(h, f"{h}-{args.pick}"))

    have = {h: sorted(p.stem for p in d.glob("*.wav")) if d.is_dir() else []
            for h, d in src.items()}
    need: dict[str, int] = {}
    for t in turns:
        need[t["speaker"]] = need.get(t["speaker"], 0) + 1
    for h in sorted(need):
        print(f"{h:8} {len(have[h]):3d}/{need[h]:3d}  {src[h]}")

    missing, copied = [], 0
    for i, t in enumerate(turns):
        h = t["speaker"]
        s = src[h] / f"{i:03d}.wav"
        dst = cache / f"{i:03d}-drama.wav"
        if not s.exists():
            missing.append(f"{i:03d} {h}")
            continue
        if dst.exists() and not args.fresh:
            continue
        shutil.copy2(s, dst)
        copied += 1
    print(f"copied {copied}, cache {cache}")
    if missing:
        print(f"missing {len(missing)}: {', '.join(missing[:8])}"
              f"{' ...' if len(missing) > 8 else ''}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
