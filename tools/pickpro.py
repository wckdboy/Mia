#!/usr/bin/env python3
"""Pick one take per turn against the hosts' own prosody, not just identity.

`tools/pick.py` scored identity and line fall, which was right for a pool where
every take came from one engine. Round eight closed on a list the picker could
not answer: register off by up to 1.2 st, Andrew's range 5.2 st against 7.1,
dwell 33-44 % against 28-32 %. With three takes from one engine there was
nothing to choose between them on those axes.

This picker takes an arbitrary pool (see `tools/localpool.py`) and scores each
take on what the corpus actually measures per host:

  * identity   -- ECAPA cosine against the host's held-out anchor, with a
                  floor: a take more than `--id-floor` below the turn's best is
                  out, whatever its prosody looks like;
  * register   -- median f0 against the host's median, with a seeded per-turn
                  offset of the host's real spread. The offset is what stops
                  the picker from flattening every line onto one note;
  * range      -- 10th-90th percentile of the line's own f0, in semitones;
  * dwell      -- share of voiced frames held within 1 st of the line median.
                  The ear calls this flatness, and it is the number that made
                  the shipped mix read as reading rather than talking;
  * fall       -- distance from the first 250 ms to the last 250 ms;
  * step       -- median frame-to-frame f0 movement, the "move" of the line.

Targets come from `--targets`, a JSON written by `--measure-corpus` once and
then reused; measuring every host from the clips takes minutes, not seconds.

    .venv/bin/python tools/pickpro.py --measure-corpus --targets /tmp/t9.json
    .venv/bin/python tools/pickpro.py --pool /tmp/pool-r9 \
        --episode data/hifi/episode.json --targets /tmp/t9.json --out /tmp/gk-r9
"""

from __future__ import annotations

import argparse
import collections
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

import flowcheck as F  # noqa: E402
import measure as M  # noqa: E402
import perline  # noqa: E402

NAMES = ("Marques", "Andrew", "David", "Ellis", "Adam")
SR = 24000


def load_mono(path: pathlib.Path) -> np.ndarray:
    import librosa

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.asarray(y, np.float64)


def prosody(y: np.ndarray) -> dict:
    """Register, range, dwell, fall and move, with flowcheck's estimator.

    `flowcheck.py` is the tool that judges the finished episode, so the picker
    scores takes with the same numbers the report will show. An earlier version
    used pyworld's median-based contour, which disagreed with it by up to 4 st
    on line fall: the picker thought David's lines were flat while flowcheck
    measured them at 9 st.
    """
    f = F.pitch(y, SR)
    if not f:
        return {}
    return {"med": f["med"], "rng": f["range"], "fall": f["fall"],
            "dwell": f["dwell"], "move": f["move"]}


def measure_corpus(corpus: pathlib.Path, limit: int, targets: pathlib.Path) -> dict:
    rows = [json.loads(l) for l in corpus.read_text().splitlines() if l.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    out = {}
    for name in NAMES:
        feats = []
        for r in by[name][:limit]:
            p = ROOT / "data/dataset" / r["audio"]
            if not p.exists():
                continue
            y = load_mono(p)
            if len(y) < SR // 2:
                continue
            f = prosody(y)
            if f and 70 < f["med"] < 300:
                feats.append(f)
        if not feats:
            continue
        st = 12 * np.log2(np.array([f["med"] for f in feats]) / np.median([f["med"] for f in feats]))
        out[name] = {
            "med": float(np.median([f["med"] for f in feats])),
            "sd": float(st.std()),
            "rng": float(np.median([f["rng"] for f in feats])),
            "fall": float(np.median([f["fall"] for f in feats])),
            "dwell": float(np.median([f["dwell"] for f in feats])),
            "move": float(np.median([f["move"] for f in feats])),
            "n": len(feats),
        }
        print(f"{name:8} n {len(feats):3d} med {out[name]['med']:5.1f} "
              f"sd {out[name]['sd']:4.2f} rng {out[name]['rng']:4.1f} "
              f"fall {out[name]['fall']:+.1f} dwell {out[name]['dwell'] * 100:4.1f}% "
              f"move {out[name]['move']:.3f}", flush=True)
    targets.write_text(json.dumps(out, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--measure-corpus", action="store_true")
    ap.add_argument("--corpus", default=str(ROOT / "data/dataset/clean_fixed.jsonl"))
    ap.add_argument("--clips", type=int, default=250, help="clips per host")
    ap.add_argument("--episode", default=str(ROOT / "data/hifi/episode.json"))
    ap.add_argument("--pool", default="", help="flat dir of NNN-*.wav takes")
    ap.add_argument("--dir", action="append", default=[], metavar="HOST=DIR",
                    help="per-host pool directory, overrides --pool")
    ap.add_argument("--out", default="", help="mixer layout: NNN-drama.wav")
    ap.add_argument("--cache", default="/tmp/pickpro-cache")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--id-floor", type=float, default=0.02)
    ap.add_argument("--w-dwell", type=float, default=2.0)
    ap.add_argument("--w-reg", type=float, default=1.0)
    ap.add_argument("--w-fall", type=float, default=0.6)
    ap.add_argument("--w-range", type=float, default=0.7)
    ap.add_argument("--w-step", type=float, default=0.4)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    targets_path = pathlib.Path(args.targets)
    if args.measure_corpus or not targets_path.exists():
        targets = measure_corpus(pathlib.Path(args.corpus), args.clips, targets_path)
    else:
        targets = json.loads(targets_path.read_text())

    if not args.pool and not args.dir:
        return 0

    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    anchor_path = cache / "anchors.npz"
    if anchor_path.exists():
        A = dict(np.load(anchor_path))
    else:
        A = M.anchors(pathlib.Path(args.corpus), ROOT / "data/refs/refs.json")
        np.savez(anchor_path, **A)
    feats_path = cache / "features.json"
    feats = json.loads(feats_path.read_text()) if feats_path.exists() else {}

    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    over = dict(d.split("=", 1) for d in args.dir)
    out = pathlib.Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    report = []
    for i, turn in enumerate(turns):
        host = turn["speaker"]
        tgt = targets.get(host, {})
        d = pathlib.Path(over.get(host, args.pool))
        cands = sorted(d.glob(f"{i:03d}-*.wav")) if d else []
        if not cands:
            report.append({"i": i, "host": host, "missing": True})
            continue
        words = len(re.sub(r"\[[^\]]*\]", " ", turn["text"]).split())
        target_wps = perline.turn_target(host, turn["text"], i) or 0.0
        rows = []
        for p in cands:
            key = f"{p.parent.name}/{p.name}"
            if key in feats:
                f = dict(feats[key])
            else:
                y = load_mono(p)
                f = prosody(y)
                f["wps"] = words / (len(y) / SR)
                f["id"] = float(M._emb(p) @ A[host])
                feats[key] = f
            if not f or "med" not in f:
                continue
            rows.append({**f, "path": p, "take": p.stem.split("-", 1)[1]})
        # Identity floor first: timbre is not negotiable for prosody.
        top = max(r["id"] for r in rows)
        keep = [r for r in rows if r["id"] >= top - args.id_floor]
        # Then keep pace sane, because perline's tempo fit is a correction, not
        # a lever: a take 60 % off target gets a stretch the ear can hear.
        band = [r for r in keep if target_wps and
                0.62 <= r["wps"] / target_wps <= 1.45]
        pool = band or keep
        # The host's line-to-line register spread is real; sample it.
        off = float(np.clip(rng.standard_normal() * tgt.get("sd", 1.0), -2.0, 2.0))

        def score(r: dict) -> float:
            reg = 12 * math.log2(r["med"] / tgt["med"]) if tgt.get("med") else 0.0
            return (r["id"]
                    - args.w_dwell * abs(r["dwell"] - tgt.get("dwell", r["dwell"])) / 0.10
                    - args.w_reg * abs(reg - off)
                    - args.w_fall * abs(r["fall"] - tgt.get("fall", r["fall"])) / 3
                    - args.w_range * abs(r["rng"] - tgt.get("rng", r["rng"])) / 2
                    - args.w_step * abs(r["move"] - tgt.get("move", r["move"])) / 0.05)

        best = max(pool, key=score)
        if out:
            dst = out / f"{i:03d}-drama.wav"
            shutil.copyfile(best["path"], dst)
        report.append({"i": i, "host": host, "take": best["take"],
                       "wps": round(best["wps"], 2), "target": round(target_wps, 2),
                       "id": round(best["id"], 3),
                       **{k: round(best[k], 3) for k in
                          ("med", "rng", "fall", "dwell", "move")},
                       "candidates": len(cands), "kept": len(pool)})
        if not args.quiet:
            print(f"{i:02d} {host:8} {best['take']:5} id {best['id']:.3f} "
                  f"med {best['med']:5.1f} rng {best['rng']:4.1f} "
                  f"fall {best['fall']:+5.1f} dwell {best['dwell'] * 100:4.1f}% "
                  f"of {len(cands)}", flush=True)
    feats_path.write_text(json.dumps(feats))
    if out:
        (out / "picks.json").write_text(json.dumps(report, indent=1))

    sel = [r for r in report if not r.get("missing")]
    for host in NAMES:
        a = [r for r in sel if r["host"] == host]
        if not a:
            continue
        tgt = targets.get(host, {})
        med = np.median([r["med"] for r in a])
        print(f"{host:8} n {len(a):2d} med {med:5.1f} ({med - tgt['med']:+5.1f} Hz) "
              f"rng {np.median([r['rng'] for r in a]):4.1f}/{tgt['rng']:.1f} "
              f"fall {np.median([r['fall'] for r in a]):+4.1f}/{tgt['fall']:+.1f} "
              f"dwell {np.median([r['dwell'] for r in a]) * 100:4.1f}%/"
              f"{tgt['dwell'] * 100:.0f}% id {np.median([r['id'] for r in a]):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
