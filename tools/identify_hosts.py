#!/usr/bin/env python3
"""Identify which diarized cluster is which host, from the episode audio.

Hosts introduce themselves ("I'm Andrew.", "We're your hosts, I'm Marques.").
Parakeet returns sentence-level timestamps, so we can cut exactly the sentence
where a host says their own name, embed that span, and match it to the nearest
speaker centroid from the diarizer.

    python tools/identify_hosts.py --speakers data/speakers \
        --names Marques,David,Andrew,Adam,Ellis --seconds 420

Prints every self-introduction with its matched cluster and a ready-to-use
`--map spk3=David,spk1=Adam,...`. `--write` stores the mapping in the manifest.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarize as D  # noqa: E402

ALIASES = {
    "marquez": "Marques", "marques": "Marques", "marcus": "Marques",
    "dave": "David", "david": "David",
    "andrew": "Andrew", "drew": "Andrew",
    "adam": "Adam",
    "ellis": "Ellis",
}

SELF_INTRO = re.compile(
    r"\b(?:i'?m|i\s+am|this\s+is|my\s+name'?s?)\s+(?P<name>[a-z]{3,})\b", re.I)
NAME_HERE = re.compile(r"\b(?P<name>[a-z]{3,})\s+here\b", re.I)


def match_name(text: str, names: list[str]) -> str | None:
    for rx in (SELF_INTRO, NAME_HERE):
        for m in rx.finditer(text):
            canon = ALIASES.get(m.group("name").lower())
            if canon and canon in names:
                return canon
    return None


def load_centroids(root: Path, man: dict) -> dict[str, np.ndarray]:
    cents = {}
    for spk in man["speakers"]:
        p = root / spk["reference"]
        if not p.exists():
            continue
        x = D.load_audio(str(p))
        if x.size < D.SR // 2:
            continue
        # average several 1.5 s windows for a stable centroid
        wins = D.speech_windows([(0.0, len(x) / D.SR)], 1.5, 0.75) or [(0.0, len(x) / D.SR)]
        e = D.embed(x, wins, progress=False).mean(axis=0)
        cents[spk["id"]] = e / max(np.linalg.norm(e), 1e-8)
    return cents


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", default="data/speakers")
    ap.add_argument("--episodes", nargs="+", default=["data/waveform/*.wav"])
    ap.add_argument("--names", default="Marques,David,Andrew,Adam,Ellis")
    ap.add_argument("--seconds", type=float, default=420)
    ap.add_argument("--chunk", type=float, default=30.0)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    root = Path(args.speakers)
    man_path = root / "manifest.json"
    man = json.loads(man_path.read_text())
    cents = load_centroids(root, man)
    if not cents:
        print("no speaker references", file=sys.stderr)
        return 2
    names = [n.strip() for n in args.names.split(",") if n.strip()]

    from mlx_audio.stt import load as load_stt
    model = load_stt(str(Path("models/parakeet-tdt-0.6b-v3")))

    paths: list[str] = []
    for pat in args.episodes:
        paths += sorted(glob.glob(pat))

    votes: dict[str, Counter] = defaultdict(Counter)
    rows: list[tuple] = []

    for path in paths:
        x = D.load_audio(path, limit=args.seconds)
        step = int(args.chunk * D.SR)
        for off in range(0, len(x), step):
            seg = x[off:off + step]
            if seg.size < D.SR:
                break
            res = model.generate(mx.array(seg))
            sents = res.sentences or []
            for i, s in enumerate(sents):
                who = match_name(s.text, names)
                if not who:
                    continue
                t0 = off / D.SR + s.start
                t1 = off / D.SR + s.end
                # Pad short introductions, but never past the neighbouring
                # sentence: symmetric padding used to pull in the previous
                # host's voice and mis-assign the cluster.
                prev_end = (off / D.SR + sents[i - 1].end) if i > 0 else 0.0
                next_start = (off / D.SR + sents[i + 1].start) if i + 1 < len(sents) else (off + seg.size) / D.SR
                a = max(0.0, prev_end + 0.03, t0 - 0.12)
                b = min(next_start - 0.05, max(t1 + 0.5, t0 + 0.9))
                if b - a < 0.55:
                    b = min(next_start - 0.02, a + 0.9)
                emb = D.embed(x, [(a, b)], progress=False)[0]
                emb /= max(np.linalg.norm(emb), 1e-8)
                sims = {sid: float(emb @ c) for sid, c in cents.items()}
                best = max(sims, key=sims.get)
                votes[who][best] += 1
                rows.append((Path(path).name, t0, s.text.strip(), who, best, sims[best]))

    print("self-introductions:")
    for f, t, text, who, best, sim in rows:
        print(f"  {t:7.2f}s  {who:8s} -> {best:5s} (sim {sim:.2f})  \"{text[:64]}\"")

    mapping: dict[str, str] = {}
    used: set[str] = set()
    print("\nvotes:")
    for n in names:
        if not votes[n]:
            print(f"  {n:10s} no self-introduction found")
            continue
        ranked = votes[n].most_common()
        choice = next((c for c, _ in ranked if c not in used), ranked[0][0])
        used.add(choice)
        mapping[choice] = n
        print(f"  {n:10s} -> {choice:6s} {dict(ranked)}")

    if mapping:
        print("\nmap: " + ",".join(f"{k}={v}" for k, v in sorted(mapping.items())))
        if args.write:
            man["hosts_map"] = mapping
            man_path.write_text(json.dumps(man, indent=2) + "\n")
            print(f"wrote hosts_map to {man_path}")
    missing = [i for i in cents if i not in mapping]
    if missing:
        print(f"unmapped (identify by pitch/elimination): {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
