"""Catch and replace turns the model rendered wrong.

Drama 3 drifts on a long scene: a few turns come out as invented syllables.
Nobody notices by reading the script; the ear notices. This transcribes the
finished episode, scores every script turn against what was actually said, and
re-renders the bad ones one at a time (a single line, no scene context, rarely
drifts), then drops them back into the timeline.

    .venv/bin/python tools/repair.py --dir /tmp/m5 --episode data/podcasts/m5-real.json \
        --audio /tmp/m5/assembled.wav --out samples/m5-repaired.m4a --check
    .venv/bin/python tools/repair.py ... --fix
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import pathlib
import re
import sys

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
SR = 24000


def norm_words(s: str) -> list[str]:
    s = re.sub(r"\[[^\]]*\]", " ", s.lower())
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    out = []
    for w in s.split():
        if w.isdigit():
            continue                       # "2026" vs "twenty twenty six" is not an error
        out.append(w)
    return out


def turn_windows(plan: dict) -> list[dict]:
    by: dict[int, list[dict]] = {}
    for s in plan["segments"]:
        if "turn" in s:
            by.setdefault(s["turn"], []).append(s)
    out = []
    for t, segs in sorted(by.items()):
        out.append({"turn": t, "start": min(s["start"] for s in segs),
                    "end": max(s["end"] for s in segs),
                    "speaker": segs[0]["label"], "segs": segs})
    return out


def transcribe(path: pathlib.Path) -> list[dict]:
    from mlx_audio.stt import load as load_stt
    m = load_stt(ROOT / "models/parakeet-tdt-0.6b-v3")
    r = m.generate(str(path), chunk_duration=20.0)
    return [{"start": float(s.start), "end": float(s.end), "text": str(s.text)}
            for s in getattr(r, "sentences", [])]


def wer(gold: list[str], hyp: list[str]) -> float:
    if not gold:
        return 0.0
    return 1.0 - difflib.SequenceMatcher(None, gold, hyp).ratio()


def score(windows: list[dict], turns: list[dict], sents: list[dict]) -> list[dict]:
    out = []
    for w in windows:
        t = turns[w["turn"]]
        inside = " ".join(s["text"] for s in sents
                          if s["end"] > w["start"] + 0.05 and s["start"] < w["end"] - 0.05)
        g, h = norm_words(t["text"]), norm_words(inside)
        w2 = wer(g, h)
        out.append({**w, "text": t["text"], "heard": inside, "wer": round(w2, 3),
                    "words": len(g)})
    return out


def render_line(text: str, speaker: str, tags: dict) -> np.ndarray:
    from mlx_audio.tts.utils import load_model
    import timbre

    text = re.sub(r"\[[^\]]*\]", " ", text).strip() or text

    refs = json.loads((ROOT / "data/refs/refs.json").read_text())
    rs = refs[speaker]
    tag = tags.get(speaker, "refa")
    choice = next((r for r in rs if pathlib.Path(r["wav"]).stem == tag), rs[0])
    model = load_model(ROOT / "models/drama-3-4bit")
    audio = np.concatenate([np.asarray(r.audio, np.float32).reshape(-1) for r in
                            model.generate(text, ref_audio=str(ROOT / choice["wav"]),
                                           ref_text=(ROOT / choice["txt"]).read_text().strip(),
                                           stream=True, streaming_interval=1.0)])
    from scipy.signal import resample_poly
    g = math.gcd(44100, SR)
    audio = resample_poly(audio, SR // g, 44100 // g).astype(np.float32)
    return timbre.match(audio, speaker, 1.0)


def fit(y: np.ndarray, n: int, limit: float = 1.35) -> np.ndarray:
    """Make a line occupy exactly its slot, by trimming, padding or light stretch."""
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if len(y) == n:
        return y
    if len(y) > n:
        ratio = len(y) / n
        if ratio <= limit:
            y = librosa.effects.time_stretch(y, rate=ratio).astype(np.float32)
        return y[:n].copy()
    return np.pad(y, (0, n - len(y)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/tmp/m5")
    ap.add_argument("--episode", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--tags", default="{}")
    args = ap.parse_args()

    d = pathlib.Path(args.dir)
    plan = json.loads((d / "plan.json").read_text())
    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    rows = score(turn_windows(plan), turns, transcribe(pathlib.Path(args.audio)))
    bad = [r for r in rows if r["wer"] >= args.threshold and r["words"] >= 4]
    for r in rows:
        mark = "BAD " if r in bad else "    "
        print(f"{mark}t{r['turn']:02d} {r['start']:6.1f}-{r['end']:6.1f} {r['speaker']:8} "
              f"wer={r['wer']:.2f} | {r['heard'][:70]!r}")
    print(f"\n{len(bad)}/{len(rows)} turns over {args.threshold:.0%}")
    if args.check or not bad:
        return 0

    from remix import master

    bus, sr = sf.read(args.audio, dtype="float32")
    if bus.ndim > 1:
        bus = bus.mean(axis=1)
    tags = json.loads(args.tags)
    fade = int(0.02 * SR)
    for r in bad:
        y = render_line(r["text"], r["speaker"], tags)
        a, b = int(r["start"] * SR), int(r["end"] * SR)
        y = fit(y, b - a)
        y[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        bus[a:b] = y
        print(f"replaced turn {r['turn']} ({r['speaker']}, {b-a} samples) with {len(y)}")
    peak = float(np.max(np.abs(bus))) or 1.0
    if peak > 0.99:
        bus *= 0.99 / peak
    raw = d / "repaired.wav"
    sf.write(str(raw), bus, SR, subtype="PCM_24")
    stats = master(raw, pathlib.Path(args.out))
    print(json.dumps({"out": args.out, "in_i": stats.get("input_i")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
