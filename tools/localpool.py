#!/usr/bin/env python3
"""Render a candidate pool on this Mac, so take selection has room again.

Round eight ended with a picker that was already at its ceiling: with three
takes per turn the shipped set could not move dwell below 33 % for Marques,
Andrew and Adam, could not lift Andrew's range past 5.9 st, and could not put
Ellis above 100 Hz. Those are not selection errors, they are what the renderer
offered. Three takes sampled from one engine around one reference give one
prosodic shape with noise on it.

The machine can render two more engines locally, free: Chatterbox multilingual
(2.5 GB, ~2x realtime, wide pitch movement) and Drama 3 (22 GB, ~0.6x
realtime, slower and steadier). Their takes land in different places on every
axis the corpus measures -- register, range, dwell, line fall -- so a pool that
contains all three spans the real hosts instead of clustering near one corner
of it.

Output is the mixer's flat layout, one file per take:

    <out>/NNN-cbK.wav   Chatterbox, take K
    <out>/NNN-d3K.wav   Drama 3, take K

Existing files are kept, so an interrupted run resumes. `tools/pickpro.py`
reads this directory; `perline.py mix` needs a picked directory.

    .venv/bin/python tools/localpool.py --episode data/hifi/episode.json \
        --out /tmp/pool-r9 --cb 3 --d3 2
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import time

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFS = ROOT / "data/hifi/refs"
CHATTERBOX = ROOT / "models/chatterbox-multilingual-v3"
DRAMA = ROOT / "models/drama-3-4bit"

# Exaggeration is Chatterbox's emotion dial. Sampling it per take is the point:
# at 0.35 the line sits and holds a note, at 0.65 it leans on words. The corpus
# hosts do both, depending on the sentence, so both belong in the pool.
CB_EXAGGERATION = (0.35, 0.5, 0.65)


def clean(text: str) -> str:
    return re.sub(r"\[[^\]]*\]", " ", text).strip()


def finish(y: np.ndarray, sr: int) -> np.ndarray:
    """Trim to speech and peak-normalise; loudness is the mixer's job."""
    k = max(1, int(0.01 * sr))
    env = np.convolve(np.abs(y), np.ones(k) / k, mode="same")
    idx = np.where(env > 0.004)[0]
    if idx.size:
        pad = int(0.04 * sr)
        y = y[max(0, idx[0] - pad): idx[-1] + pad]
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak > 0:
        y = y * (0.89 / peak)
    return np.asarray(y, np.float32)


def ref_for(host: str, index: int) -> tuple[pathlib.Path, str]:
    """Rotate the host's two references, as the GPU renderer does."""
    wavs = sorted((REFS / host).glob("ref*.wav"))
    if not wavs:
        raise SystemExit(f"no reference for {host}")
    w = wavs[index % len(wavs)]
    txt = w.with_suffix(".txt")
    return w, (txt.read_text().strip() if txt.exists() else "")


def render_chatterbox(turns: list[tuple[int, dict]], out: pathlib.Path,
                      takes: int, seed: int, first: int = 0,
                      ref_shift: int = 0, temp: float = 0.9) -> None:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    t0 = time.time()
    model = load_model(str(CHATTERBOX))
    print(f"chatterbox loaded in {time.time() - t0:.1f}s", flush=True)
    conds: dict = {}
    for i, turn in turns:
        host = turn["speaker"]
        text = clean(turn["text"])
        path, _ = ref_for(host, i + ref_shift)
        for k in range(first, first + takes):
            dst = out / f"{i:03d}-cb{k}.wav"
            if dst.exists():
                continue
            exc = CB_EXAGGERATION[k % len(CB_EXAGGERATION)]
            key = (str(path), exc)
            if key not in conds:
                y, sr = sf.read(str(path), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                conds[key] = model.prepare_conditionals(mx.array(y), sr, exc)
            mx.random.seed(seed + 97 * i + 13 * k)
            t1 = time.time()
            chunks = []
            for r in model.generate(text, conds=conds[key], lang_code="en",
                                    exaggeration=exc, cfg_weight=0.5,
                                    temperature=temp, verbose=False):
                chunks.append(np.array(r.audio))
            y = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
            sf.write(str(dst), finish(y, 24000), 24000, subtype="FLOAT")
            print(f"  {i:03d}cb{k} {host:8} {len(y) / 24000:5.2f}s "
                  f"{time.time() - t1:4.1f}s", flush=True)


def render_drama(turns: list[tuple[int, dict]], out: pathlib.Path,
                 takes: int, seed: int) -> None:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    t0 = time.time()
    model = load_model(str(DRAMA))
    print(f"drama3 loaded in {time.time() - t0:.1f}s", flush=True)
    for i, turn in turns:
        host = turn["speaker"]
        text = clean(turn["text"])
        path, ref_text = ref_for(host, i)
        for k in range(takes):
            dst = out / f"{i:03d}-d3{k}.wav"
            if dst.exists():
                continue
            mx.random.seed(seed + 97 * i + 31 * k)
            t1 = time.time()
            chunks, sr = [], 44100
            for r in model.generate(text, ref_audio=str(path), ref_text=ref_text,
                                    temperature=0.8, top_p=0.8, stream=False):
                chunks.append(np.array(r.audio))
                sr = int(getattr(r, "sample_rate", 44100) or 44100)
            y = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
            sf.write(str(dst), finish(y, sr), sr, subtype="FLOAT")
            print(f"  {i:03d}d3{k} {host:8} {len(y) / sr:5.2f}s "
                  f"{time.time() - t1:4.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default=str(ROOT / "data/hifi/episode.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hosts", default="", help="comma separated; default all")
    ap.add_argument("--cb", type=int, default=3, help="Chatterbox takes per turn")
    ap.add_argument("--d3", type=int, default=2, help="Drama 3 takes per turn")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--first", type=int, default=0,
                    help="first take index; a second pass uses 3")
    ap.add_argument("--ref-shift", type=int, default=0,
                    help="rotate the reference choice by this many turns")
    ap.add_argument("--cb-temp", type=float, default=0.9)
    args = ap.parse_args()

    out = pathlib.Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    turns = list(enumerate(json.loads(
        pathlib.Path(args.episode).read_text())["turns"]))
    if args.hosts:
        want = {h.strip() for h in args.hosts.split(",") if h.strip()}
        turns = [(i, t) for i, t in turns if t["speaker"] in want]
    print(f"{len(turns)} turns -> {out} (cb {args.cb}, d3 {args.d3})",
          flush=True)
    t0 = time.time()
    if args.cb:
        render_chatterbox(turns, out, args.cb, args.seed, args.first,
                          args.ref_shift, args.cb_temp)
        gc.collect()
    if args.d3:
        render_drama(turns, out, args.d3, args.seed)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
