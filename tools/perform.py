"""Give the re-voiced turns the performance range of the original take.

The two-stage build gets the timbre and the spectrum right, but IndexTTS holds
a line on one pitch for longer than the hosts do: measured dwell 33-35 % against
29-31 % in the corpus, and the same narrow range top to bottom. The VibeVoice
render it was built from has that movement; the re-synthesis did not carry all
of it across the prompt.

So this pass measures, per turn, what the clone did and what the performance
did, and moves only the difference:

  * pitch  -- WORLD's f0 contour is stretched about the line's own median, so
              the register is unchanged and the span between the low and high
              points matches the take (capped at the host's own corpus span).
              Formants and aperiodicity are the original, so the voice does not
              move. 5 ms frames, and a turn whose span already matches skips
              the vocoder, because the vocoder itself costs identity.
  * level  -- the 20 ms RMS envelope is expanded about the line's median by
              `--dyn` as a smooth gain curve (no compressor), so stressed
              syllables lean and the rest drop. Separately, the take's
              loudness relative to the speaker's median is written to the gain
              sidecar, so a shouted line stays shouted instead of every turn
              landing at the same -20 LUFS.

The result is a normal per-line cache (`NNN-drama.wav` plus a `NNN-drama.gain`
sidecar the mixer reads).

    tools/perform.py --cache /tmp/two-dam3 --episode data/hifi/episode-dam.json \
        --renders /tmp/vv7/renders --out /tmp/two-perf \
        --range 0.85 --level 1.0 --dyn 1.25
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pyworld as pw
import soundfile as sf

SR = 24000


def load(path: pathlib.Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr != SR:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return np.asarray(y, np.float32).reshape(-1), SR


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def span_st(f0: np.ndarray) -> tuple[float, float]:
    """p10..p90 pitch span in semitones, and the line's median f0."""
    v = f0[f0 > 0]
    if v.size < 20:
        return 0.0, 0.0
    med = float(np.median(v))
    st = 12 * np.log2(v / med)
    return float(np.percentile(st, 90) - np.percentile(st, 10)), med


def speech_db(y: np.ndarray) -> float:
    hop = int(0.02 * SR)
    n = len(y) // hop
    if n < 5:
        return db(float(np.sqrt((y ** 2).mean())))
    rms = np.sqrt((y[: n * hop].reshape(-1, hop) ** 2).mean(1))
    keep = rms[rms > float(np.percentile(rms, 40))]
    return db(float(np.sqrt((keep ** 2).mean())) if keep.size else 0.0)


def stretch(f0: np.ndarray, ratio: float) -> np.ndarray:
    out = f0.copy()
    v = out > 0
    if not v.any() or abs(ratio - 1.0) < 1e-3:
        return out
    med = float(np.median(out[v]))
    st = 12 * np.log2(out[v] / med) * ratio
    out[v] = (med * 2 ** (st / 12)).astype(np.float64)
    return out


def expand(y: np.ndarray, amount: float, smooth: float = 0.04) -> np.ndarray:
    """Widen the short-term level span inside a line, without a compressor.

    The clone arrives with most syllables at the same loudness. Real speech
    leans on the stressed one and drops the rest. This measures a 20 ms RMS
    envelope in dB, scales its distance from the line's own median, smooths
    the correction over 40 ms and applies it as a gain curve, so the waveform
    (and the timbre) is untouched.
    """
    if amount <= 0:
        return y
    hop = int(0.02 * SR)
    n = len(y) // hop
    if n < 4:
        return y
    rms = np.sqrt((y[: n * hop].reshape(-1, hop) ** 2).mean(1))
    lvl = db(rms)
    med = float(np.median(lvl[lvl > lvl.max() - 30]))
    want = med + (lvl - med) * amount
    gain = 10 ** ((want - lvl) / 20)
    k = max(1, int(smooth * SR / hop))
    gain = np.convolve(gain, np.ones(k) / k, mode="same")
    curve = np.repeat(gain, hop)[: len(y)]
    if len(curve) < len(y):
        curve = np.pad(curve, (0, len(y) - len(curve)), mode="edge")
    return (y * curve.astype(np.float32)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--range", type=float, default=0.75,
                    help="share of the missing pitch span to add, 0..1")
    ap.add_argument("--level", type=float, default=0.6,
                    help="share of the take's level offset to apply, 0..1")
    ap.add_argument("--dyn", type=float, default=1.0,
                    help="expander on the short-term level envelope, 1 = off")
    ap.add_argument("--max-range", type=float, default=1.35)
    ap.add_argument("--targets", default="/tmp/targets-flow.json",
                    help="per-host corpus prosody; caps the span at the hosts' own")
    ap.add_argument("--target-scale", type=float, default=1.15)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ep = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    src, dst = pathlib.Path(args.cache), pathlib.Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    n = len(ep) if not args.limit else args.limit

    targets = {}
    tp = pathlib.Path(args.targets)
    if tp.exists():
        targets = json.loads(tp.read_text())
    refs = [load(pathlib.Path(args.renders) / f"{i:03d}-drama.wav")[0] for i in range(n)]
    base: dict[str, float] = {}
    for i, turn in enumerate(ep[:n]):
        base.setdefault(turn["speaker"], []).append(speech_db(refs[i]))
    med = {h: float(np.median(v)) for h, v in base.items()}

    for i in range(n):
        turn = ep[i]
        y, _ = load(src / f"{i:03d}-drama.wav")
        # 5 ms frames: the default 10 ms costs ~0.03 identity on the anchor
        # before any pitch move at all, and Marques loses the most.
        f0, sp, ap = pw.wav2world(y.astype(np.float64), SR, frame_period=5.0)
        r_clip, _ = span_st(f0)
        r_take, _ = span_st(pw.harvest(refs[i].astype(np.float64), SR, frame_period=5.0)[0])
        ratio = 1.0
        if r_clip > 0.3 and r_take > 0:
            goal = r_take
            if turn["speaker"] in targets:
                goal = min(goal, targets[turn["speaker"]]["rng"] * args.target_scale)
            want = min(args.max_range, goal / r_clip)
            ratio = 1.0 + (max(1.0, want) - 1.0) * args.range
        if ratio - 1.0 >= 0.04:
            out = pw.synthesize(stretch(f0, ratio), sp, ap, SR,
                                frame_period=5.0).astype(np.float32)
            out = out[: len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))
        else:
            out = y.copy()  # nothing worth the vocoder
        out = expand(out, args.dyn)

        off = (speech_db(refs[i]) - med[turn["speaker"]]) * args.level
        off = float(np.clip(off, -3.0, 3.0))

        peak = float(np.max(np.abs(out))) or 1.0
        out = (out / peak * 0.89).astype(np.float32)
        sf.write(str(dst / f"{i:03d}-drama.wav"), out, SR, subtype="PCM_24")
        (dst / f"{i:03d}-drama.gain").write_text(f"{off:.3f}\n")
        print(f"{i:03d} {turn['speaker']:8} range {r_clip:.1f}->{r_clip * ratio:.1f} st "
              f"(take {r_take:.1f}) level {off:+.1f} dB", flush=True)

    print(json.dumps({"out": str(dst), "turns": n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
