"""Move each cloned host onto the real host's spectral shape, measured the same way.

`timbre.match` already does this, but it targets a curve built from `clean.jsonl`
with its own band scheme and lets any band move up to 8 dB. Measured against the
same real clips with one estimator on both sides, the shipped mix ends up
*hollow and bright*: 4-10 dB shy at 80-180 Hz and 3-10 dB hot at 4-8 kHz, which
is the "thin, hissy, not clean" note rather than anything the pitch work can fix.

This tool measures real and synthetic with the identical estimator, so the delta
is a real spectral difference and not an artefact of two different band schemes.
The correction is a fixed per-host minimum-phase EQ, clamped and tapered, applied
to each turn before placement.

    # measure the real corpus, one profile per host
    .venv/bin/python tools/eqfix.py profile

    # what the current render is off by, per host
    .venv/bin/python tools/eqfix.py delta --wav out.m4a --plan plan.json

    # A/B a single file
    .venv/bin/python tools/eqfix.py apply --in x.wav --out y.wav --who Ellis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SR = 24000
CACHE = ROOT / "data/eqfix"
CORPUS = ROOT / "data/dataset/clean_fixed.jsonl"

# One band scheme, used for the corpus, for the render and for the correction.
BANDS = [(40, 80), (80, 120), (120, 180), (180, 250), (250, 350), (350, 500),
         (500, 700), (700, 1000), (1000, 1400), (1400, 2000), (2000, 2800),
         (2800, 4000), (4000, 5600), (5600, 8000), (8000, 11000)]
CENTRES = np.array([(lo + hi) / 2 for lo, hi in BANDS])
MAX_DB = 6.0


def load(path: Path, sr: int = SR) -> np.ndarray:
    y, got = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if got != sr:
        import librosa
        y = librosa.resample(y, orig_sr=got, target_sr=sr, res_type="soxr_hq")
    return np.asarray(y, np.float32)


def profile(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Mean band power in dB, normalised to its own mean: a shape, not a level.

    Voiced frames only. Same estimator on both sides of every comparison.
    """
    import librosa

    S = np.abs(librosa.stft(y.astype(np.float32), n_fft=1024, hop_length=256)) ** 2
    e = S.sum(0)
    keep = e > np.percentile(e, 40)
    P = S[:, keep].mean(1)
    f = np.fft.rfftfreq(1024, 1 / sr)
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < min(hi, sr / 2))
        out.append(10 * np.log10(P[m].mean() + 1e-20) if m.any() else np.nan)
    v = np.array(out, dtype=np.float64)
    v = np.where(np.isnan(v), np.nanmean(v), v)
    return v - v.mean()


def corpus_targets(per_host: int = 25) -> dict[str, np.ndarray]:
    rows = [json.loads(line) for line in CORPUS.read_text().splitlines() if line.strip()]
    by: dict[str, list[Path]] = {}
    for r in rows:
        by.setdefault(r["speaker"], []).append(ROOT / "data/dataset" / r["audio"])
    out = {}
    for host, paths in by.items():
        acc = [profile(load(p)) for p in paths[:per_host] if p.exists()]
        if acc:
            out[host] = np.mean(acc, axis=0)
    return out


def targets() -> dict[str, np.ndarray]:
    """Cached corpus profiles, computed on first use."""
    path = CACHE / "targets.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    t = corpus_targets()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **t)
    return t


def segments(wav: Path, plan: Path) -> dict[str, np.ndarray]:
    """Per-host spectrum of a finished mix, cut up by the plan's segments."""
    y = load(wav)
    sr = SR
    doc = json.loads(Path(plan).read_text())
    chunks: dict[str, list[np.ndarray]] = {}
    for s in doc["segments"]:
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        if b - a > 2000:
            chunks.setdefault(s["label"], []).append(y[a:b])
    return {h: profile(np.concatenate(c)) for h, c in chunks.items() if c}


def takes_delta(takes: Path, episode: Path, amount: float,
                clamp: float) -> dict[str, list[float]]:
    """Per-host delta measured on turns preprocessed exactly as `perline.build` does.

    This is the right place to measure: `build` runs norm_lufs -> timbre.match ->
    (this correction) on every turn, so the curve has to cancel the error that is
    left at *that* point. Measuring the finished mix instead mixes in the room
    bed and the overlaps, and the resulting curve overshoots the takes badly
    (Ellis came out 7 dB down at 4-5.6 kHz).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import perline
    import timbre

    ep = json.loads(Path(episode).read_text())
    real = targets()
    acc: dict[str, list[np.ndarray]] = {}
    for i, t in enumerate(ep["turns"]):
        p = takes / f"{i:03d}-drama.wav"
        if not p.exists():
            p = takes / f"{i:03d}-vc.wav"
        if not p.exists():
            continue
        y = perline.norm_lufs(perline.load_mono(p), -20.0)
        try:
            y = timbre.match(y, t["speaker"], 1.0)
        except FileNotFoundError:
            pass
        acc.setdefault(t["speaker"], []).append(profile(y))
    out = {}
    for host, items in acc.items():
        if host not in real:
            continue
        d = np.clip((np.mean(items, axis=0) - real[host]) * amount, -clamp, clamp)
        out[host] = [round(float(v), 2) for v in d]
    return out


def delta(wav: Path, plan: Path, amount: float, clamp: float) -> dict[str, list[float]]:
    real = targets()
    out = {}
    for host, got in segments(wav, plan).items():
        if host not in real:
            continue
        d = np.clip((got - real[host]) * amount, -clamp, clamp)
        out[host] = [round(float(v), 2) for v in d]
    return out


def pooled(d: dict[str, list[float]]) -> list[float]:
    """One curve for every host: the mean delta, so it cannot overfit a clip."""
    return [round(float(v), 2) for v in np.mean(np.array(list(d.values())), axis=0)]


def curve(host: str, amount: float = 1.0, clamp: float = MAX_DB) -> np.ndarray:
    """Correction in dB per band: the negative of the measured delta.

    Built from `data/eqfix/<host>.json` when `delta` has been written, else from
    nothing (a flat curve). The sign convention is the one `apply` expects.
    """
    path = CACHE / f"{host.lower()}.json"
    if not path.exists():
        path = CACHE / "global.json"
    if not path.exists():
        return np.zeros(len(BANDS))
    d = np.array(json.loads(path.read_text())["delta_db"], dtype=np.float64)
    return np.clip(-d * amount, -clamp, clamp)


def design(g_db: np.ndarray, sr: int = SR, taps: int = 513) -> np.ndarray:
    """Minimum-phase FIR from a band correction curve."""
    from scipy.signal import firwin2, minimum_phase

    # No forced unity anchors: the curve is free below 40 Hz and above 11 kHz,
    # otherwise a 0 dB point at DC and at Nyquist drags the first and last
    # bands halfway back to flat (that was worth ~4 dB of the 8 kHz fix).
    fq = np.concatenate(([0.0], CENTRES, [12000.0, sr / 2]))
    gd = np.concatenate(([g_db[0]], g_db, [g_db[-1], g_db[-1] - 3.0]))
    fq[-1] = sr / 2
    keep = np.concatenate(([True], np.diff(fq) > 1e-4))
    fq, gd = fq[keep], gd[keep]
    # minimum_phase() of a symmetric FIR has the square root of its magnitude
    # (|H| = |Hmin|^2), so a g dB request needs 2g dB of design gain -- i.e. g/10
    # in the amplitude exponent, not g/20.
    lin = np.clip(10 ** (gd / 10), 0.05, 20.0)
    b = firwin2(taps, fq, lin, fs=sr)
    return minimum_phase(b, n_fft=2048)


def lowshelf(y: np.ndarray, sr: int, fc: float, gain_db: float) -> np.ndarray:
    """RBJ low shelf: exact, unlike a 257-tap FIR below 150 Hz."""
    from scipy.signal import sosfilt

    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * fc / sr
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / 2 * np.sqrt(2)
    sq = 2 * np.sqrt(a) * alpha
    b0 = a * ((a + 1) - (a - 1) * cw + sq)
    b1 = 2 * a * ((a - 1) - (a + 1) * cw)
    b2 = a * ((a + 1) - (a - 1) * cw - sq)
    a0 = (a + 1) + (a - 1) * cw + sq
    a1 = -2 * ((a - 1) + (a + 1) * cw)
    a2 = (a + 1) + (a - 1) * cw - sq
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    out = sosfilt(sos, y).astype(np.float32)
    rms = float(np.sqrt((y ** 2).mean())) + 1e-9
    r2 = float(np.sqrt((out ** 2).mean())) + 1e-9
    return (out * (rms / r2)).astype(np.float32)


def highshelf(y: np.ndarray, sr: int, fc: float, gain_db: float) -> np.ndarray:
    """RBJ high shelf, mirror of `lowshelf`."""
    from scipy.signal import sosfilt

    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * fc / sr
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / 2 * np.sqrt(2)
    sq = 2 * np.sqrt(a) * alpha
    b0 = a * ((a + 1) + (a - 1) * cw + sq)
    b1 = -2 * a * ((a - 1) + (a + 1) * cw)
    b2 = a * ((a + 1) + (a - 1) * cw - sq)
    a0 = (a + 1) - (a - 1) * cw + sq
    a1 = 2 * ((a - 1) - (a + 1) * cw)
    a2 = (a + 1) - (a - 1) * cw - sq
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])
    out = sosfilt(sos, y).astype(np.float32)
    rms = float(np.sqrt((y ** 2).mean())) + 1e-9
    r2 = float(np.sqrt((out ** 2).mean())) + 1e-9
    return (out * (rms / r2)).astype(np.float32)


def apply(y: np.ndarray, g_db: np.ndarray, sr: int = SR) -> np.ndarray:
    from scipy.signal import fftconvolve

    if not np.any(np.abs(g_db) > 1e-3):
        return y.astype(np.float32)
    b = design(g_db, sr)
    out = fftconvolve(y, b)[:len(y)].astype(np.float32)
    rms = float(np.sqrt((y ** 2).mean())) + 1e-9
    r2 = float(np.sqrt((out ** 2).mean())) + 1e-9
    return (out * (rms / r2)).astype(np.float32)


def match(y: np.ndarray, who: str, amount: float = 1.0) -> np.ndarray:
    return apply(y, curve(who, amount))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("profile", "delta", "apply"))
    ap.add_argument("--wav", default="")
    ap.add_argument("--takes", default="")
    ap.add_argument("--episode", default=str(ROOT / "data/hifi/episode.json"))
    ap.add_argument("--plan", default="")
    ap.add_argument("--in", dest="src", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--who", default="")
    ap.add_argument("--amount", type=float, default=1.0)
    ap.add_argument("--clamp", type=float, default=MAX_DB)
    args = ap.parse_args()

    if args.stage == "profile":
        t = corpus_targets()
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE / "targets.npz", **t)
        for host, v in sorted(t.items()):
            print(f"{host:8} " + " ".join(f"{x:+5.1f}" for x in v))
        g = pooled(d)
        (CACHE / "global.json").write_text(
            json.dumps({"delta_db": g, "amount": args.amount,
                        "clamp_db": args.clamp, "bands": BANDS}, indent=1))
        print(f"{'pooled':8} " + " ".join(f"{x:+5.1f}" for x in g))
        return 0

    if args.stage == "delta":
        if args.takes:
            d = takes_delta(Path(args.takes), Path(args.episode), args.amount, args.clamp)
        else:
            d = delta(Path(args.wav), Path(args.plan), args.amount, args.clamp)
        CACHE.mkdir(parents=True, exist_ok=True)
        for host, v in sorted(d.items()):
            (CACHE / f"{host.lower()}.json").write_text(
                json.dumps({"delta_db": v, "amount": args.amount,
                            "clamp_db": args.clamp, "bands": BANDS}, indent=1))
            print(f"{host:8} " + " ".join(f"{x:+5.1f}" for x in v))
        g = pooled(d)
        (CACHE / "global.json").write_text(
            json.dumps({"delta_db": g, "amount": args.amount,
                        "clamp_db": args.clamp, "bands": BANDS}, indent=1))
        print(f"{'pooled':8} " + " ".join(f"{x:+5.1f}" for x in g))
        return 0

    y = load(Path(args.src))
    sf.write(args.out, match(y, args.who, args.amount), SR, subtype="PCM_24")
    print(f"{args.out}: eq {args.who} x{args.amount}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
