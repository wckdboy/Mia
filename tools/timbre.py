"""Make synthetic speech sit in the same spectrum as the real host.

The cloned voices measure +4 to +6 dB thin at 60-120 Hz and slightly bright at
2-6 kHz against the hosts' own recordings. That difference is most of what makes
a clone read as "not him" even when the embedding similarity is high.

    .venv/bin/python tools/timbre.py profile          # measure the hosts
    .venv/bin/python tools/timbre.py apply --in x.wav --out y.wav --who Marques
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SR = 24000
CACHE = ROOT / "data/timbre"
BANDS = [(40, 80), (80, 120), (120, 180), (180, 250), (250, 350), (350, 500),
         (500, 700), (700, 1000), (1000, 1400), (1400, 2000), (2000, 2800),
         (2800, 4000), (4000, 5600), (5600, 8000), (8000, 11000)]
MAX_GAIN_DB = 8.0


def load(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = int(np.gcd(int(sr), SR))
        y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
    return y


def stft_power(y: np.ndarray, nfft: int = 1024, hop: int = 256) -> tuple[np.ndarray, np.ndarray]:
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    w = np.hanning(nfft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(y, nfft)[::hop] * w
    S = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return S, np.fft.rfftfreq(nfft, 1 / SR)


def band_curve(S: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Mean band energy, normalised to its own mean (a shape, not a level)."""
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(10 * np.log10(S[:, m].mean() + 1e-20))
    v = np.array(out, dtype=np.float64)
    return v - v.mean()


def voiced_only(y: np.ndarray) -> np.ndarray:
    """Drop silence: unvoiced gaps would flatter every curve equally and raise noise."""
    fr = np.lib.stride_tricks.sliding_window_view(y, 480)[::240]
    e = np.sqrt((fr ** 2).mean(1))
    keep = e > max(np.percentile(e, 30), 1e-4)
    out = []
    for i, k in enumerate(keep):
        if k:
            out.append(y[i * 240:i * 240 + 480])
    return np.concatenate(out) if out else y


def hosts() -> list[str]:
    return sorted(json.loads((ROOT / "data/refs/refs.json").read_text()))


def profile(args) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (ROOT / "data/dataset/clean.jsonl").read_text().splitlines() if l.strip()]
    refs = json.loads((ROOT / "data/refs/refs.json").read_text())
    table = {}
    for name in hosts():
        pool = [r for r in rows if r["speaker"] == name and r.get("quality", 0) >= 0.72
                and 1.5 <= r.get("words_per_second", 0) <= 5.0]
        pool.sort(key=lambda r: -r.get("quality", 0))
        y = []
        for r in pool:
            p = ROOT / "data/dataset" / r["audio"]
            if p.exists() and not any(r["source_episode"] == x["episode"] for x in refs.get(name, [])):
                y.append(load(p)[:SR * 4])
            if sum(len(v) for v in y) > SR * 75:
                break
        if not y:
            for x in refs.get(name, []):
                y.append(load(ROOT / x["wav"]))
        audio = voiced_only(np.concatenate(y))
        S, f = stft_power(audio)
        curve = band_curve(S, f)
        rms = float(np.sqrt((audio ** 2).mean()))
        np.savez(CACHE / f"{name.lower()}.npz", curve=curve,
                 bands=np.array(BANDS), rms=np.float64(rms), seconds=np.float64(len(audio) / SR))
        table[name] = {"curve_db": [round(float(v), 2) for v in curve],
                       "rms_dbfs": round(20 * np.log10(rms + 1e-9), 1),
                       "seconds": round(len(audio) / SR, 1)}
        print(f"{name:8} {len(audio)/SR:6.1f}s rms {table[name]['rms_dbfs']:6.1f} dBFS "
              f"60-120 {curve[0]:+5.1f}/{curve[1]:+5.1f} 2-4k {curve[11]:+5.1f} "
              f"6-8k {curve[13]:+5.1f}")
    (CACHE / "targets.json").write_text(json.dumps(table, indent=1))
    return 0


def gain_curve(who: str, source: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """EQ gain in dB that moves `source` onto the host's own spectral shape."""
    z = np.load(CACHE / f"{who.lower()}.npz")
    bands = z["bands"]
    target = z["curve"]
    S, f = stft_power(voiced_only(source))
    delta = np.clip((target - band_curve(S, f)) * amount, -MAX_GAIN_DB, MAX_GAIN_DB)
    f = np.fft.rfftfreq(1024, 1 / SR)
    centres = np.array([(lo + hi) / 2 for lo, hi in bands])
    g = np.interp(f, centres, delta)
    # a gentle shelf at the very top so we never create a hole above 11 kHz
    g[f > 10500] = g[f > 10500] * np.linspace(1, 0.4, (f > 10500).sum())
    return g


def apply_eq(y: np.ndarray, g_db: np.ndarray, nfft: int = 1024, hop: int = 256) -> np.ndarray:
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    w = np.hanning(nfft).astype(np.float32)
    g = (10 ** (g_db / 20)).astype(np.float32)
    out = np.zeros(len(y) + nfft, dtype=np.float32)
    norm = np.zeros(len(y) + nfft, dtype=np.float32)
    for i in range(0, len(y) - nfft + 1, hop):
        frame = y[i:i + nfft] * w
        frame = np.fft.irfft(np.fft.rfft(frame) * g, nfft).astype(np.float32)
        out[i:i + nfft] += frame * w
        norm[i:i + nfft] += w ** 2
    out = out[:len(y)] / np.maximum(norm[:len(y)], 1e-6)
    return out.astype(np.float32)


def match(y: np.ndarray, who: str, amount: float = 1.0) -> np.ndarray:
    """EQ toward the host's spectral shape, then restore the input level."""
    rms = float(np.sqrt((y ** 2).mean())) + 1e-9
    z = apply_eq(y, gain_curve(who, y, amount))
    r2 = float(np.sqrt((z ** 2).mean())) + 1e-9
    return (z * (rms / r2)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("profile", "apply"))
    ap.add_argument("--in", dest="src", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--who", default="")
    ap.add_argument("--amount", type=float, default=1.0)
    args = ap.parse_args()
    if args.stage == "profile":
        return profile(args)
    y = load(Path(args.src))
    sf.write(args.out, match(y, args.who, args.amount), SR, subtype="PCM_24")
    print(f"{args.out}: eq {args.who} x{args.amount}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
