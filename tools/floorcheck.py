"""How loud and what colour is the silence? Compare our mix to real episodes.

    .venv/bin/python tools/floorcheck.py --audio samples/podcast-5min-mia.m4a
    .venv/bin/python tools/floorcheck.py --real      # the 40 source episodes

The user's note on the round-six mix was "slight background noise". This says
what that is, in numbers that do not depend on mastering level:

  * depth -- how far the pauses sit under the talking, in dB. Real Waveform
    episodes sit 37.6-40.5 dB down; ours sat 21 dB down, so the room was
    audible under every gap.
  * shape -- the pause spectrum, relative to the 80-160 Hz band. Real pauses
    are rumble and HVAC and fall ~25 dB by 1 kHz; a pink bed or a resampled
    one is far flatter, and that flat part is the hiss.

Only true pauses count: 20 ms frames at least 30 dB under the talking for at
least 0.2 s, with 60 ms trimmed off each end so no breath or reverb tail is
measured.
"""

from __future__ import annotations

import argparse

import numpy as np
import soundfile as sf
from scipy.signal import welch

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
SR = 24000
BANDS = [(40, 80), (80, 160), (160, 320), (320, 640),
         (640, 1280), (1280, 2560), (2560, 5120), (5120, 10240)]
HOP = int(0.02 * SR)


def decode(path) -> np.ndarray:
    import pathlib
    import subprocess
    import tempfile

    p = pathlib.Path(path)
    if p.suffix in (".wav", ".flac"):
        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        return np.asarray(y, np.float32)
    w = pathlib.Path(tempfile.mkdtemp()) / "x.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-ac", "1",
                    "-ar", str(SR), str(w)], check=True)
    y, _ = sf.read(str(w), dtype="float32")
    return np.asarray(y, np.float32)


def pauses(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    n = len(y) // HOP
    e = np.sqrt((y[:n * HOP].reshape(n, HOP) ** 2).mean(axis=1))
    db = 20 * np.log10(e + 1e-9)
    speech = float(np.percentile(db[db > np.median(db) - 30], 60))
    quiet = db < speech - 30.0
    out = []
    i = 0
    trim = int(0.06 * SR)
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        a, b = i * HOP + trim, j * HOP - trim
        if b - a >= int(0.2 * SR):
            out.append(y[a:b])
        i = j
    bed = np.concatenate(out) if out else np.zeros(0, np.float32)
    return bed, speech, float(len(out))


def report(name: str, bed: np.ndarray, speech: float, n: int) -> None:
    if not len(bed):
        print(f"{name:10} speech {speech:6.1f}  no pause is 30 dB under the "
              f"talking -- the bed never gets out of the way")
        return
    level = 20 * np.log10(np.sqrt((bed ** 2).mean()) + 1e-12)
    f, p = welch(bed, SR, nperseg=2048)
    b = [10 * np.log10(p[(f >= lo) & (f < hi)].mean() + 1e-20) for lo, hi in BANDS]
    rel = [x - b[1] for x in b]
    print(f"{name:10} speech {speech:6.1f}  pause {level:6.1f}  "
          f"depth {level - speech:+6.1f} dB  gaps {n:3.0f}  band, rel. 80-160: "
          + " ".join(f"{x:+6.1f}" for x in rel))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--real", action="store_true",
                    help="measure the source episodes in data/waveform")
    ap.add_argument("--episodes", type=int, default=6)
    args = ap.parse_args()
    print("band, relative to 80-160 Hz: " + " ".join(f"{lo:>6}" for lo, _ in BANDS))
    for p in args.audio:
        report(str(p).split("/")[-1][:10], *pauses(decode(p)))
    if args.real:
        files = sorted((ROOT / "data/waveform").glob("*.flac"))[:args.episodes]
        for f in files:
            report(f.name[:10], *pauses(decode(f)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
