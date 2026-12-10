"""Measure every local voice so we can match hosts by vocal character.

For each voice: synthesize a fixed paragraph, then estimate
  f0      median fundamental frequency (Hz)  -> perceived pitch / gender
  rate    words per second                  -> energy / briskness
  cent    spectral centroid (kHz)           -> brightness / mic presence
  cv      RMS coefficient of variation      -> expressiveness
Outputs JSON for the casting table.
"""
import json
import statistics
import subprocess
import sys
import wave
import io

import numpy as np
import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8899"
TEXT = ("So here is the thing about this, and I keep coming back to it: "
        "the hardware finally caught up with the idea. It is fast, it is quiet, "
        "and honestly it changes how the whole workflow feels.")

VOICES = [
    "sesame_turbo", "sesame_miles", "sesame_marvis", "pocket_alba",
    "pocket_cosette", "pocket_fantine", "pocket_marius",
    "mia_soft", "mia_warm", "mia_bright", "mia_velvet",
    "bf_emma", "am_michael",
]


def f0_median(x, sr):
    # frame-wise autocorrelation pitch on voiced 40ms windows
    win = int(0.04 * sr)
    hop = int(0.02 * sr)
    vals = []
    for i in range(0, len(x) - win, hop):
        f = x[i:i + win]
        if np.sqrt((f ** 2).mean()) < 0.02:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[win - 1:]
        lo, hi = int(sr / 400), int(sr / 60)
        if hi >= len(ac):
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if lag > 0:
            vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def analyse(wav: bytes):
    with wave.open(io.BytesIO(wav), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    dur = len(x) / sr
    rate = len(TEXT.split()) / dur
    spec = np.abs(np.fft.rfft(x[: sr * 8]))
    freqs = np.fft.rfftfreq(len(x[: sr * 8]), 1 / sr)
    cent = float((spec * freqs).sum() / max(spec.sum(), 1)) / 1000
    rms = np.sqrt(x ** 2)
    cv = float(rms.std() / max(rms.mean(), 1e-6))
    return {"f0": round(f0_median(x, sr), 1), "rate": round(rate, 2),
            "cent": round(cent, 2), "cv": round(cv, 2), "dur": round(dur, 1)}


def main():
    out = {}
    for v in VOICES:
        try:
            r = httpx.post(f"{BASE}/api/tts", json={"text": TEXT, "voice": v, "speed": 1.0}, timeout=180)
            if r.status_code != 200:
                out[v] = {"error": r.status_code}
                continue
            out[v] = analyse(r.content)
            print(f"{v:16s} {out[v]}", flush=True)
        except Exception as e:  # noqa: BLE001
            out[v] = {"error": str(e)}
    with open("/tmp/voice_analysis.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nmedian f0 across voices:", statistics.median([m["f0"] for m in out.values() if "f0" in m]))


if __name__ == "__main__":
    main()
