"""Render a whole multi-host episode in one VibeVoice pass.

Existing rounds render each line solo, then stitch. VibeVoice is a
dialogue-native TTS: it takes the script with `Speaker N:` labels and one
reference clip per speaker, and generates the whole conversation in a single
context, so turn-taking, pitch continuity and room are decided by one model
instead of by a mixer.

    tools/vibecast.py --episode data/hifi/episode-dam.json --out /tmp/vv/direct.wav

The model is mlx (microsoft/VibeVoice-1.5B, 4 speakers, MIT). A 1.5B pass
over five minutes is minutes, not hours, on this machine.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
REFS = ROOT / "data/hifi/refs"


def pick_ref(host: str, prefer: str = "refa") -> pathlib.Path:
    """The cleanest reference we have for a host: explicit, else refa, else refb."""
    for name in (prefer, "refa", "refb"):
        p = REFS / host / f"{name}.wav"
        if p.exists():
            return p
    raise SystemExit(f"no reference audio for {host} in {REFS / host}")


def build_script(turns: list[dict]) -> tuple[str, list[str]]:
    """VibeVoice's non-streaming script format, plus the speaker order it implies.

    The model numbers speakers by first appearance and expects exactly one
    reference per number in that order, so the mapping is derived here rather
    than assumed.
    """
    order: list[str] = []
    for t in turns:
        if t["speaker"] not in order:
            order.append(t["speaker"])
    lines = [f"Speaker {order.index(t['speaker']) + 1}: {t['text']}" for t in turns]
    return "\n".join(lines), order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="microsoft/VibeVoice-1.5B")
    ap.add_argument("--ref", action="append", default=[], metavar="HOST=FILE")
    ap.add_argument("--ref-suffix", default="refa")
    ap.add_argument("--cfg", type=float, default=1.5)
    ap.add_argument("--ddpm", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ep = json.loads(pathlib.Path(args.episode).read_text())
    turns = ep["turns"]
    script, order = build_script(turns)

    explicit = dict(x.split("=", 1) for x in args.ref if "=" in x)
    refs = [pathlib.Path(explicit[h]) if h in explicit else pick_ref(h, args.ref_suffix)
            for h in order]

    from mlx_audio.tts import load

    t0 = time.time()
    model = load(args.model)
    print(f"model loaded in {time.time() - t0:.1f}s; speakers {order}", flush=True)

    if args.seed:
        import mlx.core as mx

        mx.random.seed(args.seed)

    kwargs = dict(ref_audio=[str(p) for p in refs], cfg_scale=args.cfg)
    if args.ddpm:
        kwargs["ddpm_steps"] = args.ddpm
    if args.max_tokens:
        kwargs["max_tokens"] = args.max_tokens

    t1 = time.time()
    audio = None
    for result in model.generate(text=script, verbose=True, **kwargs):
        audio = result.audio
        sr = result.sample_rate
    if audio is None:
        raise SystemExit("model produced no audio")
    secs = len(audio) / sr
    print(f"rendered {secs:.1f}s in {time.time() - t1:.1f}s "
          f"({secs / max(1e-9, time.time() - t1):.2f}x realtime)", flush=True)

    y = np.array(audio, dtype=np.float32).reshape(-1)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, y, sr, subtype="PCM_24")
    print(json.dumps({"out": str(out), "seconds": round(secs, 2), "sr": sr,
                      "speakers": order}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
