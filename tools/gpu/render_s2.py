#!/usr/bin/env python3
"""Render episode turns with a Fish Audio S2 checkpoint, one speaker at a time.

Runs on the GPU box (fish-speech at v2.0.0-beta in the cwd). The model and the
codec are loaded once per host and reused for every turn, so a 55-turn episode
costs a few minutes rather than a model load per line.

    python tools/gpu/render_s2.py --checkpoint checkpoints/s2-adam \
        --episode data/episode.json --refs data/refs/adam \
        --host Adam --out out/adam
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time

import numpy as np
import torch

from fish_speech.models.text2semantic.inference import (
    decode_to_audio,
    encode_audio,
    generate_long,
    init_model,
    load_codec_model,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--refs", required=True, help="dir with one .wav and .txt")
    ap.add_argument("--host", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", default="", help="comma separated turn indices")
    ap.add_argument("--takes", type=int, default=1,
                    help="render this many takes per turn for later selection")
    args = ap.parse_args()

    ckpt = pathlib.Path(args.checkpoint)
    refs = pathlib.Path(args.refs)
    wavs = sorted(refs.glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no reference wav in {refs}")
    # A reference is not only a timbre prompt: S2 copies its prosodic shape,
    # including where the line enters and how far it falls. One reference for
    # every turn therefore stamps the same contour on all of them, which reads
    # as a sawtooth at the joins. Rotate through the host's references instead,
    # so consecutive turns start from different registers.
    ref_txts = [w.with_suffix(".txt").read_text().strip() for w in wavs]
    print(f"{args.host}: {len(wavs)} references: "
          f"{', '.join(w.name for w in wavs)}", flush=True)

    turns = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    want = [int(i) for i in args.only.split(",") if i.strip()] or None
    jobs = [(i, t) for i, t in enumerate(turns)
            if t["speaker"] == args.host and (want is None or i in want)]
    if not jobs:
        raise SystemExit(f"no turns for {args.host}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    precision = torch.bfloat16
    t0 = time.time()
    # generate_long sets the KV cache up lazily on the first call; doing it here
    # as well just allocates a second one that is never used.
    model, decode_one_token = init_model(str(ckpt), device, precision, compile=False)
    codec = load_codec_model(ckpt / "codec.pth", device, precision)
    print(f"{args.host}: model + codec in {time.time() - t0:.1f}s, "
          f"codec {codec.sample_rate} Hz", flush=True)

    prompts = [encode_audio(w, codec, device).cpu() for w in wavs]

    for i, turn in jobs:
        text = re.sub(r"\[[^\]]*\]", " ", turn["text"]).strip()
        ri = i % len(wavs)
        # Sampling decides both timbre and pace, so more than one take per turn
        # gives the picker room to choose (tools/pick.py scores takes against
        # the host anchor and the turn's target words-per-second).
        for k in range(args.takes):
            dst = out / (f"{i:03d}.wav" if args.takes == 1 else f"{i:03d}-t{k}.wav")
            if dst.exists():
                continue
            torch.manual_seed(args.seed + 101 * k)
            t1 = time.time()
            gen = generate_long(
                model=model, device=device, decode_one_token=decode_one_token,
                text=text, num_samples=1, max_new_tokens=0,
                top_p=args.top_p, top_k=args.top_k, temperature=args.temperature,
                compile=False, iterative_prompt=True, chunk_length=300,
                prompt_text=[ref_txts[ri]], prompt_tokens=[prompts[ri]],
            )
            codes = []
            pieces = []
            for r in gen:
                if r.action == "sample":
                    codes.append(r.codes)
                elif r.action == "next":
                    if codes:
                        merged = torch.cat(codes, dim=1)
                        pieces.append(decode_to_audio(merged.to(device), codec))
                    codes = []
            audio = torch.cat(pieces, dim=-1) if pieces else torch.zeros(1)
            import soundfile as sf

            sf.write(str(dst), audio.cpu().float().reshape(-1).numpy(),
                     codec.sample_rate)
            print(f"  {i:03d}t{k} {turn['speaker']:8} "
                  f"{len(audio.reshape(-1)) / codec.sample_rate:5.2f}s "
                  f"{time.time() - t1:4.1f}s {turn['text'][:40]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
