"""Two-stage: the dialogue model writes the performance, the clone sings it.

Round nine shipped per-line renders whose timbre was right and whose flow was
not. The one-pass VibeVoice render was the opposite: it flows, and it puts
every host 2-3 semitones above their own register. This tool keeps both halves.

Stage 1 (already done): `vibecast.py` renders the whole conversation in one
VibeVoice context, and `alignplan.py` recovers the per-turn timings.

Stage 2: each turn's text is re-synthesized by IndexTTS-2.5 with two prompts
that model keeps separate:

  * the host's own corpus clip -> timbre (speaker prompt)
  * that turn of the VibeVoice render -> emotion, emphasis, pacing (emotion
    prompt), with `--alpha` deciding how much of it carries over
  * `target_duration` set to the VibeVoice turn, so the re-synthesis keeps
    the model's timing, not its own guess

The output is a normal per-line cache (`NNN-drama.wav`), so the round-eight
mixer, the measuring tools and the pickers all apply unchanged:

    tools/twostage.py --episode data/hifi/episode-dam.json \
        --plan /tmp/vv7/plan.json --renders /tmp/vv7/renders \
        --out /tmp/two-dam --alpha 0.45 --seed 7
    tools/perline.py mix --episode data/hifi/episode-dam.json --cache /tmp/two-dam ...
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
SR = 24000


def parse_alphas(specs: list[str], hosts: list[str], default: float) -> dict[str, float]:
    out = {h: default for h in hosts}
    for raw in specs:
        if "=" not in raw:
            for h in hosts:
                out[h] = float(raw)
            continue
        host, value = raw.split("=", 1)
        out[host.strip()] = float(value)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--renders", required=True, help="per-turn VibeVoice clips")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="/tmp/itt25")
    ap.add_argument("--profile", default="v25")
    ap.add_argument("--alpha", action="append", default=[], metavar="A|HOST=A",
                    help="emotion blend; repeatable, per host")
    ap.add_argument("--default-alpha", type=float, default=0.45)
    ap.add_argument("--ref", action="append", default=[], metavar="NAME|HOST=NAME",
                    help="speaker prompt clip per host (refa, refb)")
    ap.add_argument("--only-hosts", default="", help="comma-separated subset")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    ep = json.loads(pathlib.Path(args.episode).read_text())["turns"]
    plan = {s["turn"]: s for s in json.loads(pathlib.Path(args.plan).read_text())["segments"]}
    hosts = sorted({t["speaker"] for t in ep})
    alphas = parse_alphas(args.alpha, hosts, args.default_alpha)
    refs = {h: "refa" for h in hosts}
    for raw in args.ref:
        if "=" in raw:
            host, name = raw.split("=", 1)
            refs[host.strip()] = name.strip()
        else:
            refs = {h: raw.strip() for h in hosts}
    only = {h.strip() for h in args.only_hosts.split(",") if h.strip()}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, "/tmp/mlx-indextts2")
    from mlx_indextts.runtime import GenerateOptions, TTSRuntime

    rt = TTSRuntime(memory_limit_gb=24)

    # Speaker conditioning depends only on the 15 s reference, so compute it
    # once per host and pass the cache back on every turn.
    npz: dict[str, pathlib.Path] = {}
    for host in hosts:
        p = out / f"_spk-{host.lower()}-{refs[host]}.npz"
        if args.fresh or not p.exists():
            rt.save_speaker(str(REFS / host.lower() / f"{refs[host]}.wav"), str(p),
                            profile=args.profile, model=args.model)
        npz[host] = p
        print(f"speaker {host:8} {refs[host]} {p.name}", flush=True)

    turns = ep[: args.limit] if args.limit else ep
    t0 = time.time()
    ok = 0
    for i, turn in enumerate(turns):
        if only and turn["speaker"] not in only:
            continue
        dest = out / f"{i:03d}-drama.wav"
        if dest.exists() and not args.fresh:
            continue
        seg = plan.get(i)
        if seg is None:
            raise SystemExit(f"turn {i} missing from {args.plan}")
        emo = pathlib.Path(args.renders) / f"{i:03d}-drama.wav"
        if not emo.exists():
            raise SystemExit(f"missing stage-1 clip {emo}")
        target = float(sf.info(str(emo)).duration)
        alpha = alphas[turn["speaker"]]
        opt = GenerateOptions(
            emotion_ref_audio=str(emo) if alpha > 0 else None,
            emo_alpha=alpha,
            denoise_ref_audio=False,
            denoise_emotion_ref_audio=False,
            target_duration=target,
            fit_duration=True,
            language="en",
            seed=args.seed,
            dynamic_max_tokens=True,
        )
        info = rt.generate(turn["text"], str(npz[turn["speaker"]]), str(dest),
                           profile=args.profile, model=args.model, options=opt)
        y, sr = sf.read(str(dest), dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if sr != SR:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        y = (y / (float(np.max(np.abs(y))) or 1.0) * 0.89).astype(np.float32)
        sf.write(str(dest), y, SR, subtype="PCM_24")
        ok += 1
        print(f"{i:03d} {turn['speaker']:8} a={alpha:.2f} "
              f"{info['duration_s']:5.1f}s -> {len(y) / SR:5.1f}s "
              f"{info['elapsed_s']:5.1f}s fit={info['fit_duration_applied']}", flush=True)

    print(json.dumps({"out": str(out), "turns": ok,
                      "seconds": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
