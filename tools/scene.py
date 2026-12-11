"""Render a whole scene with one engine and hand it to the mixer.

Two paths, same output format:

  drama   one generation for the whole scene, five speaker tags, the model's own
          turn-taking; the mixer only adds room tone and the loudness master
  v3      per-turn synthesis with the long references from tools/build_refs.py,
          then the full mixer (room, back-channels, overlap, gaps)

    .venv/bin/python tools/scene.py --episode data/podcasts/remix-long.json \
        --engine drama --out samples/scene-drama.m4a --max-words 780
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tools"))

import modes  # noqa: E402
from remix import ROOM_DBFS, db_to_gain, is_interrupt, master, room_bed  # noqa: E402

SR = 24000


def pick_refs(hosts: list[dict], refs: dict, preferred: dict[str, str]) -> dict[str, dict]:
    out = {}
    for h in hosts:
        rs = refs.get(h["name"])
        if not rs:
            continue
        want = preferred.get(h["name"], "refa")
        chosen = next((r for r in rs if Path(r["wav"]).stem == want), rs[0])
        out[h["name"]] = chosen
    return out


def trim_words(turns: list[dict], limit: int) -> list[dict]:
    out, n = [], 0
    for t in turns:
        out.append(t)
        n += len(t["text"].split())
        if n >= limit:
            break
    return out


def render_drama(turns: list[dict], hosts: list[dict], refs: dict[str, dict],
                 chunk_turns: int = 10, stream: bool = False) -> np.ndarray:
    """Render the scene in chunks of turns.

    Drama 3 can fall into a repetition loop on a long scene (it starts repeating
    one phrase for tens of seconds). Bounding a single generation to a handful of
    turns removes the failure mode; the seams land on turn boundaries, which the
    mixer already leaves a pause at.
    """
    from mlx_audio.tts.utils import load_model

    order = [h["name"] for h in hosts if h["name"] in refs]
    index = {n: i for i, n in enumerate(order)}
    usable = [t for t in turns if t["speaker"] in index]
    model = load_model(ROOT / "models/drama-3-4bit")
    audios = [str(ROOT / refs[n]["wav"]) for n in order]
    texts = [(ROOT / refs[n]["txt"]).read_text().strip() for n in order]

    out, gap = [], np.zeros(int(0.25 * 44100), dtype=np.float32)
    for start in range(0, len(usable), chunk_turns):
        part = usable[start:start + chunk_turns]
        body = " ".join(f"<|speaker:{index[t['speaker']]}|> {t['text']}" for t in part)
        if stream:
            pieces = [np.asarray(r.audio, dtype=np.float32).reshape(-1)
                      for r in model.generate(body, ref_audio=audios, ref_text=texts,
                                              stream=True, streaming_interval=1.0)]
            audio = np.concatenate(pieces)
        else:
            audio = np.concatenate([np.asarray(r.audio, dtype=np.float32).reshape(-1)
                                    for r in model.generate(body, ref_audio=audios, ref_text=texts)])
        out.append(audio)
        out.append(gap)
        print(f"  chunk {start//chunk_turns + 1}: {len(part)} turns, "
              f"{audio.size/44100:.1f}s", flush=True)
    return np.concatenate(out[:-1]) if out else np.zeros(1, dtype=np.float32)


def render_v3(eng, turns: list[dict], hosts: list[dict], refs: dict[str, dict],
              speed: float) -> tuple[np.ndarray, float]:
    from mlx_audio.tts.utils import load_model

    model = load_model(ROOT / "models/chatterbox-multilingual-v3")
    rendered = []
    for t in turns:
        r = refs.get(t["speaker"])
        if r is None:
            continue
        h = next(x for x in hosts if x["name"] == t["speaker"])
        pieces = [np.asarray(x.audio, dtype=np.float32).reshape(-1) for x in
                  model.generate(t["text"], ref_audio=str(ROOT / r["wav"]),
                                 exaggeration=float(h.get("exaggeration") or 0.5),
                                 cfg_weight=0.5, speed=speed, verbose=False)]
        if not pieces:
            continue
        rendered.append((t, np.concatenate(pieces), h["voice"]))
        print(f"  {len(rendered)}/{len(turns)} {t['speaker']}: {t['text'][:50]}", flush=True)
    return mix_turns(eng, rendered, hosts)


def mix_turns(eng, rendered, hosts):
    from remix import BACKCHANNELS, BC_GAIN_DB, fit_to_lufs, trim_silence, edge_fade, TURN_TARGET_LUFS
    rng = np.random.default_rng(11)
    pieces, events, cursor = [], [], 0.0
    for i, (t, y, voice) in enumerate(rendered):
        y = fit_to_lufs(trim_silence(edge_fade(y, ms=8)), TURN_TARGET_LUFS)
        if i == 0:
            start = 0.0
        else:
            gap = modes.turn_gap(rendered[i - 1][0]["text"], t["text"], i - 1) / 1000.0
            start = cursor + gap
            if is_interrupt(rendered[i - 1][0], t):
                start = max(0.0, cursor - rng.uniform(0.04, 0.08))
        events.append((start, start + y.size / SR, t["speaker"]))
        pieces.append((start, y))
        cursor = start + y.size / SR
    total = int((cursor + 1.0) * SR)
    bus = room_bed(total, rng)
    name_to_voice = {h["name"]: h["voice"] for h in hosts}
    t_now = 0.0
    bc_cache = {}
    while t_now < cursor:
        t_now += rng.uniform(8, 18)
        ev = next((e for e in events if e[0] <= t_now <= e[1]), None)
        if not ev or (ev[1] - ev[0]) < 1.5:
            continue
        others = [n for n in name_to_voice if n != ev[2]]
        if not others:
            continue
        who = rng.choice(others)
        line = rng.choice(BACKCHANNELS["neutral"])
        key = (who, line)
        if key not in bc_cache:
            raw = eng.synthesize(line, name_to_voice[who], engine="turbo", exaggeration=0.4)
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                f.write(raw)
                y, s = sf.read(f.name, dtype="float32")
            bc_cache[key] = y * db_to_gain(BC_GAIN_DB)
        bc = bc_cache[key]
        at = int(t_now * SR)
        if at + bc.size < bus.size:
            bus[at:at + bc.size] += bc
    for start, y in pieces:
        at = int(start * SR)
        bus[at:at + y.size] += y
    peak = float(np.max(np.abs(bus)))
    if peak > 0.99:
        bus *= 0.99 / peak
    return bus, cursor


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--engine", choices=("drama", "v3"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-words", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--refs", default=str(ROOT / "data/refs/refs.json"))
    ap.add_argument("--preferred", default="",
                    help="json: {host: refa|refb}")
    ap.add_argument("--chunk-turns", type=int, default=10)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    ep = json.loads(Path(args.episode).read_text())
    hosts, turns = ep["hosts"], ep["turns"]
    if args.max_words:
        turns = trim_words(turns, args.max_words)
    refs = json.loads(Path(args.refs).read_text())
    preferred = json.loads(args.preferred) if args.preferred else {}
    chosen = pick_refs(hosts, refs, preferred)
    print(f"{len(turns)} turns, {sum(len(t['text'].split()) for t in turns)} words, "
          f"refs for {list(chosen)}", flush=True)

    if args.engine == "drama":
        audio = render_drama(turns, hosts, chosen, args.chunk_turns, args.stream)
        sr = 44100
        rng = np.random.default_rng(5)
        # room bed is built at 24 kHz; resample it up to the codec's 44.1 kHz
        bed = room_bed(int(audio.size * 24000 / sr) + 1, rng)[:int(audio.size * 24000 / sr)]
        if bed.size:
            from scipy.signal import resample_poly
            bed = resample_policy = resample_poly(bed, 147, 80).astype(np.float32)
            n = min(bed.size, audio.size)
            audio = audio.copy()
            audio[:n] += bed[:n]
        seconds = audio.size / sr
    else:
        from engines import Engines
        eng = Engines()
        audio, seconds = render_v3(eng, turns, hosts, chosen, args.speed)
        sr = SR

    raw = Path("/tmp") / "scene-raw.wav"
    sf.write(raw, audio, sr, subtype="PCM_24")
    stats = master(raw, Path(args.out))
    raw.unlink(missing_ok=True)
    print(json.dumps({"out": args.out, "audio_s": round(seconds, 1),
                      "lufs_before": stats.get("input_i")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
