#!/usr/bin/env python3
"""Turn diarized speakers into a reusable Mia podcast cast.

Takes the manifest written by tools/diarize.py, registers each speaker's
reference clip as a cloned voice (`POST /api/voices/clone`), then saves a cast
(`POST /api/casts`) that the podcast studio can use forever.

    python tools/infinite_cast.py --speakers data/speakers \
        --names Marques,David,Andrew,Adam,Ellis --cast-id infinite

    python tools/infinite_cast.py ... --episode "the week in local AI"

Speakers are ordered by measured pitch (spk1 = highest), so `--names` maps in
that order; override with `--map spk3=Adam,spk1=Ellis`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import io
import wave

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarize as D  # noqa: E402

BASE = os.environ.get("MIA_BASE", "http://127.0.0.1:8899")
PREVIEW_LINE = ("Okay, so here is the thing I keep coming back to. It finally feels "
                "instant — not fast, instant — and that quietly changes the whole day. "
                "You stop bracing. You just... ask.")


def vibe_for(f0: float) -> str:
    if f0 <= 0:
        return "co-host"
    if f0 < 115:
        return "very deep, calm anchor; speaks slowly and lands the point"
    if f0 < 135:
        return "deep, measured voice; dry humour, never rushes"
    if f0 < 155:
        return "mid-range, quick and playful; first to riff"
    if f0 < 185:
        return "bright, energetic; cuts in with the practical angle"
    return "light, lively; reacts and teases"


def f0_median(x: np.ndarray, sr: int) -> float:
    win, hop = int(0.04 * sr), int(0.02 * sr)
    vals = []
    for i in range(0, max(1, len(x) - win), hop):
        f = x[i:i + win]
        if f.size < win or np.sqrt((f ** 2).mean()) < 0.02:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[win - 1:]
        lo, hi = int(sr / 400), int(sr / 60)
        if hi >= len(ac):
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if lag > 0:
            vals.append(sr / lag)
    return round(float(np.median(vals)), 1) if vals else 0.0


def speaker_embedding(x: np.ndarray) -> np.ndarray:
    wins = D.speech_windows([(0.0, len(x) / D.SR)], 1.5, 0.75) or [(0.0, len(x) / D.SR)]
    e = D.embed(x, wins, progress=False).mean(axis=0)
    return e / max(np.linalg.norm(e), 1e-8)


def wav_f0(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if w.getnchannels() > 1:
        x = x.reshape(-1, w.getnchannels()).mean(axis=1)
    return f0_median(x, sr)


def post_file(path: Path, name: str) -> dict:
    with path.open("rb") as fh:
        r = httpx.post(f"{BASE}/api/voices/clone",
                       files={"file": (path.name, fh, "audio/wav")},
                       data={"name": name}, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"clone failed for {name}: {r.status_code} {r.text[:200]}")
    return r.json()


def main() -> int:
    global BASE
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", default="data/speakers", help="dir with manifest.json")
    ap.add_argument("--names", default="", help="comma-separated names in pitch order")
    ap.add_argument("--map", default="", help="explicit spk1=Name,spk2=Name")
    ap.add_argument("--cast-id", default="infinite")
    ap.add_argument("--label", default="")
    ap.add_argument("--vibe", action="append", default=[],
                    help='character note, repeatable: --vibe "Adam=fast, playful riffer"')
    ap.add_argument("--episode", default="", help="optional topic: render one episode now")
    ap.add_argument("--style", default="waveform")
    ap.add_argument("--no-preview", action="store_true", help="skip one-line voice previews")
    ap.add_argument("--force", action="store_true", help="re-clone even if the name exists")
    ap.add_argument("--engine", choices=("multi", "turbo"), default="multi",
                    help="multi = full-precision Chatterbox (podcast), turbo = 4-bit fast")
    ap.add_argument("--exaggeration", type=float, default=0.5,
                    help="default emotion / intonation strength (multi engine)")
    ap.add_argument("--emotion", action="append", default=[],
                    help='per-host override: --emotion "Andrew=0.4"')
    ap.add_argument("--base", default=BASE)
    args = ap.parse_args()
    BASE = args.base.rstrip("/")

    root = Path(args.speakers)
    man_path = root / "manifest.json" if root.is_dir() else root
    if not man_path.exists():
        print(f"no manifest at {man_path} — run tools/diarize.py first", file=sys.stderr)
        return 2
    root = man_path.parent
    man = json.loads(man_path.read_text())
    speakers = man.get("speakers") or []
    if not speakers:
        print("manifest lists no speakers", file=sys.stderr)
        return 3

    speakers.sort(key=lambda s: s.get("f0", 0), reverse=True)

    vibes = {}
    for spec in args.vibe:
        k, _, v = spec.partition("=")
        if k.strip() and v.strip():
            vibes[k.strip()] = v.strip()

    emotion = {}
    for spec in args.emotion:
        k, _, v = spec.partition("=")
        try:
            emotion[k.strip()] = max(0.0, min(1.0, float(v)))
        except ValueError:
            pass

    explicit = {}
    for part in filter(None, (p.strip() for p in args.map.split(","))):
        k, _, v = part.partition("=")
        explicit[k.strip()] = v.strip()
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    if not args.map and not names and man.get("hosts_map"):
        explicit = {k: v for k, v in man["hosts_map"].items() if k}
        print(f"using hosts_map from {man_path.name}: " +
              ", ".join(f"{k}={v}" for k, v in sorted(explicit.items())))

    # Partial mapping from identify_hosts (e.g. the three hosts who say their
    # names) plus a full --names list: give the leftover clusters the leftover
    # names in pitch order instead of emitting "Host 4"/"Host 5".
    if explicit and names:
        assigned = set(explicit.values())
        spare = [n for n in names if n not in assigned]
        for spk in speakers:
            if spk["id"] in explicit or not spare:
                continue
            explicit[spk["id"]] = spare.pop(0)
        if spare:
            print(f"warning: {len(spare)} name(s) left over: {', '.join(spare)}",
                  file=sys.stderr)

    existing: dict[str, dict] = {}
    try:
        payload = httpx.get(f"{BASE}/api/voices", timeout=60).json()
        for v in payload.get("custom", []) or []:
            existing[v.get("name", "")] = v
    except Exception as e:  # noqa: BLE001
        print(f"warning: could not list voices ({e})", file=sys.stderr)

    hosts = []
    print(f"{'speaker':8s} {'name':10s} {'voice':16s} {'f0':>6s} {'ref':>5s}  purity")
    for i, spk in enumerate(speakers):
        name = explicit.get(spk["id"]) or (names[i] if i < len(names) else f"Host {i + 1}")
        ref = root / spk["reference"]
        if not ref.exists():
            print(f"  missing {ref}, skipping", file=sys.stderr)
            continue
        if spk.get("cloneable") is False:
            print(f"  {spk['id']}: only {spk.get('reference_sec', 0)}s of clean audio, "
                  f"skipping (need 5.5s)", file=sys.stderr)
            continue
        voice = None
        if not args.force and name in existing:
            voice = existing[name]["id"]
            print(f"{spk['id']:8s} {name:10s} {voice:16s} {spk.get('f0', 0):6.1f} "
                  f"{spk.get('reference_sec', 0):5.1f}  {spk.get('purity', 0):.2f}  (reused)")
        else:
            meta = post_file(ref, name)
            voice = meta["id"]
            print(f"{spk['id']:8s} {name:10s} {voice:16s} {spk.get('f0', 0):6.1f} "
                  f"{spk.get('reference_sec', 0):5.1f}  {spk.get('purity', 0):.2f}  (cloned)")
        hosts.append({
            "name": name,
            "spk": spk["id"],
            "voice": voice,
            "f0": spk.get("f0", 0),
            "seconds": spk.get("seconds", 0),
            "purity": spk.get("purity", 0),
            "vibe": vibes.get(name) or vibe_for(float(spk.get("f0") or 0)),
            "engine": args.engine,
            "exaggeration": emotion.get(name, args.exaggeration),
        })

    if len(hosts) < 2:
        print("need at least two hosts", file=sys.stderr)
        return 4

    label = args.label or f"{len(hosts)} cloned hosts"
    r = httpx.post(f"{BASE}/api/casts", json={"id": args.cast_id, "label": label, "hosts": hosts},
                   timeout=120)
    if r.status_code != 200:
        print(f"cast save failed: {r.status_code} {r.text[:300]}", file=sys.stderr)
        return 5
    print(f"\ncast '{args.cast_id}' saved: {label}")

    outdir = Path("samples")
    outdir.mkdir(exist_ok=True)
    if not args.no_preview:
        print("\nclone fidelity (median f0: source reference vs synthesized clone):")
        for h in hosts:
            r = httpx.post(f"{BASE}/api/tts",
                           json={"text": PREVIEW_LINE, "voice": h["voice"],
                                 "engine": args.engine,
                                 "exaggeration": h.get("exaggeration", args.exaggeration)},
                           timeout=300)
            if r.status_code != 200:
                print(f"  {h['name']}: preview failed {r.status_code}")
                continue
            p = outdir / f"clone_{h['name'].lower().replace(' ', '_')}.wav"
            p.write_bytes(r.content)
            src = next((spk for spk in speakers if spk["id"] == h.get("spk")), None)
            src_f0 = float(src.get("f0") or 0) if src else float(h.get("f0") or 0)
            got = wav_f0(r.content)
            delta = f"{abs(got - src_f0) / src_f0 * 100:.0f}%" if src_f0 else "n/a"
            print(f"  {h['name']:10s} source {src_f0:6.1f} Hz   clone {got:6.1f} Hz   "
                  f"Δ{delta}   {p.name} ({len(r.content) // 2 / 24000:.1f}s)")

        # Identity check: does each clone's speaker embedding land nearest to
        # its own source speaker, or has it drifted onto someone else?
        refs, clones = {}, {}
        for h in hosts:
            src = next((sp for sp in speakers if sp["id"] == h.get("spk")), None)
            if not src:
                continue
            x = D.load_audio(str(root / src["reference"]))
            if x.size >= D.SR // 2:
                refs[h["name"]] = speaker_embedding(x)
        for h in hosts:
            p = outdir / f"clone_{h['name'].lower().replace(' ', '_')}.wav"
            if not p.exists():
                continue
            with wave.open(str(p), "rb") as w:
                sr = w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            clones[h["name"]] = speaker_embedding(D.resample(x, sr, D.SR))
        if refs and clones:
            order = [n for n in refs if n in clones]
            print("\nclone identity (speaker-embedding cosine to each source):")
            print("            " + "".join(f"{n:9s}" for n in order))
            wrong = 0
            for c in order:
                row = [float(clones[c] @ refs[r]) for r in order]
                best = order[int(np.argmax(row))]
                if best != c:
                    wrong += 1
                print(f"  clone {c:8s}" + "".join(f"{v:9.2f}" for v in row)
                      + f"   -> {best}" + ("" if best == c else "  MISMATCH"))
            print(f"  {len(order) - wrong}/{len(order)} clones match their own source")

    if args.episode:
        t0 = time.time()
        r = httpx.post(f"{BASE}/api/podcast",
                       json={"topic": args.episode, "style": args.style, "cast": args.cast_id},
                       timeout=1800)
        if r.status_code != 200:
            print(f"episode failed: {r.status_code} {r.text[:300]}", file=sys.stderr)
            return 6
        d = r.json()
        audio = httpx.get(f"{BASE}{d['audio_url']}", timeout=300).content
        p = outdir / f"infinite_{int(time.time())}.wav"
        p.write_bytes(audio)
        print(f"\nepisode: {d['cast_label']} · {len(d['turns'])} turns · "
              f"{d['bytes'] // 48000}s · {time.time() - t0:.1f}s wall")
        print(f"  {p}")
        for t in d["turns"]:
            print(f"  {t['speaker']:10s} {t['text'][:90]}")

    if not args.episode:
        print(f"\nnext: curl -X POST {BASE}/api/podcast -H 'Content-Type: application/json' \\\n"
              f"        -d '{{\"topic\":\"anything\",\"cast\":\"{args.cast_id}\"}}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
