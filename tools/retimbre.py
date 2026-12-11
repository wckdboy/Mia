"""Timbre transplant for a rendered scene: keep the conversation, swap the voices.

Drama 3 renders the whole exchange in one pass, so it keeps the turn-taking,
the breaths and the prosody. Its clones are close but not the hosts. This tool
splits that render at speech boundaries, labels every segment with the closest
host voice (ECAPA cosine against each reference), re-voices each segment with
ChatterboxVC, and puts the segments back on the original timeline.

Three stages, because the app venv and the chatterbox venv disagree on torch:

    .venv/bin/python tools/retimbre.py plan --in samples/scene.wav --out /tmp/rt
    cbx-venv/bin/python tools/retimbre.py convert --dir /tmp/rt
    .venv/bin/python tools/retimbre.py assemble --dir /tmp/rt --out samples/scene-retimbre.m4a
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tools"))

SR = 24000
MIN_SEG = 0.8          # shorter than this, VC gets unstable
MAX_SEG = 22.0         # longer spans are cut on the quietest point inside
MERGE_GAP = 0.35


def refs() -> dict[str, list[dict]]:
    return json.loads((ROOT / "data/refs/refs.json").read_text())


def tag_map(spec: str) -> dict:
    if spec.strip().startswith("{"):
        return json.loads(spec)
    return {}


def best_ref(host: str, tag: str, table: dict) -> Path:
    rs = table.get(host) or []
    if not rs:
        raise SystemExit(f"no reference for {host}")
    chosen = next((r for r in rs if Path(r["wav"]).stem == tag), rs[0])
    return ROOT / chosen["wav"]


def load_mono(path: Path, want: int = SR) -> np.ndarray:
    if path.suffix.lower() not in (".wav", ".flac"):
        import subprocess
        import tempfile
        tmp = Path(tempfile.mkdtemp()) / "dec.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                        "-ac", "1", "-ar", str(SR), str(tmp)], check=True)
        path = tmp
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != want:
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), want)
        y = resample_poly(y, want // g, int(sr) // g).astype(np.float32)
    return y


def plan(args) -> int:
    import diarize as D

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    y = load_mono(Path(args.input), SR)
    # diarize.vad works in its own sample rate; give it audio it understands
    yv = load_mono(Path(args.input), int(getattr(D, "SR", 16000)))
    regions = D.vad(yv)
    print(f"{len(y)/SR:.1f}s, {len(regions)} speech regions", flush=True)

    # no merging here: a pause inside a turn and a pause between two turns look
    # the same, and merging them across a speaker change breaks the alignment
    segs = [{"start": a, "end": b} for a, b in regions]
    split: list[dict] = []
    for s in segs:
        n = max(1, math.ceil((s["end"] - s["start"]) / MAX_SEG))
        step = (s["end"] - s["start"]) / n
        for i in range(n):
            split.append({"start": s["start"] + i * step, "end": s["start"] + (i + 1) * step})
    split = [s for s in split if s["end"] - s["start"] >= 0.35]

    table = refs()
    emb = {}
    for name, rs in table.items():
        if not rs:
            continue
        ref = _read16(ROOT / rs[0]["wav"])
        e = D.embed(ref, [(0.0, len(ref) / 16000)], progress=False)[0]
        emb[name] = e / (np.linalg.norm(e) + 1e-9)

    for s in split:
        sub = y[int(s["start"] * SR):int(s["end"] * SR)]
        if len(sub) < int(0.4 * SR):
            sub = np.pad(sub, (0, int(0.4 * SR) - len(sub)))
        e = D.embed(_to16(sub), [(0.0, len(sub) / 16000)], progress=False)[0]
        e /= np.linalg.norm(e) + 1e-9
        scores = {k: float(e @ v) for k, v in emb.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        s["label"], s["cos"] = ranked[0]
        s["margin"] = round(ranked[0][1] - ranked[1][1], 3)
        s["cos"] = round(ranked[0][1], 3)
        print(f"  {s['start']:7.2f}-{s['end']:7.2f} {s['label']:8} cos={s['cos']:.3f} "
              f"margin={s['margin']:.3f}", flush=True)

    if args.turns:
        turns = json.loads(Path(args.turns).read_text())["turns"]
        if args.max_words:
            keep, n = [], 0
            for t in turns:
                keep.append(t)
                n += len(t["text"].split())
                if n >= args.max_words:
                    break
            turns = keep
        wins = align_asr(y, turns)
        energy = np.abs(y)
        split = apply_windows(split, wins, energy)
        for s_ in split:
            print(f"  {s_['start']:7.2f}-{s_['end']:7.2f} {s_['label']:8} t{s_['turn']:02d}", flush=True)

    (out / "plan.json").write_text(json.dumps({
        "source": str(args.input), "seconds": len(y) / SR,
        "segments": split}, indent=1))
    np.save(out / "source.npy", y)
    return 0


def align(segs: list[dict], turns: list[dict], emb: dict, y: np.ndarray) -> list[dict]:
    """Assign segments to script turns, respecting their order.

    Drama renders turns in script order, so the segment sequence is a monotone
    alignment against the turn list. A DP over (segment, turn) beats greedy
    classification, and it means every segment inherits a turn's speaker even
    when two hosts sound similar.
    """
    import diarize as D

    names = sorted(emb)
    post = np.zeros((len(segs), len(names)), dtype=np.float64)
    for j, s in enumerate(segs):
        sub = y[int(s["start"] * SR):int(s["end"] * SR)]
        if len(sub) < int(0.4 * SR):
            sub = np.pad(sub, (0, int(0.4 * SR) - len(sub)))
        e = D.embed(_to16(sub), [(0.0, len(sub) / 16000)], progress=False)[0]
        e /= np.linalg.norm(e) + 1e-9
        post[j] = [float(e @ emb[n]) for n in names]
    post = (post - post.max(1, keepdims=True)) * 12.0
    post = np.exp(post)
    post /= post.sum(1, keepdims=True)

    want = {n: i for i, n in enumerate(names)}
    N, T = len(segs), len(turns)
    if N < T:
        raise SystemExit(f"{N} segments but {T} turns: cannot align")
    INF = 1e18
    dp = np.full((T + 1, N + 1), INF)
    back = np.zeros((T + 1, N + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, T + 1):
        spk = want.get(turns[i - 1]["speaker"], 0)
        words = max(1, len(turns[i - 1]["text"].split()))
        for j in range(i, N + 1):
            # turn i-1 owns segments [k-1, j)
            best, arg = INF, -1
            for k in range(i, j + 1):
                if dp[i - 1, k - 1] >= INF:
                    continue
                dur = segs[j - 1]["end"] - segs[k - 1]["start"]
                slack = abs(dur - 0.42 * words) / max(1.0, 0.42 * words)
                cost = dp[i - 1, k - 1]
                cost -= 2.0 * np.log(post[k - 1:j, spk] + 1e-9).sum()
                cost += 6.0 * slack
                if cost < best:
                    best, arg = cost, k
            dp[i, j], back[i, j] = best, arg
    j = N
    for i in range(T, 0, -1):
        k = back[i, j]
        for jj in range(k - 1, j):
            segs[jj]["turn"] = i - 1
            segs[jj]["label"] = turns[i - 1]["speaker"]
            segs[jj]["margin"] = 0.0
            segs[jj]["cos"] = round(float(post[jj, want.get(turns[i - 1]["speaker"], 0)]), 3)
        j = k - 1
    for s in segs:
        print(f"  {s['start']:7.2f}-{s['end']:7.2f} {s['label']:8} p={s['cos']:.3f}", flush=True)
    return segs



def _words(text: str) -> list[str]:
    t = re.sub(r"\[[^\]]*\]", " ", text.lower())
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return [w for w in t.split() if w]


def asr_words(path: Path) -> list[dict]:
    from mlx_audio.stt import load as load_stt
    m = load_stt(ROOT / "models/parakeet-tdt-0.6b-v3")
    r = m.generate(str(path), chunk_duration=20.0)
    out = []
    for sent in getattr(r, "sentences", []):
        for tok in getattr(sent, "tokens", []):
            out.append({"w": tok.text, "start": float(tok.start), "end": float(tok.end)})
    return out


def align_asr(y: np.ndarray, turns: list[dict]) -> list[dict]:
    """Time every script turn by aligning the script to the transcript.

    Drama mostly reads what it is given, so a monotone word alignment between
    the script and the ASR of the render pins each turn to the right seconds far
    more reliably than clustering voices ever could.
    """
    import difflib
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / "asr.wav"
    sf.write(str(tmp), y, SR)
    heard = asr_words(tmp)
    hw = [_words(x["w"]) for x in heard]
    hw = [w[0] if w else "" for w in hw]

    script: list[tuple[int, str]] = []
    for i, t in enumerate(turns):
        for w in _words(t["text"]):
            script.append((i, w))

    sm = difflib.SequenceMatcher(None, [w for _, w in script], hw, autojunk=False)
    times: list[float | None] = [None] * len(script)
    for b in sm.get_matching_blocks():
        for k in range(b.size):
            times[b.a + k] = heard[b.b + k]["start"]
    # fill the holes between matches, and pin the ends to the audio
    first = next((i for i, v in enumerate(times) if v is not None), None)
    if first is None:
        raise SystemExit("script and transcript share no words")
    for i in range(first):
        times[i] = times[first]
    for i in range(len(times)):
        if times[i] is None:
            prev = next((times[j] for j in range(i - 1, -1, -1) if times[j] is not None), None)
            nxt = next((times[j] for j in range(i + 1, len(times)) if times[j] is not None), None)
            if prev is not None and nxt is not None:
                span = 1
                k = i
                while k < len(times) and times[k] is None:
                    span += 1
                    k += 1
                times[i] = prev + (nxt - prev) * ((i - (i - 1)) / span)
            else:
                times[i] = prev if prev is not None else nxt
    per_turn: dict[int, list[float]] = {}
    for (t, _), tm in zip(script, times):
        per_turn.setdefault(t, []).append(float(tm))
    wins = []
    for i, t in enumerate(turns):
        ts = per_turn.get(i, [])
        if not ts:
            continue
        wins.append({"turn": i, "speaker": t["speaker"], "start": min(ts), "end": max(ts)})
    # a turn's window ends where the next turn starts, so no audio is orphaned
    wins.sort(key=lambda w: w["start"])
    for a, b in zip(wins, wins[1:]):
        a["end"] = max(a["end"], min(b["start"], a["end"] + 1.5))
    if wins:
        wins[-1]["end"] = max(wins[-1]["end"], len(y) / SR - 0.05)
    return wins


def apply_windows(segs: list[dict], wins: list[dict],
                  energy: np.ndarray | None = None) -> list[dict]:
    """Split VAD segments at turn boundaries and label them.

    A boundary taken from the transcript can land 100 ms inside a word, and a
    cut there costs the word's release ("cliff" -> "clif"). Snap every cut to
    the quietest 20 ms inside +-200 ms first.
    """
    out = []
    bounds = sorted({w["start"] for w in wins})

    def snap(t: float) -> float:
        if energy is None:
            return t
        w = int(0.02 * SR)
        lo, hi = int(max(0, (t - 0.2)) * SR), int(min(len(energy), (t + 0.2) * SR))
        if hi - lo < w:
            return t
        k = lo + int(np.argmin(np.convolve(energy[lo:hi], np.ones(w) / w, mode="valid")))
        return (k + w / 2) / SR

    for s in segs:
        cuts = [s["start"]] + [snap(b) for b in bounds if s["start"] < b < s["end"]] + [s["end"]]
        for a, b in zip(cuts, cuts[1:]):
            if b - a < 0.2:
                continue
            mid = 0.5 * (a + b)
            win = next((w for w in wins if w["start"] - 0.05 <= mid <= w["end"] + 0.05), None)
            if win is None:
                win = min(wins, key=lambda w: abs(0.5 * (w["start"] + w["end"]) - mid))
            out.append({"start": round(a, 3), "end": round(b, 3),
                        "label": win["speaker"], "turn": win["turn"], "cos": 1.0})
    return out


def _read16(path: Path):
    y = load_mono(path)
    from scipy.signal import resample_poly
    g = math.gcd(SR, 16000)
    return resample_poly(y, 16000 // g, SR // g).astype(np.float32)


def _to16(y: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly
    g = math.gcd(SR, 16000)
    return resample_poly(y, 16000 // g, SR // g).astype(np.float32)


def refs_for(table: dict, name: str) -> list[dict]:
    return table.get(name) or []


def convert(args) -> int:
    from chatterbox.vc import ChatterboxVC

    d = Path(args.dir)
    meta = json.loads((d / "plan.json").read_text())
    y = np.load(d / "source.npy")
    table = refs()
    tags = tag_map(args.tag)
    vc = ChatterboxVC.from_pretrained("mps")
    (d / "seg").mkdir(exist_ok=True)
    for i, s in enumerate(meta["segments"]):
        seg = y[int(s["start"] * SR):int(s["end"] * SR)]
        tmp = d / "seg" / f"{i:04d}_in.wav"
        sf.write(str(tmp), seg, SR)
        ref = best_ref(s["label"], tags.get(s["label"], "refa"), table)
        w = vc.generate(str(tmp), target_voice_path=str(ref))
        w = np.asarray(w.squeeze(0).cpu().numpy(), np.float32)
        sf.write(str(d / "seg" / f"{i:04d}.wav"), w, vc.sr, subtype="PCM_24")
        print(f"  {i+1}/{len(meta['segments'])} {s['label']} "
              f"{s['end']-s['start']:.1f}s -> {len(w)/vc.sr:.1f}s", flush=True)
    return 0


PAN = {"Marques": -0.16, "Andrew": 0.30, "David": -0.34, "Ellis": 0.36, "Adam": 0.02}
REVERB_DB = -15.0
BREATH_DBFS = -33.0


def room_ir(seed: int = 3, dur: float = 0.32, predelay: float = 0.014) -> np.ndarray:
    """A small dead room: short decay, no audible tail, no flutter."""
    from scipy.signal import lfilter
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    ir = rng.standard_normal(n) * np.exp(-t / 0.085)
    ir = lfilter([1.0, -0.92], [1.0], ir).astype(np.float32)   # tilt down
    ir[:int(predelay * SR)] = 0.0
    return (ir / (np.sqrt((ir ** 2).sum()) + 1e-9)).astype(np.float32)


def breath(rng: np.random.Generator, dur: float = 0.22) -> np.ndarray:
    from scipy.signal import butter, lfilter
    from remix import db_to_gain
    n = max(1, int(dur * SR))
    t = np.arange(n) / SR
    y = lfilter(*butter(2, [320 / (SR / 2), 2400 / (SR / 2)], btype="band"),
                rng.standard_normal(n)).astype(np.float32)
    env = np.minimum(1.0, t / 0.055) * np.exp(-np.maximum(0.0, t - 0.055) / 0.10)
    y = y * env
    return (y / (np.abs(y).max() + 1e-9) * db_to_gain(BREATH_DBFS)).astype(np.float32)


def pan_gains(pos: float) -> tuple[float, float]:
    a = (pos + 1.0) * math.pi / 4
    return math.cos(a), math.sin(a)


def assemble(args) -> int:
    from scipy.signal import fftconvolve
    from remix import BACKCHANNELS, BC_GAIN_DB, db_to_gain, master, room_bed
    import timbre

    d = Path(args.dir)
    meta = json.loads((d / "plan.json").read_text())
    turns = []
    if args.episode:
        turns = json.loads(Path(args.episode).read_text())["turns"]
    total = int((meta["seconds"] + 1.2) * SR)
    rng = np.random.default_rng(23)
    fade = int(0.02 * SR)

    items = []
    for i, s in enumerate(meta["segments"]):
        p = d / "seg" / f"{i:04d}.wav"
        if not p.exists():
            continue
        y = load_mono(p)
        try:
            y = timbre.match(y, s["label"], args.amount)
        except FileNotFoundError:
            pass
        want = int((s["end"] - s["start"]) * SR)
        limit = want
        nxt = next((x["start"] for x in meta["segments"] if x["start"] > s["start"] + 1e-6), None)
        if nxt is not None:
            limit = max(want, int((nxt - s["start"]) * SR) - int(0.01 * SR))
        if len(y) > limit:
            y = y[:limit]
        items.append({"turn": s.get("turn", 0), "start": s["start"], "label": s["label"],
                      "y": np.asarray(y, dtype=np.float32)})

    # --- overlap: the next host starts before the previous one has finished
    by_turn: dict[int, list[dict]] = {}
    for it in items:
        by_turn.setdefault(it["turn"], []).append(it)
    overlaps = 0
    for t in sorted(by_turn):
        if t + 1 not in by_turn:
            continue
        cur, nxt = by_turn[t], by_turn[t + 1]
        cur_end = max(x["start"] + len(x["y"]) / SR for x in cur)
        nxt_start = min(x["start"] for x in nxt)
        gap = nxt_start - cur_end
        text = (turns[t]["text"] if 0 <= t < len(turns) else "")
        cut_off = text.rstrip().endswith(("\u2014", "...", "\u2026"))
        if gap > 0.9 or gap < -0.4:
            continue
        if not cut_off and gap > 0.42:
            continue
        delta = min(0.30, max(0.0, gap) + 0.20)
        shift = delta - gap
        if shift <= 0.02:
            continue
        for x in nxt:
            x["start"] += shift
        ov = min(shift, 0.35)
        a = int((nxt_start + shift - ov) * SR)
        b = int((cur_end + 0.02) * SR)
        for x in cur:
            xa = int(x["start"] * SR)
            lo, hi = max(a, xa), min(b, xa + len(x["y"]))
            if hi > lo:
                g = np.linspace(1.0, 0.63, hi - lo, dtype=np.float32)
                x["y"] = x["y"].copy()
                x["y"][lo - xa:hi - xa] *= g
        overlaps += 1
    print(f"overlaps: {overlaps}", flush=True)

    # --- mix dry to stereo + a mono send for the room
    left = np.zeros(total, dtype=np.float32)
    right = np.zeros(total, dtype=np.float32)
    send = np.zeros(total, dtype=np.float32)
    for x in items:
        gl, gr = pan_gains(PAN.get(x["label"], 0.0))
        at = int(x["start"] * SR)
        end = min(at + len(x["y"]), total)
        if end <= at:
            continue
        chunk = x["y"][:end - at]
        if len(chunk) > 2 * fade:
            chunk = chunk.copy()
            chunk[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            chunk[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        left[at:end] += chunk * gl
        right[at:end] += chunk * gr
        send[at:end] += chunk * 0.5

    mono = 0.5 * (left + right)

    if args.backchannels > 0 or args.breaths > 0:
        from engines import Engines
        import tempfile

        hop = int(0.02 * SR)
        frames = np.sqrt((mono[:mono.size // hop * hop].reshape(-1, hop) ** 2).mean(1))
        db = 20 * np.log10(frames + 1e-9)
        quiet = db < -36.0
        runs, i = [], 0
        while i < len(quiet):
            if quiet[i]:
                j = i
                while j < len(quiet) and quiet[j]:
                    j += 1
                if 0.3 <= (j - i) * 0.02 <= 1.2:
                    runs.append((i * 0.02, j * 0.02))
                i = j
            else:
                i += 1

        eng = Engines()
        voices = {h["name"]: h["voice"] for h in
                  json.loads((ROOT / "data/casts.json").read_text())["waveform-clones"]["hosts"]}
        rng2 = np.random.default_rng(7)
        cache, n_bc = {}, 0
        n_breath = 0
        for a, b in runs:
            if rng2.random() < args.breaths:
                br = breath(rng2, 0.15 + 0.10 * rng2.random())
                at = int((a + 0.02) * SR)
                end = min(at + len(br), total)
                if end - at > int(0.1 * SR):
                    gl, gr = pan_gains(PAN.get("__breath__", 0.0))
                    left[at:end] += br[:end - at] * 0.7
                    right[at:end] += br[:end - at] * 0.7
                    send[at:end] += br[:end - at] * 0.7
                    n_breath += 1
                continue
            if rng2.random() > args.backchannels:
                continue
            who = str(rng2.choice(list(voices)))
            line = str(rng2.choice(BACKCHANNELS["neutral"]))
            if (who, line) not in cache:
                raw = eng.synthesize(line, voices[who], engine="turbo", exaggeration=0.35)
                tmp = Path(tempfile.mkdtemp()) / "bc.wav"
                tmp.write_bytes(raw)
                y = load_mono(tmp)
                try:
                    y = timbre.match(y, who, 1.0)
                except FileNotFoundError:
                    pass
                y = y * db_to_gain(BC_GAIN_DB)
                y[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
                y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
                cache[(who, line)] = y
            y = cache[(who, line)]
            room = (b - a) * 0.92
            if len(y) > int(room * SR):
                y = y[:int(room * SR)]
            at = int((a + 0.04) * SR)
            end = min(at + len(y), total)
            if end - at > int(0.2 * SR):
                gl, gr = pan_gains(PAN.get(who, 0.0) * 0.8)
                left[at:end] += y[:end - at] * gl
                right[at:end] += y[:end - at] * gr
                send[at:end] += y[:end - at] * 0.5
                n_bc += 1
        print(f"back-channels: {n_bc}, breaths: {n_breath}, quiet runs: {len(runs)}", flush=True)

    # --- one shared room on a send, plus a per-channel noise floor
    wet = fftconvolve(send, room_ir(), mode="full")[:total].astype(np.float32)
    wet *= db_to_gain(REVERB_DB)
    rng3 = np.random.default_rng(31)
    left += wet + room_bed(total, rng3) * 0.7
    right += wet + room_bed(total, rng3) * 0.7

    bus = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(bus))) or 1.0
    if peak > 0.99:
        bus *= 0.99 / peak
    raw = d / "assembled.wav"
    sf.write(str(raw), bus, SR, subtype="PCM_24")
    stats = master(raw, Path(args.out))
    print(json.dumps({"out": args.out, "segments": len(meta["segments"]),
                      "seconds": round(total / SR, 1), "in_i": stats.get("input_i")}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("plan", "convert", "assemble"))
    ap.add_argument("--input", default="")
    ap.add_argument("--dir", default="/tmp/retimbre")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="refa", help="which reference per host, refa|refb")
    ap.add_argument("--turns", default="", help="episode json: align segments to its turn order")
    ap.add_argument("--max-words", type=int, default=0)
    ap.add_argument("--amount", type=float, default=1.0, help="timbre EQ strength")
    ap.add_argument("--backchannels", type=float, default=0.0,
                    help="chance of a short interjection in an eligible gap")
    ap.add_argument("--episode", default="", help="episode json, for cut-off detection")
    ap.add_argument("--breaths", type=float, default=0.0,
                    help="chance of an inhale in an eligible quiet run")
    args = ap.parse_args()
    if args.stage == "plan":
        return plan(args)
    if args.stage == "convert":
        return convert(args)
    return assemble(args)


if __name__ == "__main__":
    raise SystemExit(main())
