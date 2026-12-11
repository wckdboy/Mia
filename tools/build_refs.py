"""Build long, clean reference clips per host, with their transcripts.

The 9 s `reference.wav` clips were chosen to name the speaker, not to clone one.
Cloning wants 15-25 s of continuous, on-mic, single-speaker speech with an exact
transcript. This walks the labelled corpus (`clean.jsonl`), merges adjacent
same-speaker clips from the same episode into 15-30 s spans, scores them, and
writes the best two per host to `data/refs/<host>/ref{a,b}.wav` + `.txt`.

    .venv/bin/python tools/build_refs.py
    .venv/bin/python tools/build_refs.py --speakers Marques,Andrew --seconds 20
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
WAV = ROOT / "data/waveform"
SR = 24000
MAX_GAP = 3.0           # clips are trimmed to speech, so a turn break reads as ~2 s
MIN_SPAN, MAX_SPAN = 14.0, 30.0


def load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sentence_case(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    if not t:
        return t
    t = t[0].upper() + t[1:]
    if t[-1] not in ".!?":
        t += "."
    return t


def spans_for(rows: list[dict], speaker_f0: float = 0.0) -> list[dict]:
    """Merge adjacent same-speaker clips into candidate reference spans.

    `speaker_f0` is the corpus-wide median pitch for this host. A clone reference
    sets the pitch the model imitates, so a clip far from the host's real median
    makes a correct-sounding stranger: filter those out and score the rest.
    """
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if not r.get("clean", True) or not r.get("source_episode"):
            continue
        if r.get("silence_ratio", 0) > 0.40 or r.get("peak_dbfs", 0) > -1.0:
            continue
        by_episode[r["source_episode"]].append(r)

    out = []
    for ep, clips in by_episode.items():
        clips.sort(key=lambda r: r["source_start_s"])
        cur: list[dict] = []
        for c in clips:
            if not cur:
                cur = [c]
                continue
            gap = c["source_start_s"] - cur[-1]["source_end_s"]
            dur = c["source_end_s"] - cur[0]["source_start_s"]
            if gap <= MAX_GAP and dur <= MAX_SPAN:
                cur.append(c)
            else:
                if cur:
                    out.append(_span(cur, ep, speaker_f0))
                cur = [c]
        if cur:
            out.append(_span(cur, ep, speaker_f0))
    return [s for s in out if s and MIN_SPAN <= s["duration"] <= MAX_SPAN]


def _span(clips: list[dict], ep: str, speaker_f0: float = 0.0) -> dict | None:
    clips = [c for c in clips if c.get("duration_s", 0) >= 1.0]
    if len(clips) < 4:
        return None
    start, end = clips[0]["source_start_s"], clips[-1]["source_end_s"]
    dur = end - start
    if dur <= 0:
        return None
    words = sum(c.get("words", 0) for c in clips)
    wps = words / dur
    if not (1.8 <= wps <= 5.2):            # a sane speaking rate
        return None
    q = float(np.mean([c.get("quality", 0.5) for c in clips]))
    sim = float(np.mean([c.get("cluster_similarity", 0.5) for c in clips]))
    silence = float(np.mean([c.get("silence_ratio", 0) for c in clips]))
    span_silence = 1.0 - (sum(c.get("duration_s", 0) for c in clips) / dur)
    if span_silence > 0.45:            # too much dead air inside the span
        return None
    f0 = float(np.median([c.get("f0_median_hz", 120) for c in clips]))
    # prefer a full 15-22 s, high quality and similarity, low silence
    length_score = 1.0 - abs(dur - 19.0) / 19.0
    if speaker_f0 > 0 and abs(f0 - speaker_f0) / speaker_f0 > 0.10:
        return None
    pitch_err = abs(f0 - speaker_f0) / speaker_f0 if speaker_f0 > 0 else 0.0
    score = (0.45 * q + 0.35 * sim + 0.2 * length_score
             - 0.3 * silence - 1.2 * pitch_err)
    return {
        "episode": ep, "start": round(start, 2), "end": round(end, 2),
        "duration": round(dur, 2), "words": words, "wps": round(wps, 2),
        "quality": round(q, 3), "sim": round(sim, 3), "silence": round(silence, 3),
        "f0": round(f0, 1), "score": round(score, 3),
        "text": sentence_case(" ".join(c.get("text", "") for c in clips)),
    }


def cut(span: dict, out_wav: Path, pad: float = 0.12) -> None:
    src = WAV / span["episode"]
    if not src.exists():
        src = src.with_suffix(".flac")
    if not src.exists():
        return
    data, sr = sf.read(src, dtype="float32", start=max(0, int((span["start"] - pad) * SR)),
                       frames=int((span["duration"] + 2 * pad) * SR))
    if data.ndim > 1:
        data = data.mean(axis=1)
    peak = float(np.max(np.abs(data))) or 1.0
    if peak > 0.0:
        data = data * min(1.0, 0.85 / peak)      # headroom, no loudness pumping
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, data, sr, subtype="PCM_16")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data/dataset/clean.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/refs"))
    ap.add_argument("--speakers", default="")
    ap.add_argument("--per-host", type=int, default=2)
    ap.add_argument("--json", default=str(ROOT / "data/refs/refs.json"))
    args = ap.parse_args()

    rows = load_rows(Path(args.dataset))
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("role") == "producer" and "shared producer microphone" in (r.get("mic") or ""):
            # roomier producer mic; still usable, just scored on its own merits
            pass
        by_speaker[r["speaker"]].append(r)

    wanted = [s.strip() for s in args.speakers.split(",") if s.strip()] or sorted(by_speaker)
    manifest = {}
    for name in wanted:
        if name not in by_speaker:
            print(f"{name}: no rows")
            continue
        f0s = np.array([r.get("f0_median_hz") or 0 for r in by_speaker[name]])
        f0s = f0s[f0s > 0]
        spk_f0 = float(np.median(f0s)) if f0s.size else 0.0
        print(f"{name}: corpus median f0 {spk_f0:.1f} Hz")
        cands = sorted(spans_for(by_speaker[name], spk_f0), key=lambda s: -s["score"])
        picked, seen_eps = [], set()
        for s in cands:
            if s["episode"] in seen_eps:
                continue
            picked.append(s)
            seen_eps.add(s["episode"])
            if len(picked) >= args.per_host:
                break
        manifest[name] = []
        for i, s in enumerate(picked):
            tag = "ab"[i]
            wav = Path(args.out) / name.lower() / f"ref{tag}.wav"
            txt = wav.with_suffix(".txt")
            before = wav.exists()
            cut(s, wav)
            if not wav.exists():
                continue
            txt.write_text(s["text"] + "\n")
            manifest[name].append({**s, "wav": str(wav.relative_to(ROOT)),
                                   "txt": str(txt.relative_to(ROOT))})
            print(f"{name} ref{tag}: {s['duration']}s {s['wps']} w/s q={s['quality']} "
                  f"sim={s['sim']} f0={s['f0']} (spk {spk_f0:.0f}) {s['episode'][:32]}")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(manifest, indent=1))
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
