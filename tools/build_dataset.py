#!/usr/bin/env python3
"""Turn diarized podcast speech into a clean, described voice dataset.

Takes the manifest written by tools/diarize.py, transcribes every clip, measures
it, normalises loudness, and writes one folder per person:

    dataset/
      Marques/
        clip_0001.wav          # 24 kHz mono, loudness-normalised
        reference.wav          # best single 15 s conditioning clip
        metadata.jsonl         # one line per clip: text, pitch, pace, provenance
      David/ ...
      dataset.json             # per-speaker summary and naming confidence
      all.jsonl                # every clip in one file
      README.md                # how the set was made, how to use it

Each clip carries the transcript, measured pitch in Hz and semitones, words per
second, RMS/peak levels, silence ratio, source episode and timecode, and the
diarizer's cluster similarity, so a finetune can filter by any of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarize as D  # noqa: E402

SR = 24000


# ------------------------------------------------------------------ metrics
def f0_track(x: np.ndarray, sr: int) -> np.ndarray:
    win, hop = int(0.04 * sr), int(0.02 * sr)
    vals = []
    for i in range(0, max(1, len(x) - win), hop):
        f = x[i:i + win]
        if f.size < win or float(np.sqrt((f ** 2).mean())) < 0.02:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[win - 1:]
        lo, hi = int(sr / 400), int(sr / 60)
        if hi >= len(ac):
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if lag > 0:
            vals.append(sr / lag)
    return np.asarray(vals, dtype=np.float32)


def db(x: float) -> float:
    return round(20 * math.log10(max(x, 1e-9)), 1)


def measure(x: np.ndarray, sr: int) -> dict:
    rms = float(np.sqrt((x ** 2).mean()))
    peak = float(np.abs(x).max())
    f0 = f0_track(x, sr)
    f0_med = float(np.median(f0)) if f0.size else 0.0
    if f0.size > 4 and f0_med > 0:
        st = 12 * np.log2(f0 / f0_med)
        spread = float(np.percentile(st, 90) - np.percentile(st, 10))
    else:
        spread = 0.0
    fr = max(1, int(0.02 * sr))
    frames = np.sqrt((x[: len(x) // fr * fr].reshape(-1, fr) ** 2).mean(axis=1))
    silence = float(np.mean(frames < max(0.006, rms * 0.25)))
    return {
        "duration_s": round(len(x) / sr, 2),
        "f0_median_hz": round(f0_med, 1),
        "f0_range_semitones": round(spread, 2),
        "rms_dbfs": db(rms),
        "peak_dbfs": db(peak),
        "silence_ratio": round(silence, 2),
    }


def normalise(x: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    rms = float(np.sqrt((x ** 2).mean()))
    if rms <= 0:
        return x
    gain = (10 ** (target_dbfs / 20)) / rms
    y = x * gain
    peak = float(np.abs(y).max())
    if peak > 0.89:                      # keep 1 dB of headroom
        y = y * (0.89 / peak)
    return y.astype(np.float32)


# ------------------------------------------------------------- transcription
class Transcriber:
    def __init__(self, model_dir: str, device: str = "auto"):
        self.model = None
        self.dir = model_dir

    def __call__(self, x24: np.ndarray) -> dict:
        if self.model is None:
            from mlx_audio.stt import load as load_stt
            import time as _t

            t = _t.time()
            self.model = load_stt(self.dir)
            print(f"  asr ready in {_t.time() - t:.1f}s", flush=True)
        x16 = D.resample(x24.astype(np.float32), SR, 16000)
        res = self.model.generate(mx.array(x16))
        sents = []
        for s in res.sentences or []:
            sents.append({"start": round(float(s.start), 2),
                          "end": round(float(s.end), 2),
                          "text": (s.text or "").strip()})
        return {"text": (res.text or "").strip(), "sentences": sents}


def clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", (t or "").strip())
    return t


def word_count(t: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", t))


# ------------------------------------------------------------------- naming
def assign_names(man: dict, names: list[str]) -> dict[str, str]:
    """cluster id -> person. Prefer measured self-intros, then elimination."""
    mapping = {k: v for k, v in (man.get("hosts_map") or {}).items() if k and v}
    speakers = sorted(man["speakers"], key=lambda s: s.get("f0", 0), reverse=True)
    used = set(mapping.values())
    spare = [n for n in names if n not in used]
    for spk in speakers:
        if spk["id"] in mapping:
            continue
        if spare:
            mapping[spk["id"]] = spare.pop(0)
    for spk in speakers:
        mapping.setdefault(spk["id"], f"Host {spk['id']}")
    return mapping


ROLE = {"Marques": "host", "Andrew": "host", "David": "host",
        "Adam": "producer", "Ellis": "producer"}
MIC = {"Adam": "shared producer microphone (off-axis, roomier)",
       "Ellis": "shared producer microphone (off-axis, roomier)"}


def quality(row: dict) -> float:
    """0-1 clip quality: speaker consistency, clean turn, usable pace."""
    sim = float(row.get("cluster_similarity") or 0.0)
    sil = float(row.get("silence_ratio") or 0.0)
    wps = float(row.get("words_per_second") or 0.0)
    dur = float(row.get("duration_s") or 0.0)
    q = 0.45 * min(1.0, max(0.0, (sim - 0.35) / 0.45))
    q += 0.25 * min(1.0, max(0.0, 1.0 - sil / 0.35))
    q += 0.20 * (1.0 if 1.8 <= wps <= 5.2 else 0.4)
    q += 0.10 * (1.0 if 4.0 <= dur <= 15.0 else 0.5)
    return round(q, 3)


def describe_speaker(agg: dict, named_by_evidence: bool) -> str:
    f0 = agg.get("f0_median_hz") or 0
    wps = agg.get("words_per_second") or 0
    spread = agg.get("f0_range_semitones") or 0
    band = ("deep" if f0 < 110 else "low-mid" if f0 < 130
            else "mid" if f0 < 155 else "bright")
    pace = ("measured" if wps < 3.0 else "steady" if wps < 3.6 else "brisk")
    expr = ("flat, deadpan" if spread < 7 else "even" if spread < 10 else "animated")
    return (f"{band} voice around {f0:.0f} Hz, {pace} delivery (~{wps:.1f} words/s), "
            f"{expr} intonation (~{spread:.1f} semitone range); clean close-mic studio audio"
            + ("" if named_by_evidence else " (named by elimination — verify by ear)"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", default="data/speakers_all",
                    help="dir with manifest.json from tools/diarize.py")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--names", default="Marques,David,Andrew,Adam,Ellis",
                    help="host names, used for leftovers after measured mapping")
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--per-speaker", type=int, default=0, help="0 = all")
    ap.add_argument("--val-episode-mod", type=int, default=5,
                    help="every Nth source episode becomes validation (0 disables)")
    ap.add_argument("--asr", default="models/parakeet-tdt-0.6b-v3")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-normalise", action="store_true")
    ap.add_argument("--no-tags", action="store_true",
                    help="skip non-verbal tagging ([laugh], [breath], ...)")
    ap.add_argument("--no-breath", action="store_true",
                    help="tag pauses but never guess [breath]")
    ap.add_argument("--force", action="store_true", help="rebuild an existing output dir")
    args = ap.parse_args()

    root = Path(args.speakers)
    man_path = root / "manifest.json"
    if not man_path.exists():
        print(f"no manifest at {man_path}", file=sys.stderr)
        return 2
    man = json.loads(man_path.read_text())
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    mapping = assign_names(man, names)
    evidence = set((man.get("hosts_map") or {}).keys())

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        if not args.force:
            print(f"{out} exists; pass --force to rebuild", file=sys.stderr)
            return 3
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    episodes = sorted({c["source"] for s in man["speakers"] for c in s.get("clips", [])
                       if c.get("source")})
    val_eps = ({episodes[i] for i in range(0, len(episodes), max(1, args.val_episode_mod))}
               if args.val_episode_mod else set())

    asr = None if args.no_asr else Transcriber(args.asr)
    speaker_rows = []
    all_rows = []

    for spk in sorted(man["speakers"], key=lambda s: s.get("f0", 0), reverse=True):
        person = mapping.get(spk["id"], f"Host {spk['id']}")
        folder = out / person
        folder.mkdir(exist_ok=True)
        clips = [c for c in spk.get("clips", []) if c.get("source")]
        rows, n = [], 0
        for c in clips:
            src = Path(c["source"])
            clip_path = root / c["file"]
            if not clip_path.exists() or not src.exists():
                continue
            x, sr = sf.read(clip_path, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != SR:
                x = D.resample(x, sr, SR)
            dur = len(x) / SR
            if dur < args.min_sec or dur > args.max_sec:
                continue
            tr = {"text": "", "sentences": []} if asr is None else asr(x)
            text = clean_text(tr["text"])
            wc = word_count(text)
            if not args.no_asr and wc < 3:
                continue
            wps = round(wc / dur, 2) if dur else 0.0
            if not args.no_asr and not (1.0 <= wps <= 6.5):
                continue
            m = measure(x, SR)
            y = x if args.no_normalise else normalise(x)
            n += 1
            cid = f"{person.lower().replace(' ', '_')}_{n:04d}"
            rel = f"{person}/{cid}.wav"
            sf.write(out / rel, y, SR, subtype="PCM_16")
            row = {
                "id": cid,
                "speaker": person,
                "audio": rel,
                "sample_rate": SR,
                "channels": 1,
                **m,
                "words": wc,
                "words_per_second": wps,
                "text": text,
                "sentences": tr["sentences"],
                "source_episode": src.name,
                "source_start_s": c.get("start"),
                "source_end_s": c.get("end"),
                "cluster": spk["id"],
                "cluster_similarity": c.get("sim"),
                "split": "val" if str(src) in val_eps else "train",
                "language": "en",
                "transcriber": None if asr is None else Path(args.asr).name,
                "role": ROLE.get(person, "host"),
                "mic": MIC.get(person, "close-mic studio"),
            }
            row["quality"] = quality(row)
            row["clean"] = bool(row["quality"] >= 0.62 and row["duration_s"] >= 3.0
                                and (row.get("cluster_similarity") or 0) >= 0.55)
            rows.append(row)
            all_rows.append(row)
            if args.per_speaker and len(rows) >= args.per_speaker:
                break
            if len(rows) % 25 == 0:
                print(f"  {person}: {len(rows)} clips", flush=True)

        # conditioning clips for training / quick tests
        for extra in ("reference.wav", "dataset.wav"):
            p = root / spk["id"] / extra
            if p.exists():
                shutil.copyfile(p, folder / extra)

        if not rows:
            print(f"  {person}: no usable clips", file=sys.stderr)
            continue
        with (folder / "metadata.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        durs = sum(r["duration_s"] for r in rows)
        agg = {
            "clips": len(rows),
            "role": ROLE.get(person, "host"),
            "mic": MIC.get(person, "close-mic studio"),
            "seconds": round(durs, 1),
            "minutes": round(durs / 60, 1),
            "f0_median_hz": round(float(np.median([r["f0_median_hz"] for r in rows
                                                   if r["f0_median_hz"]])), 1),
            "f0_range_semitones": round(float(np.median([r["f0_range_semitones"] for r in rows])), 2),
            "words_per_second": round(float(np.median([r["words_per_second"] for r in rows
                                                       if r["words_per_second"]])), 2),
            "rms_dbfs": round(float(np.median([r["rms_dbfs"] for r in rows])), 1),
            "tagged_clips": sum(1 for r in rows if r.get("tags")),
        }
        speaker_rows.append({
            "name": person,
            "cluster": spk["id"],
            "naming": spk.get("naming") or ("self-introduction" if spk["id"] in evidence
                                             else "elimination"),
            "purity": spk.get("purity"),
            **agg,
            "description": describe_speaker(agg, spk["id"] in evidence),
            "train_clips": sum(1 for r in rows if r["split"] == "train"),
            "val_clips": sum(1 for r in rows if r["split"] == "val"),
        })
        print(f"  {person:10s} {len(rows):4d} clips  {durs/60:5.1f} min  "
              f"f0={agg['f0_median_hz']:.0f}Hz  {agg['words_per_second']:.1f} wps")

    tags_summary = None
    if not args.no_tags and all_rows:
        import nonverbal as NV
        print("  tagging non-verbal events (AST + pauses + fillers)", flush=True)
        tagger = NV.AudioSetTagger(cache_dir=out.parent / "nonverbal_cache")
        tags_summary = NV.apply(all_rows, out, Path("data/waveform"), tagger,
                                do_breath=not args.no_breath)
        print(f"  {tags_summary['clips_with_tags']}/{len(all_rows)} clips tagged: "
              f"{tags_summary['counts']}")

    with (out / "all.jsonl").open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    for name, subset in (("train", [r for r in all_rows if r["split"] == "train"]),
                         ("val", [r for r in all_rows if r["split"] == "val"]),
                         ("clean", [r for r in all_rows if r["clean"]])):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in subset:
                f.write(json.dumps(r) + "\n")

    summary = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "Waveform: The MKBHD Podcast (audio feed)",
        "sample_rate": SR,
        "channels": 1,
        "format": "PCM16 WAV",
        "loudness": "-20 dBFS RMS, -1 dBFS peak" if not args.no_normalise else "unnormalised",
        "split": {"train": sum(1 for r in all_rows if r["split"] == "train"),
                  "val": sum(1 for r in all_rows if r["split"] == "val"),
                  "by_episode": True},
        "quality": {"clean_clips": sum(1 for r in all_rows if r["clean"]),
                    "rule": "quality >= 0.62, duration >= 3 s, cluster similarity >= 0.55"},
        "speakers": speaker_rows,
        "nonverbal": tags_summary,
        "clip_fields": list(all_rows[0].keys()) if all_rows else [],
    }
    (out / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")

    minutes = sum(s["minutes"] for s in speaker_rows)
    (out / "README.md").write_text(f"""# Voice dataset — Waveform five

{len(all_rows)} clips · {minutes:.1f} minutes · {len(speaker_rows)} speakers · 24 kHz mono

Generated {summary['created']} from the podcast feed, then separated locally with
ECAPA speaker embeddings + k-means, transcribed with Parakeet, and loudness
normalised.

| speaker | role | clips | minutes | median f0 | range | pace | naming |
|---|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {s['name']} | {s['role']} | {s['clips']} | {s['minutes']} | "
        f"{s['f0_median_hz']} Hz | {s['f0_range_semitones']} st | "
        f"{s['words_per_second']} w/s | {s['naming']} |"
        for s in speaker_rows) + f"""

## Layout

```
<Speaker>/
  %04d.wav          # 3-15 s clean single-speaker clips
  metadata.jsonl   # one JSON object per clip (see below)
  reference.wav    # one contiguous 15 s conditioning clip
  dataset.wav      # ~2 min pooled speech
all.jsonl          # every clip
dataset.json       # per-speaker summary, descriptions, provenance
```

Each metadata line contains: `id`, `speaker`, `audio`, duration, pitch
(`f0_median_hz`, `f0_range_semitones`), levels (`rms_dbfs`, `peak_dbfs`),
`silence_ratio`, `text`, sentence timestamps, `words`, `words_per_second`,
`source_episode`, `source_start_s` / `source_end_s`, `cluster` and
`cluster_similarity`, and `split` (`train` / `val`, split by source episode so
validation never leaks).

## Non-verbal tags

Every row also carries `tags`, timed `nonverbal` events and a `text_tagged`
transcript:

```
"tags":        ["laugh", "pause"]
"nonverbal":   [{"tag": "laugh", "start": 1.75, "end": 4.38, "score": 0.18}]
"text_tagged": "And of course I'm halfway across the bridge [laugh] ..."
```

`[laugh]`, `[sigh]`, `[cough]`, `[gasp]` and `[sneeze]` come from AudioSet
(AST) run over 10 s windows of the source episode, intersected across
consecutive hits and projected onto the clips; `[pause]` / `[breath]` come
from gaps between transcribed sentences (a low-periodicity, low-brightness run
inside a pause is tagged `[breath]`); `[filler]` marks `um` / `uh` / `hmm`.
Train on `text_tagged` so the model learns the sounds instead of never seeing
them. Filter on `nonverbal[].score` if you want only high-confidence events.

## Using it

Train on `train.jsonl` (or `clean.jsonl` for the highest-quality subset) and
validate on `val.jsonl`; every row points at one WAV and carries its transcript
and measurements, so a loader is three lines:

```python
import json
rows = [json.loads(l) for l in open("dataset/clean.jsonl")]
# audio: dataset/<speaker>/<file>  text: row["text_tagged"]
```

Recommended filters by goal:

- **clone / conditioning:** `clean.jsonl`, 6-12 s clips with
  `f0_range_semitones` above your speaker median (more expressive).
- **prosody / cadence:** keep 8-15 s clips with `silence_ratio` 0.05-0.25;
  they contain real pauses instead of clipped ones.
- **robustness:** add `all.jsonl` rows with `cluster_similarity` 0.45-0.6
  (crosstalk, laughter) at a low weight.
- **evaluation:** hold out `val.jsonl` (split by source episode, never leaks);
  synthesise the same text with each model and compare `f0_range_semitones`,
  `words_per_second` and pause lengths against these clips.

`quality` blends speaker consistency, clean turn boundaries, pace and duration;
`clean` is `quality >= 0.62` with a 3 s minimum and similarity >= 0.55.

- **Chatterbox / CSM finetuning:** train on `audio` + `text_tagged`; keep
  `reference.wav` as the conditioning prompt. Filter
  `cluster_similarity > 0.6` and `silence_ratio < 0.35` for the cleanest set.
- **Generic TTS / voice conversion:** use all clips, split as given.
- **Evaluation:** hold `split == "val"` out; compare generated speech with the
  same lines.

## Provenance and consent

Derived from publicly published Waveform episodes. Voices belong to Marques
Brownlee, David Imel, Andrew Manganelli, Adam Molina and Ellis Rovin. This is a
technical dataset for voice-model research; publishing a synthetic voice is a
likeness right — get permission and label the output as synthetic.

Names marked *elimination* were not spoken in a self-introduction in the
analysed audio; verify those folders by ear before training.
""")
    print(f"\nwrote {len(all_rows)} clips / {minutes:.1f} min to {out}")
    print(f"summary: {out / 'dataset.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
