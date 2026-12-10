#!/usr/bin/env python3
"""Non-verbal tags for the voice corpus: laughter, sighs, breaths, pauses.

A TTS model that never sees a laugh will never produce one. The clips already
contain real laughter, breaths, "um"s and long pauses, but nothing in the JSONL
says where. This module finds them and writes three fields into every row:

    "tags":        ["laugh", "breath", "filler", "pause"]
    "nonverbal":   [{"tag": "laugh", "start": 1.2, "end": 2.0, "score": 0.31}]
    "text_tagged": "[laugh] Okay so here is the thing [breath] and then..."

The text tags are plain strings, so they survive any tokenizer (they become a
few sub-word tokens and the finetune learns the association). The training
loader reads `text_tagged` and `nonverbal` directly.

Detectors, because they fail differently:

* **AudioSet (AST)** catches laughter, sighs, coughs and gasps. It needs the
  full 10 s of context: on a 3 s clip the scores collapse, so it runs on the
  *source episode* in 10 s windows and the tags are projected onto the clips
  that overlap them. That is why `source_start_s` / `source_end_s` matter.
* **Pause + breath** are frame heuristics, and only run *inside* the gaps
  between transcribed sentences. A gap >= 0.35 s is a `[pause]`; if the gap
  holds an aperiodic, low-frequency, smoothly shaped run (a real exhale rather
  than a fricative or a hum) it is a `[breath]` instead. Running on gaps keeps
  precision high: there are no /s/ sounds or room tone to fool it.
* **Fillers** come from the transcript ("um", "uh", "erm", "hmm") and stay in
  the text; one `[filler]` tag is put before the sentence that contains them.

    # tag an existing dataset in place (keeps all.untagged.jsonl as a backup)
    .venv/bin/python tools/nonverbal.py --dataset data/dataset

    # build_dataset.py runs this automatically; skip it there with --no-tags
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000

TAG_TOKENS = {
    "laugh": "[laugh]",
    "sigh": "[sigh]",
    "breath": "[breath]",
    "pause": "[pause]",
    "cough": "[cough]",
    "sneeze": "[sneeze]",
    "gasp": "[gasp]",
    "filler": "[filler]",
}
TAG_ORDER = list(TAG_TOKENS)

LAUGH_LABELS = ("laughter", "giggle", "snicker", "belly laugh", "chuckle, chortle")
AST_LABELS = {
    **{l: "laugh" for l in LAUGH_LABELS},
    "sigh": "sigh",
    "cough": "cough",
    "throat clearing": "cough",
    "sniff": "cough",
    "sneeze": "sneeze",
    "gasp": "gasp",
}
AST_THRESHOLD = {"laugh": 0.15, "sigh": 0.15, "cough": 0.25,
                 "sneeze": 0.25, "gasp": 0.15}
# detect low, keep high: half of the 0.15-0.20 gasps are just sharp breaths
AST_MIN_KEEP = {"laugh": 0.17, "sigh": 0.17, "cough": 0.25,
                "sneeze": 0.25, "gasp": 0.20}

FILLER_RE = re.compile(
    r"\b(um+|uh+|erm?|ah+|hmm+|mm+|mhm|uh-huh|huh|eh)\b", re.IGNORECASE)

PAUSE_MIN_S = 0.35          # sentence gap that counts as a pause
BREATH_MIN_S, BREATH_MAX_S = 0.12, 1.20


# ------------------------------------------------------------------ utilities
def resolve_source(root: str | Path, name: str) -> Path | None:
    """Find the archived episode for a manifest entry ("x.wav" -> "x.flac")."""
    root = Path(root)
    base = Path(name)
    for cand in (Path(name), base.with_suffix(".flac"), base.with_suffix(".wav"),
                 base.with_suffix(".opus"), base.with_suffix(".m4a")):
        p = cand if cand.is_absolute() else root / cand
        if p.exists():
            return p
    p = root / base.name
    return p if p.exists() else None


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def frame_features(x: np.ndarray, sr: int, win: float = 0.03,
                   hop: float = 0.01) -> dict[str, np.ndarray]:
    """Per-frame level, noisiness, periodicity and brightness."""
    w, h = int(win * sr), int(hop * sr)
    n = max(0, 1 + (len(x) - w) // h)
    rms = np.zeros(n, dtype=np.float32)
    zcr = np.zeros(n, dtype=np.float32)
    per = np.zeros(n, dtype=np.float32)
    cent = np.zeros(n, dtype=np.float32)
    flat = np.zeros(n, dtype=np.float32)
    win_fn = np.hanning(w)
    freqs = np.fft.rfftfreq(w, 1 / sr)
    lo, hi = int(sr / 400), int(sr / 60)     # 60-400 Hz pitch search
    for i in range(n):
        f = x[i * h:i * h + w]
        if len(f) < w:
            break
        rms[i] = np.sqrt(np.mean(f ** 2))
        zcr[i] = np.mean(np.abs(np.diff(np.sign(f))) > 0)
        fc = f - f.mean()
        ac = np.correlate(fc, fc, mode="full")[w - 1:]
        if hi < len(ac):
            per[i] = ac[lo:hi].max() / (ac[0] + 1e-12)
        p = np.abs(np.fft.rfft(f * win_fn)) ** 2
        p1 = p[1:] + 1e-12
        flat[i] = np.exp(np.mean(np.log(p1))) / np.mean(p1)
        cent[i] = (p * freqs).sum() / (p.sum() + 1e-12)
    return {"t": np.arange(n) * hop, "rms": rms, "zcr": zcr, "periodicity": per,
            "centroid": cent, "flatness": flat}


# ---------------------------------------------------------------- pauses/breath
def _speech_spans(sentences: list[dict]) -> list[tuple[float, float]]:
    spans = []
    for s in sentences or []:
        try:
            a, b = float(s.get("start", 0)), float(s.get("end", 0))
        except (TypeError, ValueError):
            continue
        if b > a:
            spans.append((a, b))
    spans.sort()
    merged = [list(spans[0])] if spans else []
    for a, b in spans[1:]:
        if a <= merged[-1][1] + 0.02:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def gap_events(x: np.ndarray, sr: int, sentences: list[dict],
               min_pause: float = PAUSE_MIN_S) -> list[dict]:
    """Pauses between sentences; a real exhale inside one becomes [breath]."""
    spans = _speech_spans(sentences)
    if len(spans) < 2:
        return []
    feats = frame_features(x, sr)
    rms, per, cent = feats["rms"], feats["periodicity"], feats["centroid"]
    if not len(rms):
        return []
    speech = float(np.percentile(rms[rms > 0.01], 75)) if np.any(rms > 0.01) else 0.0
    if speech <= 0:
        return []
    events = []
    for (_, a), (b, _) in zip(spans, spans[1:]):
        gap = b - a
        if gap < min_pause:
            continue
        i0, i1 = int(a / 0.01), int(min(b / 0.01, len(rms)))
        breath = None
        if i1 - i0 >= 12:
            quiet = rms[i0:i1] < max(0.015, speech * 1.8)
            breathish = (quiet & (per[i0:i1] < 0.45) & (cent[i0:i1] < 2200)
                         & (rms[i0:i1] > max(0.008, speech * 0.06)))
            for s, e in _runs(breathish):
                dur = (e - s) * 0.01
                if not (BREATH_MIN_S <= dur <= BREATH_MAX_S):
                    continue
                conf = 1.0 - float(np.mean(per[i0 + s:i0 + e]))
                breath = {"tag": "breath", "start": round(a + s * 0.01, 2),
                          "end": round(a + e * 0.01, 2),
                          "score": round(max(0.0, min(1.0, conf)), 2)}
                break
        # a breath *is* the pause; tagging both just says the same thing twice
        events.append(breath or {"tag": "pause", "start": round(a, 2),
                                 "end": round(b, 2),
                                 "score": round(min(1.0, gap), 2)})
    return events


# ------------------------------------------------------------------- AudioSet
def _keep(events: list[dict]) -> list[dict]:
    return [e for e in events if e["score"] >= AST_MIN_KEEP.get(e["tag"], 0.0)]


def _localize(raw: list[dict], hop: float, win: float) -> list[dict]:
    """Collapse 10 s window hits into tight spans.

    A laugh at time t lifts every window that contains it. Windows that fire
    consecutively therefore *intersect* around the event: [max start, min end].
    A lone window gives no position, so keep it whole (coarse but honest).
    """
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for e in raw:
        by_tag[e["tag"]].append(e)
    out: list[dict] = []
    for tag, evs in by_tag.items():
        evs.sort(key=lambda e: e["start"])
        cluster = [evs[0]]
        for e in evs[1:]:
            if e["start"] - cluster[-1]["start"] <= hop * 1.6:
                cluster.append(e)
            else:
                out.append(_merge_cluster(tag, cluster, win))
                cluster = [e]
        out.append(_merge_cluster(tag, cluster, win))
    return sorted(out, key=lambda e: (e["start"], e["tag"]))


def _merge_cluster(tag: str, cluster: list[dict], win: float) -> dict:
    lo = max(e["start"] for e in cluster)
    hi = min(e["end"] for e in cluster)
    if hi - lo < 0.5:
        best = max(cluster, key=lambda e: e["score"])
        lo, hi = best["start"], best["end"]
    return {"tag": tag, "start": round(lo, 2), "end": round(hi, 2),
            "score": round(max(e["score"] for e in cluster), 2)}


class AudioSetTagger:
    """AST over 10 s source windows; tags are projected onto clips by overlap."""

    def __init__(self, model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
                 device: str = "auto", cache_dir: str | Path | None = None):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        self.device = ("mps" if torch.backends.mps.is_available() else "cpu") \
            if device == "auto" else device
        self.fe = ASTFeatureExtractor.from_pretrained(model_id)
        self.model = ASTForAudioClassification.from_pretrained(model_id).eval().to(self.device)
        self.labels = [v.lower() for v in self.model.config.id2label.values()]
        self.index = {l: i for i, l in enumerate(self.labels)}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, list[dict]] = {}

    def _cache_file(self, path: Path) -> Path | None:
        return self.cache_dir / (path.name + ".json") if self.cache_dir else None

    def source_events(self, path: str | Path, hop: float = 5.0,
                       win: float = 10.0) -> list[dict]:
        path = Path(path)
        key = str(path)
        if key in self._cache:
            return self._cache[key]
        st = path.stat()
        cf = self._cache_file(path)
        if cf and cf.exists():
            try:
                blob = json.loads(cf.read_text())
                if blob.get("mtime_ns") == st.st_mtime_ns and blob.get("size") == st.st_size:
                    self._cache[key] = _keep(blob["events"])
                    return self._cache[key]
            except (ValueError, KeyError):
                pass
        import librosa

        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        w, h = int(win * 16000), int(hop * 16000)
        starts = list(range(0, max(1, len(x) - w + 1), h))
        raw = []
        for i in range(0, len(starts), 8):
            chunk = [x[s:s + w] for s in starts[i:i + 8]]
            inp = self.fe(chunk, sampling_rate=16000, return_tensors="pt",
                          padding=True).to(self.device)
            with self.torch.no_grad():
                probs = self.torch.sigmoid(self.model(**inp).logits).cpu().numpy()
            for j, row in enumerate(probs):
                for label, tag in AST_LABELS.items():
                    k = self.index.get(label)
                    if k is None:
                        continue
                    score = float(row[k])
                    if score >= AST_THRESHOLD[tag]:
                        s = starts[i + j]
                        raw.append({"tag": tag, "start": s / 16000,
                                    "end": min(len(x), s + w) / 16000,
                                    "score": round(score, 2)})
        events = _keep(_localize(raw, hop, win))
        self._cache[key] = events
        if cf:
            cf.write_text(json.dumps({"mtime_ns": st.st_mtime_ns, "size": st.st_size,
                                      "events": events}))
        return events


def _overlap_events(clip_start: float, clip_end: float, dur: float,
                    source_events: list[dict]) -> list[dict]:
    out = []
    for e in source_events:
        a, b = max(e["start"], clip_start), min(e["end"], clip_end)
        if b - a < 0.2:
            continue
        out.append({"tag": e["tag"], "start": round(max(0.0, a - clip_start), 2),
                    "end": round(min(dur, b - clip_start), 2), "score": e["score"]})
    # one tag per event type, keep the best score
    best: dict[str, dict] = {}
    for e in out:
        if e["tag"] not in best or e["score"] > best[e["tag"]]["score"]:
            best[e["tag"]] = e
    return sorted(best.values(), key=lambda e: e["start"])


# ----------------------------------------------------------------------- text
def filler_events(text: str) -> tuple[list[dict], int]:
    hits = list(FILLER_RE.finditer(text or ""))
    if not hits:
        return [], 0
    return [{"tag": "filler", "start": 0.0, "end": 0.0,
             "score": 1.0}], len(hits)


def insert_tags(text: str, sentences: list[dict], events: list[dict],
                duration: float) -> str:
    """Put each tag before the sentence that contains it."""
    if not events:
        return text
    pre: list[str] = []
    post: list[str] = []
    at_sentence: dict[int, list[str]] = defaultdict(list)
    for e in events:
        tok = TAG_TOKENS.get(e["tag"])
        if not tok:
            continue
        if e["tag"] == "filler" or not sentences:
            pre.append(tok)
            continue
        if e["start"] <= 0.35:
            pre.append(tok)
            continue
        if duration - e["end"] <= 0.35:
            post.append(tok)
            continue
        # the last sentence that starts at or before the event: gap tags land
        # on the sentence that follows the pause, which is where they belong.
        idx = 0
        for i, s in enumerate(sentences):
            if float(s.get("start", 0)) <= e["start"] + 0.05:
                idx = i
        at_sentence[idx].append(tok)
    if sentences:
        parts = []
        for i, s in enumerate(sentences):
            toks = list(dict.fromkeys(at_sentence.get(i, [])))
            parts.append(" ".join(toks + [s.get("text", "")]))
        body = " ".join(parts)
    else:
        body = text
    out = " ".join(pre + [body] + post).strip()
    return re.sub(r"\s+", " ", out)


def tag_clip(x: np.ndarray, sr: int, text: str, sentences: list[dict],
             source_events: list[dict], clip_start: float,
             do_breath: bool = True) -> dict:
    dur = len(x) / sr
    events = _overlap_events(clip_start, clip_start + dur, dur, source_events)
    if do_breath:
        events += gap_events(x, sr, sentences)
    else:
        events += [e for e in gap_events(x, sr, sentences) if e["tag"] == "pause"]
    fe, n_filler = filler_events(text)
    events += fe
    # drop near-duplicates of the same tag, keep the earliest/best
    dedup: list[dict] = []
    for e in sorted(events, key=lambda e: (e["start"], -e["score"])):
        if any(d["tag"] == e["tag"] and abs(d["start"] - e["start"]) < 0.4
               for d in dedup):
            continue
        dedup.append(e)
    events = dedup
    return {
        "tags": sorted({e["tag"] for e in events}, key=TAG_ORDER.index),
        "nonverbal": events,
        "text_tagged": insert_tags(text, sentences, events, dur),
        "filler_count": n_filler,
    }


def summarize(rows: list[dict]) -> dict:
    counts = Counter(t for r in rows for t in r.get("tags", []))
    seconds: dict[str, float] = defaultdict(float)
    for r in rows:
        for e in r.get("nonverbal", []):
            if e["tag"] in ("pause", "breath", "laugh", "sigh", "cough", "sneeze", "gasp"):
                seconds[e["tag"]] += max(0.0, e["end"] - e["start"])
    return {
        "counts": {k: counts[k] for k in TAG_ORDER if counts[k]},
        "seconds": {k: round(v, 1) for k, v in seconds.items() if v},
        "clips_with_tags": sum(1 for r in rows if r.get("tags")),
        "vocab": TAG_TOKENS,
    }


def apply(rows: list[dict], dataset_root: Path, waveform_root: Path,
          tagger: AudioSetTagger | None, do_breath: bool = True) -> dict:
    """Tag rows in place, grouped by source episode so AST runs once per file."""
    dataset_root = Path(dataset_root)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_source[r.get("source_episode") or ""].append(r)
    missing = 0
    for source, subset in by_source.items():
        src = resolve_source(waveform_root, source) if source else None
        if tagger and src is None:
            missing += 1
        t0 = time.time()
        events = tagger.source_events(src) if (tagger and src) else []
        for r in subset:
            try:
                x, sr = sf.read(dataset_root / r["audio"], dtype="float32",
                                always_2d=True)
            except (OSError, KeyError):
                continue
            x = x.mean(axis=1)
            start = float(r.get("source_start_s") or 0.0)
            r.update(tag_clip(x, sr, r.get("text", ""), r.get("sentences", []),
                              events, start, do_breath=do_breath))
        n = sum(1 for r in subset if r.get("tags"))
        print(f"  {Path(source).stem[:46]:46s} {len(subset):5d} clips  "
              f"{len(events):3d} events  {n:4d} tagged  {time.time()-t0:5.1f}s",
              flush=True)
    if missing:
        print(f"  warning: {missing} source episode(s) not found; "
              f"AST tags skipped for those (pauses/fillers still applied)")
    return summarize(rows)


def write_jsonl(rows: list[dict], root: Path, backup: bool = True) -> None:
    root = Path(root)
    if backup:
        shutil.copyfile(root / "all.jsonl", root / "all.untagged.jsonl")
    with (root / "all.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, subset in (("train", [r for r in rows if r.get("split") == "train"]),
                         ("val", [r for r in rows if r.get("split") == "val"]),
                         ("clean", [r for r in rows if r.get("clean")])):
        with (root / f"{name}.jsonl").open("w") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------ CLI
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--waveform", default="data/waveform")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    ap.add_argument("--no-ast", action="store_true", help="pauses + fillers only")
    ap.add_argument("--no-breath", action="store_true",
                    help="tag gaps as [pause] but never [breath]")
    args = ap.parse_args()

    root = Path(args.dataset)
    rows = [json.loads(l) for l in (root / "all.jsonl").open()]
    tagger = None if args.no_ast else AudioSetTagger(
        device=args.device,
        cache_dir=Path(args.waveform).parent / "nonverbal_cache")
    s = apply(rows, root, Path(args.waveform), tagger, do_breath=not args.no_breath)
    write_jsonl(rows, root)
    meta = json.loads((root / "dataset.json").read_text())
    meta["nonverbal"] = s
    (root / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\n{s['clips_with_tags']}/{len(rows)} clips tagged: {s['counts']}")
    print(f"seconds: {s['seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
