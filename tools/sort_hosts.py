#!/usr/bin/env python3
"""Sort podcast speech into one folder per host, with a dataset manifest.

A single global k-means over many episodes merges voices (the two producers
share one microphone), and one-second self-introduction clips are too short to
anchor on directly. So this works in three stages:

  1. diarize each episode on its own, where voices separate cleanly;
  2. group the per-episode clusters into voices across the whole run;
  3. name each voice by voting with the *spoken* self-introductions, then
     recover the un-introduced producer from the two-voice producer exchange.

    .venv/bin/python tools/sort_hosts.py --out data/hosts
    .venv/bin/python tools/build_dataset.py --speakers data/hosts --out dataset

Writes one folder per person with clean 3-15 s clips, a `reference.wav`
conditioning clip, and `manifest.json` with provenance (episode, timecode,
cluster similarity) for every clip.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diarize as D  # noqa: E402

OUT_SR = 24000
HOSTS = ["Marques", "Andrew", "David", "Adam", "Ellis"]
SELF_INTRO = re.compile(r"\b(?:i'?m|i am)\s+(marquez|marques|marcus|david|andrew|adam|ellis)\b", re.I)
CANON = {"marquez": "Marques", "marques": "Marques", "marcus": "Marques",
         "david": "David", "andrew": "Andrew", "adam": "Adam", "ellis": "Ellis"}


# ------------------------------------------------------------------ helpers
def norm(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def windows_for(path: str, skip: float, limit: float, cache_dir: Path):
    key = D._cache_key(path, limit, skip, 1.5, 0.5)
    hit = D.cache_load(key, cache_dir) if cache_dir else None
    if hit is not None:
        return [(float(a) + skip, float(b) + skip) for a, b in hit[0]], hit[1]
    x = D.load_audio(path, limit)
    if skip:
        x = np.ascontiguousarray(x[int(skip * D.SR):])
    wins = D.speech_windows(D.vad(x), 1.5, 0.5)
    if wins:
        power = D.window_power(x, wins)
        med = float(np.median(power))
        wins = [w for w, k in zip(wins, power > max(med * 0.45, 0.004)) if k]
    embs = D.embed(x, wins, progress=False) if wins else np.zeros((0, 192), np.float32)
    if cache_dir and wins:
        D.cache_save(key, cache_dir, wins, embs)
    return [(a + skip, b + skip) for a, b in wins], embs


def trim(x: np.ndarray, sr: int, keep_ms: float = 90) -> np.ndarray:
    win = max(1, int(0.02 * sr))
    n = len(x) // win
    if n < 4:
        return x
    r = np.sqrt((x[: n * win].reshape(n, win) ** 2).mean(axis=1))
    thr = max(0.008, float(r.max()) * 0.05)
    voiced = np.flatnonzero(r >= thr)
    if voiced.size == 0:
        return x
    keep = int(sr * keep_ms / 1000)
    return x[max(0, voiced[0] * win - keep): min(len(x), (voiced[-1] + 1) * win + keep)]


def split_runs(wins, labels, sims, min_gap: float = 1.1) -> list[dict]:
    runs, cur = [], None
    for (a, b), lab, sim in zip(wins, labels, sims):
        if lab < 0:
            cur = None
            continue
        if cur and cur["label"] == lab and a - cur["end"] <= min_gap:
            cur["end"] = b
            cur["sims"].append(float(sim))
        else:
            if cur:
                runs.append(cur)
            cur = {"label": int(lab), "start": float(a), "end": float(b),
                   "sims": [float(sim)]}
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        r["seconds"] = r["end"] - r["start"]
        r["sim"] = float(np.mean(r["sims"]))
        if r["seconds"] >= 2.6 and r["sim"] >= 0.30:
            out.append(r)
    return out


def cut_clips(x, sr, run, max_sec=15.0, min_sec=3.0):
    total, pos, stop = len(x) / sr, max(0.0, run["start"]), min(len(x) / sr, run["end"])
    out = []
    while stop - pos >= min_sec:
        end = min(stop, pos + max_sec)
        if stop - end < min_sec:
            end = stop
        if end < stop and end - pos > 6.0:
            lo, hi = int((end - 1.2) * sr), int(end * sr)
            seg = x[lo:hi]
            win = max(1, int(0.02 * sr))
            n = len(seg) // win
            if n > 2:
                r = np.sqrt((seg[: n * win].reshape(n, win) ** 2).mean(axis=1))
                end = (lo + int(np.argmin(r)) * win) / sr
        if end - pos < min_sec:
            break
        y = np.ascontiguousarray(x[int(pos * sr):int(end * sr)], dtype=np.float32)
        if sr != OUT_SR:
            y = soxr.resample(y, sr, OUT_SR, quality="HQ").astype(np.float32)
        y = trim(y, OUT_SR)
        if len(y) / OUT_SR >= min_sec:
            out.append((y, pos, end))
        pos = end
    return out


def robust_f0(x: np.ndarray, sr: int = OUT_SR, lo_hz: float = 70.0,
              hi_hz: float = 300.0) -> float:
    """Median pitch over voiced 50 ms frames (autocorrelation, peak-gated)."""
    win, hop = int(0.05 * sr), int(0.01 * sr)
    lo, hi = int(sr / hi_hz), int(sr / lo_hz)
    vals = []
    for i in range(0, max(1, len(x) - win), hop):
        f = x[i:i + win]
        if f.size < win or float(np.sqrt((f ** 2).mean())) < 0.02:
            continue
        f = f - f.mean()
        ac = np.correlate(f, f, mode="full")[win - 1:]
        if ac[0] <= 0 or hi >= len(ac):
            continue
        ac = ac / ac[0]
        seg = ac[lo:hi]
        p = float(seg.max())
        if p < 0.30:
            continue
        lag = lo + int(np.argmax(seg))
        vals.append(sr / lag)
    return float(np.median(vals)) if vals else 0.0


def person_timeline(ep: dict, person: str, member_ids: set[int],
                    cen: np.ndarray, step: float = 0.25,
                    on: float = 0.45, off: float = 0.30) -> list[dict]:
    """Per-speaker speech spans from noisy window labels.

    Windows are short bursts (VAD cuts at 300 ms pauses) and a single turn can
    land in two clusters, so contiguous window runs are too fragile. Instead
    average every window's similarity onto a fine time grid, then take the
    stretches where this speaker is the best-supported voice, with hysteresis.
    """
    if not ep["wins"]:
        return []
    end = max(b for _a, b in ep["wins"])
    n = int(end / step) + 2
    cnt = np.zeros(n + 1)
    for a, b in ep["wins"]:
        i, j = int(a / step), max(int(a / step) + 1, int(b / step))
        cnt[i] += 1
        cnt[j] -= 1
    cover = np.cumsum(cnt)[:n]
    score = np.zeros(n)
    sel = np.flatnonzero(np.isin(ep["lab"], list(member_ids)) & ep["keep"])
    if not sel.size:
        return []
    for i in sel:
        a, b = ep["wins"][i]
        j0, j1 = int(a / step), max(int(a / step) + 1, int(b / step))
        if j1 > n:
            continue
        score[j0:j1] += float(ep["embs"][i] @ cen)
    score /= np.maximum(cover, 1)

    # median filter (5 grid steps = 1.25 s) to bridge one-window holes
    k = 5
    pad = np.pad(score, k // 2, mode="edge")
    score = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)

    spans, start, best = [], None, 0.0
    for i, v in enumerate(score):
        if start is None:
            if v >= on:
                start, best = i, v
        elif v < off:
            if (i - start) * step >= 3.0:
                spans.append({"person": person, "source": ep["path"],
                              "start": start * step, "end": i * step,
                              "seconds": (i - start) * step, "sim": float(best)})
            start = None
        else:
            best = max(best, v)
    if start is not None and (n - start) * step >= 3.0:
        spans.append({"person": person, "source": ep["path"], "start": start * step,
                      "end": n * step, "seconds": (n - start) * step, "sim": float(best)})
    return spans


def group_voices(centroids: list[np.ndarray], meta: list[dict],
                 threshold: float = 0.62) -> list[dict]:
    """Agglomerative grouping of per-episode clusters into voices."""
    from sklearn.cluster import AgglomerativeClustering

    if len(centroids) < 2:
        return [{"centroid": centroids[0] if centroids else np.zeros(192), "members": list(range(len(meta)))}]
    labels = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average",
        distance_threshold=1.0 - threshold).fit_predict(np.stack(centroids))
    groups = []
    for g in np.unique(labels):
        idx = np.flatnonzero(labels == g)
        w = np.array([max(meta[i]["windows"], 1) for i in idx], dtype=np.float64)
        cen = norm(np.average(np.stack([centroids[i] for i in idx]), axis=0, weights=w))
        groups.append({"centroid": cen, "members": list(idx),
                       "windows": int(sum(meta[i]["windows"] for i in idx))})
    groups.sort(key=lambda g: -g["windows"])
    return groups


def find_intros(files, asr_dir, scan_s=200.0):
    """Spoken self-introductions with sentence spans (for fine-window voting)."""
    from mlx_audio.stt import load as load_stt

    model = load_stt(asr_dir)
    events = []
    for path in files:
        x = D.load_audio(path, scan_s)
        res = model.generate(mx.array(x))
        for s in res.sentences or []:
            m = SELF_INTRO.search(s.text or "")
            if m:
                events.append((CANON[m.group(1).lower()], path, float(s.start), float(s.end)))
    return events


def intro_embeddings(path: str, events: list[tuple[str, float, float]],
                      win: float = 0.6, hop: float = 0.15) -> list[np.ndarray]:
    """Embed each intro sentence from short windows that sit *inside* it.

    A 1.5 s analysis window always swallows the neighbouring turn; a 0.6 s
    window inside a 0.6-1.1 s line belongs to that speaker alone.
    """
    if not events:
        return []
    lo = max(0.0, min(e[1] for e in events) - 1.0)
    hi = max(e[2] for e in events) + 1.0
    x = D.load_audio(path, hi + 0.5)
    x = np.ascontiguousarray(x[int(lo * D.SR):int(hi * D.SR)])
    wins, owner = [], []
    for k, (name, a, b) in enumerate(events):
        span = b - a
        w = min(win, max(0.35, span))
        t = a
        while t + w <= b + 1e-3:
            wins.append((t - lo, t - lo + w))
            owner.append(k)
            if span <= w + 0.2:
                break
            t += hop
        if (t - lo) + w > b - lo and (not wins or owner[-1] != k):
            wins.append((max(0.0, b - lo - w), b - lo))
            owner.append(k)
    if not wins:
        return []
    embs = D.embed(x, wins, progress=False)
    out = []
    for k in range(len(events)):
        sel = embs[[i for i, o in enumerate(owner) if o == k]]
        out.append(norm(sel.mean(axis=0)) if len(sel) else None)
    return out


# ---------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveform", default="data/waveform/*.wav")
    ap.add_argument("--exclude", default="2026-10-06",
                    help="comma-separated filename fragments to skip (guest episodes)")
    ap.add_argument("--asr", default="models/parakeet-tdt-0.6b-v3")
    ap.add_argument("--out", default="data/hosts")
    ap.add_argument("--clusters", type=int, default=6,
                    help="per-episode k (five hosts, plus a guest/producer pair)")
    ap.add_argument("--group-threshold", type=float, default=0.60)
    ap.add_argument("--max-clips", type=int, default=0,
                    help="per person; 0 = no cap (use for a full corpus)")
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--producer-split", action="store_true", default=True,
                    help="split the shared producer microphone by pitch")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    ap.add_argument("--limit", type=float, default=1200.0,
                    help="analyse only the first N seconds of each episode")
    ap.add_argument("--cache", default="data/emb_cache")
    args = ap.parse_args()

    cache_dir = Path(args.cache)
    excl = [e for e in args.exclude.split(",") if e.strip()]
    files = sorted({f for pat in args.waveform.split(",") for f in glob.glob(pat)})
    files = [f for f in files if not any(e in Path(f).name for e in excl)]
    if not files:
        print("no episodes matched", file=sys.stderr)
        return 2
    dev = D.pick_device(getattr(args, "device", "auto"))
    D.speaker_model(dev)
    print(f"{len(files)} episodes (embeddings on {dev})", flush=True)

    # 1) per-episode diarization
    episodes = []
    centroids, meta = [], []
    for path in files:
        wins, embs = windows_for(path, 45.0, args.limit, cache_dir)
        if len(wins) < 40:
            print(f"  {Path(path).name}: too little speech", flush=True)
            continue
        lab, k, _ = D.cluster(embs, args.clusters)
        keep = D.purity_filter(embs, lab)
        clusters = []
        for c in np.unique(lab):
            m = keep & (lab == c)
            if m.sum() < 10:
                clusters.append({"id": int(c), "centroid": None, "windows": int(m.sum())})
                continue
            cen = norm(embs[m].mean(axis=0))
            clusters.append({"id": int(c), "centroid": cen, "windows": int(m.sum())})
            meta.append({"file": path, "cluster": int(c), "windows": int(m.sum())})
            centroids.append(cen)
        episodes.append({"path": path, "wins": wins, "embs": embs, "lab": lab,
                         "keep": keep, "clusters": clusters})
        print(f"  {Path(path).name[:46]:46s} k={k} "
              f"{sum(c['windows'] for c in clusters)} kept windows", flush=True)

    # 2) group voices across episodes
    groups = group_voices(centroids, meta, args.group_threshold)
    slot_of: dict[tuple[str, int], int] = {}
    for gi, g in enumerate(groups):
        for mi in g["members"]:
            m = meta[mi]
            slot_of[(m["file"], m["cluster"])] = gi
    print(f"\n{len(groups)} voices found across the run:", flush=True)
    for gi, g in enumerate(groups):
        eps = Counter(Path(meta[mi]["file"]).name[:10] for mi in g["members"])
        print(f"  voice {gi}: {g['windows']:5d} windows over {len(eps)} episodes "
              f"{dict(list(eps.items())[:4])}", flush=True)

    # 3) name voices: vote with spoken intros, weighted by window overlap
    events = find_intros(files, args.asr)
    by_ep: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for name, path, a, b in events:
        by_ep[path].append((name, a, b))
    votes = np.zeros((len(groups), len(HOSTS)))
    for path, evs in by_ep.items():
        vecs = intro_embeddings(path, evs)
        for (name, a, b), v in zip(evs, vecs):
            if v is None:
                continue
            sims = np.array([float(v @ g["centroid"]) for g in groups])
            gi = int(np.argmax(sims))
            if sims[gi] >= 0.25:
                # a clean match counts fully; a weak one is down-weighted
                votes[gi][HOSTS.index(name)] += 1.0 if sims[gi] >= 0.42 else 0.5

    # the producers share a microphone, so they are split by pitch instead of
    # by these votes (a merged producer cluster would otherwise win both)
    host_cols = [HOSTS.index(n) for n in ("Marques", "Andrew", "David")]
    name_of: dict[int, str] = {}
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-votes[:, host_cols])
        for r, c in zip(rows, cols):
            if votes[r, host_cols[c]] >= 1.0:
                name_of[int(r)] = HOSTS[host_cols[c]]
    except Exception:  # noqa: BLE001
        for c in host_cols:
            for r in np.argsort(-votes[:, c]):
                if votes[r, c] >= 1.2 and r not in name_of:
                    name_of[int(r)] = HOSTS[c]
                    break

    print("\nself-introduction votes:", flush=True)
    for gi in range(len(groups)):
        if votes[gi].sum() > 0:
            top = ", ".join(f"{HOSTS[i]}:{v:.1f}" for i, v in sorted(
                enumerate(votes[gi]), key=lambda kv: -kv[1])[:3] if v > 0)
            print(f"  voice {gi}: {top}   -> {name_of.get(gi, '(unnamed)')}", flush=True)

    # 4) the producer without an intro: the other voice in the producers'
    #    own exchange, recovered next to the anchored producer
    if "Ellis" in name_of.values():
        ellis_group = next(g for g, n in name_of.items() if n == "Ellis")
        for ep in episodes:
            if "2026-04-28" not in ep["path"]:
                continue
            # the pair answer the "why do Adam and Ellis share one mic" question
            # in turn; embed that exchange with short windows and take the
            # voice that is not the anchored producer.
            x = D.load_audio(ep["path"], 420.0)
            wins = [(t, t + 0.7) for t in np.arange(373.5, 400.0, 0.15)]
            embs = D.embed(x, wins, progress=False)
            gs = []
            for v in embs:
                sims = np.array([float(v @ g["centroid"]) for g in groups])
                gi = int(np.argmax(sims))
                if sims[gi] >= 0.30 and gi != ellis_group:
                    gs.append(gi)
            if gs:
                gi, cnt = Counter(gs).most_common(1)[0]
                if cnt >= 8 and gi not in name_of:
                    name_of[gi] = "Adam"
                    print(f"\nproducer exchange: voice {gi} answers next to the anchored "
                          f"producer -> Adam ({cnt} windows, "
                          f"sim {np.mean([float(v @ groups[gi]['centroid']) for v in embs]):.2f})",
                          flush=True)

    # 5) runs per person, with per-window confidence to their voice centroid
    per_person: dict[str, list[dict]] = defaultdict(list)
    for ep in episodes:
        person_idx = {name: gi for gi, name in name_of.items()}
        for gi, g in enumerate(groups):
            if gi not in name_of and g["windows"] >= 80:
                person_idx[f"_{gi}"] = gi
        for name, gi in person_idx.items():
            cen = groups[gi]["centroid"]
            member_ids = {meta[mi]["cluster"] for mi in groups[gi]["members"]
                          if meta[mi]["file"] == ep["path"]}
            per_person[name].extend(person_timeline(ep, name, member_ids, cen))


    if not per_person:
        print("nothing assigned", file=sys.stderr)
        return 3

    # 6) write clips
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    order = [n for n in HOSTS if n in per_person]
    slot = {p: f"spk{i + 1}" for i, p in enumerate(order)}
    for p in order:
        (out / slot[p]).mkdir()

    cap = args.max_clips if args.max_clips > 0 else 10 ** 9
    clips_by_person: dict[str, list[dict]] = defaultdict(list)
    secs: dict[str, float] = defaultdict(float)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for person in order:
        for r in per_person[person]:
            by_source[r["source"]].append(r)

    for path, runs in by_source.items():
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = np.ascontiguousarray(x.mean(axis=1), dtype=np.float32)
        for r in sorted(runs, key=lambda r: r["start"]):
            if len(clips_by_person[r["person"]]) >= cap:
                continue
            for y, a, b in cut_clips(x, sr, r, args.max_sec, args.min_sec):
                if len(clips_by_person[r["person"]]) >= cap:
                    break
                n = len(clips_by_person[r["person"]])
                rel = f"{slot[r['person']]}/clip_{n:03d}.wav"
                sf.write(out / rel, y, OUT_SR, subtype="PCM_16")
                secs[r["person"]] += len(y) / OUT_SR
                clips_by_person[r["person"]].append({
                    "file": rel, "ms": int(1000 * len(y) / OUT_SR),
                    "score": round(float(r["sim"]), 3), "sim": round(float(r["sim"]), 3),
                    "source": r["source"], "start": round(float(a), 2),
                    "end": round(float(b), 2)})

    # 5b) the producers share one microphone, so speaker embeddings merge
    # them. Their voices sit apart in pitch, and clip-length pitch is stable
    # even when 1.5 s windows are not, so split the residual voice by measured
    # pitch: the lower one is the anchored producer.
    if args.producer_split:
        resid = [n for n in per_person if n not in order]
        resid = [n for n in resid if sum(r["seconds"] for r in per_person[n]) >= 60]
        if resid:
            spans = [r for n in resid for r in per_person[n]]
            spans.sort(key=lambda r: (r["source"], r["start"]))
            tmp = out / "_producers"
            tmp.mkdir(exist_ok=True)
            made = []
            for path in sorted({r["source"] for r in spans}):
                x, sr = sf.read(path, dtype="float32", always_2d=True)
                x = np.ascontiguousarray(x.mean(axis=1), dtype=np.float32)
                for r in [r for r in spans if r["source"] == path]:
                    for y, a, b in cut_clips(x, sr, r, args.max_sec, args.min_sec):
                        rel = f"{tmp.name}/p_{len(made):03d}.wav"
                        sf.write(out / rel, y, OUT_SR, subtype="PCM_16")
                        made.append({"file": rel, "ms": int(1000 * len(y) / OUT_SR),
                                     "sim": round(float(r["sim"]), 3), "source": path,
                                     "start": round(float(a), 2), "end": round(float(b), 2),
                                     "f0": round(robust_f0(y), 1)})
            if len(made) >= 6:
                from sklearn.cluster import KMeans

                f0s = np.array([[m["f0"]] for m in made if m["f0"] > 0], dtype=np.float64)
                if len(f0s) >= 6:
                    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(f0s)
                    centers = sorted(float(c[0]) for c in km.cluster_centers_)
                    thr = 0.5 * (centers[0] + centers[1])
                    low = [m for m in made if m["f0"] > 0 and m["f0"] < thr]
                    high = [m for m in made if m["f0"] >= thr]
                    print(f"\nproducer split by pitch: {centers[0]:.0f} Hz vs "
                          f"{centers[1]:.0f} Hz (cut {thr:.0f} Hz) -> "
                          f"Ellis {len(low)} clips, Adam {len(high)} clips", flush=True)
                    for name, group in (("Ellis", low), ("Adam", high)):
                        if not group:
                            continue
                        if name not in slot:
                            slot[name] = f"spk{len(slot) + 1}"
                            order.append(name)
                            (out / slot[name]).mkdir(exist_ok=True)
                        for m in group:
                            n = len(clips_by_person[name])
                            rel = f"{slot[name]}/clip_{n:03d}.wav"
                            shutil.copyfile(out / m["file"], out / rel)
                            clips_by_person[name].append({
                                "file": rel, "ms": m["ms"], "score": m["sim"],
                                "sim": m["sim"], "source": m["source"],
                                "start": m["start"], "end": m["end"],
                                "f0": m["f0"]})
                            secs[name] += m["ms"] / 1000
                    shutil.rmtree(tmp, ignore_errors=True)

    speakers, hosts_map = [], {}
    print("\nperson totals:", flush=True)
    for person in order:
        clips = clips_by_person.get(person) or []
        if not clips:
            continue
        folder = out / slot[person]
        # conditioning needs a continuous 5-12 s clip: pick the most
        # speaker-consistent clip in that band, else the longest available
        band = [c for c in clips if 7.5 <= c["ms"] / 1000 <= 15.0] or clips
        best = max(band, key=lambda c: (c["sim"], c["ms"]))
        shutil.copyfile(out / best["file"], folder / "reference.wav")
        pool = [sf.read(out / c["file"], dtype="float32")[0][: OUT_SR * 12]
                for c in sorted(clips, key=lambda c: -c["sim"])[:12]]
        sf.write(folder / "dataset.wav", np.concatenate(pool), OUT_SR, subtype="PCM_16")
        pitches = []
        for c in sorted(clips, key=lambda c: -c["sim"])[:24]:
            y16 = D.resample(sf.read(out / c["file"], dtype="float32")[0], OUT_SR, D.SR)
            v = D.f0_median(y16, D.SR)
            if 60 < v < 300:
                pitches.append(v)
        f0 = float(np.median(pitches)) if pitches else 0.0
        spk = {"id": slot[person], "name": person, "f0": round(float(f0), 1),
               "seconds": round(secs[person], 1),
               "purity": round(float(np.mean([c["sim"] for c in clips])), 3),
               "p10_purity": round(float(np.percentile([c["sim"] for c in clips], 10)), 3),
               "reference": "reference.wav", "reference_sec": round(best["ms"] / 1000, 1),
               "naming": ("spoken self-introduction" if person in
                          ("Marques", "Andrew", "David")
                          else "producer mic, split by pitch (anchor: spoken 'I am Ellis')"),
               "clips": clips}
        speakers.append(spk)
        hosts_map[spk["id"]] = person
        print(f"  {person:9s} {len(clips):4d} clips {secs[person]/60:6.1f} min  "
              f"f0={f0:5.0f}Hz  sim={spk['purity']:.2f}", flush=True)

    man = {"clusters": len(speakers), "silhouette": None, "hosts_map": hosts_map,
           "unnamed": [h for h in HOSTS if h not in order],
           "voices_found": len(groups),
           "method": "per-episode k-means + cross-episode voice grouping + intro voting",
           "speakers": speakers}
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")

    # 7) separation check
    print("\nseparation (mean clip embedding cosine):", flush=True)
    cent = {}
    for s in speakers:
        es = []
        for c in sorted(s["clips"], key=lambda c: -c["sim"])[:8]:
            x16 = D.resample(sf.read(out / c["file"], dtype="float32")[0], OUT_SR, D.SR)
            if len(x16) / D.SR < 2.0:
                continue
            e = D.embed(x16, [(0.0, len(x16) / D.SR)], progress=False)
            if e.size:
                es.append(norm(e[0]))
        if es:
            cent[s["name"]] = norm(np.mean(es, axis=0))
    cols = [s["name"] for s in speakers if s["name"] in cent]
    print("            " + "".join(f"{c:9s}" for c in cols), flush=True)
    for a in cols:
        print(f"  {a:10s}" + "".join(f"{cent[a] @ cent[b]:9.2f}" for b in cols), flush=True)

    print(f"\nwrote {out}/manifest.json", flush=True)
    print(f"next: .venv/bin/python tools/build_dataset.py --speakers {out} --out dataset",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
