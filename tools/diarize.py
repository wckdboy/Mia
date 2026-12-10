#!/usr/bin/env python3
"""Split podcast audio into clean per-speaker clips, ready for voice cloning.

    energy VAD  ->  overlapping 1.5 s windows  ->  ECAPA speaker embeddings
    ->  agglomerative cosine clustering  ->  purity filtering  ->  contiguous
    utterances  ->  ranked clips + one 15 s reference per speaker

Only free, non-gated weights are used: speechbrain/spkrec-ecapa-voxceleb.

    python tools/diarize.py data/waveform/*.wav --k 5 --out data/speakers
    python tools/diarize.py data/waveform/*.wav --k auto --limit 900

Speakers are written spk1..spkN ordered by median pitch (highest first), each
with numbered clips, a stitched `reference.wav` (<=15 s) and `dataset.wav`.
`manifest.json` records pitch, purity and per-clip scores so casting can be
done on measurements rather than guesswork.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000          # analysis rate
OUT_SR = 24000      # Mia's TTS rate


# ---------------------------------------------------------------- audio i/o
def load_audio(path: str, limit: float | None = None) -> np.ndarray:
    info = sf.info(path)
    frames = -1 if not limit else min(int(limit * info.samplerate), info.frames)
    x, sr = sf.read(path, dtype="float32", frames=frames, always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR, quality="HQ")
    return np.ascontiguousarray(x, dtype=np.float32)


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return x
    import soxr
    return soxr.resample(x, sr_from, sr_to, quality="HQ")


def save_wav(path: Path, x: np.ndarray, sr: int = OUT_SR) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(x, -1.0, 1.0)
    sf.write(str(path), (x * 32767).astype(np.int16), sr, subtype="PCM_16")
    return int(round(len(x) / sr * 1000))


def trim_edges(x: np.ndarray, sr: int = SR, rel: float = 0.05, keep: float = 0.03) -> np.ndarray:
    """Drop near-silent head/tail so clips start and end on speech."""
    if x.size == 0:
        return x
    win = max(int(0.01 * sr), 1)
    env = np.abs(x[: len(x) // win * win]).reshape(-1, win).max(axis=1)
    if env.size == 0:
        return x
    thr = max(env.max() * rel, 0.004)
    idx = np.flatnonzero(env > thr)
    if idx.size == 0:
        return x
    pad = int(keep * sr)
    a = max(0, idx[0] * win - pad)
    b = min(len(x), (idx[-1] + 1) * win + pad)
    return x[a:b]


# ---------------------------------------------------------------------- VAD
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    d = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1) + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(mask.size)
    return list(zip(starts, ends))


def vad(x: np.ndarray, hop_s: float = 0.01, min_speech: float = 0.35,
        min_gap: float = 0.30, pad: float = 0.06) -> list[tuple[float, float]]:
    import librosa

    hop = int(hop_s * SR)
    frame = int(0.025 * SR)
    rms = librosa.feature.rms(y=x, frame_length=frame, hop_length=hop, center=True)[0]
    rms = np.maximum(rms, 1e-6)
    noise = float(np.percentile(rms, 20))
    loud = float(np.percentile(rms, 95))
    thr = max(noise * 2.0, loud * 0.06, 0.0035)
    mask = rms > thr

    out: list[tuple[int, int]] = []
    gap_frames = int(min_gap / hop_s)
    for s, e in _runs(mask):
        if out and s - out[-1][1] <= gap_frames:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    min_frames = int(min_speech / hop_s)
    regions = [(s * hop_s - pad, e * hop_s + pad) for s, e in out if e - s >= min_frames]
    return [(max(0.0, a), min(len(x) / SR, b)) for a, b in regions]


# ---------------------------------------------------------------- windows
def speech_windows(regions: list[tuple[float, float]], win: float = 1.5,
                   hop: float = 0.5) -> list[tuple[float, float]]:
    wins: list[tuple[float, float]] = []
    for a, b in regions:
        dur = b - a
        if dur < 0.8:
            continue
        if dur <= win:
            wins.append((a, b))
            continue
        t = a
        while t + win <= b + 1e-6:
            wins.append((t, t + win))
            t += hop
        if wins and wins[-1][1] < b - 0.5:
            wins.append((b - win, b))
    wins.sort()
    dedup: list[tuple[float, float]] = []
    for s, e in wins:
        if dedup and abs(dedup[-1][0] - s) < 0.05:
            continue
        dedup.append((s, e))
    return dedup


def window_power(x: np.ndarray, wins: list[tuple[float, float]]) -> np.ndarray:
    return np.array([float(np.sqrt(np.mean(x[int(s * SR):int(e * SR)] ** 2) + 1e-12))
                     for s, e in wins])


# ------------------------------------------------------------- embeddings
def _cache_key(path: str, limit: float | None, skip: float, win: float, hop: float) -> str:
    import hashlib
    st = Path(path).stat()
    raw = f"{Path(path).resolve()}|{st.st_mtime_ns}|{st.st_size}|{limit}|{skip}|{win}|{hop}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cache_load(key: str, cache_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    f = cache_dir / f"{key}.npz"
    if not f.exists():
        return None
    try:
        z = np.load(f)
        return z["wins"], z["embs"]
    except Exception:  # noqa: BLE001
        return None


def cache_save(key: str, cache_dir: Path, wins: list[tuple[float, float]],
               embs: np.ndarray) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_dir / f"{key}.npz",
                            wins=np.asarray(wins, dtype=np.float32), embs=embs)
    except OSError:
        pass


_MODEL = None


_DEVICE = "cpu"


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def speaker_model(device: str | None = None):
    global _MODEL, _DEVICE
    if device:
        _DEVICE = device
    if _MODEL is not None:
        return _MODEL
    from speechbrain.inference.speaker import EncoderClassifier

    _MODEL = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="models/spkrec-ecapa-voxceleb",
        run_opts={"device": _DEVICE},
    )
    return _MODEL


def embed(x: np.ndarray, wins: list[tuple[float, float]], batch: int = 16,
          progress: bool = True) -> np.ndarray:
    import torch

    model = speaker_model()
    out = []
    t0 = time.time()
    for i in range(0, len(wins), batch):
        chunk = wins[i:i + batch]
        segs = [x[int(s * SR):int(e * SR)] for s, e in chunk]
        n = max(len(s) for s in segs)
        arr = np.stack([np.pad(s, (0, n - len(s))) if len(s) < n else s for s in segs])
        with torch.no_grad():
            batch_t = torch.from_numpy(arr)
            if _DEVICE != "cpu":
                batch_t = batch_t.to(_DEVICE)
            emb = model.encode_batch(batch_t).squeeze(1).cpu().numpy()
        out.append(emb.astype(np.float32))
        if progress and (i // batch) % 20 == 0:
            done = i + len(chunk)
            print(f"  embedded {done}/{len(wins)} windows  ({time.time()-t0:.1f}s)", flush=True)
    e = np.concatenate(out, axis=0) if out else np.zeros((0, 192), dtype=np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)


# -------------------------------------------------------------- clustering
def cluster(embs: np.ndarray, k: int | None, min_k: int = 2,
            max_k: int = 8) -> tuple[np.ndarray, int, float]:
    """Spherical k-means. Average-linkage agglomerative chains badly on
    overlapping conversational speech (it collapsed 91% of windows into one
    cluster on a real episode); k-means keeps clusters balanced."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    def fit(n: int) -> np.ndarray:
        return KMeans(n_clusters=n, n_init=10, random_state=0).fit_predict(embs)

    if k:
        labels = fit(max(2, min(k, len(embs))))
        score = float(silhouette_score(embs, labels, metric="cosine")) if len(set(labels)) > 1 else 0.0
        return labels, len(set(labels)), score

    best: tuple[np.ndarray | None, int, float] = (None, 0, -2.0)
    upper = min(max_k, max(2, len(embs) // 12))
    for n in range(min_k, upper + 1):
        try:
            lab = fit(n)
        except Exception:
            continue
        if len(set(lab)) < 2:
            continue
        s = float(silhouette_score(embs, lab, metric="cosine"))
        if s > best[2]:
            best = (lab, n, s)
    if best[0] is None:
        return np.zeros(len(embs), dtype=int), 1, 0.0
    return best[0], best[1], best[2]


def purity_filter(embs: np.ndarray, labels: np.ndarray, rounds: int = 3,
                  floor: float = 0.25) -> np.ndarray:
    keep = np.ones(len(labels), dtype=bool)
    for _ in range(rounds):
        cents = {}
        for lab in np.unique(labels[keep]):
            m = keep & (labels == lab)
            if m.sum() == 0:
                continue
            c = embs[m].mean(axis=0)
            cents[int(lab)] = c / max(np.linalg.norm(c), 1e-8)
        zero = np.zeros(embs.shape[1])
        sims = np.array([float(embs[i] @ cents.get(int(labels[i]), zero)) for i in range(len(labels))])
        new_keep = keep.copy()
        for lab in np.unique(labels):
            m = np.flatnonzero(keep & (labels == lab))
            if len(m) < 6:
                continue
            thr = max(floor, float(np.percentile(sims[m], 15)))
            new_keep[m[sims[m] < thr]] = False
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep
    return keep


# ------------------------------------------------------------------ clips
def f0_median(x: np.ndarray, sr: int = SR, max_frames: int = 240) -> float:
    win = int(0.04 * sr)
    hop = int(0.02 * sr)
    vals = []
    for i in range(0, max(1, len(x) - win), hop):
        if len(vals) >= max_frames:
            break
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


def utterances(wins: list[tuple[float, float]], labels: np.ndarray,
               sims: np.ndarray, hop: float = 0.5) -> list[dict]:
    order = sorted(range(len(wins)), key=lambda i: wins[i][0])
    out: list[dict] = []
    cur: dict | None = None
    for i in order:
        s, e = wins[i]
        lab = int(labels[i])
        if cur and cur["label"] == lab and s - cur["end"] <= hop * 1.8:
            cur["end"] = max(cur["end"], e)
            cur["sims"].append(float(sims[i]))
        else:
            if cur:
                out.append(cur)
            cur = {"label": lab, "start": s, "end": e, "sims": [float(sims[i])]}
    if cur:
        out.append(cur)
    for u in out:
        u["dur"] = u["end"] - u["start"]
        u["sim"] = float(np.mean(u["sims"]))
    return out


def contiguous_reference(utts: list[dict], lab: int, target_sec: float) -> tuple[dict, float] | None:
    """Pick one uninterrupted stretch of this speaker as the clone reference.

    A reference stitched from separate clips teaches the cloner a choppy,
    stop-start cadence. One continuous breath of speech carries the real
    rhythm, pitch movement and pauses instead.
    """
    mine = [u for u in utts if u["label"] == lab]
    others = [u for u in utts if u["label"] != lab]
    if not mine:
        return None
    best = None
    for u in mine:
        if u["dur"] < 5.5:
            continue
        bleed = any(o["start"] < u["end"] - 0.25 and o["end"] > u["start"] + 0.25
                    and o["sim"] > 0.35 for o in others)
        if bleed:
            continue
        take = min(u["dur"], target_sec)
        # prefer confident, long, and close to the target length
        score = u["sim"] + 0.02 * take - 0.05 * abs(take - target_sec)
        if best is None or score > best[0]:
            best = (score, u, take)
    if best is None:
        return None
    return best[1], float(best[2])


def pick_clips(utts: list[dict], lab: int, min_clip: float, max_clip: float,
               limit: int) -> list[dict]:
    mine = [u for u in utts if u["label"] == lab and u["dur"] >= min_clip]
    others = [u for u in utts if u["label"] != lab]
    good = []
    for u in mine:
        bleed = any(o["start"] < u["end"] - 0.2 and o["end"] > u["start"] + 0.2 and o["sim"] > 0.35
                    for o in others)
        if bleed:
            continue
        u = dict(u)
        u["dur"] = min(u["dur"], max_clip)
        u["score"] = u["sim"] + 0.012 * min(u["dur"], 8.0)
        good.append(u)
    good.sort(key=lambda u: u["score"], reverse=True)
    chosen: list[dict] = []
    for u in good:
        if any(not (u["end"] <= c["start"] or u["start"] >= c["end"]) for c in chosen):
            continue
        chosen.append(u)
        if len(chosen) >= limit:
            break
    chosen.sort(key=lambda u: u["start"])
    return chosen


# -------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="wav files or glob patterns")
    ap.add_argument("--out", default="data/speakers")
    ap.add_argument("--k", default=5, help="number of speakers, or 'auto'")
    ap.add_argument("--limit", type=float, default=None, help="analyse only first N seconds per file")
    ap.add_argument("--skip", type=float, default=0.0, help="skip N seconds (intros, ads) before analysis")
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--hop", type=float, default=0.5)
    ap.add_argument("--min-clip", type=float, default=2.0)
    ap.add_argument("--max-clip", type=float, default=14.0)
    ap.add_argument("--max-clips", type=int, default=8)
    ap.add_argument("--reference-sec", type=float, default=15.0)
    ap.add_argument("--reference-mode", choices=("contiguous", "stitched"),
                    default="contiguous",
                    help="one uninterrupted span (better cadence) or pooled clips")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"),
                    help="embedding device (mps is ~8x faster on Apple Silicon)")
    ap.add_argument("--cache", default="data/emb_cache", help="embedding cache dir (empty string disables)")
    args = ap.parse_args()
    dev = pick_device(args.device)
    if dev != args.device:
        print(f"  embedding device: {dev}", flush=True)
    speaker_model(dev)

    paths: list[str] = []
    for pat in args.inputs:
        hits = sorted(glob.glob(pat)) or ([pat] if Path(pat).exists() else [])
        for h in hits:
            if h not in paths:
                paths.append(h)
    if not paths:
        print("no input audio found", file=sys.stderr)
        return 2

    k = None if str(args.k).lower() == "auto" else int(args.k)

    audios: list[np.ndarray] = []
    wins_by_file: list[list[tuple[float, float]]] = []
    embs_by_file: list[np.ndarray] = []
    total = 0.0

    for p in paths:
        t0 = time.time()
        x = load_audio(p, args.limit)
        if args.skip:
            x = np.ascontiguousarray(x[int(args.skip * SR):])
        regions = vad(x)
        wins = speech_windows(regions, args.window, args.hop)
        if not wins:
            print(f"  {Path(p).name}: no speech found, skipping", flush=True)
            continue
        power = window_power(x, wins)
        med = float(np.median(power))
        wins = [w for w, kp in zip(wins, power > max(med * 0.45, 0.004)) if kp]
        if len(wins) < 12:
            print(f"  {Path(p).name}: only {len(wins)} windows, skipping", flush=True)
            continue
        print(f"  {Path(p).name}: {len(x)/SR/60:.1f} min, {len(regions)} regions, "
              f"{len(wins)} windows ({time.time()-t0:.1f}s)", flush=True)
        cache_dir = Path(args.cache) if args.cache else None
        key = _cache_key(p, args.limit, args.skip, args.window, args.hop) if cache_dir else ""
        hit = cache_load(key, cache_dir) if cache_dir else None
        if hit is not None and len(hit[0]) == len(wins):
            wins_c, embs = [(float(a), float(b)) for a, b in hit[0]], hit[1]
            if np.allclose(np.asarray(wins_c), np.asarray(wins), atol=1e-3):
                wins = wins_c
                print(f"  embeddings cached ({len(wins)} windows)", flush=True)
            else:
                hit = None
        if hit is None:
            embs = embed(x, wins, progress=not args.quiet)
            if cache_dir:
                cache_save(key, cache_dir, wins, embs)
        audios.append(x)
        wins_by_file.append(wins)
        embs_by_file.append(embs)
        total += len(x) / SR

    if not embs_by_file:
        print("nothing to cluster", file=sys.stderr)
        return 3

    embs = np.concatenate(embs_by_file, axis=0)
    print(f"clustering {len(embs)} windows over {total/60:.1f} min of audio ...", flush=True)
    labels, n, sil = cluster(embs, k)
    keep = purity_filter(embs, labels)
    print(f"  k={n} silhouette={sil:.3f} kept {int(keep.sum())}/{len(labels)} windows", flush=True)

    cents: dict[int, np.ndarray] = {}
    for lab in np.unique(labels[keep]):
        c = embs[keep & (labels == lab)].mean(axis=0)
        cents[int(lab)] = c / max(np.linalg.norm(c), 1e-8)
    zero = np.zeros(embs.shape[1])
    sims = np.array([float(embs[i] @ cents.get(int(labels[i]), zero)) for i in range(len(labels))])

    # per-file slices of the global arrays
    slices, off = [], 0
    for e in embs_by_file:
        slices.append(slice(off, off + len(e)))
        off += len(e)

    stats: dict[int, dict] = {}
    for lab in sorted(cents):
        m = keep & (labels == lab)
        if m.sum() < 4:
            continue
        f0s = []
        for fi, _ in enumerate(audios):
            idx = np.flatnonzero((labels[slices[fi]] == lab) & keep[slices[fi]])
            if idx.size == 0:
                continue
            step = max(1, idx.size // 12)
            for j in idx[::step][:12]:
                s = wins_by_file[fi][int(j)][0]
                f0s.append(f0_median(audios[fi][int(s * SR):int(s * SR) + int(1.2 * SR)]))
        f0s = [v for v in f0s if v > 0]
        stats[lab] = {
            "windows": int(m.sum()),
            "seconds": round(float(m.sum()) * args.window * 0.66, 1),
            "purity": round(float(np.mean(sims[m])), 3),
            "p10_purity": round(float(np.percentile(sims[m], 10)), 3),
            "f0": round(float(np.median(f0s)), 1) if f0s else 0.0,
        }

    if not stats:
        print("no usable speakers", file=sys.stderr)
        return 4

    order = sorted(stats, key=lambda lab: stats[lab]["f0"])[::-1]   # high pitch first
    rank = {lab: i + 1 for i, lab in enumerate(order)}

    # local-time utterances per file, grouped by global cluster
    by_lab: dict[int, list[dict]] = {lab: [] for lab in order}
    for fi in range(len(audios)):
        sl = slices[fi]
        for u in utterances(wins_by_file[fi], labels[sl], sims[sl], args.hop):
            if u["label"] in by_lab:
                u["file"] = fi
                by_lab[u["label"]].append(u)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": [str(p) for p in paths],
        "analysis_sr": SR, "output_sr": OUT_SR,
        "clusters": n, "silhouette": round(sil, 3),
        "window_s": args.window, "hop_s": args.hop,
        "speakers": [],
    }

    for lab in order:
        u_all = by_lab.get(lab, [])
        if not u_all:
            continue
        st = stats[lab]
        spk = f"spk{rank[lab]}"
        sdir = outdir / spk
        sdir.mkdir(parents=True, exist_ok=True)
        clips = pick_clips(u_all, lab, args.min_clip, args.max_clip, args.max_clips)
        written = []
        for j, u in enumerate(clips, 1):
            x = audios[u["file"]][int(u["start"] * SR):int(u["end"] * SR)]
            x = trim_edges(resample(x, SR, OUT_SR))
            if x.size < int(0.8 * OUT_SR):
                continue
            ms = save_wav(sdir / f"clip_{j:02d}.wav", x)
            written.append({"file": f"{spk}/clip_{j:02d}.wav", "ms": ms,
                            "score": round(u["score"], 3),
                            "sim": round(float(u["sim"]), 3),
                            "source": str(paths[u["file"]]),
                            "start": round(float(u["start"]), 2),
                            "end": round(float(u["end"]), 2)})

        # Clone reference. Chatterbox reads ~10 s of it (6 s for the T3
        # encoder, 10 s for S3Gen), so the target is 10-12 s of one
        # uninterrupted, uncontaminated utterance.
        chunks, span = [], 0.0
        ref_mode = args.reference_mode
        chosen = (contiguous_reference(u_all, lab, args.reference_sec)
                  if ref_mode == "contiguous" else None)
        if chosen is not None:
            u, take = chosen
            x = audios[u["file"]][int(u["start"] * SR):int((u["start"] + take) * SR)]
            piece = trim_edges(resample(x, SR, OUT_SR))
            if piece.size >= int(5.5 * OUT_SR):
                save_wav(sdir / "reference.wav", piece[: int(args.reference_sec * OUT_SR)])
                chunks = [piece]
                span = len(piece) / OUT_SR
        if not chunks:
            # Fall back to pooling the cleanest clips until the 5 s minimum.
            ref_mode = "stitched"
            pool = sorted(u_all, key=lambda u: u["sim"] + 0.01 * min(u["dur"], 8.0),
                          reverse=True)
            for u in pool:
                if span >= args.reference_sec:
                    break
                d = min(u["end"] - u["start"], 6.0)
                if d < 1.2:
                    continue
                x = audios[u["file"]][int(u["start"] * SR):int((u["start"] + d) * SR)]
                piece = trim_edges(resample(x, SR, OUT_SR))
                if piece.size < int(1.0 * OUT_SR):
                    continue
                chunks.append(piece)
                span += len(piece) / OUT_SR
            if chunks:
                gap = np.zeros(int(0.09 * OUT_SR), dtype=np.float32)
                ref = np.concatenate([np.concatenate([c, gap]) for c in chunks])
                save_wav(sdir / "reference.wav", ref[: int(args.reference_sec * OUT_SR)])

        ds, span = [], 0.0
        for u in sorted(u_all, key=lambda u: u["sim"], reverse=True):
            if u["dur"] < args.min_clip:
                continue
            d = min(u["end"] - u["start"], 10.0)
            if span + d > 120:
                break
            x = audios[u["file"]][int(u["start"] * SR):int((u["start"] + d) * SR)]
            ds.append(trim_edges(resample(x, SR, OUT_SR)))
            span += d
        if ds:
            gap = np.zeros(int(0.15 * OUT_SR), dtype=np.float32)
            save_wav(sdir / "dataset.wav",
                     np.concatenate([np.concatenate([c, gap]) for c in ds]))

        ref_sec = round(sum(len(c) / OUT_SR for c in chunks), 1)
        cloneable = ref_sec >= 5.5
        entry = {"id": spk, "label": spk, **st,
                 "reference": f"{spk}/reference.wav",
                 "dataset": f"{spk}/dataset.wav",
                 "reference_sec": ref_sec,
                 "reference_mode": ref_mode,
                 "cloneable": cloneable,
                 "clips": written}
        manifest["speakers"].append(entry)
        print(f"  {spk}: f0={st['f0']}Hz purity={st['purity']} "
              f"speech~{st['seconds']}s clips={len(written)} ref={entry['reference_sec']}s "
              f"dataset={round(span,1)}s" + ("" if cloneable else "  (too short to clone)"))

    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nwrote {len(manifest['speakers'])} speakers to {outdir}/manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
