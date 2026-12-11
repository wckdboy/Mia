#!/usr/bin/env python3
"""Rebuild the corpus from the feed's original masters, at 44.1 kHz.

`data/waveform` is a 24 kHz mono archive: fine for diarizing and for a 24 kHz
vocoder, but it throws away everything above 12 kHz, which is most of what makes
a podcast sound like a podcast rather than a phone call. The feed serves the
original 160 kbps / 44.1 kHz stereo file, so every clip can be re-cut from the
source at full bandwidth using the timestamps and transcripts already measured.

    .venv/bin/python tools/hifi.py fetch          # download the masters we need
    .venv/bin/python tools/hifi.py cut            # re-cut clean_fixed at 44.1k
    .venv/bin/python tools/hifi.py refs            # rebuild reference clips
    .venv/bin/python tools/hifi.py pack --per-host 30   # training tarball

Everything lands under `data/hifi/`, which is on the cheap SSD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parent.parent
HIFI = ROOT / "data/hifi"
SR = 44100


def slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:60] or "episode"


def archived() -> dict[str, str]:
    """archive filename -> episode title, from the 24 kHz archive names."""
    out = {}
    for p in sorted((ROOT / "data/waveform").glob("*.flac")):
        stem = p.stem
        date, _, rest = stem.partition("_")
        out[stem] = (date, rest)
    return out


def feed_items() -> list[dict]:
    root = ET.parse(ROOT / "data/waveform/feed.xml").getroot()
    out = []
    for it in root.find("channel").findall("item"):
        enc = it.find("enclosure")
        if enc is None:
            continue
        out.append({"title": (it.findtext("title") or "").strip(),
                    "date": (it.findtext("pubDate") or "")[:16],
                    "url": enc.get("url")})
    return out


def match() -> dict[str, dict]:
    """archive stem -> feed item, by date prefix and slugged title."""
    want = archived()
    items = feed_items()
    by_slug = {}
    for it in items:
        by_slug.setdefault(slug(it["title"]), []).append(it)
    got, missing = {}, []
    for stem, (date, rest) in want.items():
        hits = [it for it in by_slug.get(rest, [])]
        if len(hits) == 1:
            got[stem] = hits[0]
        else:
            missing.append((stem, len(hits)))
    return {"got": got, "missing": missing}


def _env(x: np.ndarray, sr: int) -> np.ndarray:
    """10 ms RMS envelope, 100 frames per second, whatever the sample rate."""
    hop = max(1, sr // 100)
    n = len(x) // hop
    return np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1))


def _norm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-9)


def align(master: np.ndarray, ref: np.ndarray, t: float, prior: float,
          search: float = 70.0, ref_sr: int = 24000) -> tuple[float, float]:
    """Where does the archive's second `t` sit in the 44.1 kHz master?"""
    hop = SR // 100
    a = _norm(_env(ref, ref_sr))
    lo = max(0, int((t + prior - search) * 100))
    hi = min(len(master) // hop - len(a), int((t + prior + search) * 100))
    if hi <= lo:
        return prior, 0.0
    b = master[lo * hop:(hi + len(a)) * hop]
    c = np.correlate(_norm(_env(b, SR)), a, mode="valid")
    k = int(np.argmax(c))
    return (lo + k) / 100 - t, float(c[k] / len(a))


def episode_map(arch: np.ndarray, master: np.ndarray,
                chunk: float = 60.0) -> list[tuple[float, float, float]]:
    """Piecewise offset from archive time to master time, one entry per chunk.

    The feed re-inserts ads on every download, so the master is not a fixed
    time shift from the archive: it jumps by the length of each inserted ad.
    A global search per 60 s chunk finds every jump, including big ones that
    sequential tracking loses.
    """
    a, b = _env(arch, 24000), _env(master, SR)
    out = []
    n = int(chunk * 100)
    for start in range(0, max(1, len(a) - n // 2), n):
        seg = a[start:min(start + n, len(a))]
        if len(seg) < 400:
            break
        c = np.correlate(_norm(b), _norm(seg), mode="valid")
        k = int(np.argmax(c))
        out.append((start / 100, k / 100 - start / 100, float(c[k] / len(seg))))
    return out


def offset_at(mp: list[tuple[float, float, float]], t: float) -> tuple[float, float]:
    near = [x for x in mp if abs(x[0] - t) <= 90 and x[2] > 0.35]
    if not near:
        near = [x for x in mp if x[2] > 0.35] or mp
    return min(near, key=lambda x: abs(x[0] - t))[1:]


def load_master(stem: str) -> np.ndarray:
    """Decode a feed master once, at 44.1 kHz mono."""
    d = pathlib.Path(tempfile.mkdtemp(dir=str(HIFI)))
    w = d / "m.wav"
    decode(HIFI / "src" / f"{stem}.mp3", w)
    y, _ = sf.read(str(w), dtype="float32")
    w.unlink()
    d.rmdir()
    return np.asarray(y, np.float32).reshape(-1)


def load_archive(stem: str) -> np.ndarray:
    y, _ = sf.read(str(ROOT / "data/waveform" / f"{stem}.flac"), dtype="float32")
    return np.asarray(y, np.float32).reshape(-1)


def cmd_fetch(args) -> int:
    m = match()
    print(f"matched {len(m['got'])} of {len(m['got']) + len(m['missing'])} archived episodes")
    for stem, n in m["missing"]:
        print(f"  no feed match ({n}): {stem}")
    src = HIFI / "src"
    src.mkdir(parents=True, exist_ok=True)
    todo = []
    for stem, it in sorted(m["got"].items()):
        dst = src / f"{stem}.mp3"
        if dst.exists() and dst.stat().st_size > 1_000_000 and not args.force:
            continue
        todo.append((stem, it, dst))
    print(f"downloading {len(todo)} masters")
    for i, (stem, it, dst) in enumerate(todo, 1):
        tmp = dst.with_suffix(".part")
        r = subprocess.run(["curl", "-sL", "--fail", "-o", str(tmp), it["url"]])
        if r.returncode != 0:
            print(f"  FAIL {stem}")
            continue
        tmp.replace(dst)
        mb = dst.stat().st_size / 1e6
        print(f"  {i:3d}/{len(todo)} {stem[:44]:46} {mb:5.0f} MB", flush=True)
    return 0


def decode(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp = dst.with_suffix(".part.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
                    "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le",
                    str(tmp)], check=True)
    tmp.replace(dst)


def rows() -> list[dict]:
    p = ROOT / "data/dataset/clean_fixed.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def cmd_cut(args) -> int:
    m = match()["got"]
    data = rows()
    by_ep: dict[str, list[dict]] = {}
    for r in data:
        if r["speaker"] not in ("Marques", "Andrew", "David", "Ellis", "Adam"):
            continue
        if not (1.2 <= r["duration_s"] <= 20.0):
            continue
        if (r.get("quality") or 0) < args.min_quality:
            continue
        stem = pathlib.Path(r["source_episode"]).stem
        by_ep.setdefault(stem, []).append(r)

    out_root = HIFI / "clips"
    manifest = HIFI / "manifest.jsonl"
    done = skipped = 0
    with open(manifest, "w") as mf:
        for stem, items in sorted(by_ep.items()):
            mp3 = HIFI / "src" / f"{stem}.mp3"
            if not mp3.exists():
                print(f"  missing master: {stem}")
                continue
            items.sort(key=lambda r: r["source_start_s"])
            master = load_master(stem)
            arch = load_archive(stem)
            emap = episode_map(arch, master)
            del arch
            prior = 0.0
            kept = 0
            for r in items:
                t = r["source_start_s"]
                dur = r["source_end_s"] - t
                a24 = int(t * 24000)
                ref, _ = sf.read(str(ROOT / "data/waveform" / f"{stem}.flac"),
                                  dtype="float32", start=a24, frames=int(dur * 24000))
                base, _ = offset_at(emap, t)
                delta, corr = align(master, ref.reshape(-1), t, base, search=8.0)
                if corr < 0.45:
                    delta, corr = align(master, ref.reshape(-1), t, base, search=40.0)
                if corr < 0.4:
                    skipped += 1
                    continue
                prior = delta
                a = int(max(0, t + delta) * SR)
                b = int(min(len(master) / SR, t + delta + dur) * SR)
                if b - a < int(0.6 * SR):
                    skipped += 1
                    continue
                seg = master[a:b]
                peak = float(np.max(np.abs(seg))) or 1.0
                seg = seg * (0.89 / max(peak, 0.89))
                key = hashlib.blake2s(
                    f"{stem}:{t:.2f}".encode(), digest_size=6).hexdigest()
                d = out_root / r["speaker"]
                d.mkdir(parents=True, exist_ok=True)
                p = d / f"{key}.wav"
                sf.write(str(p), seg, SR, subtype="PCM_16")
                (d / f"{key}.lab").write_text(r["text"].strip() + "\n")
                mf.write(json.dumps({
                    "audio": str(p.relative_to(HIFI)), "speaker": r["speaker"],
                    "text": r["text"], "duration_s": round(len(seg) / SR, 2),
                    "quality": r.get("quality"), "source_episode": stem,
                    "source_start_s": t, "delta_s": round(delta, 2),
                    "corr": round(corr, 3),
                }) + "\n")
                done += 1
                kept += 1
            print(f"  {stem[:44]:46} {kept:4d} clips", flush=True)
            del master
    print(f"{done} clips -> {out_root} ({skipped} skipped on a failed align)")
    return 0


def cmd_refs(args) -> int:
    m = match()["got"]
    reg = json.loads((ROOT / "data/refs/refs.json").read_text())
    chosen = json.loads((ROOT / "data/refs/chosen.json").read_text())
    out_root = HIFI / "refs"
    chosen_out = {}
    for name, items in reg.items():
        tag = chosen.get(name) or "refa"
        idx = 0 if tag == "refa" else 1
        it = items[min(idx, len(items) - 1)]
        stem = pathlib.Path(it["episode"]).stem
        if stem not in m:
            print(f"  {name}: no master for {stem}")
            continue
        ref, _ = sf.read(str(ROOT / "data/refs" / name.lower() / f"{tag}.wav"),
                         dtype="float32")
        master = load_master(stem)
        delta, corr = align(master, ref.reshape(-1), it["start"], 0.0, search=200.0)
        a = int(max(0, it["start"] + delta) * SR)
        b = int(min(len(master) / SR, it["end"] + delta) * SR)
        seg = master[a:b]
        d = out_root / name.lower()
        d.mkdir(parents=True, exist_ok=True)
        sf.write(str(d / f"{tag}.wav"), seg, SR, subtype="PCM_16")
        (d / f"{tag}.txt").write_text(it["text"].strip() + "\n")
        chosen_out[name] = tag
        print(f"  {name:8} {tag:4} {len(seg) / SR:5.1f}s delta={delta:+6.1f} "
              f"corr={corr:.2f} from {stem[:32]}")
        del master
    (HIFI / "chosen.json").write_text(json.dumps(chosen_out, indent=1) + "\n")
    return 0


def cmd_pack(args) -> int:
    """Take the best N minutes per host and write a tarball for the GPU box."""
    data = [json.loads(l) for l in (HIFI / "manifest.jsonl").read_text().splitlines()
            if l.strip()]
    out = HIFI / "train"
    out.mkdir(parents=True, exist_ok=True)
    keep = []
    for name in ("Marques", "Andrew", "David", "Ellis", "Adam"):
        pool = [r for r in data if r["speaker"] == name]
        pool.sort(key=lambda r: (-(r.get("quality") or 0), -r["duration_s"]))
        total, picked = 0.0, []
        for r in pool:
            if total >= args.per_host * 60:
                break
            picked.append(r)
            total += r["duration_s"]
        keep += picked
        print(f"  {name:8} {len(picked):4d} clips {total / 60:5.1f} min")
    d = out / "clips"
    for r in keep:
        src = HIFI / r["audio"]
        dst = d / r["speaker"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        lab = src.with_suffix(".lab")
        (dst.parent / (src.stem + ".lab")).write_text(lab.read_text())
    tar = HIFI / "train.tar.gz"
    subprocess.run(["tar", "-czf", str(tar), "-C", str(out), "clips"], check=True)
    mb = tar.stat().st_size / 1e6
    print(f"{tar} {mb:.0f} MB, {len(keep)} clips")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--force", action="store_true")
    c = sub.add_parser("cut"); c.add_argument("--min-quality", type=float, default=0.75)
    sub.add_parser("refs")
    p = sub.add_parser("pack"); p.add_argument("--per-host", type=float, default=30.0)
    a = ap.parse_args()
    HIFI.mkdir(parents=True, exist_ok=True)
    return {"fetch": cmd_fetch, "cut": cmd_cut, "refs": cmd_refs, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
