#!/usr/bin/env python3
"""Shrink the raw episode archive, losslessly, before it goes to cheap storage.

`feed_dl.py` writes 24 kHz mono PCM16 WAV: 48 kB/s, ~280 MB for a 97-minute
episode, ~108 GB for the whole 388-episode feed. FLAC halves that with no
quality loss and SoundFile reads it directly, so the rest of the pipeline
(`sort_hosts.py --waveform 'data/waveform/*.flac'`) keeps working unchanged.

    # convert, verify the duration, delete the WAV
    .venv/bin/python tools/archive_raw.py --dir data/waveform --jobs 2

    # keep the WAV too (e.g. while still experimenting)
    .venv/bin/python tools/archive_raw.py --dir data/waveform --keep

    # re-check every archived file against the manifest
    .venv/bin/python tools/archive_raw.py --dir data/waveform --verify

`--codec opus --bitrate 64k` gets a 97-minute episode to ~46 MB (whole feed
~18 GB) if you would rather trade a little transparency for space; FLAC is the
default because it costs almost nothing more and re-cutting clips from it is
exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf

SR = 24000


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def encode(src: Path, dst: Path, codec: str, bitrate: str, force: bool) -> dict:
    if dst.exists() and not force:
        a = sf.info(str(src)).duration
        b = sf.info(str(dst)).duration
        if abs(a - b) <= 0.5:
            return {"stem": src.stem, "file": dst.name, "codec": codec,
                    "seconds": round(b, 2), "bytes": dst.stat().st_size,
                    "sha256": sha256_file(dst), "skipped": True}
    tmp = dst.with_suffix(dst.suffix + ".part")
    if codec == "flac":
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
               "-c:a", "flac", "-compression_level", "8",
               "-ac", "1", "-ar", str(SR), "-f", "flac", str(tmp)]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
               "-c:a", "libopus", "-b:a", bitrate, "-vbr", "on",
               "-ac", "1", "-ar", str(SR), "-f", "opus", str(tmp)]
    subprocess.run(cmd, check=True)
    a = sf.info(str(src)).duration
    b = sf.info(str(tmp)).duration
    if abs(a - b) > 0.5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"duration changed {a:.1f}s -> {b:.1f}s")
    tmp.replace(dst)
    return {"stem": src.stem, "file": dst.name, "codec": codec,
            "seconds": round(b, 2), "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/waveform")
    ap.add_argument("--codec", default="flac", choices=("flac", "opus"))
    ap.add_argument("--bitrate", default="64k", help="opus only")
    ap.add_argument("--keep", action="store_true", help="keep the source WAV")
    ap.add_argument("--force", action="store_true", help="re-encode existing archives")
    ap.add_argument("--verify", action="store_true", help="only check the manifest")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    root = Path(args.dir)
    if not root.exists():
        raise SystemExit(f"no such dir: {root}")
    manifest_path = root / "raw_manifest.json"

    if args.verify:
        man = json.loads(manifest_path.read_text())
        bad = 0
        for e in man["files"]:
            p = root / e["file"]
            if not p.exists():
                print(f"missing {e['file']}")
                bad += 1
            elif sha256_file(p) != e["sha256"]:
                print(f"corrupt {e['file']}")
                bad += 1
            elif abs(sf.info(str(p)).duration - e["seconds"]) > 0.5:
                print(f"duration drift {e['file']}")
                bad += 1
        total = sum(e["bytes"] for e in man["files"])
        print(f"{len(man['files'])} files, {total/1e9:.2f} GB, {bad} bad")
        return 1 if bad else 0

    wavs = sorted(root.glob("*.wav"))
    if not wavs:
        print("no WAVs to archive", file=sys.stderr)
        return 2
    ext = ".flac" if args.codec == "flac" else ".opus"

    def work(src: Path) -> dict:
        return encode(src, src.with_suffix(ext), args.codec, args.bitrate, args.force)

    done: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for i, e in enumerate(pool.map(work, wavs), 1):
            done.append(e)
            print(f"  [{i}/{len(wavs)}] {e['file']}  {e['bytes']/1e6:6.1f} MB"
                  + ("  (kept)" if e.get("skipped") else ""), flush=True)

    # merge with what is already archived (re-runs only see new WAVs)
    by_stem = {}
    if manifest_path.exists():
        for e in json.loads(manifest_path.read_text()).get("files", []):
            if (root / e["file"]).exists():
                by_stem[e["stem"]] = e
    for e in done:
        by_stem[e["stem"]] = e
    files = sorted(by_stem.values(), key=lambda e: e["stem"])
    total = sum(e["bytes"] for e in files)
    manifest = {
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "codec": args.codec,
        "bitrate": args.bitrate if args.codec == "opus" else None,
        "sample_rate": SR,
        "channels": 1,
        "files": files,
        "count": len(files),
        "bytes": total,
        "note": "source WAVs are re-downloadable from the public feed; this is the archive copy",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.keep:
        for src in wavs:
            src.unlink(missing_ok=True)
    print(f"\n{len(files)} files, {total/1e9:.2f} GB, manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
