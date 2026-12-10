#!/usr/bin/env python3
"""Pack a built dataset into WebDataset shards for training elsewhere.

`data/dataset/` is pleasant to inspect by hand but slow to move: 1,500 small
files, one directory per person, metadata in JSONL. For an H100 run you want
few large objects with stable names and a manifest you can checksum.

This writes `shard-00000.tar`, `shard-00001.tar`, ... where each sample is

    <id>.wav   <id>.txt   <id>.json

and a `manifest.json` with the sha256 and size of every shard, so the same
bytes can be copied to cheap storage and verified on the training node.

    .venv/bin/python tools/pack_dataset.py --dataset data/dataset --out data/packed
    .venv/bin/python tools/pack_dataset.py --verify data/packed

Loads straight into WebDataset:

    ds = wds.WebDataset("shard-{00000..00007}.tar").decode()

or by hand:

    import tarfile, io, soundfile as sf
    with tarfile.open("shard-00000.tar") as t:
        for m in t:
            if m.name.endswith(".wav"):
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()))
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def wav_bytes(path: Path, flac: bool) -> tuple[bytes, int]:
    """Return (encoded audio, sample rate). FLAC roughly halves PCM16 WAV."""
    if not flac:
        return path.read_bytes(), sf.info(str(path)).samplerate
    import io

    x, sr = sf.read(str(path), dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue(), sr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--out", default="data/packed")
    ap.add_argument("--shard-mb", type=float, default=256.0,
                    help="target uncompressed size per tar shard")
    ap.add_argument("--flac", action="store_true",
                    help="store FLAC instead of WAV (~50%% smaller, lossless)")
    ap.add_argument("--force", action="store_true", help="overwrite output")
    ap.add_argument("--verify", default="", metavar="DIR",
                    help="only check an existing packed dir against its manifest")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    def log(*a):
        if not args.quiet:
            print(*a, flush=True)

    if args.verify:
        root = Path(args.verify)
        man = json.loads((root / "manifest.json").read_text())
        bad = 0
        for s in man["shards"]:
            p = root / s["file"]
            if not p.exists():
                print(f"missing {s['file']}")
                bad += 1
                continue
            got = sha256_file(p)
            want = s["sha256"]
            if got != want:
                print(f"corrupt {s['file']}: {got[:12]} != {want[:12]}")
                bad += 1
        print(f"{len(man['shards'])} shards, {man['clips']} clips, "
              f"{man['minutes']} min, {bad} bad")
        return 1 if bad else 0

    src = Path(args.dataset)
    out = Path(args.out)
    rows = [json.loads(l) for l in (src / "all.jsonl").open()]
    if not rows:
        raise SystemExit(f"no rows in {src / 'all.jsonl'}")
    meta = json.loads((src / "dataset.json").read_text())
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force)")
        shutil.rmtree(out)
    (out / "references").mkdir(parents=True, exist_ok=True)

    # deterministic order: person, then id -> shards are reproducible
    rows.sort(key=lambda r: (r["speaker"], r["id"]))
    limit = int(args.shard_mb * 1e6)
    # size the encoded samples once so the shards come out balanced (a target
    # of "stop after 256 MB" strands a tiny last shard)
    sizes = [len(wav_bytes(src / r["audio"], args.flac)[0]) for r in rows]
    total_bytes = sum(sizes)
    n_shards = max(1, -(-total_bytes // limit))
    target = -(-total_bytes // n_shards)
    shards: list[dict] = []
    total = 0
    ti = 0
    tar: tarfile.TarFile | None = None
    cur: dict | None = None

    def add(t: tarfile.TarFile, name: str, data: bytes):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mtime = 0
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        import io

        t.addfile(info, io.BytesIO(data))

    def close_shard():
        nonlocal tar, cur, total, ti
        if tar is None or cur is None:
            return
        tar.close()
        path = out / cur["file"]
        cur["sha256"] = sha256_file(path)
        cur["bytes"] = path.stat().st_size
        cur["minutes"] = round(cur.pop("_secs") / 60, 2)
        shards.append(cur)
        log(f"  {cur['file']}  {cur['clips']:5d} clips  "
            f"{cur['bytes']/1e6:6.1f} MB  {cur['minutes']:6.1f} min")
        tar, cur = None, None
        ti += 1

    for r, size in zip(rows, sizes):
        audio = src / r["audio"]
        if not audio.exists():
            raise SystemExit(f"missing audio: {audio}")
        data, _sr = wav_bytes(audio, args.flac)
        # close once the shard has reached its share; every shard is then a
        # little over target and the last one is not a stub
        if tar is not None and total >= target:
            close_shard()
        if tar is None:
            name = f"shard-{ti:05d}.tar"
            tar = tarfile.open(out / name, "w")
            cur = {"file": name, "clips": 0, "_secs": 0.0}
            total = 0
        ext = ".flac" if args.flac else ".wav"
        add(tar, f"{r['id']}{ext}", data)
        add(tar, f"{r['id']}.txt",
            (r.get("text_tagged") or r.get("text") or "").encode())
        add(tar, f"{r['id']}.json", json.dumps(r, ensure_ascii=False).encode())
        cur["clips"] += 1
        cur["_secs"] += float(r.get("duration_s") or 0)
        total += len(data)
    close_shard()

    # per-speaker conditioning clips, outside the shards (they are not samples)
    refs = []
    for spk in meta["speakers"]:
        p = src / spk["name"] / "reference.wav"
        if p.exists():
            dst = out / "references" / p.name
            shutil.copyfile(p, dst)
            refs.append({"speaker": spk["name"], "file": f"references/{p.name}",
                         "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
    shutil.copyfile(src / "dataset.json", out / "dataset.json")
    shutil.copyfile(src / "verify.json", out / "verify.json")

    payload = sum(s["bytes"] for s in shards)
    manifest = {
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": str(src),
        "format": "webdataset",
        "audio": "flac" if args.flac else "wav",
        "sample_rate": meta["sample_rate"],
        "clips": sum(s["clips"] for s in shards),
        "minutes": round(sum(s["minutes"] for s in shards), 2),
        "shards": shards,
        "bytes": payload,
        "references": refs,
        "splits": meta.get("split"),
        "tagged_clips": sum(1 for r in rows if r.get("tags")),
        "note": "sample = <id>.wav + <id>.txt + <id>.json; txt is text_tagged, "
                "json carries tags/nonverbal and the split comes from row['split']",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "README.md").write_text(
        "# Packed training corpus\n\n"
        f"{manifest['clips']} clips / {manifest['minutes']} min in "
        f"{len(shards)} WebDataset shards ({payload/1e6:.0f} MB).\n\n"
        "Each sample is `<id>.wav` + `<id>.txt` + `<id>.json`; the JSON carries\n"
        "the transcript, pitch/pace measurements, speaker and `split`. `.txt` is\n"
        "the tagged transcript (`text_tagged`: `[laugh]`, `[sigh]`, `[breath]`,\n"
        "`[pause]`, `[filler]`), and the JSON keeps the timed `nonverbal` events.\n"
        "Validation splits by source episode, so it never leaks into training.\n\n"
        "```bash\n"
        "rclone copy data/packed r2:mia/dataset/packed --checksum --progress\n"
        "rclone check data/packed r2:mia/dataset/packed --checksum\n"
        "```\n\n"
        "Verify a copy anywhere with:\n\n"
        "```bash\n"
        ".venv/bin/python tools/pack_dataset.py --verify /path/to/packed\n"
        "```\n")
    log(f"\npacked {manifest['clips']} clips / {manifest['minutes']} min -> "
        f"{len(shards)} shards, {payload/1e6:.0f} MB")
    log(f"manifest: {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
