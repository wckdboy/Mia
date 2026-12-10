#!/usr/bin/env python3
"""Download Waveform episodes from the podcast feed as 24 kHz mono WAV.

Much faster and cleaner than ripping YouTube: the feed serves the original
128 kbps master, so a two-hour episode lands in a few seconds.

    python tools/feed_dl.py                          # 2 newest episodes
    python tools/feed_dl.py --limit 5
    python tools/feed_dl.py --match "Muse Charm"     # by title substring
    python tools/feed_dl.py --sections 3:00-33:00    # only a slice
    python tools/feed_dl.py --list                   # show, do not download

Already-downloaded episodes are skipped via `<out>/.archive.txt`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
import soundfile as sf

FEED = "https://feeds.megaphone.fm/STU4418364045"


def parse_dur(text: str | None) -> float:
    if not text:
        return 0.0
    if text.isdigit():
        return float(text)
    parts = [p for p in text.split(":") if p.strip()]
    secs = 0.0
    for p in parts:
        secs = secs * 60 + float(p)
    return secs


def load_feed(out: Path, refresh: bool = False) -> ET.Element:
    cache = out / "feed.xml"
    if cache.exists() and not refresh and time.time() - cache.stat().st_mtime < 6 * 3600:
        return ET.parse(cache).getroot()
    out.mkdir(parents=True, exist_ok=True)
    r = httpx.get(FEED, follow_redirects=True, timeout=120)
    r.raise_for_status()
    cache.write_bytes(r.content)
    return ET.fromstring(r.content)


def items(root: ET.Element) -> list[dict]:
    out = []
    for it in root.find("channel").findall("item"):
        enc = it.find("enclosure")
        if enc is None or not enc.get("url"):
            continue
        try:
            when = parsedate_to_datetime(it.findtext("pubDate") or "")
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
        except Exception:  # noqa: BLE001
            when = None
        guid = (it.findtext("guid") or enc.get("url") or "")[:200]
        out.append({
            "title": (it.findtext("title") or "episode").strip(),
            "date": when.astimezone(timezone.utc).strftime("%Y-%m-%d") if when else "",
            "ts": when.timestamp() if when else 0.0,
            "url": enc.get("url"),
            "guid": guid,
            "duration": parse_dur(it.findtext("duration")),
        })
    out.sort(key=lambda x: x["ts"], reverse=True)
    return out


def slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return s[:60] or "episode"


def to_wav(src: Path, dst: Path, section: str = "", normalize: bool = True) -> float:
    args = ["ffmpeg", "-y", "-v", "error"]
    if section:
        a, _, b = section.partition("-")
        args += ["-ss", a.strip()]
        if b.strip():
            args += ["-t", str(max(0.0, parse_dur(b) - parse_dur(a)))]
    args += ["-i", str(src)]
    if normalize:
        args += ["-af", "loudnorm=I=-20:TP=-3:LRA=11"]
    # write atomically: a killed ffmpeg must not leave a short WAV that the
    # next run mistakes for a finished episode
    tmp = dst.with_name(dst.name + ".part")
    args += ["-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", str(tmp)]
    subprocess.run(args, check=True)
    tmp.replace(dst)
    return dst.stat().st_size / 48000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/waveform")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--match", default="", help="only titles containing this text")
    ap.add_argument("--from", dest="date_from", default="")
    ap.add_argument("--to", dest="date_to", default="")
    ap.add_argument("--sections", default="", help="e.g. 3:00-33:00")
    ap.add_argument("--refresh", action="store_true", help="ignore the cached feed")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-download archived episodes")
    args = ap.parse_args()

    out = Path(args.out)
    root = load_feed(out, args.refresh)
    all_items = items(root)

    picked = []
    for it in all_items:
        if args.match and args.match.lower() not in it["title"].lower():
            continue
        if args.date_from and it["date"] < args.date_from:
            continue
        if args.date_to and it["date"] > args.date_to:
            continue
        picked.append(it)
        if len(picked) >= args.limit:
            break

    if args.list or not picked:
        for it in picked or all_items[: args.limit]:
            print(f"{it['date']}  {it['duration']/60:5.0f} min  {it['title']}")
        return 0

    archive_path = out / ".archive.txt"
    done = set(archive_path.read_text().splitlines()) if archive_path.exists() else set()

    total = 0.0
    for it in picked:
        stem = f"{it['date']}_{slug(it['title'])}"
        dst = out / f"{stem}.wav"
        # an archived episode may be FLAC/Opus now; do not re-download it
        present = [p for p in (dst, dst.with_suffix(".flac"), dst.with_suffix(".opus"))
                   if p.exists()]
        if present and not args.force:
            why = "archived" if it["guid"] in done else "exists"
            print(f"skip ({why}): {dst.name}", flush=True)
            try:
                total += sf.info(str(present[0])).duration
            except Exception:  # noqa: BLE001
                total += present[0].stat().st_size / 48000
            continue
        (out / f"{stem}.wav.part").unlink(missing_ok=True)
        tmp = out / f"{stem}.mp3"
        t0 = time.time()
        with httpx.stream("GET", it["url"], follow_redirects=True, timeout=600) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        mb = tmp.stat().st_size / 1e6
        secs = to_wav(tmp, dst, args.sections, not args.no_normalize)
        tmp.unlink(missing_ok=True)
        (out / f"{stem}.info.json").write_text(json.dumps({
            "title": it["title"], "date": it["date"], "guid": it["guid"],
            "feed_duration": it["duration"], "wav_seconds": round(secs, 1),
            "sections": args.sections,
        }, indent=2) + "\n")
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open("a") as fh:
            fh.write(it["guid"] + "\n")
        done.add(it["guid"])
        total += secs
        print(f"{it['date']}  {mb:5.0f} MB -> {secs/60:5.1f} min wav  "
              f"({time.time()-t0:.1f}s)  {dst.name}", flush=True)

    print(f"\n{total/60:.1f} min of audio in {out}")
    print(f"next: .venv/bin/python tools/diarize.py \"{out}/*.wav\" --k 5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
