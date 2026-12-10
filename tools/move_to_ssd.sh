#!/usr/bin/env bash
# Move the big, reconstructible parts of the project onto the external SSD.
#
#   tools/move_to_ssd.sh                 # use /Volumes/Anaut/mia
#   SSD=/Volumes/Other/mia tools/move_to_ssd.sh
#
# What moves: the FLAC episode archive, the packed shards, the big model
# weights and one unused Hugging Face cache. Everything is symlinked back, so
# every tool keeps using `data/waveform`, `models/...` unchanged.
#
# What stays on the internal disk: `data/dataset`, `data/hosts` (the labelled
# corpus, 5.5 GB) and the repo. They are precious and small; the rest is
# re-downloadable or re-packable.
#
# Copies, byte-compares, then removes the original. Safe to re-run: a path that
# is already a symlink is skipped, and a half-finished copy is resumed by rsync.
set -euo pipefail
cd "$(dirname "$0")/.."

SSD="${SSD:-/Volumes/Anaut/mia}"
mkdir -p "$SSD"/{waveform,packed,models,hf-cache,runs}
if ! touch "$SSD/.probe" 2>/dev/null; then
  echo "cannot write to $SSD (is the drive mounted?)" >&2
  exit 2
fi
rm -f "$SSD/.probe"

bytes() { find "$1" -type f -exec stat -f%z {} + 2>/dev/null | awk '{s+=$1}END{print s+0}'; }
files() { find "$1" -type f 2>/dev/null | wc -l | tr -d ' '; }

move() {  # move <src> <dst-dir>
  local src="$1" dst="$2"
  [ -e "$src" ] || { echo "  skip $src (missing)"; return; }
  if [ -L "$src" ]; then echo "  ok   $src -> $(readlink "$src")"; return; fi
  local name; name="$(basename "$src")"
  local target="$dst/$name"
  echo "  copy $src -> $target"
  rsync -a --no-perms --no-owner --no-group "$src/" "$target/"
  local a b fa fb
  a=$(bytes "$src"); b=$(bytes "$target")
  fa=$(files "$src"); fb=$(files "$target")
  if [ "$a" != "$b" ] || [ "$fa" != "$fb" ]; then
    echo "  size mismatch for $src ($a/$fa vs $b/$fb); keeping both" >&2
    return 1
  fi
  rm -rf "$src"
  ln -s "$target" "$src"
  echo "  done $src ($(numfmt --to=iec "$a" 2>/dev/null || echo "$a" B), $fa files)"
}

echo "== corpus -> $SSD"
move data/waveform "$SSD"
move data/packed "$SSD"

echo "== model weights -> $SSD"
for m in qwen3-30b-a3b-4bit medgemma-27b-text-it-4bit csm-1b \
         roest-v3-chatterbox-500m cohere-transcribe-2.0; do
  [ -d "models/$m" ] && move "models/$m" "$SSD/models"
done

# Hugging Face keeps the real bytes in hub/blobs and points every snapshot at
# them, so moving one model dir only moves symlinks. Move the blob store once
# and symlink it back; every model in the cache keeps working.
echo "== Hugging Face blob store -> $SSD"
hub="$HOME/.cache/huggingface/hub"
if [ -d "$hub/blobs" ] && [ ! -L "$hub/blobs" ]; then
  move "$hub/blobs" "$SSD/hf-cache"
fi

echo "== check"
df -h / | tail -1
du -shL data/waveform data/packed models 2>/dev/null || true
