#!/usr/bin/env bash
# Keep the corpus and training runs on cheap object storage.
#
#   tools/sync_dataset.sh push            # data/packed -> $REMOTE/$PREFIX
#   tools/sync_dataset.sh pull            # $REMOTE/$PREFIX -> data/packed
#   tools/sync_dataset.sh check           # hashes only, no transfer
#   tools/sync_dataset.sh push-run runs/2026-12-11
#
# Setup, once:   rclone config        # create a remote named "r2" or "b2"
#                export REMOTE=r2:mia-data
#                export PREFIX=dataset/2026-12-10
#
# The corpus is <300 MB today, so a full pull is seconds. Checkpoints are the
# only thing that grows; push them every N steps on a preemptible GPU.
set -euo pipefail

ACTION="${1:-push}"
SRC_DIR="${2:-data/packed}"
REMOTE="${REMOTE:-r2:mia-data}"
PREFIX="${PREFIX:-dataset/current}"
DEST="$REMOTE/$PREFIX"

if ! command -v rclone >/dev/null 2>&1; then
  echo "rclone not found.  brew install rclone   (or: curl https://rclone.org/install.sh | sudo bash)" >&2
  echo "alternatives: s5cmd (S3-compatible), aws s3 sync" >&2
  exit 127
fi

case "$ACTION" in
  push)
    test -f "$SRC_DIR/manifest.json" || { echo "no manifest in $SRC_DIR" >&2; exit 2; }
    rclone copy "$SRC_DIR" "$DEST" --checksum --progress --transfers 8
    # the manifest goes last, so a half-finished upload is never "current"
    rclone copyto "$SRC_DIR/manifest.json" "$DEST/manifest.json" --checksum
    echo "pushed $(du -sh "$SRC_DIR" | cut -f1) to $DEST"
    ;;
  pull)
    mkdir -p "$SRC_DIR"
    rclone copy "$DEST" "$SRC_DIR" --checksum --progress
    .venv/bin/python tools/pack_dataset.py --verify "$SRC_DIR"
    ;;
  check)
    rclone check "$SRC_DIR" "$DEST" --checksum --one-way
    ;;
  push-run)
    test -d "$SRC_DIR" || { echo "no run dir $SRC_DIR" >&2; exit 2; }
    name="$(basename "$SRC_DIR")"
    rclone copy "$SRC_DIR" "$REMOTE/runs/$name" --checksum --progress \
      --exclude "*.pt.tmp" --exclude "events.out.tfevents.*"
    echo "pushed run to $REMOTE/runs/$name"
    ;;
  *)
    echo "usage: $0 {push|pull|check|push-run} [dir]" >&2
    exit 2
    ;;
esac
