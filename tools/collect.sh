#!/usr/bin/env bash
# One batch of the collection loop: download -> archive -> corpus -> pack.
#
#   tools/collect.sh 40            # add the newest 40 episodes
#   PUSH=1 tools/collect.sh 40     # ... and upload the packed corpus
#   STYLE=decoder tools/collect.sh # (future) another show
#
# Run it as many times as you like: already-archived episodes are skipped, the
# raw archive stays lossless FLAC, and every rebuild keeps the episode-level
# train/val split. 40 episodes is ~10 GB of WAV peak, ~6.5 GB after FLAC.
set -euo pipefail

N="${1:-40}"
JOBS="${JOBS:-2}"
PY="${PY:-.venv/bin/python}"

echo "== 1/5 download $N episodes"
$PY tools/feed_dl.py --limit "$N" --no-normalize

echo "== 2/5 archive raw -> FLAC (lossless, verifies before deleting)"
$PY tools/archive_raw.py --dir data/waveform --jobs "$JOBS"

echo "== 3/5 diarize + name + cut clips (full episodes)"
$PY tools/sort_hosts.py --waveform 'data/waveform/*.flac,data/waveform/*.wav' \
    --limit 5400 --max-clips 0 --out data/hosts

echo "== 4/5 transcribe, measure, split"
$PY tools/build_dataset.py --speakers data/hosts --out data/dataset --force

echo "== 5/5 verify + pack"
$PY tools/verify_dataset.py --dataset data/dataset
$PY tools/pack_dataset.py --dataset data/dataset --out data/packed --flac --force

if [ "${PUSH:-0}" = "1" ]; then
  tools/sync_dataset.sh push
fi

du -sh data/waveform data/dataset data/packed
echo "done. $($PY -c 'import json;d=json.load(open("data/dataset/dataset.json"));print(sum(s["clips"] for s in d["speakers"]),"clips /",round(sum(s["minutes"] for s in d["speakers"])/60,1),"hours")')"
