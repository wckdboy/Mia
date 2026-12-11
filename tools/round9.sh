#!/usr/bin/env bash
# Round nine: render a local pool, pick against the hosts, mix. No GPU.
#
#   tools/round9.sh /tmp/pool-r9 /tmp/gk-r9
#
# Everything here runs on the Mac. The first render is ~16 minutes (three
# Chatterbox takes and two Drama 3 takes per turn); re-picking and re-mixing
# after that is under a minute, because features and anchors are cached.
set -euo pipefail

POOL=${1:?usage: round9.sh <pool-dir> <work-dir>}
WK=${2:?usage: round9.sh <pool-dir> <work-dir>}
cd "$(dirname "$0")/.."

PY=.venv/bin/python

# The pool is flat: <pool>/NNN-cbK.wav, NNN-d3K.wav. Round-eight GPU takes
# belong in it too; the picker treats them as one more engine.
[ -d "$POOL" ] || mkdir -p "$POOL"
$PY tools/localpool.py --episode data/hifi/episode.json --out "$POOL" \
    --cb 3 --d3 2

# Targets are the hosts' own register/range/dwell/fall/move, measured with the
# same estimator flowcheck uses on the finished mix. Cached in JSON.
[ -f /tmp/targets-flow.json ] || \
    $PY tools/pickpro.py --measure-corpus --targets /tmp/targets-flow.json

rm -rf "$WK"
$PY tools/pickpro.py --pool "$POOL" --episode data/hifi/episode.json \
    --targets /tmp/targets-flow.json --out "$WK" \
    --cache /tmp/pickpro-cache-flow --w-reg 1.4 --w-fall 1.6 --id-floor 0.04

$PY tools/atmos.py harvest

$PY tools/perline.py mix --episode data/hifi/episode.json --cache "$WK" \
    --out "$WK/direct.m4a" --sr 44100 --tempo 0.8 --gap-scale 0.8 \
    --backchannels 0.5 --breaths 0.35 --pad-to 283 \
    --hshelf=-3.5:6500 \
    --shelf Marques:2:250 --shelf Andrew:2:250 --shelf David:2:250 \
    --shelf Ellis:-4:100 --shelf Ellis:2:250 --shelf Adam:2:250

ffmpeg -y -v error -i "$WK/direct.m4a" -ac 1 -ar 24000 "$WK/direct.wav"
$PY tools/flowcheck.py --renders "$WK" --plan "$WK/plan.json" \
    --audio "$WK/direct.wav" --band 4-9
$PY tools/measure.py --audio "$WK/direct.wav" --dir "$WK" \
    --episode data/hifi/episode.json --corpus data/dataset/clean_fixed.jsonl

$PY tools/voicecheck.py --audio "$WK/direct.wav" --dir "$WK" \
    --episode data/hifi/episode.json --out "$WK/voice-check.m4a"
ffmpeg -y -v error -ss 77 -t 72 -i "$WK/direct.m4a" -c:a aac -b:a 128k \
    "$WK/excerpt-70s.m4a"
