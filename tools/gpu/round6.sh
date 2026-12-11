#!/usr/bin/env bash
# Round six: pick from the multi-reference render, mix, measure, rebuild checks.
#
#   tools/gpu/round6.sh /tmp/gk-dl6 /tmp/gk-r6
#
# The render dir holds one directory per host, `<Host>-200-r3`, written by
# tasks/mia-s2-render-retry.yaml. Everything after this runs locally and free.
set -euo pipefail

DL=${1:?usage: round6.sh <hf-download-dir> <work-dir>}
WK=${2:?usage: round6.sh <hf-download-dir> <work-dir>}
cd "$(dirname "$0")/../.."

PY=.venv/bin/python
TAG=200-r3

rm -rf "$WK"
# gk pull writes under <dir>/outputs; the HF layout is <dir>/renders.
ROOT=$DL
[ -d "$DL/renders" ] || ROOT=$DL/outputs
$PY tools/pick.py --root "$ROOT" --pick "$TAG" \
    --episode data/hifi/episode.json --cache "$WK"

# Ambience: 45 s of real room tone and 70 real interjections, cut from the
# source episodes. Free, local, and required for the pauses to sit at the real
# depth (38 dB under speech). Without it the mix falls back to pink noise.
$PY tools/atmos.py harvest

# 8 s of room after the last line, not 23: the plan lands at ~277 s, so a
# 300 s pad would put a quarter-minute of fan noise on the end of the file.
#
# The shelves are the shipped timbre trim (round seven, see the report): the
# clone is 3-8 dB hot above 6 kHz and 4-6 dB shy at 120-250 Hz against the
# hosts' own recordings, and Ellis is boomy below 100 Hz. They are measured,
# not tuned by ear. Omit them to hear the untrimmed pipeline.
$PY tools/perline.py mix --episode data/hifi/episode.json --cache "$WK" \
    --out "$WK/direct.m4a" --sr 44100 --tempo 0.8 --gap-scale 0.8 \
    --backchannels 0.5 --breaths 0.35 --pad-to 283 \
    --hshelf=-3.5:6500 \
    --shelf Marques:2:250 --shelf Andrew:2:250 --shelf David:2:250 \
    --shelf Ellis:-4:100 --shelf Ellis:2:250 --shelf Adam:2:250

$PY tools/flowcheck.py --renders "$WK" --plan "$WK/plan.json" \
    --audio "$WK/direct.m4a"
$PY tools/turncheck.py --root "$(dirname "$WK")" \
    --dirs "$(basename "$WK")" --pattern "{dir}/{i:03d}-drama.wav" \
    --episode data/hifi/episode.json 2>/dev/null | tail -8
