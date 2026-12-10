#!/usr/bin/env bash
# The whole pipeline in one command: episodes -> separated voices -> clones -> cast.
#
#   ./tools/infinite.sh                          # 2 newest episodes from the feed
#   ./tools/infinite.sh --episodes 4 --k 5
#   ./tools/infinite.sh --names "Ellis,Adam,Andrew,David,Marques" \
#                       --episode "why local AI finally feels instant"
#
# Needs the Mia server running (./.venv/bin/python app/server.py --port 8899)
# for the cloning and cast steps. Downloads and diarization do not.
set -euo pipefail

cd "$(dirname "$0")/.."

EPISODES="${EPISODES:-2}"
K="${K:-5}"
SECTIONS="${SECTIONS:-}"
SOURCE="${SOURCE:-feed}"          # feed (fast, clean master) | youtube
MINUTES="${MINUTES:-30}"          # analysed speech per episode
OUT="${WAVEFORM_OUT:-data/waveform}"
SPEAKERS="${SPEAKERS:-data/speakers}"
CAST_ID="${CAST_ID:-infinite}"
NAMES="${NAMES:-}"
MAP="${MAP:-}"
TOPIC=""
STYLE="${STYLE:-waveform}"
SKIP_DL=0
SKIP_DIARIZE=0
IDENTIFY=1

PY="${PY:-.venv/bin/python}"
BASE="${MIA_BASE:-http://127.0.0.1:8899}"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --episodes N        how many episodes to fetch (default 2)
  --source feed|yt    podcast feed (default, fast) or YouTube
  --sections A-B      only this range per episode, e.g. 3:00-33:00
  --minutes N         minutes of speech analysed per episode (default 30)
  --k N               number of speakers (default 5, or auto)
  --names a,b,c       host names in measured-pitch order (highest first)
  --map spk1=X        explicit speaker -> name mapping
  --cast-id ID        cast id to save (default infinite)
  --episode TOPIC     render an episode right after cloning
  --style NAME        podcast style (default waveform)
  --skip-download     reuse existing wavs
  --skip-diarize      reuse existing data/speakers/manifest.json
  --no-identify       skip reading the hosts' self-introductions
  -h, --help          this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --episodes) EPISODES="${2:?}"; shift 2 ;;
    --source) SOURCE="${2:?}"; shift 2 ;;
    --sections) SECTIONS="${2:?}"; shift 2 ;;
    --minutes) MINUTES="${2:?}"; shift 2 ;;
    --k) K="${2:?}"; shift 2 ;;
    --names) NAMES="${2:?}"; shift 2 ;;
    --map) MAP="${2:?}"; shift 2 ;;
    --cast-id) CAST_ID="${2:?}"; shift 2 ;;
    --episode) TOPIC="${2:?}"; shift 2 ;;
    --style) STYLE="${2:?}"; shift 2 ;;
    --skip-download) SKIP_DL=1; shift ;;
    --skip-diarize) SKIP_DIARIZE=1; shift ;;
    --no-identify) IDENTIFY=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

if [ "$SKIP_DL" -eq 0 ]; then
  case "$SOURCE" in
    feed)
      step "1/5 downloading $EPISODES episode(s) from the podcast feed"
      DL=(--limit "$EPISODES" --out "$OUT")
      [ -n "$SECTIONS" ] && DL+=(--sections "$SECTIONS")
      "$PY" tools/feed_dl.py "${DL[@]}"
      ;;
    youtube|yt)
      step "1/5 downloading $EPISODES episode(s) with yt-dlp"
      DL=(--limit "$EPISODES" --out "$OUT")
      DL+=(--sections "${SECTIONS:-3:00-33:00}")
      ./tools/waveform_dl.sh "${DL[@]}"
      ;;
    *) die "--source must be feed or youtube" ;;
  esac
else
  step "1/5 download skipped"
fi

if [ "$SKIP_DIARIZE" -eq 0 ]; then
  step "2/5 separating voices (k=$K, ${MINUTES} min per episode)"
  "$PY" tools/diarize.py "$OUT"/*.wav --k "$K" \
    --skip "${SKIP:-60}" --limit "$((MINUTES * 60))" --out "$SPEAKERS"
else
  step "2/5 diarization skipped"
fi

if [ "$IDENTIFY" -eq 1 ] && [ -z "$MAP" ]; then
  step "3/5 naming clusters from the hosts' introductions"
  "$PY" tools/identify_hosts.py --speakers "$SPEAKERS" \
    --episodes "$OUT"/*.wav --write || true
else
  step "3/5 identification skipped"
fi

step "4/5 cloning voices and saving cast '$CAST_ID'"
ARGS=(--speakers "$SPEAKERS/manifest.json" --cast-id "$CAST_ID" --style "$STYLE" --base "$BASE")
[ -n "$NAMES" ] && ARGS+=(--names "$NAMES")
[ -n "$MAP" ] && ARGS+=(--map "$MAP")
[ -n "$TOPIC" ] && ARGS+=(--episode "$TOPIC")
"$PY" tools/infinite_cast.py "${ARGS[@]}"

step "5/5 done"
cat <<EOF
cast '$CAST_ID' is live in the studio. Make more episodes any time:

  curl -s -X POST $BASE/api/podcast -H 'Content-Type: application/json' \\
    -d '{"topic":"your topic","cast":"$CAST_ID"}' | $PY -m json.tool

or open $BASE and tap Podcast.
EOF
