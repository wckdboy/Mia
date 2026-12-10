#!/usr/bin/env bash
# Download Waveform episodes as clean 24 kHz mono WAV, ready for diarization.
#
#   ./tools/waveform_dl.sh                       # 3 newest episodes
#   ./tools/waveform_dl.sh --limit 10            # 10 newest
#   ./tools/waveform_dl.sh --sections 3:00-28:00 # only a slice of each (fast)
#   ./tools/waveform_dl.sh --from 2025-01-01 --to 2025-06-01
#
# Downloads are archived, so re-running only fetches new episodes. Each episode
# also gets a .info.json (title, date, duration) used by the cast builder.
set -euo pipefail

CHANNEL="${WAVEFORM_CHANNEL:-https://www.youtube.com/@Waveform/videos}"
OUT="${WAVEFORM_OUT:-data/waveform}"
LIMIT=3
SECTIONS=""
FROM=""
TO=""
FRAGMENTS="${WAVEFORM_FRAGMENTS:-4}"
ARCHIVE="on"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --limit N            newest N episodes (default 3)
  --channel URL        channel/playlist URL (default @Waveform)
  --out DIR            output directory (default data/waveform)
  --sections A-B       download only this time range, e.g. 3:00-28:00
  --from YYYY-MM-DD    only episodes uploaded on/after this date
  --to YYYY-MM-DD      only episodes uploaded on/before this date
  --fragments N        concurrent download fragments (default 4)
  --no-archive         do not skip already downloaded episodes
  -h, --help           this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --limit) LIMIT="${2:?}"; shift 2 ;;
    --channel) CHANNEL="${2:?}"; shift 2 ;;
    --out) OUT="${2:?}"; shift 2 ;;
    --sections) SECTIONS="${2:?}"; shift 2 ;;
    --from) FROM="${2:?}"; shift 2 ;;
    --to) TO="${2:?}"; shift 2 ;;
    --fragments) FRAGMENTS="${2:?}"; shift 2 ;;
    --no-archive) ARCHIVE="off"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

command -v yt-dlp >/dev/null || die "yt-dlp not found: brew install yt-dlp   (or uv tool install yt-dlp)"
command -v ffmpeg >/dev/null || die "ffmpeg not found: brew install ffmpeg"

mkdir -p "$OUT"
PRINTFILE="$OUT/.last_download.txt"
: > "$PRINTFILE"

ARGS=(
  --no-progress
  --concurrent-fragments "$FRAGMENTS"
  --retries 5
  --fragment-retries 5
  --extract-audio
  --audio-format wav
  --audio-quality 0
  --postprocessor-args "ffmpeg:-ar 24000 -ac 1"
  --write-info-json
  --no-write-playlist-metafiles
  --no-overwrites
  --playlist-end "$LIMIT"
  --print-to-file "after_move:filepath" "$PRINTFILE"
  --output "$OUT/%(upload_date)s_%(id)s.%(ext)s"
)

[ -n "$SECTIONS" ] && ARGS+=(--download-sections "*$SECTIONS" --force-keyframes-at-cuts)
[ -n "$FROM" ] && ARGS+=(--dateafter "$FROM")
[ -n "$TO" ] && ARGS+=(--datebefore "$TO")
[ "$ARCHIVE" = "on" ] && ARGS+=(--download-archive "$OUT/.archive.txt")

printf 'waveform: %s\n  limit=%s sections=%s out=%s\n' \
  "$CHANNEL" "$LIMIT" "${SECTIONS:-full}" "$OUT" >&2

yt-dlp "${ARGS[@]}"

count=0
total=0
while IFS= read -r w; do
  [ -n "$w" ] || continue
  [ -f "$w" ] || continue
  count=$((count + 1))
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$w" 2>/dev/null | cut -d. -f1)
  dur=${dur:-0}
  total=$((total + dur))
  printf '  %s  (%ss)\n' "$w" "$dur"
done < "$PRINTFILE"

printf '\n%d new file(s), %d min total, in %s\n' "$count" "$((total / 60))" "$OUT" >&2
printf 'next: .venv/bin/python tools/diarize.py "%s/*.wav" --k 5\n' "$OUT" >&2
