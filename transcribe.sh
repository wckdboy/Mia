#!/usr/bin/env bash
# Transcribe an audio file with Cohere Transcribe 2 running on MLX (Apple silicon).
# Usage: ./transcribe.sh path/to/audio.wav [language] [clean|verbatim]
set -euo pipefail
cd "$(dirname "$0")"

AUDIO="${1:?usage: ./transcribe.sh <audio-file> [language] [clean|verbatim]}"
LANG="${2:-auto}"
MODE="${3:-clean}"

.venv/bin/python - "$AUDIO" "$LANG" "$MODE" <<'PY'
import sys, time
from mlx_audio.stt import load

audio, language, mode = sys.argv[1], sys.argv[2], sys.argv[3]
model = load("models/cohere-transcribe-2.0")
t0 = time.time()
result = model.generate(
    audio,
    language=None if language == "auto" else language,
    transcript_mode=mode,
    word_timestamps=True,
)
print(result.text)
print(f"\n({time.time() - t0:.1f}s)", file=sys.stderr)
PY
