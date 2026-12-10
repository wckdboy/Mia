#!/usr/bin/env bash
# Mia installer - local, private, ultra-low-latency voice companion for Apple silicon.
set -euo pipefail

cd "$(dirname "$0")"

BOLD=$'\033[1m'; OFF=$'\033[0m'
say() { printf '%s\n' "$*"; }
step() { printf '\n%s==>%s %s\n' "$BOLD" "$OFF" "$*"; }
die() { printf '\n%sERROR:%s %s\n' "$BOLD" "$OFF" "$*" >&2; exit 1; }

WANT_MODELS=0
MINIMAL=0
for arg in "$@"; do
  case "$arg" in
    --models) WANT_MODELS=1 ;;
    --minimal) MINIMAL=1 ;;
    -h|--help)
      say "Usage: ./install.sh [--models] [--minimal]"
      say "  --models   also download the ~15 GB of local models (required to run)"
      say "  --minimal  install only the core environment, skip models"
      exit 0 ;;
    *) die "unknown option: $arg" ;;
  esac
done

step "Checking your Mac"
[ "$(uname -s)" = "Darwin" ] || die "Mia needs macOS."
[ "$(uname -m)" = "arm64" ] || die "Mia needs Apple silicon (M1 or newer)."
say "macOS $(sw_vers -productVersion) on $(uname -m)"

step "Installing uv (Python toolchain)"
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then brew install uv
  else curl -LsSf https://astral.sh/uv/install.sh | sh
       export PATH="$HOME/.local/bin:$PATH"
  fi
fi
say "uv $(uv --version | awk '{print $2}')"

step "Creating Python 3.12 environment"
# shellcheck disable=SC1091
[ -d .venv ] || uv venv --python 3.12 .venv
say "venv ready at .venv"

step "Installing dependencies (this takes a few minutes)"
uv pip install --quiet -r requirements.txt
uv pip install --quiet piper-tts sherpa-onnx num2words "misaki[en]"
say "dependencies installed"

step "Checking system audio tools"
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    say "installing ffmpeg via Homebrew..."
    brew install ffmpeg
  else
    say "WARNING: ffmpeg missing. Install it with: brew install ffmpeg"
    say "         (needed for non-WAV audio uploads)"
  fi
else
  say "ffmpeg present"
fi

if [ "$WANT_MODELS" = "1" ] && [ "$MINIMAL" = "0" ]; then
  step "Downloading models (about 15 GB, one time)"
  if ! command -v hf >/dev/null 2>&1; then
    uv pip install --quiet "huggingface_hub[cli]"
  fi
  fetch() { say "  $1"; hf download "$1" --local-dir "models/$2" >/dev/null 2>&1 || say "  (skipped $1)"; }
  fetch mlx-community/Qwen3-4B-Instruct-2507-4bit       qwen3-4b-instruct-4bit
  fetch mlx-community/parakeet-tdt-0.6b-v3              parakeet-tdt-0.6b-v3
  fetch mlx-community/pocket-tts                        pocket-tts
  fetch mlx-community/Kokoro-82M-bf16                   Kokoro-82M-bf16
  fetch mlx-community/chatterbox-turbo-4bit             chatterbox-turbo-4bit
  say "  Danish voice"
  hf download rhasspy/piper-voices --include "da/da_DK/talesyntese/medium/*" --local-dir models/piper-da >/dev/null 2>&1 || true
  say "models downloaded"
else
  step "Skipping model download"
  say "Run './install.sh --models' to fetch the ~15 GB of models."
fi

step "Ready"
cat <<'EOF'
Start Mia:

    .venv/bin/python app/server.py --port 8899

then open http://127.0.0.1:8899

Optional - share securely on your tailnet over HTTPS:

    tailscale serve --bg --https=8443 http://127.0.0.1:8899

Nothing is collected or sent anywhere. See PRIVACY.md.
EOF
