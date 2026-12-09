# MedVoice

A private, voice-first chat PWA running entirely on this Mac (Apple silicon, MLX).
Talk to MedGemma by voice, hear spoken answers, and switch to any
OpenAI-compatible provider when you want.

**Web access (tailnet only):** https://galahads-mac-mini.tail719902.ts.net:8443

## Stack

| Piece | Model / tech | Notes |
|---|---|---|
| Chat (local) | MedGemma 27B text · 4-bit | default, best quality |
| Chat (fast) | MedGemma 1.5 4B · 4-bit | picker option, ~5× faster decode |
| English ASR | Cohere Transcribe 2.0 | best English accuracy |
| Danish ASR | Parakeet TDT 0.6B v3 | 25 European languages incl. Danish |
| English TTS | Kokoro 82M | natural, 6 voices |
| Danish TTS | Piper `da_DK-talesyntese` | Danish-trained VITS, falls back to macOS Sara |
| Remote providers | any OpenAI-compatible API | presets for Abliteration and DeepSeek |
| Storage | SQLite (WAL) | conversations, messages, encrypted provider keys |

## Run

```bash
cd cohere-transcribe
.venv/bin/python app/server.py --port 8899
```

Then open the Tailscale URL above (or http://localhost:8899 locally).

The Tailscale mapping was created with:

```bash
tailscale serve --bg --https=8443 http://127.0.0.1:8899
```

Existing serve rules on this machine (Home Assistant on 8123, etc.) are untouched.

## iOS

1. Make sure the iPhone/iPad is on the same tailnet.
2. Open the URL in Safari.
3. Share → *Add to Home Screen*. It runs standalone with safe-area layout.

Microphone access needs HTTPS, which Tailscale provides.

## API

- `POST /api/stt` (multipart `file`, optional `language=auto|en|da`)
- `POST /api/tts` `{text, voice, speed, language}`
- `POST /api/chat` `{conversation_id, text}` → SSE deltas
- `GET/POST /api/conversations`, `GET/PATCH/DELETE /api/conversations/{id}`
- `GET/POST /api/providers`, `DELETE /api/providers/{id}`, `POST /api/providers/{id}/test`
- `GET /api/health`, `GET /api/models`

## Latency design

- All models stay warm in one process (no cold loads).
- MedGemma streams tokens; KV cache is reused per conversation so follow-up
  turns skip re-reading history.
- TTS starts on the first complete sentence while the model is still writing.
- Voice turns are hands-free: VAD in the browser auto-stops after ~0.8 s of
  silence, and *call mode* re-opens the mic after each spoken answer.
- Tapping the mic while the assistant speaks barges in and stops playback.

## Providers

Settings → Providers. Keys are encrypted with a local key
(`app/.secret.key`, 0600) before being stored in SQLite.
