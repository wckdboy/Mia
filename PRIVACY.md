# Privacy Policy

## Short version

Mia is local-first. We — the people who make Mia — collect **no data**.
There is no account, no telemetry, no analytics, no crash reporting and no
usage tracking in Mia. Nothing is ever sent to us.

## What stays on your machine

Everything, by default:

- Microphone and camera input
- Audio recordings and live PCM streams
- Transcripts and chat messages
- Conversations, memories, voice clones and settings
- All model inference (speech recognition, language model, speech synthesis)

These live in a SQLite database on your computer (`app/medvoice.db`) and in
local model files under `models/`. They are never uploaded.

## The one exception: providers you configure yourself

Mia can optionally talk to third-party, OpenAI-compatible model providers
(for example Abliteration, DeepSeek, or OpenAI). This is **off by default**.

If — and only if — you add a provider and select it for a conversation:

- your chat messages for that conversation are sent to that provider;
- that provider's own privacy policy and terms apply to that data;
- audio is **not** sent to providers; speech recognition always stays local.

Provider API keys are stored encrypted (Fernet/AES) in the local database;
the encryption key never leaves your machine. Remove a provider in Settings
to delete its stored key.

## Network access

Mia makes outbound network requests only when you ask it to:

- **Web tools** you trigger (`web_search`, `web_news`, `web_fetch`, `wiki`,
  `weather`) — these query public endpoints and send only your query.
- **Model downloads** at install time from Hugging Face.
- **Configured providers**, as described above.

Mia does not phone home.

## Access control

Mia binds to loopback and is normally exposed only inside your private
Tailscale tailnet over HTTPS. It is not a public service; the operator of the
machine controls who can reach it.

## Data deletion

Delete a conversation in the app to remove it from the database. Delete
`app/medvoice.db` to remove everything at once. Voice clones and downloaded
models live under `models/` and can be deleted the same way.

## Questions

Open an issue in the repository.
