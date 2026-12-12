# Mia

A private, local, ultra-low-latency voice companion for Apple silicon.
Talk out loud, interrupt her mid-sentence, or just chat — everything runs on
your Mac with [MLX](https://github.com/ml-explore/mlx). No account, no cloud,
no data collected.

- **Live voice** over WebSocket: ~250–310 ms from the end of your sentence to
  Mia's first spoken audio, with instant barge-in.
- **Grokbot-style chat**: tools (web search, news, fetch, wiki, weather, math,
  timers), long-term memory, custom voice cloning, photo vision.
- **Bring your own model**: local MLX brains by default, or any
  OpenAI-compatible provider with your own key.

## Install

```bash
git clone https://github.com/wckdboy/Mia.git && cd Mia
./install.sh --models      # environment + ~15 GB of models, one time
.venv/bin/python app/server.py --port 8899
```

Open <http://127.0.0.1:8899>.

To use it from your iPhone or iPad over your private tailnet with HTTPS:

```bash
tailscale serve --bg --https=8443 http://127.0.0.1:8899
```

Then open `https://<your-machine>.<tailnet>.ts.net:8443` in Safari and
**Add to Home Screen** — microphone access requires HTTPS.

Requirements: macOS on Apple silicon (M1 or newer), ~16 GB free disk for
models, ffmpeg (the installer adds it).

## What runs locally

| Piece | Model | Speed (M-series, MLX) |
|---|---|---|
| Brain (default) | Qwen3 4B Instruct · 4-bit | ~45 ms first token, ~90 tok/s |
| Brain (optional) | Qwen3 30B-A3B MoE, MedGemma 1.5 4B / 27B | selectable per chat |
| Speech recognition | NVIDIA Parakeet TDT 0.6B v3 (25 EU languages) | ~52 ms in-process |
| Speech recognition (alt) | Cohere Transcribe 2.0 (14 languages, timestamps) | ~300 ms |
| Voice (default) | Kyutai Pocket-TTS (neural, streaming) | ~25–45 ms first chunk |
| Voice (natural) | Chatterbox-Turbo 4-bit, Sesame-style clone | ~130 ms first chunk |
| Voice (alternatives) | Kokoro 82M, Marvis 250M, Sesame CSM-1B, Piper (Danish) | varies |
| Vision | MedGemma 1.5 4B (MLX-VLM) | ~1.2 s warm |

Measured end-to-end (speech end → first audio), recorded in `voice_metrics`
and shown live in the app's latency HUD:

```
pocket_alba   STT 64ms → LLM 60ms → clause 73ms → TTS 46ms  = 243 ms
sesame_turbo  STT 82ms → LLM 54ms → clause 31ms → TTS 130ms = 297 ms
```

## Modes

Pick one with a tap, or leave **Auto** on and Mia switches by itself from your
words and the time of day:

| Mode | What it does |
|---|---|
| **Companion** | Warm everyday friend. |
| **Podcast** | Two-host episodes in Podcast studio — Waveform / Decoder / Vergecast / late-night styles, two different local voices. |
| **Sleep** | Slow, quiet, question-free drifting for winding down. |
| **Auto** | Chooses from context: "podcast" words, "can't sleep", or late-night hours. |

## Make an episode

The shipped three-host sound is a one-command studio. Write the script, check
it, render it:

```bash
.venv/bin/python tools/studio.py check studio/episodes/m5-macbook-pro.json
.venv/bin/python tools/studio.py render studio/episodes/m5-macbook-pro.json
```

The output is an m4a, a transcript and a manifest in `studio/out/`, with the
voice pack, model, seed and retime recorded. Scripts can be plain
`Name: line` text (`studio.py import`) or JSON. `studio.py check` scores the
things that make a script sound written rather than spoken: turn-length
variation, short reactions, questions, speaker runs, openers. The studio
ships the Waveform three voice pack (Marques, Andrew, David), the M5 episode,
a template, and [SCRIPTING.md](studio/SCRIPTING.md); the full guide is
[studio/README.md](studio/README.md).

## Infinite podcast: clone a podcast you love

`tools/` turns any podcast episode into a cast of cloned voices, then writes new
episodes with them forever — all locally.

```bash
./tools/infinite.sh --episodes 2 --k 5 \
    --names "Ellis,Adam,Andrew,David,Marques" \
    --episode "why local AI finally feels instant"
```

| step | tool | time |
|---|---|---|
| download 2 episodes (feed, clean master) | `feed_dl.py` | ~2 min |
| separate the speakers (ECAPA + k-means) | `diarize.py` | ~13 min |
| name the clusters from their intros | `identify_hosts.py` | ~35 s |
| clone each voice + save the cast | `infinite_cast.py` | ~40 s |
| write and render an episode | `/api/podcast` | ~45 s for 84 s of audio |

The hardest version of this is an entire show. Three ways of building one live
here: a single dialogue-model pass (VibeVoice 7B) that carries the
performance, a per-line build where each line is cloned and mixed, and a
two-stage build that keeps VibeVoice's timing but re-voices each turn in the
host's own voice. The output is in `samples/`:

| file | what |
|---|---|
| `podcast-3host-studio.m4a` | 4:32, the studio cut: the 866-word rhythm pass, 67 turns, VibeVoice 7B in one pass, no cuts, retimed 0.90× |
| `excerpt-studio.m4a` | 1:31, the same buy-advice beat as `excerpt-onevoice.m4a`, for the script A/B |
| `podcast-3host-onevoice.m4a` | 4:19, the previous 940-word script on the same voice pack, one pass, no cuts, retimed 0.90× |
| `podcast-3host-onevoice-seam.m4a` | 4:45, that render with `seam.py` gaps, for the gap A/B |
| `podcast-3host-onevoice-v1.m4a` | 4:56, the v1 script on the old `refa` prompts, for the script A/B |
| `podcast-3host-onevoice-director.m4a` | 5:05, v1 with the old director joins |
| `podcast-3host-twostage.m4a` | 5:10, the alternate: VibeVoice's timing, each turn re-voiced in the host's own voice (IndexTTS-2.5), no back-channels, no overlaps, one shared room |
| `podcast-3host-twostage-dry.m4a` | the same re-voice before the joins, chatter and room were fixed, for the A/B |
| `podcast-3host-mia.m4a` | 4:56, 1006 words, Marques/Andrew/David, −16 LUFS |
| `excerpt-onevoice.m4a` | 78 s: the buy advice through “everybody’s on a video call”, uncut |
| `excerpt-onevoice-seam.m4a` | 86 s: the same beat with the seam gaps |
| `excerpt-onevoice-v1.m4a` | 78 s: the same beat in the v1 script |
| `excerpt-onevoice-director.m4a` | 55 s: turns 5–10 with the old director joins |
| `excerpt-3host.m4a` | 60 s of the per-line cut, for a quick A/B |
| `excerpt-twostage.m4a` | 53 s: the same six turns from the two-stage cut, for the A/B |
| `podcast-5min-mia.m4a` | 4:43, 928 words, the earlier five-host cut |
| `voice-check-mia.m4a` | 68 s: each host's real audio, then the clone |
| `excerpt-70s.m4a` | 72 s from the five-host cut |

Measured identity against held-out corpus audio is 0.77–0.80 per host; on the
three-host cut it is 0.785 / 0.798 / 0.783, with register within 0.7 st and
dwell within 5 points of the hosts' own figures. The method and every number
are in [reports/cloning-pitch-fix.md](reports/cloning-pitch-fix.md).

The three-host cut also exists as a one-pass render, `tools/vibecast.py`
driving VibeVoice 7B over the whole script with one reference per speaker. It
gets the recorded spectrum almost free (1.10 dB mean band error against 2.13 for
the mixed build) and landed at 2.1 % WER on the old script, but it imposes its
own idea of a podcast host's pitch. With the corpus-clip prompts (`refc`) on the
940-word script it lands at identity 0.772 and −0.6 / −0.5 / −0.9 st against
the corpus medians, 3.3 % raw word error (2.5 % once numerals are
canonicalized; the rest is `M5` tokenized as two words and a few inserted
words). That cut retimes it 0.90× and leaves the model's own pauses alone:
95.5 % talk, 0.16 s median gap, 3.74 words/s of speech.

The studio cut is the rhythm pass: 866 words in 67 turns, 10/10 on the
script checker, 92 % talk in the plan, the same 3.3 % WER, and identity on
turns of eight words or more at 0.786 pooled. The all-turn average falls to
0.700 because a four-word reaction gives the speaker embedder almost nothing;
same-length turns are where the timbre actually lives.

The pauses were already in the render. `tools/seam.py` replaced them with
0.30–0.70 s of flat room at every boundary, which on the v1 script's 42 turns
read as breathing room and on the rewrite's 52 short turns put a half-second
hole after nearly every line. That was the choppiness. The seam version is
kept as `podcast-3host-onevoice-seam.m4a` (81 % talk, 0.56 s median gap) for
the A/B.

The script is written to the hosts' measured style rather than a generic
podcast register. The current pass is shorter and more interruptible than the
first: 866 words in 67 turns, 31 % of turns five words or fewer, 8 questions,
5 same-speaker runs, a turn-length CV of 0.80. It keeps the thesis — this is
the most AI laptop Apple ships with the least AI amount of memory — and pays
off Andrew's contrarianism with the M4 he bought in August. The previous
940-word, 52-turn cut and the v1 script are kept for the A/B
(`podcast-3host-onevoice.m4a`, `podcast-3host-onevoice-v1.m4a`), and
`excerpt-studio.m4a` against `excerpt-onevoice.m4a` is the same-beat
comparison.

Re-voicing each turn with the host's own clip is the obvious fix, and it does
measure closer: `tools/twostage.py` keeps VibeVoice's turn timing and
performance, then re-synthesizes each turn with IndexTTS-2.5 using the host's
clip as the timbre prompt and the VibeVoice turn as the emotion prompt —
identity 0.784 with a 0.72 dB band error, against 0.789/2.13 per-line and
0.768/1.10 one-pass. It is the first cut that does not trade timbre for
spectrum.

By ear it is still the second-best voice. IndexTTS re-performs every line:
right timbre, flatter dynamics, a 22 kHz vocoder, and a stiffer read. The
one-pass gets timbre slightly wrong and the performance right, and performance
is what a listener hears. So the one-pass ships and the two-stage is the
alternate; reference-clip and guidance sweeps in
[reports/three-host-dialogue-tts.md](reports/three-host-dialogue-tts.md) did
not close the gap.

What the mixer had to get right, for the two-stage cut, is the edges. Clips
fade over 20 ms, a talk-over ducks over 60 ms, every voice goes through the
same two early reflections and the same 0.35 s tail, and no turn starts inside
another, so a stop decays into the room instead of ending. Back-channels cut
from the hosts' own recordings are off by default here: they were reading as
three people murmuring behind whoever is talking. Floor −55.5 dBFS, band error
0.72 dB.

Pitch range is the one thing still short. `tools/perform.py` lifts each line's
pitch span to the take's with WORLD and expands the level envelope; it hits the
corpus dwell but measures 0.762 identity and, by ear, sounds worse — the
vocoder, not the pitch move (a no-op resynthesis costs 0.03 alone). See
[reports/three-host-dialogue-tts.md](reports/three-host-dialogue-tts.md).
[reports/three-host-dialogue-tts.md](reports/three-host-dialogue-tts.md) has the
research and every number.

The voices carry a measured spectral trim, not a hand-tuned one: against the
hosts' own recordings the clone ran 3–8 dB hot at 6–11 kHz and 4–6 dB shy at
120–250 Hz, and Ellis was boomy below 100 Hz. The mix applies a −3.5 dB shelf
above 6.5 kHz, +2 dB below 250 Hz and −4 dB below 100 Hz on Ellis, which cuts
the mean band error from 3.1 to 2.4 dB. `tools/gpu/round6.sh` carries the exact
flags and `tools/eqfix.py` is the measurement that produced them.

The room in the mix is the hosts' own: `tools/atmos.py` cuts 45 s of real
pause from the source episodes and a set of real "yeah"/"right" interjections
from each host, and `perline.py` uses those instead of a filtered-noise bed and
app-synthesized back-channels. That puts the pauses 38 dB under the talking,
which is where the real episodes sit (37.6-39.5 dB); the previous bed sat 21 dB
down, and its samples were also played back at the wrong rate. `tools/floorcheck.py`
measures both against `data/waveform/*.flac`.

Takes are chosen against the hosts, not just for timbre: `tools/localpool.py`
renders Chatterbox and Drama 3 takes on this machine next to the GPU ones, and
`tools/pickpro.py` keeps the one per turn closest to that host's own register,
range, dwell, line fall and movement, with identity as a floor. Selection over
one engine's three takes could not move dwell below 33 % for three of the five
hosts; over the mixed pool the finished mix lands at 28.7–30.1 % against
26.6–30.2 real. It costs about 16 minutes of local render and no GPU.

An earlier alternate edited each line's f0 contour with the WORLD vocoder to
flatten the terminal falls. It works on the fall and fails on the person: the
edited take keeps only 0.88–0.93 cosine with its own original, and the ear
agreed. It is retired; line fall is now selected for, not edited.

### Measuring the delivery

`flowcheck.py` is the tool that decides whether a take reads or recites. It
reports dwell (share of voiced frames held within a semitone of the line's own
median), median 10 ms pitch movement, line fall, register SD, pace span and
level floor, and computes every one of them on real corpus clips with the same
estimator, so `ours` and `real` are directly comparable:

```bash
.venv/bin/python tools/flowcheck.py --renders /tmp/gk-pick --band 4-9
```

`--band` matters: dwell rises on short lines, and our turns skew short, so an
unmatched comparison overstates the defect by a factor of four.

`unwarp.py` uses [pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder)
(MIT) to edit an f0 contour against the original spectral envelope. It is the
only optional dependency in this pipeline — everything else needs nothing
beyond the venv already described — and it is only required if you run that
tool.

Casts appear in the studio's **Cast** picker and in `GET /api/casts`;
rendered episodes are kept under `data/podcasts/` and listed in the studio's
**Recent episodes** panel and `GET /api/podcasts`, so they survive restarts.
Speaker separation is measurement-driven: `manifest.json` records each
speaker's pitch, purity and clip scores, and `identify_hosts.py` names them
from self-introductions in the audio. Every clone is then verified by
speaker-embedding similarity against all sources — the current Waveform five
match 5/5 (pitch within 2% of source). See [tools/README.md](tools/README.md).

### From the same audio to a finetuning set

```bash
.venv/bin/python tools/sort_hosts.py --out data/hosts --limit 5400
.venv/bin/python tools/build_dataset.py --speakers data/hosts --out data/dataset
# the two producer voices are sorted by pitch, not named: anchor them on clips
# that identify themselves and drop producer-mic guests
.venv/bin/python tools/relabel.py --write data/dataset/clean_fixed.jsonl
.venv/bin/python tools/verify_dataset.py --dataset data/dataset
```

That yields a described corpus — one folder per person, transcripts, pitch,
pace and pause measurements, episode-level train/val splits — plus
`pack_dataset.py` for training shards and `sync_dataset.sh` for cheap object
storage. Storage costs and the H100 recipe are in
[docs/storage-and-training.md](docs/storage-and-training.md).

## Features

- **Live call stage** — full-duplex audio, living orb, live captions, in-call
  text drawer, camera PIP, voice switcher, latency waterfall.
- **Smart turn taking** — 310 ms semantic pause detection; holds the turn when
  you trail off with "and…" instead of cutting you off.
- **Proactive companion mode** — Mia opens the call and keeps gentle chitchat
  going through silence; optional ASMR ambience (rain, fireplace, brushing, tapping).
- **Tools & memory** — search, weather, wiki, math, timers, chat search, and
  durable facts she remembers between sessions.
- **Voices** — six built-in styles plus one-tap cloning from a 6–12 s sample.
- **Providers** — Abliteration, DeepSeek, or any OpenAI-compatible API; keys
  encrypted at rest. Danish/English routing is automatic.
- **OpenAI-compatible API** — `/v1/models`, `/v1/chat/completions`,
  `/v1/audio/transcriptions`, `/v1/audio/speech` so other tools can use Mia
  as a local model server.

## Chat, shortcuts and UI

- Monochrome, iOS-first PWA with light/dark themes and reduced-motion support.
- `⌘K` search, slash commands (`/call`, `/search`, `/weather`, `/remember`,
  `/voice`, `/new`, `/export`), edit-and-resend, regenerate, copy, export.
- Service worker is network-first for the shell, so updates land immediately.

## Development

```bash
./.agents/bin/eng verify --profile fast    # compile + unit tests
./.agents/bin/eng verify --profile full    # + smoke + live WebSocket suites
```

Layout:

- `app/server.py` — FastAPI gateway, SQLite, `/api/*`, `/v1/*`
- `app/engines.py` — MLX model loading and inference
- `app/live.py` — `/ws/live` duplex voice loop
- `app/text_utils.py` — reasoning filter, tool interceptor, clause splitter
- `app/tools.py` — web/wiki/weather/math/timer/memory tools
- `app/static/` — PWA shell
- `tests/` — unit, smoke and live WebSocket suites

## Privacy & license

Mia collects nothing. See [PRIVACY.md](PRIVACY.md) for the one caveat:
third-party providers you configure yourself. MIT licensed — see [LICENSE](LICENSE).
