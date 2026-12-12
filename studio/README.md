# Studio

Make an episode from a script, with the cloned Waveform hosts.

```sh
.venv/bin/python tools/studio.py cast
.venv/bin/python tools/studio.py new "The M5 MacBook Pro is a spec bump"
.venv/bin/python tools/studio.py check studio/episodes/m5-macbook-pro.json
.venv/bin/python tools/studio.py render studio/episodes/m5-macbook-pro.json
```

`render` writes three files to `studio/out/`:

| file | what |
|---|---|
| `m5-macbook-pro.m4a` | the finished episode, 48 kHz AAC 256k, −16 LUFS |
| `m5-macbook-pro.txt` | the transcript, one turn per paragraph |
| `m5-macbook-pro.json` | the manifest: cast, refs, model, seed, speed, hashes, duration, script warnings |

Intermediates stay in `build/m5-macbook-pro/` (`direct.wav`, `plan.json`, and a
content-addressed copy of the script) so a second pass can reuse the render
with `--resume`.

## What the defaults do

- **One VibeVoice-7B pass** over the whole conversation. No per-line stitching,
  no joins, no added gaps.
- **The Waveform three voice pack** (`studio/voices/waveform3.json`), the
  `refc` prompts chosen for identity and register: 109 / 121 / 99 Hz.
- **0.90×** retime, then `loudnorm` to −16 LUFS, −1 dBTP, LRA 11.
- **No seam pass.** The model already pauses. `--seam` turns the old
  `seam.py` gap pass back on for an A/B; it adds 0.30–0.70 s after every turn
  and is usually too much on a short-turn script.

The 7B weights are ~35 GB in the Hugging Face cache. First run downloads them;
after that the model load is the slow part (~3 min), then the episode renders
at roughly 0.5× realtime on an M5 Pro. A four-minute episode takes about
nine minutes, alignment and mastering included. `ffmpeg` must be on `PATH`.

## Write the script

Two formats, same JSON under the hood.

**Start from the template** when you want the structure without the text:

```sh
.venv/bin/python tools/studio.py new "Episode title"
```

**Plain text** is the quickest for a real script. One turn per line, `Name: text`;
without a name continues the previous turn. Then import it:

```sh
.venv/bin/python tools/studio.py import studio/templates/episode.txt \
  --title "The M5 MacBook Pro is a spec bump" \
  --out studio/episodes/m5-macbook-pro.json
```

**JSON** is the same thing with structure:

```json
{
  "title": "Episode title",
  "slug": "episode-slug",
  "cast": "waveform3",
  "turns": [
    {"speaker": "Marques", "text": "Apple shipped a new MacBook Pro this week."},
    {"speaker": "Andrew", "text": "And nobody noticed."}
  ]
}
```

`slug` controls the output name; without it the title is slugified. `cast` is
a pack id from `studio/voices/` or a path to a pack JSON.

Before rendering, run the checker. It is the difference between a script that
reads well and one that sounds like three people taking turns reading a column:

```sh
.venv/bin/python tools/studio.py check studio/episodes/m5-macbook-pro.json
```

It measures turn-length variation, short reactions, questions, exclamations,
speaker runs, repeated openers and sentence variation. `render` prints the
same warnings. `--strict` makes either command stop on a warning.
[SCRIPTING.md](SCRIPTING.md) explains each one and how to fix it.

## Adding a voice pack

```sh
cp studio/voices/waveform3.json studio/voices/mycast.json
mkdir -p studio/voices/mycast
# put 20 s, 24 kHz mono, one-speaker clips in studio/voices/mycast/
# point each host's "ref" at "mycast/<name>.wav"
.venv/bin/python tools/studio.py cast --cast mycast
```

A pack is a JSON file with `id`, `label`, and `hosts`; each host has `name`,
`vibe`, `register_hz` and `ref` (relative to the pack file). Keep the clips
clean and dry. The reference controls timbre and partly register, so a clip
that already sits at the host's median pitch is worth more than a longer one.
The three reference clips here are short excerpts of the hosts' public
episodes, used zero-shot; replace them if you publish a different cast.

## Options

```
--out PATH          output m4a (default studio/out/<slug>.m4a)
--work DIR          intermediates (default build/<slug>)
--name SLUG         override the episode's slug
--cast ID|PATH      voice pack (default the episode's "cast", else waveform3)
--model ID          VibeVoice checkpoint (default vibevoice/VibeVoice-7B)
--cfg FLOAT         classifier-free guidance (default 1.5)
--seed INT          sampling seed (default 0)
--speed FLOAT       retime (default 0.90; 1.0 keeps the model's pace)
--lufs / --tp / --lra   loudness targets (-16 / -1 / 11)
--seam              add seam.py gaps (default off)
--resume            reuse direct.wav and plan.json
--force             overwrite an existing output
--strict            stop if the script checker has warnings
--dry-run           print the commands without rendering
```

The manifest is the record: the same script, pack, model and seed on the same
machine reproduce the take. The TTS sampler is not bit-exact across MLX
versions, so treat the hashes as provenance, not a guarantee.

## If the take sounds off

- **Flat or read-aloud.** Run `studio.py check`. Script warnings matter more
  than any render flag. Short reactions and speaker runs are the usual fix.
- **Too many pauses.** You are on `--seam`, or the script has very short
  turns. Drop `--seam`; the model's own gaps are tighter.
- **A host drifts.** The reference clip is the cause, not the seed. Try a
  different 20 s clip that sits at that host's median pitch, then re-render.
- **Too slow or too fast.** `--speed 0.95` or `--speed 1.0`; the shipped
  0.90× is a deliberate half-step down from the model's pace.
- **A line is mispronounced.** Rewrite it phonetically in the script
  ("fifteen ninety nine", not "$1,599"). Bracketed directions are read out.

## Limits

- English only; the pack is three hosts (VibeVoice supports four).
- Bracketed stage directions are read aloud. Write punctuation, not `[laughs]`.
- URLs and emoji are read literally.
- The voice pack sets timbre and register; the script sets the performance.
  If the take sounds flat, fix the turn lengths and the stakes first.
