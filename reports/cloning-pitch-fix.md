# Cloning fix: match the reference's pitch, not just its score

Date: 2026-12-10

## What was wrong

`data/hosts/spk*/reference.wav` were 9 s clips picked so the host *says their
name*, not so a model can copy their voice. The clone references used for the
scene renders picked the highest scoring span with no regard for pitch.

Measured against each host's corpus median f0:

| host | corpus median | old ref | error |
|---|---|---|---|
| Ellis | 108.1 Hz | 93.6 Hz | −14.5 Hz |
| David | 101.7 Hz | 95.2 Hz | −6.5 Hz |
| Marques | 108.4 Hz | 110.0 Hz | +1.6 Hz |
| Andrew | 120.6 Hz | 130.1 Hz | +9.5 Hz |

A clone reference sets the pitch the model imitates. Feeding Ellis a 94 Hz
reference to copy a 108 Hz host gives a correct-sounding stranger, which is
exactly the complaint.

## What changed

1. `tools/build_refs.py` merges adjacent same-speaker clips into 20–30 s
   references **with exact transcripts**, rejects spans more than 10% off the
   host's corpus median f0, and scores the rest on quality, similarity, length,
   silence and pitch error. Output: `data/refs/<host>/ref{a,b}.wav|.txt`.
2. Scene renders now use those references. Identity cosine on a held-out anchor
   (mean ECAPA of 20 clips from other episodes):

| host | old 9 s ref | new 20–30 s ref |
|---|---|---|
| Andrew | 0.75 | **0.84** |
| David | 0.75 | **0.82** |
| Ellis | 0.76 | 0.79 |
| Marques | 0.75 | **0.80** |

3. `tools/retimbre.py` — keep Drama 3's conversation, swap the voices. It
   splits a rendered scene at speech boundaries, aligns segments to the script's
   turn order with a monotone DP (speaker posters from ECAPA against each
   reference), re-voices every segment with ChatterboxVC, and reassembles on the
   original timeline. Segment identity against the host anchor:

| | drama 3 as rendered | after retimbre |
|---|---|---|
| all hosts (66 segs) | 0.393 | **0.658** |
| Ellis | 0.181 | **0.664** |
| Andrew | 0.347 | **0.703** |
| David | 0.478 | **0.682** |
| Marques | 0.435 | 0.644 |
| Adam | 0.226 | 0.531 |

Cost: +1.1 points of word error against the script (9.5% → 10.6%, parakeet),
no measurable join clicks (median step at segment joins 0.0034 vs p99 0.21 over
the whole file), 1.4 dB lower HNR than the raw drama render.

## The three candidates

- `samples/podcast-5min-retimbre.m4a` — Drama 3 prosody + host timbre. 5:00.
- `samples/podcast-5min-drama.m4a` — Drama 3 alone with the new references.
- `samples/podcast-5min-v3.m4a` — per-turn Chatterbox with the new references.
- `samples/ab-sampler.m4a` — 40 s of the same passage from each, in that order
  (round two, so it still has the old Adam reference).

All three: −16 LUFS, −0.9 dBTP.

## Known weak spot

Adam is the producer on a shared, off-axis mic with sparse, non-adjacent clips,
so `build_refs.py` finds no contiguous span for him and he is still cloned from
the 9 s naming clip (0.53 after retimbre, the lowest of the five).

---

# Round two: the parts that were actually broken

## 1. Drama 3 was repeating itself

The first 5-minute render was not "a bit rough": from 85 s to 158 s it looped —
"It's a rounding error. It's a rounding error." twenty times, plus invented
syllables ("a fungamash the Trumberdandon.exynos"). Nobody reads that in a
script; you hear it immediately, and it poisons the whole clip.

Cause: one generation for the whole 5-minute scene. Fix: `scene.py` renders in
chunks of 10 turns (`--chunk-turns`), and joins them on turn boundaries.
Word error against the script went **17% → 1.6%**, and the loops disappeared.

## 2. Five references, one voice

In the long scene, 20 of 23 turns labelled David matched David's reference and
the other four hosts matched nobody (39% top-1 over 56 segments, 20% is chance).
Drama does not hold five distinct voices across a long scene; it drifts toward
one. That is why "Drama 3 sounds nothing like either of them" was right.

## 3. Alignment by transcript, not by clustering

`retimbre.py` now times every script turn by aligning the script's words to the
ASR of the render (word timestamps from parakeet), snaps every segment cut to
the quietest 20 ms inside ±200 ms so no word loses its release, and re-voices
each segment with its scripted host's reference.

## 4. The clone was thin, not wrong

Long-term average spectrum, real host minus Drama 3 (dB, per band):

| | 60–120 Hz | 250–500 | 1–2 kHz | 2–4 kHz | 6–8 kHz |
|---|---|---|---|---|---|
| Marques | +5.3 | +0.2 | −2.1 | +1.4 | −2.4 |
| David | +3.8 | −1.6 | +0.1 | +2.0 | −1.0 |
| Andrew | +5.6 | −1.7 | +0.4 | +1.2 | −1.9 |
| Ellis | +5.7 | −1.6 | −1.3 | −2.8 | −0.9 |

Every clone was 4–6 dB short at 60–120 Hz: the body of the voice was missing.
`tools/timbre.py` measures each host's 15-band shape from 100 s of their corpus
and EQs each re-voiced segment onto it. Spectral error: **1.1–1.5 dB → 0.36–0.93 dB**.

## 5. The writing was the other tell

The old script was 35 perfectly formed, information-dense sentences with no
fillers, no false starts, no laughter and no interruptions. No mix fixes that.
The new script (`data/podcasts/m5-real.json`, 41 turns, 808 words) is built
from um/uh, restarts, cut-off sentences, `[laughs]` cues and short reactions.

## 6. Cross-talk

40 back-channels ("Mm-hm.", "Right.", "Yeah.") from a third host, placed only
inside measured silence (runs 0.3–1.2 s below −36 dBFS), at −15 dB, EQ'd to
that host. This is the thing a mixer can do that a TTS cannot: it makes five
voices feel like one room.

## Result

`tools/repair.py` transcribes the finished episode, scores every turn against
the script and re-renders the ones that came out wrong.

- `samples/podcast-5min-final.m4a` — 5:00, −16.3 LUFS, −0.9 dBTP
- `samples/voice-check.m4a` — 45 s: each host real, then ours (Marques, Andrew,
  David, Ellis, Adam)
- identity on paired segments: **0.378 → 0.680** (Adam 0.53, the rest 0.65–0.73)
- word error against the script: 6% (mostly digits, plus one VC artifact:
  "cliff" comes out "quick")

---

# Round three: one line at a time, then a room

Round two fixed the score and the spectrum but left a ceiling: ChatterboxVC was
re-voicing *Drama's* output, and in a five-voice scene Drama's output is mostly
one voice. Identity on paired segments stopped at 0.68 no matter how long the
reference or how good the EQ.

The fix was to change what VC is asked to convert. Each line is now rendered
**solo** by Drama with that host's own reference, then re-voiced with the same
reference. A solo source is already the right person, so VC only has to clean
it, not replace it.

| | identity vs held-out corpus | spectral error |
|---|---|---|
| five-voice scene -> VC (round two) | 0.68 | 0.34–0.87 dB |
| solo lines -> VC (round three) | **0.77** (Adam 0.64, others 0.76–0.81) | **0.24–0.55 dB** |

Prosody held up: pitch range (p10–p90) and onset rate on matched turns are
within a few percent of the scene render, so the gain is timbre, not a flatter
read. Word error against the script is **1.7%**, and almost all of the residue
is digits ("16 gigs" transcribed as "16", which the comparison strips).

## The new tool

`tools/perline.py` replaces the render/align/retimbre path for one-off episodes:

1. `render` — Drama, one turn at a time, that host's reference.
2. `voice` — ChatterboxVC on each solo turn with the same reference.
3. `mix` — LTAS match, per-turn loudness, a timeline with real gaps, overlaps
   on cut-offs and reactions, breaths in the pauses, back-channels in two
   registers, a shared room, -16 LUFS master.

Details that matter:

- **overlaps**: a line that ends on an em dash is cut off by the next host
  (180–340 ms early), and reaction openers ("No," "Right," "Yeah," "Wait,")
  sometimes start 80–200 ms early. The interrupted tail is ramped to -5 dB.
- **back-channels, two registers**: 31 in measured silence at -17 dB, and 22
  *under* speech at -25 dB. The under-speech ones are placed at the quietest
  20 ms inside the middle of the turn, so they land in a phrase gap, not on a
  word. This is the sound of people listening.
- **breaths**: 7 inhales, synthesised (band-passed noise, 320–2400 Hz) at
  -34 dBFS, only before turns that start after a >0.42 s pause.
- **room**: two decorrelated impulse responses for L/R, two early reflections
  per speaker with a pan-dependent delay, 3.5% cross-bleed, and a per-mic
  noise floor that follows the speaker. The floor sits ~60 dB under speech, so
  the joins no longer step in level.
- **Adam**: the stitched 15.8 s reference (four clean corpus clips, pitch
  matched to within 6%) did not move his number (0.64 both ways), so his
  ceiling is the corpus, not the reference. He is the producer on a shared
  off-axis mic; four turns in this script.

## Result

- `samples/podcast-5min-mia.m4a` — 5:00, -16.0 LUFS, -0.9 dBTP, 48 kHz stereo
- `samples/voice-check-mia.m4a` — 45 s: each host real, then ours
  (Marques, Andrew, David, Ellis, Adam)
- `samples/excerpt-70s.m4a` — 70 s from the middle, for judging interplay
  (overlaps, under-speech back-channels, breaths)
- 44 joins: median gap 0.40 s, 9 overlaps, 95% speech in the 5 minutes

# Round four: the wrong people, and the wrong tempo

Two things were wrong, and neither was the model.

## Adam was Joanna Stern

The producer voices were the only two the diarizer could not name from an intro,
so `sort_hosts.py` assigned them by pitch: the lower cluster became Ellis, the
higher one Adam. That works until a guest sits on the producer mic. Then the
"Adam" label follows whoever is in that chair.

It did. Of the 361 clips labelled Adam, **37 were Adam**. Another 396 of Adam's
clips were filed under Ellis, and 413 producer-mic clips belonged to guests --
124 of them Joanna Stern (2026-05-26), 70 Adrián Santos (2026-09-15).

So the 15.8 s "Adam" reference stitched in round three was four Joanna Stern
sentences about surveillance and humanoid robots. Its embedding scored 0.15
against Adam's real voice and 0.10 against Ellis: it was neither. We had been
cloning a female guest, which is exactly what the ear said.

The fix anchors both voices on clips that name themselves in the transcript:

- **Adam**: "I started working here and I was expecting to just like shadow you"
  (2026-11-20, right after Andrew says "Adam came in and learned the audio
  workflow").
- **Ellis**: "when I started working here ... I started trying to add cues to the
  show" (same episode, the other producer).

`tools/relabel.py` takes those two centroids (0.12 similar to each other, as it
should be), reassigns every producer-mic clip by embedding, and drops the ones
that match neither. 433 Adam, 880 Ellis, 413 guests removed. The new Adam
reference is 18.3 s of one take from that same episode -- a story about editing
a video -- and scores **0.96** against the anchor.

Adam's turns: **0.13–0.21 → 0.67–0.79** identity on identical measurement.

## Everyone was talking 20–35 % too slowly

Measured against each host's own corpus rate, Drama's read is slow:

| host | real w/s | ours before | after |
|---|---|---|---|
| Marques | 4.08 | 3.03 | 3.98 |
| Andrew | 3.87 | 3.14 | 3.80 |
| David | 3.80 | 3.13 | 3.73 |
| Ellis | 3.85 | 2.87 | 3.75 |
| Adam | 3.93 | 3.27 | 3.86 |

A 35 % slow Marques does not sound like Marques even when the timbre is right;
it is the second loudest "this is a clone" cue after identity. `perline.py mix`
now fits each turn back toward that host's median words/second (`--tempo`, 0.9 by
default).

The stretcher matters: a librosa phase vocoder costs 0.08–0.12 identity and
smears transients, while ffmpeg's WSOLA (`atempo`) costs ~0.03 and keeps the
voice. That is the difference between Ellis at 0.62 and 0.74.

## Result

Measured with anchors from the relabelled corpus, so the numbers are finally
like-for-like. The last column is the same measurement on the hosts' own
corpus audio.

| host | identity | f0 | corpus f0 | turns |
|---|---|---|---|---|
| Marques | 0.760 | 107 | 108 | 16 |
| Andrew | 0.741 | 120 | 121 | 12 |
| David | 0.766 | 101 | 102 | 11 |
| Ellis | 0.747 | 109 | 107 | 11 |
| Adam | 0.748 | 115 | 115 | 5 |
| **all** | **0.753** | | | 55 |

Adam took a second pass after the first relabel: the anchor found him, but the
cleanest 22.8 s consecutive take in the corrected corpus ("Short form vertical
videos…", 2026-11-06) rendered 0.81 instead of 0.74. Pitch is now inside 2 %
of every host, level spread 0.9 dB.

- `samples/podcast-5min-mia.m4a` — 4:59.7, -16.0 LUFS, -0.9 dBTP, 48 kHz
  stereo, 1057 words, 281.6 s of speech (93.9 %), median gap 0.41 s, 10
  overlaps, L/R correlation 0.90.
- `samples/voice-check-mia.m4a` — 68 s: each host real, then ours, in order
  Marques, Andrew, David, Ellis, Adam.
- `samples/excerpt-70s.m4a` — 72 s covering all five hosts, Ellis and Adam
  included.

Word error against the script: 7 of 55 windows flag over 25 %, and all seven
are the measurement window, not the read. Re-cut to exactly the turn, every one
transcribes character-for-character; the flagged windows are turns that overlap
a neighbour by 0.1–0.2 s or are only four words long, where the neighbour's
words or one substitution dominate the ratio.

## What is still wrong

Two residuals, both measurable and both smaller than what was just fixed.

The clones read **1.5–3 st wider** in pitch than the hosts do (p10–p90 within a
turn: Marques 12.1 vs 9.6, Ellis 12.2 vs 9.2, Adam 10.9 vs 8.4, same
estimator). A wider swing reads as "reading aloud" rather than talking. Nothing
in the pipeline targets it — Drama's own prosody does this — and fixing it
properly needs a per-frame pitch contour, not a static shift. A finetune would
learn the contour directly.

Ellis is the least natural of the five. His real delivery is fast, creaky and
slightly nasal on an off-axis producer mic; the clone is correct in pitch,
spectrum and pace but cleaner than he is. That is what the T3 finetune is for.
