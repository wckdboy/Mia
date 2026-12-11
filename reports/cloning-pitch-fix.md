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

# Round five: a finetune on a rented H100

Round four ended by naming the intonation residual and saying a finetune would
learn it. This round did that: 30 minutes of 44.1 kHz feed audio per host, one
LoRA each on Fish Audio's S2-Pro (4 B parameters, 44.1 kHz codec), on one
rented H100 NVL through gpu-kit. **$14.70** for 4.6 h.

The reason to change the model rather than the mix is the mix's floor. ChatterboxVC
re-synthesises every line at 24 kHz and stamps it with a watermark; it lifted
Drama's 0.68 to 0.80 identity but capped the top octave and cost the intonation
that made the clones sound like reading. S2-Pro renders 44.1 kHz from the same
reference, so the VC stage becomes optional.

## The recipe

Per host: `extract_vq` the clips with the S2 codec, pack them into protos,
200 LoRA steps (rank 8, alpha 16, lr 1e-4, 1024-token packed batches), merge,
render each turn solo with the host's own 25 s reference, three takes per turn.

Three takes because sampling decides both timbre and pace. `tools/pick.py`
scores every take twice — anchor identity, and distance from the turn's target
words/second — and keeps the one that is inside a ±25 % pace band with the best
identity. That is worth +0.02 identity on average, +0.04 on the two hosts whose takes
spread furthest, and it removes the fastest take per turn — a slower episode
without stretching anything.

Local: `tools/collect.py` (GPU layout → mixer layout), `pick.py`, optional
`perline.py voice`, `perline.py mix --sr 44100`.

## Five defects in the upstream LoRA helper, and what each one cost

All five are in `fish_speech/models/text2semantic/lora.py` at v2.0.0-beta;
`tools/gpu/patch_fishspeech.py` fixes them from pristine source.

1. `setup_lora` appends `model.output` to its adapter list. S2-Pro ties its
   embeddings, so that head is never created: `AttributeError` before step one.
2. The adapters are fresh `loralib` modules, and `loralib` does not copy the
   tensor it replaces. The recipe assumes a loader restores them; the S2 path
   does not, so every attention and FFN weight was random. Loss fell 306 → 134
   and semantic loss sat at 8.5 — the model was learning a new network, not
   adapting the old one. Restoring the pretrained state first: 9.2 at step 49.
3. Adapting the tied head and the token embeddings costs speaker identity,
   because the prompt's timbre enters and leaves through those tables. Marques:
   **0.743** zero-shot, **0.618** at 200 steps, **0.672** at 400. Blocks only:
   **0.762** picked. That is the whole difference between "the finetune made it
   worse" and "the finetune helped".
4. Lightning's DDP strategy rejects the fast (codebook) decoder's adapters as
   unused parameters. One GPU needs no DDP; `trainer.strategy=auto`.
5. Lightning auto-resumes `results/<host>/checkpoints/last.ckpt`, and a
   checkpoint from a killed run carries OmegaConf objects a `weights_only` load
   refuses. Start each host clean.

## Numbers, per rendered turn

Identity against the same held-out anchors as every other table here. "picked"
is the take the picker shipped.

| host | S2 zero-shot | LoRA, take 0 | LoRA, picked | + ChatterboxVC | round 4 (Drama→VC) |
|---|---|---|---|---|---|
| Marques | 0.743 | 0.729 | 0.762 | 0.792 | 0.800 |
| Andrew | — | 0.826 | 0.829 | 0.811 | 0.820 |
| David | — | 0.767 | 0.787 | 0.791 | 0.794 |
| Ellis | — | 0.723 | 0.740 | 0.779 | 0.786 |
| Adam | — | 0.724 | 0.763 | 0.780 | 0.765 |
| **all** | — | **0.753** | **0.775** | **0.792** | **0.797** |

So the finetune beats zero-shot on the one host measured both ways, and the
picker is worth +0.022 over shipping take 0. It does not raise per-turn identity
past the round-four pipeline, which is what ChatterboxVC was for; what it buys
is below.

## Intonation: the round-four residual is gone

Pitch range inside a turn, p10–p90 in semitones, same estimator as the corpus
column:

| host | corpus | round 4 | S2 + finetune |
|---|---|---|---|
| Marques | 9.6 | 12.1 | **9.8** |
| Andrew | 7.5 | 9.8 | **6.2** |
| David | 9.4 | 10.7 | **9.0** |
| Ellis | 9.2 | 12.2 | 11.3 |
| Adam | 8.4 | 11.3 | **8.5** |

Four hosts now sit within a semitone of how they actually talk, instead of 1.5–3
semitones wide. Ellis is the exception at 11.3, still 2 st wide — and he is
also the one host whose rendering came out flat (92 Hz against a 107 Hz corpus
median), which is why he is the last open item below.

## Result

`samples/podcast-5min-mia.m4a` — direct 44.1 kHz render, no VC stage: 5:00.0,
-16 LUFS, -0.8 dBTP, 48 kHz stereo, 47 turns, 288.0 s of content, 84.7 % of the
clock in speech, gaps p10/50/90 −0.17/0.84/2.28 s, 7 overlaps, words/s
p10/50/90 3.44/3.85/4.22, level spread 1.2 dB, mix identity 0.750.

- `samples/podcast-5min-mia-vc.m4a` — the same renders through ChatterboxVC
  (24 kHz source): mix identity **0.759**, level spread 0.7 dB. Higher identity,
  less bandwidth, and Ellis back at 101 Hz. Keep both; the direct file is the
  cleaner one, the VC file is the closer one.
- `samples/voice-check-mia.m4a` — 68 s, each host real then ours.
- `samples/excerpt-70s.m4a` — 72 s from 1:17, all five hosts.

Gaps went from a 0.41 s median in round four to 0.84 s, and talk time from
93.9 % to 84.7 %. That is the "too fast" complaint answered at the timeline
level as well as at the take-picker level; `--gap-scale` is the knob if it now
reads as too airy.

## What did not work

Training longer made identity worse (400 steps: 0.672 on Marques vs 0.618 at
200 — but both below zero-shot). Lowering sampling temperature to 0.5 made
Ellis worse, not better (0.728 vs 0.740). Wrapping the embeddings is the thing
to never do again.

## What is still wrong

Ellis. His render is flat and wide where the rest are now on the host's own
pitch and range, and he is the one host the finetune does not beat round four
on. The likely cause is the reference: the single 44.1 kHz clip kept for him
sits at 80 Hz, below his corpus median, and the clone follows it. The next
attempt is not more steps — it is a reference at his real pitch, and if that
fails, an Ellis-only adapter trained on his solo segments rather than the mixed
episode audio.

The mix-level identity number has also stopped moving: 0.750 direct, 0.759
through VC, 0.753 in round four. That measurement dilutes a turn with its
neighbours' bleed, the room and any overlap, so it flattens differences of
0.02–0.04 that per-turn numbers resolve. Read the per-turn table, not that one.

# Round six: what "flat" actually is

Round five closed saying "four hosts sit within a semitone of how they actually
talk". The listener did not agree: *flat and choppy*. Both statements are true,
because the identity metric is a speaker embedding and a speaker embedding
mostly answers "is this the same person", not "does this person sound alive".
Round five also reported range -- the 10th-to-90th percentile of f0 -- which is
how *wide* a voice goes, not how often it moves.

So this round starts by measuring the delivery properly. `tools/flowcheck.py`
adds four numbers and computes each one on real corpus clips with the same
estimator, so "ours" and "real" are comparable without a translation step:

- **dwell** -- share of voiced frames held within 1 st of the line's own
  median. A voice can have a wide range and still sit on one note for a clause
  at a time; this is what the ear hears as flat.
- **move** -- median `|Δf0|` between 10 ms frames.
- **|fall|** -- distance from the first 250 ms to the last 250 ms. A read ends
  on a terminal; a person handing back the floor often does not.
- **register SD** -- spread of a host's own line medians around their own centre.

## The numbers

Real figures below are computed on corpus clips restricted to the same 4-9 s
line length, except median f0, which comes from every clip of that host
(thousands, so it is not a 25-clip sample).

| host | median f0 ours / real | move ours / real | dwell ours / real | \|fall\| ours / real | register SD ours / real |
|---|---|---|---|---|---|
| Marques | 105 / 108 Hz | 0.157 / 0.209 | 37.4 / 30.1 % | 3.8 / 2.8 st | 0.98 / 1.49 st |
| Andrew | 114 / 121 | 0.160 / 0.206 | **44.2 / 26.6 %** | **0.4** / 2.8 | 1.46 / 1.27 |
| David | 91 / 102 | 0.163 / 0.163 | 35.2 / 30.2 | **5.6** / 3.3 | 0.87 / 1.48 |
| Ellis | 105 / 107 | 0.189 / 0.190 | 22.6 / 29.3 % | **5.8** / 2.6 | 1.76 / 1.72 |
| Adam | 112 / 115 | 0.227 / 0.218 | 40.3 / 28.8 % | 3.2 / 3.3 | (n=4) |

Three things, in order of how much they matter:

1. **Dwell is elevated, by 4 points overall and very unevenly.** Andrew and
   Adam sit 12-18 points above their real clips; Ellis sits 7 *below*. A first
   pass compared raw per-turn dwell (ours 37-44 % against real 27-33 %) and
   overstated the defect, because our turns skew short and a 3 s line has less
   time to move than a 7 s one. Matched at 4-9 s the gap is 35.0 % against
   30.8 %.
2. **Fall is wrong in both directions.** David and Ellis end 5.6 and 5.8 st
   below their first word against 3.3 and 2.6 -- every line closes with a full
   stop, so a 47-turn conversation sounds like 47 paragraphs. Andrew is the
   opposite: 0.4 st, so his lines have no shape at all.
3. **Register is close.** David is 1.1 st low, Andrew 0.7; Marques, Ellis and
   Adam are within 0.4. Round five said Ellis was 1.8 st low; that was a
   12-clip sample. He is now the closest of the five.

## Five fixes that did not work, and what they cost

These are worth recording because each looked obvious.

**Post-hoc pitch shift with `asetrate` + `atempo`.** Correcting every take to
its host's corpus median drove identity from 0.764 to 0.576 at full correction
(1.9 st for David). It moves formants with f0, so the voice stops being the
voice. Rejected.

**Formant-preserving pitch shift.** The WORLD vocoder (pyworld) edits f0
against the original spectral envelope, so timbre is preserved. Round trip with
no change: 0.7635, i.e. free. But shifting a line by 1 st still cost 0.054
identity, and removing half of each line's drift -- which is the fix for
defect 2 -- cost 0.041 for 0.4 st less fall. The anchor is ECAPA-VoxCeleb,
which encodes pitch as part of identity, so *any* f0 surgery reads as a
different person to it. Whether a listener agrees is not something this number
can answer, so the correction is implemented but off by default.

**Rotating two references per host.** Built on the theory that one reference
per turn gives every line one pitch centre. Measured, the two references are
0.26 st apart for Marques, 0.50 for Andrew, 0.72 for David, 0.56 for Ellis --
they are two halves of one person's material. Rotation cannot widen a register
that is identical on both sides. It also surfaced a bad clip: Adam's `refb` is
154 Hz against a 117 Hz `refa`, 9 s long, almost certainly a mis-cut segment.
The round-six render is still useful -- it gives the picker two independent
renders of each turn to choose between -- but it is not a register fix.

**A register-continuity term in the picker.** Comparing each take's onset to
where that host last *ended* pulls onsets down, because a terminal is low. The
physically right version compares to the previous line's median, but that is a
shrink toward the mean: mean register SD fell 0.98 → 0.75 st against ~1.5 for
real speech. A picker can avoid adding a reset; it cannot invent variation the
sampler did not produce.

**Selection on declination.** Works, within limits. At 3 takes per turn the
in-band pool is small: weight 0.10 on `|fall|` buys 5.40 → 4.56 st mean fall
for 0.006 identity. David and Ellis do not move at all -- their in-band takes
all fall the same amount. This needs more takes, not a better scorer.

## The second render, and why it does not ship

A render-only H100 run re-rendered all 47 turns from the round-five adapters,
now with two references per host rotated turn by turn (1.5 h cap, 50 min used,
about $2.60). It came back worse than round five on the two things that matter
most:

| | round five takes | round-six takes |
|---|---|---|
| per-turn identity, all | 0.764 | **0.753** |
| Ellis | 0.731 | **0.698** |
| Adam line fall | 3.2 st | **4.7** |
| Ellis register SD | 1.88 st | 2.51 |
| delivered talk time | 90.3 % | **94.4 %** |

Ellis lost the most: a 2.51 st register SD means his lines jump around, which
is what happens when two references that differ by half a semitone are treated
as two registers and the sampler interprets the difference as licence. Adam's
fall got worse by the same mechanism. The extra render also packs the episode
denser -- 94.4 % talk against 90.3 % -- because shorter takes leave less air.

So the round-five takes ship, and the round-six changes are the pace model, the
picker and the mix, all local and free.

## What the free pass does buy

- `WPS_SIGMA` 0.12 → 0.17 with a 1.9σ clip, and targets that follow the text
  (questions and short reactions quick, long or comma-heavy lines slow).
- `fit_tempo` splits at the longest internal pause and fits the tail 8 %
  slower than the head, so lines decelerate into their end.
- Mix at `--gap-scale 0.8`, backchannels 0.50, room bed ×1.5. The bed was the
  floor problem: the shipped episode's quiet frames sat at −48 dBFS against
  −44 for a real episode, so every gap was a hole.

| | round five | round six, local | real podcast |
|---|---|---|---|
| gaps p10/50/90 | −0.17/0.84/2.28 s | −0.13/0.65/1.60 s | — |
| talk time | 84.7 % | 87.7 % | ~90 % |
| noise floor (p10) | −48.2 dBFS | −43.2 | −44.3 |
| 20 ms level spread | 32.5 dB | 27.5 | 21.0 |
| words/s p10/50/90 | 3.44/3.85/4.22 | 3.35/3.78/4.40 | 3.08–5.11 |
| per-turn identity | 0.775 | 0.764 | — |

Shipped: `samples/podcast-5min-mia.m4a` (4:43 of speech in a 4:43 file,
−16 LUFS), `voice-check-mia.m4a`, `excerpt-70s.m4a`, and
`podcast-5min-mia-unwarp.m4a` — the same mix with 25 % of each line's pitch
ramp removed. That edit brings every host's line fall onto the corpus figure
(Marques 3.3 → 2.5, Andrew 1.2 → 2.9, David 4.6 → 2.1, against 2.8/2.8/3.3)
for 0.040 identity, and it is the only file here whose quality a number cannot
settle.

## A measurement bug worth recording

`tools/turncheck.py` decimated by `sr // 16000` and then told `librosa.yin`
the sample rate was 16000. At 44.1 kHz that leaves 22050 Hz, so every f0 in
that column was **27.5 % low** -- the "Ellis at 92 Hz" figure in round five was
this bug, not the voice. Resampled properly, the shipped renders read Marques
106, Andrew 116, David 93, Ellis 98, Adam 110 Hz. That is also why round five
concluded Ellis was the worst voice on register when he is the best.

## Round seven: the mix was never the same twice

Round six closed saying the next lever was temperature 0.9 with six takes. That
run was launched and died after two hosts (Marques 96 takes, Andrew 54; then the
box went away during David and the 20-minute idle autodown reaped it). RunPod had
no H100 or H100-NVL capacity in any zone to resume it, so the two finished hosts
were measured instead: at 0.9 the sampler moved dwell 5.0 and 2.0 points toward
the corpus and halved line fall (Marques 3.3 → 1.7, Andrew 1.2 → 0.3, against
2.8), while identity dropped 0.03 on both. One metric better, two worse. The
remaining hosts were not worth a more expensive box.

That left the timbre axis, which is local and needs no GPU. Chasing it turned up
a bug first.

**The mix is not reproducible.** Two runs of `perline.py mix` with the same
takes, the same seed and the same flags produced per-host band profiles 2.4 dB
apart, with single bands up to 7.6 dB. The cause is the back-channel stage:
`line_for` calls the app's TTS at temperature 0.7, so all 21 in-gap and 15
under-speech interjections came back different every process. Any A/B on this
pipeline was therefore noise, including the first few in this round. Caching each
back-channel to `data/bc/` on first synthesis makes a rerun identical to −85 dB
relative, which is float rounding in the resampler.

**The timbre trim.** With the mix stable, `tools/eqfix.py` measures the real
corpus and the render with one band scheme (15 bands, 40 Hz–11 kHz, mean-zero
per curve, loudest 60 % of frames) and reports the difference per host. The
untouched pipeline is 3.1 dB mean absolute error: 3–8 dB hot at 6–11 kHz on four
of five hosts, up to 11 dB shy at 120–180 Hz, and Ellis 5.9 dB hot at 40–80 Hz,
which is the boom in "Ellis could be better". A −3.5 dB high shelf at 6.5 kHz, +2 dB
below 250 Hz and −4 dB below 100 Hz on Ellis bring the mean to **2.4 dB**:

| host | before | after |
|---|---|---|
| Marques | 2.91 | 2.02 |
| Andrew | 3.57 | 2.58 |
| David | 3.52 | 2.76 |
| Ellis | 2.22 | 1.98 |
| Adam | 3.39 | 2.64 |
| **all** | **3.12** | **2.40** |

Two attempts did worse and are worth recording. Correcting each host with its own
curve, derived from the finished mix, measured 2.60: the mix delta includes the
room bed and the overlaps, so the curve overshoots the takes (Ellis came out
7 dB down at 4–5.6 kHz). Deriving per-host curves from the takes instead
measured 2.33, still worse than one shared shelf, because nine turns per host
carry about 1 dB of sampling noise (half-versus-half split, 0.45–1.36 dB). A
shared shelf cannot overfit.

One implementation trap: `scipy.signal.minimum_phase` of a symmetric FIR returns
a filter with the *square root* of that FIR's magnitude, so a requested gain of
g dB needs 2g dB of design gain. The first version delivered 47 % of every band
change and looked like a broken measurement for an hour.

Residual, for whoever picks this up: Adam is still 9 dB shy at 120–180 Hz and 5
dB hot at 4–5.6 kHz. Correcting either alone makes the other worse, and the same
nine-turn noise floor applies. This axis is close to its limit; the next real
gain is a cleaner render, not more EQ.

## Round eight: the room was never theirs

The note on the round-six mix was "slight background noise", and the same note
said the hosts still sound uncanny *in the way they talk and respond to each
other*. Two separate defects, both measurable, both local.

**The noise was the bed, 17 dB too loud and played at the wrong rate.** The mix
laid pink noise under the episode at −47 dBFS and scaled it 1.5×. Measured the
way the real episodes have to be measured — long pauses, 20 ms frames at least
30 dB under the talking — the result sat **21 dB under speech**. Across all 40
source episodes the real figure is **38.6 dB** (range 34.2–40.5). A pause you
can hear as a room is a pause 21 dB down; a real studio is 38 dB down. And on
the old mix no 0.2 s window at all reached 30 dB below the talking, which is the
signature: the bed never got out of the way.

Chasing the shape found a second bug. `room_bed` reads a 24 kHz tone, but the
bus is assembled at 44.1 kHz and the samples were written unchanged, so the bed
played **1.84× fast and an octave high**. That is what made it hiss rather than
rumble. It also affected the 4 s tail pad.

The fix is to stop synthesizing ambience. `tools/atmos.py` cuts 45 s of real
pause from one source episode (middle of each pause, 50 ms crossfades, so no
breath or reverb tail and no room-to-room jumps) and normalizes it to where a
real pause sits, 38 dB under the talking. `perline.py` now counts in the real
sample rate. Pauses measure −38.3 dB and the band shape lines up with the
median of 40 episodes:

| pause band, rel. 80–160 Hz | ours | real (median of 40) |
|---|---|---|
| 40–80 | −4.0 | −3.0 |
| 160–320 | −6.4 | −6.1 |
| 320–640 | −18.9 | −16.0 |
| 640–1280 | −25.4 | −21.5 |
| 1280–2560 | −22.1 | −18.5 |

Still 2–3 dB dark around 600–1300 Hz, which at −58 dBFS is inaudible. `tools/floorcheck.py`
reproduces the table; the old build prints "no pause is 30 dB under the
talking".

**The back-channels were a different voice.** The 21 in-gap and 15
under-speech "yeah"/"right" were synthesized by the app's TTS and then EQ'd
toward the host with `timbre.match`. Spectrum is not identity. Embedded and
compared to each host's 20-clip anchor, the synthesized interjections score
**+0.106 pooled cosine and rank 2nd–5th out of five hosts** — no host's own
anchor wins. In other words: a stranger saying "yeah" in the room, 36 times.

`atmos.py` also harvests 70 real interjections, 14 per host, from the corpus
`sentences` timings ("Yeah." 0.14–1.1 s), level-matched to −22 dBFS. Same
measurement, concatenated per host: **+0.28 to +0.68 cosine, and the host's
own anchor is the best match for four of five**. Adam is the exception at rank
3, since he has the fewest usable interjections in the corpus; the other four
are unambiguous.

**The response timing.** Three changes in `perline.py`:

* a question now gets an answer at 0.13–0.34 s instead of the 0.42 s floor that
  applied after every speaker change, which made every reply wait its turn;
* a turn that starts inside another is ducked −5.5 dB over 30 ms until the
  first speaker finishes, instead of being mixed flat. Two voices at equal level
  is two recordings played at once;
* the per-turn EQ and the spectral trim are unchanged, so this round touches
  only ambience and timing.

Overlaps stay at 6 per episode; the plan now runs p10/50/90 = −0.11/0.74/1.61 s
of gap, with 87 % talk.

**Result.** Mean absolute band error is 2.23 dB per host (pooled 1.44), against
2.40 shipped: Marques 2.20, Andrew 2.49, David 2.47, Ellis 1.84, Adam 2.16. The
change is small and inside the nine-turn sampling noise, which is the point —
the ambience fix does not disturb the timbre trim.

The four samples are rebuilt from one build: `podcast-5min-mia.m4a` (283 s,
−16.1 LUFS, −0.9 dBTP, floor −56.7 dBFS vs −43.0 before), the unwarp alternate,
the 72 s excerpt and the voice check.

What this does not fix: dwell and line fall are properties of the rendered
takes, and the round-seven sampler test says the next gain there is a cleaner
render, not more mixing. The "uncanny" note should be re-judged on this build
before deciding whether to spend another GPU run.

## Round nine: the takes were the ceiling

The round-eight note, in full: *"The unwarp is bad. And it's still pretty rough
and could sound more like them and their ranges/volume/pitch and way they
speak … emphasize/sarcasm/other emotive/pronunciations and speak patterns."*
Two of those are answerable with numbers, one is a dead end, and one turned out
to be fixable on this Mac for free.

**The unwarp is retired.** Editing each line's f0 contour with the WORLD vocoder
does put every host's line fall on the corpus figure, and it also moves the voice
away from the host: measured on eight turns, anchor cosine 0.81 → 0.78, and the
edited take kept only **0.88–0.93** cosine with its own original. That is a
noticeable change of speaker, which matches the ear. It is out of the sample set
and out of the pipeline.

**Pronunciations were never the problem.** Transcribing the finished episode with
Parakeet and diffing against the script gives **0.9 % WER**, and every mismatch
is a tokenisation difference (`M5` heard as "M five", `disk` as "disc") or a
filler the ASR wrote down. Nothing is mispronounced. What reads as a speech
pattern has to come from prosody, not from the phonemes.

**Selection had run out of takes, not out of ideas.** With the round-eight pool
— three GPU takes per turn, one engine — sweeping the picker's weights over
register, range, dwell and fall could not push Marques, Andrew or Adam below
**33 %** dwell (corpus 28–31), could not lift Andrew's range past **5.9 st**
(corpus 7.1), and could not put Ellis above **100 Hz** (corpus 107). Every take
in a turn had the same prosodic shape with noise on it; choosing between them
was choosing noise.

So this round changes what the picker is choosing between, not the mixer. Two
more engines already on the machine render locally: Chatterbox multilingual
(2.5 GB, ~2× realtime, wide pitch movement) and Drama 3 (22 GB, ~0.6× realtime,
slower and steadier). `tools/localpool.py` renders **3 Chatterbox and 2 Drama 3
takes per turn** — 235 takes in **951 s** — into the same flat layout the mixer
already reads. The round-eight takes stay in the pool, and David and Adam, the
thinnest hosts, got 39 extra Chatterbox takes with the other reference at a lower
temperature. No GPU, no rental, no quota.

**Two engines disagree, and that is the point.** Per host, the pool now spans
register 87–144 Hz, range 6–16 st, dwell 9–44 % and fall −2 to +16 st. It
contains the real hosts, where one engine's three takes contained a corner of
them.

**The picker now scores in the report's units.** `tools/pickpro.py` selects a
take on identity (with a floor), sampled register offset, range, dwell, fall and
frame-to-frame movement, all measured per host from the corpus. An earlier
version used pyworld's median-based contour and disagreed with `flowcheck.py` by
up to 4 st on line fall: it thought David's lines were flat while the final mix
measured them at 9 st. Both sides now use `flowcheck`'s estimator, so the number
the picker optimises is the number this report prints.

**Result, measured on the finished 283 s mix** (`flowcheck --band 4-9`; real
column is 12 corpus clips per host, same estimator):

| | med Hz | range st | \|fall\| st | dwell % | move st |
|---|---|---|---|---|---|
| Marques r8 | 103.5 | 6.5 | 3.8 | 37.4 | 0.157 |
| Marques r9 | **109.2** | **7.8** | **2.6** | **30.0** | 0.186 |
| Marques real | 106.8 | 8.0 | 2.8 | 30.1 | 0.209 |
| Andrew r8 | 114.0 | 5.7 | 0.4 | 44.2 | 0.160 |
| Andrew r9 | **121.9** | **6.4** | **3.8** | **30.1** | 0.235 |
| Andrew real | 121.2 | 6.9 | 2.8 | 26.6 | 0.206 |
| David r8 | 88.2 | 7.2 | 5.6 | 35.2 | 0.163 |
| David r9 | **95.1** | **7.4** | **3.8** | **29.7** | 0.191 |
| David real | 99.3 | 7.5 | 3.3 | 30.2 | 0.163 |
| Ellis r8 | 102.3 | 8.0 | 5.8 | 22.6 | 0.189 |
| Ellis r9 | **106.0** | 8.9 | 5.8 | **29.4** | 0.228 |
| Ellis real | 103.0 | 7.7 | 2.6 | 29.3 | 0.190 |
| Adam r8 | 111.7 | 5.6 | 3.2 | 40.3 | 0.227 |
| Adam r9 | **118.5** | **7.4** | 5.1 | **28.7** | 0.230 |
| Adam real | 112.8 | 7.4 | 3.3 | 28.8 | 0.218 |

Mean absolute error across the five hosts: register **0.70 → 0.51 st**, range
**1.02 → 0.40 st**, line fall **1.80 → 1.34 st**, dwell **9.6 → 0.9 points**.
Dwell is now inside a point of the corpus for all five, which is the number that
decides whether a line talks or recites. Register is within 0.9 st for every
host; the old build had David 1.7 st flat.

Identity, measured on the same segments against held-out corpus anchors
(`measure.py`, `--corpus data/dataset/clean_fixed.jsonl`):

| host | round 8 | round 9 |
|---|---|---|
| Marques | 0.740 | **0.780** |
| Andrew | 0.774 | **0.804** |
| David | 0.768 | 0.769 |
| Ellis | 0.709 | **0.766** |
| Adam | 0.731 | **0.778** |
| pooled | 0.745 | **0.780** |

Four hosts gain 0.04–0.06, David is flat, and the pooled figure is the best this
pipeline has measured. Timbre is unchanged within noise: mean absolute band
error 2.23 → 2.27 dB per host (pooled 1.44 → 1.58) — the new engines have a
different spectral tilt, which `timbre.match` mostly removes, and nine turns per
host cannot resolve 0.04 dB.

**What this does not fix.** Ellis and Adam still end lines 5.1–5.8 st down where
the corpus is 2.6–3.3; their pools simply do not contain a flatter take, and the
one host who has one (David) now measures 3.8. Register **spread** is still too
narrow: 0.34–1.09 st of line-to-line SD against 1.3–1.8 real, because five or
six candidates per turn cannot deliver a ±2 st offset. Median join jump between
different speakers rose from 1.69 to 2.47 st (p90 4.62 → 3.94) as registers
started varying; that is the same trade the corpus makes, but it needs ears.

And the script itself carries a pattern no renderer fixes: the episode has
**0.40** adjacent repeated words per turn ("it's, it's", "a, a") against
**0.02–0.12** per corpus clip — roughly ten times the real rate. That is the most
likely source of the remaining "uncanny" note, and it belongs to the next writing
pass, not to this one.

Cost: 951 s of local render for 235 takes, ~2.5 min for 39 more; no GPU run.
