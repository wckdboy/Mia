# Three hosts, and a model that speaks the whole conversation

The cast is now Marques, Andrew, David. That is a product decision (three
voices that already measure well, one fewer thing to get wrong) and it opened a
door: every dialogue-native TTS model ships with a 4-speaker limit, and every
one of them was previously ruled out by a fifth host.

This round asks a different question from rounds one to nine. Those all asked
*how do we render one line better*. This one asks whether the line is the
right unit at all.

## What is actually available in 2026

**Long-form dialogue TTS.** Two open models synthesize a whole multi-speaker
conversation in one context:

| model | speakers | length | licence | EN clone SIM | EN WER |
|---|---|---|---|---|---|
| [VibeVoice](https://github.com/microsoft/VibeVoice) 1.5B / 7B | 4 | 90 min | MIT | — | 1.29 % |
| [MOSS-TTSD](https://github.com/OpenMOSS/MOSS-TTSD) v1.0 | 5 | 60 min | — | 0.72 | 9.4 % |

VibeVoice's trick is a pair of continuous tokenizers at 7.5 Hz instead of the
usual 25–75 Hz codec, so an hour of audio fits in a 64K context. MOSS-TTSD gets
five speakers and worse intelligibility. NotebookLM, for comparison, still does
the thing this repo has been doing: LLM writes a two-host script, each line goes
to TTS, the clips are stitched ([Podcastify's 2026 writeup](https://podcastify.io/blog/ai-audio-overviews)).

**Cloning and control.** Zero-shot cloning from 3–10 s is now table stakes.
The interesting axis is control: [IndexTTS-2.5](https://huggingface.co/IndexTeam/IndexTTS-2.5)
disentangles timbre from emotion and accepts a style prompt plus a duration
target; [Qwen3-TTS](https://huggingface.co/Qwen) 1.7B takes natural-language
direction ("very happy and excited"); Chatterbox Turbo is 350M and MIT.

**Full duplex.** [Moshi](https://github.com/kyutai-labs/moshi) (7B, Mimi codec,
160 ms theoretical / ~200 ms practical latency) listens while it speaks, so
turn-taking is learned rather than scheduled. [PersonaPlex](https://research.nvidia.com/labs/adlr/personaplex/)
adds role text plus a cloned voice on top of Moshi, and is evaluated on
[Full-Duplex-Bench](https://arxiv.org/abs/2503.04721) for pause handling,
back-channels and interruption. That is the Mia companion's problem, not the
podcast's.

**The practical finding.** All of it is already installed here. `mlx_audio`
0.6.10 ships `vibevoice`, `moss_tts` (including the TTSD dialogue model),
`indextts`, `qwen3_tts`, `chatterbox_turbo`, `higgs_audio_v3`, `sesame`,
`maya2`, `pocket_tts` and a `sts/moshi` path. No GPU rental is needed to test
any of them on this Mac.

## The three-host script

The old script was written for the mixer: every line a clean, complete
sentence. Measured against the hosts' own clips it was doing two things people
do not do. It repeated adjacent words (`it's, it's`) 0.40 times per turn against
0.02–0.12 in the corpus, and it used almost none of the fillers the hosts
actually use.

The new script is `data/hifi/episode-dam.json` (scripts are generated at
runtime, so it lives with the episode data rather than in the repo). It is
written from their corpus stylometry: median clip 19–21
words, `like` at 24–28 per 1000 words, `i think` 2–4 per 1000, and almost no
`here's the thing` / `to be fair` (zero occurrences in 80k words of Marques).
It keeps the beats they actually take — Marques frames and asks who it is for,
Andrew reduces everything to one number, David brings a test he ran at home —
and it is specific: the M5 is 14-inch only, one chip, 16 GB base, $1599
unchanged, no M5 Pro or Max yet. Andrew gets the price wrong and David corrects
him; that is the kind of thing that happens on a real show.

1,006 words, 42 turns, no adjacent repeated words.

## The test

Same script, three renders:

1. **Per-line** — Chatterbox and Drama 3 takes rendered locally, chosen per
   turn against corpus prosody, mixed with the round-eight recipe (room tone,
   back-channels, overlaps, shelves).
2. **VibeVoice 1.5B** — one pass, three 22–26 s reference clips.
3. **VibeVoice 7B** — same, larger model.

VibeVoice timings come from forced alignment (`tools/alignplan.py`,
Qwen3-ForcedAligner), because a one-pass model does not emit a plan; the
per-turn cut is recovered and then fed to the same measuring tools.

| | per-line | VibeVoice 1.5B | VibeVoice 7B |
|---|---|---|---|
| render time | 15 min local (+35 s pick) | **2.0× realtime** | 0.56× realtime |
| duration | 296.1 s | 235.5 s | 248.0 s → **304.9** with the director pass |
| pace (wps median) | 3.70 | 4.24 | 4.12 → 3.50 |
| identity | **0.789** | 0.749 | 0.768 |
| band error | 2.13 dB | 1.05 dB | **1.10 dB** |
| register error (Marques/Andrew/David) | **0.65 / 0.02 / 0.23 st** | 2.99 / 0.80 / 2.06 | 1.84 / 0.26 / 2.33 |
| line fall (corpus: 2.8 / 2.8 / 3.3 st) | 5.6 / 0.6 / 4.1 | 11.7 / 4.7 / 8.5 | **3.6 / 4.4 / 4.5** |
| dwell (corpus: 30.1 / 26.6 / 30.2 %) | **29.5 / 27.0 / 24.8** | 19.3 / 24.6 / 26.6 | 23.6 / 24.2 / 28.0 |
| gap p50 | 0.53 s | 0.03 s | 0.08 s → **0.45 s** |
| overlap | 9 | 0 | 0 |
| noise floor | **−54.3 dBFS** | −42.9 | −46.2 → **−60.3** |
| WER round-trip | 3.8 %* | 11.2 %* | **2.1 %** |

\* the 1.5B figure is inflated by a script revision made after that render
started; the 3.8 % is almost entirely numerals (`16`, `120`, `153`) and `M5`
being read as "m five". Register error here is against the corpus medians used
in round nine; re-running the current flowcheck estimator on the saved 7B
render gives 1.9 / −0.8 / 2.1 st.

## What the numbers say

**Dialogue models clone timbre, not register.** Both VibeVoice sizes place
Marques 1.8–3.0 st above his own median and David 2.1–2.3 st above his, while
Andrew lands within 0.3 st. The reference clips are correct — Marques' is
110 Hz, David's 95 Hz — so the model is not copying the reference's pitch; it
imposes its own "podcast host" delivery. This is the single biggest reason the
one-pass build does not yet sound like them.

**They get the spectrum nearly free.** 1.05–1.10 dB mean band error against
2.13 for the mixed per-line build, before any trim at all. Trained end-to-end
on podcast recordings, the model emits the room, the mic and the tilt together.
That is what rounds six to eight were chasing with shelves.

**They do not pause.** Median gap 0.03–0.08 s, 98 % talk, no overlaps. Real
episodes sit at 0.5–0.7 s median gap and 87 % talk. The result is fluent but
relentless, which is the "too fast" note in a different costume.

That one is fixable without touching the model. `tools/director.py` cuts the
render at the aligned turn boundaries and lays real room tone from the source
episodes into the gaps, 0.3–0.85 s, crossfaded. On the 7B render it moves talk
from 97.9 % to 82.8 %, the floor from −46.2 to −60.3 dBFS, and the whole-file
WER is unchanged at 4.1 % — the pauses cost nothing. The shipped
one-pass is that file retimed 0.90× to 3.7 words/s of speech, 304.9 s.

**And they are clean.** 2.1 % WER on the 7B, no mispronounced words. The 1.5B
is worse than the per-line build on intelligibility too.

## The two-stage build

The argument above was testable without renting anything, so it was built:
`tools/twostage.py`. VibeVoice 7B renders the conversation once (unchanged),
`alignplan.py` recovers the turns, and each turn is then re-synthesized by
IndexTTS-2.5 with two separate prompts — the host's corpus clip for timbre and
that turn of the VibeVoice render for emotion — plus `target_duration` set to
the VibeVoice turn.

IndexTTS-2.5 is not in `mlx_audio`; the installed port is the 1.x conformer
model, which takes a single prompt. The 2.5 port is
[vanch007/mlx-indextts2](https://github.com/vanch007/mlx-indextts2) (MIT), and
the converted fp16 weights are 4.5 GB. It runs here at 0.5–1.4× realtime; the
whole 42-turn script takes 8 minutes.

| | per-line | VibeVoice 7B | two-stage |
|---|---|---|---|
| duration | 296.1 s | 304.9 s | 310.3 s |
| identity | 0.789 | 0.768 | **0.784** |
| band error (4–9 kHz) | 2.13 dB | 1.10 dB | **0.72 dB** |
| LTAS error (7 bands, 0–16 kHz) | 1.96 dB | 0.71 dB | **0.70 dB** |
| median f0 vs corpus (M/A/D) | 110.9 / 121.0 / 98.0 | 118.8 / 119.4 / 113.7 | 117.1 / 117.1 / 97.2 |
| line fall (corpus 2.7 / 2.2 / 2.6 st) | 5.6 / 0.6 / 4.1 | 3.6 / 4.4 / 4.5 | **4.1 / 2.6 / 2.4** |
| dwell (corpus 31.2 / 31.0 / 29.5 %) | 29.5 / 27.0 / 24.8 | 23.6 / 24.2 / 28.0 | 33.3 / 35.3 / 34.6 |
| gap p50 | 0.53 s | 0.45 s | 0.75 s |
| noise floor | −54.3 dBFS | −60.3 dBFS | −55.5 dBFS |
| WER, content* | 4.3 % | **2.3 %** | 4.9 % |

\* whole-file Parakeet round-trip. Plain word error is 6.4 / 3.6 / 12.4 %;
after canonicalizing contractions and numerals it is 4.3 / 2.3 / 4.9 %.
IndexTTS expands every contraction ("it's" → "it is") and reads digits aloud,
so the raw number says more about text normalization than about misreads. There
is no multi-word substitution across 42 turns. (One ASR run drops a whole line
at a 20 s chunk boundary; it comes back at 8 s.)

**The split works.** Identity 0.784 is within noise of the best per-line build
(0.789) and above the one-pass (0.768), while band error drops to 0.72 dB —
better than either. It is the first build that is not trading one for the other
— by measurement. By ear it is not, which "Choosing the base" decides below.

**Alpha is a pitch dial.** The emotion prompt carries VibeVoice's register with
its emphasis. On Andrew, alpha 0.0 / 0.25 / 0.5 / 0.7 lands at 109–115 / 108–114
/ 112–115 / 118–120 Hz, and his corpus median is 120.6. On Marques the same
knob goes the wrong way (his VibeVoice turns sit at 118–140 Hz), so the build
uses per-host values: Marques 0.40, Andrew 0.70, David 0.55.

**The reference clip matters more than the model.** Andrew's `refa` and `refb`
are both his, but `refb` scores 0.949 against his corpus anchor versus 0.927,
and switching his prompt to it moved the build's Andrew identity from 0.728 to
0.753 and his dwell from 42 % to 35 %. The prompt is the speaker now; picking
it against held-out audio is worth more than another alpha sweep.

**The mixer's shelves were Chatterbox's.** The round-eight mix applies
−3.5 dB at 6.5 kHz to tame Chatterbox's top. On a 22 kHz vocoder with no
content above 11 kHz that cuts the last air the model has: band error 1.9 dB,
−5.9 dB at 10–16 kHz. Dropping the shelves and adding +1.5 dB at 10 kHz takes
it to 0.72 dB. Pacing is VibeVoice's (tempo 0, so the fitted durations stay)
with one global 0.90×, exactly like the one-pass alternate.

## What the mixer got wrong

The first cut of this build was heard as "clipping when transitioning between
voices, and chit-chatter in the background". Both were real, both were in the
mixer, not the model.

**The joins.** Every clip was normalized to −20 LUFS and faded over 6 ms. On
the delivered file the largest sample-to-sample step at a turn boundary was
0.44 of peak, and four of the forty-two clips ended still 8–16 dB above their
own floor (the tail of the emotion prompt). Fades are 20 ms now, and the
talk-over duck ramps over 60 ms instead of 30. The largest step at a join is
0.15 of peak. For scale: 93 % of the corpus clips contain a sample step above
0.4 × peak somewhere, so the number alone proves little — but 0.15 at every
edit point is what a boundary should look like.

**The chatter.** `build()` cuts real "yeah"/"right"/"mm-hm" interjections from
each host's own recordings and drops them into gaps *and under speech* — 24 in
gaps and 15 under talking in this episode. It was meant to make the room feel
alive; heard on speakers, it is three people murmuring behind the person
talking. `--backchannels 0` now renders the cut with none: pauses carry room
tone and breath, not voices.

**The room.** Not a big tail, a coherent one. The reverb is 0.35 s at −17 dB
with the floor at 1.05×, all voices through the same two early reflections and
the same tail, so a stop decays into the space instead of ending. Floor is
−55.5 dBFS with the per-mic self-noise at −63 dBFS: a treated room with the
door shut, no hiss band above it.

**Overlaps are off.** Seven of the forty-two turns used to start inside the
previous one. The duck made it legal but it still reads as an edit when a
separate take cuts in; `--no-overlaps` puts a real gap after every speaker
change (0.47 s at p10) and costs 3 points of talk density.

## Two attempts that did not ship

Both targeted the same complaint — the clone holds a line flatter than the hosts
do (dwell 33–36 % against 29–31 %) and moves less from low to high.

**Pitch-span transfer** (`tools/perform.py`): per turn, stretch the clone's
WORLD f0 contour about its own median to the span VibeVoice used, capped at the
host's corpus span. It works on the measurement — dwell 30.8 / 30.3 / 29.1 %,
against 31.2 / 31.0 / 29.5 in the corpus, and level range 23 → 26 dB — but it
sounded *worse*. The vocoder is the cost, not the pitch move: a resynthesis
with no pitch change at all scores 0.842 → 0.811 on Marques (0.794 at the
default 10 ms frames), and 35 of 42 turns needed it. Identity 0.785 → 0.762.
Held as `podcast-3host-twostage-dry.m4a` for the A/B.

**Level-envelope expansion** (same tool, `--dyn`): a 1.3× expander on the 20 ms
RMS envelope. It raises the loud syllables and drops the quiet ones, which is
exactly where fricatives live: band error 0.72 → 1.02 dB with the same mix.
Dropped.

The lesson is the same one round eight taught: anything that re-synthesises or
re-shapes the waveform costs more than it buys. If the range is going to be
fixed it has to come from the model — per-turn emotion labels, or a stronger
emotion prompt — not from a vocoder on top.

## Choosing the base: the one-pass wins by ear

The two-stage measures better on identity and band error and yet, in the room,
the one-pass sounds like the hosts and the two-stage sounds like three good
impressions. That is the part the measurements cannot see. IndexTTS re-voices
each turn with its own performance: right timbre, right duration, flatter
dynamics, 22 kHz vocoder. The one-pass gets timbre slightly wrong and the
performance right, and performance wins.

So the one-pass is the shipped sound and the two-stage is the alternate. The
runs on the v1 script, and the rewrite on the prompts that ship, all measured
the same way:

| run | reference | identity | median f0 (M/A/D) | verdict |
|---|---|---|---|---|
| 7B, v1 script | `refa`, 21–26 s from the source episodes | 0.768 | 121.8 / 115.9 / 111.9 | shipped until the rewrite |
| `refb` | the second source clip | 0.470 | — | voice swap: a turn of Andrew's answered in David's voice |
| `refc` | top 4 corpus clips by identity, 20 s | 0.783 | 115.9 / 141.2 / 101.1 | best identity, Andrew +2.9 st |
| `refd` | `refc` filtered to ±1.2 st of the host's median | 0.749 | 113.7 / 152.9 / 101.9 | worse |
| cfg 1.8 | `refa` | 0.763 | 121.2 / 81.9* / 83.0* | no |
| seed 1 | `refa` | 0.759 | — | no |
| 7B, rewrite | `refc` | 0.772 | 105.7 / 117.6 / 94.5 | ships |

\* `measure.py`'s yin median, not the flowcheck estimator; not comparable down
the column, only across rows. The v1 row is 0.792 for Andrew on the same
estimator.

Two things fall out of this. Reference choice moves **register** far more than
it moves identity: Andrew lands at 141 or 153 Hz from prompts whose own clips
are 116–129 Hz, and no identity score predicts it. And identity does not rank
the runs the way the ear does — on the v1 script `refc` was the highest-scoring
build on this page and lost the A/B to `refa`.

The rewrite flipped that. Shorter turns pull `refa` down to 0.725 identity; on
the same script `refc` holds 0.772 on the shipped uncut chain (0.763 with the
seam cuts), and because its clips sit closer to each host's own median it also
closes the register gap: −0.6 / −0.5 / −0.9 st against +1.9 / −0.7 / +2.1 for
`refa` on v1. So the shipped cut uses `refc`, and the earlier pitch paragraph
describes the v1 build rather than this one.

The register result is better, not dependable: the same `refc` clips put
Andrew at 141 Hz (+2.9 st) on the v1 script and at 117.6 Hz on the rewrite.
Nothing in the reference predicts which. A vocoder on top is what the last two
rounds tried and it sounds worse; the honest fixes are (a) a source clip where
Marques and David sit lower, or (b) a model that takes a pitch hint, which in
2026 means Qwen3-TTS's natural-language direction ("lower, more relaxed").

## The join was the director, not the model

The one-pass model never splices. Our post-pass did. `director.py` cut at the
forced-alignment boundary, kept 100 ms of tail and 80 ms of head, and inserted
recorded room tone at −34 dBFS. With real gaps of 30–80 ms, the padding
crossed into the neighbouring turn (at one boundary the audio is −18 dBFS right
on the cut), and the tone sat about 20 dB above the model's own floor. Every
join was therefore a stutter plus a room that got louder for half a second.

`tools/seam.py` cuts at the quietest sample near the boundary, takes no
padding, and fills the longer pause with flat 60 ms windows taken from the
render's own silence, normalised to the level of the cut points. Both sides of
a join are then the same voice in the same room. At the cut itself the sample
step is at most 0.004 of peak (median 0.002); the old director pass measured
0.123 there. On the seam build that gives 285 s, identity 0.763 across the
51 turns long enough to embed, 81 % talk, gap p50 0.56 s. Two boundaries in
this render have no quiet run at all (the turns truly touch); those are left
uncut rather than opening a word. The v1 cut is kept as
`podcast-3host-onevoice-v1.m4a`, and its old-director version as
`podcast-3host-onevoice-director.m4a`, for the A/B.

### The render already pauses

`seam.py` was the right fix for the 42-turn v1 cut: the model's own gaps are
short and that performance was relentless. On the 52-turn rewrite the same
pass overcorrects. The direct render already carries 10.4 s of pauses across
51 boundaries — median 0.16 s, p90 0.40 s — and after the 0.90× retime that is
0.18 s and 0.44 s, 95.5 % talk. Cutting every boundary and replacing that
rhythm with 0.30–0.70 s of flat room puts a hole after nearly every line,
which is the choppiness. The shipped cut now leaves the pauses alone: 258 s,
identity 0.772 (up from 0.763 with the cuts), 3.74 words/s, 95.5 % talk, gap
p50 0.16 s. The seam build is kept as `podcast-3host-onevoice-seam.m4a`; it
is the one to use if the uncut flow reads too fast, but not as the default.

### What the systems that sound human do

- **NotebookLM** sends the whole two-host script to Gemini's multi-speaker TTS
  in one request (`multiSpeakerVoiceConfig`, one voice per speaker) and gets one
  continuous audio stream back. There are no per-turn files to join, which is
  the entire trick. The API limit is two speakers.
- **Gemini Live** is speech-to-speech: audio tokens go into the same model
  that produces the reply, so there is no text→TTS boundary at all. Turn
  taking, overlap and barge-in are learned, not scheduled.
- **Sesame CSM** is one Llama backbone plus a Mimi RVQ decoder conditioned on
  the previous turns' *audio*, so prosody and timing carry across a turn
  boundary. It is still turn-based and still needs an LLM for the words, but
  the next turn starts from how the last one sounded.
- **VibeVoice / MOSS-TTSD** do the same thing for a whole episode in one
  context. VibeVoice's own inter-turn gap is part of the generated stream;
  the seam only appeared when we cut it.

The common rule: the room is continuous and nobody re-normalises a turn. If a
cut is unavoidable, cut in the room, at the quietest sample, and fill with the
same room at the same level — which is what `seam.py` now does.

## The script, rewritten to the way they actually talk

The first script was 1,006 words in 42 turns, a 25-word median turn against
19–21 in the corpus, `like` at 0.9 % of words against 2.1–2.6, and almost no
`I think` or `you know`. It read like a column with names attached: a spec
walk-through, then a buy-advice segment, then a gadget segment that arrived
from another show.

The content rewrite is 940 words in 52 turns, 18-word median, `like` 1.7 %,
`I think` and `you know` both 2.1 per 1,000. It keeps the beats that worked
(the price hold, the missing 16-inch, the fan recording, "the most expensive
Air") and adds the argument the first cut lacked: this is the most AI laptop
Apple ships with the least AI amount of memory, and the chip is ready for
models that do not fit in sixteen gigs. That gives the last third a thesis
instead of a storage price list. Andrew's contrarianism now costs him
something — he bought the M4 in August, his brother bought one on his
recommendation, and the button is the Zoom call from earlier.

### The rhythm pass

The content was fixed; the performance was still even. That cut was 52 turns
that alternated almost perfectly (two same-speaker runs in 52 turns), only 3
questions, no exclamations, and a turn-length CV of 0.47. Every host got one
tidy paragraph at a time. That is what "too consistent / robotic" sounds like.

`tools/scriptcheck.py` turns the four habits into numbers: rhythm,
turn-taking, stakes and repeated openers. The shipped script is 866 words in
67 turns with a CV of 0.80, 31 % short turns, 8 questions, 3 exclamations, 5
speaker runs (max 3), and no opener used more than four times. It is shorter
than the 940-word version and feels longer, because the reactions replaced
explanation:

> **David:** I'm one of them.
> **David:** It's a very small club.
> **David:** Ran Whisper large on a two hour interview last week. On battery.

and

> **Marques:** The fan is the whole difference, though.
> **Marques:** I exported a forty minute timeline on the M5, on battery, in a
> hotel room. The fan never came on. Not once.

The rules are in `studio/SCRIPTING.md`; the checker is the same one
`studio.py check` runs before it spends eight minutes rendering.

Two facts were wrong in v1 and are fixed: the 2 TB upgrade is $600, not $800,
and the launch is October 2025, so the "in twenty twenty six" line is gone.
Timing, price, bandwidth, core counts and the missing Pro/Max were checked
against the launch coverage.

The voice did not come for free. With the old `refa` prompts the new script
measured 0.725 identity, the short turns dragging the embeddings down and the
timbre drifting; the corpus-clip prompts (`refc`) on the same script measure
0.772 with register −0.6 / −0.5 / −0.9 st against the corpus medians. That is
why the shipped cut uses `refc` even though the previous, longer script
preferred `refa`. `podcast-3host-onevoice-v1.m4a` is the old script on the old
prompts, for the A/B.

## The studio

Everything above lived in `/tmp` and one-off commands. `studio/` is the
package: a voice pack (`voices/waveform3.json` plus the three 20 s
references), the M5 episode, an episode template and a plain-text template.
`tools/studio.py` runs the shipped chain in one command — validate and score
the script, one VibeVoice pass, align, optionally seam, retime, master, and
write the m4a, transcript and a manifest with the model, seed, refs and
hashes. `tools/scriptcheck.py` is the script linter behind `studio.py check`.

The app's Podcast mode stays the fast path (Chatterbox, two voices, ~45 s).
The studio is the quality path: three cloned hosts, one continuous take,
about nine minutes for a four-minute episode on an M5 Pro. The defaults are
the take that shipped: 7B, `refc`, no cuts, 0.90×, −16 LUFS.

### The studio cut

The first render through the package is also the rhythm pass above: 866 words,
67 turns, 271.7 s. The render itself was 244.5 s in 466 s (0.52× realtime);
alignment and mastering add about two minutes.

| what | studio cut | previous 940-word cut |
|---|---|---|
| duration | 271.7 s | 258.6 s |
| script checks | 10 / 10 | 5 / 10 |
| turn-length CV | 0.80 | 0.47 |
| short turns | 31 % | 6 % |
| speaker runs | 5 (max 3) | 2 (max 2) |
| plan talk | 92.2 % | 95.5 % |
| gaps p50 / p90 | 0.16 / 0.76 s | 0.16 s / — |
| identity, turns ≥ 8 words | 0.771 / 0.828 / 0.758 | 0.772 pooled |
| identity, all turns | 0.700 | — |
| register, turns ≥ 8 words | +1.0 / +1.0 / +1.8 st | −0.6 / −0.5 / −0.9 |
| WER, whole file | 3.3 % | 3.3 % |

The all-turn identity is not comparable: a four-word "No." or "I did." gives
the speaker embedder almost nothing, and those turns measure 0.533 while turns
of eight words or more measure 0.786 pooled. On the same length band the
timbre is where the previous cut left it. The register is 1–2 st higher,
which is the performance: more exclamations, more reactions, a more animated
read. That is the trade the rhythm pass makes, and it is the one thing to
judge by ear.

`excerpt-studio.m4a` (91 s) is the same buy-advice beat as
`excerpt-onevoice.m4a` (78 s), so the two scripts can be compared without
listening to two full episodes. It is longer because the reactions are turns
now, not commas; the speech itself runs at 3.74 words/s before the 0.90×
retime.

## What ships

- `podcast-3host-studio.m4a` — 272 s. The studio cut: the 866-word rhythm
  pass, 67 turns, VibeVoice 7B in one pass with the `refc` prompts, no cuts,
  retimed 0.90×. The performance is the model's; the script is what changed.
- `excerpt-studio.m4a` — 91 s, the buy-advice beat from that cut, same beat
  as `excerpt-onevoice.m4a`, for the script A/B.
- `podcast-3host-onevoice.m4a` — 258 s. The previous cut: the 940-word
  script, VibeVoice 7B in one pass with the `refc` prompts, no cuts, retimed
  0.90×. Identity 0.772, register −0.6 / −0.5 / −0.9 st, 95.5 % talk, 0.16 s
  median gap.
- `podcast-3host-onevoice-seam.m4a` — 285 s, that render with `seam.py`
  gaps: identity 0.763, 81 % talk, 0.56 s median gap. The gap A/B.
- `podcast-3host-onevoice-v1.m4a` — 296 s, the v1 script on the old
  `refa` prompts, for the script A/B.
- `podcast-3host-onevoice-director.m4a` — 305 s, v1 with the old director
  pass, kept for the join A/B.
- `podcast-3host-twostage.m4a` — 310 s, the alternate. VibeVoice's timing,
  each turn re-voiced by IndexTTS-2.5 in the host's own clip: identity 0.784,
  band error 0.72 dB, floor −55.5 dBFS, WER 4.9 %. Measurably closer, audibly
  stiffer.
- `podcast-3host-twostage-dry.m4a` — 300 s, that build before the joins,
  chatter and room were fixed. Kept for the A/B.
- `podcast-3host-mia.m4a` — 296 s, per-line build. Identity 0.789, register
  within 0.7 st, dwell within 5 points, noise floor −54 dBFS.
- `excerpt-onevoice.m4a` (78 s), `excerpt-onevoice-seam.m4a` (86 s) and
  `excerpt-onevoice-v1.m4a` (78 s) — the buy advice through “everybody’s on a
  video call”, uncut against seam against the v1 script; also
  `excerpt-onevoice-director.m4a` (55 s) for the old join A/B, and
  `excerpt-twostage.m4a` (53 s) for the two-stage.

## Where this points

1. **Register and range are the last measured gap.** In the shipped one-pass
   Marques sits 1.9 st high and David 2.1 st high; across every build, every
   host holds pitch 4–6 points flatter inside a line than the corpus. WORLD
   cannot fix either without being heard as worse, and a re-voice fixes
   register at the cost of the performance. So the next attempt is a model that
   takes a pitch hint (Qwen3-TTS's "lower, more relaxed") or a lower-pitched
   source clip, not another vocoder.
2. **The emotion prompt is already a style control.** `--alpha`, a 2–4 s
   emotion clip, and IndexTTS's eight emotion names are three ways to say the
   same thing. The next script-level gain is per-turn emotion *labels* (sarcasm
   on David's corrections, excitement on Andrew's price), not a stronger global
   blend.
3. **Full duplex is the companion, not the podcast.** Moshi/PersonaPlex solve
   back-channels, barge-in and pause handling by learning them, and they are the
   right answer for Mia talking live. They are the wrong tool for a five-minute
   produced episode, which needs to be repeatable and editable.
