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
being read as "m five".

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
WER is unchanged at 4.1 % — the pauses cost nothing. The shipped one-pass
alternate is that file retimed 0.90× to 3.7 words/s of speech, 304.9 s.

**And they are clean.** 2.1 % WER on the 7B, no mispronounced words. The 1.5B
is worse than the per-line build on intelligibility too.

## What ships

- `podcast-3host-mia.m4a` — 296 s, per-line build. Identity 0.789, register
  within 0.7 st, dwell within 5 points, noise floor −54 dBFS. The best-sounding
  measurement in this repo so far.
- `podcast-3host-onevoice.m4a` — 305 s, VibeVoice 7B in one pass, with the
  director pass (real room tone in the gaps) and a 0.90× retime. Spectrally
  the most convincing audio here, pitched less like the hosts.
- `excerpt-3host.m4a` — 60 s of the first, for a quick A/B.

## Where this points

The two builds fail in opposite directions, and that suggests the next
architecture rather than another round of tuning:

1. **Style from the dialogue model, timbre from the identity model.** Render
   the conversation once with VibeVoice to get its timing, emphasis and
   spectrum; then re-synthesize each turn with IndexTTS-2.5 using the host's
   clip as the timbre prompt and that turn's VibeVoice audio as the emotion
   prompt. IndexTTS-2's whole claim is that those two are separable. This keeps
   the flow and fixes the register.
2. **A director pass, not a mixer.** Even with one-pass audio, turn boundaries
   need 0.3–0.6 s of real room tone and the pace needs a global 0.85×. That is
   the same room-tone machinery from round eight, applied once to a continuous
   render instead of forty-seven times to clips.
3. **Full duplex is the companion, not the podcast.** Moshi/PersonaPlex solve
   back-channels, barge-in and pause handling by learning them, and they are the
   right answer for Mia talking live. They are the wrong tool for a five-minute
   produced episode, which needs to be repeatable and editable.
