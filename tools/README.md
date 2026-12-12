# Podcast → cloned cast tools

Four small tools that take a podcast you like and turn it into a cast Mia can
write and voice forever, entirely locally.

```
feed_dl.py  →  diarize.py  →  infinite_cast.py  →  /api/podcast
  audio        who spoke        cloned voices         infinite episodes
```

| tool | what it does |
|---|---|
| `feed_dl.py` | Downloads episodes from the Waveform podcast feed as 24 kHz mono WAV. ~2 min for a 100 min episode. |
| `waveform_dl.sh` | yt-dlp equivalent (any YouTube channel/playlist), with archive, date filters and time ranges. |
| `diarize.py` | Splits audio into per-speaker clips using ECAPA embeddings + cosine clustering. No HF token, no gated models. |
| `identify_hosts.py` | Finds who is who: transcribes the intro, slices each "I'm David" to the sentence, and matches it to a speaker cluster. |
| `infinite_cast.py` | Registers each speaker's reference clip as a Mia cloned voice and saves a reusable cast. |
| `infinite.sh` | All of the above in one command. |
| `localpool.py` | Renders a few takes per turn from two local engines (Chatterbox, Drama 3), so the picker has something to choose between. ~16 min for 47 turns, no GPU. |
| `pickpro.py` | Chooses one take per turn against the host's own register, range, dwell, line fall and movement; identity is a floor. |
| `vibecast.py` | Renders a whole multi-host script in one VibeVoice pass, one reference clip per speaker. |
| `studio.py` | One command from script to finished episode: validate and score the script, render one VibeVoice pass, align, retime, master, and write the m4a, transcript and manifest. |
| `scriptcheck.py` | The script diagnostics behind `studio.py check`: rhythm, turn-taking, stakes, repeated openers. |
| `alignplan.py` | Recovers per-turn timings from a one-pass render with Qwen3-ForcedAligner, so the per-line measuring tools apply. |
| `splitplan.py` | Cuts a one-pass render into per-turn files using that plan. |
| `director.py` | Lays real room tone into the gaps of a one-pass render and retimes it, so a continuous take gets the pacing of the show. Superseded for joins by `seam.py`. |
| `seam.py` | Optional: lengthens a one-pass render's gaps by cutting at the quietest sample and filling the pause with the render's own room. Use it only when the take is too dense; it puts 0.3–0.7 s after every boundary, which on a short-turn script reads as choppy. |
| `perform.py` | Gives a re-voiced cache back the performance of the take it came from: per-turn pitch span (WORLD, formants untouched), a level expander, and a per-turn gain sidecar. Skips the vocoder when the span already matches. |
| `twostage.py` | Re-voices each turn of a one-pass render with IndexTTS-2.5: the host's clip as timbre prompt, the VibeVoice turn as emotion prompt, its duration as the target. Writes a normal per-line cache. |

## Quick start

```bash
# 1. two newest episodes (feed is ~50x faster than YouTube)
.venv/bin/python tools/feed_dl.py --limit 2

# 2. separate voices; 30 min of speech per episode is plenty
.venv/bin/python tools/diarize.py "data/waveform/*.wav" --k 5 --skip 60 --limit 1800

# 3. name the clusters from the hosts' own introductions
.venv/bin/python tools/identify_hosts.py --seconds 420 --write

# 4. clone + save a cast (server must be running)
.venv/bin/python tools/infinite_cast.py --speakers data/speakers/manifest.json \
    --cast-id infinite

# 5. infinite episodes
curl -s -X POST localhost:8899/api/podcast -H 'Content-Type: application/json' \
  -d '{"topic":"why local AI finally feels instant","cast":"infinite"}'
```

Or one command: `./tools/infinite.sh --episodes 2 --k 5 --episode "the week in AI"`.

## How voice separation works

1. **VAD** — 25 ms RMS frames, adaptive threshold from the noise floor, gaps
   under 300 ms closed, regions under 350 ms dropped.
2. **Windows** — 1.5 s windows every 0.5 s inside speech, so every window is
   mostly one speaker.
3. **Embeddings** — `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0, 192-dim),
   batched on CPU.
4. **Clustering** — spherical k-means on L2-normalised embeddings
   (`n_init=10`). Average-linkage agglomerative was tried first but chains on
   conversational overlap — it merged 91% of windows into one cluster on a real
   episode, where k-means gave balanced clusters (silhouette 0.33 vs 0.24).
   `--k auto` scans k=2..8 and picks the best silhouette.
5. **Purity filter** — three passes dropping windows far from their cluster
   centroid, which removes overlap, laughter and crosstalk.
6. **Utterances** — consecutive same-speaker windows merged back into turns.
7. **Clips** — ranked by centroid similarity and length; spans intruded by
   another confident speaker are rejected.
8. **Reference** — the best clips stitched to ≤15 s (Chatterbox requires >5 s).

Speakers are ordered by median f0, highest first, so `spk1` is the highest
voice. `manifest.json` records f0, purity and per-clip scores — cast by
measurement, not guesswork.

## Naming the voices

Cluster ids (`spk1`…`spk5`) are ordered by pitch, which tells you nothing about
who is who. `identify_hosts.py` asks the audio itself:

```bash
.venv/bin/python tools/identify_hosts.py --seconds 420 --write
```

It transcribes the first minutes with Parakeet, finds self-introductions
("We're your hosts, I'm Marques", "I'm Andrew"), cuts exactly that sentence
using word timestamps, embeds it with ECAPA and votes for the nearest cluster.
Padding is clamped to neighbouring sentence boundaries — symmetric padding
pulls the previous host into the window and mis-assigns the cluster.

That names the hosts who introduce themselves; a producer who never speaks in
the intro is assigned by elimination plus measured pitch. The result is a ready
`--map spk1=Adam,spk2=Andrew,...` for `infinite_cast.py`.

Every clone is then checked twice in `infinite_cast.py`'s preview block: median
f0 against the source, and speaker-embedding cosine against *all* sources, so a
clone that drifted onto another host shows up as `MISMATCH` instead of sounding
subtly wrong.

## Output

```
data/speakers/
  manifest.json          # f0, purity, seconds, cloneable, per-clip scores
  spk1/
    reference.wav        # ≤15 s, what gets cloned
    dataset.wav          # ≤120 s of clean speech, for retraining later
    clip_01.wav …        # individual ranked turns
```

## Wiring Tips

- `--k auto` is better when the guest count varies; `--k 5` when you know the roster.
- A speaker needs **5.5 s** of clean reference audio to clone; shorter ones are
  flagged `"cloneable": false` and skipped.
- Two or three episodes give much better references than one. Diarization
  clusters across all inputs at once, so a voice seen in both episodes ends up
  in one cluster.
- `--limit 1800 --skip 60` analyses 30 min from 1 min in — this skips the intro
  music, which otherwise forms its own cluster.
- Long files: embedding is ~0.3 s per 1.5 s window on CPU, so 1 h of speech
  takes ~10 min. Raise `--hop` to trade detail for speed.
- Chatterbox keeps its voice conditioning on the private `_conds`; caching the
  public (always empty) `conds` makes every cloned voice reuse the last
  prepared reference. If all clones sound like the same person, that is why.
- Embeddings are cached in `data/emb_cache/` keyed by file, mtime and window
  settings, so re-clustering with a different `--k` is instant. Delete the
  directory (or pass `--cache ""`) to recompute.

## A whole episode: `perline.py`

Cloning each voice is the easy part. Keeping five of them distinct through a
five-minute conversation is not: a single Drama 3 scene with five references
collapses to the average voice (39 % top-1), and voice conversion cannot restore
a voice it was never given. So the episode is built one line at a time.

```bash
# 1. render each turn solo, in that host's own cloned reference (mlx_audio venv)
.venv/bin/python tools/perline.py render --episode data/podcasts/m5-real.json --cache /tmp/ep

# 2. re-voice each line against the same reference (chatterbox venv)
$CBX/bin/python tools/perline.py voice --episode data/podcasts/m5-real.json --cache /tmp/ep

# 3. fit each line to the host's real pace, EQ to their spectrum, mix the room
.venv/bin/python tools/perline.py mix --episode data/podcasts/m5-real.json --cache /tmp/ep \
    --out samples/podcast-5min-mia.m4a --tempo 0.9 --backchannels 0.3 --breaths 0.3
```

`mix` (via `remix.py`) sets each turn to −20 LUFS, adds synthesised breaths,
gap and under-speech back-channels, deliberate overlaps with a −5 dB tail duck,
decorrelated room impulse responses, 3.5 % bleed and a per-mic noise floor, then
masters twice to −16 LUFS / −1 dBTP at 48 kHz.

Two measurements decide whether it worked, and both live here so the numbers in
[reports/cloning-pitch-fix.md](../reports/cloning-pitch-fix.md) can be re-run:

| tool | asks |
|---|---|
| `measure.py` | per-host identity against a held-out corpus anchor, f0, level |
| `voicecheck.py` | the same passage real, then ours, one pair per host |
| `repair.py --check` | word error of the render against the script, per turn |

## Consent and rights

Cloning a real person's voice is a likeness right in most jurisdictions. These
tools copy *audio characteristics*; whether you may publish the result is a
separate question. Use them on voices you own or have permission to use, and
label synthetic episodes as synthetic.

## A finetuning dataset from a real show

When cloning stops being enough and you want to actually train a voice model,
these three tools turn the same episodes into a described, per-person corpus.

```
sort_hosts.py  →  build_dataset.py  →  verify_dataset.py
  who spoke,         transcript +          integrity +
  one folder each    measurements          separation check
```

```bash
# 1. sort every episode into one folder per host
.venv/bin/python tools/sort_hosts.py --out data/hosts --limit 5400

# 2. transcribe, measure, normalise, describe
.venv/bin/python tools/build_dataset.py --speakers data/hosts --out data/dataset

# 3. prove it (integrity, duplicates, speaker separability)
.venv/bin/python tools/verify_dataset.py --dataset data/dataset
```

`sort_hosts.py` diarizes each episode on its own (voices separate cleanly
within an episode), groups those per-episode clusters into voices across the
run, and names each voice by voting with the *spoken* self-introductions.
Name-based matching on 0.6 s intro lines is unreliable with 1.5 s windows, so
the votes use 0.6 s windows that sit inside each intro sentence. The two
producers share one microphone and merge under speaker embeddings, so their
clips are split by measured clip-level pitch instead, anchored by Ellis's own
"I'm Ellis".

That pitch split is the weak link: it cannot tell a producer from a guest
sitting on the producer mic. `relabel.py` repairs it by anchoring both voices
on sentences that name themselves ("I started working here … shadow you" is
Adam, "when I started working here … add cues to the show" is Ellis), then
reassigning every producer-mic clip by speaker embedding and dropping the ones
that match neither. On this run that moved 396 mislabelled clips from Ellis to
Adam and removed 413 guest clips — 124 of them Joanna Stern, 70 Adrián Santos —
which is how the Adam clone once came to be a female guest.

```bash
# 4. re-anchor the two producers and drop guests (writes a corrected corpus)
.venv/bin/python tools/relabel.py --write data/dataset/clean_fixed.jsonl
```

Result on the analysed Waveform episodes, after relabelling:

| speaker | role | clips | minutes | median f0 | pitch range | pace |
|---|---|---|---|---|---|---|
| Marques | host | 3368 | 327.8 | 108 Hz | 9.6 st | 4.1 w/s |
| David | host | 2523 | 245.9 | 102 Hz | 9.4 st | 3.8 w/s |
| Andrew | host | 2150 | 201.4 | 121 Hz | 7.5 st | 3.9 w/s |
| Ellis | producer | 880 | 82.7 | 107 Hz | 9.2 st | 3.7 w/s |
| Adam | producer | 433 | 42.8 | 115 Hz | 8.4 st | 4.0 w/s |

Each folder holds 3-15 s clips, `reference.wav` (8-14 s conditioning clip),
`dataset.wav` (~2 min pooled) and `metadata.jsonl`. One JSON line per clip:

```json
{"id":"marques_0007","speaker":"Marques","audio":"Marques/marques_0007.wav",
 "duration_s":8.3,"f0_median_hz":111.4,"f0_range_semitones":9.8,
 "rms_dbfs":-20.1,"peak_dbfs":-1.0,"silence_ratio":0.12,
 "text":"…","words":31,"words_per_second":3.7,"quality":0.81,"clean":true,
 "source_episode":"2026-11-27_tech-we-re-thankful-for.wav","source_start_s":612.4,
 "source_end_s":620.7,"cluster_similarity":0.74,"split":"train","role":"host",
 "mic":"close-mic studio"}
```

`dataset.json` adds a written voice description per person; `all.jsonl`,
`train.jsonl`, `val.jsonl` and `clean.jsonl` are ready-made views (validation
splits by source episode, so it never leaks). `verify.json` records integrity
and the inter-speaker similarity matrix.

Verified on the current run: 0 missing files, 0 duplicates, all 24 kHz mono
PCM16, and every voice's nearest centroid is itself (5/5; off-diagonal <= 0.52). Cloning straight from these `reference.wav` files gives
5/5 identity with generated pitch within 6-10% of the source.

Voices belong to the people who speak them; publishing a synthetic voice is a
likeness right. The model was trained locally and the dataset stays in `data/`.

## Non-verbal tags

A model that never sees a laugh will never produce one. `build_dataset.py` runs
`nonverbal.py` over every clip and adds three fields to each row:

```
"tags":        ["laugh", "pause"]
"nonverbal":   [{"tag": "laugh", "start": 1.75, "end": 4.38, "score": 0.18}]
"text_tagged": "And of course I'm halfway across the bridge [laugh] ..."
```

| tag | how it is found |
|---|---|
| `[laugh]` `[sigh]` `[cough]` `[gasp]` `[sneeze]` | AudioSet AST over 10 s windows of the source episode; consecutive hits are intersected to a tight span, then projected onto clips by overlap. |
| `[pause]` | gap >= 0.35 s between transcribed sentences. |
| `[breath]` | inside such a gap: an aperiodic (periodicity < 0.45), low-brightness (< 2.2 kHz) run of 0.12-1.2 s. |
| `[filler]` | `um`, `uh`, `erm`, `hmm`, ... in the transcript. |

`text_tagged` is plain text, so it survives any tokenizer. Train on it (and on
`nonverbal` for timing) instead of `text`. AST results are cached per episode
in `data/nonverbal_cache/`, so re-tagging after a rebuild is cheap; `--no-ast`,
`--no-breath` and `--no-tags` trade recall for speed.

```bash
# tag an existing corpus in place (keeps all.untagged.jsonl as a backup)
.venv/bin/python tools/nonverbal.py --dataset data/dataset

# fresh dataset with tags, or without them
.venv/bin/python tools/build_dataset.py --speakers data/hosts --out data/dataset
.venv/bin/python tools/build_dataset.py --speakers data/hosts --out data/dataset --no-tags
```

`pack_dataset.py` writes `text_tagged` into `<id>.txt` and keeps the timed
`nonverbal` events in `<id>.json`.

## Keeping it cheap: archive, pack, push

The raw-WAV stage is the only part that gets big (388 episodes ≈ 108 GB), and
it is re-downloadable. Three more tools make the corpus cheap to keep and fast
to move to a GPU node:

```
archive_raw.py  →  pack_dataset.py  →  sync_dataset.sh
  WAV→FLAC           WebDataset tar      rclone (optional)
  + manifest          + sha256 manifest   (push/pull/check)
```

```bash
# the whole batch in one command (PUSH=1 also uploads)
tools/collect.sh 40

# or step by step; lossless ~35% smaller, verifies before deleting each WAV
.venv/bin/python tools/archive_raw.py --dir data/waveform --jobs 2

# sort/build from the FLAC archive (SoundFile reads it directly)
.venv/bin/python tools/sort_hosts.py --waveform 'data/waveform/*.flac' --limit 5400

# one tar per ~256 MB with <id>.wav/.txt/.json + a sha256 manifest
.venv/bin/python tools/pack_dataset.py --dataset data/dataset --out data/packed --flac

# copy to cheap storage, then prove the copy
tools/sync_dataset.sh push          # REMOTE=b2:mia-data PREFIX=dataset/2026-12-10
tools/sync_dataset.sh check
```

`pack_dataset.py --verify DIR` re-hashes every shard against the manifest, on
any machine, without the original dataset. `archive_raw.py --verify` does the
same for the episode archive.

The SSD is now the home of the corpus, so the upload is optional: run it only
if you want an offsite copy (`sync_dataset.sh` and the bucket prices are in
[docs/storage-and-training.md](../docs/storage-and-training.md)).

On a Mac mini with a small internal disk, keep the heavy reconstructible parts
on an external SSD and symlink them back:

```bash
SSD=/Volumes/Anaut/mia tools/move_to_ssd.sh   # copies, verifies, symlinks
```

It moves `data/waveform`, `data/packed`, the large model weights and the unused
Hugging Face cache; `data/dataset` (the labels) stays internal. See
[docs/storage-and-training.md](../docs/storage-and-training.md) for the storage
costs and the H100 finetuning recipe.
