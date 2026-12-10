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

## Consent and rights

Cloning a real person's voice is a likeness right in most jurisdictions. These
tools copy *audio characteristics*; whether you may publish the result is a
separate question. Use them on voices you own or have permission to use, and
label synthetic episodes as synthetic.
