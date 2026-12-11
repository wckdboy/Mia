# Storage and H100 training

The corpus is the asset; the checkpoints are the cost. This is the layout that
keeps both cheap, and the recipe for turning the corpus into a finetuned voice
model on H100s.

All numbers below are measured from the current build unless marked
**projected**. The pipeline is in [tools/README.md](../tools/README.md).

## What the corpus actually is

| item | measured now (40 eps) | projected, full feed (388 eps) |
|---|---|---|
| raw episodes, PCM16 WAV | 10 GB | **~97 GB** |
| raw episodes, FLAC (lossless) | 6.5 GB | **~63 GB** |
| training clips, PCM16 | 10,357 clips / 16.3 h / 2.7 GB | **~100k clips / 158 h / 26 GB** |
| training clips, FLAC | — | **~17 GB** |
| packed WebDataset, FLAC | 1.78 GB | **~17 GB** |
| reference clips + manifest | < 5 MB | < 10 MB |

Yield is ~26% of episode time (16.3 h of clips from 63 h of audio), so the
full feed gives roughly **158 hours** of clean, per-person speech. That is far
more than a 520M-parameter TTS model needs: start with a 30–40 h slice
(`clean.jsonl`, sorted by `quality`) and only add the rest if validation loss
says the model is underfitting.

Raw WAVs are the space hog and the only thing you can throw away: the feed is
public and re-downloadable. FLAC halves them losslessly and `SoundFile` reads
it, so the pipeline works on it directly:

```bash
.venv/bin/python tools/archive_raw.py --dir data/waveform --jobs 2
.venv/bin/python tools/sort_hosts.py --waveform 'data/waveform/*.flac' --limit 5400
```

`archive_raw.py` verifies duration before deleting each WAV and writes
`data/waveform/raw_manifest.json` (sha256 per file).

## Where to keep it

The live working set now sits on the **1 TB external SSD** (`/Volumes/Anaut`,
163 GB free; the full feed needs ~80 GB more). `tools/move_to_ssd.sh` copies,
byte-compares, removes the original and symlinks it back, so every tool keeps
using `data/...` and `models/...` unchanged:

```
data/waveform   -> /Volumes/Anaut/mia/waveform   # FLAC episode archive
data/packed     -> /Volumes/Anaut/mia/packed     # WebDataset shards
models/<big>    -> /Volumes/Anaut/mia/models/... # 30B/27B/CSM weights, 46 GB
~/.cache/huggingface/hub/blobs -> .../hf-cache/blobs  # shared HF store, 31 GB
```

`data/dataset` and `data/hosts` (the labelled corpus, 5.5 GB) stay internal:
small, precious, and the thing you must not lose. The volume is exFAT, which
macOS mounts through FSKit; if a mount ever starts hanging on `ls`, unmount,
run `fsck_exfat -y /dev/rdisk…` and remount (that is what fixed it the first
time). Never unplug it while a copy or a training run is writing.

**Backblaze B2 is optional.** The SSD holds the whole feed plus the packed
shards with room to spare, and the H100 can pull 17–26 GB straight from it
(`rsync` over Tailscale, or copy to the node's NVMe). No bucket is needed for
the finetune. Keep B2 (or R2) only as an offsite copy if you later decide a
single USB drive is too thin a backup; the prices below are for that case.

| option | price | 105 GB / month | egress | when |
|---|---|---|---|---|
| **Backblaze B2** | $6/TB-mo | **$0.63** | free ≤3× stored | optional offsite copy |
| Cloudflare R2 | $0.015/GB-mo | $1.43 (10 GB free) | **$0** | if you will pull constantly |
| Hetzner Storage Box (BX11) | €3.81/mo, 1 TB | €3.81 (~$4.1) | included | EU H100 + plain rsync/SFTP |
| AWS S3 Standard | $0.023/GB-mo | $2.42 + egress | $0.09/GB | **avoid** for this |
| Google Drive / Dropbox | flat | — | — | no checksums, sync client chokes on tar shards |

Skip Wasabi (1 TB minimum, 90-day retention) and Glacier (retrieval latency).

Do **not** store raw WAVs (97 GB) — store the FLAC archive (63 GB), or nothing
if you are willing to re-download. Do store the clips: they are the labels, the
transcripts, the pitch measurements and the provenance, and they cost 17 GB as
FLAC (26 GB as PCM).

### Bucket layout (optional)

```
mia-data/
  raw/2026-12-10/            # FLAC per episode + raw_manifest.json (63 GB)
  dataset/2026-12-10/         # packed shards + manifest.json + references (17 GB)
  runs/2026-12-11-t3-ft/      # config, metrics.jsonl, best.pt, last.pt
```

Use a dated prefix and never overwrite a shard. A run is reproducible only if
`manifest.json` still hashes to the shards it was trained on.

### One-time setup and the loop

```bash
brew install rclone
rclone config                      # create a remote: b2 (or r2)
export REMOTE=b2:mia-data
export PREFIX=dataset/2026-12-10

# pack, then push (manifest is uploaded last, so a partial copy is never "current")
.venv/bin/python tools/pack_dataset.py --dataset data/dataset --out data/packed --flac --force
tools/sync_dataset.sh push
tools/sync_dataset.sh check
```

Pull and verify on the GPU node:

```bash
rclone copy b2:mia-data/$PREFIX /workspace/dataset --checksum --progress
python tools/pack_dataset.py --verify /workspace/dataset   # sha256 of every shard
```

`s5cmd` works the same way if you prefer it:
`s5cmd cp -r data/packed/* b2://mia-data/dataset/2026-12-10/`.

### Local staging

The Mac is down to ~20 GB free. Keep only the current batch of WAVs locally, convert
to FLAC when the batch is built, and keep `data/packed` as the upload copy.
If you plan to process all 388 episodes locally, a 1–2 TB USB SSD (~$100) is
cheaper and faster than juggling the internal disk; point `--out`/`--dir` at it.

## H100 finetuning

### The model and the memory budget

The multilingual Chatterbox build is 0.68B parameters total: **T3 0.54B**,
s3gen 0.14B, voice encoder ~0. Finetune T3 and freeze s3gen.

| | T3 only (recommended) | whole model |
|---|---|---|
| bf16 weights | 1.1 GB | 1.4 GB |
| gradients (bf16) | 1.1 GB | 1.4 GB |
| fp32 master + AdamW m/v | 6.2 GB | 8.2 GB |
| **checkpoint (model+optimizer)** | **~8 GB** | ~11 GB |

So 1× H100 80 GB has huge headroom: batch 32 × 8 s clips uses well under 40 GB.
You do not need 8×H100 for this model. Rent **one H100 80 GB SXM**.

| provider | 1× H100 80 GB | ~$/hr | note |
|---|---|---|---|
| Vast.ai | SXM / PCIe | 1.6–2.5 | cheapest, variable hosts |
| RunPod | PCIe / SXM | 2.5 / 3.5 | good local NVMe |
| Lambda | SXM | 2.99 | simple persistent filesystem |
| Modal | serverless | ~4.0 | per-second, nice for short runs |
| Hyperstack / DataCrunch (EU) | SXM | 2.5–3.2 | EU residency |

Prices move; check at rent time. Pick a host with **≥ 100 GB local NVMe** and
**≥ 1 Gbps** — you will stage 17–26 GB and write checkpoints constantly.

### Time and cost

At ~20–40 clips/s for a 520M model, one epoch over 158 h (~100k clips) is
45–85 min. A useful run is 5–10 epochs plus eval; on a 40 h slice an epoch is
12–22 min.

| corpus | run time | cost at $2.5–3.5/hr |
|---|---|---|
| 16 h (today's build) | 3–6 h | **$8–21** |
| 40 h (recommended first run) | 5–8 h | $13–28 |
| 158 h (full feed) | 12–20 h | **$30–70** |

An 8×H100 node does the same work in ~1 h but costs ~$24/h, so it is not
cheaper — only use it when you are sweeping hyperparameters.

### Recipe

- bf16 autocast, gradient checkpointing on, batch by **duration** (e.g. 32
  clips or 256 s of audio per step), not by clip count.
- Freeze s3gen and the voice encoder; train T3 with AdamW, lr 1e-4 → 1e-5
  cosine, 500-step warmup, grad-clip 1.0.
- 5–10 epochs; validate every 500 steps on `val.jsonl` (split by episode, so
  no leakage); keep the best 2 by validation loss and the last one.
- EMA of the weights (decay 0.999) is cheap insurance for TTS.
- Save every 1,000 steps, push `last.pt` to the bucket every 15–30 min. On a
  preemptible node a kill then costs minutes, not the run.
- Precompute text tokens and speech tokens into the shards. s3gen's encoder is
  small but CPU-bound in the dataloader; caching removes the bottleneck and
  makes steps 10–30% faster.
- Feed `text_tagged` (`[laugh]`, `[sigh]`, `[breath]`, `[pause]`, `[filler]`)
  rather than plain `text`; the tags are 1,779 of 10,357 clips today (gasp/sigh/
  laugh thresholds at 0.2/0.17/0.17) and grow
  with the corpus. Keep `nonverbal` timing in the sample JSON so you can drop
  low-confidence events (`score < 0.2`) if the model starts laughing at the
  wrong moments. Prompt with the same tags at inference.
- Oversample the tagged clips in the first epoch: 18% of rows carry a
  non-verbal event, which is too sparse for a 520M model to learn a new token
  from a single pass.

### Checkpoint policy

Keep on the node: `last.pt` and `best.pt` (~16 GB). Keep in the bucket: those
two plus the final (~24 GB, ~$0.15/month). Delete intermediate step
checkpoints as you go; a 20-checkpoint archive is ~160 GB for no benefit.

### Evaluation (use the metadata you already have)

- **identity**: ECAPA cosine between generated and the speaker's
  `reference.wav`; target ≥ 0.80 (the zero-shot clones are 0.80–0.85 today).
- **prosody**: median f0 within ±8% of source, `f0_range_semitones` within
  ±15%, words/s and pause distribution from the dataset rows.
- **intelligibility**: ASR (Parakeet) WER of generated audio against the
  script on 20 held-out sentences per host.
- **blind A/B** against the current zero-shot cast; this is the only metric
  that decides whether the finetune ships.

## Commands, end to end

```bash
# collect and archive (run in batches; the feed is 388 episodes)
.venv/bin/python tools/feed_dl.py --limit 40
.venv/bin/python tools/archive_raw.py --dir data/waveform --jobs 2

# build the corpus from the lossless archive
.venv/bin/python tools/sort_hosts.py --waveform 'data/waveform/*.flac' --limit 5400
.venv/bin/python tools/build_dataset.py --speakers data/hosts --out data/dataset --force
# the two producer voices are pitch-sorted, not named: re-anchor them and drop
# producer-mic guests before this corpus is used for fine-tuning
.venv/bin/python tools/relabel.py --write data/dataset/clean_fixed.jsonl
.venv/bin/python tools/verify_dataset.py --dataset data/dataset

# pack and push
.venv/bin/python tools/pack_dataset.py --dataset data/dataset --out data/packed --flac --force
tools/sync_dataset.sh push

# on the H100 node
rclone copy $REMOTE/$PREFIX /workspace/dataset --checksum --progress
python tools/pack_dataset.py --verify /workspace/dataset
```

## Two rights to keep in mind

The voices belong to the people who speak them; a synthetic voice is a
likeness right. The corpus is derived from a public podcast feed, so keep the
provenance columns (`source_episode`, `source_start_s`, `source_end_s`) with
every clip and do not redistribute the raw episodes. The model weights and the
dataset stay in your bucket, not in the git repo (`data/` is ignored).
