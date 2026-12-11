#!/usr/bin/env bash
# Second pass on an already-provisioned box: per-host LoRA that actually works
# on S2-Pro, then merge + render while the host is still warm.
#
# Why a second pass: the first run tripped on two things that are cheaper to fix
# on a live machine than to re-provision for.
#   * `setup_lora` wants `model.output`, which a tied-embedding model does not
#     have (patch_fishspeech.py).
#   * `extract_vq.py --num-workers 4` puts four codecs on one GPU, ~23 GB each,
#     and OOMs on a 94 GB card.
#
# Interleaved per host (dataset -> train -> merge -> render -> upload) so a stall
# or a teardown costs one host, not the whole run. Idempotent: existing renders
# and .npy files are skipped.
#
#   bash run_pipeline.sh            # on the box, ~/fish-speech in place
#
# Env: HOSTS, STEPS, PICK, HF_REPO (see tasks/mia-s2-train.yaml).

set -euo pipefail

export PATH="$HOME/venv/bin:$PATH"
cd "$HOME/fish-speech"

HOSTS="${HOSTS:-Marques,Andrew,David,Ellis,Adam}"
STEPS="${STEPS:-400}"
PICK="${PICK:-400}"
# Zero-shot renders are only a control. The first pass already produced them
# (Marques complete, Andrew nearly), and at ~1 min per turn they are the most
# expensive thing in the loop, so they are off unless asked for.
ZERO="${ZERO:-0}"
# Takes per turn. >1 lets tools/pick.py choose the take that both sounds most
# like the host and lands nearest the turn's target pace; a take costs ~3x its
# audio length to render, so 3 is cheap next to a wasted render.
TAKES="${TAKES:-1}"
# Sampling temperature. Lower stays closer to the prompt's prosody and timbre;
# it is also the only knob that got Marques/Ellis nearer their VC-path numbers.
TEMP="${TEMP:-0.7}"
# Suffix for this run's render dirs, so a re-render at another setting does not
# collide with the takes already on disk (which are skipped if present).
TAG="${TAG:-}"
# 4096-token packed sequences cost ~9.5 s/step on one H100 NVL and 73 GB of
# activations; 1024 with a wider batch runs several times faster and still sees
# ~90 epochs of a 30-minute corpus.
MAXLEN="${MAXLEN:-1024}"
BS="${BS:-8}"
OUT="$HOME/sky_workdir/outputs"
mkdir -p "$OUT"

# patch from pristine source so the edits stay one well-defined diff
git -C "$HOME/fish-speech" checkout -- fish_speech/models/text2semantic/lora.py 2>/dev/null || true
"$HOME/venv/bin/python" "$HOME/sky_workdir/patch_fishspeech.py"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
date -u

upload() {  # upload <local> <prefix>; never fatal
  [ -n "${HF_REPO:-}" ] || return 0
  hf upload "$HF_REPO" "$1" "$2" --repo-type dataset --private >/dev/null 2>&1 \
    || echo "upload failed: $2"
}

for h in $(echo "$HOSTS" | tr ',' ' '); do
  lc=$(echo "$h" | tr 'A-Z' 'a-z')
  echo "== dataset $h $(date -u +%H:%M:%S)"
  "$HOME/venv/bin/python" tools/vqgan/extract_vq.py "data/train/clips/$h" \
      --num-workers 1 --batch-size 8 --config-name modded_dac_vq \
      --checkpoint-path checkpoints/s2-pro/codec.pth
  "$HOME/venv/bin/python" tools/llama/build_dataset.py \
      --input "data/train/clips/$h" --output "data/protos/$h" \
      --text-extension .lab --num-workers 8

  # Lightning auto-resumes results/<host>/checkpoints/last.ckpt, and one left by
  # an interrupted run carries OmegaConf objects that a weights_only load
  # rejects. Start the host clean -- unless the adapter this run wants is
  # already on disk, which is the common case after a render-stage failure
  # (retraining costs 20 min, merging costs 2). RESET=1 forces a retrain.
  have=$(printf "results/%s/checkpoints/step_%09d.ckpt" "$h" "$STEPS")
  if [ -f "$have" ] && [ "${RESET:-0}" != 1 ]; then
    echo "== train $h (cached step $STEPS) $(date -u +%H:%M:%S)"
  else
  rm -rf "results/$h"
  echo "== train $h $(date -u +%H:%M:%S)"
  # base config pins strategy: ddp, and DDP rejects any trainable tensor that
  # misses a gradient on the first step (the fast decoder's adapters can). One
  # GPU needs no DDP at all.
  "$HOME/venv/bin/python" fish_speech/train.py --config-name text2semantic_finetune \
      project=$h pretrained_ckpt_path=checkpoints/s2-pro \
      tokenizer.model_path=checkpoints/s2-pro \
      trainer.max_steps=$STEPS trainer.strategy=auto trainer.devices=1 \
      max_length=$MAXLEN data.batch_size=$BS \
      data.num_workers=8 callbacks.model_checkpoint.save_top_k=10 \
      train_dataset.proto_files="[data/protos/$h]" \
      val_dataset.proto_files="[data/protos/$h]" \
      +lora@model.model.lora_config=r_8_alpha_16 || { echo "TRAIN FAILED $h"; continue; }
  upload "results/$h" "ckpt/$h"
  fi

  if [ "$ZERO" = 1 ]; then
    echo "== render $h (zero-shot) $(date -u +%H:%M:%S)"
    "$HOME/venv/bin/python" "$HOME/sky_workdir/render_s2.py" \
        --checkpoint checkpoints/s2-pro --episode data/episode.json \
        --refs "data/refs/$lc" --host "$h" --out "$OUT/$h-zero$TAG" \
        --takes "$TAKES" --temperature "$TEMP"
  fi

  for s in $(echo "$PICK" | tr ',' ' '); do
    ck=$(printf "results/%s/checkpoints/step_%09d.ckpt" "$h" "$s")
    [ -f "$ck" ] || { echo "missing $ck"; continue; }
    echo "== merge+render $h step $s $(date -u +%H:%M:%S)"
    # a merge killed by a full disk leaves a half-written dir behind
    rm -rf "checkpoints/s2-$h-$s"
    "$HOME/venv/bin/python" tools/llama/merge_lora.py --lora-config r_8_alpha_16 \
        --base-weight checkpoints/s2-pro --lora-weight "$ck" \
        --output "checkpoints/s2-$h-$s"
    cp checkpoints/s2-pro/codec.pth "checkpoints/s2-$h-$s/"
    "$HOME/venv/bin/python" "$HOME/sky_workdir/render_s2.py" \
        --checkpoint "checkpoints/s2-$h-$s" --episode data/episode.json \
        --refs "data/refs/$lc" --host "$h" --out "$OUT/$h-$s$TAG" \
        --takes "$TAKES" --temperature "$TEMP"
    rm -rf "checkpoints/s2-$h-$s"
  done

  upload "$OUT" "renders"
done

du -sh "$OUT"
find "$OUT" -name '*.wav' | wc -l
date -u
