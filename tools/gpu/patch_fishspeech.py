#!/usr/bin/env python3
"""Make fish-speech's LoRA setup work on S2-Pro (DualARTransformer).

Two defects, both in `fish_speech/models/text2semantic/lora.py`:

1. `setup_lora` assumes a separate LM head (`model.output`), but S2-Pro ties its
   embeddings (`tie_word_embeddings: true`), so `BaseTransformer.__init__` never
   creates one and training dies with
   `'DualARTransformer' object has no attribute 'output'`.

2. `setup_lora` replaces every adapted module with a *freshly initialised*
   `loralib` layer and freezes the new `weight`, so the pretrained tensors are
   thrown away and only rank-8 deltas are trainable. On a tied-embedding model
   the text head *is* the embedding table, so the head becomes random noise:
   training loss still falls, but generation never emits EOS and a 47-turn
   render hangs on turn one. Restoring the pretrained state dict into the new
   modules fixes it: `loralib` initialises the delta to zero, so the model
   starts exactly at the pretrained weights and the adapters learn the shift.

Idempotent: re-running it on a patched checkout is a no-op.

    python tools/gpu/patch_fishspeech.py [--repo ~/fish-speech]
"""

from __future__ import annotations

import argparse
import pathlib

OUTPUT_OLD = '    linears = [(model, "output")]\n'
OUTPUT_NEW = ('    # S2-Pro ties its embeddings, so there is no separate `output` head;\n'
              '    # the tied head is the embedding table, which we leave alone.\n'
              '    linears = [(model, "output")] if hasattr(model, "output") else []\n')

SIGNATURE = "def setup_lora(model, lora_config):\n"
SNAPSHOT = ("def setup_lora(model, lora_config):\n"
            "    # Keep the pretrained tensors: the loralib modules below are fresh\n"
            "    # nn.Modules, and only their rank-r deltas would otherwise train.\n"
            "    _pretrained = {k: v.detach().clone()\n"
            "                   for k, v in model.state_dict().items()}\n")

EMB_OLD = ('    # Replace the embedding layer with a LoRA layer\n'
           '    model.embeddings = lora.Embedding(\n'
           '        num_embeddings=model.embeddings.num_embeddings,\n'
           '        embedding_dim=model.embeddings.embedding_dim,\n'
           '        padding_idx=model.embeddings.padding_idx,\n'
           '        r=lora_config.r,\n'
           '        lora_alpha=lora_config.lora_alpha,\n'
           '    )\n'
           '\n'
           '    model.codebook_embeddings = lora.Embedding(\n'
           '        num_embeddings=model.codebook_embeddings.num_embeddings,\n'
           '        embedding_dim=model.codebook_embeddings.embedding_dim,\n'
           '        padding_idx=model.codebook_embeddings.padding_idx,\n'
           '        r=lora_config.r,\n'
           '        lora_alpha=lora_config.lora_alpha,\n'
           '    )\n')
EMB_NEW = ('    # Adapt the transformer blocks only. On a tied-embedding model the text\n'
           '    # head *is* the embedding table, and the prompt audio tokens go through\n'
           '    # `codebook_embeddings`; a delta on either shifts what the model reads\n'
           '    # and writes. Measured: wrapping them dropped Marques identity from\n'
           '    # 0.743 (zero-shot) to 0.618 at 200 steps. Blocks only.\n')

TRAINABLE = '    lora.mark_only_lora_as_trainable(model, bias="none")\n'
RESTORE = ('    lora.mark_only_lora_as_trainable(model, bias="none")\n'
           '    model.load_state_dict(_pretrained, strict=False)\n')


def patch(path: pathlib.Path) -> None:
    text = path.read_text()
    before = text

    if OUTPUT_NEW not in text:
        if OUTPUT_OLD not in text:
            raise SystemExit(f"output-head target not found in {path}")
        text = text.replace(OUTPUT_OLD, OUTPUT_NEW, 1)

    if EMB_NEW not in text:
        if EMB_OLD not in text:
            raise SystemExit(f"embedding target not found in {path}")
        text = text.replace(EMB_OLD, EMB_NEW, 1)

    if "_pretrained = {k: v.detach().clone()" not in text:
        if SIGNATURE not in text:
            raise SystemExit(f"setup_lora signature not found in {path}")
        text = text.replace(SIGNATURE, SNAPSHOT, 1)

    if "model.load_state_dict(_pretrained, strict=False)" not in text:
        if TRAINABLE not in text:
            raise SystemExit(f"trainable marker not found in {path}")
        text = text.replace(TRAINABLE, RESTORE, 1)

    if text == before:
        print(f"already patched: {path}")
        return
    path.write_text(text)
    print(f"patched: {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/fish-speech")
    args = ap.parse_args()

    path = pathlib.Path(args.repo).expanduser() / "fish_speech" / "models" / \
        "text2semantic" / "lora.py"
    patch(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
