# Cohere Transcribe 2 on Apple Silicon (MLX)

Local speech-to-text setup for [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
a 2B-parameter ASR model (14 languages, word timestamps, verbatim/clean modes).

Runtime: **mlx-audio** on **MLX** (Apple's native GPU framework for Apple silicon).

## Layout

- `models/cohere-transcribe-2.0/` – model weights (~4 GB, BF16 safetensors)
- `.venv/` – Python 3.12 environment with `mlx-audio` installed
- `transcribe.sh` – quick CLI wrapper
- `transcribe_test.py` – minimal Python example

## Usage

```bash
# auto-detect language, clean transcript
./transcribe.sh my-audio.m4a

# force a language and verbatim mode
./transcribe.sh meeting.wav en verbatim
```

Or from Python:

```python
from mlx_audio.stt import load

model = load("models/cohere-transcribe-2.0")
result = model.generate(
    "audio.wav",
    language="en",           # None/"auto" lets the model detect it
    transcript_mode="clean", # "verbatim" keeps fillers/repetitions
    word_timestamps=True,
)
print(result.text)
for segment in result.segments:
    for word in segment["words"]:
        print(word["word"], word["start"], word["end"])
```

Supported languages: `ar de el en es fr it ja ko nl pl pt vi zh`.

## Notes

- WAV works out of the box; `ffmpeg` (installed via Homebrew) is needed for
  mp3/m4a/flac/ogg input.
- Long audio is chunked automatically in 35 s windows and rejoined.
- Optional speed-up: quantize the weights (e.g. 4-bit or 8-bit) with
  `python -m mlx_audio.convert --hf-path models/cohere-transcribe-2.0
  --mlx-path ./model-8bit --model-domain stt --quantize --q-bits 8`
  for less memory and faster decode at slightly lower accuracy.
- Alternative runtimes for this model on Mac: PyTorch + MPS via `transformers`
  (official), or GGUF via `CrispASR`/llama.cpp-style CPU inference. MLX is the
  most efficient on Apple silicon.
