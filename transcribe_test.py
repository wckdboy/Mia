import sys
import time
from mlx_audio.stt import load

MODEL = "models/cohere-transcribe-2.0"
AUDIO = sys.argv[1] if len(sys.argv) > 1 else f"{MODEL}/tests/audio/en_us-1671__row_000110.wav"

t0 = time.time()
model = load(MODEL)
t1 = time.time()
result = model.generate(
    AUDIO,
    language="en",
    transcript_mode="clean",
    word_timestamps=True,
)
t2 = time.time()

print(result.text)
print(f"\n--- load: {t1 - t0:.1f}s | transcribe: {t2 - t1:.1f}s")
segments = getattr(result, "segments", None) or []
for segment in segments:
    for word in segment.get("words", []):
        print(f"{word['word']:<20} {word['start']:.2f}s - {word['end']:.2f}s")
