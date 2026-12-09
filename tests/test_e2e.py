"""End-to-end voice latency probe for Mia.

Measures the real voice round trip: speech end -> transcript -> first LLM
token -> first spoken audio byte, records it in the metrics table and prints
the breakdown.

Run: .venv/bin/python tests/test_e2e.py [base-url]
"""
import json
import re
import sys
import threading
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8899"
ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "models/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav"


def main():
    client = httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0))

    t0 = time.perf_counter()  # speech just ended
    with AUDIO.open("rb") as fh:
        stt = client.post(f"{BASE}/api/stt", files={"file": (AUDIO.name, fh, "audio/wav")},
                          data={"language": "en"}).json()
    t1 = time.perf_counter()
    transcript = stt["text"]
    print(f"transcript ({t1 - t0:.2f}s): {transcript}")

    conv = client.post(f"{BASE}/api/conversations", json={"model": "medgemma-1.5-4b-4bit"}).json()
    first_delta = full = None
    t2 = t3 = None
    tts_started: list[float] = []
    tts_audio_at: list[float] = []
    lock = threading.Lock()

    def speak_first_sentence(sentence: str):
        def run():
            t = time.perf_counter()
            r = httpx.post(f"{BASE}/api/tts", json={"text": sentence[:200], "voice": "af_heart", "language": "en"}, timeout=120)
            if r.status_code == 200:
                tts_audio_at.append(time.perf_counter())
            tts_started.append(t)
        threading.Thread(target=run, daemon=True).start()

    with client.stream("POST", f"{BASE}/api/chat",
                       json={"conversation_id": conv["id"], "text": transcript, "tone": "warm",
                             "max_tokens": 120}) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("type") == "delta":
                if t2 is None:
                    t2 = time.perf_counter()
                full = (full or "") + ev["text"]
                if not tts_started and re.search(r"[.!?](\s|$)", full):
                    speak_first_sentence(full.strip())
            elif ev.get("type") == "done":
                t3 = time.perf_counter()
    if t2 is None:
        t2 = t3  # no visible token before completion (e.g. reasoning-only model)
    print(f"first token ({(t2 - t1) * 1000:.0f} ms after transcript), reply: {(full or '')[:90]!r}")

    # wait for the pipelined first-sentence audio
    deadline = time.time() + 120
    while not tts_audio_at and time.time() < deadline:
        time.sleep(0.01)
    if not tts_audio_at:
        raise SystemExit("TTS produced no audio")
    t4 = tts_audio_at[0]
    print(f"first audio ({(t4 - t3) * 1000:.0f} ms after reply done; started {(tts_started[0] - t2) * 1000:.0f} ms after first token)")

    stt_ms, llm_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
    tts_ms = (t4 - tts_started[0]) * 1000
    e2e_ms = (t4 - t0) * 1000
    print(f"\nE2E speech-end -> first spoken audio: {e2e_ms / 1000:.2f} s")
    print(f"  stt {stt_ms:.0f} ms | llm first token {llm_ms:.0f} ms | tts {tts_ms:.0f} ms")

    rec = client.post(f"{BASE}/api/metrics/voice", json={
        "conversation_id": conv["id"], "stt_ms": round(stt_ms, 1),
        "llm_ttft_ms": round(llm_ms, 1), "tts_ms": round(tts_ms, 1), "e2e_ms": round(e2e_ms, 1),
    }).json()
    print("recorded:", rec)
    print("voice metrics:", client.get(f"{BASE}/api/metrics/voice").json())
    client.delete(f"{BASE}/api/conversations/{conv['id']}")


if __name__ == "__main__":
    main()
