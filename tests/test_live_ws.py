"""WebSocket full-duplex live voice benchmark & integration test for Mia (/ws/live).

Tests:
1. Real 16kHz Int16 PCM streamed over /ws/live -> Parakeet (~52ms) -> MedGemma 4B -> streaming PCM back
2. Measures E2E latency (speech_end -> first audio byte) for BOTH mia_soft (~60ms Kokoro) and sesame_turbo (~144ms Sesame)
3. Proactive greeting on call connect
4. Instant barge-in cancellation
5. Memory API + PATCH conversation regression check

Run: .venv/bin/python tests/test_live_ws.py [http-base-url]
"""
import asyncio
import json
import statistics
import struct
import sys
import time
import wave
from pathlib import Path

import httpx
import websockets

HTTP_BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8899"
WS_BASE = HTTP_BASE.replace("https://", "wss://").replace("http://", "ws://")
ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "models/cohere-transcribe-2.0/tests/audio/en_us-1671__row_000110.wav"


def load_pcm16(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        return w.readframes(w.getnframes())


async def run_voice_turn(ws, pcm: bytes) -> dict:
    await ws.send(json.dumps({"type": "speech_start"}))
    # Stream PCM in 100ms chunks (3200 bytes)
    chunk_size = 3200
    for i in range(0, len(pcm), chunk_size):
        await ws.send(pcm[i : i + chunk_size])
    t_end = time.perf_counter()
    await ws.send(json.dumps({"type": "speech_end"}))

    first_audio_at = None
    first_delta_at = None
    transcript = ""
    audio_bytes = 0
    done_ev = None

    while True:
        msg = await asyncio.wait_for(ws.recv(), timeout=60.0)
        if isinstance(msg, bytes):
            if first_audio_at is None:
                first_audio_at = time.perf_counter()
            audio_bytes += len(msg) - 4
            continue
        ev = json.loads(msg)
        kind = ev.get("type")
        if kind == "transcript":
            transcript = ev.get("text", "")
        elif kind == "delta" and first_delta_at is None:
            first_delta_at = time.perf_counter()
        elif kind == "turn_done":
            done_ev = ev
            break
        elif kind == "error":
            raise RuntimeError(f"WS error: {ev}")

    assert transcript, "empty transcript"
    assert audio_bytes > 2000, f"expected audio bytes, got {audio_bytes}"
    client_e2e_ms = (first_audio_at - t_end) * 1000
    return {
        "client_e2e_ms": round(client_e2e_ms, 1),
        "stt_ms": done_ev.get("stt_ms", 0),
        "llm_ttft_ms": done_ev.get("llm_ttft_ms", 0),
        "tts_ms": done_ev.get("tts_ms", 0),
        "audio_sec": round(audio_bytes / (24000 * 2), 2),
        "reply": done_ev.get("text", "")[:80],
    }


async def main():
    pcm = load_pcm16(AUDIO)
    client = httpx.Client(timeout=30.0)

    # 1. Verify Memory CRUD & Custom Voice Cloning CRUD
    mem = client.post(f"{HTTP_BASE}/api/memories", json={"fact": "User prefers espresso in the morning"}).json()
    assert mem["id"] > 0
    mems = client.get(f"{HTTP_BASE}/api/memories").json()
    assert any(m["id"] == mem["id"] for m in mems)
    client.delete(f"{HTTP_BASE}/api/memories/{mem['id']}")
    print("  ok   memories CRUD")

    with AUDIO.open("rb") as fh:
        cloned = client.post(
            f"{HTTP_BASE}/api/voices/clone",
            files={"file": (AUDIO.name, fh, "audio/wav")},
            data={"name": "Test Clone"},
        ).json()
    assert cloned["id"].startswith("custom:")
    tts_r = client.post(f"{HTTP_BASE}/api/tts", json={"text": "Testing cloned voice.", "voice": cloned["id"], "language": "en"})
    assert tts_r.status_code == 200 and len(tts_r.content) > 4000
    client.delete(f"{HTTP_BASE}/api/voices/custom/{cloned['raw_id']}")
    print("  ok   custom voice cloning + synthesis + delete")

    # 2. Create test conversation (uses default Qwen3-4B ultra-fast!)
    conv = client.post(f"{HTTP_BASE}/api/conversations", json={}).json()
    cid = conv["id"]
    active_model = conv["model"]
    print(f"  ..   active default model: {active_model}")

    try:
        # Verify PATCH title + pinned preserves model
        patched = client.patch(f"{HTTP_BASE}/api/conversations/{cid}", json={"title": "WS Live Bench", "pinned": True}).json()
        assert patched["model"] == active_model and patched["title"] == "WS Live Bench" and patched["pinned"] == 1
        print("  ok   patch conversation (title + pinned) preserves model")

        async with websockets.connect(f"{WS_BASE}/ws/live", max_size=8_000_000) as ws:
            # Configure for pocket_alba (Kyutai 25ms Mimi neural streaming!)
            await ws.send(json.dumps({
                "type": "config", "conversation_id": cid, "voice": "pocket_alba",
                "language": "en", "tone": "warm", "model": active_model,
            }))
            ack = json.loads(await ws.recv())
            assert ack["type"] == "configured"

            # 3. Test proactive greeting
            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "proactive", "reason": "greeting"}))
            greet_audio = 0
            greet_first = None
            greet_text = ""
            while True:
                m = await asyncio.wait_for(ws.recv(), timeout=30.0)
                if isinstance(m, bytes):
                    if greet_first is None:
                        greet_first = time.perf_counter()
                    greet_audio += len(m) - 4
                else:
                    ev = json.loads(m)
                    if ev.get("type") == "turn_done":
                        greet_text = ev.get("text", "")
                        break
            assert greet_audio > 1000 and greet_text
            print(f"  ok   proactive greeting (pocket_alba): first audio in {(greet_first-t0)*1000:.0f}ms -> {greet_text[:70]!r}")

            # 4. Run 3 E2E turns with pocket_alba (Kyutai 25ms Mimi neural!)
            pocket_e2e = []
            for i in range(3):
                res = await run_voice_turn(ws, pcm)
                pocket_e2e.append(res["client_e2e_ms"])
                print(
                    f"  ok   pocket_alba run {i+1}: E2E={res['client_e2e_ms']:.0f}ms "
                    f"(stt={res['stt_ms']:.0f}ms llm={res['llm_ttft_ms']:.0f}ms tts={res['tts_ms']:.0f}ms, "
                    f"audio={res['audio_sec']}s) -> {res['reply']!r}"
                )
            print(f"  >>>  pocket_alba MEDIAN E2E: {statistics.median(pocket_e2e):.0f} ms")

            # 4b. Test Smart Semantic End-of-Turn (soft_pause commits complete utterance immediately!)
            await ws.send(json.dumps({"type": "speech_start"}))
            for i in range(0, len(pcm), 3200):
                await ws.send(pcm[i : i + 3200])
            # early ASR pass at 120ms of silence, then end-of-turn at 310ms
            await ws.send(json.dumps({"type": "prepause"}))
            await asyncio.sleep(0.6)
            t_soft = time.perf_counter()
            await ws.send(json.dumps({"type": "soft_pause", "silence_ms": 310}))
            soft_first = None
            soft_smart = False
            soft_stt = None
            soft_prepass = False
            while True:
                m = await asyncio.wait_for(ws.recv(), timeout=30.0)
                if isinstance(m, bytes):
                    if soft_first is None:
                        soft_first = time.perf_counter()
                else:
                    ev = json.loads(m)
                    if ev.get("type") == "transcript" and ev.get("smart_turn"):
                        soft_smart = True
                        soft_stt = ev.get("stt_ms")
                        soft_prepass = bool(ev.get("prepass"))
                    elif ev.get("type") == "turn_done":
                        break
            assert soft_smart and soft_first is not None
            assert soft_prepass, f"pre-pause ASR was not reused (stt={soft_stt}ms)"
            assert soft_stt == 0, f"expected zero critical-path STT, got {soft_stt}ms"
            print(
                f"  ok   smart semantic turn (prepause reuse): E2E={(soft_first-t_soft)*1000:.0f}ms "
                f"(critical-path stt={soft_stt:.0f}ms)"
            )

            # 5. Switch voice live to sesame_turbo (Chatterbox-Turbo 4-bit Sesame clone!)
            await ws.send(json.dumps({"type": "config", "voice": "sesame_turbo"}))
            assert json.loads(await ws.recv())["type"] == "configured"
            sesame_e2e = []
            for i in range(2):
                res = await run_voice_turn(ws, pcm)
                sesame_e2e.append(res["client_e2e_ms"])
                print(
                    f"  ok   sesame_turbo run {i+1}: E2E={res['client_e2e_ms']:.0f}ms "
                    f"(stt={res['stt_ms']:.0f}ms llm={res['llm_ttft_ms']:.0f}ms tts={res['tts_ms']:.0f}ms, "
                    f"audio={res['audio_sec']}s) -> {res['reply']!r}"
                )
            print(f"  >>>  sesame_turbo MEDIAN E2E: {statistics.median(sesame_e2e):.0f} ms")

            # 6. Test instant barge-in cancellation
            await ws.send(json.dumps({"type": "text", "text": "Tell me a long five sentence story about the ocean."}))
            got_delta = False
            while True:
                m = await asyncio.wait_for(ws.recv(), timeout=15.0)
                if isinstance(m, str) and json.loads(m).get("type") == "delta":
                    got_delta = True
                    await ws.send(json.dumps({"type": "barge_in"}))
                    break
            assert got_delta
            cancelled = False
            deadline = time.time() + 5.0
            while time.time() < deadline:
                try:
                    m = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    if isinstance(m, str) and json.loads(m).get("type") == "cancelled":
                        cancelled = True
                        break
                except asyncio.TimeoutError:
                    break
            assert cancelled, "expected cancelled ack on barge-in"
            print("  ok   instant barge-in cancellation")
    finally:
        client.delete(f"{HTTP_BASE}/api/conversations/{cid}")

    print("\nALL LIVE WEBSOCKET TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
