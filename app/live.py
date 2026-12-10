"""WebSocket full-duplex live voice loop (/ws/live) for Mia.

Streams raw 16kHz Int16 PCM audio from the browser directly to Parakeet MLX (~52ms),
streams LLM tokens with early first-clause splitting, and pipelines raw 24kHz Int16 PCM
audio frames back to the browser's Web Audio scheduler with instant turn_id barge-in.
"""

import asyncio
import base64
from collections import deque
import json
import queue as std_queue
import struct
import threading
import time
from typing import Any, Callable, Optional

from fastapi import WebSocket, WebSocketDisconnect

from engines import DEFAULT_MODEL, Engines, log

# Live waterfall trace ring buffer for GET /api/traces
RECENT_TRACES: deque[dict[str, Any]] = deque(maxlen=40)
from text_utils import (
    ClauseSplitter,
    ReasoningFilter,
    ToolInterceptor,
    clean_for_speech,
    detect_language,
    is_utterance_complete,
)
from tools import (
    BACKCHANNEL_PHRASES,
    TOOL_PROMPT,
    extract_memory_from_turn,
    generate_smart_title,
    memory_context,
    run_tool,
    time_of_day_context,
)


def window_history(history: list[dict], max_msgs: int = 24, drop_block: int = 8) -> list[dict]:
    """Keep conversation prefix stable across turns so MLX KV cache stays warm."""
    if len(history) <= max_msgs:
        return history
    overflow = len(history) - max_msgs
    drop = ((overflow + drop_block - 1) // drop_block) * drop_block
    return history[drop:]


PROACTIVE_PROMPTS = {
    "greeting": "Hey Mia, I just picked up our voice call! Greet me warmly in one or two short sentences and ask how I'm doing.",
    "silence": "I'm just listening quietly for a moment — keep chatting naturally with me in one or two short sentences, share a comforting thought, a fun little fact, or ask me something light.",
}


async def handle_live_socket(
    ws: WebSocket,
    db,
    engines: Engines,
    system_prompts: dict[str, str],
    get_provider: Callable[[str], dict],
):
    await ws.accept()
    loop = asyncio.get_running_loop()

    cfg: dict[str, Any] = {
        "conversation_id": None,
        "voice": "pocket_alba",
        "language": "auto",
        "tone": "warm",
        "speed": 1.0,
        "model": DEFAULT_MODEL,
        "provider_id": None,
        "tools": True,
        "sample_rate": 16000,
    }

    audio_buf = bytearray()
    speaking_in = False
    partial_task: Optional[asyncio.Task] = None
    prepass: dict = {"task": None, "buf_len": 0, "text": None, "stt_ms": 0.0}
    turn_id = 0
    active_cancel: Optional[threading.Event] = None
    active_turn_task: Optional[asyncio.Task] = None
    send_lock = asyncio.Lock()

    async def send_json(obj: dict):
        try:
            async with send_lock:
                await ws.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass

    async def send_audio(tid: int, pcm16: bytes):
        if not pcm16:
            return
        try:
            frame = struct.pack("<I", tid) + pcm16
            async with send_lock:
                await ws.send_bytes(frame)
        except Exception:  # noqa: BLE001
            pass

    def cancel_active_turn(notify: bool = True):
        nonlocal active_cancel
        if active_cancel is not None and not active_cancel.is_set():
            active_cancel.set()
            if notify:
                asyncio.create_task(send_json({"type": "cancelled", "turn_id": turn_id}))

    async def partial_loop():
        last_len = 0
        try:
            while speaking_in:
                await asyncio.sleep(0.55)
                if not speaking_in:
                    break
                cur_len = len(audio_buf)
                # At least 0.35s of new audio (11200 bytes @ 16kHz Int16)
                if cur_len < 11200 or cur_len - last_len < 6400:
                    continue
                last_len = cur_len
                snap = bytes(audio_buf)
                sr = int(cfg.get("sample_rate") or 16000)
                lang = str(cfg.get("language") or "auto")
                text = await asyncio.to_thread(engines.transcribe_pcm16, snap, sr, lang)
                if text and speaking_in:
                    det = lang if lang in ("en", "da") else detect_language(text)
                    await send_json({"type": "partial", "text": text, "language": det})
        except asyncio.CancelledError:
            pass
        except Exception as e:  # noqa: BLE001
            log("live partial error:", e)

    async def run_turn(
        user_text: str,
        *,
        proactive_reason: Optional[str] = None,
        stt_ms: float = 0.0,
        t_turn_start: Optional[float] = None,
        detected_lang: str = "en",
        smart_turn: bool = False,
        silence_ms: float = 0.0,
    ):
        nonlocal turn_id, active_cancel
        cancel_active_turn(notify=False)
        turn_id += 1
        my_turn = turn_id
        cancel_ev = threading.Event()
        active_cancel = cancel_ev

        t0 = t_turn_start if t_turn_start is not None else time.perf_counter()
        conv_id = cfg.get("conversation_id")
        if not conv_id:
            await send_json({"type": "error", "message": "No active conversation configured."})
            return
        conv = db.one("SELECT * FROM conversations WHERE id=?", (conv_id,))
        if not conv:
            await send_json({"type": "error", "message": "Conversation not found."})
            return

        if not proactive_reason and user_text:
            db.x(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conv_id, "user", user_text, time.time()),
            )
            if conv["title"] == "New chat":
                db.x("UPDATE conversations SET title=? WHERE id=?", (user_text[:60], conv_id))

        history = db.q(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id", (conv_id,)
        )
        tone = str(cfg.get("tone") or "warm")
        voice = str(cfg.get("voice") or "mia_soft")
        speed = float(cfg.get("speed") or 1.0)
        if tone == "calm":
            speed = min(speed, 0.9)
        elif tone == "sleep":
            speed = min(speed, 0.85)
        lang_cfg = str(cfg.get("language") or "auto")
        speak_lang = lang_cfg if lang_cfg in ("en", "da") else detected_lang
        use_tools = bool(cfg.get("tools", True))

        sys_text = system_prompts.get(tone, system_prompts["warm"])
        sys_text += (
            " In live voice calls, speak like a real human friend in 1-2 short natural sentences. "
            "Use everyday contractions, avoid em-dashes and robotic phrasing, match the user's language exactly "
            "(pure Danish if they speak Danish, pure English if they speak English), and never write stage directions, asterisks, or brackets."
        )
        sys_text += time_of_day_context()
        sys_text += memory_context(db)
        if use_tools:
            sys_text += TOOL_PROMPT

        messages = [{"role": "system", "content": sys_text}] + window_history(history)
        if proactive_reason:
            messages.append({
                "role": "user",
                "content": PROACTIVE_PROMPTS.get(proactive_reason, PROACTIVE_PROMPTS["silence"]),
            })

        provider_id = cfg.get("provider_id") or conv["provider_id"]
        provider = get_provider(provider_id) if provider_id else None
        model_key = str(cfg.get("model") or conv["model"] or engines.default_model_key())

        await send_json({"type": "turn_start", "turn_id": my_turn, "proactive": bool(proactive_reason)})

        tts_q: "std_queue.Queue[Optional[str]]" = std_queue.Queue()
        out_q: "asyncio.Queue[tuple[str, Any]]" = asyncio.Queue()
        first_audio_ev = threading.Event()
        stats: dict[str, Any] = {
            "llm_start": time.perf_counter(),
            "first_token": None,
            "first_clause_at": None,
            "tts_first_in": None,
            "tts_first_out": None,
            "sent_audio_meta": False,
            "chunks": [],
        }

        def push_out(kind: str, payload: Any):
            loop.call_soon_threadsafe(out_q.put_nowait, (kind, payload))

        def tts_worker():
            keep_para = voice in ("sesame_turbo", "sesame_miles")
            try:
                while True:
                    clause = tts_q.get()
                    if clause is None or cancel_ev.is_set():
                        break
                    spoken = clean_for_speech(clause, keep_paralinguistic=keep_para)
                    if not spoken:
                        if not first_audio_ev.is_set():
                            first_audio_ev.set()
                        continue
                    if stats["tts_first_in"] is None:
                        stats["tts_first_in"] = time.perf_counter()
                    eff_lang = speak_lang
                    if lang_cfg == "auto" and not proactive_reason:
                        eff_lang = detect_language(spoken)
                    for pcm, sr in engines.stream_tts_pcm(
                        spoken,
                        voice=voice,
                        speed=speed,
                        language=eff_lang,
                        cancel_event=cancel_ev,
                    ):
                        if cancel_ev.is_set():
                            break
                        if not stats["sent_audio_meta"]:
                            stats["sent_audio_meta"] = True
                            push_out("audio_meta", {"turn_id": my_turn, "sample_rate": sr, "channels": 1})
                        if stats["tts_first_out"] is None:
                            stats["tts_first_out"] = time.perf_counter()
                            first_audio_ev.set()  # release LLM immediately once first audio chunk is out!
                        push_out("audio", (my_turn, pcm))
                    if not first_audio_ev.is_set():
                        first_audio_ev.set()
            except Exception as e:  # noqa: BLE001
                log("live tts error:", e)
            finally:
                first_audio_ev.set()
                push_out("tts_done", None)

        def llm_worker():
            rf = ReasoningFilter()
            splitter = ClauseSplitter(first_clause_min=14, first_clause_max=38, max_chunk=175)
            pending = messages
            chunks: list[str] = stats["chunks"]
            yielded_first_clause = False

            def emit(text: str):
                nonlocal yielded_first_clause
                if not text or cancel_ev.is_set():
                    return
                if stats["first_token"] is None:
                    stats["first_token"] = time.perf_counter()
                chunks.append(text)
                push_out("delta", text)
                for clause in splitter.feed(text):
                    if stats["first_clause_at"] is None:
                        stats["first_clause_at"] = time.perf_counter()
                    tts_q.put(clause)
                    if not yielded_first_clause and not provider:
                        yielded_first_clause = True
                        # Yield GPU briefly (~26ms Pocket / ~135ms Sesame) so chunk #0 runs 100% uncontended!
                        first_audio_ev.wait(timeout=0.45)

            def run_round(pending_msgs: list[dict], max_tokens: int, override_model: Optional[str] = None):
                ti = ToolInterceptor()
                call = None
                if provider:
                    gen = engines.stream_remote(
                        provider, pending_msgs, max_tokens=max(max_tokens, 64), cancel_event=cancel_ev
                    )
                else:
                    gen = engines.stream_local(
                        override_model or model_key,
                        conv_id,
                        pending_msgs,
                        max_tokens=max_tokens,
                        temperature=0.7,
                        cancel_event=cancel_ev,
                    )
                try:
                    for delta in gen:
                        if cancel_ev.is_set():
                            break
                        visible, tool_call = ti.feed(rf.feed(delta))
                        emit(visible)
                        if tool_call:
                            call = tool_call
                            break
                finally:
                    gen.close()
                if not cancel_ev.is_set():
                    tail, late_call = ti.flush()
                    emit(tail)
                    return call or late_call
                return None

            try:
                max_toks = 65 if proactive_reason else 95
                for _ in range(3):
                    if cancel_ev.is_set():
                        break
                    call = run_round(pending, max_toks)
                    if not call or not use_tools or cancel_ev.is_set():
                        break
                    tname = (call.get("tool") or call.get("name") or "").strip().lower()
                    filler = BACKCHANNEL_PHRASES.get(tname)
                    if filler and not chunks and not cancel_ev.is_set():
                        # Speak instant cached micro-acknowledgment while tool runs
                        tts_q.put(filler)
                    label, result, client_ev = run_tool(db, call)
                    push_out("status", label)
                    if client_ev:
                        push_out("client_ev", client_ev)
                    pending = pending + [
                        {"role": "assistant", "content": json.dumps(call, ensure_ascii=False)},
                        {"role": "user", "content": f"Tool result ({call.get('tool') or call.get('name')}): {result}"},
                    ]
                    if not provider:
                        engines.evict_conversation(conv_id)
                if not chunks and not cancel_ev.is_set() and not proactive_reason:
                    pending = pending + [
                        {"role": "user", "content": "Answer directly and briefly in plain spoken text."}
                    ]
                    run_round(pending, 200)
            except Exception as e:  # noqa: BLE001
                if not cancel_ev.is_set():
                    push_out("error", str(e))
            finally:
                if not cancel_ev.is_set():
                    rem = splitter.flush()
                    if rem:
                        tts_q.put(rem)
                tts_q.put(None)
                push_out("llm_done", None)

        threading.Thread(target=tts_worker, daemon=True).start()
        threading.Thread(target=llm_worker, daemon=True).start()

        llm_done = False
        tts_done = False
        while not (llm_done and tts_done):
            kind, payload = await out_q.get()
            if kind == "delta":
                if not cancel_ev.is_set():
                    await send_json({"type": "delta", "turn_id": my_turn, "text": payload})
            elif kind == "status":
                if not cancel_ev.is_set():
                    await send_json({"type": "status", "turn_id": my_turn, "label": payload})
            elif kind == "client_ev":
                if not cancel_ev.is_set():
                    await send_json(payload)
            elif kind == "audio_meta":
                if not cancel_ev.is_set():
                    await send_json({"type": "audio_meta", **payload})
            elif kind == "audio":
                if not cancel_ev.is_set():
                    await send_audio(payload[0], payload[1])
            elif kind == "error":
                await send_json({"type": "error", "turn_id": my_turn, "message": payload})
            elif kind == "llm_done":
                llm_done = True
            elif kind == "tts_done":
                tts_done = True

        reply = "".join(stats["chunks"]).strip()
        t_done = time.perf_counter()
        llm_ttft_ms = ((stats["first_token"] or t_done) - stats["llm_start"]) * 1000
        clause_ms = (
            (stats["first_clause_at"] - stats["first_token"]) * 1000
            if stats["first_clause_at"] and stats["first_token"]
            else 0.0
        )
        tts_first_ms = (
            (stats["tts_first_out"] - stats["tts_first_in"]) * 1000
            if stats["tts_first_out"] and stats["tts_first_in"]
            else 0.0
        )
        e2e_ms = ((stats["tts_first_out"] or stats["first_token"] or t_done) - t0) * 1000
        total_ms = (t_done - stats["llm_start"]) * 1000
        out_toks = max(1, len(reply) // 4)
        tok_s = round(out_toks / max(total_ms / 1000.0, 0.001), 1)

        if not cancel_ev.is_set() and reply:
            RECENT_TRACES.appendleft({
                "ts": round(time.time(), 2),
                "model": provider["model"] if provider else model_key,
                "voice": voice,
                "proactive": bool(proactive_reason),
                "smart_turn": bool(smart_turn),
                "stt_ms": round(stt_ms, 1),
                "llm_ttft_ms": round(llm_ttft_ms, 1),
                "clause_ms": round(clause_ms, 1),
                "tts_ms": round(tts_first_ms, 1),
                "e2e_ms": round(e2e_ms, 1),
                "silence_ms": round(silence_ms, 1),
                # what the user actually experiences: silence wait + pipeline
                "e2e_user_ms": round(silence_ms + e2e_ms, 1),
                "total_ms": round(total_ms, 1),
                "tok_s": tok_s,
            })

        if reply:
            db.x(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conv_id, "assistant", reply, time.time()),
            )
            db.x("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv_id))
            try:
                db.x(
                    "INSERT INTO metrics (conversation_id, model, provider, ttft_ms, total_ms, out_tokens, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        conv_id,
                        provider["model"] if provider else model_key,
                        provider["name"] if provider else "local",
                        round(llm_ttft_ms, 1),
                        round(total_ms, 1),
                        max(1, len(reply) // 4),
                        time.time(),
                    ),
                )
                if stt_ms > 0 and stats["tts_first_out"] is not None:
                    db.x(
                        "INSERT INTO voice_metrics (conversation_id, stt_ms, llm_ttft_ms, tts_ms, e2e_ms, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (
                            conv_id,
                            round(stt_ms, 1),
                            round(llm_ttft_ms, 1),
                            round(tts_first_ms, 1),
                            round(e2e_ms, 1),
                            time.time(),
                        ),
                    )
            except Exception:  # noqa: BLE001
                pass

        if not cancel_ev.is_set():
            await send_json({
                "type": "turn_done",
                "turn_id": my_turn,
                "text": reply,
                "proactive": bool(proactive_reason),
                "smart_turn": bool(smart_turn),
                "stt_ms": round(stt_ms, 1),
                "llm_ttft_ms": round(llm_ttft_ms, 1),
                "clause_ms": round(clause_ms, 1),
                "tts_ms": round(tts_first_ms, 1),
                "e2e_ms": round(e2e_ms, 1),
                "total_ms": round(total_ms, 1),
                "tok_s": tok_s,
            })

            # Zero-latency post-turn companion tasks: auto-memory & smart title
            if not proactive_reason and user_text and reply:
                was_new = conv["title"] == "New chat"

                async def _post_turn():
                    try:
                        saved = await asyncio.to_thread(extract_memory_from_turn, db, engines, user_text)
                        if saved:
                            await send_json({"type": "memory_saved", "fact": saved})
                    except Exception:  # noqa: BLE001
                        pass
                    if was_new:
                        try:
                            smart = await asyncio.to_thread(generate_smart_title, engines, user_text, reply)
                            if smart:
                                db.x("UPDATE conversations SET title=? WHERE id=?", (smart, conv_id))
                                await send_json({"type": "title_updated", "conversation_id": conv_id, "title": smart})
                        except Exception:  # noqa: BLE001
                            pass

                asyncio.create_task(_post_turn())

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                if speaking_in:
                    # Cap buffer at 45s @ 16kHz Int16 (~1.44 MB)
                    if len(audio_buf) < 1_500_000:
                        audio_buf.extend(msg["bytes"])
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue
            try:
                ev = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            kind = ev.get("type")
            if kind == "ping":
                await send_json({"type": "pong"})
            elif kind == "config":
                for k in ("conversation_id", "voice", "language", "tone", "speed", "model", "provider_id", "tools", "sample_rate"):
                    if k in ev:
                        cfg[k] = ev[k]
                await send_json({"type": "configured", "conversation_id": cfg["conversation_id"]})
            elif kind == "barge_in":
                cancel_active_turn(notify=True)
            elif kind == "speech_start":
                cancel_active_turn(notify=True)
                audio_buf.clear()
                speaking_in = True
                prepass.update({"task": None, "buf_len": 0, "text": None, "stt_ms": 0.0})
                if partial_task and not partial_task.done():
                    partial_task.cancel()
                partial_task = asyncio.create_task(partial_loop())
                # Pre-warm KV cache prefix while the user is speaking (0ms user wait)
                cid_pw = cfg.get("conversation_id")
                if cid_pw and not cfg.get("provider_id"):
                    async def _prewarm(conv_id_local=cid_pw):
                        try:
                            conv_row = db.one("SELECT * FROM conversations WHERE id=?", (conv_id_local,))
                            if not conv_row or conv_row["provider_id"]:
                                return
                            hist = db.q("SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id", (conv_id_local,))
                            tone_pw = str(cfg.get("tone") or "warm")
                            sys_pw = (
                                system_prompts.get(tone_pw, system_prompts["warm"])
                                + " In live voice calls, speak like a real human friend in 1-2 short natural sentences. "
                                "Use everyday contractions, avoid em-dashes and robotic phrasing, match the user's language exactly "
                                "(pure Danish if they speak Danish, pure English if they speak English), and never write stage directions, asterisks, or brackets."
                                + time_of_day_context()
                                + memory_context(db)
                                + (TOOL_PROMPT if cfg.get("tools", True) else "")
                            )
                            msgs_pw = [{"role": "system", "content": sys_pw}] + window_history(hist)
                            mk = str(cfg.get("model") or conv_row["model"] or engines.default_model_key())
                            await asyncio.to_thread(engines.prewarm_prefix, mk, conv_id_local, msgs_pw)
                        except Exception:  # noqa: BLE001
                            pass
                    asyncio.create_task(_prewarm())
            elif kind == "prepause":
                # Early ASR on a short silence so the transcript is ready before end-of-turn.
                if not speaking_in or prepass["task"] is not None or len(audio_buf) < 6400:
                    continue
                snap = bytes(audio_buf)
                sr0 = int(cfg.get("sample_rate") or 16000)
                lang0 = str(cfg.get("language") or "auto")
                prepass["buf_len"] = len(snap)

                async def _prepass(snap=snap, sr0=sr0, lang0=lang0):
                    t = time.perf_counter()
                    try:
                        txt = await asyncio.to_thread(engines.transcribe_pcm16, snap, sr0, lang0)
                        prepass["text"] = txt
                        prepass["stt_ms"] = (time.perf_counter() - t) * 1000
                    except Exception as e:  # noqa: BLE001
                        log("prepass failed:", e)

                prepass["task"] = asyncio.create_task(_prepass())
            elif kind == "soft_pause":
                # Smart Semantic End-of-Turn (~320ms pause): commit immediately if complete, else hold!
                if not speaking_in or len(audio_buf) < 4800:
                    continue
                silence_ms = float(ev.get("silence_ms") or 0.0)
                t_end = time.perf_counter()
                sr = int(cfg.get("sample_rate") or 16000)
                lang = str(cfg.get("language") or "auto")
                text, stt_ms, used_prepass = None, 0.0, False
                if prepass["task"] is not None:
                    try:
                        await asyncio.wait_for(asyncio.shield(prepass["task"]), timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
                    if prepass["text"] and len(audio_buf) - prepass["buf_len"] <= 9600:
                        text, stt_ms, used_prepass = prepass["text"], 0.0, True
                if text is None:
                    snap = bytes(audio_buf)
                    text = await asyncio.to_thread(engines.transcribe_pcm16, snap, sr, lang)
                    stt_ms = (time.perf_counter() - t_end) * 1000
                prepass.update({"task": None, "buf_len": 0, "text": None, "stt_ms": 0.0})
                if text and is_utterance_complete(text):
                    speaking_in = False
                    if partial_task and not partial_task.done():
                        partial_task.cancel()
                    audio_buf.clear()
                    det = lang if lang in ("en", "da") else detect_language(text)
                    await send_json({
                        "type": "transcript",
                        "text": text,
                        "language": det,
                        "stt_ms": round(stt_ms, 1),
                        "smart_turn": True,
                        "prepass": used_prepass,
                    })
                    active_turn_task = asyncio.create_task(
                        run_turn(text, stt_ms=stt_ms, t_turn_start=t_end, detected_lang=det,
                                 smart_turn=True, silence_ms=silence_ms)
                    )
                else:
                    await send_json({"type": "hold_turn", "text": text})
            elif kind == "speech_end":
                if not speaking_in:
                    continue
                speaking_in = False
                silence_ms = float(ev.get("silence_ms") or 0.0)
                if partial_task and not partial_task.done():
                    partial_task.cancel()
                pcm = bytes(audio_buf)
                audio_buf.clear()
                prepass.update({"task": None, "buf_len": 0, "text": None, "stt_ms": 0.0})
                if len(pcm) < 3200:  # < 100ms
                    await send_json({"type": "transcript", "text": "", "stt_ms": 0})
                    continue
                t_end = time.perf_counter()
                sr = int(cfg.get("sample_rate") or 16000)
                lang = str(cfg.get("language") or "auto")
                text = await asyncio.to_thread(engines.transcribe_pcm16, pcm, sr, lang)
                stt_ms = (time.perf_counter() - t_end) * 1000
                det = lang if lang in ("en", "da") else detect_language(text)
                await send_json({"type": "transcript", "text": text, "language": det, "stt_ms": round(stt_ms, 1)})
                if text:
                    active_turn_task = asyncio.create_task(
                        run_turn(text, stt_ms=stt_ms, t_turn_start=t_end, detected_lang=det,
                                 silence_ms=silence_ms)
                    )
            elif kind == "vision":
                # Live camera snap -> local MedGemma 4B vision -> spoken response!
                b64 = str(ev.get("image") or "")
                prompt = str(ev.get("prompt") or "Look at this photo I'm showing you on our call and react naturally in 1-2 short spoken sentences.")
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                try:
                    img_bytes = base64.b64decode(b64)
                except Exception:  # noqa: BLE001
                    await send_json({"type": "error", "message": "Invalid image data"})
                    continue

                async def _run_vision():
                    nonlocal turn_id, active_cancel
                    cancel_active_turn(notify=False)
                    turn_id += 1
                    my_turn = turn_id
                    cancel_ev = threading.Event()
                    active_cancel = cancel_ev
                    await send_json({"type": "turn_start", "turn_id": my_turn})
                    await send_json({"type": "status", "label": "Looking at your camera"})
                    t_v0 = time.perf_counter()
                    try:
                        desc = await asyncio.to_thread(engines.analyze_image, img_bytes, prompt)
                    except Exception as e:  # noqa: BLE001
                        await send_json({"type": "error", "message": f"Vision failed: {e}"})
                        return
                    if cancel_ev.is_set() or not desc:
                        return
                    v_ms = (time.perf_counter() - t_v0) * 1000
                    conv_id = cfg.get("conversation_id")
                    if conv_id:
                        db.x(
                            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                            (conv_id, "user", f"[Shared a camera view] {prompt}", time.time()),
                        )
                        db.x(
                            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                            (conv_id, "assistant", desc, time.time()),
                        )
                    await send_json({"type": "delta", "turn_id": my_turn, "text": desc})
                    voice = str(cfg.get("voice") or "sesame_turbo")
                    speed = float(cfg.get("speed") or 1.0)
                    spoken = clean_for_speech(desc, keep_paralinguistic=(voice == "sesame_turbo"))
                    sent_meta = False
                    for pcm_chunk, sr_out in await asyncio.to_thread(
                        lambda: list(engines.stream_tts_pcm(spoken, voice=voice, speed=speed, language=detect_language(spoken), cancel_event=cancel_ev))
                    ):
                        if cancel_ev.is_set():
                            break
                        if not sent_meta:
                            sent_meta = True
                            await send_json({"type": "audio_meta", "turn_id": my_turn, "sample_rate": sr_out, "channels": 1})
                        await send_audio(my_turn, pcm_chunk)
                    if not cancel_ev.is_set():
                        await send_json({
                            "type": "turn_done",
                            "turn_id": my_turn,
                            "text": desc,
                            "stt_ms": 0,
                            "llm_ttft_ms": round(v_ms, 1),
                            "tts_ms": 0,
                            "e2e_ms": round(v_ms, 1),
                            "total_ms": round(v_ms, 1),
                        })

                active_turn_task = asyncio.create_task(_run_vision())
            elif kind == "text":
                text = str(ev.get("text") or "").strip()
                if text:
                    det = detect_language(text)
                    active_turn_task = asyncio.create_task(run_turn(text, detected_lang=det))
            elif kind == "proactive":
                reason = str(ev.get("reason") or "silence")
                det = cfg.get("language") if cfg.get("language") in ("en", "da") else "en"
                active_turn_task = asyncio.create_task(run_turn("", proactive_reason=reason, detected_lang=det))
    except WebSocketDisconnect:
        pass
    finally:
        speaking_in = False
        cancel_active_turn(notify=False)
        if partial_task and not partial_task.done():
            partial_task.cancel()
        if active_turn_task and not active_turn_task.done():
            active_turn_task.cancel()
