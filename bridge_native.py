# =====================================================================
# LFM3-Omni Cognitive Shunt Bridge (CSVA v2.0)
# Host Port: 8082 | FastAPI + Serialized LFM3 CUDA Actor + Port 8083 Shunt
# =====================================================================
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import sys
import threading
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Optional, Tuple

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from audio_dsp import (
    float32_to_pcm16_bytes,
    is_meaningless_transcript,
    pcm16_to_float32,
    resample_audio,
    save_debug_wav_sync,
)
from config import AppConfig, load_config
from lfm3_engine import LFM3Engine
from reasoner_client import ConversationHistory, ReasonerClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("LFM3-Bridge")

cfg: AppConfig = load_config()
engine = LFM3Engine(cfg)
reasoner = ReasonerClient(cfg.reasoner)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    await reasoner.start()
    health = await reasoner.check_health()
    logger.info("Reasoner health at %s: %s", cfg.reasoner.base_url, health)
    try:
        yield
    finally:
        await reasoner.close()
        engine.shutdown()


app = FastAPI(title="LFM3 Cognitive Shunt Bridge", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_home():
    if cfg.index_file.exists():
        return FileResponse(cfg.index_file, media_type="text/html")
    return JSONResponse({"status": "error", "message": "index.html not found"}, status_code=404)


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health_check():
    vram = engine.vram_stats()
    rsn = await reasoner.check_health()
    return JSONResponse({
        "status": "ok",
        "lfm3": {
            "device": vram.device,
            "vram_allocated_gb": vram.vram_allocated_gb,
            "vram_reserved_gb": vram.vram_reserved_gb,
            "cooperative_cancel": vram.supports_stopping_criteria,
        },
        "reasoner": rsn,
        "modes": list(cfg.reasoner.modes.keys()),
        "default_mode": cfg.reasoner.default_mode,
    })


@dataclass
class SessionState:
    turn_id: int = 0
    reasoning_mode: str = field(default_factory=lambda: cfg.reasoner.default_mode)
    history: ConversationHistory = field(
        default_factory=lambda: ConversationHistory(max_tokens=cfg.reasoner.max_history_tokens)
    )
    accumulated_pcm: bytearray = field(default_factory=bytearray)
    active_task: Optional[asyncio.Task] = None
    active_abort: Optional[threading.Event] = None


@app.websocket("/ws/direct")
async def direct_stream_endpoint(client_ws: WebSocket):
    await client_ws.accept()
    session = SessionState()
    ws_send_lock = asyncio.Lock()
    loop = asyncio.get_running_loop()
    logger.info("Client connected to /ws/direct")

    async def send_json(payload: dict) -> None:
        async with ws_send_lock:
            await client_ws.send_text(json.dumps(payload))

    async def cancel_active_turn(reason: str) -> None:
        session.turn_id += 1
        if session.active_abort is not None:
            session.active_abort.set()
        task = session.active_task
        if task is not None and not task.done():
            logger.info("Cancelling active turn (%s)", reason)
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.05)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        session.active_task = None
        session.active_abort = None

    async def run_turn(
        turn_id: int,
        raw_pcm: bytes,
        image_b64: Optional[str],
        mode_name: str,
        abort_event: threading.Event,
    ) -> None:
        t_turn_start = time.perf_counter()
        if len(raw_pcm) < cfg.audio.min_pcm_bytes:
            await send_json({"type": "status", "state": "listening", "turn_id": turn_id})
            return

        await send_json({"type": "turn_start", "turn_id": turn_id, "reasoning_mode": mode_name})

        if cfg.server.save_debug_wavs:
            loop.run_in_executor(
                None,
                save_debug_wav_sync,
                cfg.debug_path,
                f"mic_turn_{turn_id}.wav",
                raw_pcm,
                cfg.audio.client_sample_rate,
            )

        try:
            # 1. DSP + Anti-aliased Resampling (24k -> 16k)
            audio_f32 = pcm16_to_float32(raw_pcm, cfg.audio)
            audio_16k = resample_audio(
                audio_f32,
                orig_sr=cfg.audio.client_sample_rate,
                target_sr=cfg.audio.asr_sample_rate,
            )

            # 2. LFM3 Native ASR (Serialized CUDA Actor)
            user_text, asr_ms = await engine.transcribe(audio_16k, abort_event)
            if abort_event.is_set() or turn_id != session.turn_id:
                return

            if is_meaningless_transcript(user_text):
                logger.info("[Turn %d] Discarded filler/empty transcript: %r", turn_id, user_text)
                await send_json({"type": "status", "state": "listening", "turn_id": turn_id})
                return

            await send_json({"type": "user_transcript", "turn_id": turn_id, "text": user_text})

            # 3. Optional Frame-on-Commit Visual Grounding
            vision_context = ""
            vision_ms = 0.0
            if image_b64:
                try:
                    img_bytes = base64.b64decode(image_b64)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    vision_context, vision_ms = await engine.inspect_scene(pil_img, user_text, abort_event)
                    if vision_context and not abort_event.is_set():
                        await send_json({"type": "vision_context", "turn_id": turn_id, "text": vision_context})
                except Exception as img_err:
                    logger.warning("[Turn %d] Frame decode error: %s", turn_id, img_err)

            if abort_event.is_set() or turn_id != session.turn_id:
                return

            # 4. Assemble Multi-Turn Shunt Payload (KV-cache safe tuning)
            if vision_context:
                shunt_user_prompt = (
                    f"[Visual Context: {vision_context}]\n"
                    f"User said: {user_text}"
                )
            else:
                shunt_user_prompt = user_text

            has_vision = bool(image_b64 or vision_context)
            resolved_mode, mode_cfg = reasoner.get_mode(mode_name)
            bypass_deliberation = reasoner.should_bypass_deliberation(
                mode_cfg=mode_cfg,
                user_text=user_text,
                has_vision=has_vision,
            )
            apply_length_nudge = (not bypass_deliberation) and reasoner.should_apply_length_nudge(
                mode_name=resolved_mode,
                history=session.history,
                user_text=user_text,
                has_vision=has_vision,
            )

            # Keep mode_cfg.system_prompt intact even on bypass so llama-server preserves KV prefix reuse
            messages = session.history.build_messages(mode_cfg.system_prompt, shunt_user_prompt)
            if apply_length_nudge:
                messages = reasoner.attach_cadence_nudge(messages)

            # 5. Decoupled Producer (Qwen SSE) -> Queue -> Consumer (LFM3 TTS)
            sentence_queue: asyncio.Queue[Optional[Tuple[int, str]]] = asyncio.Queue(maxsize=16)
            full_reply_parts: list[str] = []
            thought_chars = 0
            qwen_t0 = time.perf_counter()
            qwen_ttft_ms: Optional[float] = None
            tts_total_ms = 0.0
            chunks_synthesized = 0
            finish_reason: Optional[str] = None
            stream_error: Optional[str] = None

            async def reasoner_producer() -> None:
                nonlocal thought_chars, qwen_ttft_ms, finish_reason, stream_error
                chunk_idx = 0
                try:
                    async for ev in reasoner.stream_turn(
                        messages,
                        resolved_mode,
                        bypass_deliberation=bypass_deliberation,
                    ):
                        if abort_event.is_set() or turn_id != session.turn_id:
                            break

                        if ev.kind == "error":
                            stream_error = ev.text
                            await send_json({"type": "error", "turn_id": turn_id, "message": ev.text})
                            break

                        if ev.kind == "meta":
                            finish_reason = ev.finish_reason
                            continue

                        if qwen_ttft_ms is None:
                            qwen_ttft_ms = (time.perf_counter() - qwen_t0) * 1000.0

                        if ev.kind == "thought":
                            thought_chars += len(ev.text)
                            await send_json({"type": "thought_chunk", "turn_id": turn_id, "text": ev.text})
                        elif ev.kind == "sentence":
                            full_reply_parts.append(ev.text)
                            await send_json({
                                "type": "text_chunk",
                                "turn_id": turn_id,
                                "index": chunk_idx,
                                "text": ev.text,
                            })
                            await sentence_queue.put((chunk_idx, ev.text))
                            chunk_idx += 1
                finally:
                    await sentence_queue.put(None)

            async def tts_consumer() -> None:
                nonlocal tts_total_ms, chunks_synthesized
                while True:
                    item = await sentence_queue.get()
                    if item is None:
                        break
                    idx, sentence = item
                    if abort_event.is_set() or turn_id != session.turn_id:
                        continue

                    wav_24k, synth_ms = await engine.synthesize(sentence, abort_event)
                    tts_total_ms += synth_ms

                    if abort_event.is_set() or turn_id != session.turn_id:
                        break

                    if wav_24k.size > 0:
                        pcm_out = float32_to_pcm16_bytes(wav_24k)
                        await send_json({
                            "type": "audio_chunk",
                            "turn_id": turn_id,
                            "index": idx,
                            "data": base64.b64encode(pcm_out).decode("ascii"),
                            "sample_rate": cfg.audio.client_sample_rate,
                        })
                        chunks_synthesized += 1

            producer_task = asyncio.create_task(reasoner_producer())
            consumer_task = asyncio.create_task(tts_consumer())
            try:
                await asyncio.gather(producer_task, consumer_task)
            except asyncio.CancelledError:
                producer_task.cancel()
                consumer_task.cancel()
                raise

            if abort_event.is_set() or turn_id != session.turn_id:
                return

            full_reply = " ".join(full_reply_parts).strip()
            if full_reply:
                session.history.add_turn(shunt_user_prompt, full_reply)
            elif not stream_error:
                msg = (
                    "Reasoner hit max_tokens during deliberation with no spoken output. "
                    "Try Brief/Direct mode or raise max_tokens."
                    if finish_reason == "length"
                    else "Reasoner returned empty spoken output."
                )
                await send_json({"type": "error", "turn_id": turn_id, "message": msg})

            total_ms = (time.perf_counter() - t_turn_start) * 1000.0
            vram = engine.vram_stats()
            mode_label = resolved_mode
            if bypass_deliberation:
                mode_label = f"{resolved_mode}->direct(phatic)"
            elif apply_length_nudge:
                mode_label = f"{resolved_mode}+pace"

            metrics = {
                "mode": resolved_mode,
                "social_bypass": bypass_deliberation,
                "length_nudge": apply_length_nudge,
                "asr_ms": round(asr_ms, 1),
                "vision_ms": round(vision_ms, 1),
                "qwen_ttft_ms": round(qwen_ttft_ms or 0.0, 1),
                "thought_chars": thought_chars,
                "tts_ms": round(tts_total_ms, 1),
                "chunks": chunks_synthesized,
                "total_ms": round(total_ms, 1),
                "vram_gb": vram.vram_allocated_gb,
            }
            logger.info(
                "[Turn %d | %s] ASR=%.0fms Vis=%.0fms TTFT=%.0fms Thought=%dch Reply=%dch TTS=%.0fms(%d) Total=%.0fms VRAM=%.2fGB Hist=%d",
                turn_id, mode_label, asr_ms, vision_ms, qwen_ttft_ms or 0.0,
                thought_chars, len(full_reply), tts_total_ms, chunks_synthesized, total_ms,
                vram.vram_allocated_gb, session.history.turn_count,
            )

            await send_json({
                "type": "turn_complete",
                "turn_id": turn_id,
                "total_chunks": chunks_synthesized,
                "history_turns": session.history.turn_count,
                "metrics": metrics,
            })

        except asyncio.CancelledError:
            logger.info("[Turn %d] Cancelled cleanly.", turn_id)
        except WebSocketDisconnect:
            logger.info("[Turn %d] Client disconnected mid-turn.", turn_id)
        except Exception as exc:
            logger.error("[Turn %d] Unhandled turn error: %s", turn_id, exc, exc_info=True)
            try:
                await send_json({"type": "error", "turn_id": turn_id, "message": f"Bridge error: {exc}"})
            except Exception:
                pass
        finally:
            await engine.empty_cache()

    # Send initial session state on connect
    await send_json({
        "type": "session_info",
        "reasoning_mode": session.reasoning_mode,
        "available_modes": list(cfg.reasoner.modes.keys()),
        "history_turns": session.history.turn_count,
        "max_history_tokens": cfg.reasoner.max_history_tokens,
    })

    try:
        while True:
            msg = await client_ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("bytes"):
                session.accumulated_pcm.extend(msg["bytes"])
                continue

            text_frame = msg.get("text")
            if not text_frame:
                continue

            try:
                data = json.loads(text_frame)
            except json.JSONDecodeError:
                continue

            msg_type = data.get("type")

            if msg_type == "start_turn":
                session.accumulated_pcm.clear()

            elif msg_type == "abort_turn":
                session.accumulated_pcm.clear()

            elif msg_type == "commit_turn":
                raw_pcm = bytes(session.accumulated_pcm)
                session.accumulated_pcm.clear()
                if not raw_pcm:
                    continue

                if data.get("reasoning_mode") in cfg.reasoner.modes:
                    session.reasoning_mode = data["reasoning_mode"]

                await cancel_active_turn("superseded_by_new_turn")
                abort_ev = threading.Event()
                session.active_abort = abort_ev
                turn_id = session.turn_id
                session.active_task = asyncio.create_task(
                    run_turn(
                        turn_id=turn_id,
                        raw_pcm=raw_pcm,
                        image_b64=data.get("image"),
                        mode_name=session.reasoning_mode,
                        abort_event=abort_ev,
                    )
                )

            elif msg_type == "interrupt":
                req_id = data.get("req_id", 0)
                session.accumulated_pcm.clear()
                await cancel_active_turn("client_interrupt")
                await send_json({
                    "type": "interrupt_ack",
                    "req_id": req_id,
                    "turn_id": session.turn_id,
                })

            elif msg_type == "set_config":
                requested_mode = data.get("reasoning_mode")
                if requested_mode in cfg.reasoner.modes:
                    session.reasoning_mode = requested_mode
                    logger.info("Reasoning mode switched to: %s", requested_mode)
                await send_json({
                    "type": "session_info",
                    "reasoning_mode": session.reasoning_mode,
                    "available_modes": list(cfg.reasoner.modes.keys()),
                    "history_turns": session.history.turn_count,
                    "max_history_tokens": cfg.reasoner.max_history_tokens,
                })

            elif msg_type == "clear_history":
                session.accumulated_pcm.clear()
                await cancel_active_turn("clear_history")
                session.history.clear()
                logger.info("Conversation history cleared by client.")
                await send_json({
                    "type": "session_info",
                    "reasoning_mode": session.reasoning_mode,
                    "available_modes": list(cfg.reasoner.modes.keys()),
                    "history_turns": 0,
                    "max_history_tokens": cfg.reasoner.max_history_tokens,
                    "cleared": True,
                })

    except WebSocketDisconnect:
        logger.info("Client disconnected from /ws/direct.")
    finally:
        await cancel_active_turn("socket_closed")


if __name__ == "__main__":
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port)