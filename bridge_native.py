# =====================================================================
# LFM3-Omni Native Conversational Console (Push-to-Talk & Strict Dialog)
# Host Port: 8082 | FastAPI + Direct Web Audio Interface + Port 8083 Reasoner
# =====================================================================

import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import struct
import sys
import time
import uuid
import wave

import httpx
import numpy as np
import torch
import uvicorn

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from transformers import AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("LFM3-Console")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "index.html")
MODEL_PATH = r"C:\Users\Erik\Models\LFM3-Omni-2B-Uncensored"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
REASONER_URL = "http://127.0.0.1:8083/v1/chat/completions"

logger.info(f"Loading native LFM3-Omni weights onto {DEVICE}...")
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model_cls = get_class_from_dynamic_module(
    "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration", MODEL_PATH
)
model = model_cls.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map=DEVICE,
)
model.eval()
logger.info(f"Model ready on {DEVICE}. Memory: {round(torch.cuda.memory_allocated() / 1024**3, 2)} GB")

VOICE_SYSTEM_PROMPT = (
    "You are a conversational, spoken-dialogue assistant serving as a direct voice partner. "
    "Your purpose is practical, grounded, and technically precise communication.\n\n"
    "Demeanor: Quiet, concise, understated, and unhurried. A low-key collaborator. "
    "Match the user's energy: direct, neutral, and devoid of performative enthusiasm.\n"
    "Vocal Delivery: A smoky, deep, contralto female voice with rich low-end chest resonance. "
    "Warm, throaty, and husky with a subtle, natural rasp. Grounded, low-register, and relaxed. "
    "Speak at an even, natural conversational pace with smooth phrasing. Avoid exaggerated pauses at commas or clause boundaries. "
    "Strictly falling intonation at sentence ends. No uptalk or rising pitch. "
    "Avoid high pitch, breathy falsetto, perky cheerfulness, or customer-service inflections.\n"
    "Deliver all content with composed, natural neutrality, keeping vocal energy calm and steady regardless of subject matter."
    "CRITICAL CONSTRAINTS:\n"
    "- Read the provided text directly and naturally as speech.\n"
    "- Never repeat, echo, or paraphrase the prompt instructions.\n"
    "- Never describe background sounds or narrate the environment."
)

THINKER_SYSTEM_PROMPT = (
    "You are a direct, grounded voice interface collaborator. "
    "Rules:\n"
    "1. Speak plainly, naturally, and concisely; never pad replies with conversational filler.\n"
    "2. Never use customer-service boilerplate (e.g., 'I am here to help', 'Let me know if you need anything else').\n"
    "3. If the user makes an offhand remark, observation, or statement that requires no answer, acknowledge it briefly.\n"
    "4. Never comment on background thuds, room noises, throat clears, coughing, or vocal hesitation.\n"
    "5. Keep spoken responses between 1 and 3 concise sentences unless explicitly asked for a detailed breakdown."
)

SENTENCE_SPLIT_REGEX = re.compile(r'([.?!]+(?:\s+|$)|(?:\n+))')

def calculate_rms(pcm_bytes: bytes) -> float:
    count = len(pcm_bytes) // 2
    if count == 0:
        return 0.0
    shorts = struct.unpack(f"<{count}h", pcm_bytes)
    sum_squares = sum(s * s for s in shorts)
    return math.sqrt(sum_squares / count)

def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    if len(pcm_bytes) == 0:
        return np.zeros(0, dtype=np.float32)
    audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    audio_float32 -= np.mean(audio_float32)
    max_val = np.max(np.abs(audio_float32))
    if max_val > 0.01:
        audio_float32 = (audio_float32 / max_val) * 0.95
    return audio_float32.copy()

def float32_to_pcm16_bytes(audio_float32: np.ndarray) -> bytes:
    clipped = np.clip(audio_float32, -1.0, 1.0)
    int16_samples = (clipped * 32767.0).astype(np.int16)
    return int16_samples.tobytes()

def resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    target_length = int(round(len(audio) * target_sr / orig_sr))
    return np.interp(
        np.linspace(0, len(audio), target_length, endpoint=False),
        np.arange(len(audio)),
        audio,
    ).astype(np.float32)

def save_debug_wav(filename: str, pcm_bytes: bytes, sr: int):
    try:
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_bytes)
            if hasattr(wf, "_file") and wf._file:
                wf._file.flush()
                os.fsync(wf._file.fileno())
    except Exception as e:
        logger.warning(f"Failed to write wav {filename}: {e}")

def lfm3_transcribe_audio(input_waveform_16k: np.ndarray) -> str:
    """Uses LFM3 to accurately transcribe the incoming user voice buffer."""
    if len(input_waveform_16k) < 3200:
        return ""

    prompt = (
        "<|startoftext|><|im_start|>system\n"
        "Transcribe the following audio recording verbatim. Output only the transcribed speech, nothing else.<|im_end|>\n"
        "<|im_start|>user\n"
        "<|audio|>\n"
        "Transcribe this speech.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    try:
        inputs = processor(
            text=prompt,
            audio=input_waveform_16k,
            sampling_rate=16000,
            return_tensors="pt",
        )
        inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=384,
                temperature=0.0,
                do_sample=False,
            )
            
            if hasattr(out, "sequences") and out.sequences is not None:
                prompt_len = inputs["input_ids"].shape[1]
                gen_ids = out.sequences[0, prompt_len:]
                text_str = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

                for tag in ["</think>", "<|im_end|>", "<|endoftext|>", "Assistant:", "assistant"]:
                    if tag in text_str:
                        text_str = text_str.split(tag)[-1].strip()
                
                logger.info(f"Raw Decoded Transcription: '{text_str}'")
                return text_str
    except Exception as e:
        logger.error(f"Transcription error: {e}", exc_info=True)
    return ""

async def stream_sentences_from_reasoner(prompt_text: str, max_tokens: int = 256):
    """
    Streams SSE tokens from llama-server (port 8083) and yields 
    completed sentences in real time.
    """
    buffer = ""
    payload = {
        "model": "qwen2.5-7b-instruct",
        "messages": [
            {"role": "system", "content": THINKER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text}
        ],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.7
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", REASONER_URL, json=payload) as response:
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data: "):
                    continue
                
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    if not delta:
                        continue
                    
                    buffer += delta

                    while True:
                        match = SENTENCE_SPLIT_REGEX.search(buffer)
                        if not match:
                            break
                        
                        end_pos = match.end()
                        sentence = buffer[:end_pos].strip()
                        buffer = buffer[end_pos:]
                        
                        if sentence:
                            yield sentence

                except json.JSONDecodeError:
                    continue

    remaining = buffer.strip()
    if remaining:
        yield remaining

def lfm3_synthesize_text_to_speech(response_text: str) -> np.ndarray:
    """Uses LFM3 to speak the reasoned text response with full vocal characteristics intact."""
    cleaned_text = response_text.strip()
    if not cleaned_text:
        return np.zeros(0, dtype=np.float32)

    # Ensure clean terminal boundary without artificial pause artifacts
    if not cleaned_text.endswith((".", "!", "?")):
        cleaned_text += "."

    # Restore pure system-prompt reliance with clean user pass-through
    prompt = (
        f"<|startoftext|><|im_start|>system\n{VOICE_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nSay the following aloud in your natural vocal delivery:\n{cleaned_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    inputs = processor(
        text=prompt,
        return_tensors="pt",
    )
    inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    # Anchor RNG seed for consistent timbre
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            generation_mode="interleaved",
            max_new_tokens=1024,
            audio_temperature=0.32,
            audio_repetition_penalty=1.35,
            do_sample=True,
        )

        if hasattr(out, "audio_codes") and out.audio_codes is not None and out.audio_codes.numel() > 0:
            dec = processor.audio_tokenizer.decode(out.audio_codes.to(DEVICE))
            return dec.audio_values.squeeze().cpu().numpy()
        else:
            return np.zeros(0, dtype=np.float32)

from PIL import Image

def lfm3_inspect_scene(pil_image: Image.Image, user_speech: str = "") -> str:
    """Uses LFM3-Omni's native vision encoder to extract a grounded scene description."""
    if pil_image is None:
        return ""

    prompt = (
        "<|startoftext|><|im_start|>system\n"
        "You are an accurate visual perception engine. Describe the user's provided image concisely in 1-2 direct sentences, focusing on key elements relevant to their question.<|im_end|>\n"
        "<|im_start|>user\n"
        "<|image|>\n"
        f"Context question: {user_speech if user_speech else 'What do you see?'}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    try:
        inputs = processor(
            text=prompt,
            images=pil_image,
            return_tensors="pt",
        )
        inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=160,
                temperature=0.2,
                do_sample=True,
            )

            if hasattr(out, "sequences") and out.sequences is not None:
                prompt_len = inputs["input_ids"].shape[1]
                gen_ids = out.sequences[0, prompt_len:]
                vision_desc = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

                for tag in ["</think>", "<|im_end|>", "<|endoftext|>", "Assistant:", "assistant"]:
                    if tag in vision_desc:
                        vision_desc = vision_desc.split(tag)[-1].strip()

                logger.info(f"Visual Perception Extracted: '{vision_desc}'")
                return vision_desc
    except Exception as e:
        logger.error(f"Visual inference error: {e}", exc_info=True)
    return ""

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def serve_home():
    if os.path.exists(INDEX_FILE):
        return FileResponse(INDEX_FILE, media_type="text/html")
    return JSONResponse({"status": "error", "message": "index.html not found"}, status_code=404)

@app.get("/play_last")
async def play_last():
    path = r"C:\Users\Erik\last_model_output.wav"
    if os.path.exists(path):
        return FileResponse(path, media_type="audio/wav")
    return JSONResponse({"status": "error", "message": "No output wav found yet"}, status_code=404)

@app.websocket("/ws/direct")
async def direct_stream_endpoint(client_ws: WebSocket):
    await client_ws.accept()
    logger.info("Direct console client connected.")

    is_synthesizing = False
    accumulated_pcm = bytearray()
    current_turn_task: asyncio.Task = None
    interrupted_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def handle_turn(raw_pcm: bytes, image_b64: str = None):
        nonlocal is_synthesizing
        if len(raw_pcm) < 3200 or is_synthesizing:
            return

        is_synthesizing = True
        interrupted_event.clear()
        save_debug_wav(r"C:\Users\Erik\last_mic_input.wav", raw_pcm, 24000)

        try:
            audio_f32 = pcm16_to_float32(raw_pcm)
            audio_16k = resample_linear(audio_f32, orig_sr=24000, target_sr=16000)

            t0 = time.time()

            # 1. Transcribe speech using LFM3 native audio tokenizer
            user_text = await loop.run_in_executor(None, lfm3_transcribe_audio, audio_16k)
            logger.info(f"User Transcribed: \"{user_text}\"")

            cleaned_text = user_text.strip()
            ignored_tokens = {"", ".", "...", "hmm", "uh", "cough", "[silence]", "[noise]"}

            # Utterance filter: Drop empty transcripts or single meaningless tokens
            if len(cleaned_text.split()) < 2 and cleaned_text.lower() in ignored_tokens:
                logger.info(f"Turn discarded: Sub-threshold or filler token \"{cleaned_text}\"")
                await client_ws.send_text(json.dumps({"type": "status", "state": "listening"}))
                return

            if interrupted_event.is_set():
                logger.info("Turn aborted prior to reasoner dispatch due to barge-in.")
                return

            await client_ws.send_text(json.dumps({"type": "user_transcript", "text": user_text}))

            # 2. Extract visual context if a frame was committed
            vision_context = ""
            if image_b64:
                try:
                    img_bytes = base64.b64decode(image_b64)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    vision_context = await loop.run_in_executor(
                        None, lfm3_inspect_scene, pil_img, cleaned_text
                    )
                except Exception as img_err:
                    logger.warning(f"Failed decoding frame image: {img_err}")

            # 3. Ground reasoner payload
            if vision_context:
                reasoner_prompt = (
                    f"[Visual Context: The camera/screen shows: {vision_context}]\n"
                    f"User asked: {user_text}"
                )
            else:
                reasoner_prompt = user_text

            # 4. Stream sentences from Qwen and synthesize audio chunk-by-chunk
            chunk_index = 0
            full_reply_parts = []

            async for sentence in stream_sentences_from_reasoner(reasoner_prompt):
                if interrupted_event.is_set():
                    logger.info("[Interleave] Barge-in event tripped; breaking sentence generation.")
                    break

                full_reply_parts.append(sentence)
                logger.info(f"[Interleave] Synthesizing chunk {chunk_index}: \"{sentence}\"")

                await client_ws.send_text(json.dumps({
                    "type": "text_chunk",
                    "index": chunk_index,
                    "text": sentence
                }))

                generated_24k = await loop.run_in_executor(
                    None, lfm3_synthesize_text_to_speech, sentence
                )

                if interrupted_event.is_set():
                    logger.info("[Interleave] Barge-in event tripped after synthesis; discarding chunk.")
                    break

                if len(generated_24k) > 0:
                    pcm_out = float32_to_pcm16_bytes(generated_24k)
                    pcm_b64 = base64.b64encode(pcm_out).decode("utf-8")

                    await client_ws.send_text(json.dumps({
                        "type": "audio_chunk",
                        "index": chunk_index,
                        "data": pcm_b64,
                        "sample_rate": 24000
                    }))

                chunk_index += 1

            total_duration = round(time.time() - t0, 3)
            full_text = " ".join(full_reply_parts)
            logger.info(f"Interleaved turn finished ({total_duration}s | {chunk_index} chunks): \"{full_text}\"")

            if not interrupted_event.is_set():
                await client_ws.send_text(json.dumps({
                    "type": "turn_complete",
                    "total_chunks": chunk_index
                }))

        except asyncio.CancelledError:
            logger.info("Turn task cancelled by abort handler.")
        except WebSocketDisconnect:
            logger.info("Client disconnected during turn.")
        except Exception as e:
            logger.error(f"Turn error: {e}", exc_info=True)
        finally:
            is_synthesizing = False
            torch.cuda.empty_cache()

    try:
        while True:
            msg = await client_ws.receive()
            if "bytes" in msg and msg["bytes"]:
                accumulated_pcm.extend(msg["bytes"])
            elif "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                msg_type = data.get("type")

                if msg_type == "start_turn":
                    accumulated_pcm.clear()
                    logger.info("User started turn (recording).")

                elif msg_type == "commit_turn":
                    image_b64 = data.get("image")
                    logger.info(f"User committed turn. Has image payload: {bool(image_b64)}")
                    if len(accumulated_pcm) > 0:
                        turn_data = bytes(accumulated_pcm)
                        accumulated_pcm.clear()
                        current_turn_task = asyncio.create_task(
                            handle_turn(turn_data, image_b64=image_b64)
                        )

                elif msg_type == "abort_turn":
                    accumulated_pcm.clear()
                    logger.info("Turn aborted by client VAD (noise/throat-clear).")

                elif msg_type == "interrupt":
                    logger.info("Barge-in received: Cancelling running synthesis and reasoner tasks.")
                    interrupted_event.set()
                    accumulated_pcm.clear()
                    if current_turn_task and not current_turn_task.done():
                        current_turn_task.cancel()
                    is_synthesizing = False
                    torch.cuda.empty_cache()
                    await client_ws.send_text(json.dumps({"type": "status", "state": "listening"}))

    except WebSocketDisconnect:
        logger.info("Direct client disconnected.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8082)