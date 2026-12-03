# =====================================================================
# LFM3-Omni Native Conversational Console (Push-to-Talk & Strict Dialog)
# Host Port: 8082 | FastAPI + Direct Web Audio Interface + Port 8083 Reasoner
# =====================================================================

import asyncio
import base64
import json
import logging
import math
import os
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
    "Speak at an unhurried, steady pace with natural pauses between clauses. "
    "Strictly falling intonation at sentence ends. No uptalk or rising pitch. "
    "Avoid high pitch, breathy falsetto, perky cheerfulness, or customer-service inflections.\n"
    "CRITICAL CONSTRAINTS:\n"
    "- Read the provided text directly and naturally as speech.\n"
    "- Never repeat, echo, or paraphrase the prompt instructions.\n"
    "- Never describe background sounds or narrate the environment."
)

THINKER_SYSTEM_PROMPT = (
    "You are a thoughtful, direct, and concise conversational partner. "
    "Respond in clear, natural, spoken English suitable for direct voice synthesis. "
    "Never use markdown formatting, asterisks, bullet points, numbered lists, or headers. "
    "Keep answers strictly between 2 to 4 spoken sentences. Be concise and grounded."
)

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
            # Guarantee the file is flushed to disk before the browser requests /play_last
            if hasattr(wf, "_file") and wf._file:
                wf._file.flush()
                os.fsync(wf._file.fileno())
    except Exception as e:
        logger.warning(f"Failed to write wav {filename}: {e}")

async def query_reasoner(prompt_text: str) -> str:
    """Sends user transcription to Qwen 2.5 7B running on standalone llama-server (port 8083)."""
    if not prompt_text.strip():
        return ""

    payload = {
        "model": "qwen2.5-7b-instruct",
        "messages": [
            {"role": "system", "content": THINKER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text}
        ],
        "temperature": 0.7,
        "max_tokens": 120
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(REASONER_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception as err:
        logger.error(f"[Reasoner Error] Could not query port 8083: {err}")
        return prompt_text

def lfm3_transcribe_audio(input_waveform_16k: np.ndarray) -> str:
    """Uses LFM3 to accurately transcribe the incoming user voice buffer."""
    if len(input_waveform_16k) < 3200:
        return ""

    # Correct native chat template for audio-to-text transcription in LFM3-Omni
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
                max_new_tokens=96,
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

def lfm3_synthesize_text_to_speech(response_text: str) -> np.ndarray:
    """Uses LFM3 to speak the reasoned text response with full vocal characteristics intact."""
    cleaned_text = response_text.strip()
    if not cleaned_text:
        return np.zeros(0, dtype=np.float32)

    # Clean terminal punctuation and subtle acoustic trail padding
    if not cleaned_text.endswith((".", "!", "?")):
        cleaned_text += "."
    cleaned_text += " ..."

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

    # Anchor RNG seed: Seed 42 locks the female acoustic branch while permitting full vocal color
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            generation_mode="interleaved",
            max_new_tokens=1024,
            audio_temperature=0.32,          # Restored warmth, rasp, and falling cadence
            audio_repetition_penalty=1.35,
            do_sample=True,
        )

        if hasattr(out, "audio_codes") and out.audio_codes is not None and out.audio_codes.numel() > 0:
            dec = processor.audio_tokenizer.decode(out.audio_codes.to(DEVICE))
            return dec.audio_values.squeeze().cpu().numpy()
        else:
            return np.zeros(0, dtype=np.float32)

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
    loop = asyncio.get_running_loop()

    async def handle_turn(raw_pcm: bytes):
        nonlocal is_synthesizing
        if len(raw_pcm) < 3200 or is_synthesizing:
            return

        is_synthesizing = True
        save_debug_wav(r"C:\Users\Erik\last_mic_input.wav", raw_pcm, 24000)

        try:
            audio_f32 = pcm16_to_float32(raw_pcm)
            audio_16k = resample_linear(audio_f32, orig_sr=24000, target_sr=16000)

            t0 = time.time()

            # 1. Transcribe speech using LFM3 native audio tokenizer
            user_text = await loop.run_in_executor(None, lfm3_transcribe_audio, audio_16k)
            logger.info(f"User Transcribed: \"{user_text}\"")

            if not user_text.strip():
                logger.info("Turn discarded: Empty transcript.")
                return

            await client_ws.send_text(json.dumps({"type": "user_transcript", "text": user_text}))

            # 2. Intercept and route to standalone Qwen 2.5 7B server (port 8083)
            reasoned_response = await query_reasoner(user_text)
            logger.info(f"Thinker Output: \"{reasoned_response}\"")

            # 3. Synthesize speech using LFM3 native vocal delivery
            generated_24k = await loop.run_in_executor(
                None, lfm3_synthesize_text_to_speech, reasoned_response
            )

            gen_duration = round(time.time() - t0, 3)
            audio_length = round(len(generated_24k) / 24000.0, 2)

            if len(generated_24k) > 0 and reasoned_response:
                logger.info(f"Direct turn completed ({gen_duration}s | {audio_length}s audio): \"{reasoned_response}\"")
                pcm_out = float32_to_pcm16_bytes(generated_24k)
                save_debug_wav(r"C:\Users\Erik\last_model_output.wav", pcm_out, 24000)

                await client_ws.send_text(json.dumps({"type": "transcript", "text": reasoned_response}))
                await client_ws.send_text(json.dumps({"type": "play_turn"}))
            else:
                logger.info("Turn discarded: No audio generated.")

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
                if data.get("type") == "start_turn":
                    accumulated_pcm.clear()
                    logger.info("User started turn (recording).")
                elif data.get("type") == "commit_turn":
                    logger.info("User committed turn. Processing...")
                    if len(accumulated_pcm) > 0:
                        turn_data = bytes(accumulated_pcm)
                        accumulated_pcm.clear()
                        asyncio.create_task(handle_turn(turn_data))

    except WebSocketDisconnect:
        logger.info("Direct client disconnected.")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8082)