from __future__ import annotations

import logging
import re
import wave
from pathlib import Path

import numpy as np
import torch

from config import AudioConfig

logger = logging.getLogger("LFM3-DSP")

try:
    import torchaudio.functional as TAF
    _HAS_TORCHAUDIO = True
except Exception:
    _HAS_TORCHAUDIO = False

_IGNORED_FILLERS = {
    "", "hmm", "hm", "uh", "um", "ah", "oh", "eh", "mm", "mhm",
    "cough", "sigh", "silence", "noise", "blank_audio", "inaudible",
}
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]+")


def pcm16_to_float32(pcm_bytes: bytes, cfg: AudioConfig) -> np.ndarray:
    """Convert raw PCM16 mono bytes to DC-centered float32 with noise-floor-guarded gain."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)

    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len == 0:
        return np.zeros(0, dtype=np.float32)

    audio = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
    audio -= float(np.mean(audio))

    peak = float(np.max(np.abs(audio)))
    if peak >= cfg.norm_noise_floor:
        gain = min(cfg.norm_target_peak / peak, cfg.norm_max_gain)
        audio = np.clip(audio * gain, -1.0, 1.0)

    return np.ascontiguousarray(audio, dtype=np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased resampling via torchaudio (windowed sinc), with linear fallback."""
    if orig_sr == target_sr or audio.size == 0:
        return audio

    if _HAS_TORCHAUDIO:
        t = torch.from_numpy(audio)
        resampled = TAF.resample(t, orig_freq=orig_sr, new_freq=target_sr)
        return np.ascontiguousarray(resampled.numpy(), dtype=np.float32)

    target_len = int(round(audio.size * target_sr / orig_sr))
    return np.interp(
        np.linspace(0, audio.size, target_len, endpoint=False),
        np.arange(audio.size),
        audio,
    ).astype(np.float32)


def float32_to_pcm16_bytes(audio_float32: np.ndarray) -> bytes:
    if audio_float32.size == 0:
        return b""
    clipped = np.clip(audio_float32, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def is_meaningless_transcript(text: str) -> bool:
    """True if transcript is empty, pure punctuation, or a single filler/noise tag."""
    raw = text.strip()
    if not raw:
        return True
    normalized = _PUNCT_STRIP_RE.sub(" ", raw).strip().lower()
    if not normalized:
        return True
    words = normalized.split()
    return len(words) == 1 and words[0] in _IGNORED_FILLERS


def sanitize_for_tts(text: str) -> str:
    """Strip markdown/ellipsis drag artifacts and ensure clean terminal punctuation."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = cleaned.replace("…", " ").replace("...", " ")
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.rstrip(",;:—- ")
    if not cleaned:
        return ""
    if not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return cleaned


def save_debug_wav_sync(directory: Path, filename: str, pcm_bytes: bytes, sr: int) -> None:
    """Run inside a background executor; never blocks the async event loop."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tmp_path = directory / f".{filename}.tmp"
        final_path = directory / filename
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_bytes)
        tmp_path.replace(final_path)
    except Exception as e:
        logger.warning("Failed to write debug wav %s: %s", filename, e)