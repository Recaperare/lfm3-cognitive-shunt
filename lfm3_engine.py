from __future__ import annotations

import asyncio
import logging
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, StoppingCriteria, StoppingCriteriaList
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from audio_dsp import sanitize_for_tts
from config import AppConfig

logger = logging.getLogger("LFM3-Engine")

_CONTROL_TAGS = ("</think>", "<|im_end|>", "<|endoftext|>", "Assistant:", "assistant\n")

_DEFAULT_LIVE_VISION_SYSTEM = (
    "You are an accurate visual perception engine. Describe the user's provided image "
    "concisely in 1-2 direct sentences, focusing on key elements relevant to their question."
)


def _fused_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Single-kernel CUDA RMSNorm replacing eager 6-op Python RMSNorm."""
    w = self.weight if self.weight.dtype == hidden_states.dtype else self.weight.to(hidden_states.dtype)
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), w, self.variance_epsilon)


class AbortStoppingCriteria(StoppingCriteria):
    """Cooperatively halts model.generate() on the very next token step when aborted."""

    def __init__(self, abort_event: threading.Event):
        self.abort_event = abort_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.abort_event.is_set()


@dataclass
class EngineMetrics:
    vram_allocated_gb: float
    vram_reserved_gb: float
    device: str
    supports_stopping_criteria: bool


class LFM3Engine:
    """
    Single-writer CUDA actor for LFM3-Omni-2B.
    Guarantees that concurrent turns or multiple browser tabs NEVER call
    model.generate() or mutate CUDA RNG simultaneously.
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.device = cfg.lfm3.device if torch.cuda.is_available() else "cpu"
        self._dtype = torch.float16 if cfg.lfm3.dtype == "float16" else torch.bfloat16

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lfm3-cuda")
        self._gpu_lock = asyncio.Lock()
        self._supports_stopping_criteria = False

        self.processor: Any = None
        self.model: Any = None

    def _apply_fused_rms_norm(self) -> int:
        patched = 0
        for mod in self.model.modules():
            if type(mod).__name__ in ("Lfm3RMSNorm", "Lfm3OmniRMSNorm"):
                mod.forward = types.MethodType(_fused_rms_norm_forward, mod)
                patched += 1
        return patched

    def _apply_depth_decoder_compile(self) -> bool:
        if not self.device.startswith("cuda"):
            return False
        inner = getattr(self.model, "model", None)
        depth_decoder = getattr(inner, "depth_decoder", None)
        if depth_decoder is None:
            return False
        try:
            inner.depth_decoder = torch.compile(
                depth_decoder,
                mode="reduce-overhead",
                fullgraph=False,
            )
            return True
        except Exception as exc:
            logger.warning("Could not torch.compile depth_decoder; continuing in eager mode: %s", exc)
            return False

    def _warmup_sync(self) -> None:
        """Pre-compile Triton/CUDA graphs and warm the audio encoder so Turn 1 has zero cold stall."""
        t0 = time.perf_counter()
        dummy_abort = threading.Event()
        try:
            _, tts_ms = self._synthesize_sync("Ready.", dummy_abort)
            quiet = np.zeros(int(self.cfg.audio.asr_sample_rate * 0.5), dtype=np.float32)
            _, asr_ms = self._transcribe_sync(quiet, dummy_abort)
            self._empty_cache_sync()
            logger.info(
                "LFM3 warmup complete in %.2fs (TTS+compile=%.0fms, ASR=%.0fms)",
                time.perf_counter() - t0, tts_ms, asr_ms,
            )
        except Exception as exc:
            logger.warning("LFM3 startup warmup encountered a non-fatal error: %s", exc)

    def load(self) -> None:
        logger.info("Loading LFM3-Omni weights from %s onto %s...", self.cfg.lfm3.model_path, self.device)
        t0 = time.perf_counter()

        if self.device.startswith("cuda"):
            torch.set_float32_matmul_precision("high")

        self.processor = AutoProcessor.from_pretrained(
            self.cfg.lfm3.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        model_cls = get_class_from_dynamic_module(
            "modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
            self.cfg.lfm3.model_path,
            local_files_only=True,
        )
        self.model = model_cls.from_pretrained(
            self.cfg.lfm3.model_path,
            torch_dtype=self._dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()

        opts: list[str] = []
        if self.cfg.lfm3.fused_rms_norm:
            n_norms = self._apply_fused_rms_norm()
            opts.append(f"fused_rms_norm={n_norms}")
        if self.cfg.lfm3.compile_depth_decoder and self._apply_depth_decoder_compile():
            opts.append("depth_decoder=compiled(reduce-overhead)")

        load_s = time.perf_counter() - t0
        logger.info(
            "LFM3-Omni weights loaded in %.2fs on %s (%s)",
            load_s, self.device, ", ".join(opts) if opts else "eager",
        )

        if self.cfg.lfm3.warmup_on_load:
            self._executor.submit(self._warmup_sync).result()

        m = self.vram_stats()
        logger.info(
            "LFM3-Omni ready in %.2fs total (VRAM alloc=%.2f GB, reserved=%.2f GB)",
            time.perf_counter() - t0, m.vram_allocated_gb, m.vram_reserved_gb,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def vram_stats(self) -> EngineMetrics:
        if torch.cuda.is_available():
            alloc = round(torch.cuda.memory_allocated() / 1024**3, 2)
            resv = round(torch.cuda.memory_reserved() / 1024**3, 2)
        else:
            alloc = resv = 0.0
        return EngineMetrics(
            vram_allocated_gb=alloc,
            vram_reserved_gb=resv,
            device=self.device,
            supports_stopping_criteria=self._supports_stopping_criteria,
        )

    def _safe_generate(self, inputs: dict, abort_event: threading.Event, **gen_kwargs) -> Any:
        if self._supports_stopping_criteria:
            criteria = StoppingCriteriaList([AbortStoppingCriteria(abort_event)])
            try:
                return self.model.generate(**inputs, stopping_criteria=criteria, **gen_kwargs)
            except (TypeError, ValueError) as exc:
                if "stopping_criteria" in str(exc):
                    logger.warning("Dynamic LFM3 generate() does not support stopping_criteria; disabling.")
                    self._supports_stopping_criteria = False
                else:
                    raise
        return self.model.generate(**inputs, **gen_kwargs)

    @staticmethod
    def _clean_decoded(text: str) -> str:
        out = text.strip()
        for tag in _CONTROL_TAGS:
            if tag in out:
                out = out.split(tag)[-1].strip()
        return out

    def _transcribe_sync(self, waveform_16k: np.ndarray, abort_event: threading.Event) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if abort_event.is_set() or waveform_16k.size < 1600:
            return "", 0.0

        prompt = (
            "<|startoftext|><|im_start|>system\n"
            "Transcribe the following audio recording verbatim. "
            "Output only the transcribed speech, nothing else.<|im_end|>\n"
            "<|im_start|>user\n"
            "<|audio|>\n"
            "Transcribe this speech.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        try:
            inputs = self.processor(
                text=prompt,
                audio=waveform_16k,
                sampling_rate=self.cfg.audio.asr_sample_rate,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            with torch.inference_mode():
                out = self._safe_generate(
                    inputs,
                    abort_event,
                    max_new_tokens=self.cfg.lfm3.asr_max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                )
            if abort_event.is_set():
                return "", (time.perf_counter() - t0) * 1000.0

            if hasattr(out, "sequences") and out.sequences is not None:
                prompt_len = inputs["input_ids"].shape[1]
                gen_ids = out.sequences[0, prompt_len:]
                decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
                return self._clean_decoded(decoded), (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            logger.error("LFM3 transcription error: %s", exc, exc_info=True)
        return "", (time.perf_counter() - t0) * 1000.0

    def _inspect_scene_sync(
        self,
        pil_image: Image.Image,
        user_speech: str,
        abort_event: threading.Event,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if abort_event.is_set() or pil_image is None:
            return "", 0.0

        question = user_speech.strip() or "What do you see?"
        sys_txt = (system_prompt or "").strip() or _DEFAULT_LIVE_VISION_SYSTEM
        tok_cap = int(max_new_tokens) if max_new_tokens is not None else self.cfg.lfm3.vision_max_new_tokens

        prompt = (
            f"<|startoftext|><|im_start|>system\n{sys_txt}<|im_end|>\n"
            "<|im_start|>user\n"
            "<|image|>\n"
            f"Context question: {question}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        try:
            inputs = self.processor(text=prompt, images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            with torch.inference_mode():
                out = self._safe_generate(
                    inputs,
                    abort_event,
                    max_new_tokens=tok_cap,
                    temperature=0.2,
                    do_sample=True,
                )
            if abort_event.is_set():
                return "", (time.perf_counter() - t0) * 1000.0

            if hasattr(out, "sequences") and out.sequences is not None:
                prompt_len = inputs["input_ids"].shape[1]
                gen_ids = out.sequences[0, prompt_len:]
                decoded = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
                return self._clean_decoded(decoded), (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            logger.error("LFM3 vision error: %s", exc, exc_info=True)
        return "", (time.perf_counter() - t0) * 1000.0

    def _synthesize_sync(self, sentence: str, abort_event: threading.Event) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        cleaned = sanitize_for_tts(sentence)
        if abort_event.is_set() or not cleaned:
            return np.zeros(0, dtype=np.float32), 0.0

        prompt = (
            f"<|startoftext|><|im_start|>system\n{self.cfg.voice_system_prompt}<|im_end|>\n"
            f"<|im_start|>user\nSay the following aloud in your natural vocal delivery:\n{cleaned}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        try:
            inputs = self.processor(text=prompt, return_tensors="pt")
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

            torch.manual_seed(self.cfg.lfm3.audio_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(self.cfg.lfm3.audio_seed)

            with torch.inference_mode():
                out = self._safe_generate(
                    inputs,
                    abort_event,
                    generation_mode="interleaved",
                    max_new_tokens=self.cfg.lfm3.tts_max_new_tokens,
                    audio_temperature=self.cfg.lfm3.audio_temperature,
                    audio_repetition_penalty=self.cfg.lfm3.audio_repetition_penalty,
                    do_sample=True,
                )
                if abort_event.is_set():
                    return np.zeros(0, dtype=np.float32), (time.perf_counter() - t0) * 1000.0

                if hasattr(out, "audio_codes") and out.audio_codes is not None and out.audio_codes.numel() > 0:
                    dec = self.processor.audio_tokenizer.decode(out.audio_codes.to(self.device))
                    wav = dec.audio_values.squeeze().detach().cpu().numpy().astype(np.float32)
                    return wav, (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            logger.error("LFM3 TTS synthesis error: %s", exc, exc_info=True)
        return np.zeros(0, dtype=np.float32), (time.perf_counter() - t0) * 1000.0

    def _empty_cache_sync(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    async def transcribe(self, waveform_16k: np.ndarray, abort_event: threading.Event) -> Tuple[str, float]:
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            if abort_event.is_set():
                return "", 0.0
            return await loop.run_in_executor(self._executor, self._transcribe_sync, waveform_16k, abort_event)

    async def inspect_scene(
        self,
        pil_image: Image.Image,
        user_speech: str,
        abort_event: threading.Event,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, float]:
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            if abort_event.is_set():
                return "", 0.0
            return await loop.run_in_executor(
                self._executor,
                self._inspect_scene_sync,
                pil_image,
                user_speech,
                abort_event,
                system_prompt,
                max_new_tokens,
            )

    async def synthesize(self, sentence: str, abort_event: threading.Event) -> Tuple[np.ndarray, float]:
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            if abort_event.is_set():
                return np.zeros(0, dtype=np.float32), 0.0
            return await loop.run_in_executor(self._executor, self._synthesize_sync, sentence, abort_event)

    async def empty_cache(self) -> None:
        """Called inside the serialized GPU worker so it never races with active CUDA kernels."""
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            await loop.run_in_executor(self._executor, self._empty_cache_sync)