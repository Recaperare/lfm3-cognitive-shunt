from __future__ import annotations

import inspect
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from audio_dsp import sanitize_for_tts
from config import load_config
from lfm3_engine import LFM3Engine

TEST_SENTENCES = [
    # Short first-clause chunk (~45 chars)
    "That sounds like a solid plan for tonight.",
    # Medium conversational chunk (~115 chars)
    "If you are feeling good about it, then that rhythm is already working well for you without forcing anything.",
    # Longer breath-group chunk (~180 chars)
    "Whenever you hit those quieter details later in the week, the rest can easily wait for another day so you actually get a calm, unhurried evening.",
]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _inventory_conv_layers(model: nn.Module) -> None:
    counts: Counter[tuple[str, int, int]] = Counter()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv1d) and mod.groups == mod.out_channels and mod.groups > 1:
            top = name.split(".")[0]
            k = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else int(mod.kernel_size)
            counts[(top, k, mod.out_channels)] += 1

    print("\n=== Depthwise Conv1d Inventory (module, kernel_width, channels) ===")
    for (top, k, ch), n in sorted(counts.items()):
        print(f"  {top:22s} | width={k:<2d} | channels={ch:<5d} | layers={n}")

    # Check text_config layer types if present
    text_cfg = getattr(getattr(model, "config", None), "text_config", None)
    if text_cfg is not None:
        layer_types = getattr(text_cfg, "layer_types", None)
        conv_l = getattr(text_cfg, "conv_L_cache", None)
        if layer_types:
            print(f"  text_config.layer_types: {dict(Counter(layer_types))} | conv_L_cache={conv_l}")


def _check_runtime_kernels(engine: LFM3Engine) -> None:
    from transformers.utils import is_triton_available

    print("\n=== Runtime Kernel & Cache Inspection ===")
    print(f"  torch={torch.__version__} | cuda={torch.version.cuda} | triton_available={is_triton_available()}")
    try:
        sig = inspect.signature(engine.model.generate)
        params = list(sig.parameters.keys())
        print(f"  model.generate params ({len(params)}): {params}")
    except Exception as exc:
        print(f"  model.generate signature error: {exc}")

    # Check if forward() accepts past_key_values / cache
    try:
        fsig = inspect.signature(engine.model.forward)
        print(f"  model.forward params: {list(fsig.parameters.keys())}")
    except Exception as exc:
        print(f"  model.forward signature error: {exc}")


def _profile_tts(engine: LFM3Engine, sentence: str, label: str) -> dict:
    cleaned = sanitize_for_tts(sentence)
    prompt = (
        f"<|startoftext|><|im_start|>system\n{engine.cfg.voice_system_prompt}<|im_end|>\n"
        f"<|im_start|>user\nSay the following aloud in your natural vocal delivery:\n{cleaned}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    _sync()
    t0 = time.perf_counter()
    inputs = engine.processor(text=prompt, return_tensors="pt")
    inputs = {k: v.to(engine.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    _sync()
    t_prep = (time.perf_counter() - t0) * 1000.0
    prompt_toks = int(inputs["input_ids"].shape[1])

    torch.manual_seed(engine.cfg.lfm3.audio_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(engine.cfg.lfm3.audio_seed)

    _sync()
    t1 = time.perf_counter()
    with torch.inference_mode():
        out = engine.model.generate(
            **inputs,
            generation_mode="interleaved",
            max_new_tokens=engine.cfg.lfm3.tts_max_new_tokens,
            audio_temperature=engine.cfg.lfm3.audio_temperature,
            audio_repetition_penalty=engine.cfg.lfm3.audio_repetition_penalty,
            do_sample=True,
        )
    _sync()
    t_gen = (time.perf_counter() - t1) * 1000.0

    seq_new = 0
    if hasattr(out, "sequences") and out.sequences is not None:
        seq_new = int(out.sequences.shape[1]) - prompt_toks

    audio_frames = 0
    audio_shape = None
    wav_sec = 0.0
    t_voc = 0.0

    if hasattr(out, "audio_codes") and out.audio_codes is not None and out.audio_codes.numel() > 0:
        audio_shape = tuple(out.audio_codes.shape)
        # Last dimension is typically frames/steps; report both shape and last dim
        audio_frames = int(out.audio_codes.shape[-1])
        _sync()
        t2 = time.perf_counter()
        with torch.inference_mode():
            dec = engine.processor.audio_tokenizer.decode(out.audio_codes.to(engine.device))
            wav = dec.audio_values.squeeze().detach().cpu().numpy().astype(np.float32)
        _sync()
        t_voc = (time.perf_counter() - t2) * 1000.0
        wav_sec = wav.size / float(engine.cfg.audio.client_sample_rate)

    total_ms = t_prep + t_gen + t_voc
    rtf = (total_ms / 1000.0) / wav_sec if wav_sec > 0 else 0.0
    gen_steps = max(seq_new, audio_frames)
    tps = (gen_steps / (t_gen / 1000.0)) if t_gen > 0 else 0.0

    print(
        f"  [{label}] chars={len(cleaned):3d} | prompt_toks={prompt_toks:3d} | "
        f"prep={t_prep:5.1f}ms | gen={t_gen:7.1f}ms (seq+{seq_new}, audio={audio_shape}, ~{tps:5.1f} step/s) | "
        f"voc={t_voc:5.1f}ms | TOTAL={total_ms:7.1f}ms | wav={wav_sec:4.2f}s | RTF={rtf:.2f}x"
    )
    return {
        "prep_ms": t_prep,
        "gen_ms": t_gen,
        "voc_ms": t_voc,
        "total_ms": total_ms,
        "wav_sec": wav_sec,
        "rtf": rtf,
    }


def _profile_asr(engine: LFM3Engine) -> None:
    # 2.5s quiet synthetic tone purely to measure fixed ASR encoder+decode timing
    sr = engine.cfg.audio.asr_sample_rate
    t = np.linspace(0.0, 2.5, int(sr * 2.5), dtype=np.float32)
    wave = (0.02 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    prompt = (
        "<|startoftext|><|im_start|>system\n"
        "Transcribe the following audio recording verbatim. "
        "Output only the transcribed speech, nothing else.<|im_end|>\n"
        "<|im_start|>user\n"
        "<|audio|>\n"
        "Transcribe this speech.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    _sync()
    t0 = time.perf_counter()
    inputs = engine.processor(text=prompt, audio=wave, sampling_rate=sr, return_tensors="pt")
    inputs = {k: v.to(engine.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    with torch.inference_mode():
        _ = engine.model.generate(
            **inputs,
            max_new_tokens=32,
            temperature=0.0,
            do_sample=False,
        )
    _sync()
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n=== ASR 2.5s Warm Timing ===\n  ASR total={ms:.1f}ms")


def main() -> None:
    cfg = load_config()
    engine = LFM3Engine(cfg)
    engine.load()

    _inventory_conv_layers(engine.model)
    _check_runtime_kernels(engine)

    print("\n=== TTS Warmup ===")
    _profile_tts(engine, "Warmup sentence.", "warmup")

    print("\n=== TTS Baseline Benchmark (3 Realistic Clauses) ===")
    results = []
    for i, sent in enumerate(TEST_SENTENCES, start=1):
        results.append(_profile_tts(engine, sent, f"chunk{i}"))

    tot_ms = sum(r["total_ms"] for r in results)
    tot_gen = sum(r["gen_ms"] for r in results)
    tot_voc = sum(r["voc_ms"] for r in results)
    tot_wav = sum(r["wav_sec"] for r in results)
    vram = engine.vram_stats()
    print(
        f"\n=== Summary (3 chunks) ===\n"
        f"  Total={tot_ms:.1f}ms (gen={tot_gen:.1f}ms [{tot_gen/tot_ms*100:.1f}%], "
        f"voc={tot_voc:.1f}ms [{tot_voc/tot_ms*100:.1f}%]) | "
        f"Audio={tot_wav:.2f}s | Overall RTF={(tot_ms/1000.0)/tot_wav:.2f}x | "
        f"VRAM alloc={vram.vram_allocated_gb:.2f}GB"
    )

    _profile_asr(engine)
    engine.shutdown()


if __name__ == "__main__":
    main()