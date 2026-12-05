# Decoupled Cognitive Shunt Voice Architecture (CSVA) — v1.6.0

A 100% local, low-latency multimodal voice and vision assistant built for single-GPU consumer hardware.

**Models**
- **Talker / Sensory I/O:** `OpenIntelligenceNet/LFM3-Omni-2B-Uncensored` (FP16 via PyTorch / `transformers` on CUDA, port `8082`)
- **Thinker / Reasoner:** `Qwen 3.5 9B` (`qwen-9b-tools.gguf` Q4_K_M GGUF via standalone `llama-server.exe`, port `8083`)

---

## Why a Cognitive Shunt?

Small 2B omni-modal models speak naturally with strong prosodic inflection and fast acoustic/visual perception, but degrade on complex multi-step reasoning. Conversely, 9B+ reasoning models think well but suffer heavy turn latency when bolted onto traditional cascaded STT → LLM → TTS stacks.

CSVA isolates each model to what it does best: **LFM3-Omni-2B** handles native speech transcription, frame-on-commit visual grounding, and 24 kHz LiquidCodec speech synthesis, while **Qwen 3.5 9B** runs in an isolated C++ `llama-server.exe` process handling multi-turn dialogue and reasoning over local HTTP/SSE.

---

## Architecture & Data Flow

```text
[Browser Console: index.html (Thorium / Chromium)]
  │  24 kHz PCM16 Audio + Live VAD Gate + Optional 640px JPEG Frame on Commit
  ▼  WebSocket (/ws/direct on :8082)
[FastAPI Bridge: bridge_native.py]
  │
  ├─► Audio DSP (audio_dsp.py)
  │     • Noise-floor-guarded normalization + torchaudio sinc resample (24 kHz → 16 kHz)
  │
  ├─► Serialized CUDA Actor (lfm3_engine.py — LFM3-Omni-2B FP16)
  │     • Native speech transcription (ASR)
  │     • Optional frame-on-commit visual scene grounding (Camera / Screen)
  │
  ├─► Cognitive Shunt Producer (reasoner_client.py → llama-server.exe :8083)
  │     • Multi-turn rolling history + llama-server KV prefix cache reuse
  │     • Dual-channel SSE demuxer (reasoning_content / <think> → UI accordion)
  │     • Bridge-enforced deliberation cap (Brief / Deep) + Direct zero-think mode
  │     • Abbreviation- and number-safe clause splitter
  │
  └─► Async Queue → Serialized CUDA TTS Consumer (lfm3_engine.py)
        • Seed-anchored (seed 42) interleaved LiquidCodec synthesis → 24 kHz PCM16
        • Epoch-tagged (turn_id) audio_chunk frames streamed back over WebSocket
  ▼
[Web Audio Gapless Timeline Playback + 12ms Fade-Out Interrupt]

---

What's New in v1.6.0

Modular Codebase & config.toml: Refactored the monolithic bridge into focused modules (config.py, audio_dsp.py, lfm3_engine.py, reasoner_client.py, bridge_native.py) driven by a single config.toml (Python 3.11 stdlib tomllib, zero hardcoded user paths).

Serialized CUDA Actor & Deterministic turn_id Fencing: All LFM3 inference runs through a single-thread CUDA lock so rapid interrupts or multiple tabs can never collide on GPU memory. Every WebSocket packet is fenced with a monotonic turn_id + interrupt_ack handshake, eliminating stale "zombie" audio chunks.

3-Way Live Reasoning Mode Switch (Direct / Brief / Deep): Switch reasoning depth mid-conversation without restarting llama-server.exe. Includes a collapsible live deliberation drawer and bridge-enforced thought caps so Brief and Deep never stall or exhaust max_tokens.

Multi-Turn Rolling Memory: Token-budgeted FIFO conversation history (ConversationHistory) with a live Stored Turns counter and one-click Clear Context button, achieving up to ~90–99% KV-cache reuse across turns in llama-server.exe.
Clause-Level Streaming TTS & Gapless Audio: Splits long replies at natural clause boundaries (,, ;, :, —) for faster time-to-first-audio while protecting abbreviations (Dr., e.g.) and decimals (3.14), paired with gapless Web Audio scheduling and a 12 ms GainNode fade-out on interrupt (zero click/pop).

Visual VAD Gate Slider & Toggleable Barge-In: Live sidebar VAD Gate slider with a yellow threshold marker drawn directly on the VU meter, plus a live toggle between Voice VAD (hardened against mouse clicks/chair creaks) and Manual Key (Esc) barge-in.
Multimodal Vision Feed: Frame-on-commit Camera and Screen Share capture grounded via LFM3-Omni's native vision encoder.

Health & Per-Turn Telemetry: /health endpoint reporting LFM3 VRAM + reasoner reachability, plus per-turn latency metrics (ASR, TTFT, TTS, Total, VRAM) logged to console and rendered per reply.

---

C:\AI\lfm3_bridge\
├── config.toml                   # Paths, ports, audio DSP, prompts, reasoning presets
├── config.py                     # Typed stdlib tomllib config loader
├── audio_dsp.py                  # torchaudio sinc resampling, noise-floor guard, TTS sanitizer
├── lfm3_engine.py                # Single-writer CUDA actor for LFM3 ASR, Vision, and TTS
├── reasoner_client.py            # Persistent httpx SSE client, demuxer, clause splitter, history
├── bridge_native.py              # FastAPI server, producer/consumer pipeline, WebSocket router
├── index.html                    # Dark-mode Web Audio / WebSocket console
├── run_console.bat               # Launches bridge_native.py on port 8082
└── llama.cpp Reasoner Shunt.bat  # Launches llama-server.exe on port 8083

---

Hardware & Observed Benchmarks

Host: Windows 11 Pro, NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), CUDA 12.8
Steady-State VRAM: ~12.2–13.4 GB total (~4.07 GB LFM3 FP16 + Qwen 3.5 9B Q4_K_M + Q8 KV cache on 1 slot), ~40–48 °C
Reasoner Flags: -np 1 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --jinja --reasoning-format deepseek
Audio Pipeline: 24 kHz Web Audio capture/playback; torchaudio 24 kHz → 16 kHz anti-aliased ASR input

---

QuickStart

Verify paths in config.toml and llama.cpp Reasoner Shunt.bat.
Start the reasoning backend: run llama.cpp Reasoner Shunt.bat (port 8083).
Start the multimodal bridge: run run_console.bat (port 8082).
Verify health at http://localhost:8082/health (or http://<LAN_IP>:8082/health).
Open http://localhost:8082 in Thorium or Chromium.
	LAN Mic Note: When connecting from another machine over plain HTTP, whitelist http://<SERVER_IP>:8082 in chrome://flags/	#unsafely-treat-insecure-origin-as-secure.

---

Console Controls

Space: Mic On / Off (with 350 ms click-debounce)
Esc: Interrupt active playback/generation (or Mute if idle)
VAD Gate Slider: Dial just above ambient clicks/creaks using the yellow tick on the VU bar
Barge-In Mode: Voice VAD | Manual Key
Reasoning Mode: Direct | Brief | Deep
Multimodal Feed: Toggle Camera or Screen (frame captured automatically on turn commit)

---

Roadmap (Next Iterations)

Release microphone tracks cleanly on Mute (clear browser active-mic indicator) and streamline Space / Esc keybind ergonomics.
Adaptive deliberation gating (auto-bypass thinking on brief social acknowledgments and carry capped Brief scratchpad context forward).
Sandboxed local tool calling (psutil, nvidia-smi, local file inspection) via the Qwen reasoner shunt.
Local RAG / persistent cross-session memory.
LFM3 inference speedups (native Windows CUDA 12.8 causal_conv1d wheel and static KV prefix caching for VOICE_SYSTEM_PROMPT).
Frontend mic capture migration from ScriptProcessorNode to AudioWorkletNode.