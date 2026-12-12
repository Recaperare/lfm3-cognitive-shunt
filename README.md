# Decoupled Cognitive Shunt Voice & Multimodal Architecture (CSVA / CSMA) -- v2.3

A 100% local, air-gap-ready, privacy-first multimodal voice, vision, and hybrid RAG assistant built for a single 16 GB consumer GPU.

## Core Models

- **Sensory I/O & Talker (`:8082`, LAN HTTPS):** `LFM3-Omni-2B-Uncensored` (FP16 PyTorch/CUDA on a dedicated 1-worker CUDA actor `lfm3-cuda`, fused RMSNorm, `torch.compile(mode="reduce-overhead")` depth decoder). Handles live ASR, frame-on-commit vision grounding, archival image captioning, and seed-anchored 24 kHz LiquidCodec TTS. **Invariant:** sensory I/O only -- never holds reasoning agency.
- **Modular Reasoning Brain (`:8083`, `127.0.0.1` HTTP):** Isolated `llama-server.exe` running **Gemma 4 12B QAT + MTP** speculative drafter (`Q4_K_M`, `CTX_SIZE=16384`, `-fa on`, `q8_0` KV cache on main + draft, ~58-107 tok/s, >99% KV prefix cache hit rate).

---

## Why a Cognitive Shunt?

Small 2B omni-modal models hear, see, and speak naturally with strong prosody, but degrade on multi-step reasoning and strict tool schemas. Larger reasoning models think reliably but pay heavy latency and lose acoustic nuance in traditional cascaded STT -> LLM -> TTS stacks.

CSVA isolates each model to what it does best: **LFM3-Omni-2B** absorbs raw audio/video tokens and drives 24 kHz speech output, while **Gemma 4 12B** runs in an isolated `llama-server.exe` process with a pure text/tool context window, parallel CPU paralinguistic recovery (`vocal_dsp.py`), and sandboxed local tool calling.

---

## Architecture & Data Flow

    [Clients: Desktop Thorium / iPad & Android Brave over LAN HTTPS]
      |  24 kHz PCM16 Audio + Live VAD Gate + Optional Vision Frame + Desk Composer
      v  WebSocket (/ws/direct on :8082, LAN Root CA TLS)
    [FastAPI Bridge: bridge_native.py]
      |
      +--> Audio DSP (audio_dsp.py) & Paralinguistics (vocal_dsp.py, 0 VRAM CPU)
      |      * Noise-floor normalization + torchaudio 24 kHz -> 16 kHz resampling
      |      * Parallel Median + MAD vocal biomarkers (~175 ms) -> biometrics.db
      |
      +--> Serialized CUDA Actor (lfm3_engine.py -- LFM3-Omni-2B FP16)
      |      * Live speech transcription (ASR) & frame-on-commit visual grounding
      |
      +--> Cognitive Shunt Producer (reasoner_client.py -> llama-server.exe :8083)
      |      * Live /props n_ctx auto-detection & KV-prefix-safe pre-flight guard
      |      * Dual-channel SSE demuxer (thinking accordion) + Direct/Brief/Deep modes
      |      * Role lenses (Observer, Analyst, Sparring, Utility, Custom)
      |      * Local tools (local_tools.py): Hybrid Data Vault, Core Profile, Biometrics
      |      * Abbreviation-safe clause splitter + final-round prose synthesis cue
      |
      +--> Serialized CUDA TTS Consumer (lfm3_engine.py + audio_dsp.py)
             * TTS hygiene (strips bracket citations, UUIDs, markdown, identity triggers)
             * Active-speech RMS leveling + soft-knee limiting -> 24 kHz PCM16 stream
      v
    [Web Audio Gapless Playback + Voice Oscilloscope + 12 ms Fade-Out Interrupt]

---

## Highlights in v2.3

- **16K Context Sweet Spot & Context Hardening:** Doubled Gemma 4 12B QAT + MTP context to `16384` tokens (+114 MiB VRAM via hybrid sliding-window attention + `-fa on` + `q8_0` KV cache). Added live `/props` `n_ctx` detection, KV-prefix-safe history trimming, compact tool payloads (~4.1x token reduction), and a final-round synthesis cue to prevent raw JSON tool-call leaks.
- **Encrypted Local Data Vault & Universal Viewer:** Hybrid SQLite FTS5 + 0-VRAM CPU `multilingual-e5-base` int8 semantic RRF search with move-safe SHA-256 identity tracking (`vault_store.py`, `vault_embed.py`, `vault_media.py`, `ingest_vault.py`). Supports media-type filtering (`image | video | audio | document`), EXIF-oriented thumbnails, HTTP Range video streaming, sandboxed HTML preview, pure-Python RTF/OLE2 `.doc` extraction, a full-screen **Universal Lightbox Viewer**, and inline clickable photo strips inside chat.
- **Airlock Research Suite (`airlock/` + `airlock_intake.py`):** Air-gap-safe research workflow running on a separate internet-connected workstation. Harvests RSS/civic feeds, YouTube channels, and public-domain libraries (Project Gutenberg, SEP, Internet Archive) into a local Triage UI (`127.0.0.1:8787`), then pushes approved items over authenticated LAN HTTPS into `V:\Vault_Docs`.
- **Server-Side Audio Leveling & TTS Hygiene (`audio_dsp.py`):** Active-speech RMS leveling (`target_rms=0.19`, `tanh` soft-knee) plus `sanitize_for_tts()` stripping `[bracket citations]`, hex UUIDs, markdown, and LFM3 self-introduction triggers.
- **Persistent Core Profile & Vocal Biometrics:** Curated Tier 1 Core Profile (`memory_store.py`) with Review & Approve session distillation, alongside rolling 30-day Median + MAD vocal biomarker logging (`vocal_dsp.py`, `biometrics_store.py`).
- **Desk & Voice Console UX (`index.html`):** Floating/draggable auto-sizing Desk Composer, live Web Audio Voice Oscilloscope + reasoning pulse, Pause Delay slider (`0.8s-5.0s`), Mute-to-Commit, visual VAD Gate threshold marker, and toggleable Voice/Manual barge-in.
- **Air-Gapped Security & BitLocker Backup:** Designed for an isolated Windows account (`V:\` BitLocker XTS-AES-256 VHDX container for all DBs and raw files), WAL-safe BitLocker USB mirroring (`backup_vault_usb.py`), and ~3s auto-elevating vault lock (`lock_vault_for_gaming.bat`).

---

## Repository Layout

    lfm3_bridge/
    |-- config.example.toml         # Clean config template (copy to config.toml)
    |-- config.py                   # Typed stdlib tomllib config loader
    |-- bridge_native.py            # FastAPI LAN HTTPS server, WebSocket & Vault APIs
    |-- index.html                  # Voice/Desk console, Data Vault UI, Universal Lightbox
    |-- lfm3_engine.py              # Single-writer CUDA actor (ASR, Vision, Captioning, TTS)
    |-- reasoner_client.py          # Persistent httpx SSE client, context guard, tool loop
    |-- local_tools.py              # Sandboxed tool schemas & compact payload executors
    |-- audio_dsp.py                # Resampling, RMS leveling, TTS text sanitizer
    |-- vocal_dsp.py                # Parallel 0-VRAM CPU paralinguistic biomarker extractor
    |-- biometrics_store.py         # Rolling Median/MAD baseline SQLite store
    |-- memory_store.py             # Tier 1 Core Profile SQLite store
    |-- vault_store.py              # Move-safe FTS5 + Hybrid RRF Data Vault index
    |-- vault_embed.py              # 0-VRAM CPU multilingual-e5-base int8 vector engine
    |-- vault_media.py              # Multimodal triage, EXIF/captioning, ffmpeg/OCR helpers
    |-- ingest_vault.py             # CLI incremental vault scanner & indexer
    |-- airlock_intake.py           # Authenticated LAN HTTPS intake endpoint for Airlock
    |-- backup_vault_usb.py         # WAL-safe BitLocker USB backup & mirror utility
    |-- bench_lfm3.py               # LFM3-Omni inference micro-benchmark
    |-- run_console.bat             # Bridge launcher (:8082)
    |-- lock_vault_for_gaming.bat   # Auto-elevating ~3s stop & BitLocker VHDX detach
    |-- requirements.txt            # Python dependencies
    `-- airlock/                    # Workstation Airlock Research Suite backup
        |-- Open_Airlock_Triage.bat # Launches local Triage UI (127.0.0.1:8787)
        |-- sources.example.toml    # Feed & YouTube channel source configuration template
        `-- bin/                    # airlock_db, feed/yt/library harvesters, triage_ui, push_to_vault

---

## Hardware & Observed Benchmarks

- **Host:** Windows 11 Pro, AMD Ryzen 7 9700X, 32 GB DDR5-6000, NVIDIA RTX 5060 Ti (16 GB VRAM), CUDA 12.8
- **Measured 16K Steady-State VRAM (`nvidia-smi`):** `14,182 MiB` used / `1,869 MiB` free (~13.9 / 16.0 GB Dedicated, zero shared-memory spill under active load, ~44-53 C)
- **Reasoner Throughput:** ~58-107 tok/s with Gemma 4 12B QAT (`Q4_K_M`) + MTP speculative drafter (84-100% acceptance, >99% KV prefix cache reuse)
- **Vocal DSP Overhead:** ~175 ms in parallel with ASR, 0 MiB VRAM

---

## QuickStart

1. **Configure:** Copy `config.example.toml` to `config.toml` and verify model and `V:\` storage paths.
2. **Install Dependencies:** `python -m pip install -r requirements.txt`
3. **TLS Certificates (LAN HTTPS):** Place your local LAN CA-signed certificate/key in `certs/` (gitignored) so browser microphone and camera APIs work cleanly on LAN clients.
4. **Mount Vault:** Mount and unlock your encrypted `V:\` container (`V:\memory`, `V:\biometrics`, `V:\vault`, `V:\Vault_Docs`).
5. **Start Reasoner (`:8083`):** Launch `llama-server.exe` on `127.0.0.1:8083` with `-c 16384 -fa on --cache-type-k q8_0 --cache-type-v q8_0` (plus MTP draft flags if using a speculative drafter).
6. **Start Bridge (`:8082`):** Run `run_console.bat` and verify `https://<SERVER_IP>:8082/health`.
7. **Open Console:** Visit `https://<SERVER_IP>:8082` in Thorium (desktop) or Brave (iPad/Android) with your LAN Root CA trusted.

---

## Roadmap (Next Iterations)

- **Live Paralinguistic Sidecar (`[voice_cue]`):** Inject a rare 1-line vocal cue into the reasoner only when rolling Median + MAD deviations exceed threshold (0 ms extra latency, 0 VRAM).
- **Cross-Device Synced Chat Threads:** Shared resumable threads stored in encrypted `V:\memory\memory.db` with a Thread Drawer UI.
- **Multi-Horizon Memory Ledger:** Active Horizon (1-3 mo) and Mid-Term Context (1-2 yr) tables alongside Tier 1 Core Profile.
- **Airlock v2:** Any-URL web article harvester, bulk approve, in-UI source manager, and unified library search.
- **Multimodal & Reasoner Ergonomics:** Saved camera device picker, low-FPS multi-frame webcam ring buffer, and a unified preset manager with a "Desk Mode" heavy MoE reasoner profile (`35B-A3B` class).