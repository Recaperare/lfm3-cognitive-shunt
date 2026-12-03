# Voice Reasoner Pipeline — Baseline v1.0 (Locked 2026-12-03)

## Architectural Stack
* **Talker / Audio Tokenizer:** LFM3-Omni-2B-Uncensored (PyTorch FP16, CUDA 12.8) on Port 8082
* **Thinker / Reasoner:** Qwen 2.5 7B Instruct Uncensored Q4_K_M (`llama-server.exe`) on Port 8083
* **Interface:** Custom HTML/Web Audio API running in Thorium over LAN (HTTP/WS)
* **Firewall Rule:** TCP 8082 inbound allowed

## Resource Allocation (RTX 5060 Ti 16 GB)
* **VRAM Baseline Total:** ~11.8 GB / 16.0 GB
  * LFM3 Native: 4.04 GB
  * Qwen 2.5 7B: ~6.2 GB (28 layers offloaded, `-ngl 99`, 4096 ctx)
  * System/Display: ~1.5 GB
  * Headroom: ~4.2 GB
* **RAM Baseline:** ~17.8 GB / 31.1 GB (57%)

## Known Good Endpoints
* Bridge GUI: `http://10.0.0.88:8082/`
* Reasoner API: `http://127.0.0.1:8083/v1/chat/completions`

## Reversion Steps
To restore this exact state:
1. Ensure `llama-server.exe` runs via `start_qwen_reasoner.bat`
2. Run `python bridge_native.py` from this folder
3. Load `http://10.0.0.88:8082/` in Thorium