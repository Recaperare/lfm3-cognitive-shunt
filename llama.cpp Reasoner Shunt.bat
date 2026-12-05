@echo off
title llama.cpp Reasoner Shunt (Port 8083)
cd /d C:\AI\llama_server

set MODEL_PATH=C:\AI\llama_server\models\qwen-9b-tools.gguf
set PORT=8083
set CTX_SIZE=4096
set GPU_LAYERS=99

echo ========================================================
echo Starting Qwen 9B Reasoning Shunt on port %PORT%
echo Model: %MODEL_PATH%
echo Context: %CTX_SIZE% ^| Offload: %GPU_LAYERS% layers ^| Slots: 1
echo ========================================================

llama-server.exe -m "%MODEL_PATH%" -c %CTX_SIZE% -ngl %GPU_LAYERS% -np 1 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --port %PORT% --host 127.0.0.1 --jinja --reasoning-format deepseek

pause