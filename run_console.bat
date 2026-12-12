@echo off
title LFM3 Native Console Bridge (Port 8082)
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1
set DO_NOT_TRACK=1
set NO_PROXY=127.0.0.1,localhost,10.0.0.88
cd /d "C:\AI\lfm3_bridge"
python bridge_native.py
pause
