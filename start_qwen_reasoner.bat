@echo off
title Standalone Reasoner (Port 8083)
cd /d "C:\AI\llama_server"
llama-server.exe -m ".\qwen2.5-7b-instruct-uncensored-q4_k_m.gguf" --port 8083 --host 127.0.0.1 -ngl 99 -c 4096 -b 512 -ub 512 --temp 0.7 --threads 8
pause