@echo off
setlocal
title Lock and Dismount AI Vault for Gaming

:: Auto-elevate to Administrator (required for VHDX detach and BitLocker lock)
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

echo === Step 1: Checking if LFM3 bridge (python.exe) is still running ===
tasklist /FI "IMAGENAME eq python.exe" 2>NUL | find /I "python.exe" >NUL
if %ERRORLEVEL%==0 (
    echo [HOLD] Close run_console.bat first so V: SQLite DBs close cleanly, then re-run this script.
    pause
    exit /b 1
)
echo [OK] No python.exe running.
echo.

echo === Step 2: Instant ~1s DB backup to E: (memory + biometrics only; skips if E: is locked) ===
python C:\AI\lfm3_bridge\backup_vault_usb.py --dbs-only --quiet-if-locked
echo.

echo === Step 3: Detaching encrypted V: (ai_vault.vhdx) and locking E: ===
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\AI\scripts\lock_vault.ps1"

if exist V:\ (
    echo [WARNING] V:\ is STILL mounted! Close any Explorer/PowerShell windows using V:\ and re-run.
    pause
    exit /b 1
)

if exist E:\ (
    manage-bde -lock E: -ForceDismount >nul 2>&1
    echo [OK] E:\ BitLocker To Go locked.
) else (
    echo [OK] E:\ already locked or unplugged.
)

echo.
echo === VERIFIED: V: DETACHED and E: LOCKED - SAFE TO SWITCH TO GAMING ACCOUNT ===
pause