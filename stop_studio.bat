@echo off
cd /d "%~dp0"
echo ========================================================
echo  Stopping Bill Cipher Studio Server (Port 8765)
echo ========================================================
set FOUND=0
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8765 ^| findstr LISTENING') do (
    set FOUND=1
    taskkill /f /pid %%a 2>nul
)
if "%FOUND%"=="1" (
    echo Studio Server stopped successfully.
) else (
    echo No active Studio Server found on port 8765.
)
timeout /t 3
