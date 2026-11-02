@echo off
cd /d "%~dp0"
echo ========================================================
echo  Starting Bill Cipher Hindi Studio Server in Background
echo ========================================================
start "" /b .venv\Scripts\python.exe scripts\serve_studio.py
echo Server initiated. Opening player in browser...
timeout /t 4 /nobreak >nul
start http://127.0.0.1:8765/player.html
exit
