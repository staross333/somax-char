@echo off
rem SOMA scan-fit web app launcher
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [!] Not installed yet: run install.bat first.
  pause
  exit /b 1
)
if "%PORT%"=="" set PORT=8765
start "" "http://127.0.0.1:%PORT%/"
".venv\Scripts\python.exe" -W ignore app\server.py
pause
