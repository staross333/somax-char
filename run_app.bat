@echo off
rem SOMA scan-fit web app launcher
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [!] .venv not found. Create it first:
  echo     uv venv .venv --python 3.11
  echo     uv pip install -p .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
  echo     uv pip install -p .venv\Scripts\python.exe -e ext\SOMA-X trimesh opencv-python-headless pygltflib
  pause
  exit /b 1
)
if "%BLENDER%"=="" set "BLENDER=D:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
if "%PORT%"=="" set PORT=8765
start "" "http://127.0.0.1:%PORT%/"
".venv\Scripts\python.exe" -W ignore app\server.py
pause
