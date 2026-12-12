@echo off
rem Installs everything the app needs into .venv (Python 3.11, with uv) and ext\.
rem   install.bat        CUDA 12.6 build of torch (NVIDIA GPU)
rem   install.bat cpu    CPU-only torch (no NVIDIA GPU; fitting is much slower)
rem Safe to run again: steps already done are skipped.
setlocal
cd /d "%~dp0"

set "SOMA_REPO=https://github.com/NVlabs/SOMA-X.git"
set "SOMA_COMMIT=01ab5b5c0876058bd27d34b1607d74b2e55e0cf4"
set "FROMMHR_URL=https://huggingface.co/zjgkkn/frommhr/resolve/3dfec054212997ca45c449adda5a2cb1be2c7037/frommhr.safetensors"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
if /i "%~1"=="cpu" set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "PY=.venv\Scripts\python.exe"

where uv >nul 2>nul && goto :uv_ok
rem uv may be installed but not on this window's PATH yet: look where its installer puts it
set "PATH=%PATH%;%USERPROFILE%\.local\bin"
if defined XDG_BIN_HOME set "PATH=%PATH%;%XDG_BIN_HOME%"
if defined UV_INSTALL_DIR set "PATH=%PATH%;%UV_INSTALL_DIR%"
where uv >nul 2>nul && goto :uv_ok
echo uv (https://docs.astral.sh/uv/) is needed to install Python and the packages, and was not found.
if defined CI goto :uv_manual
choice /c YN /m "Download and run its official installer from astral.sh now"
if errorlevel 2 goto :uv_manual
powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul && goto :uv_ok
echo [!] uv is still not found after running its installer.
:uv_manual
echo [!] Install uv, then run install.bat again in a new window:
echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
goto :fail
:uv_ok

where git >nul 2>nul || (echo [!] git not found: install Git for Windows, https://git-scm.com & goto :fail)
git lfs version >nul 2>nul || (echo [!] git-lfs not found: install it, https://git-lfs.com & goto :fail)

echo === Python environment
if not exist "%PY%" (
  uv venv .venv --python 3.11 || goto :fail
)

echo === torch (%TORCH_INDEX%)
uv pip install -p "%PY%" torch --index-url "%TORCH_INDEX%" || goto :fail

echo === SOMA-X (NVIDIA), into ext\SOMA-X
if not exist "ext\SOMA-X\setup.py" (
  rem the code only: of the large LFS assets, just the two files the scripts read directly
  set GIT_LFS_SKIP_SMUDGE=1
  git clone "%SOMA_REPO%" ext\SOMA-X || goto :fail
  git -C ext\SOMA-X checkout -q %SOMA_COMMIT% || goto :fail
  set GIT_LFS_SKIP_SMUDGE=
)
git -C ext\SOMA-X lfs pull --include "assets/SOMA_neutral.npz,assets/SOMA_template_rig.usda" || goto :fail

echo === Python packages
uv pip install -p "%PY%" -e ext\SOMA-X -r requirements.txt || goto :fail

echo === frommhr weights (Hugging Face zjgkkn/frommhr), into ext\frommhr
if not exist "ext\frommhr\frommhr.safetensors" (
  curl -fL --retry 3 -o ext\frommhr\frommhr.safetensors.part "%FROMMHR_URL%" || goto :fail
  move /y ext\frommhr\frommhr.safetensors.part ext\frommhr\frommhr.safetensors >nul || goto :fail
)

echo.
echo Done. Start the app with run_app.bat
echo Blender (https://www.blender.org) is needed for the export; the app asks for its path if it can't find it.
if not defined CI pause
exit /b 0

:fail
echo.
echo [!] Install failed (see above).
if not defined CI pause
exit /b 1
