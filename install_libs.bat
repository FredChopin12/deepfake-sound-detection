@echo off
REM ============================================================
REM  Pasang library proyek Deepfake Sound ke .venv yang sudah ada
REM  Cara pakai: double-click file ini.
REM ============================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [GAGAL] .venv belum ada. Jalankan setup_env.bat dulu.
    pause
    exit /b 1
)
set "VPY=.venv\Scripts\python.exe"
echo Python di .venv:
"%VPY%" --version
"%VPY%" -m pip install --upgrade pip

where nvidia-smi >nul 2>&1
if errorlevel 1 goto :cpu

echo.
echo GPU NVIDIA terdeteksi - memasang PyTorch versi GPU (unduhan besar, sabar ya)...
"%VPY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
if not errorlevel 1 goto :rest
"%VPY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 goto :rest
echo Versi GPU gagal dipasang, beralih ke versi CPU.

:cpu
echo.
echo Memasang PyTorch versi CPU...
"%VPY%" -m pip install torch torchvision torchaudio

:rest
echo.
echo Memasang library audio, fitur akustik, dan evaluasi...
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [GAGAL] Ada library yang gagal dipasang. Salin pesan error di atas ke Claude.
    pause
    exit /b 1
)

echo.
echo Mengecek instalasi:
"%VPY%" -c "import torch, torchaudio, librosa, parselmouth, opensmile, sklearn; print('torch', torch.__version__, '| GPU tersedia:', torch.cuda.is_available()); print('librosa', librosa.__version__, '| parselmouth', parselmouth.__version__, '| opensmile', opensmile.__version__)"
"%VPY%" -m pip freeze > requirements-lock.txt
echo Daftar versi lengkap disimpan di requirements-lock.txt

echo.
echo ============================================================
echo  SELESAI. Di VS Code pilih interpreter / kernel .venv
echo ============================================================
pause
