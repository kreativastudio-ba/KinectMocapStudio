# KinectMocapStudio — Windows x64 Automated Setup Script
# Prerequisites:
#   - Windows 10/11 x64 + NVIDIA RTX GPU (CUDA 12/13 driver)
#   - Kinect for Windows SDK 2.0 (C:\Program Files\Microsoft SDKs\Kinect\v2.0_1409)
#   - Visual Studio 2022 (Desktop Development with C++) + CMake
#   - uv (https://docs.astral.sh/uv/) and Git

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== [1/4] Cloning GVHMR upstream into third_party/GVHMR ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "$Root\third_party", "$Root\models", "$Root\takes" | Out-Null
if (!(Test-Path "$Root\third_party\GVHMR\.git")) {
    git clone --depth 1 https://github.com/zju3dv/GVHMR.git "$Root\third_party\GVHMR"
}

Write-Host "=== [2/4] Compiling native Kinect v2 C++ bridge (kinect_bridge.dll) ===" -ForegroundColor Cyan
cmake -S "$Root\native" -B "$Root\native\build" -G "Visual Studio 17 2022" -A x64
cmake --build "$Root\native\build" --config Release
Copy-Item "$Root\native\bin\KinectMocapStudio.exe" "$Root\KinectMocapStudio.exe" -Force

Write-Host "=== [3/4] Creating Python 3.12 environment & installing CUDA 13 AI stack ===" -ForegroundColor Cyan
$env:UV_PYTHON_INSTALL_DIR = "$Root\.uv_python"
$env:UV_PYTHON_BIN_DIR = "$Root\.uv_python\bin"
$env:UV_LINK_MODE = "copy"
uv python install 3.12
$realPyDir = Get-ChildItem $env:UV_PYTHON_INSTALL_DIR -Directory -ErrorAction SilentlyContinue |
    Where-Object { -not $_.LinkType -and $_.Name -like 'cpython-3.12.*' } |
    Sort-Object Name -Descending |
    Select-Object -First 1
$pyArg = if ($realPyDir -and (Test-Path (Join-Path $realPyDir.FullName 'python.exe'))) { Join-Path $realPyDir.FullName 'python.exe' } else { '3.12' }
uv venv --python $pyArg "$Root\.venv"
$Py = "$Root\.venv\Scripts\python.exe"

# Install PyTorch CUDA 13 FIRST so timm/etc. never pull CPU-only PyTorch from PyPI!
uv pip install --python $Py --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python $Py PySide6 PyOpenGL PyOpenGL_accelerate numpy scipy opencv-python-headless Pillow sounddevice mediapipe rtmlib timm einops yacs huggingface_hub colorlog termcolor omegaconf
# Keep GPU-only ONNX Runtime (remove CPU package pulled by rtmlib)
uv pip uninstall --python $Py onnxruntime
uv pip install --python $Py --reinstall "onnxruntime-gpu[cuda,cudnn]"

Write-Host "=== [4/4] Setup complete! ===" -ForegroundColor Green
Write-Host "Run .\launch_studio.bat to start Kinect Mocap Studio." -ForegroundColor Yellow
Write-Host "Note: GVHMR / RTMW3D / MediaPipe weights download automatically on first GPU solve."
