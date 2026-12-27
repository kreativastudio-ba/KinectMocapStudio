# Kinect Mocap Studio — Automated Zero-Prereq AI Runtime Installer
# Installs isolated Python 3.12 + PyTorch CUDA 13 + ONNX Runtime GPU + MediaPipe + GVHMR
# No Visual Studio, CMake, system Python, or Git required!

param(
    [switch]$InstallBlenderAddon,
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $PSScriptRoot
Set-Location $AppDir

function Write-Step([string]$msg) {
    Write-Host "`n==> $msg" -ForegroundColor Cyan
}

function Find-UvExe {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:USERPROFILE\.local\bin\uv.exe",
        "$env:LOCALAPPDATA\uv\uv.exe",
        "$env:CARGO_HOME\bin\uv.exe",
        "$env:USERPROFILE\.cargo\bin\uv.exe"
    )
    foreach ($p in $candidates) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

try {
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  Kinect Mocap Studio — AI Runtime & Dependency Installer" -ForegroundColor White
    Write-Host "  Install Dir: $AppDir" -ForegroundColor Gray
    Write-Host "============================================================" -ForegroundColor Cyan

    # 1. Check Kinect v2 SDK runtime (informational — app still launches without sensor)
    Write-Step "[1/5] Checking Kinect for Windows SDK 2.0 Runtime..."
    $hasKinect = (Test-Path "C:\Windows\System32\Kinect20.dll") -or (Test-Path "C:\Program Files\Microsoft SDKs\Kinect\v2.0_1409")
    if ($hasKinect) {
        Write-Host "  OK: Kinect for Windows v2 Runtime detected." -ForegroundColor Green
    } else {
        Write-Host "  NOTE: Kinect for Windows SDK 2.0 was not detected yet." -ForegroundColor Yellow
        Write-Host "  To record from a physical Kinect v2 sensor, install the free Microsoft SDK:" -ForegroundColor Yellow
        Write-Host "    https://www.microsoft.com/en-us/download/details.aspx?id=44561" -ForegroundColor White
        Write-Host "  (You can still test the studio, Demo Take, and Blender 5.3 export without it.)" -ForegroundColor Gray
    }

    # 2. Ensure uv package/Python manager is installed
    Write-Step "[2/5] Ensuring uv (fast Python 3.12 manager) is installed..."
    $uvExe = Find-UvExe
    if (-not $uvExe) {
        Write-Host "  Installing uv automatically..." -ForegroundColor Yellow
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        $uvExe = Find-UvExe
    }
    if (-not $uvExe) {
        throw "Could not locate uv.exe after installation. Please install uv from https://docs.astral.sh/uv/ and re-run."
    }
    Write-Host "  OK: Using uv at $uvExe" -ForegroundColor Green

    # 3. Fetch GVHMR temporal SMPL source code (works with or without Git!)
    Write-Step "[3/5] Setting up GVHMR Temporal SMPL source (third_party\GVHMR)..."
    New-Item -ItemType Directory -Force -Path "$AppDir\third_party", "$AppDir\models", "$AppDir\takes" | Out-Null
    $gvhmrDir = "$AppDir\third_party\GVHMR"
    if (!(Test-Path "$gvhmrDir\hmr4d")) {
        $gitCmd = Get-Command git -ErrorAction SilentlyContinue
        if ($gitCmd) {
            Write-Host "  Cloning zju3dv/GVHMR via Git..." -ForegroundColor Gray
            if (Test-Path $gvhmrDir) { Remove-Item -Recurse -Force $gvhmrDir }
            & $gitCmd.Source clone --depth 1 https://github.com/zju3dv/GVHMR.git $gvhmrDir
            if ($LASTEXITCODE -ne 0) { throw "git clone GVHMR failed." }
        } else {
            Write-Host "  Downloading zju3dv/GVHMR archive (Git not required)..." -ForegroundColor Gray
            $zipPath = "$env:TEMP\gvhmr_main.zip"
            $extractTmp = "$env:TEMP\gvhmr_extract"
            if (Test-Path $extractTmp) { Remove-Item -Recurse -Force $extractTmp }
            Invoke-WebRequest -Uri "https://github.com/zju3dv/GVHMR/archive/refs/heads/main.zip" -OutFile $zipPath
            Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force
            $inner = Get-ChildItem $extractTmp -Directory | Select-Object -First 1
            if (Test-Path $gvhmrDir) { Remove-Item -Recurse -Force $gvhmrDir }
            Move-Item $inner.FullName $gvhmrDir
            Remove-Item $zipPath -Force -ErrorAction SilentlyContinue
            Remove-Item $extractTmp -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    Write-Host "  OK: GVHMR source ready." -ForegroundColor Green

    # 4. Create isolated Python 3.12 venv + install matching CUDA 13 AI stack
    Write-Step "[4/5] Installing Python 3.12 + RTX CUDA 13 AI Runtime (~3.5 GB)..."
    # CRITICAL on Windows: When installed for All Users (elevated in C:\Program Files), traversing
    # user-owned NTFS junctions in %APPDATA%\uv\python fails with os error 448 (untrusted mount point).
    # Keeping UV_PYTHON_INSTALL_DIR inside $AppDir\.uv_python makes the runtime 100% self-contained
    # and readable by all users without touching user-profile junctions.
    $env:UV_PYTHON_INSTALL_DIR = "$AppDir\.uv_python"
    $env:UV_PYTHON_BIN_DIR = "$AppDir\.uv_python\bin"
    $env:UV_LINK_MODE = "copy"
    New-Item -ItemType Directory -Force -Path $env:UV_PYTHON_INSTALL_DIR | Out-Null

    if (!(Test-Path "$AppDir\.venv\Scripts\python.exe")) {
        Write-Host "  Fetching self-contained CPython 3.12 into .uv_python..." -ForegroundColor Gray
        & $uvExe python install 3.12
        if ($LASTEXITCODE -ne 0) { throw "Failed to install managed CPython 3.12." }

        # Resolve the real non-junction cpython-3.12.* directory so uv never traverses a Windows junction
        $realDir = Get-ChildItem $env:UV_PYTHON_INSTALL_DIR -Directory |
            Where-Object { -not $_.LinkType -and $_.Name -like 'cpython-3.12.*' } |
            Sort-Object Name -Descending |
            Select-Object -First 1
        $pyTarget = if ($realDir -and (Test-Path (Join-Path $realDir.FullName 'python.exe'))) {
            Join-Path $realDir.FullName 'python.exe'
        } else {
            "3.12"
        }
        Write-Host "  Creating .venv using $pyTarget..." -ForegroundColor Gray
        & $uvExe venv --python $pyTarget "$AppDir\.venv"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.12 virtual environment." }
    }
    $Py = "$AppDir\.venv\Scripts\python.exe"

    Write-Host "  Installing PyTorch CUDA 13 (cu130) FIRST (matches ONNX CUDA 13 ABI)..." -ForegroundColor Gray
    & $uvExe pip install --python $Py --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu130
    if ($LASTEXITCODE -ne 0) { throw "PyTorch cu130 install failed." }

    Write-Host "  Installing UI, OpenGL, Computer Vision, Hand/Face AI, and Solver packages..." -ForegroundColor Gray
    & $uvExe pip install --python $Py PySide6 PyOpenGL PyOpenGL_accelerate numpy scipy opencv-python-headless Pillow sounddevice mediapipe rtmlib timm einops yacs huggingface_hub colorlog termcolor omegaconf
    if ($LASTEXITCODE -ne 0) { throw "Core Python package install failed." }

    Write-Host "  Configuring GPU-only ONNX Runtime (CUDA 13)..." -ForegroundColor Gray
    & $uvExe pip uninstall --python $Py onnxruntime 2>$null
    & $uvExe pip install --python $Py --reinstall "onnxruntime-gpu[cuda,cudnn]"
    if ($LASTEXITCODE -ne 0) { throw "onnxruntime-gpu install failed." }

    # 5. Optional Blender 5.3+ Add-on installation
    Write-Step "[5/5] Checking Blender 5.3+ add-on installation..."
    $addonSrc = "$AppDir\blender_addon\kinect_mocap_studio_blender.py"
    $blenderRoot = "$env:APPDATA\Blender Foundation\Blender"
    if (($InstallBlenderAddon -or (Test-Path $blenderRoot)) -and (Test-Path $addonSrc)) {
        $versions = @("5.3")
        if (Test-Path $blenderRoot) {
            Get-ChildItem $blenderRoot -Directory | ForEach-Object {
                if ($_.Name -match '^\d' -and $versions -notcontains $_.Name) { $versions += $_.Name }
            }
        }
        foreach ($ver in $versions) {
            $dstDir = "$blenderRoot\$ver\scripts\addons"
            New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
            Copy-Item $addonSrc "$dstDir\kinect_mocap_studio_blender.py" -Force
        }
        Write-Host "  OK: Installed Blender add-on for versions: $($versions -join ', ')" -ForegroundColor Green
    } else {
        Write-Host "  Skipped (you can install anytime from Blender 5.3 -> Install Add-on inside the Studio)." -ForegroundColor Gray
    }

    Write-Host "`n============================================================" -ForegroundColor Green
    Write-Host "  SETUP COMPLETE! Kinect Mocap Studio is ready to launch." -ForegroundColor Green
    Write-Host "  Note: GVHMR / MediaPipe model weights download automatically" -ForegroundColor Gray
    Write-Host "        the first time you click 'SOLVE TAKE ON GPU'." -ForegroundColor Gray
    Write-Host "============================================================`n" -ForegroundColor Green
    if (-not $NoPause) {
        Start-Sleep -Seconds 2
    }
    exit 0
}
catch {
    Write-Host "`n[ERROR] Runtime setup failed: $($_.Exception.Message)" -ForegroundColor Red
    if (-not $NoPause) {
        Read-Host "Press Enter to close this window"
    }
    exit 1
}
