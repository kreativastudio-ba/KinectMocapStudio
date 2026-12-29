# Build Release Artifacts for Kinect Mocap Studio (Windows x64)
# Produces:
#   - dist\KinectMocapStudio-Setup-v<Version>-win64.exe  (Inno Setup 6 Installer)
#   - dist\KinectMocapStudio-v<Version>-win64-portable.zip (Portable Win64 Archive)
#   - dist\SHA256SUMS.txt

param(
    [string]$Version = "3.1.1"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== [1/4] Building native kinect_bridge.dll & KinectMocapStudio.exe (Release x64) ===" -ForegroundColor Cyan
cmake -S "$Root\native" -B "$Root\native\build" -G "Visual Studio 17 2022" -A x64
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build "$Root\native\build" --config Release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Copy-Item "$Root\native\bin\KinectMocapStudio.exe" "$Root\KinectMocapStudio.exe" -Force

Write-Host "=== [2/4] Locating Inno Setup 6 (ISCC.exe) ===" -ForegroundColor Cyan
$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { $iscc = $cmd.Source }
}
if (-not $iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install via: winget install JRSoftware.InnoSetup"
}
Write-Host "  Using ISCC: $iscc" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path "$Root\dist" | Out-Null

Write-Host "=== [3/4] Compiling Windows Installer (.exe) ===" -ForegroundColor Cyan
& $iscc "/DMyAppVersion=$Version" "$Root\installer\KinectMocapStudio.iss"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [4/4] Creating Portable Win64 .zip & SHA256SUMS.txt ===" -ForegroundColor Cyan
$stage = "$Root\dist\_portable_stage\KinectMocapStudio"
if (Test-Path "$Root\dist\_portable_stage") { Remove-Item -Recurse -Force "$Root\dist\_portable_stage" }
New-Item -ItemType Directory -Force -Path "$stage\app\ui", "$stage\build", "$stage\tokens", "$stage\native\bin", "$stage\blender_addon", "$stage\assets\icons", "$stage\installer", "$stage\takes", "$stage\models", "$stage\third_party" | Out-Null

Copy-Item "$Root\native\bin\KinectMocapStudio.exe" "$stage\" -Force
Copy-Item "$Root\native\bin\kinect_bridge.dll" "$stage\native\bin\" -Force
Copy-Item "$Root\app\*.py" "$stage\app\" -Force
Copy-Item "$Root\app\ui\*.py" "$stage\app\ui\" -Force
Copy-Item "$Root\build\tokens.flat.json" "$stage\build\" -Force
Copy-Item "$Root\tokens\*.json" "$stage\tokens\" -Force
Copy-Item "$Root\blender_addon\kinect_mocap_studio_blender.py" "$stage\blender_addon\" -Force
Copy-Item "$Root\assets\kinect_mocap.ico", "$Root\assets\kinect_mocap.png" "$stage\assets\" -Force
Copy-Item "$Root\assets\icons\*.svg", "$Root\assets\icons\LICENSE-lucide.txt" "$stage\assets\icons\" -Force
Copy-Item "$Root\installer\install_runtime.ps1" "$stage\installer\" -Force
Copy-Item "$Root\launch_studio.bat", "$Root\setup.ps1", "$Root\README.md" "$stage\" -Force

$zipOut = "$Root\dist\KinectMocapStudio-v$Version-win64-portable.zip"
if (Test-Path $zipOut) { Remove-Item $zipOut -Force }
Compress-Archive -Path $stage -DestinationPath $zipOut -CompressionLevel Optimal
Remove-Item -Recurse -Force "$Root\dist\_portable_stage"

$setupExe = "$Root\dist\KinectMocapStudio-Setup-v$Version-win64.exe"
$hashes = @($setupExe, $zipOut) | ForEach-Object {
    $h = Get-FileHash -Path $_ -Algorithm SHA256
    "$($h.Hash.ToLower())  $(Split-Path -Leaf $_)"
}
$hashes | Set-Content -Path "$Root\dist\SHA256SUMS.txt" -Encoding ascii

Write-Host "`nRelease artifacts ready in dist\:" -ForegroundColor Green
Get-ChildItem "$Root\dist" | Select-Object Name, @{N='SizeKB';E={[math]::Round($_.Length/1KB,1)}} | Format-Table -AutoSize
