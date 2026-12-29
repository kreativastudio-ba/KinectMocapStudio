# Kinect Mocap Studio

A native Windows desktop motion capture studio that combines **Xbox One Kinect v2** Time-of-Flight depth hardware with modern **NVIDIA RTX CUDA AI** (**GVHMR** Temporal SMPL Transformer + **RTMW3D-x** + Full-Res 1080p 3D Hand & 52 ARKit Face AI) for cinematic 3D character animation, **Blender 5.3+**, and **Rockstar RAGE (GTA V / GTA 6)** retargeting pipelines.

---

## Key Features

* **Native C++ Kinect v2 Capture Bridge** (`native/kinect_bridge.cpp`) — Synchronized 1080p RGB, 512×424 16-bit Time-of-Flight Depth, `BodyIndex` actor silhouette mask, `FloorClipPlane`, and 25-joint interior skeleton directly from Kinect SDK 2.0 (`Kinect20.lib`), plus sub-millisecond C++ RGB-D point clouds.
* **Record Raw at 30 FPS + Synchronized Audio + Optional 2nd Camera** — Asynchronous take recorder (`rgb.avi` + lossless compressed 16-bit depth + sub-pixel un-mirrored calibration + synchronized `audio.wav` from Kinect v2 4-Mic Array or studio mic + optional 2nd USB/phone side camera `cam2.avi`), live low-light FPS warning, and audio countdown timer (`0 / 3 / 5 / 10 s`).
* **Hybrid v2 — GVHMR Temporal SMPL Transformer + Full-Body Kinect v2 Metric Depth Lock**:
  * Runs **GVHMR** (`ViTPose-H` → `HMR2.0a ViT-H` → 12-layer Rotary Temporal Transformer) with **sliding-window chunking** for unlimited take lengths (>4,096 frames), optional **Trim-Only Solve**, **Batch Solve All Unsolved**, and **SLERP + CubicSpline Output FPS Resampling** (`Native` / `30 FPS RAGE` / `60 FPS Smooth`).
  * Grounds GVHMR directly to Kinect v2's **`FloorClipPlane`** (`Y = 0`), true **metric world root travel**, **full-body 3D ToF depth refinement** (arms + legs + contact-aware root-height stabilization), and **hybrid neural + floor 2-bone analytical leg IK foot locking**.
  * Also includes the **`RTMW3D-x` + Kinect v2** backend and **Kinect Native** mode.
* **Dedicated Full-Res 1080p 3D Hand & Face AI**:
  * Zooms directly into full 1920×1080 crops of both hands (`MediaPipe HandLandmarker`) for **30 articulated finger bones** (biomechanically clamped curls, MCP splay, thumb CMC opposition, and natural wrist flexion/deviation) with smooth Kinect `HandState` fallback.
  * Extracts all **52 ARKit facial blendshapes** from zoomed 1080p face crops (`MediaPipe FaceLandmarker`).
* **Windows 11 Fluent × Tally Console Native UI (PySide6 + OpenGL + Win32 DWM)** — Redesigned end-to-end from compiled W3C DTCG design tokens (`tokens/*.json` → `build/tokens.flat.json`) with **WCAG 2.2 AA** verified contrast, native Windows 11 DWM titlebar/border chrome, **official Lucide SVG icons** rendered via `QtSvg` (HiDPI, token-tinted, zero emoji), hairline-separated zero-clutter Inspector (`Capture` | `Review` | `Export`), matte clay 3D mannequin stage with crisp ARRI viewfinder HUD, SMPTE timecode timeline with audio waveform & L/R foot-contact lanes, Braun-style 2-column 52 ARKit face channel meter, and instant **`View → Dark / Light / Windows 11 System Accent`** live theme switching.
* **Instant CPU Post-Processing Suite (<0.5s, Non-Destructive)** — 1-click **Zero-Penetration Floor Snap + Ankle Leveling + Anti-Snap Leg IK**, **Seamless Game Loop Builder**, **Left ↔ Right Animation Mirror**, **Root Origin & +Z Facing Re-Center**, and **Audio-Driven Lip-Sync Gap Filler** from `audio.wav`.
* **Real-Time Live Link UDP Streaming -> Blender 5.3+** — Stream live 30 FPS 52-bone pose + 52 ARKit face weights directly into Blender 5.3's viewport over local UDP (`127.0.0.1:9765`) with optional live keyframe recording.
* **Blender 5.3+ Add-on, Direct FBX / GLB & Side-by-Side MP4 Export** (`blender_addon/kinect_mocap_studio_blender.py`):
  * Export continuous gimbal-safe **`.BVH`**, lossless **`.mocap.json`**, direct **`.FBX`** / **`.GLB`** (via headless Blender 5.3), and side-by-side **RGB + 3D Preview `.MP4`** with audio.
  * Full **Blender 5.3 Layered/Slotted Action** support, automatic **`audio.wav`** Video Sequencer loading, rest-pose-compensated world-delta retargeting for **RAGE `SKEL_*` / GTA 6 / Unreal Mannequin / Mixamo / Custom JSON** profiles, interactive **T/A-Pose & Facing Yaw Alignment** controls, error-bounded keyframe simplification, and automatic 52 ARKit facial Shape Key drivers.

---

## Requirements

* **OS:** Windows 10 / 11 (x64)
* **Sensor:** Xbox One Kinect v2 + Windows USB 3.0 Adapter (dedicated Intel/Renesas USB 3.0 port recommended)
* **GPU:** NVIDIA RTX GPU (12 GB VRAM recommended, e.g. RTX 3060+)
* **SDKs / Tools:**
  * [Kinect for Windows SDK 2.0](https://www.microsoft.com/en-us/download/details.aspx?id=44561)
  * Visual Studio 2022 (Desktop Development with C++) + CMake
  * [uv](https://docs.astral.sh/uv/) and Git
  * Blender 4.2+ / 5.3+ *(optional, for direct import & RAGE retargeting)*

---

## Quick Start

### Option 1: Windows Installer (`.exe`) — Recommended
Download the latest **`KinectMocapStudio-Setup-v3.1.2-win64.exe`** (or portable `.zip`) from [**GitHub Releases**](https://github.com/kreativastudio-ba/KinectMocapStudio/releases/latest):

* Bundles the native **`KinectMocapStudio.exe`** launcher and **precompiled `kinect_bridge.dll`** — **no Visual Studio, CMake, Git, or system Python required**.
* Automatically installs the isolated Python 3.12 + **RTX CUDA 13 (`cu130`)** AI runtime (`PyTorch` + `onnxruntime-gpu` + `MediaPipe` + `GVHMR`) and creates Desktop / Start Menu shortcuts + optional Blender 5.3+ add-on install.
* Only prerequisite for live sensor capture: [Kinect for Windows SDK 2.0](https://www.microsoft.com/en-us/download/details.aspx?id=44561) and an NVIDIA RTX GPU driver.

### Option 2: Build from Source

```powershell
git clone https://github.com/kreativastudio-ba/KinectMocapStudio.git
cd KinectMocapStudio
.\setup.ps1
```

Then double-click **`KinectMocapStudio.exe`** (or **`launch_studio.bat`**).

To build the Windows `.exe` installer and portable `.zip` yourself (requires Inno Setup 6):

```powershell
.\installer\build_release.ps1 -Version 3.1.2
```

> AI model checkpoints (GVHMR, HMR2.0a, ViTPose-H, RTMW3D-x, MediaPipe Hand/Face) download automatically into `models/` on first solve.

---

## Studio Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `1` / `2` / `3` | Switch workspace mode (`Capture` / `Review` / `Export`) |
| `M` | Toggle RGB, Depth & Face monitor strip for full-height 3D stage |
| `F9` | Start / Stop recording (with audio countdown) |
| `Space` | Play / Pause in Review mode (or Record in Live mode) |
| `←` / `→` | Step frame backward / forward |
| `I` / `O` | Set Trim In / Trim Out markers |
| `LMB / RMB / Wheel` | Orbit / Pan / Zoom 3D OpenGL Viewport |

---

## Verification

* Run full suite (Kinect DLL, calibration, solver math, BVH/JSON export, headless Blender 5.3 RAGE retargeting, Qt OpenGL smoke test):
  ```powershell
  .venv\Scripts\python.exe tests\test_end_to_end.py
  ```
* Run independent intrinsic `R = Rz * Rx * Ry` BVH forward-kinematics checker on any exported `.bvh`:
  ```powershell
  .venv\Scripts\python.exe tests\verify_bvh_fk.py path\to\take.bvh
  ```

---

## Acknowledgements

Built on top of open research and tools from [zju3dv/GVHMR](https://github.com/zju3dv/GVHMR), [OpenMMLab / rtmlib](https://github.com/Tau-J/rtmlib), [Google MediaPipe](https://developers.google.com/mediapipe), and Microsoft Kinect for Windows SDK 2.0.
