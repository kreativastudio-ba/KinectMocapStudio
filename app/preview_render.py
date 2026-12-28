"""1-Click Side-by-Side Studio Preview MP4 Renderer (RGB + 3D Perspective Stage + Optional Audio)."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Optional

import cv2
import numpy as np

from app.recorder import TakeReader
from app.skeleton_def import BONE_INDEX, STUDIO_BONES


def _project_3d(pts: np.ndarray, w: int, h: int, yaw_deg: float = 24.0, pitch_deg: float = 16.0, dist: float = 3.1, target=(0.0, 0.92, 0.0)):
    """Lightweight pinhole projection matching Studio Y-Up OpenGL Viewport3D."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    tgt = np.asarray(target, dtype=np.float64)
    eye = tgt + np.array([
        dist * math.cos(pitch) * math.sin(yaw),
        dist * math.sin(pitch),
        dist * math.cos(pitch) * math.cos(yaw),
    ])
    fwd = tgt - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)

    rel = pts - eye[None, :]
    cx = rel @ right
    cy = rel @ up
    cz = rel @ fwd
    f = 0.5 * h / math.tan(math.radians(22.0))
    u = w * 0.5 + f * (cx / np.maximum(cz, 0.1))
    v = h * 0.5 - f * (cy / np.maximum(cz, 0.1))
    return np.column_stack([u, v]), cz


def render_preview_mp4(
    take_dir: Path,
    out_mp4: Path,
    trim_in: int = 0,
    trim_out: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Path:
    """Render a sleek 1280x720 side-by-side RGB + 3D Shaded Rig preview video (.mp4)."""
    reader = TakeReader(take_dir)
    try:
        if reader.solved is None:
            raise ValueError("Take must be solved before rendering a 3D preview video.")
        s = reader.solved
        n_raw = reader.frame_count
        t0 = int(np.clip(trim_in, 0, max(0, n_raw - 1)))
        t1 = int(np.clip(n_raw - 1 if trim_out is None else trim_out, t0, max(0, n_raw - 1)))
        fps = float(reader.fps)

        out_mp4 = Path(out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp_vid = out_mp4.with_suffix(".tmp_noaudio.mp4")

        W, H = 1280, 720
        half_w = W // 2
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_vid), fourcc, fps, (W, H))

        fmap = s.get("source_frame_map")
        heads_all = s["joint_world_positions"].astype(np.float64)
        tails_all = s["joint_world_tails"].astype(np.float64)
        fc_all = s.get("foot_contacts", np.zeros((len(heads_all), 2), dtype=np.float32))

        # Precompute floor grid lines
        grid_a, grid_b = [], []
        for g in range(-4, 5):
            v = g * 0.5
            grid_a.append([v, 0.0, -2.0]); grid_b.append([v, 0.0, 2.0])
            grid_a.append([-2.0, 0.0, v]); grid_b.append([2.0, 0.0, v])
        grid_a = np.asarray(grid_a, dtype=np.float64)
        grid_b = np.asarray(grid_b, dtype=np.float64)
        ga2, _ = _project_3d(grid_a, half_w, H)
        gb2, _ = _project_3d(grid_b, half_w, H)

        total = t1 - t0 + 1
        for k, raw_i in enumerate(range(t0, t1 + 1)):
            if progress_cb and (k % 10 == 0 or k == total - 1):
                progress_cb(k + 1, total, f"Rendering Preview MP4: {k + 1}/{total}")

            s_i = int(fmap[min(raw_i, len(fmap) - 1)]) if (fmap is not None and len(fmap) > 0) else min(raw_i, len(heads_all) - 1)
            s_i = int(np.clip(s_i, 0, len(heads_all) - 1))

            # Left panel: 1080p RGB cropped/fit to 640x720
            rgb = reader.read_rgb(raw_i)
            left = np.full((H, half_w, 3), (20, 17, 13), dtype=np.uint8)
            if rgb is not None:
                # Center crop 960x1080 -> 640x720 so actor fills frame cleanly
                rh, rw = rgb.shape[:2]
                crop_w = int(round(rh * (half_w / H)))
                x0 = max(0, (rw - crop_w) // 2)
                sub = rgb[:, x0 : x0 + crop_w]
                left = cv2.resize(sub, (half_w, H), interpolation=cv2.INTER_AREA)

            # Right panel: 3D Dark Cinema Viewport render
            right = np.full((H, half_w, 3), (25, 20, 17), dtype=np.uint8)
            for gi in range(len(ga2)):
                p1 = (int(round(ga2[gi, 0])), int(round(ga2[gi, 1])))
                p2 = (int(round(gb2[gi, 0])), int(round(gb2[gi, 1])))
                cv2.line(right, p1, p2, (58, 46, 38), 1, cv2.LINE_AA)

            hd = heads_all[s_i]
            tl = tails_all[s_i]
            h2, hz = _project_3d(hd, half_w, H)
            t2, tz = _project_3d(tl, half_w, H)

            # Foot contact floor rings
            for si_f, bn in ((0, "LeftFoot"), (1, "RightFoot")):
                if float(fc_all[s_i, si_f]) > 0.35:
                    fp = hd[BONE_INDEX[bn]]
                    ang = np.linspace(0, 2 * math.pi, 20, endpoint=False)
                    ring = np.column_stack([fp[0] + 0.11 * np.cos(ang), np.full_like(ang, 0.005), fp[2] + 0.11 * np.sin(ang)])
                    r2, _ = _project_3d(ring, half_w, H)
                    cv2.polylines(right, [r2.astype(np.int32)], True, (140, 240, 50), 2, cv2.LINE_AA)

            # Depth-sorted shaded capsules (back-to-front painter's order)
            order = np.argsort(-(hz[:22] + tz[:22]) * 0.5)
            for bi in order:
                b = STUDIO_BONES[int(bi)]
                p1 = (int(round(h2[bi, 0])), int(round(h2[bi, 1])))
                p2 = (int(round(t2[bi, 0])), int(round(t2[bi, 1])))
                if b.name.startswith("Left"):
                    col, outer = (240, 210, 40), (140, 110, 20)
                elif b.name.startswith("Right"):
                    col, outer = (130, 100, 245), (75, 50, 145)
                else:
                    col, outer = (75, 195, 245), (45, 105, 135)
                thick = 16 if b.name in ("Hips", "Spine", "Spine1", "Spine2") else (11 if "Leg" in b.name else 8)
                cv2.line(right, p1, p2, outer, thick + 4, cv2.LINE_AA)
                cv2.line(right, p1, p2, col, thick, cv2.LINE_AA)
                cv2.circle(right, p1, max(4, thick // 2), (240, 245, 250), -1, cv2.LINE_AA)

            # Head sphere
            hi = BONE_INDEX["Head"]
            hm = ((h2[hi] + t2[hi]) * 0.5).astype(np.int32)
            cv2.circle(right, (int(hm[0]), int(hm[1])), 18, (185, 160, 140), -1, cv2.LINE_AA)
            cv2.circle(right, (int(hm[0]), int(hm[1])), 18, (255, 220, 40), 2, cv2.LINE_AA)

            # Compose split-screen + crisp studio HUD header
            canvas = np.hstack([left, right])
            cv2.line(canvas, (half_w, 0), (half_w, H), (80, 65, 52), 2)
            cv2.rectangle(canvas, (14, 14), (410, 48), (18, 15, 12), -1)
            cv2.putText(
                canvas,
                f"KINECT MOCAP STUDIO  |  {take_dir.name}  |  F{raw_i:04d}",
                (24, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 230, 215),
                1,
                cv2.LINE_AA,
            )
            writer.write(canvas)

        writer.release()

        # Mux synchronized audio.wav if ffmpeg is available on PATH
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg and reader.audio_path is not None and reader.audio_path.exists():
            ss = t0 / max(fps, 1.0)
            dur = total / max(fps, 1.0)
            cmd = [
                ffmpeg, "-y",
                "-i", str(tmp_vid),
                "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(reader.audio_path),
                "-c:v", "copy", "-c:a", "aac", "-shortest",
                str(out_mp4),
            ]
            r_ff = subprocess.run(cmd, capture_output=True)
            if r_ff.returncode == 0 and out_mp4.exists():
                tmp_vid.unlink(missing_ok=True)
                return out_mp4

        if out_mp4.exists():
            out_mp4.unlink()
        tmp_vid.rename(out_mp4)
        return out_mp4
    finally:
        reader.close()
