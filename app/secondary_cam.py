"""Optional 2nd USB / Phone Webcam Side-Angle Capture & Multi-View 3D Triangulation."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def list_secondary_cameras(max_index: int = 5) -> List[Tuple[int, str]]:
    """Probe available DirectShow webcams / virtual phone cameras (DroidCam, Iriun, Camo, USB)."""
    found: List[Tuple[int, str]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            ok, _ = cap.read()
            cap.release()
            if ok and w > 0 and h > 0:
                found.append((idx, f"Camera #{idx} ({w}x{h})"))
        elif cap is not None:
            cap.release()
    return found


class SecondaryCameraRecorder:
    """Asynchronous recorder for an optional 60-90 deg side-angle USB/phone camera."""

    def __init__(self):
        self._cap: Optional[cv2.VideoCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._timestamps: List[int] = []
        self._start_perf = 0.0
        self._frame_size = (1280, 720)
        self._out_dir: Optional[Path] = None
        self._last_bgr: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._running

    @property
    def latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._last_bgr

    def start(self, out_dir: Path, camera_index: int) -> bool:
        if self._running or camera_index < 0:
            return False
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            cap.release()
            return False

        h, w = frame0.shape[:2]
        self._frame_size = (w, h)
        self._out_dir = Path(out_dir)
        self._out_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self._writer = cv2.VideoWriter(str(self._out_dir / "cam2.avi"), fourcc, 30.0, (w, h))
        self._cap = cap
        self._timestamps = []
        self._start_perf = time.perf_counter()
        self._running = True

        with self._lock:
            self._last_bgr = frame0
        self._writer.write(frame0)
        self._timestamps.append(0)

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            ts_us = int((time.perf_counter() - self._start_perf) * 1e6)
            if self._writer is not None:
                self._writer.write(frame)
            self._timestamps.append(ts_us)
            with self._lock:
                self._last_bgr = frame

    def stop(self) -> Optional[Path]:
        if not self._running:
            return None
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._out_dir is not None and self._timestamps:
            np.save(self._out_dir / "cam2_timestamps.npy", np.asarray(self._timestamps, dtype=np.int64))
            return self._out_dir / "cam2.avi"
        return None


# ---------------------------------------------------------------------------
# Multi-View Auto-Calibration & 3D Triangulation (Kinect World <-> 2nd Camera)
# ---------------------------------------------------------------------------
def calibrate_secondary_camera_from_3d(
    pts_3d_world: np.ndarray,
    pts_2d_cam2: np.ndarray,
    valid_mask: np.ndarray,
    img_w: int,
    img_h: int,
) -> Optional[Dict[str, np.ndarray]]:
    """Auto-calibrate 2nd camera extrinsics (R_w2c2, t_w2c2) from co-visible 3D world joints via PnP RANSAC."""
    p3 = pts_3d_world[valid_mask].astype(np.float64)
    p2 = pts_2d_cam2[valid_mask].astype(np.float64)
    if len(p3) < 20:
        return None

    # Reasonable pinhole guess for standard 16:9 webcam / smartphone (~65 deg HFOV)
    f_guess = 0.85 * float(max(img_w, img_h))
    K = np.array(
        [[f_guess, 0.0, img_w * 0.5], [0.0, f_guess, img_h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        p3, p2, K, dist, iterationsCount=250, reprojectionError=14.0, flags=cv2.SOLVEPNP_EPNP
    )
    if not ok or inliers is None or len(inliers) < 12:
        return None

    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(p3[inliers[:, 0]], rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean((proj.reshape(-1, 2) - p2[inliers[:, 0]]) ** 2)))
    if rms > 25.0:
        return None

    return {
        "K": K,
        "R": R,
        "t": tvec.reshape(3),
        "rms_px": np.array([rms], dtype=np.float64),
        "inliers": np.array([len(inliers)], dtype=np.int32),
    }


def triangulate_point_from_two_rays(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> Optional[np.ndarray]:
    """Midpoint triangulation of two 3D unit rays (o1 + s*d1, o2 + t*d2) in world space."""
    d1 = d1 / max(float(np.linalg.norm(d1)), 1e-8)
    d2 = d2 / max(float(np.linalg.norm(d2)), 1e-8)
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 0.03:  # Nearly parallel rays (< ~10 deg baseline)
        return None
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    if s <= 0.2 or t <= 0.2 or s > 10.0 or t > 10.0:
        return None
    p1 = o1 + s * d1
    p2 = o2 + t * d2
    if float(np.linalg.norm(p1 - p2)) > 0.28:
        return None
    return 0.5 * (p1 + p2)
