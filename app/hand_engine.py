"""Dedicated Full-Resolution 1080p 3D Hand AI Engine (MediaPipe HandLandmarker).

Crops each hand directly from the full 1920x1080 un-mirrored RGB frame around the projected
wrist/forearm ray and predicts true metric 3D hand world landmarks (21 joints/hand),
producing crisp, biomechanically clamped 30-bone finger curls + knuckle splay + thumb opposition.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple
import urllib.request

import cv2
import numpy as np
from scipy.signal import savgol_filter


HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


def _unit(v: np.ndarray, fb: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if (n > 1e-6 and np.isfinite(n)) else fb.copy()


@dataclass
class HandCropResult:
    valid: bool
    confidence: float
    world_3d: np.ndarray        # (21, 3) meters, wrist-centered
    image_2d: np.ndarray        # (21, 2) pixels in full 1080p un-mirrored frame
    curls: np.ndarray           # (5, 3) radians: [Thumb, Index, Middle, Ring, Pinky] x [seg1, seg2, seg3]
    splays: np.ndarray          # (5,) radians: lateral abduction/adduction at MCP
    wrist_bend: np.ndarray = None  # (2,) radians: [flexion/extension, radial/ulnar deviation]

    def __post_init__(self):
        if self.wrist_bend is None:
            self.wrist_bend = np.zeros((2,), dtype=np.float64)


class HighResHandEngine:
    """Dedicated 1080p Hand-Crop 3D Landmark & Anatomical Finger Solver."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._landmarker = None
        self._init_done = False

    @property
    def is_ready(self) -> bool:
        return self._landmarker is not None

    def initialize(self, status_cb: Optional[Callable[[str], None]] = None) -> bool:
        if self._init_done:
            return self._landmarker is not None
        self._init_done = True
        model_path = self.models_dir / "hand_landmarker.task"
        if not model_path.exists():
            try:
                if status_cb:
                    status_cb("Downloading MediaPipe 3D HandLandmarker (1080p hand AI)...")
                urllib.request.urlretrieve(HAND_MODEL_URL, str(model_path))
            except Exception as exc:
                if status_cb:
                    status_cb(f"HandLandmarker download skipped ({exc}).")
                return False

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.26,
                min_hand_presence_confidence=0.26,
                min_tracking_confidence=0.26,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
            return True
        except Exception as exc:
            if status_cb:
                status_cb(f"HandLandmarker init warning: {exc}")
            self._landmarker = None
            return False

    def infer_hand_crop(
        self,
        bgr_unmirrored: np.ndarray,
        elbow_2d: np.ndarray,
        wrist_2d: np.ndarray,
        expected_side: str,  # "Left" | "Right"
    ) -> HandCropResult:
        """Zoom into full-res 1080p hand around wrist_2d and extract 3D curls + splay."""
        empty = HandCropResult(
            valid=False,
            confidence=0.0,
            world_3d=np.zeros((21, 3), dtype=np.float32),
            image_2d=np.zeros((21, 2), dtype=np.float32),
            curls=np.zeros((5, 3), dtype=np.float64),
            splays=np.zeros((5,), dtype=np.float64),
        )
        if self._landmarker is None:
            return empty
        if not (np.all(np.isfinite(wrist_2d)) and np.all(np.isfinite(elbow_2d))):
            return empty
        if wrist_2d[0] <= 1 or wrist_2d[1] <= 1:
            return empty

        h, w = bgr_unmirrored.shape[:2]
        fa_vec = wrist_2d - elbow_2d
        fa_len = float(np.linalg.norm(fa_vec))

        # Dual-scale retry: tight high-res crop first; if missed (fast motion blur / reach), retry wider crop
        attempts = [
            (0.28, 1.45, 0.55),
            (0.18, 1.95, 0.62),
        ]
        import mediapipe as mp

        for lead_f, scale_f, max_dist_f in attempts:
            center = wrist_2d + (lead_f * fa_vec if fa_len > 20.0 else np.zeros(2))
            side_px = float(np.clip(fa_len * scale_f if fa_len > 30.0 else 210.0 * (scale_f / 1.45), 140.0, 440.0))

            ix0 = max(0, int(round(center[0] - side_px * 0.5)))
            iy0 = max(0, int(round(center[1] - side_px * 0.5)))
            ix1 = min(w, int(round(center[0] + side_px * 0.5)))
            iy1 = min(h, int(round(center[1] + side_px * 0.5)))
            cw, ch = ix1 - ix0, iy1 - iy0
            if cw < 40 or ch < 40:
                continue

            crop_bgr = bgr_unmirrored[iy0:iy1, ix0:ix1]
            if min(cw, ch) < 224:
                crop_bgr = cv2.resize(crop_bgr, (256, 256), interpolation=cv2.INTER_CUBIC)
            crop_rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])

            try:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                res = self._landmarker.detect(mp_img)
            except Exception:
                continue

            if not res.hand_world_landmarks or not res.hand_landmarks:
                continue

            best_i = -1
            best_score = -1e9
            for i, (hlm, hwlm) in enumerate(zip(res.hand_landmarks, res.hand_world_landmarks)):
                wu = ix0 + hlm[0].x * cw
                wv = iy0 + hlm[0].y * ch
                dist_px = float(np.hypot(wu - wrist_2d[0], wv - wrist_2d[1]))
                if dist_px > side_px * max_dist_f:
                    continue
                conf = 0.7
                if res.handedness and i < len(res.handedness) and res.handedness[i]:
                    conf = float(res.handedness[i][0].score)
                sc = conf + 0.05 - dist_px / max(side_px, 1.0)
                if sc > best_score:
                    best_score = sc
                    best_i = i

            if best_i >= 0:
                hlm = res.hand_landmarks[best_i]
                hwlm = res.hand_world_landmarks[best_i]
                conf = float(res.handedness[best_i][0].score) if (res.handedness and res.handedness[best_i]) else 0.75
                img_2d = np.array([[ix0 + lm.x * cw, iy0 + lm.y * ch] for lm in hlm], dtype=np.float32)
                w3d = np.array([[lm.x, lm.y, lm.z] for lm in hwlm], dtype=np.float32)
                curls, splays, wrist_bend = self._solve_hand_angles(w3d, expected_side, elbow_2d, wrist_2d, img_2d)
                return HandCropResult(
                    valid=True,
                    confidence=conf,
                    world_3d=w3d,
                    image_2d=img_2d,
                    curls=curls,
                    splays=splays,
                    wrist_bend=wrist_bend,
                )

        return empty

    @staticmethod
    def _solve_hand_angles(
        w3d: np.ndarray,
        side: str,
        elbow_2d: Optional[np.ndarray] = None,
        wrist_2d: Optional[np.ndarray] = None,
        img_2d: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute anatomical curls (5,3), MCP splays (5,), and wrist bend (2,) from 21 3D hand world landmarks."""
        curls = np.zeros((5, 3), dtype=np.float64)
        splays = np.zeros((5,), dtype=np.float64)
        wrist_bend = np.zeros((2,), dtype=np.float64)

        pts = w3d.astype(np.float64)
        wrist = pts[0]
        idx_mcp, mid_mcp, pnk_mcp = pts[5], pts[9], pts[17]
        palm_fwd = _unit(mid_mcp - wrist, np.array([0.0, -1.0, 0.0]))
        palm_lat = _unit(idx_mcp - pnk_mcp, np.array([1.0, 0.0, 0.0]))
        palm_norm = _unit(np.cross(palm_fwd, palm_lat), np.array([0.0, 0.0, 1.0]))
        # Orthonormalize lateral axis in palm plane
        palm_lat = _unit(np.cross(palm_norm, palm_fwd), palm_lat)

        # Estimate subtle natural wrist flexion & deviation relative to forearm direction (clamped safely)
        if elbow_2d is not None and wrist_2d is not None and img_2d is not None:
            fa2 = wrist_2d[:2].astype(np.float64) - elbow_2d[:2].astype(np.float64)
            pa2 = img_2d[9].astype(np.float64) - img_2d[0].astype(np.float64)
            if float(np.linalg.norm(fa2)) > 25.0 and float(np.linalg.norm(pa2)) > 12.0:
                fa2 /= float(np.linalg.norm(fa2))
                pa2 /= float(np.linalg.norm(pa2))
                cross2 = float(fa2[0] * pa2[1] - fa2[1] * pa2[0])
                dot2 = float(np.clip(np.dot(fa2, pa2), -1.0, 1.0))
                ang2 = float(np.arctan2(cross2, dot2))
                # Gentle clamped wrist pitch/deviation contribution
                wrist_bend[0] = float(np.clip(ang2 * 0.45, np.deg2rad(-35.0), np.deg2rad(35.0)))
                # Out-of-plane palm foreshortening proxy for wrist flexion
                wrist_bend[1] = float(np.clip(palm_fwd[2] * 0.65, np.deg2rad(-25.0), np.deg2rad(25.0)))

        # Chains: (finger_idx, (mcp, pip, dip, tip), (max_c1, max_c2, max_c3))
        chains = [
            (0, (1, 2, 3, 4),   (np.deg2rad(55.0), np.deg2rad(60.0), np.deg2rad(58.0))),
            (1, (5, 6, 7, 8),   (np.deg2rad(80.0), np.deg2rad(92.0), np.deg2rad(70.0))),
            (2, (9, 10, 11, 12), (np.deg2rad(80.0), np.deg2rad(92.0), np.deg2rad(70.0))),
            (3, (13, 14, 15, 16), (np.deg2rad(80.0), np.deg2rad(92.0), np.deg2rad(70.0))),
            (4, (17, 18, 19, 20), (np.deg2rad(80.0), np.deg2rad(92.0), np.deg2rad(70.0))),
        ]

        for f_i, (k0, k1, k2, k3), (m1, m2, m3) in chains:
            v0 = palm_fwd if f_i > 0 else _unit(pts[k0] - wrist, palm_fwd)
            v1 = _unit(pts[k1] - pts[k0], v0)
            v2 = _unit(pts[k2] - pts[k1], v1)
            v3 = _unit(pts[k3] - pts[k2], v2)

            a1 = float(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0)))
            a2 = float(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))
            a3 = float(np.arccos(np.clip(np.dot(v2, v3), -1.0, 1.0)))

            # Ignore tiny resting bend noise (< 5 deg) and clamp cleanly to human anatomy
            curls[f_i, 0] = float(np.clip(max(0.0, a1 - np.deg2rad(5.0)), 0.0, m1))
            curls[f_i, 1] = float(np.clip(max(0.0, a2 - np.deg2rad(4.0)), 0.0, m2))
            curls[f_i, 2] = float(np.clip(max(0.0, a3 - np.deg2rad(4.0)), 0.0, m3))

            if f_i == 0:
                # Thumb CMC opposition / abduction in palm plane
                t_in_palm = _unit(v1 - np.dot(v1, palm_norm) * palm_norm, palm_fwd)
                t_lat = float(np.dot(t_in_palm, palm_lat))
                t_fwd = float(np.dot(t_in_palm, palm_fwd))
                splays[0] = float(np.clip(np.arctan2(t_lat, max(t_fwd, 0.2)) * 0.5, np.deg2rad(-24.0), np.deg2rad(24.0)))
            else:
                # Project proximal phalanx onto palm plane to measure gentle MCP finger splay
                v1_in_palm = _unit(v1 - np.dot(v1, palm_norm) * palm_norm, palm_fwd)
                lat_comp = float(np.dot(v1_in_palm, palm_lat))
                fwd_comp = float(np.dot(v1_in_palm, palm_fwd))
                raw_splay = float(np.arctan2(lat_comp, max(fwd_comp, 0.25)))
                splays[f_i] = float(np.clip(raw_splay, np.deg2rad(-14.0), np.deg2rad(14.0)))

        return curls, splays, wrist_bend

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


def smooth_hand_sequences(
    curls: np.ndarray,
    splays: np.ndarray,
    valid_mask: np.ndarray,
    hand_states: Optional[np.ndarray] = None,
    window: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate brief hand occlusions, blend Kinect HandState fallback, zero-phase smooth & rate-limit."""
    n = len(curls)
    out_c = curls.copy()
    out_s = splays.copy()
    if n == 0:
        return out_c, out_s

    state_presets = {
        2: np.deg2rad([[4, 6, 4], [5, 8, 5], [5, 8, 5], [6, 9, 6], [6, 9, 6]]),
        3: np.deg2rad([[32, 35, 22], [65, 80, 55], [68, 82, 55], [70, 82, 55], [70, 80, 52]]),
        4: np.deg2rad([[28, 30, 18], [5, 6, 5], [5, 8, 5], [68, 80, 55], [70, 80, 55]]),
    }

    t_all = np.arange(n, dtype=np.float64)
    for side_i in (0, 1):
        ok = valid_mask[:, side_i]
        cnt = int(np.sum(ok))
        if cnt >= 2:
            t_ok = t_all[ok]
            for f_i in range(5):
                out_s[:, side_i, f_i] = np.interp(t_all, t_ok, out_s[ok, side_i, f_i])
                for seg_i in range(3):
                    out_c[:, side_i, f_i, seg_i] = np.interp(t_all, t_ok, out_c[ok, side_i, f_i, seg_i])
        elif cnt == 0 and hand_states is not None:
            for t in range(n):
                hs = int(hand_states[t, side_i])
                if hs in state_presets:
                    out_c[t, side_i] = state_presets[hs]

    if n >= 5 and window >= 3:
        w = window if window % 2 == 1 else window + 1
        w = min(w, n if n % 2 == 1 else n - 1)
        if w >= 3:
            out_c = savgol_filter(out_c, window_length=w, polyorder=min(2, w - 1), axis=0, mode="interp")
            out_s = savgol_filter(out_s, window_length=w, polyorder=min(2, w - 1), axis=0, mode="interp")

    out_c = np.clip(out_c, 0.0, np.deg2rad(92.0))
    out_s = np.clip(out_s, np.deg2rad(-15.0), np.deg2rad(15.0))

    max_step = float(np.deg2rad(14.0))
    for t in range(1, n):
        out_c[t] = out_c[t - 1] + np.clip(out_c[t] - out_c[t - 1], -max_step, max_step)
        out_s[t] = out_s[t - 1] + np.clip(out_s[t] - out_s[t - 1], -max_step * 0.5, max_step * 0.5)
    return out_c, out_s
