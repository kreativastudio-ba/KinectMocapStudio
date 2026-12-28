"""Cinematic Hybrid Depth + RTX 3060 WholeBody AI + 52-Bone Anatomical Kinematic Solver.

Pipeline:
  1. Auto-heals / verifies un-mirrored sub-pixel Kinect v2 Color<->Depth calibration
  2. Un-mirrors Kinect v2's selfie-mirrored 1080p RGB feed before RTMW3D-x & MediaPipe Face
  3. FloorClipPlane alignment -> Canonical Studio World Space (+X char-left, +Y up, +Z toward Kinect, floor Y=0)
  4. True 3D metric fusion of Kinect v2 interior 3D joints + Foreground ToF Depth + RTMW3D-x (133 keypoints)
  5. Preserves full 3D multi-segment spine (SpineBase -> SpineMid -> SpineShoulder -> Neck -> Head)
  6. Bidirectional gap interpolation + zero-phase Savitzky-Golay smoothing
  7. Contact-aware heel/toe foot locking with analytical 2-bone leg IK
  8. Parallel-transport + anatomical-pole 52-bone quaternion rig solver:
       - Full 3D arm reach & forward depth (zero 2D XY flattening)
       - Distributed 3D torso curvature across Spine / Spine1 / Spine2 + full 3D Neck & Clavicles
       - Stabilized Head derived from Neck->Head with hemisphere continuity & clamping (zero spinning)
       - Zero-twist parallel-transport LowerLeg (< 5 deg shin twist) & bounded Forearm pronation/supination
       - Clean anatomical curl-based finger solver driven by high-conf AI hands or Kinect HandStates
  9. Exact FK reconstruction matching BVH & Blender 5.3 export 1:1
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from app.ai_engine import WholeBodyAIEngine
from app.kinect_device import COLOR_H, COLOR_W
from app.recorder import (
    TakeReader,
    fit_calibration_from_kinect_joints,
    project_depth_frame_to_color,
)
from app.skeleton_def import (
    ARKIT_BLENDSHAPES,
    BONE_INDEX,
    BONE_NAMES,
    PARENT_INDICES,
    REST_BASES,
    STUDIO_BONES,
    WB,
    WB_TO_KINECT_ANCHORS,
)


# ---------------------------------------------------------------------------
# Solver Settings & Cinematic Presets
# ---------------------------------------------------------------------------
AI_BACKEND_GVHMR = "GVHMR + Kinect v2 (Cinematic SMPL)"
AI_BACKEND_RTMW = "RTMW3D-x + Kinect v2 (Fast)"
AI_BACKEND_KINECT = "Kinect v2 Native Only"


@dataclass
class SolverSettings:
    preset: str = "Cinematic Smooth"
    ai_backend: str = AI_BACKEND_GVHMR
    use_ai: bool = True
    use_highres_hands: bool = True
    enable_fingers: bool = True
    enable_face: bool = True
    depth_fusion_weight: float = 0.75
    refine_legs_with_depth: bool = True
    smoothing_window: int = 9
    finger_smoothing_window: int = 7
    face_smoothing_window: int = 5
    enable_foot_lock: bool = True
    foot_height_thresh: float = 0.11
    foot_speed_thresh: float = 0.32
    ground_snap: bool = True
    enforce_rigid_bones: bool = True
    target_fps: float = 0.0          # 0.0 = native take FPS; 30.0 = RAGE/GTA standard; 60.0 = smooth/slow-mo
    solve_trim_only: bool = False    # True = run GPU AI only on [trim_in .. trim_out] to save 30-50% time

    @classmethod
    def from_preset(cls, name: str) -> "SolverSettings":
        if name == "Action / Fast Moves":
            return cls(
                preset=name,
                smoothing_window=5,
                finger_smoothing_window=5,
                face_smoothing_window=3,
                foot_speed_thresh=0.25,
                depth_fusion_weight=0.75,
            )
        if name == "Raw / Minimal Filter":
            return cls(
                preset=name,
                smoothing_window=3,
                finger_smoothing_window=3,
                face_smoothing_window=3,
                enable_foot_lock=False,
                depth_fusion_weight=0.70,
            )
        return cls(preset="Cinematic Smooth")


# ---------------------------------------------------------------------------
# Live Low-Latency One Euro Filter (for 30 FPS real-time preview)
# ---------------------------------------------------------------------------
class OneEuroFilter:
    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.6, beta: float = 0.08, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: np.ndarray, freq: float) -> np.ndarray:
        te = 1.0 / max(freq, 1.0)
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / te)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def filter(self, x: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        freq = (1.0 / max(dt, 1e-3)) if dt is not None else self.freq
        if self._x_prev is None or self._x_prev.shape != x.shape:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()
        dx = (x - self._x_prev) * freq
        a_d = self._alpha(np.full_like(x, self.d_cutoff), freq)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, freq)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


# ---------------------------------------------------------------------------
# Floor Plane Alignment & SO(3) Geometric Helpers
# ---------------------------------------------------------------------------
def compute_floor_transform(floor_plane: Optional[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Build exact right-handed R_cam_to_world (3x3, det=+1) and sensor height fw (meters).

    Maps Kinect Camera Space (+X sensor-left, +Y up, +Z forward) to
    Studio World Space (+X char-left, +Y up, +Z toward Kinect, floor Y=0).
    """
    if floor_plane is not None and np.all(np.isfinite(floor_plane)):
        fx, fy, fz, fw = [float(v) for v in floor_plane]
        n = float(np.sqrt(fx * fx + fy * fy + fz * fz))
        if n > 0.1 and fy > 0.3:
            y_axis = np.array([fx / n, fy / n, fz / n], dtype=np.float64)
            fw_m = fw / n
            z_raw = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            z_axis = z_raw - np.dot(z_raw, y_axis) * y_axis
            z_axis /= np.linalg.norm(z_axis) + 1e-12
            x_axis = np.cross(y_axis, z_axis)
            x_axis /= np.linalg.norm(x_axis) + 1e-12
            R = np.vstack([x_axis, y_axis, z_axis])
            return R, fw_m

    R = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    return R, 1.0


def cam_to_world(pts_cam: np.ndarray, R_c2w: np.ndarray, fw_m: float, origin_xz: np.ndarray) -> np.ndarray:
    """Transform (..., 3) Kinect camera-space meters to Floor-Aligned Studio World Space."""
    out = pts_cam @ R_c2w.T
    out[..., 1] += fw_m
    out[..., 0] -= origin_xz[0]
    out[..., 2] -= origin_xz[1]
    return out


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-7 or not np.isfinite(n):
        return fallback.copy()
    return v / n


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _shortest_arc_rotation(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal-twist SO(3) rotation matrix carrying unit vector v_from -> v_to (0 deg axial twist)."""
    a = _unit(v_from, np.array([0.0, 1.0, 0.0]))
    b = _unit(v_to, a)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-7:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-7:
        orth = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        axis = _unit(np.cross(a, orth), np.array([0.0, 0.0, 1.0]))
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    v = np.cross(a, b)
    K = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) / (1.0 + c)


def _clamp_rotation_angle(R_loc: np.ndarray, max_deg: float) -> np.ndarray:
    """Smoothly clamp a 3x3 SO(3) local rotation matrix so its geodesic angle <= max_deg."""
    rv = Rotation.from_matrix(R_loc).as_rotvec()
    ang = float(np.linalg.norm(rv))
    lim = float(np.deg2rad(max_deg))
    if ang <= lim or ang < 1e-7:
        return R_loc
    return Rotation.from_rotvec(rv * (lim / ang)).as_matrix()


def _signed_angle_around_axis(v_from: np.ndarray, v_to: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle in [-pi, +pi] rotating v_from -> v_to around unit vector axis."""
    u = _unit(axis, np.array([0.0, 1.0, 0.0]))
    a = v_from - np.dot(v_from, u) * u
    b = v_to - np.dot(v_to, u) * u
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    a /= na
    b /= nb
    sin_t = float(np.dot(np.cross(a, b), u))
    cos_t = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.arctan2(sin_t, cos_t))


def _make_basis_y_ref(y_dir: np.ndarray, ref_z: np.ndarray) -> np.ndarray:
    """Build orthonormal right-handed 3x3 basis [x, y, z] where col 1 = y_dir and col 2 aligns near ref_z."""
    y = _unit(y_dir, np.array([0.0, 1.0, 0.0]))
    ref = _unit(ref_z, np.array([0.0, 0.0, 1.0]))
    if abs(float(np.dot(y, ref))) > 0.985:
        ref = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
    x = _unit(np.cross(y, ref), np.array([1.0, 0.0, 0.0]))
    z = _unit(np.cross(x, y), np.array([0.0, 0.0, 1.0]))
    return np.column_stack([x, y, z])


def _make_basis_y_x(y_dir: np.ndarray, ref_x: np.ndarray) -> np.ndarray:
    """Build orthonormal right-handed 3x3 basis [x, y, z] where col 1 = y_dir and col 0 aligns near ref_x."""
    y = _unit(y_dir, np.array([0.0, 1.0, 0.0]))
    rx = _unit(ref_x, np.array([1.0, 0.0, 0.0]))
    if abs(float(np.dot(y, rx))) > 0.985:
        rx = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    z = _unit(np.cross(rx, y), np.array([0.0, 0.0, 1.0]))
    x = _unit(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    return np.column_stack([x, y, z])


# ---------------------------------------------------------------------------
# Fast 1/4-Res Foreground Z-Buffer Depth Sampler (Offline, ~0.3 ms / frame)
# ---------------------------------------------------------------------------
def sample_foreground_depth_for_keypoints(
    uv_kpts_std: np.ndarray,
    depth: np.ndarray,
    bidx: np.ndarray,
    calib: Dict[str, np.ndarray],
    target_slot: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample robust foreground-masked metric 3D camera-space coordinates for M un-mirrored color keypoints."""
    pts_k, uv_d = project_depth_frame_to_color(depth, calib, return_unmirrored_uv=True)
    m = len(uv_kpts_std)
    out_xyz = np.zeros((m, 3), dtype=np.float64)
    out_flag = np.zeros((m,), dtype=np.uint8)

    gw, gh = COLOR_W // 4, COLOR_H // 4
    valid = (
        (depth >= 350)
        & (depth <= 5500)
        & (uv_d[..., 0] >= 0)
        & (uv_d[..., 0] < COLOR_W)
        & (uv_d[..., 1] >= 0)
        & (uv_d[..., 1] < COLOR_H)
    )
    if not np.any(valid):
        return out_xyz, out_flag

    fg_mask = valid & ((bidx == target_slot) if target_slot >= 0 else (bidx != 255))

    def build_grid(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        grid_xyz = np.zeros((gh, gw, 3), dtype=np.float32)
        grid_ok = np.zeros((gh, gw), dtype=bool)
        if not np.any(mask):
            return grid_xyz, grid_ok
        p = pts_k[mask]
        u = uv_d[mask]
        gx = np.clip((u[:, 0] * 0.25).astype(np.int32), 0, gw - 1)
        gy = np.clip((u[:, 1] * 0.25).astype(np.int32), 0, gh - 1)
        order = np.argsort(-p[:, 2])
        grid_xyz[gy[order], gx[order]] = p[order]
        grid_ok[gy[order], gx[order]] = True
        return grid_xyz, grid_ok

    fg_grid, fg_ok = build_grid(fg_mask)
    all_grid, all_ok = build_grid(valid)

    rad = 3
    for i in range(m):
        u, v = float(uv_kpts_std[i, 0]), float(uv_kpts_std[i, 1])
        if not np.isfinite(u) or not np.isfinite(v):
            continue
        cx, cy = int(round(u * 0.25)), int(round(v * 0.25))
        if cx < 0 or cx >= gw or cy < 0 or cy >= gh:
            continue
        x0, x1 = max(0, cx - rad), min(gw, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(gh, cy + rad + 1)

        sub_ok = fg_ok[y0:y1, x0:x1]
        if np.any(sub_ok):
            pts = fg_grid[y0:y1, x0:x1][sub_ok]
            flag = 2
        else:
            sub_ok = all_ok[y0:y1, x0:x1]
            if not np.any(sub_ok):
                continue
            pts = all_grid[y0:y1, x0:x1][sub_ok]
            flag = 1

        med_z = float(np.median(pts[:, 2]))
        inliers = pts[np.abs(pts[:, 2] - med_z) <= 0.12]
        if len(inliers) > 0:
            out_xyz[i] = np.median(inliers, axis=0)
            out_flag[i] = flag
    return out_xyz, out_flag


# ---------------------------------------------------------------------------
# Metric 3D Fusion (Un-Mirrored RTMW3D-x 133 + Kinect Interior 3D + ToF Depth)
# ---------------------------------------------------------------------------
def fuse_frame_133_metric_cam(
    wb_2d_std: np.ndarray,
    wb_z_rel: np.ndarray,
    wb_scores: np.ndarray,
    tof_xyz: np.ndarray,
    tof_flag: np.ndarray,
    kinect_j3d: np.ndarray,
    kinect_jstate: np.ndarray,
    calib: Optional[Dict[str, np.ndarray]],
    depth_fusion_weight: float = 0.75,
    prev_z_root: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Fuse un-mirrored RTMW3D-x with Kinect v2 true 3D interior skeleton & ToF depth -> (133, 3) Kinect cam space."""
    if calib is not None and float(calib.get("fit_rms_px", [99.0])[0]) < 10.0:
        K = calib["K_color"].astype(np.float64)
        R_d2c, _ = cv2.Rodrigues(calib["rvec_d2c"].astype(np.float64))
        t_d2c = calib["tvec_d2c"].astype(np.float64)
    else:
        # Clean nominal Kinect v2 non-mirrored pinhole intrinsics + 5.25cm IR-to-RGB baseline
        K = np.array([[1065.0, 0.0, 960.0], [0.0, 1065.0, 535.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_d2c = np.eye(3, dtype=np.float64)
        t_d2c = np.array([-0.0525, 0.0, 0.0], dtype=np.float64)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def kin_to_color_z(p_k: np.ndarray) -> float:
        p_cv = np.array([-p_k[0], -p_k[1], p_k[2]], dtype=np.float64)
        return float((R_d2c @ p_cv + t_d2c)[2])

    # 1. Estimate true metric Z_root via weighted median across Kinect & ToF anchors
    z_estimates: List[float] = []
    z_weights: List[float] = []

    for wb_i, kin_i in WB_TO_KINECT_ANCHORS:
        if kinect_jstate[kin_i] >= 1 and kinect_j3d[kin_i, 2] > 0.4 and wb_scores[wb_i] > 0.25:
            zc = kin_to_color_z(kinect_j3d[kin_i])
            z_estimates.append(zc - float(wb_z_rel[wb_i]))
            z_weights.append(float(wb_scores[wb_i]) * (3.0 if kinect_jstate[kin_i] == 2 else 0.8))

    for i in range(min(23, len(tof_flag))):
        if tof_flag[i] == 2 and wb_scores[i] > 0.30 and tof_xyz[i, 2] > 0.4:
            zc = kin_to_color_z(tof_xyz[i])
            z_estimates.append(zc - float(wb_z_rel[i]))
            z_weights.append(float(wb_scores[i]) * 1.5)

    if z_estimates:
        arr = np.asarray(z_estimates, dtype=np.float64)
        w = np.asarray(z_weights, dtype=np.float64)
        order = np.argsort(arr)
        cdf = np.cumsum(w[order])
        z_root = float(arr[order[np.searchsorted(cdf, 0.5 * cdf[-1])]])
    elif prev_z_root is not None:
        z_root = prev_z_root
    else:
        z_root = 2.4

    # 2. Compute fused metric Z per keypoint in Color camera space
    # Prioritize Kinect's interior 3D joint center (immune to monocular foreshortening!) + ToF foreground depth!
    z_ai = z_root + wb_z_rel.astype(np.float64)
    z_fused = z_ai.copy()
    w_d = float(np.clip(depth_fusion_weight, 0.0, 1.0))

    kin_map = {wb_i: kin_i for wb_i, kin_i in WB_TO_KINECT_ANCHORS}
    for i in range(23):
        z_k = None
        w_k = 0.0
        if i in kin_map:
            ki = kin_map[i]
            if kinect_jstate[ki] >= 1 and kinect_j3d[ki, 2] > 0.4:
                zk = kin_to_color_z(kinect_j3d[ki])
                if abs(zk - z_ai[i]) < 0.75:
                    z_k = zk
                    w_k = min(0.92, w_d * (1.15 if kinect_jstate[ki] == 2 else 0.55))

        z_t = None
        w_t = 0.0
        if i < len(tof_flag) and tof_flag[i] > 0 and tof_xyz[i, 2] > 0.4:
            zt = kin_to_color_z(tof_xyz[i])
            # Offset skin-surface depth ~4cm inward toward limb center
            zt_in = zt + 0.04
            ref_z = z_k if z_k is not None else z_ai[i]
            if abs(zt_in - ref_z) < 0.45:
                z_t = zt_in
                w_t = w_d * (0.85 if tof_flag[i] == 2 else 0.30)

        if z_k is not None and z_t is not None:
            # Blend interior Kinect 3D joint (70%) + foreground ToF (30%), fused with AI prior
            z_sensor = 0.72 * z_k + 0.28 * z_t
            z_fused[i] = (1.0 - w_k) * z_ai[i] + w_k * z_sensor
        elif z_k is not None:
            z_fused[i] = (1.0 - w_k) * z_ai[i] + w_k * z_k
        elif z_t is not None:
            z_fused[i] = (1.0 - w_t) * z_ai[i] + w_t * z_t

    # Anchor hands cleanly to fused wrist depths
    lw_z = z_fused[WB["l_wrist"]]
    lh0 = WB["l_hand_start"]
    z_fused[lh0 : lh0 + 21] = lw_z + (wb_z_rel[lh0 : lh0 + 21] - wb_z_rel[lh0])

    rw_z = z_fused[WB["r_wrist"]]
    rh0 = WB["r_hand_start"]
    z_fused[rh0 : rh0 + 21] = rw_z + (wb_z_rel[rh0 : rh0 + 21] - wb_z_rel[rh0])

    # Anchor face landmarks cleanly to Kinect Head depth (if tracked) or nose depth
    if kinect_jstate[3] >= 1 and kinect_j3d[3, 2] > 0.4:
        head_z = kin_to_color_z(kinect_j3d[3]) - 0.05  # nose slightly in front of head center
        z_fused[WB["nose"]] = (1.0 - w_d * 0.8) * z_ai[WB["nose"]] + (w_d * 0.8) * head_z
    nose_z = z_fused[WB["nose"]]
    f0, f1 = WB["face_start"], WB["face_end"]
    z_fused[f0:f1] = nose_z + (wb_z_rel[f0:f1] - wb_z_rel[WB["nose"]])
    for hi in (WB["l_eye"], WB["r_eye"], WB["l_ear"], WB["r_ear"]):
        z_fused[hi] = nose_z + (wb_z_rel[hi] - wb_z_rel[WB["nose"]])

    z_fused = np.clip(z_fused, 0.35, 6.5)

    # 3. Perspective back-project un-mirrored (u_std, v, Z_fused) -> Color 3D -> Kinect Camera 3D
    u = wb_2d_std[:, 0].astype(np.float64)
    v = wb_2d_std[:, 1].astype(np.float64)
    p_c = np.column_stack([(u - cx) / fx * z_fused, (v - cy) / fy * z_fused, z_fused])
    p_cv = (p_c - t_d2c) @ R_d2c
    p_kin = np.column_stack([-p_cv[:, 0], -p_cv[:, 1], p_cv[:, 2]])

    # 4. For major body joints with Tracked Kinect 3D, blend full 3D position gently with Kinect interior 3D
    #    so occluded/foreshortened arms (like a dab elbow!) retain rock-solid 3D depth & geometry!
    for wb_i, kin_i in WB_TO_KINECT_ANCHORS:
        if kinect_jstate[kin_i] == 2 and kinect_j3d[kin_i, 2] > 0.4:
            k_pt = kinect_j3d[kin_i].astype(np.float64)
            if float(np.linalg.norm(k_pt - p_kin[wb_i])) < 0.38:
                # Keep crisp AI XY alignment (65% AI, 35% Kinect) while strongly trusting Kinect 3D Z!
                p_kin[wb_i, 0] = 0.65 * p_kin[wb_i, 0] + 0.35 * k_pt[0]
                p_kin[wb_i, 1] = 0.65 * p_kin[wb_i, 1] + 0.35 * k_pt[1]
                p_kin[wb_i, 2] = (1.0 - w_d * 0.85) * p_kin[wb_i, 2] + (w_d * 0.85) * k_pt[2]

    return p_kin, z_root


# ---------------------------------------------------------------------------
# Temporal Cleanup: Interpolation + Zero-Phase Smoothing
# ---------------------------------------------------------------------------
def interpolate_low_conf_tracks(pts: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = pts.copy()
    n_frames, n_pts, dims = out.shape
    if n_frames < 2:
        return out
    t_all = np.arange(n_frames, dtype=np.float64)
    for j in range(n_pts):
        ok = valid_mask[:, j]
        cnt = int(np.sum(ok))
        if cnt == 0 or cnt == n_frames:
            continue
        t_ok = t_all[ok]
        for d in range(dims):
            out[:, j, d] = np.interp(t_all, t_ok, out[ok, j, d])
    return out


def smooth_tracks_zero_phase(arr: np.ndarray, window: int, polyorder: int = 3) -> np.ndarray:
    n = len(arr)
    if window < 3 or n < 5:
        return arr.copy()
    w = int(window)
    if w % 2 == 0:
        w += 1
    w = min(w, n if n % 2 == 1 else n - 1)
    if w < 3:
        return arr.copy()
    po = min(polyorder, w - 1)
    return savgol_filter(arr, window_length=w, polyorder=po, axis=0, mode="interp")


# ---------------------------------------------------------------------------
# Analytical 2-Bone Leg IK + Contact-Aware Foot Locking
# ---------------------------------------------------------------------------
def solve_two_bone_ik(
    hip: np.ndarray,
    orig_knee: np.ndarray,
    target_ankle: np.ndarray,
    len_upper: float,
    len_lower: float,
    pole_fallback: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytical 2-bone IK preserving anatomical forward knee pole."""
    v = target_ankle - hip
    d = float(np.linalg.norm(v))
    min_d = abs(len_upper - len_lower) + 1e-4
    max_d = (len_upper + len_lower) - 1e-4
    d_clamped = float(np.clip(d, min_d, max_d))
    dir_ha = _unit(v, np.array([0.0, -1.0, 0.0]))
    final_ankle = hip + dir_ha * d_clamped

    vk = orig_knee - hip
    pole = vk - np.dot(vk, dir_ha) * dir_ha
    pf = pole_fallback - np.dot(pole_fallback, dir_ha) * dir_ha
    pf = _unit(pf, np.array([0.0, 0.0, 1.0]))
    # Never let knee pole bend backward (flamingo knee!)
    if float(np.linalg.norm(pole)) < 0.03 or float(np.dot(pole, pf)) < 0.0:
        pole = pf
    else:
        pole = _unit(pole, pf)

    cos_a = (len_upper * len_upper + d_clamped * d_clamped - len_lower * len_lower) / (
        2.0 * len_upper * d_clamped
    )
    cos_a = float(np.clip(cos_a, -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    new_knee = hip + len_upper * (cos_a * dir_ha + sin_a * pole)
    return new_knee, final_ankle


def apply_foot_locking(
    pts_w: np.ndarray,
    fps: float,
    height_thresh: float = 0.11,
    speed_thresh: float = 0.32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect stance feet and lock XZ sliding with smooth cosine blending + 2-bone leg IK."""
    out = pts_w.copy()
    n = len(out)
    contacts = np.zeros((n, 2), dtype=np.float64)
    if n < 5:
        return out, contacts

    dt = 1.0 / max(fps, 1.0)
    leg_specs = [
        (0, WB["l_hip"], WB["l_knee"], WB["l_ankle"], WB["l_heel"], WB["l_big_toe"], WB["l_small_toe"]),
        (1, WB["r_hip"], WB["r_knee"], WB["r_ankle"], WB["r_heel"], WB["r_big_toe"], WB["r_small_toe"]),
    ]

    for side_i, i_hip, i_knee, i_ank, i_heel, i_btoe, i_stoe in leg_specs:
        ank = out[:, i_ank].copy()
        heel = out[:, i_heel].copy()
        btoe = out[:, i_btoe].copy()

        l_upper = float(np.clip(np.median(np.linalg.norm(out[:, i_knee] - out[:, i_hip], axis=-1)), 0.25, 0.65))
        l_lower = float(np.clip(np.median(np.linalg.norm(out[:, i_ank] - out[:, i_knee], axis=-1)), 0.25, 0.65))

        vel = np.zeros(n, dtype=np.float64)
        vel[1:] = np.linalg.norm(ank[1:, [0, 2]] - ank[:-1, [0, 2]], axis=-1) / dt
        vel[0] = vel[1]
        sole_y = np.minimum(np.minimum(ank[:, 1] - 0.06, heel[:, 1]), btoe[:, 1])

        raw_contact = (sole_y < height_thresh) & (vel < speed_thresh)
        contact = raw_contact.copy()
        for t in range(1, n - 1):
            if contact[t - 1] and contact[t + 1]:
                contact[t] = True
            if (not contact[t - 1]) and (not contact[t + 1]):
                contact[t] = False

        target_ank = ank.copy()
        blend_w = np.zeros(n, dtype=np.float64)
        t = 0
        while t < n:
            if not contact[t]:
                t += 1
                continue
            t0 = t
            while t < n and contact[t]:
                t += 1
            t1 = t
            if (t1 - t0) < 3:
                continue
            anchor_xz = np.median(ank[t0:t1, [0, 2]], axis=0)
            anchor_y = max(0.065, float(np.percentile(ank[t0:t1, 1], 25)))
            for k in range(t0, t1):
                ramp = min(1.0, (k - t0 + 1) / 3.0, (t1 - k) / 3.0)
                w = 0.5 - 0.5 * np.cos(np.pi * ramp)
                target_ank[k, 0] = (1.0 - w) * ank[k, 0] + w * anchor_xz[0]
                target_ank[k, 2] = (1.0 - w) * ank[k, 2] + w * anchor_xz[1]
                target_ank[k, 1] = (1.0 - w) * ank[k, 1] + w * min(ank[k, 1], anchor_y)
                blend_w[k] = w

        contacts[:, side_i] = blend_w

        for k in range(n):
            if blend_w[k] <= 0.01:
                continue
            hips_lr = out[k, WB["l_hip"]] - out[k, WB["r_hip"]]
            # +X (left-right) cross +Y (up) = +Z (forward)!
            pelvis_fwd = _unit(np.cross(hips_lr, np.array([0.0, 1.0, 0.0])), np.array([0.0, 0.0, 1.0]))
            new_knee, new_ank = solve_two_bone_ik(
                out[k, i_hip], out[k, i_knee], target_ank[k], l_upper, l_lower, pelvis_fwd
            )
            delta = new_ank - out[k, i_ank]
            out[k, i_knee] = new_knee
            out[k, i_ank] = new_ank
            for fi in (i_heel, i_btoe, i_stoe):
                out[k, fi] = out[k, fi] + delta
                out[k, fi, 1] = max(0.005, out[k, fi, 1])

    return out, contacts


# ---------------------------------------------------------------------------
# Clean Anatomical Finger Curl Extraction (AI High-Conf -> Kinect HandStates -> Neutral)
# ---------------------------------------------------------------------------
def _extract_finger_curls_sequence(
    pts_w: np.ndarray,
    wb_scores: np.ndarray,
    hand_states: np.ndarray,
    enable_fingers: bool,
    smooth_window: int = 7,
) -> np.ndarray:
    """Compute smooth, clamped scalar anatomical finger curl angles (N, 2, 5, 3) in radians.

    Finger order: 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky.
    Never produces backwards 180-deg flips or > 45 deg/frame jitter!
    """
    n = len(pts_w)
    curls = np.zeros((n, 2, 5, 3), dtype=np.float64)
    if not enable_fingers or n == 0:
        return curls

    # Default curl presets for Kinect HandState: 2=Open, 3=Closed, 4=Lasso
    state_presets = {
        2: np.deg2rad([[4, 6, 4], [5, 8, 5], [5, 8, 5], [6, 9, 6], [6, 9, 6]]),        # Open (relaxed)
        3: np.deg2rad([[32, 35, 22], [65, 80, 55], [68, 82, 55], [70, 82, 55], [70, 80, 52]]),  # Closed fist
        4: np.deg2rad([[28, 30, 18], [5, 6, 5], [5, 8, 5], [68, 80, 55], [70, 80, 55]]),       # Lasso / Point
    }

    chains = [
        (0, (1, 2, 3, 4),   (0.0, np.deg2rad(48.0), np.deg2rad(55.0), np.deg2rad(45.0))),
        (1, (5, 6, 7, 8),   (0.0, np.deg2rad(72.0), np.deg2rad(88.0), np.deg2rad(65.0))),
        (2, (9, 10, 11, 12), (0.0, np.deg2rad(72.0), np.deg2rad(88.0), np.deg2rad(65.0))),
        (3, (13, 14, 15, 16), (0.0, np.deg2rad(72.0), np.deg2rad(88.0), np.deg2rad(65.0))),
        (4, (17, 18, 19, 20), (0.0, np.deg2rad(72.0), np.deg2rad(88.0), np.deg2rad(65.0))),
    ]

    for t in range(n):
        for side_i, h0 in ((0, WB["l_hand_start"]), (1, WB["r_hand_start"])):
            h_pts = pts_w[t, h0 : h0 + 21]
            h_sc = wb_scores[t, h0 : h0 + 21]
            span = float(np.linalg.norm(h_pts[9] - h_pts[0]))
            mean_sc = float(np.mean(h_sc))

            # Use AI 3D phalanx bend angles ONLY when hand is genuinely sharp & well-tracked
            if mean_sc >= 0.68 and 0.045 <= span <= 0.14:
                palm_dir = _unit(h_pts[9] - h_pts[0], np.array([1.0, 0.0, 0.0]))
                for f_i, (k0, k1, k2, k3), (_lo, m1, m2, m3) in chains:
                    v0 = palm_dir if f_i > 0 else _unit(h_pts[k0] - h_pts[0], palm_dir)
                    v1 = h_pts[k1] - h_pts[k0]
                    v2 = h_pts[k2] - h_pts[k1]
                    v3 = h_pts[k3] - h_pts[k2]
                    if min(np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(v3)) < 0.008:
                        continue
                    v1u = _unit(v1, v0)
                    v2u = _unit(v2, v1u)
                    v3u = _unit(v3, v2u)
                    a1 = float(np.arccos(np.clip(np.dot(v0, v1u), -1.0, 1.0)))
                    a2 = float(np.arccos(np.clip(np.dot(v1u, v2u), -1.0, 1.0)))
                    a3 = float(np.arccos(np.clip(np.dot(v2u, v3u), -1.0, 1.0)))
                    # Gate confidence weight gently so borderline hands never spike
                    w_ai = _smoothstep(0.68, 0.84, mean_sc)
                    curls[t, side_i, f_i, 0] = w_ai * min(a1 * 0.75, m1)
                    curls[t, side_i, f_i, 1] = w_ai * min(a2 * 0.85, m2)
                    curls[t, side_i, f_i, 2] = w_ai * min(a3 * 0.75, m3)
            else:
                hs = int(hand_states[t, side_i]) if t < len(hand_states) else 0
                if hs in state_presets:
                    curls[t, side_i] = state_presets[hs]
                # Else remain exact 0.0 (clean neutral hands when untracked!)

    # Zero-phase temporal smoothing + rate-of-change guard (max 12 deg/frame!)
    if n >= 5 and smooth_window >= 3:
        curls = smooth_tracks_zero_phase(curls, smooth_window, polyorder=2)
    curls = np.clip(curls, 0.0, np.deg2rad(88.0))
    max_step = float(np.deg2rad(12.0))
    for t in range(1, n):
        diff = curls[t] - curls[t - 1]
        curls[t] = curls[t - 1] + np.clip(diff, -max_step, max_step)
    return curls


# ---------------------------------------------------------------------------
# 52-Bone Anatomical Quaternion Rig Solver + Exact FK Reconstruction
# ---------------------------------------------------------------------------
def _calibrate_actor_skeleton(
    pts_w: np.ndarray,
    spine_w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Measure actor's exact bone lengths from 3D trajectories and scale T-pose offsets."""
    lengths = np.array([b.default_length for b in STUDIO_BONES], dtype=np.float64)

    def med_dist(a: np.ndarray, b: np.ndarray, lo: float, hi: float) -> float:
        d = np.linalg.norm(a - b, axis=-1)
        valid = d[np.isfinite(d) & (d > 1e-4)]
        if len(valid) == 0:
            return 0.5 * (lo + hi)
        return float(np.clip(np.median(valid), lo, hi))

    l_hip, r_hip = pts_w[:, WB["l_hip"]], pts_w[:, WB["r_hip"]]
    l_sh, r_sh = pts_w[:, WB["l_shoulder"]], pts_w[:, WB["r_shoulder"]]
    hips_c = 0.5 * (l_hip + r_hip)
    sh_c = 0.5 * (l_sh + r_sh)

    if spine_w is not None:
        torso_len = med_dist(spine_w[:, 0], spine_w[:, 2], 0.38, 0.72)
        neck_len = med_dist(spine_w[:, 2], spine_w[:, 3], 0.07, 0.16)
        head_len = med_dist(spine_w[:, 3], spine_w[:, 4], 0.12, 0.24)
    else:
        torso_len = med_dist(hips_c, sh_c, 0.38, 0.72)
        neck_len = torso_len * 0.18
        head_len = torso_len * 0.30

    hip_half_w = 0.5 * med_dist(l_hip, r_hip, 0.14, 0.34)
    sh_half_w = 0.5 * med_dist(l_sh, r_sh, 0.26, 0.52)

    lengths[BONE_INDEX["Hips"]] = torso_len * 0.20
    lengths[BONE_INDEX["Spine"]] = torso_len * 0.26
    lengths[BONE_INDEX["Spine1"]] = torso_len * 0.27
    lengths[BONE_INDEX["Spine2"]] = torso_len * 0.27
    lengths[BONE_INDEX["Neck"]] = neck_len
    lengths[BONE_INDEX["Head"]] = head_len

    clav_len = max(0.08, sh_half_w - 0.04)
    lengths[BONE_INDEX["LeftShoulder"]] = clav_len
    lengths[BONE_INDEX["RightShoulder"]] = clav_len

    u_arm = 0.5 * (
        med_dist(l_sh, pts_w[:, WB["l_elbow"]], 0.20, 0.40)
        + med_dist(r_sh, pts_w[:, WB["r_elbow"]], 0.20, 0.40)
    )
    l_arm = 0.5 * (
        med_dist(pts_w[:, WB["l_elbow"]], pts_w[:, WB["l_wrist"]], 0.18, 0.36)
        + med_dist(pts_w[:, WB["r_elbow"]], pts_w[:, WB["r_wrist"]], 0.18, 0.36)
    )
    u_leg = 0.5 * (
        med_dist(l_hip, pts_w[:, WB["l_knee"]], 0.30, 0.56)
        + med_dist(r_hip, pts_w[:, WB["r_knee"]], 0.30, 0.56)
    )
    l_leg = 0.5 * (
        med_dist(pts_w[:, WB["l_knee"]], pts_w[:, WB["l_ankle"]], 0.28, 0.54)
        + med_dist(pts_w[:, WB["r_knee"]], pts_w[:, WB["r_ankle"]], 0.28, 0.54)
    )
    foot_l = 0.5 * (
        med_dist(pts_w[:, WB["l_ankle"]], pts_w[:, WB["l_big_toe"]], 0.10, 0.25)
        + med_dist(pts_w[:, WB["r_ankle"]], pts_w[:, WB["r_big_toe"]], 0.10, 0.25)
    )

    lengths[BONE_INDEX["LeftUpperArm"]] = u_arm
    lengths[BONE_INDEX["RightUpperArm"]] = u_arm
    lengths[BONE_INDEX["LeftLowerArm"]] = l_arm
    lengths[BONE_INDEX["RightLowerArm"]] = l_arm
    lengths[BONE_INDEX["LeftUpperLeg"]] = u_leg
    lengths[BONE_INDEX["RightUpperLeg"]] = u_leg
    lengths[BONE_INDEX["LeftLowerLeg"]] = l_leg
    lengths[BONE_INDEX["RightLowerLeg"]] = l_leg
    lengths[BONE_INDEX["LeftFoot"]] = foot_l * 0.72
    lengths[BONE_INDEX["RightFoot"]] = foot_l * 0.72
    lengths[BONE_INDEX["LeftToes"]] = foot_l * 0.35
    lengths[BONE_INDEX["RightToes"]] = foot_l * 0.35

    offsets = np.array([b.rest_offset for b in STUDIO_BONES], dtype=np.float64)
    offsets[BONE_INDEX["Hips"]] = np.zeros(3)
    offsets[BONE_INDEX["Spine"]] = [0.0, lengths[BONE_INDEX["Hips"]], 0.0]
    offsets[BONE_INDEX["Spine1"]] = [0.0, lengths[BONE_INDEX["Spine"]], 0.0]
    offsets[BONE_INDEX["Spine2"]] = [0.0, lengths[BONE_INDEX["Spine1"]], 0.0]
    offsets[BONE_INDEX["Neck"]] = [0.0, lengths[BONE_INDEX["Spine2"]], 0.0]
    offsets[BONE_INDEX["Head"]] = [0.0, lengths[BONE_INDEX["Neck"]], 0.0]

    sp2_h = lengths[BONE_INDEX["Spine2"]] * 0.78
    offsets[BONE_INDEX["LeftShoulder"]] = [0.04, sp2_h, 0.0]
    offsets[BONE_INDEX["LeftUpperArm"]] = [clav_len, 0.0, 0.0]
    offsets[BONE_INDEX["LeftLowerArm"]] = [u_arm, 0.0, 0.0]
    offsets[BONE_INDEX["LeftHand"]] = [l_arm, 0.0, 0.0]

    offsets[BONE_INDEX["RightShoulder"]] = [-0.04, sp2_h, 0.0]
    offsets[BONE_INDEX["RightUpperArm"]] = [-clav_len, 0.0, 0.0]
    offsets[BONE_INDEX["RightLowerArm"]] = [-u_arm, 0.0, 0.0]
    offsets[BONE_INDEX["RightHand"]] = [-l_arm, 0.0, 0.0]

    offsets[BONE_INDEX["LeftUpperLeg"]] = [hip_half_w, -0.04, 0.0]
    offsets[BONE_INDEX["LeftLowerLeg"]] = [0.0, -u_leg, 0.0]
    offsets[BONE_INDEX["LeftFoot"]] = [0.0, -l_leg, 0.0]
    offsets[BONE_INDEX["LeftToes"]] = [0.0, -0.04, lengths[BONE_INDEX["LeftFoot"]]]

    offsets[BONE_INDEX["RightUpperLeg"]] = [-hip_half_w, -0.04, 0.0]
    offsets[BONE_INDEX["RightLowerLeg"]] = [0.0, -u_leg, 0.0]
    offsets[BONE_INDEX["RightFoot"]] = [0.0, -l_leg, 0.0]
    offsets[BONE_INDEX["RightToes"]] = [0.0, -0.04, lengths[BONE_INDEX["RightFoot"]]]

    return lengths, offsets


def _solve_frame_52_world_rotations(
    p: np.ndarray,
    enable_fingers: bool = True,
    wb_scores: Optional[np.ndarray] = None,
    spine_pts: Optional[np.ndarray] = None,
    finger_curls: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve all 52 bone world-delta SO(3) rotation matrices W[b] from canonical T-pose for 1 frame.

    Input p: (133, 3) Studio World Space (+X char-left, +Y up, +Z toward Kinect).
    spine_pts (optional): (5, 3) [SpineBase, SpineMid, SpineShoulder, Neck, Head] in World Space.
    finger_curls (optional): (2, 5, 3) smooth anatomical curl radians [side, finger, seg].
    """
    n_bones = len(STUDIO_BONES)
    W = np.broadcast_to(np.eye(3, dtype=np.float64), (n_bones, 3, 3)).copy()
    sc = wb_scores if wb_scores is not None else np.ones((133,), dtype=np.float64)

    l_hip, r_hip = p[WB["l_hip"]], p[WB["r_hip"]]
    l_sh, r_sh = p[WB["l_shoulder"]], p[WB["r_shoulder"]]
    hips_c = 0.5 * (l_hip + r_hip)
    sh_c = 0.5 * (l_sh + r_sh)

    # Derive 5-point anatomical spine chain (prefer true Kinect+AI fused spine when available!)
    if spine_pts is not None and np.all(np.isfinite(spine_pts)):
        sp_base, sp_mid, sp_sh, neck_p, head_p = spine_pts[0], spine_pts[1], spine_pts[2], spine_pts[3], spine_pts[4]
        root_pos = 0.5 * hips_c + 0.5 * sp_base
    else:
        sp_base = hips_c
        sp_mid = 0.5 * (hips_c + sh_c)
        sp_sh = sh_c
        head_p = 0.5 * (p[WB["l_ear"]] + p[WB["r_ear"]])
        if float(np.linalg.norm(head_p - sh_c)) < 0.08:
            head_p = sh_c + np.array([0.0, 0.24, 0.0])
        neck_p = sh_c + 0.38 * (head_p - sh_c)
        root_pos = hips_c

    # -----------------------------------------------------------------------
    # 1. Hips + 3-Segment Curved 3D Spine (Spine, Spine1, Spine2)
    # -----------------------------------------------------------------------
    pelvis_x = _unit(l_hip - r_hip, np.array([1.0, 0.0, 0.0]))
    chest_x = _unit(l_sh - r_sh, pelvis_x)
    if float(np.dot(chest_x, pelvis_x)) < 0.0:
        chest_x = -chest_x

    lower_sp = _unit(sp_mid - sp_base, np.array([0.0, 1.0, 0.0]))
    upper_sp = _unit(sp_sh - sp_mid, lower_sp)
    # Keep Hips upright-biased (35% lower-spine tilt) so Spine/Spine1/Spine2 carry real 3D torso lean!
    hips_up = _unit(0.65 * np.array([0.0, 1.0, 0.0]) + 0.35 * lower_sp, np.array([0.0, 1.0, 0.0]))
    B_hips = _make_basis_y_x(hips_up, pelvis_x)
    pelvis_fwd = B_hips[:, 2]
    W[BONE_INDEX["Hips"]] = B_hips @ REST_BASES[BONE_INDEX["Hips"]].T

    sp0_up = _unit(0.75 * lower_sp + 0.25 * upper_sp, lower_sp)
    sp1_up = _unit(0.35 * lower_sp + 0.65 * upper_sp, upper_sp)
    sp2_up = upper_sp

    B_sp0 = _make_basis_y_x(sp0_up, _unit(0.70 * pelvis_x + 0.30 * chest_x, pelvis_x))
    B_sp1 = _make_basis_y_x(sp1_up, _unit(0.35 * pelvis_x + 0.65 * chest_x, chest_x))
    B_sp2 = _make_basis_y_x(sp2_up, chest_x)
    chest_fwd = B_sp2[:, 2]

    W[BONE_INDEX["Spine"]] = B_sp0 @ REST_BASES[BONE_INDEX["Spine"]].T
    W[BONE_INDEX["Spine1"]] = B_sp1 @ REST_BASES[BONE_INDEX["Spine1"]].T
    W[BONE_INDEX["Spine2"]] = B_sp2 @ REST_BASES[BONE_INDEX["Spine2"]].T

    # -----------------------------------------------------------------------
    # 2. Full 3D Neck & Stabilized Head (Zero 110-deg rest pitch, Zero spinning!)
    # -----------------------------------------------------------------------
    # Use full SpineShoulder -> Head direction blended with SpineShoulder -> Neck for rock-solid 3D pitch/roll
    neck_to_head_full = _unit(head_p - sp_sh, upper_sp)
    neck_seg = _unit(neck_p - sp_sh, neck_to_head_full)
    neck_dir = _unit(0.35 * neck_seg + 0.65 * neck_to_head_full, upper_sp)

    # Validate AI ear-line only when confident & anatomically facing forward hemisphere
    l_ear, r_ear, nose = p[WB["l_ear"]], p[WB["r_ear"]], p[WB["nose"]]
    ear_vec = l_ear - r_ear
    ears_ok = (
        float(sc[WB["l_ear"]]) > 0.45
        and float(sc[WB["r_ear"]]) > 0.45
        and 0.08 <= float(np.linalg.norm(ear_vec)) <= 0.28
    )
    if ears_ok:
        ear_x = _unit(ear_vec, chest_x)
        if float(np.dot(ear_x, chest_x)) > 0.20:
            head_x_valid = ear_x
        else:
            head_x_valid = chest_x
    else:
        head_x_valid = chest_x

    B_neck = _make_basis_y_x(neck_dir, _unit(0.55 * chest_x + 0.45 * head_x_valid, chest_x))
    W_neck_raw = B_neck @ REST_BASES[BONE_INDEX["Neck"]].T
    # Clamp Neck relative to Spine2 cleanly to max 45 deg
    R_neck_loc = _clamp_rotation_angle(W[BONE_INDEX["Spine2"]].T @ W_neck_raw, 45.0)
    W[BONE_INDEX["Neck"]] = W[BONE_INDEX["Spine2"]] @ R_neck_loc
    B_neck = W[BONE_INDEX["Neck"]] @ REST_BASES[BONE_INDEX["Neck"]]

    # Head primary axis strictly from 3D Neck -> Head (stable upright rest, natural forward nod!)
    head_up = _unit(head_p - neck_p, B_neck[:, 1])
    if float(np.dot(head_up, B_neck[:, 1])) < 0.25:
        head_up = B_neck[:, 1]
    head_x_blend = _unit(0.60 * head_x_valid + 0.40 * B_neck[:, 0], B_neck[:, 0])
    # Refine yaw using nose/eyes relative to ears when clearly visible and forward-facing
    if ears_ok and float(sc[WB["nose"]]) > 0.45:
        eye_mid = 0.5 * (p[WB["l_eye"]] + p[WB["r_eye"]])
        face_fwd = (0.5 * eye_mid + 0.5 * nose) - 0.5 * (l_ear + r_ear)
        face_fwd_perp = face_fwd - np.dot(face_fwd, head_up) * head_up
        if float(np.linalg.norm(face_fwd_perp)) > 0.04:
            ff = _unit(face_fwd_perp, B_neck[:, 2])
            if float(np.dot(ff, B_neck[:, 2])) > 0.15:
                # Recompute orthogonal X from head_up x face_fwd (note: Y x Z = +X!)
                x_from_face = _unit(np.cross(head_up, ff), head_x_blend)
                if float(np.dot(x_from_face, head_x_blend)) > 0.4:
                    head_x_blend = _unit(0.5 * head_x_blend + 0.5 * x_from_face, head_x_blend)

    B_head = _make_basis_y_x(head_up, head_x_blend)
    W_head_raw = B_head @ REST_BASES[BONE_INDEX["Head"]].T
    # Clamp Head relative to Neck strictly to max 50 deg -> prevents 110-deg pitch or spinning!
    R_head_loc = _clamp_rotation_angle(W[BONE_INDEX["Neck"]].T @ W_head_raw, 50.0)
    W[BONE_INDEX["Head"]] = W[BONE_INDEX["Neck"]] @ R_head_loc

    # -----------------------------------------------------------------------
    # 3. Full 3D Clavicles + Arms + Parallel-Transport Forearms + Clean Fingers
    # -----------------------------------------------------------------------
    for side_i, (side, s_sign, sh_i, el_i, wr_i, h0) in enumerate([
        ("Left", 1.0, WB["l_shoulder"], WB["l_elbow"], WB["l_wrist"], WB["l_hand_start"]),
        ("Right", -1.0, WB["r_shoulder"], WB["r_elbow"], WB["r_wrist"], WB["r_hand_start"]),
    ]):
        sh_p, el_p, wr_p = p[sh_i], p[el_i], p[wr_i]
        ua_dir = _unit(el_p - sh_p, np.array([s_sign, 0.0, 0.0]))
        la_dir = _unit(wr_p - el_p, ua_dir)

        # 3a. Full 3D Clavicle (elevation + forward/back protraction, clamped to 26 deg!)
        clav_idx = BONE_INDEX[f"{side}Shoulder"]
        B_clav_rest_world = W[BONE_INDEX["Spine2"]] @ REST_BASES[clav_idx]
        clav_rest_dir = B_clav_rest_world[:, 1]
        clav_actual = _unit(sh_p - sp_sh, clav_rest_dir)
        clav_target = _unit(0.55 * clav_actual + 0.20 * ua_dir + 0.25 * clav_rest_dir, clav_rest_dir)
        R_clav_swing = _shortest_arc_rotation(clav_rest_dir, clav_target)
        B_clav_raw = R_clav_swing @ B_clav_rest_world
        W_clav_raw = B_clav_raw @ REST_BASES[clav_idx].T
        R_clav_loc = _clamp_rotation_angle(W[BONE_INDEX["Spine2"]].T @ W_clav_raw, 26.0)
        W[clav_idx] = W[BONE_INDEX["Spine2"]] @ R_clav_loc
        B_clav = W[clav_idx] @ REST_BASES[clav_idx]

        # 3b. UpperArm: Exact 3D parallel transport + bounded anatomical elbow-pole twist!
        ua_idx = BONE_INDEX[f"{side}UpperArm"]
        B_ua_ref_world = W[clav_idx] @ REST_BASES[ua_idx]
        B_ua_base = _shortest_arc_rotation(B_ua_ref_world[:, 1], ua_dir) @ B_ua_ref_world

        sin_bend = float(np.linalg.norm(np.cross(ua_dir, la_dir)))
        if sin_bend > 0.16:
            bend_in_plane = _unit(la_dir - np.dot(la_dir, ua_dir) * ua_dir, B_ua_base[:, 2])
            twist_ang = _signed_angle_around_axis(B_ua_base[:, 2], bend_in_plane, ua_dir)
            # Clamp anatomical shoulder internal/external roll to [-95, +95] deg
            twist_clamped = float(np.clip(twist_ang, np.deg2rad(-95.0), np.deg2rad(95.0)))
            w_bend = _smoothstep(0.16, 0.45, sin_bend)
            R_ua_twist = Rotation.from_rotvec((w_bend * twist_clamped) * ua_dir).as_matrix()
            B_ua = R_ua_twist @ B_ua_base
        else:
            B_ua = B_ua_base

        W[ua_idx] = B_ua @ REST_BASES[ua_idx].T

        # 3c. LowerArm: Exact zero-twist parallel transport + confidence-gated clamped pronation/supination!
        la_idx = BONE_INDEX[f"{side}LowerArm"]
        B_la_swing = _shortest_arc_rotation(ua_dir, la_dir) @ B_ua

        h_pts = p[h0 : h0 + 21]
        h_sc = sc[h0 : h0 + 21]
        hand_conf = float(np.mean(h_sc))
        hand_span = float(np.linalg.norm(h_pts[9] - h_pts[0]))
        hand_reliable = enable_fingers and hand_conf >= 0.65 and 0.045 <= hand_span <= 0.14

        if hand_reliable:
            palm_fwd = _unit(h_pts[5] - h_pts[17], B_la_swing[:, 2])
            raw_pro = _signed_angle_around_axis(B_la_swing[:, 2], palm_fwd, la_dir)
            # Forearm axial pronation/supination strictly bounded within [-65, +65] deg (zero 180-deg flips!)
            pro_ang = float(np.clip(raw_pro, np.deg2rad(-65.0), np.deg2rad(65.0)))
            w_pro = 0.65 * _smoothstep(0.65, 0.85, hand_conf)
            B_la = Rotation.from_rotvec((w_pro * pro_ang) * la_dir).as_matrix() @ B_la_swing
        else:
            B_la = B_la_swing

        W[la_idx] = B_la @ REST_BASES[la_idx].T

        # 3d. Hand: Parallel-transport from forearm, clamped within anatomical wrist range
        hand_idx = BONE_INDEX[f"{side}Hand"]
        if hand_reliable:
            hand_dir = _unit(h_pts[9] - h_pts[0], la_dir)
            B_hand_raw = _shortest_arc_rotation(la_dir, hand_dir) @ B_la
            W_hand_raw = B_hand_raw @ REST_BASES[hand_idx].T
            R_hand_loc = _clamp_rotation_angle(W[la_idx].T @ W_hand_raw, 50.0)
            W[hand_idx] = W[la_idx] @ R_hand_loc
        else:
            W[hand_idx] = W[la_idx]

        # 3e. Clean Anatomical 15 Finger Bones (Parent-local curls -> ZERO 178-deg thumb flips or spikes!)
        W_hand = W[hand_idx]
        f_names = ("Thumb", "Index", "Middle", "Ring", "Pinky")
        for f_i, fname in enumerate(f_names):
            parent_W = W_hand
            for seg_i in (1, 2, 3):
                bidx = BONE_INDEX[f"{side}{fname}{seg_i}"]
                curl = float(finger_curls[side_i, f_i, seg_i - 1]) if (enable_fingers and finger_curls is not None) else 0.0
                if abs(curl) < 1e-5:
                    W[bidx] = parent_W
                else:
                    if fname == "Thumb":
                        # Thumb curls inward toward palm cleanly around local Y & Z
                        R_f_loc = Rotation.from_euler(
                            "YZ", [s_sign * curl * 0.65, -s_sign * curl * 0.45], degrees=False
                        ).as_matrix()
                    else:
                        # Left fingers (+X) curl down (-Y) via -Z rotation; Right fingers (-X) via +Z rotation!
                        R_f_loc = Rotation.from_rotvec(np.array([0.0, 0.0, -s_sign * curl])).as_matrix()
                    W[bidx] = parent_W @ R_f_loc
                parent_W = W[bidx]

    # -----------------------------------------------------------------------
    # 4. Legs, Zero-Twist Shins, & Feet/Toes (Eliminates 180-deg Shin Twist!)
    # -----------------------------------------------------------------------
    for side, s_sign, hi, ki, ai, heeli, btoei, stoei in [
        ("Left", 1.0, WB["l_hip"], WB["l_knee"], WB["l_ankle"], WB["l_heel"], WB["l_big_toe"], WB["l_small_toe"]),
        ("Right", -1.0, WB["r_hip"], WB["r_knee"], WB["r_ankle"], WB["r_heel"], WB["r_big_toe"], WB["r_small_toe"]),
    ]:
        hp, kp, ap = p[hi], p[ki], p[ai]
        ul_dir = _unit(kp - hp, np.array([0.0, -1.0, 0.0]))
        ll_dir = _unit(ap - kp, ul_dir)

        # Stable forward knee pole anchored to pelvis_fwd (NEVER flips backward on straight legs!)
        leg_fwd = pelvis_fwd.copy()
        mid_ha = 0.5 * (hp + ap)
        knee_out = kp - mid_ha
        knee_perp = knee_out - np.dot(knee_out, ul_dir) * ul_dir
        kmag = float(np.linalg.norm(knee_perp))
        if kmag > 0.05:
            kp_u = knee_perp / kmag
            if float(np.dot(kp_u, pelvis_fwd)) > 0.25:
                w_k = 0.40 * _smoothstep(0.05, 0.16, kmag)
                leg_fwd = _unit((1.0 - w_k) * pelvis_fwd + w_k * kp_u, pelvis_fwd)

        ul_idx = BONE_INDEX[f"{side}UpperLeg"]
        ll_idx = BONE_INDEX[f"{side}LowerLeg"]
        B_ul = _make_basis_y_ref(ul_dir, leg_fwd)
        W[ul_idx] = B_ul @ REST_BASES[ul_idx].T

        # LowerLeg via EXACT zero-twist parallel transport from UpperLeg -> shin axial twist == 0.0 deg!
        B_ll = _shortest_arc_rotation(ul_dir, ll_dir) @ B_ul
        W[ll_idx] = B_ll @ REST_BASES[ll_idx].T

        # Foot & Toes (using Heel + BigToe + SmallToe when reliable, clamped anatomically!)
        foot_idx = BONE_INDEX[f"{side}Foot"]
        toe_idx = BONE_INDEX[f"{side}Toes"]
        heel_p, btoe_p, stoe_p = p[heeli], p[btoei], p[stoei]
        mid_toe = 0.5 * (btoe_p + stoe_p)
        foot_vec = mid_toe - heel_p
        foot_len = float(np.linalg.norm(foot_vec))
        foot_ok = (
            float(sc[heeli]) > 0.35
            and float(sc[btoei]) > 0.35
            and 0.07 <= foot_len <= 0.30
        )
        if foot_ok:
            foot_dir = _unit(foot_vec, B_ll[:, 2])
            # Prevent backward-flipped foot detections
            if float(np.dot(foot_dir, B_ll[:, 2])) < 0.0:
                foot_dir = B_ll[:, 2]
            lat_vec = (stoe_p - btoe_p) if s_sign > 0 else (btoe_p - stoe_p)
            if float(np.linalg.norm(lat_vec)) > 0.025:
                foot_up = _unit(np.cross(foot_dir, lat_vec), np.array([0.0, 1.0, 0.0]))
                if foot_up[1] < 0.35:
                    foot_up = np.array([0.0, 1.0, 0.0])
            else:
                foot_up = np.array([0.0, 1.0, 0.0])
            B_foot = _make_basis_y_ref(foot_dir, foot_up)
            W_foot_raw = B_foot @ REST_BASES[foot_idx].T
            R_foot_loc = _clamp_rotation_angle(W[ll_idx].T @ W_foot_raw, 55.0)
            W[foot_idx] = W[ll_idx] @ R_foot_loc

            toe_dir = _unit(np.array([foot_dir[0], max(-0.12, foot_dir[1] * 0.25), foot_dir[2]]), foot_dir)
            B_toe = _make_basis_y_ref(toe_dir, foot_up)
            W_toe_raw = B_toe @ REST_BASES[toe_idx].T
            R_toe_loc = _clamp_rotation_angle(W[foot_idx].T @ W_toe_raw, 30.0)
            W[toe_idx] = W[foot_idx] @ R_toe_loc
        else:
            W[foot_idx] = W[ll_idx]
            W[toe_idx] = W[ll_idx]

    return root_pos, W


def reconstruct_fk(
    root_positions: np.ndarray,
    local_quats: np.ndarray,
    bone_offsets: np.ndarray,
    bone_lengths: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Forward Kinematics reconstruction of all 52 bone heads & tails in Studio World Space."""
    n_frames = len(root_positions)
    n_bones = len(STUDIO_BONES)
    heads = np.zeros((n_frames, n_bones, 3), dtype=np.float32)
    tails = np.zeros((n_frames, n_bones, 3), dtype=np.float32)
    rest_dirs = np.array([b.rest_dir for b in STUDIO_BONES], dtype=np.float64) * bone_lengths[:, None]

    for t in range(n_frames):
        W_cur = np.zeros((n_bones, 3, 3), dtype=np.float64)
        for i in range(n_bones):
            q = local_quats[t, i]
            n = float(np.linalg.norm(q))
            R_loc = Rotation.from_quat(q / n if n > 1e-6 else [0, 0, 0, 1]).as_matrix()
            p = PARENT_INDICES[i]
            if p < 0:
                W_cur[i] = R_loc
                heads[t, i] = root_positions[t]
            else:
                W_cur[i] = W_cur[p] @ R_loc
                heads[t, i] = heads[t, p] + (W_cur[p] @ bone_offsets[i])
            tails[t, i] = heads[t, i] + (W_cur[i] @ rest_dirs[i])
    return heads, tails


def kinect_25_to_pseudo_133(k25_world: np.ndarray) -> np.ndarray:
    """Convert Kinect native 25-joint World skeleton into a 133-keypoint array."""
    p = np.zeros((133, 3), dtype=np.float64)
    p[WB["nose"]] = k25_world[3] + np.array([0.0, 0.0, 0.08])
    p[WB["l_ear"]] = k25_world[3] + np.array([0.07, 0.0, 0.0])
    p[WB["r_ear"]] = k25_world[3] + np.array([-0.07, 0.0, 0.0])
    p[WB["l_eye"]] = k25_world[3] + np.array([0.03, 0.02, 0.06])
    p[WB["r_eye"]] = k25_world[3] + np.array([-0.03, 0.02, 0.06])
    for wb_i, kin_i in WB_TO_KINECT_ANCHORS:
        p[wb_i] = k25_world[kin_i]
    for ank_k, foot_k, heel_w, btoe_w, stoe_w, s_sign in [
        (14, 15, WB["l_heel"], WB["l_big_toe"], WB["l_small_toe"], 1.0),
        (18, 19, WB["r_heel"], WB["r_big_toe"], WB["r_small_toe"], -1.0),
    ]:
        p[heel_w] = k25_world[ank_k] + np.array([0.0, -0.05, -0.03])
        p[btoe_w] = k25_world[foot_k] + np.array([-0.025 * s_sign, -0.02, 0.03])
        p[stoe_w] = k25_world[foot_k] + np.array([0.025 * s_sign, -0.02, 0.01])
    return p


def _clamp_axial_twist(R_loc: np.ndarray, axis: np.ndarray, max_twist_deg: float) -> np.ndarray:
    """Swing-twist decomposition keeping 100% of swing while clamping twist around axis to +-max_twist_deg."""
    u = _unit(axis, np.array([0.0, 1.0, 0.0]))
    q = Rotation.from_matrix(R_loc).as_quat()  # xyzw
    proj = float(np.dot(q[:3], u)) * u
    qt = np.array([proj[0], proj[1], proj[2], q[3]], dtype=np.float64)
    n = float(np.linalg.norm(qt))
    if n < 1e-8:
        return R_loc
    qt /= n
    ang = 2.0 * float(np.arctan2(float(np.dot(qt[:3], u)), float(qt[3])))
    # Wrap to [-pi, pi]
    ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
    lim = float(np.deg2rad(max_twist_deg))
    if abs(ang) <= lim:
        return R_loc
    clamped = float(np.clip(ang, -lim, lim))
    R_twist = Rotation.from_rotvec(ang * u).as_matrix()
    R_swing = R_loc @ R_twist.T
    R_twist_new = Rotation.from_rotvec(clamped * u).as_matrix()
    return R_swing @ R_twist_new


def _build_finger_local_rot(side_sign: float, fname: str, curl: float, splay: float = 0.0) -> np.ndarray:
    """Anatomical parent-local finger rotation matrix (zero twist, zero 180-deg flip)."""
    if abs(curl) < 1e-5 and abs(splay) < 1e-5:
        return np.eye(3, dtype=np.float64)
    if fname == "Thumb":
        return Rotation.from_euler("YZ", [side_sign * curl * 0.65, -side_sign * curl * 0.45], degrees=False).as_matrix()
    R_curl = Rotation.from_rotvec(np.array([0.0, 0.0, -side_sign * curl])).as_matrix()
    if abs(splay) > 1e-5:
        R_sp = Rotation.from_rotvec(np.array([0.0, side_sign * splay, 0.0])).as_matrix()
        return R_sp @ R_curl
    return R_curl


# ---------------------------------------------------------------------------
# GVHMR (Temporal SMPL Transformer) + Kinect v2 Depth + 1080p Hand/Face Hybrid Solver
# ---------------------------------------------------------------------------
def _calibrate_skeleton_from_kinect(k_world: np.ndarray, k_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Calibrate rigid actor bone lengths & T-pose offsets directly from tracked Kinect v2 metric 3D joints."""
    lengths = np.array([b.default_length for b in STUDIO_BONES], dtype=np.float64)

    def med_k(i_a: int, i_b: int, lo: float, hi: float) -> float:
        ok = (k_state[:, i_a] >= 1) & (k_state[:, i_b] >= 1)
        if not np.any(ok):
            return 0.5 * (lo + hi)
        d = np.linalg.norm(k_world[ok, i_a] - k_world[ok, i_b], axis=-1)
        valid = d[np.isfinite(d) & (d > 0.02)]
        return float(np.clip(np.median(valid), lo, hi)) if len(valid) else 0.5 * (lo + hi)

    torso_len = med_k(0, 20, 0.40, 0.72)
    neck_len = med_k(20, 2, 0.07, 0.16)
    head_len = med_k(2, 3, 0.12, 0.24)
    hip_half_w = 0.5 * med_k(12, 16, 0.14, 0.34)
    sh_half_w = 0.5 * med_k(4, 8, 0.26, 0.52)
    u_arm = 0.5 * (med_k(4, 5, 0.20, 0.40) + med_k(8, 9, 0.20, 0.40))
    l_arm = 0.5 * (med_k(5, 6, 0.18, 0.36) + med_k(9, 10, 0.18, 0.36))
    u_leg = 0.5 * (med_k(12, 13, 0.30, 0.56) + med_k(16, 17, 0.30, 0.56))
    l_leg = 0.5 * (med_k(13, 14, 0.28, 0.54) + med_k(17, 18, 0.28, 0.54))
    foot_l = 0.5 * (med_k(14, 15, 0.10, 0.24) + med_k(18, 19, 0.10, 0.24))

    clav_len = max(0.08, sh_half_w - 0.04)
    lengths[BONE_INDEX["Hips"]] = torso_len * 0.20
    lengths[BONE_INDEX["Spine"]] = torso_len * 0.26
    lengths[BONE_INDEX["Spine1"]] = torso_len * 0.27
    lengths[BONE_INDEX["Spine2"]] = torso_len * 0.27
    lengths[BONE_INDEX["Neck"]] = neck_len
    lengths[BONE_INDEX["Head"]] = head_len
    lengths[BONE_INDEX["LeftShoulder"]] = clav_len
    lengths[BONE_INDEX["RightShoulder"]] = clav_len
    lengths[BONE_INDEX["LeftUpperArm"]] = u_arm
    lengths[BONE_INDEX["RightUpperArm"]] = u_arm
    lengths[BONE_INDEX["LeftLowerArm"]] = l_arm
    lengths[BONE_INDEX["RightLowerArm"]] = l_arm
    lengths[BONE_INDEX["LeftUpperLeg"]] = u_leg
    lengths[BONE_INDEX["RightUpperLeg"]] = u_leg
    lengths[BONE_INDEX["LeftLowerLeg"]] = l_leg
    lengths[BONE_INDEX["RightLowerLeg"]] = l_leg
    lengths[BONE_INDEX["LeftFoot"]] = foot_l * 0.78
    lengths[BONE_INDEX["RightFoot"]] = foot_l * 0.78
    lengths[BONE_INDEX["LeftToes"]] = foot_l * 0.38
    lengths[BONE_INDEX["RightToes"]] = foot_l * 0.38

    offsets = np.array([b.rest_offset for b in STUDIO_BONES], dtype=np.float64)
    offsets[BONE_INDEX["Hips"]] = np.zeros(3)
    offsets[BONE_INDEX["Spine"]] = [0.0, lengths[BONE_INDEX["Hips"]], 0.0]
    offsets[BONE_INDEX["Spine1"]] = [0.0, lengths[BONE_INDEX["Spine"]], 0.0]
    offsets[BONE_INDEX["Spine2"]] = [0.0, lengths[BONE_INDEX["Spine1"]], 0.0]
    offsets[BONE_INDEX["Neck"]] = [0.0, lengths[BONE_INDEX["Spine2"]], 0.0]
    offsets[BONE_INDEX["Head"]] = [0.0, lengths[BONE_INDEX["Neck"]], 0.0]

    sp2_h = lengths[BONE_INDEX["Spine2"]] * 0.78
    offsets[BONE_INDEX["LeftShoulder"]] = [0.04, sp2_h, 0.0]
    offsets[BONE_INDEX["LeftUpperArm"]] = [clav_len, 0.0, 0.0]
    offsets[BONE_INDEX["LeftLowerArm"]] = [u_arm, 0.0, 0.0]
    offsets[BONE_INDEX["LeftHand"]] = [l_arm, 0.0, 0.0]
    offsets[BONE_INDEX["RightShoulder"]] = [-0.04, sp2_h, 0.0]
    offsets[BONE_INDEX["RightUpperArm"]] = [-clav_len, 0.0, 0.0]
    offsets[BONE_INDEX["RightLowerArm"]] = [-u_arm, 0.0, 0.0]
    offsets[BONE_INDEX["RightHand"]] = [-l_arm, 0.0, 0.0]

    offsets[BONE_INDEX["LeftUpperLeg"]] = [hip_half_w, -0.04, 0.0]
    offsets[BONE_INDEX["LeftLowerLeg"]] = [0.0, -u_leg, 0.0]
    offsets[BONE_INDEX["LeftFoot"]] = [0.0, -l_leg, 0.0]
    offsets[BONE_INDEX["LeftToes"]] = [0.0, -0.04, lengths[BONE_INDEX["LeftFoot"]]]
    offsets[BONE_INDEX["RightUpperLeg"]] = [-hip_half_w, -0.04, 0.0]
    offsets[BONE_INDEX["RightLowerLeg"]] = [0.0, -u_leg, 0.0]
    offsets[BONE_INDEX["RightFoot"]] = [0.0, -l_leg, 0.0]
    offsets[BONE_INDEX["RightToes"]] = [0.0, -0.04, lengths[BONE_INDEX["RightFoot"]]]
    return lengths, offsets


def resample_solved_to_fps(
    solved: Dict[str, np.ndarray],
    target_fps: float,
    src_frame_count: int,
) -> Dict[str, np.ndarray]:
    """Smoothly resample a solved take to target_fps (e.g. 15->30 or 30->60 FPS) via CubicSpline + Quaternion Slerp."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Slerp

    src_fps = float(solved["fps"])
    n_src = int(len(solved["root_positions"]))
    if target_fps <= 1.0 or n_src < 4 or abs(target_fps - src_fps) < 0.5:
        out = dict(solved)
        out["source_frame_map"] = np.arange(src_frame_count, dtype=np.int32)
        return out

    duration = (n_src - 1) / max(src_fps, 1.0)
    n_dst = max(2, int(round(duration * target_fps)) + 1)
    t_src = np.linspace(0.0, duration, n_src)
    t_dst = np.linspace(0.0, duration, n_dst)

    # 1. CubicSpline root trajectory
    cs_root = CubicSpline(t_src, solved["root_positions"].astype(np.float64), axis=0, bc_type="natural")
    root_dst = cs_root(t_dst)

    # 2. Exact SLERP for all 52 bone quaternions with hemisphere continuity
    q_src = solved["local_quats"].astype(np.float64)
    n_bones = q_src.shape[1]
    q_dst = np.zeros((n_dst, n_bones, 4), dtype=np.float64)
    for b in range(n_bones):
        slerp = Slerp(t_src, Rotation.from_quat(q_src[:, b]))
        qb = slerp(t_dst).as_quat()
        for k in range(1, n_dst):
            if float(np.dot(qb[k], qb[k - 1])) < 0.0:
                qb[k] = -qb[k]
        q_dst[:, b] = qb

    # 3. Linear interpolation for auxiliary channels
    def _interp_arr(arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(n_src, -1).astype(np.float64)
        res = np.empty((n_dst, flat.shape[1]), dtype=np.float64)
        for c in range(flat.shape[1]):
            res[:, c] = np.interp(t_dst, t_src, flat[:, c])
        return res.reshape((n_dst,) + arr.shape[1:])

    fc_dst = _interp_arr(solved["foot_contacts"]).astype(np.float32)
    face_dst = np.clip(_interp_arr(solved["face_blendshapes"]), 0.0, 1.0).astype(np.float32)
    face_val_dst = (_interp_arr(solved["face_valid"].astype(np.float32)) > 0.5).astype(bool)
    wb2_dst = _interp_arr(solved["wb_2d"]).astype(np.float32)
    wbs_dst = _interp_arr(solved["wb_scores"]).astype(np.float32)

    # 4. Recompute exact 1:1 FK for resampled frames
    bone_offsets = solved["bone_offsets"].astype(np.float64)
    bone_lengths = solved["bone_lengths"].astype(np.float64)
    fk_h, fk_t = reconstruct_fk(root_dst, q_dst, bone_offsets, bone_lengths)

    # Map raw video frame index -> nearest resampled solved frame index for Review playback
    src_map = np.clip(np.rint(np.linspace(0, n_dst - 1, max(1, src_frame_count))).astype(np.int32), 0, n_dst - 1)

    out = dict(solved)
    out.update({
        "fps": np.array(target_fps, dtype=np.float32),
        "source_fps": np.array(src_fps, dtype=np.float32),
        "source_frame_map": src_map,
        "root_positions": root_dst.astype(np.float32),
        "local_quats": q_dst.astype(np.float32),
        "joint_world_positions": fk_h.astype(np.float32),
        "joint_world_tails": fk_t.astype(np.float32),
        "foot_contacts": fc_dst,
        "wb_2d": wb2_dst,
        "wb_scores": wbs_dst,
        "face_blendshapes": face_dst,
        "face_valid": face_val_dst,
    })
    return out


def apply_zero_penetration_foot_ik(
    root_positions: np.ndarray,
    local_quats: np.ndarray,
    bone_offsets: np.ndarray,
    bone_lengths: np.ndarray,
    fps: float,
    neural_fc: Optional[np.ndarray] = None,
    enable_foot_lock: bool = True,
    ground_snap: bool = True,
    foot_height_thresh: float = 0.11,
    foot_speed_thresh: float = 0.32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-penetration floor solver + reach-safe 2-bone leg IK + ankle floor leveling + anti-snap polish.

    Can be run both at the end of GPU solving AND standalone (<0.3s CPU) on any existing solved.npz!
    Returns: (root_positions, local_quats, fk_heads, fk_tails, foot_contacts)
    """
    rp = np.asarray(root_positions, dtype=np.float64).copy()
    lq = np.asarray(local_quats, dtype=np.float64).copy()
    bo = np.asarray(bone_offsets, dtype=np.float64)
    bl = np.asarray(bone_lengths, dtype=np.float64)
    n_frames = len(rp)
    foot_contacts = np.zeros((n_frames, 2), dtype=np.float32)
    if n_frames == 0:
        fh, ft = reconstruct_fk(rp, lq, bo, bl)
        return rp, lq, fh, ft, foot_contacts

    l_ft, r_ft = BONE_INDEX["LeftFoot"], BONE_INDEX["RightFoot"]
    l_to, r_to = BONE_INDEX["LeftToes"], BONE_INDEX["RightToes"]
    rest_dirs = np.array([b.rest_dir for b in STUDIO_BONES], dtype=np.float64)

    def _sole_heights(fh: np.ndarray, ft: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        l_y = np.minimum.reduce([fh[:, l_ft, 1] - 0.055, ft[:, l_ft, 1], ft[:, l_to, 1]])
        r_y = np.minimum.reduce([fh[:, r_ft, 1] - 0.055, ft[:, r_ft, 1], ft[:, r_to, 1]])
        return l_y, r_y

    fk_heads, fk_tails = reconstruct_fk(rp, lq, bo, bl)

    # 1. Global ground alignment (5th percentile lowest sole -> Y = 0)
    if ground_snap and n_frames >= 3:
        ly, ry = _sole_heights(fk_heads, fk_tails)
        y_corr = float(np.percentile(np.minimum(ly, ry), 5))
        if abs(y_corr) < 0.45:
            rp[:, 1] -= y_corr
            fk_heads[:, :, 1] -= y_corr
            fk_tails[:, :, 1] -= y_corr

        # Smooth per-frame floor-clearance lift so NO foot ever dips underground!
        ly, ry = _sole_heights(fk_heads, fk_tails)
        min_sole = np.minimum(ly, ry)
        raw_lift = np.maximum(0.0, -min_sole)
        if np.any(raw_lift > 0.002):
            lift_sm = smooth_tracks_zero_phase(raw_lift[:, None], min(9, n_frames | 1), polyorder=2)[:, 0] if n_frames >= 5 else raw_lift
            lift = np.maximum(raw_lift, np.clip(lift_sm, 0.0, 0.35))
            rp[:, 1] += lift
            fk_heads[:, :, 1] += lift[:, None]
            fk_tails[:, :, 1] += lift[:, None]

    # 2. Hybrid Neural + Floor Contact Detection + Reach-Safe 2-Bone Leg IK + Ankle Leveling
    if enable_foot_lock and n_frames >= 5:
        dt = 1.0 / max(fps, 1.0)
        ly, ry = _sole_heights(fk_heads, fk_tails)
        sole_pair = (ly, ry)

        for side_i, side in ((0, "Left"), (1, "Right")):
            ul_i = BONE_INDEX[f"{side}UpperLeg"]
            ll_i = BONE_INDEX[f"{side}LowerLeg"]
            ft_i = BONE_INDEX[f"{side}Foot"]

            ank = fk_heads[:, ft_i].astype(np.float64)
            sole_y = sole_pair[side_i]
            vel = np.zeros(n_frames, dtype=np.float64)
            vel[1:] = np.linalg.norm(ank[1:, [0, 2]] - ank[:-1, [0, 2]], axis=-1) / dt
            vel[0] = vel[1]

            if neural_fc is not None and len(neural_fc) == n_frames:
                contact = (sole_y < foot_height_thresh) & (
                    (neural_fc[:, side_i] > 0.55) | (vel < foot_speed_thresh)
                )
            else:
                contact = (sole_y < foot_height_thresh) & (vel < foot_speed_thresh)

            # Morphological hysteresis: bridge <= 3-frame micro-gaps, drop < 4-frame spikes
            for _ in range(2):
                for t in range(1, n_frames - 1):
                    if contact[t - 1] and contact[t + 1]:
                        contact[t] = True
            for t in range(1, n_frames - 1):
                if (not contact[t - 1]) and (not contact[t + 1]):
                    contact[t] = False

            target_ank = ank.copy()
            blend_w = np.zeros(n_frames, dtype=np.float64)
            t = 0
            while t < n_frames:
                if not contact[t]:
                    t += 1
                    continue
                t0 = t
                while t < n_frames and contact[t]:
                    t += 1
                t1 = t
                if (t1 - t0) < 4:
                    continue
                anchor_xz = np.median(ank[t0:t1, [0, 2]], axis=0)
                anchor_y = max(0.062, float(np.percentile(ank[t0:t1, 1], 25)))
                ramp_len = min(5.0, max(2.0, (t1 - t0) * 0.25))
                for k in range(t0, t1):
                    ramp = min(1.0, (k - t0 + 1) / ramp_len, (t1 - k) / ramp_len)
                    w = 0.5 - 0.5 * np.cos(np.pi * ramp)
                    target_ank[k, 0] = (1.0 - w) * ank[k, 0] + w * anchor_xz[0]
                    target_ank[k, 2] = (1.0 - w) * ank[k, 2] + w * anchor_xz[1]
                    target_ank[k, 1] = max(0.058, (1.0 - w) * ank[k, 1] + w * anchor_y)
                    blend_w[k] = w

            foot_contacts[:, side_i] = blend_w.astype(np.float32)

            # Reach-safe 2-bone analytical leg IK + Ankle floor leveling
            l_upper = float(bl[ul_i])
            l_lower = float(bl[ll_i])
            max_reach = 0.985 * (l_upper + l_lower)
            for k in range(n_frames):
                if blend_w[k] <= 0.02:
                    continue
                hip_p = fk_heads[k, ul_i].astype(np.float64)
                knee_p = fk_heads[k, ll_i].astype(np.float64)
                # Prevent knee hyperextension snaps when pelvis leans past leg reach
                tgt = target_ank[k].copy()
                v_ht = tgt - hip_p
                dist_ht = float(np.linalg.norm(v_ht))
                if dist_ht > max_reach and dist_ht > 1e-5:
                    tgt = hip_p + v_ht * (max_reach / dist_ht)
                    tgt[1] = max(0.058, tgt[1])

                R_hips = Rotation.from_quat(lq[k, BONE_INDEX["Hips"]]).as_matrix()
                pelvis_fwd = R_hips[:, 2]
                new_knee, new_ank = solve_two_bone_ik(hip_p, knee_p, tgt, l_upper, l_lower, pelvis_fwd)

                W_ul = R_hips @ Rotation.from_quat(lq[k, ul_i]).as_matrix()
                W_ll = W_ul @ Rotation.from_quat(lq[k, ll_i]).as_matrix()
                W_ft = W_ll @ Rotation.from_quat(lq[k, ft_i]).as_matrix()

                old_ul_dir = _unit(W_ul @ rest_dirs[ul_i], np.array([0.0, -1.0, 0.0]))
                new_ul_dir = _unit(new_knee - hip_p, old_ul_dir)
                new_ll_dir = _unit(new_ank - new_knee, new_ul_dir)

                W_ul_new = _shortest_arc_rotation(old_ul_dir, new_ul_dir) @ W_ul
                W_ll_new = _shortest_arc_rotation(new_ul_dir, new_ll_dir) @ W_ul_new

                # Level planted foot flat onto floor plane Y=0 so toes never dip underground!
                f_cur = _unit(W_ft @ rest_dirs[ft_i], pelvis_fwd)
                f_flat = np.array([f_cur[0], 0.0, f_cur[2]], dtype=np.float64)
                if float(np.linalg.norm(f_flat)) > 0.15:
                    f_flat = f_flat / float(np.linalg.norm(f_flat))
                    R_lvl = _shortest_arc_rotation(f_cur, f_flat)
                    rv_lvl = Rotation.from_matrix(R_lvl).as_rotvec() * float(blend_w[k])
                    W_ft_new = Rotation.from_rotvec(rv_lvl).as_matrix() @ W_ft
                else:
                    W_ft_new = W_ft

                for b_idx, R_loc in (
                    (ul_i, R_hips.T @ W_ul_new),
                    (ll_i, W_ul_new.T @ W_ll_new),
                    (ft_i, W_ll_new.T @ W_ft_new),
                ):
                    q_b = Rotation.from_matrix(R_loc).as_quat()
                    if k > 0 and float(np.dot(q_b, lq[k - 1, b_idx])) < 0.0:
                        q_b = -q_b
                    lq[k, b_idx] = q_b

        # Gentle post-IK smoothing on leg bones eliminates any contact-edge knee snap
        if n_frames >= 7:
            for side in ("Left", "Right"):
                for part in ("UpperLeg", "LowerLeg", "Foot"):
                    bi = BONE_INDEX[f"{side}{part}"]
                    q_s = smooth_tracks_zero_phase(lq[:, bi], 5, polyorder=2)
                    q_s /= np.maximum(np.linalg.norm(q_s, axis=-1, keepdims=True), 1e-8)
                    for k in range(1, n_frames):
                        if float(np.dot(q_s[k], q_s[k - 1])) < 0.0:
                            q_s[k] = -q_s[k]
                    lq[:, bi] = q_s

        # Contact-aware root-height stabilization
        grounded = np.maximum(foot_contacts[:, 0], foot_contacts[:, 1])
        if n_frames >= 9 and np.any(grounded > 0.4):
            y_sm = smooth_tracks_zero_phase(rp[:, 1:2], min(11, n_frames | 1), polyorder=2)[:, 0]
            blend_y = np.clip(grounded * 0.65, 0.0, 0.65)
            rp[:, 1] = (1.0 - blend_y) * rp[:, 1] + blend_y * y_sm

    # 3. Final FK + strict zero-penetration micro-lift guarantee (min sole >= -0.002 m!)
    fk_heads, fk_tails = reconstruct_fk(rp, lq, bo, bl)
    if ground_snap and n_frames >= 2:
        ly, ry = _sole_heights(fk_heads, fk_tails)
        pen = np.maximum(0.0, -np.minimum(ly, ry))
        if float(pen.max()) > 0.001:
            rp[:, 1] += pen
            fk_heads[:, :, 1] += pen[:, None]
            fk_tails[:, :, 1] += pen[:, None]

    return rp, lq, fk_heads, fk_tails, foot_contacts


def solve_take_gvhmr_hybrid(
    take_dir: Path,
    ai_engine: Optional[WholeBodyAIEngine],
    settings: SolverSettings,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Hybrid v2 Solver: GVHMR Temporal SMPL Transformer + Kinect v2 Metric Depth & Floor + 1080p Hand & Face AI."""
    from app.gvhmr_engine import GVHMREngine, SMPL22_TO_STUDIO
    from app.hand_engine import HighResHandEngine, smooth_hand_sequences

    project_root = Path(__file__).resolve().parent.parent
    reader = TakeReader(take_dir)
    hand_engine: Optional[HighResHandEngine] = None
    try:
        n_frames = reader.frame_count
        if n_frames == 0:
            raise ValueError("Take has 0 frames.")

        kd = reader.kinect_data
        calib = reader.calibration
        fps = reader.fps

        # 0. Auto-heal un-mirrored Kinect v2 calibration
        need_refit = (
            calib is None
            or "color_mirrored" not in calib
            or float(calib.get("fit_rms_px", [99.0])[0]) > 5.0
        )
        if need_refit:
            dt_existing = calib["depth_table"] if (calib is not None and "depth_table" in calib) else None
            repaired = fit_calibration_from_kinect_joints(kd, depth_table=dt_existing)
            if repaired is not None and float(repaired["fit_rms_px"][0]) < 5.0:
                calib = repaired
                np.savez(take_dir / "calibration.npz", **calib)
                reader.calibration = calib
                reader.meta["has_calibration"] = True
                reader.save_meta()

        color_mirrored = bool(calib["color_mirrored"][0]) if (calib is not None and "color_mirrored" in calib) else True

        # 1. Floor plane alignment from Kinect FloorClipPlane
        has_fl = kd["has_floor"]
        med_floor = np.median(kd["floor_planes"][has_fl], axis=0) if np.any(has_fl) else None
        R_c2w, fw_m = compute_floor_transform(med_floor)

        if calib is not None and float(calib.get("fit_rms_px", [99.0])[0]) < 10.0:
            R_d2c, _ = cv2.Rodrigues(calib["rvec_d2c"].astype(np.float64))
        else:
            R_d2c = np.eye(3, dtype=np.float64)

        # Determine solve frame range (Trim-Only Solve saves 30-50% GPU time by skipping walk-in/walk-out!)
        f_start, f_end = 0, n_frames - 1
        if settings.solve_trim_only:
            t_in = int(reader.meta.get("trim_in", 0))
            t_out = int(reader.meta.get("trim_out", n_frames - 1))
            if 0 <= t_in < t_out < n_frames and (t_out - t_in + 1) >= 5:
                f_start, f_end = t_in, t_out
        n_solve = f_end - f_start + 1

        # 2. Run GVHMR (ViTPose-H + HMR2 ViT-H + Temporal SMPL RoPE Transformer) on RTX CUDA!
        gvhmr = GVHMREngine(project_root)
        g_out = gvhmr.infer_take(
            reader=reader,
            calib=calib,
            color_mirrored=color_mirrored,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            frame_range=(f_start, f_end) if settings.solve_trim_only else None,
        )
        if g_out is None:
            return None

        # Pad GVHMR outputs cleanly to full take length if Trim-Only Solve was enabled
        if n_solve < n_frames:
            def _pad_seq(arr: np.ndarray) -> np.ndarray:
                full = np.empty((n_frames,) + arr.shape[1:], dtype=arr.dtype)
                full[:f_start] = arr[0]
                full[f_start : f_end + 1] = arr
                full[f_end + 1 :] = arr[-1]
                return full
            g_out.body_pose_aa = _pad_seq(g_out.body_pose_aa)
            g_out.global_orient_c_aa = _pad_seq(g_out.global_orient_c_aa)
            g_out.global_orient_gv_aa = _pad_seq(g_out.global_orient_gv_aa)
            g_out.static_conf = _pad_seq(g_out.static_conf)
            g_out.kp2d_std = _pad_seq(g_out.kp2d_std)
            g_out.bbx_xys = _pad_seq(g_out.bbx_xys)
            g_out.betas = _pad_seq(g_out.betas)

        # 3. Transform Kinect 25-joint metric 3D skeleton to Floor-Aligned World Space
        k_j3d_raw = kd["kinect_joints_3d"].astype(np.float64)
        k_state = kd["kinect_joints_state"]
        k_valid = (k_state >= 1) & (k_j3d_raw[..., 2] > 0.35)
        k_cam_interp = interpolate_low_conf_tracks(k_j3d_raw, k_valid)
        k_world_raw = cam_to_world(k_cam_interp, R_c2w, fw_m, np.zeros(2))

        # Horizontal origin = first valid Kinect pelvis XZ
        hips_k_seq = 0.5 * (k_world_raw[:, 12] + k_world_raw[:, 16])
        valid_f = np.any(k_valid, axis=1)
        if np.any(valid_f):
            f0 = int(np.argmax(valid_f))
            origin_xz = np.array([hips_k_seq[f0, 0], hips_k_seq[f0, 2]], dtype=np.float64)
        else:
            origin_xz = np.zeros(2, dtype=np.float64)
        k_world = k_world_raw.copy()
        k_world[..., 0] -= origin_xz[0]
        k_world[..., 2] -= origin_xz[1]
        k_world = smooth_tracks_zero_phase(k_world, settings.smoothing_window)

        # Calibrate exact actor bone lengths & T-pose offsets from Kinect metric 3D
        bone_lengths, bone_offsets = _calibrate_skeleton_from_kinect(k_world, k_state)

        # True metric world root trajectory from Kinect v2 pelvis (zero monocular scale/depth drift!)
        root_positions = 0.5 * (k_world[:, 12] + k_world[:, 16])
        if not np.any(valid_f):
            root_positions[:] = [0.0, 0.94, 0.0]

        # 4. Assemble exact 22-bone SMPL world & local rotations grounded to Kinect FloorClipPlane!
        # Exact transform: OpenCV cam -> Kinect cam is Rz(pi) = diag(-1, -1, +1) -> Floor World via R_c2w
        Rz_pi = np.diag([-1.0, -1.0, 1.0])
        R_cv_to_world = R_c2w @ Rz_pi @ R_d2c.T  # det = +1, un-tilts camera pitch onto real floor!

        n_bones = len(STUDIO_BONES)
        local_mats = np.broadcast_to(np.eye(3, dtype=np.float64), (n_frames, n_bones, 3, 3)).copy()

        for t in range(n_frames):
            R_root_cv = Rotation.from_rotvec(g_out.global_orient_c_aa[t]).as_matrix()
            local_mats[t, BONE_INDEX["Hips"]] = R_cv_to_world @ R_root_cv
            for smpl_idx in range(1, 22):
                bname = SMPL22_TO_STUDIO[smpl_idx]
                bidx = BONE_INDEX[bname]
                R_loc = Rotation.from_rotvec(g_out.body_pose_aa[t, smpl_idx - 1]).as_matrix()
                # Biomechanical twist guards (keeps GVHMR organic while preventing any outlier shin/forearm flip)
                if bname in ("LeftLowerLeg", "RightLowerLeg"):
                    R_loc = _clamp_axial_twist(R_loc, np.array([0.0, -1.0, 0.0]), 12.0)
                elif bname == "LeftLowerArm":
                    R_loc = _clamp_axial_twist(R_loc, np.array([1.0, 0.0, 0.0]), 75.0)
                elif bname == "RightLowerArm":
                    R_loc = _clamp_axial_twist(R_loc, np.array([-1.0, 0.0, 0.0]), 75.0)
                elif bname == "Head":
                    R_loc = _clamp_rotation_angle(R_loc, 55.0)
                local_mats[t, bidx] = R_loc

        # 5. FULL-BODY HYBRID KINECT v2 3D DEPTH LIMB REFINEMENT (Arms + Legs)!
        # Pulls reaching arms AND crouching/lunging legs cleanly onto Kinect's true metric 3D ToF depth
        # while preserving 100% of GVHMR's AMASS-trained shoulder roll, forearm twist, spine, & occlusion handling!
        w_d = float(np.clip(settings.depth_fusion_weight, 0.0, 1.0))
        if w_d > 0.01 and np.any(valid_f):
            alpha_arm = w_d * 0.55
            alpha_leg = (w_d * 0.42) if settings.refine_legs_with_depth else 0.0
            arm_specs = [
                ("LeftUpperArm",  "LeftLowerArm",  4, 5, 6),
                ("RightUpperArm", "RightLowerArm", 8, 9, 10),
            ]
            leg_specs = [
                ("LeftUpperLeg",  "LeftLowerLeg",  12, 13, 14),
                ("RightUpperLeg", "RightLowerLeg", 16, 17, 18),
            ]
            rest_dirs = np.array([b.rest_dir for b in STUDIO_BONES], dtype=np.float64)

            for t in range(n_frames):
                # Compute world rotation matrices W[b] for this frame
                W = np.zeros((n_bones, 3, 3), dtype=np.float64)
                for b in range(n_bones):
                    pi = PARENT_INDICES[b]
                    W[b] = local_mats[t, b] if pi < 0 else (W[pi] @ local_mats[t, b])

                for ua_name, la_name, k_sh, k_el, k_wr in arm_specs:
                    ua_i, la_i = BONE_INDEX[ua_name], BONE_INDEX[la_name]
                    ua_p = PARENT_INDICES[ua_i]

                    # Refine UpperArm toward Kinect tracked Shoulder->Elbow vector
                    if k_state[t, k_sh] == 2 and k_state[t, k_el] == 2:
                        kv = k_world[t, k_el] - k_world[t, k_sh]
                        klen = float(np.linalg.norm(kv))
                        cal_l = float(bone_lengths[ua_i])
                        if 0.60 * cal_l <= klen <= 1.45 * cal_l:
                            d_kin = kv / klen
                            d_gvh = _unit(W[ua_i] @ rest_dirs[ua_i], d_kin)
                            ang = float(np.arccos(np.clip(np.dot(d_gvh, d_kin), -1.0, 1.0)))
                            if ang < np.deg2rad(65.0):
                                R_full = _shortest_arc_rotation(d_gvh, d_kin)
                                rv = Rotation.from_matrix(R_full).as_rotvec() * alpha_arm
                                R_step = Rotation.from_rotvec(rv).as_matrix()
                                W[ua_i] = R_step @ W[ua_i]
                                local_mats[t, ua_i] = W[ua_p].T @ W[ua_i]
                                W[la_i] = W[ua_i] @ local_mats[t, la_i]

                    # Refine LowerArm toward Kinect tracked Elbow->Wrist vector
                    if k_state[t, k_el] == 2 and k_state[t, k_wr] == 2:
                        kv = k_world[t, k_wr] - k_world[t, k_el]
                        klen = float(np.linalg.norm(kv))
                        cal_l = float(bone_lengths[la_i])
                        if 0.60 * cal_l <= klen <= 1.45 * cal_l:
                            d_kin = kv / klen
                            d_gvh = _unit(W[la_i] @ rest_dirs[la_i], d_kin)
                            ang = float(np.arccos(np.clip(np.dot(d_gvh, d_kin), -1.0, 1.0)))
                            if ang < np.deg2rad(65.0):
                                R_full = _shortest_arc_rotation(d_gvh, d_kin)
                                rv = Rotation.from_matrix(R_full).as_rotvec() * alpha_arm
                                R_step = Rotation.from_rotvec(rv).as_matrix()
                                W[la_i] = R_step @ W[la_i]
                                R_la_new = W[ua_i].T @ W[la_i]
                                R_la_new = _clamp_axial_twist(R_la_new, rest_dirs[la_i], 75.0)
                                local_mats[t, la_i] = R_la_new

                # Full-body Kinect 3D Leg Depth Refinement (crouches, lunges, kicks!)
                if alpha_leg > 0.01:
                    for ul_name, ll_name, k_hp, k_kn, k_an in leg_specs:
                        ul_i, ll_i = BONE_INDEX[ul_name], BONE_INDEX[ll_name]
                        ul_p = PARENT_INDICES[ul_i]
                        if k_state[t, k_hp] == 2 and k_state[t, k_kn] == 2:
                            kv = k_world[t, k_kn] - k_world[t, k_hp]
                            klen = float(np.linalg.norm(kv))
                            cal_l = float(bone_lengths[ul_i])
                            if 0.65 * cal_l <= klen <= 1.40 * cal_l:
                                d_kin = kv / klen
                                d_gvh = _unit(W[ul_i] @ rest_dirs[ul_i], d_kin)
                                ang = float(np.arccos(np.clip(np.dot(d_gvh, d_kin), -1.0, 1.0)))
                                if ang < np.deg2rad(50.0):
                                    R_full = _shortest_arc_rotation(d_gvh, d_kin)
                                    rv = Rotation.from_matrix(R_full).as_rotvec() * alpha_leg
                                    W[ul_i] = Rotation.from_rotvec(rv).as_matrix() @ W[ul_i]
                                    local_mats[t, ul_i] = W[ul_p].T @ W[ul_i]
                                    W[ll_i] = W[ul_i] @ local_mats[t, ll_i]
                        if k_state[t, k_kn] == 2 and k_state[t, k_an] == 2:
                            kv = k_world[t, k_an] - k_world[t, k_kn]
                            klen = float(np.linalg.norm(kv))
                            cal_l = float(bone_lengths[ll_i])
                            if 0.65 * cal_l <= klen <= 1.40 * cal_l:
                                d_kin = kv / klen
                                d_gvh = _unit(W[ll_i] @ rest_dirs[ll_i], d_kin)
                                ang = float(np.arccos(np.clip(np.dot(d_gvh, d_kin), -1.0, 1.0)))
                                if ang < np.deg2rad(50.0):
                                    R_full = _shortest_arc_rotation(d_gvh, d_kin)
                                    rv = Rotation.from_matrix(R_full).as_rotvec() * alpha_leg
                                    W[ll_i] = Rotation.from_rotvec(rv).as_matrix() @ W[ll_i]
                                    R_ll_new = W[ul_i].T @ W[ll_i]
                                    R_ll_new = _clamp_axial_twist(R_ll_new, np.array([0.0, -1.0, 0.0]), 12.0)
                                    local_mats[t, ll_i] = R_ll_new

        # 6. Dedicated Full-Res 1080p Hand AI (30 Fingers) + 1080p Face AI (52 ARKit Blendshapes)!
        if progress_cb:
            progress_cb(0, n_frames, "Running Full-Res 1080p Hand AI (30 fingers) & 52 ARKit Face AI...")

        if settings.enable_fingers and settings.use_highres_hands:
            hand_engine = HighResHandEngine(project_root / "models")
            hand_engine.initialize(status_cb=lambda m: progress_cb(0, n_frames, m) if progress_cb else None)

        if settings.enable_face and ai_engine is not None and not ai_engine._face_init_attempted:
            ai_engine._init_face_landmarker(status_cb=lambda m: progress_cb(0, n_frames, m) if progress_cb else None)

        raw_curls = np.zeros((n_frames, 2, 5, 3), dtype=np.float64)
        raw_splays = np.zeros((n_frames, 2, 5), dtype=np.float64)
        raw_wrist = np.zeros((n_frames, 2, 2), dtype=np.float64)
        hand_valid = np.zeros((n_frames, 2), dtype=bool)

        face_bs_all = np.zeros((n_frames, len(ARKIT_BLENDSHAPES)), dtype=np.float32)
        face_valid_all = np.zeros((n_frames,), dtype=bool)

        # Populate 133-keypoint 2D overlay coords for crisp playback visualization in Studio UI
        wb_2d_raw_all = np.zeros((n_frames, 133, 2), dtype=np.float32)
        wb_scores_all = np.zeros((n_frames, 133), dtype=np.float32)

        for local_i, t in enumerate(range(f_start, f_end + 1)):
            if cancel_check and cancel_check():
                return None
            if progress_cb and (local_i % 10 == 0 or t == f_end):
                progress_cb(local_i + 1, n_solve, f"1080p Hands + Face AI: frame {local_i + 1}/{n_solve}")

            kp17 = g_out.kp2d_std[t]  # (17, 3) in un-mirrored 1080p
            wb_scores_all[t, :17] = kp17[:, 2]
            if color_mirrored:
                wb_2d_raw_all[t, :17, 0] = (COLOR_W - 1.0) - kp17[:, 0]
                wb_2d_raw_all[t, :17, 1] = kp17[:, 1]
            else:
                wb_2d_raw_all[t, :17] = kp17[:, :2]

            need_rgb = (hand_engine is not None and hand_engine.is_ready) or (settings.enable_face and ai_engine is not None)
            if not need_rgb:
                continue

            rgb_raw = reader.read_rgb(t)
            if rgb_raw is None:
                continue
            rgb_std = cv2.flip(rgb_raw, 1) if color_mirrored else rgb_raw

            # Dedicated 1080p Left & Right Hand Crops
            if hand_engine is not None and hand_engine.is_ready:
                for side_i, side_name, el_i, wr_i, h0 in (
                    (0, "Left",  WB["l_elbow"], WB["l_wrist"], WB["l_hand_start"]),
                    (1, "Right", WB["r_elbow"], WB["r_wrist"], WB["r_hand_start"]),
                ):
                    if kp17[wr_i, 2] > 0.25:
                        hres = hand_engine.infer_hand_crop(rgb_std, kp17[el_i, :2], kp17[wr_i, :2], side_name)
                        if hres.valid:
                            raw_curls[t, side_i] = hres.curls
                            raw_splays[t, side_i] = hres.splays
                            raw_wrist[t, side_i] = hres.wrist_bend
                            hand_valid[t, side_i] = True
                            wb_scores_all[t, h0 : h0 + 21] = hres.confidence
                            if color_mirrored:
                                wb_2d_raw_all[t, h0 : h0 + 21, 0] = (COLOR_W - 1.0) - hres.image_2d[:, 0]
                                wb_2d_raw_all[t, h0 : h0 + 21, 1] = hres.image_2d[:, 1]
                            else:
                                wb_2d_raw_all[t, h0 : h0 + 21] = hres.image_2d

            # Dedicated 1080p Face Crop (52 ARKit Blendshapes!)
            if settings.enable_face and ai_engine is not None:
                wb2_tmp = np.zeros((133, 2), dtype=np.float32)
                sc_tmp = np.zeros((133,), dtype=np.float32)
                wb2_tmp[:17] = kp17[:, :2]
                sc_tmp[:17] = kp17[:, 2]
                fbs, fval = ai_engine._extract_face_blendshapes(rgb_std, wb2_tmp, sc_tmp)
                if fval:
                    face_bs_all[t] = fbs
                    face_valid_all[t] = True

        # Smooth 30-bone fingers, subtle wrist bend & 52 face blendshapes
        hand_states = kd.get("hand_states", np.zeros((n_frames, 2), dtype=np.int32))
        if settings.enable_fingers:
            curls_sm, splays_sm = smooth_hand_sequences(
                raw_curls, raw_splays, hand_valid, hand_states=hand_states, window=settings.finger_smoothing_window
            )
            wrist_sm = smooth_tracks_zero_phase(raw_wrist, settings.finger_smoothing_window, polyorder=2)
            f_names = ("Thumb", "Index", "Middle", "Ring", "Pinky")
            for t in range(n_frames):
                for side_i, (side, s_sign) in enumerate((("Left", 1.0), ("Right", -1.0))):
                    if hand_valid[t, side_i]:
                        hb = BONE_INDEX[f"{side}Hand"]
                        R_wb = Rotation.from_euler("zy", [s_sign * wrist_sm[t, side_i, 0] * 0.35, wrist_sm[t, side_i, 1] * 0.35]).as_matrix()
                        local_mats[t, hb] = local_mats[t, hb] @ R_wb
                    for f_i, fname in enumerate(f_names):
                        for seg_i in (1, 2, 3):
                            bidx = BONE_INDEX[f"{side}{fname}{seg_i}"]
                            sp = float(splays_sm[t, side_i, f_i]) if seg_i == 1 else 0.0
                            local_mats[t, bidx] = _build_finger_local_rot(
                                s_sign, fname, float(curls_sm[t, side_i, f_i, seg_i - 1]), sp
                            )

        if np.any(face_valid_all):
            t_all = np.arange(n_frames, dtype=np.float64)
            t_ok = t_all[face_valid_all]
            for c in range(face_bs_all.shape[1]):
                face_bs_all[:, c] = np.interp(t_all, t_ok, face_bs_all[face_valid_all, c])
            face_bs_all = np.clip(
                smooth_tracks_zero_phase(face_bs_all, settings.face_smoothing_window, polyorder=2),
                0.0,
                1.0,
            ).astype(np.float32)

        # 7. Convert to hemisphere-continuous quaternions + gentle zero-phase smoothing
        if progress_cb:
            progress_cb(n_frames, n_frames, "Running Hybrid Neural+Floor Foot Lock & Final FK...")

        local_quats = np.zeros((n_frames, n_bones, 4), dtype=np.float64)
        for t in range(n_frames):
            for b in range(n_bones):
                q = Rotation.from_matrix(local_mats[t, b]).as_quat()
                if t > 0 and float(np.dot(q, local_quats[t - 1, b])) < 0.0:
                    q = -q
                local_quats[t, b] = q

        if settings.smoothing_window >= 5 and n_frames >= 7:
            # GVHMR is already temporally smooth, so apply a light zero-phase polish (window <= 5)
            q_sm = smooth_tracks_zero_phase(local_quats, min(settings.smoothing_window, 5), polyorder=2)
            norms = np.linalg.norm(q_sm, axis=-1, keepdims=True)
            local_quats = q_sm / np.maximum(norms, 1e-8)
            for b in range(n_bones):
                for t in range(1, n_frames):
                    if float(np.dot(local_quats[t, b], local_quats[t - 1, b])) < 0.0:
                        local_quats[t, b] = -local_quats[t, b]

        # 8. Zero-Penetration Floor Solver + Hybrid Neural+Kinect 2-Bone Leg IK + Ankle Leveling!
        neural_fc = np.column_stack([
            np.maximum(g_out.static_conf[:, 0], g_out.static_conf[:, 1]),
            np.maximum(g_out.static_conf[:, 2], g_out.static_conf[:, 3]),
        ])
        root_positions, local_quats, fk_heads, fk_tails, foot_contacts = apply_zero_penetration_foot_ik(
            root_positions=root_positions,
            local_quats=local_quats,
            bone_offsets=bone_offsets,
            bone_lengths=bone_lengths,
            fps=fps,
            neural_fc=neural_fc,
            enable_foot_lock=settings.enable_foot_lock,
            ground_snap=settings.ground_snap,
            foot_height_thresh=settings.foot_height_thresh,
            foot_speed_thresh=settings.foot_speed_thresh,
        )

        solved: Dict[str, np.ndarray] = {
            "fps": np.array(fps, dtype=np.float32),
            "bone_names": np.array(BONE_NAMES),
            "bone_lengths": bone_lengths.astype(np.float32),
            "bone_offsets": bone_offsets.astype(np.float32),
            "root_positions": root_positions.astype(np.float32),
            "local_quats": local_quats.astype(np.float32),
            "joint_world_positions": fk_heads.astype(np.float32),
            "joint_world_tails": fk_tails.astype(np.float32),
            "foot_contacts": foot_contacts,
            "wb_2d": wb_2d_raw_all,
            "wb_scores": wb_scores_all,
            "face_blendshapes": face_bs_all,
            "face_valid": face_valid_all,
            "solved_trim_range": np.array([f_start, f_end], dtype=np.int32),
        }

        if settings.target_fps > 1.0 and abs(settings.target_fps - fps) >= 0.5:
            if progress_cb:
                progress_cb(n_frames, n_frames, f"Resampling solved animation {fps:.1f} -> {settings.target_fps:.0f} FPS (Slerp)...")
            solved = resample_solved_to_fps(solved, settings.target_fps, src_frame_count=n_frames)
        else:
            solved["source_frame_map"] = np.arange(n_frames, dtype=np.int32)

        np.savez_compressed(take_dir / "solved.npz", **solved)
        reader.meta["solved"] = True
        reader.meta["solved_fps"] = float(solved["fps"])
        reader.meta["solver_settings"] = settings.__dict__
        reader.save_meta()
        return solved
    finally:
        if hand_engine is not None:
            hand_engine.close()
        reader.close()


# ---------------------------------------------------------------------------
# Full Offline Cinematic Take Solver (Unified Entry Point)
# ---------------------------------------------------------------------------
def solve_take(
    take_dir: Path,
    ai_engine: Optional[WholeBodyAIEngine],
    settings: SolverSettings,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Run selected Hybrid GPU AI + Kinect 3D + ToF Depth + Kinematic Solve on a recorded take."""
    if settings.use_ai and settings.ai_backend == AI_BACKEND_GVHMR:
        return solve_take_gvhmr_hybrid(
            take_dir=take_dir,
            ai_engine=ai_engine,
            settings=settings,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )

    reader = TakeReader(take_dir)
    try:
        n_frames = reader.frame_count
        if n_frames == 0:
            raise ValueError("Take has 0 frames.")

        kd = reader.kinect_data
        calib = reader.calibration
        fps = reader.fps

        # 0. Self-heal bad/un-mirrored calibration from recorded Kinect 3D<->2D joint correspondences!
        need_refit = (
            calib is None
            or "color_mirrored" not in calib
            or float(calib.get("fit_rms_px", [99.0])[0]) > 5.0
        )
        if need_refit:
            dt_existing = calib["depth_table"] if (calib is not None and "depth_table" in calib) else None
            repaired = fit_calibration_from_kinect_joints(kd, depth_table=dt_existing)
            if repaired is not None and float(repaired["fit_rms_px"][0]) < 5.0:
                calib = repaired
                np.savez(take_dir / "calibration.npz", **calib)
                reader.calibration = calib
                reader.meta["has_calibration"] = True
                reader.save_meta()

        color_mirrored = bool(calib["color_mirrored"][0]) if (calib is not None and "color_mirrored" in calib) else True

        # 1. Floor plane transform from median valid FloorClipPlane
        has_fl = kd["has_floor"]
        med_floor = np.median(kd["floor_planes"][has_fl], axis=0) if np.any(has_fl) else None
        R_c2w, fw_m = compute_floor_transform(med_floor)

        # 2. Per-frame Un-Mirrored GPU WholeBody 3D + 52 ARKit Face + Kinect 3D & ToF Fusion
        wb_2d_raw_all = np.zeros((n_frames, 133, 2), dtype=np.float32)  # raw rgb.avi pixel coords for display overlay
        wb_scores_all = np.zeros((n_frames, 133), dtype=np.float32)
        pts_cam_all = np.zeros((n_frames, 133, 3), dtype=np.float64)
        valid_mask = np.zeros((n_frames, 133), dtype=bool)
        # 5-point Kinect 3D spine chain: [SpineBase(0), SpineMid(1), SpineShoulder(20), Neck(2), Head(3)]
        spine_cam_all = np.zeros((n_frames, 5, 3), dtype=np.float64)
        spine_valid = np.zeros((n_frames, 5), dtype=bool)
        spine_k_indices = (0, 1, 20, 2, 3)

        face_bs_all = np.zeros((n_frames, len(ARKIT_BLENDSHAPES)), dtype=np.float32)
        face_valid_all = np.zeros((n_frames,), dtype=bool)

        use_ai = settings.use_ai and ai_engine is not None
        if use_ai and not ai_engine.is_ready:
            ai_engine.initialize(
                enable_face=settings.enable_face,
                status_cb=lambda msg: progress_cb(0, n_frames, msg) if progress_cb else None,
            )

        prev_z_root: Optional[float] = None
        for t in range(n_frames):
            if cancel_check and cancel_check():
                return None
            if progress_cb and (t % 3 == 0 or t == n_frames - 1):
                progress_cb(t + 1, n_frames, f"GPU WholeBody + 3D Depth Fusion: frame {t + 1}/{n_frames}")

            k_j3d = kd["kinect_joints_3d"][t].astype(np.float64)
            k_jc2 = kd["kinect_joints_color_2d"][t].astype(np.float64)
            k_jstate = kd["kinect_joints_state"][t]
            slot = int(kd["primary_body_slot"][t])

            # Record Kinect 5-point 3D spine chain whenever tracked/inferred
            for si, ki in enumerate(spine_k_indices):
                if k_jstate[ki] >= 1 and k_j3d[ki, 2] > 0.35:
                    spine_cam_all[t, si] = k_j3d[ki]
                    spine_valid[t, si] = True

            if use_ai:
                rgb_raw = reader.read_rgb(t)
                depth, bidx = reader.read_depth_and_mask(t)

                # Un-mirror Kinect v2 RGB so RTMW3D-x & MediaPipe see TRUE left/right chirality!
                rgb_std = cv2.flip(rgb_raw, 1) if color_mirrored else rgb_raw

                hint_std = None
                kbbox_std = None
                if k_jstate[0] > 0 and k_jc2[0, 0] > 0:
                    hu = (COLOR_W - 1.0 - k_jc2[0, 0]) if color_mirrored else k_jc2[0, 0]
                    hint_std = np.array([hu, k_jc2[0, 1]], dtype=np.float32)

                valid_c = (k_jstate > 0) & (k_jc2[:, 0] > 0) & (k_jc2[:, 0] < COLOR_W)
                if int(np.sum(valid_c)) >= 8:
                    u_pts = (COLOR_W - 1.0 - k_jc2[valid_c, 0]) if color_mirrored else k_jc2[valid_c, 0]
                    v_pts = k_jc2[valid_c, 1]
                    px0, px1 = float(u_pts.min()), float(u_pts.max())
                    py0, py1 = float(v_pts.min()), float(v_pts.max())
                    pad_x = max(110.0, (px1 - px0) * 0.40)
                    pad_y = max(120.0, (py1 - py0) * 0.25)
                    kbbox_std = [
                        max(0.0, px0 - pad_x),
                        max(0.0, py0 - pad_y),
                        min(float(COLOR_W), px1 + pad_x),
                        min(float(COLOR_H), py1 + pad_y),
                    ]

                ai_res = ai_engine.infer_frame(
                    rgb_std,
                    live_mode=False,
                    run_face=settings.enable_face,
                    target_hint_2d=hint_std,
                    kinect_bbox_xyxy=kbbox_std,
                )
                if ai_res.person_found:
                    wb2_std = ai_res.wb_2d.copy()
                    # Convert overlay coords back to raw rgb.avi space for VideoMonitorWidget
                    wb2_raw = wb2_std.copy()
                    if color_mirrored:
                        wb2_raw[:, 0] = (COLOR_W - 1.0) - wb2_std[:, 0]
                    wb_2d_raw_all[t] = wb2_raw
                    wb_scores_all[t] = ai_res.wb_scores

                    if calib is not None and "depth_table" in calib:
                        tof_xyz, tof_flag = sample_foreground_depth_for_keypoints(
                            wb2_std[:23], depth, bidx, calib, target_slot=slot
                        )
                    else:
                        tof_xyz = np.zeros((23, 3), dtype=np.float64)
                        tof_flag = np.zeros((23,), dtype=np.uint8)

                    p_cam, prev_z_root = fuse_frame_133_metric_cam(
                        wb_2d_std=wb2_std,
                        wb_z_rel=ai_res.wb_3d[:, 2],
                        wb_scores=ai_res.wb_scores,
                        tof_xyz=tof_xyz,
                        tof_flag=tof_flag,
                        kinect_j3d=k_j3d,
                        kinect_jstate=k_jstate,
                        calib=calib,
                        depth_fusion_weight=settings.depth_fusion_weight,
                        prev_z_root=prev_z_root,
                    )
                    pts_cam_all[t] = p_cam
                    valid_mask[t] = ai_res.wb_scores > 0.22

                    # Fill any missing spine points from AI hips/shoulders/ears cleanly
                    if not spine_valid[t, 0]:
                        spine_cam_all[t, 0] = 0.5 * (p_cam[WB["l_hip"]] + p_cam[WB["r_hip"]])
                        spine_valid[t, 0] = True
                    if not spine_valid[t, 2]:
                        spine_cam_all[t, 2] = 0.5 * (p_cam[WB["l_shoulder"]] + p_cam[WB["r_shoulder"]])
                        spine_valid[t, 2] = True
                    if not spine_valid[t, 1]:
                        spine_cam_all[t, 1] = 0.5 * (spine_cam_all[t, 0] + spine_cam_all[t, 2])
                        spine_valid[t, 1] = True
                    if not spine_valid[t, 4]:
                        spine_cam_all[t, 4] = 0.5 * (p_cam[WB["l_ear"]] + p_cam[WB["r_ear"]])
                        spine_valid[t, 4] = True
                    if not spine_valid[t, 3]:
                        spine_cam_all[t, 3] = spine_cam_all[t, 2] + 0.38 * (spine_cam_all[t, 4] - spine_cam_all[t, 2])
                        spine_valid[t, 3] = True

                    if ai_res.face_valid:
                        face_bs_all[t] = ai_res.face_blendshapes
                        face_valid_all[t] = True
                    continue

            # Fallback to Kinect native 25-joint skeleton if AI disabled or undetected
            if np.any(k_jstate > 0):
                k_w = cam_to_world(k_j3d, R_c2w, fw_m, np.zeros(2))
                pseudo = kinect_25_to_pseudo_133(k_w)
                pseudo_unshifted = pseudo.copy()
                pseudo_unshifted[:, 1] -= fw_m
                pts_cam_all[t] = pseudo_unshifted @ R_c2w
                valid_mask[t, :23] = True

        # 3. Transform entire take to Floor-Aligned World Space (horizontally centered at start)
        if progress_cb:
            progress_cb(n_frames, n_frames, "Running bidirectional smoothing, foot lock & 52-bone IK...")

        pts_cam_all = interpolate_low_conf_tracks(pts_cam_all, valid_mask)
        spine_cam_all = interpolate_low_conf_tracks(spine_cam_all, spine_valid)

        pts_w_raw = cam_to_world(pts_cam_all, R_c2w, fw_m, np.zeros(2))
        spine_w_raw = cam_to_world(spine_cam_all, R_c2w, fw_m, np.zeros(2))

        hips_seq = 0.5 * (pts_w_raw[:, WB["l_hip"]] + pts_w_raw[:, WB["r_hip"]])
        valid_frames = np.any(valid_mask[:, :17], axis=1)
        if np.any(valid_frames):
            first_f = int(np.argmax(valid_frames))
            origin_xz = np.array([hips_seq[first_f, 0], hips_seq[first_f, 2]], dtype=np.float64)
        else:
            origin_xz = np.zeros(2, dtype=np.float64)

        pts_w = pts_w_raw.copy()
        pts_w[..., 0] -= origin_xz[0]
        pts_w[..., 2] -= origin_xz[1]
        spine_w = spine_w_raw.copy()
        spine_w[..., 0] -= origin_xz[0]
        spine_w[..., 2] -= origin_xz[1]

        # 4. Zero-phase smoothing
        pts_w[:, :23] = smooth_tracks_zero_phase(pts_w[:, :23], settings.smoothing_window)
        pts_w[:, 23:91] = smooth_tracks_zero_phase(pts_w[:, 23:91], settings.face_smoothing_window)
        pts_w[:, 91:133] = smooth_tracks_zero_phase(pts_w[:, 91:133], settings.finger_smoothing_window)
        spine_w = smooth_tracks_zero_phase(spine_w, settings.smoothing_window)

        if np.any(face_valid_all):
            t_all = np.arange(n_frames, dtype=np.float64)
            t_ok = t_all[face_valid_all]
            for c in range(face_bs_all.shape[1]):
                face_bs_all[:, c] = np.interp(t_all, t_ok, face_bs_all[face_valid_all, c])
            face_bs_all = np.clip(
                smooth_tracks_zero_phase(face_bs_all, settings.face_smoothing_window, polyorder=2),
                0.0,
                1.0,
            ).astype(np.float32)

        # 5. Ground snap
        if settings.ground_snap and n_frames >= 3:
            sole_pts = pts_w[:, [WB["l_heel"], WB["l_big_toe"], WB["r_heel"], WB["r_big_toe"]], 1]
            min_floor_y = float(np.percentile(sole_pts, 5))
            if abs(min_floor_y) < 0.45:
                pts_w[..., 1] -= min_floor_y
                spine_w[..., 1] -= min_floor_y

        # 6. Contact-Aware Foot Locking + 2-Bone Leg IK
        if settings.enable_foot_lock:
            pts_w, foot_contacts = apply_foot_locking(
                pts_w,
                fps=fps,
                height_thresh=settings.foot_height_thresh,
                speed_thresh=settings.foot_speed_thresh,
            )
        else:
            foot_contacts = np.zeros((n_frames, 2), dtype=np.float64)

        # 7. Extract smooth, clamped anatomical finger curls
        hand_states = kd.get("hand_states", np.zeros((n_frames, 2), dtype=np.int32))
        finger_curls_all = _extract_finger_curls_sequence(
            pts_w,
            wb_scores_all,
            hand_states,
            enable_fingers=settings.enable_fingers,
            smooth_window=settings.finger_smoothing_window,
        )

        # 8. Calibrate actor rigid bone lengths & T-pose offsets
        bone_lengths, bone_offsets = _calibrate_actor_skeleton(pts_w, spine_w=spine_w)

        # 9. Solve 52-bone orthonormal local quaternions
        n_bones = len(STUDIO_BONES)
        root_positions = np.zeros((n_frames, 3), dtype=np.float64)
        local_quats = np.zeros((n_frames, n_bones, 4), dtype=np.float64)

        for t in range(n_frames):
            rpos, W_frame = _solve_frame_52_world_rotations(
                pts_w[t],
                enable_fingers=settings.enable_fingers,
                wb_scores=wb_scores_all[t],
                spine_pts=spine_w[t],
                finger_curls=finger_curls_all[t],
            )
            root_positions[t] = rpos
            for b in range(n_bones):
                p_idx = PARENT_INDICES[b]
                R_loc = W_frame[b] if p_idx < 0 else (W_frame[p_idx].T @ W_frame[b])
                q = Rotation.from_matrix(R_loc).as_quat()  # xyzw
                if t > 0 and float(np.dot(q, local_quats[t - 1, b])) < 0.0:
                    q = -q
                local_quats[t, b] = q

        # Zero-phase quaternion smoothing (after hemisphere alignment!) for butter-smooth curves
        if settings.smoothing_window >= 5 and n_frames >= 7:
            q_sm = smooth_tracks_zero_phase(local_quats, min(settings.smoothing_window, 7), polyorder=2)
            norms = np.linalg.norm(q_sm, axis=-1, keepdims=True)
            local_quats = q_sm / np.maximum(norms, 1e-8)
            # Re-verify hemisphere continuity after smoothing
            for b in range(n_bones):
                for t in range(1, n_frames):
                    if float(np.dot(local_quats[t, b], local_quats[t - 1, b])) < 0.0:
                        local_quats[t, b] = -local_quats[t, b]

        # 10. Exact FK reconstruction (1:1 identical with BVH & Blender 5.3 export!)
        fk_heads, fk_tails = reconstruct_fk(root_positions, local_quats, bone_offsets, bone_lengths)

        if settings.ground_snap:
            fk_feet_y = np.minimum(
                fk_tails[:, BONE_INDEX["LeftFoot"], 1],
                fk_tails[:, BONE_INDEX["RightFoot"], 1],
            )
            y_corr = float(np.percentile(fk_feet_y, 5))
            if abs(y_corr) < 0.35:
                root_positions[:, 1] -= y_corr
                fk_heads[:, :, 1] -= y_corr
                fk_tails[:, :, 1] -= y_corr

        solved: Dict[str, np.ndarray] = {
            "fps": np.array(fps, dtype=np.float32),
            "bone_names": np.array(BONE_NAMES),
            "bone_lengths": bone_lengths.astype(np.float32),
            "bone_offsets": bone_offsets.astype(np.float32),
            "root_positions": root_positions.astype(np.float32),
            "local_quats": local_quats.astype(np.float32),
            "joint_world_positions": fk_heads.astype(np.float32),
            "joint_world_tails": fk_tails.astype(np.float32),
            "foot_contacts": foot_contacts.astype(np.float32),
            "wb_2d": wb_2d_raw_all,
            "wb_scores": wb_scores_all,
            "face_blendshapes": face_bs_all,
            "face_valid": face_valid_all,
        }

        if settings.target_fps > 1.0 and abs(settings.target_fps - fps) >= 0.5:
            if progress_cb:
                progress_cb(n_frames, n_frames, f"Resampling solved animation {fps:.1f} -> {settings.target_fps:.0f} FPS (Slerp)...")
            solved = resample_solved_to_fps(solved, settings.target_fps, src_frame_count=n_frames)
        else:
            solved["source_frame_map"] = np.arange(n_frames, dtype=np.int32)

        np.savez_compressed(take_dir / "solved.npz", **solved)
        reader.meta["solved"] = True
        reader.meta["solved_fps"] = float(solved["fps"])
        reader.meta["solver_settings"] = settings.__dict__
        reader.save_meta()
        return solved
    finally:
        reader.close()
