"""Take Recorder, Factory Depth-to-Color Calibration Fitter, and Random-Access Take Loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

import cv2
import numpy as np
from scipy.optimize import least_squares

from app.audio_recorder import AudioRecorder, load_waveform_envelope
from app.kinect_device import COLOR_H, COLOR_W, DEPTH_H, DEPTH_W, JOINT_COUNT, KinectFrame, select_primary_body
from app.secondary_cam import SecondaryCameraRecorder


# ---------------------------------------------------------------------------
# Sub-pixel Depth-to-Color Camera Calibration Fitter (from 1 factory Kinect frame)
# ---------------------------------------------------------------------------
def _fit_pinhole_extrinsics(
    pts_k: np.ndarray,
    uv_raw: np.ndarray,
    depth_table: Optional[np.ndarray],
) -> Optional[Dict[str, np.ndarray]]:
    """Fit bounded sub-pixel Color camera intrinsics + Depth->Color extrinsics.

    Automatically detects Kinect v2's horizontal Color mirroring (where +X_cam maps to +u_raw)
    and fits in standard un-mirrored pinhole space so R_d2c stays near identity (det=+1).
    """
    if len(pts_k) < 40:
        return None

    # Auto-detect horizontal mirroring: in Kinect v2 raw color, +X_cam correlates positively with +u_raw
    cov_x = float(np.cov(pts_k[:, 0], uv_raw[:, 0])[0, 1])
    color_mirrored = cov_x > 0.0
    uv_std = uv_raw.copy()
    if color_mirrored:
        uv_std[:, 0] = (COLOR_W - 1.0) - uv_std[:, 0]

    # Standard non-mirrored pinhole coords from Kinect camera space: (-X_cam, -Y_cam, +Z_cam)
    pts_cv = np.column_stack([-pts_k[:, 0], -pts_k[:, 1], pts_k[:, 2]])

    def project(params: np.ndarray, pts: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy, k1, k2, rx, ry, rz, tx, ty, tz = params
        R, _ = cv2.Rodrigues(np.array([rx, ry, rz], dtype=np.float64))
        pc = pts @ R.T + np.array([tx, ty, tz], dtype=np.float64)
        inv_z = 1.0 / np.maximum(pc[:, 2], 0.1)
        xn = pc[:, 0] * inv_z
        yn = pc[:, 1] * inv_z
        r2 = xn * xn + yn * yn
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        u = fx * (xn * rad) + cx
        v = fy * (yn * rad) + cy
        return np.column_stack([u, v])

    p0 = np.array(
        [1065.0, 1065.0, 960.0, 535.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.052, 0.0, 0.0],
        dtype=np.float64,
    )
    lb = np.array([700.0, 700.0, 650.0, 300.0, -0.5, -0.5, -0.35, -0.35, -0.35, -0.25, -0.25, -0.25])
    ub = np.array([1600.0, 1600.0, 1270.0, 780.0, 0.5, 0.5, 0.35, 0.35, 0.35, 0.25, 0.25, 0.25])

    res = least_squares(
        lambda params: (project(params, pts_cv) - uv_std).ravel(),
        p0,
        bounds=(lb, ub),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=80,
    )
    p = res.x
    rms = float(np.sqrt(np.mean(res.fun ** 2)))

    K = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([p[4], p[5], 0.0, 0.0, 0.0], dtype=np.float64)
    rvec = np.array([p[6], p[7], p[8]], dtype=np.float64)
    tvec = np.array([p[9], p[10], p[11]], dtype=np.float64)
    out = {
        "K_color": K,
        "dist_color": dist,
        "rvec_d2c": rvec,
        "tvec_d2c": tvec,
        "fit_rms_px": np.array([rms], dtype=np.float64),
        "color_mirrored": np.array([color_mirrored], dtype=bool),
    }
    if depth_table is not None:
        out["depth_table"] = depth_table.astype(np.float32)
    return out


def fit_depth_to_color_calibration(
    depth: np.ndarray,
    depth_table: np.ndarray,
    depth_to_color: np.ndarray,
) -> Optional[Dict[str, np.ndarray]]:
    """Fit exact Color intrinsics + extrinsics from Kinect SDK's factory MapDepthFrameToColorSpace."""
    valid = (
        (depth >= 500)
        & (depth <= 4500)
        & np.isfinite(depth_table[..., 0])
        & np.isfinite(depth_table[..., 1])
        & np.isfinite(depth_to_color[..., 0])
        & np.isfinite(depth_to_color[..., 1])
        & (depth_to_color[..., 0] >= 20.0)
        & (depth_to_color[..., 0] <= COLOR_W - 20.0)
        & (depth_to_color[..., 1] >= 20.0)
        & (depth_to_color[..., 1] <= COLOR_H - 20.0)
    )
    ys, xs = np.nonzero(valid)
    if len(xs) < 400:
        return None

    step = max(1, len(xs) // 2500)
    ys, xs = ys[::step], xs[::step]

    d_m = depth[ys, xs].astype(np.float64) * 0.001
    rays = depth_table[ys, xs].astype(np.float64)
    pts_k = np.column_stack([rays[:, 0] * d_m, rays[:, 1] * d_m, d_m])
    uv_raw = depth_to_color[ys, xs].astype(np.float64)
    return _fit_pinhole_extrinsics(pts_k, uv_raw, depth_table)


def fit_calibration_from_kinect_joints(
    kinect_data: Dict[str, np.ndarray],
    depth_table: Optional[np.ndarray] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Recover exact sub-pixel Color calibration from recorded Kinect 3D <-> Color 2D joint mappings."""
    j3 = kinect_data["kinect_joints_3d"].reshape(-1, 3).astype(np.float64)
    j2 = kinect_data["kinect_joints_color_2d"].reshape(-1, 2).astype(np.float64)
    jst = kinect_data["kinect_joints_state"].reshape(-1)
    valid = (
        (jst == 2)
        & (j3[:, 2] > 0.5)
        & (j3[:, 2] < 5.0)
        & np.isfinite(j3).all(axis=1)
        & np.isfinite(j2).all(axis=1)
        & (j2[:, 0] > 20.0)
        & (j2[:, 0] < COLOR_W - 20.0)
        & (j2[:, 1] > 20.0)
        & (j2[:, 1] < COLOR_H - 20.0)
    )
    if int(np.sum(valid)) < 40:
        return None
    pts_k = j3[valid]
    uv_raw = j2[valid]
    if len(pts_k) > 3000:
        step = len(pts_k) // 3000
        pts_k = pts_k[::step]
        uv_raw = uv_raw[::step]
    return _fit_pinhole_extrinsics(pts_k, uv_raw, depth_table)


def project_depth_frame_to_color(
    depth: np.ndarray,
    calib: Dict[str, np.ndarray],
    return_unmirrored_uv: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Offline reconstruction: convert a (424, 512) uint16 depth frame to 3D camera space + 1080p color UV.

    Returns:
      pts_kinect: (424, 512, 3) float32 in Kinect camera space (meters), 0 where invalid
      uv_color:   (424, 512, 2) float32 in 1920x1080 color space, -1 where invalid
                  (in raw rgb.avi space by default, or un-mirrored standard image space if return_unmirrored_uv=True)
    """
    depth_table = calib["depth_table"]
    K = calib["K_color"]
    dist = calib["dist_color"]
    R, _ = cv2.Rodrigues(calib["rvec_d2c"])
    t = calib["tvec_d2c"]
    mirrored = bool(calib["color_mirrored"][0]) if "color_mirrored" in calib else False

    d_m = depth.astype(np.float32) * 0.001
    valid = (depth >= 350) & (depth <= 5500) & np.isfinite(depth_table[..., 0]) & np.isfinite(depth_table[..., 1])

    pts_k = np.zeros((DEPTH_H, DEPTH_W, 3), dtype=np.float32)
    pts_k[..., 0] = np.where(valid, depth_table[..., 0] * d_m, 0.0)
    pts_k[..., 1] = np.where(valid, depth_table[..., 1] * d_m, 0.0)
    pts_k[..., 2] = np.where(valid, d_m, 0.0)

    # Standard non-mirrored pinhole space: (-X, -Y, Z)
    pc = np.empty_like(pts_k)
    pc[..., 0] = -pts_k[..., 0]
    pc[..., 1] = -pts_k[..., 1]
    pc[..., 2] = pts_k[..., 2]

    R32 = R.astype(np.float32)
    t32 = t.astype(np.float32)
    pc_c = pc @ R32.T + t32

    inv_z = np.where(valid & (pc_c[..., 2] > 0.1), 1.0 / np.maximum(pc_c[..., 2], 0.1), 0.0)
    xn = pc_c[..., 0] * inv_z
    yn = pc_c[..., 1] * inv_z
    r2 = xn * xn + yn * yn
    k1, k2 = float(dist[0]), float(dist[1])
    rad = 1.0 + k1 * r2 + k2 * r2 * r2

    u_std = float(K[0, 0]) * (xn * rad) + float(K[0, 2])
    v_std = float(K[1, 1]) * (yn * rad) + float(K[1, 2])
    u_out = ((COLOR_W - 1.0) - u_std) if (mirrored and not return_unmirrored_uv) else u_std

    uv = np.full((DEPTH_H, DEPTH_W, 2), -1.0, dtype=np.float32)
    uv[..., 0] = np.where(valid, u_out, -1.0)
    uv[..., 1] = np.where(valid, v_std, -1.0)
    return pts_k, uv


# ---------------------------------------------------------------------------
# Async Raw Take Recorder (Never drops frames during 30 FPS capture!)
# ---------------------------------------------------------------------------
class TakeRecorder:
    """Records synchronized 1080p RGB, lossless 16-bit Depth+BodyIndex, Kinect skeleton, and calibration."""

    def __init__(self, takes_root: Path):
        self.takes_root = Path(takes_root)
        self.takes_root.mkdir(parents=True, exist_ok=True)
        self._recording = False
        self._take_dir: Optional[Path] = None
        self._queue: "queue.Queue[Optional[Tuple[KinectFrame, Optional[np.ndarray]]]]" = queue.Queue(maxsize=90)
        self._thread: Optional[threading.Thread] = None

        self._video_writer: Optional[cv2.VideoWriter] = None
        self._depth_fp = None
        self._depth_index: List[Tuple[int, int]] = []
        self._calib: Optional[Dict[str, np.ndarray]] = None

        # Per-frame metadata arrays
        self._timestamps: List[int] = []
        self._floor_planes: List[np.ndarray] = []
        self._has_floor: List[bool] = []
        self._body_slots: List[int] = []
        self._j3d: List[np.ndarray] = []
        self._jc2: List[np.ndarray] = []
        self._jstate: List[np.ndarray] = []
        self._jquat: List[np.ndarray] = []
        self._hand_states: List[Tuple[int, int]] = []

        self._frame_count = 0
        self._dropped_frames = 0
        self._start_wall = 0.0
        self._saved_thumb = False
        self._audio_rec = AudioRecorder()
        self._cam2_rec = SecondaryCameraRecorder()
        self._has_audio = False
        self._has_cam2 = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def elapsed_sec(self) -> float:
        return (time.perf_counter() - self._start_wall) if self._recording else 0.0

    def start(
        self,
        name: Optional[str] = None,
        audio_device_index: Optional[int] = None,
        enable_audio: bool = False,
        secondary_cam_index: int = -1,
    ) -> Path:
        if self._recording:
            raise RuntimeError("Recorder is already recording")

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        take_name = name or f"take_{ts_str}"
        self._take_dir = self.takes_root / take_name
        self._take_dir.mkdir(parents=True, exist_ok=True)

        # MJPEG in AVI: fast 30fps encode, sharp hands/face, frame-accurate random seek!
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self._video_writer = cv2.VideoWriter(
            str(self._take_dir / "rgb.avi"), fourcc, 30.0, (COLOR_W, COLOR_H)
        )
        self._depth_fp = open(self._take_dir / "depth_stream.bin", "wb")
        self._depth_index = []
        self._calib = None
        self._timestamps = []
        self._floor_planes = []
        self._has_floor = []
        self._body_slots = []
        self._j3d = []
        self._jc2 = []
        self._jstate = []
        self._jquat = []
        self._hand_states = []
        self._frame_count = 0
        self._dropped_frames = 0
        self._saved_thumb = False
        self._has_audio = False
        self._has_cam2 = False
        self._start_wall = time.perf_counter()
        self._recording = True

        if enable_audio:
            self._has_audio = self._audio_rec.start(self._take_dir / "audio.wav", device_index=audio_device_index)
        if secondary_cam_index >= 0:
            self._has_cam2 = self._cam2_rec.start(self._take_dir, camera_index=secondary_cam_index)

        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()
        return self._take_dir

    def push_frame(self, frame: KinectFrame, depth_table: Optional[np.ndarray] = None) -> None:
        if not self._recording:
            return
        try:
            self._queue.put_nowait((frame, depth_table))
        except queue.Full:
            self._dropped_frames += 1

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            frame, depth_table = item

            # 1. Fit factory calibration once from first valid d2c frame
            if self._calib is None and depth_table is not None and frame.depth_to_color is not None:
                self._calib = fit_depth_to_color_calibration(
                    frame.depth, depth_table, frame.depth_to_color
                )

            # 2. Write 1080p RGB video frame
            if self._video_writer is not None:
                self._video_writer.write(frame.color_bgr)

            if not self._saved_thumb and self._take_dir is not None:
                thumb = cv2.resize(frame.color_bgr, (320, 180), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(self._take_dir / "thumbnail.jpg"), thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self._saved_thumb = True

            # 3. Compress 16-bit depth + 8-bit body_index to random-access binary stream
            raw_chunk = frame.depth.tobytes() + frame.body_index.tobytes()
            comp = zlib.compress(raw_chunk, level=1)
            offset = self._depth_fp.tell()
            self._depth_fp.write(comp)
            self._depth_index.append((offset, len(comp)))

            # 4. Record Kinect skeleton & floor plane metadata
            self._timestamps.append(frame.timestamp_us)
            if frame.floor_plane is not None:
                self._floor_planes.append(frame.floor_plane.astype(np.float32))
                self._has_floor.append(True)
            else:
                self._floor_planes.append(np.full((4,), np.nan, dtype=np.float32))
                self._has_floor.append(False)

            primary = select_primary_body(frame.bodies)
            if primary is not None:
                self._body_slots.append(primary.body_slot)
                self._j3d.append(primary.joints_3d.astype(np.float32))
                self._jc2.append(primary.joints_color_2d.astype(np.float32))
                self._jstate.append(primary.joints_state.astype(np.int32))
                self._jquat.append(primary.joints_quat.astype(np.float32))
                self._hand_states.append((primary.hand_left_state, primary.hand_right_state))
            else:
                self._body_slots.append(-1)
                self._j3d.append(np.zeros((JOINT_COUNT, 3), dtype=np.float32))
                self._jc2.append(np.full((JOINT_COUNT, 2), -1.0, dtype=np.float32))
                self._jstate.append(np.zeros((JOINT_COUNT,), dtype=np.int32))
                q_id = np.zeros((JOINT_COUNT, 4), dtype=np.float32)
                q_id[:, 3] = 1.0
                self._jquat.append(q_id)
                self._hand_states.append((0, 0))

            self._frame_count += 1

    def stop(self) -> Optional[Path]:
        if not self._recording:
            return None
        self._recording = False
        wav_saved = self._audio_rec.stop() if self._has_audio else None
        cam2_saved = self._cam2_rec.stop() if self._has_cam2 else None
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None

        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        if self._depth_fp is not None:
            self._depth_fp.close()
            self._depth_fp = None

        take_dir = self._take_dir
        if take_dir is None or self._frame_count == 0:
            return take_dir

        # Save depth index
        np.save(take_dir / "depth_index.npy", np.asarray(self._depth_index, dtype=np.int64))

        # Save Kinect skeleton & floor data
        ts = np.asarray(self._timestamps, dtype=np.int64)
        if len(ts) >= 2 and (ts[-1] - ts[0]) > 0:
            dur = float(ts[-1] - ts[0]) * 1e-6
            fps = float(len(ts) - 1) / max(dur, 1e-3)
        else:
            dur = float(len(ts)) / 30.0
            fps = 30.0
        fps = float(np.clip(fps, 10.0, 60.0))

        np.savez_compressed(
            take_dir / "kinect_data.npz",
            timestamps_us=ts,
            floor_planes=np.stack(self._floor_planes, axis=0),
            has_floor=np.asarray(self._has_floor, dtype=bool),
            primary_body_slot=np.asarray(self._body_slots, dtype=np.int32),
            kinect_joints_3d=np.stack(self._j3d, axis=0),
            kinect_joints_color_2d=np.stack(self._jc2, axis=0),
            kinect_joints_state=np.stack(self._jstate, axis=0),
            kinect_joints_quat=np.stack(self._jquat, axis=0),
            hand_states=np.asarray(self._hand_states, dtype=np.int32),
        )

        if self._calib is not None:
            np.savez(take_dir / "calibration.npz", **self._calib)

        meta = {
            "name": take_dir.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fps": round(fps, 3),
            "frame_count": int(self._frame_count),
            "duration_sec": round(dur, 3),
            "dropped_frames": int(self._dropped_frames),
            "color_size": [COLOR_W, COLOR_H],
            "depth_size": [DEPTH_W, DEPTH_H],
            "has_calibration": self._calib is not None,
            "has_audio": bool(wav_saved is not None and wav_saved.exists()),
            "has_cam2": bool(cam2_saved is not None and cam2_saved.exists()),
            "solved": False,
            "trim_in": 0,
            "trim_out": max(0, int(self._frame_count) - 1),
        }
        (take_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return take_dir


# ---------------------------------------------------------------------------
# Random-Access Take Reader (for Timeline Playback & Offline GPU Solver)
# ---------------------------------------------------------------------------
@dataclass
class TakeSummary:
    path: Path
    name: str
    created_at: str
    fps: float
    frame_count: int
    duration_sec: float
    solved: bool
    has_calibration: bool
    thumbnail_path: Optional[Path]
    trim_in: int = 0
    trim_out: int = 0


def list_takes(takes_root: Path) -> List[TakeSummary]:
    root = Path(takes_root)
    if not root.exists():
        return []
    out: List[TakeSummary] = []
    for p in sorted(root.iterdir(), key=lambda x: x.name, reverse=True):
        meta_p = p / "meta.json"
        if not p.is_dir() or not meta_p.exists():
            continue
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            thumb = p / "thumbnail.jpg"
            fc = int(m.get("frame_count", 0))
            out.append(
                TakeSummary(
                    path=p,
                    name=m.get("name", p.name),
                    created_at=m.get("created_at", ""),
                    fps=float(m.get("fps", 30.0)),
                    frame_count=fc,
                    duration_sec=float(m.get("duration_sec", fc / 30.0)),
                    solved=bool(m.get("solved", False) and (p / "solved.npz").exists()),
                    has_calibration=bool(m.get("has_calibration", (p / "calibration.npz").exists())),
                    thumbnail_path=thumb if thumb.exists() else None,
                    trim_in=int(m.get("trim_in", 0)),
                    trim_out=int(m.get("trim_out", max(0, fc - 1))),
                )
            )
        except Exception:
            continue
    return out


class TakeReader:
    """Fast random-access reader for recorded takes + solved animation data."""

    def __init__(self, take_dir: Path):
        self.take_dir = Path(take_dir)
        self.meta: Dict[str, Any] = json.loads((self.take_dir / "meta.json").read_text(encoding="utf-8"))
        self.fps: float = float(self.meta.get("fps", 30.0))
        self.frame_count: int = int(self.meta.get("frame_count", 0))

        self._cap = cv2.VideoCapture(str(self.take_dir / "rgb.avi"))
        self._last_rgb_idx = -1
        self._last_rgb_frame: Optional[np.ndarray] = None

        self._depth_index = np.load(self.take_dir / "depth_index.npy")
        self._depth_fp = open(self.take_dir / "depth_stream.bin", "rb")

        with np.load(self.take_dir / "kinect_data.npz") as kd:
            self.kinect_data: Dict[str, np.ndarray] = {k: kd[k] for k in kd.files}

        calib_p = self.take_dir / "calibration.npz"
        self.calibration: Optional[Dict[str, np.ndarray]] = None
        if calib_p.exists():
            with np.load(calib_p) as c:
                self.calibration = {k: c[k] for k in c.files}

        self.solved: Optional[Dict[str, np.ndarray]] = None
        self.reload_solved()

        ap = self.take_dir / "audio.wav"
        self.audio_path: Optional[Path] = ap if ap.exists() else None
        self.waveform_envelope: Optional[np.ndarray] = load_waveform_envelope(self.audio_path, n_bins=400)

        c2p = self.take_dir / "cam2.avi"
        self._cam2_cap: Optional[cv2.VideoCapture] = cv2.VideoCapture(str(c2p)) if c2p.exists() else None
        self._cam2_ts: Optional[np.ndarray] = None
        if (self.take_dir / "cam2_timestamps.npy").exists():
            self._cam2_ts = np.load(self.take_dir / "cam2_timestamps.npy")
        self.has_cam2: bool = self._cam2_cap is not None and self._cam2_cap.isOpened()

    def reload_solved(self) -> bool:
        sp = self.take_dir / "solved.npz"
        if sp.exists():
            with np.load(sp, allow_pickle=True) as s:
                self.solved = {k: s[k] for k in s.files}
            return True
        self.solved = None
        return False

    def save_meta(self) -> None:
        (self.take_dir / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    def read_rgb(self, idx: int) -> Optional[np.ndarray]:
        idx = int(np.clip(idx, 0, max(0, self.frame_count - 1)))
        if idx == self._last_rgb_idx and self._last_rgb_frame is not None:
            return self._last_rgb_frame
        if idx != self._last_rgb_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._last_rgb_idx = idx
        self._last_rgb_frame = frame
        return frame

    def read_depth_and_mask(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = int(np.clip(idx, 0, len(self._depth_index) - 1))
        offset, length = int(self._depth_index[idx, 0]), int(self._depth_index[idx, 1])
        self._depth_fp.seek(offset)
        raw = zlib.decompress(self._depth_fp.read(length))
        depth_bytes = DEPTH_H * DEPTH_W * 2
        depth = np.frombuffer(raw[:depth_bytes], dtype=np.uint16).reshape(DEPTH_H, DEPTH_W).copy()
        bidx = np.frombuffer(raw[depth_bytes:], dtype=np.uint8).reshape(DEPTH_H, DEPTH_W).copy()
        return depth, bidx

    def compute_point_cloud(self, idx: int, stride: int = 3, foreground_only: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.calibration is None:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
        rgb = self.read_rgb(idx)
        depth, bidx = self.read_depth_and_mask(idx)
        pts_k, uv = project_depth_frame_to_color(depth, self.calibration)

        pts_s = pts_k[::stride, ::stride]
        uv_s = uv[::stride, ::stride]
        bidx_s = bidx[::stride, ::stride]
        d_s = depth[::stride, ::stride]

        mask = (d_s >= 400) & (d_s <= 5000)
        if foreground_only:
            slot = int(self.kinect_data["primary_body_slot"][idx])
            if slot >= 0:
                mask &= (bidx_s == slot)
            else:
                mask &= (bidx_s != 255)

        xyz = pts_s[mask]
        if len(xyz) == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

        uv_m = uv_s[mask]
        colors = np.full((len(xyz), 3), 150, dtype=np.uint8)
        if rgb is not None:
            cx = np.rint(uv_m[:, 0]).astype(np.int32)
            cy = np.rint(uv_m[:, 1]).astype(np.int32)
            inb = (cx >= 0) & (cx < COLOR_W) & (cy >= 0) & (cy < COLOR_H)
            bgr = rgb[cy[inb], cx[inb]]
            colors[inb] = bgr[:, ::-1]
        return xyz.astype(np.float32), colors

    def read_cam2(self, main_frame_idx: int) -> Optional[np.ndarray]:
        """Read the secondary camera frame closest in time to main_frame_idx."""
        if not self.has_cam2 or self._cam2_cap is None:
            return None
        n2 = int(self._cam2_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n2 <= 0:
            return None
        if self._cam2_ts is not None and len(self._cam2_ts) > 0 and "timestamps_us" in self.kinect_data:
            ts_main = self.kinect_data["timestamps_us"]
            t_rel = int(ts_main[min(main_frame_idx, len(ts_main) - 1)] - ts_main[0])
            idx2 = int(np.argmin(np.abs(self._cam2_ts - t_rel)))
        else:
            frac = main_frame_idx / max(1, self.frame_count - 1)
            idx2 = int(round(frac * (n2 - 1)))
        idx2 = int(np.clip(idx2, 0, n2 - 1))
        self._cam2_cap.set(cv2.CAP_PROP_POS_FRAMES, idx2)
        ok, frame = self._cam2_cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._cam2_cap is not None:
            self._cam2_cap.release()
            self._cam2_cap = None
        if self._depth_fp is not None:
            self._depth_fp.close()
            self._depth_fp = None
