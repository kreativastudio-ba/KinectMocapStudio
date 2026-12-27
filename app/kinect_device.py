"""Python ctypes interface to native kinect_bridge.dll (Kinect SDK 2.0)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import threading
import time
import numpy as np


COLOR_W, COLOR_H = 1920, 1080
DEPTH_W, DEPTH_H = 512, 424
JOINT_COUNT = 25
BODY_COUNT = 6


class _KinectBodyData(ctypes.Structure):
    _fields_ = [
        ("tracking_id", ctypes.c_uint64),
        ("body_slot", ctypes.c_int32),
        ("is_tracked", ctypes.c_int32),
        ("hand_left_state", ctypes.c_int32),
        ("hand_left_conf", ctypes.c_int32),
        ("hand_right_state", ctypes.c_int32),
        ("hand_right_conf", ctypes.c_int32),
        ("clipped_edges", ctypes.c_uint32),
        ("_pad0", ctypes.c_int32),
        ("joints_3d", (ctypes.c_float * 3) * JOINT_COUNT),
        ("joints_color_2d", (ctypes.c_float * 2) * JOINT_COUNT),
        ("joints_depth_2d", (ctypes.c_float * 2) * JOINT_COUNT),
        ("joints_quat", (ctypes.c_float * 4) * JOINT_COUNT),
        ("joints_state", ctypes.c_int32 * JOINT_COUNT),
    ]


class _KinectFrameOut(ctypes.Structure):
    _fields_ = [
        ("timestamp_us", ctypes.c_int64),
        ("color_bgra", ctypes.POINTER(ctypes.c_uint8)),
        ("depth", ctypes.POINTER(ctypes.c_uint16)),
        ("body_index", ctypes.POINTER(ctypes.c_uint8)),
        ("depth_to_color", ctypes.POINTER(ctypes.c_float)),
        ("floor_plane", ctypes.c_float * 4),
        ("body_count", ctypes.c_int32),
        ("has_floor", ctypes.c_int32),
        ("bodies", _KinectBodyData * BODY_COUNT),
    ]


@dataclass
class TrackedBody:
    tracking_id: int
    body_slot: int
    hand_left_state: int
    hand_right_state: int
    clipped_edges: int
    joints_3d: np.ndarray        # (25, 3) float32 meters (Kinect camera space)
    joints_color_2d: np.ndarray  # (25, 2) float32 px in 1920x1080
    joints_depth_2d: np.ndarray  # (25, 2) float32 px in 512x424
    joints_quat: np.ndarray      # (25, 4) float32 (x, y, z, w)
    joints_state: np.ndarray     # (25,) int32 (0=NotTracked, 1=Inferred, 2=Tracked)


@dataclass
class KinectFrame:
    timestamp_us: int
    color_bgr: np.ndarray           # (1080, 1920, 3) uint8
    depth: np.ndarray               # (424, 512) uint16 mm
    body_index: np.ndarray          # (424, 512) uint8 (0..5 or 255)
    floor_plane: Optional[np.ndarray]  # (4,) float32 (fx, fy, fz, fw) or None
    bodies: List[TrackedBody]
    depth_to_color: Optional[np.ndarray] = None  # (424, 512, 2) float32 when requested


def _find_bridge_dll() -> Path:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "native" / "bin" / "kinect_bridge.dll",
        root / "native" / "build" / "Release" / "kinect_bridge.dll",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"kinect_bridge.dll not found in {[str(c) for c in candidates]}. "
        "Build native/CMakeLists.txt first."
    )


class KinectDevice:
    """Thread-safe interface to Kinect v2 via native kinect_bridge.dll."""

    def __init__(self, dll_path: Optional[Path] = None):
        self._dll_path = dll_path or _find_bridge_dll()
        self._dll = ctypes.CDLL(str(self._dll_path))
        self._configure_signatures()
        self._handle: Optional[int] = None
        self._lock = threading.Lock()

        # Reusable native poll buffers
        self._bgra_buf = np.zeros((COLOR_H, COLOR_W, 4), dtype=np.uint8)
        self._depth_buf = np.zeros((DEPTH_H, DEPTH_W), dtype=np.uint16)
        self._bidx_buf = np.full((DEPTH_H, DEPTH_W), 255, dtype=np.uint8)
        self._d2c_buf = np.zeros((DEPTH_H, DEPTH_W, 2), dtype=np.float32)
        self._depth_table: Optional[np.ndarray] = None

        # Point cloud buffers
        self._max_pc = DEPTH_W * DEPTH_H
        self._pc_xyz = np.zeros((self._max_pc, 3), dtype=np.float32)
        self._pc_rgb = np.zeros((self._max_pc, 3), dtype=np.uint8)

    def _configure_signatures(self) -> None:
        d = self._dll
        d.kinect_create.argtypes = []
        d.kinect_create.restype = ctypes.c_void_p

        d.kinect_destroy.argtypes = [ctypes.c_void_p]
        d.kinect_destroy.restype = None

        d.kinect_is_available.argtypes = [ctypes.c_void_p]
        d.kinect_is_available.restype = ctypes.c_int32

        d.kinect_get_depth_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        d.kinect_get_depth_table.restype = ctypes.c_int32

        d.kinect_poll_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KinectFrameOut)]
        d.kinect_poll_frame.restype = ctypes.c_int32

        d.kinect_compute_point_cloud.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        d.kinect_compute_point_cloud.restype = ctypes.c_int32

        d.kinect_sample_3d_from_color_uv.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        d.kinect_sample_3d_from_color_uv.restype = ctypes.c_int32

    def open(self) -> bool:
        with self._lock:
            if self._handle:
                return True
            handle = self._dll.kinect_create()
            if not handle:
                return False
            self._handle = handle
            return True

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._dll.kinect_destroy(self._handle)
                self._handle = None

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    def is_available(self) -> bool:
        with self._lock:
            if not self._handle:
                return False
            return bool(self._dll.kinect_is_available(self._handle))

    def get_depth_table(self) -> Optional[np.ndarray]:
        """Return (424, 512, 2) float32 factory unit ray table (X/Z, Y/Z)."""
        if self._depth_table is not None:
            return self._depth_table
        with self._lock:
            if not self._handle:
                return None
            buf = np.zeros((DEPTH_H, DEPTH_W, 2), dtype=np.float32)
            ok = self._dll.kinect_get_depth_table(
                self._handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            )
            if ok:
                self._depth_table = buf
                return buf
        return None

    def poll_frame(self, include_d2c: bool = False) -> Optional[KinectFrame]:
        with self._lock:
            if not self._handle:
                return None

            out = _KinectFrameOut()
            out.color_bgra = self._bgra_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            out.depth = self._depth_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            out.body_index = self._bidx_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if include_d2c:
                out.depth_to_color = self._d2c_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                out.depth_to_color = ctypes.POINTER(ctypes.c_float)()

            res = self._dll.kinect_poll_frame(self._handle, ctypes.byref(out))
            if res != 1:
                return None

            # Copy snapshots out so caller owns immutable frame buffers
            color_bgr = np.ascontiguousarray(self._bgra_buf[:, :, :3])
            depth = self._depth_buf.copy()
            body_index = self._bidx_buf.copy()
            d2c = self._d2c_buf.copy() if include_d2c else None

            floor_plane = None
            if out.has_floor:
                floor_plane = np.array(out.floor_plane[:], dtype=np.float32)

            bodies: List[TrackedBody] = []
            for i in range(out.body_count):
                b = out.bodies[i]
                if not b.is_tracked:
                    continue
                j3d = np.ctypeslib.as_array(b.joints_3d).copy()
                jc2 = np.ctypeslib.as_array(b.joints_color_2d).copy()
                jd2 = np.ctypeslib.as_array(b.joints_depth_2d).copy()
                jqt = np.ctypeslib.as_array(b.joints_quat).copy()
                jst = np.ctypeslib.as_array(b.joints_state).copy()
                bodies.append(
                    TrackedBody(
                        tracking_id=int(b.tracking_id),
                        body_slot=int(b.body_slot),
                        hand_left_state=int(b.hand_left_state),
                        hand_right_state=int(b.hand_right_state),
                        clipped_edges=int(b.clipped_edges),
                        joints_3d=j3d,
                        joints_color_2d=jc2,
                        joints_depth_2d=jd2,
                        joints_quat=jqt,
                        joints_state=jst,
                    )
                )

            return KinectFrame(
                timestamp_us=int(out.timestamp_us),
                color_bgr=color_bgr,
                depth=depth,
                body_index=body_index,
                floor_plane=floor_plane,
                bodies=bodies,
                depth_to_color=d2c,
            )

    def compute_point_cloud(
        self, stride: int = 3, foreground_only: bool = False, target_body_slot: int = -1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute colored 3D point cloud from the latest polled frame in C++."""
        with self._lock:
            if not self._handle:
                return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
            count = self._dll.kinect_compute_point_cloud(
                self._handle,
                int(stride),
                1 if foreground_only else 0,
                int(target_body_slot),
                self._pc_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._pc_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._max_pc,
            )
            if count <= 0:
                return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
            return self._pc_xyz[:count].copy(), self._pc_rgb[:count].copy()

    def sample_3d_from_color_uv(
        self, uv: np.ndarray, target_body_slot: int = -1, patch_radius: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample robust foreground-masked median 3D coordinates for N color-space (u, v) points."""
        uv_arr = np.ascontiguousarray(uv, dtype=np.float32).reshape(-1, 2)
        n = len(uv_arr)
        out_xyz = np.zeros((n, 3), dtype=np.float32)
        out_valid = np.zeros((n,), dtype=np.uint8)
        with self._lock:
            if not self._handle or n == 0:
                return out_xyz, out_valid
            self._dll.kinect_sample_3d_from_color_uv(
                self._handle,
                uv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n),
                int(target_body_slot),
                int(patch_radius),
                out_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        return out_xyz, out_valid


def select_primary_body(bodies: List[TrackedBody]) -> Optional[TrackedBody]:
    """Pick the most central, closest, best-tracked person in frame."""
    if not bodies:
        return None
    if len(bodies) == 1:
        return bodies[0]

    def score(b: TrackedBody) -> float:
        tracked_joints = float(np.sum(b.joints_state == 2))
        sb = b.joints_3d[0]  # SpineBase
        dist = float(np.linalg.norm(sb)) if sb[2] > 0.1 else 10.0
        center_pen = abs(float(sb[0])) * 1.5
        return tracked_joints * 2.0 - dist - center_pen

    return max(bodies, key=score)
