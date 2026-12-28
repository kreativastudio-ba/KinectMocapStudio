"""Real-Time Low-Latency UDP Live Link Streamer -> Blender 5.3+ (and external engines).

Streams 30 FPS Blender Z-Up root translation + 52 bone quaternions (wxyz) + 52 ARKit face
blendshapes over local UDP (default 127.0.0.1:9765) with < 0.3ms serialization overhead.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from app.exporter import C_WORLD_TO_BLENDER
from app.skeleton_def import ARKIT_BLENDSHAPES, BONE_NAMES


DEFAULT_LIVE_LINK_HOST = "127.0.0.1"
DEFAULT_LIVE_LINK_PORT = 9765


class LiveLinkStreamer:
    """Non-blocking local UDP broadcaster for real-time Blender 5.3 viewport mocap preview."""

    def __init__(self, host: str = DEFAULT_LIVE_LINK_HOST, port: int = DEFAULT_LIVE_LINK_PORT):
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None
        self._enabled = False
        self._seq = 0
        self._last_sent_t = 0.0

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool, host: Optional[str] = None, port: Optional[int] = None) -> None:
        if host:
            self.host = host
        if port is not None:
            self.port = int(port)
        self._enabled = bool(enabled)
        if self._enabled and self._sock is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)
        elif not self._enabled and self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def send_pose(
        self,
        root_pos_world: np.ndarray,
        local_quats_xyzw: np.ndarray,
        face_blendshapes: Optional[np.ndarray] = None,
        include_fingers: bool = True,
    ) -> bool:
        """Convert Studio Y-up pose -> Blender Z-up packet and broadcast over UDP."""
        if not self._enabled or self._sock is None:
            return False

        C = C_WORLD_TO_BLENDER
        CT = C.T
        rp_b = C @ np.asarray(root_pos_world, dtype=np.float64)

        n_b = len(BONE_NAMES) if include_fingers else 22
        q_in = np.asarray(local_quats_xyzw[:n_b], dtype=np.float64)
        norms = np.linalg.norm(q_in, axis=-1, keepdims=True)
        q_in = np.where(norms < 1e-6, np.array([0.0, 0.0, 0.0, 1.0]), q_in / np.maximum(norms, 1e-8))
        R_w = Rotation.from_quat(q_in).as_matrix()
        R_b = np.einsum("ij,bjk,kl->bil", C, R_w, CT)
        q_b = Rotation.from_matrix(R_b).as_quat()  # xyzw

        quats_dict: Dict[str, list] = {}
        for i in range(n_b):
            quats_dict[BONE_NAMES[i]] = [
                round(float(q_b[i, 3]), 4),
                round(float(q_b[i, 0]), 4),
                round(float(q_b[i, 1]), 4),
                round(float(q_b[i, 2]), 4),
            ]

        payload: Dict[str, object] = {
            "fmt": "KMS_LIVE_V1",
            "seq": self._seq,
            "ts": round(time.time(), 4),
            "root": [round(float(rp_b[0]), 4), round(float(rp_b[1]), 4), round(float(rp_b[2]), 4)],
            "quats": quats_dict,
        }
        if face_blendshapes is not None and len(face_blendshapes) == len(ARKIT_BLENDSHAPES):
            # Send only non-trivial face weights (>0.01) to keep UDP packets tiny (<4 KB)
            payload["face"] = {
                ARKIT_BLENDSHAPES[i]: round(float(face_blendshapes[i]), 3)
                for i in range(len(ARKIT_BLENDSHAPES))
                if float(face_blendshapes[i]) > 0.01
            }

        try:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._sock.sendto(raw, (self.host, self.port))
            self._seq += 1
            self._last_sent_t = time.perf_counter()
            return True
        except Exception:
            return False

    def close(self) -> None:
        self.set_enabled(False)
