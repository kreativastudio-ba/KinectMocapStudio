"""GVHMR (SIGGRAPH Asia) Temporal SMPL Transformer Engine for RTX 3060 CUDA.

Runs the full 3-stage GVHMR pipeline directly in pure PyTorch without requiring Linux-only
pytorch3d, DPVO, Hydra, Lightning, or license-gated SMPLX_NEUTRAL.npz files:
  1. ViTPose-H (ViT-Huge, flip-test) -> ultra-accurate (L, 17, 3) 2D keypoints
  2. HMR2.0a (ViT-Huge)              -> rich (L, 1024) visual feature sequence
  3. GVHMR NetworkEncoderRoPE        -> temporally coherent AMASS-trained 22-joint SMPL rotations
                                        + learned neural foot-contact probabilities!
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
import types
from typing import Callable, Dict, List, Optional, Tuple


@contextmanager
def _allow_full_checkpoint_load():
    """Temporarily default torch.load(weights_only=False) for legacy GVHMR/HMR2/ViTPose checkpoints."""
    import torch

    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load

import cv2
import numpy as np

from app.kinect_device import COLOR_H, COLOR_W
from app.recorder import TakeReader


GVHMR_HF_REPO = "camenduru/GVHMR"
GVHMR_FILES = {
    "gvhmr": ("gvhmr/gvhmr_siga24_release.ckpt", "gvhmr/gvhmr_siga24_release.ckpt"),
    "hmr2": ("hmr2/epoch=10-step=25000.ckpt", "hmr2/epoch=10-step=25000.ckpt"),
    "vitpose": ("vitpose/vitpose-h-multi-coco.pth", "vitpose/vitpose-h-multi-coco.pth"),
}

# Exact 1-to-1 mapping from SMPL 22 joints -> our Studio 52-bone names
# (SMPL canonical T-pose IS Y-up, +Z front, +X char-left — identical to STUDIO_BONES!)
SMPL22_TO_STUDIO: List[str] = [
    "Hips",           # 0: Pelvis (global_orient)
    "LeftUpperLeg",   # 1: L_Hip        (body_pose[0])
    "RightUpperLeg",  # 2: R_Hip        (body_pose[1])
    "Spine",          # 3: Spine1       (body_pose[2])
    "LeftLowerLeg",   # 4: L_Knee       (body_pose[3])
    "RightLowerLeg",  # 5: R_Knee       (body_pose[4])
    "Spine1",         # 6: Spine2       (body_pose[5])
    "LeftFoot",       # 7: L_Ankle      (body_pose[6])
    "RightFoot",      # 8: R_Ankle      (body_pose[7])
    "Spine2",         # 9: Spine3       (body_pose[8])
    "LeftToes",       # 10: L_Foot      (body_pose[9])
    "RightToes",      # 11: R_Foot      (body_pose[10])
    "Neck",           # 12: Neck        (body_pose[11])
    "LeftShoulder",   # 13: L_Collar    (body_pose[12])
    "RightShoulder",  # 14: R_Collar    (body_pose[13])
    "Head",           # 15: Head        (body_pose[14])
    "LeftUpperArm",   # 16: L_Shoulder  (body_pose[15])
    "RightUpperArm",  # 17: R_Shoulder  (body_pose[16])
    "LeftLowerArm",   # 18: L_Elbow     (body_pose[17])
    "RightLowerArm",  # 19: R_Elbow     (body_pose[18])
    "LeftHand",       # 20: L_Wrist     (body_pose[19])
    "RightHand",      # 21: R_Wrist     (body_pose[20])
]


@dataclass
class GVHMROutput:
    body_pose_aa: np.ndarray        # (L, 21, 3) float64 local SMPL axis-angle rotations
    global_orient_c_aa: np.ndarray  # (L, 3) float64 OpenCV camera-space root axis-angle
    global_orient_gv_aa: np.ndarray # (L, 3) float64 Gravity-View root axis-angle
    static_conf: np.ndarray         # (L, 6) float32 sigmoid contact probs [L_Ank, L_Toe, R_Ank, R_Toe, L_Wri, R_Wri]
    kp2d_std: np.ndarray            # (L, 17, 3) float32 ViTPose-H COCO-17 in un-mirrored 1080p space
    bbx_xys: np.ndarray             # (L, 3) float32
    betas: np.ndarray               # (L, 10) float32


# ---------------------------------------------------------------------------
# Pure-PyTorch SO(3) Shims (Replaces Linux-only pytorch3d.transforms cleanly!)
# ---------------------------------------------------------------------------
def _install_gvhmr_shims(gvhmr_repo_root: Path) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    repo_str = str(gvhmr_repo_root.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    # 1. Pure-PyTorch pytorch3d.transforms shim (exact algebraic match to PyTorch3D)
    if "pytorch3d.transforms" not in sys.modules:
        def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
            a1, a2 = d6[..., :3], d6[..., 3:]
            b1 = F.normalize(a1, dim=-1)
            b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
            b2 = F.normalize(b2, dim=-1)
            b3 = torch.cross(b1, b2, dim=-1)
            return torch.stack((b1, b2, b3), dim=-2)

        def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
            batch_dim = matrix.size()[:-2]
            return matrix[..., :2, :].clone().reshape(batch_dim + (6,))

        def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
            r, i, j, k = torch.unbind(quaternions, -1)
            two_s = 2.0 / (quaternions * quaternions).sum(-1).clamp(min=1e-12)
            o = torch.stack(
                (
                    1 - two_s * (j * j + k * k),
                    two_s * (i * j - k * r),
                    two_s * (i * k + j * r),
                    two_s * (i * j + k * r),
                    1 - two_s * (i * i + k * k),
                    two_s * (j * k - i * r),
                    two_s * (i * k - j * r),
                    two_s * (j * k + i * r),
                    1 - two_s * (i * i + j * j),
                ),
                -1,
            )
            return o.reshape(quaternions.shape[:-1] + (3, 3))

        def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
            ret = torch.zeros_like(x)
            pos = x > 0
            ret[pos] = torch.sqrt(x[pos])
            return ret

        def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
            batch_dim = matrix.shape[:-2]
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
                matrix.reshape(batch_dim + (9,)), dim=-1
            )
            q_abs = _sqrt_positive_part(
                torch.stack(
                    [
                        1.0 + m00 + m11 + m22,
                        1.0 + m00 - m11 - m22,
                        1.0 - m00 + m11 - m22,
                        1.0 - m00 - m11 + m22,
                    ],
                    dim=-1,
                )
            )
            quat_by_rijk = torch.stack(
                [
                    torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
                    torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
                    torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
                    torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
                ],
                dim=-2,
            )
            flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
            quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
            out = quat_candidates[
                F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
            ].reshape(batch_dim + (4,))
            return torch.where(out[..., 0:1] < 0, -out, out)

        def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
            norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
            half_angles = torch.atan2(norms, quaternions[..., :1])
            angles = 2 * half_angles
            eps = 1e-6
            small = angles.abs() < eps
            sin_half_over_angles = torch.empty_like(angles)
            sin_half_over_angles[~small] = torch.sin(half_angles[~small]) / angles[~small]
            sin_half_over_angles[small] = 0.5 - (angles[small] * angles[small]) / 48.0
            return quaternions[..., 1:] / sin_half_over_angles

        def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
            angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
            half_angles = angles * 0.5
            eps = 1e-6
            small = angles.abs() < eps
            sin_half_over_angles = torch.empty_like(angles)
            sin_half_over_angles[~small] = torch.sin(half_angles[~small]) / angles[~small]
            sin_half_over_angles[small] = 0.5 - (angles[small] * angles[small]) / 48.0
            return torch.cat([torch.cos(half_angles), axis_angle * sin_half_over_angles], dim=-1)

        def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
            return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))

        def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
            return quaternion_to_axis_angle(matrix_to_quaternion(matrix))

        def so3_exp_map(log_rot: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
            return axis_angle_to_matrix(log_rot)

        def so3_log_map(R: torch.Tensor, eps: float = 1e-4, cos_bound: float = 1e-4) -> torch.Tensor:
            return matrix_to_axis_angle(R)

        def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
            def _axis_rot(axis: str, angle: torch.Tensor) -> torch.Tensor:
                c, s = torch.cos(angle), torch.sin(angle)
                o, z = torch.ones_like(angle), torch.zeros_like(angle)
                if axis == "X":
                    m = (o, z, z, z, c, -s, z, s, c)
                elif axis == "Y":
                    m = (c, z, s, z, o, z, -s, z, c)
                else:
                    m = (c, -s, z, s, c, z, z, z, o)
                return torch.stack(m, dim=-1).reshape(angle.shape + (3, 3))

            mats = [_axis_rot(ax, euler_angles[..., i]) for i, ax in enumerate(convention)]
            return mats[0] @ mats[1] @ mats[2]

        p3d = types.ModuleType("pytorch3d")
        p3d_t = types.ModuleType("pytorch3d.transforms")
        for fn in (
            rotation_6d_to_matrix,
            matrix_to_rotation_6d,
            quaternion_to_matrix,
            matrix_to_quaternion,
            quaternion_to_axis_angle,
            axis_angle_to_quaternion,
            axis_angle_to_matrix,
            matrix_to_axis_angle,
            so3_exp_map,
            so3_log_map,
            euler_angles_to_matrix,
        ):
            setattr(p3d_t, fn.__name__, fn)
        p3d_ops = types.ModuleType("pytorch3d.ops")
        p3d_knn = types.ModuleType("pytorch3d.ops.knn")
        p3d_ops.knn = p3d_knn
        p3d.transforms = p3d_t
        p3d.ops = p3d_ops
        sys.modules["pytorch3d"] = p3d
        sys.modules["pytorch3d.transforms"] = p3d_t
        sys.modules["pytorch3d.ops"] = p3d_ops
        sys.modules["pytorch3d.ops.knn"] = p3d_knn

    # 2. Lightweight pytorch_lightning shim (HMR2 inherits from LightningModule, net_utils uses recursive_detach)
    if "pytorch_lightning" not in sys.modules:
        pl_mod = types.ModuleType("pytorch_lightning")
        pl_mod.__path__ = []
        pl_mod.LightningModule = nn.Module
        pl_util = types.ModuleType("pytorch_lightning.utilities")
        pl_util.__path__ = []
        pl_mem = types.ModuleType("pytorch_lightning.utilities.memory")
        pl_mem.recursive_detach = lambda x: x.detach() if hasattr(x, "detach") else x
        pl_util.memory = pl_mem
        pl_mod.utilities = pl_util
        sys.modules["pytorch_lightning"] = pl_mod
        sys.modules["pytorch_lightning.utilities"] = pl_util
        sys.modules["pytorch_lightning.utilities.memory"] = pl_mem

    # 3. Lightweight hmr4d.configs shim (avoids hydra-zen dependency when importing NetworkEncoderRoPE)
    if "hmr4d.configs" not in sys.modules:
        cfg_mod = types.ModuleType("hmr4d.configs")

        class _DummyStore:
            @staticmethod
            def store(*args, **kwargs):
                pass

        cfg_mod.MainStore = _DummyStore()
        cfg_mod.builds = lambda *args, **kwargs: None
        sys.modules["hmr4d.configs"] = cfg_mod

    # 4. Bypass hmr4d/utils/preproc/__init__.py (avoids unused ultralytics / SLAM imports)
    if "hmr4d.utils.preproc" not in sys.modules:
        preproc_pkg = types.ModuleType("hmr4d.utils.preproc")
        preproc_pkg.__path__ = [str((gvhmr_repo_root / "hmr4d" / "utils" / "preproc").resolve())]
        sys.modules["hmr4d.utils.preproc"] = preproc_pkg


# ---------------------------------------------------------------------------
# Checkpoint Management (Auto-downloads from HuggingFace camenduru/GVHMR)
# ---------------------------------------------------------------------------
def get_gvhmr_checkpoint_paths(models_dir: Path) -> Dict[str, Path]:
    models_dir = Path(models_dir)
    return {k: models_dir / rel_local for k, (_, rel_local) in GVHMR_FILES.items()}


def checkpoints_ready(models_dir: Path) -> bool:
    paths = get_gvhmr_checkpoint_paths(models_dir)
    return all(p.exists() and p.stat().st_size > 1_000_000 for p in paths.values())


def ensure_gvhmr_checkpoints(
    models_dir: Path,
    status_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Path]:
    """Download required GVHMR + HMR2 + ViTPose-H weights once into models/."""
    from huggingface_hub import hf_hub_download

    paths = get_gvhmr_checkpoint_paths(models_dir)
    for key, (hf_path, _) in GVHMR_FILES.items():
        dst = paths[key]
        if dst.exists() and dst.stat().st_size > 1_000_000:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if status_cb:
            status_cb(f"Downloading GVHMR weight ({key}: {dst.name})...")
        hf_hub_download(
            repo_id=GVHMR_HF_REPO,
            filename=hf_path,
            local_dir=str(models_dir),
        )
    return paths


# ---------------------------------------------------------------------------
# GVHMR Temporal SMPL Engine
# ---------------------------------------------------------------------------
class GVHMREngine:
    """Runs ViTPose-H -> HMR2.0a -> GVHMR RoPE Temporal Transformer on RTX 3060 CUDA."""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)
        self.models_dir = self.project_root / "models"
        self.gvhmr_root = self.project_root / "third_party" / "GVHMR"

    def is_available(self) -> Tuple[bool, str]:
        if not self.gvhmr_root.exists():
            return False, "third_party/GVHMR repo missing"
        try:
            import torch
            import timm
            import einops
            import yacs
        except ImportError as exc:
            return False, f"Missing package: {exc}"
        if not checkpoints_ready(self.models_dir):
            return True, "Ready (will download GVHMR weights on first run)"
        return True, f"GVHMR Ready ({'CUDA' if torch.cuda.is_available() else 'CPU'})"

    @staticmethod
    def _compute_bbx_xys_from_kinect(
        kd: Dict[str, np.ndarray],
        color_mirrored: bool,
        n_frames: int,
    ) -> np.ndarray:
        """Build temporally smooth square person crops (L, 3) [cx, cy, size] in un-mirrored 1080p space."""
        jc2 = kd["kinect_joints_color_2d"].astype(np.float64)
        jst = kd["kinect_joints_state"]

        raw = np.zeros((n_frames, 3), dtype=np.float64)
        valid = np.zeros((n_frames,), dtype=bool)
        for t in range(n_frames):
            ok = (jst[t] > 0) & np.isfinite(jc2[t, :, 0]) & np.isfinite(jc2[t, :, 1]) & (jc2[t, :, 0] > 1)
            if int(np.sum(ok)) >= 6:
                u = (COLOR_W - 1.0 - jc2[t, ok, 0]) if color_mirrored else jc2[t, ok, 0]
                v = jc2[t, ok, 1]
                x0, x1 = float(u.min()), float(u.max())
                y0, y1 = float(v.min()), float(v.max())
                # Add modest head-crown & foot margin so crops include full silhouette
                h = max(120.0, (y1 - y0) * 1.18)
                w = max(80.0, (x1 - x0) * 1.18)
                # Fit to HMR2 192x256 aspect ratio (0.75) then enlarge 1.22x
                ar = 192.0 / 256.0
                if w > ar * h:
                    h = w / ar
                else:
                    w = h * ar
                size = max(h, w) * 1.22
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1) - 0.03 * (y1 - y0)
                raw[t] = [cx, cy, size]
                valid[t] = True

        if not np.any(valid):
            raw[:] = [COLOR_W * 0.5, COLOR_H * 0.5, min(COLOR_W, COLOR_H) * 0.9]
        else:
            t_all = np.arange(n_frames, dtype=np.float64)
            t_ok = t_all[valid]
            for c in range(3):
                raw[:, c] = np.interp(t_all, t_ok, raw[valid, c])

        # Gentle moving-average smoothing on crop center & size to eliminate crop jitter
        if n_frames >= 7:
            k = np.ones(7) / 7.0
            for c in range(3):
                pad = np.pad(raw[:, c], 3, mode="edge")
                raw[:, c] = np.convolve(pad, k, mode="valid")
        return raw.astype(np.float32)

    def infer_take(
        self,
        reader: TakeReader,
        calib: Optional[Dict[str, np.ndarray]],
        color_mirrored: bool,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        frame_range: Optional[Tuple[int, int]] = None,
        max_chunk_frames: int = 1800,
        chunk_overlap: int = 120,
    ) -> Optional[GVHMROutput]:
        """Run ViTPose-H + HMR2.0a + GVHMR Temporal Transformer (with sliding-window chunking for unlimited length)."""
        import torch
        from scipy.spatial.transform import Rotation

        _install_gvhmr_shims(self.gvhmr_root)
        ckpts = ensure_gvhmr_checkpoints(
            self.models_dir,
            status_cb=lambda m: progress_cb(0, reader.frame_count, m) if progress_cb else None,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        total_frames = reader.frame_count
        if frame_range is not None:
            f_start = max(0, min(int(frame_range[0]), total_frames - 1))
            f_end = max(f_start, min(int(frame_range[1]), total_frames - 1))
        else:
            f_start, f_end = 0, total_frames - 1
        n_frames = f_end - f_start + 1
        kd = reader.kinect_data

        # 1. Compute smooth person crops (bbx_xys) in un-mirrored 1080p image coordinates
        bbx_xys_full = self._compute_bbx_xys_from_kinect(kd, color_mirrored, total_frames)
        bbx_xys_np = bbx_xys_full[f_start : f_end + 1]

        # 2. Extract 256x256 normalized RGB crops cleanly (uint8 RAM-efficient)
        from hmr4d.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD

        if progress_cb:
            progress_cb(0, n_frames, f"GVHMR [1/4]: Preparing {n_frames} un-mirrored 1080p person crops...")

        crops_list: List[np.ndarray] = []
        bbx_ds_list: List[np.ndarray] = []
        last_valid_bgr: Optional[np.ndarray] = None
        for local_t in range(n_frames):
            t = f_start + local_t
            if cancel_check and cancel_check():
                return None
            bgr = reader.read_rgb(t)
            if bgr is None:
                bgr = last_valid_bgr if last_valid_bgr is not None else np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
            else:
                last_valid_bgr = bgr
            if color_mirrored:
                bgr = cv2.flip(bgr, 1)
            rgb = bgr[:, :, ::-1]
            cx, cy, sz = float(bbx_xys_np[local_t, 0]), float(bbx_xys_np[local_t, 1]), float(bbx_xys_np[local_t, 2])
            # Anti-alias gently when downscaling large crops
            ds_fac = sz / 256.0 / 2.0
            if ds_fac > 1.1:
                rgb_in = cv2.GaussianBlur(rgb, (5, 5), (ds_fac - 1.0) / 2.0)
            else:
                rgb_in = rgb
            crop_img, bbx_eff = crop_and_resize(
                rgb_in, np.array([cx, cy], dtype=np.float32), sz, 256, enlarge_ratio=1.0
            )
            crops_list.append(crop_img)
            bbx_ds_list.append(bbx_eff)

        imgs_np = np.stack(crops_list, axis=0)  # (L, 256, 256, 3) uint8 RGB (4x smaller than float32!)
        bbx_xys = torch.from_numpy(np.stack(bbx_ds_list, axis=0)).float()  # (L, 3)
        del crops_list

        img_mean_dev = IMAGE_MEAN.to(device)
        img_std_dev = IMAGE_STD.to(device)

        def _batch_to_tensor(start: int, end: int) -> torch.Tensor:
            xb_u8 = torch.from_numpy(imgs_np[start:end]).to(device, non_blocking=True)
            return ((xb_u8.float() / 255.0 - img_mean_dev) / img_std_dev).permute(0, 3, 1, 2)

        batch_size = 16

        # 3. Stage 1: ViTPose-H (ViT-Huge with flip test!)
        if progress_cb:
            progress_cb(0, n_frames, "GVHMR [2/4]: Running ViTPose-H 2D Pose on RTX CUDA...")

        from hmr4d.utils.preproc.vitpose_pytorch import build_model
        from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps
        from hmr4d.utils.geo.flip_utils import flip_heatmap_coco17

        with _allow_full_checkpoint_load():
            vitpose_model = build_model("ViTPose_huge_coco_256x192", str(ckpts["vitpose"])).to(device).eval()
        kp2d_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for j in range(0, n_frames, batch_size):
                if cancel_check and cancel_check():
                    del vitpose_model
                    torch.cuda.empty_cache()
                    return None
                if progress_cb:
                    progress_cb(min(j + batch_size, n_frames), n_frames, f"GVHMR [2/4] ViTPose-H: {min(j + batch_size, n_frames)}/{n_frames}")
                xb = _batch_to_tensor(j, j + batch_size)[:, :, :, 32:224]
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    hm_cat = vitpose_model(torch.cat([xb, xb.flip(3)], dim=0))
                hm, hm_f = hm_cat.float().chunk(2)
                hm = 0.5 * (hm + flip_heatmap_coco17(hm_f))
                hm_np = hm.cpu().numpy()
                bb_b = bbx_xys[j : j + batch_size]
                center = bb_b[:, :2].numpy()
                scale = (torch.cat((bb_b[:, [2]] * 24.0 / 32.0, bb_b[:, [2]]), dim=1) / 200.0).numpy()
                preds, maxvals = keypoints_from_heatmaps(heatmaps=hm_np, center=center, scale=scale, use_udp=True)
                kp2d_chunks.append(torch.from_numpy(np.concatenate((preds, maxvals), axis=-1)).float())
        kp2d = torch.cat(kp2d_chunks, dim=0)  # (L, 17, 3)
        del vitpose_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 4. Stage 2: HMR2.0a (ViT-Huge visual feature encoder!)
        if progress_cb:
            progress_cb(0, n_frames, "GVHMR [3/4]: Extracting HMR2.0a ViT-H visual features on RTX CUDA...")

        from hmr4d.network.hmr2 import load_hmr2

        with _allow_full_checkpoint_load():
            hmr2_model = load_hmr2(checkpoint_path=str(ckpts["hmr2"])).to(device).eval()
        feat_chunks: List[torch.Tensor] = []
        with torch.no_grad():
            for j in range(0, n_frames, batch_size):
                if cancel_check and cancel_check():
                    del hmr2_model
                    torch.cuda.empty_cache()
                    return None
                if progress_cb:
                    progress_cb(min(j + batch_size, n_frames), n_frames, f"GVHMR [3/4] HMR2 ViT-H: {min(j + batch_size, n_frames)}/{n_frames}")
                xb = _batch_to_tensor(j, j + batch_size)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    feat = hmr2_model({"img": xb}, feat_mode=True)
                feat_chunks.append(feat.float().cpu())
        f_imgseq = torch.cat(feat_chunks, dim=0)  # (L, 1024)
        del hmr2_model, imgs_np
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 5. Stage 3: GVHMR Temporal Rotary Transformer (whole clip at once!)
        if progress_cb:
            progress_cb(n_frames, n_frames, "GVHMR [4/4]: Running Temporal SMPL Rotary Transformer on RTX CUDA...")

        from hmr4d.network.gvhmr.relative_transformer import NetworkEncoderRoPE
        from hmr4d.model.gvhmr.utils import stats_compose
        from hmr4d.utils.geo.hmr_cam import compute_bbox_info_bedlam, normalize_kp2d
        from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

        denoiser = NetworkEncoderRoPE().to(device).eval()
        with _allow_full_checkpoint_load():
            ckpt = torch.load(str(ckpts["gvhmr"]), map_location="cpu")
        sd_raw = ckpt["state_dict"]
        prefix = "pipeline.denoiser3d."
        sd_net = {k[len(prefix) :]: v for k, v in sd_raw.items() if k.startswith(prefix)}
        missing, unexpected = denoiser.load_state_dict(sd_net, strict=False)
        if missing:
            raise RuntimeError(f"GVHMR denoiser missing weights: {missing[:5]}")

        # Exact Kinect calibrated camera intrinsics K_fullimg!
        if calib is not None and float(calib.get("fit_rms_px", [99.0])[0]) < 10.0:
            K_np = calib["K_color"].astype(np.float32)
        else:
            K_np = np.array([[1065.0, 0.0, 960.0], [0.0, 1065.0, 535.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        K_fullimg = torch.from_numpy(K_np)[None, None].expand(1, n_frames, 3, 3).to(device)
        obs_all = normalize_kp2d(kp2d[None], bbx_xys[None])
        cliff_all = compute_bbox_info_bedlam(bbx_xys[None].to(device), K_fullimg).cpu()
        stats = stats_compose.MM_V1_AMASS_LOCAL_BEDLAM_CAM
        mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=device)

        def _run_denoiser_slice(s0: int, s1: int):
            ln = s1 - s0
            f_cam_angvel = torch.zeros((1, ln, 6), dtype=torch.float32, device=device)
            with torch.no_grad():
                out = denoiser(
                    length=torch.tensor([ln], device=device),
                    obs=obs_all[:, s0:s1].to(device),
                    f_cliffcam=cliff_all[:, s0:s1].to(device),
                    f_cam_angvel=f_cam_angvel,
                    f_imgseq=f_imgseq[None, s0:s1].to(device),
                )
                x = out["pred_x"] * std + mean
                bp_aa = matrix_to_axis_angle(rotation_6d_to_matrix(x[:, :, :126].reshape(1, ln, 21, 6)))[0].cpu().numpy().astype(np.float64)
                bt = x[:, :, 126:136][0].cpu().numpy().astype(np.float32)
                goc_aa = matrix_to_axis_angle(rotation_6d_to_matrix(x[:, :, 136:142]))[0].cpu().numpy().astype(np.float64)
                gogv_aa = matrix_to_axis_angle(rotation_6d_to_matrix(x[:, :, 142:148]))[0].cpu().numpy().astype(np.float64)
                sc = torch.sigmoid(out["static_conf_logits"])[0].cpu().numpy().astype(np.float32)
            return bp_aa, goc_aa, gogv_aa, sc, bt

        def _blend_aa(prev_aa: np.ndarray, next_aa: np.ndarray, w_next: float) -> np.ndarray:
            q0 = Rotation.from_rotvec(prev_aa).as_quat()
            q1 = Rotation.from_rotvec(next_aa).as_quat()
            if float(np.dot(q0, q1)) < 0.0:
                q1 = -q1
            qb = (1.0 - w_next) * q0 + w_next * q1
            qb /= max(float(np.linalg.norm(qb)), 1e-8)
            return Rotation.from_quat(qb).as_rotvec()

        chunk_sz = max(240, min(int(max_chunk_frames), 3600))
        ov = max(16, min(int(chunk_overlap), chunk_sz // 4))

        if n_frames <= chunk_sz:
            body_pose_aa, global_orient_c_aa, global_orient_gv_aa, static_conf, betas_np = _run_denoiser_slice(0, n_frames)
        else:
            # Sliding-window overlapping chunk inference for unlimited take lengths (>4,096 frames!)
            body_pose_aa = np.zeros((n_frames, 21, 3), dtype=np.float64)
            global_orient_c_aa = np.zeros((n_frames, 3), dtype=np.float64)
            global_orient_gv_aa = np.zeros((n_frames, 3), dtype=np.float64)
            static_conf = np.zeros((n_frames, 6), dtype=np.float32)
            betas_np = np.zeros((n_frames, 10), dtype=np.float32)

            starts: List[int] = []
            cur = 0
            while cur < n_frames:
                starts.append(cur)
                if cur + chunk_sz >= n_frames:
                    break
                cur += (chunk_sz - ov)

            for ci, s0 in enumerate(starts):
                s1 = min(n_frames, s0 + chunk_sz)
                if progress_cb:
                    progress_cb(s1, n_frames, f"GVHMR [4/4] Chunk {ci + 1}/{len(starts)} ({s0}-{s1}/{n_frames})...")
                bp_c, goc_c, gogv_c, sc_c, bt_c = _run_denoiser_slice(s0, s1)
                if ci == 0:
                    body_pose_aa[s0:s1] = bp_c
                    global_orient_c_aa[s0:s1] = goc_c
                    global_orient_gv_aa[s0:s1] = gogv_c
                    static_conf[s0:s1] = sc_c
                    betas_np[s0:s1] = bt_c
                else:
                    prev_end = starts[ci - 1] + chunk_sz
                    ov_len = max(0, min(prev_end, s1) - s0)
                    for k in range(ov_len):
                        w = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (ov_len + 1))
                        g_idx = s0 + k
                        global_orient_c_aa[g_idx] = _blend_aa(global_orient_c_aa[g_idx], goc_c[k], w)
                        global_orient_gv_aa[g_idx] = _blend_aa(global_orient_gv_aa[g_idx], gogv_c[k], w)
                        for j_i in range(21):
                            body_pose_aa[g_idx, j_i] = _blend_aa(body_pose_aa[g_idx, j_i], bp_c[k, j_i], w)
                        static_conf[g_idx] = (1.0 - w) * static_conf[g_idx] + w * sc_c[k]
                        betas_np[g_idx] = (1.0 - w) * betas_np[g_idx] + w * bt_c[k]
                    if ov_len < (s1 - s0):
                        body_pose_aa[s0 + ov_len : s1] = bp_c[ov_len:]
                        global_orient_c_aa[s0 + ov_len : s1] = goc_c[ov_len:]
                        global_orient_gv_aa[s0 + ov_len : s1] = gogv_c[ov_len:]
                        static_conf[s0 + ov_len : s1] = sc_c[ov_len:]
                        betas_np[s0 + ov_len : s1] = bt_c[ov_len:]

        del denoiser
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return GVHMROutput(
            body_pose_aa=body_pose_aa,
            global_orient_c_aa=global_orient_c_aa,
            global_orient_gv_aa=global_orient_gv_aa,
            static_conf=static_conf,
            kp2d_std=kp2d.numpy().astype(np.float32),
            bbx_xys=bbx_xys.numpy().astype(np.float32),
            betas=betas_np,
        )
