"""Animation Exporters: BVH (52-bone / 22-bone), Lossless Studio .mocap.json, and 1-Click Blender 5.3 Launch."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from app.skeleton_def import (
    ARKIT_BLENDSHAPES,
    BONE_INDEX,
    BONE_NAMES,
    MIXAMO_BONE_MAP,
    PARENT_INDICES,
    RAGE_PED_BONE_MAP,
    STUDIO_BONES,
)


# Studio Y-Up (+X left, +Y up, +Z front) -> Blender Z-Up (+X left, -Y front, +Z up)
# Proper +90 deg rotation around X (det = +1)
C_WORLD_TO_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def find_blender_executable() -> Optional[Path]:
    """Locate newest installed Blender executable on Windows (prefers Blender 5.x)."""
    base = Path("C:/Program Files/Blender Foundation")
    if base.exists():
        dirs = sorted(base.glob("Blender*"), key=lambda p: p.name, reverse=True)
        for d in dirs:
            exe = d / "blender.exe"
            if exe.exists():
                return exe
    return None


def _build_children_map(include_fingers: bool) -> Dict[int, List[int]]:
    children: Dict[int, List[int]] = {}
    for i, b in enumerate(STUDIO_BONES):
        if b.is_finger and not include_fingers:
            continue
        p = PARENT_INDICES[i]
        children.setdefault(p, []).append(i)
    return children


def _wrap_nearest(angle: float, ref: float) -> float:
    return angle + 360.0 * round((ref - angle) / 360.0)


def quats_to_continuous_euler_zxy(q_seq: np.ndarray) -> np.ndarray:
    """Convert (T, 4) xyzw quaternions to smooth, gimbal-safe intrinsic ZXY Euler degrees.

    Evaluates BOTH mathematically identical intrinsic ZXY branches:
      Branch A: (z, x, y)
      Branch B: (z + 180, 180 - x, y + 180)
    and selects the minimum-step continuous branch at each frame (prevents +/-180 deg flips
    and runaway +/-3600 deg winding while preserving Rz(e0) @ Rx(e1) @ Ry(e2) == R(q) exactly!).
    """
    n = len(q_seq)
    norms = np.linalg.norm(q_seq, axis=-1, keepdims=True)
    bad = norms[:, 0] < 1e-6
    q_safe = np.where(bad[:, None], np.array([0.0, 0.0, 0.0, 1.0]), q_seq / np.maximum(norms, 1e-8))
    # Enforce hemisphere continuity first
    for t in range(1, n):
        if float(np.dot(q_safe[t], q_safe[t - 1])) < 0.0:
            q_safe[t] = -q_safe[t]

    raw = Rotation.from_quat(q_safe).as_euler("ZXY", degrees=True)
    out = np.zeros((n, 3), dtype=np.float64)
    # Frame 0: pick whichever equivalent branch has smaller overall angle magnitude (avoids -179 deg rest)
    a0 = raw[0].copy()
    b0 = np.array([_wrap_nearest(a0[0] + 180.0, 0.0), _wrap_nearest(180.0 - a0[1], 0.0), _wrap_nearest(a0[2] + 180.0, 0.0)])
    a0 = np.array([_wrap_nearest(v, 0.0) for v in a0])
    out[0] = b0 if float(np.sum(b0 * b0)) < float(np.sum(a0 * a0)) else a0

    for t in range(1, n):
        prev = out[t - 1]
        z, x, y = float(raw[t, 0]), float(raw[t, 1]), float(raw[t, 2])
        # Near gimbal lock (|x| > 89.2 deg), lock Y to prev[2] and absorb total twist into Z
        if abs(x) > 89.2:
            sgn = 1.0 if x > 0 else -1.0
            # At x = +90: Rz(z)*Rx(90)*Ry(y) depends only on (z - y); at x = -90: depends only on (z + y)
            # Check both branches cleanly against exact matrix
            y_hold = prev[2]
            z_adj = (z + sgn * (y_hold - y)) if sgn > 0 else (z - (y_hold - y))
            cand_g = np.array([_wrap_nearest(z_adj, prev[0]), _wrap_nearest(x, prev[1]), y_hold])
            # Verify exact matrix match before accepting gimbal-hold candidate
            R_tgt = Rotation.from_quat(q_safe[t]).as_matrix()
            R_g = Rotation.from_euler("ZXY", cand_g, degrees=True).as_matrix()
            if float(np.linalg.norm(R_tgt - R_g)) < 1e-2:
                out[t] = cand_g
                continue

        cand_a = np.array([_wrap_nearest(z, prev[0]), _wrap_nearest(x, prev[1]), _wrap_nearest(y, prev[2])])
        cand_b = np.array([
            _wrap_nearest(z + 180.0, prev[0]),
            _wrap_nearest(180.0 - x, prev[1]),
            _wrap_nearest(y + 180.0, prev[2]),
        ])
        da = float(np.sum((cand_a - prev) ** 2))
        db = float(np.sum((cand_b - prev) ** 2))
        out[t] = cand_b if db < da else cand_a
    return out


def _map_trim_bounds(solved: Dict[str, np.ndarray], trim_in: int, trim_out: Optional[int]) -> Tuple[int, int]:
    """Map raw timeline trim_in/trim_out indices to solved array indices (handles FPS resampling seamlessly)."""
    n_total = len(solved["root_positions"])
    if "source_frame_map" in solved:
        fmap = np.asarray(solved["source_frame_map"], dtype=np.int32)
        if len(fmap) > 0:
            r0 = int(np.clip(trim_in, 0, len(fmap) - 1))
            r1 = int(np.clip(len(fmap) - 1 if trim_out is None else trim_out, r0, len(fmap) - 1))
            t0 = int(np.clip(fmap[r0], 0, max(0, n_total - 1)))
            t1 = int(np.clip(fmap[r1], t0, max(0, n_total - 1)))
            return t0, t1
    t0 = int(np.clip(trim_in, 0, max(0, n_total - 1)))
    t1 = int(np.clip(n_total - 1 if trim_out is None else trim_out, t0, max(0, n_total - 1)))
    return t0, t1


def export_bvh(
    solved: Dict[str, np.ndarray],
    out_path: Path,
    trim_in: int = 0,
    trim_out: Optional[int] = None,
    include_fingers: bool = True,
    scale: float = 100.0,
) -> Path:
    """Export solved animation to standard BVH (intrinsic ZXY Euler, unwrapped curves).

    scale=100.0 exports centimeters (standard MotionBuilder/Maya/Blender BVH default);
    scale=1.0 exports meters.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(solved["fps"])
    root_pos = np.asarray(solved["root_positions"], dtype=np.float64)
    local_quats = np.asarray(solved["local_quats"], dtype=np.float64)  # (N, 52, 4) xyzw
    bone_offsets = np.asarray(solved["bone_offsets"], dtype=np.float64)  # (52, 3) meters
    bone_lengths = np.asarray(solved["bone_lengths"], dtype=np.float64)  # (52,) meters

    t0, t1 = _map_trim_bounds(solved, trim_in, trim_out)
    sl = slice(t0, t1 + 1)

    root_pos = root_pos[sl] * scale
    local_quats = local_quats[sl]
    n_frames = len(root_pos)

    children_map = _build_children_map(include_fingers)
    dfs_order: List[int] = []
    lines: List[str] = ["HIERARCHY"]

    def emit_joint(idx: int, indent: int, is_root: bool = False) -> None:
        dfs_order.append(idx)
        b = STUDIO_BONES[idx]
        pad = "  " * indent
        kind = "ROOT" if is_root else "JOINT"
        off = bone_offsets[idx] * scale
        if is_root:
            off = np.zeros(3)
        lines.append(f"{pad}{kind} {b.name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET {off[0]:.5f} {off[1]:.5f} {off[2]:.5f}")
        if is_root:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")

        kids = children_map.get(idx, [])
        if kids:
            for k in kids:
                emit_joint(k, indent + 1, is_root=False)
        else:
            tail_off = np.asarray(b.rest_dir, dtype=np.float64) * float(bone_lengths[idx]) * scale
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET {tail_off[0]:.5f} {tail_off[1]:.5f} {tail_off[2]:.5f}")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    emit_joint(0, 0, is_root=True)

    # Precompute smooth, gimbal-safe intrinsic ZXY Euler angles for every bone in DFS order
    euler_channels = np.zeros((n_frames, len(dfs_order), 3), dtype=np.float64)
    for col, bidx in enumerate(dfs_order):
        euler_channels[:, col, :] = quats_to_continuous_euler_zxy(local_quats[:, bidx, :])

    lines.append("MOTION")
    lines.append(f"Frames: {n_frames}")
    lines.append(f"Frame Time: {1.0 / max(fps, 1.0):.6f}")

    for t in range(n_frames):
        vals: List[str] = [
            f"{root_pos[t, 0]:.5f}",
            f"{root_pos[t, 1]:.5f}",
            f"{root_pos[t, 2]:.5f}",
        ]
        for col in range(len(dfs_order)):
            ez, ex, ey = euler_channels[t, col]
            vals.append(f"{ez:.4f}")
            vals.append(f"{ex:.4f}")
            vals.append(f"{ey:.4f}")
        lines.append(" ".join(vals))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def export_mocap_json(
    solved: Dict[str, np.ndarray],
    out_path: Path,
    take_name: str = "KinectMocapTake",
    trim_in: int = 0,
    trim_out: Optional[int] = None,
    include_fingers: bool = True,
    include_face: bool = True,
    audio_path: Optional[Path] = None,
) -> Path:
    """Export lossless Studio animation package (.mocap.json) for the Blender 5.3 / RAGE Add-on.

    Stores:
      - Exact actor-calibrated T-pose bone heads & tails in Blender Z-Up (meters, floor Z=0)
      - Exact world-delta & parent-relative rotations in Blender Z-Up (quaternions w,x,y,z — zero gimbal lock!)
      - Root translation in Blender Z-Up meters
      - Foot contact tracks
      - All 52 ARKit facial blendshapes per frame
      - Built-in RAGE / GTA ped & Mixamo bone mapping presets
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(solved["fps"])
    root_pos_w = np.asarray(solved["root_positions"], dtype=np.float64)
    local_quats_w = np.asarray(solved["local_quats"], dtype=np.float64)  # (N, 52, 4) xyzw
    bone_offsets_w = np.asarray(solved["bone_offsets"], dtype=np.float64)
    bone_lengths = np.asarray(solved["bone_lengths"], dtype=np.float64)
    foot_contacts = np.asarray(solved.get("foot_contacts", np.zeros((len(root_pos_w), 2))), dtype=np.float64)
    face_bs = np.asarray(
        solved.get("face_blendshapes", np.zeros((len(root_pos_w), len(ARKIT_BLENDSHAPES)))),
        dtype=np.float64,
    )
    face_valid = np.asarray(solved.get("face_valid", np.zeros((len(root_pos_w),), dtype=bool)), dtype=bool)

    t0, t1 = _map_trim_bounds(solved, trim_in, trim_out)
    sl = slice(t0, t1 + 1)
    audio_offset_sec = float(t0) / max(fps, 1.0)

    root_pos_w = root_pos_w[sl]
    local_quats_w = local_quats_w[sl]
    foot_contacts = foot_contacts[sl]
    face_bs = face_bs[sl]
    face_valid = face_valid[sl]
    n_frames = len(root_pos_w)

    # Compute T-pose rest head & tail positions in Studio Y-up (root at origin) -> Blender Z-up
    rest_heads_w = np.zeros((len(STUDIO_BONES), 3), dtype=np.float64)
    rest_tails_w = np.zeros((len(STUDIO_BONES), 3), dtype=np.float64)
    for i, b in enumerate(STUDIO_BONES):
        p = PARENT_INDICES[i]
        if p < 0:
            rest_heads_w[i] = np.zeros(3)
        else:
            rest_heads_w[i] = rest_heads_w[p] + bone_offsets_w[i]
        rest_tails_w[i] = rest_heads_w[i] + np.asarray(b.rest_dir, dtype=np.float64) * float(bone_lengths[i])

    # Shift rest pose upward so resting heels/soles sit cleanly on floor Z=0!
    min_y_rest = min(rest_heads_w[BONE_INDEX["LeftFoot"], 1], rest_heads_w[BONE_INDEX["RightFoot"], 1]) - 0.06
    rest_hips_y = -min_y_rest
    rest_heads_w[:, 1] += rest_hips_y
    rest_tails_w[:, 1] += rest_hips_y

    # Convert rest heads/tails and root motion to Blender Z-up
    rest_heads_b = (rest_heads_w @ C_WORLD_TO_BLENDER.T)
    rest_tails_b = (rest_tails_w @ C_WORLD_TO_BLENDER.T)
    root_pos_b = (root_pos_w @ C_WORLD_TO_BLENDER.T)
    # Root displacement relative to rest Hips height
    rest_hips_b = rest_heads_b[0].copy()

    # Convert each bone's parent-relative rotation L_w into Blender Z-up: L_b = C @ L_w @ C^T
    # Stored as quaternion (w, x, y, z) matching Blender's mathutils.Quaternion order!
    kept_indices = [i for i, b in enumerate(STUDIO_BONES) if (include_fingers or not b.is_finger)]
    bones_meta = []
    local_quats_b_wxyz: Dict[str, List[List[float]]] = {}

    C = C_WORLD_TO_BLENDER
    CT = C.T
    for i in kept_indices:
        b = STUDIO_BONES[i]
        bones_meta.append(
            {
                "name": b.name,
                "parent": b.parent,
                "head": [round(float(x), 6) for x in rest_heads_b[i]],
                "tail": [round(float(x), 6) for x in rest_tails_b[i]],
                "length": round(float(bone_lengths[i]), 6),
                "is_finger": bool(b.is_finger),
            }
        )
        q_w = local_quats_w[:, i, :]
        norms = np.linalg.norm(q_w, axis=-1, keepdims=True)
        q_w = np.where(norms < 1e-6, np.array([0.0, 0.0, 0.0, 1.0]), q_w / np.maximum(norms, 1e-8))
        R_w = Rotation.from_quat(q_w).as_matrix()  # (T, 3, 3)
        R_b = np.einsum("ij,tjk,kl->til", C, R_w, CT)
        q_b_xyzw = Rotation.from_matrix(R_b).as_quat()
        # Enforce hemisphere continuity
        for t in range(1, n_frames):
            if np.dot(q_b_xyzw[t], q_b_xyzw[t - 1]) < 0.0:
                q_b_xyzw[t] = -q_b_xyzw[t]
        # Reorder to Blender (w, x, y, z)
        q_b_wxyz = np.column_stack([q_b_xyzw[:, 3], q_b_xyzw[:, 0], q_b_xyzw[:, 1], q_b_xyzw[:, 2]])
        local_quats_b_wxyz[b.name] = [[round(float(v), 6) for v in row] for row in q_b_wxyz]

    payload = {
        "format": "KinectMocapStudio",
        "version": "2.0",
        "take_name": take_name,
        "fps": round(fps, 3),
        "frame_count": int(n_frames),
        "coordinate_system": "blender_z_up",
        "audio_wav": str(Path(audio_path).resolve()) if (audio_path is not None and Path(audio_path).exists()) else "",
        "audio_offset_sec": round(audio_offset_sec, 4),
        "rest_hips_pos": [round(float(v), 6) for v in rest_hips_b],
        "bones": bones_meta,
        "root_positions": [[round(float(v), 6) for v in row] for row in root_pos_b],
        "local_quats_wxyz": local_quats_b_wxyz,
        "foot_contacts": [[round(float(v), 4) for v in row] for row in foot_contacts],
        "include_face": bool(include_face and np.any(face_valid)),
        "face_blendshape_names": ARKIT_BLENDSHAPES,
        "face_blendshapes": (
            [[round(float(v), 4) for v in row] for row in face_bs]
            if include_face
            else []
        ),
        "presets": {
            "RAGE_Ped": RAGE_PED_BONE_MAP,
            "Mixamo": MIXAMO_BONE_MAP,
        },
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def launch_in_blender(mocap_json_path: Path, addon_path: Path) -> Tuple[bool, str]:
    """Open exported take directly inside Blender 5.3 with the Kinect Mocap Studio Add-on active."""
    blender_exe = find_blender_executable()
    if blender_exe is None:
        return False, "Blender executable not found in C:\\Program Files\\Blender Foundation\\"

    mocap_json_path = Path(mocap_json_path).resolve()
    addon_path = Path(addon_path).resolve()
    boot_script = mocap_json_path.parent / "_launch_in_blender.py"
    boot_code = f"""
import sys, importlib.util, bpy
addon_path = r"{addon_path}"
spec = importlib.util.spec_from_file_location("kinect_mocap_studio_blender", addon_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["kinect_mocap_studio_blender"] = mod
spec.loader.exec_module(mod)
try:
    mod.register()
except Exception:
    pass
mod.import_mocap_json(r"{mocap_json_path}")
"""
    boot_script.write_text(boot_code.strip() + "\n", encoding="utf-8")
    subprocess.Popen([str(blender_exe), "--python", str(boot_script)])
    return True, f"Launched {blender_exe.parent.name} with {mocap_json_path.name}"


def export_via_blender_headless(
    mocap_json_path: Path,
    out_path: Path,
    addon_path: Path,
    fmt: str = "fbx",
) -> Tuple[bool, str]:
    """Export a clean 52-bone animated .FBX or .GLB (glTF 2.0) directly via headless Blender 5.3."""
    blender_exe = find_blender_executable()
    if blender_exe is None:
        return False, "Blender executable not found in C:\\Program Files\\Blender Foundation\\"

    mocap_json_path = Path(mocap_json_path).resolve()
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    addon_path = Path(addon_path).resolve()
    fmt_l = fmt.lower().strip(".")

    script_p = mocap_json_path.parent / f"_headless_export_{fmt_l}.py"
    if fmt_l == "glb":
        exp_call = (
            f'bpy.ops.export_scene.gltf(filepath=r"{out_path}", export_format="GLB", '
            f'use_selection=True, export_animations=True)'
        )
    else:
        exp_call = f'mod.export_rage_ready_fbx(bpy.context, arm, r"{out_path}", lock_30fps=False)'

    code = f"""
import sys, importlib.util, bpy
spec = importlib.util.spec_from_file_location("kinect_mocap_studio_blender", r"{addon_path}")
mod = importlib.util.module_from_spec(spec)
sys.modules["kinect_mocap_studio_blender"] = mod
spec.loader.exec_module(mod)
try:
    mod.register()
except Exception:
    pass
arm = mod.import_mocap_json(r"{mocap_json_path}")
bpy.ops.object.select_all(action="DESELECT")
arm.select_set(True)
bpy.context.view_layer.objects.active = arm
{exp_call}
print("HEADLESS_EXPORT_OK:", r"{out_path}")
"""
    script_p.write_text(code.strip() + "\n", encoding="utf-8")
    try:
        res = subprocess.run(
            [str(blender_exe), "--background", "--factory-startup", "--python", str(script_p)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000:
            return True, f"Exported {out_path.name} ({out_path.stat().st_size // 1024} KB)"
        err = (res.stderr or res.stdout or "Unknown Blender export error").strip()[-400:]
        return False, f"Blender {fmt_l.upper()} export failed: {err}"
    except Exception as exc:
        return False, f"Blender {fmt_l.upper()} export error: {exc}"
    finally:
        script_p.unlink(missing_ok=True)
