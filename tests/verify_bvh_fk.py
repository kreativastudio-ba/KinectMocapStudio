"""Independent BVH Forward Kinematics (R = Rz * Rx * Ry) Verifier.

Parses a raw .bvh file from scratch (without touching solver internals) and checks:
  1. 3D Arm forward depth (+Z > +0.15 m in Hips-local space relative to Spine2 when reaching/dabbing)
  2. Head upright near Neck at rest & max frame-to-frame angular step < 25 deg (no 3600-deg spin)
  3. Spine / Spine1 / Spine2 active (not frozen [0,0,0]) & Neck / Clavicles full 3D (not 1-axis)
  4. LeftLowerLeg / RightLowerLeg axial shin twist < 20 deg (not 180 deg) & forearm roll bounded
  5. Clean finger curls (no 178-deg Thumb flip) & ZERO > 45 deg/frame jumps on any arm or finger joint
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation


def _rot_axis(axis: str, deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "Z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(axis)


def parse_bvh(path: Path):
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    joints: List[dict] = []
    stack: List[int] = []
    in_end = False
    ch_cursor = 0
    motion_idx = -1

    for idx, line in enumerate(lines):
        if line == "MOTION":
            motion_idx = idx
            break
        toks = line.split()
        head = toks[0]
        if head in ("ROOT", "JOINT"):
            parent = stack[-1] if stack else -1
            j = {
                "name": toks[1],
                "parent": parent,
                "offset": np.zeros(3, dtype=np.float64),
                "channels": [],
                "ch_start": ch_cursor,
                "end_offset": None,
            }
            joints.append(j)
            stack.append(len(joints) - 1)
            in_end = False
        elif head == "End":
            in_end = True
            stack.append(-999)
        elif head == "OFFSET":
            off = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
            if in_end:
                # Attach end-site offset to parent joint
                for p in reversed(stack):
                    if p >= 0:
                        joints[p]["end_offset"] = off
                        break
            else:
                joints[stack[-1]]["offset"] = off
        elif head == "CHANNELS":
            n_ch = int(toks[1])
            chs = toks[2 : 2 + n_ch]
            joints[stack[-1]]["channels"] = chs
            joints[stack[-1]]["ch_start"] = ch_cursor
            ch_cursor += n_ch
        elif head == "}":
            popped = stack.pop()
            if popped == -999:
                in_end = False

    n_frames = int(lines[motion_idx + 1].split(":")[1].strip())
    frame_time = float(lines[motion_idx + 2].split(":")[1].strip())
    data = np.array([[float(x) for x in lines[motion_idx + 3 + t].split()] for t in range(n_frames)], dtype=np.float64)
    return joints, frame_time, data


def run_fk(joints: List[dict], data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact intrinsic FK: R_local = R_ch0 @ R_ch1 @ R_ch2 per BVH CHANNELS header."""
    n_frames = len(data)
    n_j = len(joints)
    world_pos = np.zeros((n_frames, n_j, 3), dtype=np.float64)
    world_rot = np.zeros((n_frames, n_j, 3, 3), dtype=np.float64)
    local_rot = np.zeros((n_frames, n_j, 3, 3), dtype=np.float64)

    for t in range(n_frames):
        row = data[t]
        for i, j in enumerate(joints):
            cs = j["ch_start"]
            pos_off = np.zeros(3, dtype=np.float64)
            R = np.eye(3, dtype=np.float64)
            for k, ch in enumerate(j["channels"]):
                val = row[cs + k]
                if ch == "Xposition":
                    pos_off[0] = val
                elif ch == "Yposition":
                    pos_off[1] = val
                elif ch == "Zposition":
                    pos_off[2] = val
                elif ch.endswith("rotation"):
                    R = R @ _rot_axis(ch[0], val)
            local_rot[t, i] = R
            p = j["parent"]
            if p < 0:
                world_pos[t, i] = j["offset"] + pos_off
                world_rot[t, i] = R
            else:
                world_pos[t, i] = world_pos[t, p] + world_rot[t, p] @ j["offset"]
                world_rot[t, i] = world_rot[t, p] @ R
    return world_pos, world_rot, local_rot


def geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))


def axial_twist_deg(R_loc: np.ndarray, bone_axis: np.ndarray) -> float:
    """Extract signed twist angle (deg) around bone_axis from local SO(3) matrix R_loc."""
    u = bone_axis / np.linalg.norm(bone_axis)
    q = Rotation.from_matrix(R_loc).as_quat()  # xyzw
    proj = float(np.dot(q[:3], u)) * u
    qt = np.array([proj[0], proj[1], proj[2], q[3]], dtype=np.float64)
    qt /= max(np.linalg.norm(qt), 1e-12)
    ang = 2.0 * math.atan2(float(np.dot(qt[:3], u)), float(qt[3]))
    # Wrap to [-180, 180]
    deg = (math.degrees(ang) + 180.0) % 360.0 - 180.0
    return deg


def verify_bvh(bvh_path: Path, expect_dab_forward: bool = True) -> bool:
    joints, frame_time, data = parse_bvh(bvh_path)
    jidx = {j["name"]: i for i, j in enumerate(joints)}
    wpos, wrot, lrot = run_fk(joints, data)
    n_frames = len(data)

    # Detect units (meters vs cm)
    spine_h = float(np.linalg.norm(joints[jidx["Spine"]]["offset"]))
    to_m = 0.01 if spine_h > 2.0 else 1.0

    # 1. Hips-local positions relative to Spine2 (for arm forward +Z depth check)
    hips_i = jidx["Hips"]
    sp2_i = jidx["Spine2"]
    rel_z: Dict[str, np.ndarray] = {}
    for bn in ("LeftLowerArm", "LeftHand", "RightLowerArm", "RightHand"):
        if bn not in jidx:
            continue
        bi = jidx[bn]
        zs = np.zeros(n_frames)
        for t in range(n_frames):
            # Transform (pos[b] - pos[Spine2]) into Hips-local frame!
            d_world = (wpos[t, bi] - wpos[t, sp2_i]) * to_m
            d_hips = wrot[t, hips_i].T @ d_world
            zs[t] = d_hips[2]
        rel_z[bn] = zs

    # 2. Check Head rest angle & max frame-to-frame step
    head_i = jidx["Head"]
    head_rest_deg = geodesic_deg(np.eye(3), lrot[0, head_i])
    head_steps = [geodesic_deg(lrot[t - 1, head_i], lrot[t, head_i]) for t in range(1, n_frames)]
    head_max_step = max(head_steps) if head_steps else 0.0
    head_eul = data[:, joints[head_i]["ch_start"] : joints[head_i]["ch_start"] + 3]

    # 3. Check Spine / Spine1 / Spine2 activity + Neck / Clavicle 3D activity
    spine_ranges = {}
    for bn in ("Spine", "Spine1", "Spine2", "Neck", "LeftShoulder", "RightShoulder"):
        cs = joints[jidx[bn]]["ch_start"]
        e = data[:, cs : cs + 3]
        spine_ranges[bn] = (np.ptp(e, axis=0), np.max(np.abs(e), axis=0))

    # 4. Check Shin axial twist (bone axis = [0, -1, 0]) & Forearm axial twist (bone axis = [+1/-1, 0, 0])
    l_shin_tw = [abs(axial_twist_deg(lrot[t, jidx["LeftLowerLeg"]], np.array([0.0, -1.0, 0.0]))) for t in range(n_frames)]
    r_shin_tw = [abs(axial_twist_deg(lrot[t, jidx["RightLowerLeg"]], np.array([0.0, -1.0, 0.0]))) for t in range(n_frames)]
    l_fa_tw = [abs(axial_twist_deg(lrot[t, jidx["LeftLowerArm"]], np.array([1.0, 0.0, 0.0]))) for t in range(n_frames)]
    r_fa_tw = [abs(axial_twist_deg(lrot[t, jidx["RightLowerArm"]], np.array([-1.0, 0.0, 0.0]))) for t in range(n_frames)]

    # 5. Check max single-frame step (both geodesic SO(3) AND raw Euler channel delta!) on ALL arms & fingers
    max_arm_geo_step = 0.0
    max_arm_eul_step = 0.0
    worst_arm = ""
    max_fin_geo_step = 0.0
    max_fin_eul_step = 0.0
    worst_fin = ""
    thumb_l0_deg = 0.0
    thumb_r0_deg = 0.0

    for j in joints:
        bn = j["name"]
        i = jidx[bn]
        cs = j["ch_start"]
        rot_slice = slice(cs + 3, cs + 6) if len(j["channels"]) == 6 else slice(cs, cs + 3)
        e = data[:, rot_slice]
        e_step = float(np.max(np.abs(np.diff(e, axis=0)))) if n_frames > 1 else 0.0
        g_step = max((geodesic_deg(lrot[t - 1, i], lrot[t, i]) for t in range(1, n_frames)), default=0.0)

        if any(k in bn for k in ("UpperArm", "LowerArm", "Hand", "Shoulder")):
            if g_step > max_arm_geo_step:
                max_arm_geo_step = g_step
                worst_arm = f"{bn} (geo={g_step:.1f}, eul={e_step:.1f})"
            max_arm_eul_step = max(max_arm_eul_step, e_step)
        if any(k in bn for k in ("Thumb", "Index", "Middle", "Ring", "Pinky")):
            if g_step > max_fin_geo_step:
                max_fin_geo_step = g_step
                worst_fin = f"{bn} (geo={g_step:.1f}, eul={e_step:.1f})"
            max_fin_eul_step = max(max_fin_eul_step, e_step)
        if bn == "LeftThumb1":
            thumb_l0_deg = geodesic_deg(np.eye(3), lrot[0, i])
        if bn == "RightThumb1":
            thumb_r0_deg = geodesic_deg(np.eye(3), lrot[0, i])

    print(f"=== BVH FK VERIFICATION: {bvh_path.name} ({n_frames} frames @ {1.0/frame_time:.1f} fps) ===")
    print("1. Arm Forward Depth (+Z in Hips-local rel to Spine2):")
    max_fwd_z = -999.0
    for bn, zs in rel_z.items():
        max_fwd_z = max(max_fwd_z, float(zs.max()))
        dab_max = float(zs[65:96].max()) if n_frames >= 96 else float(zs.max())
        print(f"   {bn:14s}: min={zs.min():+.3f} m, max={zs.max():+.3f} m  (frames 65-95 max={dab_max:+.3f} m)")

    print("2. Head Orientation:")
    print(f"   Frame 0 tilt={head_rest_deg:.1f} deg, max step={head_max_step:.1f} deg/f, "
          f"Euler range Z=[{head_eul[:,0].min():.1f},{head_eul[:,0].max():.1f}] "
          f"X=[{head_eul[:,1].min():.1f},{head_eul[:,1].max():.1f}] Y=[{head_eul[:,2].min():.1f},{head_eul[:,2].max():.1f}]")

    print("3. Spine / Neck / Clavicle 3D Activity (peak |Z, X, Y| deg):")
    for bn, (ptp, pk) in spine_ranges.items():
        print(f"   {bn:14s}: peak_abs={np.round(pk, 1)}  range={np.round(ptp, 1)}")

    print("4. Limb Axial Twist:")
    print(f"   LeftLowerLeg  max twist = {max(l_shin_tw):.2f} deg  |  RightLowerLeg max twist = {max(r_shin_tw):.2f} deg")
    print(f"   LeftLowerArm  max twist = {max(l_fa_tw):.2f} deg  |  RightLowerArm max twist = {max(r_fa_tw):.2f} deg")

    print("5. Fingers & Max Single-Frame Jumps:")
    print(f"   Thumb1 Frame 0 angle: Left={thumb_l0_deg:.1f} deg, Right={thumb_r0_deg:.1f} deg")
    print(f"   Worst Arm step:    {worst_arm} (max Euler delta={max_arm_eul_step:.1f} deg/f)")
    print(f"   Worst Finger step: {worst_fin} (max Euler delta={max_fin_eul_step:.1f} deg/f)")

    failures = []
    if expect_dab_forward and max_fwd_z <= 0.15:
        failures.append(f"Arm forward depth too low: max +Z = {max_fwd_z:.3f} m (need > +0.15 m)")
    if head_rest_deg > 35.0:
        failures.append(f"Head rest pitch too high: {head_rest_deg:.1f} deg")
    if head_max_step >= 25.0:
        failures.append(f"Head max step too high: {head_max_step:.1f} deg/f (need < 25 deg)")
    if max(abs(head_eul.min()), abs(head_eul.max())) > 180.0:
        failures.append(f"Head Euler spun excessively: [{head_eul.min():.1f}, {head_eul.max():.1f}]")
    for bn in ("Spine", "Spine1", "Spine2"):
        if float(np.max(spine_ranges[bn][1])) < 1.0:
            failures.append(f"{bn} is frozen at ~0 deg!")
    for bn in ("Neck", "LeftShoulder", "RightShoulder"):
        pk = spine_ranges[bn][1]
        if float(max(pk[1], pk[2])) < 1.0:
            failures.append(f"{bn} is 1-axis only (X,Y near 0): {pk}")
    if max(l_shin_tw) >= 20.0 or max(r_shin_tw) >= 20.0:
        failures.append(f"Shin axial twist too high: L={max(l_shin_tw):.1f}, R={max(r_shin_tw):.1f}")
    if max(l_fa_tw) > 90.0 or max(r_fa_tw) > 90.0:
        failures.append(f"Forearm axial twist too high: L={max(l_fa_tw):.1f}, R={max(r_fa_tw):.1f}")
    if thumb_l0_deg > 60.0 or thumb_r0_deg > 60.0:
        failures.append(f"Thumb1 inverted at Frame 0: L={thumb_l0_deg:.1f}, R={thumb_r0_deg:.1f}")
    if max_arm_geo_step > 45.0 or max_arm_eul_step > 45.0:
        failures.append(f"Arm jump > 45 deg/f: geo={max_arm_geo_step:.1f}, eul={max_arm_eul_step:.1f}")
    if max_fin_geo_step > 45.0 or max_fin_eul_step > 45.0:
        failures.append(f"Finger jump > 45 deg/f: geo={max_fin_geo_step:.1f}, eul={max_fin_eul_step:.1f}")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  [X]", f)
        return False

    print("\nALL BVH FK VERIFICATION CHECKS PASSED!")
    return True


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("takes/dab/dab.bvh")
    ok = verify_bvh(p)
    raise SystemExit(0 if ok else 1)
