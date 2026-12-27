"""Synthetic Cinematic Take Generator (for offline testing, calibration checks, and Blender/RAGE pipeline tests)."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from app.kinect_device import COLOR_H, COLOR_W, DEPTH_H, DEPTH_W, JOINT_COUNT
from app.skeleton_def import ARKIT_BLENDSHAPES, BONE_INDEX, BONE_NAMES, PARENT_INDICES, STUDIO_BONES
from app.solver import reconstruct_fk


def create_synthetic_demo_take(takes_root: Path, n_frames: int = 90, fps: float = 30.0) -> Path:
    """Create a realistic solved + raw 90-frame cinematic walk-and-wave demo take."""
    takes_root = Path(takes_root)
    takes_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    take_dir = takes_root / f"demo_cinematic_{ts}"
    take_dir.mkdir(parents=True, exist_ok=True)

    n_bones = len(STUDIO_BONES)
    bone_lengths = np.array([b.default_length for b in STUDIO_BONES], dtype=np.float64)
    bone_offsets = np.array([b.rest_offset for b in STUDIO_BONES], dtype=np.float64)

    root_pos = np.zeros((n_frames, 3), dtype=np.float64)
    local_quats = np.zeros((n_frames, n_bones, 4), dtype=np.float64)
    local_quats[:, :, 3] = 1.0
    foot_contacts = np.zeros((n_frames, 2), dtype=np.float32)
    face_bs = np.zeros((n_frames, len(ARKIT_BLENDSHAPES)), dtype=np.float32)
    face_valid = np.ones((n_frames,), dtype=bool)
    name_to_face = {n: i for i, n in enumerate(ARKIT_BLENDSHAPES)}

    def set_rot(t: int, bname: str, rx_deg: float, ry_deg: float, rz_deg: float) -> None:
        q = Rotation.from_euler("XYZ", [rx_deg, ry_deg, rz_deg], degrees=True).as_quat()
        local_quats[t, BONE_INDEX[bname]] = q

    for t in range(n_frames):
        phase = 2.0 * math.pi * (t / 30.0)  # 1 walk cycle per second
        stride_z = 0.015 * t
        bob_y = 0.94 + 0.03 * abs(math.sin(phase))
        sway_x = 0.03 * math.sin(phase)
        root_pos[t] = [sway_x, bob_y, stride_z]

        # Pelvis & Spine counter-rotation
        set_rot(t, "Hips", 2.0, 6.0 * math.sin(phase), 3.0 * math.sin(phase))
        set_rot(t, "Spine", 3.0, -3.0 * math.sin(phase), -1.5 * math.sin(phase))
        set_rot(t, "Spine1", 2.0, -4.0 * math.sin(phase), 0.0)
        set_rot(t, "Spine2", 2.0, -4.0 * math.sin(phase), 0.0)
        set_rot(t, "Neck", -2.0, 8.0 * math.sin(phase * 0.5), 0.0)
        set_rot(t, "Head", -3.0 + 4.0 * math.sin(phase * 0.5), 10.0 * math.sin(phase * 0.5), 2.0 * math.cos(phase * 0.5))

        # Left arm natural swing (relaxed down from T-pose = -65 deg around Z)
        l_swing = 22.0 * math.sin(phase + math.pi)
        set_rot(t, "LeftShoulder", 0.0, 0.0, -5.0)
        set_rot(t, "LeftUpperArm", 0.0, l_swing, -68.0)
        set_rot(t, "LeftLowerArm", 0.0, 22.0 + 10.0 * max(0.0, math.sin(phase + math.pi)), 0.0)

        # Right arm raised cinematic wave / gesture
        wave = 18.0 * math.sin(phase * 1.5)
        set_rot(t, "RightShoulder", 0.0, 0.0, -10.0)
        set_rot(t, "RightUpperArm", 12.0, -15.0, -25.0)
        set_rot(t, "RightLowerArm", 0.0, -68.0, wave)
        set_rot(t, "RightHand", 0.0, 0.0, wave * 0.4)

        # Animated finger curls on both hands
        curl = 18.0 + 25.0 * (0.5 + 0.5 * math.sin(phase * 1.5))
        for side, sgn in (("Left", -1.0), ("Right", 1.0)):
            for fname in ("Index", "Middle", "Ring", "Pinky"):
                set_rot(t, f"{side}{fname}1", 0.0, 0.0, sgn * curl * 0.7)
                set_rot(t, f"{side}{fname}2", 0.0, 0.0, sgn * curl * 0.9)
                set_rot(t, f"{side}{fname}3", 0.0, 0.0, sgn * curl * 0.6)
            set_rot(t, f"{side}Thumb1", 10.0, 0.0, sgn * curl * 0.35)
            set_rot(t, f"{side}Thumb2", 0.0, 0.0, sgn * curl * 0.4)

        # Legs & Feet walk cycle
        l_hip_x = -26.0 * math.sin(phase)
        r_hip_x = 26.0 * math.sin(phase)
        l_knee_x = max(4.0, 48.0 * math.sin(phase - 0.5))
        r_knee_x = max(4.0, 48.0 * math.sin(phase + math.pi - 0.5))
        set_rot(t, "LeftUpperLeg", l_hip_x, 0.0, 0.0)
        set_rot(t, "LeftLowerLeg", l_knee_x, 0.0, 0.0)
        set_rot(t, "LeftFoot", -l_hip_x * 0.35, 0.0, 0.0)
        set_rot(t, "RightUpperLeg", r_hip_x, 0.0, 0.0)
        set_rot(t, "RightLowerLeg", r_knee_x, 0.0, 0.0)
        set_rot(t, "RightFoot", -r_hip_x * 0.35, 0.0, 0.0)

        foot_contacts[t, 0] = 1.0 if math.sin(phase) <= 0.1 else 0.0
        foot_contacts[t, 1] = 1.0 if math.sin(phase) >= -0.1 else 0.0

        # Expressive facial animation (talking jaw + smile + natural blinks)
        blink = 1.0 if (t in (24, 25, 26, 70, 71, 72)) else 0.0
        face_bs[t, name_to_face["eyeBlinkLeft"]] = blink
        face_bs[t, name_to_face["eyeBlinkRight"]] = blink
        face_bs[t, name_to_face["jawOpen"]] = 0.08 + 0.32 * (0.5 + 0.5 * math.sin(phase * 2.2))
        face_bs[t, name_to_face["mouthSmileLeft"]] = 0.25 + 0.35 * (0.5 + 0.5 * math.sin(phase * 0.6))
        face_bs[t, name_to_face["mouthSmileRight"]] = face_bs[t, name_to_face["mouthSmileLeft"]]
        face_bs[t, name_to_face["browInnerUp"]] = 0.15 + 0.25 * (0.5 + 0.5 * math.sin(phase * 0.9))

    fk_heads, fk_tails = reconstruct_fk(root_pos, local_quats, bone_offsets, bone_lengths)
    # Snap feet cleanly to Y=0
    min_y = float(np.min(fk_tails[:, [BONE_INDEX["LeftFoot"], BONE_INDEX["RightFoot"]], 1]))
    root_pos[:, 1] -= min_y
    fk_heads[:, :, 1] -= min_y
    fk_tails[:, :, 1] -= min_y

    # Save minimal preview video + empty depth stream so TakeReader opens it seamlessly
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(str(take_dir / "rgb.avi"), fourcc, fps, (640, 360))
    depth_fp = open(take_dir / "depth_stream.bin", "wb")
    depth_idx = []
    empty_depth_chunk = zlib.compress(
        np.zeros((DEPTH_H, DEPTH_W), dtype=np.uint16).tobytes()
        + np.full((DEPTH_H, DEPTH_W), 255, dtype=np.uint8).tobytes(),
        level=1,
    )

    for t in range(n_frames):
        canvas = np.full((360, 640, 3), (22, 26, 34), dtype=np.uint8)
        cv2.putText(
            canvas,
            f"SYNTHETIC DEMO TAKE  |  Frame {t:03d}/{n_frames - 1:03d}",
            (24, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 210, 40),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "52 Bones (Body + 30 Fingers) + 52 ARKit Face Blendshapes",
            (24, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (160, 185, 210),
            1,
            cv2.LINE_AA,
        )
        # Draw crisp 2D projection of FK rig onto preview frame
        for i, b in enumerate(STUDIO_BONES):
            if b.is_finger:
                continue
            p0, p1 = fk_heads[t, i], fk_tails[t, i]
            u0, v0 = int(320 - p0[0] * 145), int(330 - p0[1] * 145)
            u1, v1 = int(320 - p1[0] * 145), int(330 - p1[1] * 145)
            col = (255, 225, 30) if b.name.startswith("Left") else (140, 100, 255) if b.name.startswith("Right") else (70, 210, 255)
            cv2.line(canvas, (u0, v0), (u1, v1), col, 3, cv2.LINE_AA)
        vw.write(canvas)
        if t == 15:
            cv2.imwrite(str(take_dir / "thumbnail.jpg"), cv2.resize(canvas, (320, 180)))
        off = depth_fp.tell()
        depth_fp.write(empty_depth_chunk)
        depth_idx.append((off, len(empty_depth_chunk)))

    vw.release()
    depth_fp.close()
    np.save(take_dir / "depth_index.npy", np.asarray(depth_idx, dtype=np.int64))

    # Minimal kinect_data.npz
    np.savez_compressed(
        take_dir / "kinect_data.npz",
        timestamps_us=np.arange(n_frames, dtype=np.int64) * int(1_000_000 / fps),
        floor_planes=np.tile(np.array([0.0, 1.0, 0.0, 1.35], dtype=np.float32), (n_frames, 1)),
        has_floor=np.ones((n_frames,), dtype=bool),
        primary_body_slot=np.full((n_frames,), -1, dtype=np.int32),
        kinect_joints_3d=np.zeros((n_frames, JOINT_COUNT, 3), dtype=np.float32),
        kinect_joints_color_2d=np.full((n_frames, JOINT_COUNT, 2), -1.0, dtype=np.float32),
        kinect_joints_state=np.zeros((n_frames, JOINT_COUNT), dtype=np.int32),
        kinect_joints_quat=np.zeros((n_frames, JOINT_COUNT, 4), dtype=np.float32),
        hand_states=np.zeros((n_frames, 2), dtype=np.int32),
    )

    # Save solved.npz
    np.savez_compressed(
        take_dir / "solved.npz",
        fps=np.array(fps, dtype=np.float32),
        bone_names=np.array(BONE_NAMES),
        bone_lengths=bone_lengths.astype(np.float32),
        bone_offsets=bone_offsets.astype(np.float32),
        root_positions=root_pos.astype(np.float32),
        local_quats=local_quats.astype(np.float32),
        joint_world_positions=fk_heads.astype(np.float32),
        joint_world_tails=fk_tails.astype(np.float32),
        foot_contacts=foot_contacts,
        wb_2d=np.zeros((n_frames, 133, 2), dtype=np.float32),
        wb_scores=np.zeros((n_frames, 133), dtype=np.float32),
        face_blendshapes=face_bs,
        face_valid=face_valid,
    )

    meta = {
        "name": take_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "fps": fps,
        "frame_count": n_frames,
        "duration_sec": round(n_frames / fps, 3),
        "dropped_frames": 0,
        "color_size": [640, 360],
        "depth_size": [DEPTH_W, DEPTH_H],
        "has_calibration": False,
        "solved": True,
        "trim_in": 0,
        "trim_out": n_frames - 1,
    }
    (take_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return take_dir
