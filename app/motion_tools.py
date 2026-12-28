"""Instant CPU Motion Post-Processing & Diagnostics Suite (<0.5s, Zero GPU Re-Solve).

Includes:
  - Take Health Diagnostics (floor penetration, planted slide, max joint step, hand/face coverage)
  - 1-Click Zero-Penetration Floor & Anti-Snap Foot Lock Polish
  - 1-Click Exact Anatomical Left <-> Right Animation Mirror
  - 1-Click Seamless Game Loop Builder (auto-best-match + SLERP cross-fade + periodic root velocity)
  - 1-Click Root Origin & +Z Facing Re-Center
  - Audio-Driven Lip-Sync Gap Filler (fills jaw/mouth blendshapes from audio.wav when face turns away)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import wave

import numpy as np
from scipy.spatial.transform import Rotation

from app.skeleton_def import ARKIT_BLENDSHAPES, BONE_INDEX, BONE_NAMES, STUDIO_BONES
from app.solver import (
    apply_zero_penetration_foot_ik,
    reconstruct_fk,
    smooth_tracks_zero_phase,
)


@dataclass
class TakeHealthReport:
    frame_count: int
    fps: float
    floor_min_cm: float           # Negative means underground penetration (ideal >= -0.5 cm)
    planted_slide_p95: float      # m/s during grounded stance (ideal < 0.08 m/s)
    planted_slide_max: float      # m/s peak spike
    max_body_step_deg: float      # Worst single-frame rotation delta among 22 body bones
    worst_bone: str
    worst_frame: int
    face_cov_pct: float
    hand_cov_pct: float
    grade: str                    # "EXCELLENT" | "GOOD" | "NEEDS POLISH"


def analyze_take_health(solved: Dict[str, np.ndarray]) -> TakeHealthReport:
    """Compute objective motion capture quality metrics for any solved take."""
    fps = float(solved["fps"])
    rp = np.asarray(solved["root_positions"], dtype=np.float64)
    lq = np.asarray(solved["local_quats"], dtype=np.float64)
    hp = np.asarray(solved["joint_world_positions"], dtype=np.float64)
    tp = np.asarray(solved["joint_world_tails"], dtype=np.float64)
    fc = np.asarray(solved.get("foot_contacts", np.zeros((len(rp), 2))), dtype=np.float64)
    fv = np.asarray(solved.get("face_valid", np.zeros(len(rp), dtype=bool)), dtype=bool)
    wbs = np.asarray(solved.get("wb_scores", np.zeros((len(rp), 133))), dtype=np.float64)
    n = len(rp)

    if n < 2:
        return TakeHealthReport(n, fps, 0.0, 0.0, 0.0, 0.0, "None", 0, 0.0, 0.0, "GOOD")

    l_ft, r_ft = BONE_INDEX["LeftFoot"], BONE_INDEX["RightFoot"]
    l_to, r_to = BONE_INDEX["LeftToes"], BONE_INDEX["RightToes"]
    sole_min = np.minimum.reduce([
        hp[:, l_ft, 1] - 0.055, tp[:, l_ft, 1], tp[:, l_to, 1],
        hp[:, r_ft, 1] - 0.055, tp[:, r_ft, 1], tp[:, r_to, 1],
    ])
    floor_min_cm = float(sole_min.min() * 100.0)

    slides = []
    for bi, si in ((l_ft, 0), (r_ft, 1)):
        planted = (fc[:-1, si] > 0.65) & (fc[1:, si] > 0.65)
        if np.any(planted):
            v = np.linalg.norm(hp[1:, bi, [0, 2]] - hp[:-1, bi, [0, 2]], axis=-1)[planted] * fps
            slides.append(v)
    if slides:
        all_s = np.concatenate(slides)
        slide_p95 = float(np.percentile(all_s, 95))
        slide_max = float(all_s.max())
    else:
        slide_p95, slide_max = 0.0, 0.0

    max_step, worst_bone, worst_f = 0.0, "None", 0
    for b in range(min(22, lq.shape[1])):
        qb = lq[:, b]
        norms = np.linalg.norm(qb, axis=-1, keepdims=True)
        qb = np.where(norms < 1e-6, np.array([0.0, 0.0, 0.0, 1.0]), qb / np.maximum(norms, 1e-8))
        R = Rotation.from_quat(qb)
        ang = np.rad2deg((R[:-1].inv() * R[1:]).magnitude())
        mx = float(ang.max())
        if mx > max_step:
            max_step = mx
            worst_bone = BONE_NAMES[b]
            worst_f = int(ang.argmax())

    face_cov = float(fv.mean() * 100.0) if len(fv) > 0 else 0.0
    if wbs.shape[1] >= 133:
        lh = (wbs[:, 91:112].mean(axis=1) > 0.2).mean()
        rh = (wbs[:, 112:133].mean(axis=1) > 0.2).mean()
        hand_cov = float(0.5 * (lh + rh) * 100.0)
    else:
        hand_cov = 0.0

    if floor_min_cm >= -1.2 and slide_p95 < 0.12 and max_step < 22.0:
        grade = "EXCELLENT"
    elif floor_min_cm >= -3.5 and slide_p95 < 0.25 and max_step < 32.0:
        grade = "GOOD"
    else:
        grade = "NEEDS POLISH"

    return TakeHealthReport(
        frame_count=n,
        fps=fps,
        floor_min_cm=floor_min_cm,
        planted_slide_p95=slide_p95,
        planted_slide_max=slide_max,
        max_body_step_deg=max_step,
        worst_bone=worst_bone,
        worst_frame=worst_f,
        face_cov_pct=face_cov,
        hand_cov_pct=hand_cov,
        grade=grade,
    )


def polish_floor_and_feet(
    solved: Dict[str, np.ndarray],
    smoothing_window: int = 5,
    enable_foot_lock: bool = True,
    ground_snap: bool = True,
) -> Dict[str, np.ndarray]:
    """Instant (<0.3s) CPU zero-penetration floor snap + reach-safe leg IK + ankle leveling + gentle polish."""
    out = {k: np.array(v, copy=True) for k, v in solved.items()}
    fps = float(out["fps"])
    rp = out["root_positions"].astype(np.float64)
    lq = out["local_quats"].astype(np.float64)
    bo = out["bone_offsets"].astype(np.float64)
    bl = out["bone_lengths"].astype(np.float64)
    n = len(rp)

    if smoothing_window >= 3 and n >= 7:
        w = smoothing_window if smoothing_window % 2 == 1 else smoothing_window + 1
        w = min(w, 9, n if n % 2 == 1 else n - 1)
        if w >= 3:
            lq_s = smooth_tracks_zero_phase(lq, w, polyorder=2)
            lq_s /= np.maximum(np.linalg.norm(lq_s, axis=-1, keepdims=True), 1e-8)
            for b in range(lq_s.shape[1]):
                for t in range(1, n):
                    if float(np.dot(lq_s[t, b], lq_s[t - 1, b])) < 0.0:
                        lq_s[t, b] = -lq_s[t, b]
            lq = lq_s

    fc_hint = out.get("foot_contacts")
    rp, lq, fh, ft, fc = apply_zero_penetration_foot_ik(
        root_positions=rp,
        local_quats=lq,
        bone_offsets=bo,
        bone_lengths=bl,
        fps=fps,
        neural_fc=fc_hint.astype(np.float64) if fc_hint is not None else None,
        enable_foot_lock=enable_foot_lock,
        ground_snap=ground_snap,
    )
    out["root_positions"] = rp.astype(np.float32)
    out["local_quats"] = lq.astype(np.float32)
    out["joint_world_positions"] = fh.astype(np.float32)
    out["joint_world_tails"] = ft.astype(np.float32)
    out["foot_contacts"] = fc.astype(np.float32)
    return out


def mirror_solved_take(solved: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Anatomically mirror an entire 52-bone + 52 ARKit face take Left <-> Right (across YZ plane X -> -X)."""
    out = {k: np.array(v, copy=True) for k, v in solved.items()}
    rp = out["root_positions"].astype(np.float64)
    lq = out["local_quats"].astype(np.float64)
    bo = out["bone_offsets"].astype(np.float64)
    bl = out["bone_lengths"].astype(np.float64)
    n, n_bones, _ = lq.shape

    # Reflection across YZ sagittal plane: M = diag(-1, 1, 1); for any proper rotation R, R' = M @ R @ M
    # (det(R') = det(M)^2 * det(R) = +1!). In xyzw quaternion terms: (qx, qy, qz, qw) -> (qx, -qy, -qz, qw)!
    rp_m = rp.copy()
    rp_m[:, 0] = -rp_m[:, 0]

    swap_map = {}
    for i, name in enumerate(BONE_NAMES):
        if name.startswith("Left"):
            mirror_name = "Right" + name[4:]
            swap_map[i] = BONE_INDEX.get(mirror_name, i)
        elif name.startswith("Right"):
            mirror_name = "Left" + name[5:]
            swap_map[i] = BONE_INDEX.get(mirror_name, i)
        else:
            swap_map[i] = i

    lq_m = np.empty_like(lq)
    for dst_i in range(n_bones):
        src_i = swap_map[dst_i]
        q = lq[:, src_i].copy()
        q[:, 1] = -q[:, 1]  # negate qy
        q[:, 2] = -q[:, 2]  # negate qz
        # Hemisphere continuity
        for t in range(1, n):
            if float(np.dot(q[t], q[t - 1])) < 0.0:
                q[t] = -q[t]
        lq_m[:, dst_i] = q

    fh, ft = reconstruct_fk(rp_m, lq_m, bo, bl)
    out["root_positions"] = rp_m.astype(np.float32)
    out["local_quats"] = lq_m.astype(np.float32)
    out["joint_world_positions"] = fh.astype(np.float32)
    out["joint_world_tails"] = ft.astype(np.float32)

    if "foot_contacts" in out and out["foot_contacts"].shape[-1] == 2:
        out["foot_contacts"] = out["foot_contacts"][:, [1, 0]].copy()

    # Mirror asymmetric ARKit face blendshapes (*Left <-> *Right)
    if "face_blendshapes" in out and out["face_blendshapes"].shape[-1] == len(ARKIT_BLENDSHAPES):
        fb = out["face_blendshapes"].copy()
        idx_map = {name: i for i, name in enumerate(ARKIT_BLENDSHAPES)}
        fb_m = fb.copy()
        for i, name in enumerate(ARKIT_BLENDSHAPES):
            if "Left" in name:
                j = idx_map.get(name.replace("Left", "Right"))
                if j is not None:
                    fb_m[:, i] = fb[:, j]
            elif "Right" in name:
                j = idx_map.get(name.replace("Right", "Left"))
                if j is not None:
                    fb_m[:, i] = fb[:, j]
        out["face_blendshapes"] = fb_m
    return out


def recenter_root_and_facing(solved: Dict[str, np.ndarray], ref_frame: int = 0) -> Dict[str, np.ndarray]:
    """Move ref_frame pelvis XZ to (0, 0) and rotate world yaw cleanly around +Y so ref_frame faces +Z."""
    out = {k: np.array(v, copy=True) for k, v in solved.items()}
    rp = out["root_positions"].astype(np.float64)
    lq = out["local_quats"].astype(np.float64)
    bo = out["bone_offsets"].astype(np.float64)
    bl = out["bone_lengths"].astype(np.float64)
    n = len(rp)
    if n == 0:
        return out

    f0 = int(np.clip(ref_frame, 0, n - 1))
    R0 = Rotation.from_quat(lq[f0, 0]).as_matrix()
    fwd = R0[:, 2]
    yaw = float(np.arctan2(fwd[0], fwd[2]))  # angle from +Z toward +X
    R_align = Rotation.from_euler("y", -yaw).as_matrix()

    # Translate XZ so ref_frame sits at (0, y, 0), then rotate trajectory around Y
    origin_xz = np.array([rp[f0, 0], 0.0, rp[f0, 2]], dtype=np.float64)
    rp_centered = (rp - origin_xz) @ R_align.T

    # Rotate Hips root orientation by R_align
    R_hips = Rotation.from_quat(lq[:, 0]).as_matrix()
    R_hips_new = np.einsum("ij,tjk->tik", R_align, R_hips)
    q_hips_new = Rotation.from_matrix(R_hips_new).as_quat()
    for t in range(1, n):
        if float(np.dot(q_hips_new[t], q_hips_new[t - 1])) < 0.0:
            q_hips_new[t] = -q_hips_new[t]
    lq[:, 0] = q_hips_new

    fh, ft = reconstruct_fk(rp_centered, lq, bo, bl)
    out["root_positions"] = rp_centered.astype(np.float32)
    out["local_quats"] = lq.astype(np.float32)
    out["joint_world_positions"] = fh.astype(np.float32)
    out["joint_world_tails"] = ft.astype(np.float32)
    return out


def make_seamless_loop(
    solved: Dict[str, np.ndarray],
    trim_in: int = 0,
    trim_out: Optional[int] = None,
    blend_frames: int = 12,
    auto_find_best_pair: bool = True,
) -> Tuple[Dict[str, np.ndarray], Tuple[int, int]]:
    """Convert [trim_in..trim_out] into a seamless game loop (RAGE idle / walk / dance cycles).

    Optionally searches near the trim bounds for the closest start/end pose match, then cross-fades
    all 52 quaternions, vertical root height, and optional cyclical travel over `blend_frames`.
    Returns: (looped_solved_dict, (used_start_frame, used_end_frame))
    """
    out = {k: np.array(v, copy=True) for k, v in solved.items()}
    rp = out["root_positions"].astype(np.float64)
    lq = out["local_quats"].astype(np.float64)
    bo = out["bone_offsets"].astype(np.float64)
    bl = out["bone_lengths"].astype(np.float64)
    n_total, n_bones, _ = lq.shape

    t0 = int(np.clip(trim_in, 0, max(0, n_total - 1)))
    t1 = int(np.clip(n_total - 1 if trim_out is None else trim_out, t0, max(0, n_total - 1)))
    if (t1 - t0) < 12:
        return out, (t0, t1)

    # Optionally search small windows near t0 & t1 for lowest full-body pose mismatch
    if auto_find_best_pair and (t1 - t0) >= 36:
        search = min(15, (t1 - t0) // 6)
        best_cost = 1e9
        best_pair = (t0, t1)
        body_q = lq[:, :22]
        for a in range(t0, min(t0 + search + 1, t1 - 20)):
            for b in range(max(a + 20, t1 - search), t1 + 1):
                dots = np.abs(np.sum(body_q[a] * body_q[b], axis=-1))
                pose_err = float(np.mean(1.0 - np.clip(dots, 0.0, 1.0)))
                y_err = abs(float(rp[a, 1] - rp[b, 1]))
                cost = pose_err + 0.35 * y_err
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (a, b)
        t0, t1 = best_pair

    seg_len = t1 - t0 + 1
    bf = max(4, min(int(blend_frames), seg_len // 4))

    # Cross-fade the final `bf` frames smoothly into the start frame pose (SLERP in quaternion space!)
    for k in range(bf):
        # w goes smoothly 0 -> 1 as frame approaches t1
        alpha = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / bf)
        idx_tail = t1 - bf + 1 + k
        idx_head = t0 + k
        for b in range(n_bones):
            q_tail = lq[idx_tail, b]
            q_head = lq[t0, b] if k == bf - 1 else lq[idx_head, b]
            if float(np.dot(q_tail, q_head)) < 0.0:
                q_head = -q_head
            qb = (1.0 - alpha) * q_tail + alpha * q_head
            qb /= max(float(np.linalg.norm(qb)), 1e-8)
            if idx_tail > 0 and float(np.dot(qb, lq[idx_tail - 1, b])) < 0.0:
                qb = -qb
            lq[idx_tail, b] = qb

        # Seamlessly match vertical root height Y (preserve net horizontal walk travel XZ linearly!)
        rp[idx_tail, 1] = (1.0 - alpha) * rp[idx_tail, 1] + alpha * rp[t0, 1]

    # If the clip is nearly stationary (< 0.35m net XZ travel), also close XZ drift cleanly to an exact loop!
    net_xz = float(np.hypot(rp[t1, 0] - rp[t0, 0], rp[t1, 2] - rp[t0, 2]))
    if net_xz < 0.35:
        drift_x = rp[t1, 0] - rp[t0, 0]
        drift_z = rp[t1, 2] - rp[t0, 2]
        fracs = np.linspace(0.0, 1.0, seg_len)
        rp[t0 : t1 + 1, 0] -= fracs * drift_x
        rp[t0 : t1 + 1, 2] -= fracs * drift_z

    fh, ft = reconstruct_fk(rp, lq, bo, bl)
    out["root_positions"] = rp.astype(np.float32)
    out["local_quats"] = lq.astype(np.float32)
    out["joint_world_positions"] = fh.astype(np.float32)
    out["joint_world_tails"] = ft.astype(np.float32)
    return out, (t0, t1)


def fill_audio_lipsync_gaps(
    solved: Dict[str, np.ndarray],
    wav_path: Optional[Path],
    gain: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Animate natural jaw/mouth ARKit blendshapes from audio.wav on frames where face tracking was occluded."""
    out = {k: np.array(v, copy=True) for k, v in solved.items()}
    if wav_path is None or not Path(wav_path).exists():
        return out, 0

    n_frames = len(out["root_positions"])
    fps = float(out["fps"])
    if n_frames < 2 or "face_blendshapes" not in out:
        return out, 0

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw != 2 or not raw:
            return out, 0
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            samples = samples.reshape(-1, n_ch).mean(axis=1)
    except Exception:
        return out, 0

    if len(samples) < 64:
        return out, 0

    # Compute per-frame speech RMS energy + zero-crossing rate (rough vowel vs sibilant proxy)
    spf = sr / max(fps, 1.0)
    rms = np.zeros(n_frames, dtype=np.float64)
    zcr = np.zeros(n_frames, dtype=np.float64)
    for t in range(n_frames):
        i0 = int(round(t * spf))
        i1 = min(len(samples), max(i0 + 1, int(round((t + 1) * spf))))
        if i0 >= len(samples):
            break
        seg = samples[i0:i1]
        rms[t] = float(np.sqrt(np.mean(seg * seg)))
        if len(seg) > 2:
            zcr[t] = float(np.mean(seg[:-1] * seg[1:] < 0.0))

    noise_floor = float(np.percentile(rms, 15))
    peak = max(float(np.percentile(rms, 97)), noise_floor + 0.02)
    env = np.clip((rms - noise_floor * 1.35) / max(peak - noise_floor, 0.02), 0.0, 1.0) * float(gain)
    if n_frames >= 5:
        env = np.clip(smooth_tracks_zero_phase(env[:, None], 5, polyorder=2)[:, 0], 0.0, 1.0)
        zcr = np.clip(smooth_tracks_zero_phase(zcr[:, None], 5, polyorder=2)[:, 0], 0.0, 1.0)

    fb = out["face_blendshapes"].astype(np.float32)
    fv = out.get("face_valid", np.zeros(n_frames, dtype=bool)).astype(bool)
    idx = {name: i for i, name in enumerate(ARKIT_BLENDSHAPES)}

    # Only fill missing face frames (smooth mask so transitions into/out of visual face tracking never pop!)
    gap_mask = (~fv).astype(np.float64)
    if int(np.sum(gap_mask > 0.5)) == 0:
        return out, 0
    if n_frames >= 7:
        gap_mask = np.clip(smooth_tracks_zero_phase(gap_mask[:, None], 7, polyorder=1)[:, 0], 0.0, 1.0)

    jaw_i = idx.get("jawOpen")
    fun_i = idx.get("mouthFunnel")
    puck_i = idx.get("mouthPucker")
    str_l = idx.get("mouthStretchLeft")
    str_r = idx.get("mouthStretchRight")

    filled = 0
    for t in range(n_frames):
        w = float(gap_mask[t])
        if w <= 0.02:
            continue
        e = float(env[t])
        z = float(np.clip(zcr[t] * 3.5, 0.0, 1.0))
        if jaw_i is not None:
            fb[t, jaw_i] = (1.0 - w) * fb[t, jaw_i] + w * min(0.75, e * 0.72)
        if fun_i is not None:
            fb[t, fun_i] = (1.0 - w) * fb[t, fun_i] + w * min(0.45, e * (1.0 - 0.5 * z) * 0.42)
        if puck_i is not None:
            fb[t, puck_i] = (1.0 - w) * fb[t, puck_i] + w * min(0.30, e * (1.0 - z) * 0.28)
        if str_l is not None and str_r is not None:
            val_s = min(0.38, e * z * 0.36)
            fb[t, str_l] = (1.0 - w) * fb[t, str_l] + w * val_s
            fb[t, str_r] = (1.0 - w) * fb[t, str_r] + w * val_s
        if e > 0.05:
            fv[t] = True
            filled += 1

    out["face_blendshapes"] = np.clip(fb, 0.0, 1.0).astype(np.float32)
    out["face_valid"] = fv
    return out, filled
