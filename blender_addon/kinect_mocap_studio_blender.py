"""Kinect Mocap Studio — Native Blender 5.3+ Add-on (RAGE / GTA 6 / GTA V / Custom Rig Retargeter).

Features:
  - Lossless .mocap.json importer (52-bone Z-Up Armature + 30 fingers + 52 ARKit face blendshapes)
  - Full Blender 5.3 Layered/Slotted Action compatibility (fast channelbag batch keying + fallback)
  - 1-Click Rest-Pose-Compensated Retargeter:
      * Auto-Detect (matches RAGE SKEL_*, GTA 6 / custom rigs, Mixamo, Rigify automatically)
      * RAGE / GTA Ped (SKEL_ROOT + SKEL_Pelvis + SKEL_Spine0..3 + SKEL_L/R_Finger00..42)
      * Mixamo & Custom saveable JSON bone mappings
      * Optional RAGE SKEL_ROOT horizontal root-motion extraction
  - 1-Click 52 ARKit Face Blendshape binder for character head meshes
"""

bl_info = {
    "name": "Kinect Mocap Studio (RAGE / GTA)",
    "author": "Kreativa Studio",
    "version": (3, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > Kinect Mocap",
    "description": "Import 52-bone + 52 ARKit face + WAV audio mocap takes, stream real-time Live Link UDP, & retarget for RAGE / GTA 6 / Unreal / Mixamo.",
    "category": "Animation",
}

import json
import math
from pathlib import Path
import re
import socket
from typing import Dict, List, Optional, Tuple

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector


# ---------------------------------------------------------------------------
# Blender 5.3 Layered/Slotted Action + Blender 4.x Compatibility Helpers
# ---------------------------------------------------------------------------
def _ensure_action_fcurves(id_obj, action_name: str):
    """Ensure id_obj has an Action and return an fcurves collection compatible with Blender 4.x & 5.3+."""
    if id_obj.animation_data is None:
        id_obj.animation_data_create()
    action = bpy.data.actions.new(name=action_name)
    id_obj.animation_data.action = action

    # Blender 5.0+ Slotted / Layered Action API
    if hasattr(action, "slots") and not hasattr(action, "fcurves"):
        from bpy_extras import anim_utils

        slot = action.slots.new(id_type=id_obj.id_type, name=id_obj.name)
        id_obj.animation_data.action_slot = slot
        cbag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        return action, cbag.fcurves

    # Legacy Blender 4.x fallback
    return action, action.fcurves


def _batch_write_fcurve(fcurves, data_path: str, array_index: int, frames: List[float], values: List[float]):
    fc = fcurves.find(data_path, index=array_index)
    if fc is None:
        fc = fcurves.new(data_path=data_path, index=array_index)
    n = len(frames)
    fc.keyframe_points.add(n)
    co = [0.0] * (2 * n)
    co[0::2] = frames
    co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.update()


# ---------------------------------------------------------------------------
# Smart Bone Auto-Matcher (RAGE SKEL_*, GTA 6 / Custom, Mixamo, Rigify)
# ---------------------------------------------------------------------------
RAGE_PED_MAP: Dict[str, str] = {
    "Hips": "SKEL_Pelvis",
    "Spine": "SKEL_Spine0",
    "Spine1": "SKEL_Spine1",
    "Spine2": "SKEL_Spine3",
    "Neck": "SKEL_Neck_1",
    "Head": "SKEL_Head",
    "LeftShoulder": "SKEL_L_Clavicle",
    "LeftUpperArm": "SKEL_L_UpperArm",
    "LeftLowerArm": "SKEL_L_Forearm",
    "LeftHand": "SKEL_L_Hand",
    "RightShoulder": "SKEL_R_Clavicle",
    "RightUpperArm": "SKEL_R_UpperArm",
    "RightLowerArm": "SKEL_R_Forearm",
    "RightHand": "SKEL_R_Hand",
    "LeftUpperLeg": "SKEL_L_Thigh",
    "LeftLowerLeg": "SKEL_L_Calf",
    "LeftFoot": "SKEL_L_Foot",
    "LeftToes": "SKEL_L_Toe0",
    "RightUpperLeg": "SKEL_R_Thigh",
    "RightLowerLeg": "SKEL_R_Calf",
    "RightFoot": "SKEL_R_Foot",
    "RightToes": "SKEL_R_Toe0",
    "LeftThumb1": "SKEL_L_Finger00", "LeftThumb2": "SKEL_L_Finger01", "LeftThumb3": "SKEL_L_Finger02",
    "LeftIndex1": "SKEL_L_Finger10", "LeftIndex2": "SKEL_L_Finger11", "LeftIndex3": "SKEL_L_Finger12",
    "LeftMiddle1": "SKEL_L_Finger20", "LeftMiddle2": "SKEL_L_Finger21", "LeftMiddle3": "SKEL_L_Finger22",
    "LeftRing1": "SKEL_L_Finger30", "LeftRing2": "SKEL_L_Finger31", "LeftRing3": "SKEL_L_Finger32",
    "LeftPinky1": "SKEL_L_Finger40", "LeftPinky2": "SKEL_L_Finger41", "LeftPinky3": "SKEL_L_Finger42",
    "RightThumb1": "SKEL_R_Finger00", "RightThumb2": "SKEL_R_Finger01", "RightThumb3": "SKEL_R_Finger02",
    "RightIndex1": "SKEL_R_Finger10", "RightIndex2": "SKEL_R_Finger11", "RightIndex3": "SKEL_R_Finger12",
    "RightMiddle1": "SKEL_R_Finger20", "RightMiddle2": "SKEL_R_Finger21", "RightMiddle3": "SKEL_R_Finger22",
    "RightRing1": "SKEL_R_Finger30", "RightRing2": "SKEL_R_Finger31", "RightRing3": "SKEL_R_Finger32",
    "RightPinky1": "SKEL_R_Finger40", "RightPinky2": "SKEL_R_Finger41", "RightPinky3": "SKEL_R_Finger42",
}

MIXAMO_MAP: Dict[str, str] = {
    "Hips": "mixamorig:Hips",
    "Spine": "mixamorig:Spine",
    "Spine1": "mixamorig:Spine1",
    "Spine2": "mixamorig:Spine2",
    "Neck": "mixamorig:Neck",
    "Head": "mixamorig:Head",
    "LeftShoulder": "mixamorig:LeftShoulder",
    "LeftUpperArm": "mixamorig:LeftArm",
    "LeftLowerArm": "mixamorig:LeftForeArm",
    "LeftHand": "mixamorig:LeftHand",
    "RightShoulder": "mixamorig:RightShoulder",
    "RightUpperArm": "mixamorig:RightArm",
    "RightLowerArm": "mixamorig:RightForeArm",
    "RightHand": "mixamorig:RightHand",
    "LeftUpperLeg": "mixamorig:LeftUpLeg",
    "LeftLowerLeg": "mixamorig:LeftLeg",
    "LeftFoot": "mixamorig:LeftFoot",
    "LeftToes": "mixamorig:LeftToeBase",
    "RightUpperLeg": "mixamorig:RightUpLeg",
    "RightLowerLeg": "mixamorig:RightLeg",
    "RightFoot": "mixamorig:RightFoot",
    "RightToes": "mixamorig:RightToeBase",
    "LeftThumb1": "mixamorig:LeftHandThumb1", "LeftThumb2": "mixamorig:LeftHandThumb2", "LeftThumb3": "mixamorig:LeftHandThumb3",
    "LeftIndex1": "mixamorig:LeftHandIndex1", "LeftIndex2": "mixamorig:LeftHandIndex2", "LeftIndex3": "mixamorig:LeftHandIndex3",
    "LeftMiddle1": "mixamorig:LeftHandMiddle1", "LeftMiddle2": "mixamorig:LeftHandMiddle2", "LeftMiddle3": "mixamorig:LeftHandMiddle3",
    "LeftRing1": "mixamorig:LeftHandRing1", "LeftRing2": "mixamorig:LeftHandRing2", "LeftRing3": "mixamorig:LeftHandRing3",
    "LeftPinky1": "mixamorig:LeftHandPinky1", "LeftPinky2": "mixamorig:LeftHandPinky2", "LeftPinky3": "mixamorig:LeftHandPinky3",
    "RightThumb1": "mixamorig:RightHandThumb1", "RightThumb2": "mixamorig:RightHandThumb2", "RightThumb3": "mixamorig:RightHandThumb3",
    "RightIndex1": "mixamorig:RightHandIndex1", "RightIndex2": "mixamorig:RightHandIndex2", "RightIndex3": "mixamorig:RightHandIndex3",
    "RightMiddle1": "mixamorig:RightHandMiddle1", "RightMiddle2": "mixamorig:RightHandMiddle2", "RightMiddle3": "mixamorig:RightHandMiddle3",
    "RightRing1": "mixamorig:RightHandRing1", "RightRing2": "mixamorig:RightHandRing2", "RightRing3": "mixamorig:RightHandRing3",
    "RightPinky1": "mixamorig:RightHandPinky1", "RightPinky2": "mixamorig:RightHandPinky2", "RightPinky3": "mixamorig:RightHandPinky3",
}

UNREAL_MANNEQUIN_MAP: Dict[str, str] = {
    "Hips": "pelvis",
    "Spine": "spine_01",
    "Spine1": "spine_02",
    "Spine2": "spine_03",
    "Neck": "neck_01",
    "Head": "head",
    "LeftShoulder": "clavicle_l",
    "LeftUpperArm": "upperarm_l",
    "LeftLowerArm": "lowerarm_l",
    "LeftHand": "hand_l",
    "RightShoulder": "clavicle_r",
    "RightUpperArm": "upperarm_r",
    "RightLowerArm": "lowerarm_r",
    "RightHand": "hand_r",
    "LeftUpperLeg": "thigh_l",
    "LeftLowerLeg": "calf_l",
    "LeftFoot": "foot_l",
    "LeftToes": "ball_l",
    "RightUpperLeg": "thigh_r",
    "RightLowerLeg": "calf_r",
    "RightFoot": "foot_r",
    "RightToes": "ball_r",
    "LeftThumb1": "thumb_01_l", "LeftThumb2": "thumb_02_l", "LeftThumb3": "thumb_03_l",
    "LeftIndex1": "index_01_l", "LeftIndex2": "index_02_l", "LeftIndex3": "index_03_l",
    "LeftMiddle1": "middle_01_l", "LeftMiddle2": "middle_02_l", "LeftMiddle3": "middle_03_l",
    "LeftRing1": "ring_01_l", "LeftRing2": "ring_02_l", "LeftRing3": "ring_03_l",
    "LeftPinky1": "pinky_01_l", "LeftPinky2": "pinky_02_l", "LeftPinky3": "pinky_03_l",
    "RightThumb1": "thumb_01_r", "RightThumb2": "thumb_02_r", "RightThumb3": "thumb_03_r",
    "RightIndex1": "index_01_r", "RightIndex2": "index_02_r", "RightIndex3": "index_03_r",
    "RightMiddle1": "middle_01_r", "RightMiddle2": "middle_02_r", "RightMiddle3": "middle_03_r",
    "RightRing1": "ring_01_r", "RightRing2": "ring_02_r", "RightRing3": "ring_03_r",
    "RightPinky1": "pinky_01_r", "RightPinky2": "pinky_02_r", "RightPinky3": "pinky_03_r",
}


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def auto_detect_bone_map(src_arm_obj, tgt_arm_obj, preset: str = "AUTO") -> Dict[str, str]:
    """Build {source_bone_name: target_bone_name} map for RAGE, GTA 6, Mixamo, Rigify, or custom rigs."""
    src_names = {b.name for b in src_arm_obj.data.bones}
    tgt_bones = list(tgt_arm_obj.data.bones)
    tgt_exact = {b.name: b.name for b in tgt_bones}
    tgt_lower = {b.name.lower(): b.name for b in tgt_bones}
    tgt_norm = {_norm_name(b.name): b.name for b in tgt_bones}

    if preset == "RAGE":
        return {k: tgt_exact[v] for k, v in RAGE_PED_MAP.items() if k in src_names and v in tgt_exact}
    if preset == "UNREAL":
        return {k: tgt_exact[v] for k, v in UNREAL_MANNEQUIN_MAP.items() if k in src_names and v in tgt_exact}
    if preset == "MIXAMO":
        return {k: tgt_exact[v] for k, v in MIXAMO_MAP.items() if k in src_names and v in tgt_exact}

    # AUTO: Try RAGE, Unreal Mannequin, then Mixamo, then exact/normalized, then smart anatomical heuristics
    for candidate_map in (RAGE_PED_MAP, UNREAL_MANNEQUIN_MAP, MIXAMO_MAP):
        hits = {k: tgt_exact[v] for k, v in candidate_map.items() if k in src_names and v in tgt_exact}
        if len(hits) >= 12:
            return hits

    mapping: Dict[str, str] = {}
    used_tgt = set()

    # Exact / normalized name match first
    for s in src_names:
        if s in tgt_exact:
            mapping[s] = s
            used_tgt.add(s)
        elif _norm_name(s) in tgt_norm:
            t = tgt_norm[_norm_name(s)]
            mapping[s] = t
            used_tgt.add(t)

    # Smart anatomical token search for custom/GTA 6/Rigify armatures
    def find_best(side: Optional[str], tokens: List[str], exclude: List[str] = ()) -> Optional[str]:
        for b in tgt_bones:
            if b.name in used_tgt:
                continue
            low = b.name.lower()
            if any(ex in low for ex in exclude):
                continue
            if side == "L" and not (
                low.endswith(".l") or low.endswith("_l") or "_l_" in low or "left" in low or low.startswith("l_")
            ):
                continue
            if side == "R" and not (
                low.endswith(".r") or low.endswith("_r") or "_r_" in low or "right" in low or low.startswith("r_")
            ):
                continue
            if any(tok in low for tok in tokens):
                return b.name
        return None

    heuristics = [
        ("Hips", None, ["pelvis", "hips", "hip"], ["root", "thigh", "upperleg"]),
        ("Spine", None, ["spine0", "spine_0", "spine_01", "spine1", "spine"], ["spine2", "spine3"]),
        ("Spine1", None, ["spine1", "spine_1", "spine_02", "spine01", "spine.001"], []),
        ("Spine2", None, ["spine3", "spine2", "spine_2", "spine_03", "chest", "spine.002", "spine.003"], []),
        ("Neck", None, ["neck_1", "neck1", "neck_01", "neck"], []),
        ("Head", None, ["head"], ["headtop", "head_end"]),
        ("LeftShoulder", "L", ["clavicle", "shoulder"], ["upper", "arm"]),
        ("LeftUpperArm", "L", ["upperarm", "upper_arm", "arm"], ["fore", "lower", "roll", "twist"]),
        ("LeftLowerArm", "L", ["forearm", "lowerarm", "lower_arm"], ["roll", "twist"]),
        ("LeftHand", "L", ["hand", "wrist"], ["thumb", "index", "middle", "ring", "pinky", "finger", "ik"]),
        ("RightShoulder", "R", ["clavicle", "shoulder"], ["upper", "arm"]),
        ("RightUpperArm", "R", ["upperarm", "upper_arm", "arm"], ["fore", "lower", "roll", "twist"]),
        ("RightLowerArm", "R", ["forearm", "lowerarm", "lower_arm"], ["roll", "twist"]),
        ("RightHand", "R", ["hand", "wrist"], ["thumb", "index", "middle", "ring", "pinky", "finger", "ik"]),
        ("LeftUpperLeg", "L", ["thigh", "upleg", "upperleg", "upper_leg"], ["roll", "twist"]),
        ("LeftLowerLeg", "L", ["calf", "shin", "lowerleg", "lower_leg", "leg"], ["upper", "up", "thigh", "roll"]),
        ("LeftFoot", "L", ["foot", "ankle"], ["toe", "ball", "ik"]),
        ("LeftToes", "L", ["toe", "ball"], ["ik"]),
        ("RightUpperLeg", "R", ["thigh", "upleg", "upperleg", "upper_leg"], ["roll", "twist"]),
        ("RightLowerLeg", "R", ["calf", "shin", "lowerleg", "lower_leg", "leg"], ["upper", "up", "thigh", "roll"]),
        ("RightFoot", "R", ["foot", "ankle"], ["toe", "ball", "ik"]),
        ("RightToes", "R", ["toe", "ball"], ["ik"]),
    ]

    for sname, side, toks, excl in heuristics:
        if sname in src_names and sname not in mapping:
            found = find_best(side, toks, excl)
            if found:
                mapping[sname] = found
                used_tgt.add(found)

    # Match finger chains (Thumb/Index/Middle/Ring/Pinky 1..3)
    finger_aliases = {
        "Thumb": ("thumb", "finger0"),
        "Index": ("index", "finger1"),
        "Middle": ("middle", "finger2"),
        "Ring": ("ring", "finger3"),
        "Pinky": ("pinky", "little", "finger4"),
    }
    for side_full, side_s in (("Left", "L"), ("Right", "R")):
        for fname, aliases in finger_aliases.items():
            for seg in (1, 2, 3):
                sname = f"{side_full}{fname}{seg}"
                if sname not in src_names or sname in mapping:
                    continue
                seg_toks = [f"{a}{seg}" for a in aliases] + [f"{a}_0{seg}" for a in aliases] + [f"{a}0{seg-1}" for a in aliases]
                found = find_best(side_s, seg_toks)
                if found:
                    mapping[sname] = found
                    used_tgt.add(found)

    return mapping


# ---------------------------------------------------------------------------
# Lossless .mocap.json Importer (Roll-Invariant Quaternion Math, Blender 5.3 Ready)
# ---------------------------------------------------------------------------
def import_mocap_json(filepath: str, context=None):
    """Import a .mocap.json take as a clean Z-Up Armature with exact quaternion keyframes & 52 ARKit face keys."""
    ctx = context or bpy.context
    p = Path(filepath)
    data = json.loads(p.read_text(encoding="utf-8"))

    take_name = data.get("take_name", p.stem)
    fps = float(data.get("fps", 30.0))
    n_frames = int(data["frame_count"])
    bones_meta = data["bones"]
    rest_hips = Vector(data["rest_hips_pos"])
    root_positions = data["root_positions"]
    local_quats_wxyz = data["local_quats_wxyz"]

    # Configure scene FPS and playback range
    scene = ctx.scene
    scene.render.fps = int(round(fps))
    scene.frame_start = 1
    scene.frame_end = max(1, n_frames)

    # Create Armature
    arm_data = bpy.data.armatures.new(f"Arm_{take_name}")
    arm_obj = bpy.data.objects.new(f"KinectMocap_{take_name}", arm_data)
    ctx.collection.objects.link(arm_obj)
    ctx.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    arm_obj.show_in_front = True

    # Build EditBones in exact actor-calibrated Z-Up T-pose (resting on Z = 0)
    bpy.ops.object.mode_set(mode="EDIT")
    eb_map = {}
    for bm in bones_meta:
        eb = arm_data.edit_bones.new(bm["name"])
        head = Vector(bm["head"])
        tail = Vector(bm["tail"])
        if (tail - head).length < 1e-4:
            tail = head + Vector((0.0, 0.0, 0.05))
        eb.head = head
        eb.tail = tail
        eb_map[bm["name"]] = eb

    for bm in bones_meta:
        par = bm.get("parent")
        if par and par in eb_map:
            eb_map[bm["name"]].parent = eb_map[par]
            eb_map[bm["name"]].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # Gather exact Blender rest 3x3 basis M_rest[b] for roll-invariant local pose rotation conversion!
    # Proof: R_pose_local[b] = M_rest[b]^T @ R_blender_local[b] @ M_rest[b]
    rest_rot_3x3: Dict[str, Matrix] = {}
    for b in arm_data.bones:
        rest_rot_3x3[b.name] = b.matrix_local.to_3x3().normalized()

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    # Create Blender 5.3 Slotted Action / FCurves
    _action, fcurves = _ensure_action_fcurves(arm_obj, f"Action_{take_name}")
    frames = [float(i + 1) for i in range(n_frames)]

    # Keyframe Hips root location in Hips bone-local rest space!
    m_hips_T = rest_rot_3x3["Hips"].transposed()
    loc_x, loc_y, loc_z = [], [], []
    for t in range(n_frames):
        delta_world = Vector(root_positions[t]) - rest_hips
        delta_local = m_hips_T @ delta_world
        loc_x.append(float(delta_local.x))
        loc_y.append(float(delta_local.y))
        loc_z.append(float(delta_local.z))

    _batch_write_fcurve(fcurves, 'pose.bones["Hips"].location', 0, frames, loc_x)
    _batch_write_fcurve(fcurves, 'pose.bones["Hips"].location', 1, frames, loc_y)
    _batch_write_fcurve(fcurves, 'pose.bones["Hips"].location', 2, frames, loc_z)

    # Keyframe all 52 bone quaternions (zero gimbal lock, exact bone-roll compensation!)
    for bm in bones_meta:
        bname = bm["name"]
        quats_raw = local_quats_wxyz.get(bname)
        if not quats_raw:
            continue
        m_rest = rest_rot_3x3[bname]
        m_rest_T = m_rest.transposed()
        qw, qx, qy, qz = [], [], [], []
        prev_q: Optional[Quaternion] = None
        for t in range(n_frames):
            q_b = Quaternion(quats_raw[t]).normalized()
            r_b = q_b.to_matrix()
            r_pose = m_rest_T @ r_b @ m_rest
            q_pose = r_pose.to_quaternion().normalized()
            if prev_q is not None and q_pose.dot(prev_q) < 0.0:
                q_pose.negate()
            prev_q = q_pose
            qw.append(float(q_pose.w))
            qx.append(float(q_pose.x))
            qy.append(float(q_pose.y))
            qz.append(float(q_pose.z))

        dp = f'pose.bones["{bname}"].rotation_quaternion'
        _batch_write_fcurve(fcurves, dp, 0, frames, qw)
        _batch_write_fcurve(fcurves, dp, 1, frames, qx)
        _batch_write_fcurve(fcurves, dp, 2, frames, qy)
        _batch_write_fcurve(fcurves, dp, 3, frames, qz)

    # Import 52 ARKit facial blendshapes onto Armature custom properties
    face_names = data.get("face_blendshape_names", [])
    face_vals = data.get("face_blendshapes", [])
    if data.get("include_face", False) and face_names and len(face_vals) == n_frames:
        for ch_i, cname in enumerate(face_names):
            prop_name = f"face_{cname}"
            arm_obj[prop_name] = 0.0
            vals = [float(face_vals[t][ch_i]) for t in range(n_frames)]
            _batch_write_fcurve(fcurves, f'["{prop_name}"]', 0, frames, vals)

    # Import synchronized audio.wav into Blender Video Sequencer if present!
    audio_wav = data.get("audio_wav", "")
    if audio_wav and Path(audio_wav).exists():
        try:
            if scene.sequence_editor is None:
                scene.sequence_editor_create()
            se = scene.sequence_editor
            seq_coll = se.strips if hasattr(se, "strips") else getattr(se, "sequences", None)
            if seq_coll is not None:
                strip = seq_coll.new_sound(name=f"Audio_{take_name}", filepath=str(Path(audio_wav)), channel=1, frame_start=1)
                off_sec = float(data.get("audio_offset_sec", 0.0))
                if off_sec > 0.0:
                    strip.frame_offset_start = int(round(off_sec * fps))
        except Exception:
            pass

    scene.frame_set(1)
    return arm_obj


# ---------------------------------------------------------------------------
# 1-Click Rest-Compensated World-Delta Retargeter (RAGE / GTA 6 / Unreal / Custom)
# ---------------------------------------------------------------------------
def retarget_animation(
    context,
    src_obj,
    tgt_obj,
    bone_map: Dict[str, str],
    split_rage_root: bool = True,
    scale_root_motion: bool = True,
    yaw_offset_deg: float = 0.0,
    arm_rest_offset_deg: float = 0.0,
    pelvis_z_offset: float = 0.0,
    root_motion_scale: float = 1.0,
    decimate_tol: float = 0.0,
):
    """Bake rest-pose-compensated world rotation transfer from src_obj -> tgt_obj.

    Supports A-pose <-> T-pose alignment offsets, global yaw offset, RAGE SKEL_ROOT travel split,
    and optional error-bounded keyframe decimation for compact RAGE/FBX clips.
    """
    scene = context.scene
    f_start, f_end = scene.frame_start, scene.frame_end
    frames = [float(f) for f in range(f_start, f_end + 1)]
    n_frames = len(frames)

    # Inverse lookup: target bone -> source bone
    tgt_to_src = {t: s for s, t in bone_map.items() if s in src_obj.pose.bones and t in tgt_obj.pose.bones}
    if not tgt_to_src:
        raise ValueError("No mapped bones matched between Source and Target armatures.")

    # Topological parent->child order on target armature
    def depth(bone):
        d = 0
        p = bone.parent
        while p is not None:
            d += 1
            p = p.parent
        return d

    tgt_ordered = sorted(tgt_obj.data.bones, key=depth)
    src_rest_3 = {b.name: b.matrix_local.to_3x3().normalized() for b in src_obj.data.bones}
    tgt_rest_3 = {b.name: b.matrix_local.to_3x3().normalized() for b in tgt_obj.data.bones}

    # Find Hips/Pelvis & optional SKEL_ROOT / mover on target
    tgt_hips_name = bone_map.get("Hips")
    rage_root_name = None
    if split_rage_root:
        for cand in ("SKEL_ROOT", "mover", "root", "Root", "ROOT"):
            if cand in tgt_obj.pose.bones and cand != tgt_hips_name:
                rage_root_name = cand
                break

    # Compute leg-height ratio for accurate stride scaling
    src_hips_z = max(0.2, float(src_obj.data.bones["Hips"].head_local.z)) if "Hips" in src_obj.data.bones else 0.95
    tgt_hips_z = (
        max(0.2, float(tgt_obj.data.bones[tgt_hips_name].head_local.z))
        if (tgt_hips_name and tgt_hips_name in tgt_obj.data.bones)
        else src_hips_z
    )
    height_scale = (tgt_hips_z / src_hips_z) if scale_root_motion else 1.0

    R_yaw = Matrix.Rotation(math.radians(yaw_offset_deg), 3, "Z")
    R_arm_l = Matrix.Rotation(math.radians(arm_rest_offset_deg), 3, "Y")
    R_arm_r = Matrix.Rotation(math.radians(-arm_rest_offset_deg), 3, "Y")

    for pb in tgt_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    out_quats: Dict[str, List[Quaternion]] = {tb.name: [] for tb in tgt_ordered if tb.name in tgt_to_src}
    out_hips_loc: List[Vector] = []
    out_root_loc: List[Vector] = []

    src_hips_rest_pos = src_obj.data.bones["Hips"].head_local.copy() if "Hips" in src_obj.data.bones else Vector()

    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        deps = context.evaluated_depsgraph_get()
        src_eval = src_obj.evaluated_get(deps)

        # Compute source world rotation deltas W_src[s] = R_yaw @ M_posed_3 @ M_rest_3^T
        src_W: Dict[str, Matrix] = {}
        for s_name in bone_map.keys():
            if s_name in src_eval.pose.bones:
                m_p3 = src_eval.pose.bones[s_name].matrix.to_3x3().normalized()
                w_mat = R_yaw @ (m_p3 @ src_rest_3[s_name].transposed())
                if s_name == "LeftUpperArm" and abs(arm_rest_offset_deg) > 1e-3:
                    w_mat = w_mat @ R_arm_l
                elif s_name == "RightUpperArm" and abs(arm_rest_offset_deg) > 1e-3:
                    w_mat = w_mat @ R_arm_r
                src_W[s_name] = w_mat

        # Traverse target hierarchy top-down and solve local pose quaternion
        tgt_posed_3: Dict[str, Matrix] = {}
        for tb in tgt_ordered:
            tname = tb.name
            pname = tb.parent.name if tb.parent else None
            if tname in tgt_to_src and tgt_to_src[tname] in src_W:
                w_src = src_W[tgt_to_src[tname]]
                m_desired = w_src @ tgt_rest_3[tname]
                if pname is not None and pname in tgt_posed_3:
                    m_base = tgt_posed_3[pname] @ (tgt_rest_3[pname].transposed() @ tgt_rest_3[tname])
                else:
                    m_base = tgt_rest_3[tname]
                r_local = m_base.transposed() @ m_desired
                q_loc = r_local.to_quaternion().normalized()
                if out_quats[tname] and q_loc.dot(out_quats[tname][-1]) < 0.0:
                    q_loc.negate()
                out_quats[tname].append(q_loc)
                tgt_posed_3[tname] = m_desired
            else:
                if pname is not None and pname in tgt_posed_3:
                    tgt_posed_3[tname] = tgt_posed_3[pname] @ (tgt_rest_3[pname].transposed() @ tgt_rest_3[tname])
                else:
                    tgt_posed_3[tname] = tgt_rest_3[tname]

        # Root motion transfer (with yaw rotation, scale, Z offset & optional SKEL_ROOT XY split for RAGE!)
        if "Hips" in src_eval.pose.bones and tgt_hips_name and tgt_hips_name in tgt_obj.pose.bones:
            raw_disp = (src_eval.pose.bones["Hips"].matrix.translation - src_hips_rest_pos) * height_scale
            src_disp = R_yaw @ Vector((raw_disp.x * root_motion_scale, raw_disp.y * root_motion_scale, raw_disp.z + pelvis_z_offset))
            if rage_root_name:
                xy_world = Vector((src_disp.x, src_disp.y, 0.0))
                z_world = Vector((0.0, 0.0, src_disp.z))
                out_root_loc.append(tgt_rest_3[rage_root_name].transposed() @ xy_world)
                out_hips_loc.append(tgt_rest_3[tgt_hips_name].transposed() @ z_world)
            else:
                out_hips_loc.append(tgt_rest_3[tgt_hips_name].transposed() @ src_disp)

    # Optional Ramer-Douglas-Peucker error-bounded keyframe decimation for compact RAGE/FBX clips
    def _decimate_curve(xs: List[float], ys: List[float], tol: float) -> Tuple[List[float], List[float]]:
        if tol <= 1e-6 or len(xs) <= 3:
            return xs, ys
        keep = [False] * len(xs)
        keep[0] = True
        keep[-1] = True
        stack = [(0, len(xs) - 1)]
        while stack:
            a, b = stack.pop()
            if b - a <= 1:
                continue
            xa, ya = xs[a], ys[a]
            xb, yb = xs[b], ys[b]
            dx = max(xb - xa, 1e-6)
            best_i = -1
            best_err = 0.0
            for i in range(a + 1, b):
                t = (xs[i] - xa) / dx
                interp = ya + t * (yb - ya)
                err = abs(ys[i] - interp)
                if err > best_err:
                    best_err = err
                    best_i = i
            if best_err > tol and best_i > a:
                keep[best_i] = True
                stack.append((a, best_i))
                stack.append((best_i, b))
        return [xs[i] for i in range(len(xs)) if keep[i]], [ys[i] for i in range(len(ys)) if keep[i]]

    # Batch-write clean Blender 5.3 Slotted Action onto Target Armature
    _action, fcurves = _ensure_action_fcurves(tgt_obj, f"Retarget_{src_obj.name}")

    for tname, qlist in out_quats.items():
        dp = f'pose.bones["{tname}"].rotation_quaternion'
        for idx_c, series in enumerate(([q.w for q in qlist], [q.x for q in qlist], [q.y for q in qlist], [q.z for q in qlist])):
            fx, fy = _decimate_curve(frames, series, decimate_tol)
            _batch_write_fcurve(fcurves, dp, idx_c, fx, fy)

    if out_hips_loc and tgt_hips_name:
        dp = f'pose.bones["{tgt_hips_name}"].location'
        for idx_c, series in enumerate(([v.x for v in out_hips_loc], [v.y for v in out_hips_loc], [v.z for v in out_hips_loc])):
            fx, fy = _decimate_curve(frames, series, decimate_tol)
            _batch_write_fcurve(fcurves, dp, idx_c, fx, fy)

    if out_root_loc and rage_root_name:
        dp = f'pose.bones["{rage_root_name}"].location'
        for idx_c, series in enumerate(([v.x for v in out_root_loc], [v.y for v in out_root_loc], [v.z for v in out_root_loc])):
            fx, fy = _decimate_curve(frames, series, decimate_tol)
            _batch_write_fcurve(fcurves, dp, idx_c, fx, fy)

    scene.frame_set(f_start)
    return len(out_quats)


def export_rage_ready_fbx(context, tgt_obj, out_fbx_path: str, lock_30fps: bool = True) -> str:
    """Lock to RAGE 30 FPS standard and export selected Target Armature animation as clean game-ready FBX."""
    scene = context.scene
    if lock_30fps:
        scene.render.fps = 30
    bpy.ops.object.select_all(action="DESELECT")
    tgt_obj.select_set(True)
    context.view_layer.objects.active = tgt_obj
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx_path),
        use_selection=True,
        object_types={"ARMATURE"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_simplify_factor=0.5,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
    )
    return str(out_fbx_path)


# ---------------------------------------------------------------------------
# 52 ARKit Face Blendshape -> Character Mesh Shape Keys Binder
# ---------------------------------------------------------------------------
def bind_face_blendshapes_to_mesh(src_arm_obj, mesh_obj) -> int:
    """Link animated face_* custom properties on src_arm_obj to matching Shape Keys on mesh_obj via drivers."""
    sk = getattr(mesh_obj.data, "shape_keys", None)
    if sk is None or not sk.key_blocks:
        return 0

    src_props = {k[5:]: k for k in src_arm_obj.keys() if k.startswith("face_")}
    src_norm = {_norm_name(k): prop for k, prop in src_props.items()}
    bound = 0

    for kb in sk.key_blocks:
        if kb.name == "Basis":
            continue
        prop_name = src_props.get(kb.name) or src_norm.get(_norm_name(kb.name))
        if not prop_name:
            continue
        kb.driver_remove("value")
        drv = kb.driver_add("value").driver
        drv.type = "AVERAGE"
        var = drv.variables.new()
        var.name = "val"
        var.type = "SINGLE_PROP"
        var.targets[0].id = src_arm_obj
        var.targets[0].data_path = f'["{prop_name}"]'
        bound += 1
    return bound


# ---------------------------------------------------------------------------
# Blender UI Panel, Properties & Operators
# ---------------------------------------------------------------------------
class KMocapSettings(bpy.types.PropertyGroup):
    source_armature: PointerProperty(
        name="Source Rig",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
    )
    target_armature: PointerProperty(
        name="Target Rig",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "ARMATURE",
    )
    face_mesh: PointerProperty(
        name="Head Mesh",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "MESH",
    )
    retarget_preset: EnumProperty(
        name="Target Rig Preset",
        items=[
            ("AUTO", "Auto-Detect (GTA 6 / RAGE / Unreal / Mixamo / Custom)", "Smart anatomical bone matcher"),
            ("RAGE", "RAGE / GTA Ped (SKEL_*)", "Standard Rockstar RAGE SKEL_* ped hierarchy"),
            ("UNREAL", "Unreal Mannequin / MetaHuman", "Standard UE4/UE5 Mannequin hierarchy"),
            ("MIXAMO", "Mixamo", "Standard Mixamo humanoid hierarchy"),
        ],
        default="AUTO",
    )
    split_rage_root: BoolProperty(
        name="Split Travel to SKEL_ROOT",
        description="Moves horizontal XY locomotion onto SKEL_ROOT / mover for RAGE engine animations",
        default=True,
    )
    scale_root_motion: BoolProperty(
        name="Scale Stride to Character Height",
        default=True,
    )
    yaw_offset_deg: FloatProperty(
        name="Facing Yaw Offset (deg)",
        description="Rotate retargeted facing direction around Z",
        default=0.0,
        min=-180.0,
        max=180.0,
    )
    arm_rest_offset_deg: FloatProperty(
        name="Arm A/T-Pose Offset (deg)",
        description="Fine-tune shoulder drop/lift when retargeting between T-pose and A-pose rigs",
        default=0.0,
        min=-45.0,
        max=45.0,
    )
    pelvis_z_offset: FloatProperty(
        name="Pelvis Floor Offset (m)",
        description="Adjust character vertical floor contact offset",
        default=0.0,
        min=-0.35,
        max=0.35,
    )
    root_motion_scale: FloatProperty(
        name="Root Travel Scale",
        description="Set 0.0 for in-place locomotion cycles, 1.0 for real metric travel",
        default=1.0,
        min=0.0,
        max=2.0,
    )
    decimate_tol: FloatProperty(
        name="Keyframe Simplify Tol",
        description="Error-bounded keyframe reduction (0 = lossless every frame; 0.002 = compact RAGE clips)",
        default=0.0,
        min=0.0,
        max=0.02,
        precision=4,
    )
    custom_map_path: StringProperty(
        name="Custom Map JSON",
        subtype="FILE_PATH",
        default="",
    )
    live_port: IntProperty(
        name="Live Link UDP Port",
        default=9765,
        min=1024,
        max=65535,
    )
    live_active: BoolProperty(
        name="Live Link Connected",
        default=False,
    )
    live_record_keys: BoolProperty(
        name="Record Live Keyframes",
        description="Insert keyframes at the current timeline frame while streaming live",
        default=False,
    )


class KMOCAP_OT_ImportTake(bpy.types.Operator, ImportHelper):
    bl_idname = "kmocap.import_take"
    bl_label = "Import .mocap.json Take"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.mocap.json;*.json", options={"HIDDEN"})

    def execute(self, context):
        arm = import_mocap_json(self.filepath, context)
        context.scene.kmocap.source_armature = arm
        self.report({"INFO"}, f"Imported Kinect Mocap take: {arm.name}")
        return {"FINISHED"}


class KMOCAP_OT_Retarget(bpy.types.Operator):
    bl_idname = "kmocap.retarget"
    bl_label = "Retarget Animation to Target Rig"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cfg = context.scene.kmocap
        if not cfg.source_armature or not cfg.target_armature:
            self.report({"ERROR"}, "Select both a Source Rig and Target Rig first.")
            return {"CANCELLED"}
        if cfg.custom_map_path and Path(cfg.custom_map_path).exists():
            bmap = json.loads(Path(cfg.custom_map_path).read_text(encoding="utf-8"))
        else:
            bmap = auto_detect_bone_map(cfg.source_armature, cfg.target_armature, cfg.retarget_preset)

        if not bmap:
            self.report({"ERROR"}, "Could not match any bones between Source and Target rigs.")
            return {"CANCELLED"}

        n = retarget_animation(
            context,
            cfg.source_armature,
            cfg.target_armature,
            bmap,
            split_rage_root=cfg.split_rage_root,
            scale_root_motion=cfg.scale_root_motion,
            yaw_offset_deg=cfg.yaw_offset_deg,
            arm_rest_offset_deg=cfg.arm_rest_offset_deg,
            pelvis_z_offset=cfg.pelvis_z_offset,
            root_motion_scale=cfg.root_motion_scale,
            decimate_tol=cfg.decimate_tol,
        )
        self.report({"INFO"}, f"Retargeted {n} bones onto {cfg.target_armature.name}!")
        return {"FINISHED"}


class KMOCAP_OT_ExportRageFBX(bpy.types.Operator, ExportHelper):
    bl_idname = "kmocap.export_rage_fbx"
    bl_label = "Export RAGE / Game-Ready .FBX (30 FPS)"
    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})

    def execute(self, context):
        cfg = context.scene.kmocap
        tgt = cfg.target_armature or cfg.source_armature
        if not tgt:
            self.report({"ERROR"}, "Select a Target or Source Rig first.")
            return {"CANCELLED"}
        out = export_rage_ready_fbx(context, tgt, self.filepath, lock_30fps=True)
        self.report({"INFO"}, f"Exported RAGE game-ready 30 FPS FBX: {out}")
        return {"FINISHED"}


class KMOCAP_OT_ExportDetectedMap(bpy.types.Operator):
    bl_idname = "kmocap.export_bone_map"
    bl_label = "Save Auto-Detected Bone Map JSON"

    def execute(self, context):
        cfg = context.scene.kmocap
        if not cfg.source_armature or not cfg.target_armature:
            self.report({"ERROR"}, "Select both Source and Target armatures first.")
            return {"CANCELLED"}
        bmap = auto_detect_bone_map(cfg.source_armature, cfg.target_armature, cfg.retarget_preset)
        out = Path.home() / f"kmocap_map_{cfg.target_armature.name}.json"
        out.write_text(json.dumps(bmap, indent=2), encoding="utf-8")
        cfg.custom_map_path = str(out)
        self.report({"INFO"}, f"Saved {len(bmap)}-bone map to {out}")
        return {"FINISHED"}


class KMOCAP_OT_BindFace(bpy.types.Operator):
    bl_idname = "kmocap.bind_face"
    bl_label = "Bind 52 ARKit Face Blendshapes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        cfg = context.scene.kmocap
        if not cfg.source_armature or not cfg.face_mesh:
            self.report({"ERROR"}, "Select both Source Rig and Head Mesh.")
            return {"CANCELLED"}
        n = bind_face_blendshapes_to_mesh(cfg.source_armature, cfg.face_mesh)
        self.report({"INFO"}, f"Linked {n} ARKit facial shape keys onto {cfg.face_mesh.name}!")
        return {"FINISHED"}


def _apply_live_link_packet(context, pkt: dict) -> bool:
    """Apply a single KMS_LIVE_V1 UDP packet to Target (or Source) Armature + optional Head Mesh."""
    if pkt.get("fmt") != "KMS_LIVE_V1":
        return False
    cfg = context.scene.kmocap
    arm = cfg.target_armature or cfg.source_armature
    if arm is None or arm.type != "ARMATURE":
        return False

    quats = pkt.get("quats", {})
    if not quats:
        return False

    # Build/cache bone mapping on the armature object
    tgt_bones = {b.name for b in arm.data.bones}
    bmap: Dict[str, str] = {}
    for s_name in quats.keys():
        if s_name in tgt_bones:
            bmap[s_name] = s_name
        elif s_name in RAGE_PED_MAP and RAGE_PED_MAP[s_name] in tgt_bones:
            bmap[s_name] = RAGE_PED_MAP[s_name]
        elif s_name in UNREAL_MANNEQUIN_MAP and UNREAL_MANNEQUIN_MAP[s_name] in tgt_bones:
            bmap[s_name] = UNREAL_MANNEQUIN_MAP[s_name]
        elif s_name in MIXAMO_MAP and MIXAMO_MAP[s_name] in tgt_bones:
            bmap[s_name] = MIXAMO_MAP[s_name]

    # Compute world rotation delta per source bone in Blender Z-up
    # Parent hierarchy for standard STUDIO_BONES
    parent_map = {
        "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck",
        "LeftShoulder": "Spine2", "LeftUpperArm": "LeftShoulder", "LeftLowerArm": "LeftUpperArm", "LeftHand": "LeftLowerArm",
        "RightShoulder": "Spine2", "RightUpperArm": "RightShoulder", "RightLowerArm": "RightUpperArm", "RightHand": "RightLowerArm",
        "LeftUpperLeg": "Hips", "LeftLowerLeg": "LeftUpperLeg", "LeftFoot": "LeftLowerLeg", "LeftToes": "LeftFoot",
        "RightUpperLeg": "Hips", "RightLowerLeg": "RightUpperLeg", "RightFoot": "RightLowerLeg", "RightToes": "RightFoot",
    }
    src_W: Dict[str, Matrix] = {}

    def get_src_world(sname: str) -> Matrix:
        if sname in src_W:
            return src_W[sname]
        q_arr = quats.get(sname)
        r_loc = Quaternion(q_arr).normalized().to_matrix() if q_arr else Matrix.Identity(3)
        par = parent_map.get(sname)
        w_mat = (get_src_world(par) @ r_loc) if (par and par in quats) else r_loc
        src_W[sname] = w_mat
        return w_mat

    for s_name in bmap.keys():
        get_src_world(s_name)

    tgt_rest_3 = {b.name: b.matrix_local.to_3x3().normalized() for b in arm.data.bones}
    tgt_to_src = {t: s for s, t in bmap.items()}
    tgt_posed_3: Dict[str, Matrix] = {}

    def depth(bone):
        d, p = 0, bone.parent
        while p is not None:
            d += 1
            p = p.parent
        return d

    for tb in sorted(arm.data.bones, key=depth):
        tname = tb.name
        pname = tb.parent.name if tb.parent else None
        if tname in tgt_to_src and tgt_to_src[tname] in src_W:
            m_desired = src_W[tgt_to_src[tname]] @ tgt_rest_3[tname]
            m_base = (
                tgt_posed_3[pname] @ (tgt_rest_3[pname].transposed() @ tgt_rest_3[tname])
                if (pname and pname in tgt_posed_3)
                else tgt_rest_3[tname]
            )
            q_loc = (m_base.transposed() @ m_desired).to_quaternion().normalized()
            pb = arm.pose.bones[tname]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q_loc
            if cfg.live_record_keys:
                pb.keyframe_insert(data_path="rotation_quaternion")
            tgt_posed_3[tname] = m_desired
        else:
            tgt_posed_3[tname] = (
                tgt_posed_3[pname] @ (tgt_rest_3[pname].transposed() @ tgt_rest_3[tname])
                if (pname and pname in tgt_posed_3)
                else tgt_rest_3[tname]
            )

    # Apply live root translation onto Hips/Pelvis
    root_arr = pkt.get("root")
    tgt_hips = bmap.get("Hips")
    if root_arr and tgt_hips and tgt_hips in arm.pose.bones:
        rest_h = arm.data.bones[tgt_hips].head_local
        disp = Vector(root_arr) - Vector((0.0, 0.0, rest_h.z))
        pb_h = arm.pose.bones[tgt_hips]
        pb_h.location = tgt_rest_3[tgt_hips].transposed() @ disp
        if cfg.live_record_keys:
            pb_h.keyframe_insert(data_path="location")

    # Apply live 52 ARKit face weights directly to Head Mesh shape keys
    face = pkt.get("face")
    if face and cfg.face_mesh and getattr(cfg.face_mesh.data, "shape_keys", None):
        sk = cfg.face_mesh.data.shape_keys
        face_norm = {_norm_name(k): float(v) for k, v in face.items()}
        for kb in sk.key_blocks:
            if kb.name == "Basis":
                continue
            val = face.get(kb.name, face_norm.get(_norm_name(kb.name), 0.0))
            kb.value = max(0.0, min(1.0, float(val)))
            if cfg.live_record_keys:
                kb.keyframe_insert(data_path="value")
    return True


class KMOCAP_OT_LiveLinkToggle(bpy.types.Operator):
    bl_idname = "kmocap.live_link_toggle"
    bl_label = "Toggle Real-Time Live Link (UDP)"
    _timer = None
    _sock = None

    def modal(self, context, event):
        cfg = context.scene.kmocap
        if not cfg.live_active:
            self._cleanup(context)
            return {"FINISHED"}
        if event.type == "TIMER" and self._sock is not None:
            latest = None
            for _ in range(16):
                try:
                    raw, _ = self._sock.recvfrom(65535)
                    latest = raw
                except BlockingIOError:
                    break
                except Exception:
                    break
            if latest is not None:
                try:
                    pkt = json.loads(latest.decode("utf-8"))
                    _apply_live_link_packet(context, pkt)
                except Exception:
                    pass
        return {"PASS_THROUGH"}

    def execute(self, context):
        cfg = context.scene.kmocap
        if cfg.live_active:
            cfg.live_active = False
            self.report({"INFO"}, "Live Link stopped.")
            return {"FINISHED"}

        if not (cfg.target_armature or cfg.source_armature):
            self.report({"ERROR"}, "Select a Target Rig or Source Rig before connecting Live Link.")
            return {"CANCELLED"}

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", int(cfg.live_port)))
            s.setblocking(False)
            self._sock = s
        except Exception as exc:
            self.report({"ERROR"}, f"Could not open UDP port {cfg.live_port}: {exc}")
            return {"CANCELLED"}

        cfg.live_active = True
        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 60.0, window=context.window)
        wm.modal_handler_add(self)
        self.report({"INFO"}, f"Live Link listening on UDP 127.0.0.1:{cfg.live_port}!")
        return {"RUNNING_MODAL"}

    def _cleanup(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class KMOCAP_PT_MainPanel(bpy.types.Panel):
    bl_label = "Kinect Mocap Studio"
    bl_idname = "KMOCAP_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Kinect Mocap"

    def draw(self, context):
        layout = self.layout
        cfg = context.scene.kmocap

        box = layout.box()
        box.label(text="1. Import Take", icon="IMPORT")
        box.operator("kmocap.import_take", icon="ARMATURE_DATA")

        box2 = layout.box()
        box2.label(text="2. Retarget to RAGE / GTA 6 / Unreal", icon="MOD_ARMATURE")
        box2.prop(cfg, "source_armature")
        box2.prop(cfg, "target_armature")
        box2.prop(cfg, "retarget_preset")
        box2.prop(cfg, "split_rage_root")
        box2.prop(cfg, "scale_root_motion")
        box2.prop(cfg, "yaw_offset_deg")
        box2.prop(cfg, "arm_rest_offset_deg")
        box2.prop(cfg, "pelvis_z_offset")
        box2.prop(cfg, "root_motion_scale")
        box2.prop(cfg, "decimate_tol")
        box2.prop(cfg, "custom_map_path")
        box2.operator("kmocap.retarget", icon="PLAY")
        box2.operator("kmocap.export_bone_map", icon="FILE_TICK")
        box2.operator("kmocap.export_rage_fbx", icon="EXPORT")

        box3 = layout.box()
        box3.label(text="3. 52 ARKit Face Blendshapes", icon="MESH_MONKEY")
        box3.prop(cfg, "face_mesh")
        box3.operator("kmocap.bind_face", icon="DRIVER")

        box4 = layout.box()
        box4.label(text="4. Real-Time Live Link (UDP)", icon="RADIOBUT_ON" if cfg.live_active else "LINKED")
        box4.prop(cfg, "live_port")
        box4.prop(cfg, "live_record_keys")
        lbl = "Stop Live Link" if cfg.live_active else "Connect Live Stream (UDP)"
        box4.operator("kmocap.live_link_toggle", text=lbl, icon="PAUSE" if cfg.live_active else "PLAY")


_CLASSES = (
    KMocapSettings,
    KMOCAP_OT_ImportTake,
    KMOCAP_OT_Retarget,
    KMOCAP_OT_ExportDetectedMap,
    KMOCAP_OT_ExportRageFBX,
    KMOCAP_OT_BindFace,
    KMOCAP_OT_LiveLinkToggle,
    KMOCAP_PT_MainPanel,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.kmocap = PointerProperty(type=KMocapSettings)


def unregister():
    del bpy.types.Scene.kmocap
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
