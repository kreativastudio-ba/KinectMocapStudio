"""Unified 52-bone Humanoid Skeleton + COCO-WholeBody 133 + Kinect 25 + RAGE/Blender mappings.

Canonical Studio World Space (Right-Handed, Y-Up):
  +X : Character's Left
  +Y : Up (aligned to Kinect FloorClipPlane, floor at Y = 0)
  +Z : Forward (character facing Kinect sensor)

Blender Z-Up conversion (pure +90 deg X rotation, det = +1):
  X_blender =  X_world
  Y_blender = -Z_world   (character faces -Y in Blender Front View)
  Z_blender =  Y_world   (floor at Z = 0)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Kinect v2 SDK 2.0 Joint Indices (JointType enum, 0..24)
# ---------------------------------------------------------------------------
KINECT_JOINTS = [
    "SpineBase",       # 0
    "SpineMid",        # 1
    "Neck",            # 2
    "Head",            # 3
    "ShoulderLeft",    # 4
    "ElbowLeft",       # 5
    "WristLeft",       # 6
    "HandLeft",        # 7
    "ShoulderRight",   # 8
    "ElbowRight",      # 9
    "WristRight",      # 10
    "HandRight",       # 11
    "HipLeft",         # 12
    "KneeLeft",        # 13
    "AnkleLeft",       # 14
    "FootLeft",        # 15
    "HipRight",        # 16
    "KneeRight",       # 17
    "AnkleRight",      # 18
    "FootRight",       # 19
    "SpineShoulder",   # 20
    "HandTipLeft",     # 21
    "ThumbLeft",       # 22
    "HandTipRight",    # 23
    "ThumbRight",      # 24
]

KINECT_BONES: List[Tuple[int, int]] = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]


# ---------------------------------------------------------------------------
# COCO-WholeBody 133 Keypoint Indices (RTMW / RTMW3D)
# ---------------------------------------------------------------------------
# 0..16:  Body (nose, l_eye, r_eye, l_ear, r_ear, l_sh, r_sh, l_elb, r_elb,
#               l_wri, r_wri, l_hip, r_hip, l_knee, r_knee, l_ank, r_ank)
# 17..22: Foot (l_big_toe, l_small_toe, l_heel, r_big_toe, r_small_toe, r_heel)
# 23..90: Face (68 landmarks)
# 91..111:  Left Hand (21 landmarks: 0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky)
# 112..132: Right Hand (21 landmarks)
WB = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6,
    "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10,
    "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14,
    "l_ankle": 15, "r_ankle": 16,
    "l_big_toe": 17, "l_small_toe": 18, "l_heel": 19,
    "r_big_toe": 20, "r_small_toe": 21, "r_heel": 22,
    "face_start": 23, "face_end": 91,
    "l_hand_start": 91,   # 91..111
    "r_hand_start": 112,  # 112..132
}

# Pairs of (wholebody_idx, kinect_idx) used to anchor RTMW3D to Kinect metric 3D
WB_TO_KINECT_ANCHORS: List[Tuple[int, int]] = [
    (5, 4),    # ShoulderLeft
    (6, 8),    # ShoulderRight
    (7, 5),    # ElbowLeft
    (8, 9),    # ElbowRight
    (9, 6),    # WristLeft
    (10, 10),  # WristRight
    (11, 12),  # HipLeft
    (12, 16),  # HipRight
    (13, 13),  # KneeLeft
    (14, 17),  # KneeRight
    (15, 14),  # AnkleLeft
    (16, 18),  # AnkleRight
]


# ---------------------------------------------------------------------------
# 52 ARKit Facial Blendshape Names (MediaPipe FaceLandmarker output order)
# ---------------------------------------------------------------------------
ARKIT_BLENDSHAPES: List[str] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
]


# ---------------------------------------------------------------------------
# Unified 52-Bone Studio Skeleton Definition (Canonical T-Pose, Y-Up, +Z Front)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BoneDef:
    name: str
    parent: Optional[str]
    # Offset from parent head to this bone's head in canonical T-pose (meters)
    rest_offset: Tuple[float, float, float]
    # Direction from this bone's head to its tail (unit vector in canonical T-pose)
    rest_dir: Tuple[float, float, float]
    default_length: float
    # Secondary reference axis for twist-free rest basis (canonical T-pose)
    rest_fwd: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    is_finger: bool = False


def _make_finger_bones(side: str) -> List[BoneDef]:
    s = 1.0 if side == "Left" else -1.0
    hand = f"{side}Hand"
    bones: List[BoneDef] = []
    # Thumb angled slightly forward (+Z) and downward (-Y)
    td = np.array([s * 0.65, -0.35, 0.67], dtype=np.float64)
    td = td / np.linalg.norm(td)
    tdir = (float(td[0]), float(td[1]), float(td[2]))
    bones.extend([
        BoneDef(f"{side}Thumb1", hand, (s * 0.025, -0.012, 0.025), tdir, 0.036, (0.0, 1.0, 0.0), True),
        BoneDef(f"{side}Thumb2", f"{side}Thumb1", tuple(td * 0.036), tdir, 0.030, (0.0, 1.0, 0.0), True),
        BoneDef(f"{side}Thumb3", f"{side}Thumb2", tuple(td * 0.030), tdir, 0.024, (0.0, 1.0, 0.0), True),
    ])
    finger_specs = [
        ("Index",  0.028, (0.034, 0.024, 0.018)),
        ("Middle", 0.008, (0.038, 0.026, 0.019)),
        ("Ring",  -0.012, (0.035, 0.024, 0.018)),
        ("Pinky", -0.030, (0.028, 0.020, 0.016)),
    ]
    fdir = (s, 0.0, 0.0)
    for fname, z_off, (l1, l2, l3) in finger_specs:
        bones.extend([
            BoneDef(f"{side}{fname}1", hand, (s * 0.085, 0.0, z_off), fdir, l1, (0.0, 0.0, 1.0), True),
            BoneDef(f"{side}{fname}2", f"{side}{fname}1", (s * l1, 0.0, 0.0), fdir, l2, (0.0, 0.0, 1.0), True),
            BoneDef(f"{side}{fname}3", f"{side}{fname}2", (s * l2, 0.0, 0.0), fdir, l3, (0.0, 0.0, 1.0), True),
        ])
    return bones


STUDIO_BONES: List[BoneDef] = [
    # Core spine & head
    BoneDef("Hips",          None,            (0.0,    0.0,    0.0),   (0.0,  1.0, 0.0), 0.11, (0.0, 0.0, 1.0)),
    BoneDef("Spine",         "Hips",          (0.0,    0.11,   0.0),   (0.0,  1.0, 0.0), 0.14, (0.0, 0.0, 1.0)),
    BoneDef("Spine1",        "Spine",         (0.0,    0.14,   0.0),   (0.0,  1.0, 0.0), 0.14, (0.0, 0.0, 1.0)),
    BoneDef("Spine2",        "Spine1",        (0.0,    0.14,   0.0),   (0.0,  1.0, 0.0), 0.14, (0.0, 0.0, 1.0)),
    BoneDef("Neck",          "Spine2",        (0.0,    0.14,   0.0),   (0.0,  1.0, 0.0), 0.10, (0.0, 0.0, 1.0)),
    BoneDef("Head",          "Neck",          (0.0,    0.10,   0.0),   (0.0,  1.0, 0.0), 0.18, (0.0, 0.0, 1.0)),

    # Left Arm (+X)
    BoneDef("LeftShoulder",  "Spine2",        ( 0.04,  0.11,   0.0),   ( 1.0, 0.0, 0.0), 0.14, (0.0, 0.0, 1.0)),
    BoneDef("LeftUpperArm",  "LeftShoulder",  ( 0.14,  0.0,    0.0),   ( 1.0, 0.0, 0.0), 0.28, (0.0, 0.0, 1.0)),
    BoneDef("LeftLowerArm",  "LeftUpperArm",  ( 0.28,  0.0,    0.0),   ( 1.0, 0.0, 0.0), 0.26, (0.0, 0.0, 1.0)),
    BoneDef("LeftHand",      "LeftLowerArm",  ( 0.26,  0.0,    0.0),   ( 1.0, 0.0, 0.0), 0.09, (0.0, 0.0, 1.0)),

    # Right Arm (-X)
    BoneDef("RightShoulder", "Spine2",        (-0.04,  0.11,   0.0),   (-1.0, 0.0, 0.0), 0.14, (0.0, 0.0, 1.0)),
    BoneDef("RightUpperArm", "RightShoulder", (-0.14,  0.0,    0.0),   (-1.0, 0.0, 0.0), 0.28, (0.0, 0.0, 1.0)),
    BoneDef("RightLowerArm", "RightUpperArm", (-0.28,  0.0,    0.0),   (-1.0, 0.0, 0.0), 0.26, (0.0, 0.0, 1.0)),
    BoneDef("RightHand",     "RightLowerArm", (-0.26,  0.0,    0.0),   (-1.0, 0.0, 0.0), 0.09, (0.0, 0.0, 1.0)),

    # Left Leg
    BoneDef("LeftUpperLeg",  "Hips",          ( 0.095, -0.04,  0.0),   (0.0, -1.0, 0.0), 0.43, (0.0, 0.0, 1.0)),
    BoneDef("LeftLowerLeg",  "LeftUpperLeg",  ( 0.0,   -0.43,  0.0),   (0.0, -1.0, 0.0), 0.42, (0.0, 0.0, 1.0)),
    BoneDef("LeftFoot",      "LeftLowerLeg",  ( 0.0,   -0.42,  0.0),   (0.0,  0.0, 1.0), 0.15, (0.0, 1.0, 0.0)),
    BoneDef("LeftToes",      "LeftFoot",      ( 0.0,   -0.04,  0.15),  (0.0,  0.0, 1.0), 0.08, (0.0, 1.0, 0.0)),

    # Right Leg
    BoneDef("RightUpperLeg", "Hips",          (-0.095, -0.04,  0.0),   (0.0, -1.0, 0.0), 0.43, (0.0, 0.0, 1.0)),
    BoneDef("RightLowerLeg", "RightUpperLeg", ( 0.0,   -0.43,  0.0),   (0.0, -1.0, 0.0), 0.42, (0.0, 0.0, 1.0)),
    BoneDef("RightFoot",     "RightLowerLeg", ( 0.0,   -0.42,  0.0),   (0.0,  0.0, 1.0), 0.15, (0.0, 1.0, 0.0)),
    BoneDef("RightToes",     "RightFoot",     ( 0.0,   -0.04,  0.15),  (0.0,  0.0, 1.0), 0.08, (0.0, 1.0, 0.0)),
] + _make_finger_bones("Left") + _make_finger_bones("Right")


BONE_INDEX: Dict[str, int] = {b.name: i for i, b in enumerate(STUDIO_BONES)}
BONE_NAMES: List[str] = [b.name for b in STUDIO_BONES]
PARENT_INDICES: List[int] = [
    -1 if b.parent is None else BONE_INDEX[b.parent] for b in STUDIO_BONES
]


# ---------------------------------------------------------------------------
# Retargeting Bone Map Presets (Studio Bone -> Target Engine Rig Bone)
# ---------------------------------------------------------------------------
RAGE_PED_BONE_MAP: Dict[str, str] = {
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
    # Fingers (RAGE SKEL_L_FingerXY / SKEL_R_FingerXY)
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

MIXAMO_BONE_MAP: Dict[str, str] = {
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


def compute_bone_rest_basis(bone: BoneDef) -> np.ndarray:
    """Compute canonical right-handed 3x3 basis [right, bone_axis, fwd] for a bone.

    Column 1 (Y) aligns with bone.rest_dir (head -> tail), matching Blender/BVH bone Y-axis!
    """
    y = np.asarray(bone.rest_dir, dtype=np.float64)
    y = y / (np.linalg.norm(y) + 1e-12)
    ref = np.asarray(bone.rest_fwd, dtype=np.float64)
    if abs(np.dot(y, ref)) > 0.98:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(np.dot(y, ref)) > 0.98:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x = np.cross(y, ref)
    x = x / (np.linalg.norm(x) + 1e-12)
    z = np.cross(x, y)
    z = z / (np.linalg.norm(z) + 1e-12)
    return np.column_stack([x, y, z])


REST_BASES: np.ndarray = np.stack([compute_bone_rest_basis(b) for b in STUDIO_BONES], axis=0)
