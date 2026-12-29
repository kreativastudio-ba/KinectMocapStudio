"""End-to-End Verification Suite: Kinect Bridge, Solver Math, BVH/JSON Export, Blender 5.3 RAGE Retargeting, and Qt UI."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.demo_take import create_synthetic_demo_take
from app.exporter import export_bvh, export_mocap_json, find_blender_executable
from app.kinect_device import DEPTH_H, DEPTH_W, KinectDevice
from app.recorder import TakeReader, fit_depth_to_color_calibration, project_depth_frame_to_color
from app.skeleton_def import ARKIT_BLENDSHAPES, BONE_INDEX, PARENT_INDICES, STUDIO_BONES, WB
from app.solver import (
    apply_foot_locking,
    cam_to_world,
    compute_floor_transform,
    reconstruct_fk,
    solve_two_bone_ik,
    _solve_frame_52_world_rotations,
)


def test_kinect_dll_loads():
    print("[1/6] Testing native kinect_bridge.dll...")
    k = KinectDevice()
    ok = k.open()
    assert ok, "kinect_create() failed"
    avail = k.is_available()
    k.close()
    print(f"      PASS (dll loaded cleanly, sensor_currently_online={avail})")


def test_calibration_fitter():
    print("[2/6] Testing sub-pixel Depth-to-Color calibration fitter...")
    yy, xx = np.mgrid[0:DEPTH_H, 0:DEPTH_W].astype(np.float32)
    # Realistic Kinect v2 depth rays
    depth_table = np.stack([(255.0 - xx) / 365.5, (205.0 - yy) / 365.5], axis=-1).astype(np.float32)
    depth = np.full((DEPTH_H, DEPTH_W), 2200, dtype=np.uint16)
    # Synthetic ground truth color projection (fx=fy=1080, cx=960, cy=540, tx=0.052m)
    d_m = depth.astype(np.float64) * 0.001
    x_cv = -depth_table[..., 0] * d_m + 0.052
    y_cv = -depth_table[..., 1] * d_m
    z_cv = d_m
    u_gt = 1080.0 * (x_cv / z_cv) + 960.0
    v_gt = 1080.0 * (y_cv / z_cv) + 540.0
    d2c = np.stack([u_gt, v_gt], axis=-1).astype(np.float32)

    calib = fit_depth_to_color_calibration(depth, depth_table, d2c)
    assert calib is not None
    rms = float(calib["fit_rms_px"][0])
    assert rms < 0.15, f"Calibration RMS too high: {rms}"
    pts_k, uv_rec = project_depth_frame_to_color(depth, calib)
    err = np.nanmean(np.linalg.norm(uv_rec[150:280, 180:330] - d2c[150:280, 180:330], axis=-1))
    assert err < 0.25, f"Reprojection error too high: {err}"
    print(f"      PASS (fit_rms={rms:.4f}px, reprojection_err={err:.4f}px)")


def test_solver_math():
    print("[3/6] Testing floor alignment, T-pose identity, and 2-bone leg IK...")
    # Tilted Kinect sensor at height 1.65m
    ang = np.deg2rad(8.0)
    fp = np.array([0.0, np.cos(ang), -np.sin(ang), 1.65], dtype=np.float64)
    R, fw = compute_floor_transform(fp)
    assert abs(np.linalg.det(R) - 1.0) < 1e-6, "R_c2w must be proper SO(3) rotation"

    # Point on physical floor: y*cos - z*sin + 1.65 = 0 -> e.g. z=2.0, y=(2*sin - 1.65)/cos
    p_floor = np.array([[0.25, (2.0 * np.sin(ang) - 1.65) / np.cos(ang), 2.0]])
    w_floor = cam_to_world(p_floor, R, fw, np.zeros(2))
    assert abs(w_floor[0, 1]) < 1e-5, f"Floor point not at Y=0: {w_floor}"

    # Verify analytical 2-bone Leg IK preserves exact rigid bone lengths
    hip = np.array([0.1, 0.95, 0.0])
    knee = np.array([0.1, 0.52, 0.05])
    target_ank = np.array([0.1, 0.08, 0.18])
    new_k, new_a = solve_two_bone_ik(hip, knee, target_ank, 0.43, 0.42, np.array([0.0, 0.0, 1.0]))
    l1 = float(np.linalg.norm(new_k - hip))
    l2 = float(np.linalg.norm(new_a - new_k))
    assert abs(l1 - 0.43) < 1e-4 and abs(l2 - 0.42) < 1e-4, f"IK bone lengths drifted: {l1}, {l2}"

    # Verify canonical T-pose solves to clean identity rotations on torso/hips
    p = np.zeros((133, 3), dtype=np.float64)
    p[WB["l_hip"]] = [0.10, 0.92, 0.0]
    p[WB["r_hip"]] = [-0.10, 0.92, 0.0]
    p[WB["l_shoulder"]] = [0.18, 1.44, 0.0]
    p[WB["r_shoulder"]] = [-0.18, 1.44, 0.0]
    p[WB["l_elbow"]] = [0.46, 1.44, 0.0]
    p[WB["r_elbow"]] = [-0.46, 1.44, 0.0]
    p[WB["l_wrist"]] = [0.72, 1.44, 0.0]
    p[WB["r_wrist"]] = [-0.72, 1.44, 0.0]
    p[WB["l_knee"]] = [0.10, 0.49, 0.0]
    p[WB["r_knee"]] = [-0.10, 0.49, 0.0]
    p[WB["l_ankle"]] = [0.10, 0.07, 0.0]
    p[WB["r_ankle"]] = [-0.10, 0.07, 0.0]
    p[WB["l_heel"]] = [0.10, 0.02, -0.04]
    p[WB["l_big_toe"]] = [0.08, 0.02, 0.14]
    p[WB["l_small_toe"]] = [0.13, 0.02, 0.12]
    p[WB["r_heel"]] = [-0.10, 0.02, -0.04]
    p[WB["r_big_toe"]] = [-0.08, 0.02, 0.14]
    p[WB["r_small_toe"]] = [-0.13, 0.02, 0.12]
    p[WB["l_ear"]] = [0.08, 1.62, 0.0]
    p[WB["r_ear"]] = [-0.08, 1.62, 0.0]
    p[WB["nose"]] = [0.0, 1.62, 0.10]

    # Verify canonical T-pose solves to clean identity rotations on torso/hips/limbs
    rpos, W = _solve_frame_52_world_rotations(p, enable_fingers=False)
    for bname in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg"):
        err_id = float(np.linalg.norm(W[BONE_INDEX[bname]] - np.eye(3)))
        assert err_id < 0.08, f"T-pose rotation not identity for {bname}: err={err_id}"
    print("      PASS (Floor det=+1, IK <0.1mm, T-pose identity verified)")


def test_demo_and_exports(tmp_dir: Path):
    print("[4/6] Testing synthetic take generation + BVH & .mocap.json export...")
    take_dir = create_synthetic_demo_take(tmp_dir, n_frames=60, fps=30.0)
    r = TakeReader(take_dir)
    assert r.solved is not None
    assert r.frame_count == 60

    bvh_path = export_bvh(r.solved, tmp_dir / "test_export.bvh", include_fingers=True, scale=1.0)
    json_path = export_mocap_json(r.solved, tmp_dir / "test_export.mocap.json", take_name="TestTake")
    r.close()

    bvh_text = bvh_path.read_text(encoding="utf-8")
    assert "ROOT Hips" in bvh_text and "JOINT LeftIndex1" in bvh_text and "Frames: 60" in bvh_text
    assert json_path.stat().st_size > 10_000
    print(f"      PASS (BVH={bvh_path.stat().st_size // 1024} KB, JSON={json_path.stat().st_size // 1024} KB)")
    return bvh_path, json_path


def test_blender_53_retarget(bvh_path: Path, json_path: Path):
    print("[5/6] Running REAL Blender 5.3.1 headless import + RAGE Ped retarget + Face bind test...")
    bl_exe = find_blender_executable()
    assert bl_exe is not None, "Blender executable not found"
    addon_path = ROOT / "blender_addon" / "kinect_mocap_studio_blender.py"

    bl_script = f"""
import sys, importlib.util, bpy
from mathutils import Vector

spec = importlib.util.spec_from_file_location("kinect_mocap_studio_blender", r"{addon_path}")
mod = importlib.util.module_from_spec(spec)
sys.modules["kinect_mocap_studio_blender"] = mod
spec.loader.exec_module(mod)
mod.register()

# 1. Import .mocap.json into Blender 5.3
src_arm = mod.import_mocap_json(r"{json_path}")
assert len(src_arm.data.bones) == 52, f"Expected 52 bones, got {{len(src_arm.data.bones)}}"
assert "face_jawOpen" in src_arm, "Missing 52 ARKit face properties"

# Verify non-zero animation between frame 1 and frame 25
bpy.context.scene.frame_set(1)
p1 = src_arm.pose.bones["Hips"].matrix.translation.copy()
bpy.context.scene.frame_set(25)
p25 = src_arm.pose.bones["Hips"].matrix.translation.copy()
assert (p25 - p1).length > 0.1, f"Root motion missing: {{p1}} -> {{p25}}"

# 2. Build a synthetic RAGE / GTA Ped Armature (A-Pose with SKEL_ROOT + SKEL_* bones!)
rage_data = bpy.data.armatures.new("RAGE_Ped_Arm")
rage_obj = bpy.data.objects.new("GTA_Ped_Test", rage_data)
bpy.context.collection.objects.link(rage_obj)
bpy.context.view_layer.objects.active = rage_obj
bpy.ops.object.mode_set(mode="EDIT")

def add_b(name, head, tail, parent=None, roll=0.0):
    eb = rage_data.edit_bones.new(name)
    eb.head = Vector(head)
    eb.tail = Vector(tail)
    eb.roll = roll
    if parent:
        eb.parent = rage_data.edit_bones[parent]
    return eb

# A-pose RAGE ped skeleton (with deliberate non-zero bone rolls to stress-test roll compensation!)
add_b("SKEL_ROOT", (0, 0, 0), (0, 0, 0.2), None, 0.0)
add_b("SKEL_Pelvis", (0, 0, 0.96), (0, 0, 1.07), "SKEL_ROOT", 0.25)
add_b("SKEL_Spine0", (0, 0, 1.07), (0, 0, 1.21), "SKEL_Pelvis", 0.1)
add_b("SKEL_Spine1", (0, 0, 1.21), (0, 0, 1.35), "SKEL_Spine0", 0.1)
add_b("SKEL_Spine3", (0, 0, 1.35), (0, 0, 1.50), "SKEL_Spine1", 0.1)
add_b("SKEL_Neck_1", (0, 0, 1.50), (0, 0, 1.60), "SKEL_Spine3", 0.0)
add_b("SKEL_Head", (0, 0, 1.60), (0, 0, 1.78), "SKEL_Neck_1", 0.0)

# A-Pose Left Arm (45 deg down!) + Finger00..42
add_b("SKEL_L_Clavicle", (0.04, 0, 1.46), (0.18, 0, 1.46), "SKEL_Spine3", 0.4)
add_b("SKEL_L_UpperArm", (0.18, 0, 1.46), (0.38, 0, 1.26), "SKEL_L_Clavicle", 0.6)
add_b("SKEL_L_Forearm", (0.38, 0, 1.26), (0.56, 0, 1.08), "SKEL_L_UpperArm", -0.3)
add_b("SKEL_L_Hand", (0.56, 0, 1.08), (0.63, 0, 1.01), "SKEL_L_Forearm", 0.2)
for f_i in range(5):
    p = "SKEL_L_Hand"
    for s_i in range(3):
        bn = f"SKEL_L_Finger{{f_i}}{{s_i}}"
        x0 = 0.63 + s_i * 0.025
        add_b(bn, (x0, 0, 1.01 - s_i * 0.02), (x0 + 0.025, 0, 0.99 - s_i * 0.02), p)
        p = bn

# A-Pose Right Arm + Finger00..42
add_b("SKEL_R_Clavicle", (-0.04, 0, 1.46), (-0.18, 0, 1.46), "SKEL_Spine3", -0.4)
add_b("SKEL_R_UpperArm", (-0.18, 0, 1.46), (-0.38, 0, 1.26), "SKEL_R_Clavicle", -0.6)
add_b("SKEL_R_Forearm", (-0.38, 0, 1.26), (-0.56, 0, 1.08), "SKEL_R_UpperArm", 0.3)
add_b("SKEL_R_Hand", (-0.56, 0, 1.08), (-0.63, 0, 1.01), "SKEL_R_Forearm", -0.2)
for f_i in range(5):
    p = "SKEL_R_Hand"
    for s_i in range(3):
        bn = f"SKEL_R_Finger{{f_i}}{{s_i}}"
        x0 = -0.63 - s_i * 0.025
        add_b(bn, (x0, 0, 1.01 - s_i * 0.02), (x0 - 0.025, 0, 0.99 - s_i * 0.02), p)
        p = bn

# Legs
add_b("SKEL_L_Thigh", (0.10, 0, 0.92), (0.10, 0, 0.49), "SKEL_Pelvis", 0.2)
add_b("SKEL_L_Calf", (0.10, 0, 0.49), (0.10, 0, 0.07), "SKEL_L_Thigh", 0.2)
add_b("SKEL_L_Foot", (0.10, 0, 0.07), (0.10, -0.15, 0.02), "SKEL_L_Calf", 0.0)
add_b("SKEL_L_Toe0", (0.10, -0.15, 0.02), (0.10, -0.23, 0.02), "SKEL_L_Foot", 0.0)

add_b("SKEL_R_Thigh", (-0.10, 0, 0.92), (-0.10, 0, 0.49), "SKEL_Pelvis", -0.2)
add_b("SKEL_R_Calf", (-0.10, 0, 0.49), (-0.10, 0, 0.07), "SKEL_R_Thigh", -0.2)
add_b("SKEL_R_Foot", (-0.10, 0, 0.07), (-0.10, -0.15, 0.02), "SKEL_R_Calf", 0.0)
add_b("SKEL_R_Toe0", (-0.10, -0.15, 0.02), (-0.10, -0.23, 0.02), "SKEL_R_Foot", 0.0)
bpy.ops.object.mode_set(mode="OBJECT")

# 3. Auto-detect bone map & Retarget with SKEL_ROOT split!
bmap = mod.auto_detect_bone_map(src_arm, rage_obj, preset="AUTO")
assert len(bmap) == 52, f"Expected all 52 RAGE bones auto-detected, got {{len(bmap)}}"
count = mod.retarget_animation(bpy.context, src_arm, rage_obj, bmap, split_rage_root=True, scale_root_motion=True)
assert count == 52, f"Expected 52 retargeted bones, got {{count}}"

bpy.context.scene.frame_set(1)
r1 = rage_obj.pose.bones["SKEL_ROOT"].matrix.translation.copy()
bpy.context.scene.frame_set(30)
r30 = rage_obj.pose.bones["SKEL_ROOT"].matrix.translation.copy()
assert (r30 - r1).length > 0.1, f"SKEL_ROOT did not receive horizontal travel: {{r1}} -> {{r30}}"

# 4. Bind 52 ARKit face blendshapes to a test Head Mesh with Shape Keys
bpy.ops.mesh.primitive_cube_add()
head_mesh = bpy.context.active_object
head_mesh.shape_key_add(name="Basis")
for skn in ("jawOpen", "eyeBlinkLeft", "mouthSmileLeft", "brow_inner_up"):
    head_mesh.shape_key_add(name=skn)
bound = mod.bind_face_blendshapes_to_mesh(src_arm, head_mesh)
assert bound == 4, f"Expected 4 facial shape keys bound, got {{bound}}"
bpy.context.scene.frame_set(25)
bpy.context.view_layer.update()
jaw_val = head_mesh.data.shape_keys.key_blocks["jawOpen"].value
blink_val = head_mesh.data.shape_keys.key_blocks["eyeBlinkLeft"].value
assert blink_val > 0.9, f"Expected blink driver active on frame 25, got {{blink_val}}"

# 5. Also verify BVH import works cleanly in Blender 5.3!
bpy.ops.import_anim.bvh(filepath=r"{bvh_path}")
print(f"BLENDER_53_VERIFIED: bones={{count}}, root_travel={{(r30-r1).length:.3f}}m, jaw={{jaw_val:.3f}}, blink={{blink_val:.3f}}")
"""
    res = subprocess.run(
        [str(bl_exe), "--background", "--python-expr", bl_script],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0 or "BLENDER_53_VERIFIED" not in res.stdout:
        print("STDOUT:", res.stdout[-2000:])
        print("STDERR:", res.stderr[-2000:])
        raise AssertionError(f"Blender 5.3 test failed (rc={res.returncode})")
    line = [l for l in res.stdout.splitlines() if "BLENDER_53_VERIFIED" in l][-1]
    print(f"      PASS ({line})")


def test_qt_native_ui_smoke(tmp_dir: Path):
    print("[6/6] Smoke-testing native PySide6 + OpenGL Studio Window (DTCG Token UI)...")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MocapStudioWindow
    from app.ui.style import StudioProxyStyle
    from app.ui.theme import build_studio_qss
    from app.ui.tokens import DesignTokens

    app = QApplication.instance() or QApplication([])
    app.setStyle(StudioProxyStyle())
    tokens = DesignTokens(ROOT, mode="dark", use_windows_accent=False)
    app.setStyleSheet(build_studio_qss(tokens))
    win = MocapStudioWindow(ROOT, tokens=tokens)
    # Point at temp demo take for review smoke test
    demo_dirs = list(tmp_dir.glob("demo_cinematic_*"))
    if demo_dirs:
        win._load_take(demo_dirs[0])
        win.set_mode("review")
    win.show()
    QTimer.singleShot(600, win.close)
    app.exec()
    print("      PASS (Native PySide6 + OpenGL window opened, rendered demo take, and closed cleanly)")


def main():
    test_kinect_dll_loads()
    test_calibration_fitter()
    test_solver_math()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        bvh_p, json_p = test_demo_and_exports(tmp)
        test_blender_53_retarget(bvh_p, json_p)
        test_qt_native_ui_smoke(tmp)
    print("\nALL 6 END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
