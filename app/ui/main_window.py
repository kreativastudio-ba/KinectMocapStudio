"""Main Native Desktop Window for Kinect v2 + GPU AI Mocap Studio."""

from __future__ import annotations

from pathlib import Path
import shutil
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app.ai_engine import WholeBodyAIEngine, preload_cuda_runtime
from app.audio_recorder import AudioPlayer, list_audio_input_devices
from app.exporter import (
    export_bvh,
    export_mocap_json,
    find_blender_executable,
    launch_in_blender,
)
from app.kinect_device import COLOR_H, COLOR_W, KinectDevice, KinectFrame, select_primary_body
from app.recorder import TakeReader, TakeRecorder, TakeSummary, list_takes
from app.secondary_cam import list_secondary_cameras
from app.skeleton_def import ARKIT_BLENDSHAPES, BONE_INDEX, STUDIO_BONES, WB
from app.updater import APP_VERSION, RELEASES_WEB_URL, check_for_updates
from app.solver import (
    AI_BACKEND_GVHMR,
    AI_BACKEND_KINECT,
    AI_BACKEND_RTMW,
    OneEuroFilter,
    SolverSettings,
    cam_to_world,
    compute_floor_transform,
    fuse_frame_133_metric_cam,
    kinect_25_to_pseudo_133,
    reconstruct_fk,
    solve_take,
    _solve_frame_52_world_rotations,
    _calibrate_actor_skeleton,
)
from app.ui.camera_views import VideoMonitorWidget
from app.ui.face_monitor import FaceBlendshapeMonitor
from app.ui.timeline import TimelineWidget
from app.ui.viewport3d import Viewport3D


def _beep(freq: int, dur_ms: int) -> None:
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(freq, dur_ms), daemon=True).start()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Background Kinect Capture Thread
# ---------------------------------------------------------------------------
class CaptureThread(QThread):
    frame_ready = Signal(object, object, object, object)  # frame, pc_xyz, pc_rgb, depth_table
    sensor_status = Signal(bool, str)

    def __init__(self, device: KinectDevice, recorder: TakeRecorder):
        super().__init__()
        self.device = device
        self.recorder = recorder
        self._running = True
        self._paused = False
        self.want_point_cloud = True
        self.fg_only_pc = True
        self._need_reconnect = False

    def request_reconnect(self) -> None:
        self._need_reconnect = True

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def run(self) -> None:
        last_avail = None
        last_status_t = 0.0
        while self._running:
            if self._need_reconnect:
                self._need_reconnect = False
                self.device.close()
                time.sleep(0.25)
                self.device.open()

            if not self.device.is_open:
                self.device.open()

            now = time.perf_counter()
            if now - last_status_t > 0.75:
                avail = self.device.is_available()
                if avail != last_avail:
                    last_avail = avail
                    msg = "Kinect v2 Connected" if avail else "Waiting for Kinect v2..."
                    self.sensor_status.emit(avail, msg)
                last_status_t = now

            if self._paused and not self.recorder.is_recording:
                time.sleep(0.04)
                continue

            need_d2c = self.recorder.is_recording or self.want_point_cloud
            frame = self.device.poll_frame(include_d2c=need_d2c)
            if frame is None:
                time.sleep(0.008)
                continue

            if not last_avail:
                last_avail = True
                self.sensor_status.emit(True, "Kinect v2 Connected")

            dt = self.device.get_depth_table()
            if self.recorder.is_recording:
                self.recorder.push_frame(frame, depth_table=dt)

            pc_xyz = None
            pc_rgb = None
            if self.want_point_cloud and not self._paused:
                primary = select_primary_body(frame.bodies)
                slot = primary.body_slot if primary is not None else -1
                fg_flag = self.fg_only_pc and (slot >= 0)
                pc_xyz, pc_rgb = self.device.compute_point_cloud(
                    stride=3, foreground_only=fg_flag, target_body_slot=slot
                )

            self.frame_ready.emit(frame, pc_xyz, pc_rgb, dt)


# ---------------------------------------------------------------------------
# Background Offline GPU Solver Thread
# ---------------------------------------------------------------------------
class SolveThread(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, take_dir: Path, ai_engine: WholeBodyAIEngine, settings: SolverSettings):
        super().__init__()
        self.take_dir = take_dir
        self.ai_engine = ai_engine
        self.settings = settings
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = solve_take(
                take_dir=self.take_dir,
                ai_engine=self.ai_engine,
                settings=self.settings,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                cancel_check=lambda: self._cancel,
            )
            if res is None:
                self.failed.emit("Solve cancelled.")
            else:
                self.finished_ok.emit(str(self.take_dir))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.failed.emit(f"Solve failed: {exc}")


class BatchSolveThread(QThread):
    """Sequentially solves a queue of unsolved takes on the RTX GPU."""

    progress = Signal(int, int, str)
    take_done = Signal(str)
    finished_all = Signal(int, int)  # (solved_count, total_count)
    failed = Signal(str)

    def __init__(self, take_dirs: List[Path], ai_engine: WholeBodyAIEngine, settings: SolverSettings):
        super().__init__()
        self.take_dirs = list(take_dirs)
        self.ai_engine = ai_engine
        self.settings = settings
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        done = 0
        total = len(self.take_dirs)
        try:
            for idx, td in enumerate(self.take_dirs):
                if self._cancel:
                    break
                prefix = f"[Batch {idx + 1}/{total}: {td.name}] "
                res = solve_take(
                    take_dir=td,
                    ai_engine=self.ai_engine,
                    settings=self.settings,
                    progress_cb=lambda c, t, m, p=prefix: self.progress.emit(c, t, p + m),
                    cancel_check=lambda: self._cancel,
                )
                if res is None:
                    break
                done += 1
                self.take_done.emit(str(td))
            self.finished_all.emit(done, total)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.failed.emit(f"Batch solve failed: {exc}")


# ---------------------------------------------------------------------------
# Async Live AI Preview Worker (never stalls 30 FPS Kinect capture!)
# ---------------------------------------------------------------------------
class LiveAIWorker(QThread):
    result_ready = Signal(object, object)  # FrameAIResult, KinectFrame

    def __init__(self, ai_engine: WholeBodyAIEngine):
        super().__init__()
        self.ai_engine = ai_engine
        self._running = True
        self._enabled = False
        self._lock = threading.Lock()
        self._pending: Optional[KinectFrame] = None

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled

    def submit(self, frame: KinectFrame) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._pending = frame

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def run(self) -> None:
        while self._running:
            if not self._enabled:
                time.sleep(0.05)
                continue
            frame = None
            with self._lock:
                if self._pending is not None:
                    frame = self._pending
                    self._pending = None
            if frame is None:
                time.sleep(0.01)
                continue

            if not self.ai_engine.is_ready:
                self.ai_engine.initialize(enable_face=True)

            primary = select_primary_body(frame.bodies)
            hint_2d = None
            kbbox = None
            # Un-mirror Kinect v2 RGB so RTMW3D-x & MediaPipe see true left/right chirality!
            bgr_std = cv2.flip(frame.color_bgr, 1)
            if primary is not None:
                if primary.joints_state[0] > 0:
                    hint_2d = np.array(
                        [(COLOR_W - 1.0) - primary.joints_color_2d[0, 0], primary.joints_color_2d[0, 1]],
                        dtype=np.float32,
                    )
                valid_c = (primary.joints_state > 0) & (primary.joints_color_2d[:, 0] > 0)
                if np.sum(valid_c) >= 6:
                    pts = primary.joints_color_2d[valid_c].copy()
                    pts[:, 0] = (COLOR_W - 1.0) - pts[:, 0]
                    px0, py0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    px1, py1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    pad_x = max(90.0, (px1 - px0) * 0.35)
                    pad_y = max(110.0, (py1 - py0) * 0.22)
                    kbbox = [
                        max(0.0, px0 - pad_x),
                        max(0.0, py0 - pad_y),
                        min(float(COLOR_W), px1 + pad_x),
                        min(float(COLOR_H), py1 + pad_y),
                    ]

            res = self.ai_engine.infer_frame(
                bgr_std,
                live_mode=True,
                run_face=True,
                target_hint_2d=hint_2d,
                kinect_bbox_xyxy=kbbox,
            )
            self.result_ready.emit(res, frame)


# ---------------------------------------------------------------------------
# Main Native Studio Window
# ---------------------------------------------------------------------------
class MocapStudioWindow(QMainWindow):
    def __init__(self, project_root: Path):
        super().__init__()
        self.project_root = Path(project_root)
        self.takes_root = self.project_root / "takes"
        self.models_dir = self.project_root / "models"
        self.addon_path = self.project_root / "blender_addon" / "kinect_mocap_studio_blender.py"
        self.takes_root.mkdir(parents=True, exist_ok=True)

        self.setWindowTitle(f"Kinect Mocap Studio v{APP_VERSION} — Hybrid Kinect v2 + RTX CUDA 13")
        self.resize(1540, 940)

        # Core backends
        self.gpu_device, _ = preload_cuda_runtime()
        self.kinect = KinectDevice()
        self.recorder = TakeRecorder(self.takes_root)
        self.ai_engine = WholeBodyAIEngine(self.models_dir, prefer_cuda=True)
        self.audio_player = AudioPlayer()

        # App state
        self._mode = "live"  # "live" | "review"
        self._active_reader: Optional[TakeReader] = None
        self._current_take_path: Optional[Path] = None
        self._playback_frame = 0
        self._playback_speed = 1.0
        self._playing = False
        self._fps_times: List[float] = []
        self._last_floor = None
        self._live_filter = OneEuroFilter(freq=30.0, min_cutoff=2.0, beta=0.12)
        self._last_live_ai = None
        self._solve_thread: Optional[QThread] = None

        # Countdown timer state
        self._countdown_remaining = 0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.timeout.connect(self._on_countdown_tick)

        # Playback timer
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_playback_step)

        self._build_ui()
        self._setup_shortcuts()
        self.refresh_takes()

        # Start Kinect capture thread + Live AI worker
        self.capture_thread = CaptureThread(self.kinect, self.recorder)
        self.capture_thread.frame_ready.connect(self._on_live_frame)
        self.capture_thread.sensor_status.connect(self._on_sensor_status)
        self.capture_thread.start()

        self.live_ai_worker = LiveAIWorker(self.ai_engine)
        self.live_ai_worker.result_ready.connect(self._on_live_ai_result)
        self.live_ai_worker.start()

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Menu bar
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        act_demo = QAction("Generate Synthetic Demo Take (Test Export / Blender)", self)
        act_demo.triggered.connect(self._create_demo_take)
        m_file.addAction(act_demo)
        act_open_dir = QAction("Open Takes Folder", self)
        act_open_dir.triggered.connect(self._open_takes_folder)
        m_file.addAction(act_open_dir)
        m_file.addSeparator()
        act_quit = QAction("Exit", self)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_blender = mb.addMenu("&Blender 5.3")
        act_install = QAction("Install Kinect Mocap Studio Add-on into Blender 5.3", self)
        act_install.triggered.connect(self._install_blender_addon)
        m_blender.addAction(act_install)

        m_help = mb.addMenu("&Help")
        act_upd = QAction(f"Check for Updates (v{APP_VERSION})...", self)
        act_upd.triggered.connect(self._check_updates_dialog)
        m_help.addAction(act_upd)

        # Top Studio Toolbar
        tb = QToolBar("Studio Bar")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.btn_mode_live = QPushButton("● Live Capture")
        self.btn_mode_live.setCheckable(True)
        self.btn_mode_live.setChecked(True)
        self.btn_mode_live.clicked.connect(lambda: self.set_mode("live"))

        self.btn_mode_review = QPushButton("▶ Review & Solve")
        self.btn_mode_review.setCheckable(True)
        self.btn_mode_review.clicked.connect(lambda: self.set_mode("review"))

        tb.addWidget(self.btn_mode_live)
        tb.addWidget(self.btn_mode_review)
        tb.addSeparator()

        # Camera view presets
        for label, key in [("3/4", "3/4"), ("Front", "front"), ("Side", "side"), ("Top", "top")]:
            b = QPushButton(label)
            b.setFixedWidth(50)
            b.clicked.connect(lambda _=False, k=key: self.viewport.set_view_preset(k))
            tb.addWidget(b)
        tb.addSeparator()

        # Quick display toggles
        self.chk_pc = QCheckBox("3D Point Cloud")
        self.chk_pc.setChecked(True)
        self.chk_pc.toggled.connect(self._on_display_toggles)
        tb.addWidget(self.chk_pc)

        self.chk_pc_fg = QCheckBox("Actor Mask")
        self.chk_pc_fg.setChecked(True)
        self.chk_pc_fg.toggled.connect(self._on_display_toggles)
        tb.addWidget(self.chk_pc_fg)

        self.chk_show_kinect = QCheckBox("Kinect Raw")
        self.chk_show_kinect.setChecked(True)
        self.chk_show_kinect.toggled.connect(self._on_display_toggles)
        tb.addWidget(self.chk_show_kinect)

        self.chk_show_solved = QCheckBox("AI Solved Rig")
        self.chk_show_solved.setChecked(True)
        self.chk_show_solved.toggled.connect(self._on_display_toggles)
        tb.addWidget(self.chk_show_solved)

        self.chk_mannequin = QCheckBox("3D Mannequin")
        self.chk_mannequin.setChecked(True)
        self.chk_mannequin.toggled.connect(self._on_display_toggles)
        tb.addWidget(self.chk_mannequin)

        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().horizontalPolicy().Expanding, spacer.sizePolicy().verticalPolicy().Preferred)
        tb.addWidget(spacer)

        self.btn_reconnect = QPushButton("↻ Reconnect Kinect")
        self.btn_reconnect.clicked.connect(self._reconnect_kinect)
        tb.addWidget(self.btn_reconnect)

        self.lbl_sensor_badge = QLabel("Kinect: Connecting...")
        self.lbl_sensor_badge.setObjectName("badgeAmber")
        tb.addWidget(self.lbl_sensor_badge)

        gpu_txt = "GPU: RTX CUDA" if self.gpu_device == "cuda" else "GPU: CPU Fallback"
        self.lbl_gpu_badge = QLabel(gpu_txt)
        self.lbl_gpu_badge.setObjectName("badgeCyan" if self.gpu_device == "cuda" else "badgeAmber")
        tb.addWidget(self.lbl_gpu_badge)

        # Central Layout
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(6, 6, 6, 4)
        root_lay.setSpacing(6)

        main_split = QSplitter(Qt.Horizontal)
        root_lay.addWidget(main_split, 1)

        # --- LEFT PANEL: Take Library ---
        left_frame = QFrame()
        left_frame.setObjectName("panel")
        left_frame.setMinimumWidth(230)
        left_frame.setMaximumWidth(310)
        left_lay = QVBoxLayout(left_frame)
        left_lay.setContentsMargins(8, 8, 8, 8)
        left_lay.setSpacing(6)

        hdr_l = QHBoxLayout()
        lbl_takes = QLabel("TAKE LIBRARY")
        lbl_takes.setStyleSheet("font-weight: 700; color: #7cc4ff; letter-spacing: 0.8px;")
        btn_ref = QPushButton("↻")
        btn_ref.setFixedWidth(28)
        btn_ref.clicked.connect(self.refresh_takes)
        hdr_l.addWidget(lbl_takes)
        hdr_l.addStretch(1)
        hdr_l.addWidget(btn_ref)
        left_lay.addLayout(hdr_l)

        self.take_list = QListWidget()
        self.take_list.currentItemChanged.connect(self._on_take_selected)
        left_lay.addWidget(self.take_list, 1)

        take_btns = QHBoxLayout()
        self.btn_del_take = QPushButton("Delete")
        self.btn_del_take.clicked.connect(self._delete_selected_take)
        self.btn_demo_take = QPushButton("+ Demo Take")
        self.btn_demo_take.clicked.connect(self._create_demo_take)
        take_btns.addWidget(self.btn_demo_take)
        take_btns.addWidget(self.btn_del_take)
        left_lay.addLayout(take_btns)

        self.btn_solve_all = QPushButton("⚡ Solve All Unsolved Takes")
        self.btn_solve_all.setToolTip("Batch-solve every RAW take in the library sequentially on RTX GPU")
        self.btn_solve_all.clicked.connect(self._start_batch_solve)
        left_lay.addWidget(self.btn_solve_all)
        main_split.addWidget(left_frame)

        # --- CENTER WORKSPACE: 3D OpenGL Viewport + RGB/Depth/Face Monitors ---
        center_split = QSplitter(Qt.Vertical)
        self.viewport = Viewport3D()
        center_split.addWidget(self.viewport)

        mon_split = QSplitter(Qt.Horizontal)
        self.rgb_monitor = VideoMonitorWidget("RGB 1080p + WholeBody 133 / Kinect Overlay")
        self.depth_monitor = VideoMonitorWidget("ToF Depth + Actor Silhouette Mask")
        self.face_monitor = FaceBlendshapeMonitor()
        mon_split.addWidget(self.rgb_monitor)
        mon_split.addWidget(self.depth_monitor)
        mon_split.addWidget(self.face_monitor)
        mon_split.setSizes([420, 260, 260])

        center_split.addWidget(mon_split)
        center_split.setSizes([520, 250])
        main_split.addWidget(center_split)

        # --- RIGHT PANEL: Capture / Solver / Blender Export Tabs ---
        right_tabs = QTabWidget()
        right_tabs.setMinimumWidth(310)
        right_tabs.setMaximumWidth(390)
        self.right_tabs = right_tabs

        right_tabs.addTab(self._build_capture_tab(), "Capture")
        right_tabs.addTab(self._build_solver_tab(), "GPU Solver")
        right_tabs.addTab(self._build_export_tab(), "Blender / RAGE")
        main_split.addWidget(right_tabs)

        main_split.setSizes([250, 930, 340])

        # Bottom Timeline Bar
        self.timeline = TimelineWidget()
        self.timeline.play_toggled.connect(self._on_play_toggled)
        self.timeline.frame_changed.connect(self._on_timeline_seek)
        self.timeline.trim_changed.connect(self._on_trim_changed)
        self.timeline.speed_changed.connect(self._on_speed_changed)
        root_lay.addWidget(self.timeline)

        # Status Bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready — Plug in Kinect v2 to capture, or load/create a take to solve & export.")

    def _build_capture_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        grp_rec = QGroupBox("Take Recording")
        f = QFormLayout(grp_rec)
        self.edit_take_name = QLineEdit()
        self.edit_take_name.setPlaceholderText("Auto (e.g. gta6_walk_01)")
        f.addRow("Take Name:", self.edit_take_name)

        self.combo_countdown = QComboBox()
        self.combo_countdown.addItems(["0 sec (Instant)", "3 sec (Audio Beep)", "5 sec (Walk into frame)", "10 sec"])
        self.combo_countdown.setCurrentIndex(1)
        f.addRow("Countdown:", self.combo_countdown)

        # Synchronized Audio Mic selector (supports Kinect v2 4-Mic Array or studio condenser mic!)
        row_mic = QHBoxLayout()
        self.combo_audio_mic = QComboBox()
        self.btn_ref_mic = QPushButton("↻")
        self.btn_ref_mic.setFixedWidth(26)
        self.btn_ref_mic.setToolTip("Refresh audio input devices")
        self.btn_ref_mic.clicked.connect(self._populate_audio_mics)
        row_mic.addWidget(self.combo_audio_mic, 1)
        row_mic.addWidget(self.btn_ref_mic)
        f.addRow("Audio Mic:", row_mic)
        self._populate_audio_mics()

        # Optional 2nd USB / Phone Side-Angle Camera
        row_c2 = QHBoxLayout()
        self.combo_cam2 = QComboBox()
        self.combo_cam2.addItem("Disabled (Kinect Only)", -1)
        self.btn_scan_cam2 = QPushButton("Scan")
        self.btn_scan_cam2.setFixedWidth(48)
        self.btn_scan_cam2.setToolTip("Scan for a 2nd USB webcam or phone camera (DroidCam / Camo / Iriun)")
        self.btn_scan_cam2.clicked.connect(self._scan_secondary_cameras)
        row_c2.addWidget(self.combo_cam2, 1)
        row_c2.addWidget(self.btn_scan_cam2)
        f.addRow("2nd Camera:", row_c2)

        self.chk_live_ai = QCheckBox("Live RTX WholeBody + Face Preview")
        self.chk_live_ai.setToolTip("Runs live GPU 133-kpt + 52 ARKit face preview alongside Kinect capture")
        self.chk_live_ai.toggled.connect(self._on_live_ai_toggled)
        f.addRow(self.chk_live_ai)
        lay.addWidget(grp_rec)

        self.btn_record = QPushButton("● START RECORDING  [F9]")
        self.btn_record.setObjectName("recordBtn")
        self.btn_record.clicked.connect(self.toggle_recording)
        lay.addWidget(self.btn_record)

        grp_stats = QGroupBox("Live Sensor Telemetry")
        sf = QFormLayout(grp_stats)
        self.lbl_stat_fps = QLabel("0.0 FPS")
        self.lbl_stat_bodies = QLabel("0 tracked")
        self.lbl_stat_floor = QLabel("Not detected")
        self.lbl_stat_rec = QLabel("Idle")
        for lbl in (self.lbl_stat_fps, self.lbl_stat_bodies, self.lbl_stat_floor, self.lbl_stat_rec):
            lbl.setStyleSheet("font-family: Consolas; color: #a7d4f2;")
        sf.addRow("Capture Rate:", self.lbl_stat_fps)
        sf.addRow("Bodies in View:", self.lbl_stat_bodies)
        sf.addRow("Floor Height:", self.lbl_stat_floor)
        sf.addRow("Recorder:", self.lbl_stat_rec)
        lay.addWidget(grp_stats)

        tip = QLabel(
            "Tip: Stand 2.0–3.5m in front of the Kinect v2 with your full body in frame. "
            "Record raw takes first at locked 30 FPS, then run the GPU Solver for maximum "
            "cinematic quality (fingers + face + locked feet)."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #7c8ca3; font-size: 11px; padding: 4px;")
        lay.addWidget(tip)
        lay.addStretch(1)
        return w

    def _build_solver_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        grp_prof = QGroupBox("Cinematic Hybrid AI + Kinect Solver")
        f = QFormLayout(grp_prof)

        self.combo_ai_backend = QComboBox()
        self.combo_ai_backend.addItems([AI_BACKEND_GVHMR, AI_BACKEND_RTMW, AI_BACKEND_KINECT])
        self.combo_ai_backend.setCurrentText(AI_BACKEND_GVHMR)
        f.addRow("AI Engine:", self.combo_ai_backend)

        self.combo_preset = QComboBox()
        self.combo_preset.addItems(["Cinematic Smooth", "Action / Fast Moves", "Raw / Minimal Filter"])
        self.combo_preset.currentTextChanged.connect(self._apply_solver_preset)
        f.addRow("Preset:", self.combo_preset)

        self.combo_target_fps = QComboBox()
        self.combo_target_fps.addItem("Native Take FPS", 0.0)
        self.combo_target_fps.addItem("30 FPS (RAGE / GTA Standard)", 30.0)
        self.combo_target_fps.addItem("60 FPS (Smooth / Slow-Mo)", 60.0)
        self.combo_target_fps.setCurrentIndex(1)
        f.addRow("Output FPS:", self.combo_target_fps)

        self.chk_highres_hands = QCheckBox("Dedicated Full-Res 1080p 3D Hand AI")
        self.chk_highres_hands.setChecked(True)
        f.addRow(self.chk_highres_hands)

        self.chk_fingers = QCheckBox("Solve 30 Finger Bones (Hands)")
        self.chk_fingers.setChecked(True)
        f.addRow(self.chk_fingers)

        self.chk_face = QCheckBox("Extract 52 ARKit Face Blendshapes")
        self.chk_face.setChecked(True)
        f.addRow(self.chk_face)

        self.chk_leg_depth = QCheckBox("Full-Body Kinect Leg Depth Fusion")
        self.chk_leg_depth.setChecked(True)
        f.addRow(self.chk_leg_depth)

        self.chk_footlock = QCheckBox("Hybrid Neural + Floor Foot Lock (2-Bone IK)")
        self.chk_footlock.setChecked(True)
        f.addRow(self.chk_footlock)

        self.chk_ground_snap = QCheckBox("Snap Resting Feet to Floor (Z=0)")
        self.chk_ground_snap.setChecked(True)
        f.addRow(self.chk_ground_snap)

        self.chk_trim_only = QCheckBox("Solve Trim Range Only (In → Out, Faster)")
        self.chk_trim_only.setChecked(False)
        f.addRow(self.chk_trim_only)
        lay.addWidget(grp_prof)

        grp_tune = QGroupBox("Precision Tuning")
        tf = QFormLayout(grp_tune)

        self.slider_depth_w = QSlider(Qt.Horizontal)
        self.slider_depth_w.setRange(0, 100)
        self.slider_depth_w.setValue(75)
        self.lbl_depth_w = QLabel("75%")
        self.slider_depth_w.valueChanged.connect(lambda v: self.lbl_depth_w.setText(f"{v}%"))
        row_dw = QHBoxLayout()
        row_dw.addWidget(self.slider_depth_w, 1)
        row_dw.addWidget(self.lbl_depth_w)
        tf.addRow("Kinect Depth Fusion:", row_dw)

        self.spin_smooth = QSpinBox()
        self.spin_smooth.setRange(1, 17)
        self.spin_smooth.setSingleStep(2)
        self.spin_smooth.setValue(9)
        tf.addRow("Zero-Phase Smooth:", self.spin_smooth)

        self.spin_foot_spd = QDoubleSpinBox()
        self.spin_foot_spd.setRange(0.05, 1.0)
        self.spin_foot_spd.setSingleStep(0.05)
        self.spin_foot_spd.setValue(0.32)
        self.spin_foot_spd.setSuffix(" m/s")
        tf.addRow("Foot Lock Speed:", self.spin_foot_spd)
        lay.addWidget(grp_tune)

        self.btn_solve = QPushButton("⚡ SOLVE TAKE ON GPU")
        self.btn_solve.setObjectName("solveBtn")
        self.btn_solve.clicked.connect(self._start_solve)
        lay.addWidget(self.btn_solve)

        self.btn_cancel_solve = QPushButton("Cancel Solve")
        self.btn_cancel_solve.setVisible(False)
        self.btn_cancel_solve.clicked.connect(self._cancel_solve)
        lay.addWidget(self.btn_cancel_solve)

        self.prog_solve = QProgressBar()
        self.prog_solve.setRange(0, 100)
        self.prog_solve.setValue(0)
        self.prog_solve.setVisible(False)
        lay.addWidget(self.prog_solve)

        self.lbl_solve_status = QLabel("Select a take from the Take Library to solve.")
        self.lbl_solve_status.setWordWrap(True)
        self.lbl_solve_status.setStyleSheet("color: #8ba0b8; font-size: 11px;")
        lay.addWidget(self.lbl_solve_status)
        lay.addStretch(1)
        return w

    def _build_export_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(10)

        grp_opt = QGroupBox("Animation Export Options")
        f = QFormLayout(grp_opt)

        self.lbl_export_take = QLabel("No take loaded")
        self.lbl_export_take.setStyleSheet("font-weight: 700; color: #00d4ff;")
        f.addRow("Active Take:", self.lbl_export_take)

        self.lbl_export_range = QLabel("—")
        self.lbl_export_range.setStyleSheet("font-family: Consolas; color: #a7d4f2;")
        f.addRow("Trim Range:", self.lbl_export_range)

        self.chk_exp_fingers = QCheckBox("Export 30 Finger Bones")
        self.chk_exp_fingers.setChecked(True)
        f.addRow(self.chk_exp_fingers)

        self.chk_exp_face = QCheckBox("Export 52 ARKit Face Blendshapes")
        self.chk_exp_face.setChecked(True)
        f.addRow(self.chk_exp_face)

        self.combo_bvh_scale = QComboBox()
        self.combo_bvh_scale.addItems(["Meters (1.0 — Blender)", "Centimeters (100.0 — Maya/MoBu)"])
        self.combo_bvh_scale.setCurrentIndex(0)
        f.addRow("BVH Units:", self.combo_bvh_scale)
        lay.addWidget(grp_opt)

        self.btn_open_blender = QPushButton("🚀 Open Solved Take in Blender 5.3")
        self.btn_open_blender.setObjectName("blenderBtn")
        self.btn_open_blender.clicked.connect(self._export_and_open_blender)
        lay.addWidget(self.btn_open_blender)

        row_exp = QHBoxLayout()
        self.btn_exp_bvh = QPushButton("Export .BVH")
        self.btn_exp_bvh.clicked.connect(self._export_bvh_dialog)
        self.btn_exp_json = QPushButton("Export .mocap.json")
        self.btn_exp_json.clicked.connect(self._export_json_dialog)
        row_exp.addWidget(self.btn_exp_bvh)
        row_exp.addWidget(self.btn_exp_json)
        lay.addLayout(row_exp)

        grp_bl = QGroupBox("Blender 5.3 + RAGE / GTA 6 Pipeline")
        bl_lay = QVBoxLayout(grp_bl)
        bl_exe = find_blender_executable()
        bl_lbl = QLabel(
            f"Detected: {bl_exe.parent.name}" if bl_exe else "Blender not found in Program Files"
        )
        bl_lbl.setStyleSheet("color: #4ade80;" if bl_exe else "color: #fbbf24;")
        bl_lay.addWidget(bl_lbl)

        self.btn_install_addon = QPushButton("Install Permanent Blender 5.3 Add-on")
        self.btn_install_addon.clicked.connect(self._install_blender_addon)
        bl_lay.addWidget(self.btn_install_addon)

        info = QLabel(
            "Inside Blender 5.3, press N → 'Kinect Mocap' tab to:\n"
            "• Import full 52-bone rig + 52 ARKit face blendshapes\n"
            "• 1-click Rest-Compensated Retarget to RAGE SKEL_*,\n"
            "  GTA 6 custom rigs, Mixamo, or Rigify\n"
            "• Split horizontal travel onto SKEL_ROOT for RAGE"
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: #8ba0b8; font-size: 11px;")
        bl_lay.addWidget(info)
        lay.addWidget(grp_bl)
        lay.addStretch(1)
        return w

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("F9"), self, activated=self.toggle_recording)
        QShortcut(QKeySequence("Space"), self, activated=self._on_space_key)
        QShortcut(QKeySequence("Left"), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence("Right"), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence("I"), self, activated=lambda: self.timeline.btn_in.click())
        QShortcut(QKeySequence("O"), self, activated=lambda: self.timeline.btn_out.click())

    # -----------------------------------------------------------------------
    # Mode & Display Toggles
    # -----------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        self._mode = mode
        is_live = mode == "live"
        self.btn_mode_live.setChecked(is_live)
        self.btn_mode_review.setChecked(not is_live)
        self.capture_thread.set_paused(not is_live)
        if is_live:
            self._set_playing(False)
            self.viewport.set_hud("LIVE CAPTURE", "Kinect v2 Sensor Feed")
            self.right_tabs.setCurrentIndex(0)
        else:
            if self._active_reader is not None:
                self._render_review_frame(self._playback_frame)
            self.right_tabs.setCurrentIndex(1)

    def _on_display_toggles(self) -> None:
        self.viewport.show_point_cloud = self.chk_pc.isChecked()
        self.viewport.show_kinect_skeleton = self.chk_show_kinect.isChecked()
        self.viewport.show_solved_skeleton = self.chk_show_solved.isChecked()
        self.viewport.show_mannequin = self.chk_mannequin.isChecked()
        self.capture_thread.want_point_cloud = self.chk_pc.isChecked()
        self.capture_thread.fg_only_pc = self.chk_pc_fg.isChecked()
        if self._mode == "review" and self._active_reader is not None:
            self._render_review_frame(self._playback_frame)
        else:
            self.viewport.update()

    def _populate_audio_mics(self) -> None:
        self.combo_audio_mic.clear()
        self.combo_audio_mic.addItem("None (Video Only)", None)
        for dev_id, name in list_audio_input_devices():
            self.combo_audio_mic.addItem(name, dev_id)
        if self.combo_audio_mic.count() > 1:
            self.combo_audio_mic.setCurrentIndex(1)

    def _scan_secondary_cameras(self) -> None:
        self.combo_cam2.clear()
        self.combo_cam2.addItem("Disabled (Kinect Only)", -1)
        cams = list_secondary_cameras(max_index=5)
        for idx, label in cams:
            self.combo_cam2.addItem(label, idx)
        self.status.showMessage(f"Found {len(cams)} secondary camera(s)." if cams else "No extra USB/phone cameras detected.")

    def _check_updates_dialog(self) -> None:
        self.status.showMessage("Checking GitHub for updates...")
        avail, latest, url_or_err = check_for_updates()
        if url_or_err.startswith("Could not check"):
            QMessageBox.warning(self, "Update Check", url_or_err)
        elif avail:
            ans = QMessageBox.question(
                self,
                "Update Available",
                f"A new version of Kinect Mocap Studio is available!\n\n"
                f"Installed: v{APP_VERSION}\nLatest: v{latest}\n\nOpen the GitHub Releases page in your browser?",
            )
            if ans == QMessageBox.Yes:
                import webbrowser
                webbrowser.open(url_or_err)
        else:
            QMessageBox.information(
                self,
                "Up to Date",
                f"You are running the latest version (v{APP_VERSION}).\n\nReleases: {RELEASES_WEB_URL}",
            )

    def _on_live_ai_toggled(self, checked: bool) -> None:
        self.live_ai_worker.set_enabled(checked)
        if checked:
            self.status.showMessage("Warming up Live RTX GPU WholeBody + Face preview...")
        else:
            self._last_live_ai = None

    def _reconnect_kinect(self) -> None:
        self.lbl_sensor_badge.setText("Kinect: Reconnecting...")
        self.lbl_sensor_badge.setObjectName("badgeAmber")
        self.lbl_sensor_badge.style().polish(self.lbl_sensor_badge)
        self.capture_thread.request_reconnect()

    def _on_sensor_status(self, available: bool, message: str) -> None:
        self.lbl_sensor_badge.setText(f"Kinect: {'ONLINE' if available else 'DISCONNECTED'}")
        self.lbl_sensor_badge.setObjectName("badgeGreen" if available else "badgeRed")
        self.lbl_sensor_badge.style().polish(self.lbl_sensor_badge)
        self.status.showMessage(message)

    # -----------------------------------------------------------------------
    # Live Kinect Frame Handling
    # -----------------------------------------------------------------------
    def _on_live_frame(self, frame: KinectFrame, pc_xyz, pc_rgb, depth_table) -> None:
        if self._mode != "live":
            return

        now = time.perf_counter()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t < 1.5]
        fps = len(self._fps_times) / max(0.01, (self._fps_times[-1] - self._fps_times[0])) if len(self._fps_times) > 2 else 0.0

        if frame.floor_plane is not None:
            self._last_floor = frame.floor_plane
        R_c2w, fw_m = compute_floor_transform(self._last_floor)
        self.viewport.set_sensor_height(fw_m)

        primary = select_primary_body(frame.bodies)
        origin_xz = np.zeros(2, dtype=np.float64)
        k_world = None
        k_2d = None
        k_state = None

        if primary is not None:
            k_2d = primary.joints_color_2d
            k_state = primary.joints_state
            raw_w = cam_to_world(primary.joints_3d.astype(np.float64), R_c2w, fw_m, np.zeros(2))
            # Center stage around actor's horizontal start or default z=2.3m
            origin_xz = np.array([0.0, -2.35], dtype=np.float64)
            k_world = cam_to_world(primary.joints_3d.astype(np.float64), R_c2w, fw_m, origin_xz)
            k_world = self._live_filter.filter(k_world)
            self.viewport.set_kinect_skeleton(k_world, k_state)
        else:
            origin_xz = np.array([0.0, -2.35], dtype=np.float64)
            self.viewport.set_kinect_skeleton(None, None)

        if pc_xyz is not None and len(pc_xyz) > 0:
            pc_w = cam_to_world(pc_xyz.astype(np.float64), R_c2w, fw_m, origin_xz)
            self.viewport.set_point_cloud(pc_w, pc_rgb)
        else:
            self.viewport.set_point_cloud(None, None)

        # Submit frame to non-blocking live AI preview if enabled
        if self.chk_live_ai.isChecked():
            self.live_ai_worker.submit(frame)

        wb2 = None
        wbsc = None
        if self._last_live_ai and self._last_live_ai.person_found:
            wb2 = self._last_live_ai.wb_2d.copy()
            wb2[:, 0] = (COLOR_W - 1.0) - wb2[:, 0]
            wbsc = self._last_live_ai.wb_scores

        self.rgb_monitor.set_rgb_with_overlay(
            frame.color_bgr,
            kinect_2d=k_2d,
            kinect_state=k_state,
            wb_2d=wb2,
            wb_scores=wbsc,
            show_kinect=self.chk_show_kinect.isChecked(),
            show_ai=self.chk_live_ai.isChecked(),
        )
        self.depth_monitor.set_depth_frame(frame.depth, frame.body_index)

        # Telemetry & Low-Light Auto-Exposure FPS Warning
        low_light = (len(self._fps_times) >= 10) and (1.0 < fps < 26.0)
        warn_txt = f"LOW LIGHT ({fps:.0f} FPS) — Add room light for 30 FPS" if low_light else ""
        if low_light:
            self.lbl_stat_fps.setText(f"{fps:.1f} FPS (LOW LIGHT)")
            self.lbl_stat_fps.setStyleSheet("font-family: Consolas; color: #fbbf24; font-weight: 700;")
        else:
            self.lbl_stat_fps.setText(f"{fps:.1f} FPS")
            self.lbl_stat_fps.setStyleSheet("font-family: Consolas; color: #a7d4f2;")
        self.lbl_stat_bodies.setText(f"{len(frame.bodies)} tracked")
        if self._last_floor is not None:
            self.lbl_stat_floor.setText(f"{fw_m:.2f} m (locked)")
        if self.recorder.is_recording:
            el = self.recorder.elapsed_sec
            fc = self.recorder.frame_count
            dr = self.recorder.dropped_frames
            self.lbl_stat_rec.setText(f"REC {el:.1f}s ({fc} f, drop={dr})")
            self.viewport.set_hud(
                "LIVE CAPTURE",
                f"{fps:.1f} FPS • {len(frame.bodies)} body • Floor {fw_m:.2f}m",
                countdown="",
                recording=True,
                rec_text=f"● REC  {el:05.1f}s  ({fc}f)",
                warning=warn_txt,
            )
        else:
            self.lbl_stat_rec.setText("Idle")
            cd_txt = str(self._countdown_remaining) if self._countdown_remaining > 0 else ""
            self.viewport.set_hud(
                "LIVE CAPTURE",
                f"{fps:.1f} FPS • {len(frame.bodies)} body • Floor {fw_m:.2f}m",
                countdown=cd_txt,
                recording=False,
                warning=warn_txt,
            )

    def _on_live_ai_result(self, ai_res, frame: KinectFrame) -> None:
        if self._mode != "live" or not self.chk_live_ai.isChecked():
            return
        self._last_live_ai = ai_res
        self.face_monitor.set_blendshapes(ai_res.face_blendshapes, ai_res.face_valid)

        if ai_res.person_found:
            R_c2w, fw_m = compute_floor_transform(self._last_floor)
            primary = select_primary_body(frame.bodies)
            slot = primary.body_slot if primary is not None else -1
            # Convert un-mirrored wb_2d back to raw Kinect mirrored color space for C++ depth query
            wb2_raw = ai_res.wb_2d[:23].copy()
            wb2_raw[:, 0] = (COLOR_W - 1.0) - wb2_raw[:, 0]
            tof_xyz, tof_flag = self.kinect.sample_3d_from_color_uv(
                wb2_raw, target_body_slot=slot, patch_radius=10
            )
            k3 = primary.joints_3d if primary is not None else np.zeros((25, 3), dtype=np.float32)
            ks = primary.joints_state if primary is not None else np.zeros((25,), dtype=np.int32)
            p_cam, _ = fuse_frame_133_metric_cam(
                wb_2d_std=ai_res.wb_2d,
                wb_z_rel=ai_res.wb_3d[:, 2],
                wb_scores=ai_res.wb_scores,
                tof_xyz=tof_xyz.astype(np.float64),
                tof_flag=tof_flag,
                kinect_j3d=k3,
                kinect_jstate=ks,
                calib=None,
                depth_fusion_weight=0.75,
            )
            p_w = cam_to_world(p_cam, R_c2w, fw_m, np.array([0.0, -2.35], dtype=np.float64))
            spine_w = None
            if primary is not None and np.all(ks[[0, 1, 20, 2, 3]] > 0):
                spine_w = cam_to_world(k3[[0, 1, 20, 2, 3]].astype(np.float64), R_c2w, fw_m, np.array([0.0, -2.35], dtype=np.float64))
            rpos, W = _solve_frame_52_world_rotations(
                p_w, enable_fingers=True, wb_scores=ai_res.wb_scores, spine_pts=spine_w
            )
            from scipy.spatial.transform import Rotation
            from app.skeleton_def import PARENT_INDICES
            lq = np.zeros((1, len(STUDIO_BONES), 4), dtype=np.float64)
            for b in range(len(STUDIO_BONES)):
                pi = PARENT_INDICES[b]
                Rl = W[b] if pi < 0 else (W[pi].T @ W[b])
                lq[0, b] = Rotation.from_matrix(Rl).as_quat()
            bl = np.array([b.default_length for b in STUDIO_BONES], dtype=np.float64)
            bo = np.array([b.rest_offset for b in STUDIO_BONES], dtype=np.float64)
            heads, tails = reconstruct_fk(rpos[None, :], lq, bo, bl)
            self.viewport.set_solved_pose(heads[0], tails[0], None)

    # -----------------------------------------------------------------------
    # Recording & Countdown
    # -----------------------------------------------------------------------
    def _on_space_key(self) -> None:
        if self._mode == "review":
            self.timeline.toggle_play()
        else:
            self.toggle_recording()

    def toggle_recording(self) -> None:
        if self._countdown_timer.isActive():
            self._countdown_timer.stop()
            self._countdown_remaining = 0
            self.btn_record.setText("● START RECORDING  [F9]")
            self.viewport.set_hud("LIVE CAPTURE", countdown="")
            return

        if self.recorder.is_recording:
            self._stop_recording()
            return

        if not self.kinect.is_available():
            QMessageBox.warning(
                self,
                "Kinect v2 Not Connected",
                "Kinect v2 is not streaming right now.\n\n"
                "Plug in the Kinect v2 USB 3.0 + power adapter and click 'Reconnect Kinect', "
                "or click '+ Demo Take' to test the Solver & Blender 5.3 pipeline immediately.",
            )
            return

        self.set_mode("live")
        cd_map = [0, 3, 5, 10]
        secs = cd_map[self.combo_countdown.currentIndex()]
        if secs <= 0:
            self._begin_recording_now()
        else:
            self._countdown_remaining = secs
            self.btn_record.setText(f"Cancel Countdown ({secs}s)")
            self.viewport.set_hud("LIVE CAPTURE", countdown=str(secs))
            _beep(880, 110)
            self._countdown_timer.start(1000)

    def _on_countdown_tick(self) -> None:
        self._countdown_remaining -= 1
        if self._countdown_remaining <= 0:
            self._countdown_timer.stop()
            self._begin_recording_now()
        else:
            self.btn_record.setText(f"Cancel Countdown ({self._countdown_remaining}s)")
            self.viewport.set_hud("LIVE CAPTURE", countdown=str(self._countdown_remaining))
            _beep(880, 110)

    def _begin_recording_now(self) -> None:
        raw_name = self.edit_take_name.text().strip()
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_name) if raw_name else None
        mic_idx = self.combo_audio_mic.currentData()
        cam2_idx = int(self.combo_cam2.currentData() if self.combo_cam2.currentData() is not None else -1)
        self.recorder.start(
            name=safe_name,
            audio_device_index=mic_idx,
            enable_audio=(mic_idx is not None),
            secondary_cam_index=cam2_idx,
        )
        _beep(1320, 260)
        self.btn_record.setText("■ STOP RECORDING  [F9]")
        self.btn_record.setProperty("recording", True)
        self.btn_record.style().polish(self.btn_record)
        extras = []
        if mic_idx is not None:
            extras.append("Audio WAV")
        if cam2_idx >= 0:
            extras.append("2nd Cam")
        ext_txt = (" + " + " + ".join(extras)) if extras else ""
        self.status.showMessage(f"Recording raw 1080p RGB + 16-bit Depth + Kinect Skeleton{ext_txt}...")

    def _stop_recording(self) -> None:
        take_dir = self.recorder.stop()
        _beep(660, 220)
        self.btn_record.setText("● START RECORDING  [F9]")
        self.btn_record.setProperty("recording", False)
        self.btn_record.style().polish(self.btn_record)
        self.refresh_takes(select_path=take_dir)
        if take_dir is not None and (take_dir / "meta.json").exists():
            self.status.showMessage(f"Saved take: {take_dir.name} — ready to review & solve on GPU!")
            self.set_mode("review")

    # -----------------------------------------------------------------------
    # Take Library & Review Playback
    # -----------------------------------------------------------------------
    def refresh_takes(self, select_path: Optional[Path] = None) -> None:
        self.take_list.blockSignals(True)
        self.take_list.clear()
        takes = list_takes(self.takes_root)
        target_row = -1
        for i, t in enumerate(takes):
            badge = "✓ SOLVED" if t.solved else "RAW"
            tags = ""
            if (t.path / "audio.wav").exists():
                tags += " 🎙"
            if (t.path / "cam2.avi").exists():
                tags += " 📷2"
            txt = f"{t.name}{tags}\n{t.duration_sec:.1f}s • {t.frame_count}f @ {t.fps:.0f}fps   [{badge}]"
            item = QListWidgetItem(txt)
            item.setData(Qt.UserRole, str(t.path))
            if t.thumbnail_path and t.thumbnail_path.exists():
                pm = QPixmap(str(t.thumbnail_path)).scaled(72, 42, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                item.setIcon(QIcon(pm))
            self.take_list.addItem(item)
            if select_path is not None and t.path.resolve() == Path(select_path).resolve():
                target_row = i
        self.take_list.blockSignals(False)
        if target_row >= 0:
            self.take_list.setCurrentRow(target_row)
            self._load_take(Path(takes[target_row].path))

    def _on_take_selected(self, cur: Optional[QListWidgetItem], _prev) -> None:
        if cur is None:
            return
        p = Path(cur.data(Qt.UserRole))
        self._load_take(p)
        if self._mode != "review":
            self.set_mode("review")

    def _load_take(self, take_dir: Path) -> None:
        self._set_playing(False)
        if self._active_reader is not None:
            self._active_reader.close()
            self._active_reader = None
        if not (take_dir / "meta.json").exists():
            return

        reader = TakeReader(take_dir)
        self._active_reader = reader
        self._current_take_path = take_dir

        t_in = int(reader.meta.get("trim_in", 0))
        t_out = int(reader.meta.get("trim_out", max(0, reader.frame_count - 1)))
        fc = reader.solved["foot_contacts"] if reader.solved is not None else None
        self.audio_player.load(reader.audio_path)
        self.timeline.configure(
            reader.frame_count,
            reader.fps,
            t_in,
            t_out,
            fc,
            audio_waveform=reader.waveform_envelope,
        )
        self._playback_frame = t_in
        self.lbl_export_take.setText(take_dir.name + (" (SOLVED)" if reader.solved is not None else " (RAW)"))
        self._update_export_range_label(t_in, t_out)
        self.lbl_solve_status.setText(
            f"Take '{take_dir.name}' loaded ({reader.frame_count} frames @ {reader.fps:.1f} fps). "
            + ("Solved rig ready for Blender!" if reader.solved is not None else "Click 'SOLVE TAKE ON GPU' to run WholeBody AI + Depth fusion.")
        )
        self._render_review_frame(self._playback_frame)

    def _render_review_frame(self, idx: int) -> None:
        r = self._active_reader
        if r is None or r.frame_count == 0:
            return
        idx = int(np.clip(idx, 0, r.frame_count - 1))
        self._playback_frame = idx

        kd = r.kinect_data
        has_fl = kd["has_floor"]
        med_floor = np.median(kd["floor_planes"][has_fl], axis=0) if np.any(has_fl) else None
        R_c2w, fw_m = compute_floor_transform(med_floor)
        self.viewport.set_sensor_height(fw_m)

        # Compute horizontal origin aligned to first valid Kinect hip so raw & solved align cleanly
        first_valid = int(np.argmax(np.any(kd["kinect_joints_state"] > 0, axis=1)))
        if np.any(kd["kinect_joints_state"][first_valid] > 0):
            sb0 = cam_to_world(kd["kinect_joints_3d"][first_valid, 0:1].astype(np.float64), R_c2w, fw_m, np.zeros(2))[0]
            origin_xz = np.array([sb0[0], sb0[2]], dtype=np.float64)
        else:
            origin_xz = np.zeros(2, dtype=np.float64)

        # Kinect native skeleton
        k_state = kd["kinect_joints_state"][idx]
        if np.any(k_state > 0):
            k_w = cam_to_world(kd["kinect_joints_3d"][idx].astype(np.float64), R_c2w, fw_m, origin_xz)
            self.viewport.set_kinect_skeleton(k_w, k_state)
        else:
            self.viewport.set_kinect_skeleton(None, None)

        # Point cloud (if checked & calibration exists)
        if self.chk_pc.isChecked() and r.calibration is not None:
            pc_xyz, pc_rgb = r.compute_point_cloud(idx, stride=4, foreground_only=self.chk_pc_fg.isChecked())
            if len(pc_xyz) > 0:
                pc_w = cam_to_world(pc_xyz.astype(np.float64), R_c2w, fw_m, origin_xz)
                self.viewport.set_point_cloud(pc_w, pc_rgb)
            else:
                self.viewport.set_point_cloud(None, None)
        else:
            self.viewport.set_point_cloud(None, None)

        # Solved 52-bone rig + face blendshapes (supports resampled 30/60 FPS takes via source_frame_map!)
        wb2 = None
        wbsc = None
        if r.solved is not None:
            s = r.solved
            if "source_frame_map" in s and len(s["source_frame_map"]) > 0:
                fmap = s["source_frame_map"]
                s_idx = int(fmap[min(idx, len(fmap) - 1)])
            else:
                s_idx = min(idx, len(s["joint_world_positions"]) - 1)
            s_idx = int(np.clip(s_idx, 0, len(s["joint_world_positions"]) - 1))
            s_fps = float(s["fps"])
            self.viewport.set_solved_pose(
                s["joint_world_positions"][s_idx],
                s["joint_world_tails"][s_idx],
                s["foot_contacts"][s_idx] if "foot_contacts" in s else None,
                local_quats=s["local_quats"][s_idx] if "local_quats" in s else None,
            )
            wb2 = s["wb_2d"][s_idx] if "wb_2d" in s else None
            wbsc = s["wb_scores"][s_idx] if "wb_scores" in s else None
            if "face_blendshapes" in s and "face_valid" in s:
                self.face_monitor.set_blendshapes(s["face_blendshapes"][s_idx], bool(np.any(s["face_valid"])))
            else:
                self.face_monitor.set_blendshapes(None, False)
            self.viewport.set_hud(
                "PLAYBACK • SOLVED RIG",
                f"{r.take_dir.name}  |  Frame {idx}/{r.frame_count - 1}  |  52 Bones @ {s_fps:.0f}fps + 52 Face",
            )
        else:
            self.viewport.set_solved_pose(None, None, None)
            self.face_monitor.set_blendshapes(None, False)
            self.viewport.set_hud(
                "PLAYBACK • RAW KINECT",
                f"{r.take_dir.name}  |  Frame {idx}/{r.frame_count - 1}  |  Unsolved",
            )

        rgb = r.read_rgb(idx)
        if rgb is not None:
            self.rgb_monitor.set_rgb_with_overlay(
                rgb,
                kinect_2d=kd["kinect_joints_color_2d"][idx],
                kinect_state=k_state,
                wb_2d=wb2,
                wb_scores=wbsc,
                show_kinect=self.chk_show_kinect.isChecked(),
                show_ai=self.chk_show_solved.isChecked() and wb2 is not None,
            )
        depth, bidx = r.read_depth_and_mask(idx)
        self.depth_monitor.set_depth_frame(depth, bidx)

    def _on_play_toggled(self, playing: bool) -> None:
        self._set_playing(playing)

    def _set_playing(self, playing: bool) -> None:
        self._playing = bool(playing) and (self._active_reader is not None)
        self.timeline.set_playing(self._playing)
        if self._playing and self._active_reader is not None:
            interval_ms = max(8, int(round(1000.0 / max(1.0, self._active_reader.fps * self._playback_speed))))
            self._play_timer.start(interval_ms)
            self.audio_player.play_from(self._playback_frame / max(1.0, self._active_reader.fps), self._playback_speed)
        else:
            self._play_timer.stop()
            self.audio_player.stop()

    def _on_playback_step(self) -> None:
        if self._active_reader is None:
            self._set_playing(False)
            return
        t_in = self.timeline.track.trim_in
        t_out = self.timeline.track.trim_out
        nxt = self._playback_frame + 1
        if nxt > t_out:
            nxt = t_in
            self.audio_player.play_from(nxt / max(1.0, self._active_reader.fps), self._playback_speed)
        self.timeline.set_frame_silent(nxt)
        self._render_review_frame(nxt)

    def _on_timeline_seek(self, idx: int) -> None:
        self._render_review_frame(idx)
        if self._playing and self._active_reader is not None:
            self.audio_player.play_from(idx / max(1.0, self._active_reader.fps), self._playback_speed)

    def _step_frame(self, delta: int) -> None:
        if self._mode != "review" or self._active_reader is None:
            return
        self._set_playing(False)
        self.timeline.seek(self._playback_frame + delta)

    def _on_speed_changed(self, speed: float) -> None:
        self._playback_speed = speed
        if self._playing:
            self._set_playing(True)

    def _on_trim_changed(self, t_in: int, t_out: int) -> None:
        if self._active_reader is not None:
            self._active_reader.meta["trim_in"] = int(t_in)
            self._active_reader.meta["trim_out"] = int(t_out)
            self._active_reader.save_meta()
        self._update_export_range_label(t_in, t_out)

    def _update_export_range_label(self, t_in: int, t_out: int) -> None:
        fps = self._active_reader.fps if self._active_reader else 30.0
        n = max(1, t_out - t_in + 1)
        self.lbl_export_range.setText(f"{t_in} → {t_out} ({n} frames / {n / fps:.2f}s)")

    def _delete_selected_take(self) -> None:
        item = self.take_list.currentItem()
        if item is None:
            return
        p = Path(item.data(Qt.UserRole))
        ans = QMessageBox.question(self, "Delete Take", f"Permanently delete take '{p.name}'?")
        if ans != QMessageBox.Yes:
            return
        if self._active_reader is not None and self._active_reader.take_dir.resolve() == p.resolve():
            self._set_playing(False)
            self._active_reader.close()
            self._active_reader = None
        shutil.rmtree(p, ignore_errors=True)
        self.refresh_takes()

    # -----------------------------------------------------------------------
    # GPU Offline Solver
    # -----------------------------------------------------------------------
    def _apply_solver_preset(self, name: str) -> None:
        s = SolverSettings.from_preset(name)
        self.slider_depth_w.setValue(int(round(s.depth_fusion_weight * 100)))
        self.spin_smooth.setValue(s.smoothing_window)
        self.spin_foot_spd.setValue(s.foot_speed_thresh)
        self.chk_footlock.setChecked(s.enable_foot_lock)

    def _gather_solver_settings(self) -> SolverSettings:
        backend = self.combo_ai_backend.currentText()
        tgt_fps = float(self.combo_target_fps.currentData() or 0.0)
        return SolverSettings(
            preset=self.combo_preset.currentText(),
            ai_backend=backend,
            use_ai=(backend != AI_BACKEND_KINECT),
            use_highres_hands=self.chk_highres_hands.isChecked(),
            enable_fingers=self.chk_fingers.isChecked(),
            enable_face=self.chk_face.isChecked(),
            depth_fusion_weight=self.slider_depth_w.value() / 100.0,
            refine_legs_with_depth=self.chk_leg_depth.isChecked(),
            smoothing_window=self.spin_smooth.value(),
            enable_foot_lock=self.chk_footlock.isChecked(),
            foot_speed_thresh=self.spin_foot_spd.value(),
            ground_snap=self.chk_ground_snap.isChecked(),
            target_fps=tgt_fps,
            solve_trim_only=self.chk_trim_only.isChecked(),
        )

    def _start_batch_solve(self) -> None:
        if self._solve_thread is not None and self._solve_thread.isRunning():
            return
        unsolved = [t.path for t in list_takes(self.takes_root) if not t.solved]
        if not unsolved:
            QMessageBox.information(self, "Batch Solve", "All takes in the Take Library are already solved!")
            return
        self._set_playing(False)
        self.set_mode("review")
        settings = self._gather_solver_settings()
        self.btn_solve.setEnabled(False)
        self.btn_solve_all.setEnabled(False)
        self.btn_cancel_solve.setVisible(True)
        self.prog_solve.setVisible(True)
        self.prog_solve.setValue(0)
        self.lbl_solve_status.setStyleSheet("color: #8ba0b8; font-size: 11px;")
        self.lbl_solve_status.setText(f"Starting Batch GPU Solve for {len(unsolved)} unsolved take(s)...")

        bt = BatchSolveThread(unsolved, self.ai_engine, settings)
        bt.progress.connect(self._on_solve_progress)
        bt.take_done.connect(lambda p: self.refresh_takes(select_path=Path(p)))
        bt.finished_all.connect(self._on_batch_done)
        bt.failed.connect(self._on_solve_failed)
        self._solve_thread = bt
        bt.start()

    def _on_batch_done(self, done: int, total: int) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        self.refresh_takes(select_path=self._current_take_path)
        msg = f"Batch solve complete: {done}/{total} take(s) solved on RTX GPU!"
        self.lbl_solve_status.setText(msg)
        self.status.showMessage(msg)

    def _start_solve(self) -> None:
        if self._current_take_path is None:
            QMessageBox.information(self, "No Take Selected", "Select a recorded take from the Take Library first.")
            return
        if self._solve_thread is not None and self._solve_thread.isRunning():
            return

        self._set_playing(False)
        settings = self._gather_solver_settings()
        self.btn_solve.setEnabled(False)
        self.btn_solve_all.setEnabled(False)
        self.btn_cancel_solve.setVisible(True)
        self.prog_solve.setVisible(True)
        self.prog_solve.setValue(0)
        self.lbl_solve_status.setStyleSheet("color: #8ba0b8; font-size: 11px;")
        self.lbl_solve_status.setText("Starting RTX GPU WholeBody + Depth Solver...")

        self._solve_thread = SolveThread(self._current_take_path, self.ai_engine, settings)
        self._solve_thread.progress.connect(self._on_solve_progress)
        self._solve_thread.finished_ok.connect(self._on_solve_done)
        self._solve_thread.failed.connect(self._on_solve_failed)
        self._solve_thread.start()

    def _cancel_solve(self) -> None:
        if self._solve_thread is not None:
            self._solve_thread.cancel()

    def _on_solve_progress(self, cur: int, total: int, msg: str) -> None:
        pct = int(round(100.0 * cur / max(1, total)))
        self.prog_solve.setValue(pct)
        self.lbl_solve_status.setText(msg)
        self.status.showMessage(msg)

    def _on_solve_done(self, take_dir_str: str) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        p = Path(take_dir_str)
        self.refresh_takes(select_path=p)
        self.lbl_solve_status.setText("Solve complete! Ready to preview or open directly in Blender 5.3.")
        self.status.showMessage(f"Solved {p.name} on RTX GPU!")
        self.right_tabs.setCurrentIndex(2)
        self._set_playing(True)

    def _on_solve_failed(self, err: str) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        self.lbl_solve_status.setStyleSheet("color: #ff6b86; font-size: 11px;")
        self.lbl_solve_status.setText(err)
        self.status.showMessage(err)
        if not err.startswith("Solve cancelled"):
            QMessageBox.critical(self, "GPU Solver Error", err)

    # -----------------------------------------------------------------------
    # Blender 5.3 & BVH Export
    # -----------------------------------------------------------------------
    def _ensure_solved_ready(self) -> Optional[TakeReader]:
        if self._active_reader is None:
            QMessageBox.information(self, "No Take Loaded", "Select a take from the Take Library first.")
            return None
        if self._active_reader.solved is None:
            QMessageBox.information(
                self,
                "Take Not Solved Yet",
                "Run 'SOLVE TAKE ON GPU' in the GPU Solver tab before exporting.",
            )
            return None
        return self._active_reader

    def _export_bvh_dialog(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        default_out = str(r.take_dir / f"{r.take_dir.name}.bvh")
        path, _ = QFileDialog.getSaveFileName(self, "Export BVH Animation", default_out, "BVH Files (*.bvh)")
        if not path:
            return
        scale = 1.0 if self.combo_bvh_scale.currentIndex() == 0 else 100.0
        out = export_bvh(
            r.solved,
            Path(path),
            trim_in=self.timeline.track.trim_in,
            trim_out=self.timeline.track.trim_out,
            include_fingers=self.chk_exp_fingers.isChecked(),
            scale=scale,
        )
        self.status.showMessage(f"Exported BVH: {out}")
        QMessageBox.information(self, "BVH Exported", f"Saved BVH animation to:\n{out}")

    def _export_json_dialog(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        default_out = str(r.take_dir / f"{r.take_dir.name}.mocap.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Studio Mocap Package", default_out, "Mocap JSON (*.mocap.json)"
        )
        if not path:
            return
        out = export_mocap_json(
            r.solved,
            Path(path),
            take_name=r.take_dir.name,
            trim_in=self.timeline.track.trim_in,
            trim_out=self.timeline.track.trim_out,
            include_fingers=self.chk_exp_fingers.isChecked(),
            include_face=self.chk_exp_face.isChecked(),
            audio_path=r.audio_path,
        )
        self.status.showMessage(f"Exported Studio Package: {out}")
        QMessageBox.information(self, "Mocap Package Exported", f"Saved lossless Blender/RAGE package to:\n{out}")

    def _export_and_open_blender(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        out = export_mocap_json(
            r.solved,
            r.take_dir / f"{r.take_dir.name}.mocap.json",
            take_name=r.take_dir.name,
            trim_in=self.timeline.track.trim_in,
            trim_out=self.timeline.track.trim_out,
            include_fingers=self.chk_exp_fingers.isChecked(),
            include_face=self.chk_exp_face.isChecked(),
            audio_path=r.audio_path,
        )
        ok, msg = launch_in_blender(out, self.addon_path)
        self.status.showMessage(msg)
        if not ok:
            QMessageBox.warning(self, "Blender Launch", msg)

    def _install_blender_addon(self) -> None:
        if not self.addon_path.exists():
            QMessageBox.warning(self, "Missing Add-on", f"Add-on file not found at:\n{self.addon_path}")
            return
        appdata = Path.home() / "AppData" / "Roaming" / "Blender Foundation" / "Blender"
        installed = []
        target_versions = ["5.3"]
        if appdata.exists():
            for d in appdata.iterdir():
                if d.is_dir() and d.name[0].isdigit() and d.name not in target_versions:
                    target_versions.append(d.name)
        for ver in target_versions:
            addons_dir = appdata / ver / "scripts" / "addons"
            addons_dir.mkdir(parents=True, exist_ok=True)
            dst = addons_dir / self.addon_path.name
            shutil.copy2(self.addon_path, dst)
            installed.append(str(dst))
        QMessageBox.information(
            self,
            "Blender 5.3 Add-on Installed",
            "Installed Kinect Mocap Studio add-on to:\n\n"
            + "\n".join(installed)
            + "\n\nIn Blender 5.3: Edit → Preferences → Add-ons → enable 'Kinect Mocap Studio (RAGE / GTA)'.",
        )

    def _open_takes_folder(self) -> None:
        import os
        os.startfile(str(self.takes_root))

    # -----------------------------------------------------------------------
    # Synthetic Demo Take Generator (Great for offline testing / Blender setup)
    # -----------------------------------------------------------------------
    def _create_demo_take(self) -> None:
        from app.demo_take import create_synthetic_demo_take
        take_dir = create_synthetic_demo_take(self.takes_root)
        self.refresh_takes(select_path=take_dir)
        self.set_mode("review")
        self.status.showMessage(f"Generated synthetic cinematic demo take: {take_dir.name}")

    def closeEvent(self, event) -> None:
        self._set_playing(False)
        self.audio_player.stop()
        if self.recorder.is_recording:
            self.recorder.stop()
        if self._active_reader is not None:
            self._active_reader.close()
        self.live_ai_worker.stop()
        self.capture_thread.stop()
        self.kinect.close()
        self.ai_engine.close()
        super().closeEvent(event)
