"""Main Native Desktop Window for Kinect Mocap Studio v3.1 (Tally Console × Windows 11 Fluent).

Architecture (R1 Utility · Operate · I3 Demonstrative):
  - Native Windows 11 DWM caption & frame chrome synced to compiled DTCG tokens (`build/tokens.flat.json`).
  - Zero literal hex colors, zero emoji icons, zero card-in-card nesting, zero gradient buttons.
  - Top Studio Bar: 3-Mode Underline Switcher (Capture | Review | Export), Camera Presets,
    Layers menu, Monitors toggle, Live Link UDP broadcast toggle, and calibrated Sensor/GPU pills.
  - Left Take Rail: Non-clipping searchable Take Library with Fluent 3px left selection pill.
  - Center Hero Stage: Dominant 3D OpenGL Viewport + collapsible RGB/Depth/Face monitor strip.
  - Right Contextual Inspector: Hairline-separated sections + CollapsibleDrawers (zero cardocalypse).
  - Bottom SMPTE Transport Dock: Scrubber with waveform, L/R foot contacts, and custom vector icons.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app.ai_engine import WholeBodyAIEngine, preload_cuda_runtime
from app.audio_recorder import AudioPlayer, list_audio_input_devices
from app.exporter import (
    export_bvh,
    export_mocap_json,
    export_via_blender_headless,
    find_blender_executable,
    launch_in_blender,
)
from app.kinect_device import COLOR_H, COLOR_W, KinectDevice, KinectFrame, select_primary_body
from app.live_link import DEFAULT_LIVE_LINK_PORT, LiveLinkStreamer
from app.motion_tools import (
    analyze_take_health,
    fill_audio_lipsync_gaps,
    make_seamless_loop,
    mirror_solved_take,
    polish_floor_and_feet,
    recenter_root_and_facing,
)
from app.preview_render import render_preview_mp4
from app.recorder import TakeReader, TakeRecorder, list_takes
from app.secondary_cam import list_secondary_cameras
from app.skeleton_def import PARENT_INDICES, STUDIO_BONES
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
)
from app.ui.camera_views import VideoMonitorWidget
from app.ui.face_monitor import FaceBlendshapeMonitor
from app.ui.fluent_win import apply_windows11_fluent_chrome
from app.ui.icons import clear_icon_cache, studio_icon
from app.ui.theme import build_studio_qss
from app.ui.timeline import TimelineWidget
from app.ui.tokens import DesignTokens
from app.ui.viewport3d import Viewport3D
from app.updater import APP_VERSION, RELEASES_WEB_URL, check_for_updates


def _beep(freq: int, dur_ms: int) -> None:
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(freq, dur_ms), daemon=True).start()
    except Exception:
        pass


def _elide_text(text: str, max_chars: int = 23) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _escape_qt_amp(text: str) -> str:
    """Prevent Qt QPushButton from interpreting '&' as an Alt mnemonic and eating the character."""
    return text.replace("&", "&&")


def _make_hairline() -> QFrame:
    line = QFrame()
    line.setObjectName("hairline")
    line.setFrameShape(QFrame.HLine)
    return line


def _make_section_heading(title: str, trailing_widget: Optional[QWidget] = None) -> QWidget:
    row = QWidget()
    row.setFixedHeight(26)
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    lbl = QLabel(title)
    lbl.setObjectName("sectionHeading")
    lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    lay.addWidget(lbl)
    lay.addStretch(1)
    if trailing_widget is not None:
        lay.addWidget(trailing_widget, 0, Qt.AlignVCenter)
    return row


def _add_kv_row(grid: QGridLayout, row: int, key: str, initial_val: str = "—") -> QLabel:
    k_lbl = QLabel(key)
    k_lbl.setObjectName("monoKey")
    k_lbl.setFixedHeight(20)
    k_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    v_lbl = QLabel(initial_val)
    v_lbl.setObjectName("monoValue")
    v_lbl.setFixedHeight(20)
    v_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    grid.addWidget(k_lbl, row, 0)
    grid.addWidget(v_lbl, row, 1)
    return v_lbl


def _compact_combo(combo: QComboBox) -> QComboBox:
    """Prevent long combo items from forcing the Inspector scroll widget wider than its viewport."""
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(10)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    combo.setMinimumWidth(0)
    combo.setFixedHeight(30)
    return combo


def _make_form_layout() -> QFormLayout:
    f = QFormLayout()
    f.setContentsMargins(0, 0, 0, 0)
    f.setHorizontalSpacing(10)
    f.setVerticalSpacing(8)
    f.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    f.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    return f


def _set_obj_name(widget: QWidget, name: str) -> None:
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


# ---------------------------------------------------------------------------
# Flat Hairline Collapsible Drawer (Zero Card-in-Card Borders)
# ---------------------------------------------------------------------------
class CollapsibleDrawer(QWidget):
    def __init__(self, title: str, tokens: DesignTokens, expanded: bool = False, parent=None):
        super().__init__(parent)
        self._title = title
        self.tokens = tokens

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.toggle_btn = QPushButton(_escape_qt_amp(title))
        self.toggle_btn.setObjectName("drawerBtn")
        self.toggle_btn.setProperty("alignLeft", True)
        self.toggle_btn.setFixedHeight(28)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setIconSize(QSize(20, 15))
        self.toggle_btn.toggled.connect(self._on_toggled)
        lay.addWidget(self.toggle_btn)

        self.body = QFrame()
        self.body.setObjectName("drawerBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 6, 0, 6)
        self.body_layout.setSpacing(8)
        lay.addWidget(self.body)

        self._on_toggled(expanded)

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self._refresh_icon()

    def _refresh_icon(self) -> None:
        ic_name = "chevron_down" if self.toggle_btn.isChecked() else "chevron_right"
        self.toggle_btn.setIcon(studio_icon(ic_name, self.tokens.qcolor("color.text.secondary"), 15, gap_right=5))

    def _on_toggled(self, checked: bool) -> None:
        self.body.setVisible(checked)
        self._refresh_icon()


# ---------------------------------------------------------------------------
# Background Worker Threads
# ---------------------------------------------------------------------------
class CaptureThread(QThread):
    frame_ready = Signal(object, object, object, object)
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
                    msg = "Kinect v2 connected" if avail else "Waiting for Kinect v2 sensor"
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
                self.sensor_status.emit(True, "Kinect v2 connected")

            dt = self.device.get_depth_table()
            if self.recorder.is_recording:
                self.recorder.push_frame(frame, depth_table=dt)

            pc_xyz, pc_rgb = None, None
            if self.want_point_cloud and not self._paused:
                primary = select_primary_body(frame.bodies)
                slot = primary.body_slot if primary is not None else -1
                fg_flag = self.fg_only_pc and (slot >= 0)
                pc_xyz, pc_rgb = self.device.compute_point_cloud(
                    stride=3, foreground_only=fg_flag, target_body_slot=slot
                )

            self.frame_ready.emit(frame, pc_xyz, pc_rgb, dt)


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
                bak = self.take_dir / "solved_orig.npz"
                if bak.exists():
                    bak.unlink(missing_ok=True)
                self.finished_ok.emit(str(self.take_dir))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.failed.emit(f"Solve failed: {exc}")


class BatchSolveThread(QThread):
    progress = Signal(int, int, str)
    take_done = Signal(str)
    finished_all = Signal(int, int)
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


class BackgroundExportThread(QThread):
    progress = Signal(int, int, str)
    finished_msg = Signal(bool, str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            ok, msg = self._fn(lambda c, t, m: self.progress.emit(c, t, m))
            self.finished_msg.emit(ok, msg)
        except Exception as exc:
            self.finished_msg.emit(False, f"Export failed: {exc}")


class LiveAIWorker(QThread):
    result_ready = Signal(object, object)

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
            hint_2d, kbbox = None, None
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
# Main Native Studio Window (v3.1 Tally Console × Windows 11 Fluent)
# ---------------------------------------------------------------------------
class MocapStudioWindow(QMainWindow):
    def __init__(self, project_root: Path, tokens: Optional[DesignTokens] = None):
        super().__init__()
        self.project_root = Path(project_root)
        self.tokens = tokens if tokens is not None else DesignTokens(self.project_root)
        self.takes_root = self.project_root / "takes"
        self.models_dir = self.project_root / "models"
        self.addon_path = self.project_root / "blender_addon" / "kinect_mocap_studio_blender.py"
        self.takes_root.mkdir(parents=True, exist_ok=True)

        self.setWindowTitle(f"Kinect Mocap Studio v{APP_VERSION}")
        self.resize(1540, 940)

        # Core backends
        self.gpu_device, _ = preload_cuda_runtime()
        self.kinect = KinectDevice()
        self.recorder = TakeRecorder(self.takes_root)
        self.ai_engine = WholeBodyAIEngine(self.models_dir, prefer_cuda=True)
        self.audio_player = AudioPlayer()
        self.live_link = LiveLinkStreamer()

        # State
        self._mode = "live"  # "live" | "review" | "export"
        self._active_reader: Optional[TakeReader] = None
        self._current_take_path: Optional[Path] = None
        self._all_takes = []
        self._drawers: List[CollapsibleDrawer] = []
        self._icon_bindings: List[Tuple[QPushButton, str, str, int, int]] = []
        self._playback_frame = 0
        self._playback_speed = 1.0
        self._playing = False
        self._fps_times: List[float] = []
        self._last_floor = None
        self._live_filter = OneEuroFilter(freq=30.0, min_cutoff=2.0, beta=0.12)
        self._last_live_ai = None
        self._solve_thread: Optional[QThread] = None
        self._export_thread: Optional[BackgroundExportThread] = None

        self._countdown_remaining = 0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.timeout.connect(self._on_countdown_tick)

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_playback_step)

        self._build_ui()
        self._refresh_all_icons()
        self._setup_shortcuts()
        self.refresh_takes()

        self.capture_thread = CaptureThread(self.kinect, self.recorder)
        self.capture_thread.frame_ready.connect(self._on_live_frame)
        self.capture_thread.sensor_status.connect(self._on_sensor_status)
        self.capture_thread.start()

        self.live_ai_worker = LiveAIWorker(self.ai_engine)
        self.live_ai_worker.result_ready.connect(self._on_live_ai_result)
        self.live_ai_worker.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_windows11_fluent_chrome(self, self.tokens)

    def _bind_icon(self, btn: QPushButton, icon_name: str, color_token: str, size: int = 15) -> None:
        gap = 5 if bool(btn.text().strip()) else 0
        btn.setIconSize(QSize(size + gap, size))
        self._icon_bindings.append((btn, icon_name, color_token, size, gap))

    def _refresh_all_icons(self) -> None:
        for btn, icon_name, color_token, size, gap in self._icon_bindings:
            btn.setIcon(studio_icon(icon_name, self.tokens.qcolor(color_token), size, gap_right=gap))
        self._refresh_dynamic_icons()

    def _refresh_dynamic_icons(self) -> None:
        # Mode tabs: active tab icon in primary ink, inactive tabs in secondary ink
        for btn, ic_name, m_key in (
            (self.btn_mode_live, "capture", "live"),
            (self.btn_mode_review, "review", "review"),
            (self.btn_mode_export, "export", "export"),
        ):
            tok = "color.text.primary" if self._mode == m_key else "color.text.secondary"
            btn.setIcon(studio_icon(ic_name, self.tokens.qcolor(tok), 15, gap_right=5))
        # Record button swaps between record dot and stop square
        rec_ic = "stop" if self.recorder.is_recording else "record"
        self.btn_record.setIcon(
            studio_icon(rec_ic, self.tokens.qcolor("color.text.on-destructive"), 16, gap_right=5)
        )
        # Live Link swaps icon tint when live
        ll_tok = "color.status.danger.text" if self.btn_live_link.isChecked() else "color.text.secondary"
        self.btn_live_link.setIcon(studio_icon("live_link", self.tokens.qcolor(ll_tok), 15, gap_right=5))

    def set_theme_preferences(self, mode: Optional[str] = None, use_windows_accent: Optional[bool] = None) -> None:
        """Switch Dark/Light polarity or Studio/Windows 11 System accent live across all widgets & DWM chrome."""
        self.tokens.set_theme(mode=mode, use_windows_accent=use_windows_accent)
        clear_icon_cache()

        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_studio_qss(self.tokens))

        apply_windows11_fluent_chrome(self, self.tokens)
        self.viewport.set_tokens(self.tokens)
        self.timeline.set_tokens(self.tokens)
        self.rgb_monitor.set_tokens(self.tokens)
        self.depth_monitor.set_tokens(self.tokens)
        self.face_monitor.set_tokens(self.tokens)
        for drw in self._drawers:
            drw.set_tokens(self.tokens)
        self._refresh_all_icons()

        if hasattr(self, "act_theme_dark"):
            self.act_theme_dark.setChecked(self.tokens.mode == "dark")
            self.act_theme_light.setChecked(self.tokens.mode == "light")
            self.act_accent_studio.setChecked(not self.tokens.use_windows_accent)
            self.act_accent_win11.setChecked(self.tokens.use_windows_accent)

        if self._mode != "live" and self._active_reader is not None:
            self._render_review_frame(self._playback_frame)

    # -----------------------------------------------------------------------
    # UI Construction (Fluent 2 × Tally Console, Zero Cardocalypse)
    # -----------------------------------------------------------------------
    def _build_ui(self) -> None:
        mb = self.menuBar()

        m_file = mb.addMenu("&File")
        act_demo = QAction("Generate Synthetic Demo Take", self)
        act_demo.triggered.connect(self._create_demo_take)
        m_file.addAction(act_demo)
        act_open_dir = QAction("Open Takes Folder", self)
        act_open_dir.triggered.connect(self._open_takes_folder)
        m_file.addAction(act_open_dir)
        m_file.addSeparator()
        act_quit = QAction("Exit", self)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        m_view = mb.addMenu("&View")
        theme_grp = QActionGroup(self)
        self.act_theme_dark = QAction("Dark — Tally Console", self, checkable=True, checked=(self.tokens.mode == "dark"))
        self.act_theme_light = QAction("Light — Daylight Drafting", self, checkable=True, checked=(self.tokens.mode == "light"))
        theme_grp.addAction(self.act_theme_dark)
        theme_grp.addAction(self.act_theme_light)
        self.act_theme_dark.triggered.connect(lambda: self.set_theme_preferences(mode="dark"))
        self.act_theme_light.triggered.connect(lambda: self.set_theme_preferences(mode="light"))
        m_view.addAction(self.act_theme_dark)
        m_view.addAction(self.act_theme_light)

        m_view.addSeparator()
        acc_grp = QActionGroup(self)
        self.act_accent_studio = QAction("Accent: Studio Tally (Amber-Vermilion)", self, checkable=True, checked=(not self.tokens.use_windows_accent))
        self.act_accent_win11 = QAction("Accent: Windows 11 System Color", self, checkable=True, checked=self.tokens.use_windows_accent)
        acc_grp.addAction(self.act_accent_studio)
        acc_grp.addAction(self.act_accent_win11)
        self.act_accent_studio.triggered.connect(lambda: self.set_theme_preferences(use_windows_accent=False))
        self.act_accent_win11.triggered.connect(lambda: self.set_theme_preferences(use_windows_accent=True))
        m_view.addAction(self.act_accent_studio)
        m_view.addAction(self.act_accent_win11)

        m_view.addSeparator()
        self.act_menu_monitors = QAction("Show Camera & Face Monitors  (M)", self, checkable=True, checked=True)
        self.act_menu_monitors.toggled.connect(lambda v: self.btn_monitors.setChecked(v))
        m_view.addAction(self.act_menu_monitors)

        m_blender = mb.addMenu("&Blender 5.3")
        act_install = QAction("Install / Update Blender 5.3 Add-on", self)
        act_install.triggered.connect(self._install_blender_addon)
        m_blender.addAction(act_install)

        m_help = mb.addMenu("&Help")
        act_upd = QAction(f"Check for Updates (v{APP_VERSION})...", self)
        act_upd.triggered.connect(self._check_updates_dialog)
        m_help.addAction(act_upd)

        # --- TOP STUDIO COMMAND BAR ---
        tb = QToolBar("Studio Bar")
        tb.setMovable(False)
        tb.setFloatable(False)
        self.addToolBar(tb)

        self.btn_mode_live = QPushButton("Capture")
        self.btn_mode_review = QPushButton("Review")
        self.btn_mode_export = QPushButton("Export")
        for btn, ic_name, tip in (
            (self.btn_mode_live, "capture", "Live Kinect v2 capture workspace [1]"),
            (self.btn_mode_review, "review", "GPU AI solve, playback & instant polish [2]"),
            (self.btn_mode_export, "export", "Blender 5.3, BVH, FBX, GLB & preview MP4 export [3]"),
        ):
            btn.setObjectName("modeTab")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.TabFocus)
            btn.setFixedHeight(30)
            btn.setIconSize(QSize(20, 15))
            btn.setToolTip(tip)
            tb.addWidget(btn)

        self.btn_mode_live.setChecked(True)
        self.btn_mode_live.clicked.connect(lambda: self.set_mode("live"))
        self.btn_mode_review.clicked.connect(lambda: self.set_mode("review"))
        self.btn_mode_export.clicked.connect(lambda: self.set_mode("export"))

        tb.addSeparator()

        # Quiet camera preset ghost triggers
        for label, key in [("3/4", "3/4"), ("Front", "front"), ("Side", "side"), ("Top", "top")]:
            b = QPushButton(label)
            b.setObjectName("ghostBtn")
            b.setFocusPolicy(Qt.TabFocus)
            b.setFixedHeight(30)
            b.clicked.connect(lambda _=False, k=key: self.viewport.set_view_preset(k))
            tb.addWidget(b)

        tb.addSeparator()

        self.btn_layers = QPushButton("Layers")
        self.btn_layers.setObjectName("ghostBtn")
        self.btn_layers.setProperty("hasMenu", True)
        self.btn_layers.setFocusPolicy(Qt.TabFocus)
        self.btn_layers.setFixedHeight(30)
        self._bind_icon(self.btn_layers, "layers", "color.text.secondary", 15)
        layers_menu = QMenu(self)
        self.act_mannequin = QAction("3D shaded mannequin", self, checkable=True, checked=True)
        self.act_show_solved = QAction("Solved 52-bone rig", self, checkable=True, checked=True)
        self.act_show_kinect = QAction("Kinect raw skeleton overlay", self, checkable=True, checked=False)
        self.act_pc = QAction("3D RGB-D point cloud", self, checkable=True, checked=True)
        self.act_pc_fg = QAction("Point cloud: actor mask only", self, checkable=True, checked=True)
        self.act_grid = QAction("Floor grid & sensor bar", self, checkable=True, checked=True)
        for act in (
            self.act_mannequin,
            self.act_show_solved,
            self.act_show_kinect,
            self.act_pc,
            self.act_pc_fg,
            self.act_grid,
        ):
            act.toggled.connect(self._on_display_toggles)
            layers_menu.addAction(act)
        self.btn_layers.setMenu(layers_menu)
        tb.addWidget(self.btn_layers)

        self.btn_monitors = QPushButton("Monitors")
        self.btn_monitors.setObjectName("ghostBtn")
        self.btn_monitors.setFocusPolicy(Qt.TabFocus)
        self.btn_monitors.setCheckable(True)
        self.btn_monitors.setChecked(True)
        self.btn_monitors.setFixedHeight(30)
        self.btn_monitors.setToolTip("Show / hide RGB, Depth & Face monitor strip [M]")
        self._bind_icon(self.btn_monitors, "monitors", "color.text.secondary", 15)
        self.btn_monitors.toggled.connect(self._toggle_monitors)
        tb.addWidget(self.btn_monitors)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)

        self.btn_live_link = QPushButton("Live Link")
        self.btn_live_link.setObjectName("liveLinkBtn")
        self.btn_live_link.setFocusPolicy(Qt.TabFocus)
        self.btn_live_link.setCheckable(True)
        self.btn_live_link.setFixedHeight(30)
        self.btn_live_link.setIconSize(QSize(20, 15))
        self.btn_live_link.setToolTip(
            f"Stream live 30 FPS skeleton + 52 ARKit face channels to Blender 5.3 over UDP :{DEFAULT_LIVE_LINK_PORT}"
        )
        self.btn_live_link.toggled.connect(self._on_live_link_toggled)
        tb.addWidget(self.btn_live_link)

        self.btn_reconnect = QPushButton()
        self.btn_reconnect.setObjectName("ghostBtn")
        self.btn_reconnect.setFocusPolicy(Qt.TabFocus)
        self.btn_reconnect.setFixedSize(30, 30)
        self.btn_reconnect.setToolTip("Reconnect Kinect v2 sensor")
        self._bind_icon(self.btn_reconnect, "refresh", "color.text.secondary", 15)
        self.btn_reconnect.clicked.connect(self._reconnect_kinect)
        tb.addWidget(self.btn_reconnect)

        self.lbl_sensor_badge = QLabel("Kinect: Connecting")
        self.lbl_sensor_badge.setObjectName("statusWarn")
        self.lbl_sensor_badge.setFixedHeight(30)
        self.lbl_sensor_badge.setAlignment(Qt.AlignCenter)
        tb.addWidget(self.lbl_sensor_badge)

        gpu_txt = "RTX CUDA 13" if self.gpu_device == "cuda" else "CPU Mode"
        self.lbl_gpu_badge = QLabel(gpu_txt)
        self.lbl_gpu_badge.setObjectName("statusNeutral" if self.gpu_device == "cuda" else "statusWarn")
        self.lbl_gpu_badge.setFixedHeight(30)
        self.lbl_gpu_badge.setAlignment(Qt.AlignCenter)
        tb.addWidget(self.lbl_gpu_badge)

        # --- CENTRAL 3-ZONE WORKSPACE (Edge-to-Edge Hairline Panes, Zero Outer Box Clutter) ---
        central = QWidget()
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        main_split = QSplitter(Qt.Horizontal)
        main_split.setHandleWidth(1)
        root_lay.addWidget(main_split, 1)

        # LEFT RAIL: Searchable Take Library
        left_frame = QFrame()
        left_frame.setObjectName("railPane")
        left_frame.setMinimumWidth(224)
        left_frame.setMaximumWidth(272)
        left_lay = QVBoxLayout(left_frame)
        left_lay.setContentsMargins(12, 12, 12, 12)
        left_lay.setSpacing(8)

        btn_ref = QPushButton()
        btn_ref.setObjectName("ghostBtn")
        btn_ref.setFixedSize(26, 26)
        btn_ref.setToolTip("Refresh takes list")
        self._bind_icon(btn_ref, "refresh", "color.text.secondary", 14)
        btn_ref.clicked.connect(self.refresh_takes)
        left_lay.addWidget(_make_section_heading("Takes", btn_ref))

        self.edit_take_filter = QLineEdit()
        self.edit_take_filter.setFixedHeight(30)
        self.edit_take_filter.setPlaceholderText("Filter takes...")
        self.edit_take_filter.setClearButtonEnabled(True)
        self.edit_take_filter.textChanged.connect(self._apply_take_filter)
        left_lay.addWidget(self.edit_take_filter)

        self.take_list = QListWidget()
        self.take_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.take_list.setIconSize(QSize(56, 34))
        self.take_list.setSpacing(2)
        self.take_list.currentItemChanged.connect(self._on_take_selected)
        left_lay.addWidget(self.take_list, 1)

        left_lay.addWidget(_make_hairline())

        take_btns = QHBoxLayout()
        take_btns.setContentsMargins(0, 0, 0, 0)
        take_btns.setSpacing(6)
        self.btn_demo_take = QPushButton("Demo")
        self.btn_demo_take.setFixedHeight(30)
        self.btn_demo_take.setToolTip("Generate a synthetic demo take")
        self._bind_icon(self.btn_demo_take, "plus", "color.text.secondary", 14)
        self.btn_demo_take.clicked.connect(self._create_demo_take)

        self.btn_solve_all = QPushButton("Solve all")
        self.btn_solve_all.setFixedHeight(30)
        self.btn_solve_all.setToolTip("Batch-solve all unsolved RAW takes on GPU")
        self._bind_icon(self.btn_solve_all, "batch", "color.text.secondary", 14)
        self.btn_solve_all.clicked.connect(self._start_batch_solve)

        self.btn_del_take = QPushButton()
        self.btn_del_take.setObjectName("ghostBtn")
        self.btn_del_take.setFixedSize(30, 30)
        self.btn_del_take.setToolTip("Delete selected take")
        self._bind_icon(self.btn_del_take, "trash", "color.text.secondary", 15)
        self.btn_del_take.clicked.connect(self._delete_selected_take)

        take_btns.addWidget(self.btn_demo_take, 1)
        take_btns.addWidget(self.btn_solve_all, 1)
        take_btns.addWidget(self.btn_del_take)
        left_lay.addLayout(take_btns)
        main_split.addWidget(left_frame)

        # CENTER HERO STAGE: Dominant 3D OpenGL Stage + Collapsible Monitor Strip
        self.center_split = QSplitter(Qt.Vertical)
        self.center_split.setHandleWidth(1)
        self.viewport = Viewport3D(self.tokens)
        self.center_split.addWidget(self.viewport)

        self.mon_split = QSplitter(Qt.Horizontal)
        self.mon_split.setHandleWidth(1)
        self.rgb_monitor = VideoMonitorWidget("RGB 1080p + Pose", self.tokens)
        self.depth_monitor = VideoMonitorWidget("ToF Depth + Mask", self.tokens)
        self.face_monitor = FaceBlendshapeMonitor(self.tokens)
        self.mon_split.addWidget(self.rgb_monitor)
        self.mon_split.addWidget(self.depth_monitor)
        self.mon_split.addWidget(self.face_monitor)
        self.mon_split.setSizes([380, 230, 354])

        self.center_split.addWidget(self.mon_split)
        self.center_split.setSizes([600, 210])
        main_split.addWidget(self.center_split)

        # RIGHT CONTEXTUAL INSPECTOR (Hairline-Divided Single Surface, Zero Cardocalypse)
        right_pane = QFrame()
        right_pane.setObjectName("inspectorPane")
        right_pane.setMinimumWidth(324)
        right_pane.setMaximumWidth(388)
        right_outer = QVBoxLayout(right_pane)
        right_outer.setContentsMargins(0, 0, 0, 0)
        right_outer.setSpacing(0)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.inspector_stack = QStackedWidget()
        self.inspector_stack.setMinimumWidth(0)
        self.inspector_stack.addWidget(self._build_capture_panel())
        self.inspector_stack.addWidget(self._build_review_panel())
        self.inspector_stack.addWidget(self._build_export_panel())
        right_scroll.setWidget(self.inspector_stack)
        right_outer.addWidget(right_scroll)
        main_split.addWidget(right_pane)

        main_split.setSizes([232, 964, 344])
        self.viewport.setFocus()

        # BOTTOM SMPTE TIMELINE DOCK
        timeline_dock = QFrame()
        timeline_dock.setObjectName("timelineDock")
        tl_lay = QVBoxLayout(timeline_dock)
        tl_lay.setContentsMargins(0, 0, 0, 0)
        tl_lay.setSpacing(0)
        self.timeline = TimelineWidget(self.tokens)
        self.timeline.play_toggled.connect(self._on_play_toggled)
        self.timeline.frame_changed.connect(self._on_timeline_seek)
        self.timeline.trim_changed.connect(self._on_trim_changed)
        self.timeline.speed_changed.connect(self._on_speed_changed)
        tl_lay.addWidget(self.timeline)
        root_lay.addWidget(timeline_dock)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage(
            f"Kinect Mocap Studio v{APP_VERSION} ready — press F9 to record or select a take."
        )

    # --- Panel 0: Capture ---
    def _build_capture_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        lay.addWidget(_make_section_heading("Capture take"))

        f = _make_form_layout()
        self.edit_take_name = QLineEdit()
        self.edit_take_name.setFixedHeight(30)
        self.edit_take_name.setPlaceholderText("Auto (e.g. walk_01)")
        f.addRow("Take name", self.edit_take_name)

        self.combo_countdown = _compact_combo(QComboBox())
        self.combo_countdown.addItems(["0 s (Instant)", "3 s (Beep)", "5 s (Walk in)", "10 s"])
        self.combo_countdown.setCurrentIndex(1)
        f.addRow("Countdown", self.combo_countdown)
        lay.addLayout(f)

        self.btn_record = QPushButton("Start recording  [F9]")
        self.btn_record.setObjectName("recordBtn")
        self.btn_record.setFixedHeight(38)
        self.btn_record.setIconSize(QSize(21, 16))
        self.btn_record.clicked.connect(self.toggle_recording)
        lay.addWidget(self.btn_record)

        lay.addSpacing(4)
        lay.addWidget(_make_hairline())
        lay.addSpacing(2)

        lay.addWidget(_make_section_heading("Sensor telemetry"))
        tgrid = QGridLayout()
        tgrid.setContentsMargins(0, 0, 0, 0)
        tgrid.setVerticalSpacing(6)
        tgrid.setHorizontalSpacing(8)
        self.lbl_stat_fps = _add_kv_row(tgrid, 0, "Capture rate", "0.0 fps")
        self.lbl_stat_bodies = _add_kv_row(tgrid, 1, "Tracked bodies", "0")
        self.lbl_stat_floor = _add_kv_row(tgrid, 2, "Floor height", "Pending")
        self.lbl_stat_rec = _add_kv_row(tgrid, 3, "Recorder", "Idle")
        lay.addLayout(tgrid)

        lay.addSpacing(4)
        lay.addWidget(_make_hairline())

        drw_hw = CollapsibleDrawer("Audio, second camera & Live Link", self.tokens, expanded=False)
        self._drawers.append(drw_hw)
        hf = _make_form_layout()

        row_mic = QHBoxLayout()
        row_mic.setSpacing(6)
        self.combo_audio_mic = _compact_combo(QComboBox())
        self.btn_ref_mic = QPushButton()
        self.btn_ref_mic.setObjectName("ghostBtn")
        self.btn_ref_mic.setFixedSize(30, 30)
        self.btn_ref_mic.setToolTip("Refresh audio inputs")
        self._bind_icon(self.btn_ref_mic, "refresh", "color.text.secondary", 14)
        self.btn_ref_mic.clicked.connect(self._populate_audio_mics)
        row_mic.addWidget(self.combo_audio_mic, 1)
        row_mic.addWidget(self.btn_ref_mic)
        hf.addRow("Audio mic", row_mic)
        self._populate_audio_mics()

        row_c2 = QHBoxLayout()
        row_c2.setSpacing(6)
        self.combo_cam2 = _compact_combo(QComboBox())
        self.combo_cam2.addItem("Disabled (Kinect only)", -1)
        self.btn_scan_cam2 = QPushButton("Scan")
        self.btn_scan_cam2.setFixedSize(56, 30)
        self.btn_scan_cam2.clicked.connect(self._scan_secondary_cameras)
        row_c2.addWidget(self.combo_cam2, 1)
        row_c2.addWidget(self.btn_scan_cam2)
        hf.addRow("2nd camera", row_c2)

        self.spin_ll_port = QSpinBox()
        self.spin_ll_port.setFixedHeight(30)
        self.spin_ll_port.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_ll_port.setRange(1024, 65535)
        self.spin_ll_port.setValue(DEFAULT_LIVE_LINK_PORT)
        hf.addRow("UDP port", self.spin_ll_port)

        self.chk_live_ai = QCheckBox("Live RTX whole-body & face preview")
        self.chk_live_ai.toggled.connect(self._on_live_ai_toggled)
        hf.addRow(self.chk_live_ai)
        drw_hw.body_layout.addLayout(hf)
        lay.addWidget(drw_hw)

        lay.addStretch(1)
        return w

    # --- Panel 1: Review, GPU Solve & Instant Polish ---
    def _build_review_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        lay.addWidget(_make_section_heading("GPU AI solver"))

        sf = _make_form_layout()

        self.combo_ai_backend = _compact_combo(QComboBox())
        self.combo_ai_backend.addItem("GVHMR + Kinect v2", AI_BACKEND_GVHMR)
        self.combo_ai_backend.addItem("RTMW3D-x + Kinect v2", AI_BACKEND_RTMW)
        self.combo_ai_backend.addItem("Kinect v2 Native", AI_BACKEND_KINECT)
        self.combo_ai_backend.setCurrentIndex(0)
        sf.addRow("AI engine", self.combo_ai_backend)

        self.combo_target_fps = _compact_combo(QComboBox())
        self.combo_target_fps.addItem("Native take FPS", 0.0)
        self.combo_target_fps.addItem("30 fps (RAGE / GTA)", 30.0)
        self.combo_target_fps.addItem("60 fps (Smooth / slow-mo)", 60.0)
        self.combo_target_fps.setCurrentIndex(1)
        sf.addRow("Output rate", self.combo_target_fps)
        lay.addLayout(sf)

        self.btn_solve = QPushButton("Solve take on GPU")
        self.btn_solve.setObjectName("primaryBtn")
        self.btn_solve.setFixedHeight(38)
        self._bind_icon(self.btn_solve, "solve", "color.text.on-action", 16)
        self.btn_solve.clicked.connect(self._start_solve)
        lay.addWidget(self.btn_solve)

        self.btn_cancel_solve = QPushButton("Cancel solve")
        self.btn_cancel_solve.setFixedHeight(30)
        self.btn_cancel_solve.setVisible(False)
        self.btn_cancel_solve.clicked.connect(self._cancel_solve)
        lay.addWidget(self.btn_cancel_solve)

        self.prog_solve = QProgressBar()
        self.prog_solve.setRange(0, 100)
        self.prog_solve.setVisible(False)
        lay.addWidget(self.prog_solve)

        self.lbl_solve_status = QLabel("Select a take to solve or polish.")
        self.lbl_solve_status.setObjectName("mutedCaption")
        self.lbl_solve_status.setWordWrap(True)
        lay.addWidget(self.lbl_solve_status)

        drw_tune = CollapsibleDrawer("Solver precision & options", self.tokens, expanded=False)
        self._drawers.append(drw_tune)
        tf = _make_form_layout()

        self.combo_preset = _compact_combo(QComboBox())
        self.combo_preset.addItems(["Cinematic Smooth", "Action / Fast Moves", "Raw / Minimal Filter"])
        self.combo_preset.currentTextChanged.connect(self._apply_solver_preset)
        tf.addRow("Preset", self.combo_preset)

        self.slider_depth_w = QSlider(Qt.Horizontal)
        self.slider_depth_w.setRange(0, 100)
        self.slider_depth_w.setValue(75)
        self.lbl_depth_w = QLabel("75%")
        self.lbl_depth_w.setObjectName("monoValue")
        self.lbl_depth_w.setFixedWidth(34)
        self.lbl_depth_w.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider_depth_w.valueChanged.connect(lambda v: self.lbl_depth_w.setText(f"{v}%"))
        row_dw = QHBoxLayout()
        row_dw.setSpacing(8)
        row_dw.addWidget(self.slider_depth_w, 1)
        row_dw.addWidget(self.lbl_depth_w)
        tf.addRow("Depth fusion", row_dw)

        self.spin_smooth = QSpinBox()
        self.spin_smooth.setFixedHeight(30)
        self.spin_smooth.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_smooth.setRange(1, 17)
        self.spin_smooth.setSingleStep(2)
        self.spin_smooth.setValue(9)
        tf.addRow("Smoothing", self.spin_smooth)

        self.spin_foot_spd = QDoubleSpinBox()
        self.spin_foot_spd.setFixedHeight(30)
        self.spin_foot_spd.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.spin_foot_spd.setRange(0.05, 1.0)
        self.spin_foot_spd.setSingleStep(0.05)
        self.spin_foot_spd.setValue(0.32)
        self.spin_foot_spd.setSuffix(" m/s")
        tf.addRow("Foot threshold", self.spin_foot_spd)

        self.chk_highres_hands = QCheckBox("1080p dual-scale 3D hand AI")
        self.chk_highres_hands.setChecked(True)
        self.chk_fingers = QCheckBox("30 articulated finger bones")
        self.chk_fingers.setChecked(True)
        self.chk_face = QCheckBox("52 ARKit facial blendshapes")
        self.chk_face.setChecked(True)
        self.chk_leg_depth = QCheckBox("Full-body Kinect leg depth")
        self.chk_leg_depth.setChecked(True)
        self.chk_footlock = QCheckBox("Zero-penetration foot lock IK")
        self.chk_footlock.setChecked(True)
        self.chk_ground_snap = QCheckBox("Hard floor clearance (Y >= 0)")
        self.chk_ground_snap.setChecked(True)
        self.chk_trim_only = QCheckBox("Solve trim range only")
        self.chk_trim_only.setChecked(False)

        for chk in (
            self.chk_highres_hands,
            self.chk_fingers,
            self.chk_face,
            self.chk_leg_depth,
            self.chk_footlock,
            self.chk_ground_snap,
            self.chk_trim_only,
        ):
            tf.addRow(chk)
        drw_tune.body_layout.addLayout(tf)
        lay.addWidget(drw_tune)

        lay.addSpacing(2)
        lay.addWidget(_make_hairline())
        lay.addSpacing(2)

        # Take Health Diagnostics (Full untruncated bone names in clean 2-col table)
        self.lbl_health_grade = QLabel("Unsolved")
        self.lbl_health_grade.setObjectName("statusNeutral")
        self.lbl_health_grade.setFixedHeight(22)
        self.lbl_health_grade.setAlignment(Qt.AlignCenter)
        lay.addWidget(_make_section_heading("Take health", self.lbl_health_grade))

        hg = QGridLayout()
        hg.setContentsMargins(0, 0, 0, 0)
        hg.setVerticalSpacing(6)
        hg.setHorizontalSpacing(8)
        self.lbl_m_floor = _add_kv_row(hg, 0, "Floor clearance", "—")
        self.lbl_m_slide = _add_kv_row(hg, 1, "Planted slide", "—")
        self.lbl_m_step = _add_kv_row(hg, 2, "Peak step", "—")
        self.lbl_m_cov = _add_kv_row(hg, 3, "Face / hand", "—")
        lay.addLayout(hg)

        lay.addSpacing(2)
        lay.addWidget(_make_hairline())
        lay.addSpacing(2)

        # Instant CPU Polish Tools (<0.5s) — Left-aligned for clean vertical icon columns!
        cpu_tag = QLabel("< 0.5s CPU")
        cpu_tag.setObjectName("mutedCaption")
        lay.addWidget(_make_section_heading("Instant polish", cpu_tag))

        pg = QGridLayout()
        pg.setContentsMargins(0, 0, 0, 0)
        pg.setSpacing(6)
        polish_specs = [
            (0, 0, "floor", "Fix floor & skate", "Zero-penetration floor, ankle leveling & anti-snap leg IK", self._polish_floor_feet),
            (0, 1, "loop", "Seamless loop", "Find best pose pair & SLERP cross-fade Trim In to Out", self._polish_seamless_loop),
            (1, 0, "mirror", "Mirror L / R", "Anatomically flip 52-bone & face take left to right", self._polish_mirror),
            (1, 1, "center", "Center root +Z", "Recenter root at origin (0, 0) facing +Z", self._polish_recenter),
            (2, 0, "mic", "Audio lip-sync", "Fill occluded face frames with jaw motion from audio.wav", self._polish_audio_lipsync),
            (2, 1, "undo", "Restore solve", "Undo polish edits and restore original GPU solve", self._polish_restore_orig),
        ]
        self._polish_buttons: List[QPushButton] = []
        for r, c, ic_name, label, tip, fn in polish_specs:
            b = QPushButton(_escape_qt_amp(label))
            b.setObjectName("polishBtn")
            b.setProperty("alignLeft", True)
            b.setFixedHeight(32)
            b.setToolTip(tip)
            self._bind_icon(b, ic_name, "color.text.secondary", 15)
            b.clicked.connect(fn)
            pg.addWidget(b, r, c)
            self._polish_buttons.append(b)
        lay.addLayout(pg)

        lay.addStretch(1)
        return w

    # --- Panel 2: Export & Blender 5.3 ---
    def _build_export_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        lay.addWidget(_make_section_heading("Active take"))
        eg_top = QGridLayout()
        eg_top.setContentsMargins(0, 0, 0, 0)
        eg_top.setVerticalSpacing(6)
        eg_top.setHorizontalSpacing(8)
        self.lbl_export_take = _add_kv_row(eg_top, 0, "Take", "No take loaded")
        self.lbl_export_range = _add_kv_row(eg_top, 1, "Trim range", "—")
        lay.addLayout(eg_top)

        self.btn_open_blender = QPushButton("Open in Blender 5.3")
        self.btn_open_blender.setObjectName("primaryBtn")
        self.btn_open_blender.setFixedHeight(38)
        self._bind_icon(self.btn_open_blender, "blender", "color.text.on-action", 16)
        self.btn_open_blender.clicked.connect(self._export_and_open_blender)
        lay.addWidget(self.btn_open_blender)

        lay.addSpacing(4)
        lay.addWidget(_make_hairline())
        lay.addSpacing(2)

        lay.addWidget(_make_section_heading("Export formats"))
        eg = QGridLayout()
        eg.setContentsMargins(0, 0, 0, 0)
        eg.setSpacing(6)
        self.btn_exp_bvh = QPushButton("Export .BVH")
        self.btn_exp_bvh.setFixedHeight(32)
        self.btn_exp_bvh.clicked.connect(self._export_bvh_dialog)
        self.btn_exp_json = QPushButton("Export .mocap.json")
        self.btn_exp_json.setFixedHeight(32)
        self.btn_exp_json.clicked.connect(self._export_json_dialog)
        self.btn_exp_fbx = QPushButton("Export RAGE .FBX")
        self.btn_exp_fbx.setFixedHeight(32)
        self.btn_exp_fbx.setToolTip("Export animated 52-bone .FBX via headless Blender 5.3")
        self.btn_exp_fbx.clicked.connect(lambda: self._export_headless_blender("fbx"))
        self.btn_exp_glb = QPushButton("Export 3D .GLB")
        self.btn_exp_glb.setFixedHeight(32)
        self.btn_exp_glb.setToolTip("Export animated glTF 2.0 (.glb) via headless Blender 5.3")
        self.btn_exp_glb.clicked.connect(lambda: self._export_headless_blender("glb"))
        eg.addWidget(self.btn_exp_bvh, 0, 0)
        eg.addWidget(self.btn_exp_json, 0, 1)
        eg.addWidget(self.btn_exp_fbx, 1, 0)
        eg.addWidget(self.btn_exp_glb, 1, 1)
        lay.addLayout(eg)

        self.btn_render_mp4 = QPushButton("Render side-by-side preview .MP4")
        self.btn_render_mp4.setFixedHeight(32)
        self._bind_icon(self.btn_render_mp4, "film", "color.text.secondary", 15)
        self.btn_render_mp4.clicked.connect(self._export_preview_mp4)
        lay.addWidget(self.btn_render_mp4)

        self.prog_export = QProgressBar()
        self.prog_export.setRange(0, 100)
        self.prog_export.setVisible(False)
        lay.addWidget(self.prog_export)

        lay.addSpacing(4)
        lay.addWidget(_make_hairline())

        drw_exp = CollapsibleDrawer("Export & Blender 5.3 settings", self.tokens, expanded=False)
        self._drawers.append(drw_exp)
        ef = _make_form_layout()
        self.chk_exp_fingers = QCheckBox("Include 30 finger bones")
        self.chk_exp_fingers.setChecked(True)
        self.chk_exp_face = QCheckBox("Include 52 ARKit face blendshapes")
        self.chk_exp_face.setChecked(True)
        self.combo_bvh_scale = _compact_combo(QComboBox())
        self.combo_bvh_scale.addItems(["Meters (1.0 — Blender)", "Centimeters (100.0 — Maya / MoBu)"])
        ef.addRow(self.chk_exp_fingers)
        ef.addRow(self.chk_exp_face)
        ef.addRow("BVH units", self.combo_bvh_scale)

        bl_exe = find_blender_executable()
        bl_lbl = QLabel(f"Detected ({bl_exe.parent.name})" if bl_exe else "Blender not detected")
        bl_lbl.setObjectName("textOk" if bl_exe else "textWarn")
        ef.addRow("Blender", bl_lbl)
        drw_exp.body_layout.addLayout(ef)

        self.btn_install_addon = QPushButton("Install permanent Blender 5.3 add-on")
        self.btn_install_addon.setFixedHeight(32)
        self.btn_install_addon.clicked.connect(self._install_blender_addon)
        drw_exp.body_layout.addWidget(self.btn_install_addon)
        lay.addWidget(drw_exp)

        lay.addStretch(1)
        return w

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("F9"), self, activated=self.toggle_recording)
        QShortcut(QKeySequence("Space"), self, activated=self._on_space_key)
        QShortcut(QKeySequence("Left"), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence("Right"), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence("I"), self, activated=lambda: self.timeline.btn_in.click())
        QShortcut(QKeySequence("O"), self, activated=lambda: self.timeline.btn_out.click())
        QShortcut(QKeySequence("M"), self, activated=lambda: self.btn_monitors.toggle())
        QShortcut(QKeySequence("1"), self, activated=lambda: self.set_mode("live"))
        QShortcut(QKeySequence("2"), self, activated=lambda: self.set_mode("review"))
        QShortcut(QKeySequence("3"), self, activated=lambda: self.set_mode("export"))

    # -----------------------------------------------------------------------
    # Mode, Layers, Monitors & Live Link
    # -----------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        self._mode = mode
        is_live = mode == "live"
        self.btn_mode_live.setChecked(mode == "live")
        self.btn_mode_review.setChecked(mode == "review")
        self.btn_mode_export.setChecked(mode == "export")
        self._refresh_dynamic_icons()
        self.capture_thread.set_paused(not is_live)

        idx_map = {"live": 0, "review": 1, "export": 2}
        self.inspector_stack.setCurrentIndex(idx_map.get(mode, 1))
        if is_live:
            self._set_playing(False)
            self.viewport.set_hud("CAPTURE", "Kinect v2 live feed")
        elif self._active_reader is not None:
            self._render_review_frame(self._playback_frame)
        else:
            self.viewport.set_hud(mode.upper(), "Select a take from the Takes rail")

    def _toggle_monitors(self, visible: bool) -> None:
        self.mon_split.setVisible(visible)
        if hasattr(self, "act_menu_monitors"):
            self.act_menu_monitors.blockSignals(True)
            self.act_menu_monitors.setChecked(visible)
            self.act_menu_monitors.blockSignals(False)

    def _on_display_toggles(self) -> None:
        self.viewport.show_mannequin = self.act_mannequin.isChecked()
        self.viewport.show_solved_skeleton = self.act_show_solved.isChecked()
        self.viewport.show_kinect_skeleton = self.act_show_kinect.isChecked()
        self.viewport.show_point_cloud = self.act_pc.isChecked()
        self.viewport.show_grid = self.act_grid.isChecked()
        self.viewport.show_sensor_frustum = self.act_grid.isChecked()
        self.capture_thread.want_point_cloud = self.act_pc.isChecked()
        self.capture_thread.fg_only_pc = self.act_pc_fg.isChecked()
        if self._mode != "live" and self._active_reader is not None:
            self._render_review_frame(self._playback_frame)
        else:
            self.viewport.update()

    def _on_live_link_toggled(self, checked: bool) -> None:
        port = int(self.spin_ll_port.value()) if hasattr(self, "spin_ll_port") else DEFAULT_LIVE_LINK_PORT
        self.live_link.set_enabled(checked, port=port)
        self.btn_live_link.setText(f"Live :{port}" if checked else "Live Link")
        self._refresh_dynamic_icons()
        if checked:
            self.status.showMessage(f"Streaming real-time mocap to Blender 5.3 on UDP 127.0.0.1:{port}.")
        else:
            self.status.showMessage("Blender Live Link stopped.")

    def _on_live_ai_toggled(self, checked: bool) -> None:
        self.live_ai_worker.set_enabled(checked)
        if checked:
            self.status.showMessage("Warming up live RTX GPU whole-body & face preview...")
        else:
            self._last_live_ai = None

    def _populate_audio_mics(self) -> None:
        self.combo_audio_mic.clear()
        self.combo_audio_mic.addItem("None (video only)", None)
        for dev_id, name in list_audio_input_devices():
            self.combo_audio_mic.addItem(name, dev_id)
        if self.combo_audio_mic.count() > 1:
            self.combo_audio_mic.setCurrentIndex(1)

    def _scan_secondary_cameras(self) -> None:
        self.combo_cam2.clear()
        self.combo_cam2.addItem("Disabled (Kinect only)", -1)
        cams = list_secondary_cameras(max_index=5)
        for idx, label in cams:
            self.combo_cam2.addItem(label, idx)
        self.status.showMessage(
            f"Found {len(cams)} secondary camera(s)." if cams else "No extra USB or phone cameras detected."
        )

    def _check_updates_dialog(self) -> None:
        self.status.showMessage("Checking GitHub for updates...")
        avail, latest, url_or_err = check_for_updates()
        if url_or_err.startswith("Could not check"):
            QMessageBox.warning(self, "Update Check", url_or_err)
        elif avail:
            ans = QMessageBox.question(
                self,
                "Update Available",
                f"A new version of Kinect Mocap Studio is available.\n\n"
                f"Installed: v{APP_VERSION}\nLatest: v{latest}\n\nOpen the GitHub Releases page?",
            )
            if ans == QMessageBox.Yes:
                import webbrowser
                webbrowser.open(url_or_err)
        else:
            QMessageBox.information(
                self,
                "Up to Date",
                f"You are running the latest version (v{APP_VERSION}).\n\n{RELEASES_WEB_URL}",
            )

    def _reconnect_kinect(self) -> None:
        self.lbl_sensor_badge.setText("Kinect: Reconnecting")
        _set_obj_name(self.lbl_sensor_badge, "statusWarn")
        self.capture_thread.request_reconnect()

    def _on_sensor_status(self, available: bool, message: str) -> None:
        self.lbl_sensor_badge.setText("Kinect: Online" if available else "Kinect: Offline")
        _set_obj_name(self.lbl_sensor_badge, "statusOk" if available else "statusDanger")
        self.status.showMessage(message)

    # -----------------------------------------------------------------------
    # Live Kinect Frame Handling + Live Link UDP Streaming
    # -----------------------------------------------------------------------
    def _on_live_frame(self, frame: KinectFrame, pc_xyz, pc_rgb, depth_table) -> None:
        if self._mode != "live":
            return

        now = time.perf_counter()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t < 1.5]
        fps = (
            len(self._fps_times) / max(0.01, (self._fps_times[-1] - self._fps_times[0]))
            if len(self._fps_times) > 2
            else 0.0
        )

        if frame.floor_plane is not None:
            self._last_floor = frame.floor_plane
        R_c2w, fw_m = compute_floor_transform(self._last_floor)
        self.viewport.set_sensor_height(fw_m)

        primary = select_primary_body(frame.bodies)
        origin_xz = np.array([0.0, -2.35], dtype=np.float64)
        k_2d, k_state = None, None

        if primary is not None:
            k_2d = primary.joints_color_2d
            k_state = primary.joints_state
            k_world = cam_to_world(primary.joints_3d.astype(np.float64), R_c2w, fw_m, origin_xz)
            k_world = self._live_filter.filter(k_world)
            self.viewport.set_kinect_skeleton(k_world, k_state)

            if self.live_link.is_enabled and not self.chk_live_ai.isChecked():
                pseudo = kinect_25_to_pseudo_133(k_world)
                spine_w = k_world[[0, 1, 20, 2, 3]] if np.all(k_state[[0, 1, 20, 2, 3]] > 0) else None
                rpos, W = _solve_frame_52_world_rotations(pseudo, enable_fingers=False, spine_pts=spine_w)
                lq = np.zeros((len(STUDIO_BONES), 4), dtype=np.float64)
                for b in range(len(STUDIO_BONES)):
                    pi = PARENT_INDICES[b]
                    Rl = W[b] if pi < 0 else (W[pi].T @ W[b])
                    lq[b] = Rotation.from_matrix(Rl).as_quat()
                self.live_link.send_pose(rpos, lq, include_fingers=False)
        else:
            self.viewport.set_kinect_skeleton(None, None)

        if pc_xyz is not None and len(pc_xyz) > 0:
            pc_w = cam_to_world(pc_xyz.astype(np.float64), R_c2w, fw_m, origin_xz)
            self.viewport.set_point_cloud(pc_w, pc_rgb)
        else:
            self.viewport.set_point_cloud(None, None)

        if self.chk_live_ai.isChecked():
            self.live_ai_worker.submit(frame)

        if self.mon_split.isVisible():
            wb2, wbsc = None, None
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
                show_kinect=True,
                show_ai=self.chk_live_ai.isChecked(),
            )
            self.depth_monitor.set_depth_frame(frame.depth, frame.body_index)

        low_light = (len(self._fps_times) >= 10) and (1.0 < fps < 26.0)
        warn_txt = f"Low light ({fps:.0f} fps) — add room lighting for 30 fps" if low_light else ""
        if self.live_link.is_enabled and not warn_txt:
            warn_txt = f"Live Link streaming to Blender (UDP :{self.live_link.port})"

        if low_light:
            self.lbl_stat_fps.setText(f"{fps:.1f} fps (low light)")
            _set_obj_name(self.lbl_stat_fps, "monoWarn")
        else:
            self.lbl_stat_fps.setText(f"{fps:.1f} fps")
            _set_obj_name(self.lbl_stat_fps, "monoValue")
        self.lbl_stat_bodies.setText(f"{len(frame.bodies)}")
        if self._last_floor is not None:
            self.lbl_stat_floor.setText(f"{fw_m:.2f} m")

        if self.recorder.is_recording:
            el, fc, dr = self.recorder.elapsed_sec, self.recorder.frame_count, self.recorder.dropped_frames
            self.lbl_stat_rec.setText(f"REC {el:.1f}s ({fc}f)")
            self.viewport.set_hud(
                "CAPTURE",
                f"{fps:.1f} fps  ·  {len(frame.bodies)} body  ·  Floor {fw_m:.2f} m  ·  Drop {dr}",
                recording=True,
                rec_text=f"REC  {el:05.1f}s  ({fc}f)",
                warning=warn_txt,
            )
        else:
            self.lbl_stat_rec.setText("Idle")
            cd_txt = str(self._countdown_remaining) if self._countdown_remaining > 0 else ""
            self.viewport.set_hud(
                "CAPTURE",
                f"{fps:.1f} fps  ·  {len(frame.bodies)} body  ·  Floor {fw_m:.2f} m",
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
            wb2_raw = ai_res.wb_2d[:23].copy()
            wb2_raw[:, 0] = (COLOR_W - 1.0) - wb2_raw[:, 0]
            tof_xyz, tof_flag = self.kinect.sample_3d_from_color_uv(wb2_raw, target_body_slot=slot, patch_radius=10)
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
                spine_w = cam_to_world(
                    k3[[0, 1, 20, 2, 3]].astype(np.float64),
                    R_c2w,
                    fw_m,
                    np.array([0.0, -2.35], dtype=np.float64),
                )
            rpos, W = _solve_frame_52_world_rotations(
                p_w, enable_fingers=True, wb_scores=ai_res.wb_scores, spine_pts=spine_w
            )
            lq = np.zeros((1, len(STUDIO_BONES), 4), dtype=np.float64)
            for b in range(len(STUDIO_BONES)):
                pi = PARENT_INDICES[b]
                Rl = W[b] if pi < 0 else (W[pi].T @ W[b])
                lq[0, b] = Rotation.from_matrix(Rl).as_quat()
            bl = np.array([b.default_length for b in STUDIO_BONES], dtype=np.float64)
            bo = np.array([b.rest_offset for b in STUDIO_BONES], dtype=np.float64)
            heads, tails = reconstruct_fk(rpos[None, :], lq, bo, bl)
            self.viewport.set_solved_pose(heads[0], tails[0], None, local_quats=lq[0])
            if self.live_link.is_enabled:
                self.live_link.send_pose(rpos, lq[0], ai_res.face_blendshapes if ai_res.face_valid else None)

    # -----------------------------------------------------------------------
    # Recording & Countdown
    # -----------------------------------------------------------------------
    def _on_space_key(self) -> None:
        if self._mode != "live":
            self.timeline.toggle_play()
        else:
            self.toggle_recording()

    def toggle_recording(self) -> None:
        if self._countdown_timer.isActive():
            self._countdown_timer.stop()
            self._countdown_remaining = 0
            self.btn_record.setText("Start recording  [F9]")
            self._refresh_dynamic_icons()
            self.viewport.set_hud("CAPTURE", countdown="")
            return
        if self.recorder.is_recording:
            self._stop_recording()
            return
        if not self.kinect.is_available():
            QMessageBox.warning(
                self,
                "Kinect v2 Not Connected",
                "Kinect v2 is not streaming right now.\n\n"
                "Connect the Kinect v2 USB 3.0 + power adapter and click Reconnect, "
                "or click Demo to generate a synthetic test take.",
            )
            return

        self.set_mode("live")
        secs = [0, 3, 5, 10][self.combo_countdown.currentIndex()]
        if secs <= 0:
            self._begin_recording_now()
        else:
            self._countdown_remaining = secs
            self.btn_record.setText(f"Cancel countdown ({secs}s)")
            self.viewport.set_hud("CAPTURE", countdown=str(secs))
            _beep(880, 110)
            self._countdown_timer.start(1000)

    def _on_countdown_tick(self) -> None:
        self._countdown_remaining -= 1
        if self._countdown_remaining <= 0:
            self._countdown_timer.stop()
            self._begin_recording_now()
        else:
            self.btn_record.setText(f"Cancel countdown ({self._countdown_remaining}s)")
            self.viewport.set_hud("CAPTURE", countdown=str(self._countdown_remaining))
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
        self.btn_record.setText("Stop recording  [F9]")
        self.btn_record.setProperty("recording", True)
        self.btn_record.style().polish(self.btn_record)
        self._refresh_dynamic_icons()
        self.status.showMessage("Recording raw 1080p RGB, 16-bit depth, and skeleton stream...")

    def _stop_recording(self) -> None:
        take_dir = self.recorder.stop()
        _beep(660, 220)
        self.btn_record.setText("Start recording  [F9]")
        self.btn_record.setProperty("recording", False)
        self.btn_record.style().polish(self.btn_record)
        self._refresh_dynamic_icons()
        self.refresh_takes(select_path=take_dir)
        if take_dir is not None and (take_dir / "meta.json").exists():
            self.status.showMessage(f"Saved take {take_dir.name} — ready to solve on GPU.")
            self.set_mode("review")

    # -----------------------------------------------------------------------
    # Take Library, Health Metrics & Review Playback
    # -----------------------------------------------------------------------
    def refresh_takes(self, select_path: Optional[Path] = None) -> None:
        self._all_takes = list_takes(self.takes_root)
        self._render_take_list(select_path=select_path)

    def _apply_take_filter(self, _text: str) -> None:
        self._render_take_list(select_path=self._current_take_path)

    def _render_take_list(self, select_path: Optional[Path] = None) -> None:
        q = self.edit_take_filter.text().strip().lower() if hasattr(self, "edit_take_filter") else ""
        self.take_list.blockSignals(True)
        self.take_list.clear()
        target_row = -1
        visible_takes = [t for t in self._all_takes if (not q or q in t.name.lower())]
        for i, t in enumerate(visible_takes):
            state_lbl = "Solved" if t.solved else "Raw"
            extras = []
            if (t.path / "audio.wav").exists():
                extras.append("Audio")
            if (t.path / "cam2.avi").exists():
                extras.append("2-Cam")
            extra_str = (" · " + " · ".join(extras)) if extras else ""
            # Clean 2-line elided row that NEVER clips horizontally inside the 236px Take rail!
            line1 = _elide_text(t.name, max_chars=18)
            line2 = f"{t.duration_sec:.1f}s · {t.fps:.0f}fps · {state_lbl}"
            item = QListWidgetItem(f"{line1}\n{line2}")
            item.setToolTip(
                f"{t.name}\n{t.duration_sec:.1f}s ({t.frame_count} frames @ {t.fps:.1f} fps) · {state_lbl}{extra_str}"
            )
            item.setData(Qt.UserRole, str(t.path))
            if t.thumbnail_path and t.thumbnail_path.exists():
                pm = QPixmap(str(t.thumbnail_path)).scaled(
                    56, 34, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
                )
                if pm.width() > 56 or pm.height() > 34:
                    x0 = max(0, (pm.width() - 56) // 2)
                    y0 = max(0, (pm.height() - 34) // 2)
                    pm = pm.copy(x0, y0, min(56, pm.width()), min(34, pm.height()))
                item.setIcon(QIcon(pm))
            self.take_list.addItem(item)
            if select_path is not None and t.path.resolve() == Path(select_path).resolve():
                target_row = i
        self.take_list.blockSignals(False)
        if target_row >= 0:
            self.take_list.setCurrentRow(target_row)
            self._load_take(Path(visible_takes[target_row].path))

    def _on_take_selected(self, cur: Optional[QListWidgetItem], _prev) -> None:
        if cur is None:
            return
        self._load_take(Path(cur.data(Qt.UserRole)))
        if self._mode == "live":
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
            reader.frame_count, reader.fps, t_in, t_out, fc, audio_waveform=reader.waveform_envelope
        )
        self._playback_frame = t_in
        state_lbl = "Solved" if reader.solved is not None else "Raw"
        self.lbl_export_take.setText(f"{_elide_text(take_dir.name, 20)} ({state_lbl})")
        self.lbl_export_take.setToolTip(f"{take_dir.name} [{state_lbl}]")
        self._update_export_range_label(t_in, t_out)

        _set_obj_name(self.lbl_solve_status, "mutedCaption")
        self.lbl_solve_status.setText(
            f"Loaded {take_dir.name} ({reader.frame_count}f @ {reader.fps:.1f} fps). "
            + ("Ready to polish or export." if reader.solved is not None else "Click Solve take on GPU to process.")
        )
        self._refresh_health_panel()
        self._render_review_frame(self._playback_frame)

    def _refresh_health_panel(self) -> None:
        r = self._active_reader
        has_solved = r is not None and r.solved is not None
        for b in self._polish_buttons:
            b.setEnabled(has_solved)
        if not has_solved:
            self.lbl_health_grade.setText("Unsolved")
            _set_obj_name(self.lbl_health_grade, "statusNeutral")
            for lbl in (self.lbl_m_floor, self.lbl_m_slide, self.lbl_m_step, self.lbl_m_cov):
                lbl.setText("—")
            return

        rep = analyze_take_health(r.solved)
        grade_disp = rep.grade.title()
        self.lbl_health_grade.setText(grade_disp)
        obj_name = "statusOk" if rep.grade in ("EXCELLENT", "GOOD") else "statusWarn"
        _set_obj_name(self.lbl_health_grade, obj_name)

        self.lbl_m_floor.setText(f"{rep.floor_min_cm:+.1f} cm")
        self.lbl_m_slide.setText(f"{rep.planted_slide_p95:.2f} m/s")
        self.lbl_m_step.setText(f"{rep.max_body_step_deg:.1f}° · {rep.worst_bone}")
        self.lbl_m_cov.setText(f"{rep.face_cov_pct:.0f}% / {rep.hand_cov_pct:.0f}%")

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

        first_valid = int(np.argmax(np.any(kd["kinect_joints_state"] > 0, axis=1)))
        if np.any(kd["kinect_joints_state"][first_valid] > 0):
            sb0 = cam_to_world(
                kd["kinect_joints_3d"][first_valid, 0:1].astype(np.float64), R_c2w, fw_m, np.zeros(2)
            )[0]
            origin_xz = np.array([sb0[0], sb0[2]], dtype=np.float64)
        else:
            origin_xz = np.zeros(2, dtype=np.float64)

        k_state = kd["kinect_joints_state"][idx]
        if np.any(k_state > 0):
            k_w = cam_to_world(kd["kinect_joints_3d"][idx].astype(np.float64), R_c2w, fw_m, origin_xz)
            self.viewport.set_kinect_skeleton(k_w, k_state)
        else:
            self.viewport.set_kinect_skeleton(None, None)

        if self.act_pc.isChecked() and r.calibration is not None:
            pc_xyz, pc_rgb = r.compute_point_cloud(idx, stride=4, foreground_only=self.act_pc_fg.isChecked())
            if len(pc_xyz) > 0:
                pc_w = cam_to_world(pc_xyz.astype(np.float64), R_c2w, fw_m, origin_xz)
                self.viewport.set_point_cloud(pc_w, pc_rgb)
            else:
                self.viewport.set_point_cloud(None, None)
        else:
            self.viewport.set_point_cloud(None, None)

        wb2, wbsc = None, None
        warn = f"Live Link streaming to Blender (:{self.live_link.port})" if self.live_link.is_enabled else ""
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
            if self.live_link.is_enabled:
                fbs = s["face_blendshapes"][s_idx] if "face_blendshapes" in s else None
                self.live_link.send_pose(s["root_positions"][s_idx], s["local_quats"][s_idx], fbs)

            wb2 = s["wb_2d"][s_idx] if "wb_2d" in s else None
            wbsc = s["wb_scores"][s_idx] if "wb_scores" in s else None
            if self.mon_split.isVisible():
                if "face_blendshapes" in s and "face_valid" in s:
                    self.face_monitor.set_blendshapes(
                        s["face_blendshapes"][s_idx], bool(np.any(s["face_valid"]))
                    )
                else:
                    self.face_monitor.set_blendshapes(None, False)
            self.viewport.set_hud(
                "REVIEW · SOLVED",
                f"{r.take_dir.name}  ·  F{idx:04d}/{r.frame_count - 1:04d}  ·  52 bones @ {s_fps:.0f} fps",
                warning=warn,
            )
        else:
            self.viewport.set_solved_pose(None, None, None)
            if self.mon_split.isVisible():
                self.face_monitor.set_blendshapes(None, False)
            self.viewport.set_hud(
                "REVIEW · RAW",
                f"{r.take_dir.name}  ·  F{idx:04d}/{r.frame_count - 1:04d}  ·  Unsolved",
                warning=warn,
            )

        if self.mon_split.isVisible():
            rgb = r.read_rgb(idx)
            if rgb is not None:
                self.rgb_monitor.set_rgb_with_overlay(
                    rgb,
                    kinect_2d=kd["kinect_joints_color_2d"][idx],
                    kinect_state=k_state,
                    wb_2d=wb2,
                    wb_scores=wbsc,
                    show_kinect=self.act_show_kinect.isChecked(),
                    show_ai=self.act_show_solved.isChecked() and wb2 is not None,
                )
            depth, bidx = r.read_depth_and_mask(idx)
            self.depth_monitor.set_depth_frame(depth, bidx)

    # -----------------------------------------------------------------------
    # Instant CPU Polish Tools (<0.5s, Non-Destructive with Auto-Backup)
    # -----------------------------------------------------------------------
    def _ensure_polish_backup(self, take_dir: Path) -> None:
        orig = take_dir / "solved_orig.npz"
        cur = take_dir / "solved.npz"
        if cur.exists() and not orig.exists():
            shutil.copy2(cur, orig)

    def _commit_polished(self, new_solved: Dict[str, np.ndarray], msg: str) -> None:
        r = self._active_reader
        if r is None:
            return
        self._ensure_polish_backup(r.take_dir)
        np.savez_compressed(r.take_dir / "solved.npz", **new_solved)
        r.reload_solved()
        self.timeline.track.set_foot_contacts(r.solved["foot_contacts"] if "foot_contacts" in r.solved else None)
        self._refresh_health_panel()
        self._render_review_frame(self._playback_frame)
        self.status.showMessage(msg)

    def _polish_floor_feet(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        polished = polish_floor_and_feet(r.solved, smoothing_window=5, enable_foot_lock=True, ground_snap=True)
        self._commit_polished(polished, "Applied floor clearance, ankle leveling, and anti-snap leg IK.")

    def _polish_mirror(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        mirrored = mirror_solved_take(r.solved)
        self._commit_polished(mirrored, "Mirrored 52-bone skeleton and 52 ARKit face channels left to right.")

    def _polish_recenter(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        ref = self.timeline.track.trim_in
        if "source_frame_map" in r.solved and len(r.solved["source_frame_map"]) > 0:
            fmap = r.solved["source_frame_map"]
            ref = int(fmap[min(ref, len(fmap) - 1)])
        centered = recenter_root_and_facing(r.solved, ref_frame=ref)
        self._commit_polished(centered, "Recentered root trajectory at (0, 0) facing +Z.")

    def _polish_seamless_loop(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        t_in = self.timeline.track.trim_in
        t_out = self.timeline.track.trim_out
        if "source_frame_map" in r.solved and len(r.solved["source_frame_map"]) > 0:
            fmap = r.solved["source_frame_map"]
            s0 = int(fmap[min(t_in, len(fmap) - 1)])
            s1 = int(fmap[min(t_out, len(fmap) - 1)])
        else:
            s0, s1 = t_in, t_out
        looped, (u0, u1) = make_seamless_loop(
            r.solved, trim_in=s0, trim_out=s1, blend_frames=12, auto_find_best_pair=True
        )
        self._commit_polished(looped, f"Built seamless loop across solved frames {u0} to {u1}.")

    def _polish_audio_lipsync(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        if r.audio_path is None or not r.audio_path.exists():
            QMessageBox.information(
                self, "No Audio Track", "This take has no recorded audio.wav to drive lip-sync."
            )
            return
        filled_s, n_filled = fill_audio_lipsync_gaps(r.solved, r.audio_path)
        self._commit_polished(filled_s, f"Audio lip-sync filled {n_filled} occluded face frames from audio.wav.")

    def _polish_restore_orig(self) -> None:
        r = self._active_reader
        if r is None:
            return
        orig = r.take_dir / "solved_orig.npz"
        if not orig.exists():
            QMessageBox.information(
                self, "Restore Original", "No polish edits have been applied to this take yet."
            )
            return
        shutil.copy2(orig, r.take_dir / "solved.npz")
        r.reload_solved()
        self.timeline.track.set_foot_contacts(
            r.solved["foot_contacts"] if r.solved and "foot_contacts" in r.solved else None
        )
        self._refresh_health_panel()
        self._render_review_frame(self._playback_frame)
        self.status.showMessage("Restored original GPU solve.")

    # -----------------------------------------------------------------------
    # Playback & Timeline
    # -----------------------------------------------------------------------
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
        t_in, t_out = self.timeline.track.trim_in, self.timeline.track.trim_out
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
        if self._mode == "live" or self._active_reader is None:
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
        self.lbl_export_range.setText(f"{t_in}–{t_out} ({n}f · {n / fps:.2f}s)")

    def _delete_selected_take(self) -> None:
        item = self.take_list.currentItem()
        if item is None:
            return
        p = Path(item.data(Qt.UserRole))
        if QMessageBox.question(self, "Delete Take", f"Permanently delete take '{p.name}'?") != QMessageBox.Yes:
            return
        if self._active_reader is not None and self._active_reader.take_dir.resolve() == p.resolve():
            self._set_playing(False)
            self._active_reader.close()
            self._active_reader = None
            self._current_take_path = None
        shutil.rmtree(p, ignore_errors=True)
        self.refresh_takes()

    # -----------------------------------------------------------------------
    # GPU Offline Solver & Batch Queue
    # -----------------------------------------------------------------------
    def _apply_solver_preset(self, name: str) -> None:
        s = SolverSettings.from_preset(name)
        self.slider_depth_w.setValue(int(round(s.depth_fusion_weight * 100)))
        self.spin_smooth.setValue(s.smoothing_window)
        self.spin_foot_spd.setValue(s.foot_speed_thresh)
        self.chk_footlock.setChecked(s.enable_foot_lock)

    def _gather_solver_settings(self) -> SolverSettings:
        backend = str(self.combo_ai_backend.currentData() or AI_BACKEND_GVHMR)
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
            target_fps=float(self.combo_target_fps.currentData() or 0.0),
            solve_trim_only=self.chk_trim_only.isChecked(),
        )

    def _start_solve(self) -> None:
        if self._current_take_path is None:
            QMessageBox.information(self, "No Take Selected", "Select a recorded take from the Takes list first.")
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
        _set_obj_name(self.lbl_solve_status, "mutedCaption")
        self.lbl_solve_status.setText("Starting RTX GPU hybrid AI + Kinect solver...")

        th = SolveThread(self._current_take_path, self.ai_engine, settings)
        th.progress.connect(self._on_solve_progress)
        th.finished_ok.connect(self._on_solve_done)
        th.failed.connect(self._on_solve_failed)
        self._solve_thread = th
        th.start()

    def _start_batch_solve(self) -> None:
        if self._solve_thread is not None and self._solve_thread.isRunning():
            return
        unsolved = [t.path for t in list_takes(self.takes_root) if not t.solved]
        if not unsolved:
            QMessageBox.information(self, "Batch Solve", "All takes in the library are already solved.")
            return
        self._set_playing(False)
        self.set_mode("review")
        settings = self._gather_solver_settings()
        self.btn_solve.setEnabled(False)
        self.btn_solve_all.setEnabled(False)
        self.btn_cancel_solve.setVisible(True)
        self.prog_solve.setVisible(True)
        self.prog_solve.setValue(0)
        _set_obj_name(self.lbl_solve_status, "mutedCaption")
        self.lbl_solve_status.setText(f"Batch solving {len(unsolved)} unsolved take(s)...")

        bt = BatchSolveThread(unsolved, self.ai_engine, settings)
        bt.progress.connect(self._on_solve_progress)
        bt.take_done.connect(lambda p: self.refresh_takes(select_path=Path(p)))
        bt.finished_all.connect(self._on_batch_done)
        bt.failed.connect(self._on_solve_failed)
        self._solve_thread = bt
        bt.start()

    def _cancel_solve(self) -> None:
        if self._solve_thread is not None:
            self._solve_thread.cancel()

    def _on_solve_progress(self, cur: int, total: int, msg: str) -> None:
        self.prog_solve.setValue(int(round(100.0 * cur / max(1, total))))
        self.lbl_solve_status.setText(msg)
        self.status.showMessage(msg)

    def _on_solve_done(self, take_dir_str: str) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        p = Path(take_dir_str)
        self.refresh_takes(select_path=p)
        _set_obj_name(self.lbl_solve_status, "textOk")
        self.lbl_solve_status.setText("Solve complete — inspect Take health or switch to Export.")
        self.status.showMessage(f"Solved {p.name} on RTX GPU.")
        self._set_playing(True)

    def _on_batch_done(self, done: int, total: int) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        self.refresh_takes(select_path=self._current_take_path)
        msg = f"Batch solve complete: {done}/{total} take(s) solved."
        _set_obj_name(self.lbl_solve_status, "textOk")
        self.lbl_solve_status.setText(msg)
        self.status.showMessage(msg)

    def _on_solve_failed(self, err: str) -> None:
        self.btn_solve.setEnabled(True)
        self.btn_solve_all.setEnabled(True)
        self.btn_cancel_solve.setVisible(False)
        self.prog_solve.setVisible(False)
        _set_obj_name(self.lbl_solve_status, "textDanger")
        self.lbl_solve_status.setText(err)
        self.status.showMessage(err)
        if not err.startswith("Solve cancelled"):
            QMessageBox.critical(self, "GPU Solver Error", err)

    # -----------------------------------------------------------------------
    # Exports (Blender 5.3, BVH, JSON, Direct FBX/GLB, Preview MP4)
    # -----------------------------------------------------------------------
    def _ensure_solved_ready(self) -> Optional[TakeReader]:
        if self._active_reader is None:
            QMessageBox.information(self, "No Take Loaded", "Select a take from the Takes list first.")
            return None
        if self._active_reader.solved is None:
            QMessageBox.information(self, "Take Not Solved", "Run Solve take on GPU in Review first.")
            return None
        return self._active_reader

    def _export_bvh_dialog(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export BVH", str(r.take_dir / f"{r.take_dir.name}.bvh"), "BVH Files (*.bvh)"
        )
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
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Studio Mocap Package",
            str(r.take_dir / f"{r.take_dir.name}.mocap.json"),
            "Mocap JSON (*.mocap.json)",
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
        self.status.showMessage(f"Exported Studio package: {out}")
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

    def _run_bg_export(self, fn) -> None:
        if self._export_thread is not None and self._export_thread.isRunning():
            return
        self.prog_export.setVisible(True)
        self.prog_export.setValue(0)
        th = BackgroundExportThread(fn)
        th.progress.connect(
            lambda c, t, m: (
                self.prog_export.setValue(int(round(100.0 * c / max(1, t)))),
                self.status.showMessage(m),
            )
        )
        th.finished_msg.connect(self._on_bg_export_done)
        self._export_thread = th
        th.start()

    def _on_bg_export_done(self, ok: bool, msg: str) -> None:
        self.prog_export.setVisible(False)
        self.status.showMessage(msg)
        if ok:
            QMessageBox.information(self, "Export Complete", msg)
        else:
            QMessageBox.warning(self, "Export Error", msg)

    def _export_headless_blender(self, fmt: str) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        ext = fmt.lower()
        filt = "FBX Files (*.fbx)" if ext == "fbx" else "glTF Binary (*.glb)"
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export {ext.upper()}", str(r.take_dir / f"{r.take_dir.name}.{ext}"), filt
        )
        if not path:
            return
        json_p = export_mocap_json(
            r.solved,
            r.take_dir / f"{r.take_dir.name}.mocap.json",
            take_name=r.take_dir.name,
            trim_in=self.timeline.track.trim_in,
            trim_out=self.timeline.track.trim_out,
            include_fingers=self.chk_exp_fingers.isChecked(),
            include_face=self.chk_exp_face.isChecked(),
            audio_path=r.audio_path,
        )
        out_p = Path(path)
        addon_p = self.addon_path

        def _work(cb):
            cb(25, 100, f"Exporting {out_p.name} via Blender 5.3...")
            ok, msg = export_via_blender_headless(json_p, out_p, addon_p, fmt=ext)
            cb(100, 100, msg)
            return ok, f"Saved to:\n{out_p}\n\n{msg}" if ok else msg

        self._run_bg_export(_work)

    def _export_preview_mp4(self) -> None:
        r = self._ensure_solved_ready()
        if r is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Render Preview MP4",
            str(r.take_dir / f"{r.take_dir.name}_preview.mp4"),
            "MP4 Video (*.mp4)",
        )
        if not path:
            return
        take_d = r.take_dir
        t_in, t_out = self.timeline.track.trim_in, self.timeline.track.trim_out
        out_p = Path(path)

        def _work(cb):
            res = render_preview_mp4(take_d, out_p, trim_in=t_in, trim_out=t_out, progress_cb=cb)
            return True, f"Rendered side-by-side preview video:\n{res}"

        self._run_bg_export(_work)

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
            "Installed Kinect Mocap Studio add-on to:\n\n" + "\n".join(installed),
        )

    def _open_takes_folder(self) -> None:
        import os
        os.startfile(str(self.takes_root))

    def _create_demo_take(self) -> None:
        from app.demo_take import create_synthetic_demo_take
        take_dir = create_synthetic_demo_take(self.takes_root)
        self.refresh_takes(select_path=take_dir)
        self.set_mode("review")
        self.status.showMessage(f"Generated synthetic demo take: {take_dir.name}")

    def closeEvent(self, event) -> None:
        self._set_playing(False)
        self.live_link.close()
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
