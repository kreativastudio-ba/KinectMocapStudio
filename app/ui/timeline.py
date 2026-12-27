"""Interactive Studio Timeline Scrubber with Trim In/Out & Foot-Contact Strip."""

from __future__ import annotations

from typing import Optional
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ScrubberTrack(QWidget):
    """Custom-painted high-precision timeline track with trim range & foot contact bars."""

    frame_changed = Signal(int)
    trim_changed = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(44)
        self.setMouseTracking(True)
        self._frame_count = 1
        self._current_frame = 0
        self._trim_in = 0
        self._trim_out = 0
        self._foot_contacts: Optional[np.ndarray] = None  # (N, 2)
        self._audio_waveform: Optional[np.ndarray] = None # (B,) float32 [0..1]
        self._drag_mode: Optional[str] = None  # 'head' | 'in' | 'out'

    def set_range(self, frame_count: int, trim_in: int = 0, trim_out: Optional[int] = None) -> None:
        self._frame_count = max(1, int(frame_count))
        self._trim_in = int(np.clip(trim_in, 0, self._frame_count - 1))
        tout = (self._frame_count - 1) if trim_out is None else trim_out
        self._trim_out = int(np.clip(tout, self._trim_in, self._frame_count - 1))
        self._current_frame = int(np.clip(self._current_frame, 0, self._frame_count - 1))
        self.update()

    def set_current_frame(self, idx: int) -> None:
        idx = int(np.clip(idx, 0, self._frame_count - 1))
        if idx != self._current_frame:
            self._current_frame = idx
            self.update()

    def set_foot_contacts(self, contacts: Optional[np.ndarray]) -> None:
        self._foot_contacts = contacts
        self.update()

    def set_audio_waveform(self, envelope: Optional[np.ndarray]) -> None:
        self._audio_waveform = envelope
        self.update()

    @property
    def trim_in(self) -> int:
        return self._trim_in

    @property
    def trim_out(self) -> int:
        return self._trim_out

    def set_trim(self, t_in: int, t_out: int) -> None:
        self._trim_in = int(np.clip(t_in, 0, self._frame_count - 1))
        self._trim_out = int(np.clip(t_out, self._trim_in, self._frame_count - 1))
        self.trim_changed.emit(self._trim_in, self._trim_out)
        self.update()

    def _frame_to_x(self, f: int) -> float:
        pad = 12.0
        usable = max(1.0, self.width() - 2.0 * pad)
        if self._frame_count <= 1:
            return pad
        return pad + (f / (self._frame_count - 1)) * usable

    def _x_to_frame(self, x: float) -> int:
        pad = 12.0
        usable = max(1.0, self.width() - 2.0 * pad)
        frac = np.clip((x - pad) / usable, 0.0, 1.0)
        return int(round(frac * (self._frame_count - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        x = float(event.position().x())
        x_in = self._frame_to_x(self._trim_in)
        x_out = self._frame_to_x(self._trim_out)
        if abs(x - x_in) < 8 and event.position().y() < 22:
            self._drag_mode = "in"
        elif abs(x - x_out) < 8 and event.position().y() < 22:
            self._drag_mode = "out"
        else:
            self._drag_mode = "head"
            f = self._x_to_frame(x)
            self._current_frame = f
            self.frame_changed.emit(f)
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode is None:
            return
        f = self._x_to_frame(float(event.position().x()))
        if self._drag_mode == "head":
            if f != self._current_frame:
                self._current_frame = f
                self.frame_changed.emit(f)
                self.update()
        elif self._drag_mode == "in":
            self._trim_in = min(f, self._trim_out)
            self.trim_changed.emit(self._trim_in, self._trim_out)
            self.update()
        elif self._drag_mode == "out":
            self._trim_out = max(f, self._trim_in)
            self.trim_changed.emit(self._trim_in, self._trim_out)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0e1116"))

        pad = 12
        track_y = 14
        track_h = 14
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1c222d"))
        p.drawRoundedRect(pad, track_y, max(4, w - 2 * pad), track_h, 4, 4)

        # Active trim highlight
        x_in = self._frame_to_x(self._trim_in)
        x_out = self._frame_to_x(self._trim_out)
        p.setBrush(QColor("#144c66"))
        p.drawRoundedRect(int(x_in), track_y, max(2, int(x_out - x_in)), track_h, 3, 3)

        # Synchronized audio waveform envelope inside the scrubber track
        if self._audio_waveform is not None and len(self._audio_waveform) > 2:
            env = self._audio_waveform
            n_b = len(env)
            usable = max(1.0, w - 2.0 * pad)
            cy = track_y + track_h * 0.5
            p.setPen(QPen(QColor(251, 191, 36, 170), 1))
            for i in range(n_b):
                amp = float(env[i]) * (track_h * 0.48)
                if amp < 0.5:
                    continue
                xb = int(pad + (i / max(1, n_b - 1)) * usable)
                p.drawLine(xb, int(cy - amp), xb, int(cy + amp))

        # Foot contact bars (Left = cyan-green, Right = emerald; works across resampled FPS too!)
        if self._foot_contacts is not None and len(self._foot_contacts) > 1 and self._frame_count > 1:
            fc = self._foot_contacts
            n_fc = len(fc)
            usable = max(1.0, w - 2.0 * pad)
            px_step = max(1, int(usable / self._frame_count) + 1)
            for t in range(self._frame_count):
                fci = min(n_fc - 1, int(round(t * (n_fc - 1) / max(1, self._frame_count - 1))))
                x = int(self._frame_to_x(t))
                if fc[fci, 0] > 0.3:
                    p.fillRect(x, track_y + track_h + 3, px_step, 4, QColor("#22d3ee"))
                if fc[fci, 1] > 0.3:
                    p.fillRect(x, track_y + track_h + 8, px_step, 4, QColor("#34d399"))

        # Trim In / Out handles
        p.setPen(QPen(QColor("#fbbf24"), 2))
        p.drawLine(int(x_in), 5, int(x_in), track_y + track_h)
        p.drawLine(int(x_out), 5, int(x_out), track_y + track_h)

        # Frame tick marks
        p.setPen(QColor("#485366"))
        p.setFont(QFont("Consolas", 8))
        n_ticks = min(10, max(2, self._frame_count))
        for i in range(n_ticks + 1):
            f = int(round(i * (self._frame_count - 1) / n_ticks))
            x = int(self._frame_to_x(f))
            p.drawLine(x, 0, x, 5)

        # Playhead needle
        xh = int(self._frame_to_x(self._current_frame))
        p.setPen(QPen(QColor("#00e0ff"), 2))
        p.drawLine(xh, 2, xh, h - 2)
        p.setBrush(QColor("#00e0ff"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(xh - 5, track_y + 2, 10, 10)
        p.end()


class TimelineWidget(QWidget):
    """Complete bottom transport + timeline bar."""

    play_toggled = Signal(bool)
    frame_changed = Signal(int)
    trim_changed = Signal(int, int)
    speed_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._playing = False
        self._fps = 30.0
        self._frame_count = 1
        self._current_frame = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)

        self.track = ScrubberTrack()
        self.track.frame_changed.connect(self._on_track_frame)
        self.track.trim_changed.connect(self._on_track_trim)
        layout.addWidget(self.track)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)

        self.btn_start = QPushButton("⏮")
        self.btn_prev = QPushButton("◀")
        self.btn_play = QPushButton("▶ Play")
        self.btn_next = QPushButton("▶|")
        self.btn_end = QPushButton("⏭")
        for b in (self.btn_start, self.btn_prev, self.btn_next, self.btn_end):
            b.setFixedWidth(34)
        self.btn_play.setFixedWidth(78)

        self.btn_start.clicked.connect(lambda: self.seek(self.track.trim_in))
        self.btn_prev.clicked.connect(lambda: self.seek(self._current_frame - 1))
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_next.clicked.connect(lambda: self.seek(self._current_frame + 1))
        self.btn_end.clicked.connect(lambda: self.seek(self.track.trim_out))

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.25x", "0.5x", "1.0x", "1.5x"])
        self.combo_speed.setCurrentText("1.0x")
        self.combo_speed.setFixedWidth(68)
        self.combo_speed.currentTextChanged.connect(
            lambda txt: self.speed_changed.emit(float(txt.replace("x", "")))
        )

        self.btn_in = QPushButton("Set In [I]")
        self.btn_out = QPushButton("Set Out [O]")
        self.btn_reset_trim = QPushButton("Full")
        self.btn_in.clicked.connect(lambda: self.track.set_trim(self._current_frame, self.track.trim_out))
        self.btn_out.clicked.connect(lambda: self.track.set_trim(self.track.trim_in, self._current_frame))
        self.btn_reset_trim.clicked.connect(lambda: self.track.set_trim(0, self._frame_count - 1))

        self.lbl_timecode = QLabel("Frame 0 / 0  |  00:00.00  |  Trim: 0–0")
        self.lbl_timecode.setStyleSheet("font-family: Consolas; color: #9fc4dc; font-weight: 600;")

        ctrl.addWidget(self.btn_start)
        ctrl.addWidget(self.btn_prev)
        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.btn_next)
        ctrl.addWidget(self.btn_end)
        ctrl.addSpacing(8)
        ctrl.addWidget(QLabel("Speed:"))
        ctrl.addWidget(self.combo_speed)
        ctrl.addSpacing(10)
        ctrl.addWidget(self.btn_in)
        ctrl.addWidget(self.btn_out)
        ctrl.addWidget(self.btn_reset_trim)
        ctrl.addStretch(1)
        ctrl.addWidget(self.lbl_timecode)
        layout.addLayout(ctrl)

    def configure(
        self,
        frame_count: int,
        fps: float = 30.0,
        trim_in: int = 0,
        trim_out: Optional[int] = None,
        foot_contacts: Optional[np.ndarray] = None,
        audio_waveform: Optional[np.ndarray] = None,
    ) -> None:
        self._fps = max(1.0, float(fps))
        self._frame_count = max(1, int(frame_count))
        self._current_frame = int(np.clip(trim_in, 0, self._frame_count - 1))
        self.track.set_range(self._frame_count, trim_in, trim_out)
        self.track.set_current_frame(self._current_frame)
        self.track.set_foot_contacts(foot_contacts)
        self.track.set_audio_waveform(audio_waveform)
        self._refresh_label()

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        self.btn_play.setText("⏸ Pause" if self._playing else "▶ Play")

    def toggle_play(self) -> None:
        self.set_playing(not self._playing)
        self.play_toggled.emit(self._playing)

    def seek(self, frame_idx: int) -> None:
        idx = int(np.clip(frame_idx, 0, self._frame_count - 1))
        self._current_frame = idx
        self.track.set_current_frame(idx)
        self._refresh_label()
        self.frame_changed.emit(idx)

    def set_frame_silent(self, frame_idx: int) -> None:
        idx = int(np.clip(frame_idx, 0, self._frame_count - 1))
        self._current_frame = idx
        self.track.set_current_frame(idx)
        self._refresh_label()

    def _on_track_frame(self, idx: int) -> None:
        self._current_frame = idx
        self._refresh_label()
        self.frame_changed.emit(idx)

    def _on_track_trim(self, t_in: int, t_out: int) -> None:
        self._refresh_label()
        self.trim_changed.emit(t_in, t_out)

    def _refresh_label(self) -> None:
        sec = self._current_frame / self._fps
        mins = int(sec // 60)
        rem = sec - mins * 60
        self.lbl_timecode.setText(
            f"Frame {self._current_frame:04d} / {max(0, self._frame_count - 1):04d}  |  "
            f"{mins:02d}:{rem:05.2f} ({self._fps:.1f} fps)  |  "
            f"Trim: {self.track.trim_in}–{self.track.trim_out}"
        )
