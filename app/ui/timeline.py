"""Token-Driven SMPTE Studio Timeline Scrubber with Audio Waveform & Foot-Contact Lanes."""

from __future__ import annotations

from typing import Optional
import numpy as np

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.ui.icons import studio_icon
from app.ui.tokens import DesignTokens


class ScrubberTrack(QWidget):
    """Precision scrub track displaying trim bounds, audio waveform envelope, and L/R foot contacts."""

    frame_changed = Signal(int)
    trim_changed = Signal(int, int)

    def __init__(self, tokens: DesignTokens, parent=None):
        super().__init__(parent)
        self.tokens = tokens
        self.setMinimumHeight(44)
        self.setMouseTracking(True)
        self._frame_count = 1
        self._current_frame = 0
        self._trim_in = 0
        self._trim_out = 0
        self._foot_contacts: Optional[np.ndarray] = None
        self._audio_waveform: Optional[np.ndarray] = None
        self._drag_mode: Optional[str] = None

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self.update()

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
        pad = 5.0
        usable = max(1.0, self.width() - 2.0 * pad)
        if self._frame_count <= 1:
            return pad
        return pad + (f / (self._frame_count - 1)) * usable

    def _x_to_frame(self, x: float) -> int:
        pad = 5.0
        usable = max(1.0, self.width() - 2.0 * pad)
        frac = np.clip((x - pad) / usable, 0.0, 1.0)
        return int(round(frac * (self._frame_count - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return
        x = float(event.position().x())
        x_in = self._frame_to_x(self._trim_in)
        x_out = self._frame_to_x(self._trim_out)
        if abs(x - x_in) < 8 and event.position().y() < 24:
            self._drag_mode = "in"
        elif abs(x - x_out) < 8 and event.position().y() < 24:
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
        t = self.tokens

        p.fillRect(0, 0, w, h, t.qcolor("timeline.well"))

        pad = 5
        track_y = 12
        track_h = 16
        p.setPen(Qt.NoPen)
        p.setBrush(t.qcolor("timeline.track"))
        p.drawRoundedRect(pad, track_y, max(4, w - 2 * pad), track_h, 3, 3)

        # Active trim region
        x_in = self._frame_to_x(self._trim_in)
        x_out = self._frame_to_x(self._trim_out)
        p.setBrush(t.qcolor("timeline.trim-range"))
        p.drawRoundedRect(int(x_in), track_y, max(2, int(x_out - x_in)), track_h, 2, 2)

        # Audio waveform inside trim bar
        if self._audio_waveform is not None and len(self._audio_waveform) > 2:
            env = self._audio_waveform
            n_b = len(env)
            usable = max(1.0, w - 2.0 * pad)
            cy = track_y + track_h * 0.5
            p.setPen(QPen(t.qcolor("timeline.waveform", 175), 1))
            for i in range(n_b):
                amp = float(env[i]) * (track_h * 0.45)
                if amp < 0.5:
                    continue
                xb = int(pad + (i / max(1, n_b - 1)) * usable)
                p.drawLine(xb, int(cy - amp), xb, int(cy + amp))

        # Calibrated Left / Right Foot Contact lanes below track
        if self._foot_contacts is not None and len(self._foot_contacts) > 1 and self._frame_count > 1:
            fc = self._foot_contacts
            n_fc = len(fc)
            usable = max(1.0, w - 2.0 * pad)
            px_step = max(1, int(usable / self._frame_count) + 1)
            c_fl = t.qcolor("timeline.foot-left", 210)
            c_fr = t.qcolor("timeline.foot-right", 210)
            for idx_t in range(self._frame_count):
                fci = min(n_fc - 1, int(round(idx_t * (n_fc - 1) / max(1, self._frame_count - 1))))
                x = int(self._frame_to_x(idx_t))
                if fc[fci, 0] > 0.3:
                    p.fillRect(x, track_y + track_h + 3, px_step, 3, c_fl)
                if fc[fci, 1] > 0.3:
                    p.fillRect(x, track_y + track_h + 7, px_step, 3, c_fr)

        # Ruler ticks
        p.setPen(t.qcolor("color.border.strong"))
        n_ticks = min(12, max(2, self._frame_count))
        for i in range(n_ticks + 1):
            f = int(round(i * (self._frame_count - 1) / n_ticks))
            x = int(self._frame_to_x(f))
            p.drawLine(x, 2, x, 7)

        # Trim In / Out crisp bracket markers
        p.setPen(QPen(t.qcolor("timeline.trim-mark"), 2))
        p.drawLine(int(x_in), 6, int(x_in), track_y + track_h)
        p.drawLine(int(x_out), 6, int(x_out), track_y + track_h)

        # Playhead needle
        xh = int(self._frame_to_x(self._current_frame))
        ph_col = t.qcolor("timeline.playhead")
        p.setPen(QPen(ph_col, 2))
        p.drawLine(xh, 2, xh, h - 2)
        p.setBrush(ph_col)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(xh - 4, track_y + 3, 8, 10, 2, 2)
        p.end()


class TimelineWidget(QWidget):
    """Complete bottom SMPTE transport bar using custom 1.5px vector icons."""

    play_toggled = Signal(bool)
    frame_changed = Signal(int)
    trim_changed = Signal(int, int)
    speed_changed = Signal(float)

    def __init__(self, tokens: DesignTokens, parent=None):
        super().__init__(parent)
        self.tokens = tokens
        self._playing = False
        self._fps = 30.0
        self._frame_count = 1
        self._current_frame = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        self.track = ScrubberTrack(tokens)
        self.track.frame_changed.connect(self._on_track_frame)
        self.track.trim_changed.connect(self._on_track_trim)
        layout.addWidget(self.track)

        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(0, 0, 0, 0)
        ctrl.setSpacing(6)

        self.btn_start = QPushButton()
        self.btn_prev = QPushButton()
        self.btn_play = QPushButton("Play")
        self.btn_next = QPushButton()
        self.btn_end = QPushButton()

        self.btn_start.setToolTip("Jump to trim in")
        self.btn_prev.setToolTip("Previous frame [Left]")
        self.btn_play.setToolTip("Play / Pause [Space]")
        self.btn_next.setToolTip("Next frame [Right]")
        self.btn_end.setToolTip("Jump to trim out")

        for b in (self.btn_start, self.btn_prev, self.btn_next, self.btn_end):
            b.setObjectName("ghostBtn")
            b.setFixedSize(30, 30)
            b.setIconSize(QSize(15, 15))
        self.btn_play.setFixedSize(88, 30)
        self.btn_play.setIconSize(QSize(20, 15))

        self.btn_start.clicked.connect(lambda: self.seek(self.track.trim_in))
        self.btn_prev.clicked.connect(lambda: self.seek(self._current_frame - 1))
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_next.clicked.connect(lambda: self.seek(self._current_frame + 1))
        self.btn_end.clicked.connect(lambda: self.seek(self.track.trim_out))

        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["0.25x", "0.5x", "1.0x", "1.5x"])
        self.combo_speed.setCurrentText("1.0x")
        self.combo_speed.setFixedSize(84, 30)
        self.combo_speed.currentTextChanged.connect(
            lambda txt: self.speed_changed.emit(float(txt.replace("x", "")))
        )

        self.btn_in = QPushButton("Set in")
        self.btn_out = QPushButton("Set out")
        self.btn_reset_trim = QPushButton("Full range")
        self.btn_in.setToolTip("Mark trim in [I]")
        self.btn_out.setToolTip("Mark trim out [O]")
        for b in (self.btn_in, self.btn_out, self.btn_reset_trim):
            b.setObjectName("ghostBtn")
            b.setFixedHeight(30)

        self.btn_in.clicked.connect(lambda: self.track.set_trim(self._current_frame, self.track.trim_out))
        self.btn_out.clicked.connect(lambda: self.track.set_trim(self.track.trim_in, self._current_frame))
        self.btn_reset_trim.clicked.connect(lambda: self.track.set_trim(0, self._frame_count - 1))

        self.lbl_timecode = QLabel("00:00:00   F0000 / 0000   Trim 0–0")
        self.lbl_timecode.setObjectName("monoValue")
        self.lbl_timecode.setFixedHeight(30)
        self.lbl_timecode.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        ctrl.addWidget(self.btn_start)
        ctrl.addWidget(self.btn_prev)
        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.btn_next)
        ctrl.addWidget(self.btn_end)
        ctrl.addSpacing(6)
        ctrl.addWidget(self.combo_speed)
        ctrl.addSpacing(8)
        ctrl.addWidget(self.btn_in)
        ctrl.addWidget(self.btn_out)
        ctrl.addWidget(self.btn_reset_trim)
        ctrl.addStretch(1)
        ctrl.addWidget(self.lbl_timecode)
        layout.addLayout(ctrl)

        self._refresh_icons()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self.track.set_tokens(tokens)
        self._refresh_icons()

    def _refresh_icons(self) -> None:
        fg1 = self.tokens.qcolor("color.text.primary")
        fg2 = self.tokens.qcolor("color.text.secondary")
        self.btn_start.setIcon(studio_icon("skip_start", fg2, 15))
        self.btn_prev.setIcon(studio_icon("step_prev", fg2, 15))
        self.btn_next.setIcon(studio_icon("step_next", fg2, 15))
        self.btn_end.setIcon(studio_icon("skip_end", fg2, 15))
        self.btn_play.setIcon(studio_icon("pause" if self._playing else "play", fg1, 15, gap_right=5))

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
        self.btn_play.setText("Pause" if self._playing else "Play")
        self._refresh_icons()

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
        # True SMPTE-style MM:SS:FF readout + frame counter
        fps_i = max(1, int(round(self._fps)))
        total_sec = self._current_frame // fps_i
        ff = self._current_frame % fps_i
        mm = total_sec // 60
        ss = total_sec % 60
        self.lbl_timecode.setText(
            f"{mm:02d}:{ss:02d}:{ff:02d}   F{self._current_frame:04d}/{max(0, self._frame_count - 1):04d}"
            f"   {self._fps:.0f} fps   Trim {self.track.trim_in}–{self.track.trim_out}"
        )
