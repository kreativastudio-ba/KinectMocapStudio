"""52 ARKit Facial Blendshape Live/Playback Meter Widget."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget

from app.skeleton_def import ARKIT_BLENDSHAPES


KEY_DISPLAY_CHANNELS: List[str] = [
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthPucker",
    "mouthFunnel",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "cheekPuff",
    "noseSneerLeft",
    "tongueOut",
]

_NAME_TO_IDX: Dict[str, int] = {n: i for i, n in enumerate(ARKIT_BLENDSHAPES)}


class FaceBlendshapeMonitor(QWidget):
    """Compact studio bar-graph visualizer for ARKit 52 facial blendshapes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(140)
        self._values = np.zeros((len(ARKIT_BLENDSHAPES),), dtype=np.float32)
        self._valid = False

    def set_blendshapes(self, values: Optional[np.ndarray], valid: bool = True) -> None:
        if values is None or len(values) != len(ARKIT_BLENDSHAPES):
            self._values.fill(0.0)
            self._valid = False
        else:
            self._values = np.asarray(values, dtype=np.float32)
            self._valid = bool(valid)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#111419"))

        font_hdr = QFont("Segoe UI", 9, QFont.Bold)
        p.setFont(font_hdr)
        p.setPen(QColor("#7cc4ff" if self._valid else "#647082"))
        hdr = "FACE BLENDSHAPES (52 ARKit Active)" if self._valid else "FACE BLENDSHAPES (No face active)"
        p.drawText(8, 16, hdr)

        cols = 2
        rows = (len(KEY_DISPLAY_CHANNELS) + cols - 1) // cols
        top = 24
        usable_h = max(10, h - top - 6)
        row_h = usable_h / max(rows, 1)
        col_w = (w - 16) / cols

        font_lbl = QFont("Consolas", 8)
        p.setFont(font_lbl)

        for idx, ch_name in enumerate(KEY_DISPLAY_CHANNELS):
            c = idx // rows
            r = idx % rows
            x0 = 8 + c * col_w
            y0 = top + r * row_h

            val = float(np.clip(self._values[_NAME_TO_IDX[ch_name]], 0.0, 1.0)) if self._valid else 0.0
            lbl_w = 104
            bar_x = x0 + lbl_w
            bar_w = max(20.0, col_w - lbl_w - 12)
            bar_h = max(6.0, min(11.0, row_h - 4))
            bar_y = y0 + (row_h - bar_h) * 0.5

            p.setPen(QColor("#a8b4c4"))
            p.drawText(int(x0), int(y0 + row_h * 0.72), ch_name[:15])

            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#1e2430"))
            p.drawRoundedRect(int(bar_x), int(bar_y), int(bar_w), int(bar_h), 3, 3)

            if val > 0.005:
                fill_w = max(2, int(bar_w * val))
                color = QColor("#00d4ff") if val < 0.7 else QColor("#34d399")
                p.setBrush(color)
                p.drawRoundedRect(int(bar_x), int(bar_y), fill_w, int(bar_h), 3, 3)
        p.end()
