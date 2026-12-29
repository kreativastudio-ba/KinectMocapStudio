"""Token-Driven Calibrated 52 ARKit Facial Blendshape Instrument Meter."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPainter
from PySide6.QtWidgets import QWidget

from app.skeleton_def import ARKIT_BLENDSHAPES
from app.ui.tokens import DesignTokens


KEY_DISPLAY_CHANNELS: List[Tuple[str, str]] = [
    ("jawOpen", "Jaw open"),
    ("mouthSmileLeft", "Smile L"),
    ("mouthSmileRight", "Smile R"),
    ("mouthFrownLeft", "Frown L"),
    ("mouthPucker", "Pucker"),
    ("mouthFunnel", "Funnel"),
    ("eyeBlinkLeft", "Blink L"),
    ("eyeBlinkRight", "Blink R"),
    ("eyeWideLeft", "Eye wide L"),
    ("eyeWideRight", "Eye wide R"),
    ("browInnerUp", "Brow up"),
    ("browDownLeft", "Brow down L"),
    ("browDownRight", "Brow down R"),
    ("cheekPuff", "Cheek puff"),
    ("noseSneerLeft", "Nose sneer"),
    ("tongueOut", "Tongue out"),
]

_NAME_TO_IDX: Dict[str, int] = {n: i for i, n in enumerate(ARKIT_BLENDSHAPES)}


class FaceBlendshapeMonitor(QWidget):
    """Braun/studio-instrument bar meter with clean human labels and tabular numeric readouts."""

    def __init__(self, tokens: DesignTokens, parent=None):
        super().__init__(parent)
        self.tokens = tokens
        self.setMinimumHeight(130)
        self._values = np.zeros((len(ARKIT_BLENDSHAPES),), dtype=np.float32)
        self._valid = False

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self.update()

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
        t = self.tokens

        p.fillRect(0, 0, w, h, t.qcolor("color.surface.sunken"))

        # Clean sentence-case header bar matching VideoMonitorWidget height
        hdr_h = 24
        p.fillRect(0, 0, w, hdr_h, t.qcolor("color.surface.raised"))
        p.setPen(t.qcolor("color.border.subtle"))
        p.drawLine(0, hdr_h, w, hdr_h)

        p.setFont(QFont(t.font_primary("display"), 8, QFont.DemiBold))
        p.setPen(t.qcolor("color.text.secondary"))
        status_txt = "Face channels (52 ARKit active)" if self._valid else "Face channels (no face detected)"
        p.drawText(10, 16, status_txt)

        cols = 2 if w >= 275 else 1
        rows = (len(KEY_DISPLAY_CHANNELS) + cols - 1) // cols
        top = hdr_h + 7
        usable_h = max(12, h - top - 7)
        row_h = usable_h / max(rows, 1)
        col_gap = 14
        col_w = (w - 20 - (cols - 1) * col_gap) / cols

        font_lbl = QFont(t.font_primary("text"), 8)
        font_num = QFont(t.font_primary("mono"), 8)
        c_lbl = t.qcolor("color.text.secondary")
        c_num = t.qcolor("color.text.tertiary")
        c_trk = t.qcolor("meter.track")
        c_fil = t.qcolor("meter.fill")
        c_pk = t.qcolor("meter.peak")

        for idx, (ch_key, label) in enumerate(KEY_DISPLAY_CHANNELS):
            c = idx // rows
            r = idx % rows
            x0 = 10 + c * (col_w + col_gap)
            y0 = top + r * row_h

            val = float(np.clip(self._values[_NAME_TO_IDX[ch_key]], 0.0, 1.0)) if self._valid else 0.0
            lbl_w = 64 if cols == 2 else 74
            num_w = 28
            bar_x = x0 + lbl_w + 4
            bar_w = max(22.0, col_w - lbl_w - num_w - 8)
            bar_h = max(4.0, min(6.0, row_h - 8))
            bar_y = y0 + (row_h - bar_h) * 0.5

            p.setFont(font_lbl)
            p.setPen(c_lbl)
            p.drawText(int(x0), int(y0 + row_h * 0.72), label)

            p.setPen(Qt.NoPen)
            p.setBrush(c_trk)
            p.drawRoundedRect(int(bar_x), int(bar_y), int(bar_w), int(bar_h), 2, 2)

            if val > 0.005:
                fill_w = max(2, int(bar_w * val))
                p.setBrush(c_pk if val >= 0.75 else c_fil)
                p.drawRoundedRect(int(bar_x), int(bar_y), fill_w, int(bar_h), 2, 2)

            p.setFont(font_num)
            p.setPen(c_num)
            p.drawText(int(bar_x + bar_w + 6), int(y0 + row_h * 0.72), f"{val:.2f}")

        p.end()
