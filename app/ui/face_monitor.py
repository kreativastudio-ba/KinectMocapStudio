"""Token-Driven Calibrated 52 ARKit Facial Blendshape Instrument Meter."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from PySide6.QtCore import QRect, Qt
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

        # Exact 26px header matching VideoMonitorWidget height, font, padding & hairline
        hdr_h = 26
        p.fillRect(0, 0, w, hdr_h, t.qcolor("color.surface.raised"))
        p.setPen(t.qcolor("color.border.subtle"))
        p.drawLine(0, hdr_h - 1, w, hdr_h - 1)

        f_hdr = QFont(t.font_primary("display"))
        f_hdr.setPixelSize(11)
        f_hdr.setWeight(QFont.DemiBold)
        p.setFont(f_hdr)
        p.setPen(t.qcolor("color.text.secondary"))
        status_txt = "Face channels (52 ARKit active)" if self._valid else "Face channels (no face detected)"
        p.drawText(QRect(12, 0, max(0, w - 24), hdr_h), Qt.AlignLeft | Qt.AlignVCenter, status_txt)

        cols = 2 if w >= 295 else 1
        rows = (len(KEY_DISPLAY_CHANNELS) + cols - 1) // cols
        margin_x = 12
        top = hdr_h + 8
        usable_h = max(12, h - top - 8)
        row_h = usable_h / max(rows, 1)
        col_gap = 18
        col_w = (w - 2 * margin_x - (cols - 1) * col_gap) / cols

        font_lbl = QFont(t.font_primary("text"))
        font_lbl.setPixelSize(11)
        font_num = QFont(t.font_primary("mono"))
        font_num.setPixelSize(10)
        c_lbl = t.qcolor("color.text.secondary")
        c_num = t.qcolor("color.text.tertiary")
        c_trk = t.qcolor("meter.track")
        c_fil = t.qcolor("meter.fill")
        c_pk = t.qcolor("meter.peak")

        for idx, (ch_key, label) in enumerate(KEY_DISPLAY_CHANNELS):
            c = idx // rows
            r = idx % rows
            x0 = margin_x + c * (col_w + col_gap)
            y0 = top + r * row_h

            val = float(np.clip(self._values[_NAME_TO_IDX[ch_key]], 0.0, 1.0)) if self._valid else 0.0
            lbl_w = 72 if cols == 2 else 80
            num_w = 30
            bar_x = x0 + lbl_w + 6
            bar_w = max(20.0, col_w - lbl_w - num_w - 14)
            bar_h = max(4.0, min(6.0, row_h - 8))
            bar_y = y0 + (row_h - bar_h) * 0.5

            p.setFont(font_lbl)
            p.setPen(c_lbl)
            p.drawText(QRect(int(x0), int(y0), lbl_w, int(row_h)), Qt.AlignLeft | Qt.AlignVCenter, label)

            p.setPen(Qt.NoPen)
            p.setBrush(c_trk)
            p.drawRoundedRect(int(bar_x), int(bar_y), int(bar_w), int(bar_h), 2, 2)

            if val > 0.005:
                fill_w = max(2, int(bar_w * val))
                p.setBrush(c_pk if val >= 0.75 else c_fil)
                p.drawRoundedRect(int(bar_x), int(bar_y), fill_w, int(bar_h), 2, 2)

            p.setFont(font_num)
            p.setPen(c_num)
            p.drawText(
                QRect(int(bar_x + bar_w + 6), int(y0), num_w, int(row_h)),
                Qt.AlignRight | Qt.AlignVCenter,
                f"{val:.2f}",
            )

        p.end()
