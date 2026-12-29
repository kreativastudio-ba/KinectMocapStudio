"""Custom Geometric 1.5px Vector Icon Library (Zero Emoji Anywhere in UI).

Every icon is rendered crisp at device-pixel ratio via QPainter on a 16x16 logical grid
with consistent 1.5px stroke weight, RoundCap, RoundJoin, and semantic token coloring.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


_ICON_CACHE: Dict[Tuple[str, str, int], QIcon] = {}


def clear_icon_cache() -> None:
    _ICON_CACHE.clear()


def studio_icon(name: str, color: QColor, size: int = 16) -> QIcon:
    """Return a crisp, HiDPI geometric QIcon drawn in `color`."""
    key = (name, color.name(QColor.HexArgb), int(size))
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    dpr = 2
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = float(size) / 16.0
    p.scale(s, s)

    pen = QPen(color, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if name == "record":
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawEllipse(QPointF(8.0, 8.0), 4.5, 4.5)
    elif name == "stop":
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(4.0, 4.0, 8.0, 8.0), 1.4, 1.4)
    elif name == "play":
        path = QPainterPath()
        path.moveTo(5.0, 3.2)
        path.lineTo(12.6, 8.0)
        path.lineTo(5.0, 12.8)
        path.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawPath(path)
    elif name == "pause":
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(4.2, 3.2, 2.6, 9.6), 0.8, 0.8)
        p.drawRoundedRect(QRectF(9.2, 3.2, 2.6, 9.6), 0.8, 0.8)
    elif name == "skip_start":
        p.drawLine(QPointF(3.5, 3.5), QPointF(3.5, 12.5))
        path = QPainterPath()
        path.moveTo(12.2, 3.8); path.lineTo(6.0, 8.0); path.lineTo(12.2, 12.2); path.closeSubpath()
        p.setPen(Qt.NoPen); p.setBrush(color); p.drawPath(path)
    elif name == "skip_end":
        p.drawLine(QPointF(12.5, 3.5), QPointF(12.5, 12.5))
        path = QPainterPath()
        path.moveTo(3.8, 3.8); path.lineTo(10.0, 8.0); path.lineTo(3.8, 12.2); path.closeSubpath()
        p.setPen(Qt.NoPen); p.setBrush(color); p.drawPath(path)
    elif name == "step_prev":
        p.drawLine(QPointF(10.2, 3.5), QPointF(5.6, 8.0))
        p.drawLine(QPointF(5.6, 8.0), QPointF(10.2, 12.5))
    elif name == "step_next":
        p.drawLine(QPointF(5.8, 3.5), QPointF(10.4, 8.0))
        p.drawLine(QPointF(10.4, 8.0), QPointF(5.8, 12.5))
    elif name == "capture":
        p.drawRoundedRect(QRectF(2.2, 4.2, 8.4, 7.6), 1.5, 1.5)
        path = QPainterPath()
        path.moveTo(10.6, 6.5); path.lineTo(13.8, 4.8); path.lineTo(13.8, 11.2); path.lineTo(10.6, 9.5)
        p.drawPath(path)
    elif name == "review":
        p.drawRoundedRect(QRectF(2.2, 3.0, 11.6, 8.2), 1.5, 1.5)
        p.drawLine(QPointF(5.0, 13.5), QPointF(11.0, 13.5))
        p.drawLine(QPointF(8.0, 11.2), QPointF(8.0, 13.5))
    elif name == "export":
        p.drawLine(QPointF(8.0, 10.5), QPointF(8.0, 2.8))
        p.drawLine(QPointF(5.0, 5.8), QPointF(8.0, 2.8))
        p.drawLine(QPointF(11.0, 5.8), QPointF(8.0, 2.8))
        path = QPainterPath()
        path.moveTo(2.8, 9.8); path.lineTo(2.8, 13.0); path.lineTo(13.2, 13.0); path.lineTo(13.2, 9.8)
        p.drawPath(path)
    elif name == "layers":
        path = QPainterPath()
        path.moveTo(8.0, 2.4); path.lineTo(13.8, 5.6); path.lineTo(8.0, 8.8); path.lineTo(2.2, 5.6); path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(2.2, 8.6), QPointF(8.0, 11.8))
        p.drawLine(QPointF(8.0, 11.8), QPointF(13.8, 8.6))
        p.drawLine(QPointF(2.2, 11.2), QPointF(8.0, 14.2))
        p.drawLine(QPointF(8.0, 14.2), QPointF(13.8, 11.2))
    elif name == "monitors":
        p.drawRoundedRect(QRectF(2.2, 2.6, 11.6, 10.8), 1.4, 1.4)
        p.drawLine(QPointF(2.2, 9.4), QPointF(13.8, 9.4))
        p.drawLine(QPointF(8.0, 9.4), QPointF(8.0, 13.4))
    elif name == "live_link":
        p.setBrush(color)
        p.drawEllipse(QPointF(8.0, 8.0), 1.4, 1.4)
        p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(4.4, 4.4, 7.2, 7.2), -45 * 16, 90 * 16)
        p.drawArc(QRectF(4.4, 4.4, 7.2, 7.2), 135 * 16, 90 * 16)
        p.drawArc(QRectF(2.0, 2.0, 12.0, 12.0), -45 * 16, 90 * 16)
        p.drawArc(QRectF(2.0, 2.0, 12.0, 12.0), 135 * 16, 90 * 16)
    elif name == "refresh":
        p.drawArc(QRectF(3.0, 3.0, 10.0, 10.0), 30 * 16, 285 * 16)
        p.drawLine(QPointF(12.2, 3.2), QPointF(12.8, 6.2))
        p.drawLine(QPointF(12.8, 6.2), QPointF(9.8, 6.0))
    elif name == "plus":
        p.drawLine(QPointF(8.0, 3.2), QPointF(8.0, 12.8))
        p.drawLine(QPointF(3.2, 8.0), QPointF(12.8, 8.0))
    elif name == "trash":
        p.drawLine(QPointF(3.2, 4.4), QPointF(12.8, 4.4))
        p.drawLine(QPointF(6.2, 2.5), QPointF(9.8, 2.5))
        path = QPainterPath()
        path.moveTo(4.4, 4.4); path.lineTo(5.0, 13.4); path.lineTo(11.0, 13.4); path.lineTo(11.6, 4.4)
        p.drawPath(path)
        p.drawLine(QPointF(6.8, 6.8), QPointF(6.8, 11.2))
        p.drawLine(QPointF(9.2, 6.8), QPointF(9.2, 11.2))
    elif name == "solve":
        # Precision GPU processor / compute chip mark (not a lightning bolt!)
        p.drawRoundedRect(QRectF(4.4, 4.4, 7.2, 7.2), 1.2, 1.2)
        p.drawRect(QRectF(6.6, 6.6, 2.8, 2.8))
        for k in (6.2, 9.8):
            p.drawLine(QPointF(k, 2.2), QPointF(k, 4.4))
            p.drawLine(QPointF(k, 11.6), QPointF(k, 13.8))
            p.drawLine(QPointF(2.2, k), QPointF(4.4, k))
            p.drawLine(QPointF(11.6, k), QPointF(13.8, k))
    elif name == "batch":
        p.drawRoundedRect(QRectF(2.6, 3.0, 8.0, 6.2), 1.0, 1.0)
        path = QPainterPath()
        path.moveTo(5.4, 11.2); path.lineTo(12.8, 11.2); path.lineTo(12.8, 5.8)
        p.drawPath(path)
    elif name == "floor":
        p.drawLine(QPointF(2.2, 12.6), QPointF(13.8, 12.6))
        p.drawLine(QPointF(8.0, 3.2), QPointF(8.0, 10.2))
        p.drawLine(QPointF(5.4, 7.6), QPointF(8.0, 10.2))
        p.drawLine(QPointF(10.6, 7.6), QPointF(8.0, 10.2))
    elif name == "loop":
        p.drawRoundedRect(QRectF(2.8, 4.4, 10.4, 7.2), 3.0, 3.0)
        p.drawLine(QPointF(9.6, 2.6), QPointF(11.4, 4.4))
        p.drawLine(QPointF(9.6, 6.2), QPointF(11.4, 4.4))
    elif name == "mirror":
        p.drawLine(QPointF(8.0, 2.4), QPointF(8.0, 13.6))
        path1 = QPainterPath()
        path1.moveTo(5.8, 4.2); path1.lineTo(2.4, 8.0); path1.lineTo(5.8, 11.8); path1.closeSubpath()
        p.drawPath(path1)
        path2 = QPainterPath()
        path2.moveTo(10.2, 4.2); path2.lineTo(13.6, 8.0); path2.lineTo(10.2, 11.8); path2.closeSubpath()
        p.drawPath(path2)
    elif name == "center":
        p.drawEllipse(QPointF(8.0, 8.0), 4.2, 4.2)
        p.drawLine(QPointF(8.0, 1.8), QPointF(8.0, 4.6))
        p.drawLine(QPointF(8.0, 11.4), QPointF(8.0, 14.2))
        p.drawLine(QPointF(1.8, 8.0), QPointF(4.6, 8.0))
        p.drawLine(QPointF(11.4, 8.0), QPointF(14.2, 8.0))
    elif name == "mic":
        p.drawRoundedRect(QRectF(5.8, 2.4, 4.4, 6.8), 2.2, 2.2)
        p.drawArc(QRectF(3.6, 4.8, 8.8, 6.6), 180 * 16, 180 * 16)
        p.drawLine(QPointF(8.0, 11.4), QPointF(8.0, 13.8))
        p.drawLine(QPointF(5.6, 13.8), QPointF(10.4, 13.8))
    elif name == "undo":
        p.drawArc(QRectF(3.6, 5.2, 9.2, 7.6), -40 * 16, 190 * 16)
        p.drawLine(QPointF(6.2, 3.0), QPointF(3.4, 5.8))
        p.drawLine(QPointF(3.4, 5.8), QPointF(6.4, 8.2))
    elif name == "blender":
        # Clean 3D cube wireframe mark
        p.drawPolygon([QPointF(8.0, 2.2), QPointF(13.2, 5.0), QPointF(13.2, 11.0), QPointF(8.0, 13.8), QPointF(2.8, 11.0), QPointF(2.8, 5.0)])
        p.drawLine(QPointF(2.8, 5.0), QPointF(8.0, 7.8))
        p.drawLine(QPointF(13.2, 5.0), QPointF(8.0, 7.8))
        p.drawLine(QPointF(8.0, 7.8), QPointF(8.0, 13.8))
    elif name == "film":
        p.drawRoundedRect(QRectF(2.2, 3.2, 11.6, 9.6), 1.4, 1.4)
        p.drawLine(QPointF(5.2, 3.2), QPointF(5.2, 12.8))
        p.drawLine(QPointF(10.8, 3.2), QPointF(10.8, 12.8))
        p.drawLine(QPointF(2.2, 8.0), QPointF(13.8, 8.0))
    elif name == "camera":
        p.drawRoundedRect(QRectF(2.2, 4.4, 11.6, 8.4), 1.5, 1.5)
        p.drawEllipse(QPointF(8.0, 8.6), 2.4, 2.4)
        p.drawLine(QPointF(5.8, 4.4), QPointF(6.8, 2.8))
        p.drawLine(QPointF(6.8, 2.8), QPointF(9.2, 2.8))
        p.drawLine(QPointF(9.2, 2.8), QPointF(10.2, 4.4))
    elif name == "chevron_down":
        p.drawLine(QPointF(4.2, 6.2), QPointF(8.0, 10.0))
        p.drawLine(QPointF(8.0, 10.0), QPointF(11.8, 6.2))
    elif name == "chevron_right":
        p.drawLine(QPointF(6.2, 4.2), QPointF(10.0, 8.0))
        p.drawLine(QPointF(10.0, 8.0), QPointF(6.2, 11.8))
    elif name == "check":
        p.drawLine(QPointF(3.2, 8.4), QPointF(6.4, 11.6))
        p.drawLine(QPointF(6.4, 11.6), QPointF(12.8, 4.6))
    elif name == "warning":
        path = QPainterPath()
        path.moveTo(8.0, 2.6); path.lineTo(13.8, 13.0); path.lineTo(2.2, 13.0); path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(8.0, 6.4), QPointF(8.0, 9.6))
        p.drawPoint(QPointF(8.0, 11.4))

    p.end()
    ic = QIcon(pm)
    _ICON_CACHE[key] = ic
    return ic
