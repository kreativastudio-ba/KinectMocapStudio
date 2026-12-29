"""Official Lucide SVG Vector Icon Renderer (PySide6 QtSvg, HiDPI, Token-Tinted).

Loads official ISC-licensed Lucide SVG icons from `assets/icons/*.svg`, tints `currentColor`
from compiled DesignTokens at runtime, and renders razor-sharp 2x HiDPI QIcons with clean
Normal/Disabled states and optional right-side optical gap for icon+text QPushButtons.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


_ICONS_DIR = Path(__file__).resolve().parent.parent.parent / "assets" / "icons"
_SVG_TEXT_CACHE: Dict[str, str] = {}
_ICON_CACHE: Dict[Tuple[str, str, int, float, int], QIcon] = {}


def clear_icon_cache() -> None:
    _ICON_CACHE.clear()


def _load_svg_source(name: str) -> str:
    if name not in _SVG_TEXT_CACHE:
        p = _ICONS_DIR / f"{name}.svg"
        if not p.exists():
            raise FileNotFoundError(f"Lucide SVG icon not found: {p}")
        _SVG_TEXT_CACHE[name] = p.read_text(encoding="utf-8")
    return _SVG_TEXT_CACHE[name]


def render_lucide_pixmap(
    name: str,
    color: QColor,
    size: int = 16,
    stroke_width: float = 1.9,
    dpr: int = 2,
    gap_right: int = 0,
) -> QPixmap:
    """Render an official Lucide SVG into a crisp HiDPI QPixmap tinted to `color`.

    When `gap_right > 0`, adds transparent padding on the right edge so Qt QStyleSheetStyle
    buttons always maintain a clean optical gap between icon and label text.
    """
    raw = _load_svg_source(name)
    hx = color.name(QColor.HexRgb)
    tinted = raw.replace('stroke="currentColor"', f'stroke="{hx}"').replace(
        'stroke-width="2"', f'stroke-width="{stroke_width:.2f}"'
    )
    if color.alpha() < 255:
        tinted = tinted.replace("<svg", f'<svg stroke-opacity="{color.alphaF():.3f}"', 1)

    renderer = QSvgRenderer(QByteArray(tinted.encode("utf-8")))
    w_log = int(size) + max(0, int(gap_right))
    h_log = int(size)
    pm = QPixmap(w_log * dpr, h_log * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
    renderer.render(painter, QRectF(0.0, 0.0, float(size), float(size)))
    painter.end()
    return pm


def studio_icon(
    name: str,
    color: QColor,
    size: int = 16,
    stroke_width: float = 1.9,
    gap_right: int = 0,
) -> QIcon:
    """Return a cached HiDPI Lucide QIcon with crisp Normal, Active, and Disabled states."""
    key = (name, color.name(QColor.HexArgb), int(size), round(float(stroke_width), 2), int(gap_right))
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    pm_normal = render_lucide_pixmap(
        name, color, size=size, stroke_width=stroke_width, dpr=2, gap_right=gap_right
    )
    dim_col = QColor(color)
    dim_col.setAlpha(int(round(color.alpha() * 0.38)))
    pm_disabled = render_lucide_pixmap(
        name, dim_col, size=size, stroke_width=stroke_width, dpr=2, gap_right=gap_right
    )

    ic = QIcon()
    ic.addPixmap(pm_normal, QIcon.Normal, QIcon.Off)
    ic.addPixmap(pm_normal, QIcon.Normal, QIcon.On)
    ic.addPixmap(pm_normal, QIcon.Active, QIcon.Off)
    ic.addPixmap(pm_normal, QIcon.Active, QIcon.On)
    ic.addPixmap(pm_disabled, QIcon.Disabled, QIcon.Off)
    ic.addPixmap(pm_disabled, QIcon.Disabled, QIcon.On)

    _ICON_CACHE[key] = ic
    return ic
