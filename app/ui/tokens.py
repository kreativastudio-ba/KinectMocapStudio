"""Runtime W3C DTCG Design Token Loader (build/tokens.flat.json -> QSS, QColor, OpenGL).

All visual values (colors, radii, spacing, control heights, typography) come exclusively
from compiled DTCG tokens — zero hardcoded hex literals in UI code.
Supports Dark (Tally Console) & Light (Daylight Drafting) modes plus optional Windows 11 System Accent sync.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from PySide6.QtGui import QColor


_OKLCH_RE = re.compile(
    r"oklch\(\s*([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)(?:\s*/\s*([0-9.]+))?\s*\)",
    re.IGNORECASE,
)


def _oklch_to_rgba_255(L: float, C: float, H_deg: float, alpha: float = 1.0) -> Tuple[int, int, int, int]:
    """Convert CSS OKLCH (L in 0..1, C >= 0, H in deg) -> clamped sRGB RGBA (0..255)."""
    hr = math.radians(H_deg)
    a = C * math.cos(hr)
    b = C * math.sin(hr)

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_

    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    def _gamma(u: float) -> int:
        u = max(0.0, min(1.0, u))
        v = 12.92 * u if u <= 0.0031308 else (1.055 * (u ** (1.0 / 2.4)) - 0.055)
        return int(round(max(0.0, min(1.0, v)) * 255.0))

    return _gamma(r_lin), _gamma(g_lin), _gamma(b_lin), int(round(max(0.0, min(1.0, alpha)) * 255.0))


def _parse_color_to_rgba(raw: str) -> Tuple[int, int, int, int]:
    s = str(raw).strip()
    m = _OKLCH_RE.match(s)
    if m:
        L = float(m.group(1))
        C = float(m.group(2))
        H = float(m.group(3))
        A = float(m.group(4)) if m.group(4) is not None else 1.0
        return _oklch_to_rgba_255(L, C, H, A)
    if s.startswith("#"):
        hx = s[1:]
        if len(hx) == 6:
            return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), 255
        if len(hx) == 8:
            return int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), int(hx[6:8], 16)
    qc = QColor(s)
    return qc.red(), qc.green(), qc.blue(), qc.alpha()


def _rel_luminance(r: int, g: int, b: int) -> float:
    def _lin(c: int) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def read_windows_accent_rgb() -> Optional[Tuple[int, int, int]]:
    """Read the user's native Windows 11 DWM System Accent Color from registry."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as key:
            abgr, _ = winreg.QueryValueEx(key, "AccentColor")
            val = int(abgr) & 0xFFFFFFFF
            return (val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF)
    except Exception:
        return None


class DesignTokens:
    """Resolved runtime access to compiled W3C DTCG tokens for Qt QSS, QPainter, and OpenGL."""

    def __init__(self, project_root: Path, mode: str = "dark", use_windows_accent: bool = False):
        self.project_root = Path(project_root)
        self.mode = mode if mode in ("dark", "light") else "dark"
        self.use_windows_accent = bool(use_windows_accent)
        self._raw = self._load_flat_json()
        self._values: Dict[str, object] = {}
        self._rgba_cache: Dict[str, Tuple[int, int, int, int]] = {}
        self._rebuild_active()

    def _load_flat_json(self) -> Dict[str, Dict[str, object]]:
        p = self.project_root / "build" / "tokens.flat.json"
        if not p.exists():
            raise FileNotFoundError(f"Compiled token file missing: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    def set_theme(self, mode: Optional[str] = None, use_windows_accent: Optional[bool] = None) -> None:
        if mode is not None and mode in ("dark", "light"):
            self.mode = mode
        if use_windows_accent is not None:
            self.use_windows_accent = bool(use_windows_accent)
        self._rebuild_active()

    def _rebuild_active(self) -> None:
        key = "dark" if self.mode == "dark" else "base"
        merged = dict(self._raw.get("base", {}))
        if key != "base":
            merged.update(self._raw.get(key, {}))
        self._values = merged
        self._rgba_cache.clear()

        if self.use_windows_accent:
            win_rgb = read_windows_accent_rgb()
            if win_rgb is not None:
                r, g, b = win_rgb
                # In dark mode, lift dark accents slightly so they remain >= 4.5:1 legible on surface.base
                if self.mode == "dark" and _rel_luminance(r, g, b) < 0.22:
                    r = min(255, int(r + (255 - r) * 0.34))
                    g = min(255, int(g + (255 - g) * 0.34))
                    b = min(255, int(b + (255 - b) * 0.34))
                hov = (min(255, int(r * 1.12)), min(255, int(g * 1.12)), min(255, int(b * 1.12))) if self.mode == "dark" else (max(0, int(r * 0.88)), max(0, int(g * 0.88)), max(0, int(b * 0.88)))
                prs = (min(255, int(r * 1.22)), min(255, int(g * 1.22)), min(255, int(b * 1.22))) if self.mode == "dark" else (max(0, int(r * 0.78)), max(0, int(g * 0.78)), max(0, int(b * 0.78)))
                hx = f"#{r:02x}{g:02x}{b:02x}"
                self._values["color.action.primary"] = hx
                self._values["color.action.primary-hover"] = f"#{hov[0]:02x}{hov[1]:02x}{hov[2]:02x}"
                self._values["color.action.primary-pressed"] = f"#{prs[0]:02x}{prs[1]:02x}{prs[2]:02x}"
                self._values["color.border.focus"] = hx
                self._values["color.focus"] = hx
                self._values["stage.visor"] = hx
                self._values["timeline.playhead"] = hx
                self._values["timeline.trim-mark"] = hx
                self._values["meter.fill"] = hx
                # Auto-pick AA/AAA-maximizing text.on-action against the resolved Windows accent
                lum_bg = _rel_luminance(r, g, b)
                dk_r, dk_g, dk_b, _ = _parse_color_to_rgba(str(self._values["color.neutral-dark.0"]))
                lum_dk = _rel_luminance(dk_r, dk_g, dk_b)
                cr_dk = (max(lum_bg, lum_dk) + 0.05) / (min(lum_bg, lum_dk) + 0.05)
                cr_wh = (1.0 + 0.05) / (lum_bg + 0.05)
                self._values["color.text.on-action"] = (
                    self.hex("color.neutral-dark.0") if cr_dk >= cr_wh else self.hex("color.white")
                )

    def rgba(self, path: str) -> Tuple[int, int, int, int]:
        if path not in self._rgba_cache:
            raw = self._values[path]
            self._rgba_cache[path] = _parse_color_to_rgba(str(raw))
        return self._rgba_cache[path]

    def hex(self, path: str) -> str:
        r, g, b, a = self.rgba(path)
        if a < 255:
            return f"rgba({r}, {g}, {b}, {a / 255.0:.3f})"
        return f"#{r:02x}{g:02x}{b:02x}"

    def qcolor(self, path: str, alpha_override: Optional[int] = None) -> QColor:
        r, g, b, a = self.rgba(path)
        return QColor(r, g, b, a if alpha_override is None else int(alpha_override))

    def gl_rgb(self, path: str) -> Tuple[float, float, float]:
        r, g, b, _ = self.rgba(path)
        return (r / 255.0, g / 255.0, b / 255.0)

    def gl_rgba(self, path: str, alpha: float = 1.0) -> Tuple[float, float, float, float]:
        r, g, b, a = self.rgba(path)
        return (r / 255.0, g / 255.0, b / 255.0, alpha * (a / 255.0))

    def dim(self, path: str) -> str:
        return str(self._values[path])

    def px(self, path: str) -> int:
        raw = str(self._values[path]).strip().lower().replace("px", "")
        return int(round(float(raw)))

    def font_primary(self, role: str) -> str:
        fams = self._values.get(f"font.family.{role}", ["Segoe UI"])
        if isinstance(fams, list) and fams:
            return str(fams[0])
        return str(fams)

    def font_css(self, role: str) -> str:
        fams = self._values.get(f"font.family.{role}", ["Segoe UI"])
        if isinstance(fams, list):
            return ", ".join(f'"{f}"' if " " in f else f for f in fams)
        return f'"{fams}"'

    def type_spec(self, role: str) -> Dict[str, object]:
        val = self._values.get(f"typography.{role}", {})
        return dict(val) if isinstance(val, dict) else {}
