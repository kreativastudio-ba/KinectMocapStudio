"""Native Windows 11 DWM Fluent Chrome Integration (Titlebar, Border, Rounded Corners).

Syncs the OS window caption bar and 1px frame directly to our compiled DTCG tokens so
Kinect Mocap Studio feels genuinely native on Windows 11 without fragile frameless hacks.
"""

from __future__ import annotations

import ctypes
import sys

from app.ui.tokens import DesignTokens


def _rgb_to_colorref(r: int, g: int, b: int) -> int:
    # Win32 COLORREF is 0x00BBGGRR
    return (int(r) & 0xFF) | ((int(g) & 0xFF) << 8) | ((int(b) & 0xFF) << 16)


def apply_windows11_fluent_chrome(widget, tokens: DesignTokens) -> None:
    """Apply Windows 11 DWM immersive dark mode, rounded corners, caption & border color from tokens."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi

        # 1. Immersive Dark Mode (DWMWA_USE_IMMERSIVE_DARK_MODE = 20)
        dark_val = ctypes.c_int(1 if tokens.mode == "dark" else 0)
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val))

        # 2. Rounded Window Corners (DWMWA_WINDOW_CORNER_PREFERENCE = 33, DWMWCP_ROUND = 2)
        corner = ctypes.c_int(2)
        dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(corner), ctypes.sizeof(corner))

        # 3. Caption / Titlebar Color (DWMWA_CAPTION_COLOR = 35) -> color.surface.base
        cr, cg, cb, _ = tokens.rgba("color.surface.base")
        cap_col = ctypes.c_uint32(_rgb_to_colorref(cr, cg, cb))
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(cap_col), ctypes.sizeof(cap_col))

        # 4. Caption Text Color (DWMWA_TEXT_COLOR = 36) -> color.text.primary
        tr, tg, tb, _ = tokens.rgba("color.text.primary")
        txt_col = ctypes.c_uint32(_rgb_to_colorref(tr, tg, tb))
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(txt_col), ctypes.sizeof(txt_col))

        # 5. Subtle Frame Border Color (DWMWA_BORDER_COLOR = 34) -> color.border.subtle
        br, bg, bb, _ = tokens.rgba("color.border.subtle")
        brd_col = ctypes.c_uint32(_rgb_to_colorref(br, bg, bb))
        dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(brd_col), ctypes.sizeof(brd_col))
    except Exception:
        pass
