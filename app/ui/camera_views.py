"""Token-Driven Live & Playback RGB (with WholeBody 133 + Kinect 25 Overlay) and Depth Monitors."""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.skeleton_def import KINECT_BONES, WB
from app.ui.tokens import DesignTokens


_WB_BODY_EDGES = [
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 18), (15, 19),
    (16, 20), (16, 21), (16, 22),
    (0, 1), (0, 2), (1, 3), (2, 4),
]

_HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def _tok_bgr(tokens: DesignTokens, path: str) -> tuple[int, int, int]:
    r, g, b, _ = tokens.rgba(path)
    return (b, g, r)


def _draw_rgb_overlays(
    bgr: np.ndarray,
    tokens: DesignTokens,
    kinect_2d: Optional[np.ndarray],
    kinect_state: Optional[np.ndarray],
    wb_2d: Optional[np.ndarray],
    wb_scores: Optional[np.ndarray],
    show_kinect: bool = True,
    show_ai: bool = True,
) -> np.ndarray:
    h_in, w_in = bgr.shape[:2]
    pw, ph = 960, 540
    sx, sy = pw / float(w_in), ph / float(h_in)
    img = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    c_kin = _tok_bgr(tokens, "stage.kinect-wire")
    c_ai = _tok_bgr(tokens, "color.action.primary")
    c_hl = _tok_bgr(tokens, "stage.limb-left")
    c_hr = _tok_bgr(tokens, "stage.limb-right")
    c_ok = _tok_bgr(tokens, "color.status.success.fill")

    if show_kinect and kinect_2d is not None:
        pts = kinect_2d * np.array([sx, sy], dtype=np.float32)
        for a, b in KINECT_BONES:
            if kinect_state is not None and (kinect_state[a] == 0 or kinect_state[b] == 0):
                continue
            pa, pb = pts[a], pts[b]
            if pa[0] > 0 and pb[0] > 0:
                cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), c_kin, 2, cv2.LINE_AA)
        for i in range(len(pts)):
            if kinect_state is not None and kinect_state[i] == 0:
                continue
            if pts[i, 0] > 0:
                cv2.circle(img, (int(pts[i, 0]), int(pts[i, 1])), 3, c_kin, -1, cv2.LINE_AA)

    if show_ai and wb_2d is not None and wb_scores is not None:
        pts = wb_2d * np.array([sx, sy], dtype=np.float32)
        thr = 0.25
        for a, b in _WB_BODY_EDGES:
            if wb_scores[a] > thr and wb_scores[b] > thr:
                cv2.line(img, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])), c_ai, 2, cv2.LINE_AA)
        for h0, col in ((WB["l_hand_start"], c_hl), (WB["r_hand_start"], c_hr)):
            for a, b in _HAND_EDGES:
                ia, ib = h0 + a, h0 + b
                if wb_scores[ia] > 0.22 and wb_scores[ib] > 0.22:
                    cv2.line(img, (int(pts[ia, 0]), int(pts[ia, 1])), (int(pts[ib, 0]), int(pts[ib, 1])), col, 1, cv2.LINE_AA)
        for fi in range(WB["face_start"], WB["face_end"]):
            if wb_scores[fi] > 0.25:
                cv2.circle(img, (int(pts[fi, 0]), int(pts[fi, 1])), 1, c_ok, -1)

    return img


def render_depth_preview(
    depth: np.ndarray,
    tokens: DesignTokens,
    body_index: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render 512x424 uint16 depth (mm) with matte studio palette & crisp silhouette edge."""
    valid = (depth >= 400) & (depth <= 4800)
    norm = np.zeros_like(depth, dtype=np.uint8)
    clipped = np.clip(depth.astype(np.float32), 500.0, 4500.0)
    norm[valid] = np.clip((1.0 - (clipped[valid] - 500.0) / 4000.0) * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    colored[~valid] = _tok_bgr(tokens, "color.surface.sunken")

    if body_index is not None:
        fg = (body_index != 255).astype(np.uint8) * 255
        if np.any(fg):
            edges = cv2.Canny(fg, 50, 150)
            colored[edges > 0] = _tok_bgr(tokens, "color.action.primary")
    return colored


class VideoMonitorWidget(QWidget):
    """Aspect-preserving native video monitor styled strictly from DesignTokens."""

    def __init__(self, title: str, tokens: DesignTokens, parent=None):
        super().__init__(parent)
        self._title = title
        self.tokens = tokens
        self._pixmap: Optional[QPixmap] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.lbl_title = QLabel(title)
        self.lbl_title.setFixedHeight(26)
        self.lbl_title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.lbl_img = QLabel("No signal")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.lbl_img.setMinimumSize(180, 110)

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_img, 1)
        self._apply_tokens()

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self._apply_tokens()

    def _apply_tokens(self) -> None:
        t = self.tokens
        self.lbl_title.setStyleSheet(
            f"background-color: {t.hex('color.surface.raised')}; "
            f"color: {t.hex('color.text.secondary')}; "
            f"font-family: {t.font_css('display')}; font-weight: 600; font-size: 11px; "
            f"padding: 0px 12px; border-bottom: 1px solid {t.hex('color.border.subtle')};"
        )
        self.lbl_img.setStyleSheet(
            f"background-color: {t.hex('color.surface.sunken')}; "
            f"color: {t.hex('color.text.tertiary')}; font-family: {t.font_css('mono')}; font-size: 11px;"
        )

    def set_bgr_image(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None or bgr.size == 0:
            self._pixmap = None
            self.lbl_img.setPixmap(QPixmap())
            self.lbl_img.setText("No signal")
            return
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._rescale()

    def set_rgb_with_overlay(
        self,
        bgr: np.ndarray,
        kinect_2d: Optional[np.ndarray] = None,
        kinect_state: Optional[np.ndarray] = None,
        wb_2d: Optional[np.ndarray] = None,
        wb_scores: Optional[np.ndarray] = None,
        show_kinect: bool = True,
        show_ai: bool = True,
    ) -> None:
        drawn = _draw_rgb_overlays(
            bgr, self.tokens, kinect_2d, kinect_state, wb_2d, wb_scores,
            show_kinect=show_kinect, show_ai=show_ai,
        )
        self.set_bgr_image(drawn)

    def set_depth_frame(self, depth: np.ndarray, body_index: Optional[np.ndarray] = None) -> None:
        vis = render_depth_preview(depth, self.tokens, body_index)
        self.set_bgr_image(vis)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._rescale()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        sz = self.lbl_img.size()
        if sz.width() > 8 and sz.height() > 8:
            self.lbl_img.setPixmap(
                self._pixmap.scaled(sz, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
