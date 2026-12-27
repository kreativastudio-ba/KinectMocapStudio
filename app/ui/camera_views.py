"""Live & Playback RGB (with WholeBody 133 + Kinect 25 Overlay) and Depth/Silhouette Monitors."""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.skeleton_def import KINECT_BONES, WB


# WholeBody 133 2D skeleton edges for crisp RGB camera overlay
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


def _draw_rgb_overlays(
    bgr: np.ndarray,
    kinect_2d: Optional[np.ndarray],
    kinect_state: Optional[np.ndarray],
    wb_2d: Optional[np.ndarray],
    wb_scores: Optional[np.ndarray],
    show_kinect: bool = True,
    show_ai: bool = True,
) -> np.ndarray:
    # Work on a clean 960x540 preview copy for blazing 60 FPS Qt rendering
    h_in, w_in = bgr.shape[:2]
    pw, ph = 960, 540
    sx, sy = pw / float(w_in), ph / float(h_in)
    img = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    if show_kinect and kinect_2d is not None:
        pts = kinect_2d * np.array([sx, sy], dtype=np.float32)
        for a, b in KINECT_BONES:
            if kinect_state is not None and (kinect_state[a] == 0 or kinect_state[b] == 0):
                continue
            pa, pb = pts[a], pts[b]
            if pa[0] > 0 and pb[0] > 0:
                cv2.line(
                    img,
                    (int(pa[0]), int(pa[1])),
                    (int(pb[0]), int(pb[1])),
                    (35, 185, 255),  # Amber BGR
                    2,
                    cv2.LINE_AA,
                )
        for i in range(len(pts)):
            if kinect_state is not None and kinect_state[i] == 0:
                continue
            if pts[i, 0] > 0:
                cv2.circle(img, (int(pts[i, 0]), int(pts[i, 1])), 3, (60, 220, 255), -1, cv2.LINE_AA)

    if show_ai and wb_2d is not None and wb_scores is not None:
        pts = wb_2d * np.array([sx, sy], dtype=np.float32)
        thr = 0.25
        # Body + feet
        for a, b in _WB_BODY_EDGES:
            if wb_scores[a] > thr and wb_scores[b] > thr:
                cv2.line(
                    img,
                    (int(pts[a, 0]), int(pts[a, 1])),
                    (int(pts[b, 0]), int(pts[b, 1])),
                    (255, 220, 20),  # Cyan BGR
                    2,
                    cv2.LINE_AA,
                )
        # Left & Right Hands (21 joints each!)
        for h0, col in ((WB["l_hand_start"], (255, 235, 40)), (WB["r_hand_start"], (140, 105, 255))):
            for a, b in _HAND_EDGES:
                ia, ib = h0 + a, h0 + b
                if wb_scores[ia] > 0.22 and wb_scores[ib] > 0.22:
                    cv2.line(
                        img,
                        (int(pts[ia, 0]), int(pts[ia, 1])),
                        (int(pts[ib, 0]), int(pts[ib, 1])),
                        col,
                        1,
                        cv2.LINE_AA,
                    )
        # 68 Face landmarks
        for fi in range(WB["face_start"], WB["face_end"]):
            if wb_scores[fi] > 0.25:
                cv2.circle(img, (int(pts[fi, 0]), int(pts[fi, 1])), 1, (120, 255, 160), -1)

    return img


def render_depth_preview(depth: np.ndarray, body_index: Optional[np.ndarray] = None) -> np.ndarray:
    """Render 512x424 uint16 depth (mm) into a crisp studio colormap with foreground silhouette highlight."""
    valid = (depth >= 400) & (depth <= 4800)
    norm = np.zeros_like(depth, dtype=np.uint8)
    clipped = np.clip(depth.astype(np.float32), 500.0, 4500.0)
    # Near = bright warm, Far = deep cool blue
    norm[valid] = np.clip((1.0 - (clipped[valid] - 500.0) / 4000.0) * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    colored[~valid] = (18, 22, 28)

    if body_index is not None:
        fg = (body_index != 255).astype(np.uint8) * 255
        if np.any(fg):
            edges = cv2.Canny(fg, 50, 150)
            colored[edges > 0] = (255, 245, 80)  # Crisp cyan silhouette outline!
    return colored


class VideoMonitorWidget(QWidget):
    """Aspect-preserving native image monitor for RGB or Depth feed."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._title = title
        self._pixmap: Optional[QPixmap] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet(
            "background-color: #0e1116; color: #7cc4ff; font-weight: 700; "
            "font-size: 11px; padding: 3px 8px; border-bottom: 1px solid #232833;"
        )
        self.lbl_img = QLabel("No Signal")
        self.lbl_img.setAlignment(Qt.AlignCenter)
        self.lbl_img.setStyleSheet("background-color: #0b0d11; color: #546275;")
        self.lbl_img.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.lbl_img.setMinimumSize(180, 120)

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_img, 1)

    def set_bgr_image(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None or bgr.size == 0:
            self._pixmap = None
            self.lbl_img.setPixmap(QPixmap())
            self.lbl_img.setText("No Signal")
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
            bgr, kinect_2d, kinect_state, wb_2d, wb_scores, show_kinect=show_kinect, show_ai=show_ai
        )
        self.set_bgr_image(drawn)

    def set_depth_frame(self, depth: np.ndarray, body_index: Optional[np.ndarray] = None) -> None:
        vis = render_depth_preview(depth, body_index)
        self.set_bgr_image(vis)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        sz = self.lbl_img.size()
        if sz.width() > 4 and sz.height() > 4:
            self.lbl_img.setPixmap(
                self._pixmap.scaled(sz, Qt.KeepAspectRatio, Qt.FastTransformation)
            )
