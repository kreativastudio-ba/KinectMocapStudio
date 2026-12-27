"""Hardware-Accelerated Native OpenGL 3D Mocap Studio Viewport (PySide6 QOpenGLWidget)."""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from OpenGL import GL, GLU

from app.skeleton_def import BONE_INDEX, KINECT_BONES, STUDIO_BONES


class Viewport3D(QOpenGLWidget):
    """Real-time 60 FPS native OpenGL 3D stage for skeletons, foot-lock rings, and RGB-D point clouds."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setFocusPolicy(Qt.StrongFocus)

        # Orbit camera state (Y-up studio world space)
        self._yaw = 28.0       # degrees around Y
        self._pitch = 18.0     # degrees elevation
        self._dist = 3.2       # meters
        self._target = np.array([0.0, 0.92, 0.0], dtype=np.float64)
        self._last_pos = None
        self._drag_btn = None

        # Render toggles
        self.show_grid = True
        self.show_point_cloud = True
        self.show_solved_skeleton = True
        self.show_kinect_skeleton = True
        self.show_fingers = True
        self.show_sensor_frustum = True

        # Scene data
        self._solved_heads: Optional[np.ndarray] = None   # (52, 3) float32
        self._solved_tails: Optional[np.ndarray] = None   # (52, 3) float32
        self._foot_contacts: Optional[np.ndarray] = None  # (2,) float32
        self._kinect_joints: Optional[np.ndarray] = None  # (25, 3) float32 world space
        self._kinect_states: Optional[np.ndarray] = None  # (25,) int32
        self._pc_xyz: Optional[np.ndarray] = None         # (M, 3) float32 world space
        self._pc_rgb: Optional[np.ndarray] = None         # (M, 3) uint8
        self._sensor_pos = np.array([0.0, 1.35, 2.45], dtype=np.float32)

        # HUD overlay state
        self._hud_mode = "LIVE CAPTURE"
        self._hud_sub = "Kinect v2 + RTX 3060 WholeBody Studio"
        self._countdown_text = ""
        self._is_recording = False
        self._rec_text = ""

    # --- Public Data Setters ---
    def set_solved_pose(
        self,
        heads: Optional[np.ndarray],
        tails: Optional[np.ndarray],
        foot_contacts: Optional[np.ndarray] = None,
    ) -> None:
        self._solved_heads = None if heads is None else np.ascontiguousarray(heads, dtype=np.float32)
        self._solved_tails = None if tails is None else np.ascontiguousarray(tails, dtype=np.float32)
        self._foot_contacts = None if foot_contacts is None else np.asarray(foot_contacts, dtype=np.float32)
        self.update()

    def set_kinect_skeleton(
        self, joints_world: Optional[np.ndarray], states: Optional[np.ndarray] = None
    ) -> None:
        self._kinect_joints = (
            None if joints_world is None else np.ascontiguousarray(joints_world, dtype=np.float32)
        )
        self._kinect_states = states
        self.update()

    def set_point_cloud(self, xyz_world: Optional[np.ndarray], rgb: Optional[np.ndarray]) -> None:
        if xyz_world is None or rgb is None or len(xyz_world) == 0:
            self._pc_xyz = None
            self._pc_rgb = None
        else:
            self._pc_xyz = np.ascontiguousarray(xyz_world, dtype=np.float32)
            self._pc_rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.update()

    def set_sensor_height(self, height_m: float, dist_m: float = 2.45) -> None:
        self._sensor_pos = np.array([0.0, float(np.clip(height_m, 0.3, 2.8)), dist_m], dtype=np.float32)

    def set_hud(
        self,
        mode: str,
        subtitle: str = "",
        countdown: str = "",
        recording: bool = False,
        rec_text: str = "",
    ) -> None:
        self._hud_mode = mode
        self._hud_sub = subtitle
        self._countdown_text = countdown
        self._is_recording = recording
        self._rec_text = rec_text
        self.update()

    def set_view_preset(self, preset: str) -> None:
        if preset == "front":
            self._yaw, self._pitch, self._dist = 0.0, 10.0, 3.0
        elif preset == "side":
            self._yaw, self._pitch, self._dist = 90.0, 10.0, 3.0
        elif preset == "top":
            self._yaw, self._pitch, self._dist = 0.0, 82.0, 3.6
        else:  # 3/4 default
            self._yaw, self._pitch, self._dist = 28.0, 18.0, 3.2
        self._target = np.array([0.0, 0.92, 0.0], dtype=np.float64)
        self.update()

    # --- OpenGL Lifecycle ---
    def initializeGL(self) -> None:
        GL.glClearColor(0.068, 0.078, 0.098, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)

    def resizeGL(self, w: int, h: int) -> None:
        GL.glViewport(0, 0, max(1, w), max(1, h))

    def paintGL(self) -> None:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        w = max(1, self.width())
        h = max(1, self.height())

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(44.0, float(w) / float(h), 0.05, 45.0)

        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        ex = self._target[0] + self._dist * math.cos(pitch_r) * math.sin(yaw_r)
        ey = self._target[1] + self._dist * math.sin(pitch_r)
        ez = self._target[2] + self._dist * math.cos(pitch_r) * math.cos(yaw_r)
        GLU.gluLookAt(ex, ey, ez, self._target[0], self._target[1], self._target[2], 0.0, 1.0, 0.0)

        if self.show_grid:
            self._draw_floor_grid()
        if self.show_sensor_frustum:
            self._draw_kinect_sensor()
        if self.show_point_cloud and self._pc_xyz is not None and self._pc_rgb is not None:
            self._draw_point_cloud()
        if self.show_kinect_skeleton and self._kinect_joints is not None:
            self._draw_kinect_skeleton()
        if self.show_solved_skeleton and self._solved_heads is not None and self._solved_tails is not None:
            self._draw_solved_skeleton()

        # Paint crisp 2D studio HUD overlay on top using QPainter
        self._draw_hud_overlay()

    def _draw_floor_grid(self) -> None:
        # Subtle floor stage quad
        GL.glBegin(GL.GL_QUADS)
        GL.glColor4f(0.09, 0.105, 0.135, 0.85)
        s = 3.0
        GL.glVertex3f(-s, -0.002, -s)
        GL.glVertex3f(s, -0.002, -s)
        GL.glVertex3f(s, -0.002, s)
        GL.glVertex3f(-s, -0.002, s)
        GL.glEnd()

        # Metric grid lines (0.5m steps)
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        for i in range(-6, 7):
            v = i * 0.5
            is_major = (i % 2 == 0)
            if i == 0:
                GL.glColor4f(0.24, 0.34, 0.45, 0.9)
            elif is_major:
                GL.glColor4f(0.18, 0.22, 0.28, 0.85)
            else:
                GL.glColor4f(0.13, 0.155, 0.20, 0.65)
            GL.glVertex3f(v, 0.0, -s)
            GL.glVertex3f(v, 0.0, s)
            GL.glVertex3f(-s, 0.0, v)
            GL.glVertex3f(s, 0.0, v)
        GL.glEnd()

        # Origin RGB triad (0.35m)
        GL.glLineWidth(2.2)
        GL.glBegin(GL.GL_LINES)
        GL.glColor3f(0.95, 0.32, 0.36); GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0.35, 0.002, 0)  # +X Left
        GL.glColor3f(0.28, 0.90, 0.48); GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0, 0.352, 0)    # +Y Up
        GL.glColor3f(0.25, 0.68, 1.00); GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0, 0.002, 0.35) # +Z Front
        GL.glEnd()

    def _draw_kinect_sensor(self) -> None:
        sx, sy, sz = float(self._sensor_pos[0]), float(self._sensor_pos[1]), float(self._sensor_pos[2])
        GL.glLineWidth(1.5)
        GL.glColor4f(0.25, 0.72, 0.95, 0.45)
        # Small sensor bar + frustum pointing toward -Z (origin)
        bw, bh = 0.13, 0.035
        GL.glBegin(GL.GL_LINE_LOOP)
        GL.glVertex3f(sx - bw, sy - bh, sz)
        GL.glVertex3f(sx + bw, sy - bh, sz)
        GL.glVertex3f(sx + bw, sy + bh, sz)
        GL.glVertex3f(sx - bw, sy + bh, sz)
        GL.glEnd()

        GL.glColor4f(0.20, 0.65, 0.90, 0.22)
        fw, fh, fz = 0.45, 0.32, sz - 0.75
        GL.glBegin(GL.GL_LINES)
        for dx, dy in [(-fw, -fh), (fw, -fh), (fw, fh), (-fw, fh)]:
            GL.glVertex3f(sx, sy, sz)
            GL.glVertex3f(sx + dx, sy + dy, fz)
        GL.glEnd()

    def _draw_point_cloud(self) -> None:
        GL.glPointSize(2.6)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._pc_xyz)
        GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 0, self._pc_rgb)
        GL.glDrawArrays(GL.GL_POINTS, 0, len(self._pc_xyz))
        GL.glDisableClientState(GL.GL_COLOR_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    def _draw_kinect_skeleton(self) -> None:
        pts = self._kinect_joints
        st = self._kinect_states
        # Slightly dimmed amber when solved rig is also visible; crisp cyan when solo
        both = self.show_solved_skeleton and self._solved_heads is not None
        GL.glLineWidth(2.2 if both else 4.0)
        GL.glBegin(GL.GL_LINES)
        for a, b in KINECT_BONES:
            if st is not None and (st[a] == 0 or st[b] == 0):
                continue
            if both:
                GL.glColor4f(0.96, 0.65, 0.14, 0.55)
            else:
                GL.glColor4f(0.15, 0.86, 1.00, 0.95)
            GL.glVertex3fv(pts[a])
            GL.glVertex3fv(pts[b])
        GL.glEnd()

        GL.glPointSize(5.5 if both else 8.0)
        GL.glBegin(GL.GL_POINTS)
        for i in range(len(pts)):
            if st is not None and st[i] == 0:
                continue
            if both:
                GL.glColor4f(1.0, 0.78, 0.25, 0.65)
            else:
                GL.glColor4f(1.0, 0.95, 0.80, 1.0)
            GL.glVertex3fv(pts[i])
        GL.glEnd()

    def _draw_solved_skeleton(self) -> None:
        heads = self._solved_heads
        tails = self._solved_tails

        # Body bones (thick) + Finger bones (refined)
        for pass_fingers in (False, True):
            if pass_fingers and not self.show_fingers:
                continue
            GL.glLineWidth(2.0 if pass_fingers else 4.8)
            GL.glBegin(GL.GL_LINES)
            for i, b in enumerate(STUDIO_BONES):
                if b.is_finger != pass_fingers:
                    continue
                if b.name.startswith("Left"):
                    GL.glColor4f(0.05, 0.88, 1.00, 0.98)
                elif b.name.startswith("Right"):
                    GL.glColor4f(1.00, 0.40, 0.56, 0.98)
                else:
                    GL.glColor4f(0.98, 0.80, 0.24, 0.98)
                GL.glVertex3fv(heads[i])
                GL.glVertex3fv(tails[i])
            GL.glEnd()

        # Joint spheres / dots
        GL.glPointSize(8.0)
        GL.glBegin(GL.GL_POINTS)
        for i, b in enumerate(STUDIO_BONES):
            if b.is_finger:
                continue
            GL.glColor4f(0.96, 0.98, 1.0, 1.0)
            GL.glVertex3fv(heads[i])
        GL.glEnd()

        if self.show_fingers:
            GL.glPointSize(4.0)
            GL.glBegin(GL.GL_POINTS)
            for i, b in enumerate(STUDIO_BONES):
                if not b.is_finger:
                    continue
                GL.glColor4f(0.85, 0.95, 1.0, 0.9)
                GL.glVertex3fv(tails[i])
            GL.glEnd()

        # Draw Foot-Lock Ground Contact Rings on Y = 0.004
        if self._foot_contacts is not None and len(self._foot_contacts) >= 2:
            for side_i, bname in ((0, "LeftFoot"), (1, "RightFoot")):
                strength = float(self._foot_contacts[side_i])
                if strength > 0.25:
                    fp = heads[BONE_INDEX[bname]]
                    self._draw_floor_ring(float(fp[0]), float(fp[2]), 0.11, strength)

    @staticmethod
    def _draw_floor_ring(cx: float, cz: float, radius: float, alpha: float) -> None:
        GL.glLineWidth(2.6)
        GL.glColor4f(0.18, 0.94, 0.55, min(1.0, alpha))
        GL.glBegin(GL.GL_LINE_LOOP)
        for k in range(28):
            a = 2.0 * math.pi * k / 28.0
            GL.glVertex3f(cx + math.cos(a) * radius, 0.005, cz + math.sin(a) * radius)
        GL.glEnd()

    def _draw_hud_overlay(self) -> None:
        GL.glDisable(GL.GL_DEPTH_TEST)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # Top-left status pill
        badge_color = QColor("#ff2e55") if self._is_recording else QColor("#0c2e3d")
        border_color = QColor("#ff7792") if self._is_recording else QColor("#00c4ee")
        p.setPen(border_color)
        p.setBrush(badge_color)
        p.drawRoundedRect(12, 12, 168, 26, 6, 6)
        p.setPen(QColor("#ffffff"))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        lbl = self._rec_text if self._is_recording and self._rec_text else self._hud_mode
        p.drawText(22, 29, lbl)

        if self._hud_sub:
            p.setPen(QColor("#9cb0c9"))
            p.setFont(QFont("Consolas", 9))
            p.drawText(14, 54, self._hud_sub)

        # Bottom-left orbit controls hint
        p.setPen(QColor("#5e6d82"))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(12, self.height() - 10, "LMB: Orbit  •  RMB/Shift: Pan  •  Scroll: Zoom")

        # Giant room-readable Countdown overlay!
        if self._countdown_text:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 140))
            p.drawRect(0, 0, self.width(), self.height())
            p.setPen(QColor("#fbbf24"))
            p.setFont(QFont("Segoe UI", 96, QFont.Bold))
            p.drawText(self.rect(), Qt.AlignCenter, self._countdown_text)

        p.end()
        GL.glEnable(GL.GL_DEPTH_TEST)

    # --- Orbit / Pan / Zoom Mouse Interaction ---
    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_pos = event.position()
        self._drag_btn = event.button()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is None:
            return
        cur = event.position()
        dx = float(cur.x() - self._last_pos.x())
        dy = float(cur.y() - self._last_pos.y())
        self._last_pos = cur

        panning = (
            self._drag_btn in (Qt.RightButton, Qt.MiddleButton)
            or (self._drag_btn == Qt.LeftButton and bool(event.modifiers() & Qt.ShiftModifier))
        )
        if panning:
            yaw_r = math.radians(self._yaw)
            right = np.array([math.cos(yaw_r), 0.0, -math.sin(yaw_r)])
            up = np.array([0.0, 1.0, 0.0])
            scale = self._dist * 0.0018
            self._target = self._target - right * (dx * scale) + up * (dy * scale)
        elif self._drag_btn == Qt.LeftButton:
            self._yaw -= dx * 0.45
            self._pitch = float(np.clip(self._pitch + dy * 0.35, -35.0, 85.0))
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_pos = None
        self._drag_btn = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.13
        self._dist = float(np.clip(self._dist * factor, 0.6, 14.0))
        self.update()
