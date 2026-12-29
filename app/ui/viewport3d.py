"""Token-Driven OpenGL 3D Motion-Capture Stage Viewport (PySide6 QOpenGLWidget).

Styled as a matte studio calibration volume: clay-sculpted articulated mannequin, quiet metric
floor grid, compact Kinect sensor indicator, grounded foot-contact rings, and Cascadia Mono
tabular viewfinder HUD — zero neon wires, zero hardcoded colors.
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QMouseEvent, QPainter, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from OpenGL import GL, GLU

from app.skeleton_def import BONE_INDEX, KINECT_BONES, STUDIO_BONES
from app.ui.tokens import DesignTokens


class _ViewportHudOverlay(QWidget):
    """Crisp native DirectWrite / QPainter ARRI viewfinder HUD overlaid atop pure OpenGL."""

    def __init__(self, vp: "Viewport3D"):
        super().__init__(vp)
        self._vp = vp
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:
        vp = self._vp
        t = vp.tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        mono = t.font_primary("mono")
        disp = t.font_primary("display")

        if vp._is_recording:
            p.setPen(Qt.NoPen)
            p.setBrush(t.qcolor("color.status.danger.fill"))
            lbl = vp._rec_text or "REC"
            p.setFont(QFont(mono, 9, QFont.Bold))
            tw = p.fontMetrics().horizontalAdvance(lbl) + 28
            p.drawRoundedRect(14, 12, tw, 24, 4, 4)
            p.setBrush(t.qcolor("color.text.on-destructive"))
            p.drawEllipse(22, 20, 8, 8)
            p.setPen(t.qcolor("color.text.on-destructive"))
            p.drawText(36, 28, lbl)
            sub_y = 50
        else:
            p.setPen(t.qcolor("color.text.primary"))
            p.setFont(QFont(mono, 9, QFont.DemiBold))
            p.drawText(14, 24, vp._hud_mode)
            sub_y = 40

        if vp._hud_sub:
            p.setPen(t.qcolor("color.text.secondary"))
            p.setFont(QFont(mono, 9))
            p.drawText(14, sub_y, vp._hud_sub)

        if vp._warning_text:
            p.setFont(QFont(mono, 9, QFont.DemiBold))
            tw = p.fontMetrics().horizontalAdvance(vp._warning_text) + 20
            rx = max(200, self.width() - tw - 14)
            p.setPen(t.qcolor("color.border.subtle"))
            p.setBrush(t.qcolor("color.status.warning.surface", 235))
            p.drawRoundedRect(rx, 12, tw, 24, 4, 4)
            p.setPen(t.qcolor("color.status.warning.text"))
            p.drawText(rx + 10, 28, vp._warning_text)

        p.setPen(t.qcolor("color.text.tertiary"))
        p.setFont(QFont(mono, 8))
        p.drawText(14, self.height() - 10, "LMB Orbit   RMB Pan   Wheel Zoom")

        if vp._countdown_text:
            p.setPen(Qt.NoPen)
            p.setBrush(t.qcolor("color.scrim"))
            p.drawRect(self.rect())
            p.setPen(t.qcolor("color.action.primary"))
            p.setFont(QFont(disp, 96, QFont.Bold))
            p.drawText(self.rect(), Qt.AlignCenter, vp._countdown_text)

        p.end()


class Viewport3D(QOpenGLWidget):
    """Hardware-accelerated 60 FPS OpenGL 3D stage driven strictly by DesignTokens."""

    def __init__(self, tokens: DesignTokens, parent=None):
        super().__init__(parent)
        self.tokens = tokens
        self.setMinimumSize(420, 320)
        self.setFocusPolicy(Qt.StrongFocus)

        # Orbit camera state (Y-up studio world space)
        self._yaw = 26.0
        self._pitch = 16.0
        self._dist = 3.25
        self._target = np.array([0.0, 0.92, 0.0], dtype=np.float64)
        self._last_pos = None
        self._drag_btn = None

        # Render toggles
        self.show_grid = True
        self.show_point_cloud = True
        self.show_mannequin = True
        self.show_solved_skeleton = True
        self.show_kinect_skeleton = False
        self.show_fingers = True
        self.show_sensor_frustum = True

        # Scene data
        self._solved_heads: Optional[np.ndarray] = None
        self._solved_tails: Optional[np.ndarray] = None
        self._solved_quats: Optional[np.ndarray] = None
        self._foot_contacts: Optional[np.ndarray] = None
        self._kinect_joints: Optional[np.ndarray] = None
        self._kinect_states: Optional[np.ndarray] = None
        self._pc_xyz: Optional[np.ndarray] = None
        self._pc_rgb: Optional[np.ndarray] = None
        self._sensor_pos = np.array([0.0, 1.35, 2.45], dtype=np.float32)
        self._quadric = None

        # Viewfinder HUD state
        self._hud_mode = "CAPTURE"
        self._hud_sub = ""
        self._countdown_text = ""
        self._is_recording = False
        self._rec_text = ""
        self._warning_text = ""

        # Transparent mouse-passthrough native 2D HUD overlay
        self._hud_overlay = _ViewportHudOverlay(self)
        self._hud_overlay.setGeometry(self.rect())
        self._hud_overlay.show()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_hud_overlay"):
            self._hud_overlay.setGeometry(self.rect())

    def set_tokens(self, tokens: DesignTokens) -> None:
        self.tokens = tokens
        self.update()
        if hasattr(self, "_hud_overlay"):
            self._hud_overlay.update()

    # --- Public Data Setters ---
    def set_solved_pose(
        self,
        heads: Optional[np.ndarray],
        tails: Optional[np.ndarray],
        foot_contacts: Optional[np.ndarray] = None,
        local_quats: Optional[np.ndarray] = None,
    ) -> None:
        self._solved_heads = None if heads is None else np.ascontiguousarray(heads, dtype=np.float32)
        self._solved_tails = None if tails is None else np.ascontiguousarray(tails, dtype=np.float32)
        self._foot_contacts = None if foot_contacts is None else np.asarray(foot_contacts, dtype=np.float32)
        self._solved_quats = None if local_quats is None else np.asarray(local_quats, dtype=np.float32)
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
        warning: str = "",
    ) -> None:
        self._hud_mode = mode
        self._hud_sub = subtitle
        self._countdown_text = countdown
        self._is_recording = recording
        self._rec_text = rec_text
        self._warning_text = warning
        self.update()
        if hasattr(self, "_hud_overlay"):
            self._hud_overlay.update()

    def set_view_preset(self, preset: str) -> None:
        if preset == "front":
            self._yaw, self._pitch, self._dist = 0.0, 10.0, 3.05
        elif preset == "side":
            self._yaw, self._pitch, self._dist = 90.0, 10.0, 3.05
        elif preset == "top":
            self._yaw, self._pitch, self._dist = 0.0, 82.0, 3.6
        else:
            self._yaw, self._pitch, self._dist = 26.0, 16.0, 3.25
        self._target = np.array([0.0, 0.92, 0.0], dtype=np.float64)
        self.update()

    # --- OpenGL Lifecycle ---
    def initializeGL(self) -> None:
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)
        GL.glShadeModel(GL.GL_SMOOTH)
        GL.glEnable(GL.GL_NORMALIZE)
        # Neutral three-point-inspired studio key light
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [2.4, 4.2, 3.2, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.34, 0.34, 0.35, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.84, 0.83, 0.82, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, [0.22, 0.22, 0.22, 1.0])
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        self._quadric = GLU.gluNewQuadric()
        GLU.gluQuadricNormals(self._quadric, GLU.GLU_SMOOTH)

    def resizeGL(self, w: int, h: int) -> None:
        GL.glViewport(0, 0, max(1, w), max(1, h))

    def paintGL(self) -> None:
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        # Preserve FBO alpha = 1.0 so Qt6 premultiplied composition never wraps RGB on translucent primitives
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glEnable(GL.GL_POINT_SMOOTH)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_TEXTURE_2D)

        bg_r, bg_g, bg_b = self.tokens.gl_rgb("stage.bg")
        GL.glClearColor(bg_r, bg_g, bg_b, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        dpr = float(self.devicePixelRatioF())
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        GL.glViewport(0, 0, w, h)

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(42.0, float(w) / float(h), 0.05, 45.0)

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
        if self._kinect_joints is not None and (self.show_kinect_skeleton or self._solved_heads is None):
            self._draw_kinect_skeleton()
        if self.show_mannequin and self._solved_heads is not None and self._solved_tails is not None:
            self._draw_shaded_mannequin()
        if self.show_solved_skeleton and self._solved_heads is not None and self._solved_tails is not None:
            self._draw_solved_skeleton()

    def _draw_floor_grid(self) -> None:
        # Subtle matte stage mat tuned per polarity so light-mode drafting lines read crisply
        is_dark = self.tokens.mode == "dark"
        mat_tok = "color.surface.base" if is_dark else "color.action.secondary"
        sr, sg, sb = self.tokens.gl_rgb(mat_tok)
        GL.glBegin(GL.GL_QUADS)
        GL.glColor4f(sr, sg, sb, 0.68 if is_dark else 0.72)
        s = 2.5
        GL.glVertex3f(-s, -0.002, -s)
        GL.glVertex3f(s, -0.002, -s)
        GL.glVertex3f(s, -0.002, s)
        GL.glVertex3f(-s, -0.002, s)
        GL.glEnd()

        # Calibrated 0.5m metric grid lines
        minor = self.tokens.gl_rgba("stage.grid-minor", 0.52 if is_dark else 0.85)
        major = self.tokens.gl_rgba("stage.grid-major", 0.65 if is_dark else 0.90)
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        for i in range(-5, 6):
            v = i * 0.5
            col = major if (i % 2 == 0) else minor
            GL.glColor4f(*col)
            GL.glVertex3f(v, 0.0, -s)
            GL.glVertex3f(v, 0.0, s)
            GL.glVertex3f(-s, 0.0, v)
            GL.glVertex3f(s, 0.0, v)
        GL.glEnd()

        # Quiet world origin triad (0.28m, muted semantic status hues)
        GL.glLineWidth(1.8)
        GL.glBegin(GL.GL_LINES)
        GL.glColor4f(*self.tokens.gl_rgba("color.status.danger.fill", 0.85))
        GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0.28, 0.002, 0)
        GL.glColor4f(*self.tokens.gl_rgba("color.status.success.fill", 0.85))
        GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0, 0.282, 0)
        GL.glColor4f(*self.tokens.gl_rgba("color.status.info.fill", 0.85))
        GL.glVertex3f(0, 0.002, 0); GL.glVertex3f(0, 0.002, 0.28)
        GL.glEnd()

    def _draw_kinect_sensor(self) -> None:
        # Compact, understated sensor bar marker at calibrated height (no giant lines across screen!)
        sx, sy, sz = float(self._sensor_pos[0]), float(self._sensor_pos[1]), float(self._sensor_pos[2])
        GL.glLineWidth(1.2)
        GL.glColor4f(*self.tokens.gl_rgba("color.border.strong", 0.60))
        bw, bh = 0.12, 0.032
        GL.glBegin(GL.GL_LINE_LOOP)
        GL.glVertex3f(sx - bw, sy - bh, sz)
        GL.glVertex3f(sx + bw, sy - bh, sz)
        GL.glVertex3f(sx + bw, sy + bh, sz)
        GL.glVertex3f(sx - bw, sy + bh, sz)
        GL.glEnd()

        # Subtle short aim stub pointing toward stage center
        GL.glColor4f(*self.tokens.gl_rgba("color.border.subtle", 0.35))
        fw, fh, fz = 0.18, 0.12, sz - 0.32
        GL.glBegin(GL.GL_LINES)
        for dx, dy in [(-fw, -fh), (fw, -fh), (fw, fh), (-fw, fh)]:
            GL.glVertex3f(sx, sy, sz)
            GL.glVertex3f(sx + dx, sy + dy, fz)
        GL.glEnd()

    def _draw_point_cloud(self) -> None:
        GL.glPointSize(2.2)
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
        both = (self.show_solved_skeleton or self.show_mannequin) and self._solved_heads is not None
        GL.glLineWidth(1.8 if both else 3.2)
        GL.glColor4f(*self.tokens.gl_rgba("stage.kinect-wire", 0.55 if both else 0.92))
        GL.glBegin(GL.GL_LINES)
        for a, b in KINECT_BONES:
            if st is not None and (st[a] == 0 or st[b] == 0):
                continue
            GL.glVertex3fv(pts[a])
            GL.glVertex3fv(pts[b])
        GL.glEnd()

        GL.glPointSize(4.5 if both else 6.5)
        GL.glColor4f(*self.tokens.gl_rgba("color.text.primary", 0.65 if both else 0.95))
        GL.glBegin(GL.GL_POINTS)
        for i in range(len(pts)):
            if st is not None and st[i] == 0:
                continue
            GL.glVertex3fv(pts[i])
        GL.glEnd()

    def _draw_capsule(self, p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, rgba: tuple) -> None:
        if self._quadric is None:
            return
        v = p1 - p0
        length = float(np.linalg.norm(v))
        if length < 1e-4:
            return
        GL.glColor4f(*rgba)
        GL.glPushMatrix()
        GL.glTranslatef(float(p0[0]), float(p0[1]), float(p0[2]))
        GLU.gluSphere(self._quadric, r0, 12, 10)
        vz = v / length
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dot = float(np.clip(np.dot(z_axis, vz), -1.0, 1.0))
        if dot < -0.9999:
            GL.glRotatef(180.0, 1.0, 0.0, 0.0)
        elif dot < 0.9999:
            axis = np.cross(z_axis, vz)
            ang = math.degrees(math.acos(dot))
            GL.glRotatef(ang, float(axis[0]), float(axis[1]), float(axis[2]))
        GLU.gluCylinder(self._quadric, r0, r1, length, 14, 1)
        GL.glPopMatrix()

        GL.glPushMatrix()
        GL.glTranslatef(float(p1[0]), float(p1[1]), float(p1[2]))
        GLU.gluSphere(self._quadric, r1, 12, 10)
        GL.glPopMatrix()

    def _draw_shaded_mannequin(self) -> None:
        """Draw matte VFX clay mannequin volumes colored strictly from calibrated stage tokens."""
        if self._quadric is None:
            return
        heads = self._solved_heads.astype(np.float64)
        tails = self._solved_tails.astype(np.float64)

        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_COLOR_MATERIAL)

        c_torso = self.tokens.gl_rgba("stage.clay-torso", 0.96)
        c_head = self.tokens.gl_rgba("stage.clay-head", 0.98)
        c_left = self.tokens.gl_rgba("stage.limb-left", 0.94)
        c_right = self.tokens.gl_rgba("stage.limb-right", 0.94)
        c_visor = self.tokens.gl_rgba("stage.visor", 1.0)

        segments = [
            ("Hips", 0.102, 0.092, c_torso),
            ("Spine", 0.092, 0.102, c_torso),
            ("Spine1", 0.102, 0.114, c_torso),
            ("Spine2", 0.114, 0.084, c_torso),
            ("Neck", 0.046, 0.044, c_torso),
            ("LeftShoulder", 0.048, 0.052, c_left),
            ("RightShoulder", 0.048, 0.052, c_right),
            ("LeftUpperArm", 0.045, 0.038, c_left),
            ("LeftLowerArm", 0.037, 0.028, c_left),
            ("LeftHand", 0.030, 0.024, c_left),
            ("RightUpperArm", 0.045, 0.038, c_right),
            ("RightLowerArm", 0.037, 0.028, c_right),
            ("RightHand", 0.030, 0.024, c_right),
            ("LeftUpperLeg", 0.068, 0.050, c_left),
            ("LeftLowerLeg", 0.048, 0.036, c_left),
            ("LeftFoot", 0.038, 0.030, c_left),
            ("LeftToes", 0.028, 0.018, c_left),
            ("RightUpperLeg", 0.068, 0.050, c_right),
            ("RightLowerLeg", 0.048, 0.036, c_right),
            ("RightFoot", 0.038, 0.030, c_right),
            ("RightToes", 0.028, 0.018, c_right),
        ]
        for bname, r0, r1, col in segments:
            bi = BONE_INDEX[bname]
            self._draw_capsule(heads[bi], tails[bi], r0, r1, col)

        # Head + Tally Amber forward visor bar
        hi = BONE_INDEX["Head"]
        h_mid = 0.5 * (heads[hi] + tails[hi])
        GL.glColor4f(*c_head)
        GL.glPushMatrix()
        GL.glTranslatef(float(h_mid[0]), float(h_mid[1]), float(h_mid[2]))
        GLU.gluSphere(self._quadric, 0.092, 16, 14)
        GL.glPopMatrix()

        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        side = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if self._solved_quats is not None:
            from scipy.spatial.transform import Rotation
            from app.skeleton_def import PARENT_INDICES
            chain = []
            cur = hi
            while cur >= 0:
                chain.append(cur)
                cur = PARENT_INDICES[cur]
            R_w = np.eye(3, dtype=np.float64)
            for idx in reversed(chain):
                q = self._solved_quats[idx].astype(np.float64)
                n = float(np.linalg.norm(q))
                if n > 1e-6:
                    R_w = R_w @ Rotation.from_quat(q / n).as_matrix()
            fwd, side = R_w[:, 2], R_w[:, 0]

        visor_l = h_mid + fwd * 0.090 + side * 0.044
        visor_r = h_mid + fwd * 0.090 - side * 0.044
        self._draw_capsule(visor_l, visor_r, 0.014, 0.014, c_visor)

        GL.glDisable(GL.GL_COLOR_MATERIAL)
        GL.glDisable(GL.GL_LIGHT0)
        GL.glDisable(GL.GL_LIGHTING)

    def _draw_solved_skeleton(self) -> None:
        heads = self._solved_heads
        tails = self._solved_tails
        c_left = self.tokens.gl_rgba("stage.limb-left", 0.95)
        c_right = self.tokens.gl_rgba("stage.limb-right", 0.95)
        c_mid = self.tokens.gl_rgba("color.text.primary", 0.90)

        for pass_fingers in (False, True):
            if pass_fingers and not self.show_fingers:
                continue
            GL.glLineWidth(1.6 if pass_fingers else 3.2)
            GL.glBegin(GL.GL_LINES)
            for i, b in enumerate(STUDIO_BONES):
                if b.is_finger != pass_fingers:
                    continue
                if b.name.startswith("Left"):
                    GL.glColor4f(*c_left)
                elif b.name.startswith("Right"):
                    GL.glColor4f(*c_right)
                else:
                    GL.glColor4f(*c_mid)
                GL.glVertex3fv(heads[i])
                GL.glVertex3fv(tails[i])
            GL.glEnd()

        if not self.show_mannequin:
            GL.glPointSize(6.0)
            GL.glColor4f(*self.tokens.gl_rgba("color.text.primary", 0.95))
            GL.glBegin(GL.GL_POINTS)
            for i, b in enumerate(STUDIO_BONES):
                if not b.is_finger:
                    GL.glVertex3fv(heads[i])
            GL.glEnd()

        # Grounded Foot-Lock Contact Rings on Y = 0.004
        if self._foot_contacts is not None and len(self._foot_contacts) >= 2:
            for side_i, bname in ((0, "LeftFoot"), (1, "RightFoot")):
                strength = float(self._foot_contacts[side_i])
                if strength > 0.25:
                    fp = heads[BONE_INDEX[bname]]
                    self._draw_floor_ring(float(fp[0]), float(fp[2]), 0.11, strength)

    def _draw_floor_ring(self, cx: float, cz: float, radius: float, alpha: float) -> None:
        GL.glLineWidth(2.0)
        GL.glColor4f(*self.tokens.gl_rgba("stage.foot-ring", min(1.0, alpha)))
        GL.glBegin(GL.GL_LINE_LOOP)
        for k in range(28):
            a = 2.0 * math.pi * k / 28.0
            GL.glVertex3f(cx + math.cos(a) * radius, 0.004, cz + math.sin(a) * radius)
        GL.glEnd()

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
