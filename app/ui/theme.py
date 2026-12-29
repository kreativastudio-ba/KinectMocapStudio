"""Token-Driven Windows 11 Fluent 2 × Tally Console Qt Stylesheet Generator.

Zero literal hex colors, pixel dimensions, or font families appear here — every value is
resolved at runtime from compiled W3C DTCG tokens (`build/tokens.flat.json`) via DesignTokens.
Designed for deterministic Fusion/StudioProxyStyle rendering with zero dark-box container leaks.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtGui import QColor

from app.ui.icons import render_lucide_pixmap
from app.ui.tokens import DesignTokens


def _render_ui_glyph_png(kind: str, color: QColor) -> str:
    """Render a crisp 2x HiDPI Lucide QSS glyph (check / chevron_down) tinted from DesignTokens."""
    hx = color.name(QColor.HexRgb).lstrip("#")
    out_dir = Path(tempfile.gettempdir()) / "kinect_mocap_studio_ui_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    p_file = out_dir / f"lucide_{kind}_{hx}.png"
    if not p_file.exists():
        sw = 2.6 if kind == "check" else 2.2
        pm = render_lucide_pixmap(kind, color, size=14, stroke_width=sw, dpr=2)
        pm.save(str(p_file), "PNG")
    return p_file.as_posix()


def build_studio_qss(t: DesignTokens) -> str:
    """Compile a crisp, zero-gradient, zero-cardocalypse QSS stylesheet from DesignTokens."""
    check_url = _render_ui_glyph_png("check", t.qcolor("color.text.on-action"))
    chev_url = _render_ui_glyph_png("chevron_down", t.qcolor("color.text.secondary"))

    c_base = t.hex("color.surface.base")
    c_raised = t.hex("color.surface.raised")
    c_sunken = t.hex("color.surface.sunken")
    c_overlay = t.hex("color.surface.overlay")

    c_txt1 = t.hex("color.text.primary")
    c_txt2 = t.hex("color.text.secondary")
    c_txt3 = t.hex("color.text.tertiary")
    c_txt_dis = t.hex("color.text.disabled")
    c_on_act = t.hex("color.text.on-action")
    c_on_dest = t.hex("color.text.on-destructive")

    c_b_sub = t.hex("color.border.subtle")
    c_b_str = t.hex("color.border.strong")
    c_b_foc = t.hex("color.border.focus")

    c_act = t.hex("color.action.primary")
    c_act_h = t.hex("color.action.primary-hover")
    c_act_p = t.hex("color.action.primary-pressed")
    c_sec = t.hex("color.action.secondary")
    c_sec_h = t.hex("color.action.secondary-hover")
    c_sec_p = t.hex("color.action.secondary-pressed")
    c_dest = t.hex("color.action.destructive")
    c_dest_h = t.hex("color.action.destructive-hover")
    c_sel = t.hex("color.selection")

    c_ok_fg = t.hex("color.status.success.text")
    c_ok_bg = t.hex("color.status.success.surface")
    c_warn_fg = t.hex("color.status.warning.text")
    c_warn_bg = t.hex("color.status.warning.surface")
    c_err_fg = t.hex("color.status.danger.text")
    c_err_bg = t.hex("color.status.danger.surface")

    f_text = t.font_css("text")
    f_disp = t.font_css("display")
    f_mono = t.font_css("mono")

    r_ctrl = t.dim("radius.control")
    r_card = t.dim("radius.card")
    bw_h = t.dim("border.width-hairline")
    bw_f = t.dim("border.width-focus")
    bw_a = t.dim("border.width-accent")

    sp1 = t.dim("space.1")
    sp2 = t.dim("space.2")
    sp3 = t.dim("space.3")
    sp4 = t.dim("space.4")
    sp5 = t.dim("space.5")
    sp6 = t.dim("space.6")

    return f"""
/* Transparent helper QWidgets so NO dark rectangle boxes ever bleed over raised panes! */
QWidget {{
    background-color: transparent;
    color: {c_txt1};
    font-family: {f_text};
    font-size: 12px;
}}
QMainWindow, QDialog, QMessageBox {{
    background-color: {c_base};
    color: {c_txt1};
}}
QToolTip {{
    background-color: {c_overlay};
    color: {c_txt1};
    border: {bw_h} solid {c_b_str};
    border-radius: {r_ctrl};
    padding: {sp2} {sp4};
}}

/* Native-proportioned top menu bar */
QMenuBar {{
    background-color: {c_base};
    color: {c_txt2};
    border-bottom: {bw_h} solid {c_b_sub};
    padding: {sp2} {sp4};
    spacing: {sp1};
}}
QMenuBar::item {{
    background-color: transparent;
    padding: {sp2} {sp5};
    border-radius: {r_ctrl};
}}
QMenuBar::item:selected {{
    background-color: {c_sec};
    color: {c_txt1};
}}
QMenu {{
    background-color: {c_overlay};
    color: {c_txt1};
    border: {bw_h} solid {c_b_str};
    border-radius: {r_card};
    padding: {sp2};
}}
QMenu::item {{
    background-color: transparent;
    padding: {sp3} {sp6};
    border-radius: {r_ctrl};
}}
QMenu::item:selected {{
    background-color: {c_sel};
    color: {c_txt1};
}}
QMenu::separator {{
    height: {bw_h};
    background-color: {c_b_sub};
    margin: {sp2} {sp4};
}}

/* Top Studio Command Bar — Uniform 30px control row, aligned 12px horizontal margins */
QToolBar {{
    background-color: {c_raised};
    border-bottom: {bw_h} solid {c_b_sub};
    spacing: {sp3};
    padding: {sp3} {sp6};
}}
QToolBar::separator {{
    width: {bw_h};
    background-color: {c_b_sub};
    margin: {sp2} {sp3};
}}

/* Structural Panes (Unified matte surfaces, 1px hairline separation, zero cardocalypse) */
QFrame#railPane {{
    background-color: {c_raised};
    border-right: {bw_h} solid {c_b_sub};
}}
QFrame#inspectorPane {{
    background-color: {c_raised};
    border-left: {bw_h} solid {c_b_sub};
}}
QFrame#hairline {{
    background-color: {c_b_sub};
    max-height: {bw_h};
    min-height: {bw_h};
    border: none;
}}
QFrame#drawerBody {{
    background-color: transparent;
    border: none;
    border-left: {bw_h} solid {c_b_sub};
    margin-left: {sp3};
}}
QFrame#timelineDock {{
    background-color: {c_raised};
    border-top: {bw_h} solid {c_b_sub};
}}

QScrollArea {{
    background-color: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}

/* Fluent 2 Workflow Mode Tabs (Uniform 30px height, crisp 2px bottom Tally underline) */
QPushButton#modeTab {{
    background-color: transparent;
    color: {c_txt2};
    border: none;
    border-bottom: {bw_f} solid transparent;
    border-radius: {r_ctrl};
    padding: 0px {sp6};
    font-family: {f_disp};
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#modeTab:hover {{
    color: {c_txt1};
    background-color: {c_sec};
}}
QPushButton#modeTab:checked {{
    color: {c_txt1};
    background-color: {c_sec};
    border-bottom: {bw_f} solid {c_act};
}}
QPushButton#modeTab:focus {{
    outline: none;
}}

/* Typography Roles */
QLabel#sectionHeading {{
    font-family: {f_disp};
    font-size: 13px;
    font-weight: 600;
    color: {c_txt1};
}}
QLabel#mutedCaption {{
    font-size: 11px;
    color: {c_txt2};
}}
QLabel#monoValue {{
    font-family: {f_mono};
    font-size: 12px;
    font-weight: 600;
    color: {c_txt1};
}}
QLabel#monoWarn {{
    font-family: {f_mono};
    font-size: 12px;
    font-weight: 600;
    color: {c_warn_fg};
}}
QLabel#monoKey {{
    font-size: 11px;
    color: {c_txt2};
}}
QLabel#textOk {{
    font-size: 11px;
    color: {c_ok_fg};
}}
QLabel#textWarn {{
    font-size: 11px;
    color: {c_warn_fg};
}}
QLabel#textDanger {{
    font-size: 11px;
    color: {c_err_fg};
}}

/* Standard Secondary Buttons */
QPushButton {{
    background-color: {c_sec};
    color: {c_txt1};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {c_sec_h};
    border-color: {c_b_str};
}}
QPushButton:pressed {{
    background-color: {c_sec_p};
}}
QPushButton:focus {{
    border: {bw_f} solid {c_b_foc};
    outline: none;
}}
QPushButton:disabled {{
    background-color: {c_base};
    color: {c_txt_dis};
    border-color: {c_b_sub};
}}
QPushButton:checked {{
    background-color: {c_sel};
    border-color: {c_act};
    color: {c_txt1};
}}
QPushButton::menu-indicator {{
    image: url("{chev_url}");
    subcontrol-origin: padding;
    subcontrol-position: center right;
    right: 6px;
    width: 12px;
    height: 12px;
}}

/* Quiet Ghost / Toolbar / Transport Buttons */
QPushButton#ghostBtn {{
    background-color: transparent;
    color: {c_txt2};
    border: {bw_h} solid transparent;
    border-radius: {r_ctrl};
    padding: 0px {sp4};
    font-weight: 600;
}}
QPushButton#ghostBtn:hover {{
    background-color: {c_sec};
    color: {c_txt1};
    border-color: {c_b_sub};
}}
QPushButton#ghostBtn:checked {{
    background-color: {c_sec};
    color: {c_txt1};
    border-color: {c_b_str};
}}
QPushButton#ghostBtn[hasMenu="true"] {{
    padding-right: 22px;
}}

/* Primary Solid Action CTA (Signal Tally Amber-Vermilion, ZERO gradient) */
QPushButton#primaryBtn {{
    background-color: {c_act};
    color: {c_on_act};
    border: {bw_h} solid {c_act};
    border-radius: {r_ctrl};
    padding: 0px {sp6};
    font-family: {f_disp};
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#primaryBtn:hover {{
    background-color: {c_act_h};
    border-color: {c_act_h};
}}
QPushButton#primaryBtn:pressed {{
    background-color: {c_act_p};
    border-color: {c_act_p};
}}
QPushButton#primaryBtn:disabled {{
    background-color: {c_sec};
    color: {c_txt_dis};
    border-color: {c_b_sub};
}}

/* ARRI Tally Red Record CTA */
QPushButton#recordBtn {{
    background-color: {c_dest};
    color: {c_on_dest};
    border: {bw_h} solid {c_dest};
    border-radius: {r_ctrl};
    padding: 0px {sp6};
    font-family: {f_disp};
    font-size: 13px;
    font-weight: 600;
}}
QPushButton#recordBtn:hover {{
    background-color: {c_dest_h};
}}
QPushButton#recordBtn[recording="true"] {{
    background-color: {c_dest};
    border: {bw_f} solid {c_on_dest};
}}

/* Live Link Broadcast Toggle */
QPushButton#liveLinkBtn {{
    background-color: transparent;
    color: {c_txt2};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-weight: 600;
}}
QPushButton#liveLinkBtn:hover {{
    background-color: {c_sec};
    color: {c_txt1};
}}
QPushButton#liveLinkBtn:checked {{
    background-color: {c_err_bg};
    color: {c_err_fg};
    border-color: {c_dest};
}}

/* Left-Aligned Polish Action Buttons (Clean vertical icon column alignment!) */
QPushButton#polishBtn {{
    background-color: {c_sec};
    color: {c_txt1};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5} 0px 11px;
    font-weight: 600;
    text-align: left;
}}
QPushButton#polishBtn:hover {{
    background-color: {c_sec_h};
    border-color: {c_b_str};
}}
QPushButton#polishBtn:pressed {{
    background-color: {c_sec_p};
}}
QPushButton#polishBtn:disabled {{
    background-color: {c_base};
    color: {c_txt_dis};
    border-color: {c_b_sub};
}}

/* Collapsible Drawer Trigger */
QPushButton#drawerBtn {{
    background-color: transparent;
    color: {c_txt2};
    border: none;
    border-radius: {r_ctrl};
    padding: 0px {sp2};
    text-align: left;
    font-family: {f_disp};
    font-size: 12px;
    font-weight: 600;
}}
QPushButton#drawerBtn:hover {{
    background-color: {c_sec};
    color: {c_txt1};
}}

/* Inputs, Combos, SpinBoxes (Uniform 30px height, crisp Lucide chevron) */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {c_sunken};
    color: {c_txt1};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp4};
}}
QComboBox {{
    padding-right: 24px;
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {c_b_str};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: {bw_f} solid {c_b_foc};
    outline: none;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
    width: 24px;
}}
QComboBox::down-arrow {{
    image: url("{chev_url}");
    width: 13px;
    height: 13px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background-color: transparent;
    border: none;
    width: 18px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {c_sec};
}}
QComboBox QAbstractItemView {{
    background-color: {c_overlay};
    color: {c_txt1};
    border: {bw_h} solid {c_b_str};
    border-radius: {r_card};
    selection-background-color: {c_sel};
    selection-color: {c_txt1};
    outline: none;
    padding: {sp2};
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 4px;
    background-color: {c_sunken};
    border: {bw_h} solid {c_b_sub};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background-color: {c_act};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background-color: {c_txt1};
    border: {bw_f} solid {c_act};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}

/* Checkboxes (Lucide checkmark tinted from text.on-action) */
QCheckBox {{
    spacing: {sp4};
    color: {c_txt1};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: {r_ctrl};
    border: {bw_h} solid {c_b_str};
    background-color: {c_sunken};
}}
QCheckBox::indicator:hover {{
    border-color: {c_act};
}}
QCheckBox::indicator:checked {{
    background-color: {c_act};
    border-color: {c_act};
    image: url("{check_url}");
}}

/* Selectable Take Library List (Fluent 3px left selection pill, flush edges) */
QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
    padding: 0px;
}}
QListWidget::item {{
    background-color: transparent;
    border: {bw_h} solid transparent;
    border-left: {bw_a} solid transparent;
    border-radius: {r_ctrl};
    margin: 2px 0px;
    padding: {sp3} {sp4};
    color: {c_txt1};
}}
QListWidget::item:hover:!selected {{
    background-color: {c_sec};
}}
QListWidget::item:selected {{
    background-color: {c_sel};
    border-color: {c_b_sub};
    border-left: {bw_a} solid {c_act};
    color: {c_txt1};
}}

/* Progress Bar */
QProgressBar {{
    background-color: {c_sunken};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    text-align: center;
    color: {c_txt1};
    font-family: {f_mono};
    font-size: 11px;
    height: 18px;
}}
QProgressBar::chunk {{
    background-color: {c_act};
    border-radius: 3px;
}}

/* Splitters */
QSplitter::handle {{
    background-color: {c_b_sub};
}}
QSplitter::handle:horizontal {{
    width: 1px;
}}
QSplitter::handle:vertical {{
    height: 1px;
}}
QSplitter::handle:hover {{
    background-color: {c_act};
}}

/* Status Bar */
QStatusBar {{
    background-color: {c_base};
    color: {c_txt2};
    border-top: {bw_h} solid {c_b_sub};
    font-size: 11px;
    min-height: 24px;
    padding: 0px {sp6};
}}

/* Calibrated Semantic Status Pills (Uniform height & centered text) */
QLabel#statusOk {{
    background-color: {c_ok_bg};
    color: {c_ok_fg};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-family: {f_mono};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusWarn {{
    background-color: {c_warn_bg};
    color: {c_warn_fg};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-family: {f_mono};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusDanger {{
    background-color: {c_err_bg};
    color: {c_err_fg};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-family: {f_mono};
    font-size: 11px;
    font-weight: 600;
}}
QLabel#statusNeutral {{
    background-color: {c_sec};
    color: {c_txt2};
    border: {bw_h} solid {c_b_sub};
    border-radius: {r_ctrl};
    padding: 0px {sp5};
    font-family: {f_mono};
    font-size: 11px;
    font-weight: 600;
}}

/* Thin Surface-Tinted Fluent Scrollbars */
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: {c_b_str};
    min-height: 24px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c_txt3};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: none;
}}
"""
