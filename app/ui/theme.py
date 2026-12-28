"""Modern Obsidian Cinema Studio Qt Stylesheet (v3.0 Clutter-Free Design System)."""

STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0b0e13;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QMenuBar {
    background-color: #090c10;
    color: #cbd5e1;
    border-bottom: 1px solid #1a2130;
    padding: 2px 4px;
}
QMenuBar::item {
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #1a2333;
    color: #ffffff;
}
QMenu {
    background-color: #131822;
    border: 1px solid #263042;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px 6px 12px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: #0e4a66;
    color: #ffffff;
}

QToolBar {
    background-color: #0e1219;
    border-bottom: 1px solid #1d2534;
    spacing: 6px;
    padding: 6px 10px;
}

/* Elevated Glass Cards */
QFrame#panel, QFrame#card {
    background-color: #131822;
    border: 1px solid #1f2736;
    border-radius: 8px;
}
QFrame#metricTile {
    background-color: #0d1118;
    border: 1px solid #1e2736;
    border-radius: 6px;
}
QFrame#modeBar {
    background-color: #090c11;
    border: 1px solid #1e2636;
    border-radius: 7px;
}

QScrollArea {
    background-color: transparent;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background-color: transparent;
}

/* Segmented Mode Switcher Pills */
QPushButton#modePill {
    background-color: transparent;
    color: #8b9bb4;
    border: none;
    border-radius: 5px;
    padding: 6px 14px;
    font-weight: 600;
    font-size: 12px;
}
QPushButton#modePill:hover {
    color: #e2e8f0;
    background-color: #161d29;
}
QPushButton#modePill:checked {
    background-color: #0e3e57;
    color: #5eead4;
    border: 1px solid #0ea5e9;
}

/* Standard & Tool Buttons */
QPushButton {
    background-color: #1b2230;
    color: #dbe4f0;
    border: 1px solid #293347;
    border-radius: 6px;
    padding: 6px 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #242e40;
    border-color: #3a4a66;
    color: #ffffff;
}
QPushButton:pressed {
    background-color: #141a25;
}
QPushButton:disabled {
    background-color: #131720;
    color: #4b5568;
    border-color: #1c222e;
}
QPushButton:checked {
    background-color: #0e3e57;
    border-color: #00c4ee;
    color: #ffffff;
}

/* Collapsible Drawer Header */
QPushButton#drawerBtn {
    background-color: #151b26;
    color: #93c5fd;
    border: 1px solid #222b3c;
    border-radius: 6px;
    padding: 7px 10px;
    text-align: left;
    font-weight: 600;
    font-size: 12px;
}
QPushButton#drawerBtn:hover {
    background-color: #1b2332;
    border-color: #32415a;
}

/* Hero Action Buttons */
QPushButton#recordBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #be123c, stop:1 #e11d48);
    border: 1px solid #fb7185;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 12px 16px;
    border-radius: 7px;
}
QPushButton#recordBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #e11d48, stop:1 #f43f5e);
}
QPushButton#recordBtn[recording="true"] {
    background-color: #ff1e42;
    border: 2px solid #fda4af;
}

QPushButton#solveBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #06b6d4);
    border: 1px solid #38bdf8;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 11px 16px;
    border-radius: 7px;
}
QPushButton#solveBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #039be5, stop:1 #22d3ee);
}

QPushButton#blenderBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #c2410c, stop:1 #ea580c);
    border: 1px solid #fb923c;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 11px 16px;
    border-radius: 7px;
}
QPushButton#blenderBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ea580c, stop:1 #f97316);
}

QPushButton#liveLinkBtn {
    background-color: #19202e;
    border: 1px solid #2d384d;
    color: #cbd5e1;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 700;
}
QPushButton#liveLinkBtn:checked {
    background-color: #3f1323;
    border: 1px solid #fb7185;
    color: #fda4af;
}

QPushButton#polishBtn {
    background-color: #161d2b;
    border: 1px solid #273349;
    color: #dbeafe;
    border-radius: 6px;
    padding: 7px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#polishBtn:hover {
    background-color: #1e293d;
    border-color: #38bdf8;
    color: #ffffff;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0c1017;
    color: #e2e8f0;
    border: 1px solid #242e40;
    border-radius: 5px;
    padding: 5px 8px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #141a24;
    border: 1px solid #2d384d;
    selection-background-color: #0284c7;
    outline: none;
}

QSlider::groove:horizontal {
    height: 5px;
    background-color: #1e2636;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background-color: #38bdf8;
    border: 1px solid #0284c7;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background-color: #0284c7;
    border-radius: 2px;
}

QCheckBox {
    spacing: 7px;
    color: #cbd5e1;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #364359;
    background-color: #0c1017;
}
QCheckBox::indicator:checked {
    background-color: #06b6d4;
    border-color: #22d3ee;
}

QListWidget {
    background-color: #0c1017;
    border: 1px solid #1d2534;
    border-radius: 6px;
    outline: none;
    padding: 4px;
}
QListWidget::item {
    background-color: #131822;
    border: 1px solid #1e2736;
    border-radius: 6px;
    margin: 3px 1px;
    padding: 6px;
}
QListWidget::item:selected {
    background-color: #112d40;
    border: 1px solid #38bdf8;
}
QListWidget::item:hover:!selected {
    background-color: #18202e;
}

QProgressBar {
    background-color: #0c1017;
    border: 1px solid #242e40;
    border-radius: 5px;
    text-align: center;
    color: #f1f5f9;
    font-weight: 600;
    height: 18px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #22d3ee);
    border-radius: 4px;
}

QSplitter::handle {
    background-color: #181f2c;
}
QSplitter::handle:hover {
    background-color: #38bdf8;
}

QStatusBar {
    background-color: #090c10;
    color: #8b9bb4;
    border-top: 1px solid #1a2130;
}

QLabel#sectionTitle {
    font-size: 11px;
    font-weight: 700;
    color: #7dd3fc;
    letter-spacing: 0.9px;
}
QLabel#badgeGreen {
    background-color: #0d2b1d;
    color: #4ade80;
    border: 1px solid #1d7a46;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeRed {
    background-color: #36121d;
    color: #fb7185;
    border: 1px solid #9f1239;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeCyan {
    background-color: #0d2938;
    color: #38bdf8;
    border: 1px solid #0284c7;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeAmber {
    background-color: #33240c;
    color: #fbbf24;
    border: 1px solid #b45309;
    border-radius: 10px;
    padding: 3px 10px;
    font-weight: 700;
    font-size: 11px;
}

QScrollBar:vertical {
    background: #0c1017;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #273246;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #3b4b66;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
