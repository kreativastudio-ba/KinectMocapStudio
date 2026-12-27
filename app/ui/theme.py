"""Native Dark Cinema / Mocap Studio Qt Stylesheet."""

STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #13161b;
    color: #e4e9f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QMenuBar {
    background-color: #0e1014;
    color: #cfd6e1;
    border-bottom: 1px solid #232833;
}
QMenuBar::item:selected {
    background-color: #232a36;
}
QMenu {
    background-color: #1a1e26;
    border: 1px solid #2e3645;
}
QMenu::item:selected {
    background-color: #0099cc;
    color: #ffffff;
}

QToolBar {
    background-color: #0f1217;
    border-bottom: 1px solid #242a36;
    spacing: 6px;
    padding: 4px 8px;
}

QFrame#panel, QGroupBox {
    background-color: #181c23;
    border: 1px solid #262c38;
    border-radius: 6px;
}

QGroupBox {
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #9fb0c8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    background-color: #181c23;
    color: #7cc4ff;
}

QTabWidget::pane {
    border: 1px solid #262c38;
    background-color: #181c23;
    border-radius: 6px;
    top: -1px;
}
QTabBar::tab {
    background-color: #12151a;
    color: #8c98aa;
    padding: 7px 14px;
    border: 1px solid #232833;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #181c23;
    color: #00d4ff;
    border-color: #2d3545;
}
QTabBar::tab:hover:!selected {
    color: #d6deea;
}

QPushButton {
    background-color: #232936;
    color: #e4e9f0;
    border: 1px solid #323b4c;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2c3444;
    border-color: #46536b;
}
QPushButton:pressed {
    background-color: #1a202b;
}
QPushButton:disabled {
    background-color: #191d24;
    color: #556072;
    border-color: #232833;
}
QPushButton:checked {
    background-color: #0e4a63;
    border-color: #00c4ee;
    color: #ffffff;
}

QPushButton#recordBtn {
    background-color: #c81d3d;
    border: 1px solid #ff4769;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 11px 16px;
    border-radius: 6px;
}
QPushButton#recordBtn:hover {
    background-color: #e02447;
}
QPushButton#recordBtn[recording="true"] {
    background-color: #ff2244;
    border: 2px solid #ff99aa;
}

QPushButton#solveBtn {
    background-color: #0088b8;
    border: 1px solid #00c8ff;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 10px 14px;
    border-radius: 6px;
}
QPushButton#solveBtn:hover {
    background-color: #00a0d6;
}

QPushButton#blenderBtn {
    background-color: #d96b1f;
    border: 1px solid #ff9848;
    color: #ffffff;
    font-size: 13px;
    font-weight: 700;
    padding: 10px 14px;
    border-radius: 6px;
}
QPushButton#blenderBtn:hover {
    background-color: #eb7a2a;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #101318;
    color: #e4e9f0;
    border: 1px solid #2e3645;
    border-radius: 4px;
    padding: 5px 8px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #00c8ff;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #1a1f28;
    border: 1px solid #354052;
    selection-background-color: #0088b8;
}

QSlider::groove:horizontal {
    height: 5px;
    background-color: #252c38;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background-color: #00d4ff;
    border: 1px solid #0088aa;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background-color: #0094c4;
    border-radius: 2px;
}

QCheckBox {
    spacing: 7px;
    color: #d8e0eb;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #3d485c;
    background-color: #11141a;
}
QCheckBox::indicator:checked {
    background-color: #00b8e6;
    border-color: #00e0ff;
}

QListWidget {
    background-color: #111419;
    border: 1px solid #242a36;
    border-radius: 6px;
    outline: none;
    padding: 4px;
}
QListWidget::item {
    background-color: #191e26;
    border: 1px solid #252c38;
    border-radius: 5px;
    margin: 3px 2px;
    padding: 6px;
}
QListWidget::item:selected {
    background-color: #153447;
    border: 1px solid #00c4ee;
}
QListWidget::item:hover:!selected {
    background-color: #202631;
}

QProgressBar {
    background-color: #101318;
    border: 1px solid #2b3342;
    border-radius: 4px;
    text-align: center;
    color: #e8eef5;
    font-weight: 600;
    height: 18px;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0088cc, stop:1 #00e0ff);
    border-radius: 3px;
}

QSplitter::handle {
    background-color: #222833;
}
QSplitter::handle:hover {
    background-color: #00a8dd;
}

QStatusBar {
    background-color: #0e1014;
    color: #90a0b5;
    border-top: 1px solid #232833;
}

QLabel#badgeGreen {
    background-color: #123322;
    color: #4ade80;
    border: 1px solid #22884d;
    border-radius: 10px;
    padding: 2px 9px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeRed {
    background-color: #3a1520;
    color: #ff6b86;
    border: 1px solid #a82842;
    border-radius: 10px;
    padding: 2px 9px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeCyan {
    background-color: #102e3e;
    color: #38e0ff;
    border: 1px solid #008bb8;
    border-radius: 10px;
    padding: 2px 9px;
    font-weight: 700;
    font-size: 11px;
}
QLabel#badgeAmber {
    background-color: #382a10;
    color: #fbbf24;
    border: 1px solid #a87518;
    border-radius: 10px;
    padding: 2px 9px;
    font-weight: 700;
    font-size: 11px;
}

QScrollBar:vertical {
    background: #12151b;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #2f3847;
    min-height: 24px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #435066;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""
