"""Native Desktop Entry Point for Kinect Mocap Studio."""

from __future__ import annotations

import os
from pathlib import Path
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Preload CUDA DLLs before Qt/OpenGL init so ONNX Runtime CUDA is always cleanly available
from app.ai_engine import preload_cuda_runtime

preload_cuda_runtime()

from PySide6.QtCore import Qt
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MocapStudioWindow
from app.ui.theme import STUDIO_QSS


def main() -> int:
    # Request crisp multisampled native OpenGL compatibility surface
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setProfile(QSurfaceFormat.CompatibilityProfile)
    QSurfaceFormat.setDefaultFormat(fmt)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Kinect Mocap Studio")
    app.setOrganizationName("KinectMocapStudio")
    app.setStyleSheet(STUDIO_QSS)

    win = MocapStudioWindow(PROJECT_ROOT)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
