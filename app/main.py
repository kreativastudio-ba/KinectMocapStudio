"""Native Desktop Entry Point for Kinect Mocap Studio."""

from __future__ import annotations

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
from PySide6.QtGui import QIcon, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MocapStudioWindow
from app.ui.style import StudioProxyStyle
from app.ui.theme import build_studio_qss
from app.ui.tokens import DesignTokens


def main() -> int:
    # Register Windows AppUserModelID so the taskbar displays our custom studio icon cleanly
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("KreativaStudio.KinectMocapStudio.1")
        except Exception:
            pass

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
    app.setStyle(StudioProxyStyle())
    app.setApplicationName("Kinect Mocap Studio")
    app.setOrganizationName("Kreativa Studio")
    icon_path = PROJECT_ROOT / "assets" / "kinect_mocap.ico"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    tokens = DesignTokens(PROJECT_ROOT, mode="dark", use_windows_accent=False)
    app.setStyleSheet(build_studio_qss(tokens))

    win = MocapStudioWindow(PROJECT_ROOT, tokens=tokens)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
