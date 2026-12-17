"""Launch the desktop app: python -m speech_enhancement.gui [--input WAV]."""

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Optional WAV to load on startup.")
    args = parser.parse_args()
    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
        from .window import MainWindow
    except ImportError as error:
        raise SystemExit("Thiếu GUI dependency. Xem docs/m4_gui.md để cài GUI extras.") from error
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Speech Enhancement Studio")
    app.setFont(QFont("DejaVu Sans", 10))
    window = MainWindow()
    window.show()
    if args.input is not None:
        QTimer.singleShot(0, lambda: window.load_input(args.input))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
