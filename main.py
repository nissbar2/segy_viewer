"""Entry point for the SEG-Y 3D Viewer.

Usage:
    python main.py [optional_path_to_segy]
"""

from __future__ import annotations

import os
import sys

# Ensure the project root is importable when run from anywhere.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication

from app.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("SEG-Y 3D Viewer")
    window = MainWindow()
    window.show()

    # Optionally open a file passed on the command line.
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        window._load_path(sys.argv[1])

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
