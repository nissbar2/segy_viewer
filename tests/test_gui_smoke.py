"""Headless smoke test: build the window, load data, render, export.

Run with QT_QPA_PLATFORM=offscreen so no display is needed.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import matplotlib
matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication

from app.main_window import MainWindow
from tests.make_synthetic import make_synthetic


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    with tempfile.TemporaryDirectory() as d:
        sgy = os.path.join(d, "synthetic.sgy")
        make_synthetic(sgy, 20, 15, 50, il_start=100, xl_start=300)

        win = MainWindow()
        win._load_path(sgy)
        assert win._volume is not None, "volume failed to load"
        assert win._current_slice is not None, "no slice rendered"
        print("Loaded:", win._volume)

        # Exercise each axis.
        for axis in ("inline", "xline", "time"):
            win.controls.select_axis(axis)
            win._refresh_slice()
            assert win._current_slice.axis == axis
            print(f"  rendered {axis}: shape {win._current_slice.data.shape}")

        # Exercise display tweaks.
        win.controls.set_colormap("gray")
        win.controls.spin_gain.setValue(2.0)
        win.controls.spin_clip.setValue(95.0)
        win._redraw()

        # Exercise random-line rendering through the main-window completion path.
        from core.random_line import extract_random_line
        random_sr = extract_random_line(
            win._volume,
            [
                (win._volume.inlines[0], win._volume.xlines[0]),
                (win._volume.inlines[-1], win._volume.xlines[-1]),
            ],
        )
        win._random_line_ready(random_sr)
        assert win._current_slice.axis == "random"
        assert not win.controls.idx_box.isEnabled()
        print(f"  rendered random line: shape {random_sr.data.shape}")

        # Single exports of each format.
        win.controls.select_axis("inline")
        win._refresh_slice()
        sr = win._current_slice
        from core import exporter
        png = exporter.export_png(sr, os.path.join(d, "out.png"))
        npy = exporter.export_npy(sr, os.path.join(d, "out"))
        sgy_out = exporter.export_segy(sr, os.path.join(d, "out.sgy"),
                                       win._volume.sample_interval,
                                       win._volume.binary_header["format"])
        for p in (png, npy, sgy_out):
            assert os.path.exists(p), f"missing {p}"
            print("  exported", os.path.basename(p), os.path.getsize(p), "bytes")

        win.close()
    print("GUI smoke test passed.")


if __name__ == "__main__":
    main()
