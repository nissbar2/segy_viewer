"""QMainWindow: layout, menus, toolbar, and wiring of all components."""

from __future__ import annotations

import os
import traceback
from typing import List, Optional

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QInputDialog, QMainWindow, QMessageBox,
    QProgressDialog, QWidget,
)

from core import exporter, slicer
from core.random_line import extract_random_line
from core.slicer import SliceResult
from core.volume import SeismicVolume
from utils.colormap import next_colormap

from .comparison_dialog import ComparisonDialog
from .controls_panel import ControlsPanel
from .export_dialog import ExportDialog, ExportOptions
from .random_line_dialog import RandomLineDialog
from .segy_loader import SegyLoader, SegyLoadError
from .viewer_widget import ViewerWidget


class LoadWorker(QThread):
    """Loads a SEG-Y file off the GUI thread."""

    finished_ok = pyqtSignal(object)   # SeismicVolume
    failed = pyqtSignal(str)

    def __init__(self, loader: "SegyLoader", path: str) -> None:
        super().__init__()
        self._loader = loader
        self._path = path

    def run(self) -> None:
        try:
            self.finished_ok.emit(self._loader.load(self._path))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class ExportWorker(QThread):
    """Runs a batch export off the GUI thread."""

    progress = pyqtSignal(int, int, str)   # done, total, path
    finished_ok = pyqtSignal(int)
    failed = pyqtSignal(str)

    def __init__(self, slices, output_dir, fmt, template, name,
                 sample_interval, source_format, colormap, clip, gain) -> None:
        super().__init__()
        self._args = (slices, output_dir, fmt, template, name,
                      sample_interval, source_format, colormap, clip, gain)
        self._abort = False

    def abort(self) -> None:
        self._abort = True

    def run(self) -> None:
        (slices, output_dir, fmt, template, name,
         sample_interval, source_format, colormap, clip, gain) = self._args

        def cb(done, total, path):
            self.progress.emit(done, total, path)
            return not self._abort

        try:
            written = exporter.export_batch(
                slices, output_dir, fmt, template, name,
                sample_interval_ms=sample_interval, source_format=source_format,
                colormap=colormap, clip_percentile=clip, gain=gain,
                progress_cb=cb,
            )
            self.finished_ok.emit(len(written))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class RandomLineWorker(QThread):
    """Extracts a potentially disk-heavy random line off the GUI thread."""

    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, volume, vertices, loader) -> None:
        super().__init__()
        self._args = (volume, vertices, loader)

    def run(self) -> None:
        try:
            self.finished_ok.emit(extract_random_line(*self._args))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SEG-Y 3D Viewer")
        self.resize(1100, 720)

        self._loader = SegyLoader()
        self._volume: Optional[SeismicVolume] = None
        self._current_slice: Optional[SliceResult] = None
        self._worker: Optional[ExportWorker] = None
        self._slice_worker: Optional[RandomLineWorker] = None
        self._load_worker: Optional[LoadWorker] = None
        self._load_progress: Optional[QProgressDialog] = None

        self._build_ui()
        self._build_menu()
        self._build_toolbar()
        self._install_shortcuts()
        self.statusBar().showMessage("Open a SEG-Y file to begin (Ctrl+O).")

    # -- UI --------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        layout = QHBoxLayout(central)
        self.viewer = ViewerWidget()
        self.controls = ControlsPanel()
        self.controls.setMaximumWidth(320)
        layout.addWidget(self.viewer, stretch=1)
        layout.addWidget(self.controls)
        self.setCentralWidget(central)

        self.viewer.set_scroll_callback(self._on_scroll)
        self.viewer.set_hover_callback(self._on_hover)
        self.controls.axis_changed.connect(lambda _a: self._refresh_slice())
        self.controls.index_changed.connect(lambda _i: self._refresh_slice())
        self.controls.colormap_changed.connect(lambda _c: self._redraw())
        self.controls.clip_changed.connect(lambda _v: self._redraw())
        self.controls.gain_changed.connect(lambda _v: self._redraw())
        self.controls.export_slice_requested.connect(self._quick_export_png)
        self.controls.export_range_requested.connect(self._open_export_dialog)

    def _build_menu(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        self._add_action(file_menu, "Open…", "Ctrl+O", self._open_file)
        file_menu.addSeparator()
        self._add_action(file_menu, "Quit", "Ctrl+Q", self.close)

        view_menu = menubar.addMenu("&View")
        self._add_action(view_menu, "Inline mode", "I", lambda: self.controls.select_axis("inline"))
        self._add_action(view_menu, "Crossline mode", "X", lambda: self.controls.select_axis("xline"))
        self._add_action(view_menu, "Time/Depth mode", "T", lambda: self.controls.select_axis("time"))
        self._add_action(view_menu, "Cycle colormap", "C", self._cycle_colormap)
        self._add_action(view_menu, "Reset gain/clip", "R", self.controls.reset_display)

        export_menu = menubar.addMenu("&Export")
        self._add_action(export_menu, "Export current slice (PNG)", "Ctrl+S", self._quick_export_png)
        self._add_action(export_menu, "Export range…", "Ctrl+Shift+S", self._open_export_dialog)

        tools_menu = menubar.addMenu("&Tools")
        self._random_line_action = self._add_action(
            tools_menu, "Random Line…", "Ctrl+L", self._open_random_line
        )
        self._random_line_action.setEnabled(False)
        self._add_action(tools_menu, "Compare Two Volumes…", "Ctrl+Shift+L",
                         self._open_comparison)

        help_menu = menubar.addMenu("&Help")
        self._add_action(help_menu, "About", None, self._about)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Main")
        self._add_action(tb, "Open", None, self._open_file)
        self._add_action(tb, "Export Slice", None, self._quick_export_png)
        self._add_action(tb, "Export Range", None, self._open_export_dialog)

    def _install_shortcuts(self) -> None:
        self._add_action(self, "prev", "Left", lambda: self.controls.step(-1))
        self._add_action(self, "next", "Right", lambda: self.controls.step(1))

    def _add_action(self, target, text, shortcut, slot) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        if isinstance(target, QMainWindow) or target is self:
            self.addAction(action)
        else:
            target.addAction(action)
        return action

    # -- file open -------------------------------------------------------
    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open SEG-Y", "", "SEG-Y (*.sgy *.segy);;All files (*)"
        )
        if not path:
            return
        self._load_path(path)

    def _load_path(self, path: str) -> None:
        if self._slice_worker is not None and self._slice_worker.isRunning():
            QMessageBox.information(self, "Load", "Wait for random-line extraction to finish.")
            return
        if self._load_worker is not None and self._load_worker.isRunning():
            return

        self._loader.close()
        self._loader = SegyLoader()

        progress = QProgressDialog(
            f"Scanning {os.path.basename(path)}…", None, 0, 0, self
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self._load_progress = progress

        worker = LoadWorker(self._loader, path)
        self._load_worker = worker
        worker.finished_ok.connect(lambda vol: self._load_finished(vol, path))
        worker.failed.connect(self._load_failed)
        worker.start()

    def _load_finished(self, volume: "SeismicVolume", path: str) -> None:
        if self._load_progress is not None:
            self._load_progress.reset()
            self._load_progress = None
        self._load_worker = None

        self._volume = volume
        self.controls.set_volume(volume)
        self.controls.set_index_enabled(True)
        self._random_line_action.setEnabled(True)
        self.setWindowTitle(f"SEG-Y 3D Viewer — {os.path.basename(path)}")
        self._refresh_slice()
        self.statusBar().showMessage(
            f"Loaded {os.path.basename(path)}  |  "
            f"IL {volume.inlines[0]}–{volume.inlines[-1]}  "
            f"XL {volume.xlines[0]}–{volume.xlines[-1]}  "
            f"T {volume.twt[0]:.0f}–{volume.twt[-1]:.0f}  "
            f"({'lazy' if volume.lazy else 'in-memory'})"
        )

    def _load_failed(self, message: str) -> None:
        if self._load_progress is not None:
            self._load_progress.reset()
            self._load_progress = None
        self._load_worker = None
        QMessageBox.critical(self, "Load error", message)

    def _prompt_manual_dims(self, path: str) -> Optional[SeismicVolume]:
        n_il, ok = QInputDialog.getInt(self, "Manual geometry", "Number of inlines:", 1, 1)
        if not ok:
            return None
        n_xl, ok = QInputDialog.getInt(self, "Manual geometry", "Number of crosslines:", 1, 1)
        if not ok:
            return None
        try:
            return self._loader.load(path, manual_dims=(n_il, n_xl))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load error", f"Manual load failed:\n{exc}")
            return None

    # -- slice display ---------------------------------------------------
    def _refresh_slice(self) -> None:
        if self._volume is None:
            return
        axis = self.controls.axis
        index = self.controls.current_index
        self.controls.set_index_enabled(True)
        try:
            self._current_slice = slicer.extract_slice(
                self._volume, axis, index, loader=self._loader
            )
        except Exception as exc:  # noqa: BLE001
            self.statusBar().showMessage(f"Slice error: {exc}")
            return
        self._redraw()
        self.statusBar().showMessage(
            f"{axis} {self._current_slice.index}  |  shape {self._current_slice.data.shape}"
        )

    def _redraw(self) -> None:
        if self._current_slice is None:
            return
        self.viewer.render_slice(
            self._current_slice,
            colormap=self.controls.colormap,
            clip_percentile=self.controls.clip,
            gain=self.controls.gain,
        )

    def _on_scroll(self, step: int) -> None:
        self.controls.step(step)

    def _on_hover(self, x: float, y: float, axis: str) -> None:
        if axis == "random":
            self.statusBar().showMessage(f"Random line  |  distance={x:.1f}  y={y:.1f}")
        else:
            self.statusBar().showMessage(f"{axis} {self.controls.current_index}  |  x={x:.1f}  y={y:.1f}")

    def _cycle_colormap(self) -> None:
        self.controls.set_colormap(next_colormap(self.controls.colormap))

    # -- random line ----------------------------------------------------
    def _open_random_line(self) -> None:
        if self._volume is None:
            return
        dlg = RandomLineDialog(self._volume, self._loader, parent=self)
        if not dlg.exec():
            return
        vertices = dlg.get_vertices()
        if len(vertices) < 2:
            return
        self.controls.setEnabled(False)
        self._random_line_action.setEnabled(False)
        self.statusBar().showMessage("Extracting random line…")
        worker = RandomLineWorker(self._volume, vertices, self._loader)
        self._slice_worker = worker
        worker.finished_ok.connect(self._random_line_ready)
        worker.failed.connect(self._random_line_failed)
        worker.start()

    def _random_line_ready(self, sr: SliceResult) -> None:
        self._current_slice = sr
        self.controls.setEnabled(True)
        self.controls.set_index_enabled(False)
        self._random_line_action.setEnabled(True)
        self._redraw()
        self.setWindowTitle(f"SEG-Y 3D Viewer — Random line — {sr.data.shape[0]} traces")
        self.statusBar().showMessage(f"Random line — {sr.data.shape[0]} traces")

    def _random_line_failed(self, message: str) -> None:
        self.controls.setEnabled(True)
        self._random_line_action.setEnabled(True)
        QMessageBox.critical(self, "Random line error", message)

    # -- two-volume comparison -------------------------------------------
    def _open_comparison(self) -> None:
        default = self._volume.file_path if self._volume is not None else None
        dlg = ComparisonDialog(default_path1=default, parent=self)
        dlg.exec()

    # -- export ----------------------------------------------------------
    def _quick_export_png(self) -> None:
        if self._current_slice is None:
            QMessageBox.information(self, "Export", "Load a file and select a slice first.")
            return
        name = self._source_name()
        if self._current_slice.axis == "random":
            default = f"{name}_random_line.png"
            title = f"{name}  random line ({self._current_slice.data.shape[0]} traces)"
        else:
            default = f"{name}_{self._current_slice.axis}_{self._current_slice.index:04d}.png"
            title = f"{name}  {self._current_slice.axis} {self._current_slice.index}"
        path, _ = QFileDialog.getSaveFileName(self, "Export PNG", default, "PNG (*.png)")
        if not path:
            return
        try:
            exporter.export_png(
                self._current_slice, path,
                colormap=self.controls.colormap,
                clip_percentile=self.controls.clip,
                gain=self.controls.gain,
                title=title,
            )
            self.statusBar().showMessage(f"Saved {path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export error", str(exc))

    def _open_export_dialog(self) -> None:
        if self._volume is None or self._current_slice is None:
            QMessageBox.information(self, "Export", "Load a file first.")
            return
        is_random = self._current_slice.axis == "random"
        axis = self._current_slice.axis if is_random else self.controls.axis
        values = np.array([0]) if is_random else self._axis_values(axis)
        dlg = ExportDialog(
            axis, self.controls.current_index,
            int(values[0]), int(values[-1]),
            self._source_name(), self, allow_range=not is_random,
        )
        if dlg.exec():
            self._run_export(dlg.options())

    def _run_export(self, opts: ExportOptions) -> None:
        if not opts.output_path:
            QMessageBox.warning(self, "Export", "Please choose an output path.")
            return

        if opts.mode == "single":
            self._export_single(opts)
            return

        # Range -> gather slices, run worker.
        axis = self.controls.axis
        values = self._axis_values(axis)
        lo, hi = sorted((opts.start, opts.end))
        targets = [int(v) for v in values if lo <= int(v) <= hi]
        if not targets:
            QMessageBox.warning(self, "Export", "Range selects no slices.")
            return

        try:
            slices = [
                slicer.extract_slice(self._volume, axis, t, loader=self._loader)
                for t in targets
            ]
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export error", str(exc))
            return

        outdir = opts.output_path
        if not os.path.isdir(outdir):
            QMessageBox.warning(self, "Export", "For a range, output must be a folder.")
            return

        progress = QProgressDialog("Exporting…", "Cancel", 0, len(slices), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)

        worker = ExportWorker(
            slices, outdir, opts.fmt, opts.name_template, self._source_name(),
            self._volume.sample_interval, self._volume.binary_header.get("format", 5),
            self.controls.colormap, self.controls.clip, self.controls.gain,
        )
        self._worker = worker

        worker.progress.connect(lambda d, t, p: (progress.setValue(d), progress.setLabelText(os.path.basename(p))))
        worker.finished_ok.connect(lambda n: (progress.reset(), self.statusBar().showMessage(f"Exported {n} files to {outdir}")))
        worker.failed.connect(lambda msg: (progress.reset(), QMessageBox.critical(self, "Export error", msg)))
        progress.canceled.connect(worker.abort)
        worker.start()

    def _export_single(self, opts: ExportOptions) -> None:
        sr = self._current_slice
        try:
            if opts.fmt == "png":
                exporter.export_png(sr, opts.output_path, self.controls.colormap,
                                    self.controls.clip, self.controls.gain)
            elif opts.fmt == "npy":
                exporter.export_npy(sr, opts.output_path)
            else:
                exporter.export_segy(sr, opts.output_path, self._volume.sample_interval,
                                     self._volume.binary_header.get("format", 5))
            self.statusBar().showMessage(f"Saved {opts.output_path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export error", str(exc))

    # -- helpers ---------------------------------------------------------
    def _axis_values(self, axis: str) -> np.ndarray:
        if axis == "inline":
            return self._volume.inlines
        if axis == "xline":
            return self._volume.xlines
        return self._volume.twt

    def _source_name(self) -> str:
        if self._volume is None:
            return "slice"
        return os.path.splitext(os.path.basename(self._volume.file_path))[0]

    def _about(self) -> None:
        QMessageBox.about(
            self, "About SEG-Y 3D Viewer",
            "SEG-Y 3D Viewer\n\nLoad, visualize, and export 3D SEG-Y as 2D slices.\n"
            "Built with segyio, numpy, matplotlib, PyQt6, and Pillow.",
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.abort()
            self._worker.wait(2000)
        if self._slice_worker is not None and self._slice_worker.isRunning():
            self._slice_worker.wait(2000)
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.wait(5000)
        self._loader.close()
        super().closeEvent(event)
