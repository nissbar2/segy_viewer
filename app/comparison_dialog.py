"""Two-volume geometry-aware comparison dialog.

Three-step workflow implemented as a QStackedWidget:
  Page 0 – File selection: pick two SEG-Y files, load, validate coordinates.
  Page 1 – Basemap: draw a polyline across both survey footprints.
  Page 2 – Comparison viewer: side-by-side sections with a shared distance
            axis; coloured NaN gaps where the line misses a survey.
"""

from __future__ import annotations

import os
import traceback
from typing import List, Optional, Tuple

import numpy as np
import numpy.ma as ma
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)
from shapely.geometry import LineString

from app.segy_loader import SegyLoader, SegyLoadError
from core.exporter import export_npy, export_png, export_segy
from core.geometry import (
    TwoVolumeResult,
    extract_two_volume_random_line,
    median_bin_spacing,
    survey_footprint,
    survey_overlap,
    validate_geometry,
)
from core.volume import SeismicVolume
from utils.colormap import available_colormaps, DEFAULT_COLORMAP
from utils.scale import symmetric_clip

# Survey colours used throughout the dialog.
_C1 = "#2196F3"   # blue  – vol 1
_C2 = "#FF9800"   # orange – vol 2
_COV = "#4CAF50"  # green  – overlap


# ---------------------------------------------------------------------------
# Background extraction worker
# ---------------------------------------------------------------------------

class _ExtractionWorker(QThread):
    finished_ok = pyqtSignal(object)  # TwoVolumeResult
    failed = pyqtSignal(str)

    def __init__(self, vol1, vol2, vertices_xy, loader1, loader2) -> None:
        super().__init__()
        self._args = (vol1, vol2, vertices_xy, loader1, loader2)

    def run(self) -> None:
        try:
            result = extract_two_volume_random_line(*self._args)
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


# ---------------------------------------------------------------------------
# Shapely geometry drawing helpers
# ---------------------------------------------------------------------------

def _polygon_patch(shapely_poly, facecolor, edgecolor, alpha=0.25, linewidth=1.5):
    coords = np.array(shapely_poly.exterior.coords)
    return MplPolygon(
        coords, closed=True,
        facecolor=facecolor, alpha=alpha,
        edgecolor=edgecolor, linewidth=linewidth,
    )


def _draw_geom_line(ax, geom, **kwargs) -> None:
    """Draw a shapely geometry that may contain line components."""
    if geom is None or geom.is_empty:
        return
    from shapely.geometry import LineString, MultiLineString, GeometryCollection
    if isinstance(geom, LineString):
        xs, ys = geom.xy
        ax.plot(list(xs), list(ys), **kwargs)
    elif isinstance(geom, MultiLineString):
        for g in geom.geoms:
            _draw_geom_line(ax, g, **kwargs)
    elif isinstance(geom, GeometryCollection):
        for g in geom.geoms:
            _draw_geom_line(ax, g, **kwargs)


# ---------------------------------------------------------------------------
# ComparisonDialog
# ---------------------------------------------------------------------------

class ComparisonDialog(QDialog):
    """Multi-step dialog for the two-volume geometry-aware comparison."""

    def __init__(self, default_path1: Optional[str] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Two Volumes")
        self.resize(1020, 720)

        # State
        self._vol1: Optional[SeismicVolume] = None
        self._vol2: Optional[SeismicVolume] = None
        self._loader1 = SegyLoader()
        self._loader2 = SegyLoader()
        self._fp1 = None   # shapely footprint vol1
        self._fp2 = None   # shapely footprint vol2
        self._overlap = None
        self._bs1: float = 1.0
        self._bs2: float = 1.0
        self._points_xy: List[Tuple[float, float]] = []
        self._result: Optional[TwoVolumeResult] = None
        self._worker: Optional[_ExtractionWorker] = None

        self._build_ui()
        if default_path1:
            self._edit1.setText(default_path1)

    # -- UI construction ----------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        self._stack = QStackedWidget()
        root.addWidget(self._stack)

        self._stack.addWidget(self._build_file_page())
        self._stack.addWidget(self._build_basemap_page())
        self._stack.addWidget(self._build_comparison_page())

    def _build_file_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        notice = QLabel(
            "<b>Note:</b> both volumes are assumed to use the <i>same</i> "
            "coordinate reference system and units. No CRS transformation is applied."
        )
        notice.setWordWrap(True)
        notice.setStyleSheet("QLabel { background: #FFF9C4; padding: 6px; }")
        layout.addWidget(notice)

        for attr, label in (("_edit1", "Primary volume:"), ("_edit2", "Secondary volume:")):
            box = QGroupBox(label)
            row = QHBoxLayout(box)
            edit = QLineEdit()
            btn = QPushButton("Browse…")
            row.addWidget(edit)
            row.addWidget(btn)
            setattr(self, attr, edit)
            btn.clicked.connect(lambda _=None, e=edit: self._browse(e))
            layout.addWidget(box)

        self._warn_label = QLabel("")
        self._warn_label.setWordWrap(True)
        self._warn_label.setStyleSheet("QLabel { color: #B71C1C; }")
        layout.addWidget(self._warn_label)

        layout.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self._btn_load = buttons.addButton(
            "Load & Draw Basemap", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._btn_load.clicked.connect(self._load_volumes)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        return page

    def _build_basemap_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self._bm_fig = Figure(figsize=(8, 5))
        self._bm_canvas = FigureCanvas(self._bm_fig)
        self._bm_ax = self._bm_fig.add_subplot(111)
        layout.addWidget(self._bm_canvas, stretch=1)

        self._bm_canvas.mpl_connect("button_press_event", self._bm_on_click)
        self._bm_canvas.mpl_connect("key_press_event", self._bm_on_key)
        self._bm_canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        info_row = QHBoxLayout()
        self._bm_lbl = QLabel("Left click to add vertices  ·  Right click to undo  ·  Enter/double-click to finish")
        self._bm_lbl.setWordWrap(True)
        info_row.addWidget(self._bm_lbl, stretch=1)
        layout.addLayout(info_row)

        btn_row = QHBoxLayout()
        self._btn_bm_back = QPushButton("← Back")
        self._btn_bm_clear = QPushButton("Clear")
        self._btn_bm_extract = QPushButton("Extract")
        self._btn_bm_extract.setEnabled(False)
        self._btn_bm_cancel = QPushButton("Cancel")
        for b in (self._btn_bm_back, self._btn_bm_clear,
                  self._btn_bm_extract, self._btn_bm_cancel):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._btn_bm_back.clicked.connect(lambda: self._stack.setCurrentIndex(0))
        self._btn_bm_clear.clicked.connect(self._bm_clear)
        self._btn_bm_extract.clicked.connect(self._run_extraction)
        self._btn_bm_cancel.clicked.connect(self.reject)
        return page

    def _build_comparison_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self._cmp_fig = Figure(figsize=(12, 5))
        self._cmp_canvas = FigureCanvas(self._cmp_fig)
        self._cmp_canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout.addWidget(self._cmp_canvas, stretch=1)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Colormap:"))
        self._cmp_cmap = QComboBox()
        self._cmp_cmap.addItems(available_colormaps())
        self._cmp_cmap.setCurrentText(DEFAULT_COLORMAP)
        ctrl_row.addWidget(self._cmp_cmap)
        ctrl_row.addWidget(QLabel("Gain:"))
        self._cmp_gain = QDoubleSpinBox()
        self._cmp_gain.setRange(0.01, 1000.0)
        self._cmp_gain.setSingleStep(0.1)
        self._cmp_gain.setValue(1.0)
        ctrl_row.addWidget(self._cmp_gain)
        ctrl_row.addWidget(QLabel("Clip %:"))
        self._cmp_clip = QDoubleSpinBox()
        self._cmp_clip.setRange(0.0, 100.0)
        self._cmp_clip.setSingleStep(0.5)
        self._cmp_clip.setValue(99.0)
        ctrl_row.addWidget(self._cmp_clip)
        self._cmp_cmap.currentTextChanged.connect(self._redraw_comparison)
        self._cmp_gain.valueChanged.connect(self._redraw_comparison)
        self._cmp_clip.valueChanged.connect(self._redraw_comparison)
        ctrl_row.addStretch(1)
        layout.addLayout(ctrl_row)

        btn_row = QHBoxLayout()
        self._btn_edit_line = QPushButton("← Edit Line")
        self._btn_exp1 = QPushButton("Export Vol 1…")
        self._btn_exp2 = QPushButton("Export Vol 2…")
        self._btn_cmp_close = QPushButton("Close")
        for b in (self._btn_edit_line, self._btn_exp1,
                  self._btn_exp2, self._btn_cmp_close):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._btn_edit_line.clicked.connect(lambda: self._stack.setCurrentIndex(1))
        self._btn_exp1.clicked.connect(lambda: self._export_section(1))
        self._btn_exp2.clicked.connect(lambda: self._export_section(2))
        self._btn_cmp_close.clicked.connect(self.accept)
        return page

    # -- File selection helpers --------------------------------------------

    def _browse(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open SEG-Y", "", "SEG-Y (*.sgy *.segy);;All files (*)"
        )
        if path:
            edit.setText(path)

    def _load_volumes(self) -> None:
        p1 = self._edit1.text().strip()
        p2 = self._edit2.text().strip()
        if not p1 or not p2:
            self._warn_label.setText("Please select both files.")
            return

        self._warn_label.setText("Loading…")
        self._btn_load.setEnabled(False)

        errs = []
        for attr, path, loader in (
            ("_vol1", p1, self._loader1),
            ("_vol2", p2, self._loader2),
        ):
            try:
                loader.close()
                setattr(self, attr, loader.load(path))
            except Exception as exc:
                errs.append(f"{os.path.basename(path)}: {exc}")

        self._btn_load.setEnabled(True)
        if errs:
            self._warn_label.setText("Load errors:\n" + "\n".join(errs))
            return

        warnings = validate_geometry(self._vol1, self._vol2)
        self._warn_label.setText("\n".join(warnings))

        if self._vol1.trace_x is None or self._vol2.trace_x is None:
            self._warn_label.setText(
                (self._warn_label.text() + "\n").strip() +
                "\nOne or both volumes have no real-world coordinates. "
                "The comparison requires CDP_X/CDP_Y or SourceX/SourceY headers."
            )
            return

        self._fp1 = survey_footprint(self._vol1.trace_x, self._vol1.trace_y)
        self._fp2 = survey_footprint(self._vol2.trace_x, self._vol2.trace_y)
        self._overlap = survey_overlap(self._fp1, self._fp2)
        self._bs1 = median_bin_spacing(self._vol1.trace_x, self._vol1.trace_y)
        self._bs2 = median_bin_spacing(self._vol2.trace_x, self._vol2.trace_y)

        self._points_xy = []
        self._draw_basemap()
        self._stack.setCurrentIndex(1)
        self._bm_canvas.setFocus()

    # -- Basemap ------------------------------------------------------------

    def _draw_basemap(self) -> None:
        ax = self._bm_ax
        ax.clear()

        # Survey footprints
        if self._fp1 and not self._fp1.is_empty:
            ax.add_patch(_polygon_patch(self._fp1, _C1, _C1))
        if self._fp2 and not self._fp2.is_empty:
            ax.add_patch(_polygon_patch(self._fp2, _C2, _C2))
        if self._overlap and not self._overlap.is_empty:
            ax.add_patch(_polygon_patch(self._overlap, _COV, _COV, alpha=0.35))

        # Optional dim grayscale time-slice previews
        for vol, loader in ((self._vol1, self._loader1), (self._vol2, self._loader2)):
            if vol is None or vol.trace_x is None:
                continue
            try:
                from core.slicer import extract_slice
                mid_twt = float(vol.twt[len(vol.twt) // 2])
                sr = extract_slice(vol, "time", mid_twt, loader)
                xl_grid = vol.trace_x
                il_grid = vol.trace_y
                ax.imshow(
                    sr.data,
                    cmap="gray",
                    alpha=0.25,
                    aspect="auto",
                    extent=[
                        float(xl_grid.min()), float(xl_grid.max()),
                        float(il_grid.max()), float(il_grid.min()),
                    ],
                    interpolation="nearest",
                )
            except Exception:
                pass

        # Legend proxies
        from matplotlib.patches import Patch
        legend_items = [
            Patch(facecolor=_C1, alpha=0.5, label=self._vol1.vol1_name
                  if False else os.path.basename(self._vol1.file_path)),
            Patch(facecolor=_C2, alpha=0.5, label=os.path.basename(self._vol2.file_path)),
        ]
        if self._overlap and not self._overlap.is_empty:
            legend_items.append(Patch(facecolor=_COV, alpha=0.5, label="Overlap"))
        ax.legend(handles=legend_items, loc="upper right", fontsize=8)

        ax.set_xlabel("X (coordinate units)")
        ax.set_ylabel("Y (coordinate units)")
        ax.set_title("Draw a line across the surveys  (same CRS assumed)")
        ax.grid(True, color="white", alpha=0.3, linewidth=0.5)
        ax.autoscale_view()
        self._bm_line, = ax.plot([], [], "-o", color="crimson", linewidth=1.5, markersize=4)
        self._bm_fig.tight_layout()
        self._bm_canvas.draw_idle()

    def _bm_on_click(self, event) -> None:
        if event.inaxes != self._bm_ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if event.button == 1:
            self._points_xy.append((float(event.xdata), float(event.ydata)))
            self._bm_redraw_line()
            if event.dblclick:
                self._btn_bm_extract.setFocus()
        elif event.button == 3 and self._points_xy:
            self._points_xy.pop()
            self._bm_redraw_line()

    def _bm_on_key(self, event) -> None:
        if event.key == "escape":
            self._bm_clear()
        elif event.key in ("enter", "return") and len(self._points_xy) >= 2:
            self._btn_bm_extract.setFocus()

    def _bm_clear(self) -> None:
        self._points_xy = []
        self._bm_redraw_line()

    def _bm_redraw_line(self) -> None:
        pts = self._points_xy
        n = len(pts)

        # Update the polyline on the canvas.
        if n:
            xs, ys = zip(*pts)
            self._bm_line.set_data(list(xs), list(ys))
        else:
            self._bm_line.set_data([], [])

        # Remove previous colored intersection overlays.
        for artist in getattr(self, "_bm_overlay_artists", []):
            try:
                artist.remove()
            except Exception:
                pass
        self._bm_overlay_artists = []

        # Compute and draw intersections with each survey footprint.
        intersects1 = intersects2 = False
        if n >= 2:
            line = LineString(pts)
            if self._fp1 and not self._fp1.is_empty:
                seg1 = line.intersection(self._fp1)
                if not seg1.is_empty:
                    intersects1 = True
                    ax = self._bm_ax
                    _draw_geom_line(ax, seg1, color=_C1, linewidth=3, alpha=0.8)
                    # Collect drawn artists for later removal.
                    self._bm_overlay_artists.extend(ax.lines[-1:])

            if self._fp2 and not self._fp2.is_empty:
                seg2 = line.intersection(self._fp2)
                if not seg2.is_empty:
                    intersects2 = True
                    ax = self._bm_ax
                    _draw_geom_line(ax, seg2, color=_C2, linewidth=3, alpha=0.8)
                    self._bm_overlay_artists.extend(ax.lines[-1:])

        # Update status label.
        survey_parts = []
        if intersects1:
            survey_parts.append(f"Vol 1 ({os.path.basename(self._vol1.file_path)})")
        if intersects2:
            survey_parts.append(f"Vol 2 ({os.path.basename(self._vol2.file_path)})")
        if survey_parts:
            info = f"Vertices: {n}  ·  Intersects: {', '.join(survey_parts)}"
        elif n >= 2:
            info = f"Vertices: {n}  ·  Line does not intersect any survey"
        else:
            info = f"Vertices: {n}  ·  Left click to add vertices"
        self._bm_lbl.setText(info)

        can_extract = n >= 2 and (intersects1 or intersects2)
        self._btn_bm_extract.setEnabled(can_extract)
        self._bm_canvas.draw_idle()

    # -- Extraction ---------------------------------------------------------

    def _run_extraction(self) -> None:
        if len(self._points_xy) < 2:
            return
        self._btn_bm_extract.setEnabled(False)
        self._btn_bm_clear.setEnabled(False)
        self._bm_lbl.setText("Extracting…")

        worker = _ExtractionWorker(
            self._vol1, self._vol2, self._points_xy,
            self._loader1, self._loader2,
        )
        self._worker = worker
        worker.finished_ok.connect(self._extraction_done)
        worker.failed.connect(self._extraction_failed)
        worker.start()

    def _extraction_done(self, result: TwoVolumeResult) -> None:
        self._result = result
        self._btn_bm_extract.setEnabled(True)
        self._btn_bm_clear.setEnabled(True)
        self._redraw_comparison()
        self._stack.setCurrentIndex(2)

    def _extraction_failed(self, message: str) -> None:
        self._btn_bm_extract.setEnabled(True)
        self._btn_bm_clear.setEnabled(True)
        self._bm_lbl.setText("Extraction failed — see error dialog.")
        QMessageBox.critical(self, "Extraction error", message)

    # -- Comparison viewer --------------------------------------------------

    def _redraw_comparison(self) -> None:
        if self._result is None:
            return
        r = self._result
        gain = float(self._cmp_gain.value())
        clip_pct = float(self._cmp_clip.value())
        cmap_name = self._cmp_cmap.currentText()

        import matplotlib
        cmap = matplotlib.colormaps[cmap_name].copy()
        cmap.set_bad(color="white")

        self._cmp_fig.clear()
        ax1 = self._cmp_fig.add_subplot(121)
        ax2 = self._cmp_fig.add_subplot(122, sharex=ax1)

        for ax, section, twt, avail, name in (
            (ax1, r.section1, r.twt1, r.available1, r.vol1_name),
            (ax2, r.section2, r.twt2, r.available2, r.vol2_name),
        ):
            data = section.astype(np.float32) * gain
            img = ma.masked_invalid(data.T)  # (samples, n_pts)
            clip = symmetric_clip(img.compressed(), clip_pct) if img.count() > 0 else 1.0
            ax.imshow(
                img, cmap=cmap,
                vmin=-clip, vmax=clip,
                aspect="auto",
                extent=[float(r.dist[0]), float(r.dist[-1]),
                        float(twt[-1]), float(twt[0])],
                interpolation="nearest",
                origin="upper",
            )
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel("TWT / Depth")
            ax.set_title(name, fontsize=9)

        self._cmp_fig.tight_layout()
        self._cmp_canvas.draw_idle()

    # -- Export -------------------------------------------------------------

    def _export_section(self, which: int) -> None:
        if self._result is None:
            return
        vol = self._vol1 if which == 1 else self._vol2
        name = os.path.splitext(
            os.path.basename(vol.file_path)
        )[0] + "_random_line"
        fmts = "PNG (*.png);;NumPy (*.npy);;SEG-Y (*.sgy)"
        path, sel = QFileDialog.getSaveFileName(self, "Export section", name, fmts)
        if not path:
            return
        try:
            if sel.startswith("PNG") or path.lower().endswith(".png"):
                sr = self._result.as_slice_result(which, for_segy=False)
                export_png(sr, path,
                           colormap=self._cmp_cmap.currentText(),
                           clip_percentile=float(self._cmp_clip.value()),
                           gain=float(self._cmp_gain.value()))
            elif sel.startswith("NumPy") or path.lower().endswith(".npy"):
                sr = self._result.as_slice_result(which, for_segy=False)
                export_npy(sr, path)
            else:
                sr = self._result.as_slice_result(which, for_segy=True)
                si_ms = (self._vol1 if which == 1 else self._vol2).sample_interval
                src_fmt = (self._vol1 if which == 1 else self._vol2).binary_header.get("format", 5)
                export_segy(sr, path, si_ms, src_fmt)
        except Exception as exc:
            QMessageBox.critical(self, "Export error", str(exc))

    # -- Cleanup ------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        self._loader1.close()
        self._loader2.close()
        super().closeEvent(event)

    def reject(self) -> None:
        self._loader1.close()
        self._loader2.close()
        super().reject()
