"""Dialog for drawing an arbitrary line on an inline/crossline basemap."""

from __future__ import annotations

from typing import List, Tuple

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from core.slicer import extract_slice
from core.volume import SeismicVolume

Vertex = Tuple[float, float]


class RandomLineDialog(QDialog):
    """Collect a polyline in physical ``(inline, crossline)`` coordinates."""

    def __init__(self, volume: SeismicVolume, loader=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Random Line")
        self.resize(760, 600)
        self._volume = volume
        self._loader = loader
        self._points: List[Vertex] = []
        self.vertices: List[Vertex] = []

        self.figure = Figure(figsize=(7, 5))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._line, = self.ax.plot([], [], "-o", color="tab:red", linewidth=1.5)

        self._build_ui()
        self._draw_basemap()
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.canvas.setFocus()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(self.canvas)

        row = QHBoxLayout()
        self.lbl_count = QLabel("Vertices: 0")
        row.addWidget(self.lbl_count)
        row.addStretch(1)
        self.btn_clear = QPushButton("Clear")
        row.addWidget(self.btn_clear)
        root.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.btn_extract = buttons.addButton(
            "Extract", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.btn_extract.setEnabled(False)
        self.btn_clear.clicked.connect(self._clear)
        self.btn_extract.clicked.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _draw_basemap(self) -> None:
        volume = self._volume
        try:
            sr = extract_slice(
                volume, "time", volume.twt[len(volume.twt) // 2], self._loader
            )
            self.ax.imshow(
                sr.data,
                cmap="gray",
                alpha=0.45,
                aspect="auto",
                extent=[
                    float(volume.xlines.min()), float(volume.xlines.max()),
                    float(volume.inlines.max()), float(volume.inlines.min()),
                ],
                interpolation="nearest",
            )
        except Exception:
            pass
        self.ax.set_xlim(float(volume.xlines.min()), float(volume.xlines.max()))
        self.ax.set_ylim(float(volume.inlines.min()), float(volume.inlines.max()))
        self.ax.set_xlabel("Crossline")
        self.ax.set_ylabel("Inline")
        self.ax.set_title("Left click to add vertices; right click to undo")
        self.ax.grid(True, color="white", alpha=0.35, linewidth=0.6)
        self._redraw_line()

    def _on_click(self, event) -> None:
        if event.inaxes != self.ax:
            return
        if event.button == 1 and event.xdata is not None and event.ydata is not None:
            self._points.append((float(event.ydata), float(event.xdata)))
            self._redraw_line()
            if event.dblclick:
                self.btn_extract.setFocus()
        elif event.button == 3 and self._points:
            self._points.pop()
            self._redraw_line()

    def _on_key(self, event) -> None:
        if event.key == "escape":
            self._clear()
        elif event.key in ("enter", "return") and len(self._points) >= 2:
            self.btn_extract.setFocus()

    def _clear(self) -> None:
        self._points.clear()
        self._redraw_line()

    def _redraw_line(self) -> None:
        self._line.set_data(
            [xl for _, xl in self._points],
            [il for il, _ in self._points],
        )
        self.lbl_count.setText(f"Vertices: {len(self._points)}")
        self.btn_extract.setEnabled(len(self._points) >= 2)
        self.canvas.draw_idle()

    def _accept(self) -> None:
        if len(self._points) >= 2:
            self.vertices = list(self._points)
            self.accept()

    def get_vertices(self) -> List[Vertex]:
        return list(self.vertices)
