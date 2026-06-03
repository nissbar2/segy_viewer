"""Matplotlib canvas embedded in Qt for displaying 2D slices."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QWidget, QVBoxLayout

from core.slicer import SliceResult
from utils.colormap import get_colormap
from utils.scale import symmetric_clip


class ViewerWidget(QWidget):
    """Renders a SliceResult and emits scroll events for slice stepping."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 5))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.10, right=0.88, top=0.93, bottom=0.10)
        self._colorbar = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self._scroll_cb: Optional[Callable[[int], None]] = None
        self._hover_cb: Optional[Callable[[float, float, str], None]] = None
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)

        self._current: Optional[SliceResult] = None

    # -- callbacks -------------------------------------------------------
    def set_scroll_callback(self, cb: Callable[[int], None]) -> None:
        self._scroll_cb = cb

    def set_hover_callback(self, cb: Callable[[float, float, str], None]) -> None:
        self._hover_cb = cb

    def _on_scroll(self, event) -> None:
        if self._scroll_cb is None:
            return
        step = 1 if event.button == "up" else -1
        self._scroll_cb(step)

    def _on_motion(self, event) -> None:
        if self._hover_cb is None or self._current is None:
            return
        if event.inaxes != self.ax or event.xdata is None:
            return
        self._hover_cb(event.xdata, event.ydata, self._current.axis)

    # -- rendering -------------------------------------------------------
    def render_slice(
        self,
        sr: SliceResult,
        colormap: str = "seismic",
        clip_percentile: float = 99.0,
        gain: float = 1.0,
    ) -> None:
        """Draw ``sr`` on the canvas."""
        self._current = sr
        data = np.asarray(sr.data, dtype=np.float32) * float(gain)

        # Orientation + extent so axes show physical coordinates.
        if sr.axis in ("inline", "xline", "random"):
            img = data.T  # (samples, spatial)
            extent = [
                float(sr.x_coords[0]), float(sr.x_coords[-1]),
                float(sr.y_coords[-1]), float(sr.y_coords[0]),
            ]
            aspect = "auto"
        else:  # time slice
            img = data  # (inline, xline)
            extent = [
                float(sr.x_coords[0]), float(sr.x_coords[-1]),
                float(sr.y_coords[-1]), float(sr.y_coords[0]),
            ]
            aspect = "equal"

        clip = symmetric_clip(img, clip_percentile)
        norm = Normalize(vmin=-clip, vmax=clip)
        cmap = get_colormap(colormap)

        self.ax.clear()
        im = self.ax.imshow(
            img, cmap=cmap, norm=norm, aspect=aspect,
            extent=extent, interpolation="nearest", origin="upper",
        )
        self.ax.set_xlabel(sr.x_label)
        self.ax.set_ylabel(sr.y_label)
        if sr.axis == "random":
            self.ax.set_title(f"Random line ({sr.data.shape[0]} traces)")
        else:
            self.ax.set_title(f"{sr.axis.capitalize()} {sr.index}")

        if self._colorbar is None:
            self._colorbar = self.figure.colorbar(im, ax=self.ax, shrink=0.8, label="Amplitude")
        else:
            self._colorbar.update_normal(im)

        self.canvas.draw_idle()
