"""Controls panel: axis selector, slice index, colormap, clip, gain."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup, QComboBox, QDoubleSpinBox, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QRadioButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from core.volume import SeismicVolume
from utils.colormap import available_colormaps, DEFAULT_COLORMAP

DEFAULT_CLIP = 99.0
DEFAULT_GAIN = 1.0


class ControlsPanel(QWidget):
    """Emits signals when the user changes any display parameter."""

    axis_changed = pyqtSignal(str)
    index_changed = pyqtSignal(int)       # physical number
    colormap_changed = pyqtSignal(str)
    clip_changed = pyqtSignal(float)
    gain_changed = pyqtSignal(float)
    export_slice_requested = pyqtSignal()
    export_range_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._volume: Optional[SeismicVolume] = None
        self._axis = "inline"
        self._axis_values = np.array([0])
        self._build()

    # -- UI construction -------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)

        # Axis selector
        axis_box = QGroupBox("Axis")
        axis_layout = QHBoxLayout(axis_box)
        self.rb_inline = QRadioButton("Inline")
        self.rb_xline = QRadioButton("Crossline")
        self.rb_time = QRadioButton("Time/Depth")
        self.rb_inline.setChecked(True)
        self._axis_group = QButtonGroup(self)
        for rb, name in (
            (self.rb_inline, "inline"),
            (self.rb_xline, "xline"),
            (self.rb_time, "time"),
        ):
            self._axis_group.addButton(rb)
            axis_layout.addWidget(rb)
            rb.toggled.connect(lambda checked, n=name: checked and self._on_axis(n))
        root.addWidget(axis_box)

        # Slice index
        self.idx_box = QGroupBox("Slice index")
        idx_layout = QVBoxLayout(self.idx_box)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.spin_index = QSpinBox()
        srow = QHBoxLayout()
        srow.addWidget(self.slider)
        srow.addWidget(self.spin_index)
        idx_layout.addLayout(srow)
        self.lbl_index = QLabel("—")
        idx_layout.addWidget(self.lbl_index)
        root.addWidget(self.idx_box)
        self.slider.valueChanged.connect(self._on_slider)
        self.spin_index.valueChanged.connect(self._on_spin)

        # Display params
        disp_box = QGroupBox("Display")
        disp_layout = QVBoxLayout(disp_box)

        cmap_row = QHBoxLayout()
        cmap_row.addWidget(QLabel("Colormap:"))
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(available_colormaps())
        self.combo_cmap.setCurrentText(DEFAULT_COLORMAP)
        cmap_row.addWidget(self.combo_cmap)
        disp_layout.addLayout(cmap_row)
        self.combo_cmap.currentTextChanged.connect(self.colormap_changed)

        clip_row = QHBoxLayout()
        clip_row.addWidget(QLabel("Clip %:"))
        self.spin_clip = QDoubleSpinBox()
        self.spin_clip.setRange(0.0, 100.0)
        self.spin_clip.setSingleStep(0.5)
        self.spin_clip.setValue(DEFAULT_CLIP)
        clip_row.addWidget(self.spin_clip)
        disp_layout.addLayout(clip_row)
        self.spin_clip.valueChanged.connect(self.clip_changed)

        gain_row = QHBoxLayout()
        gain_row.addWidget(QLabel("Gain:"))
        self.spin_gain = QDoubleSpinBox()
        self.spin_gain.setRange(0.01, 1000.0)
        self.spin_gain.setSingleStep(0.1)
        self.spin_gain.setValue(DEFAULT_GAIN)
        gain_row.addWidget(self.spin_gain)
        disp_layout.addLayout(gain_row)
        self.spin_gain.valueChanged.connect(self.gain_changed)

        root.addWidget(disp_box)

        # Export buttons
        self.btn_export_slice = QPushButton("Export Slice")
        self.btn_export_range = QPushButton("Export Range...")
        root.addWidget(self.btn_export_slice)
        root.addWidget(self.btn_export_range)
        self.btn_export_slice.clicked.connect(self.export_slice_requested)
        self.btn_export_range.clicked.connect(self.export_range_requested)

        root.addStretch(1)
        self.setEnabled(False)

    # -- public API ------------------------------------------------------
    def set_volume(self, volume: SeismicVolume) -> None:
        self._volume = volume
        self.setEnabled(True)
        self._on_axis(self._axis, emit=False)

    @property
    def axis(self) -> str:
        return self._axis

    @property
    def current_index(self) -> int:
        return int(self.spin_index.value())

    @property
    def colormap(self) -> str:
        return self.combo_cmap.currentText()

    @property
    def clip(self) -> float:
        return float(self.spin_clip.value())

    @property
    def gain(self) -> float:
        return float(self.spin_gain.value())

    def set_colormap(self, name: str) -> None:
        self.combo_cmap.setCurrentText(name)

    def reset_display(self) -> None:
        self.spin_clip.setValue(DEFAULT_CLIP)
        self.spin_gain.setValue(DEFAULT_GAIN)

    def select_axis(self, axis: str) -> None:
        rb = {"inline": self.rb_inline, "xline": self.rb_xline, "time": self.rb_time}[axis]
        if rb.isChecked():
            self._on_axis(axis)
        else:
            rb.setChecked(True)

    def step(self, delta: int) -> None:
        if not self.idx_box.isEnabled():
            return
        self.spin_index.setValue(self.spin_index.value() + delta)

    def set_index_enabled(self, enabled: bool) -> None:
        self.idx_box.setEnabled(enabled)

    # -- internal handlers ----------------------------------------------
    def _axis_array(self, axis: str) -> np.ndarray:
        if self._volume is None:
            return np.array([0])
        if axis == "inline":
            return self._volume.inlines
        if axis == "xline":
            return self._volume.xlines
        return self._volume.twt

    def _on_axis(self, axis: str, emit: bool = True) -> None:
        self._axis = axis
        if self._volume is None:
            return
        values = self._axis_array(axis)
        self._axis_values = values
        vmin, vmax = int(values[0]), int(values[-1])

        # Block signals while reconfiguring the slider/spin ranges.
        self.slider.blockSignals(True)
        self.spin_index.blockSignals(True)
        self.slider.setMinimum(vmin)
        self.slider.setMaximum(vmax)
        self.spin_index.setMinimum(vmin)
        self.spin_index.setMaximum(vmax)
        mid = int(values[len(values) // 2])
        self.slider.setValue(mid)
        self.spin_index.setValue(mid)
        self.slider.blockSignals(False)
        self.spin_index.blockSignals(False)
        self.lbl_index.setText(f"{axis}: {mid}  (range {vmin}–{vmax})")

        if emit:
            self.axis_changed.emit(axis)
        self.index_changed.emit(mid)

    def _on_slider(self, value: int) -> None:
        self.spin_index.blockSignals(True)
        self.spin_index.setValue(value)
        self.spin_index.blockSignals(False)
        self.lbl_index.setText(f"{self._axis}: {value}")
        self.index_changed.emit(value)

    def _on_spin(self, value: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.lbl_index.setText(f"{self._axis}: {value}")
        self.index_changed.emit(value)
