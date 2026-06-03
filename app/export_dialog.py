"""Export options dialog: format, mode, range, path, filename template."""

from __future__ import annotations

import os
from dataclasses import dataclass

from PyQt6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QRadioButton, QSpinBox,
    QVBoxLayout,
)


@dataclass
class ExportOptions:
    fmt: str            # 'png' | 'npy' | 'segy'
    mode: str           # 'single' | 'range'
    start: int
    end: int
    output_path: str    # file path (single) or directory (range)
    name_template: str


class ExportDialog(QDialog):
    def __init__(
        self,
        axis: str,
        current_index: int,
        axis_min: int,
        axis_max: int,
        default_name: str,
        parent=None,
        allow_range: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self._axis = axis
        self._default_name = default_name
        self._build(current_index, axis_min, axis_max)
        self.rb_range.setEnabled(allow_range)

    def _build(self, current_index: int, axis_min: int, axis_max: int) -> None:
        root = QVBoxLayout(self)

        # Format
        fmt_box = QGroupBox("Format")
        fmt_layout = QHBoxLayout(fmt_box)
        self.rb_png = QRadioButton("PNG")
        self.rb_npy = QRadioButton("NPY")
        self.rb_segy = QRadioButton("SEG-Y")
        self.rb_png.setChecked(True)
        self._fmt_group = QButtonGroup(self)
        for rb in (self.rb_png, self.rb_npy, self.rb_segy):
            self._fmt_group.addButton(rb)
            fmt_layout.addWidget(rb)
        root.addWidget(fmt_box)

        # Mode
        mode_box = QGroupBox("Mode")
        mode_layout = QHBoxLayout(mode_box)
        self.rb_single = QRadioButton("Single")
        self.rb_range = QRadioButton("Range")
        self.rb_single.setChecked(True)
        self._mode_group = QButtonGroup(self)
        for rb in (self.rb_single, self.rb_range):
            self._mode_group.addButton(rb)
            mode_layout.addWidget(rb)
        root.addWidget(mode_box)

        # Range
        range_box = QGroupBox("Range (physical index)")
        range_layout = QHBoxLayout(range_box)
        range_layout.addWidget(QLabel("Start:"))
        self.spin_start = QSpinBox()
        self.spin_start.setRange(axis_min, axis_max)
        self.spin_start.setValue(current_index)
        range_layout.addWidget(self.spin_start)
        range_layout.addWidget(QLabel("End:"))
        self.spin_end = QSpinBox()
        self.spin_end.setRange(axis_min, axis_max)
        self.spin_end.setValue(min(current_index + 10, axis_max))
        range_layout.addWidget(self.spin_end)
        root.addWidget(range_box)
        range_box.setEnabled(False)
        self.rb_range.toggled.connect(range_box.setEnabled)

        # Output path
        path_box = QGroupBox("Output")
        path_layout = QVBoxLayout(path_box)
        prow = QHBoxLayout()
        self.edit_path = QLineEdit()
        self.btn_browse = QPushButton("Browse…")
        prow.addWidget(self.edit_path)
        prow.addWidget(self.btn_browse)
        path_layout.addLayout(prow)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("Filename template:"))
        self.edit_template = QLineEdit("{name}_{axis}_{index:04d}")
        trow.addWidget(self.edit_template)
        path_layout.addLayout(trow)
        root.addWidget(path_box)
        self.btn_browse.clicked.connect(self._browse)

        # OK / Cancel
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _selected_fmt(self) -> str:
        if self.rb_npy.isChecked():
            return "npy"
        if self.rb_segy.isChecked():
            return "segy"
        return "png"

    def _browse(self) -> None:
        if self.rb_range.isChecked():
            path = QFileDialog.getExistingDirectory(self, "Select output folder")
        else:
            ext = {"png": "PNG (*.png)", "npy": "NumPy (*.npy)", "segy": "SEG-Y (*.sgy)"}
            path, _ = QFileDialog.getSaveFileName(
                self, "Save as", "", ext[self._selected_fmt()]
            )
        if path:
            self.edit_path.setText(path)

    def options(self) -> ExportOptions:
        return ExportOptions(
            fmt=self._selected_fmt(),
            mode="range" if self.rb_range.isChecked() else "single",
            start=int(self.spin_start.value()),
            end=int(self.spin_end.value()),
            output_path=self.edit_path.text().strip(),
            name_template=self.edit_template.text().strip() or "{name}_{axis}_{index:04d}",
        )
