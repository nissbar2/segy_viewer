"""SeismicVolume: the in-memory representation of a 3D SEG-Y cube."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SeismicVolume:
    """A 3D seismic volume plus its geometry and header metadata.

    The data cube is stored as ``(n_inlines, n_xlines, n_samples)`` in
    ``float32``. When ``data`` is ``None`` the volume is in *lazy* mode and
    slices must be read on demand from ``file_path`` via the loader.
    """

    inlines: np.ndarray          # 1D array of inline numbers
    xlines: np.ndarray           # 1D array of crossline numbers
    twt: np.ndarray              # two-way time or depth axis (ms or m)
    sample_interval: float       # in ms
    file_path: str
    binary_header: dict          # raw segyio binary header fields
    data: Optional[np.ndarray] = None   # shape: (IL, XL, T) or None if lazy
    lazy: bool = False
    trace_x: Optional[np.ndarray] = None  # (n_inlines, n_xlines) real-world X
    trace_y: Optional[np.ndarray] = None  # (n_inlines, n_xlines) real-world Y

    @property
    def n_inlines(self) -> int:
        return int(len(self.inlines))

    @property
    def n_xlines(self) -> int:
        return int(len(self.xlines))

    @property
    def n_samples(self) -> int:
        return int(len(self.twt))

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_inlines, self.n_xlines, self.n_samples)

    @property
    def nbytes(self) -> int:
        return self.n_inlines * self.n_xlines * self.n_samples * 4

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        mode = "lazy" if self.lazy else "in-memory"
        return (
            f"SeismicVolume(shape={self.shape}, dt={self.sample_interval}ms, "
            f"mode={mode}, file='{self.file_path}')"
        )
