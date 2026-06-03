"""Slice extraction from a SeismicVolume.

Three slice modes are supported:

    inline -> fix IL index, returns (n_xlines, n_samples)
    xline  -> fix XL index, returns (n_inlines, n_samples)
    time   -> fix T  index, returns (n_inlines, n_xlines)

Indices passed to :func:`extract_slice` are *physical* numbers (e.g. inline
1024), not array positions. They are mapped to array positions internally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .volume import SeismicVolume

VALID_AXES = ("inline", "xline", "time")


@dataclass
class SliceResult:
    data: np.ndarray          # 2D array
    axis: str                 # 'inline' | 'xline' | 'time'
    index: int                # physical number (not array index)
    x_label: str
    y_label: str
    x_coords: np.ndarray
    y_coords: np.ndarray
    # Random-line only: physical IL/XL number for each output trace.
    # None for inline/xline/time slices.
    path_inlines: Optional[np.ndarray] = None
    path_xlines: Optional[np.ndarray] = None


def _nearest_index(axis_values: np.ndarray, physical: int) -> int:
    """Return the array position whose physical value is closest to ``physical``."""
    return int(np.argmin(np.abs(axis_values - physical)))


def axis_values(volume: SeismicVolume, axis: str) -> np.ndarray:
    """Return the array of physical numbers along the slicing axis."""
    if axis == "inline":
        return volume.inlines
    if axis == "xline":
        return volume.xlines
    if axis == "time":
        return volume.twt
    raise ValueError(f"Unknown axis '{axis}'. Expected one of {VALID_AXES}.")


def extract_slice(
    volume: SeismicVolume,
    axis: str,
    index: int,
    loader: Optional[object] = None,
) -> SliceResult:
    """Extract a 2D slice from ``volume``.

    Parameters
    ----------
    volume : SeismicVolume
    axis   : 'inline' | 'xline' | 'time'
    index  : physical number along the chosen axis
    loader : optional object exposing ``read_inline``/``read_xline``/
             ``read_timeslice`` used when the volume is lazy.
    """
    if axis not in VALID_AXES:
        raise ValueError(f"Unknown axis '{axis}'. Expected one of {VALID_AXES}.")

    values = axis_values(volume, axis)
    pos = _nearest_index(values, index)
    physical = int(values[pos])

    if axis == "inline":
        data = _get_inline(volume, pos, loader)
        return SliceResult(
            data=data,
            axis=axis,
            index=physical,
            x_label="Crossline",
            y_label="TWT/Depth",
            x_coords=volume.xlines,
            y_coords=volume.twt,
        )
    if axis == "xline":
        data = _get_xline(volume, pos, loader)
        return SliceResult(
            data=data,
            axis=axis,
            index=physical,
            x_label="Inline",
            y_label="TWT/Depth",
            x_coords=volume.inlines,
            y_coords=volume.twt,
        )
    # time
    data = _get_timeslice(volume, pos, loader)
    return SliceResult(
        data=data,
        axis=axis,
        index=physical,
        x_label="Crossline",
        y_label="Inline",
        x_coords=volume.xlines,
        y_coords=volume.inlines,
    )


def _get_inline(volume: SeismicVolume, pos: int, loader) -> np.ndarray:
    if volume.data is not None:
        return np.asarray(volume.data[pos, :, :], dtype=np.float32)
    if loader is None:
        raise ValueError("Lazy volume requires a loader to read slices.")
    return loader.read_inline(int(volume.inlines[pos]))


def _get_xline(volume: SeismicVolume, pos: int, loader) -> np.ndarray:
    if volume.data is not None:
        return np.asarray(volume.data[:, pos, :], dtype=np.float32)
    if loader is None:
        raise ValueError("Lazy volume requires a loader to read slices.")
    return loader.read_xline(int(volume.xlines[pos]))


def _get_timeslice(volume: SeismicVolume, pos: int, loader) -> np.ndarray:
    if volume.data is not None:
        return np.asarray(volume.data[:, :, pos], dtype=np.float32)
    if loader is None:
        raise ValueError("Lazy volume requires a loader to read slices.")
    return loader.read_timeslice(pos)
