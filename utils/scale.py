"""Amplitude normalization helpers for seismic display."""

from __future__ import annotations

import numpy as np


def symmetric_clip(data: np.ndarray, percentile: float = 99.0) -> float:
    """Return a symmetric clip value ``c`` such that display range is [-c, c].

    Uses the given percentile of the absolute amplitudes. Falls back to the
    max absolute value (or 1.0 for all-zero data) when the percentile is 0.
    """
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 1.0
    clip = float(np.percentile(np.abs(finite), percentile))
    if clip <= 0.0:
        clip = float(np.max(np.abs(finite)))
    if clip <= 0.0:
        clip = 1.0
    return clip


def apply_gain(data: np.ndarray, gain: float) -> np.ndarray:
    """Multiply amplitudes by ``gain`` (returns a new array)."""
    return np.asarray(data, dtype=np.float32) * float(gain)


def normalize_to_uint8(
    data: np.ndarray, vmin: float, vmax: float
) -> np.ndarray:
    """Scale ``data`` from [vmin, vmax] to uint8 [0, 255] with clipping."""
    if vmax <= vmin:
        vmax = vmin + 1.0
    scaled = (np.asarray(data, dtype=np.float32) - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)
