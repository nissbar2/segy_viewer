"""Arbitrary (random) line extraction from a SeismicVolume.

A random line is a polyline through (inline, crossline) space. Each vertex is a
physical (inline_number, crossline_number) pair. The polyline is resampled at
~1-bin spacing, each sample is snapped to the nearest grid node, and the trace
at that node is pulled. The result is a 2D section of shape
(n_points_along_line, n_samples), returned as a SliceResult with axis 'random'.

Distance along the line is measured in bins (grid steps), because the volume has
no real-world coordinates.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .slicer import SliceResult, _nearest_index
from .volume import SeismicVolume

Vertex = Tuple[float, float]  # (inline_number, crossline_number), physical


def _snap_vertices_to_positions(
    volume: SeismicVolume, vertices: Sequence[Vertex]
) -> List[Tuple[int, int]]:
    """Map physical-number vertices to (il_pos, xl_pos) array positions."""
    out = []
    for il, xl in vertices:
        ip = _nearest_index(volume.inlines, il)
        xp = _nearest_index(volume.xlines, xl)
        out.append((ip, xp))
    return out


def _resample_path(
    vertex_positions: Sequence[Tuple[int, int]], step: float = 1.0
) -> List[Tuple[int, int]]:
    """Resample a polyline at roughly ``step`` bins with duplicates removed."""
    raw: List[Tuple[int, int]] = []
    for (i0, x0), (i1, x1) in zip(vertex_positions[:-1], vertex_positions[1:]):
        dist = float(np.hypot(i1 - i0, x1 - x0))
        n = max(int(np.ceil(dist / step)), 1)
        il = np.linspace(i0, i1, n + 1)
        xl = np.linspace(x0, x1, n + 1)
        for k in range(n + 1):
            raw.append((int(round(il[k])), int(round(xl[k]))))
    deduped = [raw[0]]
    for point in raw[1:]:
        if point != deduped[-1]:
            deduped.append(point)
    return deduped


def extract_random_line(
    volume: SeismicVolume,
    vertices: Sequence[Vertex],
    loader: Optional[object] = None,
    step: float = 1.0,
) -> SliceResult:
    """Extract a 2D section along an arbitrary polyline."""
    if len(vertices) < 2:
        raise ValueError("A random line needs at least 2 vertices.")
    if step <= 0:
        raise ValueError("Random-line sampling step must be positive.")

    vpos = _snap_vertices_to_positions(volume, vertices)
    path = _resample_path(vpos, step=step)

    n_il, n_xl = volume.n_inlines, volume.n_xlines
    path = [
        (min(max(ip, 0), n_il - 1), min(max(xp, 0), n_xl - 1))
        for ip, xp in path
    ]

    n_pts = len(path)
    data = np.empty((n_pts, volume.n_samples), dtype=np.float32)

    if volume.data is not None:
        for k, (ip, xp) in enumerate(path):
            data[k, :] = volume.data[ip, xp, :]
    else:
        if loader is None:
            raise ValueError("Lazy volume requires a loader exposing read_trace.")
        for k, (ip, xp) in enumerate(path):
            data[k, :] = loader.read_trace(
                int(volume.inlines[ip]), int(volume.xlines[xp])
            )

    path_inlines = np.array(
        [int(volume.inlines[ip]) for ip, _ in path], dtype=np.int64
    )
    path_xlines = np.array(
        [int(volume.xlines[xp]) for _, xp in path], dtype=np.int64
    )

    pos = np.asarray(path, dtype=float)
    seg = np.sqrt(np.sum(np.diff(pos, axis=0) ** 2, axis=1))
    dist = np.concatenate([[0.0], np.cumsum(seg)])

    return SliceResult(
        data=data,
        axis="random",
        index=0,
        x_label="Distance (bins)",
        y_label="TWT/Depth",
        x_coords=dist,
        y_coords=volume.twt,
        path_inlines=path_inlines,
        path_xlines=path_xlines,
    )
