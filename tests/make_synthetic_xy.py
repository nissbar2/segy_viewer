"""Generate a small synthetic 3D SEG-Y with real-world XY trace coordinates.

Creates a structured file where each trace carries CDP_X / CDP_Y headers
(or SourceX / SourceY) and a SourceGroupScalar, so that the geometry
module can decode and use them.

Usage
-----
    from tests.make_synthetic_xy import make_synthetic_xy

    # Axis-aligned 10×10 grid at 25 m bin spacing, origin (0, 0)
    path = make_synthetic_xy("survey1.sgy")

    # Rotated ~30° grid, origin (100, 50)
    import numpy as np
    angle = np.radians(30)
    path = make_synthetic_xy(
        "survey2.sgy",
        origin=(100.0, 50.0),
        il_vec=(25 * np.cos(angle), 25 * np.sin(angle)),
        xl_vec=(-25 * np.sin(angle), 25 * np.cos(angle)),
    )
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import segyio


def make_synthetic_xy(
    path: str = "synthetic_xy.sgy",
    n_il: int = 10,
    n_xl: int = 10,
    n_samples: int = 30,
    origin: Tuple[float, float] = (0.0, 0.0),
    il_vec: Tuple[float, float] = (25.0, 0.0),
    xl_vec: Tuple[float, float] = (0.0, 25.0),
    il_start: int = 100,
    xl_start: int = 200,
    sample_interval_us: int = 4000,
    coord_scalar: int = -100,
    coord_field: str = "cdp",
) -> str:
    """Create a 3D SEG-Y with real-world XY trace coordinates.

    Parameters
    ----------
    origin     : XY position of the first trace (IL=il_start, XL=xl_start).
    il_vec     : XY increment per inline step.
    xl_vec     : XY increment per crossline step.
    coord_scalar : SourceGroupScalar value written to every trace header.
                   Negative → divide raw integer by |scalar| to recover XY.
                   Positive → multiply.  0 → no scaling.
    coord_field  : "cdp" writes CDP_X/CDP_Y; "source" writes SourceX/SourceY
                   (CDP fields are zeroed out, so the loader's fallback fires).
    """
    ilines = np.arange(il_start, il_start + n_il)
    xlines = np.arange(xl_start, xl_start + n_xl)

    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.format = segyio.SegySampleFormat.IEEE_FLOAT_4_BYTE
    spec.samples = np.arange(n_samples)
    spec.ilines = ilines
    spec.xlines = xlines

    # Determine raw integer storage from the scalar.
    if coord_scalar < 0:
        def _to_int(val: float) -> int:
            return int(round(val * (-coord_scalar)))
    elif coord_scalar > 0:
        def _to_int(val: float) -> int:
            return int(round(val / coord_scalar))
    else:
        def _to_int(val: float) -> int:
            return int(round(val))

    t = np.arange(n_samples)
    with segyio.create(path, spec) as f:
        f.bin.update(hdt=sample_interval_us, hns=n_samples)
        tr = 0
        for i, il in enumerate(ilines):
            for j, xl in enumerate(xlines):
                x = origin[0] + i * il_vec[0] + j * xl_vec[0]
                y = origin[1] + i * il_vec[1] + j * xl_vec[1]
                xi, yi = _to_int(x), _to_int(y)

                refl = np.sin(2 * np.pi * (t - i - j) / 10.0)
                env = np.exp(-((t - (5 + i)) ** 2) / 40.0)
                trace = (refl * env).astype(np.float32)
                f.trace[tr] = trace

                hdr = {
                    segyio.TraceField.INLINE_3D: int(il),
                    segyio.TraceField.CROSSLINE_3D: int(xl),
                    segyio.TraceField.SourceGroupScalar: int(coord_scalar),
                    segyio.TraceField.TRACE_SEQUENCE_LINE: tr + 1,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: sample_interval_us,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                }
                if coord_field == "source":
                    hdr[segyio.TraceField.SourceX] = xi
                    hdr[segyio.TraceField.SourceY] = yi
                    hdr[segyio.TraceField.CDP_X] = 0
                    hdr[segyio.TraceField.CDP_Y] = 0
                else:
                    hdr[segyio.TraceField.CDP_X] = xi
                    hdr[segyio.TraceField.CDP_Y] = yi
                f.header[tr] = hdr
                tr += 1

    return path
