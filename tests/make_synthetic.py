"""Generate a small synthetic 3D SEG-Y file for testing the viewer.

Usage:
    python tests/make_synthetic.py [output_path] [n_il] [n_xl] [n_samples]
"""

from __future__ import annotations

import sys

import numpy as np
import segyio


def make_synthetic(
    path: str = "synthetic.sgy",
    n_il: int = 20,
    n_xl: int = 15,
    n_samples: int = 50,
    il_start: int = 100,
    xl_start: int = 300,
    sample_interval_us: int = 4000,
) -> str:
    """Create a structured 3D SEG-Y with a recognizable amplitude pattern."""
    ilines = np.arange(il_start, il_start + n_il)
    xlines = np.arange(xl_start, xl_start + n_xl)

    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.INLINE_SORTING
    spec.format = segyio.SegySampleFormat.IEEE_FLOAT_4_BYTE
    spec.samples = np.arange(n_samples)
    spec.ilines = ilines
    spec.xlines = xlines

    # Pattern: a dipping reflector plus inline/xline gradients so each slice
    # axis is visually distinct.
    t = np.arange(n_samples)
    with segyio.create(path, spec) as f:
        f.bin.update(hdt=sample_interval_us, hns=n_samples)
        tr = 0
        for i, il in enumerate(ilines):
            for j, xl in enumerate(xlines):
                reflector = np.sin(2 * np.pi * (t - i - j) / 12.0)
                envelope = np.exp(-((t - (10 + i)) ** 2) / 80.0)
                trace = (reflector * envelope + 0.1 * i - 0.05 * j).astype(np.float32)
                f.trace[tr] = trace
                f.header[tr] = {
                    segyio.TraceField.INLINE_3D: int(il),
                    segyio.TraceField.CROSSLINE_3D: int(xl),
                    segyio.TraceField.TRACE_SEQUENCE_LINE: tr + 1,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: sample_interval_us,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                    segyio.TraceField.CDP_X: int(il),
                    segyio.TraceField.CDP_Y: int(xl),
                }
                tr += 1
    return path


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic.sgy"
    nil = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    nxl = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    nns = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    p = make_synthetic(out, nil, nxl, nns)
    print(f"Wrote synthetic SEG-Y: {p}  ({nil} IL x {nxl} XL x {nns} samples)")
