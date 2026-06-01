"""Unit tests for the core: loading, slicing, and exporting.

Run with:  python -m pytest tests/test_core.py -v
or simply: python tests/test_core.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.segy_loader import SegyLoader
from core import exporter, slicer
from tests.make_synthetic import make_synthetic


N_IL, N_XL, N_S = 20, 15, 50


def _make(tmpdir):
    path = os.path.join(tmpdir, "synthetic.sgy")
    make_synthetic(path, N_IL, N_XL, N_S, il_start=100, xl_start=300)
    return path


def test_load_geometry():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.shape == (N_IL, N_XL, N_S)
        assert vol.inlines[0] == 100
        assert vol.xlines[0] == 300
        assert vol.data is not None
        assert vol.data.dtype == np.float32


def test_slice_shapes():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        il = slicer.extract_slice(vol, "inline", 105)
        assert il.data.shape == (N_XL, N_S)
        assert il.index == 105
        xl = slicer.extract_slice(vol, "xline", 305)
        assert xl.data.shape == (N_IL, N_S)
        assert xl.index == 305
        ts = slicer.extract_slice(vol, "time", int(vol.twt[10]))
        assert ts.data.shape == (N_IL, N_XL)


def test_slice_matches_cube():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        il = slicer.extract_slice(vol, "inline", 100)
        assert np.allclose(il.data, vol.data[0, :, :])


def test_export_npy_png():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        sr = slicer.extract_slice(vol, "inline", 105)

        npy_path = os.path.join(d, "slice")
        out = exporter.export_npy(sr, npy_path)
        assert os.path.exists(out)
        loaded = np.load(out)
        assert loaded.shape == sr.data.shape

        png_path = os.path.join(d, "slice.png")
        out = exporter.export_png(sr, png_path, colormap="seismic")
        assert os.path.exists(out)
        assert os.path.getsize(out) > 0


def test_export_segy_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        sr = slicer.extract_slice(vol, "inline", 105)

        out_path = os.path.join(d, "slice.sgy")
        exporter.export_segy(sr, out_path, vol.sample_interval, vol.binary_header["format"])
        assert os.path.exists(out_path)

        import segyio
        with segyio.open(out_path, "r", ignore_geometry=True) as f:
            assert f.tracecount == N_XL
            assert len(f.samples) == N_S
            first = np.asarray(f.trace[0], dtype=np.float32)
        assert np.allclose(first, sr.data[0], atol=1e-4)


def test_batch_export():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        slices = [slicer.extract_slice(vol, "inline", il) for il in vol.inlines[:5]]
        written = exporter.export_batch(
            slices, d, "png", "{name}_{axis}_{index:04d}", "synthetic"
        )
        assert len(written) == 5
        for w in written:
            assert os.path.exists(w)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
