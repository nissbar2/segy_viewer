"""Unit tests for the core: loading, slicing, and exporting.

Run with:  python -m pytest tests/test_core.py -v
or simply: python tests/test_core.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.segy_loader import SegyLoader
from core import exporter, slicer
from core.random_line import extract_random_line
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


def test_random_line_shape_and_endpoints():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        sr = extract_random_line(
            vol,
            [(vol.inlines[0], vol.xlines[0]), (vol.inlines[-1], vol.xlines[-1])],
        )
        assert sr.axis == "random"
        assert sr.data.shape[1] == vol.n_samples
        assert sr.data.shape[0] >= 2
        assert np.allclose(sr.data[0], vol.data[0, 0, :])
        assert np.allclose(sr.data[-1], vol.data[-1, -1, :])


def test_random_line_axis_aligned_matches_inline():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        il_pos = 4
        sr = extract_random_line(
            vol,
            [(vol.inlines[il_pos], vol.xlines[0]), (vol.inlines[il_pos], vol.xlines[-1])],
        )
        assert np.array_equal(sr.path_xlines, vol.xlines)
        assert np.allclose(sr.data, vol.data[il_pos, :, :])


def test_random_line_lazy_parity():
    class MockLazyLoader:
        def __init__(self, source):
            self.source = source

        def read_trace(self, il_number, xl_number):
            ip = int(np.where(vol.inlines == il_number)[0][0])
            xp = int(np.where(vol.xlines == xl_number)[0][0])
            return self.source[ip, xp, :]

    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        vertices = [(vol.inlines[0], vol.xlines[2]), (vol.inlines[-1], vol.xlines[-3])]
        expected = extract_random_line(vol, vertices)
        lazy_vol = replace(vol, data=None, lazy=True)
        actual = extract_random_line(lazy_vol, vertices, loader=MockLazyLoader(vol.data))
        assert np.array_equal(actual.path_inlines, expected.path_inlines)
        assert np.array_equal(actual.path_xlines, expected.path_xlines)
        assert np.allclose(actual.data, expected.data)


def test_lazy_read_trace_caches_inline_plane():
    class FakeHandle:
        def __init__(self):
            self.xlines = np.array([300, 301, 302])
            self.calls = 0
            self.iline = self

        def __getitem__(self, il_number):
            self.calls += 1
            return np.full((3, 4), il_number, dtype=np.float32)

    loader = SegyLoader()
    loader._handle = FakeHandle()
    assert np.all(loader.read_trace(100, 301) == 100)
    assert np.all(loader.read_trace(100, 302) == 100)
    assert loader._handle.calls == 1
    assert np.all(loader.read_trace(101, 300) == 101)
    assert loader._handle.calls == 2


def test_random_line_export_segy_roundtrip():
    import segyio

    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        sr = extract_random_line(
            vol,
            [(vol.inlines[0], vol.xlines[0]), (vol.inlines[-1], vol.xlines[-1])],
        )
        out_path = os.path.join(d, "random_line.sgy")
        exporter.export_segy(sr, out_path, vol.sample_interval, vol.binary_header["format"])
        with segyio.open(out_path, "r", ignore_geometry=True) as f:
            assert f.tracecount == sr.data.shape[0]
            assert len(f.samples) == vol.n_samples
            inlines = np.asarray(f.attributes(segyio.TraceField.INLINE_3D)[:])
            xlines = np.asarray(f.attributes(segyio.TraceField.CROSSLINE_3D)[:])
        assert np.array_equal(inlines, sr.path_inlines)
        assert np.array_equal(xlines, sr.path_xlines)


def test_random_line_requires_two_vertices():
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)
        try:
            extract_random_line(vol, [(vol.inlines[0], vol.xlines[0])])
        except ValueError as exc:
            assert "at least 2" in str(exc)
        else:
            raise AssertionError("Expected a ValueError for a one-vertex random line.")


# ===========================================================================
# Two-volume geometry tests
# ===========================================================================

from tests.make_synthetic_xy import make_synthetic_xy
from core.geometry import (
    decode_scalar,
    median_bin_spacing,
    survey_footprint,
    survey_overlap,
    validate_geometry,
    build_kdtree,
    resample_polyline_xy,
    extract_two_volume_random_line,
)


def _make_xy(tmpdir, **kwargs) -> str:
    path = os.path.join(tmpdir, f"xy_{abs(hash(str(kwargs)))}.sgy")
    return make_synthetic_xy(path, **kwargs)


# --- Test 1: CDP_X / CDP_Y loading ---

def test_cdp_xy_loading():
    with tempfile.TemporaryDirectory() as d:
        path = _make_xy(d, n_il=5, n_xl=5,
                        origin=(1000.0, 2000.0), il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                        coord_scalar=-100)
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.trace_x is not None, "trace_x should be populated"
        assert vol.trace_y is not None, "trace_y should be populated"
        assert vol.trace_x.shape == (5, 5)
        # Origin trace: IL=100, XL=200 → X=1000, Y=2000
        assert abs(vol.trace_x[0, 0] - 1000.0) < 0.1
        assert abs(vol.trace_y[0, 0] - 2000.0) < 0.1
        # Next inline step: +25 in X
        assert abs(vol.trace_x[1, 0] - 1025.0) < 0.1


# --- Test 2: SourceX / SourceY fallback ---

def test_source_xy_fallback():
    with tempfile.TemporaryDirectory() as d:
        path = _make_xy(d, n_il=4, n_xl=4,
                        origin=(500.0, 600.0), il_vec=(20.0, 0.0), xl_vec=(0.0, 20.0),
                        coord_scalar=-10, coord_field="source")
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.trace_x is not None, "trace_x should fall back to SourceX"
        assert abs(vol.trace_x[0, 0] - 500.0) < 0.1
        assert abs(vol.trace_y[0, 0] - 600.0) < 0.1


# --- Test 3: SourceGroupScalar handling (positive, negative, zero) ---

def test_scalar_positive():
    """Positive scalar → multiply raw integers by scalar."""
    with tempfile.TemporaryDirectory() as d:
        # coord_scalar=10: store x/10 as int, decode by × 10
        path = _make_xy(d, n_il=3, n_xl=3,
                        origin=(100.0, 200.0), il_vec=(100.0, 0.0), xl_vec=(0.0, 100.0),
                        coord_scalar=10)
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.trace_x is not None
        assert abs(vol.trace_x[0, 0] - 100.0) < 1.0


def test_scalar_negative():
    """Negative scalar → divide raw integers by |scalar|."""
    with tempfile.TemporaryDirectory() as d:
        path = _make_xy(d, n_il=3, n_xl=3,
                        origin=(250.0, 350.0), il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                        coord_scalar=-100)
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.trace_x is not None
        assert abs(vol.trace_x[0, 0] - 250.0) < 0.1


def test_scalar_zero():
    """Zero scalar → no scaling; raw integers are used as-is."""
    with tempfile.TemporaryDirectory() as d:
        path = _make_xy(d, n_il=3, n_xl=3,
                        origin=(10.0, 20.0), il_vec=(5.0, 0.0), xl_vec=(0.0, 5.0),
                        coord_scalar=0)
        with SegyLoader() as loader:
            vol = loader.load(path)
        assert vol.trace_x is not None
        # With scalar=0, raw=int(round(x)) → decoded as x.
        assert abs(vol.trace_x[0, 0] - 10.0) < 1.0


# --- Test 4: Median bin spacing ---

def test_median_bin_spacing():
    tx = np.arange(5, dtype=float).reshape(5, 1) * 25.0  # shape (5,1)
    ty = np.zeros((5, 1))
    assert abs(median_bin_spacing(tx, ty) - 25.0) < 1e-9

    # 2-D grid: 10 m IL spacing, 20 m XL spacing → median of [10, 20] = 15
    tx2 = np.repeat(np.arange(4, dtype=float)[:, None] * 10.0, 3, axis=1)
    ty2 = np.tile(np.arange(3, dtype=float)[None, :] * 20.0, (4, 1))
    bs = median_bin_spacing(tx2, ty2)
    assert 10.0 <= bs <= 20.0


# --- Test 5: KD-tree nearest-trace lookup ---

def test_kdtree_nearest():
    tx = np.array([[0.0, 10.0], [0.0, 10.0]])
    ty = np.array([[0.0, 0.0], [10.0, 10.0]])
    tree = build_kdtree(tx, ty)
    d, idx = tree.query([[1.0, 1.0]])  # closest is (0,0) at dist ~1.41
    assert idx[0] == 0   # flat index 0 → (il=0, xl=0) → (0,0)
    d2, idx2 = tree.query([[9.0, 9.0]])  # closest is (10,10) at flat index 3
    assert idx2[0] == 3


# --- Test 6: Distance cutoff and NaN gaps ---

def test_distance_cutoff_nan_gaps():
    with tempfile.TemporaryDirectory() as d:
        path = _make_xy(d, n_il=5, n_xl=5,
                        origin=(0.0, 0.0), il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        with SegyLoader() as loader:
            vol = loader.load(path)
        # A line far outside the survey (X > 1000) should get all NaN.
        verts = [(1000.0, 0.0), (1000.0, 100.0)]
        result = extract_two_volume_random_line(vol, vol, verts)
        # All points are far from both surveys → all NaN.
        assert not result.available1.any()
        assert not result.available2.any()
        assert np.all(np.isnan(result.section1))
        assert np.all(np.isnan(result.section2))


# --- Test 7: Footprint and overlap polygons ---

def test_footprint_and_overlap():
    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=5, n_xl=5, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=5, n_xl=5, origin=(50.0, 50.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)
        fp1 = survey_footprint(vol1.trace_x, vol1.trace_y)
        fp2 = survey_footprint(vol2.trace_x, vol2.trace_y)
        assert not fp1.is_empty
        assert not fp2.is_empty
        ov = survey_overlap(fp1, fp2)
        assert ov is not None and not ov.is_empty, "surveys should overlap"


# --- Test 8: Two rotated surveys with partial overlap ---

def test_two_rotated_surveys_partial_overlap():
    angle = np.radians(30)
    il_vec2 = (25 * np.cos(angle), 25 * np.sin(angle))
    xl_vec2 = (-25 * np.sin(angle), 25 * np.cos(angle))
    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=8, n_xl=8, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=8, n_xl=8, origin=(100.0, 50.0),
                      il_vec=il_vec2, xl_vec=xl_vec2,
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)

        assert vol1.trace_x is not None
        assert vol2.trace_x is not None

        fp1 = survey_footprint(vol1.trace_x, vol1.trace_y)
        fp2 = survey_footprint(vol2.trace_x, vol2.trace_y)
        ov = survey_overlap(fp1, fp2)
        assert ov is not None and not ov.is_empty

        warns = validate_geometry(vol1, vol2)
        assert not any("far apart" in w for w in warns), "surveys should be nearby"


# --- Test 9: Shared random-line extraction with aligned distance axes ---

def test_two_volume_shared_distance_axis():
    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=6, n_xl=6, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=6, n_xl=6, origin=(30.0, 30.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)

        verts = [(0.0, 0.0), (200.0, 200.0)]
        result = extract_two_volume_random_line(vol1, vol2, verts)

        assert result.section1.shape[0] == result.section2.shape[0]
        assert result.section1.shape[0] == len(result.dist)
        assert len(result.dist) == len(result.path_xy)
        # dist must be non-decreasing
        assert np.all(np.diff(result.dist) >= 0)
        # At least one available trace in each survey
        assert result.available1.any()
        assert result.available2.any()


# --- Test 10: Lazy-mode parity ---

def test_two_volume_lazy_parity():
    from dataclasses import replace

    class _MockLoader:
        def __init__(self, data, inlines, xlines):
            self._data = data
            self._il = inlines
            self._xl = xlines

        def read_trace(self, il_number, xl_number):
            ip = int(np.where(self._il == il_number)[0][0])
            xp = int(np.where(self._xl == xl_number)[0][0])
            return self._data[ip, xp, :]

    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=5, n_xl=5, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=5, n_xl=5, origin=(50.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)

        verts = [(10.0, 10.0), (150.0, 10.0)]

        expected = extract_two_volume_random_line(vol1, vol2, verts)

        lazy1 = replace(vol1, data=None, lazy=True)
        lazy2 = replace(vol2, data=None, lazy=True)
        ml1 = _MockLoader(vol1.data, vol1.inlines, vol1.xlines)
        ml2 = _MockLoader(vol2.data, vol2.inlines, vol2.xlines)
        actual = extract_two_volume_random_line(lazy1, lazy2, verts,
                                                loader1=ml1, loader2=ml2)

        np.testing.assert_array_equal(actual.available1, expected.available1)
        np.testing.assert_array_equal(actual.available2, expected.available2)
        # Compare only available traces (NaN != NaN by default)
        np.testing.assert_allclose(
            actual.section1[actual.available1],
            expected.section1[expected.available1],
        )


# --- Test 11: Side-by-side viewer rendering (headless matplotlib) ---

def test_comparison_viewer_rendering():
    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=5, n_xl=5, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=5, n_xl=5, origin=(30.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)

        verts = [(0.0, 0.0), (200.0, 0.0)]
        result = extract_two_volume_random_line(vol1, vol2, verts)

        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        import numpy.ma as ma
        from utils.scale import symmetric_clip

        fig = Figure(figsize=(12, 5))
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122, sharex=ax1)

        cmap = matplotlib.colormaps["seismic"].copy()
        cmap.set_bad(color="white")

        for ax, section, twt in (
            (ax1, result.section1, result.twt1),
            (ax2, result.section2, result.twt2),
        ):
            img = ma.masked_invalid(section.T)
            clip = symmetric_clip(img.compressed(), 99.0) if img.count() > 0 else 1.0
            ax.imshow(img, cmap=cmap, vmin=-clip, vmax=clip,
                      aspect="auto",
                      extent=[result.dist[0], result.dist[-1],
                               float(twt[-1]), float(twt[0])],
                      origin="upper")

        # Smoke test: rendering must not raise.
        fig.canvas.draw()


# --- Test 12: SEG-Y export with unavailable traces omitted ---

def test_two_volume_segy_export_omits_nan():
    import segyio as _segyio

    with tempfile.TemporaryDirectory() as d:
        p1 = _make_xy(d, n_il=5, n_xl=5, origin=(0.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0))
        p2 = _make_xy(d, n_il=5, n_xl=5, origin=(200.0, 0.0),
                      il_vec=(25.0, 0.0), xl_vec=(0.0, 25.0),
                      il_start=200, xl_start=300)
        with SegyLoader() as l1:
            vol1 = l1.load(p1)
        with SegyLoader() as l2:
            vol2 = l2.load(p2)

        # Line crosses vol1 region and the gap between them.
        verts = [(0.0, 62.5), (300.0, 62.5)]
        result = extract_two_volume_random_line(vol1, vol2, verts)

        # Some traces must be unavailable for vol1 (the line extends beyond it)
        # and for vol2.  At least some are available for each.
        assert result.available1.any() and not result.available1.all()
        assert result.available2.any() and not result.available2.all()

        # Export vol1 section as SEG-Y; NaN traces should be skipped.
        sr_segy = result.as_slice_result(1, for_segy=True)
        out = os.path.join(d, "export_v1.sgy")
        exporter.export_segy(sr_segy, out, vol1.sample_interval,
                             vol1.binary_header.get("format", 5))

        with _segyio.open(out, "r", ignore_geometry=True) as f:
            assert f.tracecount == int(result.available1.sum())
            il_hdr = np.asarray(f.attributes(_segyio.TraceField.INLINE_3D)[:])
            xl_hdr = np.asarray(f.attributes(_segyio.TraceField.CROSSLINE_3D)[:])

        np.testing.assert_array_equal(il_hdr, sr_segy.path_inlines)
        np.testing.assert_array_equal(xl_hdr, sr_segy.path_xlines)


# --- Test 13: Existing workflows unchanged ---

def test_existing_workflows_unchanged():
    """Regression: inline/xline/time slicing and export still work after the
    geometry additions."""
    with tempfile.TemporaryDirectory() as d:
        path = _make(d)
        with SegyLoader() as loader:
            vol = loader.load(path)

        # Geometry fields are absent for the plain synthetic (CDP_X all zero).
        # trace_x may be None or may contain the il-based coords from make_synthetic.
        # Either way, the slice workflow must not raise.
        il = slicer.extract_slice(vol, "inline", vol.inlines[0])
        assert il.data.shape == (N_XL, N_S)

        xl = slicer.extract_slice(vol, "xline", vol.xlines[0])
        assert xl.data.shape == (N_IL, N_S)

        ts = slicer.extract_slice(vol, "time", int(vol.twt[0]))
        assert ts.data.shape == (N_IL, N_XL)

        # PNG export of a section with no NaN must produce a file.
        png = os.path.join(d, "il.png")
        exporter.export_png(il, png)
        assert os.path.getsize(png) > 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
