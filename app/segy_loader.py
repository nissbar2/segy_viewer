"""SEG-Y loading and metadata extraction.

Builds a :class:`SeismicVolume` from a 3D SEG-Y file. When the cube is small
enough it is loaded fully into RAM; otherwise the loader keeps the geometry
and serves slices on demand from disk (lazy mode).

``segyio.open`` is always used as a context manager for full-cube loads. In
lazy mode a long-lived handle is held so per-slice reads stay cheap; call
:meth:`SegyLoader.close` (or use the loader as a context manager) to release
it.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import segyio

from core.volume import SeismicVolume


def _read_trace_xy(
    f, n_il: int, n_xl: int
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Read real-world XY coordinates from trace headers.

    Prefers CDP_X/CDP_Y; falls back to SourceX/SourceY. Applies
    SourceGroupScalar to each trace individually.

    Returns two (n_il, n_xl) float64 arrays, or (None, None) if no
    non-zero coordinates are found.
    """
    try:
        raw_scalar = np.asarray(
            f.attributes(segyio.TraceField.SourceGroupScalar)[:], dtype=np.float64
        )
        cdpx = np.asarray(f.attributes(segyio.TraceField.CDP_X)[:], dtype=np.float64)
        cdpy = np.asarray(f.attributes(segyio.TraceField.CDP_Y)[:], dtype=np.float64)
        srcx = np.asarray(f.attributes(segyio.TraceField.SourceX)[:], dtype=np.float64)
        srcy = np.asarray(f.attributes(segyio.TraceField.SourceY)[:], dtype=np.float64)
    except Exception:
        return None, None

    # Avoid division by zero: replace scalar == 0 with 1 before using as divisor.
    safe_neg = np.where(raw_scalar < 0, -raw_scalar, 1.0)

    def _apply(vals: np.ndarray) -> np.ndarray:
        return np.where(
            raw_scalar > 0, vals * raw_scalar,
            np.where(raw_scalar < 0, vals / safe_neg, vals),
        )

    if np.any(cdpx != 0) or np.any(cdpy != 0):
        x, y = _apply(cdpx), _apply(cdpy)
    elif np.any(srcx != 0) or np.any(srcy != 0):
        x, y = _apply(srcx), _apply(srcy)
    else:
        return None, None

    return x.reshape(n_il, n_xl), y.reshape(n_il, n_xl)

# Above this in-memory cube size, switch to lazy slice-on-demand reads.
LAZY_THRESHOLD_BYTES = 2 * 1024 ** 3  # 2 GB


class SegyLoadError(Exception):
    """Raised when a SEG-Y file cannot be interpreted."""


def _binary_header_dict(f) -> dict:
    """Extract a plain dict of binary header fields from an open segyio file."""
    out = {}
    for field in segyio.BinField.enums():
        try:
            out[str(field)] = int(f.bin[field])
        except Exception:
            continue
    # Convenience aliases used elsewhere in the app.
    out["format"] = int(f.format)
    out["samples"] = int(len(f.samples))
    out["sample_interval_us"] = int(segyio.tools.dt(f))
    return out


class SegyLoader:
    """Loads a SEG-Y file and (in lazy mode) serves slices on demand."""

    def __init__(self) -> None:
        self._handle = None
        self._il_index = None   # maps inline number -> nothing; segyio handles it
        self._volume: Optional[SeismicVolume] = None
        self._cached_il = None
        self._cached_plane = None

    # -- context manager -------------------------------------------------
    def __enter__(self) -> "SegyLoader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            finally:
                self._handle = None
        self._cached_il = None
        self._cached_plane = None

    # -- public API ------------------------------------------------------
    def load(self, file_path: str, manual_dims: Optional[Tuple[int, int]] = None) -> SeismicVolume:
        """Load ``file_path`` and return a :class:`SeismicVolume`.

        Parameters
        ----------
        file_path : path to a 3D SEG-Y file.
        manual_dims : optional ``(n_inlines, n_xlines)`` used when geometry
            auto-detection fails and the caller supplies dimensions.
        """
        try:
            return self._load_structured(file_path)
        except SegyLoadError:
            raise
        except Exception as exc:  # geometry detection failed
            try:
                return self._load_unstructured(file_path, manual_dims)
            except Exception as exc2:
                raise SegyLoadError(
                    f"Failed to load SEG-Y file '{file_path}': {exc2}"
                ) from exc2

    # -- structured (geometry detected) ----------------------------------
    def _load_structured(self, file_path: str) -> SeismicVolume:
        # First, probe geometry, metadata, and coordinates with a context handle.
        with segyio.open(file_path, "r", ignore_geometry=False) as f:
            f.mmap()
            inlines = np.asarray(f.ilines, dtype=np.int64)
            xlines = np.asarray(f.xlines, dtype=np.int64)
            twt = np.asarray(f.samples, dtype=np.float64)
            sample_interval = segyio.tools.dt(f) / 1000.0  # us -> ms
            bin_hdr = _binary_header_dict(f)
            n_il, n_xl = len(inlines), len(xlines)
            nbytes = n_il * n_xl * len(twt) * 4
            trace_x, trace_y = _read_trace_xy(f, n_il, n_xl)

            if nbytes <= LAZY_THRESHOLD_BYTES:
                cube = segyio.tools.cube(f).astype(np.float32)
                return SeismicVolume(
                    inlines=inlines,
                    xlines=xlines,
                    twt=twt,
                    sample_interval=sample_interval,
                    file_path=file_path,
                    binary_header=bin_hdr,
                    data=cube,
                    lazy=False,
                    trace_x=trace_x,
                    trace_y=trace_y,
                )

        # Lazy mode: reopen and keep the handle.
        self._handle = segyio.open(file_path, "r", ignore_geometry=False)
        self._handle.mmap()
        self._volume = SeismicVolume(
            inlines=inlines,
            xlines=xlines,
            twt=twt,
            sample_interval=sample_interval,
            file_path=file_path,
            binary_header=bin_hdr,
            data=None,
            lazy=True,
            trace_x=trace_x,
            trace_y=trace_y,
        )
        return self._volume

    # -- unstructured fallback -------------------------------------------
    def _load_unstructured(
        self, file_path: str, manual_dims: Optional[Tuple[int, int]]
    ) -> SeismicVolume:
        with segyio.open(file_path, "r", ignore_geometry=True) as f:
            f.mmap()
            tracecount = f.tracecount
            n_samples = len(f.samples)
            twt = np.asarray(f.samples, dtype=np.float64)
            sample_interval = segyio.tools.dt(f) / 1000.0
            bin_hdr = _binary_header_dict(f)

            if manual_dims is None:
                raise SegyLoadError(
                    "Geometry auto-detection failed and no manual dimensions "
                    "were provided. Re-run load() with manual_dims=(n_il, n_xl)."
                )
            n_il, n_xl = manual_dims
            if n_il * n_xl != tracecount:
                raise SegyLoadError(
                    f"manual_dims {manual_dims} imply {n_il * n_xl} traces but "
                    f"the file has {tracecount}."
                )

            raw = np.asarray(f.trace.raw[:], dtype=np.float32)
            cube = raw.reshape(n_il, n_xl, n_samples)
            inlines = np.arange(1, n_il + 1, dtype=np.int64)
            xlines = np.arange(1, n_xl + 1, dtype=np.int64)
            trace_x, trace_y = _read_trace_xy(f, n_il, n_xl)
            return SeismicVolume(
                inlines=inlines,
                xlines=xlines,
                twt=twt,
                sample_interval=sample_interval,
                file_path=file_path,
                binary_header=bin_hdr,
                data=cube,
                lazy=False,
                trace_x=trace_x,
                trace_y=trace_y,
            )

    # -- lazy slice readers ----------------------------------------------
    def read_inline(self, il_number: int) -> np.ndarray:
        self._require_handle()
        return np.asarray(self._handle.iline[il_number], dtype=np.float32)

    def read_xline(self, xl_number: int) -> np.ndarray:
        self._require_handle()
        return np.asarray(self._handle.xline[xl_number], dtype=np.float32)

    def read_timeslice(self, sample_pos: int) -> np.ndarray:
        self._require_handle()
        return np.asarray(self._handle.depth_slice[sample_pos], dtype=np.float32)

    def read_trace(self, il_number: int, xl_number: int) -> np.ndarray:
        """Read one trace in lazy mode, caching the current inline plane."""
        self._require_handle()
        if self._cached_il != il_number:
            self._cached_plane = np.asarray(
                self._handle.iline[il_number], dtype=np.float32
            )
            self._cached_il = il_number
        xlines = np.asarray(self._handle.xlines)
        xl_pos = int(np.argmin(np.abs(xlines - xl_number)))
        return self._cached_plane[xl_pos]

    def _require_handle(self) -> None:
        if self._handle is None:
            raise SegyLoadError(
                "No open file handle. Lazy reads require a loaded lazy volume."
            )
