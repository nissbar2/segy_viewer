"""Export slices to PNG, NPY, or 2D SEG-Y."""

from __future__ import annotations

import os
from typing import Iterable, List, Optional

import numpy as np
import segyio
from PIL import Image, ImageDraw

from utils.colormap import get_colormap
from utils.scale import normalize_to_uint8, symmetric_clip
from .slicer import SliceResult


# --------------------------------------------------------------------------
# Path validation
# --------------------------------------------------------------------------
def validate_output_path(path: str) -> None:
    """Raise ValueError if ``path`` is not writable."""
    if not path:
        raise ValueError("Output path is empty.")
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise ValueError(f"Output directory does not exist: {directory}")
    if not os.access(directory, os.W_OK):
        raise ValueError(f"Output directory is not writable: {directory}")


# --------------------------------------------------------------------------
# PNG
# --------------------------------------------------------------------------
def export_png(
    slice_result: SliceResult,
    output_path: str,
    colormap: str = "seismic",
    clip_percentile: float = 99.0,
    gain: float = 1.0,
    title: Optional[str] = None,
) -> str:
    """Render a slice to a PNG with colormap applied and a title annotation.

    The slice is displayed with rows = depth/spatial (top of image is the
    first row), matching the on-screen orientation: the 2D array is shown
    transposed so the sample axis runs vertically for inline/xline slices.
    """
    validate_output_path(output_path)

    data = np.asarray(slice_result.data, dtype=np.float32) * float(gain)

    # Orient: for inline/xline data is (spatial, samples); we want samples
    # down the image, spatial across -> transpose. For time slices data is
    # (inline, xline); keep as-is.
    if slice_result.axis in ("inline", "xline", "random"):
        img_data = data.T
    else:
        img_data = data

    nan_mask = ~np.isfinite(img_data)
    clip = symmetric_clip(img_data, clip_percentile)
    # Replace non-finite values with 0 before normalisation; they'll be
    # overwritten with white in the final image.
    img_clean = np.where(nan_mask, 0.0, img_data)
    u8 = normalize_to_uint8(img_clean, -clip, clip)

    cmap = get_colormap(colormap)
    rgba = (cmap(u8 / 255.0) * 255.0).astype(np.uint8)
    if nan_mask.any():
        rgba[nan_mask] = [255, 255, 255, 255]
    image = Image.fromarray(rgba, mode="RGBA").convert("RGB")

    if title is None:
        if slice_result.axis == "random":
            title = f"random line ({slice_result.data.shape[0]} traces)"
        else:
            title = f"{slice_result.axis} {slice_result.index}"
    image = _annotate(image, title)

    image.save(output_path, format="PNG")
    return output_path


def _annotate(image: Image.Image, title: str) -> Image.Image:
    """Add a title banner above the image."""
    banner_h = 22
    out = Image.new("RGB", (image.width, image.height + banner_h), (255, 255, 255))
    out.paste(image, (0, banner_h))
    draw = ImageDraw.Draw(out)
    draw.text((4, 4), title, fill=(0, 0, 0))
    return out


# --------------------------------------------------------------------------
# NPY
# --------------------------------------------------------------------------
def export_npy(slice_result: SliceResult, output_path: str) -> str:
    validate_output_path(output_path)
    np.save(output_path, slice_result.data.astype(np.float32))
    # np.save appends .npy if missing; normalize the returned path.
    if not output_path.endswith(".npy"):
        output_path += ".npy"
    return output_path


# --------------------------------------------------------------------------
# 2D SEG-Y
# --------------------------------------------------------------------------
def export_segy(
    slice_result: SliceResult,
    output_path: str,
    sample_interval_ms: float,
    source_format: int = 5,
) -> str:
    """Write a slice as a valid 2D SEG-Y file (one trace per spatial column).

    ``slice_result.data`` has shape ``(n_spatial, n_samples)`` for inline/
    xline slices. For time slices it is ``(n_inlines, n_xlines)``; it is
    flattened row-major into traces of length ``n_xlines``.
    """
    validate_output_path(output_path)

    data = np.asarray(slice_result.data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError("Slice data must be 2D.")

    n_traces, n_samples = data.shape
    dt_us = int(round(sample_interval_ms * 1000.0))

    spec = segyio.spec()
    spec.sorting = segyio.TraceSortingFormat.UNKNOWN_SORTING
    spec.format = int(source_format)
    spec.samples = np.arange(n_samples)
    spec.tracecount = n_traces

    spatial = np.asarray(slice_result.x_coords)
    is_inline_slice = slice_result.axis == "inline"

    with segyio.create(output_path, spec) as f:
        f.bin.update(
            tsort=segyio.TraceSortingFormat.UNKNOWN_SORTING,
            hdt=dt_us,
            dto=dt_us,
            hns=n_samples,
            mfeet=1,
        )
        for i in range(n_traces):
            f.trace[i] = data[i].astype(np.float32)
            header = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                segyio.TraceField.FieldRecord: i + 1,
                segyio.TraceField.TraceNumber: i + 1,
                segyio.TraceField.DelayRecordingTime: 0,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
            }
            if slice_result.axis == "random":
                header[segyio.TraceField.INLINE_3D] = int(slice_result.path_inlines[i])
                header[segyio.TraceField.CROSSLINE_3D] = int(slice_result.path_xlines[i])
                header[segyio.TraceField.CDP] = i + 1
            else:
                spatial_coord = int(spatial[i]) if i < len(spatial) else i + 1
                if is_inline_slice:
                    header[segyio.TraceField.INLINE_3D] = int(slice_result.index)
                    header[segyio.TraceField.CROSSLINE_3D] = spatial_coord
                elif slice_result.axis == "xline":
                    header[segyio.TraceField.CROSSLINE_3D] = int(slice_result.index)
                    header[segyio.TraceField.INLINE_3D] = spatial_coord
                else:  # time slice
                    header[segyio.TraceField.INLINE_3D] = spatial_coord
            f.header[i] = header
    return output_path


# --------------------------------------------------------------------------
# Batch export
# --------------------------------------------------------------------------
def export_batch(
    slices: Iterable[SliceResult],
    output_dir: str,
    fmt: str,
    name_template: str,
    source_name: str,
    sample_interval_ms: float = 1.0,
    source_format: int = 5,
    colormap: str = "seismic",
    clip_percentile: float = 99.0,
    gain: float = 1.0,
    progress_cb: Optional[callable] = None,
) -> List[str]:
    """Export a sequence of slices to ``output_dir`` as numbered files.

    ``name_template`` may use ``{name}``, ``{axis}`` and ``{index}`` fields,
    e.g. ``"{name}_{axis}_{index:04d}"``.

    ``progress_cb(done, total, path)`` is called after each file if provided;
    returning ``False`` from it aborts the batch.
    """
    if not os.path.isdir(output_dir):
        raise ValueError(f"Output directory does not exist: {output_dir}")

    fmt = fmt.lower()
    ext = {"png": ".png", "npy": ".npy", "segy": ".sgy"}.get(fmt)
    if ext is None:
        raise ValueError(f"Unknown format '{fmt}'.")

    slices = list(slices)
    total = len(slices)
    written: List[str] = []

    for done, sr in enumerate(slices, start=1):
        base = name_template.format(name=source_name, axis=sr.axis, index=sr.index)
        path = os.path.join(output_dir, base + ext)
        if fmt == "png":
            export_png(sr, path, colormap, clip_percentile, gain)
        elif fmt == "npy":
            export_npy(sr, path)
        else:
            export_segy(sr, path, sample_interval_ms, source_format)
        written.append(path)
        if progress_cb is not None:
            if progress_cb(done, total, path) is False:
                break
    return written
