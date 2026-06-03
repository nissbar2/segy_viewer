"""Geometry utilities for two-volume XY-coordinate-based comparison.

Provides:
  decode_scalar          – convert SEG-Y SourceGroupScalar to a multiplier
  median_bin_spacing     – estimate typical centre-to-centre trace spacing
  survey_footprint       – convex hull of trace XY positions (shapely Polygon)
  survey_overlap         – intersection of two footprints
  validate_geometry      – compatibility warnings for two volumes
  build_kdtree           – scipy cKDTree over trace XY positions
  resample_polyline_xy   – XY-space polyline resampling at ~step spacing
  TwoVolumeResult        – dataclass holding the aligned extracted sections
  extract_two_volume_random_line – main two-volume extraction function
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint
from shapely.geometry.base import BaseGeometry

from .slicer import SliceResult
from .volume import SeismicVolume


# ---------------------------------------------------------------------------
# Coordinate scalar decoding
# ---------------------------------------------------------------------------

def decode_scalar(raw_scalar: int) -> float:
    """Convert a SEG-Y SourceGroupScalar value to a real multiplier.

    Positive → multiply, negative → divide by absolute value, zero → 1.
    """
    if raw_scalar > 0:
        return float(raw_scalar)
    if raw_scalar < 0:
        return 1.0 / float(-raw_scalar)
    return 1.0


# ---------------------------------------------------------------------------
# Bin-spacing statistics
# ---------------------------------------------------------------------------

def median_bin_spacing(trace_x: np.ndarray, trace_y: np.ndarray) -> float:
    """Estimate the median centre-to-centre trace spacing in coordinate units.

    Computes adjacent-trace distances along both the inline and crossline axes
    of the 2-D trace grid, then returns the median of all positive values.
    """
    dists: List[np.ndarray] = []
    if trace_x.shape[1] > 1:
        dx = np.diff(trace_x, axis=1).ravel()
        dy = np.diff(trace_y, axis=1).ravel()
        dists.append(np.hypot(dx, dy))
    if trace_x.shape[0] > 1:
        dx = np.diff(trace_x, axis=0).ravel()
        dy = np.diff(trace_y, axis=0).ravel()
        dists.append(np.hypot(dx, dy))
    if not dists:
        return 1.0
    all_d = np.concatenate(dists)
    all_d = all_d[all_d > 0]
    return float(np.median(all_d)) if len(all_d) > 0 else 1.0


# ---------------------------------------------------------------------------
# Survey footprint and overlap
# ---------------------------------------------------------------------------

def survey_footprint(trace_x: np.ndarray, trace_y: np.ndarray):
    """Return the convex hull (shapely Polygon) of all trace XY positions."""
    pts = np.stack([trace_x.ravel(), trace_y.ravel()], axis=1)
    return MultiPoint(pts).convex_hull


def survey_overlap(poly1, poly2):
    """Return the intersection of two footprints, or None if disjoint."""
    intersection = poly1.intersection(poly2)
    return None if intersection.is_empty else intersection


# ---------------------------------------------------------------------------
# Geometry validation
# ---------------------------------------------------------------------------

def validate_geometry(vol1: SeismicVolume, vol2: SeismicVolume) -> List[str]:
    """Return a list of human-readable warnings about coordinate compatibility.

    An empty list means everything looks consistent.
    """
    warnings: List[str] = []

    if vol1.trace_x is None or vol1.trace_y is None:
        warnings.append("Primary volume has no real-world trace coordinates.")
    if vol2.trace_x is None or vol2.trace_y is None:
        warnings.append("Secondary volume has no real-world trace coordinates.")

    if warnings:
        return warnings

    # Centre-distance check: surveys should be in the same neighbourhood.
    c1 = np.array([vol1.trace_x.mean(), vol1.trace_y.mean()])
    c2 = np.array([vol2.trace_x.mean(), vol2.trace_y.mean()])
    ext1 = max(
        float(vol1.trace_x.max() - vol1.trace_x.min()),
        float(vol1.trace_y.max() - vol1.trace_y.min()),
        1.0,
    )
    ext2 = max(
        float(vol2.trace_x.max() - vol2.trace_x.min()),
        float(vol2.trace_y.max() - vol2.trace_y.min()),
        1.0,
    )
    if float(np.linalg.norm(c2 - c1)) > 10.0 * (ext1 + ext2):
        warnings.append(
            "The two surveys are very far apart; they may use different "
            "coordinate reference systems or units."
        )

    # Bin-spacing ratio check.
    bs1 = median_bin_spacing(vol1.trace_x, vol1.trace_y)
    bs2 = median_bin_spacing(vol2.trace_x, vol2.trace_y)
    if bs1 > 0 and bs2 > 0 and max(bs1, bs2) / min(bs1, bs2) > 5.0:
        warnings.append(
            f"Bin spacings differ significantly ({bs1:.1f} vs {bs2:.1f}); "
            "the volumes may use different coordinate units."
        )

    return warnings


# ---------------------------------------------------------------------------
# KD-tree
# ---------------------------------------------------------------------------

def build_kdtree(trace_x: np.ndarray, trace_y: np.ndarray) -> cKDTree:
    """Build a cKDTree over the flattened trace XY positions."""
    return cKDTree(np.stack([trace_x.ravel(), trace_y.ravel()], axis=1))


# ---------------------------------------------------------------------------
# Polyline resampling in XY space
# ---------------------------------------------------------------------------

def resample_polyline_xy(
    vertices_xy: np.ndarray,
    step: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample an XY polyline at approximately ``step`` spacing.

    Parameters
    ----------
    vertices_xy : (n_vertices, 2) array of (X, Y) vertices.
    step        : target point spacing.

    Returns
    -------
    pts  : (n_pts, 2) float64 array of sampled XY positions.
    dist : (n_pts,) float64 cumulative distance along the line.
    """
    verts = np.asarray(vertices_xy, dtype=float)
    raw = [verts[0].copy()]
    for v0, v1 in zip(verts[:-1], verts[1:]):
        seg_len = float(np.linalg.norm(v1 - v0))
        n = max(int(np.ceil(seg_len / step)), 1)
        for k in range(1, n + 1):
            raw.append(v0 + (v1 - v0) * (k / n))

    pts = np.array(raw)
    # Remove consecutive duplicates.
    keep = np.ones(len(pts), dtype=bool)
    for i in range(1, len(pts)):
        if np.allclose(pts[i], pts[i - 1], atol=1e-10):
            keep[i] = False
    pts = pts[keep]

    diffs = np.diff(pts, axis=0)
    seg_dists = np.hypot(diffs[:, 0], diffs[:, 1])
    dist = np.concatenate([[0.0], np.cumsum(seg_dists)])
    return pts, dist


# ---------------------------------------------------------------------------
# Two-volume extraction result
# ---------------------------------------------------------------------------

@dataclass
class TwoVolumeResult:
    """Result of extracting a random line through two XY-aware volumes."""

    section1: np.ndarray       # (n_pts, n_samples1)  NaN where unavailable
    section2: np.ndarray       # (n_pts, n_samples2)  NaN where unavailable
    available1: np.ndarray     # bool (n_pts,)
    available2: np.ndarray     # bool (n_pts,)
    dist: np.ndarray           # cumulative XY distance in coordinate units (n_pts,)
    path_xy: np.ndarray        # (n_pts, 2) sampled line positions
    path_inlines1: np.ndarray  # int64 (n_pts,)  0 where unavailable
    path_xlines1: np.ndarray   # int64 (n_pts,)  0 where unavailable
    path_inlines2: np.ndarray  # int64 (n_pts,)  0 where unavailable
    path_xlines2: np.ndarray   # int64 (n_pts,)  0 where unavailable
    path_x1: np.ndarray        # float64 (n_pts,)  snapped X for vol1, NaN where unavailable
    path_y1: np.ndarray        # float64 (n_pts,)  snapped Y for vol1, NaN where unavailable
    path_x2: np.ndarray        # float64 (n_pts,)  snapped X for vol2, NaN where unavailable
    path_y2: np.ndarray        # float64 (n_pts,)  snapped Y for vol2, NaN where unavailable
    twt1: np.ndarray           # TWT / depth axis for vol1
    twt2: np.ndarray           # TWT / depth axis for vol2
    vol1_name: str             # basename of vol1's file path
    vol2_name: str             # basename of vol2's file path

    def as_slice_result(self, which: int, for_segy: bool = False) -> SliceResult:
        """Convert one extracted section to a SliceResult for the standard exporter.

        Parameters
        ----------
        which    : 1 or 2 — which volume's section to return.
        for_segy : if True, unavailable (NaN) traces are removed so the
                   resulting SliceResult can be written as a valid SEG-Y file.
        """
        if which == 1:
            data = self.section1.copy()
            avail = self.available1
            il = self.path_inlines1.copy()
            xl = self.path_xlines1.copy()
            twt = self.twt1
        else:
            data = self.section2.copy()
            avail = self.available2
            il = self.path_inlines2.copy()
            xl = self.path_xlines2.copy()
            twt = self.twt2

        if for_segy:
            data = data[avail]
            il = il[avail]
            xl = xl[avail]
            dist = self.dist[avail]
        else:
            dist = self.dist

        return SliceResult(
            data=data,
            axis="random",
            index=0,
            x_label="Distance (m)",
            y_label="TWT/Depth",
            x_coords=dist,
            y_coords=twt,
            path_inlines=il,
            path_xlines=xl,
        )


# ---------------------------------------------------------------------------
# Main two-volume extraction
# ---------------------------------------------------------------------------

def extract_two_volume_random_line(
    vol1: SeismicVolume,
    vol2: SeismicVolume,
    vertices_xy: Sequence[Tuple[float, float]],
    loader1: Optional[object] = None,
    loader2: Optional[object] = None,
    step: Optional[float] = None,
    max_dist_factor: float = 1.5,
) -> TwoVolumeResult:
    """Extract aligned random-line sections from two XY-aware volumes.

    Sampled XY points that are farther than ``max_dist_factor`` × each
    volume's median bin spacing from any trace are marked unavailable and
    stored as NaN rows in the output sections.

    Parameters
    ----------
    vol1 / vol2      : SeismicVolumes with trace_x / trace_y populated.
    vertices_xy      : >= 2 physical (X, Y) polyline vertices.
    loader1 / loader2: required for lazy volumes (must expose read_trace).
    step             : resampling interval; defaults to min(bs1, bs2).
    max_dist_factor  : distance cutoff as a multiple of median bin spacing.
    """
    verts = np.asarray(vertices_xy, dtype=float)
    if len(verts) < 2:
        raise ValueError("A random line needs at least 2 vertices.")
    if vol1.trace_x is None or vol1.trace_y is None:
        raise ValueError("vol1 has no real-world trace coordinates (trace_x/trace_y).")
    if vol2.trace_x is None or vol2.trace_y is None:
        raise ValueError("vol2 has no real-world trace coordinates (trace_x/trace_y).")

    bs1 = median_bin_spacing(vol1.trace_x, vol1.trace_y)
    bs2 = median_bin_spacing(vol2.trace_x, vol2.trace_y)
    if step is None:
        step = min(bs1, bs2)

    pts, dist = resample_polyline_xy(verts, step=step)
    n_pts = len(pts)

    tree1 = build_kdtree(vol1.trace_x, vol1.trace_y)
    tree2 = build_kdtree(vol2.trace_x, vol2.trace_y)
    d1, idx1 = tree1.query(pts)
    d2, idx2 = tree2.query(pts)

    avail1 = d1 <= max_dist_factor * bs1
    avail2 = d2 <= max_dist_factor * bs2

    n_xl1, n_xl2 = vol1.n_xlines, vol2.n_xlines
    il_pos1 = idx1 // n_xl1
    xl_pos1 = idx1 % n_xl1
    il_pos2 = idx2 // n_xl2
    xl_pos2 = idx2 % n_xl2

    section1 = np.full((n_pts, vol1.n_samples), np.nan, dtype=np.float32)
    section2 = np.full((n_pts, vol2.n_samples), np.nan, dtype=np.float32)

    if vol1.data is not None:
        for k in range(n_pts):
            if avail1[k]:
                section1[k] = vol1.data[il_pos1[k], xl_pos1[k], :]
    else:
        if loader1 is None and avail1.any():
            raise ValueError("Lazy vol1 requires a loader1 exposing read_trace.")
        for k in range(n_pts):
            if avail1[k]:
                section1[k] = loader1.read_trace(
                    int(vol1.inlines[il_pos1[k]]), int(vol1.xlines[xl_pos1[k]])
                )

    if vol2.data is not None:
        for k in range(n_pts):
            if avail2[k]:
                section2[k] = vol2.data[il_pos2[k], xl_pos2[k], :]
    else:
        if loader2 is None and avail2.any():
            raise ValueError("Lazy vol2 requires a loader2 exposing read_trace.")
        for k in range(n_pts):
            if avail2[k]:
                section2[k] = loader2.read_trace(
                    int(vol2.inlines[il_pos2[k]]), int(vol2.xlines[xl_pos2[k]])
                )

    pil1 = np.where(avail1, [int(vol1.inlines[i]) for i in il_pos1], 0).astype(np.int64)
    pxl1 = np.where(avail1, [int(vol1.xlines[i]) for i in xl_pos1], 0).astype(np.int64)
    pil2 = np.where(avail2, [int(vol2.inlines[i]) for i in il_pos2], 0).astype(np.int64)
    pxl2 = np.where(avail2, [int(vol2.xlines[i]) for i in xl_pos2], 0).astype(np.int64)

    flat_x1 = vol1.trace_x.ravel()
    flat_y1 = vol1.trace_y.ravel()
    flat_x2 = vol2.trace_x.ravel()
    flat_y2 = vol2.trace_y.ravel()
    px1 = np.where(avail1, flat_x1[idx1], np.nan)
    py1 = np.where(avail1, flat_y1[idx1], np.nan)
    px2 = np.where(avail2, flat_x2[idx2], np.nan)
    py2 = np.where(avail2, flat_y2[idx2], np.nan)

    return TwoVolumeResult(
        section1=section1,
        section2=section2,
        available1=avail1,
        available2=avail2,
        dist=dist,
        path_xy=pts,
        path_inlines1=pil1,
        path_xlines1=pxl1,
        path_inlines2=pil2,
        path_xlines2=pxl2,
        path_x1=px1,
        path_y1=py1,
        path_x2=px2,
        path_y2=py2,
        twt1=vol1.twt,
        twt2=vol2.twt,
        vol1_name=os.path.basename(vol1.file_path),
        vol2_name=os.path.basename(vol2.file_path),
    )
