"""Seismic colormap registry.

A thin wrapper over matplotlib's named colormaps so the rest of the app does
not need to know about matplotlib's API and so the set of offered maps lives
in one place.
"""

from __future__ import annotations

from typing import List

import matplotlib

# Order matters: index 0 is the default, and "C" cycles through this list.
COLORMAPS: List[str] = ["seismic", "gray", "RdBu", "viridis", "Greys"]

DEFAULT_COLORMAP = COLORMAPS[0]


def available_colormaps() -> List[str]:
    """Return the list of colormap names offered in the UI."""
    return list(COLORMAPS)


def get_colormap(name: str):
    """Return a matplotlib Colormap object for ``name``.

    Falls back to the default colormap if ``name`` is unknown.
    """
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        return matplotlib.colormaps[DEFAULT_COLORMAP]


def next_colormap(current: str) -> str:
    """Return the next colormap in the cycle after ``current``."""
    try:
        idx = COLORMAPS.index(current)
    except ValueError:
        return DEFAULT_COLORMAP
    return COLORMAPS[(idx + 1) % len(COLORMAPS)]
