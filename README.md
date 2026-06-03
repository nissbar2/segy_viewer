# SEG-Y 3D Viewer

A lightweight, dependency-light desktop application for loading, visualizing,
and exporting 3D SEG-Y seismic files as 2D slices. Built for geoscientists and
seismic interpreters who want a quick viewer without a full E&P suite.

## Features

- Open 3D SEG-Y files with automatic geometry detection (with a manual
  dimensions fallback when detection fails).
- View **inline**, **crossline**, and **time/depth** slices.
- Draw an arbitrary **random line** on an inline/crossline basemap and view or
  export the extracted seismic section.
- **Compare two volumes** side by side: load two SEG-Y files, view their
  real-world XY footprints on a shared basemap, draw one physical polyline
  across both surveys, and compare the extracted seismic sections
  simultaneously with a synchronised distance axis.
- Scrub through slices with a slider, spin box, mouse scroll-wheel, or arrow
  keys.
- Adjustable colormap, symmetric percentile amplitude clip, and gain.
- Export a single slice or a contiguous range to **PNG**, **NPY**, or **2D
  SEG-Y**.
- Lazy loading for very large cubes (> 2 GB): slices are read on demand from
  disk instead of loading the whole volume into RAM.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ is required.

## Usage

```bash
python main.py                 # launch and open a file from the GUI
python main.py path/to/file.sgy  # launch and open a file directly
```

### Generate a test file

No seismic data on hand? Generate a small synthetic cube:

```bash
python tests/make_synthetic.py synthetic.sgy 20 15 50
python main.py synthetic.sgy
```

### Run the tests

```bash
python -m pytest tests/test_core.py -v
```

## Keyboard Shortcuts

| Key            | Action                          |
|----------------|---------------------------------|
| `Ctrl+O`         | Open SEG-Y file                         |
| `Ctrl+S`         | Export current slice (PNG)              |
| `Ctrl+Shift+S`   | Export range dialog                     |
| `Ctrl+L`         | Draw and extract a random line          |
| `Ctrl+Shift+L`   | Compare two volumes (geometry basemap)  |
| `←` / `→`        | Previous / next slice                   |
| `I`              | Switch to Inline mode                   |
| `X`              | Switch to Crossline mode                |
| `T`              | Switch to Time/Depth mode               |
| `C`              | Cycle colormap                          |
| `R`              | Reset gain and clip to defaults         |
| `Ctrl+Q`         | Quit                                    |

## Supported SEG-Y formats

segyio handles the standard sample formats, including:

- IBM floating point (4-byte)
- IEEE floating point (4-byte)
- 2-byte signed integer
- 4-byte signed integer

The sample format is read from the source binary header and preserved when
exporting to 2D SEG-Y.

## Two-volume comparison workflow

Open **Tools → Compare Two Volumes…** (`Ctrl+Shift+L`):

1. Pick two SEG-Y files. The app reads real-world trace coordinates from the
   `CDP_X` / `CDP_Y` headers (falling back to `SourceX` / `SourceY`), applying
   the per-trace `SourceGroupScalar` automatically.
2. Both survey footprints appear on a shared XY basemap. The overlap region is
   highlighted in green.
3. Draw a polyline across the basemap (left-click to add vertices, right-click
   to undo, Enter or double-click to finish). Portions of the line that
   intersect each survey are coloured in the survey's accent colour.
4. Click **Extract** to run the extraction on a background thread.
5. The two extracted sections are shown side by side with a synchronised
   horizontal distance axis. Regions of the line that fall outside a survey
   (farther than 1.5 × the median bin spacing from any trace) are rendered as
   blank white gaps.
6. Export each section independently to **PNG**, **NPY**, or **2D SEG-Y**. SEG-Y
   exports omit the blank-gap traces; PNG and NPY preserve the gap positions.

**Important assumptions:**

- Both volumes must use the **same coordinate reference system and units**. The
  app does not perform CRS transformation.
- Coordinate-header precedence: `CDP_X`/`CDP_Y` → `SourceX`/`SourceY`.
- The nearest-trace cutoff is **1.5 × the median bin spacing** per volume.
  Points beyond this threshold become white blank gaps in the section.

## Known limitations

- Irregular or non-rectangular geometry requires entering the inline/crossline
  counts manually when prompted.
- Time-slice export to 2D SEG-Y flattens the `(inline, xline)` grid row-major
  into traces; trace headers store the inline number in `INLINE_3D`.
- Lazy mode keeps a file handle open for the loaded volume; it is released when
  a new file is opened or the application closes.
- Single-volume random-line distance is measured in bins on an inline/crossline
  index-space basemap because real-world trace coordinates are not read. The
  two-volume comparison uses real XY coordinates and measures distance in
  coordinate units (metres or feet, depending on the survey).
- The two-volume comparison requires both SEG-Y files to carry non-zero CDP_X /
  CDP_Y (or SourceX / SourceY) trace headers. Files without coordinates will
  produce a warning and the comparison cannot proceed.

## Screenshots

_Placeholder — add screenshots of the main window, slice views, and export
dialog here._

## Project layout

```
segy_viewer/
├── main.py                 # Entry point, launches the Qt app
├── app/
│   ├── main_window.py      # QMainWindow: layout, menus, toolbar, threading
│   ├── viewer_widget.py    # Matplotlib canvas embedded in Qt
│   ├── controls_panel.py   # Slice axis/index controls, colormap picker
│   ├── export_dialog.py    # Export options dialog
│   ├── random_line_dialog.py # Draw arbitrary lines on an IL/XL basemap
│   ├── comparison_dialog.py  # Two-volume geometry-aware comparison workflow
│   └── segy_loader.py      # SEG-Y loading and metadata extraction
├── core/
│   ├── volume.py           # SeismicVolume dataclass (with optional trace_x/trace_y)
│   ├── slicer.py           # Slice extraction logic
│   ├── random_line.py      # Arbitrary-line extraction logic (IL/XL space)
│   ├── geometry.py         # XY geometry: footprints, KD-tree, two-volume extraction
│   └── exporter.py         # Export to SEG-Y / NPY / PNG
├── utils/
│   ├── colormap.py         # Seismic colormap registry
│   └── scale.py            # Amplitude normalization helpers
├── tests/
│   ├── make_synthetic.py    # Generate a synthetic 3D SEG-Y for testing
│   ├── make_synthetic_xy.py # Generate a synthetic SEG-Y with XY coordinates
│   └── test_core.py         # Unit tests for core modules
├── requirements.txt
└── README.md
```
