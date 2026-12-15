# videoreader

Video reader with swappable backend wrappers and a pipelined
filter-graph structure to process video frames.

Features:

 - Multiple decoding backends (imageio, pyav, decord, PyNvVideoCodec)
 - Reading of CCV-Files and image sequences (directories, `.zip`, `.tif`, `.raw`)
 - Preemptive cached video access
 - Simultaneous threaded reading of multiple video files
 - Effects applied by a pipelined graph-structure

## Installation

```
pip install .
```

Optional backends and effects pull in extra dependencies that are only
imported when the corresponding feature is used, e.g. `decord`,
`opencv-python`, `PyNvVideoCodec`, `nicegui`, `mediapipe`, `torch`/`clip`
(scraper effect).

## Python usage

```python
from svidreader import filtergraph

with filtergraph.get_reader("./cubes.mp4", cache=True) as reader:
    fg = filtergraph.create_filtergraph_from_string([reader],
                                                    '[input_0]scale=scale=1.5[scaled];'
                                                    '[scaled]tblend[out]')
    frame = fg['out'].read(0)
```

The pipeline may also be appended to the filename, separated by `|`:

```python
reader = filtergraph.get_reader("./cubes.mp4|scale=scale=1.5:tblend")
```

## Filtergraph syntax

The syntax is oriented on ffmpeg, generally:

    [input1][input2]effect=arg0=<arg0>:arg1=<arg1>[output]

 - Effects are separated by semicolons
 - Inputs/outputs of effects are defined in squared brackets
 - Arguments are separated by colons, optional ones can be omitted
 - Escaping is available for characters inside arguments
 - An effect without an explicit output label connects directly to the
   next effect; the final node is reachable as `fg['out']`
 - `copy_filtergraph(fg, omit_caches=False)` returns a deep copy of the
   graph (all effects are new objects, readers are shared)

## Backends

`get_reader(filename, backend=..., cache=...)` supports:

 - `iio` (default; imageio-based, always used for `.ccv` files)
 - `decord` (random frame access returned wrong frames in long FFV1/Matroska videos, sequential reads were correct)
 - `pyav`
 - `pynv` (PyNvVideoCodec, NVIDIA hardware decoding; random frame access
   is not working as expected yet)

Image sequences (directories, `.zip`, `.tif`/`.tiff`, `.raw`) are read
with `ImageReader` regardless of the backend.

## Metadata

`reader.get_meta_data()["sensor"]` holds the offset of the recorded field on the sensor (`offset`) and the size of
the sensor (`size`), for ccv files and for videos that
[ccvtools](https://github.com/bbo-lab/ccvtools) converted from ccv files; other videos get the offset `[0, 0]`.
For converted videos, `get_meta_data()["ccv"]` holds the complete header of the ccv file and the parameters of the
conversion.

`reader.get_frame_metadata()` returns the per-frame metadata of such files as a numpy structured array with one row
per frame (`source_frame`, `index`, `timestamp_computer`, `timestamp_cam`, `extra`), or `None` for videos without.
It is read from the file at the first call.

## run_pipeline.py

Commandline tool to run a pipeline:

```
python3 svidreader/run_pipeline.py -i ../test/cubes.mp4 --filtergraph "tblend" --output test.csv
```

Options:

 - `-i`, `--input` – one or more input files
 - `-o`, `--output` – output file (`.csv`/`.txt`, `.png`, `.mp4`, `.mkv`, `.zip`, `.tif`/`.tiff`)
 - `-g`, `--filtergraph` – the filtergraph applied to the input(s)
 - `-f`, `--frames` – frames to process (or `--frame-range start end`)
 - `-r`, `--recursive` – resolve directories recursively
 - `--encoder` – video encoder for movie outputs
 - `--fps` – output framerate for movie outputs
 - `-j`, `--jobs` – number of parallel worker processes
 - `-vr`, `--videoreader` – decoding backend (`iio` (default), `decord`, `pyav`)
 - `-ac`, `--autocache` – wrap inputs in an `ImageCache` (`True`/`False`, default `True`)
 - `--output-codec` – output codec passed to the movie writer
 - `-mp`, `--matplotlib` – keep the matplotlib event loop running
 - `--loglevel`, `-v`, `-d` – logging level

## List of common effects

The effects most commonly used; the complete registry lives in
`svidreader/filtergraph.py` and includes further specialized filters
(e.g. `flow`, `interpolate`, `fix_overexposure`, `scraper`,
`mediapipe_segment`).

**I/O and structure**

  - `reader`
    Adds a second reader inside the graph.
    input: str, path to the file; backend: str, one of `iio` (default), `pyav`, `decord`, `pynv`
  - `cache`
    In-memory cache of the last shown frames.
    cmax: int, max cached frames (default 1000); num_threads: int, parallel worker processes (default 1); preload: int, frames to preload (default 20)
  - `minicache`
    Small cache, see `cache`.
    cmax (default 5), num_threads (default 1), preload (default 2)
  - `diskcache`
    Caches frames as images on disk, encoding happens in the background.
    dir: str, base directory (default /tmp); hashcode: str, cache identifier; ext: str, image extension (default .png); num_threads: int (default 1)
  - `const`
    Repeats a single frame for the whole range.
    frame: int, frame to repeat (required)
  - `permutate`
    Reorders frames according to a permutation list or a CSV mapping.
    input: str, permutation; map: str, CSV mapping file; source/destination: str, column names (`from`/`to`); sourceoffset, destinationoffset: int (default 0)
  - `change_framerate`
    Changes the effective framerate by dropping or repeating frames.
    factor: float (required)
  - `trigger`
    Passes the first input through, triggers side effects on the rest.
  - `dump`
    Writes the frames to a file (`.csv`, `.txt`, `.png`, `.mp4`, `.mkv`, `.zip`, `.tif`/`.tiff`).
    output: str (required); writer: str, preferred image writer for zip/exr outputs; mkdir: flag; comment: str, comment line for csv output

**Geometry and composition**

  - `scale`
    Scales input by a given factor.
    scale: float, factor of scaling (required)
  - `crop`
    Crops a region.
    size: str, e.g. `8x8`; rect: str, e.g. `x0x0xWxH`
  - `overlay`
    Overlays the second input onto the first.
    x, y: int, offset (default 0)
  - `arange`
    Arranges multiple inputs into a grid.
    ncols: int, number of columns
  - `concatenate`
    Concatenates multiple inputs along the last axis.
  - `alphamask`
    Masks the image with an alpha figure.
    mask: str, e.g. `circle` (required)
  - `border`
    Marks the border of the frame.

**Pixels and formats**

  - `bgr2gray`
    Converts each RGB input frame to three grayscale outputs.
  - `gray2bgr`
    Converts a grayscale input to BGR.
  - `convert_colorspace`
    Converts between colorspace definitions.
    source, destination: str (required)
  - `uint8`, `uint16`, `float`
    Convert the frame dtype.
  - `cupy`, `numpy`
    Convert the array module.
  - `tblend`
    Subtraction of the previous from the current frame.
  - `math`
    Applies a math expression to one or more inputs.
    exp: str, expression, e.g. `abs(i0)`; library: str, `numpy` or `cupy`
  - `gaussian`
    Gaussian blur.
    sigma: float (default 1.0)
  - `integral_downsample`
    Downsamples by an integral factor.
    factor: int (default 2)

**Viewing and analysis**

  - `viewer`
    Views the last read input.
    backend: str, one of `matplotlib` (default), `qt`, `ffplay`, `skimage`, `opencv`, `nicegui`; framerate: float; port: int, for `nicegui` (default 8080); limit_coords: str, e.g. 1024x1024
  - `print`
    Prints every frame (debugging aid).
  - `analyze`
    Computes image statistics.

## Testing

```
pytest
```


## License

Copyright (c) BBO lab @ Max Planck Institute for Neurobiology of Behavior — caesar.

svidreader is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version (LGPL-3.0-or-later). It is distributed without any warranty. See `LICENSE` (GNU Lesser General
Public License) and `COPYING` (GNU General Public License, which the former refers to).

