# ASHLAR: Alignment by Simultaneous Harmonization of Layer/Adjacency Registration

## Whole-slide microscopy image stitching and registration in Python

**Ashlar** performs fast, high-quality stitching of microscopy images. It also
co-registers multiple rounds of cyclic imaging for methods such as CyCIF and
CODEX. Ashlar can read image data directly from BioFormats-supported microscope
vendor file formats as well as a directory of plain TIFF files. Output is saved
as pyramidal, tiled OME-TIFF.

Note that Ashlar requires unstitched individual "tile" images as input, so it is
not suitable for microscopes or slide scanners that only provide pre-stitched
images.

**Visit [labsyspharm.github.io/ashlar/](https://labsyspharm.github.io/ashlar/) for the most up-to-date information on ASHLAR.**

## This fork

`josenimo/ashlar` branch `histo-qc`, image `josenimo/ashlar` (built for the histo
pipeline), adds to upstream:

- rotation correction between cycles (jmuhlich `rotation-correction`);
- negative `-c/--align-channel` values, counted from each cycle's last
  channel (`-c -1` aligns every cycle on its own last channel);
- `--report FILE.pdf`, the PDF QC report from jmuhlich `qc-report`, extended
  with a summary, foreground, registered-overlay and rotation pages;
- `--qc-output DIR`, machine-readable QC written before the mosaic:

  | File | Contents |
  |---|---|
  | `qc.json` | Run summary: cycle 0 stitching (edge acceptance, error threshold, spanning-tree components, stage model) and per-cycle registration (offset, angle, discards by reason, residuals) |
  | `edges.csv` | One row per neighbouring tile pair in cycle 0: shift, raw and final error, rejection reason, spanning-tree membership |
  | `tiles.csv` | One row per tile per cycle: nominal and final positions, shift, error, residual from the stage model, angle, discard flags, foreground |
  | `null_errors.csv` | Errors of random non-overlapping strips (the null distribution) |
  | `thumb_cycleN.jpg`, `overlay_cycleN.jpg` | Thumbnails at final positions; cycle 0 (magenta) over cycle N (green) |

  Cycles count from 0, coordinates are `[y, x]` pixels unless named `_um`,
  and errors are -log NCC (lower is better).
- `--jobs N`, parallel processing: per-tile work runs in N spawned worker
  processes; each keeps at most 2 open Bio-Formats readers and, during
  alignment, a 32-tile cache. The parent keeps every order-dependent step, so
  output is identical for every N. Warnings raised inside workers print to
  stderr but are not collected into `qc.json` `warnings`. Single-well
  pyramidal OME-TIFF only; `--plates` or plain TIFF output warns and runs
  serially. Default 1, today's serial path.

## Usage

```
ashlar [-h] [-o PATH] [-c CHANNEL] [--flip-x] [--flip-y]
       [--flip-mosaic-x] [--flip-mosaic-y]
       [--output-channels CHANNEL [CHANNEL ...]] [-m SHIFT]
       [--stitch-alpha ALPHA] [--filter-sigma SIGMA]
       [--tile-size PIXELS] [--ffp FILE [FILE ...]]
       [--dfp FILE [FILE ...]] [--plates] [--jobs N] [-q] [--version]
       FILE [FILE ...]

Stitch and align multi-tile cyclic microscope images

positional arguments:
  FILE                  Image file(s) to be processed, one per cycle

optional arguments:
  -h, --help            Show this help message and exit
  -o PATH, --output PATH
                        Output file. If PATH ends in .ome.tif a pyramidal OME-
                        TIFF will be written. If PATH ends in just .tif and
                        includes {cycle} and {channel} placeholders, a series
                        of single-channel plain TIFF files will be written. If
                        PATH starts with a relative or absolute path to
                        another directory, that directory must already exist.
                        (default: ashlar_output.ome.tif)
  -c CHANNEL, --align-channel CHANNEL
                        Reference channel number for image alignment.
                        Numbering starts at 0. (default: 0)
  --flip-x              Flip tile positions left-to-right
  --flip-y              Flip tile positions top-to-bottom
  --flip-mosaic-x       Flip output image left-to-right
  --flip-mosaic-y       Flip output image top-to-bottom
  --output-channels CHANNEL [CHANNEL ...]
                        Output only specified channels for each cycle.
                        Numbering starts at 0. (default: all channels)
  -m SHIFT, --maximum-shift SHIFT
                        Maximum allowed per-tile corrective shift in microns
                        (default: 15)
  --stitch-alpha ALPHA  Significance level for permutation testing during
                        alignment error quantification. Larger values include
                        more tile pairs in the spanning tree at the cost of
                        increased false positives. (default: 0.01)
  --filter-sigma SIGMA  Filter images before alignment using a Gaussian kernel
                        with s.d. of SIGMA pixels (default: no filtering)
  --tile-size PIXELS    Pyramid tile size for OME-TIFF output (default: 1024)
  --ffp FILE [FILE ...]
                        Perform flat field illumination correction using the
                        given profile image. Specify one common file for all
                        cycles or one file for every cycle. Channel counts
                        must match input files. (default: no flat field
                        correction)
  --dfp FILE [FILE ...]
                        Perform dark field illumination correction using the
                        given profile image. Specify one common file for all
                        cycles or one file for every cycle. Channel counts
                        must match input files. (default: no dark field
                        correction)
  --plates              Enable plate mode for HTS data
  --jobs N              Number of worker processes. Output is identical for
                        every N. Applies to single-well pyramidal OME-TIFF
                        output only; otherwise runs serially. (default: 1)
  -q, --quiet           Suppress progress display
  --version             Show program's version number and exit
```

## Installation

### Pip install

Ashlar can be installed in most Python environments using `pip`:
``` bash
pip install ashlar
```

### Using a conda environment

If you don't already have [miniconda](https://docs.conda.io/en/latest/miniconda.html)
or [Anaconda](https://www.anaconda.com/products/individual), download Anaconda and
install. Then, run the following commands from a terminal (Linux/Mac) or Anaconda
command prompt (Windows):

Create a named conda environment with python 3.12:
```bash
conda create -y -n ashlar python=3.12
```

Activate the conda environment:
```bash
conda activate ashlar
```

In the activated environment, install dependencies and ashlar itself:
```bash
conda install -y -c conda-forge numpy scipy matplotlib networkx scikit-image scikit-learn tifffile zarr pyjnius blessed
pip install ashlar
```

### Docker image

The docker image of ashlar is on DockerHub at [labsyspharm/ashlar](https://hub.docker.com/r/labsyspharm/ashlar) and should be suitable for many use cases.
