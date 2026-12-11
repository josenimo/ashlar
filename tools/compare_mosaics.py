#!/usr/bin/env python3
"""Compare two Ashlar OME-TIFF mosaics channel by channel, for release checks.

Prints one TSV row per channel: channel, r, r_blur, max_abs_diff.
r is Pearson r over pixels non-zero in both images; r_blur is the same after a
sigma = 1 px Gaussian blur of each image. With --tiles it also compares the
tile positions (cycle, tile, y, x, angle) of two QC tiles.csv files as exact
CSV strings in row order, which is stricter than a float comparison. Exits 1
if any r < 0.99, any r_blur < 0.999, or positions differ; with --exact, also
if any pixel differs (max_abs_diff > 0), listing those channels.

Reads block by block through zarr, never a whole plane, so memory does not
grow with the slide (about 1.1 GB peak with 1024 px tiles).
"""

import argparse
import csv
import sys

import numpy as np
import scipy.ndimage
import tifffile
import zarr

R_MIN = 0.99
R_BLUR_MIN = 0.999
SIGMA = 1.0
TRUNCATE = 4.0
# The kernel radius as scipy's gaussian_filter computes it.
MARGIN = int(TRUNCATE * SIGMA + 0.5)
# Blocks of 2 x 2 chunks: margin reads decode 4x, not 9x as per chunk; ~1.1 GB peak.
BLOCK_CHUNKS = 2
POSITION_COLUMNS = ["cycle", "tile", "y", "x", "angle"]


def open_level(tif, level):
    """Return pyramid level `level` of an open TiffFile as a zarr array."""
    store = zarr.open(tif.series[0].aszarr(), mode="r")
    if isinstance(store, zarr.Group):
        return store[str(level)]
    if level != 0:
        sys.exit(f"{tif.filename} has no pyramid; --level must be 0")
    return store


def plane(arr, c, ys, xs):
    # Single-channel files may come back as plain YX.
    return arr[ys, xs] if arr.ndim == 2 else arr[c, ys, xs]


class Sums:
    """Running float64 sums for Pearson r, so memory stays per block."""

    def __init__(self):
        self.n = self.sx = self.sy = self.sxx = self.syy = self.sxy = 0.0

    def add(self, x, y):
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        self.n += x.size
        self.sx += x.sum()
        self.sy += y.sum()
        self.sxx += np.dot(x, x)
        self.syy += np.dot(y, y)
        self.sxy += np.dot(x, y)

    def r(self):
        if self.n == 0:
            return float("nan")
        cov = self.sxy - self.sx * self.sy / self.n
        var = (self.sxx - self.sx ** 2 / self.n) * (self.syy - self.sy ** 2 / self.n)
        return cov / np.sqrt(var) if var > 0 else float("nan")


def gaussian(x):
    return scipy.ndimage.gaussian_filter(
        x.astype(np.float64), SIGMA, mode="nearest", truncate=TRUNCATE
    )


def compare_channel(a, b, c):
    """Return (r, r_blur, max_abs_diff) for channel c of zarr arrays a and b."""
    height, width = a.shape[-2:]
    step_y = a.chunks[-2] * BLOCK_CHUNKS
    step_x = a.chunks[-1] * BLOCK_CHUNKS
    raw, blurred = Sums(), Sums()
    max_diff = 0
    for y0 in range(0, height, step_y):
        y1 = min(y0 + step_y, height)
        for x0 in range(0, width, step_x):
            x1 = min(x0 + step_x, width)
            # Read with a margin so the blur at block edges matches a whole-image blur.
            py0, px0 = max(y0 - MARGIN, 0), max(x0 - MARGIN, 0)
            py1, px1 = min(y1 + MARGIN, height), min(x1 + MARGIN, width)
            pa = plane(a, c, slice(py0, py1), slice(px0, px1))
            pb = plane(b, c, slice(py0, py1), slice(px0, px1))
            core = (slice(y0 - py0, y1 - py0), slice(x0 - px0, x1 - px0))
            ca, cb = pa[core], pb[core]
            # max - min avoids unsigned wrap-around without an upcast copy.
            max_diff = max(max_diff, float((np.maximum(ca, cb) - np.minimum(ca, cb)).max()))
            mask = (ca != 0) & (cb != 0)
            raw.add(ca[mask], cb[mask])
            ba = gaussian(pa)
            bb = gaussian(pb)
            blurred.add(ba[core][mask], bb[core][mask])
    r, r_blur = raw.r(), blurred.r()
    # Constant channels have no variance; call them identical only if no pixel differs.
    if max_diff == 0:
        r = r_blur = 1.0
    return r, r_blur, max_diff


def read_positions(path):
    with open(path, newline="") as f:
        return [[row[k] for k in POSITION_COLUMNS] for row in csv.DictReader(f)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("a", help="Reference OME-TIFF")
    parser.add_argument("b", help="OME-TIFF to check")
    parser.add_argument("--level", type=int, default=0, help="Pyramid level (default: 0)")
    parser.add_argument(
        "--tiles", nargs=2, metavar=("A_CSV", "B_CSV"),
        help="QC tiles.csv of A and B; their tile positions must be identical",
    )
    parser.add_argument(
        "--exact", action="store_true",
        help="Also fail if any pixel differs (max_abs_diff > 0)",
    )
    args = parser.parse_args(argv)

    with tifffile.TiffFile(args.a) as tif_a, tifffile.TiffFile(args.b) as tif_b:
        a = open_level(tif_a, args.level)
        b = open_level(tif_b, args.level)
        if a.shape != b.shape:
            print(f"shape_mismatch\t{a.shape}\t{b.shape}")
            return 1
        ok = True
        inexact = []
        print("channel\tr\tr_blur\tmax_abs_diff")
        for c in range(1 if a.ndim == 2 else a.shape[0]):
            r, r_blur, max_diff = compare_channel(a, b, c)
            print(f"{c}\t{r:.6f}\t{r_blur:.6f}\t{max_diff:g}", flush=True)
            # "not >=" also fails on nan.
            ok &= r >= R_MIN and r_blur >= R_BLUR_MIN
            if max_diff > 0:
                inexact.append(c)
    if args.exact:
        print(f"exact_mismatch\t{','.join(map(str, inexact)) or 'none'}")
        ok &= not inexact
    if args.tiles:
        same = read_positions(args.tiles[0]) == read_positions(args.tiles[1])
        print(f"positions_identical\t{str(same).lower()}")
        ok &= same
    else:
        print("positions_identical\tskipped (no --tiles)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
