"""Small synthetic 3x3 tile, 3-cycle dataset shared by the tests.

Module-level and picklable so spawned worker processes can import it.
"""

import os
import signal
import time

import numpy as np
import scipy.ndimage

from ashlar import reg


TILE = 200
STEP = 170  # 15 % overlap
GRID = 3


class ArrayMetadata(reg.Metadata):
    def __init__(self, positions):
        self._pos = np.asarray(positions, float)

    @property
    def _num_images(self):
        return len(self._pos)

    @property
    def num_channels(self):
        return 2

    @property
    def pixel_size(self):
        return 0.5

    @property
    def pixel_dtype(self):
        return np.dtype(np.uint16)

    def tile_position(self, i):
        return self._pos[i]

    def tile_size(self, i):
        return np.array([TILE, TILE])


class ArrayReader(reg.Reader):
    """Cuts tiles from a large image; channel 0 is texture, 1 is noise."""

    def __init__(self, image, positions, true_positions, noise_seed):
        self.image = image
        self.metadata = ArrayMetadata(positions)
        self.true_positions = np.round(true_positions).astype(int)
        self.noise_seed = noise_seed

    def read(self, series, c):
        if c < 0:
            c += self.metadata.num_channels
        y, x = self.true_positions[series]
        if c == 0:
            return self.image[y:y + TILE, x:x + TILE].copy()
        rng = np.random.default_rng(self.noise_seed * 100 + series)
        return rng.integers(0, 1000, (TILE, TILE), dtype=np.uint16)


def texture(shape, seed=0):
    rng = np.random.default_rng(seed)
    img = scipy.ndimage.gaussian_filter(rng.random(shape), 2)
    img -= img.min()
    return (img / img.max() * 60000).astype(np.uint16)


def make_cycle(image, offset, angle, seed, stage_scale=1.0, jitter=3):
    true_grid = np.array(
        [[r * STEP, c * STEP] for r in range(GRID) for c in range(GRID)], float
    )
    # stage_scale < 1 means the stage reports wider spacing than the pixels show.
    nominal = true_grid / stage_scale
    rng = np.random.default_rng(seed)
    true = true_grid + 40 + rng.uniform(-jitter, jitter, nominal.shape) + offset
    if angle:
        image = scipy.ndimage.rotate(image, angle, reshape=False, order=1)
    return ArrayReader(image, nominal, true, seed)


def make_aligners(pool=None):
    """Stitch cycle 0 and register cycles 1 (shifted) and 2 (rotated) to it."""
    image = texture((STEP * GRID + 200, STEP * GRID + 200))
    readers = [
        make_cycle(image, (0, 0), 0, 1),
        make_cycle(image, (12, -7), 0, 2),
        make_cycle(image, (5, 5), 0.8, 3),
    ]
    ea = reg.EdgeAligner(readers[0], channel=0, max_shift=20, pool=pool)
    ea.run()
    las = []
    for r in readers[1:]:
        la = reg.LayerAligner(r, ea, channel=0, max_shift=20, pool=pool)
        la.run()
        las.append(la)
    return [ea, *las]


# Helpers for tests/test_parallel.py; module-level so spawned workers can import them.

def square_plus(ctx, item):
    return item * item + ctx


class PidRecorder:
    """Appends the PID to a file each time it is unpickled."""

    def __init__(self, path):
        self.path = str(path)

    def __getstate__(self):
        return {"path": self.path}

    def __setstate__(self, state):
        self.path = state["path"]
        with open(self.path, "a") as f:
            f.write(f"{os.getpid()}\n")


def identity(ctx, item):
    return item


def fail_on_three(ctx, item):
    if item == 3:
        raise ValueError(f"bad item {item}")
    return item


def die_on_two(ctx, item):
    if item == 2:
        os._exit(1)
    return item


def sleep_unless_zero(ctx, item):
    if item:
        time.sleep(60)
    return item


class CountingReader(reg.Reader):
    """Tiny tiles filled with their series index; counts reads."""

    def __init__(self):
        self.reads = 0

    def read(self, series, c):
        self.reads += 1
        return np.full((2, 2), series, dtype=np.uint16)


def blas_threads(ctx, item):
    import threadpoolctl
    import numpy, scipy.linalg  # noqa: F401  (loaded after the worker initializer)
    return {i["num_threads"] for i in threadpoolctl.threadpool_info()}


def kill_self_on_two(ctx, item):
    if item == 2:
        os.kill(os.getpid(), signal.SIGKILL)  # as the OOM killer would
    return item
