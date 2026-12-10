"""--jobs: parallel tile assembly must equal the serial mosaic exactly."""

import numpy as np
import tifffile

from ashlar import reg
from ashlar.parallel import TilePool
from synthetic import TILE, make_aligners


def _profiles(tmp_path):
    rng = np.random.default_rng(7)
    dfp = tmp_path / "dfp.tif"
    ffp = tmp_path / "ffp.tif"
    tifffile.imwrite(dfp, rng.uniform(0, 200, (2, TILE, TILE)).astype(np.float32))
    tifffile.imwrite(ffp, rng.uniform(0.8, 1.2, (2, TILE, TILE)).astype(np.float32))
    return dict(dfp_path=str(dfp), ffp_path=str(ffp))


def _assemble(aligners, jobs, **kwargs):
    shape = aligners[0].mosaic_shape
    with TilePool(jobs) as pool:
        mosaics = [reg.Mosaic(a, shape, pool=pool, **kwargs) for a in aligners]
        return [[m.assemble_channel(c) for c in m.channels] for m in mosaics]


def test_mosaic_identical_across_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    aligners = make_aligners()
    variants = [
        {},
        _profiles(tmp_path),
        dict(channels=[1], flip_mosaic_x=True, flip_mosaic_y=True),
    ]
    for kwargs in variants:
        serial = _assemble(aligners, 1, **kwargs)
        parallel = _assemble(aligners, 3, **kwargs)
        for cycle1, cycle3 in zip(serial, parallel):
            assert len(cycle1) == len(cycle3) == len(kwargs.get("channels", [0, 1]))
            for img1, img3 in zip(cycle1, cycle3):
                assert img1.any()
                assert np.array_equal(img1, img3), kwargs
