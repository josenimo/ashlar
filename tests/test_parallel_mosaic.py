"""--jobs: parallel tile assembly must equal the serial mosaic exactly."""

import types

import numpy as np
import tifffile

from ashlar import reg
from ashlar.parallel import TilePool
from synthetic import TILE, make_aligners, make_cycle, texture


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


def test_illumination_correction_in_float32(tmp_path):
    reader = make_cycle(texture((800, 800)), (0, 0), 0, 1)
    aligner = types.SimpleNamespace(metadata=reader.metadata)
    mosaic = reg.Mosaic(aligner, (800, 800), **_profiles(tmp_path))
    assert mosaic.dfp.dtype == mosaic.ffp.dtype == np.float32
    img = reader.read(0, 0)
    out = mosaic.correct_illumination(img, 0)
    assert out.dtype == np.float32
    # Same uint16 -> [0, 1] scaling and clip as before, just in float32.
    dfp = tifffile.imread(tmp_path / "dfp.tif")[0] / 65535.0
    ffp = tifffile.imread(tmp_path / "ffp.tif")[0]
    expected = np.clip((img / 65535.0 - dfp) / ffp, 0, 1)
    np.testing.assert_allclose(out, expected, atol=1e-6)
