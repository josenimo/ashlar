"""PyramidWriter tests on the synthetic dataset."""

import re

import numpy as np
import tifffile

from ashlar import reg
from ashlar.parallel import TilePool
from synthetic import make_aligners


def test_writer_logs_phase_timings(tmp_path, capsys):
    aligners = make_aligners()
    shape = aligners[0].mosaic_shape
    mosaics = [reg.Mosaic(a, shape) for a in aligners]
    path = tmp_path / "out.ome.tif"
    reg.PyramidWriter(
        mosaics, path, tile_size=128, peak_size=128, verbose=True
    ).run()
    out = capsys.readouterr().out
    assert re.search(r"Channel 0: assembled in \d+\.\d s", out)
    assert re.search(r"Base level \(assembly \+ write\) in \d+\.\d s", out)
    assert re.search(r"Level 1 \(.*\) written in \d+\.\d s", out)


def test_writer_threads_follow_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    maxworkers = []
    real_write = tifffile.TiffWriter.write

    def spy(self, *args, **kwargs):
        maxworkers.append(kwargs.get("maxworkers"))
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffWriter, "write", spy)
    aligners = make_aligners()
    shape = aligners[0].mosaic_shape
    pages = {}
    for jobs in (1, 3):
        maxworkers.clear()
        path = tmp_path / f"out-j{jobs}.ome.tif"
        with TilePool(jobs) as pool:
            mosaics = [reg.Mosaic(a, shape, pool=pool) for a in aligners]
            reg.PyramidWriter(mosaics, path, tile_size=128, peak_size=128).run()
        assert len(maxworkers) > 1 and set(maxworkers) == {jobs}
        with tifffile.TiffFile(path) as tif:
            pages[jobs] = [level.asarray() for level in tif.series[0].levels]
    assert len(pages[1]) == len(pages[3]) > 1
    assert all(np.array_equal(a, b) for a, b in zip(pages[1], pages[3]))
