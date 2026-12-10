"""PyramidWriter tests on the synthetic dataset."""

import re

from ashlar import reg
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
    assert re.search(r"Base level written in \d+\.\d s", out)
    assert re.search(r"Level 1 \(.*\) written in \d+\.\d s", out)
