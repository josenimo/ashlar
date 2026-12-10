"""--jobs: parallel alignment must equal the serial run exactly."""

import numpy as np
import pytest

from ashlar import reg
from ashlar.parallel import TilePool
from ashlar.scripts import ashlar as cli
from synthetic import make_aligners


def _run(jobs):
    with TilePool(jobs) as pool:
        return make_aligners(pool=pool)


def test_alignment_identical_across_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    serial, parallel = _run(1), _run(3)

    ea1, ea3 = serial[0], parallel[0]
    for name in ("positions", "foreground", "max_error", "all_errors"):
        assert np.array_equal(getattr(ea1, name), getattr(ea3, name)), name
    assert list(ea1._cache) == list(ea3._cache)
    for key in ea1._cache:
        assert np.array_equal(ea1._cache[key][0], ea3._cache[key][0]), key
        assert np.array_equal(ea1._cache[key][1], ea3._cache[key][1]), key

    for la1, la3 in zip(serial[1:], parallel[1:]):
        for name in ("shifts", "errors", "positions"):
            assert np.array_equal(getattr(la1, name), getattr(la3, name)), name
    # Only the rotated cycle refines its angle.
    assert np.array_equal(serial[2].angles, parallel[2].angles, equal_nan=True)

    for a1, a3 in zip(serial, parallel):
        assert np.array_equal(a1.reader.thumbnail, a3.reader.thumbnail)


def test_cli_jobs_plates_falls_back(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "process_plates", lambda *a, **kw: calls.append(kw) or 0)
    # main() installs its own warning display; keep pytest's.
    monkeypatch.setattr(cli, "configure_warning_format", lambda: None)
    out = str(tmp_path / "out.ome.tif")
    with pytest.warns(reg.Warning, match="serially"):
        rc = cli.main(["ashlar", "in.ome.tiff", "-o", out, "--plates", "--jobs", "2"])
    assert rc == 0
    assert calls[0]["jobs"] == 1
