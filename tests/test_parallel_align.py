"""--jobs: parallel alignment must equal the serial run exactly."""

import collections
import pathlib
import pickle

import numpy as np
import pytest
import tifffile

from ashlar import reg
from ashlar.parallel import TilePool
from ashlar.scripts import ashlar as cli
from synthetic import CountingReader, make_aligners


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


def _ome_tiff(path):
    tifffile.imwrite(path, np.zeros((8, 8), np.uint16), ome=True)
    return str(path)


@pytest.fixture
def init_calls(monkeypatch):
    calls = []
    real_init = reg.BioformatsMetadata._init_metadata

    def counting_init(self):
        calls.append(self.path)
        real_init(self)

    monkeypatch.setattr(reg, "_open_readers", collections.OrderedDict())
    monkeypatch.setattr(reg.BioformatsMetadata, "_init_metadata", counting_init)
    return calls


def test_unpickled_metadata_reuses_open_reader(tmp_path, init_calls):
    data = pickle.dumps(reg.BioformatsMetadata(_ome_tiff(tmp_path / "a.ome.tif")))
    assert len(init_calls) == 1
    copies = [pickle.loads(data), pickle.loads(data)]
    assert len(init_calls) == 2
    assert copies[0]._reader is copies[1]._reader
    assert copies[0].num_images == copies[1].num_images == 1


def test_open_reader_cache_holds_two_paths(tmp_path, init_calls):
    data = {
        n: pickle.dumps(reg.BioformatsMetadata(_ome_tiff(tmp_path / f"{n}.ome.tif")))
        for n in "abc"
    }
    for n in "abac":
        pickle.loads(data[n])
    # "a" was used again before "c" arrived, so "b" is the one evicted.
    assert [pathlib.Path(p).stem for p in reg._open_readers] == ["a.ome", "c.ome"]


def test_worker_caching_reader_keeps_recent_tiles():
    parent = reg.CachingReader(CountingReader(), channel=0)
    worker = pickle.loads(pickle.dumps(parent))
    for i in range(40):
        worker.read(i, 0)
    assert list(worker._cache) == list(range(8, 40))
    assert worker.read(39, 0)[0, 0] == 39 and worker.reader.reads == 40
    # Recency, not insertion: re-reading 8 makes 9 the oldest.
    worker.read(8, 0)
    worker.read(40, 0)
    assert 8 in worker._cache and 9 not in worker._cache
    assert worker.reader.reads == 41
    worker.read(5, 1)  # other channels pass through uncached
    assert 5 not in worker._cache and worker.reader.reads == 42
    # The parent's cache stays unbounded.
    for i in range(40):
        parent.read(i, 0)
    assert len(parent._cache) == 40
