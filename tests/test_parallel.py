"""TilePool tests. Pool tests chdir to tmp_path so the pool's temp dir stays out of the repo."""

import concurrent.futures.process
import os
import pickle
import time

import pytest

from ashlar import parallel
from ashlar.parallel import TilePool
from synthetic import (
    blas_threads,
    PidRecorder,
    die_on_two,
    fail_on_three,
    identity,
    sleep_unless_zero,
    square_plus,
)


def test_inline_and_parallel_agree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with TilePool(1) as serial, TilePool(3) as pool:
        inline = list(serial.imap(square_plus, 3, range(50)))
        parallel = list(pool.imap(square_plus, 3, range(50)))
    assert inline == parallel == [i * i + 3 for i in range(50)]


def test_context_unpickled_once_per_worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "pids.txt"
    with TilePool(2) as pool:
        assert list(pool.imap(identity, PidRecorder(log), range(100))) == list(range(100))
    assert len(log.read_text().split()) <= 2


def test_worker_keeps_one_context(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel, "_contexts", type(parallel._contexts)())
    for i in range(3):
        path = tmp_path / f"context-{i}.pkl"
        path.write_bytes(pickle.dumps(i))
        assert parallel._load_context(str(path)) == i
    assert list(parallel._contexts) == [str(path)]


def test_bounded_in_flight(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pulled = []

    def items():
        for i in range(100):
            pulled.append(i)
            yield i

    with TilePool(2, max_in_flight=4) as pool:
        results = pool.imap(identity, None, items())
        assert next(results) == 0
        assert len(pulled) <= 5
        assert list(results) == list(range(1, 100))


@pytest.mark.parametrize("jobs", [1, 2])
def test_error_names_item(tmp_path, monkeypatch, capsys, jobs):
    monkeypatch.chdir(tmp_path)
    with TilePool(jobs) as pool:
        with pytest.raises(ValueError, match="bad item 3"):
            list(pool.imap(fail_on_three, None, range(10)))
    assert "ashlar: parallel task failed on item 3" in capsys.readouterr().err


def test_worker_death_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    start = time.monotonic()
    with TilePool(2) as pool:
        with pytest.raises(concurrent.futures.process.BrokenProcessPool):
            list(pool.imap(die_on_two, None, range(10)))
    assert time.monotonic() - start < 60


def test_exit_terminates_workers_and_cleans(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    start = time.monotonic()
    with pytest.raises(RuntimeError):
        with TilePool(2) as pool:
            results = pool.imap(sleep_unless_zero, None, range(4))
            assert next(results) == 0
            # Both workers are now busy with 60 s tasks.
            workers = pool._workers()
            tmpdir = pool.tmpdir
            raise RuntimeError("escape")
    assert time.monotonic() - start < 30
    assert workers and not any(w.is_alive() for w in workers)
    assert not os.path.exists(tmpdir)


def test_pool_pickles_as_serial():
    assert pickle.loads(pickle.dumps(TilePool(4))).jobs == 1


def test_workers_use_one_blas_thread(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with TilePool(2) as pool:
        assert all(t == {1} for t in pool.imap(blas_threads, None, range(4)))
