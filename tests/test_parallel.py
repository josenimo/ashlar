"""TilePool tests. Pool tests chdir to tmp_path so the pool's temp dir stays out of the repo."""

import concurrent.futures.process
import os
import pickle
import signal
import subprocess
import sys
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
    kill_self_on_two,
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
    assert "ashlar: parallel task fail_on_three failed on item 3" in capsys.readouterr().err


def test_worker_death_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    start = time.monotonic()
    with TilePool(2) as pool:
        with pytest.raises(concurrent.futures.process.BrokenProcessPool):
            list(pool.imap(die_on_two, None, range(10)))
    assert time.monotonic() - start < 60


def test_worker_killed_exits_128_plus_signal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with TilePool(2) as pool:
        with pytest.raises(SystemExit) as exc:
            list(pool.imap(kill_self_on_two, None, range(10)))
    # 137 is in the pipeline's retry range (130-145); 1 is not.
    assert exc.value.code == 128 + signal.SIGKILL
    assert "ashlar: parallel worker exit codes:" in capsys.readouterr().err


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


ORPHAN_PARENT = """
import os, sys
sys.path.insert(0, {tests!r})
from ashlar.parallel import TilePool
from synthetic import identity
pool = TilePool(2)
list(pool.imap(identity, None, range(8)))
with open("pids.txt", "w") as f:
    f.write(" ".join(str(w.pid) for w in pool._workers()))
os._exit(1)  # as after an OOM kill: no finally, no atexit
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # An orphan nobody reaps (pytest as PID 1 in CI's container) lingers as a zombie: it has exited.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def test_workers_exit_when_parent_dies(tmp_path):
    tests = os.path.dirname(os.path.abspath(__file__))
    code = ORPHAN_PARENT.format(tests=tests)
    # Output to a file: orphans holding a pipe would block here, as they block `| tee`.
    with open(tmp_path / "out.txt", "w") as out:
        subprocess.run([sys.executable, "-c", code], cwd=tmp_path, stdout=out,
                       stderr=subprocess.STDOUT, timeout=60)
    pids = [int(p) for p in (tmp_path / "pids.txt").read_text().split()]
    assert len(pids) == 2
    deadline = time.monotonic() + 10
    while any(map(_alive, pids)) and time.monotonic() < deadline:
        time.sleep(0.1)
    survivors = [p for p in pids if _alive(p)]
    for p in survivors:
        os.kill(p, signal.SIGKILL)  # our own leftover workers only
    assert not survivors


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through chmod 555 (CI container)")
def test_unwritable_cwd_names_directory(tmp_path, monkeypatch):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    monkeypatch.chdir(ro)
    try:
        with TilePool(2) as pool:
            with pytest.raises(PermissionError, match="run from a writable directory") as exc:
                pool.imap(identity, None, range(2))
        assert str(ro) in str(exc.value)
    finally:
        ro.chmod(0o755)


def test_large_context_logged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parallel, "_LOG_CONTEXT_MB", 0)
    with TilePool(2) as pool:
        assert list(pool.imap(identity, b"x" * 2**20, range(2))) == [0, 1]
    assert "ashlar: parallel context for identity: 1 MB pickled in" in capsys.readouterr().err
