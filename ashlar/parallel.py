"""Ordered process pool for per-tile work; the parent keeps order-dependent steps."""

import collections
import concurrent.futures
import concurrent.futures.process
import contextlib
import itertools
import multiprocessing
import os
import pickle
import shutil
import signal
import sys
import tempfile
import threading
import time

# Worker side: the last unpickled context only; each imap call uses a new path.
_contexts = collections.OrderedDict()
_CONTEXT_CACHE_SIZE = 1
# Every worker unpickles each context; log the big ones (mosaics carry dfp/ffp profiles).
_LOG_CONTEXT_MB = 50


def _load_context(path):
    if path in _contexts:
        _contexts.move_to_end(path)
    else:
        with open(path, "rb") as f:
            _contexts[path] = pickle.load(f)
        while len(_contexts) > _CONTEXT_CACHE_SIZE:
            _contexts.popitem(last=False)
    return _contexts[path]


def _run(ctx_path, fn, item):
    return fn(_load_context(ctx_path), item)


def _exit_with_parent():
    multiprocessing.parent_process().join()
    os._exit(1)


def _init_worker():
    # An OOM-killed parent leaves workers blocked forever, holding stdout open for `| tee`.
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    # One BLAS thread per worker; N workers x all-core BLAS pools are oversubscribed.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"  # libraries loaded later
    import threadpoolctl
    threadpoolctl.threadpool_limits(1)  # libraries already loaded


def _report_failure(fn, item):
    print(f"ashlar: parallel task {fn.__name__} failed on item {item!r}", file=sys.stderr)


def _signal_exit_code(exitcodes):
    """128 + signal of a worker killed by a signal (137 for SIGKILL), else None."""
    # The executor sends SIGTERM to the survivors itself, so SIGTERM is not a cause.
    signals = [-c for c in exitcodes if c is not None and c < 0 and -c != signal.SIGTERM]
    return 128 + signals[0] if signals else None


def _make_tmpdir():
    cwd = os.getcwd()
    try:
        return tempfile.mkdtemp(prefix="ashlar-pool-", dir=cwd)
    except PermissionError as e:
        raise PermissionError(
            f"ashlar: --jobs > 1 keeps worker files in the working directory, but {cwd}"
            " is not writable; run from a writable directory"
        ) from e


class TilePool:
    """Runs fn(context, item) over items, inline (jobs <= 1) or in spawned workers.

    Results come back in item order. Use as a context manager so workers and
    temp files are removed even when an exception escapes.
    """

    def __init__(self, jobs=1, max_in_flight=None):
        self.jobs = max(1, int(jobs))
        self.max_in_flight = max_in_flight or 4 * self.jobs
        self.tmpdir = None
        self._executor = None
        self._n_contexts = 0

    def __reduce__(self):
        # Objects that carry a pool reach workers with a serial one.
        return (TilePool, (1,))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def imap(self, fn, context, items):
        if self.jobs <= 1:
            return self._imap_inline(fn, context, items)
        if self._executor is None:
            self.tmpdir = _make_tmpdir()
            # A JVM does not survive fork, so workers must be spawned.
            self._executor = concurrent.futures.ProcessPoolExecutor(
                self.jobs, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
            )
        # A fresh name per call, since workers cache contexts by path.
        self._n_contexts += 1
        ctx_path = os.path.join(self.tmpdir, f"context-{self._n_contexts}.pkl")
        t0 = time.perf_counter()
        with open(ctx_path, "wb") as f:
            pickle.dump(context, f, protocol=pickle.HIGHEST_PROTOCOL)
        mb = os.path.getsize(ctx_path) / 2**20
        if mb > _LOG_CONTEXT_MB:
            print(
                f"ashlar: parallel context for {fn.__name__}: {mb:.0f} MB pickled in"
                f" {time.perf_counter() - t0:.1f} s",
                file=sys.stderr,
            )
        return self._imap_pool(fn, ctx_path, items)

    def _imap_inline(self, fn, context, items):
        for item in items:
            try:
                result = fn(context, item)
            except Exception:
                _report_failure(fn, item)
                raise
            yield result

    def _imap_pool(self, fn, ctx_path, items):
        items = iter(items)
        pending = collections.deque()

        def submit(item):
            pending.append((item, self._executor.submit(_run, ctx_path, fn, item)))

        try:
            for item in itertools.islice(items, self.max_in_flight):
                submit(item)
            while pending:
                item, future = pending.popleft()
                try:
                    result = future.result()
                except concurrent.futures.process.BrokenProcessPool:
                    print(
                        "ashlar: a parallel worker died (killed, out of memory or crashed)"
                        f" during {fn.__name__}; item {item!r} was pending",
                        file=sys.stderr,
                    )
                    exitcodes = self._exitcodes()
                    print(f"ashlar: parallel worker exit codes: {exitcodes}", file=sys.stderr)
                    code = _signal_exit_code(exitcodes)
                    # Exit 128 + signal, as a shell would, so the pipeline retries OOM kills.
                    if code is not None:
                        raise SystemExit(code)
                    raise
                except Exception:
                    _report_failure(fn, item)
                    raise
                for next_item in itertools.islice(items, 1):
                    submit(next_item)
                yield result
        finally:
            for _, future in pending:
                future.cancel()
            with contextlib.suppress(FileNotFoundError):
                os.remove(ctx_path)

    def _workers(self):
        if self._executor is None or not self._executor._processes:
            return []
        return list(self._executor._processes.values())

    def _exitcodes(self, timeout=5):
        # A dead worker's pipe closes a moment before it can be reaped; the executor stops the rest.
        deadline = time.monotonic() + timeout
        workers = self._workers()
        for w in workers:
            w.join(max(0, deadline - time.monotonic()))
        return [w.exitcode for w in workers]

    def close(self):
        """Cancel pending work, stop the workers and delete the temp dir."""
        if self._executor is not None:
            workers = self._workers()
            self._executor.shutdown(wait=False, cancel_futures=True)
            for w in workers:
                w.terminate()
            for w in workers:
                w.join(10)
                if w.is_alive():
                    w.kill()
                    w.join()
            self._executor = None
        if self.tmpdir is not None:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
            self.tmpdir = None
