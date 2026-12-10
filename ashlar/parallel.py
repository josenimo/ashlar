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
import sys
import tempfile
import threading

# Worker side: the last unpickled context only; each imap call uses a new path.
_contexts = collections.OrderedDict()
_CONTEXT_CACHE_SIZE = 1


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


def _report_failure(item):
    print(f"ashlar: parallel task failed on item {item!r}", file=sys.stderr)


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
            # A JVM does not survive fork, so workers must be spawned.
            self._executor = concurrent.futures.ProcessPoolExecutor(
                self.jobs, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
            )
            self.tmpdir = tempfile.mkdtemp(prefix="ashlar-pool-", dir=os.getcwd())
        # A fresh name per call, since workers cache contexts by path.
        self._n_contexts += 1
        ctx_path = os.path.join(self.tmpdir, f"context-{self._n_contexts}.pkl")
        with open(ctx_path, "wb") as f:
            pickle.dump(context, f, protocol=pickle.HIGHEST_PROTOCOL)
        return self._imap_pool(fn, ctx_path, items)

    def _imap_inline(self, fn, context, items):
        for item in items:
            try:
                result = fn(context, item)
            except Exception:
                _report_failure(item)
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
                        "ashlar: a parallel worker died (killed, out of memory or crashed);"
                        f" item {item!r} was pending",
                        file=sys.stderr,
                    )
                    raise
                except Exception:
                    _report_failure(item)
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
