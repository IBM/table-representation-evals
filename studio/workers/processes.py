"""Bounded spawned model processes, including their nested workers.

Only this small lifecycle adapter uses ProcessPoolExecutor's process handles:
Python 3.12 has no public terminate_workers API. Normal inference uses public
executor APIs; forced shutdown is tested separately from model behavior.
"""

from concurrent.futures import CancelledError, ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
import signal
import threading
import time
import weakref

_POOLS = weakref.WeakSet()
_STATE_LOCK = threading.RLock()
_STOPPING = False


def ensure_running():
    with _STATE_LOCK:
        if _STOPPING:
            raise RuntimeError("The local model workers are shutting down.")


def allow_workers():
    global _STOPPING
    with _STATE_LOCK:
        _STOPPING = False


def _initialize_worker(isolate_group, initializer):
    # A top-level model process owns a process group. Nested encoder/predictor
    # children stay in that group so forced shutdown cannot orphan them.
    if isolate_group and os.name == "posix":
        os.setsid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if initializer:
        initializer()


def _terminate(pool, group_ids=(), processes=None):
    if processes is None:
        processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    # Remember the groups we created, independently of leader liveness. A
    # crashed prediction leader can leave its nested encoder alive in the group.
    stopped_groups = set()
    for group_id in group_ids:
        try:
            # Forced shutdown discards this model call. Stop the whole group in
            # one signal so a dead leader cannot orphan a child between passes.
            os.killpg(group_id, signal.SIGKILL)
            stopped_groups.add(group_id)
        except ProcessLookupError:
            pass
    for process in processes:
        if not process.is_alive():
            continue
        try:
            if process.pid not in stopped_groups:
                process.terminate()
        except ProcessLookupError:
            pass
    # setsid may have run between the first group signal and the per-process
    # fallback. Check these not-yet-signalled groups even if the leader died.
    for group_id in set(group_ids) - stopped_groups:
        try:
            os.killpg(group_id, signal.SIGKILL)
            stopped_groups.add(group_id)
        except ProcessLookupError:
            pass
    for process in processes:
        process.join(timeout=2)
        if process.is_alive():
            try:
                if process.pid in group_ids:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        process.kill()
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.join(timeout=2)


class ModelPool:
    def __init__(self, initializer=None):
        self._pool = None
        self._lock = threading.RLock()
        self._initializer = initializer
        self._isolate_groups = os.name == "posix" and multiprocessing.parent_process() is None
        self._groups = {}
        self._pending = {}
        with _STATE_LOCK:
            _POOLS.add(self)

    def call(self, function, *args, timeout=1800):
        pool = None
        future = None
        try:
            with self._lock:
                ensure_running()
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(
                        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                        initializer=_initialize_worker,
                        initargs=(self._isolate_groups, self._initializer),
                    )
                pool = self._pool
                future = pool.submit(function, *args)
                self._pending.setdefault(pool, set()).add(future)
                if self._isolate_groups:
                    self._groups.setdefault(pool, set()).update(process.pid for process in pool._processes.values())
            return future.result(timeout=timeout)
        except (CancelledError, TimeoutError, BrokenProcessPool) as exc:
            with self._lock:
                if pool is not None and self._pool is pool:
                    self._pool = None
                    _terminate(pool, self._groups.pop(pool, ()))
            if isinstance(exc, CancelledError):
                raise RuntimeError("Model call was cancelled during worker shutdown.") from exc
            message = "exceeded its execution deadline" if isinstance(exc, TimeoutError) else "exited unexpectedly"
            raise RuntimeError(f"Model worker {message}; its process group was stopped. A later run can start a fresh worker.") from exc
        finally:
            with self._lock:
                pending = self._pending.get(pool)
                if pending is not None:
                    pending.discard(future)
                    if not pending:
                        self._pending.pop(pool, None)

    def shutdown(self, wait=False, cancel_futures=True, grace_seconds=5):
        with self._lock:
            pool, self._pool = self._pool, None
            if pool is not None:
                groups = self._groups.pop(pool, ())
                if wait:
                    pool.shutdown(wait=True, cancel_futures=cancel_futures)
                elif all(future.done() for future in self._pending.get(pool, ())):
                    # Idle children can release Torch/multiprocessing semaphores
                    # and run nested-pool finalizers. Still bound the wait so a
                    # broken library finalizer cannot hold the server open.
                    processes = list((getattr(pool, "_processes", None) or {}).values())
                    pool.shutdown(wait=False, cancel_futures=cancel_futures)
                    deadline = time.monotonic() + grace_seconds
                    for process in processes:
                        process.join(timeout=max(0, deadline - time.monotonic()))
                    if any(process.is_alive() for process in processes):
                        _terminate(pool, groups, processes)
                else:
                    _terminate(pool, groups)


def stop_all_workers():
    global _STOPPING
    with _STATE_LOCK:
        _STOPPING = True
        pools = list(_POOLS)
    deadline = time.monotonic() + 8
    for pool in pools:
        pool.shutdown(grace_seconds=max(0, deadline - time.monotonic()))
    # Importing this facade does not load the structural model or its runtime.
    from workers.structural import shutdown_structural_worker
    shutdown_structural_worker()
