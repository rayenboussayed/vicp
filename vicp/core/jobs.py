"""Job queues with live-adjustable concurrency, and a cache that reuses loaded models.

Heavy work (renders, TTS, STT, Blender, sandboxed code) never runs inline in a tool call. It is submitted to
a named pool; the pool admits at most N jobs at once (N=1 by default for every model-backed pool, so models
run sequentially) and the rest wait in FIFO order. The operator can raise or lower N from the dashboard
while jobs are queued. Models are kept in :class:`ModelCache`, which hands the same instance to the next job
instead of loading a new one, and creates at most N instances when N jobs do run together.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, TypeVar

from .config import PoolName, RuntimeConfig
from .db import Job, JobStatus, JsonValue, Store

T = TypeVar("T")


def _clamp01(fraction: float) -> float:
    """Clamp a progress fraction to [0, 1] and quantize it so the DB is not written per frame."""
    return round(min(max(fraction, 0.0), 1.0), 4)


class JobCancelledError(Exception):
    """Raised inside a job when its cancellation was requested."""


class Limiter:
    """An asyncio semaphore whose size can change while tasks wait on it.

    ``limit`` is the admission cap, ``active`` the holders inside the
    ``async with`` block, ``waiting`` the tasks parked in ``wait_for``.
    Lowering the limit below ``active`` only slows admission (running jobs
    keep their slots); raising it wakes all waiters via ``notify_all``.
    """

    def __init__(self, limit: int = 1) -> None:
        self.limit, self.active, self.waiting = limit, 0, 0
        self._cond = asyncio.Condition()

    async def __aenter__(self) -> None:
        async with self._cond:
            self.waiting += 1
            try:
                # Re-checked after every notify: spurious wakeups and
                # concurrent set_limit() calls cannot over-admit.
                await self._cond.wait_for(lambda: self.active < self.limit)
            finally:
                self.waiting -= 1
            self.active += 1

    async def __aexit__(
        self, _exc_type: type[BaseException] | None, _exc: BaseException | None, _tb: TracebackType | None
    ) -> None:
        """Release the limiter slot (exit args unused, kept for async context protocol)."""
        async with self._cond:
            self.active -= 1
            self._cond.notify_all()

    async def set_limit(self, limit: int) -> None:
        async with self._cond:
            self.limit = limit
            self._cond.notify_all()


@dataclass
class JobContext:
    """Handed to every job function: report progress, honour cancellation.

    ``progress`` has the same ``(fraction, message)`` shape as the
    ``Progress = Callable[[float, str], None]`` alias used by render paths;
    the alias documents intent while this method additionally throttles DB
    writes and checks cancellation first.
    """

    job_id: str
    store: Store
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _last_report: float = 0.0

    def progress(self, fraction: float, message: str = "") -> None:
        self.check_cancelled()
        now = time.monotonic()
        # Throttle DB writes to ~4 Hz; the final report (fraction >= 1) always lands.
        if now - self._last_report >= 0.25 or fraction >= 1:
            self._last_report = now
            self.store.update_job(self.job_id, progress=_clamp01(fraction), message=message)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelledError


JobFn = Callable[[JobContext], dict[str, JsonValue]]


class JobManager:
    def __init__(self, store: Store) -> None:
        self.store = store
        self.limiters = {pool: Limiter() for pool in PoolName}
        self._running: dict[str, tuple[asyncio.Task[None], threading.Event]] = {}

    async def apply(self, runtime: RuntimeConfig) -> None:
        for pool, limit in runtime.concurrency.items():
            await self.limiters[pool].set_limit(limit)

    def recover(self) -> int:
        return self.store.fail_unfinished_jobs("interrupted: the server stopped before the job finished")

    def submit(
        self, pool: PoolName, kind: str, params: dict[str, JsonValue], fn: JobFn, session_id: str | None = None
    ) -> Job:
        job = self.store.create_job(session_id, pool, kind, params)
        cancel = threading.Event()
        task = asyncio.get_running_loop().create_task(self._run(job.id, pool, fn, cancel))
        self._running[job.id] = (task, cancel)
        task.add_done_callback(lambda _t: self._running.pop(job.id, None))
        return job

    async def _run(self, job_id: str, pool: PoolName, fn: JobFn, cancel: threading.Event) -> None:
        async with self.limiters[pool]:
            if cancel.is_set():
                # Cancelled while queued: leave the QUEUED row for cancel() to finalize.
                return
            self.store.update_job(job_id, status=JobStatus.RUNNING, started_at=time.time())
            ctx = JobContext(job_id, self.store, cancel)
            try:
                result = await asyncio.to_thread(fn, ctx)
            except JobCancelledError:
                self.store.update_job(job_id, status=JobStatus.CANCELLED, finished_at=time.time())
            except Exception as exc:  # a job failure is data for the caller, never a server crash
                self.store.update_job(
                    job_id, status=JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}", finished_at=time.time()
                )
            else:
                self.store.update_job(
                    job_id, status=JobStatus.DONE, progress=1.0, result=result, finished_at=time.time()
                )

    def cancel(self, job_id: str) -> Job:
        job = self.store.get_job(job_id)
        entry = self._running.get(job_id)
        if entry is not None:
            # Signal the worker thread (or the queued waiter) to stop; the
            # QUEUED row is finalized here, a RUNNING row by _run's except path.
            _, cancel_event = entry
            cancel_event.set()
            if job.status is JobStatus.QUEUED:
                self.store.update_job(job_id, status=JobStatus.CANCELLED, finished_at=time.time())
        return self.store.get_job(job_id)

    async def shutdown(self) -> None:
        for bg_task, cancel_event in list(self._running.values()):
            cancel_event.set()
            bg_task.cancel()
        await asyncio.gather(*(task for task, _ in list(self._running.values())), return_exceptions=True)

    def stats(self) -> dict[str, dict[str, int]]:
        return {
            pool.value: {"limit": limiter.limit, "active": limiter.active, "waiting": limiter.waiting}
            for pool, limiter in self.limiters.items()
        }


class ModelCache:
    """Reuses loaded model instances across jobs; never holds more than ``limit`` instances per key.

    ``_idle`` holds reusable instances per model key, ``_count`` the total
    live instances (idle + leased). ``lease`` waits for an idle instance or
    spare capacity, builds outside the lock (slow), and returns the instance
    to ``_idle`` unless concurrency was lowered while it was out.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._idle: defaultdict[str, list[Any]] = defaultdict(list)
        self._count: defaultdict[str, int] = defaultdict(int)

    @contextmanager
    def lease(self, key: str, factory: Callable[[], T], limit: int) -> Iterator[T]:
        # Wait for an idle instance or spare capacity; the predicate is
        # re-checked after every notify, so shrink/notify races cannot over-make.
        with self._cond:
            self._cond.wait_for(lambda: bool(self._idle[key]) or self._count[key] < limit)
            instance = self._idle[key].pop() if self._idle[key] else None
            if instance is None:
                self._count[key] += 1
        if instance is None:
            try:
                instance = factory()
            except BaseException:
                with self._cond:
                    self._count[key] -= 1
                    self._cond.notify_all()
                raise
        try:
            yield instance
        finally:
            with self._cond:
                if self._count[key] > limit:  # concurrency was lowered: drop the surplus instance
                    self._count[key] -= 1
                else:
                    self._idle[key].append(instance)
                self._cond.notify_all()

    def loaded(self) -> dict[str, int]:
        with self._cond:
            return {key: count for key, count in self._count.items() if count}

    def clear(self) -> int:
        """Unload idle models (frees RAM/VRAM). Models in use stay until their job ends."""
        with self._cond:
            dropped = 0
            for key, idle in self._idle.items():
                dropped += len(idle)
                self._count[key] -= len(idle)
                idle.clear()
            self._cond.notify_all()
            return dropped
