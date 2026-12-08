"""Batch render plan and executor (OpenMontage clip factory #6)."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_FPS = 30.0
_REQUIRED_FIELDS = ("id", "timeline_path", "output_path")


@dataclass
class RenderJob:
    """One render job in a batch."""

    id: str
    timeline_path: str
    output_path: str
    start_f: int = 0
    end_f: int = 0
    profile: str = "default"


@dataclass
class BatchPlan:
    """A validated batch render plan."""

    jobs: list[RenderJob] = field(default_factory=list)
    total_frames: int = 0
    estimated_seconds: float = 0.0


@dataclass
class BatchResult:
    """Outcome of one executed render job."""

    job_id: str
    ok: bool
    output: str = ""
    error: str = ""
    frames: int = 0
    elapsed_s: float = 0.0


def validate_jobs(jobs: list[dict[str, object]]) -> list[str]:
    """Return a list of validation errors for ``jobs`` (empty means valid)."""
    errors: list[str] = []
    raw_jobs: object = jobs
    if not isinstance(raw_jobs, list):
        return ["jobs must be a list"]
    seen_ids: set[str] = set()
    for index, item in enumerate(raw_jobs):
        if not isinstance(item, dict):
            errors.append(f"job[{index}]: must be a dict")
            continue
        job: dict[str, object] = item
        for field_name in _REQUIRED_FIELDS:
            value = job.get(field_name)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"job[{index}]: missing required field {field_name!r}")
        job_id = job.get("id")
        if isinstance(job_id, str) and job_id.strip():
            if job_id in seen_ids:
                errors.append(f"job[{index}]: duplicate id {job_id!r}")
            seen_ids.add(job_id)
        start_f = job.get("start_f", 0)
        end_f = job.get("end_f", 0)
        if isinstance(start_f, bool) or not isinstance(start_f, (int, float)):
            errors.append(f"job[{index}]: start_f must be a number")
        if isinstance(end_f, bool) or not isinstance(end_f, (int, float)):
            errors.append(f"job[{index}]: end_f must be a number")
        if (
            isinstance(start_f, (int, float))
            and not isinstance(start_f, bool)
            and isinstance(end_f, (int, float))
            and not isinstance(end_f, bool)
        ):
            if start_f < 0 or end_f < 0:
                errors.append(f"job[{index}]: frame bounds must be non-negative")
            if end_f < start_f:
                errors.append(f"job[{index}]: end_f must be >= start_f")
    return errors


def plan_batch(jobs: list[dict[str, object]]) -> BatchPlan:
    """Validate ``jobs`` and build a :class:`BatchPlan`."""
    errors = validate_jobs(jobs)
    if errors:
        raise ValueError("; ".join(errors))
    render_jobs: list[RenderJob] = []
    total_frames = 0
    for raw_job in jobs:
        job: dict[str, object] = raw_job
        start_raw = job.get("start_f", 0)
        end_raw = job.get("end_f", 0)
        start_f = int(start_raw) if isinstance(start_raw, (int, float)) and not isinstance(start_raw, bool) else 0
        end_f = int(end_raw) if isinstance(end_raw, (int, float)) and not isinstance(end_raw, bool) else 0
        render_job = RenderJob(
            id=str(job["id"]).strip(),
            timeline_path=str(job["timeline_path"]).strip(),
            output_path=str(job["output_path"]).strip(),
            start_f=start_f,
            end_f=end_f,
            profile=str(job.get("profile", "default")),
        )
        render_jobs.append(render_job)
        total_frames += int(render_job.end_f - render_job.start_f)
    return BatchPlan(
        jobs=render_jobs,
        total_frames=total_frames,
        estimated_seconds=total_frames / _DEFAULT_FPS,
    )


def partition(jobs: list[dict[str, object]], workers: int) -> list[list[dict[str, object]]]:
    """Split ``jobs`` into ``workers`` buckets round-robin."""
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    buckets: list[list[dict[str, object]]] = [[] for _ in range(workers)]
    for index, job in enumerate(jobs):
        buckets[index % workers].append(job)
    return buckets


def _run_job(
    job: RenderJob,
    render_fn: Callable[[RenderJob], Any],
    retries: int,
    on_progress: Callable[[BatchResult], None] | None,
) -> BatchResult:
    """Run one job, retrying on failure; never raises for a render error."""
    began = time.monotonic()
    ok = False
    output = ""
    error = ""
    frames = 0
    for _ in range(retries + 1):
        try:
            value = render_fn(job)
        except Exception as exc:  # one failed job must not take the batch down
            error = str(exc) or type(exc).__name__
            continue
        ok = True
        output = value if isinstance(value, str) else job.output_path
        error = ""
        frames = job.end_f - job.start_f
        break
    result = BatchResult(
        job_id=job.id,
        ok=ok,
        output=output,
        error=error,
        frames=frames,
        elapsed_s=time.monotonic() - began,
    )
    if on_progress is not None:
        on_progress(result)
    return result


def execute(
    plan: BatchPlan,
    render_fn: Callable[[RenderJob], Any],
    *,
    workers: int = 1,
    retries: int = 0,
    on_progress: Callable[[BatchResult], None] | None = None,
) -> list[BatchResult]:
    """Run every job in ``plan`` through ``render_fn``, retrying failures up to ``retries`` times.

    ``render_fn`` receives one :class:`RenderJob`; a string return value is recorded as the output path,
    anything else records the job's own ``output_path``. A job that raises is retried up to ``retries``
    more times and then becomes a failed :class:`BatchResult` instead of aborting the batch.
    ``on_progress`` is called once per completed job - from worker threads when ``workers > 1``.
    Results keep the plan's job order.
    """
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if isinstance(retries, bool) or retries < 0:
        raise ValueError("retries must be a non-negative integer")

    def run(job: RenderJob) -> BatchResult:
        return _run_job(job, render_fn, retries, on_progress)

    if workers == 1:
        return [run(job) for job in plan.jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, plan.jobs))


def resume(plan: BatchPlan, done: list[BatchResult]) -> BatchPlan:
    """The plan with every job that already has an ``ok`` result removed."""
    finished = {result.job_id for result in done if result.ok}
    jobs = [job for job in plan.jobs if job.id not in finished]
    total_frames = sum(job.end_f - job.start_f for job in jobs)
    return BatchPlan(jobs=jobs, total_frames=total_frames, estimated_seconds=total_frames / _DEFAULT_FPS)


def summarize(results: list[BatchResult]) -> dict[str, int | float]:
    """Totals for a batch run: job count, successes, failures, frames and elapsed seconds."""
    return {
        "total": len(results),
        "ok": sum(1 for result in results if result.ok),
        "failed": sum(1 for result in results if not result.ok),
        "frames": sum(result.frames for result in results),
        "elapsed": sum(result.elapsed_s for result in results),
    }
