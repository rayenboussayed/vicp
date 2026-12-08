"""Tests for the batch render plan and executor."""

from __future__ import annotations

import threading

import pytest

from vicp.core.batch_render import (
    BatchPlan,
    BatchResult,
    RenderJob,
    execute,
    partition,
    plan_batch,
    resume,
    summarize,
    validate_jobs,
)


def _job(job_id: str, start_f: int = 0, end_f: int = 30) -> dict[str, object]:
    return {
        "id": job_id,
        "timeline_path": f"{job_id}.json",
        "output_path": f"{job_id}.mp4",
        "start_f": start_f,
        "end_f": end_f,
    }


def _plan(*job_ids: str) -> BatchPlan:
    return plan_batch([_job(job_id) for job_id in job_ids])


def _render_ok(job: RenderJob) -> str:
    return job.output_path


def test_plan_validate_and_partition() -> None:
    jobs = [_job("a", 0, 30), _job("b", 10, 40)]
    assert validate_jobs(jobs) == []
    assert validate_jobs([{"id": "x"}])  # missing required fields
    assert validate_jobs([_job("a"), _job("a")])  # duplicate id

    plan = plan_batch(jobs)
    assert isinstance(plan, BatchPlan)
    assert [job.id for job in plan.jobs] == ["a", "b"]
    assert all(isinstance(job, RenderJob) for job in plan.jobs)
    assert plan.total_frames == 60
    assert plan.estimated_seconds == 60 / 30.0

    with pytest.raises(ValueError):
        plan_batch([{"id": "z"}])

    buckets = partition(jobs, 2)
    assert [[job["id"] for job in bucket] for bucket in buckets] == [["a"], ["b"]]
    assert partition(jobs, 3)[2] == []
    with pytest.raises(ValueError, match="workers"):
        partition(jobs, 0)


def test_execute_runs_every_job_once() -> None:
    plan = _plan("a", "b", "c")
    calls: list[str] = []

    def render_fn(job: RenderJob) -> str:
        calls.append(job.id)
        return job.output_path

    results = execute(plan, render_fn)
    assert calls == ["a", "b", "c"]
    assert [result.job_id for result in results] == ["a", "b", "c"]
    assert all(result.ok for result in results)
    assert [result.output for result in results] == ["a.mp4", "b.mp4", "c.mp4"]
    assert [result.frames for result in results] == [30, 30, 30]
    assert all(result.error == "" for result in results)
    assert all(result.elapsed_s >= 0.0 for result in results)


def test_execute_non_string_return_records_job_output() -> None:
    plan = _plan("a")
    results = execute(plan, lambda job: 42)
    assert results[0].ok is True
    assert results[0].output == "a.mp4"


def test_execute_retries_failure_then_success() -> None:
    plan = _plan("a")
    calls = 0

    def render_fn(job: RenderJob) -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("transient")
        return job.output_path

    results = execute(plan, render_fn, retries=2)
    assert calls == 3
    assert len(results) == 1
    assert results[0].ok is True
    assert results[0].error == ""
    assert results[0].output == "a.mp4"


def test_execute_all_failed_results() -> None:
    plan = _plan("a", "b")
    attempts: dict[str, int] = {}

    def render_fn(job: RenderJob) -> str:
        attempts[job.id] = attempts.get(job.id, 0) + 1
        raise RuntimeError(f"boom {job.id}")

    results = execute(plan, render_fn, retries=1)
    assert attempts == {"a": 2, "b": 2}
    assert [result.ok for result in results] == [False, False]
    assert [result.error for result in results] == ["boom a", "boom b"]
    assert all(result.frames == 0 for result in results)


def test_execute_error_without_retries() -> None:
    plan = _plan("a")

    def render_fn(job: RenderJob) -> str:
        raise ValueError

    results = execute(plan, render_fn)
    assert results[0].ok is False
    assert results[0].error == "ValueError"


def test_execute_workers_runs_every_job_exactly_once() -> None:
    plan = _plan(*(f"job{i}" for i in range(6)))
    calls: list[str] = []
    lock = threading.Lock()

    def render_fn(job: RenderJob) -> str:
        with lock:
            calls.append(job.id)
        return job.output_path

    results = execute(plan, render_fn, workers=2)
    assert sorted(calls) == [f"job{i}" for i in range(6)]
    assert len(calls) == len(plan.jobs)
    assert [result.job_id for result in results] == [job.id for job in plan.jobs]
    assert all(result.ok for result in results)


def test_execute_calls_on_progress_per_job() -> None:
    plan = _plan("a", "b")
    seen: list[BatchResult] = []

    def render_fn(job: RenderJob) -> str:
        if job.id == "b":
            raise RuntimeError("nope")
        return job.output_path

    results = execute(plan, render_fn, on_progress=seen.append)
    assert [result.job_id for result in seen] == ["a", "b"]
    assert seen == results
    assert [result.ok for result in seen] == [True, False]


def test_execute_empty_plan() -> None:
    assert execute(BatchPlan(), _render_ok) == []
    assert execute(BatchPlan(), _render_ok, workers=2) == []


def test_resume_filters_completed() -> None:
    plan = plan_batch([_job("a", 0, 30), _job("b", 0, 20), _job("c", 0, 10)])
    done = [
        BatchResult(job_id="a", ok=True, output="a.mp4", frames=30, elapsed_s=1.0),
        BatchResult(job_id="b", ok=False, error="boom", elapsed_s=0.5),
    ]
    remaining = resume(plan, done)
    assert [job.id for job in remaining.jobs] == ["b", "c"]
    assert remaining.total_frames == 30
    assert remaining.estimated_seconds == 1.0
    assert resume(plan, []).jobs == plan.jobs


def test_summarize() -> None:
    results = [
        BatchResult(job_id="a", ok=True, output="a.mp4", frames=30, elapsed_s=1.5),
        BatchResult(job_id="b", ok=False, error="boom", elapsed_s=0.5),
        BatchResult(job_id="c", ok=True, output="c.mp4", frames=10, elapsed_s=2.0),
    ]
    assert summarize(results) == {"total": 3, "ok": 2, "failed": 1, "frames": 40, "elapsed": 4.0}
    assert summarize([]) == {"total": 0, "ok": 0, "failed": 0, "frames": 0, "elapsed": 0}


@pytest.mark.parametrize("workers", [0, -1])
def test_execute_rejects_bad_workers(workers: int) -> None:
    with pytest.raises(ValueError, match="workers"):
        execute(BatchPlan(), _render_ok, workers=workers)


def test_execute_rejects_negative_retries() -> None:
    with pytest.raises(ValueError, match="retries"):
        execute(BatchPlan(), _render_ok, retries=-1)
