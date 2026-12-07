"""Batch render plan (OpenMontage clip factory #6)."""

from __future__ import annotations

from dataclasses import dataclass, field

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
