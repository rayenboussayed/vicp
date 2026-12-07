"""Render queue: batch render management (OpenMontage export #96)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RenderTask:
    id: str
    timeline_path: str
    output_path: str
    start_f: int = 0
    end_f: int | None = None
    profile: str = "youtube_1080p"
    status: str = "pending"  # pending | running | done | failed
    error: str = ""


@dataclass
class RenderQueue:
    tasks: list[RenderTask] = field(default_factory=list)

    def add(self, task: RenderTask) -> None:
        self.tasks.append(task)

    def pending(self) -> list[RenderTask]:
        return [t for t in self.tasks if t.status == "pending"]

    def running(self) -> list[RenderTask]:
        return [t for t in self.tasks if t.status == "running"]

    def done(self) -> list[RenderTask]:
        return [t for t in self.tasks if t.status == "done"]

    def failed(self) -> list[RenderTask]:
        return [t for t in self.tasks if t.status == "failed"]

    def mark(self, task_id: str, status: str, error: str = "") -> None:
        for t in self.tasks:
            if t.id == task_id:
                t.status = status
                t.error = error

    def summary(self) -> dict[str, Any]:
        return {
            "total": len(self.tasks),
            "pending": len(self.pending()),
            "running": len(self.running()),
            "done": len(self.done()),
            "failed": len(self.failed()),
        }


def plan_queue(jobs: list[dict[str, Any]]) -> RenderQueue:
    """Build a RenderQueue from a list of job dicts."""
    queue = RenderQueue()
    for i, j in enumerate(jobs):
        queue.add(
            RenderTask(
                id=str(j.get("id", f"job_{i}")),
                timeline_path=str(j.get("timeline_path", "")),
                output_path=str(j.get("output_path", "")),
                start_f=int(j.get("start_f", 0)),
                end_f=j.get("end_f"),
                profile=str(j.get("profile", "youtube_1080p")),
            )
        )
    return queue
