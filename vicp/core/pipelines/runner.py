"""Stage execution runner for a pipeline manifest with gates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.manifest import PipelineManifest


@dataclass
class StageResult:
    stage: str
    ok: bool
    message: str = ""
    data: dict[str, Any] | None = None


class PipelineRunner:
    def __init__(self, manifest: PipelineManifest, store: CheckpointStore) -> None:
        self.manifest = manifest
        self.store = store

    def run(
        self,
        handlers: dict[str, Callable[[Checkpoint], StageResult]],
        *,
        stop_on_gate: bool = True,
    ) -> list[StageResult]:
        results: list[StageResult] = []
        for stage in self.manifest.stages:
            cp = self.store.load(stage.name) or Checkpoint(stage=stage.name)
            handler = handlers.get(stage.name)
            if handler is None:
                results.append(StageResult(stage=stage.name, ok=False, message="no handler"))
                break
            cp.status = "running"
            self.store.save(cp)
            try:
                res = handler(cp)
            except Exception as exc:
                cp.status = "failed"
                self.store.save(cp)
                results.append(StageResult(stage=stage.name, ok=False, message=str(exc)))
                break
            cp.status = "completed" if res.ok else "failed"
            cp.data = res.data or {}
            self.store.save(cp)
            results.append(res)
            if stage.human_gate and stop_on_gate and not cp.approved:
                # pause for approval
                cp.status = "awaiting_approval"
                self.store.save(cp)
                break
            if not res.ok:
                break
        return results
