"""Checkpoint state (JSON) with approval gates and archived superseded checkpoints."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_log = logging.getLogger("vicp.pipelines.checkpoint")


@dataclass
class Checkpoint:
    stage: str
    status: str = "pending"  # pending | running | awaiting_approval | completed | failed
    approved: bool = False
    approved_by: str | None = None
    approved_at: float | None = None
    data: dict[str, Any] = field(default_factory=dict)
    decision_log: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    timestamp: float = field(default_factory=time.time)


class CheckpointStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._archive = self.root / "archive"
        self._archive.mkdir(parents=True, exist_ok=True)

    def _path(self, stage: str) -> Path:
        return self.root / f"{stage}.json"

    def save(self, cp: Checkpoint) -> Path:
        # archive any prior checkpoint for this stage
        p = self._path(cp.stage)
        if p.exists():
            stamp = int(time.time() * 1000)
            p.rename(self._archive / f"{cp.stage}.{stamp}.json")
        p.write_text(json.dumps(asdict(cp), indent=2, default=str), encoding="utf-8")
        _log.info("checkpoint_saved stage=%s status=%s", cp.stage, cp.status)
        return p

    def load(self, stage: str) -> Checkpoint | None:
        p = self._path(stage)
        if not p.exists():
            return None
        raw = json.loads(p.read_text(encoding="utf-8"))
        return Checkpoint(**raw)

    def approve(self, stage: str, by: str = "user") -> Checkpoint | None:
        cp = self.load(stage)
        if cp is None:
            return None
        cp.approved = True
        cp.approved_by = by
        cp.approved_at = time.time()
        cp.status = "completed"
        self.save(cp)
        return cp

    def list_stages(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))
