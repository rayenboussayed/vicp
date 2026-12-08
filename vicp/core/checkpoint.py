"""Resumable stage checkpoint system (OpenMontage #19).

A :class:`Checkpoint` records the state of a single pipeline stage so a run
can be resumed after a failure or a human approval gate.  :class:`CheckpointStore`
persists checkpoints as JSON (one file, one checkpoint per stage).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class CheckpointStatus(StrEnum):
    """Lifecycle status of a checkpointed stage."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    AWAITING_HUMAN = "awaiting_human"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Checkpoint:
    """State snapshot for a single pipeline stage."""

    stage: str
    status: CheckpointStatus = CheckpointStatus.PENDING
    data: dict[str, Any] = field(default_factory=dict)
    approved: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


def _from_dict(raw: dict[str, Any]) -> Checkpoint:
    status_raw = raw.get("status", CheckpointStatus.PENDING)
    try:
        status = CheckpointStatus(status_raw)
    except (ValueError, TypeError):
        status = CheckpointStatus.PENDING
    data_raw = raw.get("data", {})
    data = data_raw if isinstance(data_raw, dict) else {}
    return Checkpoint(
        stage=str(raw.get("stage", "")),
        status=status,
        data=dict(data),
        approved=bool(raw.get("approved", False)),
        created_at=float(raw.get("created_at", time.time())),
        updated_at=float(raw.get("updated_at", time.time())),
    )


class CheckpointStore:
    """JSON-backed store of :class:`Checkpoint` instances (one per stage)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists() and self.path.is_dir():
            self.path = self.path / "checkpoints.json"
        elif not self.path.suffix:
            self.path.mkdir(parents=True, exist_ok=True)
            self.path = self.path / "checkpoints.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _read(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if isinstance(raw, list):
            return [d for d in raw if isinstance(d, dict)]
        if isinstance(raw, dict):
            if isinstance(raw.get("checkpoints"), list):
                return [d for d in raw["checkpoints"] if isinstance(d, dict)]
            return [d for d in raw.values() if isinstance(d, dict)]
        return []

    def _write(self, items: list[dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def save(self, cp: Checkpoint) -> Checkpoint:
        items = self._read()
        payload = asdict(cp)
        for i, item in enumerate(items):
            if item.get("stage") == cp.stage:
                items[i] = payload
                self._write(items)
                return cp
        items.append(payload)
        self._write(items)
        return cp

    def load(self, stage: str) -> Checkpoint | None:
        for item in self._read():
            if item.get("stage") == stage:
                return _from_dict(item)
        return None

    def list(self) -> list[Checkpoint]:
        return [_from_dict(item) for item in self._read()]

    def delete(self, stage: str) -> bool:
        items = self._read()
        new_items = [item for item in items if item.get("stage") != stage]
        if len(new_items) == len(items):
            return False
        self._write(new_items)
        return True

    def clear(self) -> None:
        self._write([])


def can_complete(cp: Checkpoint, *, human_gate: bool) -> bool:
    """Return ``False`` when *cp* is gated and not yet approved."""
    return not (human_gate and not cp.approved)
