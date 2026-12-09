"""Resumable stage checkpoint system (OpenMontage #19).

A :class:`Checkpoint` records the state of a single pipeline stage so a run
can be resumed after a failure or a human approval gate.  :class:`CheckpointStore`
persists checkpoints as JSON (one current checkpoint per stage plus the history
of superseded ones), and :class:`CheckpointPolicy` decides which stages may
advance without a human.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

# Data keys with which a stage asks for a human look under the guided policy.
_REVIEW_REQUEST_KEYS = ("review", "requires_review", "review_required", "needs_review")


class CheckpointStatus(StrEnum):
    """Lifecycle status of a checkpointed stage."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    AWAITING_HUMAN = "awaiting_human"
    COMPLETED = "completed"
    FAILED = "failed"


class CheckpointPolicy(StrEnum):
    """How much a stage may advance without a human."""

    GUIDED = "guided"
    MANUAL_ALL = "manual_all"
    AUTO_NONCREATIVE = "auto_noncreative"


def stage_policy(stage: str, policy: CheckpointPolicy, *, creative: bool) -> str:
    """Return the :class:`CheckpointStatus` value *stage* must take under *policy*.

    ``MANUAL_ALL`` holds every stage at :attr:`CheckpointStatus.AWAITING_HUMAN`.
    ``AUTO_NONCREATIVE`` holds only creative stages and lets the others run,
    auto-approving them.  ``GUIDED`` also holds only creative stages, but it
    never auto-approves a stage: it is for interactive runs where the stage
    data can request review, and :meth:`CheckpointStore.advance` keeps such a
    stage at :attr:`CheckpointStatus.AWAITING_HUMAN` too.
    """
    if not stage:
        raise ValueError("stage must be a non-empty name")
    if policy is CheckpointPolicy.MANUAL_ALL or creative:
        return CheckpointStatus.AWAITING_HUMAN.value
    return CheckpointStatus.IN_PROGRESS.value


def _requests_review(data: Mapping[str, Any] | None) -> bool:
    """Return whether *data* asks for a human review of the stage."""
    return data is not None and any(bool(data.get(key)) for key in _REVIEW_REQUEST_KEYS)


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
    """JSON-backed store of :class:`Checkpoint` instances (one current per stage)."""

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

    def _read_all(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return the current checkpoint entries and the archive of superseded ones."""
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return [], []
        if isinstance(raw, list):
            return [d for d in raw if isinstance(d, dict)], []
        if isinstance(raw, dict):
            if isinstance(raw.get("checkpoints"), list):
                items = [d for d in raw["checkpoints"] if isinstance(d, dict)]
            else:
                items = [d for d in raw.values() if isinstance(d, dict)]
            history_raw = raw.get("history")
            history = [d for d in history_raw if isinstance(d, dict)] if isinstance(history_raw, list) else []
            return items, history
        return [], []

    @property
    def history_path(self) -> Path:
        """Append-only archive of superseded checkpoints (JSON lines next to the store)."""
        return self.path.parent / f"{self.path.name}.history.jsonl"

    def _read_history(self) -> list[dict[str, Any]]:
        """Legacy history embedded in the JSON plus the append-only JSONL archive."""
        history = list(self._read_all()[1])
        try:
            lines = self.history_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return history
        for line in lines:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                history.append(item)
        return history

    def _append_history(self, items: list[dict[str, Any]]) -> None:
        """Append archived checkpoints in O(1) per item instead of rewriting the whole archive."""
        if not items:
            return
        with self.history_path.open("a", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, default=str) + "\n")

    def _read(self) -> list[dict[str, Any]]:
        return self._read_all()[0]

    def _write_all(self, items: list[dict[str, Any]], history: list[dict[str, Any]]) -> None:
        payload = {"checkpoints": items, "history": history}
        self.path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    def _write(self, items: list[dict[str, Any]]) -> None:
        self._write_all(items, self._read_all()[1])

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

    def advance(
        self,
        stage: str,
        policy: CheckpointPolicy,
        creative: bool,
        data: dict[str, Any] | None = None,
    ) -> Checkpoint:
        """Write the status *policy* requires for *stage*, archiving its previous checkpoint.

        ``AUTO_NONCREATIVE`` auto-approves a non-creative stage; every other
        stage that may proceed is left unapproved.  Under ``GUIDED``, *data*
        asking for review keeps even a non-creative stage at
        :attr:`CheckpointStatus.AWAITING_HUMAN`.
        """
        held = stage_policy(stage, policy, creative=creative) == CheckpointStatus.AWAITING_HUMAN
        if policy is CheckpointPolicy.GUIDED and not held and _requests_review(data):
            held = True
        cp = Checkpoint(
            stage=stage,
            status=CheckpointStatus.AWAITING_HUMAN if held else CheckpointStatus.IN_PROGRESS,
            data=dict(data or {}),
            approved=policy is CheckpointPolicy.AUTO_NONCREATIVE and not held,
        )
        items = self._read()
        archived = [item for item in items if item.get("stage") == stage]
        items = [item for item in items if item.get("stage") != stage]
        items.append(asdict(cp))
        # The archive is append-only: rewriting it on every advance was O(n^2).
        self._append_history(archived)
        self._write(items)
        return cp

    def superseded(self, stage: str) -> list[Checkpoint]:
        """Return the archived checkpoints that later advances replaced for *stage*."""
        return [_from_dict(item) for item in self._read_history() if item.get("stage") == stage]

    def load(self, stage: str) -> Checkpoint | None:
        for item in self._read():
            if item.get("stage") == stage:
                return _from_dict(item)
        return None

    def list(self) -> list[Checkpoint]:
        return [_from_dict(item) for item in self._read()]

    def delete(self, stage: str) -> bool:
        items, history = self._read_all()
        new_items = [item for item in items if item.get("stage") != stage]
        if len(new_items) == len(items):
            return False
        self._write_all(new_items, [item for item in history if item.get("stage") != stage])
        # Drop the stage's archived entries too; delete is rare, so rewriting is fine.
        archived = self._read_history()
        kept = [item for item in archived if item.get("stage") != stage]
        if len(kept) != len(archived):
            self.history_path.write_text(
                "".join(json.dumps(item, default=str) + "\n" for item in kept), encoding="utf-8"
            )
        return True

    def clear(self) -> None:
        self._write_all([], [])
        self.history_path.unlink(missing_ok=True)


def can_complete(cp: Checkpoint, *, human_gate: bool) -> bool:
    """Return ``False`` when *cp* is gated and not yet approved."""
    return not (human_gate and not cp.approved)
