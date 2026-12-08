"""Storyboard approval gate (OpenMontage).

A gate tracks a single scene's approval state, its contact sheet, candidate
takes, prompts, per-asset cost and quality scores. Gates are persisted to a
JSON file by :class:`GateStore`, mirroring the :class:`DecisionLog` pattern.

Wiring: :func:`gate_blocks` is the blocking hook. The ``asset_gen`` stage
handlers of the cinematic and animation pipelines consult it before generating
assets (opt-in through the checkpoint's ``require_storyboard_approval``, so runs
that never create gates keep working), and the Screening page lists, approves
and rejects gates over ``/api/editors/storyboard/gates``. A scene with no gate
counts as not approved: generation needs an explicit approval, never a default.
"""

from __future__ import annotations

import builtins
import json
import time
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class GateStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class StoryboardGate:
    scene_id: str
    status: GateStatus = GateStatus.PENDING
    contact_sheet_path: str | None = None
    takes: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    per_asset_cost: dict[str, float] = field(default_factory=dict)
    quality_scores: dict[str, float] = field(default_factory=dict)
    approved_by: str | None = None
    rejected_reason: str | None = None
    updated_at: float = field(default_factory=time.time)


def check_approval(gate: StoryboardGate) -> bool:
    """Return ``True`` when *gate* has been approved."""
    return GateStatus(gate.status) == GateStatus.APPROVED


def approve(gate: StoryboardGate, by: str = "user") -> StoryboardGate:
    """Mark *gate* as approved by *by* and return it."""
    gate.status = GateStatus.APPROVED
    gate.approved_by = by
    gate.rejected_reason = None
    gate.updated_at = time.time()
    return gate


def reject(gate: StoryboardGate, reason: str = "") -> StoryboardGate:
    """Mark *gate* as rejected with *reason* and return it."""
    gate.status = GateStatus.REJECTED
    gate.rejected_reason = reason
    gate.approved_by = None
    gate.updated_at = time.time()
    return gate


def _gate_from_dict(raw: dict[str, Any]) -> StoryboardGate:
    status_raw = raw.get("status", GateStatus.PENDING)
    try:
        status = GateStatus(status_raw)
    except ValueError:
        status = GateStatus.PENDING
    return StoryboardGate(
        scene_id=str(raw.get("scene_id", "")),
        status=status,
        contact_sheet_path=raw.get("contact_sheet_path"),
        takes=list(raw.get("takes", []) or []),
        prompts=list(raw.get("prompts", []) or []),
        per_asset_cost=dict(raw.get("per_asset_cost", {}) or {}),
        quality_scores=dict(raw.get("quality_scores", {}) or {}),
        approved_by=raw.get("approved_by"),
        rejected_reason=raw.get("rejected_reason"),
        updated_at=float(raw.get("updated_at", time.time())),
    )


class GateStore:
    """JSON persistence for :class:`StoryboardGate` instances."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.exists() and self.path.is_dir():
            self.path = self.path / "gates.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _read_raw(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def read(self) -> list[dict[str, Any]]:
        return self._read_raw()

    def _write_raw(self, items: list[dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def list(self) -> builtins.list[StoryboardGate]:
        return [_gate_from_dict(d) for d in self._read_raw()]

    def list_gates(self) -> builtins.list[StoryboardGate]:
        return self.list()

    def all(self) -> builtins.list[StoryboardGate]:
        return self.list()

    def get(self, scene_id: str) -> StoryboardGate | None:
        for d in self._read_raw():
            if d.get("scene_id") == scene_id:
                return _gate_from_dict(d)
        return None

    def load(self, scene_id: str | None = None) -> StoryboardGate | builtins.list[StoryboardGate] | None:
        if scene_id is None:
            return self.list()
        return self.get(scene_id)

    def append(self, gate: StoryboardGate) -> StoryboardGate:
        items = self._read_raw()
        items = [d for d in items if d.get("scene_id") != gate.scene_id]
        items.append(asdict(gate))
        self._write_raw(items)
        return gate

    def save(self, gate: StoryboardGate) -> StoryboardGate:
        return self.append(gate)

    def add(self, gate: StoryboardGate) -> StoryboardGate:
        return self.append(gate)

    def put(self, gate: StoryboardGate) -> StoryboardGate:
        return self.append(gate)

    def upsert(self, gate: StoryboardGate) -> StoryboardGate:
        return self.append(gate)

    def store(self, gate: StoryboardGate) -> StoryboardGate:
        return self.append(gate)

    def delete(self, scene_id: str) -> bool:
        items = self._read_raw()
        new = [d for d in items if d.get("scene_id") != scene_id]
        if len(new) == len(items):
            return False
        self._write_raw(new)
        return True

    def remove(self, scene_id: str) -> bool:
        return self.delete(scene_id)

    def clear(self) -> None:
        self._write_raw([])


def gate_blocks(scene_ids: list[str], store: GateStore) -> list[str]:
    """Return the scene ids from *scene_ids* that are not approved.

    A scene is blocked when its gate is missing, pending or rejected; order
    follows *scene_ids* and a repeated id is reported once. This is what an
    asset-generation stage checks before spending on a scene.
    """
    blocked: list[str] = []
    for scene_id in scene_ids:
        gate = store.get(scene_id)
        if (gate is None or not check_approval(gate)) and scene_id not in blocked:
            blocked.append(scene_id)
    return blocked
