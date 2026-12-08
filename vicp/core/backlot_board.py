"""Backlot board: living storyboard state derivation (OpenMontage #39).

Pure data model + helpers for deriving, updating and (de)serializing the
state of a backlot production board. No framework dependencies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

__all__ = ["BoardStage", "BoardState", "derive_state", "from_dict", "to_dict", "update_stage"]


@dataclass
class BoardStage:
    """One stage on the backlot board."""

    name: str
    status: str
    cost_usd: float = 0.0
    duration_s: float = 0.0
    updated_at: float = 0.0


@dataclass
class BoardState:
    """Aggregated state of a backlot production board."""

    project: str
    stages: list[BoardStage] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_duration_s: float = 0.0


def _stage_from_dict(item: Any) -> BoardStage:
    if not isinstance(item, dict):
        item = {}
    return BoardStage(
        name=str(item.get("name", "")),
        status=str(item.get("status", "pending")),
        cost_usd=float(item.get("cost_usd", 0.0)),
        duration_s=float(item.get("duration_s", 0.0)),
        updated_at=float(item.get("updated_at", 0.0)),
    )


def _recompute_totals(state: BoardState) -> None:
    state.total_cost_usd = round(float(sum(s.cost_usd for s in state.stages)), 10)
    state.total_duration_s = round(float(sum(s.duration_s for s in state.stages)), 10)


def derive_state(project: str, stages: list[dict[str, Any]]) -> BoardState:
    """Derive a BoardState from a list of stage dicts."""
    board_stages = [_stage_from_dict(item) for item in stages]
    state = BoardState(project=project, stages=board_stages)
    _recompute_totals(state)
    return state


def update_stage(
    state: BoardState,
    name: str,
    status: str,
    cost_usd: float = 0.0,
    duration_s: float = 0.0,
) -> BoardState:
    """Update (or append) a stage named name and refresh totals."""
    now = time.time()
    existing = next((s for s in state.stages if s.name == name), None)
    if existing is not None:
        existing.status = status
        if cost_usd != 0.0:
            existing.cost_usd = cost_usd
        if duration_s != 0.0:
            existing.duration_s = duration_s
        existing.updated_at = now
    else:
        state.stages.append(
            BoardStage(
                name=name,
                status=status,
                cost_usd=cost_usd,
                duration_s=duration_s,
                updated_at=now,
            )
        )
    _recompute_totals(state)
    return state


def to_dict(state: BoardState) -> dict[str, Any]:
    """Serialize a BoardState to a plain, JSON-ready mapping."""
    return {
        "project": state.project,
        "stages": [
            {
                "name": s.name,
                "status": s.status,
                "cost_usd": s.cost_usd,
                "duration_s": s.duration_s,
                "updated_at": s.updated_at,
            }
            for s in state.stages
        ],
        "total_cost_usd": state.total_cost_usd,
        "total_duration_s": state.total_duration_s,
    }


def from_dict(data: dict[str, Any]) -> BoardState:
    """Deserialize a BoardState from a mapping produced by to_dict."""
    raw_stages = data.get("stages", [])
    stages = [_stage_from_dict(item) for item in raw_stages] if isinstance(raw_stages, list) else []
    state = BoardState(project=str(data.get("project", "")), stages=stages)
    if "total_cost_usd" in data:
        try:
            state.total_cost_usd = float(data["total_cost_usd"])
        except (TypeError, ValueError):
            _recompute_totals(state)
    else:
        _recompute_totals(state)
    if "total_duration_s" in data:
        try:
            state.total_duration_s = float(data["total_duration_s"])
        except (TypeError, ValueError):
            _recompute_totals(state)
    else:
        _recompute_totals(state)
    recomputed_cost = float(sum(s.cost_usd for s in stages))
    recomputed_dur = float(sum(s.duration_s for s in stages))
    if abs(state.total_cost_usd - recomputed_cost) > 1e-9:
        state.total_cost_usd = recomputed_cost
    if abs(state.total_duration_s - recomputed_dur) > 1e-9:
        state.total_duration_s = recomputed_dur
    return state
