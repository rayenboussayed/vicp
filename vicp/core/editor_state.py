"""Shared editor UI state for the five editor pages (Screening, Edit, Canvas, Color, Backlot).

Pure data model plus immutable-style transition helpers: every function that
changes state returns a new :class:`EditorState` built with
:func:`dataclasses.replace`, leaving the input untouched. No framework
dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any


@dataclass
class TransportState:
    """Playback transport shown by an editor page.

    Attributes:
        playing: Whether playback is running.
        position_f: Playhead position in frames.
        duration_f: Timeline length in frames.
        rate: Playback speed multiplier (always greater than zero).
        loop: Whether playback wraps at the end.
    """

    playing: bool = False
    position_f: int = 0
    duration_f: int = 0
    rate: float = 1.0
    loop: bool = False


@dataclass
class Selection:
    """What the user has selected in an editor page."""

    layer_ids: list[str] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)
    scene_id: str | None = None


@dataclass
class Inspector:
    """The inspector panel: the object it edits and its editable fields."""

    target_id: str | None = None
    fields: dict[str, str] = field(default_factory=dict)


@dataclass
class EditorState:
    """Complete UI state of one editor page."""

    transport: TransportState
    selection: Selection
    inspector: Inspector
    undo_stack: list[str] = field(default_factory=list)
    redo_stack: list[str] = field(default_factory=list)


def _clamp_frame(frame: int, duration_f: int) -> int:
    """Clamp *frame* into ``[0, duration_f]``."""
    return max(0, min(int(frame), max(0, int(duration_f))))


def new_state(duration_f: int) -> EditorState:
    """Return a fresh paused editor state for a timeline of *duration_f* frames."""
    return EditorState(
        transport=TransportState(duration_f=max(0, int(duration_f))),
        selection=Selection(),
        inspector=Inspector(),
    )


def play(state: EditorState) -> EditorState:
    """Start playback and return the new state."""
    return replace(state, transport=replace(state.transport, playing=True))


def pause(state: EditorState) -> EditorState:
    """Stop playback and return the new state."""
    return replace(state, transport=replace(state.transport, playing=False))


def seek(state: EditorState, frame: int) -> EditorState:
    """Move the playhead to *frame*, clamped into the timeline, and return the new state."""
    position_f = _clamp_frame(frame, state.transport.duration_f)
    return replace(state, transport=replace(state.transport, position_f=position_f))


def set_rate(state: EditorState, rate: float) -> EditorState:
    """Set the playback rate and return the new state.

    Raises:
        ValueError: If *rate* is not a finite number greater than zero.
    """
    value = float(rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"rate must be a finite number > 0, got {rate!r}")
    return replace(state, transport=replace(state.transport, rate=value))


def select(
    state: EditorState,
    layer_ids: list[str] | None = None,
    clip_ids: list[str] | None = None,
    scene_id: str | None = None,
) -> EditorState:
    """Return a state with the given parts of the selection replaced.

    ``None`` leaves that part unchanged; pass ``[]`` to clear the layer or clip
    selection, or ``""`` to clear the scene.
    """
    selection = replace(
        state.selection,
        layer_ids=list(state.selection.layer_ids) if layer_ids is None else list(layer_ids),
        clip_ids=list(state.selection.clip_ids) if clip_ids is None else list(clip_ids),
        scene_id=state.selection.scene_id if scene_id is None else scene_id or None,
    )
    return replace(state, selection=selection)


def push_undo(state: EditorState, label: str) -> EditorState:
    """Record *label* on the undo stack and drop the now-stale redo stack."""
    return replace(state, undo_stack=[*state.undo_stack, label], redo_stack=[])


def undo(state: EditorState) -> tuple[EditorState, str | None]:
    """Move the last undo label to the redo stack.

    Returns the new state and the label that was undone, or ``None`` when the
    undo stack is empty.
    """
    if not state.undo_stack:
        return replace(state), None
    label = state.undo_stack[-1]
    return replace(state, undo_stack=state.undo_stack[:-1], redo_stack=[*state.redo_stack, label]), label


def redo(state: EditorState) -> tuple[EditorState, str | None]:
    """Move the last redo label back to the undo stack.

    Returns the new state and the label that was redone, or ``None`` when the
    redo stack is empty.
    """
    if not state.redo_stack:
        return replace(state), None
    label = state.redo_stack[-1]
    return replace(state, redo_stack=state.redo_stack[:-1], undo_stack=[*state.undo_stack, label]), label


def to_dict(state: EditorState) -> dict[str, Any]:
    """Serialize *state* into a JSON-ready mapping."""
    return {
        "transport": {
            "playing": state.transport.playing,
            "position_f": state.transport.position_f,
            "duration_f": state.transport.duration_f,
            "rate": state.transport.rate,
            "loop": state.transport.loop,
        },
        "selection": {
            "layer_ids": list(state.selection.layer_ids),
            "clip_ids": list(state.selection.clip_ids),
            "scene_id": state.selection.scene_id,
        },
        "inspector": {
            "target_id": state.inspector.target_id,
            "fields": dict(state.inspector.fields),
        },
        "undo_stack": list(state.undo_stack),
        "redo_stack": list(state.redo_stack),
    }


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _as_bool(value: Any, default: bool = False) -> bool:
    return value if isinstance(value, bool) else default


def _as_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _as_str_dict(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    return {str(key): str(item) for key, item in value.items()}


def from_dict(data: dict[str, Any]) -> EditorState:
    """Rebuild an :class:`EditorState` from a mapping produced by :func:`to_dict`.

    Missing or malformed fields fall back to defaults, and the loaded values
    stay valid: the duration is non-negative, the playhead is clamped into the
    timeline and the rate is greater than zero.
    """
    raw_transport = data.get("transport")
    transport_data: dict[str, Any] = raw_transport if isinstance(raw_transport, dict) else {}
    duration_f = max(0, _as_int(transport_data.get("duration_f")))
    rate = _as_float(transport_data.get("rate"), 1.0)
    transport = TransportState(
        playing=_as_bool(transport_data.get("playing")),
        position_f=_clamp_frame(_as_int(transport_data.get("position_f")), duration_f),
        duration_f=duration_f,
        rate=rate if rate > 0.0 else 1.0,
        loop=_as_bool(transport_data.get("loop")),
    )

    raw_selection = data.get("selection")
    selection_data: dict[str, Any] = raw_selection if isinstance(raw_selection, dict) else {}
    selection = Selection(
        layer_ids=_as_str_list(selection_data.get("layer_ids")),
        clip_ids=_as_str_list(selection_data.get("clip_ids")),
        scene_id=_as_str(selection_data.get("scene_id")),
    )

    raw_inspector = data.get("inspector")
    inspector_data: dict[str, Any] = raw_inspector if isinstance(raw_inspector, dict) else {}
    inspector = Inspector(
        target_id=_as_str(inspector_data.get("target_id")),
        fields=_as_str_dict(inspector_data.get("fields")),
    )

    return EditorState(
        transport=transport,
        selection=selection,
        inspector=inspector,
        undo_stack=_as_str_list(data.get("undo_stack")),
        redo_stack=_as_str_list(data.get("redo_stack")),
    )
