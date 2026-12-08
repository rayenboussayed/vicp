"""Replay run (OpenMontage #42): replay a whole production from timestamps.

A :class:`ReplayRun` is a sorted, scrubbable timeline of :class:`ReplayFrame`
events. ``build_replay`` turns raw event dictionaries into frames;
``frames_at`` and ``nearest_frame`` let a consumer scrub to any timestamp;
``to_dict`` serialises the run for storage or transport.

Pure stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_TIMESTAMP_KEYS = ("timestamp_s", "timestamp", "ts", "time", "t", "at", "seconds")
_STAGE_KEYS = ("stage", "phase", "step", "pipeline_stage")
_EVENT_KEYS = ("event", "name", "type", "kind", "action", "label")
_PAYLOAD_KEYS = ("payload", "data", "details", "meta", "metadata", "context", "info")


def _first(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if value is None:
        return {}
    return {"value": value}


@dataclass
class ReplayFrame:
    """One event on a replay timeline.

    Attributes:
        timestamp_s: Time in seconds at which the event occurs.
        stage: Pipeline stage that produced the event.
        event: Short name of the event.
        payload: Arbitrary event data.
    """

    timestamp_s: float
    stage: str
    event: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplayRun:
    """A complete, scrubbable replay of a production run.

    Attributes:
        project: Identifier of the project being replayed.
        frames: Ordered list of :class:`ReplayFrame` events (sorted by time).
    """

    project: str
    frames: list[ReplayFrame] = field(default_factory=list)


def build_replay(project: str, events: Any) -> ReplayRun:
    """Build a :class:`ReplayRun` from a list of event dictionaries.

    Each event dict may use any of the recognised aliases for its fields
    (``timestamp_s``/``timestamp``/``ts``/``time``/``t``, ``stage``/``phase``,
    ``event``/``name``/``type``/``kind``, ``payload``/``data``/...). Events
    are sorted by timestamp (stable). Malformed entries are skipped.

    Args:
        project: Identifier of the project being replayed.
        events: Raw event dictionaries.

    Returns:
        A populated, time-sorted :class:`ReplayRun`.
    """
    frames: list[ReplayFrame] = []
    if not events:
        return ReplayRun(project=str(project), frames=[])
    for raw in events:
        if not isinstance(raw, dict):
            continue
        ts_raw = _first(raw, _TIMESTAMP_KEYS, 0.0)
        stage_raw = _first(raw, _STAGE_KEYS, "")
        event_raw = _first(raw, _EVENT_KEYS, "")
        payload_raw = _first(raw, _PAYLOAD_KEYS, None)
        if payload_raw is None and not any(k in raw for k in _PAYLOAD_KEYS):
            consumed = set(_TIMESTAMP_KEYS) | set(_STAGE_KEYS) | set(_EVENT_KEYS)
            payload_raw = {k: v for k, v in raw.items() if k not in consumed}
        frames.append(
            ReplayFrame(
                timestamp_s=_as_float(ts_raw),
                stage=_as_str(stage_raw, ""),
                event=_as_str(event_raw, ""),
                payload=_as_payload(payload_raw),
            )
        )
    frames.sort(key=lambda f: f.timestamp_s)
    return ReplayRun(project=str(project), frames=frames)


def frames_at(run: ReplayRun, timestamp_s: float) -> list[ReplayFrame]:
    """Return every frame whose timestamp is ``<= timestamp_s``.

    Frames are returned in timeline order.
    """
    ts = _as_float(timestamp_s)
    return [f for f in run.frames if f.timestamp_s <= ts]


def nearest_frame(run: ReplayRun, timestamp_s: float) -> ReplayFrame | None:
    """Return the frame closest to ``timestamp_s`` (by absolute distance).

    Ties are broken in favour of the earlier frame. ``None`` is returned when
    the run has no frames.
    """
    if not run.frames:
        return None
    ts = _as_float(timestamp_s)
    best: ReplayFrame | None = None
    best_key: tuple[float, float] | None = None
    for frame in run.frames:
        key = (abs(frame.timestamp_s - ts), frame.timestamp_s)
        if best_key is None or key < best_key:
            best_key = key
            best = frame
    return best


def to_dict(run: ReplayRun) -> dict[str, Any]:
    """Serialise ``run`` to a plain, JSON-friendly dictionary."""
    return {
        "project": run.project,
        "frames": [
            {
                "timestamp_s": f.timestamp_s,
                "stage": f.stage,
                "event": f.event,
                "payload": dict(f.payload),
            }
            for f in run.frames
        ],
    }
