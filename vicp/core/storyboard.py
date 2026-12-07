"""Storyboard generation (OpenMontage #17/#18): script lines -> shot cards.

Deterministic scaffolding: each script line becomes one shot with an inferred
shot type, duration estimate and a visual prompt. The agent can refine the
result, but the structure is reproducible and testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_SHOT_HINTS = (
    ("wide", ("establish", "city", "landscape", "world", "space", "ocean")),
    ("close", ("you", "me", "we", "feel", "think", "face")),
    ("detail", ("number", "data", "chart", "price", "percent", "million")),
    ("action", ("run", "build", "make", "launch", "fight", "move")),
)


@dataclass
class Shot:
    index: int
    line: str
    shot_type: str
    duration_s: float
    prompt: str


@dataclass
class Storyboard:
    topic: str
    shots: list[Shot] = field(default_factory=list)
    total_s: float = 0.0


def _shot_type(line: str) -> str:
    lowered = line.lower()
    for kind, words in _SHOT_HINTS:
        if any(w in lowered for w in words):
            return kind
    return "medium"


def generate_storyboard(topic: str, lines: list[str], words_per_second: float = 2.5) -> Storyboard:
    """Turn script lines into shot cards with estimated durations."""
    shots: list[Shot] = []
    total = 0.0
    for i, line in enumerate(lines):
        words = max(1, len(line.split()))
        duration = max(1.0, round(words / max(0.5, words_per_second), 2))
        kind = _shot_type(line)
        shots.append(
            Shot(
                index=i,
                line=line,
                shot_type=kind,
                duration_s=duration,
                prompt=f"{kind} shot: {line}",
            )
        )
        total += duration
    return Storyboard(topic=topic, shots=shots, total_s=round(total, 2))


def to_dict(board: Storyboard) -> dict[str, Any]:
    return {
        "topic": board.topic,
        "total_s": board.total_s,
        "shots": [
            {"index": s.index, "line": s.line, "shot_type": s.shot_type, "duration_s": s.duration_s, "prompt": s.prompt}
            for s in board.shots
        ],
    }
