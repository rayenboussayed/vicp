"""Render contracts: deterministic frame(t), SVG-tree, scene markers, batch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class FrameRenderer(Protocol):
    """A deterministic renderer: same t -> same picture."""

    def frame(self, t: float) -> str:  # returns SVG (or any serializable) tree
        ...


@dataclass
class SceneMarker:
    name: str
    start: float
    end: float
    kind: str = "scene"  # scene | transition | beat


@dataclass
class RenderJob:
    width: int
    height: int
    fps: int
    duration: float
    renderer: FrameRenderer
    scenes: list[SceneMarker] = field(default_factory=list)
    output: str = "out.mp4"

    def frame_count(self) -> int:
        return round(self.duration * self.fps)

    def time_at(self, frame: int) -> float:
        return frame / self.fps if self.fps > 0 else 0.0
