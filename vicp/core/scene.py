"""Manim-style scene sequencing: compile ordered play/wait calls into a Timeline.

Manim scenes are imperative: ``play`` runs animations, advances a time cursor
and carries each mobject's final pose into the next animation; ``wait`` holds
the state and ``next_section`` marks a boundary. This module reproduces that
subset declaratively - each ``play`` emits ordinary timeline layers at the
cursor and the cursor advances by the longest animation, so the result is a
normal :class:`~vicp.core.schemas.Timeline` that renders and edits like any other.

Poses accumulate through :func:`vicp.core.mobject.frame_at` at progress 1: the
final multiplicative/additive frame of one animation becomes the base transform
of the next. Persistence is resolved once in :meth:`Scene.build`: a layer stays
visible until the next play on the same track, which is exactly what makes
``wait`` hold the last pose.

Only sequencing is new here - the compositor remains the runtime and no new
animation kinds or mobjects are introduced.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .mobject import frame_at
from .schemas import Layer, MobjectAnimation, Source, Timeline, Transform

# One step of a play: (track id, animation, frames).
Step = tuple[str, MobjectAnimation, int]


@dataclass
class _Track:
    """A persistent mobject: its source plus the pose accumulated so far."""

    source: Source
    transform: Transform
    z: int
    layers: list[Layer] = field(default_factory=list)


class Scene:
    """Ordered play/wait builder over persistent tracks (a minimal ``Scene``)."""

    def __init__(self, fps: int = 30, width: int = 1920, height: int = 1080) -> None:
        self.fps = fps
        self.width = width
        self.height = height
        self.sections: list[tuple[str, int]] = []
        self._tracks: dict[str, _Track] = {}
        self._cursor = 0
        self._play_index = 0

    def add(self, track: str, source: Source, *, transform: Transform | None = None, z: int = 0) -> Scene:
        """Register a persistent track (mobject) before playing it."""
        if track in self._tracks:
            raise ValueError(f"track {track!r} already added")
        self._tracks[track] = _Track(source=source, transform=transform or Transform(), z=z)
        return self

    def play(self, *steps: Step, run_time: int | None = None) -> Scene:
        """Run steps in parallel at the cursor, then advance it.

        ``run_time`` overrides the advance (Manim's ``run_time``); it must cover
        every step so no layer is still animating when the next play starts.
        """
        if not steps:
            raise ValueError("play needs at least one step")
        tracks = [track for track, _, _ in steps]
        if len(tracks) != len(set(tracks)):
            raise ValueError("one step per track per play")
        for track, _, span in steps:
            if track not in self._tracks:
                raise ValueError(f"unknown track {track!r}: add it first")
            if span <= 0:
                raise ValueError("every step needs positive frames")
        longest = max(span for _, _, span in steps)
        if run_time is not None and run_time < longest:
            raise ValueError(f"run_time {run_time} is shorter than the longest step ({longest})")
        for track, animation, span in steps:
            state = self._tracks[track]
            state.layers.append(
                Layer(
                    id=f"{track}-{self._play_index}",
                    start_f=self._cursor,
                    end_f=self._cursor + span,
                    z=state.z,
                    source=state.source,
                    transform=state.transform,
                    animation=animation.model_copy(update={"start_f": 0, "end_f": span}),
                )
            )
            state.transform = _carry(state.transform, animation)
        self._cursor += run_time if run_time is not None else longest
        self._play_index += 1
        return self

    def wait(self, frames: int) -> Scene:
        """Hold the current state: a gap that :meth:`build` fills by persistence."""
        if frames <= 0:
            raise ValueError("wait needs positive frames")
        self._cursor += frames
        return self

    def next_section(self, name: str) -> Scene:
        """Mark a named boundary at the cursor (kept as builder metadata)."""
        self.sections.append((name, self._cursor))
        return self

    def build(self) -> Timeline:
        """Resolve persistence and return the compiled timeline."""
        if self._cursor <= 0:
            raise ValueError("scene is empty: play or wait first")
        layers: list[Layer] = []
        for state in self._tracks.values():
            for index, layer in enumerate(state.layers):
                # A layer holds its final pose until the next play on the track.
                next_start = state.layers[index + 1].start_f if index + 1 < len(state.layers) else self._cursor
                layers.append(layer.model_copy(update={"end_f": max(layer.end_f, next_start)}))
        layers.sort(key=lambda layer: layer.start_f)
        return Timeline(fps=self.fps, width=self.width, height=self.height, duration_f=self._cursor, layers=layers)


def _carry(pose: Transform, animation: MobjectAnimation) -> Transform:
    """Fold an animation's final frame into the track's base pose."""
    final = frame_at(animation, 1.0)
    return Transform(
        x=pose.x + final.dx,
        y=pose.y + final.dy,
        width=pose.width,
        height=pose.height,
        fit=pose.fit,
        anchor=pose.anchor,
        scale=max(0.0, pose.scale * final.scale),
        rotation=pose.rotation + final.rotation,
        opacity=min(1.0, max(0.0, pose.opacity * final.opacity)),
    )
