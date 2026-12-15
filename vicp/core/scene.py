"""Manim-style scene sequencing: compile ordered play/wait calls into a Timeline.

Manim scenes are imperative: ``play`` runs animations, advances a time cursor
and carries each mobject's final pose into the next animation; ``wait`` holds
the state and ``next_section`` marks a boundary. This module reproduces that
subset declaratively - each ``play`` emits ordinary timeline layers at the
cursor and the cursor advances by the longest animation, so the result is a
normal :class:`~vicp.core.schemas.Timeline` that renders and edits like any other.

Poses accumulate through :func:`vicp.core.mobject.frame_at` at progress 1: the
final multiplicative/additive frame of one animation becomes the base transform
of the next. Several animations on one track in a single play are merged into a
parallel group, exactly like Manim composing them on one mobject. Persistence is
resolved once in :meth:`Scene.build`: a layer stays visible until the next play
on the same track, which is exactly what makes ``wait`` hold the last pose.

Only sequencing is new here - the compositor remains the runtime and no new
animation kinds or mobjects are introduced.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import Field, model_validator

from .media.easing import ease
from .mobject import MobjectFrame, frame_at
from .schemas import EaseSpec, Idle, Keyframe, Layer, MobjectAnimation, Section, Source, Strict, Timeline, Transform

# One step of a play: (track id, animation, frames).
Step = tuple[str, MobjectAnimation, int]

# A pure per-frame delta over a track's base pose (Manim's updater, bounded):
# called with the absolute frame and the layer's base transform at build time,
# it returns the pose delta for that frame. Deltas are baked into keyframes,
# so the compiled timeline stays plain data; clearing an updater snaps the
# pose back to the base (unlike Manim, where the mutated pose persists).
Updater = Callable[[int, Transform], MobjectFrame]


@dataclass(frozen=True)
class ValueTracker:
    """A named Manim ValueTracker as a function of the absolute frame.

    Without stamps, ``value_at(frame)`` interpolates ``start`` to ``end`` over
    ``[start_f, end_f]`` with ``ease``, clamped outside the window.
    :meth:`set_value` records imperative stamps (Manim's mutable
    ``tracker.set_value(v)``): once any stamp exists, the value is the last
    stamp at or before the frame (``start`` before the first stamp) - a step
    function, exactly like Manim's instant set. Stamps are recorded in frame
    order during scene building, so ``build()`` stays deterministic.
    """

    start: float
    end: float
    start_f: int = 0
    end_f: int = 30
    ease: EaseSpec = "linear"
    _stamps: list[tuple[int, float]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.end_f <= self.start_f:
            raise ValueError("tracker end_f must be greater than start_f")

    def set_value(self, value: float, frame: int) -> None:
        """Stamp ``value`` at ``frame`` (Manim's ``set_value``); stamps must be in frame order."""
        if self._stamps and frame < self._stamps[-1][0]:
            raise ValueError("tracker stamps must be recorded in frame order")
        self._stamps.append((frame, value))

    def value_at(self, frame: int) -> float:
        if self._stamps:
            value = self.start
            for stamp_f, stamp_value in self._stamps:
                if stamp_f > frame:
                    break
                value = stamp_value
            return value
        span = max(1, self.end_f - self.start_f)
        u = min(1.0, max(0.0, (frame - self.start_f) / span))
        return self.start + (self.end - self.start) * ease(self.ease, u)


@dataclass
class _UpdaterInterval:
    attach_f: int
    clear_f: int | None
    fn: Updater


@dataclass
class _Track:
    """A persistent mobject: its source plus the pose accumulated so far.

    ``segments`` splits layers at every remove/re-add, so persistence never
    bridges a gap where the mobject was off screen.
    """

    source: Source
    transform: Transform
    z: int
    idle: Idle | None = None
    updaters: list[_UpdaterInterval] = field(default_factory=list)
    segments: list[list[Layer]] = field(default_factory=list)
    removed: bool = False


class Scene:
    """Ordered play/wait builder over persistent tracks (a minimal ``Scene``)."""

    def __init__(self, fps: int = 30, width: int = 1920, height: int = 1080) -> None:
        self.fps = fps
        self.width = width
        self.height = height
        self.sections: list[tuple[str, int]] = []
        self._trackers: dict[str, ValueTracker] = {}
        self._tracks: dict[str, _Track] = {}
        self._cursor = 0
        self._play_index = 0

    def add(
        self, track: str, source: Source, *, transform: Transform | None = None, z: int = 0, idle: Idle | None = None
    ) -> Scene:
        """Register a persistent track (mobject), or put a removed one back on screen.

        ``idle`` stamps perpetual ambient motion (the compositor already applies
        it per layer) on every layer this track emits while it is on screen - the
        bounded, data-only subset of Manim's ``add_updater``.
        """
        existing = self._tracks.get(track)
        if existing is not None:
            if not existing.removed:
                raise ValueError(f"track {track!r} already added")
            # Re-adding keeps the accumulated pose (unless a new one is given)
            # and history but starts a new segment, so persistence never
            # bridges the off-screen gap. Like Manim's add, the mobject is on
            # screen immediately: a hold layer covers the gap until the next play.
            existing.removed = False
            existing.source = source
            existing.z = z
            if idle is not None:
                existing.idle = idle
            if transform is not None:
                existing.transform = transform
            existing.segments.append(
                [
                    Layer(
                        id=f"{track}-{self._play_index}",
                        start_f=self._cursor,
                        end_f=self._cursor + 1,
                        z=z,
                        source=source,
                        transform=existing.transform,
                        idle=existing.idle,
                    )
                ]
            )
            self._play_index += 1
            return self
        self._tracks[track] = _Track(source=source, transform=transform or Transform(), z=z, idle=idle)
        return self

    def _take_off_screen(self, state: _Track) -> None:
        """End the track's last layer at the cursor and mark it removed."""
        if state.segments and state.segments[-1]:
            last = state.segments[-1][-1]
            state.segments[-1][-1] = last.model_copy(update={"end_f": max(last.start_f + 1, self._cursor)})
        state.removed = True

    def remove(self, track: str) -> Scene:
        """Take a track off screen at the cursor (Manim's ``Scene.remove``)."""
        state = self._tracks.get(track)
        if state is None:
            raise ValueError(f"unknown track {track!r}")
        if state.removed:
            raise ValueError(f"track {track!r} is already removed")
        self._take_off_screen(state)
        return self

    def tracker(
        self, name: str, start: float, end: float, *, start_f: int, end_f: int, ease_name: EaseSpec = "linear"
    ) -> ValueTracker:
        """Register a named shared :class:`ValueTracker` over an explicit frame window."""
        if name in self._trackers:
            raise ValueError(f"tracker {name!r} already exists")
        tracker = ValueTracker(start, end, start_f, end_f, ease_name)
        self._trackers[name] = tracker
        return tracker

    def set_tracker(self, name: str, value: float) -> Scene:
        """Stamp a registered tracker's value at the current cursor (Manim ``set_value``)."""
        tracker = self._trackers.get(name)
        if tracker is None:
            raise ValueError(f"unknown tracker {name!r}: register it with tracker() first")
        tracker.set_value(value, self._cursor)
        return self

    def add_updater(self, track: str, updater: Updater) -> Scene:
        """Attach a per-frame pose delta to a track from the cursor onwards.

        The updater is a pure function of (absolute frame, base pose); it is
        baked into keyframes at :meth:`build` time (library-only: scene scripts
        carry data, not callables, so this has no JSON/MCP form).
        """
        state = self._tracks.get(track)
        if state is None:
            raise ValueError(f"unknown track {track!r}: add it first")
        if state.removed:
            raise ValueError(f"track {track!r} was removed: add it again first")
        state.updaters.append(_UpdaterInterval(attach_f=self._cursor, clear_f=None, fn=updater))
        return self

    def clear_updaters(self, track: str) -> Scene:
        """Stop a track's updaters at the cursor; poses snap back to the base pose."""
        state = self._tracks.get(track)
        if state is None:
            raise ValueError(f"unknown track {track!r}: add it first")
        for interval in state.updaters:
            if interval.clear_f is None:
                interval.clear_f = self._cursor
        return self

    def clear(self) -> Scene:
        """Take every track off screen at the cursor (Manim's ``Scene.clear``)."""
        for state in self._tracks.values():
            if not state.removed:
                self._take_off_screen(state)
        return self

    def play(self, *steps: Step, run_time: int | None = None) -> Scene:
        """Run steps in parallel at the cursor, then advance it.

        ``run_time`` overrides the advance (Manim's ``run_time``); it must cover
        every step so no layer is still animating when the next play starts.
        """
        if not steps:
            raise ValueError("play needs at least one step")
        for track, _, span in steps:
            state = self._tracks.get(track)
            if state is None:
                raise ValueError(f"unknown track {track!r}: add it first")
            if state.removed:
                raise ValueError(f"track {track!r} was removed: add it again first")
            if span <= 0:
                raise ValueError("every step needs positive frames")
        # Several animations on one track compose like Manim's parallel
        # animations on one mobject; they must share the play window.
        grouped: dict[str, list[tuple[MobjectAnimation, int]]] = {}
        for track, animation, span in steps:
            grouped.setdefault(track, []).append((animation, span))
        for track, items in grouped.items():
            if len({span for _, span in items}) > 1:
                raise ValueError(f"track {track!r} has steps with different spans in one play")
        longest = max(span for _, _, span in steps)
        if run_time is not None and run_time < longest:
            raise ValueError(f"run_time {run_time} is shorter than the longest step ({longest})")
        pending: list[tuple[_Track, Layer, Transform]] = []
        for track, items in grouped.items():
            state = self._tracks[track]
            animation = (
                items[0][0]
                if len(items) == 1
                else MobjectAnimation(group=[child for child, _ in items], group_mode="parallel")
            )
            span = items[0][1]
            layer = Layer(
                id=f"{track}-{self._play_index}",
                start_f=self._cursor,
                end_f=self._cursor + span,
                z=state.z,
                source=state.source,
                transform=state.transform,
                animation=animation.model_copy(update={"start_f": 0, "end_f": span}),
                idle=state.idle,
            )
            pending.append((state, layer, _carry(state.transform, animation)))
        # Commit only after every layer built: a failed play must not poison the scene.
        for state, layer, pose in pending:
            if not state.segments:
                state.segments.append([])
            segment = state.segments[-1]
            if segment and segment[-1].animation is None and segment[-1].start_f == self._cursor:
                segment.pop()  # this play supersedes the re-add hold at the same frame
            segment.append(layer)
            state.transform = pose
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

    @staticmethod
    def _bake_updaters(state: _Track, layer: Layer) -> Layer:
        """Bake every updater overlapping ``layer`` into per-frame keyframes on it.

        Deltas compose per frame (offsets add, scale/opacity multiply) over the
        layer's base pose; only frames where an updater is active get keys, so
        removed gaps and cleared ranges stay at the base pose. Reveal/flash
        deltas have no keyframe equivalent and fail the build loudly.
        """
        if not state.updaters:
            return layer
        base = layer.transform
        totals: dict[int, list[float]] = {}
        for interval in state.updaters:
            lo = max(interval.attach_f, layer.start_f)
            hi = min(interval.clear_f if interval.clear_f is not None else layer.end_f, layer.end_f)
            for frame in range(lo, hi):
                delta = interval.fn(frame, base)
                if delta.reveal != 1.0 or delta.flash:
                    raise ValueError("updater deltas with reveal/flash cannot be baked to keyframes")
                total = totals.setdefault(frame - layer.start_f, [0.0, 0.0, 1.0, 0.0, 1.0])
                total[0] += delta.dx
                total[1] += delta.dy
                total[2] *= delta.scale
                total[3] += delta.rotation
                total[4] *= delta.opacity
        if not totals:
            return layer
        baked = {
            rel: Keyframe(
                f=rel,
                x=base.x + total[0],
                y=base.y + total[1],
                scale=base.scale * total[2],
                rotation=base.rotation + total[3],
                opacity=min(1.0, max(0.0, base.opacity * total[4])),
                ease="linear",
            )
            for rel, total in totals.items()
        }
        merged = {keyframe.f: keyframe for keyframe in layer.keyframes} | baked
        return layer.model_copy(update={"keyframes": [merged[rel] for rel in sorted(merged)]})

    def build(self) -> Timeline:
        """Resolve persistence and return the compiled timeline."""
        if self._cursor <= 0:
            raise ValueError("scene is empty: play or wait first")
        layers: list[Layer] = []
        for state in self._tracks.values():
            for segment_index, segment in enumerate(state.segments):
                for index, layer in enumerate(segment):
                    if index + 1 < len(segment):
                        # A layer holds its final pose until the next play.
                        end = segment[index + 1].start_f
                    elif segment_index + 1 < len(state.segments) or state.removed:
                        end = layer.end_f  # ended at the removal point
                    else:
                        end = self._cursor
                    resolved = layer.model_copy(update={"end_f": max(layer.end_f, end)})
                    layers.append(self._bake_updaters(state, resolved))
        layers.sort(key=lambda layer: layer.start_f)
        return Timeline(
            fps=self.fps,
            width=self.width,
            height=self.height,
            duration_f=self._cursor,
            layers=layers,
            sections=[Section(name=name, start_f=start) for name, start in self.sections],
        )


class ScenePlay(Strict):
    """One animation step: a track, its animation and the span in frames."""

    track: str = Field(min_length=1)
    animation: MobjectAnimation
    frames: int = Field(gt=0, le=100_000)


class SceneStep(Strict):
    """One entry of a scene script: a play, a wait, a section or a track toggle."""

    play: list[ScenePlay] | None = None
    wait: int | None = Field(None, gt=0)
    section: str | None = Field(None, min_length=1, max_length=64)
    remove: str | None = Field(None, min_length=1, max_length=64, description="Take this track off screen")
    add: str | None = Field(None, min_length=1, max_length=64, description="Put a removed track back")
    run_time: int | None = Field(None, gt=0, description="Advance override for a play")

    @model_validator(mode="after")
    def _one_action(self) -> SceneStep:
        actions = [
            self.play is not None,
            self.wait is not None,
            self.section is not None,
            self.remove is not None,
            self.add is not None,
        ]
        if sum(actions) != 1:
            raise ValueError("every step needs exactly one of play/wait/section/remove/add")
        if self.play is not None and not self.play:
            raise ValueError("a play step needs at least one animation")
        if self.run_time is not None and self.play is None:
            raise ValueError("run_time only applies to play")
        return self


class SceneTrack(Strict):
    """A persistent track in a scene script."""

    source: Source
    transform: Transform = Field(default_factory=Transform)
    z: int = 0
    idle: Idle | None = None


class SceneScript(Strict):
    """A JSON-friendly scene: named tracks plus ordered steps."""

    fps: int = Field(30, ge=1, le=120)
    width: int = Field(1920, ge=16, le=7680)
    height: int = Field(1080, ge=16, le=7680)
    tracks: dict[str, SceneTrack] = Field(min_length=1)
    steps: list[SceneStep] = Field(min_length=1)

    @model_validator(mode="after")
    def _known_tracks(self) -> SceneScript:
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even (yuv420p)")
        # Layer ids are "<track>-<play>", so the track must leave room for the suffix.
        too_long = sorted(name for name in self.tracks if len(name) > 62)
        if too_long:
            raise ValueError(f"track ids must be at most 62 characters: {too_long}")
        referenced = {step.remove for step in self.steps} | {step.add for step in self.steps}
        unknown = sorted(name for name in referenced if name is not None and name not in self.tracks)
        if unknown:
            raise ValueError(f"steps reference unknown tracks: {unknown}")
        return self


def compile_scene(script: SceneScript) -> tuple[Timeline, list[tuple[str, int]]]:
    """Compile a scene script into a timeline plus its section markers."""
    scene = Scene(script.fps, script.width, script.height)
    for track_id, track in script.tracks.items():
        scene.add(track_id, track.source, transform=track.transform, z=track.z, idle=track.idle)
    for step in script.steps:
        if step.play is not None:
            scene.play(*[(p.track, p.animation, p.frames) for p in step.play], run_time=step.run_time)
        elif step.wait is not None:
            scene.wait(step.wait)
        elif step.section is not None:
            scene.next_section(step.section)
        elif step.remove is not None:
            scene.remove(step.remove)
        else:
            assert step.add is not None
            track = script.tracks[step.add]
            scene.add(step.add, track.source, transform=track.transform, z=track.z, idle=track.idle)
    return scene.build(), scene.sections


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
