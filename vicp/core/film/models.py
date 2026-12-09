"""Typed dataclasses for the OpenFilm film spec."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vicp.core.duration import fragment_span


@dataclass(frozen=True)
class MediaFragment:
    """A media fragment ``#t=in,out`` (seconds, 3 decimals) plus optional track."""

    start: float | None = None
    end: float | None = None
    track: int | None = None

    def duration(self) -> float | None:
        """Fragment length in seconds, or ``None`` when the in or out point is missing.

        Raises:
            ValueError: the out point is not after the in point (an inverted fragment).
        """
        if self.start is None or self.end is None:
            return None
        return round(fragment_span(self.start, self.end), 3)


@dataclass
class Clip:
    """A single clip element inside a track."""

    tag: str  # iframe | video | img | audio | div
    src: str
    clip_id: str
    at: float = 0.0
    end: float | None = None  # declared out point (data-end), seconds on the film
    speed: float = 1.0
    reverse: bool = False
    volume: float = 1.0
    muted: bool = False
    disabled: bool = False
    fragment: MediaFragment = field(default_factory=MediaFragment)
    style: dict[str, str] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    overrides: list[Override] = field(default_factory=list)
    # placement
    left: float | None = None
    top: float | None = None
    width: float | None = None
    height: float | None = None
    rotate: float = 0.0
    size: str | None = None  # "WxH" for pages
    alt: str | None = None
    title: str | None = None
    text: str = ""  # inner text of a text clip

    def duration_on_film(self) -> float:
        """Duration of this clip on the film timeline (seconds)."""
        base = self.fragment.duration()
        if base is None:
            return 0.0
        speed = self.speed if self.speed > 0 else 1.0
        return base / speed

    def end_on_film(self) -> float:
        return self.at + self.duration_on_film()


@dataclass
class Track:
    """A track (section) holding non-overlapping clips."""

    clips: list[Clip] = field(default_factory=list)
    hidden: bool = False
    muted: bool = False
    locked: bool = False
    track_id: str | None = None

    def total_duration(self) -> float:
        return max((c.end_on_film() for c in self.clips), default=0.0)


@dataclass
class Override:
    """A Studio override entry (hand edits persisted separately from page code)."""

    at: str | None = None  # CSS selector; None => clip-level entry
    n: int | None = None
    translate: tuple[float, float] | None = None
    scale: float | None = None
    rotate: float | None = None
    style: dict[str, str] = field(default_factory=dict)
    text: str | None = None
    runs: list[dict[str, Any]] = field(default_factory=list)
    lock: bool = False
    split: dict[str, Any] | None = None
    fade: tuple[float, float] | None = None
    volume: list[tuple[float, float]] | None = None


@dataclass
class WebVTTCue:
    """A single WebVTT cue with optional word timings."""

    start: float
    end: float
    text: str
    words: list[tuple[float, float, str]] = field(default_factory=list)


@dataclass
class WebVTT:
    cues: list[WebVTTCue] = field(default_factory=list)


@dataclass(frozen=True)
class CaptionTrack:
    """A ``<track kind="captions">`` reference: its VTT source and its offset on the film."""

    src: str
    offset: float = 0.0


@dataclass
class Film:
    """Parsed film.html."""

    width: int = 1920
    height: int = 1080
    tracks: list[Track] = field(default_factory=list)
    styles: str = ""
    declared_duration: float | None = None
    caption_tracks: list[CaptionTrack] = field(default_factory=list)

    @property
    def stage_size(self) -> tuple[int, int]:
        return self.width, self.height

    def duration(self) -> float:
        """Stage duration: the declared ``data-duration`` when the page carries one, else the clip extent."""
        if self.declared_duration is not None:
            return self.declared_duration
        return max((t.total_duration() for t in self.tracks), default=0.0)
