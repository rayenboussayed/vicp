"""Duration kinds for timeline values (fframes ``Duration`` parity).

A :class:`Duration` records *how* a length is known, not just how long it is:
a literal number of seconds, a number of frames at some frame rate, the length
of an audio or video file, or ``auto`` (inferred from the scenes). Values are
kept in seconds, so durations authored in frames are converted once, at
construction, and stay correct when combined at another frame rate.

:func:`resolve` turns any kind into seconds once the surrounding context is
available, :func:`add`/:func:`sub` combine durations and :func:`to_frames`
snaps a resolved duration onto an integer frame grid. Framework-free: only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DurationKind = Literal["seconds", "frames", "from_audio", "from_video", "auto"]

_KINDS: tuple[DurationKind, ...] = ("seconds", "frames", "from_audio", "from_video", "auto")


@dataclass
class Duration:
    """A length together with its provenance.

    Attributes:
        kind: How the duration was authored (see :func:`resolve`).
        value: Length in seconds; ``auto`` keeps ``0.0`` because its length is
            only known once the scenes are resolved.
    """

    kind: DurationKind
    value: float


def seconds(s: float) -> Duration:
    """Duration of exactly ``s`` seconds."""
    return Duration(kind="seconds", value=float(s))


def frames(n: float, fps: float) -> Duration:
    """Duration of ``n`` frames at ``fps``, stored as seconds.

    Raises:
        ValueError: ``fps`` is not positive.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return Duration(kind="frames", value=float(n) / fps)


def from_audio(path_len_s: float) -> Duration:
    """Duration of an audio file whose length is ``path_len_s`` seconds."""
    return Duration(kind="from_audio", value=float(path_len_s))


def from_video(path_len_s: float) -> Duration:
    """Duration of a video file whose length is ``path_len_s`` seconds."""
    return Duration(kind="from_video", value=float(path_len_s))


def auto() -> Duration:
    """Duration inferred from the scenes when resolved."""
    return Duration(kind="auto", value=0.0)


def _media_length(d: Duration, context_s: float | None, media: str) -> float:
    length = context_s if context_s is not None else d.value
    if length <= 0:
        raise ValueError(f"{d.kind} duration requires a positive {media} length")
    return length


def resolve(
    d: Duration,
    *,
    fps: float,
    audio_s: float | None = None,
    video_s: float | None = None,
    scene_total_s: float | None = None,
) -> float:
    """Return ``d`` in seconds.

    ``seconds`` and ``frames`` durations already carry their length, and a
    ``from_audio``/``from_video`` duration falls back to the length stored at
    construction when its measured length is not passed. ``auto`` is the sum
    of the scenes, given as ``scene_total_s``.

    Args:
        d: Duration to resolve.
        fps: Frame rate of the target timeline; must be positive.
        audio_s: Measured audio length, overriding the stored one.
        video_s: Measured video length, overriding the stored one.
        scene_total_s: Total length of the scenes, required by ``auto``.

    Returns:
        The duration in seconds.

    Raises:
        ValueError: ``fps`` is not positive, ``auto`` has no
            ``scene_total_s``, or a media duration has no positive length.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if d.kind in ("seconds", "frames"):
        return d.value
    if d.kind == "from_audio":
        return _media_length(d, audio_s, "audio")
    if d.kind == "from_video":
        return _media_length(d, video_s, "video")
    if d.kind == "auto":
        if scene_total_s is None:
            raise ValueError("auto duration requires scene_total_s")
        return scene_total_s
    raise ValueError(f"unknown duration kind {d.kind!r}")


def add(a: Duration, b: Duration) -> Duration:
    """Sum of two durations.

    The result keeps the common kind when both share one, and is a plain
    ``seconds`` duration otherwise. ``auto`` carries no length, so arithmetic
    on it only makes sense after :func:`resolve`.
    """
    if a.kind == b.kind:
        return Duration(kind=a.kind, value=a.value + b.value)
    return Duration(kind="seconds", value=a.value + b.value)


def sub(a: Duration, b: Duration) -> Duration:
    """Difference ``a - b``, with the same kind rules as :func:`add`."""
    if a.kind == b.kind:
        return Duration(kind=a.kind, value=a.value - b.value)
    return Duration(kind="seconds", value=a.value - b.value)


def to_frames(d: Duration, fps: float) -> int:
    """Resolve ``d`` and convert it to whole frames at ``fps``.

    Args:
        d: Duration to convert.
        fps: Frame rate of the target timeline; must be positive.

    Returns:
        The nearest frame count.

    Raises:
        ValueError: As :func:`resolve` (invalid ``fps`` or missing context).
    """
    return round(resolve(d, fps=fps) * fps)


def fragment_span(start_s: float, end_s: float) -> float:
    """Seconds covered by a media fragment ``#t=start,end``.

    Args:
        start_s: In point, in seconds.
        end_s: Out point, in seconds.

    Returns:
        ``end_s - start_s``.

    Raises:
        ValueError: ``end_s`` is not after ``start_s`` (an inverted fragment).
    """
    if end_s <= start_s:
        raise ValueError(f"media fragment out point {end_s}s must be after its start {start_s}s")
    return end_s - start_s


def clamp_duration(start_s: float, end_s: float | None, duration_s: float) -> float:
    """Cap ``duration_s`` to the span between ``start_s`` and an optional out point.

    Args:
        start_s: In point, in seconds.
        end_s: Out point, in seconds; ``None`` leaves the duration uncapped.
        duration_s: Wanted duration, in seconds.

    Returns:
        ``duration_s``, or the fragment span when that is shorter.

    Raises:
        ValueError: ``end_s`` is set but not after ``start_s``.
    """
    if end_s is None:
        return duration_s
    return min(duration_s, fragment_span(start_s, end_s))


def to_dict(d: Duration) -> dict[str, object]:
    """Serialise ``d`` to a plain, JSON-friendly dict."""
    return {"kind": d.kind, "value": d.value}


def from_dict(data: dict[str, object]) -> Duration:
    """Build a :class:`Duration` from a dict produced by :func:`to_dict`.

    Raises:
        ValueError: ``kind`` is not a known duration kind or ``value`` is not
            a number.
    """
    kind = data.get("kind")
    value = data.get("value")
    if kind not in _KINDS:
        raise ValueError(f"unknown duration kind {kind!r}; expected one of {', '.join(_KINDS)}")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"duration value must be a number, got {value!r}")
    return Duration(kind=kind, value=float(value))
