"""Duration kinds for timeline values (fframes ``Duration`` parity).

A :class:`Duration` records *how* a length is known, not just how long it is:
a literal number of seconds, a number of frames at some frame rate, the length
of an audio or video file, or ``auto`` (inferred from the scenes). Values are
kept in seconds, so durations authored in frames are converted once, at
construction, and stay correct when combined at another frame rate.

:func:`resolve` turns any kind into seconds once the surrounding context is
available, :func:`add`/:func:`sub` combine durations and :func:`to_frames`
snaps a resolved duration onto an integer frame grid.

:class:`AudioTimestamp` is the audio-placement counterpart: a position on the
timeline authored as a second, a frame, a wall-clock time, the end of the audio
or the audio's full duration. :func:`resolve_ts` turns it into seconds given
the timeline ``fps`` and the measured audio length. Framework-free: only the
standard library and other ``vicp.core`` helpers are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from vicp.core import source_media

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


def probe_duration(path: str, ffprobe: str = "ffprobe") -> Duration:
    """Measure a media file's length with ffprobe.

    A file with a video stream becomes a ``from_video`` duration, an
    audio-only file a ``from_audio`` one.

    Args:
        path: Media file to probe.
        ffprobe: ffprobe executable to run.

    Returns:
        The measured duration, tagged with the stream it was read from.

    Raises:
        ValueError: The file cannot be read or has no audio or video stream.
    """
    facts = source_media.probe(path, ffprobe=ffprobe)
    if not facts.get("ok"):
        raise ValueError(f"could not probe duration of {path!r}")
    has_video = facts.get("video") is not None
    if not has_video and facts.get("audio") is None:
        raise ValueError(f"no audio or video stream in {path!r}")
    length = float(facts.get("duration_s") or 0.0)
    return from_video(length) if has_video else from_audio(length)


def resolve_media(d: Duration, path: str, *, fps: float) -> float:
    """Resolve ``d`` in seconds, probing ``path`` when it carries no media length.

    ``from_audio``/``from_video`` durations created without a measured length
    (``value <= 0``) are filled from :func:`probe_duration`; a positive stored
    length is used as-is, so a resolved duration never re-probes the file.
    Other kinds resolve exactly as :func:`resolve` does.

    Args:
        d: Duration to resolve.
        path: Media file probed for a missing ``from_audio``/``from_video`` length.
        fps: Frame rate of the target timeline; must be positive.

    Returns:
        The duration in seconds.

    Raises:
        ValueError: As :func:`resolve`, or when ``path`` cannot be probed.
    """
    if d.kind in ("from_audio", "from_video") and d.value <= 0:
        probed = probe_duration(path).value
        if d.kind == "from_audio":
            return resolve(d, fps=fps, audio_s=probed)
        return resolve(d, fps=fps, video_s=probed)
    return resolve(d, fps=fps)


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


AudioTimestampKind = Literal["second", "frame", "time", "eof", "duration_of_audio"]

_TS_KINDS: tuple[AudioTimestampKind, ...] = ("second", "frame", "time", "eof", "duration_of_audio")


@dataclass
class AudioTimestamp:
    """A position or length on an audio timeline together with its provenance.

    Attributes:
        kind: How the timestamp was authored (see :func:`resolve_ts`).
        value: Seconds for ``second``/``time``, a frame count for ``frame``,
            and ``0.0`` for ``eof``/``duration_of_audio``, whose length is only
            known from the audio context.
    """

    kind: AudioTimestampKind
    value: float


def second(s: float) -> AudioTimestamp:
    """Timestamp exactly ``s`` seconds into the timeline."""
    return AudioTimestamp(kind="second", value=float(s))


def frame(n: float, fps: float) -> AudioTimestamp:
    """Timestamp at frame ``n``, resolved against a timeline's frame rate.

    The frame count is kept as-is in ``value``; :func:`resolve_ts` divides it
    by the target timeline ``fps``, so the same timestamp can land at different
    seconds on timelines with different rates.

    Args:
        n: Frame index.
        fps: Frame rate the frame index was authored at; must be positive.

    Returns:
        The ``frame`` timestamp.

    Raises:
        ValueError: ``fps`` is not positive.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return AudioTimestamp(kind="frame", value=float(n))


def time(t: float) -> AudioTimestamp:
    """Timestamp at ``t`` seconds, read like a wall-clock position."""
    return AudioTimestamp(kind="time", value=float(t))


def eof() -> AudioTimestamp:
    """Timestamp at the end of the audio being placed."""
    return AudioTimestamp(kind="eof", value=0.0)


def duration_of_audio() -> AudioTimestamp:
    """Timestamp at the full duration of the audio being placed."""
    return AudioTimestamp(kind="duration_of_audio", value=0.0)


def resolve_ts(ts: AudioTimestamp, *, fps: float, audio_duration_s: float | None = None) -> float:
    """Return ``ts`` in seconds.

    ``second`` and ``time`` already carry seconds, ``frame`` is divided by
    ``fps``, and ``eof``/``duration_of_audio`` both resolve to the measured
    ``audio_duration_s``.

    Args:
        ts: Timestamp to resolve.
        fps: Frame rate of the target timeline; must be positive.
        audio_duration_s: Measured length of the audio, required by ``eof``
            and ``duration_of_audio``.

    Returns:
        The timestamp in seconds.

    Raises:
        ValueError: ``fps`` is not positive, or an audio-relative timestamp
            has no ``audio_duration_s``.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if ts.kind in ("second", "time"):
        return ts.value
    if ts.kind == "frame":
        return ts.value / fps
    if ts.kind in ("eof", "duration_of_audio"):
        if audio_duration_s is None:
            raise ValueError(f"{ts.kind} timestamp requires audio_duration_s")
        return audio_duration_s
    raise ValueError(f"unknown timestamp kind {ts.kind!r}")


def compare(a: AudioTimestamp, b: AudioTimestamp, *, fps: float, audio_duration_s: float | None = None) -> int:
    """Compare two timestamps by their resolved seconds.

    Args:
        a: Left timestamp.
        b: Right timestamp.
        fps: Frame rate used to resolve frame timestamps; must be positive.
        audio_duration_s: Measured audio length for ``eof``/``duration_of_audio``.

    Returns:
        ``-1`` when ``a`` resolves before ``b``, ``0`` when they are equal and
        ``1`` when ``a`` resolves after ``b``.

    Raises:
        ValueError: As :func:`resolve_ts`.
    """
    left = resolve_ts(a, fps=fps, audio_duration_s=audio_duration_s)
    right = resolve_ts(b, fps=fps, audio_duration_s=audio_duration_s)
    return (left > right) - (left < right)


def add_ts(
    a: AudioTimestamp, b: AudioTimestamp, *, fps: float, audio_duration_s: float | None = None
) -> AudioTimestamp:
    """Sum of two timestamps, as a ``second`` timestamp of the resolved total.

    Args:
        a: Left timestamp.
        b: Right timestamp.
        fps: Frame rate used to resolve frame timestamps; must be positive.
        audio_duration_s: Measured audio length for ``eof``/``duration_of_audio``.

    Returns:
        ``second(resolve_ts(a) + resolve_ts(b))``.

    Raises:
        ValueError: As :func:`resolve_ts`.
    """
    total = resolve_ts(a, fps=fps, audio_duration_s=audio_duration_s) + resolve_ts(
        b, fps=fps, audio_duration_s=audio_duration_s
    )
    return second(total)


def to_dict(value: Duration | AudioTimestamp) -> dict[str, object]:
    """Serialise a :class:`Duration` or :class:`AudioTimestamp` to a plain, JSON-friendly dict."""
    return {"kind": value.kind, "value": value.value}


def from_dict(data: dict[str, object]) -> Duration | AudioTimestamp:
    """Build a :class:`Duration` or :class:`AudioTimestamp` from :func:`to_dict` output.

    The two ``kind`` vocabularies are disjoint, so the stored kind decides which
    type is rebuilt.

    Raises:
        ValueError: ``kind`` is not a known duration/timestamp kind or ``value``
            is not a number.
    """
    kind = data.get("kind")
    value = data.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"duration value must be a number, got {value!r}")
    if kind in _TS_KINDS:
        return AudioTimestamp(kind=kind, value=float(value))
    if kind not in _KINDS:
        raise ValueError(f"unknown duration kind {kind!r}; expected one of {', '.join(_KINDS)}")
    return Duration(kind=kind, value=float(value))
