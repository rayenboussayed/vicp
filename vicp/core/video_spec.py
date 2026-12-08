"""The fframes ``Video`` contract: a video's spec and the per-frame context.

A :class:`VideoSpec` describes what a video *is* - frame rate, pixel size,
background, length and the audio mixed under it. A :class:`FrameContext` is
what one frame *sees*: the spec, the frame index (clamped into the video), its
time in seconds, and the media a scene may load at that frame, confined to a
media directory so a name can never read outside it.

Pure Python, standard library only: no fframes, no framework, no ffmpeg.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Final, Protocol, runtime_checkable

from .lottie import LottieAnimation, duration_s, parse_lottie, render_frame
from .palettes import validate_hex
from .scene_graph import Scene, ScenePlan
from .subtitle_sync import Cue, parse_vtt, subtitle_phrase
from .svg_scene import render as render_svg
from .transcript import parse_transcript

__all__ = [
    "FrameContext",
    "SpecVideo",
    "Video",
    "VideoSpec",
    "duration_frames",
    "frame_context",
    "lottie_duration",
    "reverse_range",
    "reversed_source_frames",
    "text_context",
    "to_dict",
    "validate",
    "validate_video",
]

_IMAGE_EXTS: Final[tuple[str, ...]] = (".png", ".jpg", ".webp")
_AUDIO_EXTS: Final[tuple[str, ...]] = (".wav", ".mp3", ".m4a")
_SUBTITLE_EXTS: Final[tuple[str, ...]] = (".srt", ".vtt")
_VIDEO_EXTS: Final[tuple[str, ...]] = (".mp4", ".mov", ".webm")
_LOTTIE_EXTS: Final[tuple[str, ...]] = (".json",)


@dataclass
class VideoSpec:
    """Everything a render needs to know about a video before it draws a frame.

    Attributes:
        fps: Frames per second; must be positive.
        width: Frame width in pixels; must be positive.
        height: Frame height in pixels; must be positive.
        background: Canvas fill as a hex color (``#rgb``, ``#rrggbb`` or ``#rrggbbaa``).
        duration_s: Length in seconds; must be positive.
        audio_path: Soundtrack file mixed under the video, if any.
    """

    fps: float
    width: int
    height: int
    background: str
    duration_s: float
    audio_path: str | None


@dataclass
class FrameContext:
    """What one frame of a video sees while it is drawn.

    Attributes:
        spec: The video being rendered.
        index: Frame number, already clamped to ``[0, duration_frames - 1]``.
        seconds: Time of the frame, ``index / fps``.
        media_dir: Directory media names resolve inside, if the scene has one.
        scene_name: Name of the scene the frame belongs to, for labels and logs.
    """

    spec: VideoSpec
    index: int
    seconds: float
    media_dir: str | None = None
    scene_name: str | None = None

    def get_image(self, name: str) -> str | None:
        """Absolute path of image ``name`` (``.png``/``.jpg``/``.webp``), or ``None``."""
        return self._resolve(name, _IMAGE_EXTS)

    def get_audio(self, name: str) -> str | None:
        """Absolute path of audio ``name`` (``.wav``/``.mp3``/``.m4a``), or ``None``."""
        return self._resolve(name, _AUDIO_EXTS)

    def get_subtitles(self, name: str) -> str | None:
        """Absolute path of subtitles ``name`` (``.srt``/``.vtt``), or ``None``."""
        return self._resolve(name, _SUBTITLE_EXTS)

    def get_subtitle_phrase(self, name: str, frame: int | None = None, lookahead_s: float = 1.5) -> str | None:
        """Text of the subtitle cues around ``frame`` in subtitles ``name``, or ``None``.

        Resolves exactly like :meth:`get_subtitles` and parses the file by
        extension: ``.vtt`` with :func:`vicp.core.subtitle_sync.parse_vtt`,
        ``.srt`` with :func:`vicp.core.transcript.parse_transcript`. The time is
        ``frame / fps`` (``frame`` defaults to this context's index), and the
        phrase is every cue overlapping ``[t, t + lookahead_s]`` joined in start
        order. A negative ``lookahead_s`` is clamped to 0 rather than raising.
        A file that is missing, unreadable, malformed or empty - or a time with
        no cue around it - reads as ``None``.
        """
        path = self.get_subtitles(name)
        if path is None:
            return None
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        cues = _parse_subtitle_cues(Path(path).suffix, text)
        if not cues:
            return None
        index = self.index if frame is None else frame
        phrase = subtitle_phrase(cues, _frame_seconds(self.spec, index), max(0.0, lookahead_s))
        return phrase or None

    def get_video(self, name: str) -> str | None:
        """Absolute path of video ``name`` (``.mp4``/``.mov``/``.webm``), or ``None``."""
        return self._resolve(name, _VIDEO_EXTS)

    def get_video_synced(self, name: str, frame: int) -> str | None:
        """Video ``name`` as ``"<path>#t=<seconds>"`` for ``frame``, or ``None``.

        Resolves exactly like :meth:`get_video` (same extension allow-list and
        confinement to ``media_dir``) and appends the media-fragment timestamp
        of ``frame`` at ``spec.fps``, so a player can seek straight to it.
        Negative frames read as frame 0; an unusable fps reads as second 0.
        """
        path = self.get_video(name)
        if path is None:
            return None
        return f"{path}#t={_frame_seconds(self.spec, max(0, frame))}"

    def get_lottie(self, name: str, frame: int | None = None) -> str | None:
        """SVG markup of Lottie animation ``name`` at ``frame``, or ``None``.

        Resolves exactly like the other ``get_*`` helpers, with ``.json`` as the
        only allowed extension, then parses the file as a Lottie animation and
        renders one frame of it. ``frame`` defaults to this context's frame index
        and is clamped into the animation's own frame range rather than raising.
        A file that is missing, unreadable, not JSON or not a usable Lottie
        document reads as ``None``.
        """
        path = self._resolve(name, _LOTTIE_EXTS)
        if path is None:
            return None
        try:
            anim = parse_lottie(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
        index = self.index if frame is None else frame
        return render_svg(render_frame(anim, _clamp_lottie_frame(anim, index)))

    def _resolve(self, name: str, extensions: tuple[str, ...]) -> str | None:
        """Resolve ``name`` inside ``media_dir`` against a per-kind extension allow-list.

        Empty names, absolute paths (posix or Windows) and any ``..`` component
        are rejected outright. The resolved candidate must stay under the
        resolved media directory (so a symlink cannot escape), carry an allowed
        extension and exist as a file. A name without an extension is tried
        with each allowed extension in order.

        Returns:
            The absolute path of the media file, or ``None``.
        """
        if self.media_dir is None or not name:
            return None
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or PureWindowsPath(name).is_absolute():
            return None
        root = Path(self.media_dir).resolve()
        candidates = (name,) if relative.suffix else tuple(f"{name}{ext}" for ext in extensions)
        for candidate_name in candidates:
            if Path(candidate_name).suffix.lower() not in extensions:
                continue
            candidate = (root / candidate_name).resolve()
            if not candidate.is_relative_to(root):
                return None
            if candidate.is_file():
                return str(candidate)
        return None


@runtime_checkable
class Video(Protocol):
    """What every video offers: its format, length, soundtrack and frames.

    A structural contract over :class:`VideoSpec` and :class:`FrameContext`:
    anything with these attributes and methods is a video, so callers can
    depend on the protocol instead of one concrete class. Runtime-checkable,
    so ``isinstance(video, Video)`` works - it checks that the members exist,
    not their types.

    Attributes:
        fps: Frames per second.
        width: Frame width in pixels.
        height: Frame height in pixels.
        background: Canvas fill as a hex color.
    """

    fps: float
    width: int
    height: int
    background: str

    def duration(self) -> float:
        """Length of the video in seconds."""
        ...

    def audio(self) -> str | None:
        """Soundtrack file mixed under the video, if any."""
        ...

    def render_frame(self, frame: int) -> Any:
        """What frame ``frame`` draws - a :class:`FrameContext` by default."""
        ...

    def define_scenes(self) -> Any:
        """The video's scenes - a :class:`ScenePlan` by default."""
        ...


@dataclass
class SpecVideo(VideoSpec):
    """A :class:`VideoSpec` that implements the :class:`Video` protocol.

    The spec already carries the format, length and soundtrack; this adds the
    protocol methods and an optional scene list.

    Attributes:
        scenes: Scenes to lay out, in playback order; empty means no plan.
    """

    scenes: list[Scene] = field(default_factory=list)

    def duration(self) -> float:
        """Length of the video in seconds, from ``duration_s``."""
        return self.duration_s

    def audio(self) -> str | None:
        """Soundtrack mixed under the video, if any, from ``audio_path``."""
        return self.audio_path

    def render_frame(self, frame: int) -> FrameContext:
        """Context for frame ``frame``, clamped into the video's frame range.

        This returns what a frame *sees* - spec, index, seconds, media dir -
        and the actual drawing is the subclass's job: a real video component
        overrides this method and paints the frame from that context.
        """
        return frame_context(self, frame)

    def define_scenes(self) -> ScenePlan:
        """The video's scenes: a plan over ``scenes``, or an empty plan."""
        if not self.scenes:
            return ScenePlan()
        return ScenePlan(scenes=list(self.scenes), total_s=max(scene.end_s for scene in self.scenes))


def duration_frames(spec: VideoSpec) -> int:
    """Return the spec's length in whole frames: ``duration_s * fps``, rounded.

    An unusable spec (non-finite or non-positive fps/duration) is zero frames
    long instead of raising, so callers can run :func:`validate` separately.
    """
    if not (math.isfinite(spec.fps) and math.isfinite(spec.duration_s)) or spec.fps <= 0 or spec.duration_s <= 0:
        return 0
    return max(0, round(spec.duration_s * spec.fps))


def lottie_duration(anim: LottieAnimation) -> float:
    """Length of a Lottie animation in seconds.

    A thin alias of :func:`vicp.core.lottie.duration_s` so callers of the Video
    contract do not need to import the Lottie module themselves.
    """
    return duration_s(anim)


def validate(spec: VideoSpec) -> list[str]:
    """Return one message per problem with ``spec`` (empty when it is usable).

    Checks that fps, width, height and duration are positive (fps and duration
    finite) and that the background is a hex color.
    """
    errors: list[str] = []
    if not math.isfinite(spec.fps) or spec.fps <= 0:
        errors.append(f"fps must be positive and finite, got {spec.fps!r}")
    if spec.width <= 0:
        errors.append(f"width must be positive, got {spec.width}")
    if spec.height <= 0:
        errors.append(f"height must be positive, got {spec.height}")
    if not math.isfinite(spec.duration_s) or spec.duration_s <= 0:
        errors.append(f"duration_s must be positive and finite, got {spec.duration_s!r}")
    if not validate_hex(spec.background):
        errors.append(f"background must be a hex color like #rrggbb, got {spec.background!r}")
    return errors


def validate_video(v: Video) -> list[str]:
    """Return one message per problem with ``v`` (empty when it is usable).

    Checks the :class:`Video` protocol surface - fps, width, height,
    background and duration - by reusing :func:`validate` on a
    :class:`VideoSpec` built from it, so any video implementation can be
    checked, not just a :class:`SpecVideo`.
    """
    return validate(
        VideoSpec(
            fps=v.fps,
            width=v.width,
            height=v.height,
            background=v.background,
            duration_s=v.duration(),
            audio_path=v.audio(),
        )
    )


def _frame_seconds(spec: VideoSpec, frame: int) -> float:
    """Seconds of ``frame`` at the spec's fps; 0.0 when the fps is unusable."""
    return frame / spec.fps if math.isfinite(spec.fps) and spec.fps > 0 else 0.0


def _parse_subtitle_cues(suffix: str, text: str) -> list[Cue]:
    """Cue list of a subtitle body: WebVTT through the VTT parser, anything else as SRT."""
    if suffix.lower() == ".vtt":
        return parse_vtt(text)
    return [Cue(start_s=cue.start_s, end_s=cue.end_s, text=cue.text) for cue in parse_transcript(text)]


def _clamp_lottie_frame(anim: LottieAnimation, frame: int) -> int:
    """``frame`` clamped into the animation's ``[in_frame, out_frame)`` range.

    An animation with an empty or inverted range clamps to its first frame
    instead of raising, so a broken document still renders (as an empty canvas).
    """
    first = anim.in_frame
    last = max(first, anim.out_frame - 1)
    return min(max(frame, first), last)


def frame_context(
    spec: VideoSpec,
    index: int,
    *,
    media_dir: str | None = None,
    scene_name: str | None = None,
) -> FrameContext:
    """Build the context for frame ``index``, clamped into the video.

    Negative indices become frame 0 and indices past the end become the last
    frame. A spec with no frames (invalid fps or duration) clamps to 0 and
    reports ``seconds=0.0`` rather than dividing by zero.
    """
    last = max(0, duration_frames(spec) - 1)
    clamped = min(max(index, 0), last)
    return FrameContext(
        spec=spec, index=clamped, seconds=_frame_seconds(spec, clamped), media_dir=media_dir, scene_name=scene_name
    )


def reverse_range(start_f: int, end_f: int) -> list[int]:
    """Frame indices of the half-open range ``[start_f, end_f)``, last frame first.

    Args:
        start_f: First frame of the range (inclusive).
        end_f: End frame of the range (exclusive), like :func:`range`.

    Returns:
        ``[end_f - 1, ..., start_f]``; an empty list when the range is empty.

    Raises:
        ValueError: ``start_f`` is greater than ``end_f``.
    """
    if start_f > end_f:
        raise ValueError(f"start_f must be <= end_f, got {start_f} > {end_f}")
    return list(range(end_f - 1, start_f - 1, -1))


def reversed_source_frames(source_start_f: int, source_end_f: int, local_f: int) -> int:
    """Source frame shown at local frame ``local_f`` when a range plays backwards.

    Local frame 0 is the range's last frame and the range's last local frame is
    its first, the exact inverse of indexing :func:`reverse_range`.

    Args:
        source_start_f: First frame of the source range (inclusive).
        source_end_f: End frame of the source range (exclusive).
        local_f: Frame offset into the reversed range, ``0 <= local_f < source_end_f - source_start_f``.

    Returns:
        The source frame index, ``source_end_f - 1 - local_f``.

    Raises:
        ValueError: The range is inverted or ``local_f`` is outside it.
    """
    if source_start_f > source_end_f:
        raise ValueError(f"source_start_f must be <= source_end_f, got {source_start_f} > {source_end_f}")
    length = source_end_f - source_start_f
    if not 0 <= local_f < length:
        raise ValueError(f"local_f must be in [0, {length}), got {local_f}")
    return source_end_f - 1 - local_f


def text_context(ctx: FrameContext, text: str) -> dict[str, str]:
    """Frame metadata as strings, for text templates drawn on this frame.

    Returns ``text`` (the text itself), ``timecode`` (``HH:MM:SS.mmm``),
    ``frame_label`` (``Frame <n>``) and ``scene`` (the scene name or ``""``).
    """
    return {
        "text": text,
        "timecode": _timecode(ctx.seconds),
        "frame_label": f"Frame {ctx.index}",
        "scene": ctx.scene_name or "",
    }


def _timecode(seconds: float) -> str:
    """``HH:MM:SS.mmm`` for ``seconds``; negative or non-finite values read as zero."""
    total_ms = max(0, round(seconds * 1000)) if math.isfinite(seconds) else 0
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def to_dict(spec: VideoSpec) -> dict[str, object]:
    """Serialise ``spec`` to a plain, JSON-friendly dict."""
    return {
        "fps": spec.fps,
        "width": spec.width,
        "height": spec.height,
        "background": spec.background,
        "duration_s": spec.duration_s,
        "audio_path": spec.audio_path,
    }
