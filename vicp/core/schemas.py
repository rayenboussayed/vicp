"""Pydantic schemas shared by the MCP tools, the renderer and the dashboard.

The :class:`Timeline` is the single source of truth for a video: integer frames at a fixed fps, positions and
sizes as fractions of the frame (so one layout serves 16:9 and 9:16), and every motion a pure function of the
frame index, so a render is reproducible and verifiable frame by frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from .duration import clamp_duration
from .volume import VolumePoint, validate_points

Color = Annotated[str, Field(pattern=r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", examples=["#ffcc00", "#00000080"])]
AssetRef = Annotated[str, Field(min_length=1, max_length=200, description="Session asset name or 'sha256:<hex>'")]
# Playback speed of a video source: 0.1x (slow motion) to 100x (timelapse).
VIDEO_SPEED_MIN = 0.1
VIDEO_SPEED_MAX = 100.0
Ease = Literal[
    "linear",
    "inQuad",
    "outQuad",
    "inOutQuad",
    "inCubic",
    "outCubic",
    "inOutCubic",
    "inQuart",
    "outQuart",
    "inOutQuart",
    "inExpo",
    "outExpo",
    "inOutExpo",
    "inSine",
    "outSine",
    "inOutSine",
    "inBack",
    "outBack",
    "inOutBack",
    "outElastic",
    "outBounce",
    "smoothstep",
    "step",
]
MotionType = Literal[
    "pop",
    "fade",
    "slide_left",
    "slide_right",
    "slide_up",
    "slide_down",
    "zoom_in",
    "zoom_out",
    "spin",
    "drop",
    "wipe_left",
    "wipe_right",
    "wipe_up",
    "wipe_down",
    "blur",
]
IdleType = Literal["float", "bounce", "wobble", "pulse", "drift", "shake", "spin", "audio"]
# How a layer mixes into what is under it; the functions live in vicp.core.media.blend.BLEND_MODES.
BlendMode = Literal[
    "normal",
    "multiply",
    "screen",
    "overlay",
    "add",
    "subtract",
    "difference",
    "darken",
    "lighten",
]
TransitionType = Literal[
    "flash",
    "light_streak",
    "wipe",
    "whip",
    "glitch",
    "zoom_punch",
    "fade_black",
    "circle",
    "pixelate",
    "shake",
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Word(Strict):
    """One word with its timing in seconds, as produced by speech-to-text."""

    w: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class Transform(Strict):
    x: float = Field(0.5, description="Anchor position, fraction of frame width")
    y: float = Field(0.5, description="Anchor position, fraction of frame height")
    anchor: tuple[float, float] = Field((0.5, 0.5), description="Point of the layer placed at (x, y), fractions")
    width: float | None = Field(None, gt=0, description="Target width, fraction of frame width")
    height: float | None = Field(None, gt=0, description="Target height, fraction of frame height")
    fit: Literal["contain", "cover", "stretch"] = "contain"
    scale: float = Field(1.0, ge=0)
    rotation: float = Field(0.0, description="Degrees, counter-clockwise")
    rotation_x: float = Field(
        0.0, allow_inf_nan=False, description="3D tilt around the horizontal axis, degrees (CSS rotateX)"
    )
    rotation_y: float = Field(
        0.0, allow_inf_nan=False, description="3D turn around the vertical axis, degrees (CSS rotateY)"
    )
    z: float = Field(
        0.0,
        allow_inf_nan=False,
        description="Depth towards the viewer, pixels; scales the layer by 1 + z/1000 (CSS translateZ)",
    )
    opacity: float = Field(1.0, ge=0, le=1)


class Keyframe(Strict):
    f: int = Field(ge=0, description="Frame, relative to the layer start")
    x: float | None = None
    y: float | None = None
    scale: float | None = Field(None, ge=0)
    rotation: float | None = None
    opacity: float | None = Field(None, ge=0, le=1)
    ease: Ease = Field("inOutCubic", description="Ease of the segment that ends at this keyframe")


class Motion(Strict):
    type: MotionType
    frames: int = Field(6, ge=1, le=600)
    ease: Ease | None = None


class Idle(Strict):
    type: IdleType
    amount: float = Field(1.0, ge=0, le=10)
    speed: float = Field(1.0, gt=0, le=20)
    seed: int = 0
    audio: AssetRef | None = Field(None, description="Audio asset driving the 'audio' idle (voice bounce)")


class Effect(Strict):
    name: str = Field(description="An entry of the effects catalog (see the catalog tool)")
    params: dict[str, Any] = Field(default_factory=dict)


class ImageSource(Strict):
    kind: Literal["image"] = "image"
    asset: AssetRef


class VideoSource(Strict):
    kind: Literal["video"] = "video"
    asset: AssetRef
    start_s: float = Field(0.0, ge=0, description="Offset into the source")
    end_s: float | None = Field(None, description="Out point into the source (exclusive); default: to the end")
    speed: float = Field(
        1.0,
        ge=VIDEO_SPEED_MIN,
        le=VIDEO_SPEED_MAX,
        description="Playback speed in [0.1, 100]; 2 plays twice as fast, 0.5 half as fast",
    )
    reverse: bool = Field(False, description="Play the fragment backwards (from end_s down to start_s)")
    loop: bool = False
    audio: bool = Field(True, description="Mix the clip's own sound")
    volume_db: float = 0.0

    def clamped_duration(self, duration_s: float) -> float:
        """``duration_s`` of source capped to ``[start_s, end_s)``.

        Args:
            duration_s: Wanted duration, in source seconds.

        Returns:
            The wanted duration, or the fragment span when that is shorter.

        Raises:
            ValueError: the out point is not after the start (an inverted fragment).
        """
        return clamp_duration(self.start_s, self.end_s, duration_s)


class AudioSource(Strict):
    """An audio asset under the picture (a film.html audio clip); it draws no pixels."""

    kind: Literal["audio"] = "audio"
    asset: AssetRef
    volume_db: float = Field(0.0, ge=-60, le=24)


class ColorSource(Strict):
    kind: Literal["color"] = "color"
    color: Color


class GradientSource(Strict):
    kind: Literal["gradient"] = "gradient"
    colors: list[Color] = Field(min_length=2, max_length=8)
    angle: float = 90.0
    speed: float = Field(0.0, description="Degrees per second the gradient turns")


class TextSource(Strict):
    kind: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=2000)
    font: str | None = Field(None, description="Font asset name or installed family; default: a face covering the text")
    size: float = Field(0.08, gt=0, le=1, description="Font size, fraction of frame height")
    color: Color = "#ffffff"
    stroke: float = Field(0.0, ge=0, le=0.5, description="Outline width, fraction of font size")
    stroke_color: Color = "#000000"
    glow: Color | None = None
    glow_radius: float = Field(0.25, ge=0, le=2, description="Fraction of font size")
    align: Literal["left", "center", "right"] = "center"
    max_width: float = Field(0.9, gt=0, le=1, description="Wrap width, fraction of frame width")
    line_spacing: float = Field(1.15, gt=0.5, le=3)
    direction: Literal["auto", "ltr", "rtl"] = "auto"
    background: Color | None = Field(None, description="Rounded pill behind the text")
    typewriter_frames: int | None = Field(None, ge=1, description="Reveal characters over this many frames")


class PageSource(Strict):
    """A web page or nested film (a film.html iframe); it needs a browser to render."""

    kind: Literal["page"] = "page"
    url: str = Field(min_length=1, max_length=2000)


class ShapeSource(Strict):
    kind: Literal["shape"] = "shape"
    shape: Literal["rect", "rounded", "circle", "ellipse", "triangle", "star", "arrow", "line", "ring"]
    width: float = Field(0.2, gt=0, le=4, description="Fraction of frame width")
    height: float = Field(0.2, gt=0, le=4, description="Fraction of frame height")
    color: Color = "#ffffff"
    outline: Color | None = None
    outline_width: float = Field(0.0, ge=0, le=0.5, description="Fraction of the shorter side")
    radius: float = Field(0.2, ge=0, le=0.5, description="Corner radius for 'rounded', fraction of the shorter side")
    points: int = Field(5, ge=3, le=24, description="Points of a star")


class ParticlesSource(Strict):
    kind: Literal["particles"] = "particles"
    mode: Literal["drift", "rise", "snow", "burst", "sparkle"] = "drift"
    count: int = Field(60, ge=1, le=2000)
    color: Color = "#ffffff80"
    size: tuple[float, float] = Field((2.0, 10.0), description="Radius range in pixels at 1080p")
    speed: float = Field(1.0, gt=0, le=20)
    seed: int = 0


Source = Annotated[
    ImageSource
    | VideoSource
    | AudioSource
    | ColorSource
    | GradientSource
    | TextSource
    | PageSource
    | ShapeSource
    | ParticlesSource,
    Field(discriminator="kind"),
]


class Layer(Strict):
    id: str = Field(min_length=1, max_length=64)
    start_f: int = Field(ge=0)
    end_f: int = Field(gt=0, description="Exclusive")
    z: int = 0
    source: Source
    enabled: bool = Field(True, description="Draw and mix this layer; a disabled layer keeps its timing")
    transform: Transform = Field(default_factory=Transform)
    keyframes: list[Keyframe] = Field(default_factory=list)
    enter: Motion | None = None
    exit: Motion | None = None
    idle: Idle | None = None
    effects: list[Effect] = Field(default_factory=list)
    blend: BlendMode = Field(
        "normal",
        validation_alias=AliasChoices("blend", "blend_mode"),
        description="How the layer mixes into the layers under it (see BLEND_MODES in vicp.core.media.blend)",
    )
    volume_points: list[VolumePoint] = Field(
        default_factory=list, description="Gain automation of the layer's sound, frames relative to start_f"
    )

    @property
    def blend_mode(self) -> BlendMode:
        """The layer's blend mode; ``blend`` is the stored field name, kept for compatibility."""
        return self.blend

    @model_validator(mode="after")
    def _order(self) -> Layer:
        if self.end_f <= self.start_f:
            raise ValueError(f"layer {self.id}: end_f must be greater than start_f")
        self.keyframes.sort(key=lambda k: k.f)
        validate_points(self.volume_points)
        return self


class Transition(Strict):
    at_f: int = Field(ge=0, description="Frame the transition is centred on (usually a cut)")
    type: TransitionType
    frames: int = Field(8, ge=2, le=120)
    color: Color = "#ffffff"
    direction: Literal["left", "right", "up", "down"] = "right"
    seed: int = 0


class AudioTrack(Strict):
    asset: AssetRef
    start_f: int = Field(0, ge=0)
    role: Literal["voice", "music", "sfx"] = "sfx"
    volume_db: float = Field(0.0, ge=-60, le=24)
    fade_in_s: float = Field(0.0, ge=0)
    fade_out_s: float = Field(0.0, ge=0)
    trim_start_s: float = Field(0.0, ge=0)
    duration_s: float | None = Field(None, gt=0)
    loop: bool = False
    effects: list[Effect] = Field(default_factory=list)


class Ducking(Strict):
    enabled: bool = True
    depth_db: float = Field(-12.0, le=0, description="Music gain while the voice speaks")
    attack_s: float = Field(0.05, gt=0)
    release_s: float = Field(0.35, gt=0)


class Captions(Strict):
    words: AssetRef | list[Word] = Field(description="Word timings: a JSON asset from stt, or inline")
    font: str | None = None
    size: float = Field(0.05, gt=0, le=0.3, description="Fraction of frame height")
    color: Color = "#ffffff"
    highlight: Color = "#ffcc33"
    stroke: float = Field(0.12, ge=0, le=0.5)
    y: float = Field(0.82, ge=0, le=1, description="Vertical centre of the caption line")
    max_words: int = Field(4, ge=1, le=12)
    max_gap_s: float = Field(0.35, gt=0)


@dataclass
class TimelineScene:
    """A named frame range of a timeline; ``end_f`` is exclusive.

    Scenes are optional: when a Timeline carries none, :func:`vicp.core.timeline_edit.derived_scenes`
    splits the timeline at gaps in layer activity instead.
    """

    start_f: int
    end_f: int
    name: str = ""


class Timeline(Strict):
    fps: int = Field(30, ge=1, le=120)
    width: int = Field(1920, ge=16, le=7680)
    height: int = Field(1080, ge=16, le=7680)
    duration_f: int = Field(ge=1)
    background: Color = "#101018"
    layers: list[Layer] = Field(default_factory=list)
    transitions: list[Transition] = Field(default_factory=list)
    audio: list[AudioTrack] = Field(default_factory=list)
    ducking: Ducking = Field(default_factory=Ducking)
    captions: Captions | None = None
    scenes: list[TimelineScene] = Field(
        default_factory=list, description="Explicit scene ranges; empty derives them from layer activity"
    )
    loudness_lufs: float | None = Field(None, ge=-40, le=-5, description="Default: the server's runtime setting")
    grade: str | None = Field(
        None,
        max_length=400,
        description="LUT file (.cube/.ctf/.clf) the render applies to the picture; the file must exist when set",
    )

    @model_validator(mode="after")
    def _check(self) -> Timeline:
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even (yuv420p)")
        if self.grade is not None and not Path(self.grade).is_file():
            raise ValueError(f"grade: LUT file not found: {self.grade}")
        ids = [layer.id for layer in self.layers]
        if len(ids) != len(set(ids)):
            raise ValueError("layer ids must be unique")
        previous: TimelineScene | None = None
        for index, scene in enumerate(self.scenes):
            if scene.end_f <= scene.start_f:
                raise ValueError(f"scenes[{index}]: end_f must be greater than start_f")
            if scene.start_f < 0 or scene.end_f > self.duration_f:
                raise ValueError(f"scenes[{index}]: must lie within [0, duration_f]")
            if previous is not None:
                if scene.start_f < previous.start_f:
                    raise ValueError("scenes must be sorted by start_f")
                if scene.start_f < previous.end_f:
                    raise ValueError("scenes must not overlap")
            previous = scene
        return self

    @property
    def duration_s(self) -> float:
        return self.duration_f / self.fps
