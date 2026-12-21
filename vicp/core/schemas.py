"""Pydantic schemas shared by the MCP tools, the renderer and the dashboard.

The :class:`Timeline` is the single source of truth for a video: integer frames at a fixed fps, positions and
sizes as fractions of the frame (so one layout serves 16:9 and 9:16), and every motion a pure function of the
frame index, so a render is reproducible and verifiable frame by frame.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Color = Annotated[str, Field(pattern=r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$", examples=["#ffcc00", "#00000080"])]
AssetRef = Annotated[str, Field(min_length=1, max_length=200, description="Session asset name or 'sha256:<hex>'")]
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


class CubicBezierEase(Strict):
    """CSS ``cubic-bezier(x1, y1, x2, y2)`` easing.

    ``x1``/``x2`` must lie in [0, 1] (so the curve stays a function of time);
    ``y1``/``y2`` may leave [0, 1] to overshoot, as in CSS.
    """

    x1: float = Field(ge=0, le=1)
    y1: float
    x2: float = Field(ge=0, le=1)
    y2: float


class SpringEase(Strict):
    """Damped-spring easing toward 1 (fframes-style), mass/stiffness/damping all > 0.

    When ``duration_s`` is omitted, the segment maps onto the spring's computed
    settle time (the moment it stays within 0.1% of the target). An explicit
    ``duration_s`` shorter than the settle time snaps to the end value at the
    segment boundary (the spring is still overshooting there).
    """

    mass: float = Field(gt=0)
    stiffness: float = Field(gt=0)
    damping: float = Field(gt=0)
    duration_s: float | None = Field(None, gt=0)


# An ease is either a named curve or a parametric spec. Named curves keep
# existing timelines valid; the specs add bezier/spring without new names.
EaseSpec = Ease | CubicBezierEase | SpringEase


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
    opacity: float = Field(1.0, ge=0, le=1)


class Keyframe(Strict):
    f: int = Field(ge=0, description="Frame, relative to the layer start")
    x: float | None = None
    y: float | None = None
    scale: float | None = Field(None, ge=0)
    rotation: float | None = None
    opacity: float | None = Field(None, ge=0, le=1)
    ease: EaseSpec = Field("inOutCubic", description="Ease of the segment that ends at this keyframe")


class Motion(Strict):
    type: MotionType
    frames: int = Field(6, ge=1, le=600)
    ease: EaseSpec | None = None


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
    end_s: float | None = Field(
        None, ge=0, description="End of the source range (seconds); None plays to the end of the asset"
    )
    speed: float = Field(1.0, gt=0, le=16)
    reverse: bool = False
    loop: bool = False
    audio: bool = Field(True, description="Mix the clip's own sound")
    volume_db: float = 0.0

    @model_validator(mode="after")
    def _range(self) -> VideoSource:
        if self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        return self


class LottieSource(Strict):
    kind: Literal["lottie"] = "lottie"
    asset: AssetRef
    speed: float = Field(1.0, gt=0, le=16)
    loop: bool = False
    start_s: float = Field(0.0, ge=0, description="Nothing is drawn before this time (fframes play_lottie start)")


class CompoundSource(Strict):
    """A nested timeline shown as a clip (OpenFilm compound clip).

    Expanded before render by ``vicp.core.compound.expand_compound``: the
    referenced timeline must share this timeline's frame size.
    """

    kind: Literal["compound"] = "compound"
    timeline: str = Field(min_length=1, max_length=128, description="Stored timeline name in the session")
    overlap_f: int = Field(
        0,
        ge=0,
        le=600,
        description="Scene overlap (fframes Overlap::Previous): nested content starts this many frames earlier",
    )


class ColorSource(Strict):
    kind: Literal["color"] = "color"
    color: Color


class GradientSource(Strict):
    kind: Literal["gradient"] = "gradient"
    colors: list[Color] = Field(min_length=2, max_length=8)
    angle: float = 90.0
    speed: float = Field(0.0, description="Degrees per second the gradient turns")


class TextRun(Strict):
    """One inline coloured run of text (Manim MarkupText span)."""

    text: str = Field(min_length=1, max_length=200)
    color: Color = "#ffcc00"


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
    underline: bool = Field(False, description="Draw a line under each text line (Manim Underline)")
    strike: bool = Field(False, description="Draw a line through each text line (Manim Cross)")
    emphasis: list[str] = Field(
        default_factory=list,
        max_length=64,
        description="Words drawn in emphasis_color (Manim t2c)",
    )
    emphasis_color: Color = "#ffcc00"
    highlight: dict[str, Color] = Field(
        default_factory=dict,
        description="Word -> colour map applied like emphasis (Manim t2c)",
    )
    bullets: bool = Field(
        False, description="Prefix each line with a bullet and hang wrapped lines (Manim BulletedList)"
    )
    runs: list[TextRun] = Field(
        default_factory=list,
        max_length=32,
        description="Inline coloured runs repainted at their position; a run spanning wrapped or "
        "newline-split lines paints each piece (CRLF, CR and LF breaks all match the joining space)",
    )


class ShapeSource(Strict):
    kind: Literal["shape"] = "shape"
    shape: Literal[
        "rect",
        "rounded",
        "circle",
        "ellipse",
        "triangle",
        "star",
        "arrow",
        "line",
        "ring",
        "brace",
        "arc",
        "polygon",
        "grid",
        "cross",
        "annulus",
        "sector",
        "polar_grid",
        "elbow",
        "polygram",
        "polyline",
        "double_arrow",
    ]
    width: float = Field(0.2, gt=0, le=4, description="Fraction of frame width")
    height: float = Field(0.2, gt=0, le=4, description="Fraction of frame height")
    color: Color = "#ffffff"
    outline: Color | None = None
    outline_width: float = Field(0.0, ge=0, le=0.5, description="Fraction of the shorter side")
    dash: float | None = Field(
        None, gt=0, le=0.5, description="Draw the outline dashed with this dash length, fraction of the shorter side"
    )
    radius: float = Field(
        0.2, ge=0, le=0.5, description="Corner radius for 'rounded' / hole scale for 'annulus', shorter-side fraction"
    )
    points: int = Field(5, ge=3, le=24, description="Star points, polygon sides, grid cells or polar rings")
    angle: float = Field(90.0, gt=0, le=360, description="Sweep of a 'sector', in degrees")
    step: int = Field(1, ge=1, le=12, description="Polygram density: connect every step-th vertex")
    start_angle: float = Field(200.0, description="Start angle of 'arc', degrees clockwise from 3 o'clock")
    sweep: float = Field(140.0, gt=0, le=360, description="Sweep of 'arc', degrees")
    vertices: list[tuple[float, float]] = Field(
        default_factory=list, max_length=64, description="Points (0..1 of the box) for 'polyline' (Manim Polyline)"
    )
    closed: bool = Field(False, description="Close the 'polyline' path (Manim Polygon)")

    @model_validator(mode="after")
    def _polyline(self) -> ShapeSource:
        if self.shape == "polyline" and len(self.vertices) < 2:
            raise ValueError("polyline needs at least two vertices")
        return self


class PathSource(Strict):
    """An arbitrary vector path (Manim VMobject) from absolute SVG-style commands."""

    kind: Literal["path"] = "path"
    d: str = Field(min_length=1, max_length=4000, description="SVG path data: M/L/H/V/Q/C/Z (absolute)")
    width: float = Field(0.5, gt=0, le=4, description="Box width, fraction of frame width")
    height: float = Field(0.5, gt=0, le=4, description="Box height, fraction of frame height")
    color: Color = "#ffffff"
    fill: bool = Field(False, description="Fill closed subpaths")
    line_width: int = Field(3, ge=1, le=20)


class MathSource(Strict):
    """A rendered math expression (LaTeX/mathtext subset) as a layer."""

    kind: Literal["math"] = "math"
    expression: str = Field(min_length=1, max_length=2000)
    color: Color = "#ffffff"
    size: float = Field(0.1, gt=0, le=1, description="Font size, fraction of frame height")


class PixelFxSource(Strict):
    """A procedural pixel-art effect rendered full-frame."""

    kind: Literal["pixel_fx"] = "pixel_fx"
    effect: Literal["fire", "rain", "snow", "sparkles", "explosion"]
    seed: int = 0


class VisualizerSource(Strict):
    """Audio-reactive full-frame graphics (bars, spectrum or oscilloscope)."""

    kind: Literal["visualizer"] = "visualizer"
    asset: AssetRef
    mode: Literal["bars", "spectrum", "wave"] = "bars"
    bars: int = Field(32, ge=2, le=256)
    color: Color = "#57b4ad"


class NumberSource(Strict):
    """An animated number (Manim DecimalNumber driven by a ValueTracker)."""

    kind: Literal["number"] = "number"
    start: float = 0.0
    end: float = 100.0
    decimals: int = Field(0, ge=0, le=6)
    prefix: str = Field("", max_length=32)
    suffix: str = Field("", max_length=32)
    size: float = Field(0.1, gt=0, le=1, description="Font size, fraction of frame height")
    color: Color = "#ffffff"
    ease: EaseSpec = Field("linear", description="Ease of the value ramp (an eased ValueTracker)")


class ChartSource(Strict):
    """A bar or pie chart with labels (Manim BarChart / pie mobject)."""

    kind: Literal["chart"] = "chart"
    mode: Literal["bar", "pie"] = "bar"
    values: list[float] = Field(min_length=1, max_length=64)
    labels: list[str] = Field(default_factory=list, max_length=64)
    colors: list[Color] = Field(default_factory=list, max_length=8)
    width: float = Field(0.8, gt=0, le=1, description="Chart area, fraction of frame width")
    height: float = Field(0.6, gt=0, le=1, description="Chart area, fraction of frame height")
    size: float = Field(0.03, gt=0, le=0.2, description="Label font size, fraction of frame height")
    show_values: bool = False
    horizontal: bool = Field(False, description="Bars grow sideways from the zero baseline")
    from_values: list[float] = Field(
        default_factory=list,
        max_length=64,
        description="Start values; bars interpolate to ``values`` over the layer (Manim change_bar_values)",
    )

    @model_validator(mode="after")
    def _chart(self) -> ChartSource:
        if self.from_values and len(self.from_values) != len(self.values):
            raise ValueError("from_values must match values in length")
        return self


class GraphSource(Strict):
    """A node-link graph diagram (Manim Graph / DiGraph)."""

    kind: Literal["graph"] = "graph"
    nodes: list[str] = Field(min_length=1, max_length=64)
    edges: list[tuple[str, str]] = Field(default_factory=list, max_length=256)
    layout: Literal["circle", "grid"] = "circle"
    directed: bool = False
    width: float = Field(0.8, gt=0, le=1, description="Diagram area, fraction of frame width")
    height: float = Field(0.8, gt=0, le=1, description="Diagram area, fraction of frame height")
    node_size: float = Field(0.05, gt=0, le=0.3, description="Node radius, fraction of frame height")
    color: Color = "#7aa2ff"
    edge_color: Color = "#c8c8d8"
    label_size: float = Field(0.03, gt=0, le=0.2, description="Node label font size, fraction of frame height")

    @model_validator(mode="after")
    def _graph(self) -> GraphSource:
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError("node names must be unique")
        unknown = {name for edge in self.edges for name in edge if name not in self.nodes}
        if unknown:
            raise ValueError(f"edges reference unknown nodes: {sorted(unknown)}")
        return self


class CodeSource(Strict):
    """A syntax-highlighted code block (Manim Code)."""

    kind: Literal["code"] = "code"
    code: str = Field(min_length=1, max_length=20000)
    language: str = Field("python", max_length=40)
    size: float = Field(0.04, gt=0, le=0.3, description="Font size, fraction of frame height")
    color: Color = "#e6e6e6"
    background: Color | None = "#0d1117"
    line_numbers: bool = True
    padding: float = Field(0.02, ge=0, le=0.2, description="Padding, fraction of frame height")


class SvgSource(Strict):
    """An SVG vector asset rasterized through Skia (Manim SVGMobject)."""

    kind: Literal["svg"] = "svg"
    asset: AssetRef
    width: float = Field(1.0, gt=0, le=1, description="Fit box width, fraction of frame width")
    height: float = Field(1.0, gt=0, le=1, description="Fit box height, fraction of frame height")


class AngleSource(Strict):
    """An angle marker: two rays, an arc and an optional label (Manim Angle)."""

    kind: Literal["angle"] = "angle"
    degrees: float = Field(90.0, gt=0, lt=360)
    radius: float = Field(0.12, gt=0, le=0.5, description="Arc radius, fraction of frame height")
    color: Color = "#ffcc00"
    label: str = Field("", max_length=32, description="Custom label; default is the degree value")
    show_value: bool = True
    size: float = Field(0.04, gt=0, le=0.2, description="Label font size, fraction of frame height")
    line_width: int = Field(3, ge=1, le=20)
    marker: Literal["arc", "square"] = Field("arc", description="Arc marker or square marker (Manim RightAngle)")


class NumberLineSource(Strict):
    """A horizontal number line with ticks, labels and dot markers (Manim NumberLine)."""

    kind: Literal["number_line"] = "number_line"
    start: float = -5.0
    end: float = 5.0
    step: float | None = Field(None, gt=0, description="Tick step; default: a nice 1/2/5 step")
    markers: list[float] = Field(default_factory=list, max_length=32)
    marker_labels: list[str] = Field(default_factory=list, max_length=32)
    size: float = Field(0.03, gt=0, le=0.2, description="Label font size, fraction of frame height")
    color: Color = "#ffffff"
    marker_color: Color = "#ffcc00"
    width: float = Field(0.8, gt=0, le=1, description="Line span, fraction of frame width")


class TableSource(Strict):
    """A grid of text cells with an optional header row (Manim Table)."""

    kind: Literal["table"] = "table"
    rows: list[list[str]] = Field(min_length=1, max_length=50)
    header: bool = True
    matrix: bool = Field(False, description="Draw square brackets around the grid (Manim Matrix)")
    size: float = Field(0.05, gt=0, le=0.5, description="Cell font size, fraction of frame height")
    color: Color = "#ffffff"
    header_color: Color = "#7aa2ff"
    cell_padding: float = Field(0.02, ge=0, le=0.2, description="Padding, fraction of frame height")

    @model_validator(mode="after")
    def _shape(self) -> TableSource:
        if any(not row for row in self.rows):
            raise ValueError("table rows must be non-empty")
        if max(len(row) for row in self.rows) > 20:
            raise ValueError("table has too many columns (max 20)")
        if any(len(cell) > 200 for row in self.rows for cell in row):
            raise ValueError("table cells must be at most 200 characters")
        return self


class PlotSource(Strict):
    """A plotted function curve (Manim Axes.plot): safe math expression in x."""

    kind: Literal["plot"] = "plot"
    expression: str = Field(
        min_length=1, max_length=500, description="Math expression in x (and t when t_start is set), e.g. sin(x)*x"
    )
    x_range: tuple[float, float] = (-5.0, 5.0)
    y_range: tuple[float, float] | None = Field(None, description="Default: fitted to the sampled values")
    samples: int = Field(400, ge=10, le=4000)
    color: Color = "#7aa2ff"
    axes: bool = True
    width: float = Field(0.8, gt=0, le=1, description="Plot area, fraction of frame width")
    height: float = Field(0.8, gt=0, le=1, description="Plot area, fraction of frame height")
    line_width: int = Field(3, ge=1, le=20)
    ticks: int = Field(0, ge=0, le=20, description="Tick marks and labels per axis (0 = none)")
    tangent_at: float | None = Field(None, description="Draw the tangent line at this x (Manim TangentLine)")
    tangent_color: Color = "#ffcc00"
    unit_grid: bool = Field(False, description="Light unit grid behind the curve (Manim NumberPlane)")
    curve: bool = Field(True, description="Draw the function curve (off for a bare Axes/ComplexPlane)")
    complex_axis: bool = Field(False, description="Label the axes as a complex plane: reals on x, imaginary units on y")
    marker_points: list[tuple[float, float]] = Field(
        default_factory=list, max_length=64, description="Dots at data coordinates (Manim Dot on Axes)"
    )
    marker_color: Color = "#ff6e9c"
    marker_size: int = Field(5, ge=1, le=40, description="Marker radius in pixels")
    x_label: str = Field("", max_length=32, description="Label at the end of the x axis (Manim Axes labels)")
    y_label: str = Field("", max_length=32, description="Rotated label along the y axis")
    t_start: float | None = Field(
        None, description="Tracker start value; None = static plot. When set, the expression may use t"
    )
    t_end: float = Field(1.0, description="Tracker end value, reached on the layer's last frame")
    t_ease: EaseSpec = Field("linear", description="Ease of the tracker ramp across the layer")

    @model_validator(mode="after")
    def _ranges(self) -> PlotSource:
        # NaN/inf endpoints would silently blank the plot; reject them early.
        if not (math.isfinite(self.x_range[0]) and math.isfinite(self.x_range[1])):
            raise ValueError("x_range must be finite")
        if self.x_range[1] <= self.x_range[0]:
            raise ValueError("x_range must be increasing")
        if self.y_range is not None:
            if not (math.isfinite(self.y_range[0]) and math.isfinite(self.y_range[1])):
                raise ValueError("y_range must be finite")
            if self.y_range[1] < self.y_range[0]:
                raise ValueError("y_range must not be decreasing")
        if self.tangent_at is not None and not (self.x_range[0] <= self.tangent_at <= self.x_range[1]):
            raise ValueError("tangent_at must lie inside x_range")
        if self.t_start is not None and not math.isfinite(self.t_start):
            raise ValueError("t_start must be finite")
        if not math.isfinite(self.t_end):
            raise ValueError("t_end must be finite")
        return self


class ShaderSource(Strict):
    """A full-frame generative SkSL shader (Skia backend), fframes GPU-shader style.

    Rendered through the Skia canvas when the ``graphics`` extra and the Skia
    backend are available; otherwise the layer is the flat ``color`` fallback,
    so a timeline never fails to render because of a shader.
    """

    kind: Literal["shader"] = "shader"
    sksl: str = Field(min_length=1, max_length=8000, description="SkSL fragment shader: half4 main(float2 coord)")
    uniforms: list[float] = Field(default_factory=list, max_length=64, description="Uniform floats, declaration order")
    animate: bool = Field(False, description="Append the layer time (seconds) as the last uniform")
    color: Color = Field("#101018", description="Flat fallback when Skia is unavailable")


class ParticlesSource(Strict):
    kind: Literal["particles"] = "particles"
    mode: Literal["drift", "rise", "snow", "burst", "sparkle"] = "drift"
    count: int = Field(60, ge=1, le=2000)
    color: Color = "#ffffff80"
    size: tuple[float, float] = Field((2.0, 10.0), description="Radius range in pixels at 1080p")
    speed: float = Field(1.0, gt=0, le=20)
    seed: int = 0


class Box3dSource(Strict):
    """A flat-shaded 3D box primitive (projected faces, painter-sorted, back-face culled)."""

    kind: Literal["box3d"] = "box3d"
    width: float = Field(0.4, gt=0, le=4, description="Box width, fraction of frame width")
    height: float = Field(0.4, gt=0, le=4, description="Box height, fraction of frame height")
    depth: float = Field(0.25, gt=0, le=4, description="Box depth, fraction of frame width")
    color: Color = "#7aa2ff"
    edge_color: Color | None = Field(None, description="Edge stroke colour; default: shaded face colour darkened")
    line_width: int = Field(2, ge=1, le=20)
    rotate_x: float = Field(0.0, ge=-80, le=80, description="Pitch towards/away from the viewer, degrees")
    rotate_y: float = Field(0.0, ge=-80, le=80, description="Turn left/right, degrees")
    focal: float = Field(6.0, gt=0.2, le=20, description="Focal length as a multiple of the shorter side")


class Sphere3dSource(Strict):
    """A flat-shaded 3D sphere primitive (projected lat/long quads, painter-sorted)."""

    kind: Literal["sphere3d"] = "sphere3d"
    radius: float = Field(0.3, gt=0, le=2, description="Sphere radius, fraction of frame height")
    color: Color = "#7aa2ff"
    segments: int = Field(24, ge=4, le=64, description="Longitude segments")
    rings: int = Field(12, ge=2, le=32, description="Latitude bands")
    rotate_x: float = Field(0.0, ge=-80, le=80, description="Pitch towards/away from the viewer, degrees")
    rotate_y: float = Field(0.0, ge=-80, le=80, description="Turn left/right, degrees")
    focal: float = Field(6.0, gt=0.2, le=20, description="Focal length as a multiple of the shorter frame side")


class Cylinder3dSource(Strict):
    """A flat-shaded 3D cylinder primitive (projected side quads and caps, painter-sorted)."""

    kind: Literal["cylinder3d"] = "cylinder3d"
    radius: float = Field(0.25, gt=0, le=2, description="Cylinder radius, fraction of frame height")
    height: float = Field(0.4, gt=0, le=4, description="Cylinder height, fraction of frame height")
    color: Color = "#7aa2ff"
    edge_color: Color | None = Field(None, description="Edge stroke colour; default: shaded face colour darkened")
    line_width: int = Field(2, ge=1, le=20)
    segments: int = Field(24, ge=4, le=64, description="Around-side segments")
    rotate_x: float = Field(0.0, ge=-80, le=80, description="Pitch towards/away from the viewer, degrees")
    rotate_y: float = Field(0.0, ge=-80, le=80, description="Turn left/right, degrees")
    focal: float = Field(6.0, gt=0.2, le=20, description="Focal length as a multiple of the shorter frame side")


class Physics3d(Strict):
    """Bouncing-body motion for a scene node, evaluated analytically per frame."""

    height: float = Field(1.0, ge=0, le=8, description="Initial height above the floor, scene units")
    velocity: float = Field(0.0, ge=-20, le=20, description="Initial vertical speed, units/s (upward positive)")
    gravity: float = Field(9.8, ge=0, le=100, description="Downward acceleration, units/s^2")
    restitution: float = Field(0.5, ge=0, le=1, description="Impact speed kept after a rebound")
    floor_y: float = Field(0.0, ge=-8, le=8, description="Scene y where the object rests (y grows downward)")
    start_s: float = Field(0.0, ge=0, description="Seconds before the motion starts")
    velocity_x: float = Field(0.0, ge=-20, le=20, description="Initial horizontal speed, units/s")
    velocity_z: float = Field(0.0, ge=-20, le=20, description="Initial depth speed, units/s")
    collide: bool = Field(
        False,
        description="Opt into the multi-body sphere solver (bodies exchange impulses); colliding nodes "
        "should be scene roots",
    )
    mass: float = Field(1.0, gt=0, le=100, description="Mass used by collision impulses")
    spring_to: int | None = Field(
        None, ge=0, description="Index of an earlier colliding node this node is sprung to (a joint)"
    )
    spring_k: float = Field(0.0, ge=0, le=100, description="Spring stiffness, acceleration per unit stretch")
    spring_rest: float = Field(0.0, ge=0, le=8, description="Spring rest length, scene units")
    damping: float = Field(0.0, ge=0, le=20, description="Linear velocity damping per second in the solver")
    sensor: bool = Field(False, description="Detect overlaps (reported as impacts) without a physical response")
    friction: float = Field(0.0, ge=0, le=5, description="Floor friction that turns sliding into spin")


class Scene3dNode(Strict):
    """One object in a 3D scene graph: a primitive with a transform and an optional parent."""

    shape: Annotated[Box3dSource | Sphere3dSource | Cylinder3dSource, Field(discriminator="kind")]
    x: float = Field(0.0, ge=-8, le=8, description="Position x, scene units (1 = half the shorter frame side)")
    y: float = Field(0.0, ge=-8, le=8, description="Position y, scene units")
    z: float = Field(0.0, ge=-8, le=8, description="Depth along the view axis, scene units; positive = farther")
    rotate_x: float = Field(0.0, ge=-180, le=180, description="Object pitch, degrees (applied first)")
    rotate_y: float = Field(0.0, ge=-180, le=180, description="Object yaw, degrees (applied second)")
    rotate_z: float = Field(0.0, ge=-180, le=180, description="Object roll, degrees (applied last)")
    scale: float = Field(1.0, gt=0, le=20, description="Uniform object scale")
    parent: int | None = Field(None, ge=0, description="Index of an earlier node whose transform this node inherits")
    physics: Physics3d | None = Field(None, description="Bouncing motion that overrides y over time")


class Scene3dSource(Strict):
    """A 3D scene graph: several primitives under one perspective camera, faces sorted globally.

    Each node's shape supplies its geometry, colours and local ``rotate_x``/``rotate_y``;
    the scene camera owns ``focal`` (a shape's own focal is unused here). Nodes compose
    parent-first, so a child follows its parent's rotation, scale and position.
    """

    kind: Literal["scene3d"] = "scene3d"
    objects: list[Scene3dNode] = Field(min_length=1, max_length=64)
    rotate_x: float = Field(0.0, ge=-80, le=80, description="Camera pitch, degrees")
    rotate_y: float = Field(0.0, ge=-80, le=80, description="Camera orbit yaw, degrees")
    focal: float = Field(6.0, gt=0.2, le=20, description="Focal length as a multiple of the shorter frame side")

    @model_validator(mode="after")
    def _parents_precede(self) -> Scene3dSource:
        for index, node in enumerate(self.objects):
            if node.parent is not None and node.parent >= index:
                raise ValueError(f"object {index}: parent must be an earlier object index, got {node.parent}")
        return self


Source = Annotated[
    ImageSource
    | VideoSource
    | LottieSource
    | CompoundSource
    | ColorSource
    | GradientSource
    | TextSource
    | ShapeSource
    | PathSource
    | MathSource
    | PixelFxSource
    | VisualizerSource
    | NumberSource
    | PlotSource
    | TableSource
    | ChartSource
    | CodeSource
    | SvgSource
    | AngleSource
    | NumberLineSource
    | ShaderSource
    | GraphSource
    | Box3dSource
    | Sphere3dSource
    | Cylinder3dSource
    | Scene3dSource
    | ParticlesSource,
    Field(discriminator="kind"),
]


MobjectKind = Literal[
    "fade_in",
    "fade_out",
    "write",
    "grow_from_center",
    "transform",
    "flash",
    "wiggle",
    "indicate",
    "grow_from_edge",
    "move_along_path",
    "rotate",
    "scale_in_place",
    "shift",
    "show_passing_flash",
    "spiral_in",
    "shrink_to_center",
    "focus_on",
    "unwrite",
    "spin_in",
    "draw_border_then_fill",
    "blink",
    "broadcast",
    "grow_from_point",
    "fade_transform",
    "fade_in_from_point",
    "fade_out_to_point",
    "show_creation_then_fade_out",
    "show_partial",
]


class MobjectAnimation(Strict):
    """One Manim-style animation attached to a layer.

    ``start_f``/``end_f`` are relative to the layer start (default: the whole
    layer). ``target_*`` fields are used by ``transform`` and ``fade_transform``.
    """

    kind: MobjectKind = "fade_in"
    start_f: int = Field(0, ge=0)
    end_f: int | None = Field(None, gt=0, description="Relative end frame; default = layer duration")
    ease: EaseSpec = "inOutCubic"
    target_scale: float = Field(1.0, ge=0)
    target_rotation: float = 0.0
    target_opacity: float = Field(1.0, ge=0, le=1)
    edge: Literal["left", "right", "up", "down"] = Field("left", description="Reveal edge for grow_from_edge")
    path: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Offsets (fractions of frame) for move_along_path; grow_from_point uses path[0]",
    )
    group: list[MobjectAnimation] = Field(
        default_factory=list,
        max_length=16,
        description="Grouped animations (AnimationGroup); kind must stay at the default (fade_in) when group is set",
    )
    group_mode: Literal["parallel", "succession"] = Field(
        "parallel", description="parallel/lagged (AnimationGroup, LaggedStart) or sequential (Succession)"
    )
    lag: float = Field(0.0, ge=0, le=1, description="LaggedStart stagger between group children, 0..1")
    partial_start: float = Field(0.0, ge=0, le=1, description="Start of the 'show_partial' reveal band")
    partial_end: float = Field(1.0, ge=0, le=1, description="End of the 'show_partial' reveal band")

    @model_validator(mode="after")
    def _check(self) -> MobjectAnimation:
        if self.group:
            if self.kind != "fade_in":
                # Not fields_set: dumps always emit kind, so a stored group must
                # round-trip; only a non-default kind would be silently ignored.
                raise ValueError("kind is ignored for grouped animations; remove it or drop the group")
            if any(child.group for child in self.group):
                raise ValueError("group children must not be groups themselves")
            return self
        if self.kind == "move_along_path" and len(self.path) < 2:
            raise ValueError("move_along_path needs at least two path points")
        if self.partial_end <= self.partial_start:
            raise ValueError("partial_end must be greater than partial_start")
        return self


class Layer(Strict):
    id: str = Field(min_length=1, max_length=64)
    start_f: int = Field(ge=0)
    end_f: int = Field(gt=0, description="Exclusive")
    z: int = 0
    source: Source
    transform: Transform = Field(default_factory=Transform)
    keyframes: list[Keyframe] = Field(default_factory=list)
    enter: Motion | None = None
    exit: Motion | None = None
    idle: Idle | None = None
    animation: MobjectAnimation | None = None
    loop_f: int | None = Field(
        None, ge=1, description="Repeat keyframes/animation every N frames (fframes animate_loop)"
    )
    effects: list[Effect] = Field(default_factory=list)
    group_center: tuple[float, float] | None = Field(
        None,
        description="Parent group centre (frame fractions) for rigid frame_vp group tilt; set by compound expansion",
    )
    group_stack: list[tuple[float, float]] = Field(
        default_factory=list,
        description="All ancestor group centres (frame fractions), innermost first; set by compound expansion",
    )
    blend: Literal["normal", "add", "screen", "multiply"] = "normal"
    enabled: bool = True

    @model_validator(mode="after")
    def _order(self) -> Layer:
        if self.end_f <= self.start_f:
            raise ValueError(f"layer {self.id}: end_f must be greater than start_f")
        self.keyframes.sort(key=lambda k: k.f)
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


class CameraKeyframe(Strict):
    """A camera pose at a frame (Manim MovingCameraScene)."""

    f: int = Field(ge=0)
    zoom: float = Field(1.0, gt=0, le=20)
    x: float = Field(0.5, ge=0, le=1, description="View centre, fraction of frame width")
    y: float = Field(0.5, ge=0, le=1, description="View centre, fraction of frame height")
    ease: EaseSpec = Field("inOutCubic", description="Ease of the segment that ends at this keyframe")


class Camera(Strict):
    """A virtual camera: crop a zoomed window around (x, y) and scale it back up."""

    zoom: float = Field(1.0, gt=0, le=20)
    x: float = Field(0.5, ge=0, le=1)
    y: float = Field(0.5, ge=0, le=1)
    keyframes: list[CameraKeyframe] = Field(default_factory=list)

    @model_validator(mode="after")
    def _order(self) -> Camera:
        self.keyframes.sort(key=lambda keyframe: keyframe.f)
        return self


class Section(Strict):
    """A named time range inside a timeline (Manim's ``Scene.next_section``)."""

    name: str = Field(min_length=1, max_length=64)
    start_f: int = Field(ge=0)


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
    loudness_lufs: float | None = Field(None, ge=-40, le=-5, description="Default: the server's runtime setting")
    camera: Camera | None = Field(None, description="Virtual camera (zoom/pan over time)")
    sections: list[Section] = Field(default_factory=list, description="Named ranges (Manim sections)")

    @model_validator(mode="after")
    def _check(self) -> Timeline:
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even (yuv420p)")
        ids = [layer.id for layer in self.layers]
        if len(ids) != len(set(ids)):
            raise ValueError("layer ids must be unique")
        section_starts = [section.start_f for section in self.sections]
        if section_starts != sorted(section_starts):
            raise ValueError("sections must be in time order")
        if section_starts and section_starts[-1] > self.duration_f:
            raise ValueError("sections must start inside the timeline")
        return self

    @property
    def duration_s(self) -> float:
        return self.duration_f / self.fps

    @property
    def content_end_f(self) -> int:
        """Last frame covered by a layer or audio track (fframes ``Duration::Auto``).

        Audio without ``duration_s`` has unknown length and contributes only
        its start frame.
        """
        layer_end = max((layer.end_f for layer in self.layers), default=0)
        audio_end = max(
            (
                track.start_f + (round(track.duration_s * self.fps) if track.duration_s is not None else 0)
                for track in self.audio
            ),
            default=0,
        )
        return max(layer_end, audio_end, 1)
