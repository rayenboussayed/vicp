"""The compositor: frame ``f`` of a :class:`Timeline`, as a pure function of ``f``.

Per active layer (sorted by z): draw its source, run its effects, work out its state at ``f`` (base transform,
keyframes, enter/exit motion, idle motion), then place it with one exact affine map. Layers are resampled in
premultiplied alpha, so cut-out edges get no dark fringe. Captions and transitions are applied last.

Coordinates are continuous pixels with y down; rotation is counter-clockwise on screen. The forward map of a
layer pixel ``p`` is ``T + R · S · (p - a)`` with ``a`` the anchor in layer pixels and ``T`` its frame position.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import shutil
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from ..angle import render_angle
from ..chart import interpolate_values, render_chart
from ..code_block import render_code
from ..config import skia_available
from ..graph import render_graph
from ..math_text import render_math
from ..media.box3d import render_box3d, render_cylinder3d, render_scene3d, render_sphere3d
from ..mobject import frame_for
from ..number_line import render_number_line
from ..path_shape import _fit, parse_path, render_path
from ..pixel_fx import render_effect
from ..plot import render_plot
from ..schemas import (
    AngleSource,
    Box3dSource,
    ChartSource,
    CodeSource,
    ColorSource,
    CompoundSource,
    Cylinder3dSource,
    Ease,
    EaseSpec,
    GradientSource,
    GraphSource,
    ImageSource,
    Layer,
    LottieSource,
    MathSource,
    NumberLineSource,
    NumberSource,
    ParticlesSource,
    PathSource,
    PixelFxSource,
    PlotSource,
    Scene3dSource,
    ShaderSource,
    ShapeSource,
    Sphere3dSource,
    SvgSource,
    TableSource,
    TextSource,
    Timeline,
    VideoSource,
    VisualizerSource,
)
from ..table import render_table
from . import ffmpeg, transitions
from .captions import CaptionTrack, load_words
from .colors import rgba
from .easing import ease
from .fx import (
    EFFECTS,
    FxTime,
    Perspective,
    _euler_from_matrix,
    _group_world,
    _homography,
    _project_world,
    _rotated_world,
    _rotation_matrix,
    effective_depth,
)
from .shapes import annulus_hole, brace_points, dashed_paths, shape_paths
from .skia_canvas import render_svg
from .text import find_font, load_font, render_text, text_direction

DEFAULT_EASE: dict[str, Ease] = {"pop": "outBack", "drop": "outBounce"}
FULL_FRAME = (ColorSource, GradientSource, ParticlesSource, VisualizerSource)
Resolver = Callable[[str], Path]


class State(NamedTuple):
    x: float  # anchor position, pixels
    y: float
    scale: float
    rotation: float
    opacity: float
    reveal: float = 1.0  # fraction visible for wipes
    reveal_dir: str = ""
    reveal_start: float = 0.0  # start of the visible band (ShowPartial)
    blur: float = 0.0
    flash: float = 0.0  # white brightness pulse, 0..1


class _LottieEntry(NamedTuple):
    """One loaded lottie asset: thorvg engine/animation/picture/canvas plus its reported metadata.

    The canvas owns the picture (a thorvg paint belongs to one canvas), and the
    entry keeps Python references to all of them so none is GC-freed mid-render;
    entries are created per asset path and reused for every frame, mirroring how
    ``_videos`` clips are kept open by :meth:`Compositor._video_frame`.
    """

    engine: Any
    animation: Any
    picture: Any
    canvas: Any
    size: tuple[int, int]
    total_frame: float
    duration_s: float


def interpolate(points: list[tuple[int, float, EaseSpec]], rel: int) -> float:
    """Value at ``rel`` from (frame, value, ease) points sorted by frame; held after the last point.

    Keyframe tracks always start with a ``(0, base, "linear")`` anchor so a
    layer with no keyframes for a property simply holds its base transform.
    """
    prev_frame, value = points[0][0], points[0][1]
    for frame, val, spec in points[1:]:
        if rel < frame:
            return value + (val - value) * ease(spec, (rel - prev_frame) / (frame - prev_frame))
        prev_frame, value = frame, val
    return value


def apply_motion(kind: str, v: float, state: State, w: int, h: int) -> State:
    """Blend a state toward its enter/exit pose; v = 1 is fully present, v = 0 fully gone.

    Enter/exit callers pass the eased ``u`` fraction (0..1); when ``u >= 1``
    the state is returned untouched by the ``state()`` gate, so this only
    shapes the transition window.
    """
    gone = 1 - v
    match kind:
        case "pop":
            return state._replace(scale=state.scale * v)
        case "fade":
            return state._replace(opacity=state.opacity * v)
        case "slide_left" | "slide_right":
            return state._replace(x=state.x + gone * w * (1 if kind == "slide_left" else -1))
        case "slide_up" | "slide_down":
            return state._replace(y=state.y + gone * h * (1 if kind == "slide_up" else -1))
        case "zoom_in" | "zoom_out":
            start = 0.6 if kind == "zoom_in" else 1.4
            return state._replace(
                scale=state.scale * (start + (1 - start) * v), opacity=state.opacity * min(1.0, v * 1.5)
            )
        case "spin":
            return state._replace(rotation=state.rotation + gone * 360, scale=state.scale * v)
        case "drop":
            return state._replace(y=state.y - gone * h * 0.6)
        case "blur":
            return state._replace(blur=gone * 24, opacity=state.opacity * v)
    return state._replace(reveal=v, reveal_dir=kind.removeprefix("wipe_"))  # wipe_left/right/up/down


def apply_idle(kind: str, t: float, amount: float, seed: int, f: int, energy: float, state: State, h: int) -> State:
    tau = 2 * math.pi * t
    match kind:
        case "float":
            return state._replace(y=state.y + math.sin(tau * 0.5) * 0.01 * h * amount)
        case "bounce":
            return state._replace(y=state.y - abs(math.sin(math.pi * t * 1.5)) * 0.02 * h * amount)
        case "wobble":
            return state._replace(rotation=state.rotation + math.sin(tau) * 3 * amount)
        case "pulse":
            return state._replace(scale=state.scale * (1 + 0.04 * amount * math.sin(tau)))
        case "drift":
            return state._replace(
                x=state.x + math.sin(tau * 0.23 + seed) * 0.01 * h * amount,
                y=state.y + math.cos(tau * 0.31 + seed) * 0.01 * h * amount,
            )
        case "shake":
            dx, dy, dr = np.random.default_rng((seed, f)).normal(0, 1, 3)
            return state._replace(
                x=state.x + dx * 0.004 * h * amount,
                y=state.y + dy * 0.004 * h * amount,
                rotation=state.rotation + dr * 0.5 * amount,
            )
        case "spin":
            return state._replace(rotation=state.rotation + 90 * t * amount)
    # Fall-through is the "audio" idle: the layer breathes with voice energy.
    return state._replace(y=state.y - energy * 0.015 * h * amount, scale=state.scale * (1 + 0.03 * amount * energy))


def _premul_filter(img: Image.Image, flt: ImageFilter.Filter) -> Image.Image:
    return img.convert("RGBa").filter(flt).convert("RGBA")


def _reveal(img: Image.Image, start: float, end: float, direction: str) -> Image.Image:
    """Keep the band between ``start`` and ``end`` fractions along ``direction``."""
    w, h = img.size
    start, end = max(0.0, min(start, end)), min(1.0, max(start, end))
    mask = Image.new("L", img.size, 0)
    box = {
        "right": (w * start, 0, w * end, h),
        "left": (w * (1 - end), 0, w * (1 - start), h),
        "down": (0, h * start, w, h * end),
        "up": (0, h * (1 - end), w, h * (1 - start)),
    }[direction]
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    out = img.copy()
    out.putalpha(Image.fromarray(np.minimum(np.asarray(img.getchannel("A")), np.asarray(mask))))
    return out


def apply_layer_style(img: Image.Image, state: State) -> Image.Image:
    """Blur, wipe-reveal and opacity, in that order; returns the styled image."""
    if state.blur > 0.5:
        img = _premul_filter(img, ImageFilter.GaussianBlur(state.blur))
    if state.reveal < 1 or state.reveal_start > 0:
        img = _reveal(img, max(state.reveal_start, 0.0), max(state.reveal, 0.0), state.reveal_dir)
    if state.opacity < 1:
        img = img.copy()
        img.putalpha(img.getchannel("A").point(lambda a: round(a * state.opacity)))
    if state.flash > 0:
        # Manim Flash: overlay white, masked by the layer's own alpha.
        glow = Image.new("RGBA", img.size, (255, 255, 255, 0))
        glow.putalpha(img.getchannel("A").point(lambda a: round(a * min(1.0, state.flash))))
        img = Image.alpha_composite(img, glow)
    return img


def layer_affine_transfer(
    img_w: int,
    img_h: int,
    state: State,
    sx: float,
    sy: float,
    anchor: tuple[float, float],
    pos: tuple[float, float],
    canvas_w: int,
    canvas_h: int,
) -> tuple[int, int, int, int, tuple[float, float, float, float, float, float]] | None:
    """Forward-map layer corners to the canvas box plus inverse AFFINE coeffs.

    Returns ``(x0, y0, x1, y1, coeffs)`` or ``None`` when the layer lands
    fully off-screen. Pure geometry: no image allocation here.
    """
    th = math.radians(state.rotation)
    m = np.array([[math.cos(th) * sx, math.sin(th) * sy], [-math.sin(th) * sx, math.cos(th) * sy]])
    a, p = np.array(anchor), np.array(pos)
    corners = np.array([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]]) - a
    mapped = corners @ m.T + p
    x0, y0 = (max(0, math.floor(coord)) for coord in mapped.min(axis=0))
    x1, y1 = min(canvas_w, math.ceil(mapped[:, 0].max())), min(canvas_h, math.ceil(mapped[:, 1].max()))
    if x1 <= x0 or y1 <= y0:
        return None
    inv = np.linalg.inv(m)
    off = inv @ (np.array([x0, y0]) - p) + a
    return x0, y0, x1, y1, (inv[0, 0], inv[0, 1], off[0], inv[1, 0], inv[1, 1], off[1])


def blend_layer_onto(canvas: Image.Image, out: Image.Image, box: tuple[int, int, int, int], mode: str) -> None:
    """Composite ``out`` onto ``canvas`` at ``box`` with the layer blend mode."""
    if mode == "normal":
        canvas.alpha_composite(out, (box[0], box[1]))
        return
    dst = np.asarray(canvas.crop(box), np.float32)
    src = np.asarray(out, np.float32)
    k, s_rgb, d_rgb = src[..., 3:] / 255, src[..., :3], dst[..., :3]
    if mode == "add":
        rgb = d_rgb + s_rgb * k
    elif mode == "screen":
        rgb = 255 - (255 - d_rgb) * (255 - s_rgb * k) / 255
    else:  # multiply
        rgb = d_rgb * (1 - k + k * s_rgb / 255)
    canvas.paste(Image.fromarray(np.dstack([np.clip(rgb, 0, 255), dst[..., 3:]]).astype(np.uint8)), box)


def _particle_geometry(
    spec: ParticlesSource, columns: NDArray[np.float64], time_scaled: float, canvas_w: int, canvas_h: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per-particle (x, y, radius_px, alpha) for one frame; pure numpy, no drawing.

    ``columns`` is the layer's fixed random table ``(count, 5)`` unpacked as
    base position, size variation, phase and speed variation. Extracted so the
    per-frame draw loop reads as "geometry, then stamp" — formulas unchanged.
    """
    base_x, base_y, size_var, phase, speed_var = columns.T
    t = time_scaled
    alpha = np.full(spec.count, 1.0)
    match spec.mode:
        case "drift":
            x = (base_x + (speed_var - 0.5) * t * 0.05) % 1
            y = (base_y + (phase - 0.5) * t * 0.05) % 1
        case "rise":
            x = base_x + 0.01 * np.sin(t + phase * 6.28)
            y = (base_y - t * 0.05 * (0.5 + size_var)) % 1
        case "snow":
            x = base_x + 0.02 * np.sin(t * 1.3 + phase * 6.28)
            y = (base_y + t * 0.04 * (0.5 + size_var)) % 1
        case "burst":
            dist = (t / 1.5) ** 0.6 * 0.5 * (0.5 + size_var)
            x = 0.5 + np.cos(phase * 6.28) * dist * canvas_h / canvas_w
            y = 0.5 + np.sin(phase * 6.28) * dist
            alpha *= max(0.0, 1 - t / 1.5)
        case _:  # sparkle
            x, y = base_x, base_y
            alpha *= np.sin(t * 4 * (0.5 + speed_var) + phase * 6.28) ** 2
    size_min, size_max = spec.size
    radius = (size_min + (size_max - size_min) * size_var) * canvas_h / 1080
    return x, y, radius, alpha


def _source_time(layer_t: float, src: VideoSource, duration_s: float, frame_s: float = 0.0) -> float:
    """Source time for a layer-local time ``layer_t`` (seconds into the layer).

    Pure mapping, no decoding: forward plays ``start_s + t * speed`` and
    reverse plays ``end - t * speed``, both inside ``[start_s, end]`` where
    ``end`` is ``end_s`` or the asset duration. ``frame_s`` (half a source
    frame, passed by ``_video_frame``) keeps the freeze point just inside the
    last decodable frame when the range ends at the asset end, matching the
    previous clamp; a loop wraps inside the range instead of freezing.
    """
    start = src.start_s
    range_end = duration_s if src.end_s is None else min(src.end_s, duration_s)
    # Freeze just inside the final frame only when playback reaches the asset end.
    limit = range_end - frame_s if range_end >= duration_s else range_end
    travelled = layer_t * src.speed
    if src.loop:
        if src.end_s is not None:
            # Explicit range: wrap inside it (frame-exact independent of asset length).
            span = limit - start
            if span <= 0:
                return limit
            offset = travelled % span
            return limit - offset if src.reverse else start + offset
        if duration_s <= 0:
            return 0.0
        if src.reverse:
            if limit <= 0:
                return 0.0
            return limit - (travelled % limit)
        # No explicit range: keep the legacy whole-asset wrap exactly
        # ((start + t*speed) % duration) so saved loop timelines stay
        # frame-identical; wrapping inside [start, limit] would shed half a
        # source frame per loop and drift.
        return (start + travelled) % duration_s
    if src.reverse:
        return max(limit - travelled, min(start, limit))
    return min(start + travelled, limit)


def _lottie_frame_index(
    total_frame: float, duration_s: float, t: float, speed: float, loop: bool, fallback_fps: float
) -> float:
    """Animation frame (float, for thorvg ``set_frame``) at layer-local time ``t`` seconds.

    Pure mapping like :func:`_source_time`: the animation's own frame rate is
    ``total_frame / duration`` when thorvg reported both, else the timeline fps.
    Loop wraps inside the animation; without it playback freezes on the last
    frame, so a finished lottie stays posed instead of disappearing.
    """
    fps = total_frame / duration_s if duration_s > 0 and total_frame > 0 else fallback_fps
    raw = int(max(0.0, t) * fps * speed)
    frames = math.ceil(total_frame) if total_frame > 0 else 0
    if frames <= 0:
        return float(raw)
    return float(raw % frames if loop else min(raw, frames - 1))


def _thorvg_new(module: Any, name: str, engine: Any) -> Any:
    """Construct a thorvg binding object, passing the Engine when the binding takes one."""
    cls = getattr(module, name)
    try:
        return cls(engine)
    except TypeError:  # pragma: no cover - parameterless binding constructors
        return cls()


def _thorvg_number(obj: Any, *names: str) -> float:
    """First numeric reading among ``names`` on a thorvg object; 0.0 when unavailable.

    thorvg-python getters return ``(Result, value)`` tuples; other bindings
    return the bare value or expose an attribute. 0.0 reads as "unknown" to
    callers, which then fall back to timeline fps / frame size.
    """
    for name in names:
        value = getattr(obj, name, None)
        if value is None:
            continue
        if callable(value):
            value = value()
        if isinstance(value, tuple):
            value = value[-1] if value else 0.0
        if isinstance(value, bool):  # bool is an int subclass; never a measurement
            continue
        if isinstance(value, int | float):
            return float(value)
    return 0.0


def _thorvg_size(picture: Any, animation: Any) -> tuple[int, int] | None:
    """Intrinsic (w, h) of a loaded thorvg picture, or None when unknown.

    thorvg-python's ``get_size()`` returns ``(Result, w, h)``; other bindings
    use a ``size`` attribute/callable or width/height attributes.
    """
    for obj in (picture, animation):
        for name in ("get_size", "size"):
            size = getattr(obj, name, None)
            if callable(size):
                size = size()
            if isinstance(size, tuple) and len(size) >= 2:
                w, h = size[-2], size[-1]
                if isinstance(w, int | float) and isinstance(h, int | float) and w > 0 and h > 0:
                    return round(float(w)), round(float(h))
    raw_w, raw_h = getattr(animation, "width", None), getattr(animation, "height", None)
    if isinstance(raw_w, int | float) and isinstance(raw_h, int | float) and raw_w > 0 and raw_h > 0:
        return round(float(raw_w)), round(float(raw_h))
    return None


class Compositor:
    def __init__(
        self, tl: Timeline, resolve: Resolver, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str | None = None
    ) -> None:
        self.tl, self.resolve, self.ffmpeg = tl, resolve, ffmpeg_bin
        self.ffprobe = ffprobe_bin or shutil.which("ffprobe") or "ffprobe"
        # Graphics backend: skia when available and requested, else Pillow (default).
        self.backend = (
            "skia"
            if os.environ.get("VICP_GRAPHICS_BACKEND", "pillow").strip().lower() == "skia" and skia_available()
            else "pillow"
        )
        self._skia: Any = None  # lazy SkiaCanvas, created on first skia frame
        self.w, self.h = tl.width, tl.height
        self.layers = sorted(tl.layers, key=lambda layer: layer.z)
        self.fx = {layer.id: [EFFECTS.parse(e.name, e.params) for e in layer.effects] for layer in tl.layers}
        # Frame-image memo: static sources render once per layer id. Time-varying
        # sources (pixel effects, animated numbers, captions) go through the
        # bounded LRU below instead; do not add time-varying keys here without
        # an eviction policy.
        self._cache: dict[Any, Image.Image] = {}
        self._depth_buffer: NDArray[np.float32] | None = None  # per-frame view depths (shared-VP depth tests)
        # Bounded LRU for time-varying images (pixel effects): one entry per
        # frame would otherwise pin the whole render in memory.
        self._time_cache: OrderedDict[Any, Image.Image] = OrderedDict()
        self._base_scales: dict[tuple[str, int, int], tuple[float, float]] = {}
        self._gradient_grids: dict[tuple[int, int], tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
        self._videos: dict[str, ffmpeg.VideoFrameReader] = {}
        self._lotties: dict[str, _LottieEntry] = {}  # str(resolved path) -> loaded thorvg entry
        self._energy: dict[str, NDArray[np.float32]] = {}
        self._audio: dict[str, NDArray[np.float32]] = {}  # decoded mono samples for visualizers
        self._fonts: dict[tuple[str | None, str], str] = {}
        self._particles: dict[str, NDArray[np.float64]] = {}
        self.captions = None
        if tl.captions:
            words = tl.captions.words
            data = json.loads(self.resolve(words).read_text(encoding="utf-8")) if isinstance(words, str) else words
            self.captions = CaptionTrack(load_words(data), tl.captions.max_words, tl.captions.max_gap_s)

    def close(self) -> None:
        if self._skia is not None:
            self._skia.close()
            self._skia = None
        for clip in self._videos.values():
            clip.close()
        self._videos.clear()
        for entry in self._lotties.values():  # pragma: no cover - entries exist only with vicp[lottie]
            destroy = getattr(entry.canvas, "destroy", None)
            if destroy is not None:
                destroy()
            term = getattr(entry.engine, "term", None) if entry.engine is not None else None
            if term is not None:
                term()
        self._lotties.clear()

    @property
    def skia_canvas(self) -> Any:
        """Lazy SkiaCanvas for the frame size; None when backend != skia."""
        if self.backend != "skia":
            return None
        if self._skia is None:
            try:
                from .skia_canvas import SkiaCanvas

                self._skia = SkiaCanvas(self.w, self.h)
            except Exception:  # pragma: no cover - skia not installed
                self.backend = "pillow"
                self._skia = None
        return self._skia

    # ---------------------------------------------------------------------------------------- sources
    def font_for(self, spec: str | None, text: str) -> str:
        key = (spec, text)
        if key not in self._fonts:
            try:
                self._fonts[key] = str(self.resolve(spec)) if spec else find_font(text)
            except KeyError:
                self._fonts[key] = find_font(text, spec)
        return self._fonts[key]

    def source(self, layer: Layer, f: int) -> Image.Image:
        src, rel = layer.source, f - layer.start_f
        t = rel / self.tl.fps
        match src:
            case ImageSource():
                return self._cached(layer.id, lambda: Image.open(self.resolve(src.asset)).convert("RGBA"))
            case VideoSource():
                return self._video_frame(layer.id, src, t)
            case LottieSource():
                return self._lottie_frame(src, t)
            case ColorSource():
                return self._cached(layer.id, lambda: Image.new("RGBA", (self.w, self.h), rgba(src.color)))
            case GradientSource():
                if src.speed:
                    return self._gradient(src, t)
                return self._cached(layer.id, lambda: self._gradient(src, 0.0))
            case TextSource():
                chars = None
                if src.typewriter_frames:
                    chars = min(len(src.text), math.ceil(len(src.text) * (rel + 1) / src.typewriter_frames))
                font = self.font_for(src.font, src.text)
                return self._cached((layer.id, chars), lambda: render_text(src, self.w, self.h, font, chars))
            case ShapeSource():
                return self._cached(layer.id, lambda: self._shape(src))
            case VisualizerSource():
                return self._visualizer_frame(src, t)
            case MathSource():
                return self._math_frame(src)
            case PixelFxSource():
                return self._pixel_fx_frame(src, t)
            case NumberSource():
                return self._number_frame(layer, src, rel)
            case NumberLineSource():
                return self._cached(src.model_dump_json(), lambda: render_number_line(src, self.w, self.h))
            case ShaderSource():
                return self._shader_frame(src, t)
            case TableSource():
                return self._cached(src.model_dump_json(), lambda: render_table(src, self.w, self.h))
            case CodeSource():
                return self._cached(src.model_dump_json(), lambda: render_code(src, self.w, self.h))
            case AngleSource():
                return self._cached(src.model_dump_json(), lambda: render_angle(src, self.w, self.h))
            case SvgSource():
                return self._svg_frame(layer, src)
            case PathSource():
                return self._cached(src.model_dump_json(), lambda: render_path(src, self.w, self.h))
            case Box3dSource():
                return self._cached(src.model_dump_json(), lambda: render_box3d(src, self.w, self.h))
            case Sphere3dSource():
                return self._cached(src.model_dump_json(), lambda: render_sphere3d(src, self.w, self.h))
            case Cylinder3dSource():
                return self._cached(src.model_dump_json(), lambda: render_cylinder3d(src, self.w, self.h))
            case Scene3dSource():
                time_s = f / self.tl.fps
                animated = any(node.physics is not None for node in src.objects)
                key = src.model_dump_json() + (f":{time_s}" if animated else "")
                return self._cached(key, lambda: render_scene3d(src, self.w, self.h, time_s))
            case ChartSource():
                return self._chart_frame(layer, src, rel)
            case GraphSource():
                return self._cached(src.model_dump_json(), lambda: render_graph(src, self.w, self.h))
            case PlotSource():
                return self._plot_frame(layer, src, rel)
            case CompoundSource():
                # Compound layers are inlined by expand_compound before render;
                # reaching the compositor means a caller bypassed that step.
                raise ValueError(f"compound layer {layer.id!r} was not expanded before render")
            case _:
                return self._particles_frame(layer.id, src, t)

    def _number_frame(self, layer: Layer, src: NumberSource, rel: int) -> Image.Image:
        """Animated number from start to end across the layer (last frame = end), optionally eased."""
        span = max(1, layer.end_f - layer.start_f - 1)
        value = src.start + (src.end - src.start) * ease(src.ease, min(1.0, rel / span))
        label = f"{src.prefix}{value:.{src.decimals}f}{src.suffix}"
        spec = TextSource(text=label, size=src.size, color=src.color)
        # Cache by the formatted label: many frames share a value (e.g. integers).
        return self._cached(
            ("number", label, src.size, src.color), lambda: render_text(spec, self.w, self.h, find_font(label))
        )

    def _chart_frame(self, layer: Layer, src: ChartSource, rel: int) -> Image.Image:
        """Static chart, or bar values interpolated across the layer (change_bar_values)."""
        if not src.from_values:
            return self._cached(src.model_dump_json(), lambda: render_chart(src, self.w, self.h))
        progress = min(1.0, rel / max(1, layer.end_f - layer.start_f - 1))
        spec = src.model_copy(update={"values": interpolate_values(src, progress), "from_values": []})
        # Key the cache on the interpolated spec: many frames share a rounded value set.
        return self._cached(spec.model_dump_json(), lambda: render_chart(spec, self.w, self.h))

    def _plot_frame(self, layer: Layer, src: PlotSource, rel: int) -> Image.Image:
        """Static plot, or a tracker-driven redraw (Manim always_redraw for one function)."""
        if src.t_start is None:
            return self._cached(src.model_dump_json(), lambda: render_plot(src, self.w, self.h))
        span = max(1, layer.end_f - layer.start_f - 1)
        t = src.t_start + (src.t_end - src.t_start) * ease(src.t_ease, min(1.0, rel / span))
        # Bounded cache keyed by the tracker value: redraws are expensive and
        # sequential renders miss every frame by construction.
        return self._cached_bounded((src.model_dump_json(), round(t, 6)), lambda: render_plot(src, self.w, self.h, t))

    def _math_frame(self, src: MathSource) -> Image.Image:
        return self._cached(
            (src.expression, src.color, src.size),
            lambda: render_math(src.expression, color=src.color, font_size_px=max(4, round(src.size * self.h))),
        )

    def _pixel_fx_frame(self, src: PixelFxSource, t: float) -> Image.Image:
        frame_index = int(t * self.tl.fps)
        return self._cached_bounded(
            (src.effect, src.seed, frame_index), lambda: render_effect(src.effect, t, self.w, self.h, src.seed)
        )

    def _cached(self, key: Any, make: Callable[[], Image.Image]) -> Image.Image:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _cached_bounded(self, key: Any, make: Callable[[], Image.Image], maxsize: int = 16) -> Image.Image:
        """LRU-cached ``make()`` for time-varying images (bounded memory)."""
        if key in self._time_cache:
            self._time_cache.move_to_end(key)
            return self._time_cache[key]
        image = make()
        self._time_cache[key] = image
        if len(self._time_cache) > maxsize:
            self._time_cache.popitem(last=False)
        return image

    def _video_frame(self, key: str, src: VideoSource, t: float) -> Image.Image:
        # Lazily opened per layer and kept for the render; H.264 seeks are
        # GOP-bound, so long video layers dominate scrub cost — prefer short
        # loops over full decodes (no behavior change, just the cost model).
        reader = self._videos.get(key)
        if reader is None:
            reader = self._videos[key] = ffmpeg.VideoFrameReader(self.ffmpeg, self.ffprobe, self.resolve(src.asset))
        local = _source_time(t, src, reader.duration, 0.5 / reader.fps if reader.fps else 0.0)
        return Image.fromarray(reader.frame_at(local)).convert("RGBA")

    def _lottie_frame(self, src: LottieSource, t: float) -> Image.Image:
        # fframes play_lottie(start): draw nothing before the start time; this
        # also means no engine load is needed for those frames.
        if t < src.start_s:
            return Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        # One loaded thorvg animation per asset path, kept for the render like
        # _video_frame keeps its clip; the frame is (re)issued on every call so
        # the result stays a pure function of the timeline frame.
        path = self.resolve(src.asset)
        entry = self._lotties.get(str(path))
        if entry is None:
            entry = self._lotties[str(path)] = self._lottie_entry(path)
        idx = _lottie_frame_index(
            entry.total_frame, entry.duration_s, t - src.start_s, src.speed, src.loop, float(self.tl.fps)
        )
        set_frame = getattr(entry.animation, "set_frame", None) or getattr(entry.animation, "frame", None)
        if set_frame is not None:
            set_frame(idx)
        canvas = entry.canvas
        update = getattr(canvas, "update", None)
        if update is not None:
            update()
        try:
            canvas.draw(True)
        except TypeError:  # pragma: no cover - bindings whose draw() takes no clear flag
            canvas.draw()
        canvas.sync()
        get_pillow = getattr(canvas, "get_pillow", None)
        if get_pillow is None:  # pragma: no cover - every thorvg SwCanvas binding ships it
            raise RuntimeError("thorvg canvas has no get_pillow(); cannot render lottie frames")
        # Copy out of the canvas buffer: the next frame overwrites it in place.
        frame: Image.Image = get_pillow()
        return frame.copy().convert("RGBA")

    def _lottie_entry(self, path: Path) -> _LottieEntry:
        """Load one lottie asset through thorvg (see :class:`_LottieEntry`).

        thorvg-python 1.1.x (the ``vicp[lottie]`` extra) is importable as
        ``thorvg_python`` and Engine-based: ``Engine()`` ->
        ``LottieAnimation(engine).get_picture().load(path)`` ->
        ``SwCanvas(engine).set_target(w, h)`` + ``canvas.add(picture)``, with
        ``(Result, value)`` getters. The ``thorvg`` name and the parameterless /
        ``push`` / ``frame`` spellings are probed defensively so an alias
        binding works too. Render size is the asset's intrinsic size (like
        :class:`ImageSource`), falling back to the frame size.
        """
        module: Any = None
        for name in ("thorvg_python", "thorvg"):  # pragma: no branch - alias probe, see docstring
            if importlib.util.find_spec(name) is not None:
                module = importlib.import_module(name)
                break
        if module is None:
            raise RuntimeError("thorvg is not installed: pip install 'vicp[lottie]'")
        engine_factory = getattr(module, "Engine", None)
        engine = engine_factory() if engine_factory is not None else None
        animation = _thorvg_new(module, "LottieAnimation", engine)
        get_picture = getattr(animation, "get_picture", None)
        picture = get_picture() if get_picture is not None else animation
        result = picture.load(str(path))
        success = getattr(getattr(module, "Result", None), "SUCCESS", None)
        if success is not None and result != success:
            raise RuntimeError(f"thorvg failed to load lottie asset {path!r} ({result!r})")  # pragma: no cover
        size = _thorvg_size(picture, animation) or (self.w, self.h)
        total_frame = _thorvg_number(animation, "get_total_frame", "total_frame")
        duration_s = _thorvg_number(animation, "get_duration", "duration")
        canvas = _thorvg_new(module, "SwCanvas", engine)
        set_target: Any = getattr(canvas, "set_target", None) or getattr(canvas, "target", None)
        set_target(size[0], size[1])
        set_size = getattr(picture, "set_size", None)
        if set_size is not None:
            set_size(float(size[0]), float(size[1]))
        add: Any = getattr(canvas, "add", None) or getattr(canvas, "push", None)
        add(picture)
        return _LottieEntry(engine, animation, picture, canvas, size, total_frame, duration_s)

    def _gradient(self, src: GradientSource, t: float) -> Image.Image:
        # Gradients are smooth: project a quarter-size mask, then upscale.
        # Animated gradients rebuild the small mask per frame; only the angle
        # projection moves, so per-frame work stays proportional to pixels/16.
        sw, sh = max(2, self.w // 4), max(2, self.h // 4)
        a = math.radians(src.angle + src.speed * t)
        grid = self._gradient_grids.get((sw, sh))
        if grid is None:
            # Centred coordinates are frame-size only: cache them per grid size so
            # an animated gradient only reprojects per frame.
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            grid = ((xx / sw - 0.5).astype(np.float32), (yy / sh - 0.5).astype(np.float32))
            self._gradient_grids[(sw, sh)] = grid
        gx, gy = grid
        proj = gx * math.cos(a) + gy * math.sin(a)
        span = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        u = (proj + span) / (2 * span)
        stops = np.linspace(0, 1, len(src.colors))
        cols = np.array([rgba(color) for color in src.colors], np.float32)
        img = np.dstack([np.interp(u, stops, cols[:, i]) for i in range(4)]).astype(np.uint8)
        return Image.fromarray(img).resize((self.w, self.h), Image.Resampling.BILINEAR)

    def _shape(self, spec: ShapeSource) -> Image.Image:
        w, h = max(1, round(spec.width * self.w)), max(1, round(spec.height * self.h))
        ss = 2  # supersample for clean edges
        img = Image.new("RGBA", (w * ss, h * ss))
        d = ImageDraw.Draw(img)
        fill, outline = rgba(spec.color), rgba(spec.outline) if spec.outline else None
        # Stroke-only shapes use the outline colour when set, matching dashed mode.
        stroke_color = outline or fill
        lw = round(spec.outline_width * min(w, h) * ss)
        box = (0, 0, w * ss - 1, h * ss - 1)
        cx, cy, r = w * ss / 2, h * ss / 2, min(w, h) * ss / 2
        if spec.dash is not None:
            # Dashed stroke mode: every shape has an outline path, so the fill
            # is skipped and the outline is stroked in dashes instead.
            # The dashed stroke keeps the solid shape's own default weight.
            default = {"ring": 0.12, "arc": 0.06}.get(spec.shape, 0.02)
            dashed_paths(
                d,
                shape_paths(spec, w * ss, h * ss),
                outline or fill,
                max(1, lw or round(default * min(w, h) * ss)),
                spec.dash * min(w, h) * ss,
            )
            return img.resize((w, h), Image.Resampling.LANCZOS)
        match spec.shape:
            case "rect":
                d.rectangle(box, fill=fill, outline=outline, width=lw)
            case "rounded":
                d.rounded_rectangle(box, radius=spec.radius * min(w, h) * ss, fill=fill, outline=outline, width=lw)
            case "circle":
                d.ellipse((cx - r, cy - r, cx + r - 1, cy + r - 1), fill=fill, outline=outline, width=lw)
            case "ellipse":
                d.ellipse(box, fill=fill, outline=outline, width=lw)
            case "ring":
                d.ellipse(box, outline=stroke_color, width=max(lw, round(0.12 * min(w, h) * ss)))
            case "triangle":
                d.polygon([(cx, 0), (w * ss - 1, h * ss - 1), (0, h * ss - 1)], fill=fill, outline=outline, width=lw)
            case "star":
                pts = [
                    (
                        cx + (r if point_idx % 2 == 0 else r * 0.45) * math.sin(math.pi * point_idx / spec.points),
                        cy - (r if point_idx % 2 == 0 else r * 0.45) * math.cos(math.pi * point_idx / spec.points),
                    )
                    for point_idx in range(2 * spec.points)
                ]
                d.polygon(pts, fill=fill, outline=outline, width=lw)
            case "arrow":
                shaft, head = h * ss * 0.36, w * ss * 0.62
                d.polygon(
                    [
                        (0, cy - shaft / 2),
                        (head, cy - shaft / 2),
                        (head, 0),
                        (w * ss - 1, cy),
                        (head, h * ss - 1),
                        (head, cy + shaft / 2),
                        (0, cy + shaft / 2),
                    ],
                    fill=fill,
                    outline=outline,
                    width=lw,
                )
            case "arc":
                # Open arc (Manim Arc) with an explicit start and sweep; stroke-only like a ring.
                # Pillow angles run clockwise from 3 o'clock, the same convention as the outline path.
                d.arc(
                    box,
                    start=spec.start_angle,
                    end=spec.start_angle + spec.sweep,
                    fill=stroke_color,
                    width=max(1, lw or round(0.06 * min(w, h) * ss)),
                )
            case "polygon":
                # Regular n-gon (Manim RegularPolygon), reusing ``points`` as sides.
                pts = [
                    (
                        cx + r * math.sin(2 * math.pi * index / spec.points),
                        cy - r * math.cos(2 * math.pi * index / spec.points),
                    )
                    for index in range(spec.points)
                ]
                d.polygon(pts, fill=fill, outline=outline, width=lw)
            case "grid":
                # Coordinate-plane grid (Manim NumberPlane), ``points`` cells per axis.
                cells = max(1, spec.points)
                stroke = max(1, lw or 1)
                for index in range(cells + 1):
                    gx = index * (w * ss - 1) / cells
                    gy = index * (h * ss - 1) / cells
                    d.line(((gx, 0), (gx, h * ss - 1)), fill=stroke_color, width=stroke)
                    d.line(((0, gy), (w * ss - 1, gy)), fill=stroke_color, width=stroke)
            case "cross":
                # Manim Cross: a diagonal X filling the box.
                stroke = max(1, lw or round(0.08 * min(w, h) * ss))
                d.line(((0, 0), (w * ss - 1, h * ss - 1)), fill=stroke_color, width=stroke)
                d.line(((w * ss - 1, 0), (0, h * ss - 1)), fill=stroke_color, width=stroke)
            case "brace":
                # A curly brace (Manim Brace) drawn as a polyline.
                d.line(
                    brace_points(w * ss, h * ss),
                    fill=outline or fill,  # a brace is a stroke: outline wins when set
                    width=max(1, lw or round(0.03 * min(w, h) * ss)),
                    joint="curve",
                )
            case "annulus":
                # Manim Annulus: ring whose hole is the outer ellipse scaled by 2*radius.
                hole_cx, hole_cy, hole_rx, hole_ry = annulus_hole(w * ss, h * ss, spec.radius)
                hole = (hole_cx - hole_rx, hole_cy - hole_ry, hole_cx + hole_rx, hole_cy + hole_ry)
                d.ellipse(box, fill=fill)
                # Erase the hole (ImageDraw replaces RGBA pixels; it does not blend).
                d.ellipse(hole, fill=(0, 0, 0, 0))
                if outline is not None:
                    # Stroke after the erase so the hole cannot eat the outline.
                    d.ellipse(box, outline=outline, width=lw)
                    d.ellipse(hole, outline=outline, width=lw)
            case "sector":
                # Manim Sector: counter-clockwise from 3 o'clock in y-up space, which is
                # clockwise on screen; PIL angles already run clockwise.
                d.pieslice(box, start=-spec.angle, end=0, fill=fill, outline=outline, width=lw)
            case "polar_grid":
                # Manim PolarPlane: concentric ellipses plus radial spokes; a stroke shape
                # honours ``outline`` like the dashed path does.
                rings = spec.points
                stroke = max(1, lw or 1)
                color = outline or fill
                pcx, pcy = (w * ss - 1) / 2, (h * ss - 1) / 2
                for index in range(1, rings + 1):
                    k = index / rings
                    d.ellipse(
                        (pcx - pcx * k, pcy - pcy * k, pcx + pcx * k, pcy + pcy * k),
                        outline=color,
                        width=stroke,
                    )
                for index in range(2 * rings):
                    angle = math.pi * index / rings
                    d.line(
                        ((pcx, pcy), (pcx + pcx * math.cos(angle), pcy + pcy * math.sin(angle))),
                        fill=color,
                        width=stroke,
                    )
            case "polyline":
                # Manim Polyline / Polygon(*vertices): explicit points in the box.
                pts = [(x * (w * ss - 1), y * (h * ss - 1)) for x, y in spec.vertices]
                if spec.closed and len(pts) > 2:
                    pts = [*pts, pts[0]]
                d.line(pts, fill=stroke_color, width=max(1, lw or 1), joint="curve")
            case "double_arrow":
                # Manim DoubleArrow: a shaft with a filled head at both ends.
                head = min(h * ss / 2, w * ss * 0.2)
                shaft = max(1, round(h * ss * 0.12))
                d.line(((head, cy), (w * ss - 1 - head, cy)), fill=stroke_color, width=shaft)
                d.polygon([(0, cy), (head, cy - head), (head, cy + head)], fill=stroke_color)
                d.polygon(
                    [(w * ss - 1, cy), (w * ss - 1 - head, cy - head), (w * ss - 1 - head, cy + head)],
                    fill=stroke_color,
                )
            case "elbow":
                # Manim Elbow: a right-angle connector.
                d.line(
                    ((0, 0), (0, h * ss - 1), (w * ss - 1, h * ss - 1)),
                    fill=stroke_color,
                    width=max(1, lw or 1),
                    joint="curve",
                )
            case "polygram":
                # Manim RegularPolygram: connect every ``step``-th vertex.
                for loop in shape_paths(spec, w * ss, h * ss):
                    d.line(loop, fill=stroke_color, width=max(1, lw or 1), joint="curve")
            case _:  # line
                d.line(((0, cy), (w * ss - 1, cy)), fill=stroke_color, width=max(1, lw or 1))
        return img.resize((w, h), Image.Resampling.LANCZOS)

    def _svg_frame(self, layer: Layer, src: SvgSource) -> Image.Image:
        """Rasterize an SVG asset through Skia, fitted to its box (cached per layer)."""
        path = self.resolve(src.asset)
        box = (max(1, round(src.width * self.w)), max(1, round(src.height * self.h)))
        return self._cached((layer.id, str(path), *box), lambda: Image.fromarray(render_svg(str(path), *box)))

    def _shader_frame(self, src: ShaderSource, t: float) -> Image.Image:
        """Render a generative SkSL shader via Skia; flat colour fallback otherwise."""
        skia_canvas = self.skia_canvas
        if skia_canvas is not None and self.backend == "skia":
            uniforms = [*src.uniforms, t] if src.animate else list(src.uniforms)
            try:
                skia_canvas.clear((0, 0, 0, 0))
                skia_canvas.draw_shader(src.sksl, uniforms)
                # Copy: the canvas buffer is reused for the next frame.
                return Image.fromarray(np.array(skia_canvas.to_numpy(), copy=True))
            except (ValueError, RuntimeError):
                # A bad shader must not fail the render: disable the skia fast
                # path for this compositor and fall back to the flat colour.
                self.backend = "pillow"
                self._skia = None
        return Image.new("RGBA", (self.w, self.h), rgba(src.color))

    def _particles_frame(self, key: str, spec: ParticlesSource, t: float) -> Image.Image:
        # Fixed random table per layer (seeded): geometry is a pure function of scaled time.
        if key not in self._particles:
            self._particles[key] = np.random.default_rng(spec.seed).random((spec.count, 5))
        x, y, radius, alpha = _particle_geometry(spec, self._particles[key], t * spec.speed, self.w, self.h)
        channel_red, channel_green, channel_blue, channel_alpha = rgba(spec.color)
        # Optional Skia fast path: vector circle draw on a GPU/CPU Skia surface.
        # Any failure (import, driver, readback) disables skia for the rest of the
        # render and falls through to the numpy mask path below (identical output).
        skia_canvas = self.skia_canvas
        if skia_canvas is not None and self.backend == "skia":
            try:
                skia_canvas.clear((0, 0, 0, 0))
                for x_px, y_px, radius_px, alpha_val in zip(x * self.w, y * self.h, radius, alpha, strict=True):
                    if float(alpha_val) > 0.01 and float(radius_px) > 0:
                        skia_canvas.draw_circle(
                            float(x_px),
                            float(y_px),
                            float(radius_px),
                            (channel_red, channel_green, channel_blue, int(channel_alpha * float(alpha_val))),
                        )
                arr = skia_canvas.to_numpy()
                return Image.fromarray(np.ascontiguousarray(arr))
            except Exception:  # pragma: no cover - skia environment dependent
                self.backend = "pillow"
                self._skia = None
        h, w = self.h, self.w
        xs = np.asarray(x, dtype=np.float64) * w
        ys = np.asarray(y, dtype=np.float64) * h
        rs = np.asarray(radius, dtype=np.float64)
        alphas = np.asarray(alpha, dtype=np.float64)
        alpha_plane = np.zeros((h, w), dtype=np.float32)
        for i in range(spec.count):
            a_val = float(alphas[i])
            if a_val <= 0.01:
                continue
            r = float(rs[i])
            if r <= 0.0:
                continue
            cx = float(xs[i])
            cy = float(ys[i])
            x0 = max(0, int(np.floor(cx - r)))
            x1 = min(w, int(np.ceil(cx + r)) + 1)
            y0 = max(0, int(np.floor(cy - r)))
            y1 = min(h, int(np.ceil(cy + r)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            if r < 0.5:
                mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
            else:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r + 0.5) ** 2
            alpha_plane[y0:y1, x0:x1][mask] = np.float32(channel_alpha / 255.0 * a_val)
        img_arr = np.zeros((h, w, 4), dtype=np.uint8)
        img_arr[..., 0] = channel_red
        img_arr[..., 1] = channel_green
        img_arr[..., 2] = channel_blue
        img_arr[..., 3] = np.round(alpha_plane * 255.0).astype(np.uint8)
        return Image.fromarray(img_arr)

    # ---------------------------------------------------------------------------------------- motion
    def energy(self, ref: str) -> NDArray[np.float32]:
        """Per-frame loudness of an audio asset, 0..1, for voice-driven idle motion."""
        if ref not in self._energy:
            samples = ffmpeg.decode_audio(self.ffmpeg, self.resolve(ref), sr=self.tl.fps * 100, channels=1)[:, 0]
            frames = samples[: len(samples) // 100 * 100].reshape(-1, 100)
            rms = np.sqrt((frames**2).mean(axis=1)) if len(frames) else np.zeros(1, np.float32)
            self._energy[ref] = (rms / (rms.max() or 1.0)).astype(np.float32)
        return self._energy[ref]

    VIZ_RATE = 8000  # mono sample rate: enough for a 0.1 s window at frame rate

    def _audio_samples(self, ref: str) -> NDArray[np.float32]:
        """Decoded mono samples of an audio asset, kept for the whole render."""
        if ref not in self._audio:
            self._audio[ref] = ffmpeg.decode_audio(self.ffmpeg, self.resolve(ref), sr=self.VIZ_RATE, channels=1)[:, 0]
        return self._audio[ref]

    def _visualizer_frame(self, src: VisualizerSource, t: float) -> Image.Image:
        """Audio-reactive full-frame graphics around time ``t`` (bars, spectrum or wave)."""
        samples = self._audio_samples(src.asset)
        centre = int(t * self.VIZ_RATE)
        half = self.VIZ_RATE // 10  # ±0.1 s window
        window = samples[max(0, centre - half) : centre + half]
        canvas = Image.new("RGBA", (self.w, self.h))
        if len(window) < 2:  # before the audio starts or after it ends
            return canvas
        peak = float(np.abs(samples).max()) or 1.0
        draw = ImageDraw.Draw(canvas)
        colour = rgba(src.color)
        if src.mode == "wave":
            columns = min(self.w, 256)
            step = max(1, len(window) // columns)
            points = [
                (
                    int(index * self.w / columns),
                    int(self.h / 2 - float(window[min(index * step, len(window) - 1)]) / peak * self.h * 0.4),
                )
                for index in range(columns)
            ]
            draw.line(points, fill=colour, width=max(1, self.h // 180))
            return canvas
        if src.mode == "spectrum":
            magnitudes = np.abs(np.fft.rfft(window * np.hanning(len(window))))
            edges = np.geomspace(1, len(magnitudes), src.bars + 1)
            values = [
                float(magnitudes[int(edges[i]) : max(int(edges[i]) + 1, int(edges[i + 1]))].mean())
                for i in range(src.bars)
            ]
            scale = max(values) or 1.0
            levels = [value / scale for value in values]
        else:
            chunks = np.array_split(window, src.bars)
            levels = [float(np.sqrt((chunk**2).mean())) / peak if len(chunk) else 0.0 for chunk in chunks]
        bar_width = self.w / src.bars
        for index, level in enumerate(levels):
            bar_height = max(1.0, min(1.0, level) * self.h * 0.8)
            left = index * bar_width + bar_width * 0.1
            draw.rectangle((left, self.h - bar_height, left + bar_width * 0.8, self.h), fill=colour)
        return canvas

    def state(self, layer: Layer, f: int) -> State:
        rel, dur = f - layer.start_f, layer.end_f - layer.start_f
        # fframes animate_loop: keyframes and the mobject animation repeat every
        # loop_f frames, while enter/exit/idle keep using the absolute position.
        rel_loop = rel % layer.loop_f if layer.loop_f else rel
        tr = layer.transform
        values = {}
        for prop, base in (
            ("x", tr.x),
            ("y", tr.y),
            ("scale", tr.scale),
            ("rotation", tr.rotation),
            ("opacity", tr.opacity),
        ):
            pts: list[tuple[int, float, EaseSpec]] = [(0, base, "linear")]
            pts += [
                (keyframe.f, val, keyframe.ease)
                for keyframe in layer.keyframes
                if (val := getattr(keyframe, prop)) is not None
            ]
            values[prop] = interpolate(pts, rel_loop)
        s = State(values["x"] * self.w, values["y"] * self.h, values["scale"], values["rotation"], values["opacity"])
        for motion, u in (
            (layer.enter, (rel + 1) / layer.enter.frames if layer.enter else 1.0),
            (layer.exit, (dur - 1 - rel) / layer.exit.frames if layer.exit else 1.0),
        ):
            if motion and u < 1:
                s = apply_motion(
                    motion.type, ease(motion.ease or DEFAULT_EASE.get(motion.type, "outCubic"), u), s, self.w, self.h
                )
        if layer.idle:
            idle = layer.idle
            energy = 0.0
            if idle.type == "audio" and idle.audio:
                env = self.energy(idle.audio)
                energy = float(env[min(f, len(env) - 1)])
            s = apply_idle(idle.type, rel / self.tl.fps * idle.speed, idle.amount, idle.seed, f, energy, s, self.h)
        # Manim-style mobject animation composes on top of keyframes/motions.
        if layer.animation is not None:
            # With loop_f the animation repeats every loop, so it must complete within
            # the loop span rather than being cut short by the full layer duration.
            mob = frame_for(layer.animation, rel_loop, layer.loop_f or dur)
            s = s._replace(
                x=s.x + mob.dx * self.w,
                y=s.y + mob.dy * self.h,
                scale=s.scale * mob.scale,
                rotation=s.rotation + mob.rotation,
                opacity=s.opacity * mob.opacity,
                reveal=min(s.reveal, mob.reveal),
                reveal_dir=mob.reveal_dir or s.reveal_dir,
                reveal_start=max(s.reveal_start, mob.reveal_start),
                flash=mob.flash,
            )
        return s

    def base_scale(self, layer: Layer, w0: int, h0: int) -> tuple[float, float]:
        # Pure function of (layer transform, source size): memoise per layer.
        memo_key = (layer.id, w0, h0)
        if memo_key in self._base_scales:
            return self._base_scales[memo_key]
        tr = layer.transform
        if isinstance(layer.source, FULL_FRAME) and tr.width is None and tr.height is None:
            self._base_scales[memo_key] = (1.0, 1.0)
            return 1.0, 1.0
        sx = tr.width * self.w / w0 if tr.width else None
        sy = tr.height * self.h / h0 if tr.height else None
        if sx is not None and sy is not None:
            if tr.fit == "stretch":
                self._base_scales[memo_key] = (sx, sy)
                return sx, sy
            k = min(sx, sy) if tr.fit == "contain" else max(sx, sy)
            self._base_scales[memo_key] = (k, k)
            return k, k
        k = sx if sx is not None else sy if sy is not None else 1.0
        self._base_scales[memo_key] = (k, k)
        return k, k

    # ---------------------------------------------------------------------------------------- drawing
    def place(
        self,
        canvas: Image.Image,
        img: Image.Image,
        layer: Layer,
        layer_state: State,
        base: tuple[float, float],
        anchor: tuple[float, float],
    ) -> tuple[int, int, int, int] | None:
        """Composite ``img`` onto ``canvas``; returns the touched box (x0, y0, x1, y1) or None when off-screen."""
        sx, sy = base[0] * layer_state.scale, base[1] * layer_state.scale
        if layer_state.opacity <= 0 or sx * img.width < 0.5 or sy * img.height < 0.5:
            return None
        img = apply_layer_style(img, layer_state)
        transfer = layer_affine_transfer(
            img.width, img.height, layer_state, sx, sy, anchor, (layer_state.x, layer_state.y), self.w, self.h
        )
        if transfer is None:
            return None
        x0, y0, x1, y1, coeffs = transfer
        out = (
            img.convert("RGBa")
            .transform((x1 - x0, y1 - y0), Image.Transform.AFFINE, coeffs, Image.Resampling.BICUBIC)
            .convert("RGBA")
        )
        blend_layer_onto(canvas, out, (x0, y0, x1, y1), layer.blend)
        return x0, y0, x1, y1

    def _draw_path_vector(self, canvas: Image.Image, layer: Layer, f: int, params: Perspective) -> bool:
        """Draw a PathSource layer by projecting its points (stays sharp at any tilt).

        Only when the raster-only features are unused: normal blending, no
        reveal/flash/blur animation state (those need the raster pipeline),
        and a quad that does not cross the viewer. Returns False to fall back
        to the raster shared-VP path.
        """
        src = layer.source
        assert isinstance(src, PathSource)  # caller checks the source kind
        if layer.blend != "normal":
            return False
        state = self.state(layer, f)
        if state.opacity <= 0 or state.reveal < 1 or state.reveal_start > 0 or state.flash > 0 or state.blur > 0.5:
            return False
        rel = f - layer.start_f
        ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
        base_x, base_y = self.base_scale(layer, self.w, self.h)
        sx, sy = base_x * state.scale, base_y * state.scale
        if sx * self.w < 0.5 or sy * self.h < 0.5:
            return False
        area_w, area_h = src.width * self.w, src.height * self.h
        left, top = (self.w - area_w) / 2, (self.h - area_h) / 2
        subpaths = [[(x + left, y + top) for x, y in path] for path in _fit(parse_path(src.d), area_w, area_h)]
        anchor_x, anchor_y = layer.transform.anchor
        anchor_px = np.array([anchor_x * self.w, anchor_y * self.h])
        pos = np.array([state.x, state.y])
        th = math.radians(state.rotation)
        matrix = np.array([[math.cos(th) * sx, math.sin(th) * sy], [-math.sin(th) * sx, math.cos(th) * sy]])
        centre = (np.array([self.w / 2, self.h / 2]) - anchor_px) @ matrix.T + pos
        flat = [point for path in subpaths for point in path]
        mapped = (np.array(flat, dtype=float) - anchor_px) @ matrix.T + pos
        offsets = [(float(x), float(y)) for x, y in mapped - centre]
        half = min(self.w, self.h) / 2
        yaw = max(-80.0, min(80.0, params.rotate_y + params.swing * ft.u))
        pitch = max(-80.0, min(80.0, params.rotate_x + params.swing_x * ft.u))
        vp = (params.vanish_x * self.w, params.vanish_y * self.h)
        world = _rotated_world(
            (float(centre[0]), float(centre[1])),
            offsets,
            half,
            pitch,
            yaw,
            params.focal,
            vp,
            effective_depth(params, ft),
        )
        if world is None:
            return False
        screen = _project_world(world, params.focal, vp, half)
        r, g, b, a = rgba(src.color)
        color = (r, g, b, round(a * state.opacity))
        draw = ImageDraw.Draw(canvas)
        index = 0
        for path in subpaths:
            points = list(screen[index : index + len(path)])
            index += len(path)
            if src.fill and path[0] == path[-1]:
                draw.polygon(points, fill=color)
            draw.line(points, fill=color, width=max(1, round(src.line_width * sx)), joint="curve")
        return True

    def _draw_prim_grouped(self, canvas: Image.Image, layer: Layer, f: int, shared_vp: Perspective) -> bool:
        """Re-render a 3D primitive (or scene) at its group-composed orientation (sharp, rigid).

        The source's own tilt (a scene's camera) composes with the layer's
        perspective and every ancestor group rotation; the centre is placed by
        the shared-VP group projection and scaled by its centre depth. Returns
        False to fall back to the raster warp path.
        """
        src = layer.source
        assert isinstance(src, (Box3dSource, Sphere3dSource, Cylinder3dSource, Scene3dSource))  # caller checks
        rel = f - layer.start_f
        ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
        state = self.state(layer, f)
        stack = layer.group_stack or ([layer.group_center] if layer.group_center is not None else [])
        persps = [p for _e, p in self.fx[layer.id] if isinstance(p, Perspective)]
        child_p = persps[0] if len(persps) > len(stack) else None
        level_ps = [p for p in persps[1 if child_p is not None else 0 :] if p.frame_vp]
        parent_p = level_ps[-1] if level_ps else shared_vp

        def angles(p: Perspective) -> tuple[float, float]:
            return (
                max(-80.0, min(80.0, p.rotate_x + p.swing_x * ft.u)),
                max(-80.0, min(80.0, p.rotate_y + p.swing * ft.u)),
            )

        anchor_x, anchor_y = layer.transform.anchor
        anchor_px = np.array([anchor_x * self.w, anchor_y * self.h])
        pos = np.array([state.x, state.y])
        base_x, base_y = self.base_scale(layer, self.w, self.h)
        sx, sy = base_x * state.scale, base_y * state.scale
        th = math.radians(state.rotation)
        matrix = np.array([[math.cos(th) * sx, math.sin(th) * sy], [-math.sin(th) * sx, math.cos(th) * sy]])
        centre = (np.array([self.w / 2, self.h / 2]) - anchor_px) @ matrix.T + pos
        half = min(self.w, self.h) / 2
        vp = (parent_p.vanish_x * self.w, parent_p.vanish_y * self.h)
        groups = [
            ((gc[0] * self.w, gc[1] * self.h), angles(level_ps[i])) for i, gc in enumerate(stack) if i < len(level_ps)
        ]
        child_rot = angles(child_p) if child_p is not None else (0.0, 0.0)
        world = _group_world(
            (float(centre[0]), float(centre[1])),
            [(0.0, 0.0)],
            half,
            groups,
            child_rot,
            parent_p.focal,
            vp,
            effective_depth(child_p or parent_p, ft),
        )
        if world is None:
            return False
        total = _rotation_matrix(*child_rot) @ _rotation_matrix(src.rotate_x, src.rotate_y)
        for _gc, rot in groups:
            total = _rotation_matrix(*rot) @ total
        pitch_deg, yaw_deg = _euler_from_matrix(total)
        if not np.allclose(_rotation_matrix(pitch_deg, yaw_deg), total, atol=1e-6):
            return False  # the composition has roll, which a primitive camera cannot express: warp instead
        spec = src.model_copy(update={"rotate_x": pitch_deg, "rotate_y": yaw_deg})
        if isinstance(src, Box3dSource):
            rendered = render_box3d(spec, self.w, self.h)  # type: ignore[arg-type]
        elif isinstance(src, Sphere3dSource):
            rendered = render_sphere3d(spec, self.w, self.h)  # type: ignore[arg-type]
        elif isinstance(src, Cylinder3dSource):
            rendered = render_cylinder3d(spec, self.w, self.h)  # type: ignore[arg-type]
        else:
            rendered = render_scene3d(spec, self.w, self.h, ft.t)  # type: ignore[arg-type]
        arr = np.asarray(rendered)
        for entry, params in self.fx[layer.id]:
            if not isinstance(params, Perspective):
                arr = entry.fn(arr, params, ft)
        screen = _project_world(world, parent_p.focal, vp, half)[0]
        adjusted = state._replace(
            x=screen[0], y=screen[1], scale=state.scale * (parent_p.focal / (parent_p.focal + world[0][2]))
        )
        anchor = (anchor_x * self.w, anchor_y * self.h)
        self.place(canvas, Image.fromarray(np.ascontiguousarray(arr)), layer, adjusted, (base_x, base_y), anchor)
        return True

    def _draw_layer_shared_vp(
        self, canvas: Image.Image, layer: Layer, img: Image.Image, f: int, params: Perspective
    ) -> None:
        """Warp ``img`` by projecting its on-canvas quad about the frame vanishing point.

        Other effects have already run on the raster; every perspective entry is
        skipped here (the first ``frame_vp`` one drives the warp). A quad that
        crosses the viewer falls back to the ordinary flat placement.
        """
        rel = f - layer.start_f
        ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
        state = self.state(layer, f)
        if state.opacity <= 0:
            return
        base_x, base_y = self.base_scale(layer, img.width, img.height)
        sx, sy = base_x * state.scale, base_y * state.scale
        if sx * img.width < 0.5 or sy * img.height < 0.5:
            return
        anchor_x, anchor_y = layer.transform.anchor
        anchor_px = np.array([anchor_x * img.width, anchor_y * img.height])
        pos = np.array([state.x, state.y])
        th = math.radians(state.rotation)
        matrix = np.array([[math.cos(th) * sx, math.sin(th) * sy], [-math.sin(th) * sx, math.cos(th) * sy]])
        corners_px = np.array([[0, 0], [img.width, 0], [img.width, img.height], [0, img.height]], dtype=float)
        mapped = (corners_px - anchor_px) @ matrix.T + pos
        centre = (np.array([img.width / 2, img.height / 2]) - anchor_px) @ matrix.T + pos
        offsets = [(float(x), float(y)) for x, y in mapped - centre]
        half = min(self.w, self.h) / 2  # focal normalization is frame-based (see _project_quad)
        centre_xy = (float(centre[0]), float(centre[1]))

        def angles(p: Perspective) -> tuple[float, float]:
            return (
                max(-80.0, min(80.0, p.rotate_x + p.swing_x * ft.u)),
                max(-80.0, min(80.0, p.rotate_y + p.swing * ft.u)),
            )

        group_stack = layer.group_stack or ([layer.group_center] if layer.group_center is not None else [])
        if group_stack:
            # Rigid group tilt, innermost parent first: the frame_vp perspectives
            # in the chain (propagated by precompose) are the group levels; an
            # earlier non-frame_vp perspective is the child's own tilt.
            persps = [p for _e, p in self.fx[layer.id] if isinstance(p, Perspective)]
            # Chain order is [child own..., inner parent..., outer parent...]: the
            # child's own perspective leads iff there are more perspectives than
            # group levels; the rest (frame_vp) are the parent levels, innermost first.
            child_p = persps[0] if len(persps) > len(group_stack) else None
            level_ps = [p for p in persps[1 if child_p is not None else 0 :] if p.frame_vp]
            parent_p = level_ps[-1] if level_ps else params
            pitch, yaw = angles(child_p) if child_p is not None else (0.0, 0.0)
            vp = (parent_p.vanish_x * self.w, parent_p.vanish_y * self.h)
            focal = parent_p.focal
            groups = [
                ((gc[0] * self.w, gc[1] * self.h), angles(level_ps[i]))
                for i, gc in enumerate(group_stack)
                if i < len(level_ps)
            ]
            world = _group_world(
                centre_xy,
                offsets,
                half,
                groups,
                (pitch, yaw),
                focal,
                vp,
                effective_depth(child_p or parent_p, ft),
            )
        else:
            pitch, yaw = angles(params)
            vp = (params.vanish_x * self.w, params.vanish_y * self.h)
            focal = params.focal
            world = _rotated_world(centre_xy, offsets, half, pitch, yaw, focal, vp, effective_depth(params, ft))
        if world is None:
            self.place(canvas, img, layer, state, (base_x, base_y), (anchor_px[0], anchor_px[1]))
            return
        projected = _project_world(world, focal, vp, half)
        x0 = max(0, math.floor(min(x for x, _ in projected)))
        y0 = max(0, math.floor(min(y for _, y in projected)))
        x1 = min(self.w, math.ceil(max(x for x, _ in projected)))
        y1 = min(self.h, math.ceil(max(y for _, y in projected)))
        if x1 <= x0 or y1 <= y0:
            return
        local = [(x - x0, y - y0) for x, y in projected]
        coeffs = _homography(tuple(local), ((0.0, 0.0), (img.width, 0.0), (img.width, img.height), (0.0, img.height)))
        warped = img.convert("RGBa").transform(
            (x1 - x0, y1 - y0), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC
        )
        styled = apply_layer_style(warped.convert("RGBA"), state)
        if params.depth_test:
            self._composite_depth_tested(canvas, styled, (x0, y0, x1, y1), projected, world, focal)
            return
        blend_layer_onto(canvas, styled, (x0, y0, x1, y1), layer.blend)

    def _composite_depth_tested(
        self,
        canvas: Image.Image,
        styled: Image.Image,
        box: tuple[int, int, int, int],
        projected: tuple[tuple[float, float], ...],
        world: list[tuple[float, float, float]],
        focal: float,
    ) -> None:
        """Composite ``styled`` honouring per-pixel view depth against the frame buffer.

        For a planar quad under perspective projection, inverse view-depth is
        affine in screen space; fitting it from three corners gives every
        pixel's depth. Pixels nearer than the buffered depth (and opaque in
        the source) win and update the buffer. Only layers that opt into
        ``depth_test`` consult the buffer - a later non-tested layer still
        paints over, exactly like the painter's algorithm everywhere else.
        """
        buffer = self._depth_buffer
        if buffer is None:  # draw_layer called outside frame(): no buffer, paint plainly
            blend_layer_onto(canvas, styled, box, "normal")
            return
        x0, y0, x1, y1 = box
        corners = np.array(projected[:3], dtype=np.float64)
        inv_corner = np.array([1.0 / (focal + wz) for _wx, _wy, wz in world[:3]])
        design = np.column_stack([corners, np.ones(3)])
        coeffs, *_ = np.linalg.lstsq(design, inv_corner, rcond=None)
        xs = np.arange(x0, x1, dtype=np.float64)[None, :]
        ys = np.arange(y0, y1, dtype=np.float64)[:, None]
        inv_depth = coeffs[0] * xs + coeffs[1] * ys + coeffs[2]
        depth = np.where(inv_depth > 0, 1.0 / np.maximum(inv_depth, 1e-9), np.inf)
        region = buffer[y0:y1, x0:x1]
        arr = np.array(styled)
        visible = (depth < region) & (arr[..., 3] > 0)
        arr[..., 3] = np.where(visible, arr[..., 3], 0).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(arr), (x0, y0))
        region[visible] = depth[visible].astype(np.float32)

    def draw_layer(self, canvas: Image.Image, layer: Layer, f: int) -> None:
        img = self.source(layer, f)
        w0, h0 = img.size
        shared_vp = next(
            (params for _entry, params in self.fx[layer.id] if isinstance(params, Perspective) and params.frame_vp),
            None,
        )
        if shared_vp is not None:
            if (
                not shared_vp.depth_test
                and isinstance(layer.source, (Box3dSource, Sphere3dSource, Cylinder3dSource, Scene3dSource))
                and (layer.group_center is not None or layer.group_stack)
                and self._draw_prim_grouped(canvas, layer, f, shared_vp)
            ):
                return
            if (
                not shared_vp.depth_test
                and layer.group_center is None
                and not layer.group_stack
                and isinstance(layer.source, PathSource)
                and all(isinstance(params, Perspective) for _entry, params in self.fx[layer.id])
                and self._draw_path_vector(canvas, layer, f, shared_vp)
            ):
                return
            rel = f - layer.start_f
            ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
            arr = np.asarray(img)
            for entry, params in self.fx[layer.id]:
                if not isinstance(params, Perspective):
                    arr = entry.fn(arr, params, ft)
            self._draw_layer_shared_vp(canvas, layer, Image.fromarray(np.ascontiguousarray(arr)), f, shared_vp)
            return
        if self.fx[layer.id]:
            rel = f - layer.start_f
            ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
            arr = np.asarray(img)
            for entry, params in self.fx[layer.id]:
                arr = entry.fn(arr, params, ft)
            img = Image.fromarray(np.ascontiguousarray(arr))
        pad = ((img.width - w0) / 2, (img.height - h0) / 2)  # padding effects grow the layer evenly
        anchor_x, anchor_y = layer.transform.anchor
        self.place(
            canvas,
            img,
            layer,
            self.state(layer, f),
            self.base_scale(layer, w0, h0),
            (anchor_x * w0 + pad[0], anchor_y * h0 + pad[1]),
        )

    def caption_image(self, gi: int, wi: int) -> Image.Image:
        spec = self.tl.captions
        assert spec is not None
        assert self.captions is not None
        group = self.captions.groups[gi]
        text = " ".join(word.w for word in group)
        size = max(8, round(spec.size * self.h))
        font = load_font(self.font_for(spec.font, text), size)
        direction = text_direction(text)
        words = [word.w for word in group]
        widths = [font.getlength(word, direction=direction) for word in words]
        gap = font.getlength(" ", direction=direction)
        stroke = round(spec.stroke * size)
        ascent, descent = font.getmetrics()
        img = Image.new(
            "RGBA",
            (math.ceil(sum(widths) + gap * (len(words) - 1)) + 2 * stroke + 4, ascent + descent + 2 * stroke + 4),
        )
        d = ImageDraw.Draw(img)
        order = range(len(words) - 1, -1, -1) if direction == "rtl" else range(len(words))
        cursor_x = stroke + 2.0
        for word_idx in order:
            d.text(
                (cursor_x, stroke + 2),
                words[word_idx],
                font=font,
                fill=rgba(spec.highlight if word_idx == wi else spec.color),
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 255),
                direction=direction,
            )
            cursor_x += widths[word_idx] + gap
        return img

    def _paint_key(self, layer: Layer, f: int) -> tuple[float, int]:
        """Paint-order key: perspective centre depth when set, else the layer's z.

        Depth uses the same scale as ``z`` (larger paints later/on top), so a
        ``depth_swing`` can cross a static layer mid-shot; ``z`` breaks ties and
        keeps the plain-z order for layers without a perspective effect.
        """
        for _entry, params in self.fx[layer.id]:
            if isinstance(params, Perspective):
                rel = f - layer.start_f
                ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
                return (effective_depth(params, ft), layer.z)
        return (float(layer.z), layer.z)

    def frame(self, f: int) -> NDArray[np.uint8]:
        self._depth_buffer = np.full((self.h, self.w), np.inf, dtype=np.float32)
        canvas = Image.new("RGBA", (self.w, self.h), rgba(self.tl.background))
        visible = [layer for layer in self.layers if layer.enabled and layer.start_f <= f < layer.end_f]
        for layer in sorted(visible, key=lambda item: self._paint_key(item, f)):
            self.draw_layer(canvas, layer, f)
        if self.captions and self.tl.captions:
            active = self.captions.active(f / self.tl.fps)
            if active:
                cap = self._cached_bounded(("caption", *active), lambda: self.caption_image(*active), maxsize=8)
                canvas.alpha_composite(
                    cap, (round((self.w - cap.width) / 2), round(self.tl.captions.y * self.h - cap.height / 2))
                )
        # Skip the conversion+transition pass entirely when no transitions exist
        # (the common case); the passthrough still needs an RGB array.
        if not self.tl.transitions:
            return self._apply_camera(np.asarray(canvas.convert("RGB")), f)
        return self._apply_camera(transitions.apply(np.asarray(canvas.convert("RGB")), f, self.tl.transitions), f)

    def camera_at(self, f: int) -> tuple[float, float, float]:
        """Camera (x, y, zoom) at frame ``f``, interpolated from its keyframes."""
        camera = self.tl.camera
        if camera is None:
            return 0.5, 0.5, 1.0
        tracks: dict[str, list[tuple[int, float, EaseSpec]]] = {}
        for name, base in (("x", camera.x), ("y", camera.y), ("zoom", camera.zoom)):
            points: list[tuple[int, float, EaseSpec]] = [(0, base, "linear")]
            points += [
                (keyframe.f, value, keyframe.ease)
                for keyframe in camera.keyframes
                if (value := getattr(keyframe, name)) is not None
            ]
            tracks[name] = points
        return (
            interpolate(tracks["x"], f),
            interpolate(tracks["y"], f),
            max(1e-3, interpolate(tracks["zoom"], f)),
        )

    def _apply_camera(self, frame: NDArray[np.uint8], f: int) -> NDArray[np.uint8]:
        """Crop the zoomed camera window and scale it back to the frame size."""
        camera = self.tl.camera
        if camera is None:
            return frame
        x, y, zoom = self.camera_at(f)
        if zoom == 1.0 and (x, y) == (0.5, 0.5):
            return frame
        crop_w, crop_h = max(1, round(self.w / zoom)), max(1, round(self.h / zoom))
        left = min(max(0, round(x * self.w - crop_w / 2)), self.w - crop_w)
        top = min(max(0, round(y * self.h - crop_h / 2)), self.h - crop_h)
        img = Image.fromarray(frame).crop((left, top, left + crop_w, top + crop_h))
        return np.asarray(img.resize((self.w, self.h), Image.Resampling.LANCZOS))
