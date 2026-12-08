"""The compositor: frame ``f`` of a :class:`Timeline`, as a pure function of ``f``.

Per active layer (sorted by z): draw its source, run its effects, work out its state at ``f`` (base transform,
keyframes, enter/exit motion, idle motion), then place it with one exact affine map. Layers are resampled in
premultiplied alpha, so cut-out edges get no dark fringe. Captions and transitions are applied last.

Coordinates are continuous pixels with y down; rotation is counter-clockwise on screen. The forward map of a
layer pixel ``p`` is ``T + R · S · (p - a)`` with ``a`` the anchor in layer pixels and ``T`` its frame position.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from moviepy import VideoFileClip
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from ..config import skia_available
from ..css_transform import PERSPECTIVE_PX
from ..schemas import (
    AudioSource,
    ColorSource,
    GradientSource,
    ImageSource,
    Layer,
    PageSource,
    ParticlesSource,
    ShapeSource,
    TextSource,
    Timeline,
    VideoSource,
)
from ..svg_scene import SubtreeCache, SvgNode
from ..svg_scene import render as render_svg
from ..video_spec import reversed_source_frames
from . import ffmpeg, transitions
from .captions import CaptionTrack, load_words
from .colors import rgba
from .easing import ease
from .fx import EFFECTS, FxTime
from .svg_raster import rasterize_svg
from .text import find_font, load_font, render_text, text_direction

DEFAULT_EASE = {"pop": "outBack", "drop": "outBounce"}
FULL_FRAME = (ColorSource, GradientSource, ParticlesSource)
Resolver = Callable[[str], Path]
# Idle decoder release: a decoder untouched for longer than IDLE_RELEASE_S is closed, and
# frame() checks at most once per IDLE_RELEASE_INTERVAL_S so the check stays free.
IDLE_RELEASE_S = 30.0
IDLE_RELEASE_INTERVAL_S = 1.0


class State(NamedTuple):
    x: float  # anchor position, pixels
    y: float
    scale: float
    rotation: float
    opacity: float
    reveal: float = 1.0  # fraction visible for wipes
    reveal_dir: str = ""
    blur: float = 0.0


class BufferedFrame(NamedTuple):
    """One preview-buffer entry: the composited frame and the boxes its layers touched."""

    image: NDArray[np.uint8]
    boxes: dict[str, tuple[int, int, int, int]]


@dataclass
class VideoDecoder:
    """One open video decoder plus the bookkeeping idle release needs.

    ``last_access`` is a :func:`time.monotonic` stamp refreshed on every decode;
    ``in_use`` counts decodes in flight so :meth:`Compositor.release_idle` never
    closes a decoder another thread is reading.
    """

    clip: Any
    last_access: float
    in_use: int = 0


def interpolate(points: list[tuple[int, float, str]], rel: int) -> float:
    """Value at ``rel`` from (frame, value, ease) points sorted by frame; held after the last point.

    Keyframe tracks always start with a ``(0, base, "linear")`` anchor so a
    layer with no keyframes for a property simply holds its base transform.
    """
    prev_frame, value = points[0][0], points[0][1]
    for frame, val, name in points[1:]:
        if rel < frame:
            return value + (val - value) * ease(name, (rel - prev_frame) / (frame - prev_frame))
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


def _reveal(img: Image.Image, frac: float, direction: str) -> Image.Image:
    w, h = img.size
    mask = Image.new("L", img.size, 0)
    box = {
        "right": (0, 0, w * frac, h),
        "left": (w * (1 - frac), 0, w, h),
        "down": (0, 0, w, h * frac),
        "up": (0, h * (1 - frac), w, h),
    }[direction]
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    out = img.copy()
    out.putalpha(Image.fromarray(np.minimum(np.asarray(img.getchannel("A")), np.asarray(mask))))
    return out


def apply_layer_style(img: Image.Image, state: State) -> Image.Image:
    """Blur, wipe-reveal and opacity, in that order; returns the styled image."""
    if state.blur > 0.5:
        img = _premul_filter(img, ImageFilter.GaussianBlur(state.blur))
    if state.reveal < 1:
        img = _reveal(img, max(state.reveal, 0.0), state.reveal_dir)
    if state.opacity < 1:
        img = img.copy()
        img.putalpha(img.getchannel("A").point(lambda a: round(a * state.opacity)))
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


def depth_scale(z: float) -> float:
    """Scale factor of a 3D depth ``z`` in pixels: ``1 + z/1000`` clamped to ``[0.1, 10]``.

    Uses the same camera distance as the CSS side (:data:`~vicp.core.css_transform.PERSPECTIVE_PX`),
    so +1000 px brings a layer twice as close and -900 px or less shrinks it to a tenth.
    """
    return min(10.0, max(0.1, 1.0 + z / 1000.0))


def perspective_coeffs(
    source: list[tuple[float, float]], screen: list[tuple[float, float]]
) -> tuple[float, ...] | None:
    """PERSPECTIVE coefficients sampling ``source`` from ``screen`` (the inverse of the quad map).

    ``screen`` holds the on-screen position of each source corner, in output-box pixels. The
    coefficients follow ``Image.transform(PERSPECTIVE)``: output ``(x, y)`` samples source
    ``((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1))``.
    Returns ``None`` when the quad is degenerate - sub-pixel area (an edge-on plane) or corners
    no homography can map (coincident points).
    """
    area = abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(screen, screen[1:] + screen[:1], strict=True))) / 2
    if area < 1.0:
        return None
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (u, v), (x, y) in zip(source, screen, strict=True):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs += [u, v]
    try:
        h = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))
    except np.linalg.LinAlgError:
        return None
    return tuple(float(value) for value in h)


def layer_perspective_transfer(
    img_w: int,
    img_h: int,
    state: State,
    sx: float,
    sy: float,
    anchor: tuple[float, float],
    pos: tuple[float, float],
    canvas_w: int,
    canvas_h: int,
    rotation_x: float,
    rotation_y: float,
) -> tuple[int, int, int, int, tuple[float, ...]] | None:
    """Forward-map a tilted layer to the canvas box plus inverse PERSPECTIVE coefficients.

    The layer's corners are scaled, turned in-plane by the state rotation, tilted about the
    vertical (``rotation_y``) then horizontal (``rotation_x``) axes, projected with the CSS
    camera and moved to the anchor position - the CSS order ``rotateX(rx) rotateY(ry) rotate(t)``,
    where the rightmost transform applies first. Returns ``(x0, y0, x1, y1, coeffs)`` or ``None``
    when the layer lands fully off-screen or the tilt is edge-on. Pure geometry: no image
    allocation here.
    """
    theta = math.radians(state.rotation)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    tilt, turn = math.radians(rotation_x), math.radians(rotation_y)
    cos_x, sin_x, cos_y, sin_y = math.cos(tilt), math.sin(tilt), math.cos(turn), math.sin(turn)
    ax, ay = anchor
    px, py = pos
    screen: list[tuple[float, float]] = []
    for cx, cy in ((0.0, 0.0), (float(img_w), 0.0), (float(img_w), float(img_h)), (0.0, float(img_h))):
        vx, vy = (cx - ax) * sx, (cy - ay) * sy
        vx, vy = vx * cos_t + vy * sin_t, -vx * sin_t + vy * cos_t
        vx, vz = vx * cos_y, -vx * sin_y
        vy, vz = vy * cos_x - vz * sin_x, vy * sin_x + vz * cos_x
        k = PERSPECTIVE_PX / max(1.0, PERSPECTIVE_PX - vz)  # perspective divide, clamped in front of the camera
        screen.append((vx * k + px, vy * k + py))
    x0 = max(0, math.floor(min(p[0] for p in screen)))
    y0 = max(0, math.floor(min(p[1] for p in screen)))
    x1 = min(canvas_w, math.ceil(max(p[0] for p in screen)))
    y1 = min(canvas_h, math.ceil(max(p[1] for p in screen)))
    if x1 <= x0 or y1 <= y0:
        return None
    corners = [(0.0, 0.0), (float(img_w), 0.0), (float(img_w), float(img_h)), (0.0, float(img_h))]
    coeffs = perspective_coeffs(corners, [(x - x0, y - y0) for x, y in screen])
    if coeffs is None:
        return None
    return x0, y0, x1, y1, coeffs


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


class Compositor:
    def __init__(
        self,
        tl: Timeline,
        resolve: Resolver,
        ffmpeg_bin: str = "ffmpeg",
        *,
        svg_cache: bool = True,
        buffer_frames: int = 0,
    ) -> None:
        """Compositor for one timeline.

        Args:
            tl: The timeline to draw frames from.
            resolve: Maps asset references to paths.
            ffmpeg_bin: ffmpeg executable used for audio decoding.
            svg_cache: Share one static-subtree cache across SVG renders
                (:meth:`svg_image`); pass ``False`` to serialise every tree afresh.
            buffer_frames: Keep up to this many recently composited frames in an
                LRU that :meth:`frame` reuses (see :meth:`buffer_stats`); 0, the
                default, disables the buffer and leaves frame output unchanged.

        Raises:
            ValueError: When ``buffer_frames`` is negative.
        """
        if buffer_frames < 0:
            raise ValueError("buffer_frames must be >= 0")
        self.tl, self.resolve, self.ffmpeg = tl, resolve, ffmpeg_bin
        # Graphics backend: skia when available and requested, else Pillow (default).
        self.backend = (
            "skia"
            if os.environ.get("VICP_GRAPHICS_BACKEND", "pillow").strip().lower() == "skia" and skia_available()
            else "pillow"
        )
        self._skia: Any = None  # lazy SkiaCanvas, created on first skia frame
        # SVG scene trees serialise through their own static-subtree cache; the frame
        # caches below are untouched, so non-SVG layers render exactly as before.
        self.svg_cache: SubtreeCache | None = SubtreeCache() if svg_cache else None
        self.w, self.h = tl.width, tl.height
        self.layers = sorted(tl.layers, key=lambda layer: layer.z)
        self.fx = {layer.id: [EFFECTS.parse(e.name, e.params) for e in layer.effects] for layer in tl.layers}
        # Frame-image memo: static sources render once per layer id. The
        # typewriter branch below keys by (layer id, char count), so one image
        # per frame of the run is pinned for the whole render — bounded by the
        # typewriter length in practice, not by time; do not add time-varying
        # keys here without an eviction policy.
        self._cache: dict[Any, Image.Image] = {}
        self._videos: dict[str, VideoDecoder] = {}
        self._energy: dict[str, NDArray[np.float32]] = {}
        self._fonts: dict[tuple[str | None, str], str] = {}
        self._particles: dict[str, NDArray[np.float64]] = {}
        # Preview buffer and decoder bookkeeping, guarded by one re-entrant lock so
        # hit/miss counters, access stamps and the LRU stay consistent across threads.
        self.buffer_frames = buffer_frames
        self._buffer: OrderedDict[int, BufferedFrame] = OrderedDict()
        self._buffer_stats = {"hits": 0, "misses": 0, "evictions": 0}
        self._lock = threading.RLock()
        self._last_idle_release = -math.inf
        self.captions = None
        if tl.captions:
            words = tl.captions.words
            data = json.loads(self.resolve(words).read_text(encoding="utf-8")) if isinstance(words, str) else words
            self.captions = CaptionTrack(load_words(data), tl.captions.max_words, tl.captions.max_gap_s)

    def close(self) -> None:
        """Close every open video decoder and drop the preview buffer."""
        with self._lock:
            decoders = list(self._videos.values())
            self._videos.clear()
            self._buffer.clear()
        for decoder in decoders:
            decoder.clip.close()

    # ---------------------------------------------------------------------------------------- media caches
    def buffer_stats(self) -> dict[str, int]:
        """Preview-buffer counters: ``hits``, ``misses`` and ``evictions`` (all zero when disabled)."""
        with self._lock:
            return dict(self._buffer_stats)

    def release_idle(self, now: float | None = None, max_idle_s: float = IDLE_RELEASE_S) -> int:
        """Close video decoders idle for longer than ``max_idle_s``; returns how many were closed.

        A decoder with a decode in flight is kept. :meth:`frame` calls this
        opportunistically at most once per second; call it directly to release
        decoders outside a render (for example when a preview goes quiet).

        Args:
            now: Reference time in seconds on the :func:`time.monotonic` clock;
                defaults to the current time.
            max_idle_s: Idle threshold in seconds; a decoder used exactly that
                long ago stays open.

        Returns:
            The number of decoders closed.

        Raises:
            ValueError: When ``max_idle_s`` is negative.
        """
        if max_idle_s < 0:
            raise ValueError("max_idle_s must be >= 0")
        moment = time.monotonic() if now is None else now
        with self._lock:
            stale = [
                key
                for key, decoder in self._videos.items()
                if decoder.in_use == 0 and moment - decoder.last_access > max_idle_s
            ]
            released = [self._videos.pop(key) for key in stale]
        for decoder in released:
            decoder.clip.close()
        return len(released)

    def _buffer_get(self, f: int) -> BufferedFrame | None:
        """Buffered frame ``f``, marked most recently used, or ``None`` on a miss (counted)."""
        if self.buffer_frames == 0:
            return None
        with self._lock:
            entry = self._buffer.get(f)
            if entry is None:
                self._buffer_stats["misses"] += 1
                return None
            self._buffer.move_to_end(f)
            self._buffer_stats["hits"] += 1
            return entry

    def _buffer_put(self, f: int, image: NDArray[np.uint8], boxes: dict[str, tuple[int, int, int, int]]) -> None:
        """Store frame ``f``, evicting the least recently used entry beyond the capacity."""
        if self.buffer_frames == 0:
            return
        with self._lock:
            self._buffer[f] = BufferedFrame(image, boxes)
            self._buffer.move_to_end(f)
            while len(self._buffer) > self.buffer_frames:
                self._buffer.popitem(last=False)
                self._buffer_stats["evictions"] += 1

    def _maybe_release_idle(self) -> None:
        """Release idle decoders, at most once per :data:`IDLE_RELEASE_INTERVAL_S`."""
        moment = time.monotonic()
        with self._lock:
            if not self._videos or moment - self._last_idle_release < IDLE_RELEASE_INTERVAL_S:
                return
            self._last_idle_release = moment
        self.release_idle(moment)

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

    # ---------------------------------------------------------------------------------------- svg
    def svg_markup(self, node: SvgNode) -> str:
        """Serialise an SVG scene tree, reusing static subtrees when the cache is enabled.

        Args:
            node: Root of the scene tree (usually an :func:`~vicp.core.svg_scene.svg` node).

        Returns:
            The SVG document as markup, identical to :func:`vicp.core.svg_scene.render`.
        """
        if self.svg_cache is None:
            return render_svg(node)
        return self.svg_cache.render(node)

    def svg_image(self, node: SvgNode) -> Image.Image:
        """Rasterise an SVG scene tree into a frame-sized RGBA image.

        Markup comes from :meth:`svg_markup`, so unchanged static subtrees are
        serialised once. When the skia graphics backend is active the document is
        drawn through Skia's ``SVGDOM``; on every other host (the default) it is
        drawn by :func:`vicp.core.media.svg_raster.rasterize_svg` with Pillow.

        Args:
            node: Root of the scene tree, in the frame's coordinate space.

        Returns:
            An RGBA image exactly ``(self.w, self.h)``, ready to composite.
        """
        markup = self.svg_markup(node)
        canvas = self.skia_canvas
        if canvas is not None:  # pragma: no cover - skia backend only
            try:
                canvas.clear((0, 0, 0, 0))
                canvas.draw_svg(markup, self.w, self.h)
                return Image.fromarray(np.ascontiguousarray(canvas.to_numpy()))
            except Exception:
                self.backend = "pillow"
                self._skia = None
        return rasterize_svg(markup, (self.w, self.h))

    def draw_svg(self, canvas: Image.Image, node: SvgNode) -> None:
        """Rasterise ``node`` and alpha-composite it onto a frame ``canvas``.

        Args:
            canvas: Frame-sized RGBA canvas, modified in place.
            node: Root of the scene tree to draw over it.
        """
        canvas.alpha_composite(self.svg_image(node))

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
            case AudioSource() | PageSource():
                # Audio has no picture and a page needs a browser: neither is drawn here.
                return Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
            case _:
                return self._particles_frame(layer.id, src, t)

    def _cached(self, key: Any, make: Callable[[], Image.Image]) -> Image.Image:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _video_frame(self, key: str, src: VideoSource, t: float) -> Image.Image:
        # Lazily opened per layer and kept for the render until release_idle() or
        # close(); H.264 seeks are GOP-bound, so long video layers dominate scrub
        # cost - prefer short loops over full decodes (no behavior change, just the
        # cost model). in_use lasts until the decoded frame is returned, so idle
        # release can never close a decoder mid-read.
        with self._lock:
            decoder = self._videos.get(key)
            if decoder is None:
                decoder = self._videos[key] = VideoDecoder(
                    VideoFileClip(str(self.resolve(src.asset)), audio=False), time.monotonic()
                )
            decoder.last_access = time.monotonic()
            decoder.in_use += 1
        try:
            clip = decoder.clip
            local = self._video_time(src, clip, t)
            local = local % clip.duration if src.loop else min(local, clip.duration - 0.5 / clip.fps)
            return Image.fromarray(clip.get_frame(local)).convert("RGBA")
        finally:
            with self._lock:
                decoder.in_use -= 1
                decoder.last_access = time.monotonic()

    def _video_time(self, src: VideoSource, clip: Any, t: float) -> float:
        """Source time for local time ``t``: start offset, speed and, when asked, reverse.

        Reverse plays the fragment ``[start_s, end_s)`` backwards, so local
        frame ``n`` shows source frame ``reversed_source_frames(start, end, n)``
        - the fragment's last frame first. A fragment shorter than one frame
        holds its start.
        """
        offset = src.clamped_duration(t * src.speed)
        if not src.reverse:
            return src.start_s + offset
        end_s = min(src.end_s if src.end_s is not None else clip.duration, clip.duration)
        start_f, end_f = round(src.start_s * clip.fps), round(end_s * clip.fps)
        if end_f <= start_f:
            return src.start_s
        source_f = reversed_source_frames(start_f, end_f, min(round(offset * clip.fps), end_f - start_f - 1))
        return float(source_f / clip.fps)

    def _gradient(self, src: GradientSource, t: float) -> Image.Image:
        # Gradients are smooth: project a quarter-size mask, then upscale.
        # Animated gradients rebuild the small mask per frame; only the angle
        # projection moves, so per-frame work stays proportional to pixels/16.
        sw, sh = max(2, self.w // 4), max(2, self.h // 4)
        a = math.radians(src.angle + src.speed * t)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        proj = (xx / sw - 0.5) * math.cos(a) + (yy / sh - 0.5) * math.sin(a)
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
        lw = round(spec.outline_width * min(w, h) * ss)
        box = (0, 0, w * ss - 1, h * ss - 1)
        cx, cy, r = w * ss / 2, h * ss / 2, min(w, h) * ss / 2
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
                d.ellipse(box, outline=fill, width=max(lw, round(0.12 * min(w, h) * ss)))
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
            case _:  # line
                d.rectangle(box, fill=fill)
        return img.resize((w, h), Image.Resampling.LANCZOS)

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

    def state(self, layer: Layer, f: int) -> State:
        rel, dur = f - layer.start_f, layer.end_f - layer.start_f
        tr = layer.transform
        values = {}
        for prop, base in (
            ("x", tr.x),
            ("y", tr.y),
            ("scale", tr.scale),
            ("rotation", tr.rotation),
            ("opacity", tr.opacity),
        ):
            pts = [(0, base, "linear")]
            pts += [
                (keyframe.f, val, keyframe.ease)
                for keyframe in layer.keyframes
                if (val := getattr(keyframe, prop)) is not None
            ]
            values[prop] = interpolate(pts, rel)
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
        return s

    def base_scale(self, layer: Layer, w0: int, h0: int) -> tuple[float, float]:
        tr = layer.transform
        if isinstance(layer.source, FULL_FRAME) and tr.width is None and tr.height is None:
            return 1.0, 1.0
        sx = tr.width * self.w / w0 if tr.width else None
        sy = tr.height * self.h / h0 if tr.height else None
        if sx is not None and sy is not None:
            if tr.fit == "stretch":
                return sx, sy
            k = min(sx, sy) if tr.fit == "contain" else max(sx, sy)
            return k, k
        k = sx if sx is not None else sy if sy is not None else 1.0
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
        depth = depth_scale(layer.transform.z)
        sx, sy = base[0] * layer_state.scale * depth, base[1] * layer_state.scale * depth
        if layer_state.opacity <= 0 or sx * img.width < 0.5 or sy * img.height < 0.5:
            return None
        img = apply_layer_style(img, layer_state)
        if layer.transform.rotation_x or layer.transform.rotation_y:
            projected = layer_perspective_transfer(
                img.width,
                img.height,
                layer_state,
                sx,
                sy,
                anchor,
                (layer_state.x, layer_state.y),
                self.w,
                self.h,
                layer.transform.rotation_x,
                layer.transform.rotation_y,
            )
            if projected is None:
                return None
            x0, y0, x1, y1, coeffs = projected
            mode = Image.Transform.PERSPECTIVE
        else:
            transfer = layer_affine_transfer(
                img.width, img.height, layer_state, sx, sy, anchor, (layer_state.x, layer_state.y), self.w, self.h
            )
            if transfer is None:
                return None
            x0, y0, x1, y1, coeffs = transfer
            mode = Image.Transform.AFFINE
        out = img.convert("RGBa").transform((x1 - x0, y1 - y0), mode, coeffs, Image.Resampling.BICUBIC).convert("RGBA")
        blend_layer_onto(canvas, out, (x0, y0, x1, y1), layer.blend)
        return x0, y0, x1, y1

    def draw_layer(self, canvas: Image.Image, layer: Layer, f: int) -> tuple[int, int, int, int] | None:
        """Draw one layer; returns the canvas box it touched (for id labels), or None when off-screen."""
        img = self.source(layer, f)
        w0, h0 = img.size
        if self.fx[layer.id]:
            rel = f - layer.start_f
            ft = FxTime(f, rel / self.tl.fps, rel / max(1, layer.end_f - layer.start_f - 1))
            arr = np.asarray(img)
            for entry, params in self.fx[layer.id]:
                arr = entry.fn(arr, params, ft)
            img = Image.fromarray(np.ascontiguousarray(arr))
        pad = ((img.width - w0) / 2, (img.height - h0) / 2)  # padding effects grow the layer evenly
        anchor_x, anchor_y = layer.transform.anchor
        return self.place(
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

    def frame(self, f: int, boxes: dict[str, tuple[int, int, int, int]] | None = None) -> NDArray[np.uint8]:
        """Frame ``f`` as an RGB array; ``boxes`` collects each drawn layer's id and canvas box.

        With ``buffer_frames > 0`` recently composited frames are kept in an LRU and
        reused on later calls: treat the returned array as read-only then, since a
        hit hands back the buffered one. Idle video decoders are released
        opportunistically (at most once per second), which never changes the picture.
        """
        self._maybe_release_idle()
        buffered = self._buffer_get(f)
        if buffered is not None:
            if boxes is not None:
                boxes.update(buffered.boxes)
            return buffered.image
        canvas = Image.new("RGBA", (self.w, self.h), rgba(self.tl.background))
        touched: dict[str, tuple[int, int, int, int]] = {}
        for layer in self.layers:
            if layer.enabled and layer.start_f <= f < layer.end_f:
                box = self.draw_layer(canvas, layer, f)
                if box is not None:
                    touched[layer.id] = box
        if boxes is not None:
            boxes.update(touched)
        if self.captions and self.tl.captions:
            active = self.captions.active(f / self.tl.fps)
            if active:
                cap = self._cached(("caption", *active), lambda: self.caption_image(*active))
                canvas.alpha_composite(
                    cap, (round((self.w - cap.width) / 2), round(self.tl.captions.y * self.h - cap.height / 2))
                )
        out = transitions.apply(np.asarray(canvas.convert("RGB")), f, self.tl.transitions)
        self._buffer_put(f, out, touched)
        return out
