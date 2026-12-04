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
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from moviepy import VideoFileClip
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter

from ..schemas import (
    ColorSource,
    GradientSource,
    ImageSource,
    Layer,
    ParticlesSource,
    ShapeSource,
    TextSource,
    Timeline,
    VideoSource,
)
from . import ffmpeg, transitions
from .captions import CaptionTrack, load_words
from .colors import rgba
from .easing import ease
from .fx import EFFECTS, FxTime
from .text import find_font, load_font, render_text, text_direction

DEFAULT_EASE = {"pop": "outBack", "drop": "outBounce"}
FULL_FRAME = (ColorSource, GradientSource, ParticlesSource)
Resolver = Callable[[str], Path]


class State(NamedTuple):
    x: float  # anchor position, pixels
    y: float
    scale: float
    rotation: float
    opacity: float
    reveal: float = 1.0  # fraction visible for wipes
    reveal_dir: str = ""
    blur: float = 0.0


def interpolate(points: list[tuple[int, float, str]], rel: int) -> float:
    """Value at ``rel`` from (frame, value, ease) points sorted by frame; held after the last point."""
    prev_f, value = points[0][0], points[0][1]
    for f, v, name in points[1:]:
        if rel < f:
            return value + (v - value) * ease(name, (rel - prev_f) / (f - prev_f))
        prev_f, value = f, v
    return value


def apply_motion(kind: str, v: float, s: State, w: int, h: int) -> State:
    """Blend a state toward its enter/exit pose; v = 1 is fully present, v = 0 fully gone."""
    gone = 1 - v
    match kind:
        case "pop":
            return s._replace(scale=s.scale * v)
        case "fade":
            return s._replace(opacity=s.opacity * v)
        case "slide_left" | "slide_right":
            return s._replace(x=s.x + gone * w * (1 if kind == "slide_left" else -1))
        case "slide_up" | "slide_down":
            return s._replace(y=s.y + gone * h * (1 if kind == "slide_up" else -1))
        case "zoom_in" | "zoom_out":
            start = 0.6 if kind == "zoom_in" else 1.4
            return s._replace(scale=s.scale * (start + (1 - start) * v), opacity=s.opacity * min(1.0, v * 1.5))
        case "spin":
            return s._replace(rotation=s.rotation + gone * 360, scale=s.scale * v)
        case "drop":
            return s._replace(y=s.y - gone * h * 0.6)
        case "blur":
            return s._replace(blur=gone * 24, opacity=s.opacity * v)
    return s._replace(reveal=v, reveal_dir=kind.removeprefix("wipe_"))  # wipe_left/right/up/down


def apply_idle(kind: str, t: float, amount: float, seed: int, f: int, energy: float, s: State, h: int) -> State:
    tau = 2 * math.pi * t
    match kind:
        case "float":
            return s._replace(y=s.y + math.sin(tau * 0.5) * 0.01 * h * amount)
        case "bounce":
            return s._replace(y=s.y - abs(math.sin(math.pi * t * 1.5)) * 0.02 * h * amount)
        case "wobble":
            return s._replace(rotation=s.rotation + math.sin(tau) * 3 * amount)
        case "pulse":
            return s._replace(scale=s.scale * (1 + 0.04 * amount * math.sin(tau)))
        case "drift":
            return s._replace(
                x=s.x + math.sin(tau * 0.23 + seed) * 0.01 * h * amount,
                y=s.y + math.cos(tau * 0.31 + seed) * 0.01 * h * amount,
            )
        case "shake":
            dx, dy, dr = np.random.default_rng((seed, f)).normal(0, 1, 3)
            return s._replace(
                x=s.x + dx * 0.004 * h * amount,
                y=s.y + dy * 0.004 * h * amount,
                rotation=s.rotation + dr * 0.5 * amount,
            )
        case "spin":
            return s._replace(rotation=s.rotation + 90 * t * amount)
    return s._replace(y=s.y - energy * 0.015 * h * amount, scale=s.scale * (1 + 0.03 * amount * energy))  # audio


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


def apply_layer_style(img: Image.Image, s: State) -> Image.Image:
    """Blur, wipe-reveal and opacity, in that order; returns the styled image."""
    if s.blur > 0.5:
        img = _premul_filter(img, ImageFilter.GaussianBlur(s.blur))
    if s.reveal < 1:
        img = _reveal(img, max(s.reveal, 0.0), s.reveal_dir)
    if s.opacity < 1:
        img = img.copy()
        img.putalpha(img.getchannel("A").point(lambda a: round(a * s.opacity)))
    return img


def layer_affine_transfer(
    img_w: int,
    img_h: int,
    s: State,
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
    th = math.radians(s.rotation)
    m = np.array([[math.cos(th) * sx, math.sin(th) * sy], [-math.sin(th) * sx, math.cos(th) * sy]])
    a, p = np.array(anchor), np.array(pos)
    corners = np.array([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]]) - a
    mapped = corners @ m.T + p
    x0, y0 = (max(0, math.floor(v)) for v in mapped.min(axis=0))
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


class Compositor:
    def __init__(self, tl: Timeline, resolve: Resolver, ffmpeg_bin: str = "ffmpeg") -> None:
        self.tl, self.resolve, self.ffmpeg = tl, resolve, ffmpeg_bin
        self.w, self.h = tl.width, tl.height
        self.layers = sorted(tl.layers, key=lambda layer: layer.z)
        self.fx = {layer.id: [EFFECTS.parse(e.name, e.params) for e in layer.effects] for layer in tl.layers}
        self._cache: dict[Any, Image.Image] = {}
        self._videos: dict[str, Any] = {}
        self._energy: dict[str, NDArray[np.float32]] = {}
        self._fonts: dict[tuple[str | None, str], str] = {}
        self._particles: dict[str, NDArray[np.float64]] = {}
        self.captions = None
        if tl.captions:
            words = tl.captions.words
            data = json.loads(self.resolve(words).read_text(encoding="utf-8")) if isinstance(words, str) else words
            self.captions = CaptionTrack(load_words(data), tl.captions.max_words, tl.captions.max_gap_s)

    def close(self) -> None:
        for clip in self._videos.values():
            clip.close()
        self._videos.clear()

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
            case _:
                return self._particles_frame(layer.id, src, t)

    def _cached(self, key: Any, make: Callable[[], Image.Image]) -> Image.Image:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def _video_frame(self, key: str, src: VideoSource, t: float) -> Image.Image:
        clip = self._videos.get(key)
        if clip is None:
            clip = self._videos[key] = VideoFileClip(str(self.resolve(src.asset)), audio=False)
        local = src.start_s + t * src.speed
        local = local % clip.duration if src.loop else min(local, clip.duration - 0.5 / clip.fps)
        return Image.fromarray(clip.get_frame(local)).convert("RGBA")

    def _gradient(self, src: GradientSource, t: float) -> Image.Image:
        sw, sh = max(2, self.w // 4), max(2, self.h // 4)  # gradients are smooth: compute small, upscale
        a = math.radians(src.angle + src.speed * t)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        proj = (xx / sw - 0.5) * math.cos(a) + (yy / sh - 0.5) * math.sin(a)
        span = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        u = (proj + span) / (2 * span)
        stops = np.linspace(0, 1, len(src.colors))
        cols = np.array([rgba(c) for c in src.colors], np.float32)
        img = np.dstack([np.interp(u, stops, cols[:, i]) for i in range(4)]).astype(np.uint8)
        return Image.fromarray(img).resize((self.w, self.h), Image.Resampling.BILINEAR)

    def _shape(self, s: ShapeSource) -> Image.Image:
        w, h = max(1, round(s.width * self.w)), max(1, round(s.height * self.h))
        ss = 2  # supersample for clean edges
        img = Image.new("RGBA", (w * ss, h * ss))
        d = ImageDraw.Draw(img)
        fill, outline = rgba(s.color), rgba(s.outline) if s.outline else None
        lw = round(s.outline_width * min(w, h) * ss)
        box = (0, 0, w * ss - 1, h * ss - 1)
        cx, cy, r = w * ss / 2, h * ss / 2, min(w, h) * ss / 2
        match s.shape:
            case "rect":
                d.rectangle(box, fill=fill, outline=outline, width=lw)
            case "rounded":
                d.rounded_rectangle(box, radius=s.radius * min(w, h) * ss, fill=fill, outline=outline, width=lw)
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
                        cx + (r if i % 2 == 0 else r * 0.45) * math.sin(math.pi * i / s.points),
                        cy - (r if i % 2 == 0 else r * 0.45) * math.cos(math.pi * i / s.points),
                    )
                    for i in range(2 * s.points)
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

    def _particles_frame(self, key: str, s: ParticlesSource, t: float) -> Image.Image:
        if key not in self._particles:
            self._particles[key] = np.random.default_rng(s.seed).random((s.count, 5))
        x0, y0, k, phase, v = self._particles[key].T
        t *= s.speed
        alpha = np.full(s.count, 1.0)
        match s.mode:
            case "drift":
                x, y = (x0 + (v - 0.5) * t * 0.05) % 1, (y0 + (phase - 0.5) * t * 0.05) % 1
            case "rise":
                x, y = x0 + 0.01 * np.sin(t + phase * 6.28), (y0 - t * 0.05 * (0.5 + k)) % 1
            case "snow":
                x, y = x0 + 0.02 * np.sin(t * 1.3 + phase * 6.28), (y0 + t * 0.04 * (0.5 + k)) % 1
            case "burst":
                dist = (t / 1.5) ** 0.6 * 0.5 * (0.5 + k)
                x = 0.5 + np.cos(phase * 6.28) * dist * self.h / self.w
                y = 0.5 + np.sin(phase * 6.28) * dist
                alpha *= max(0.0, 1 - t / 1.5)
            case _:  # sparkle
                x, y = x0, y0
                alpha *= np.sin(t * 4 * (0.5 + v) + phase * 6.28) ** 2
        r0, r1 = s.size
        radius = (r0 + (r1 - r0) * k) * self.h / 1080
        cr, cg, cb, ca = rgba(s.color)
        img = Image.new("RGBA", (self.w, self.h))
        d = ImageDraw.Draw(img)
        for xi, yi, ri, ai in zip(x * self.w, y * self.h, radius, alpha, strict=True):
            if ai > 0.01:
                d.ellipse((xi - ri, yi - ri, xi + ri, yi + ri), fill=(cr, cg, cb, int(ca * ai)))
        return img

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
            pts += [(k.f, v, k.ease) for k in layer.keyframes if (v := getattr(k, prop)) is not None]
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
        s: State,
        base: tuple[float, float],
        anchor: tuple[float, float],
    ) -> tuple[int, int, int, int] | None:
        """Composite ``img`` onto ``canvas``; returns the touched box (x0, y0, x1, y1) or None when off-screen."""
        sx, sy = base[0] * s.scale, base[1] * s.scale
        if s.opacity <= 0 or sx * img.width < 0.5 or sy * img.height < 0.5:
            return None
        img = apply_layer_style(img, s)
        transfer = layer_affine_transfer(img.width, img.height, s, sx, sy, anchor, (s.x, s.y), self.w, self.h)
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

    def draw_layer(self, canvas: Image.Image, layer: Layer, f: int) -> None:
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
        ax, ay = layer.transform.anchor
        self.place(
            canvas,
            img,
            layer,
            self.state(layer, f),
            self.base_scale(layer, w0, h0),
            (ax * w0 + pad[0], ay * h0 + pad[1]),
        )

    def caption_image(self, gi: int, wi: int) -> Image.Image:
        spec = self.tl.captions
        assert spec is not None
        assert self.captions is not None
        group = self.captions.groups[gi]
        text = " ".join(w.w for w in group)
        size = max(8, round(spec.size * self.h))
        font = load_font(self.font_for(spec.font, text), size)
        direction = text_direction(text)
        words = [w.w for w in group]
        widths = [font.getlength(w, direction=direction) for w in words]
        gap = font.getlength(" ", direction=direction)
        stroke = round(spec.stroke * size)
        ascent, descent = font.getmetrics()
        img = Image.new(
            "RGBA",
            (math.ceil(sum(widths) + gap * (len(words) - 1)) + 2 * stroke + 4, ascent + descent + 2 * stroke + 4),
        )
        d = ImageDraw.Draw(img)
        order = range(len(words) - 1, -1, -1) if direction == "rtl" else range(len(words))
        x = stroke + 2.0
        for i in order:
            d.text(
                (x, stroke + 2),
                words[i],
                font=font,
                fill=rgba(spec.highlight if i == wi else spec.color),
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, 255),
                direction=direction,
            )
            x += widths[i] + gap
        return img

    def frame(self, f: int) -> NDArray[np.uint8]:
        canvas = Image.new("RGBA", (self.w, self.h), rgba(self.tl.background))
        for layer in self.layers:
            if layer.start_f <= f < layer.end_f:
                self.draw_layer(canvas, layer, f)
        if self.captions and self.tl.captions:
            active = self.captions.active(f / self.tl.fps)
            if active:
                cap = self._cached(("caption", *active), lambda: self.caption_image(*active))
                canvas.alpha_composite(
                    cap, (round((self.w - cap.width) / 2), round(self.tl.captions.y * self.h - cap.height / 2))
                )
        return transitions.apply(np.asarray(canvas.convert("RGB")), f, self.tl.transitions)
