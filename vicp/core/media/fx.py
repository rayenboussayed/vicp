"""Per-layer video effects. Each takes an RGBA uint8 array and returns one (same size unless it pads evenly).

Effects are pure functions of the pixels, their parameters and :class:`FxTime`; anything random is seeded with
the frame index, so a re-render produces identical frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter
from pydantic import Field

from ..schemas import Color, Strict
from .colors import rgba
from .registry import Registry

Arr = NDArray[np.uint8]
EFFECTS = Registry("effect")
fx = EFFECTS.register()


@dataclass(frozen=True, slots=True)
class FxTime:
    f: int  # absolute frame
    t: float  # seconds since the layer started
    u: float  # layer progress 0..1


def _split(img: Arr) -> tuple[NDArray[np.float32], Arr]:
    return img[..., :3].astype(np.float32), img[..., 3:]


def _join(rgb: NDArray[np.floating], alpha: Arr) -> Arr:
    return np.concatenate([np.clip(rgb, 0, 255).astype(np.uint8), alpha], axis=2)


def _luma(rgb: NDArray[np.floating]) -> NDArray[np.float32]:
    return (rgb @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


def _pil_rgb(img: Arr, flt: ImageFilter.Filter) -> Arr:
    """Run a Pillow filter on premultiplied RGBA so transparent edges do not bleed dark halos."""
    return np.asarray(Image.fromarray(img).convert("RGBa").filter(flt).convert("RGBA"))


class NoParams(Strict):
    pass


class Amount(Strict):
    amount: float = Field(1.0, ge=0, le=10)


class Seeded(Strict):
    amount: float = Field(1.0, ge=0, le=10)
    seed: int = 0


class Wave(Strict):
    amplitude: float = Field(6.0, ge=0, le=200, description="Horizontal displacement in pixels")
    wavelength: float = Field(80.0, gt=0, le=2000, description="Vertical distance between crests, pixels")
    speed: float = Field(2.0, gt=0, le=20, description="Cycles per second")


@fx
def brightness(img: Arr, p: Amount, ft: FxTime) -> Arr:
    """Multiply brightness (1 = unchanged)."""
    rgb, a = _split(img)
    return _join(rgb * p.amount, a)


@fx
def contrast(img: Arr, p: Amount, ft: FxTime) -> Arr:
    """Scale contrast around mid grey (1 = unchanged)."""
    rgb, a = _split(img)
    return _join((rgb - 128) * p.amount + 128, a)


@fx
def saturation(img: Arr, p: Amount, ft: FxTime) -> Arr:
    """Scale colour saturation (0 = grey, 1 = unchanged)."""
    rgb, a = _split(img)
    g = _luma(rgb)[..., None]
    return _join(g + (rgb - g) * p.amount, a)


class Hue(Strict):
    degrees: float = Field(30.0, ge=-360, le=360)
    speed: float = Field(0.0, description="Extra degrees per second, for cycling colours")


@fx
def hue_shift(img: Arr, p: Hue, ft: FxTime) -> Arr:
    """Rotate hues (YIQ rotation)."""
    rgb, a = _split(img)
    th = np.radians(p.degrees + p.speed * ft.t)
    to_yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32)
    rot = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]], np.float32)
    m = np.linalg.inv(to_yiq) @ rot @ to_yiq
    return _join(rgb @ m.T.astype(np.float32), a)


@fx
def grayscale(img: Arr, p: NoParams, ft: FxTime) -> Arr:
    """Black and white."""
    rgb, a = _split(img)
    return _join(np.repeat(_luma(rgb)[..., None], 3, axis=2), a)


@fx
def sepia(img: Arr, p: Amount, ft: FxTime) -> Arr:
    """Warm vintage tone (amount 0..1)."""
    rgb, a = _split(img)
    m = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], np.float32)
    k = min(p.amount, 1.0)
    return _join(rgb * (1 - k) + (rgb @ m.T) * k, a)


@fx
def invert(img: Arr, p: NoParams, ft: FxTime) -> Arr:
    """Negative image."""
    rgb, a = _split(img)
    return _join(255 - rgb, a)


class Levels(Strict):
    levels: int = Field(4, ge=2, le=64)


@fx
def posterize(img: Arr, p: Levels, ft: FxTime) -> Arr:
    """Reduce each channel to a few levels (comic look)."""
    rgb, a = _split(img)
    step = 255 / (p.levels - 1)
    return _join(np.round(rgb / step) * step, a)


class Level(Strict):
    level: float = Field(128, ge=0, le=255)


@fx
def threshold(img: Arr, p: Level, ft: FxTime) -> Arr:
    """Pure black and white split at a luma level."""
    rgb, a = _split(img)
    return _join(np.repeat((_luma(rgb) >= p.level)[..., None] * 255.0, 3, axis=2), a)


class Duotone(Strict):
    dark: Color = "#1b1464"
    light: Color = "#ffd23f"


@fx
def duotone(img: Arr, p: Duotone, ft: FxTime) -> Arr:
    """Map shadows to one colour and highlights to another."""
    rgb, a = _split(img)
    g = (_luma(rgb) / 255)[..., None]
    dark, light = (np.array(rgba(c)[:3], np.float32) for c in (p.dark, p.light))
    return _join(dark + (light - dark) * g, a)


class Tint(Strict):
    color: Color = "#ff6a00"
    amount: float = Field(0.3, ge=0, le=1)


@fx
def tint(img: Arr, p: Tint, ft: FxTime) -> Arr:
    """Blend toward a colour."""
    rgb, a = _split(img)
    return _join(rgb + (np.array(rgba(p.color)[:3], np.float32) - rgb) * p.amount, a)


class Grade(Strict):
    lift: float = Field(0.0, ge=-0.5, le=0.5, description="Raise or crush shadows")
    gamma: float = Field(1.0, gt=0.1, le=4)
    gain: float = Field(1.0, ge=0, le=4)
    temperature: float = Field(0.0, ge=-1, le=1, description="-1 cool .. +1 warm")


@fx
def color_grade(img: Arr, p: Grade, ft: FxTime) -> Arr:
    """Lift, gamma, gain and white balance in one pass."""
    rgb, a = _split(img)
    x = np.clip(rgb / 255 * p.gain + p.lift * (1 - rgb / 255), 0, 1) ** (1 / p.gamma)
    x = x * np.array([1 + 0.12 * p.temperature, 1.0, 1 - 0.12 * p.temperature], np.float32)
    return _join(x * 255, a)


class Radius(Strict):
    radius: float = Field(4.0, ge=0, le=200, description="Pixels")


@fx
def blur(img: Arr, p: Radius, ft: FxTime) -> Arr:
    """Gaussian blur."""
    return _pil_rgb(img, ImageFilter.GaussianBlur(p.radius))


@fx
def sharpen(img: Arr, p: Amount, ft: FxTime) -> Arr:
    """Unsharp mask (amount 1 = 100%)."""
    return _pil_rgb(img, ImageFilter.UnsharpMask(radius=2, percent=int(p.amount * 100), threshold=2))


class Glow(Strict):
    radius: float = Field(12.0, ge=1, le=200)
    strength: float = Field(0.8, ge=0, le=4)


@fx
def glow(img: Arr, p: Glow, ft: FxTime) -> Arr:
    """Bloom: a blurred copy screened over the image."""
    halo = _pil_rgb(img, ImageFilter.GaussianBlur(p.radius)).astype(np.float32)
    rgb, a = _split(img)
    lit = 255 - (255 - rgb) * (255 - halo[..., :3] * p.strength).clip(0, 255) / 255
    return _join(lit, np.maximum(a, halo[..., 3:].astype(np.uint8)))


@fx
def edge_detect(img: Arr, p: NoParams, ft: FxTime) -> Arr:
    """Outline drawing look."""
    edges = Image.fromarray(img[..., :3]).filter(ImageFilter.FIND_EDGES)
    return np.dstack([np.asarray(edges), img[..., 3]])


class Block(Strict):
    size: int = Field(12, ge=2, le=512, description="Block size in pixels")


@fx
def pixelate(img: Arr, p: Block, ft: FxTime) -> Arr:
    """Mosaic blocks."""
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((max(1, w // p.size), max(1, h // p.size)), Image.Resampling.BOX)
    return np.asarray(small.resize((w, h), Image.Resampling.NEAREST))


class Vignette(Strict):
    strength: float = Field(0.5, ge=0, le=1)
    radius: float = Field(0.75, gt=0, le=2)


@fx
def vignette(img: Arr, p: Vignette, ft: FxTime) -> Arr:
    """Darken the corners."""
    h, w = img.shape[:2]
    yy, xx = np.ogrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    falloff = np.clip((np.sqrt(xx**2 + yy**2) / p.radius - 0.5) * 1.6, 0, 1) ** 2
    rgb, a = _split(img)
    return _join(rgb * (1 - p.strength * falloff)[..., None], a)


@fx
def film_grain(img: Arr, p: Seeded, ft: FxTime) -> Arr:
    """Fine temporal grain (changes every frame, seeded)."""
    rgb, a = _split(img)
    noise = np.random.default_rng((p.seed, ft.f)).normal(0, 8 * p.amount, img.shape[:2]).astype(np.float32)
    return _join(rgb + noise[..., None], a)


class Scanlines(Strict):
    spacing: int = Field(4, ge=2, le=64)
    strength: float = Field(0.35, ge=0, le=1)
    speed: float = Field(0.0, description="Lines per second the pattern rolls")


@fx
def scanlines(img: Arr, p: Scanlines, ft: FxTime) -> Arr:
    """CRT scanlines."""
    rgb, a = _split(img)
    rows = (np.arange(img.shape[0]) + int(p.speed * ft.t)) % p.spacing == 0
    return _join(rgb * (1 - p.strength * rows[:, None, None]), a)


class Shift(Strict):
    shift: int = Field(6, ge=0, le=200, description="Pixels between the red and blue channels")


@fx
def chromatic_aberration(img: Arr, p: Shift, ft: FxTime) -> Arr:
    """RGB split."""
    out = img.copy()
    out[..., 0] = np.roll(img[..., 0], p.shift, axis=1)
    out[..., 2] = np.roll(img[..., 2], -p.shift, axis=1)
    return out


class Glitch(Strict):
    amount: float = Field(1.0, ge=0, le=5)
    slices: int = Field(12, ge=1, le=200)
    seed: int = 0


@fx
def glitch(img: Arr, p: Glitch, ft: FxTime) -> Arr:
    """Digital glitch: displaced horizontal slices and a channel split, re-seeded every frame."""
    rng = np.random.default_rng((p.seed, ft.f))
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(p.slices):
        y0 = int(rng.integers(0, h))
        y1 = min(h, y0 + int(rng.integers(2, max(3, h // 12))))
        out[y0:y1] = np.roll(out[y0:y1], int(rng.normal(0, w * 0.03 * p.amount)), axis=1)
    out[..., 0] = np.roll(out[..., 0], int(4 * p.amount), axis=1)
    return out


class Sticker(Strict):
    outline: int = Field(8, ge=0, le=64, description="White outline in pixels")
    color: Color = "#ffffff"
    shadow: int = Field(10, ge=0, le=100, description="Drop shadow blur in pixels")
    shadow_opacity: float = Field(0.45, ge=0, le=1)


@fx
def sticker(img: Arr, p: Sticker, ft: FxTime) -> Arr:
    """Die-cut sticker: outline plus soft shadow. Makes a cut-out (a head cut at the neck) read as deliberate."""
    pad = p.outline + 2 * p.shadow + 2
    src = Image.fromarray(np.pad(img, ((pad, pad), (pad, pad), (0, 0))))
    ring = src.getchannel("A").filter(ImageFilter.MaxFilter(2 * p.outline + 1)) if p.outline else src.getchannel("A")
    out = Image.new("RGBA", src.size)
    if p.shadow:
        shadow = Image.new("RGBA", src.size, (0, 0, 0, 0))
        shadow.putalpha(ring.point(lambda v: int(v * p.shadow_opacity)))
        out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(p.shadow / 2)), (p.shadow // 3, p.shadow // 2))
    border = Image.new("RGBA", src.size, rgba(p.color))
    border.putalpha(ring)
    out.alpha_composite(border)
    out.alpha_composite(src)
    return np.asarray(out)


class Shadow(Strict):
    dx: int = Field(12, ge=-200, le=200)
    dy: int = Field(16, ge=-200, le=200)
    blur: int = Field(12, ge=0, le=200)
    opacity: float = Field(0.5, ge=0, le=1)
    color: Color = "#000000"


@fx
def drop_shadow(img: Arr, p: Shadow, ft: FxTime) -> Arr:
    """Soft drop shadow (pads the layer evenly so its anchor does not move)."""
    pad = max(abs(p.dx), abs(p.dy)) + 2 * p.blur + 2
    src = Image.fromarray(np.pad(img, ((pad, pad), (pad, pad), (0, 0))))
    shadow = Image.new("RGBA", src.size, rgba(p.color))
    shadow.putalpha(src.getchannel("A").point(lambda v: int(v * p.opacity)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(p.blur / 2)) if p.blur else shadow
    out = Image.new("RGBA", src.size)
    out.alpha_composite(shadow, (max(p.dx, 0), max(p.dy, 0)), (max(-p.dx, 0), max(-p.dy, 0)))
    out.alpha_composite(src)
    return np.asarray(out)


class Corner(Strict):
    radius: float = Field(0.08, ge=0, le=0.5, description="Fraction of the shorter side")


@fx
def rounded_corners(img: Arr, p: Corner, ft: FxTime) -> Arr:
    """Round the corners (cards, device screens)."""
    h, w = img.shape[:2]
    r = p.radius * min(w, h)
    yy, xx = np.ogrid[:h, :w]
    dx = np.maximum(np.maximum(r - xx, xx - (w - 1 - r)), 0)
    dy = np.maximum(np.maximum(r - yy, yy - (h - 1 - r)), 0)
    inside = np.clip(r + 0.5 - np.sqrt(dx**2 + dy**2), 0, 1) if r else np.ones((h, w))
    out = img.copy()
    out[..., 3] = (img[..., 3] * inside).astype(np.uint8)
    return out


@fx
def circle_crop(img: Arr, p: NoParams, ft: FxTime) -> Arr:
    """Crop to the inscribed circle (avatars, badges)."""
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d = np.sqrt((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2)
    out = img.copy()
    out[..., 3] = (img[..., 3] * np.clip(min(w, h) / 2 - d + 0.5, 0, 1)).astype(np.uint8)
    return out


class Crop(Strict):
    left: float = Field(0.0, ge=0, lt=1)
    top: float = Field(0.0, ge=0, lt=1)
    right: float = Field(0.0, ge=0, lt=1)
    bottom: float = Field(0.0, ge=0, lt=1)


@fx
def crop(img: Arr, p: Crop, ft: FxTime) -> Arr:
    """Cut away fractions of each side."""
    h, w = img.shape[:2]
    x0, x1 = round(w * p.left), max(round(w * p.left) + 1, round(w * (1 - p.right)))
    y0, y1 = round(h * p.top), max(round(h * p.top) + 1, round(h * (1 - p.bottom)))
    return img[y0:y1, x0:x1]


class Flip(Strict):
    horizontal: bool = True
    vertical: bool = False


@fx
def flip(img: Arr, p: Flip, ft: FxTime) -> Arr:
    """Mirror horizontally and/or vertically (never mirror a real person's face without consent)."""
    out = img[:, ::-1] if p.horizontal else img
    return out[::-1] if p.vertical else out


class Key(Strict):
    color: Color = "#00ff00"
    threshold: float = Field(80.0, ge=0, le=442, description="Colour distance keyed out fully")
    softness: float = Field(40.0, ge=0, le=442, description="Feather width beyond the threshold")


@fx
def chroma_key(img: Arr, p: Key, ft: FxTime) -> Arr:
    """Green/blue screen removal. Use only on flat backgrounds; trust an existing alpha instead when present."""
    rgb, _a = _split(img)
    dist = np.linalg.norm(rgb - np.array(rgba(p.color)[:3], np.float32), axis=2)
    keep = np.clip((dist - p.threshold) / max(p.softness, 1e-3), 0, 1)
    out = img.copy()
    out[..., 3] = (img[..., 3] * keep).astype(np.uint8)
    return out


@fx
def wave(img: Arr, p: Wave, ft: FxTime) -> Arr:
    """Sinusoidal horizontal displacement per row (Manim ApplyWave)."""
    h, w = img.shape[:2]
    if h == 0 or w == 0 or p.amplitude == 0:
        return img.copy()
    rows = np.arange(h, dtype=np.float32)[:, None]
    # Each row shifts by a travelling sine; wrapping keeps the frame full.
    offsets = (p.amplitude * np.sin(2 * np.pi * rows / p.wavelength + 2 * np.pi * p.speed * ft.t)).astype(np.int32)
    columns = (np.arange(w, dtype=np.int32)[None, :] - offsets) % w
    index = np.broadcast_to(columns[..., None], (h, w, 4))
    return np.take_along_axis(img, index, axis=1)


class Perspective(Strict):
    rotate_x: float = Field(0.0, ge=-80, le=80, description="Pitch towards/away from the viewer, degrees")
    rotate_y: float = Field(0.0, ge=-80, le=80, description="Turn left/right, degrees")
    swing: float = Field(0.0, ge=-160, le=160, description="Extra yaw over the layer, degrees (animated tilt)")
    swing_x: float = Field(0.0, ge=-160, le=160, description="Extra pitch over the layer, degrees (animated tilt)")
    focal: float = Field(2.0, gt=0.2, le=10, description="Focal length as a multiple of the shorter side")
    vanish_x: float = Field(0.5, ge=0, le=1, description="Vanishing point x, fraction of the layer box (0.5 = centre)")
    vanish_y: float = Field(0.5, ge=0, le=1, description="Vanishing point y, fraction of the layer box (0.5 = centre)")
    depth: float = Field(0.0, description="Centre depth along the view axis, z units (larger = nearer, paints on top)")
    depth_swing: float = Field(0.0, description="Extra centre depth over the layer (animated ordering)")
    frame_vp: bool = Field(
        False,
        description="Project about a frame-level vanishing point (compositor path; vanish fractions are of the frame)",
    )
    depth_test: bool = Field(
        False,
        description="With frame_vp: intersect other frame_vp planes per-pixel via a depth buffer (normal blending)",
    )


def _project(
    width: int,
    height: int,
    rotate_x: float,
    rotate_y: float,
    focal: float,
    vanish_x: float = 0.5,
    vanish_y: float = 0.5,
    tz: float = 0.0,
) -> tuple[tuple[float, float], ...] | None:
    """Projected corners (UL, LL, LR, UR) of the plane in pixel space, or None past the viewer.

    Projection is about the vanishing point (the principal point); the fit that
    keeps the card in its box is anchored there too, so an off-centre vanishing
    point visibly shifts the foreshortening instead of cancelling out. Corners
    may leave the box with an extreme vanishing point and clip at the transform.
    """
    half = min(width, height) / 2
    pitch, yaw = math.radians(rotate_x), math.radians(rotate_y)
    corners: list[tuple[float, float]] = []
    for sx, sy in ((-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)):  # image order, y down
        x, y, z = sx * width / 2 / half, sy * height / 2 / half, 0.0
        # Pitch around the x axis, then turn around the y axis.
        y, z = y * math.cos(pitch) - z * math.sin(pitch), y * math.sin(pitch) + z * math.cos(pitch)
        x, z = x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)
        depth = focal + z + tz  # tz displaces the whole plane along the view axis
        if depth <= 0.05:
            return None  # the plane crosses the viewer: nothing sensible to draw
        scale = focal / depth
        corners.append((vanish_x * width + x * half * scale, vanish_y * height + y * half * scale))
    # Keep the tilted card inside its box: fit the projected quad back in,
    # scaling about the vanishing point so its offset survives the fit.
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    span_x, span_y = max(xs) - min(xs), max(ys) - min(ys)
    fit = min(1.0, width / span_x if span_x else 1.0, height / span_y if span_y else 1.0)
    center_x, center_y = vanish_x * width, vanish_y * height
    return tuple((center_x + (x - center_x) * fit, center_y + (y - center_y) * fit) for x, y in corners)


def _homography(source: tuple[tuple[float, float], ...], target: tuple[tuple[float, float], ...]) -> tuple[float, ...]:
    """Pillow PERSPECTIVE coefficients mapping ``source`` points onto ``target`` points."""
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(source, target, strict=True):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    return tuple(float(value) for value in np.linalg.solve(np.array(rows, np.float64), np.array(rhs, np.float64)))


def _project_quad(
    center: tuple[float, float],
    offsets: list[tuple[float, float]],
    half: float,
    rotate_x: float,
    rotate_y: float,
    focal: float,
    vp: tuple[float, float],
    tz: float,
) -> tuple[tuple[float, float], ...] | None:
    """Project a canvas-space quad about a shared vanishing point (pinhole model).

    ``offsets`` are the pre-tilt corner offsets from ``center`` in canvas pixels
    (2D rotation and scale already applied by the caller); ``half`` is half the
    FRAME's shorter side, the focal normalization for the shared projection
    (unlike :func:`_project`, which normalizes by the plane's own size). With
    no tilt and ``tz = 0`` the quad maps to itself; parallel edges of different
    quads converge toward ``vp``. Returns None when a corner crosses the viewer.
    """
    world = _rotated_world(center, offsets, half, rotate_x, rotate_y, focal, vp, tz)
    if world is None:
        return None
    return _project_world(world, focal, vp, half)


def _rotation_matrix(rotate_x: float, rotate_y: float) -> NDArray[np.float64]:
    """Pitch-then-yaw rotation matrix (the axis order :func:`_rotated_world` uses)."""
    pitch, yaw = math.radians(rotate_x), math.radians(rotate_y)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    combined: NDArray[np.float64] = ry @ rx
    return combined


def _euler_from_matrix(rotation: NDArray[np.float64]) -> tuple[float, float]:
    """(pitch, yaw) degrees for a pitch-then-yaw matrix (inverse of :func:`_rotation_matrix`)."""
    pitch = math.degrees(math.atan2(float(rotation[2][1]), float(rotation[2][2])))
    yaw = math.degrees(math.atan2(float(-rotation[2][0]), float(rotation[0][0])))
    return (pitch, yaw)


def _group_world(
    center: tuple[float, float],
    offsets: list[tuple[float, float]],
    half: float,
    groups: list[tuple[tuple[float, float], tuple[float, float]]],
    child_rotate: tuple[float, float],
    focal: float,
    vp: tuple[float, float],
    tz: float,
) -> list[tuple[float, float, float]] | None:
    """World corners for a child quad rigidly attached to nested tilted parent planes.

    ``groups`` lists ``(group_center_px, (pitch, yaw))`` innermost-first. Each
    corner starts as ``centre + Rc @ offset`` (VP origin, normalized by
    ``half``), then every group level rotates it about that level's centre:
    ``p = G + R @ (p - G)``. Returns None past the viewer.
    """
    if half <= 0:
        return None
    rc = _rotation_matrix(*child_rotate)
    centre_rel = np.array([(center[0] - vp[0]) / half, (center[1] - vp[1]) / half, tz], dtype=float)
    levels = [
        (np.array([(gc[0] - vp[0]) / half, (gc[1] - vp[1]) / half, 0.0]), _rotation_matrix(*rot)) for gc, rot in groups
    ]
    world: list[tuple[float, float, float]] = []
    for ox, oy in offsets:
        point = centre_rel + rc @ np.array([ox / half, oy / half, 0.0])
        for group_rel, rotation in levels:
            point = group_rel + rotation @ (point - group_rel)
        if focal + point[2] <= 0.05:
            return None
        world.append((float(point[0]), float(point[1]), float(point[2])))
    return world


def _project_group_quad(
    center: tuple[float, float],
    offsets: list[tuple[float, float]],
    half: float,
    parent_rotate: tuple[float, float],
    child_rotate: tuple[float, float],
    focal: float,
    vp: tuple[float, float],
    tz: float,
    group_center: tuple[float, float],
) -> tuple[tuple[float, float], ...] | None:
    """Screen positions for a group-attached quad (see :func:`_group_world`)."""
    world = _group_world(center, offsets, half, [(group_center, parent_rotate)], child_rotate, focal, vp, tz)
    if world is None:
        return None
    return _project_world(world, focal, vp, half)


def _project_world(
    world: list[tuple[float, float, float]], focal: float, vp: tuple[float, float], half: float
) -> tuple[tuple[float, float], ...]:
    """Screen positions for world corners (normalized units, VP origin)."""
    return tuple(
        (vp[0] + wx * half * (focal / (focal + wz)), vp[1] + wy * half * (focal / (focal + wz))) for wx, wy, wz in world
    )


def _rotated_world(
    center: tuple[float, float],
    offsets: list[tuple[float, float]],
    half: float,
    rotate_x: float,
    rotate_y: float,
    focal: float,
    vp: tuple[float, float],
    tz: float,
) -> list[tuple[float, float, float]] | None:
    """World-space corners (normalized units, VP origin) for a canvas quad, or None past the viewer.

    Shared by :func:`_project_quad` (screen positions) and the compositor's
    per-pixel depth test (world ``z`` per corner drives the depth interpolation).
    """
    if half <= 0:
        return None
    pitch, yaw = math.radians(rotate_x), math.radians(rotate_y)
    cnx, cny = (center[0] - vp[0]) / half, (center[1] - vp[1]) / half
    world: list[tuple[float, float, float]] = []
    for ox, oy in offsets:
        x, y, z = ox / half, oy / half, 0.0
        y, z = y * math.cos(pitch) - z * math.sin(pitch), y * math.sin(pitch) + z * math.cos(pitch)
        x, z = x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)
        if focal + z + tz <= 0.05:
            return None  # the plane crosses the viewer
        world.append((cnx + x, cny + y, z + tz))
    return world


def effective_depth(p: Perspective, ft: FxTime) -> float:
    """Centre depth of a perspective plane at ``ft`` (larger = nearer, paints on top)."""
    return p.depth + p.depth_swing * ft.u


@fx
def perspective(img: Arr, p: Perspective, ft: FxTime) -> Arr:
    """Tilt the layer plane in 3D like a card turning in space (fframes SVG-in-3D idea)."""
    h, w = img.shape[:2]
    # The extra yaw/pitch follow the layer progress, so a card can turn during the shot.
    yaw = max(-80.0, min(80.0, p.rotate_y + p.swing * ft.u))
    pitch = max(-80.0, min(80.0, p.rotate_x + p.swing_x * ft.u))
    corners = _project(w, h, pitch, yaw, p.focal, p.vanish_x, p.vanish_y, effective_depth(p, ft))
    if corners is None:
        return img.copy()
    coeffs = _homography(corners, ((0.0, 0.0), (0.0, float(h)), (float(w), float(h)), (float(w), 0.0)))
    out = Image.fromarray(img).transform((w, h), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
    return np.asarray(out)
