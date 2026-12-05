"""Full-frame transitions, centred on a cut: progress ``p`` runs 0 → 1 across the transition and peaks at 0.5.

They follow the explainer grammar measured on the reference channels: overlay wipes of 6 to 10 frames (light
streak, colour wipe), whip pans, punch-in zooms, glitches and a one or two frame flash at section changes.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from ..schemas import Transition
from .colors import rgba

Arr = NDArray[np.uint8]
Fn = Callable[[Arr, float, Transition, int], Arr]


def _peak(p: float) -> float:
    """Triangle 0 → 1 → 0 across the transition."""
    return 1 - abs(2 * p - 1)


def _rgb(tr: Transition) -> NDArray[np.float32]:
    return np.array(rgba(tr.color)[:3], np.float32)


def _axis(tr: Transition, shape: tuple[int, ...]) -> NDArray[np.float32]:
    """0 → 1 coordinate along the transition direction."""
    h, w = shape[:2]
    if tr.direction in ("left", "right"):
        line = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        return np.broadcast_to(line if tr.direction == "right" else 1 - line, (h, w))
    line = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    return np.broadcast_to(line if tr.direction == "down" else 1 - line, (h, w))


def flash(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    k = _peak(p) ** 2 * 0.85
    return (img * (1 - k) + _rgb(tr) * k).astype(np.uint8)


def fade_black(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    k = _peak(p)
    return (img * (1 - k) + _rgb(tr) * k).astype(np.uint8)


def light_streak(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    band = np.exp(-((((xx / w * 0.6 + yy / h * 0.4) - (p * 1.6 - 0.3)) / 0.08) ** 2))[..., None]
    out: Arr = (img * (1 - band) + _rgb(tr) * band).astype(np.uint8)
    return out


def wipe(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    pos = _axis(tr, img.shape)
    covered = ((pos <= p * 2) & (pos >= p * 2 - 1))[..., None]
    return np.where(covered, _rgb(tr).astype(np.uint8), img)


def whip(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    k = _peak(p)
    axis = 1 if tr.direction in ("left", "right") else 0
    taps = max(1, int(k * img.shape[1 - axis] * 0.04))
    sign = 1 if tr.direction in ("right", "down") else -1
    acc = np.zeros(img.shape, np.float32)
    for i in range(taps):
        acc += np.roll(img, sign * (i * 4 + int(k * 60)), axis=axis)
    return (acc / taps).astype(np.uint8)


def glitch(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    rng = np.random.default_rng((tr.seed, f))
    k = _peak(p)
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(int(4 + 20 * k)):
        y0 = int(rng.integers(0, h))
        y1 = min(h, y0 + int(rng.integers(2, max(3, h // 10))))
        out[y0:y1] = np.roll(out[y0:y1], int(rng.normal(0, w * 0.08 * k)), axis=1)
    out[..., 0] = np.roll(out[..., 0], int(12 * k), axis=1)
    return out


def zoom_punch(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    h, w = img.shape[:2]
    z = 1 + 0.25 * _peak(p)
    cw, ch = round(w / z), round(h / z)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = Image.fromarray(img[y0 : y0 + ch, x0 : x0 + cw])
    return np.asarray(crop.resize((w, h), Image.Resampling.BILINEAR))


def circle(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    radius = (1 - _peak(p)) * np.hypot(w, h) / 2
    outside = (np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) > radius)[..., None]
    return np.where(outside, _rgb(tr).astype(np.uint8), img)


def pixelate(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    h, w = img.shape[:2]
    size = max(1, int(_peak(p) * min(w, h) / 12))
    small = Image.fromarray(img).resize((max(1, w // size), max(1, h // size)), Image.Resampling.BOX)
    return np.asarray(small.resize((w, h), Image.Resampling.NEAREST))


def shake(img: Arr, p: float, tr: Transition, f: int) -> Arr:
    rng = np.random.default_rng((tr.seed, f))
    amp = _peak(p) * min(img.shape[:2]) * 0.03
    dx, dy = (int(v) for v in rng.normal(0, amp, 2))
    return np.roll(img, (dy, dx), axis=(0, 1))


TRANSITIONS: dict[str, Fn] = {
    fn.__name__: fn for fn in (flash, fade_black, light_streak, wipe, whip, glitch, zoom_punch, circle, pixelate, shake)
}


def apply(img: Arr, f: int, transitions: list[Transition]) -> Arr:
    for tr in transitions:
        start = tr.at_f - tr.frames // 2
        if start <= f < start + tr.frames:
            img = TRANSITIONS[tr.type](img, (f - start + 0.5) / tr.frames, tr, f)
    return img
