"""Pixel-art effects (pixelfx-inspired): small procedural full-frame animations.

Each effect is a pure function ``frame(t, width, height, seed) -> RGBA`` so it
can be rendered by the compositor and previewed frame-by-frame. The catalogue
here is a representative subset (fire, rain, snow, sparkles, explosion);
more effects can be added by registering them in :data:`EFFECTS`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Literal

import numpy as np
from PIL import Image

PixelEffect = Literal["fire", "rain", "snow", "sparkles", "explosion"]


def _rng(seed: int, t: float) -> random.Random:
    return random.Random((seed * 9973 + int(t * 1000)) & 0xFFFFFFFF)  # noqa: S311


def _fire(t: float, w: int, h: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rng = _rng(seed, t)
    for _ in range(w * 2):
        x = rng.randrange(w)
        life = rng.random()
        y = h - int(life * h * 0.9) + int(math.sin(t * 4 + x) * 3)
        if 0 <= y < h:
            heat = 1 - life
            out[y, x] = (255, int(120 + 135 * heat), int(40 * heat), int(200 * heat))
    return out


def _rain(t: float, w: int, h: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rng = _rng(seed, t)
    for _ in range(w // 2):
        x = rng.randrange(w)
        y0 = int((rng.random() + t * 2) * h) % h
        length = rng.randint(4, 12)
        for i in range(length):
            y = (y0 + i) % h
            out[y, x] = (180, 200, 255, 180)
    return out


def _snow(t: float, w: int, h: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rng = _rng(seed, t)
    for _ in range(w):
        x = int((rng.random() + 0.05 * math.sin(t + rng.random() * 6)) * w) % w
        y = int((rng.random() + t * 0.3) * h) % h
        out[y, x] = (255, 255, 255, 220)
    return out


def _sparkles(t: float, w: int, h: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rng = _rng(seed, t)
    for _ in range(40):
        if rng.random() > 0.3:
            continue
        x = rng.randrange(w)
        y = rng.randrange(h)
        out[y, x] = (255, 240, 120, 255)
        if x > 0:
            out[y, x - 1] = (255, 240, 120, 120)
        if x < w - 1:
            out[y, x + 1] = (255, 240, 120, 120)
    return out


def _explosion(t: float, w: int, h: int, seed: int) -> np.ndarray:
    out = np.zeros((h, w, 4), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    progress = min(1.0, t * 2)
    radius = int(progress * min(w, h) * 0.4)
    rng = _rng(seed, t)
    for _ in range(200):
        angle = rng.random() * math.tau
        r = rng.random() * radius
        x = int(cx + math.cos(angle) * r)
        y = int(cy + math.sin(angle) * r)
        if 0 <= x < w and 0 <= y < h:  # pragma: no branch
            heat = 1 - progress
            out[y, x] = (255, int(200 * heat + 55), int(60 * heat), int(255 * (1 - progress * 0.5)))
    return out


EFFECTS: dict[PixelEffect, Callable[[float, int, int, int], np.ndarray]] = {
    "fire": _fire,
    "rain": _rain,
    "snow": _snow,
    "sparkles": _sparkles,
    "explosion": _explosion,
}


def render_effect(effect: PixelEffect, t: float, width: int, height: int, seed: int = 0) -> Image.Image:
    if effect not in EFFECTS:
        raise ValueError(f"unknown pixel effect: {effect!r}")
    arr = EFFECTS[effect](t, width, height, seed)
    return Image.fromarray(arr, "RGBA")
