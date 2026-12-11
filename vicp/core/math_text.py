"""Math text rendering (Manim-style): LaTeX-ish expressions via matplotlib mathtext.

Optional ``math`` extra (matplotlib). Without it, :func:`render_math` raises
a clear ImportError at call time, never at import time.
"""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
from PIL import Image

from .media.colors import rgba


def _require_matplotlib() -> Any:
    if importlib.util.find_spec("matplotlib") is None:
        raise ImportError("matplotlib is required: pip install 'vicp[math]'")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.mathtext import MathTextParser

    return MathTextParser("agg")


def render_math(expression: str, *, color: str = "#ffffff", font_size_px: int = 48) -> Image.Image:
    """Render ``expression`` (mathtext/LaTeX subset) to an RGBA image sized to its content."""
    parser = _require_matplotlib()
    result = parser.parse(expression)
    ink = np.asarray(result.image, dtype=np.uint8)
    r, g, b, _alpha = rgba(color)
    out = np.zeros((ink.shape[0], ink.shape[1], 4), dtype=np.uint8)
    out[..., 0] = r
    out[..., 1] = g
    out[..., 2] = b
    out[..., 3] = ink  # anti-aliased alpha
    image = Image.fromarray(out, "RGBA")
    if font_size_px and result.height:
        scale = font_size_px / max(1.0, float(result.height))
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    return image
