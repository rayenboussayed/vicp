"""Blend modes for the compositor.

:data:`BLEND_MODES` maps each mode name to the function that blends the top image's RGB into the
base's. Modes Pillow already ships in :mod:`PIL.ImageChops` use it directly; ``overlay``, ``add``
and ``subtract`` are written with numpy, with their per-channel formulas (values 0..255)
documented on the implementations. The alpha of the top image (times an optional opacity) then
mixes the blended colour over the base, so a transparent layer changes nothing.

:func:`blend_images` blends two standalone images; :func:`apply_blend` puts the result over a
canvas the way the compositor draws one layer. film.html export/import does not carry blend
modes: the OpenFilm clip model has no attribute for one, so a round trip through film.html
resets every layer to ``normal``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageChops

from ..schemas import BlendMode

BlendFn = Callable[[Image.Image, Image.Image], Image.Image]


def _rgb_array(img: Image.Image) -> NDArray[np.float32]:
    """The RGB channels of ``img`` as float32, shape ``(h, w, 3)``."""
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _from_array(rgb: NDArray[np.float32]) -> Image.Image:
    """An RGB image from a float array, clipped to 0..255."""
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _normal(_base: Image.Image, top: Image.Image) -> Image.Image:
    """Normal: the top image replaces the base; alpha mixing happens in :func:`blend_images`."""
    return top.copy()


def _overlay(base: NDArray[np.float32], top: NDArray[np.float32]) -> NDArray[np.float32]:
    """Overlay: multiply where the base is dark, screen where it is light, per channel (0..255).

    ``base <= 127.5: 2 * base * top / 255``
    ``base > 127.5: 255 - 2 * (255 - base) * (255 - top) / 255``
    """
    return np.where(base <= 127.5, 2 * base * top / 255, 255 - 2 * (255 - base) * (255 - top) / 255).astype(np.float32)


def _add(base: NDArray[np.float32], top: NDArray[np.float32]) -> NDArray[np.float32]:
    """Add: ``min(255, base + top)`` per channel (the clip happens in :func:`_from_array`)."""
    return base + top


def _subtract(base: NDArray[np.float32], top: NDArray[np.float32]) -> NDArray[np.float32]:
    """Subtract: ``max(0, base - top)`` per channel (the clip happens in :func:`_from_array`)."""
    return base - top


def _numpy_mode(
    formula: Callable[[NDArray[np.float32], NDArray[np.float32]], NDArray[np.float32]],
) -> BlendFn:
    """Wrap a numpy formula as a blend function over RGB images."""

    def blend(base: Image.Image, top: Image.Image) -> Image.Image:
        return _from_array(formula(_rgb_array(base), _rgb_array(top)))

    return blend


BLEND_MODES: dict[str, BlendFn] = {
    "normal": _normal,
    "multiply": ImageChops.multiply,
    "screen": ImageChops.screen,
    "overlay": _numpy_mode(_overlay),
    "add": _numpy_mode(_add),
    "subtract": _numpy_mode(_subtract),
    "difference": ImageChops.difference,
    "darken": ImageChops.darker,
    "lighten": ImageChops.lighter,
}


def blend_images(base: Image.Image, top: Image.Image, mode: str = "normal", opacity: float = 1.0) -> Image.Image:
    """Blend ``top`` over ``base`` with ``mode`` at ``opacity``, returning a new image.

    The mode blends the RGB channels only, then the result is mixed over the base by the top
    image's alpha times ``opacity``: ``base * (1 - k) + blend * k`` with
    ``k = top_alpha / 255 * opacity``. An opaque top at ``opacity=1`` is therefore the mode's
    full result, a transparent top leaves the base untouched, and ``opacity=0`` is always the
    base.

    The base's alpha is kept: blending a layer never changes the canvas's transparency. The
    result is RGBA when the base has an alpha channel and RGB otherwise.

    A ``top`` of a different size than ``base`` is resized to ``base.size`` with LANCZOS first,
    so a layer rendered at another scale still lines up with the canvas region it covers.

    Args:
        base: The image being blended into.
        top: The image blended over it.
        mode: One of the keys of :data:`BLEND_MODES`.
        opacity: Mix factor in [0, 1] applied on top of the top image's alpha.

    Returns:
        The blended image.

    Raises:
        ValueError: Unknown ``mode``, or ``opacity`` outside [0, 1].
    """
    if mode not in BLEND_MODES:
        raise ValueError(f"unknown blend mode {mode!r}; expected one of {', '.join(BLEND_MODES)}")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity must be within [0, 1], got {opacity}")
    if top.size != base.size:
        top = top.resize(base.size, Image.Resampling.LANCZOS)
    base_rgba, top_rgba = base.convert("RGBA"), top.convert("RGBA")
    blended = np.asarray(BLEND_MODES[mode](base_rgba.convert("RGB"), top_rgba.convert("RGB")), dtype=np.float32)
    under = np.asarray(base_rgba.convert("RGB"), dtype=np.float32)
    k = (np.asarray(top_rgba.getchannel("A"), dtype=np.float32) / 255.0 * opacity)[..., None]
    mixed = _from_array(under * (1 - k) + blended * k)
    if "A" not in base.getbands():
        return mixed
    out = mixed.convert("RGBA")
    out.putalpha(base_rgba.getchannel("A"))
    return out


def apply_blend(canvas: Image.Image, layer: Image.Image, mode: BlendMode, opacity: float) -> Image.Image:
    """Blend ``layer`` onto the top-left corner of ``canvas``, returning the new canvas.

    ``normal`` is plain alpha compositing (the layer's alpha, scaled by ``opacity``, over the
    canvas) - exactly what the compositor drew before blend modes existed. Every other mode
    goes through :func:`blend_images`: the canvas alpha is kept and the blended colour is mixed
    in by the layer alpha. The canvas is treated as RGBA (converted when it is not) because
    that is the compositor's working mode.

    Args:
        canvas: The canvas image; not modified.
        layer: The layer image, the size of the canvas region it covers.
        mode: One of the keys of :data:`BLEND_MODES`.
        opacity: Mix factor in [0, 1].

    Returns:
        The blended canvas as a new RGBA image.

    Raises:
        ValueError: Unknown ``mode``, or ``opacity`` outside [0, 1].
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity must be within [0, 1], got {opacity}")
    base = canvas if canvas.mode == "RGBA" else canvas.convert("RGBA")
    if mode != "normal":
        return blend_images(base, layer, mode, opacity)
    src = layer.convert("RGBA")
    if opacity < 1:
        src.putalpha(src.getchannel("A").point(lambda a: round(a * opacity)))
    out = base.copy()
    out.alpha_composite(src)
    return out
