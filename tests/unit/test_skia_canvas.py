"""Skia backend tests — skipped on hosts without skia (needs libegl1)."""

from __future__ import annotations

import pytest


def _skia_importable() -> bool:
    try:
        import skia  # noqa: F401

        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _skia_importable(), reason="skia not importable (needs libegl1)")


def test_skia_canvas_round_trip() -> None:
    import numpy as np

    from vicp.media.skia_canvas import SkiaCanvas, skia_available

    assert skia_available()
    canvas = SkiaCanvas(64, 64)
    canvas.clear((10, 20, 30, 255))
    canvas.draw_circle(32, 32, 12, (255, 0, 0, 255))
    arr = canvas.to_numpy()
    assert arr.shape == (64, 64, 4)
    assert arr.dtype == np.uint8
    # red circle centre pixel is red
    assert arr[32, 32, 0] > 200
    canvas.close()


def test_skia_canvas_to_rgb() -> None:

    from vicp.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(32, 32)
    rgb = canvas.to_rgb()
    assert rgb.shape == (32, 32, 3)
    canvas.close()


def test_skia_exports() -> None:
    from vicp.media import SkiaCanvas as exported

    assert exported is not None


def test_make_canvas_cpu_fallback() -> None:
    from vicp.media.skia_canvas import make_canvas, skia_available

    if not skia_available():
        pytest.skip("skia not available")
    # Force CPU raster via env.
    import os

    os.environ["VICP_GRAPHICS_GPU"] = "0"
    try:
        canvas = make_canvas(16, 16, gpu=False)
        assert canvas.gpu is False
        arr = canvas.to_numpy()
        assert arr.shape == (16, 16, 4)
        canvas.close()
    finally:
        os.environ.pop("VICP_GRAPHICS_GPU", None)
