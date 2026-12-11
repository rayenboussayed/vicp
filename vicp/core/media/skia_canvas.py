"""Optional Skia-backed 2D canvas for the compositor (see module docstring)."""

from __future__ import annotations

import contextlib
import importlib.util
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

if importlib.util.find_spec("skia") is None:  # pragma: no cover
    _SKIA_AVAILABLE = False  # pragma: no cover
else:
    try:
        import skia as _skia_probe  # noqa: F401

        _SKIA_AVAILABLE = True
    except (ImportError, OSError):  # pragma: no cover
        _SKIA_AVAILABLE = False  # pragma: no cover

if _SKIA_AVAILABLE:
    import skia
else:  # pragma: no cover
    skia = None


def skia_available() -> bool:
    """True when the ``skia`` module can be imported on this host."""
    return _SKIA_AVAILABLE


def _make_gpu_surface(width: int, height: int) -> tuple[Any, Any]:
    """Best-effort GPU surface via GrDirectContext. Returns (surface, context) or (None, None).

    Falls back to CPU raster on any failure. Never raises.
    """
    if not _SKIA_AVAILABLE:
        return None, None
    try:
        context = skia.GrDirectContext.MakeGL()
        if context is None:
            return None, None
        info = skia.ImageInfo.MakeN32Premul(width, height)
        surface = skia.Surface.MakeRenderTarget(context, skia.Budgeted.kNo, info)
        if surface is None:
            context.abandonContext()
            return None, None
        return surface, context
    except Exception:  # pragma: no cover
        return None, None


class SkiaCanvas:
    """A raster canvas that draws into a caller-owned RGBA numpy array.

    Skia writes pixels into the array in place and :meth:`to_numpy` returns the
    same buffer (no copy), so the compositor frame pipeline is unchanged.
    """

    def __init__(self, width: int, height: int, gpu: bool = False) -> None:
        if not _SKIA_AVAILABLE:
            raise RuntimeError("skia is not available; install vicp[graphics] and libegl1")
        self.width = width
        self.height = height
        self.gpu = False
        self._array = np.zeros((height, width, 4), dtype=np.uint8)
        self._context: Any = None
        self._surface: Any = None
        if gpu:
            self._surface, self._context = _make_gpu_surface(width, height)
            if self._surface is not None:
                self.gpu = True
        if self._surface is None:
            self._surface = skia.Surface(self._array)
            self.gpu = False
        self._canvas = self._surface.getCanvas()

    def close(self) -> None:
        if self._context is not None:
            with contextlib.suppress(Exception):  # pragma: no cover
                self._context.abandonContext()
        self._surface = None
        self._canvas = None
        self._context = None

    def clear(self, color: tuple[int, int, int, int] = (0, 0, 0, 0)) -> None:
        self._canvas.clear(skia.Color(*color))

    def to_numpy(self) -> NDArray[np.uint8]:
        if self.gpu and self._surface is not None:
            try:
                img = self._surface.makeImageSnapshot()
                if img is not None and hasattr(img, "toarray"):
                    arr = img.toarray()
                    if arr is not None and arr.shape == self._array.shape:
                        np.copyto(self._array, arr)
            except Exception:  # pragma: no cover
                self.gpu = False
        return self._array

    def to_rgb(self) -> NDArray[np.uint8]:
        return self._array[..., :3]

    def _paint(self, color: tuple[int, int, int, int], style: Any, stroke_width: float = 1.0) -> Any:
        return skia.Paint(
            AntiAlias=True,
            Color=skia.Color(*color),
            Style=style,
            StrokeWidth=stroke_width,
        )

    def draw_rect(
        self, x: float, y: float, w: float, h: float, color: tuple[int, int, int, int], fill: bool = True
    ) -> None:
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        self._canvas.drawRect(skia.Rect(x, y, x + w, y + h), self._paint(color, style))

    def draw_rounded_rect(
        self, x: float, y: float, w: float, h: float, radius: float, color: tuple[int, int, int, int], fill: bool = True
    ) -> None:
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        rrect = skia.RRect.MakeRectXY(skia.Rect(x, y, x + w, y + h), radius, radius)
        self._canvas.drawRRect(rrect, self._paint(color, style))

    def draw_circle(self, cx: float, cy: float, r: float, color: tuple[int, int, int, int], fill: bool = True) -> None:
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        self._canvas.drawCircle(cx, cy, r, self._paint(color, style))

    def draw_ellipse(
        self, x: float, y: float, w: float, h: float, color: tuple[int, int, int, int], fill: bool = True
    ) -> None:
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        self._canvas.drawOval(skia.Rect(x, y, x + w, y + h), self._paint(color, style))

    def draw_triangle(
        self, points: list[tuple[float, float]], color: tuple[int, int, int, int], fill: bool = True
    ) -> None:
        path = skia.Path()
        if points:
            path.moveTo(*points[0])
            for px, py in points[1:]:
                path.lineTo(px, py)
            path.close()
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        self._canvas.drawPath(path, self._paint(color, style))

    def draw_star(
        self,
        cx: float,
        cy: float,
        outer: float,
        inner: float,
        points: int,
        color: tuple[int, int, int, int],
        fill: bool = True,
    ) -> None:
        path = skia.Path()
        for i in range(2 * points):
            r = outer if i % 2 == 0 else inner
            ang = math.pi * i / points
            px, py = cx + r * math.sin(ang), cy - r * math.cos(ang)
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.close()
        style = skia.Paint.kFill_Style if fill else skia.Paint.kStroke_Style
        self._canvas.drawPath(path, self._paint(color, style))

    def draw_linear_gradient(
        self, x0: float, y0: float, x1: float, y1: float, colors: list[tuple[int, int, int, int]]
    ) -> None:
        shader = skia.GradientShader.MakeLinear(
            [(x0, y0), (x1, y1)],
            [skia.Color(*c) for c in colors],
            None,
        )
        paint = skia.Paint(Shader=shader)
        self._canvas.drawRect(skia.Rect(0, 0, self.width, self.height), paint)

    def draw_image(self, image: Any, x: float, y: float, w: float | None = None, h: float | None = None) -> None:
        if w is None or h is None:
            self._canvas.drawImage(image, x, y)
        else:
            dst = skia.Rect(x, y, x + w, y + h)
            self._canvas.drawImageRect(image, dst)

    @staticmethod
    def image_from_path(path: str) -> Any:
        return skia.Image.open(path)

    @staticmethod
    def image_from_array(arr: NDArray[np.uint8]) -> Any:
        return skia.Image.fromarray(arr)

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        color: tuple[int, int, int, int],
        font_path: str | None = None,
        align: str = "left",
    ) -> None:
        # MakeFromName: the parameterless Typeface() (and MakeDefault) emit a
        # DeprecationWarning in current skia-python bindings.
        typeface = skia.Typeface.MakeFromFile(font_path) if font_path else skia.Typeface.MakeFromName("DejaVu Sans")
        font = skia.Font(typeface, size)
        paint = self._paint(color, skia.Paint.kFill_Style)
        blob = skia.TextBlob(text, font)
        width = font.measureText(text)
        if align == "center":
            x -= width / 2
        elif align == "right":
            x -= width
        self._canvas.drawTextBlob(blob, x, y, paint)

    def draw_blurred_rect(
        self, x: float, y: float, w: float, h: float, color: tuple[int, int, int, int], sigma: float
    ) -> None:
        paint = self._paint(color, skia.Paint.kFill_Style)
        paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, sigma))
        self._canvas.drawRoundRect(skia.Rect(x, y, x + w, y + h), 4, 4, paint)

    def save_png(self, path: str) -> None:
        img = self._surface.makeImageSnapshot()
        img.save(path, skia.kPNG)

    def save_svg(self, path: str, w: int | None = None, h: int | None = None) -> None:
        w = w or self.width
        h = h or self.height
        try:
            # Current bindings take a WStream (not a path); the canvas must be
            # deleted before flushing so buffered SVG is written out.
            stream = skia.FILEWStream(path)
            canvas = skia.SVGCanvas.Make(skia.Rect(0, 0, w, h), stream)
            canvas.drawImage(self._surface.makeImageSnapshot(), 0, 0)
            del canvas
            stream.flush()
        except Exception:  # pragma: no cover
            self.save_png(path.replace(".svg", ".png"))

    def save_pdf(self, path: str) -> None:
        try:
            stream = skia.FILEWStream(path)
            doc = skia.PDF.MakeDocument(stream)
            page = doc.beginPage(self.width, self.height)
            page.drawImage(self._surface.makeImageSnapshot(), 0, 0)
            doc.endPage()
            doc.close()
            del page, doc
            stream.flush()
        except Exception:  # pragma: no cover
            self.save_png(path.replace(".pdf", ".png"))


def make_canvas(width: int, height: int, gpu: bool = True) -> SkiaCanvas:
    """Create a SkiaCanvas, trying GPU first (auto-detect), falling back to CPU raster.

    Never raises on GPU failure: returns a CPU-raster canvas instead.
    """
    try:
        return SkiaCanvas(width, height, gpu=gpu)
    except Exception:  # pragma: no cover - defensive
        return SkiaCanvas(width, height, gpu=False)


SKIA_AVAILABLE = _SKIA_AVAILABLE
