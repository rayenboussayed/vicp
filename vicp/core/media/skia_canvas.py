"""Optional Skia-backed 2D canvas for the compositor (see module docstring)."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import re
import struct
from typing import Any, ClassVar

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


def render_svg(path: str, box_w: int, box_h: int) -> NDArray[np.uint8]:
    """Rasterize an SVG into an RGBA array fitting ``box_w`` x ``box_h`` (aspect preserved).

    The SVG's intrinsic size sets the aspect ratio; the fit box scales it
    down/up like Manim's ``SVGMobject``. Requires the ``graphics`` extra.
    """
    if not _SKIA_AVAILABLE:
        raise RuntimeError("skia is not available; install vicp[graphics] and libegl1")
    stream = skia.Stream.MakeFromFile(path)
    if stream is None:
        raise ValueError(f"cannot read SVG: {path}")
    dom = skia.SVGDOM.MakeFromStream(stream)
    if dom is None:
        raise ValueError(f"invalid SVG: {path}")
    intrinsic = dom.containerSize()
    intrinsic_w, intrinsic_h = float(intrinsic.width()), float(intrinsic.height())
    if intrinsic_w <= 0 or intrinsic_h <= 0:  # no viewBox/size: fill the box
        intrinsic_w, intrinsic_h = float(box_w), float(box_h)
    scale = min(box_w / intrinsic_w, box_h / intrinsic_h)
    out_w, out_h = max(1, round(intrinsic_w * scale)), max(1, round(intrinsic_h * scale))
    dom.setContainerSize(skia.Size.Make(float(out_w), float(out_h)))
    surface = skia.Surface(out_w, out_h)
    dom.render(surface.getCanvas())
    # Raster surfaces are BGRA/premul on little-endian hosts: convert explicitly.
    image = surface.makeImageSnapshot().convert(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kUnpremul_AlphaType)
    arr: NDArray[np.uint8] = image.toarray()
    return arr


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
        self._effects: dict[str, Any] = {}  # compiled SkSL per source string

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

    # SkSL uniform types -> float slots in the packed uniform block.
    _UNIFORM_SLOTS: ClassVar[dict[str, int]] = {
        "kFloat": 1, "kFloat2": 2, "kFloat3": 3, "kFloat4": 4,
        "kFloat2x2": 4, "kFloat3x3": 9, "kFloat4x4": 16,
        "kInt": 1, "kInt2": 2, "kInt3": 3, "kInt4": 4,
    }  # fmt: skip

    @staticmethod
    def _array_counts(sksl: str) -> dict[str, int]:
        """Array lengths by uniform name, parsed from the declarations.

        Skia's uniform binding reports an array's element type without its
        length, so ``uniform float4 arr[2]`` looks like one float4; the packed
        block must repeat the element slots per entry. Comments are stripped
        first so a commented-out declaration cannot miscount the block.
        """
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", sksl, flags=re.S)
        counts: dict[str, int] = {}
        for match in re.finditer(r"\buniform\s+(?:const\s+)?\w+\s+(\w+)\s*(?:\[\s*(\d+)\s*\])?", source):
            counts[match.group(1)] = int(match.group(2)) if match.group(2) else 1
        return counts

    def draw_shader(self, sksl: str, uniforms: list[float]) -> None:
        """Draw a full-frame generative SkSL shader (no child shaders).

        ``uniforms`` are packed as native-endian values in declaration order:
        float32 for float types and int32 for int types. The count must match
        the shader's uniform slots exactly so a typo fails loudly instead of
        sampling garbage.
        """
        if not sksl.strip():
            raise ValueError("sksl must be non-empty")
        effect = self._effects.get(sksl)
        if effect is None:
            try:
                effect = skia.RuntimeEffect.MakeForShader(sksl)
            except RuntimeError as exc:
                raise ValueError(f"SkSL shader failed to compile: {str(exc)[:200]}") from exc
            if effect is None:
                raise ValueError("SkSL shader failed to compile")
            self._effects[sksl] = effect
        if len(effect.children()):
            raise ValueError("draw_shader supports generative shaders only (no child shaders)")
        # Build one struct format from the declared uniforms: kInt* take 4-byte
        # integers, everything else floats. Unknown types are an error, not 0.
        codes = ""
        counts = self._array_counts(sksl)
        for uniform in effect.uniforms():
            slots = self._UNIFORM_SLOTS.get(uniform.type.name)
            if slots is None:
                raise ValueError(f"unsupported shader uniform type: {uniform.type.name}")
            slots *= counts.get(uniform.name, 1)
            codes += ("i" if uniform.type.name.startswith("kInt") else "f") * slots
        if len(codes) != len(uniforms):
            raise ValueError(f"shader expects {len(codes)} uniform values, got {len(uniforms)}")
        values = [int(value) if code == "i" else float(value) for value, code in zip(uniforms, codes, strict=True)]
        try:
            data = skia.Data.MakeWithCopy(struct.pack("=" + codes, *values))
        except (struct.error, OverflowError) as exc:
            raise ValueError(f"invalid shader uniform value: {exc}") from exc
        shader = effect.makeShader(data)
        if shader is None:
            raise ValueError("skia rejected the uniform data (size/type mismatch)")
        self._canvas.drawRect(skia.Rect(0, 0, self.width, self.height), skia.Paint(Shader=shader))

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
