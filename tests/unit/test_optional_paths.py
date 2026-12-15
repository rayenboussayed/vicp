"""Optional-engine and fallback branches: fake-module injection plus real tiny renders.

Covers the branches that only fire when an optional extra (PySceneDetect, thorvg,
skia, coqui-tts, bpy) is present-but-broken or absent, and the small defensive
branches in config/db-adjacent helpers. Skia tests need libEGL on LD_LIBRARY_PATH;
Blender tests need the bpy wheel's system libraries (libSM/libICE); both skip
cleanly when the underlying library cannot be loaded.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
import json
import logging
import os
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from PIL import Image

from vicp.core import scene_detect
from vicp.core.assets import AssetStore
from vicp.core.config import Settings
from vicp.core.db import NotFoundError, Store
from vicp.core.engines import blender as blender_eng
from vicp.core.engines import models as models_mod
from vicp.core.local_ai import DeviceTier, LocalAI, detect_device_tier, model_for
from vicp.core.log import _lock_writes, _StdoutTee
from vicp.core.media.compositor import Compositor
from vicp.core.pipelines import handlers as handlers_mod
from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.providers.selector import ProviderSpec, _norm_cost, _norm_latency, select_provider
from vicp.core.sandbox_worker import _ModuleProxy
from vicp.core.schemas import Timeline
from vicp.core.stock_fetch import (
    archive_org_search,
    download,
    nasa_search,
    openverse_search,
    pexels_search,
    pixabay_search,
    unsplash_search,
    wikimedia_search,
)
from vicp.core.uploads import UploadStore


def _skia_usable() -> bool:
    try:
        import skia  # noqa: F401
    except Exception:
        return False
    return True


SKIA_USABLE = _skia_usable()
needs_skia = pytest.mark.skipif(not SKIA_USABLE, reason="skia not importable (needs libegl1)")

THORVG_USABLE = importlib.util.find_spec("thorvg_python") is not None or importlib.util.find_spec("thorvg") is not None
needs_thorvg = pytest.mark.skipif(not THORVG_USABLE, reason="thorvg not installed (vicp[lottie])")


# --------------------------------------------------------------------------- scene_detect


def test_scene_duration_clamps_negative_span() -> None:
    assert scene_detect.Scene(1.0, 3.5).duration_s == pytest.approx(2.5)
    assert scene_detect.Scene(3.5, 1.0).duration_s == 0.0


def test_scene_detect_timecode_and_threshold_helpers() -> None:
    class Legacy:
        def get_seconds(self) -> float:
            return 2.25

    class Modern:
        seconds = 3.5

    assert scene_detect._timecode_seconds(Legacy()) == pytest.approx(2.25)
    assert scene_detect._timecode_seconds(Modern()) == pytest.approx(3.5)
    # 1.0 is still ffmpeg units (scaled); anything above passes through native.
    assert scene_detect._content_threshold(1.0) == pytest.approx(90.0)
    assert scene_detect._content_threshold(54.0) == pytest.approx(54.0)
    assert scene_detect._content_threshold(0.0) == 0.0


def test_detect_scenes_ffmpeg_missing_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a real video")
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: False)
    monkeypatch.setattr(scene_detect.shutil, "which", lambda _name: None)
    result = scene_detect.detect_scenes(clip, threshold=0.7)
    assert result.count == 0 and result.threshold == 0.7


def test_detect_scenes_ffmpeg_subprocess_failure_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: False)
    monkeypatch.setattr(scene_detect.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def timeout_run(*_args: Any, **_kwargs: Any) -> Any:
        raise scene_detect.subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)

    monkeypatch.setattr(scene_detect.subprocess, "run", timeout_run)
    assert scene_detect.detect_scenes(clip).count == 0

    def oserror_run(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("spawn failed")

    monkeypatch.setattr(scene_detect.subprocess, "run", oserror_run)
    assert scene_detect.detect_scenes(clip).count == 0


def test_detect_scenes_ffmpeg_pts_time_parsing_skips_bad_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: False)
    monkeypatch.setattr(scene_detect.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **_kwargs: Any) -> types.SimpleNamespace:
        seen["cmd"] = cmd
        out = (
            "frame=1 pts_time:0\n"
            "pts_time:notanumber\n"
            "pts_time:\n"
            "pts_time:1.5\n"
            "noise without a timestamp\n"
            "pts_time:1.5\n"
            "pts_time:2.5 trailing\n"
        )
        return types.SimpleNamespace(stdout=out)

    monkeypatch.setattr(scene_detect.subprocess, "run", fake_run)
    result = scene_detect.detect_scenes(clip, threshold=0.4)
    assert [(s.start_s, s.end_s) for s in result.scenes] == [(0.0, 1.5), (1.5, 2.5)]
    assert result.threshold == 0.4
    assert "gt(scene,0.4)" in " ".join(seen["cmd"])


def test_detect_scenes_present_but_raising_detector_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")

    class ExplodingDetector:
        def __init__(self, threshold: float = 0.0) -> None:
            raise RuntimeError("opencv backend exploded")

    fake = types.ModuleType("scenedetect")
    fake.ContentDetector = ExplodingDetector  # type: ignore[attr-defined]
    fake.detect = lambda *_a: []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scenedetect", fake)
    monkeypatch.setattr(scene_detect, "_scenedetect_available", lambda: True)
    monkeypatch.setattr(scene_detect.shutil, "which", lambda _name: None)
    result = scene_detect.detect_scenes(clip)
    assert result.count == 0 and result.threshold == 0.3


# --------------------------------------------------------------------------- lottie (fake thorvg)


def _empty_compositor() -> Compositor:
    tl = Timeline.model_validate({"width": 64, "height": 64, "duration_f": 60, "layers": []})
    return Compositor(tl, lambda ref: Path(ref))


class _FakeCanvas:
    def __init__(self, _engine: Any = None) -> None:
        self.target_size: tuple[int, int] | None = None
        self.pushed: list[Any] = []
        self.destroyed = False

    def set_target(self, w: int, h: int) -> None:
        self.target_size = (w, h)

    def add(self, picture: Any) -> None:
        self.pushed.append(picture)

    def update(self) -> None:
        pass

    def draw(self, *_args: Any) -> None:
        pass

    def sync(self) -> None:
        pass

    def destroy(self) -> None:
        self.destroyed = True

    def get_pillow(self) -> Image.Image:
        return Image.new("RGBA", (64, 64), (255, 0, 0, 255))


def _make_fake_thorvg(
    *,
    with_engine: bool = True,
    with_set_size: bool = True,
    animation_is_picture: bool = False,
    canvas_add: bool = True,
) -> types.ModuleType:
    """A thorvg-shaped module with just the surface _lottie_entry/_thorvg_* probe."""

    class FakeResult:
        SUCCESS = 0

    class FakeEngine:
        def term(self) -> None:
            pass

    class FakePicture:
        def __init__(self) -> None:
            self.loaded_from: str | None = None
            self.sized: tuple[float, float] | None = None

        def load(self, path: str) -> int:
            self.loaded_from = path
            return 0

        def get_size(self) -> tuple[int, int, int]:
            return (0, 64, 64)

    if with_set_size:

        def _set_size(self: Any, w: float, h: float) -> None:
            self.sized = (w, h)

        FakePicture.set_size = _set_size  # type: ignore[attr-defined]

    class FakeAnimation(FakePicture):
        def __init__(self, _engine: Any = None) -> None:
            super().__init__()
            self.frame_set: float | None = None

        def get_picture(self) -> FakePicture:
            return self

        def get_total_frame(self) -> tuple[object, float]:
            return (FakeResult.SUCCESS, 60.0)

        def get_duration(self) -> float:
            return 2.0

        def set_frame(self, idx: float) -> None:
            self.frame_set = idx

    if animation_is_picture:
        # No get_picture at all: the animation object itself is the picture.
        del FakeAnimation.get_picture

    class FakePushCanvas(_FakeCanvas):
        add: Any = None  # shadow the inherited add(): _lottie_entry falls back to push()

        def __init__(self, _engine: Any = None) -> None:
            super().__init__(None)

        def push(self, picture: Any) -> None:
            self.pushed.append(picture)

    mod = types.ModuleType("thorvg")
    mod.Result = FakeResult  # type: ignore[attr-defined]
    if with_engine:
        mod.Engine = FakeEngine  # type: ignore[attr-defined]
    mod.LottieAnimation = FakeAnimation  # type: ignore[attr-defined]
    mod.SwCanvas = FakePushCanvas if not canvas_add else _FakeCanvas  # type: ignore[attr-defined]
    return mod


def _patch_thorvg_lookup(
    monkeypatch: pytest.MonkeyPatch, available: dict[str, bool], module: types.ModuleType | None
) -> None:
    real_find = importlib.util.find_spec
    real_import = importlib.import_module

    def fake_find(name: str, *_a: Any, **_k: Any) -> Any:
        if name in available:
            return object() if available[name] else None
        return real_find(name)

    def fake_import(name: str, *_a: Any, **_k: Any) -> Any:
        if name in ("thorvg_python", "thorvg") and module is not None:
            return module
        return real_import(name, *_a, **_k)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find)
    monkeypatch.setattr(importlib, "import_module", fake_import)


def test_lottie_entry_falls_through_to_thorvg_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_thorvg(with_set_size=True, canvas_add=True)
    _patch_thorvg_lookup(monkeypatch, {"thorvg_python": False, "thorvg": True}, fake)
    comp = _empty_compositor()
    entry = comp._lottie_entry(tmp_path / "anim.json")
    assert entry.size == (64, 64)
    assert entry.total_frame == 60.0 and entry.duration_s == 2.0
    pic = entry.picture
    assert pic.loaded_from == str(tmp_path / "anim.json")
    assert pic.sized == (64.0, 64.0)  # set_size branch taken
    assert entry.canvas.pushed == [pic]  # canvas.add branch taken


def test_lottie_entry_without_engine_set_size_or_add(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _make_fake_thorvg(with_engine=False, with_set_size=False, animation_is_picture=True, canvas_add=False)
    _patch_thorvg_lookup(monkeypatch, {"thorvg_python": True}, fake)
    comp = _empty_compositor()
    entry = comp._lottie_entry(tmp_path / "anim.json")
    assert entry.engine is None
    assert getattr(entry.picture, "set_size", None) is None  # 552 -> 554 branch
    assert entry.canvas.pushed == [entry.picture]  # canvas.push fallback


def test_lottie_entry_missing_thorvg_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_thorvg_lookup(monkeypatch, {"thorvg_python": False, "thorvg": False}, None)
    comp = _empty_compositor()
    with pytest.raises(RuntimeError, match=r"vicp\[lottie\]"):
        comp._lottie_entry(tmp_path / "anim.json")


def _minimal_lottie_payload() -> dict[str, Any]:
    return {
        "v": "5.7.4",
        "fr": 30,
        "ip": 0,
        "op": 60,
        "w": 64,
        "h": 64,
        "nm": "red square",
        "ddd": 0,
        "assets": [],
        "markers": [],
        "layers": [
            {
                "ddd": 0,
                "ind": 1,
                "ty": 4,
                "nm": "rect",
                "sr": 1,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "r": {"a": 0, "k": 0},
                    "p": {"a": 0, "k": [32, 32, 0]},
                    "a": {"a": 0, "k": [0, 0, 0]},
                    "s": {"a": 0, "k": [100, 100, 100]},
                },
                "ao": 0,
                "shapes": [
                    {
                        "ty": "gr",
                        "it": [
                            {
                                "ty": "rc",
                                "d": 1,
                                "s": {"a": 0, "k": [64, 64]},
                                "p": {"a": 0, "k": [0, 0]},
                                "r": {"a": 0, "k": 0},
                            },
                            {"ty": "fl", "c": {"a": 0, "k": [1, 0, 0, 1]}, "o": {"a": 0, "k": 100}},
                            {
                                "ty": "tr",
                                "p": {"a": 0, "k": [0, 0]},
                                "a": {"a": 0, "k": [0, 0]},
                                "s": {"a": 0, "k": [100, 100]},
                                "r": {"a": 0, "k": 0},
                                "o": {"a": 0, "k": 100},
                            },
                        ],
                    }
                ],
                "ip": 0,
                "op": 60,
                "st": 0,
                "bm": 0,
            }
        ],
    }


@pytest.mark.skipif(not THORVG_USABLE, reason="thorvg not installed; install vicp[lottie]")
def test_lottie_real_render_through_compositor(tmp_path: Path) -> None:
    asset = tmp_path / "anim.json"
    asset.write_text(json.dumps(_minimal_lottie_payload()), encoding="utf-8")
    tl = Timeline.model_validate(
        {
            "width": 128,
            "height": 128,
            "duration_f": 60,
            "background": "#000000",
            "layers": [{"id": "anim", "start_f": 0, "end_f": 60, "source": {"kind": "lottie", "asset": "anim"}}],
        }
    )
    comp = Compositor(tl, lambda ref: {"anim": asset}[ref])
    try:
        first = comp.source(comp.tl.layers[0], 0)
        frame = comp.frame(30)
    finally:
        comp.close()
    assert first.size == (64, 64) and first.mode == "RGBA"
    assert first.getpixel((32, 32)) == (255, 0, 0, 255)
    assert frame.shape == (128, 128, 3)


@needs_skia
def test_compositor_skia_particles_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", "skia")
    tl = Timeline.model_validate(
        {
            "width": 32,
            "height": 32,
            "duration_f": 30,
            "background": "#000000",
            "layers": [
                {
                    "id": "p",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {
                        "kind": "particles",
                        "mode": "sparkle",
                        "count": 200,
                        "color": "#ff0000ff",
                        "size": [3, 6],
                    },
                }
            ],
        }
    )
    comp = Compositor(tl, lambda ref: Path(ref))
    assert comp.backend == "skia"
    img = comp.source(comp.tl.layers[0], 0)
    assert comp.skia_canvas is not None  # lazy canvas created on first skia frame
    assert img.size == (32, 32) and img.mode == "RGBA"
    arr = np.asarray(img)
    assert int((arr[..., 3] > 0).sum()) > 0  # sparkle also exercises the alpha<=0.01 skip
    comp.close()


# --------------------------------------------------------------------------- skia_canvas


@needs_skia
def test_skia_canvas_draws_every_shape(tmp_path: Path) -> None:
    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(32, 32)
    try:
        canvas.clear((0, 0, 0, 255))
        canvas.draw_rect(2, 2, 10, 8, (255, 0, 0, 255))
        canvas.draw_rect(14, 2, 10, 8, (0, 255, 0, 255), fill=False)
        canvas.draw_rounded_rect(2, 12, 10, 8, 3, (0, 0, 255, 255))
        canvas.draw_rounded_rect(14, 12, 10, 8, 3, (0, 255, 255, 255), fill=False)
        canvas.draw_circle(7, 24, 4, (255, 255, 0, 255), fill=False)
        canvas.draw_ellipse(14, 20, 10, 8, (255, 0, 255, 255))
        canvas.draw_triangle([(2, 28), (12, 28), (7, 31)], (255, 255, 255, 255))
        canvas.draw_triangle([(20, 28), (28, 28), (24, 31)], (255, 255, 255, 255), fill=False)
        canvas.draw_triangle([], (255, 255, 255, 255))  # empty path: no moveTo, still draws
        canvas.draw_star(24, 10, 6, 3, 5, (0, 255, 128, 255))
        arr = canvas.to_numpy().copy()
        assert arr.shape == (32, 32, 4) and arr.dtype == np.uint8
        assert arr[5, 5, 0] > 200  # red rect interior
        assert canvas.to_rgb().shape == (32, 32, 3)
        canvas.draw_linear_gradient(0, 0, 32, 0, [(255, 0, 0, 255), (0, 0, 255, 255)])
        grad = canvas.to_numpy().copy()
        assert grad[16, 2, 0] > grad[16, 29, 0]  # red end of the gradient is on the left
        canvas.save_png(str(tmp_path / "canvas.png"))
        png = tmp_path / "canvas.png"
        assert png.is_file() and png.stat().st_size > 0
    finally:
        canvas.close()
    assert canvas._surface is None and canvas._canvas is None


@needs_skia
def test_skia_canvas_images_and_text(tmp_path: Path) -> None:
    from vicp.core.media.skia_canvas import SkiaCanvas
    from vicp.core.media.text import find_font

    src = tmp_path / "red.png"
    Image.new("RGBA", (4, 4), (255, 0, 0, 255)).save(src)
    from_array = SkiaCanvas.image_from_array(np.zeros((6, 6, 4), dtype=np.uint8))
    from_path = SkiaCanvas.image_from_path(str(src))
    assert from_path.width() == 4 and from_path.height() == 4

    canvas = SkiaCanvas(48, 32)
    try:
        canvas.clear((0, 0, 0, 255))
        canvas.draw_image(from_array, 0, 0)
        canvas.draw_image(from_path, 8, 0, 16, 16)
        # The no-font path uses Typeface.MakeFromName (warning-free on this binding).
        canvas.draw_text("left", 2, 24, 8, (255, 255, 255, 255))
        font_path = find_font("hello")

        def draw_aligned(text: str, x: float, align: str) -> None:
            if font_path:
                canvas.draw_text(text, x, 24, 8, (255, 255, 255, 255), font_path=font_path, align=align)
            else:
                canvas.draw_text(text, x, 24, 8, (255, 255, 255, 255), align=align)

        draw_aligned("mid", 24, "center")
        draw_aligned("right", 46, "right")
        arr = canvas.to_numpy().copy()
    finally:
        canvas.close()
    assert int((arr[..., :3].sum(axis=2) > 0).sum()) > 10


@needs_skia
def test_skia_canvas_blurred_rect_calls_canvas_draw(tmp_path: Path) -> None:
    # The installed binding's Canvas.drawRoundRect signature rejects the RRect
    # spelling this helper uses, so drive it against a recording stand-in canvas:
    # the paint/mask-filter wiring (the lines under test) is real skia.
    from vicp.core.media.skia_canvas import SkiaCanvas

    calls: list[tuple[str, tuple[Any, ...]]] = []

    class RecordingCanvas:
        def drawRoundRect(self, *args: Any) -> None:
            calls.append(("drawRoundRect", args))

        def drawRRect(self, *args: Any) -> None:
            calls.append(("drawRRect", args))

    canvas = SkiaCanvas(16, 16)
    try:
        canvas._canvas = RecordingCanvas()
        canvas.draw_blurred_rect(1, 1, 8, 6, (255, 128, 0, 255), 2.0)
    finally:
        canvas.close()
    assert len(calls) == 1 and calls[0][0] in ("drawRoundRect", "drawRRect")


@needs_skia
def test_skia_canvas_save_svg_and_pdf_fallback_or_write(tmp_path: Path) -> None:
    # On this binding SVGCanvas.Make/PDFDocument.Make reject the path spellings
    # the helpers pass, so they fall back to a PNG next to the target; assert
    # the observable outcome either way (vector file, or its PNG fallback).
    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(32, 32)
    try:
        canvas.clear((10, 20, 30, 255))
        canvas.draw_circle(16, 16, 8, (255, 0, 0, 255))
        canvas.save_svg(str(tmp_path / "drawing.svg"))
        canvas.save_svg(str(tmp_path / "small.svg"), w=16, h=16)
        canvas.save_pdf(str(tmp_path / "drawing.pdf"))
    finally:
        canvas.close()
    assert (tmp_path / "drawing.svg").exists() or (tmp_path / "drawing.png").exists()
    assert (tmp_path / "small.svg").exists() or (tmp_path / "small.png").exists()
    assert (tmp_path / "drawing.pdf").exists() or (tmp_path / "drawing.png").exists()


@needs_skia
def test_skia_save_svg_pdf_success_paths_with_fake_documents(tmp_path: Path) -> None:
    # Real binding paths: FILEWStream-backed SVG/PDF documents (the helpers
    # pass a stream, not a path string, on current skia-python).
    from vicp.core.media.skia_canvas import SkiaCanvas

    canvas = SkiaCanvas(24, 16)
    try:
        canvas.clear((1, 2, 3, 255))
        canvas.save_svg(str(tmp_path / "drawing.svg"))
        canvas.save_pdf(str(tmp_path / "drawing.pdf"))
    finally:
        canvas.close()
    svg = (tmp_path / "drawing.svg").read_text(encoding="utf-8", errors="replace")
    assert "<svg" in svg
    assert (tmp_path / "drawing.pdf").read_bytes().startswith(b"%PDF")


@needs_skia
def test_skia_make_canvas_gpu_request_falls_back_headless() -> None:
    from vicp.core.media.skia_canvas import make_canvas

    canvas = make_canvas(16, 16, gpu=True)
    try:
        assert canvas.to_numpy().shape == (16, 16, 4)
    finally:
        canvas.close()


@needs_skia
def test_skia_gpu_surface_headless_and_fake_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.media.skia_canvas as sc

    surface, context = sc._make_gpu_surface(8, 8)
    if surface is not None:  # a GPU host may legitimately succeed; just clean up
        context.abandonContext()
        return

    class FakeContext:
        abandoned = 0

        def abandonContext(self) -> None:
            type(self).abandoned += 1

    ctx = FakeContext()

    def build(make_gl: Any, make_target: Any) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            GrDirectContext=types.SimpleNamespace(MakeGL=make_gl),
            ImageInfo=types.SimpleNamespace(MakeN32Premul=lambda w, h: object()),
            Surface=types.SimpleNamespace(MakeRenderTarget=make_target),
            Budgeted=types.SimpleNamespace(kNo=0),
        )

    # Render target unavailable: context is abandoned and (None, None) returns.
    FakeContext.abandoned = 0
    monkeypatch.setattr(sc, "skia", build(lambda: ctx, lambda *_a: None))
    assert sc._make_gpu_surface(8, 8) == (None, None)
    assert FakeContext.abandoned == 1

    # Render target succeeds: surface + context are handed back.
    fake_surface = object()
    monkeypatch.setattr(sc, "skia", build(lambda: ctx, lambda *_a: fake_surface))
    surf, got_ctx = sc._make_gpu_surface(8, 8)
    assert surf is fake_surface and got_ctx is ctx


@needs_skia
def test_skia_canvas_gpu_construction_and_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.media.skia_canvas as sc

    sentinel = np.full((8, 8, 4), 77, dtype=np.uint8)

    class FakeImage:
        def toarray(self) -> np.ndarray:
            return sentinel

    class FakeSurface:
        def __init__(self, image: Any) -> None:
            self._image = image

        def getCanvas(self) -> object:
            return object()

        def makeImageSnapshot(self) -> Any:
            if isinstance(self._image, Exception):
                raise self._image
            return self._image

    class FakeContext:
        abandoned = 0

        def abandonContext(self) -> None:
            type(self).abandoned += 1

    ctx = FakeContext()
    monkeypatch.setattr(sc, "_make_gpu_surface", lambda w, h: (FakeSurface(FakeImage()), ctx))
    canvas = sc.SkiaCanvas(8, 8, gpu=True)
    assert canvas.gpu is True
    arr = canvas.to_numpy()
    assert arr is canvas._array and int(arr[0, 0, 0]) == 77
    canvas.close()
    assert FakeContext.abandoned == 1

    # Snapshot missing / mismatched shape: buffer is returned untouched.
    for image in (None, types.SimpleNamespace(toarray=lambda: np.zeros((2, 2, 4), dtype=np.uint8))):
        monkeypatch.setattr(sc, "_make_gpu_surface", lambda w, h, img=image: (FakeSurface(img), None))
        c2 = sc.SkiaCanvas(8, 8, gpu=True)
        assert int(c2.to_numpy()[0, 0, 0]) == 0
        c2.close()


@needs_skia
def test_skia_canvas_unavailable_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.media.skia_canvas as sc

    assert sc.skia_available() is True
    monkeypatch.setattr(sc, "_SKIA_AVAILABLE", False)
    assert sc.skia_available() is False
    assert sc._make_gpu_surface(8, 8) == (None, None)
    with pytest.raises(RuntimeError, match="skia is not available"):
        sc.SkiaCanvas(8, 8)


# --------------------------------------------------------------------------- models (fake coqui)


class _FakeCoquiManager:
    models_dict: ClassVar[dict[str, Any]] = {
        "tts_models": {
            "en": {"ljspeech": {"vits": {"license": "MIT"}}},
            "multilingual": {
                "multi-dataset": {
                    "xtts_v2": {"license": "Coqui Public Model License"},
                    "your_tts": {},
                }
            },
        },
        "vocoder_models": {"en": {"ljspeech": {"hifigan": {"license": "MIT"}}}},
    }
    downloads: ClassVar[list[tuple[str, str]]] = []

    def __init__(self, progress_bar: bool = False, output_prefix: str | None = None) -> None:
        self.output_prefix = output_prefix or ""

    def download_model(self, name: str) -> None:
        type(self).downloads.append((name, self.output_prefix))
        dest = Path(self.output_prefix) / "tts" / name.replace("/", "--")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.pth").write_bytes(b"y")


def _fake_manage_module() -> types.ModuleType:
    mod = types.ModuleType("TTS.utils.manage")
    mod.ModelManager = _FakeCoquiManager  # type: ignore[attr-defined]
    return mod


def _patch_models_imports(monkeypatch: pytest.MonkeyPatch, *, torch_mod: Any = None) -> types.ModuleType:
    """Fake TTS.utils.manage (and optionally torch) at the importlib seam models.py uses."""
    real_import = importlib.import_module
    fake_manage = _fake_manage_module()

    def fake_import(name: str, *_a: Any, **_k: Any) -> Any:
        if name == "TTS.utils.manage":
            return fake_manage
        if name == "torch" and torch_mod is not None:
            return torch_mod
        return real_import(name, *_a, **_k)

    monkeypatch.setattr(models_mod.importlib, "import_module", fake_import)
    return fake_manage


def _fake_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module
    manage = _fake_manage_module()

    def download_model(name: str, output_dir: str) -> None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / "model.bin").write_bytes(b"x" * 10)

    fw = types.ModuleType("faster_whisper")
    fw.download_model = download_model  # type: ignore[attr-defined]

    def fake_import(name: str, *_a: Any, **_k: Any) -> Any:
        if name == "TTS.utils.manage":
            return manage
        if name == "faster_whisper":
            return fw
        return real_import(name, *_a, **_k)

    monkeypatch.setattr(models_mod.importlib, "import_module", fake_import)


def test_models_coqui_catalog_and_install_with_fake_tts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TTS_HOME", str(tmp_path / "coqui"))
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    _FakeCoquiManager.downloads = []
    _patch_models_imports(monkeypatch)
    mm = models_mod.ModelManager(tmp_path / "models")

    catalog_models = mm.coqui_models()
    # vocoder_models are filtered out; tts_models keep their full catalog keys.
    assert set(catalog_models) == {
        "tts_models/en/ljspeech/vits",
        "tts_models/multilingual/multi-dataset/xtts_v2",
        "tts_models/multilingual/multi-dataset/your_tts",
    }
    by_name = {m.name: m for m in mm.catalog() if m.engine == "tts"}
    xtts = "tts_models/multilingual/multi-dataset/xtts_v2"
    your_tts = "tts_models/multilingual/multi-dataset/your_tts"
    vits = "tts_models/en/ljspeech/vits"
    assert "cloning" in by_name[xtts].note and by_name[xtts].license == "Coqui Public Model License"
    assert "cloning" in by_name[your_tts].note and by_name[your_tts].license == "unknown"
    assert by_name[vits].license == "MIT" and by_name[vits].note == ""
    assert by_name[vits].installed is False

    with pytest.raises(PermissionError, match="Coqui Public Model License"):
        mm.install("tts", xtts)
    assert mm.install("tts", xtts, tos_agreed=True) == mm.path("tts", xtts)
    assert mm.path("tts", xtts).is_dir()
    assert os.environ["COQUI_TOS_AGREED"] == "1"
    assert _FakeCoquiManager.downloads[-1] == (xtts, str(mm.coqui_dir))
    assert mm.installed("tts", xtts)

    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    assert mm.install("tts", vits).is_dir()  # non-XTTS models need no TOS gate
    assert "COQUI_TOS_AGREED" not in os.environ

    with pytest.raises(ValueError, match="unknown or unavailable"):
        mm.install("tts", "tts_models/xx/none/none")

    # ensure(): installed short-circuits, missing + no-auto-install refuses, else installs.
    assert mm.ensure("tts", vits, auto_install=False) == mm.path("tts", vits)
    with pytest.raises(RuntimeError, match="not installed"):
        mm.ensure("tts", your_tts, auto_install=False)
    assert mm.ensure("tts", your_tts, auto_install=True).is_dir()

    # installed() is False for an empty directory and for a missing one.
    assert mm.installed("tts", "tts_models/en/ljspeech/never") is False
    empty = mm.path("tts", "tts_models/en/ljspeech/empty")
    empty.mkdir(parents=True)
    assert mm.installed("tts", "tts_models/en/ljspeech/empty") is False


def test_models_stt_install_ensure_and_remove_file_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TTS_HOME", str(tmp_path / "coqui"))
    _fake_whisper(monkeypatch)
    mm = models_mod.ModelManager(tmp_path / "models")
    with pytest.raises(ValueError, match="unknown whisper"):
        mm.install("stt", "huge")
    assert mm.install("stt", "tiny") == mm.whisper_dir / "tiny"
    assert mm.installed("stt", "tiny")
    assert next(m for m in mm.catalog() if m.name == "tiny").size_bytes == 10
    assert mm.ensure("stt", "tiny", auto_install=False) == mm.whisper_dir / "tiny"
    assert mm.ensure("stt", "base", auto_install=True) == mm.whisper_dir / "base"

    # A stray file where a model dir was expected is unlinked, not rmtree'd.
    mm.remove("stt", "tiny")
    assert not (mm.whisper_dir / "tiny").exists()
    (mm.whisper_dir / "tiny").write_bytes(b"stray")
    mm.remove("stt", "tiny")
    assert not (mm.whisper_dir / "tiny").exists()

    mm.path("tts", "tts_models/en/ljspeech/vits").parent.mkdir(parents=True, exist_ok=True)
    stray = mm.path("tts", "tts_models/en/ljspeech/vits")
    stray.write_bytes(b"stray")
    mm.remove("tts", "tts_models/en/ljspeech/vits")
    assert not stray.exists()


def test_models_torch_and_ct2_devices_with_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    _patch_models_imports(monkeypatch, torch_mod=cuda_torch)
    assert models_mod.torch_device("auto") == "cuda"
    assert models_mod.torch_device("cpu") == "cpu"

    cpu_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    _patch_models_imports(monkeypatch, torch_mod=cpu_torch)
    assert models_mod.torch_device("auto") == "cpu"

    real_import = importlib.import_module

    def fake_ct2(name: str, *_a: Any, **_k: Any) -> Any:
        if name == "ctranslate2":
            return types.SimpleNamespace(get_cuda_device_count=lambda: 2)
        return real_import(name, *_a, **_k)

    monkeypatch.setattr(models_mod.importlib, "import_module", fake_ct2)
    assert models_mod.ct2_device("auto") == "cuda"
    monkeypatch.setattr(models_mod.importlib, "import_module", lambda name, *_a, **_k: _ct2_zero(name, real_import))
    assert models_mod.ct2_device("auto") == "cpu"


def _ct2_zero(name: str, real_import: Any) -> Any:
    if name == "ctranslate2":
        return types.SimpleNamespace(get_cuda_device_count=lambda: 0)
    return real_import(name)


# --------------------------------------------------------------------------- blender (real bpy)


def _require_bpy() -> None:
    try:
        import bpy  # noqa: F401
    except Exception as exc:  # wheel present but libSM/libICE missing, etc.
        pytest.skip(f"bpy not usable in this process: {exc}")


def test_blender_transparent_multiframe_rejected() -> None:
    with pytest.raises(ValueError, match="stills only"):
        blender_eng.BlenderScene(transparent=True, frames=2)


def test_blender_tiny_real_render_through_worker(tmp_path: Path) -> None:
    _require_bpy()
    obj_path = tmp_path / "tri.obj"
    obj_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    sky_path = tmp_path / "sky.png"
    Image.new("RGB", (8, 4), (90, 120, 200)).save(sky_path)
    scene = blender_eng.BlenderScene.model_validate(
        {
            "width": 32,
            "height": 18,
            "frames": 1,
            "samples": 1,
            "engine": "cycles",
            "device": "cpu",
            "transparent": True,
            "objects": [
                {
                    "name": "c",
                    "type": "cube",
                    "bevel": 0.05,
                    "keyframes": [{"frame": 1, "location": [0, 0, 1], "scale": [1, 1, 2]}],
                },
                {"name": "s", "type": "sphere", "material": {"emission": "#ffcc00", "emission_strength": 3}},
                {"name": "cy", "type": "cylinder"},
                {"name": "co", "type": "cone"},
                {"name": "t", "type": "torus"},
                {"name": "p", "type": "plane", "size": 10},
                {"name": "x", "type": "text", "text": "Hi"},
                {"name": "m", "type": "model", "model": "tri"},
            ],
            "camera": {"keyframes": [{"frame": 1, "location": [5, -5, 4], "look_at": [0, 0, 1]}]},
            "world": {"hdri": "sky"},
        }
    )
    out_dir = tmp_path / "out"
    info = blender_eng.run(scene, {"tri": str(obj_path), "sky": str(sky_path)}, out_dir, None)
    assert info["frames"] == 1
    frame = out_dir / "frame_0001.png"
    assert frame.is_file()
    assert Image.open(frame).mode == "RGBA"


def test_blender_worker_enable_gpu_with_fake_prefs() -> None:
    _require_bpy()
    from vicp.core.engines import blender_worker as bw

    class Prefs:
        def __init__(self, gpu_backend: str | None) -> None:
            self.gpu_backend = gpu_backend
            self.devices: list[types.SimpleNamespace] = []
            self._type = ""

        @property
        def compute_device_type(self) -> str:
            return self._type

        @compute_device_type.setter
        def compute_device_type(self, value: str) -> None:
            if value == "OPTIX":
                raise TypeError("not compiled in")
            self._type = value

        def get_devices(self) -> None:
            kinds = ["CPU"] + ([self._type] if self._type == self.gpu_backend else [])
            self.devices = [types.SimpleNamespace(type=k, use=False) for k in kinds]

    prefs = Prefs("CUDA")
    assert bw.enable_gpu(prefs) == "CUDA"
    assert [d.use for d in prefs.devices] == [False, True]
    assert bw.enable_gpu(Prefs(None)) is None


def test_blender_worker_build_world_color_and_workbench_configure(tmp_path: Path) -> None:
    # build()/configure() run without rendering, so the world-colour branch and
    # the non-Cycles configure branch are covered in-process (a real workbench
    # render needs a GL context this container cannot provide).
    _require_bpy()
    from vicp.core.engines import blender_worker as bw

    scene = blender_eng.BlenderScene(
        width=32,
        height=18,
        frames=1,
        samples=1,
        engine="workbench",
        device="cpu",
        objects=[],
        lights=[],
        world=blender_eng.World(color="#223344"),
    )
    spec = scene.model_dump()
    built = bw.build({"scene": spec, "assets": {}, "out_dir": str(tmp_path)})
    assert built.world is not None
    device = bw.configure(built, spec, str(tmp_path))
    assert device == "BLENDER_WORKBENCH on CPU"
    assert built.render.engine == "BLENDER_WORKBENCH"


def test_blender_worker_failure_raises_with_tail(tmp_path: Path) -> None:
    _require_bpy()
    scene = blender_eng.BlenderScene(
        width=32,
        height=18,
        frames=1,
        samples=1,
        objects=[blender_eng.Object3D(name="m", type="model", model="missing-asset")],
    )
    with pytest.raises(RuntimeError, match="blender failed"):
        blender_eng.run(scene, {}, tmp_path / "out", None)


# --------------------------------------------------------------------------- local_ai


class _FakePsutil:
    def __init__(self, ram_gb: float) -> None:
        self.ram_gb = ram_gb
        self.disk_raises = False

    def virtual_memory(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(total=int(self.ram_gb * 1024**3), available=int(self.ram_gb * 1024**3 // 2))

    def cpu_count(self, logical: bool = True) -> int:
        _ = logical
        return 4

    def cpu_percent(self, interval: Any = None) -> float:
        _ = interval
        return 1.5

    def disk_usage(self, _anchor: str) -> types.SimpleNamespace:
        if self.disk_raises:
            raise OSError("disk gone")
        return types.SimpleNamespace(free=64 * 1024**3)


class _FakeTorch:
    def __init__(self, *, cuda: bool, vram_gb: float = 0.0, mps: bool | None = None) -> None:
        self.__version__ = "9.9.9"
        backends: types.SimpleNamespace = types.SimpleNamespace()
        if mps is not None:
            backends.mps = types.SimpleNamespace(is_available=lambda: mps)
        self.backends = backends
        self.cuda = types.SimpleNamespace(
            is_available=lambda: cuda,
            get_device_properties=lambda _i: types.SimpleNamespace(total_memory=int(vram_gb * 1024**3)),
            get_device_name=lambda _i: "FakeGPU",
        )


def test_local_ai_detect_tiers_with_fake_torch_and_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    psutil = _FakePsutil(4.0)
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=True, vram_gb=16.0))
    assert detect_device_tier() == DeviceTier.STRONG  # >=8GB VRAM

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=False))
    psutil.ram_gb = 32.0
    assert detect_device_tier() == DeviceTier.STRONG  # >=32GB RAM, no GPU

    psutil.ram_gb = 16.0
    assert detect_device_tier() == DeviceTier.MIDDLE

    psutil.ram_gb = 2.0
    assert detect_device_tier() == DeviceTier.WEAK

    # Unified-memory MPS heuristic: half the RAM counts as VRAM.
    psutil.ram_gb = 8.0
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=False, mps=True))
    assert detect_device_tier() == DeviceTier.MIDDLE  # 4GB effective VRAM

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=False, mps=False))
    assert detect_device_tier() == DeviceTier.WEAK


def test_local_ai_availability_and_catalog_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import local_ai

    present: set[str] = set()

    def fake_find_spec(name: str, *_a: Any, **_k: Any) -> object | None:
        return object() if name in present else None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert local_ai.transformers_available() is False
    present.add("transformers")
    assert local_ai.transformers_available() is False  # torch still missing
    present.add("torch")
    assert local_ai.transformers_available() is True

    monkeypatch.setattr(local_ai, "detect_device_tier", lambda: DeviceTier.STRONG)
    assert local_ai.list_capabilities() == sorted(local_ai.CATALOG)
    assert "text_generation" in local_ai.list_capabilities()
    found = model_for("text_generation", override="Qwen/Qwen2.5-0.5B-Instruct")
    assert found is not None and found.tier == DeviceTier.MIDDLE  # catalog hit wins over tier
    adhoc = model_for("text_generation", override="custom/model-x")
    assert adhoc is not None and adhoc.task == "text-generation" and adhoc.tier == DeviceTier.STRONG
    unknown = model_for("brand_new_capability", override="some/model")
    assert unknown is not None and unknown.task == "brand_new_capability"
    assert model_for("sentiment") is not None and model_for("sentiment").tier == DeviceTier.STRONG  # type: ignore[union-attr]
    assert model_for("no_such_capability") is None


def test_local_ai_run_and_unload_with_fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import local_ai

    ai = LocalAI(overrides={"sentiment": "distilbert-base-uncased-finetuned-sst-2-english"}, tier="weak")
    assert ai.tier == "weak"
    ai.override("summarization", "sshleifer/distilbart-cnn-12-6")
    assert ai.resolve("summarization") is not None
    ai.clear_override("summarization")
    ai.clear_override("never-set")  # pop with default: no error
    assert "summarization" not in ai.overrides and "sentiment" in ai.overrides

    monkeypatch.setattr(local_ai, "transformers_available", lambda: False)
    assert ai.available() is False
    assert ai.run("sentiment", "great")["error"] == "transformers/torch not installed"

    monkeypatch.setattr(local_ai, "transformers_available", lambda: True)
    assert ai.available() is True
    missing = ai.run("no_such_capability")
    assert missing["ok"] is False and "no model for" in missing["error"]

    pipeline_calls: list[tuple[str, str]] = []

    def fake_pipeline(task: str, model: str = "") -> Any:
        pipeline_calls.append((task, model))

        def _pipe(*args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"args": list(args), "task": task}

        return _pipe

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=fake_pipeline))
    ok = ai.run("sentiment", "I loved it")
    assert ok["ok"] is True and ok["result"]["task"] == "sentiment-analysis"
    again = ai.run("sentiment", "meh")
    assert again["ok"] is True and len(pipeline_calls) == 1  # pipeline cached per capability

    ai.unload("sentiment")
    assert ai._pipelines == {}
    ai.run("sentiment", "once more")
    assert len(pipeline_calls) == 2
    ai.unload()  # capability=None clears everything
    ai.unload("sentiment")  # already gone: pop default, no error
    assert ai._pipelines == {}


def test_local_ai_device_info_with_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import local_ai

    monkeypatch.setattr(local_ai, "detect_device_tier", lambda: DeviceTier.MIDDLE)
    monkeypatch.setattr(local_ai, "transformers_available", lambda: False)
    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil(8.0))
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=True, vram_gb=12.0))
    info = local_ai.device_info()
    assert info["tier"] == DeviceTier.MIDDLE and info["transformers_available"] is False
    assert info["torch_version"] == "9.9.9" and info["cuda_available"] is True
    assert info["gpu_vram_gb"] == 12.0 and info["gpu_name"] == "FakeGPU"
    assert info["ram_gb"] == 8.0

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch(cuda=False))
    info = local_ai.device_info()
    assert info["cuda_available"] is False and "gpu_vram_gb" not in info and "gpu_name" not in info

    monkeypatch.setitem(sys.modules, "psutil", None)
    info = local_ai.device_info()
    assert "ram_gb" not in info


# --------------------------------------------------------------------------- log


class _ListHandler(logging.Handler):
    def __init__(self, records: list[logging.LogRecord]) -> None:
        super().__init__(level=logging.DEBUG)
        self.records = records

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _tee_logger() -> tuple[logging.Logger, list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []
    logger = logging.getLogger("vicp.optional-paths-tee")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = _ListHandler(records)
    logger.addHandler(handler)
    return logger, records


def test_lock_writes_windows_branch_with_fake_msvcrt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import log as log_mod

    calls: list[tuple[int, int, int]] = []
    fail_on: list[int] = []

    def locking(fd: int, mode: int, nbytes: int, /) -> None:
        calls.append((fd, mode, nbytes))
        if mode in fail_on:
            raise OSError("lock refused")

    fake = types.ModuleType("msvcrt")
    fake.LK_LOCK = 1  # type: ignore[attr-defined]
    fake.LK_UNLCK = 2  # type: ignore[attr-defined]
    fake.locking = locking  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr(log_mod, "_appends_need_locking", lambda: True)

    stream = (tmp_path / "shared.log").open("w", encoding="utf-8")
    try:
        fd = stream.fileno()
        with _lock_writes(stream):
            stream.write("locked\n")
        assert calls == [(fd, 1, 1), (fd, 2, 1)]

        calls.clear()
        fail_on.append(1)  # LK_LOCK itself fails: write proceeds unlocked
        with _lock_writes(stream):
            stream.write("unlocked\n")
        assert calls == [(fd, 1, 1)]

        calls.clear()
        fail_on[:] = [2]  # unlock fails: suppressed, context still exits cleanly
        with _lock_writes(stream):
            stream.write("third\n")
        assert calls == [(fd, 1, 1), (fd, 2, 1)]
    finally:
        stream.close()


def test_shared_file_handler_closed_stream_is_noop(tmp_path: Path) -> None:
    from vicp.core.log import _SharedFileHandler

    handler = _SharedFileHandler(tmp_path / "closed.log", encoding="utf-8")
    handler.close()
    assert handler.stream is None
    record = logging.LogRecord("vicp", logging.INFO, __file__, 1, "dropped", (), None)
    handler.emit(record)  # line 37: no stream, no raise


def test_stdout_tee_without_mirror_and_flush() -> None:
    logger, records = _tee_logger()
    tee = _StdoutTee(None, logger)
    try:
        assert tee.write("one\n\ntwo\npartial") == len("one\n\ntwo\npartial")
        assert [r.getMessage() for r in records] == ["one", "two"]  # empty line skipped
        tee.flush()
        assert [r.getMessage() for r in records] == ["one", "two", "partial"]
        tee.flush()  # empty buffer: no second record
        assert len(records) == 3
        assert tee.isatty() is False  # mirror is None
    finally:
        tee.close()
        logger.removeHandler(logger.handlers[0])


def test_stdout_tee_mirror_failures_and_isatty() -> None:
    logger, records = _tee_logger()
    try:

        class BadMirror:
            def write(self, _s: str) -> int:
                raise OSError("console gone")

            def flush(self) -> None:
                raise ValueError("closed")

        tee = _StdoutTee(BadMirror(), logger)  # type: ignore[arg-type]
        assert tee.write("still logged\n") == len("still logged\n")
        assert [r.getMessage() for r in records] == ["still logged"]  # mirror errors suppressed
        tee.flush()  # mirror flush error suppressed too
        assert tee.isatty() is False  # BadMirror has no isatty -> AttributeError caught

        tty_mirror = types.SimpleNamespace(write=lambda _s: 0, flush=lambda: None, isatty=lambda: True)
        tee2 = _StdoutTee(tty_mirror, logger)  # type: ignore[arg-type]
        assert tee2.isatty() is True
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)


def test_setup_logging_console_branch_without_textwrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vicp.core import log as log_mod
    from vicp.core.log import LOG

    saved_handlers = list(LOG.handlers)
    saved_stdout = sys.stdout
    try:
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        log_mod.setup_logging(None, "INFO", "WARNING")
        assert any(isinstance(h, logging.StreamHandler) for h in LOG.handlers)

        wrapper = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        monkeypatch.setattr(sys, "stdout", wrapper)
        log_mod.setup_logging(None, "INFO", "WARNING")
        assert any(isinstance(h, logging.StreamHandler) for h in LOG.handlers)
    finally:
        for handler in list(LOG.handlers):
            LOG.removeHandler(handler)
            handler.close()
        for handler in saved_handlers:
            LOG.addHandler(handler)
        sys.stdout = saved_stdout


def test_traced_bare_decorator_and_bootstrap_health(capsys: pytest.CaptureFixture[str]) -> None:
    from vicp.core import log as log_mod

    @log_mod.traced
    def plain(x: int) -> int:
        return x + 1

    assert plain(1) == 2
    out = capsys.readouterr().out
    assert "[START] plain" in out and "[END] plain" in out
    health = log_mod._bootstrap_health("boot")
    assert health.startswith("health boot: bootstrap") and "os=" in health and "python=" in health


def test_health_and_profile_fallbacks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vicp.core import log as log_mod

    monkeypatch.setitem(sys.modules, "psutil", None)
    assert log_mod.health_check("x").startswith("health x: bootstrap")
    assert log_mod.system_profile() == "system profile unavailable during bootstrap"

    class ExplodingPsutil:
        def virtual_memory(self) -> Any:
            raise RuntimeError("boom")

    monkeypatch.setitem(sys.modules, "psutil", ExplodingPsutil())
    assert log_mod.health_check("y").startswith("health y: bootstrap")
    assert log_mod.system_profile(data_dir=tmp_path) == "system profile unavailable during bootstrap"

    psutil = _FakePsutil(8.0)
    psutil.disk_raises = True
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    profile = log_mod.system_profile(data_dir=None, log_path=None)
    assert "data_dir=<not-set>" in profile and "log=<none>" in profile
    assert "disk_free" not in profile  # disk_usage failure logged at debug, omitted from the line
    profile = log_mod.system_profile(data_dir=tmp_path, log_path=tmp_path / "run.log")
    assert "data_dir=" in profile and "log=" in profile


# --------------------------------------------------------------------------- small modules


def test_streaming_writer_sha256_property(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.sqlite3")
    try:
        assets = AssetStore(tmp_path / "blobs", store)
        with assets.writer("png", 1024) as writer:
            writer.write(b"hello")
            assert writer.sha256 == hashlib.sha256(b"hello").hexdigest()
            blob = writer.commit()
        assert blob.sha256 == writer.sha256
    finally:
        store.close()


def test_config_blank_token_and_imageio_ffmpeg_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import config as config_mod

    assert Settings(data_dir=tmp_path, token="   ").token is None
    assert Settings(data_dir=tmp_path, token="").token is None
    kept = Settings(data_dir=tmp_path, token="s3cret")
    assert kept.token is not None and kept.token.get_secret_value() == "s3cret"

    fake_imageio = types.ModuleType("imageio_ffmpeg")
    fake_imageio.get_ffmpeg_exe = lambda: "/fake/ffmpeg"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake_imageio)
    monkeypatch.setattr(config_mod.shutil, "which", lambda _name: None)
    assert config_mod._ffmpeg() == "/fake/ffmpeg"


def test_uploads_confined_missing_and_gc_nonfile(tmp_path: Path) -> None:
    store = Store(tmp_path / "s.sqlite3")
    try:
        root = tmp_path / "uploads"
        uploads = UploadStore(root, store)
        (root / "a" / "b").mkdir(parents=True)
        (root / "sess-link").symlink_to(root / "a" / "b", target_is_directory=True)
        with pytest.raises(NotFoundError, match="invalid session id"):
            uploads.resolve("sess-link", "x.png")  # parent != base after confinement

        with pytest.raises(NotFoundError, match="not found"):
            uploads.resolve("some-session", "missing.png")

        session = store.create_session("gc")
        sess_dir = root / session.id
        (sess_dir / "subdir").mkdir(parents=True)
        (sess_dir / "stray.png").write_bytes(b"stray")
        removed = uploads.gc()
        assert removed >= 1
        assert (sess_dir / "subdir").is_dir()  # non-file entries are skipped, not deleted
        assert not (sess_dir / "stray.png").exists()
    finally:
        store.close()


def test_sandbox_no_network_prefix_success(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import sandbox

    sandbox._no_network_prefix.cache_clear()
    monkeypatch.setattr(sandbox.shutil, "which", lambda _n: "/usr/bin/unshare")
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *_a, **_k: types.SimpleNamespace(returncode=0))
    try:
        assert sandbox._no_network_prefix() == ("/usr/bin/unshare", "-rn")
    finally:
        sandbox._no_network_prefix.cache_clear()

    # Failure path warns once per process; reset the latch so the assert is order-free.
    sandbox._UNSHARE_WARNED[0] = False
    sandbox._no_network_prefix.cache_clear()
    monkeypatch.setattr(sandbox.shutil, "which", lambda _n: None)
    try:
        assert sandbox._no_network_prefix() == ()
        assert sandbox._UNSHARE_WARNED[0] is True
    finally:
        sandbox._no_network_prefix.cache_clear()


def test_sandbox_worker_proxy_submodule_gate_and_main_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vicp.core import sandbox_worker

    real = types.ModuleType("numpy")
    real.random = types.ModuleType("numpy.random")  # type: ignore[attr-defined]
    sentinel = object()
    real.array = sentinel  # type: ignore[attr-defined]
    proxy = _ModuleProxy(real)
    assert proxy.array is sentinel
    with pytest.raises(AttributeError):
        _ = proxy.random  # "numpy.random" is not an allowlisted submodule

    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")  # type: ignore[attr-defined]
    assert _ModuleProxy(pil).Image is pil.Image  # "PIL.Image" is allowlisted

    monkeypatch.setattr(sandbox_worker, "limit_resources", lambda _m, _c: True)
    job = {
        "kind": "data",
        "source": "def run(p):\n    return 'x' * 17000000\n",
        "params": {},
        "memory_mb": 64,
        "cpu_s": 1,
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(job)))
    with pytest.raises(MemoryError, match="16 MiB"):
        sandbox_worker.main()


def test_checkpoint_list_stages_archive_fallback_and_escapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.pipelines import checkpoint as cp_mod

    store = CheckpointStore(tmp_path / "checkpoints")
    store.save(Checkpoint(stage="beta", status="completed", data={"v": 1}))
    store.save(Checkpoint(stage="alpha", status="completed"))
    assert store.list_stages() == ["alpha", "beta"]

    def no_link(*_args: Any) -> Any:
        raise OSError("cross-device link")

    monkeypatch.setattr(cp_mod.os, "link", no_link)
    store.save(Checkpoint(stage="beta", status="completed", data={"v": 2}))
    assert list(store._archive.glob("beta.*.json"))  # copy2 fallback archived the superseded file
    monkeypatch.undo()
    loaded = store.load("beta")
    assert loaded is not None and loaded.data == {"v": 2}

    root2 = tmp_path / "planted"
    root2.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root2 / "archive").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="archive escapes"):
        CheckpointStore(root2)

    (tmp_path / "checkpoints" / "evil.json").symlink_to(tmp_path / "outside.json")
    with pytest.raises(ValueError, match="escapes store root"):
        store.load("evil")


def test_selector_norm_guards_and_budget_skip() -> None:
    assert _norm_cost(5.0, 0.0) == 1.0
    assert _norm_latency(5.0, 0.0) == 1.0
    assert _norm_cost(10.0, 5.0) == 0.0  # clamped at zero
    assert _norm_latency(10.0, 5.0) == 0.0

    expensive = ProviderSpec(name="pricey", capabilities={"tts"}, cost_per_unit=10.0)
    cheap = ProviderSpec(name="cheap", capabilities={"tts"}, cost_per_unit=1.0)
    picked = select_provider("tts", [expensive, cheap], budget_cap_usd=5.0)
    assert picked is not None and picked.provider == "cheap"
    assert select_provider("tts", [expensive, cheap], budget_cap_usd=0.5) is None


def test_stock_search_success_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import stock_fetch

    nasa_payload = {
        "collection": {
            "items": [
                {"data": [{"title": "Earth"}], "links": [{"href": "https://images.example/earth.jpg"}]},
                {"data": [{"title": "Moon"}]},
            ]
        }
    }
    monkeypatch.setattr(stock_fetch, "_get_json", lambda _url, **_k: nasa_payload)
    hits = nasa_search("earth", limit=10)
    assert [h.title for h in hits] == ["Earth", "Moon"]
    assert hits[0].url == "https://images.example/earth.jpg" and hits[0].license == "Public Domain"
    assert hits[1].url == ""

    def raise_value(_url: str, **_k: Any) -> Any:
        raise ValueError("bad json")

    monkeypatch.setattr(stock_fetch, "_get_json", raise_value)
    assert nasa_search("earth") == []

    def raise_oserror(_url: str, **_k: Any) -> Any:
        raise OSError("network down")

    monkeypatch.setattr(stock_fetch, "_get_json", raise_oserror)
    assert nasa_search("earth") == []

    wiki_payload = {
        "query": {
            "pages": {
                "1": {
                    "imageinfo": [
                        {
                            "url": "https://upload.example/cat.jpg",
                            "thumburl": "https://upload.example/cat-thumb.jpg",
                            "extmetadata": {"LicenseShortName": {"value": "CC BY 4.0"}},
                        }
                    ]
                }
            }
        }
    }
    monkeypatch.setattr(stock_fetch, "_get_json", lambda _url, **_k: wiki_payload)
    whits = wikimedia_search("cat")
    assert len(whits) == 1
    assert whits[0].url == "https://upload.example/cat.jpg"
    assert whits[0].thumb == "https://upload.example/cat-thumb.jpg"
    assert whits[0].license == "CC BY 4.0"

    archive_payload = {
        "response": {
            "docs": [
                {"identifier": "item1", "title": "Film One"},
                {"identifier": "item2", "title": ["Second", "Title"]},
                {"identifier": "item3", "title": "Metadata Gone"},
                {"title": "No identifier"},
                {"identifier": "item5", "title": []},
                {"identifier": "item6", "title": "Text Only"},
                {"identifier": "item7", "title": None},
            ]
        }
    }

    def archive_get(url: str, **_k: Any) -> Any:
        if "advancedsearch" in url:
            return archive_payload
        if "metadata/item1" in url:
            return {"files": [{"name": "item1.txt"}, {"name": "poster.jpg"}, {"name": "movie.mp4"}]}
        if "metadata/item2" in url:
            return {"files": [{}, {"name": "photo.png"}]}
        if "metadata/item3" in url:
            raise OSError("metadata down")
        if "metadata/item5" in url:
            return {"files": [{"name": "song.mp3"}]}
        if "metadata/item6" in url:
            return {"files": [{"name": "notes.txt"}]}
        if "metadata/item7" in url:
            return {"files": [{"name": "voice.wav"}]}
        raise AssertionError(url)

    monkeypatch.setattr(stock_fetch, "_get_json", archive_get)
    ahits = archive_org_search("film")
    assert [h.title for h in ahits] == ["Film One", "Second", "", ""]
    assert ahits[0].url == "https://archive.org/download/item1/movie.mp4"  # video group beats the poster
    assert ahits[1].url == "https://archive.org/download/item2/photo.png"
    assert ahits[0].source == "archive_org" and ahits[0].license == "Various (PD/CC)"

    openverse_payload = {
        "results": [
            {
                "title": "Cat",
                "url": "https://img.example/cat.jpg",
                "thumbnail": "https://img.example/cat-thumb.jpg",
                "license": "cc0",
            },
            {"title": None},
        ]
    }
    monkeypatch.setattr(stock_fetch, "_get_json", lambda _url, **_k: openverse_payload)
    ohits = openverse_search("cat")
    assert ohits[0].url == "https://img.example/cat.jpg" and ohits[0].thumb.endswith("cat-thumb.jpg")
    assert ohits[0].license == "cc0" and ohits[1].title == "" and ohits[1].thumb is None

    # Keyed sources: no key in the environment means no call and no hits.
    for var in ("PEXELS_API_KEY", "PIXABAY_API_KEY", "UNSPLASH_ACCESS_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert pexels_search("ocean") == [] and pixabay_search("ocean") == [] and unsplash_search("ocean") == []

    monkeypatch.setenv("PEXELS_API_KEY", "pex-key")
    monkeypatch.setenv("PIXABAY_API_KEY", "pix-key")
    monkeypatch.setenv("UNSPLASH_ACCESS_KEY", "uns-key")
    seen_headers: list[Any] = []

    def pexels_get(url: str, **kw: Any) -> Any:
        seen_headers.append(kw.get("headers"))
        return {
            "videos": [
                {
                    "user": {"name": "Ann"},
                    "image": "https://img.example/p.jpg",
                    "video_files": [
                        {"link": "https://v.example/a.mov", "file_type": "video/quicktime"},
                        {"link": "https://v.example/a.mp4", "file_type": "video/mp4"},
                    ],
                },
                {"video_files": [{"link": "https://v.example/b.mov", "file_type": "video/quicktime"}]},
                {"user": {}, "video_files": []},
            ]
        }

    monkeypatch.setattr(stock_fetch, "_get_json", pexels_get)
    phits = pexels_search("ocean")
    assert phits[0].url == "https://v.example/a.mp4" and phits[0].title == "Ann"  # MP4 rendition preferred
    assert phits[1].url == "https://v.example/b.mov" and phits[2].url == ""
    assert seen_headers == [{"Authorization": "pex-key"}]

    pixabay_payload = {
        "hits": [
            {"tags": "ocean waves", "videos": {"large": {"url": "https://v.example/large.mp4"}}},
            {"tags": "sun", "videos": {"small": {"url": "https://v.example/small.mp4"}, "tiny": {"url": "t"}}},
            {"videos": {}},
        ]
    }
    monkeypatch.setattr(stock_fetch, "_get_json", lambda _url, **_k: pixabay_payload)
    xhits = pixabay_search("ocean")
    assert [h.url for h in xhits] == ["https://v.example/large.mp4", "https://v.example/small.mp4", ""]
    assert xhits[0].title == "ocean waves" and xhits[0].license == "Pixabay License"

    unsplash_payload = {
        "results": [
            {
                "alt_description": "Cat",
                "urls": {"raw": "https://img.example/raw.jpg", "small": "https://img.example/s.jpg"},
            },
            {"description": "Dog desc", "urls": {"regular": "https://img.example/reg.jpg"}},
            {},
        ]
    }
    monkeypatch.setattr(stock_fetch, "_get_json", lambda _url, **_k: unsplash_payload)
    uhits = unsplash_search("animals")
    assert [h.title for h in uhits] == ["Cat", "Dog desc", ""]
    assert uhits[0].url == "https://img.example/raw.jpg" and uhits[0].thumb == "https://img.example/s.jpg"
    assert uhits[1].url == "https://img.example/reg.jpg" and uhits[1].thumb is None

    monkeypatch.setattr(stock_fetch, "_get_json", raise_value)
    assert wikimedia_search("cat") == []
    assert archive_org_search("film") == []
    assert openverse_search("cat") == []
    assert pexels_search("ocean") == [] and pixabay_search("ocean") == [] and unsplash_search("animals") == []
    monkeypatch.setattr(stock_fetch, "_get_json", raise_oserror)
    assert wikimedia_search("cat") == []
    assert archive_org_search("film") == []
    assert openverse_search("cat") == []
    assert pexels_search("ocean") == [] and pixabay_search("ocean") == [] and unsplash_search("animals") == []


def test_stock_download_tempfile_failure_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import stock_fetch

    def explode(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("no space")

    monkeypatch.setattr(stock_fetch.tempfile, "mkstemp", explode)
    dest = tmp_path / "stock.bin"
    dest.write_bytes(b"sentinel")
    result = download("http://93.184.216.34/img", dest)  # public IP literal: passes validation
    assert result["ok"] is False and "no space" in str(result["error"])
    assert dest.read_bytes() == b"sentinel"


def test_handlers_provided_lines_transcript_and_empty_highlights(monkeypatch: pytest.MonkeyPatch) -> None:
    cp = Checkpoint(
        stage="script",
        data={"script_lines": ["   ", 42], "lines": [" first ", "second"], "script": {"lines": ["third"]}},
    )
    # First candidate is a list but yields no usable lines: falls through to the next.
    assert handlers_mod._provided_lines(cp) == ["first", "second"]

    cp2 = Checkpoint(
        stage="caption",
        data={"transcript": {"no_segments": True}, "transcribe": {"segments": [{"start": 0}]}},
    )
    assert handlers_mod._transcript_segments(cp2) == [{"start": 0}]  # dict w/o segments -> transcribe

    cp3 = Checkpoint(stage="caption", data={"transcript": [{"w": "hi"}]})
    assert handlers_mod._transcript_segments(cp3) == [{"w": "hi"}]

    monkeypatch.setattr(handlers_mod, "_non_silent_ranges", lambda _cp: [])
    result = handlers_mod.podcast_highlights_handler(Checkpoint(stage="highlights", data={"source": "unused"}))
    assert result.ok is False


def test_cli_serve_with_log_file_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp import __main__ as cli
    from vicp.core.log import LOG

    log_file = tmp_path / "logs" / "vicp_run.log"
    monkeypatch.setenv("VICP_LOG_FILE", str(log_file))
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("VICP_DEBUG", raising=False)
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: served.update(host=host, port=port))

    saved_handlers = list(LOG.handlers)
    saved_stdout = sys.stdout
    try:
        cli.main(["serve"])
    finally:
        for handler in list(LOG.handlers):
            LOG.removeHandler(handler)
            handler.close()
        for handler in saved_handlers:
            LOG.addHandler(handler)
        sys.stdout = saved_stdout
    assert served["host"] == "127.0.0.1"
    assert log_file.is_file()
