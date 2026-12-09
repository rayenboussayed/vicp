"""The compositor: sources, exact placement, motions, idles, blend modes, captions."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from PIL import Image
from vicp.media.blend import BLEND_MODES, apply_blend, blend_images
from vicp.media.compositor import Compositor, State, apply_idle, apply_motion, depth_scale, interpolate

from vicp.media import compositor as comp_mod
from vicp.schemas import BlendMode, IdleType, MotionType, Timeline

W, H = 320, 180


def tl(layers: list[dict[str, Any]], **extra: Any) -> Timeline:
    return Timeline.model_validate(
        {"width": W, "height": H, "duration_f": 30, "background": "#000000", "layers": layers, **extra}
    )


def square(**extra: Any) -> dict[str, Any]:
    return {
        "id": "sq",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "shape", "shape": "rect", "width": 0.1, "height": 0.1, "color": "#ffffff"},
    } | extra


def centroid(frame: np.ndarray) -> tuple[float, float, float]:
    a = frame[..., 0].astype(float)
    ys, xs = np.nonzero(a > 0)
    w = a[ys, xs]
    return (xs * w).sum() / w.sum() + 0.5, (ys * w).sum() / w.sum() + 0.5, w.sum() / 255


def no_assets(ref: str) -> Path:
    raise KeyError(ref)


@pytest.mark.parametrize(("f", "x", "rot"), [(0, 0.25, 0), (15, None, None), (29, 0.75, 45)])
def test_placement_matches_the_timeline_to_a_tenth_of_a_pixel(f: int, x: float | None, rot: float | None) -> None:
    t = tl(
        [square(transform={"x": 0.25, "y": 0.5}, keyframes=[{"f": 29, "x": 0.75, "rotation": 45, "ease": "linear"}])]
    )
    c = Compositor(t, no_assets)
    st = c.state(t.layers[0], f)
    cx, cy, area = centroid(c.frame(f))
    assert abs(cx - st.x) < 0.1 and abs(cy - st.y) < 0.1 and area == pytest.approx(32 * 18, rel=0.03)


def test_interpolate_holds_and_eases() -> None:
    pts = [(0, 0.0, "linear"), (0, 5.0, "linear"), (10, 10.0, "linear")]
    assert interpolate(pts, 0) == 5.0 and interpolate(pts, 5) == 7.5 and interpolate(pts, 99) == 10.0


@pytest.mark.parametrize("kind", get_args(MotionType))
def test_every_motion_is_identity_when_settled(kind: str) -> None:
    s = State(10, 20, 1, 0, 1)
    settled = apply_motion(kind, 1.0, s, W, H)
    assert (settled.x, settled.y, settled.scale, settled.opacity) == (10, 20, 1, 1)
    assert apply_motion(kind, 0.0, s, W, H) != s


@pytest.mark.parametrize("kind", get_args(IdleType))
def test_every_idle_moves_something(kind: str) -> None:
    s = State(10, 20, 1, 0, 1)
    assert apply_idle(kind, 0.37, 1.0, 1, 5, 0.8, s, H) != s


def test_all_sources_motions_effects_and_blends_render(media: dict[str, Path]) -> None:
    assets = {"head": media["head"], "clip": media["clip"], "tone": media["tone"], "words": media["words"]}
    shapes = ["rect", "rounded", "circle", "ellipse", "triangle", "star", "arrow", "line", "ring"]
    layers = [
        {"id": "bg", "start_f": 0, "end_f": 30, "source": {"kind": "gradient", "colors": ["#112233", "#ffaa00"]}},
        {
            "id": "bg2",
            "start_f": 0,
            "end_f": 30,
            "blend": "screen",
            "source": {"kind": "gradient", "colors": ["#000000", "#ffffff", "#00ff00"], "speed": 90},
        },
        {"id": "col", "start_f": 0, "end_f": 5, "source": {"kind": "color", "color": "#ff000040"}},
        {
            "id": "img",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "image", "asset": "head"},
            "blend": "add",
            "transform": {"width": 0.2, "height": 0.4, "fit": "cover"},
            "idle": {"type": "audio", "audio": "tone"},
        },
        {
            "id": "img2",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "image", "asset": "head"},
            "blend": "multiply",
            "transform": {"width": 0.2, "height": 0.4, "fit": "stretch", "opacity": 0.5},
            "exit": {"type": "blur"},
        },
        {
            "id": "img3",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "image", "asset": "head"},
            "transform": {"height": 0.3, "x": 0.8},
            "enter": {"type": "wipe_down", "frames": 10},
            "effects": [{"name": "sticker"}, {"name": "glitch"}],
        },
        {
            "id": "vid",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "video", "asset": "clip", "loop": True, "start_s": 0.5},
            "transform": {"width": 0.3},
        },
        {"id": "vid2", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "clip", "start_s": 5}},
        {
            "id": "txt",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "text", "text": "Typed out", "typewriter_frames": 10},
        },
        {"id": "off", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "gone"}, "transform": {"x": 5.0}},
        {
            "id": "tiny",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "text", "text": "zero"},
            "transform": {"scale": 0.0},
        },
        *[
            {
                "id": f"sh{i}",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "shape", "shape": s, "outline": "#ffffff", "outline_width": 0.05},
                "enter": {"type": "spin"},
            }
            for i, s in enumerate(shapes)
        ],
        *[
            {"id": f"p{m}", "start_f": 0, "end_f": 30, "source": {"kind": "particles", "mode": m, "count": 30}}
            for m in ("drift", "rise", "snow", "burst", "sparkle")
        ],
    ]
    t = tl(layers, captions={"words": "words", "font": "DejaVu Sans"}, transitions=[{"at_f": 15, "type": "whip"}])
    c = Compositor(t, lambda r: Path(assets[r]))
    frames = [c.frame(f) for f in (0, 3, 12, 26, 29)]
    c.close()
    assert all(f.shape == (H, W, 3) for f in frames)
    assert not np.array_equal(frames[1], frames[2])


def test_inline_rtl_captions_and_font_assets(media: dict[str, Path]) -> None:
    font = comp_mod.find_font("مرحبا بك")
    words = [{"w": "مرحبا", "start": 0, "end": 0.5}, {"w": "بك", "start": 0.5, "end": 1}]
    t = tl(
        [{"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "hi", "font": "myfont"}}],
        captions={"words": words},
    )
    c = Compositor(t, lambda r: Path(font) if r == "myfont" else no_assets(r))
    assert c.frame(5).any() and c.font_for("myfont", "x") == font
    assert c.font_for(None, "abc").endswith((".ttf", ".otf")) and c.font_for("DejaVu Sans", "abc")


def test_energy_of_silence_and_empty_audio(media: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    t = tl([square(idle={"type": "audio", "audio": "s"})])
    c = Compositor(t, lambda _r: media["silence"])
    assert float(c.energy("s").max()) == 0.0
    monkeypatch.setattr(comp_mod.ffmpeg, "decode_audio", lambda *a, **k: np.zeros((0, 1), np.float32))
    assert c.energy("other").tolist() == [0.0]


def test_layer_outside_its_frames_is_not_drawn() -> None:
    t = tl([square(start_f=10, end_f=12)])
    c = Compositor(t, no_assets)
    assert not c.frame(0).any() and c.frame(10).any()
    assert (
        c.place(
            c.frame.__self__ and __import__("PIL.Image").Image.new("RGBA", (W, H)),  # type: ignore[attr-defined]
            __import__("PIL.Image").Image.new("RGBA", (4, 4), (255, 255, 255, 255)),
            t.layers[0],
            State(-100, -100, 1, 0, 1),
            (1, 1),
            (2, 2),
        )
        is None
    )
    assert math.isclose(c.base_scale(t.layers[0], 32, 18)[0], 1.0)


# --------------------------------------------------------------------------------- 3D tilt and depth


def test_depth_scale_matches_the_css_camera() -> None:
    assert depth_scale(0.0) == 1.0
    assert depth_scale(1000.0) == 2.0
    assert depth_scale(-500.0) == 0.5
    assert depth_scale(-950.0) == 0.1  # clamped from 0.05
    assert depth_scale(20_000.0) == 10.0  # clamped from 21


def test_zero_tilt_is_byte_identical_to_the_default_transform() -> None:
    plain = tl([square()])
    explicit = tl([square(transform={"rotation_x": 0.0, "rotation_y": 0.0, "z": 0.0})])
    for f in (0, 7, 29):
        assert np.array_equal(Compositor(plain, no_assets).frame(f), Compositor(explicit, no_assets).frame(f))


def test_zero_tilt_never_takes_the_perspective_path(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        pytest.fail("zero tilt must keep the affine path")

    monkeypatch.setattr(comp_mod, "layer_perspective_transfer", boom)
    assert Compositor(tl([square()]), no_assets).frame(0).any()


def test_tilt_warps_the_layer() -> None:
    flat_boxes: dict[str, tuple[int, int, int, int]] = {}
    tilted_boxes: dict[str, tuple[int, int, int, int]] = {}
    flat = Compositor(tl([square()]), no_assets).frame(0, flat_boxes)
    tilted = Compositor(tl([square(transform={"rotation_x": 55.0, "rotation_y": -20.0, "z": 200.0})]), no_assets).frame(
        0, tilted_boxes
    )
    assert not np.array_equal(flat, tilted)
    assert tilted_boxes["sq"] != flat_boxes["sq"]
    # A steep tilt foreshortens the card, so it covers less of it.
    assert centroid(tilted)[2] < centroid(flat)[2] * 0.9


def test_edge_on_tilt_draws_nothing() -> None:
    boxes: dict[str, tuple[int, int, int, int]] = {}
    assert not Compositor(tl([square(transform={"rotation_x": 90.0})]), no_assets).frame(0, boxes).any()
    # At an angle the quad keeps a bounding box but collapses to a line: no coefficients exist.
    edge_on = tl([square(transform={"rotation_x": 90.0, "rotation_y": 45.0, "rotation": 45.0})])
    assert not Compositor(edge_on, no_assets).frame(0, boxes).any()
    assert boxes == {}


def test_depth_z_scales_the_rendered_layer() -> None:
    near: dict[str, tuple[int, int, int, int]] = {}
    Compositor(tl([square(transform={"z": 1000.0})]), no_assets).frame(0, near)
    x0, y0, x1, y1 = near["sq"]
    assert (x1 - x0, y1 - y0) == (64, 36)  # 2x the 32x18 source
    far: dict[str, tuple[int, int, int, int]] = {}
    Compositor(tl([square(transform={"z": -2000.0})]), no_assets).frame(0, far)
    assert far["sq"][2] - far["sq"][0] < x1 - x0


def test_perspective_coeffs_invert_the_quad_map() -> None:
    source = [(0.0, 0.0), (32.0, 0.0), (32.0, 18.0), (0.0, 18.0)]
    screen = [(1.0, 2.0), (30.0, 4.0), (28.0, 20.0), (2.0, 16.0)]
    coeffs = comp_mod.perspective_coeffs(source, screen)
    assert coeffs is not None and len(coeffs) == 8
    a, b, c, d, e, f, g, h = coeffs
    for (u, v), (x, y) in zip(source, screen, strict=True):
        den = g * x + h * y + 1
        assert math.isclose((a * x + b * y + c) / den, u, abs_tol=1e-9)
        assert math.isclose((d * x + e * y + f) / den, v, abs_tol=1e-9)


def test_perspective_coeffs_reject_degenerate_quads() -> None:
    source = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert comp_mod.perspective_coeffs(source, [(0.0, 0.0)] * 4) is None  # no area
    # Area but no homography: two source corners land on the same screen point.
    assert comp_mod.perspective_coeffs(source, [(0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (0.0, 10.0)]) is None


def test_disabled_layer_is_skipped_for_picture() -> None:
    t = tl([square(id="off", enabled=False)])
    c = Compositor(t, no_assets)
    boxes: dict[str, tuple[int, int, int, int]] = {}
    assert not c.frame(0, boxes).any() and boxes == {}
    assert t.layers[0].enabled is False
    # The flag defaults to True, so a plain layer still draws.
    assert Compositor(tl([square()]), no_assets).frame(0).any()


def test_chroma_effect_keys_a_green_layer_transparent() -> None:
    green = {"id": "green", "start_f": 0, "end_f": 30, "source": {"kind": "color", "color": "#00ff00"}}
    plain = Compositor(tl([green]), no_assets).frame(0)
    keyed = Compositor(tl([green | {"effects": [{"name": "chroma", "params": {"color": "#00ff00"}}]}]), no_assets)
    assert plain[..., 1].max() == 255
    assert not keyed.frame(0).any()  # the keyed layer is fully transparent over the black background


# --------------------------------------------------------------------------------- buffer and idle release


class FakeClip:
    """Video-decoder stand-in that only counts how often it was closed."""

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_buffer_is_disabled_by_default() -> None:
    c = Compositor(tl([square()]), no_assets)
    assert c.buffer_frames == 0
    first, second = c.frame(3), c.frame(3)
    assert np.array_equal(first, second) and first is not second  # every call renders afresh
    assert c.buffer_stats() == {"hits": 0, "misses": 0, "evictions": 0}


def test_buffer_rejects_a_negative_capacity() -> None:
    with pytest.raises(ValueError):
        Compositor(tl([square()]), no_assets, buffer_frames=-1)


def test_buffer_hits_misses_and_evicts_the_lru() -> None:
    c = Compositor(tl([square()]), no_assets, buffer_frames=2)
    for f in (0, 1, 0, 2):
        c.frame(f)
    assert c.buffer_stats() == {"hits": 1, "misses": 3, "evictions": 1}
    c.frame(1)  # evicted when 2 arrived, so it renders again
    assert c.buffer_stats() == {"hits": 1, "misses": 4, "evictions": 2}
    c.frame(2)  # still buffered
    assert c.buffer_stats() == {"hits": 2, "misses": 4, "evictions": 2}


def test_buffer_output_matches_an_unbuffered_render() -> None:
    t = tl(
        [
            square(transform={"x": 0.2}, keyframes=[{"f": 29, "x": 0.8, "rotation": 45, "ease": "linear"}]),
            {
                "id": "grad",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "gradient", "colors": ["#112233", "#ffaa00"], "speed": 90},
            },
        ],
        transitions=[{"at_f": 15, "type": "whip"}],
    )
    plain = Compositor(t, no_assets)
    buffered = Compositor(t, no_assets, buffer_frames=3)
    for f in (0, 5, 5, 12, 29, 5):
        assert np.array_equal(plain.frame(f), buffered.frame(f))
    assert buffered.buffer_stats()["hits"] == 2  # the repeats of 5
    boxes: dict[str, tuple[int, int, int, int]] = {}
    buffered.frame(5, boxes)  # a hit still reports the layer boxes
    assert set(boxes) == {"sq", "grad"}


def test_release_idle_closes_only_idle_decoders() -> None:
    c = Compositor(tl([square()]), no_assets)
    idle, busy, fresh = FakeClip(), FakeClip(), FakeClip()
    c._videos["idle"] = comp_mod.VideoDecoder(idle, last_access=0.0)
    busy_decoder = c._videos["busy"] = comp_mod.VideoDecoder(busy, last_access=0.0, in_use=1)
    c._videos["fresh"] = comp_mod.VideoDecoder(fresh, last_access=95.0)
    assert c.release_idle(now=100.0, max_idle_s=30.0) == 1
    assert (idle.closed, busy.closed, fresh.closed) == (1, 0, 0)
    assert set(c._videos) == {"busy", "fresh"}
    # A decoder in use is kept, and one used exactly max_idle_s ago is not idle yet.
    assert c.release_idle(now=125.0, max_idle_s=30.0) == 0
    busy_decoder.in_use = 0
    assert c.release_idle(now=125.0, max_idle_s=30.0) == 1
    assert c.release_idle(now=125.1, max_idle_s=30.0) == 1
    assert c.release_idle() == 0  # nothing left; the default clock is used
    with pytest.raises(ValueError):
        c.release_idle(max_idle_s=-1)


def test_frame_releases_idle_decoders_at_most_once_per_second() -> None:
    c = Compositor(tl([square()]), no_assets)
    clip = FakeClip()
    c._videos["stale"] = comp_mod.VideoDecoder(clip, last_access=time.monotonic() - 100)
    c._last_idle_release = time.monotonic()  # a release just happened: throttled
    c.frame(0)
    assert clip.closed == 0
    c._last_idle_release = -math.inf
    c.frame(1)
    assert clip.closed == 1 and "stale" not in c._videos


def test_close_releases_decoders_and_drops_the_buffer() -> None:
    c = Compositor(tl([square()]), no_assets, buffer_frames=2)
    clip = FakeClip()
    c._videos["v"] = comp_mod.VideoDecoder(clip, last_access=0.0)
    c.frame(0)
    assert c.buffer_stats()["misses"] == 1
    c.close()
    assert clip.closed == 1 and c._videos == {} and c._buffer == {}
    assert c.buffer_stats()["misses"] == 1  # counters survive the drop
    c.close()  # idempotent


# --------------------------------------------------------------------------------- blend modes

BASE_RGB = (100, 150, 200)
TOP_RGB = (50, 200, 120)


def solid(color: tuple[int, ...], size: tuple[int, int] = (8, 8), mode: str = "RGB") -> Image.Image:
    return Image.new(mode, size, color)


def mode_rgb(mode: str) -> np.ndarray:
    """The documented per-channel formula of each blend mode, on the two solid colours."""
    b = np.array(BASE_RGB, np.float32)
    s = np.array(TOP_RGB, np.float32)
    match mode:
        case "normal":
            return s
        case "multiply":
            return b * s / 255
        case "screen":
            return 255 - (255 - b) * (255 - s) / 255
        case "overlay":
            return np.where(b <= 127.5, 2 * b * s / 255, 255 - 2 * (255 - b) * (255 - s) / 255)
        case "add":
            return np.minimum(255, b + s)
        case "subtract":
            return np.maximum(0, b - s)
        case "difference":
            return np.abs(b - s)
        case "darken":
            return np.minimum(b, s)
        case _:  # lighten
            return np.maximum(b, s)


def test_blend_mode_names_match_the_schema_literal() -> None:
    assert set(get_args(BlendMode)) == set(BLEND_MODES)


@pytest.mark.parametrize("mode", list(BLEND_MODES))
def test_every_blend_mode_does_its_math_on_solid_colours(mode: str) -> None:
    out = blend_images(solid(BASE_RGB), solid(TOP_RGB), mode)
    assert out.size == (8, 8) and out.mode == "RGB"
    assert np.allclose(np.asarray(out, np.float32), np.broadcast_to(mode_rgb(mode), (8, 8, 3)), atol=1.0)


@pytest.mark.parametrize("mode", list(BLEND_MODES))
def test_blend_opacity_mixes_with_the_base(mode: str) -> None:
    out = np.asarray(blend_images(solid(BASE_RGB), solid(TOP_RGB), mode, opacity=0.25), np.float32)
    expected = np.array(BASE_RGB, np.float32) * 0.75 + mode_rgb(mode) * 0.25
    assert np.allclose(out, expected[None, None, :], atol=1.0)


def test_blend_opacity_extremes_are_the_base_and_the_full_blend() -> None:
    base, top = solid(BASE_RGB), solid(TOP_RGB)
    assert np.array_equal(np.asarray(blend_images(base, top, "multiply", 0.0)), np.asarray(base))
    assert np.array_equal(
        np.asarray(blend_images(base, top, "multiply", 1.0)), np.asarray(blend_images(base, top, "multiply"))
    )


def test_transparent_top_mixes_by_its_alpha() -> None:
    half = solid((*TOP_RGB, 128), mode="RGBA")
    out = np.asarray(blend_images(solid(BASE_RGB), half, "multiply"), np.float32)
    expected = np.array(BASE_RGB, np.float32) * (1 - 128 / 255) + mode_rgb("multiply") * 128 / 255
    assert np.allclose(out, expected[None, None, :], atol=1.0)
    clear = solid((*TOP_RGB, 0), mode="RGBA")
    assert np.array_equal(np.asarray(blend_images(solid(BASE_RGB), clear, "screen")), np.asarray(solid(BASE_RGB)))


def test_size_mismatch_resizes_the_top_with_lanczos() -> None:
    out = blend_images(solid(BASE_RGB, (8, 8)), solid(TOP_RGB, (4, 4)), "multiply")
    assert out.size == (8, 8)
    assert np.allclose(np.asarray(out, np.float32), np.broadcast_to(mode_rgb("multiply"), (8, 8, 3)), atol=2.0)


def test_invalid_blend_mode_and_opacity_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown blend mode"):
        blend_images(solid(BASE_RGB), solid(TOP_RGB), "hologram")
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="opacity"):
            blend_images(solid(BASE_RGB), solid(TOP_RGB), "normal", bad)
        with pytest.raises(ValueError, match="opacity"):
            apply_blend(solid(BASE_RGB, mode="RGBA"), solid(TOP_RGB, mode="RGBA"), "normal", bad)


def test_apply_blend_normal_is_the_plain_alpha_composite() -> None:
    canvas = solid((10, 20, 30, 200), mode="RGBA")
    layer = solid((200, 100, 50, 128), mode="RGBA")
    expected = canvas.copy()
    expected.alpha_composite(layer)
    assert np.array_equal(np.asarray(apply_blend(canvas, layer, "normal", 1.0)), np.asarray(expected))


def test_apply_blend_normal_opacity_scales_the_layer_alpha() -> None:
    canvas = solid((10, 20, 30, 255), mode="RGBA")
    layer = solid((200, 100, 50, 255), mode="RGBA")
    out = np.asarray(apply_blend(canvas, layer, "normal", 0.5), np.float32)[0, 0]
    assert np.allclose(out[:3], (np.array((10, 20, 30)) + np.array((200, 100, 50))) / 2, atol=1.0)
    assert out[3] == 255


def test_apply_blend_keeps_the_canvas_alpha() -> None:
    canvas = solid((10, 20, 30, 111), mode="RGBA")
    out = np.asarray(apply_blend(canvas, solid((200, 100, 50, 255), mode="RGBA"), "screen", 1.0))
    assert out[0, 0, 3] == 111


def test_layer_blend_mode_reaches_the_compositor() -> None:
    under = {"id": "under", "start_f": 0, "end_f": 30, "source": {"kind": "color", "color": "#336699"}}
    over = {
        "id": "over",
        "start_f": 0,
        "end_f": 30,
        "blend": "multiply",
        "source": {"kind": "color", "color": "#ff8000"},
    }
    frame = Compositor(tl([under, over]), no_assets).frame(0)
    expected = np.array([0x33, 0x66, 0x99], np.float32) * np.array([0xFF, 0x80, 0x00], np.float32) / 255
    assert np.allclose(frame[H // 2, W // 2].astype(np.float32), expected, atol=1.5)


def test_default_blend_matches_an_explicit_normal_layer() -> None:
    plain = Compositor(tl([square()]), no_assets).frame(0)
    explicit = Compositor(tl([square(blend="normal")]), no_assets).frame(0)
    assert np.array_equal(plain, explicit)


def test_normal_opaque_layer_keeps_the_plain_composite(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a normal fully opaque layer must keep the plain alpha composite")

    monkeypatch.setattr(comp_mod, "apply_blend", boom)
    assert Compositor(tl([square()]), no_assets).frame(0).any()


def test_reduced_opacity_routes_through_apply_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, float]] = []
    real = comp_mod.apply_blend

    def spy(canvas: Image.Image, layer: Image.Image, mode: BlendMode, opacity: float) -> Image.Image:
        seen.append((mode, opacity))
        return real(canvas, layer, mode, opacity)

    monkeypatch.setattr(comp_mod, "apply_blend", spy)
    assert Compositor(tl([square(transform={"opacity": 0.5})]), no_assets).frame(0).any()
    assert seen == [("normal", 1.0)]  # the opacity lives in the layer alpha, not in the blend call
