"""The compositor: sources, exact placement, motions, idles, blend modes, captions."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest

from vicp.core.media import compositor as comp_mod
from vicp.core.media.compositor import Compositor, State, apply_idle, apply_motion, interpolate
from vicp.core.schemas import IdleType, MotionType, Timeline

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


def test_loop_f_repeats_keyframes_and_animation() -> None:
    layer = square(
        transform={"x": 0.25, "y": 0.5},
        keyframes=[{"f": 9, "x": 0.75, "ease": "linear"}],
        loop_f=10,
        animation={"kind": "fade_in", "ease": "linear"},
    )
    t = tl([layer], duration_f=30)
    c = Compositor(t, no_assets)
    first, repeat = c.state(t.layers[0], 4), c.state(t.layers[0], 14)
    assert first.x == pytest.approx(repeat.x)
    assert first.opacity == pytest.approx(repeat.opacity)
    assert c.state(t.layers[0], 0).opacity == pytest.approx(0.0)
    # The animation completes inside the loop span (last loop frame is fully opaque)...
    assert c.state(t.layers[0], 9).opacity == pytest.approx(1.0)
    # ...and restarts with the loop.
    assert c.state(t.layers[0], 10).opacity == pytest.approx(0.0)
    # Without loop_f the track keeps advancing.
    plain = tl([square(keyframes=[{"f": 9, "x": 0.75, "ease": "linear"}])], duration_f=30)
    assert Compositor(plain, no_assets).state(plain.layers[0], 14).x == pytest.approx(0.75 * plain.width)


def test_visualizer_modes_blank_past_audio_and_silent(media: dict[str, Path], tmp_path: Path) -> None:
    def layer(mode: str, asset: str = "tone") -> dict[str, Any]:
        return {
            "id": "viz",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "visualizer", "asset": asset, "mode": mode, "bars": 8},
        }

    for mode in ("bars", "spectrum", "wave"):
        c = Compositor(tl([layer(mode)]), lambda _r: media["tone"])
        assert c.frame(10).any() and c.frame(20).any()  # second call reuses decoded samples
    long_layer = tl([{**layer("bars"), "end_f": 300}], duration_f=300)
    assert not Compositor(long_layer, lambda _r: media["tone"]).frame(150).any()  # past the audio
    silent_path = tmp_path / "silent.wav"
    with wave.open(str(silent_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(b"\x00\x00" * 8000)
    silent = Compositor(tl([layer("bars", "silent.wav")]), lambda _r: silent_path)
    assert silent.frame(10).shape == (180, 320, 3)  # all-zero samples: the peak guard avoids division by zero


def test_compound_source_must_be_expanded_before_render() -> None:
    t = tl([{"id": "c", "start_f": 0, "end_f": 30, "source": {"kind": "compound", "timeline": "inner"}}])
    with pytest.raises(ValueError, match="not expanded"):
        Compositor(t, no_assets).frame(0)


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
    shapes = [
        "rect",
        "rounded",
        "circle",
        "ellipse",
        "triangle",
        "star",
        "arrow",
        "line",
        "ring",
        "brace",
        "arc",
        "polygon",
        "grid",
        "cross",
        "annulus",
        "sector",
        "polar_grid",
        "elbow",
        "polygram",
        "double_arrow",
    ]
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


def test_math_source_renders_expression(media: dict[str, Path]) -> None:
    layer = {
        "id": "eq",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "math", "expression": r"\alpha^2", "color": "#ff0000", "size": 0.1},
    }
    c = Compositor(tl([layer]), lambda _r: None)
    frame = c.frame(5)
    assert frame.any()  # expression produced ink
    assert c.frame(5).shape == (180, 320, 3)


def test_pixel_fx_source_renders_all_effects() -> None:
    for effect in ("fire", "rain", "snow", "sparkles", "explosion"):
        layer = {"id": "fx", "start_f": 0, "end_f": 10, "source": {"kind": "pixel_fx", "effect": effect, "seed": 1}}
        c = Compositor(tl([layer]), lambda _r: None)
        assert c.frame(3).shape == (180, 320, 3)
    from vicp.core.pixel_fx import render_effect

    # unknown effect raises
    with pytest.raises(ValueError, match="unknown pixel effect"):
        render_effect("nope", 0.1, 4, 4)  # type: ignore[arg-type]
    from vicp.core.pixel_fx import render_effect

    assert render_effect("sparkles", 0.0, 4, 4).size == (4, 4)
    assert render_effect("explosion", 0.0, 4, 4).size == (4, 4)
    # hit the explosion out-of-bounds branch by using a tiny grid with progress>0
    for seed in range(20):
        render_effect("explosion", 0.5, 3, 3, seed)
    # hit sparkles x==0 left-neighbor skip
    for seed in range(200):
        render_effect("sparkles", 0.1, 2, 2, seed)


def _shader_layer(**source: Any) -> dict[str, Any]:
    return {"id": "shader", "start_f": 0, "end_f": 30, "source": {"kind": "shader", **source}}


def test_shader_source_falls_back_to_flat_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", "pillow")
    layer = _shader_layer(sksl="half4 main(float2 c) { return half4(1); }", color="#112233")
    frame = Compositor(tl([layer]), no_assets).frame(3)
    assert tuple(frame[0, 0]) == (0x11, 0x22, 0x33)


def test_shader_source_renders_via_skia_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.media.skia_canvas import skia_available

    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", "skia")
    layer = _shader_layer(
        sksl=(
            "uniform float amount; uniform float clock;\n"
            "half4 main(float2 c) { return half4(amount, clock, 0.0, 1.0); }"
        ),
        uniforms=[0.5],
        animate=True,
    )
    c = Compositor(tl([layer]), no_assets)
    frame = c.frame(3)  # t = 0.1s
    if skia_available():
        assert frame[0, 0, 0] == pytest.approx(128, abs=2)
        assert frame[0, 0, 1] == pytest.approx(26, abs=3)
        # animate=False passes the declared uniforms unchanged.
        c2 = Compositor(
            tl(
                [
                    _shader_layer(
                        sksl="uniform float amount; half4 main(float2 c) { return half4(amount, 0, 0, 1); }",
                        uniforms=[0.25],
                        animate=False,
                    )
                ]
            ),
            no_assets,
        )
        assert c2.frame(3)[0, 0, 0] == pytest.approx(64, abs=2)
    else:  # skia unavailable: flat fallback keeps rendering
        assert tuple(frame[0, 0]) == (0x10, 0x10, 0x18)


def test_shader_source_bad_shader_falls_back_and_disables_skia(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.media.skia_canvas import skia_available

    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", "skia")
    layer = _shader_layer(sksl="not valid sksl", color="#445566")
    c = Compositor(tl([layer]), no_assets)
    assert tuple(c.frame(2)[0, 0]) == (0x44, 0x55, 0x66)
    if skia_available():
        assert c.backend == "pillow" and c._skia is None


def test_number_source_animates_and_caches() -> None:
    layer = {
        "id": "n",
        "start_f": 0,
        "end_f": 31,
        "source": {"kind": "number", "start": 0, "end": 100, "decimals": 0, "prefix": "$", "suffix": "k"},
    }
    c = Compositor(tl([layer], duration_f=31), no_assets)
    first = c.source(c.tl.layers[0], 0)
    last = c.source(c.tl.layers[0], 30)
    assert first.width < last.width  # "$0k" is narrower than "$100k"
    # Frames sharing a formatted value share the cached image object (slow ramp:
    # consecutive frames still round to the same integer).
    slow = {
        "id": "n",
        "start_f": 0,
        "end_f": 31,
        "source": {"kind": "number", "start": 0, "end": 2, "decimals": 0},
    }
    c2 = Compositor(tl([slow], duration_f=31), no_assets)
    assert c2.source(c2.tl.layers[0], 1) is c2.source(c2.tl.layers[0], 2)


def test_number_source_decimals_and_bounds() -> None:
    from pydantic import ValidationError

    from vicp.core.schemas import NumberSource

    src = NumberSource(start=-1.5, end=1.5, decimals=2, prefix="v=", suffix="V")
    assert src.decimals == 2 and src.prefix == "v=" and src.suffix == "V"
    with pytest.raises(ValidationError):
        NumberSource(decimals=7)
    with pytest.raises(ValidationError):
        NumberSource(size=0)


def test_number_source_eases_the_value() -> None:
    from vicp.core.media.text import find_font, render_text
    from vicp.core.schemas import TextSource

    layer = {
        "id": "n",
        "start_f": 0,
        "end_f": 11,
        "source": {"kind": "number", "start": 0, "end": 100, "ease": "inQuad"},
    }
    t = tl([layer])
    c = Compositor(t, no_assets)
    img = c.source(t.layers[0], 5)  # u = 0.5 -> inQuad -> 0.25 -> "25"
    expected = render_text(TextSource(text="25", size=0.1), c.w, c.h, find_font("25"))
    assert img.tobytes() == expected.tobytes()


def test_plot_source_tracker_redraws() -> None:
    from vicp.core.plot import render_plot
    from vicp.core.schemas import PlotSource

    layer = {
        "id": "p",
        "start_f": 0,
        "end_f": 11,
        "source": {"kind": "plot", "expression": "sin(x) * t", "y_range": [-2, 2], "t_start": 0, "t_end": 2},
    }
    t = tl([layer])
    c = Compositor(t, no_assets)
    spec = PlotSource(expression="sin(x) * t", y_range=(-2.0, 2.0), t_start=0.0, t_end=2.0)
    assert c.source(t.layers[0], 0).tobytes() == render_plot(spec, c.w, c.h, 0.0).tobytes()
    assert c.source(t.layers[0], 5).tobytes() == render_plot(spec, c.w, c.h, 1.0).tobytes()  # midway: t = 1
    assert c.source(t.layers[0], 10).tobytes() == render_plot(spec, c.w, c.h, 2.0).tobytes()  # last frame: t_end


def test_perspective_depth_reorders_painting() -> None:
    red = {
        "id": "red",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "color", "color": "#ff0000"},
        "effects": [{"name": "perspective", "params": {"depth": -1, "depth_swing": 2}}],
    }
    blue = {
        "id": "blue",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "color", "color": "#0000ff"},
        "effects": [{"name": "perspective", "params": {"depth": 0}}],
    }
    c = Compositor(tl([red, blue]), no_assets)
    first = c.frame(0)
    last = c.frame(29)
    # u=0: red depth -1 < blue 0, so blue paints on top; u=1: red reaches +1 and crosses over.
    assert first[H // 2, W // 2][2] > 200 and first[H // 2, W // 2][0] == 0
    assert last[H // 2, W // 2][0] > 200 and last[H // 2, W // 2][2] == 0


def test_shared_frame_vanishing_point_cards() -> None:
    def card(layer_id: str, color: str, x: float) -> dict[str, Any]:
        return {
            "id": layer_id,
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "color", "color": color},
            "transform": {"x": x, "y": 0.5, "width": 0.3, "height": 0.5},
            "effects": [{"name": "perspective", "params": {"rotate_y": 30, "frame_vp": True}}],
        }

    frame = Compositor(tl([card("l", "#ff0000", 0.35), card("r", "#0000ff", 0.65)]), no_assets).frame(0)
    # Each card's centre projects to itself at tz=0, so both centres keep their colour.
    assert frame[H // 2, int(0.35 * W)][0] > 200 and frame[H // 2, int(0.35 * W)][2] < 60
    assert frame[H // 2, int(0.65 * W)][2] > 200 and frame[H // 2, int(0.65 * W)][0] < 60


def test_shared_frame_vp_flat_and_past_viewer_fallback() -> None:
    def card(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "c",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "color", "color": "#ff0000"},
            "effects": [{"name": "perspective", "params": params}],
        }

    flat = Compositor(tl([card({"frame_vp": True})]), no_assets).frame(0)
    assert flat[H // 2, W // 2][0] > 200  # no tilt: identity warp, still painted
    past = Compositor(tl([card({"rotate_y": 80, "focal": 0.3, "frame_vp": True})]), no_assets).frame(0)
    assert past[H // 2, W // 2][0] > 200  # past the viewer: flat fallback placement


def test_shared_frame_vp_early_outs_and_other_effects() -> None:
    def card(extra: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "c",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "color", "color": "#ff0000"},
            "effects": [{"name": "perspective", "params": {"frame_vp": True}}],
            **extra,
        }

    invisible = Compositor(tl([card({"transform": {"opacity": 0}})]), no_assets).frame(0)
    assert not (invisible[..., 0] > 200).any()  # opacity 0: shared path returns before painting
    tiny = Compositor(tl([card({"transform": {"scale": 0}})]), no_assets).frame(0)
    assert not (tiny[..., 0] > 200).any()  # sub-pixel scale: nothing to paint
    offscreen = Compositor(tl([card({"transform": {"x": -2.0, "y": 0.5}})]), no_assets).frame(0)
    assert not (offscreen[..., 0] > 200).any()  # quad entirely off-canvas

    mixed = card({})
    mixed["effects"] = [
        {"name": "perspective", "params": {"frame_vp": True}},
        {"name": "invert", "params": {}},
    ]
    inverted = Compositor(tl([mixed]), no_assets).frame(0)
    # The non-perspective effect still runs on the raster before the shared warp.
    assert inverted[H // 2, W // 2][1] > 200 and inverted[H // 2, W // 2][0] < 60


def test_shared_frame_vp_depth_test_intersecting_planes() -> None:
    def card(layer_id: str, color: str, yaw: float, z: int) -> dict[str, Any]:
        return {
            "id": layer_id,
            "z": z,
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "color", "color": color},
            "transform": {"x": 0.5, "y": 0.5, "width": 0.6, "height": 0.6},
            "effects": [{"name": "perspective", "params": {"rotate_y": yaw, "frame_vp": True, "depth_test": True}}],
        }

    # Red (yaw +45) is nearer on the right half, blue (yaw -45, painted later)
    # is nearer on the left: per-pixel depth, not paint order, decides each side.
    frame = Compositor(tl([card("red", "#ff0000", 45, 0), card("blue", "#0000ff", -45, 1)]), no_assets).frame(0)
    left = frame[H // 2, int(0.35 * W)]
    right = frame[H // 2, int(0.65 * W)]
    assert left[2] > 200 and left[0] < 60, left
    assert right[0] > 200 and right[2] < 60, right


def test_shared_frame_vp_depth_test_without_frame_buffer() -> None:
    layer = {
        "id": "c",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "color", "color": "#ff0000"},
        "effects": [{"name": "perspective", "params": {"frame_vp": True, "depth_test": True}}],
    }
    from PIL import Image

    timeline = tl([layer])
    compositor = Compositor(timeline, no_assets)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    compositor.draw_layer(canvas, timeline.layers[0], 0)  # no frame(): buffer is None
    assert np.asarray(canvas)[H // 2, W // 2][0] > 200


def test_vector_path_shared_vp_and_fallbacks() -> None:
    def path_layer(params: dict[str, Any], **extra: Any) -> dict[str, Any]:
        return {
            "id": "tri",
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "path", "d": "M0 0L100 0L50 100Z", "color": "#ff0000", "fill": True},
            "effects": [{"name": "perspective", "params": params}],
            **extra,
        }

    tilted = Compositor(tl([path_layer({"rotate_y": 45, "frame_vp": True})]), no_assets).frame(0)
    assert tilted[80, W // 2][0] > 200 and tilted[80, W // 2][1] < 60  # filled triangle interior, projected
    assert tilted[5, 5][0] < 60  # outside the quad stays background

    past = Compositor(tl([path_layer({"rotate_y": 80, "focal": 0.3, "frame_vp": True})]), no_assets).frame(0)
    assert past[80, W // 2][0] > 200  # past the viewer: raster fallback still paints

    revealing = path_layer({"rotate_y": 45, "frame_vp": True})
    revealing["animation"] = {"kind": "write"}
    drawn = Compositor(tl([revealing]), no_assets).frame(0)
    assert drawn[80, W // 2][0] < 100  # reveal in progress: vector path refuses, raster reveals ~nothing yet

    screened = Compositor(tl([path_layer({"rotate_y": 45, "frame_vp": True}, blend="screen")]), no_assets).frame(0)
    assert screened[80, W // 2][0] > 200  # non-normal blend: raster fallback paints

    inverted_layer = path_layer({"rotate_y": 45, "frame_vp": True})
    inverted_layer["effects"] = [
        {"name": "perspective", "params": {"rotate_y": 45, "frame_vp": True}},
        {"name": "invert", "params": {}},
    ]
    inverted = Compositor(tl([inverted_layer]), no_assets).frame(0)
    assert inverted[80, W // 2][1] > 200 and inverted[80, W // 2][0] < 60  # other effects force raster

    tiny = path_layer({"rotate_y": 45, "frame_vp": True}, transform={"scale": 0})
    assert not (Compositor(tl([tiny]), no_assets).frame(0)[..., 0] > 200).any()  # sub-pixel: vector path declines

    open_layer = path_layer({"frame_vp": True})
    open_layer["source"] = {"kind": "path", "d": "M0 0L100 0L50 100", "color": "#ff0000"}
    stroked = Compositor(tl([open_layer]), no_assets).frame(0)
    assert stroked[45, W // 2][0] > 200  # unfilled open path: stroke only, along the top edge


def test_shared_frame_vp_group_rigid_rotation() -> None:
    def card(layer_id: str, color: str, x: float) -> dict[str, Any]:
        return {
            "id": layer_id,
            "start_f": 0,
            "end_f": 30,
            "source": {"kind": "color", "color": color},
            "transform": {"x": x, "y": 0.5, "width": 0.3, "height": 0.5},
            "group_center": [0.5, 0.5],
            "effects": [{"name": "perspective", "params": {"rotate_y": 60, "frame_vp": True}}],
        }

    frame = Compositor(tl([card("l", "#ff0000", 0.35), card("r", "#0000ff", 0.65)]), no_assets).frame(0)
    # Parent yaw 60 about the group centre swings each card's centre toward it:
    # left card centre lands near x=140 (not its flat 112), right near x=180.
    assert frame[H // 2, 140][0] > 200 and frame[H // 2, 140][2] < 60
    assert frame[H // 2, 180][2] > 200 and frame[H // 2, 180][0] < 60
    assert frame[H // 2, 112][0] < 60  # the unrotated centre is vacated


def test_nested_frame_vp_groups_render_expanded() -> None:
    from vicp.core.media.fx import _group_world, _project_world
    from vicp.core.precompose import expand_compound

    leaf = tl(
        [
            {
                "id": "leaf",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "color", "color": "#ff0000"},
                "transform": {"x": 0.35, "y": 0.5, "width": 0.3, "height": 0.5},
            }
        ]
    )
    middle = tl(
        [
            {
                "id": "m",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "leaf"},
                "effects": [{"name": "perspective", "params": {"rotate_y": 60, "frame_vp": True}}],
            }
        ]
    )
    outer = tl(
        [
            {
                "id": "o",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "middle"},
                "effects": [{"name": "perspective", "params": {"rotate_x": 60, "frame_vp": True}}],
            }
        ]
    )
    catalogs = {"leaf": leaf, "middle": middle}
    expanded = expand_compound(outer, lambda name: catalogs[name])
    child = expanded.layers[0]
    assert child.group_stack == [(0.5, 0.5), (0.5, 0.5)]
    frame = Compositor(expanded, no_assets).frame(0)
    # Expected centre: leaf centre (112, 90) rotated by inner yaw 60 about (160, 90),
    # then by outer pitch 60 about (160, 90), projected about the VP (160, 90).
    world = _group_world(
        (112.0, 90.0),
        [(0.0, 0.0)],
        90.0,
        [((160.0, 90.0), (0.0, 60.0)), ((160.0, 90.0), (60.0, 0.0))],
        (0.0, 0.0),
        2.0,
        (160.0, 90.0),
        0.0,
    )
    assert world is not None
    ((sx, sy),) = _project_world(world, 2.0, (160.0, 90.0), 90.0)
    assert frame[round(sy), round(sx)][0] > 200 and frame[round(sy), round(sx)][2] < 60


def test_box_prim_in_nested_tilted_group_rerenders() -> None:
    from vicp.core.media.fx import _group_world, _project_world
    from vicp.core.precompose import expand_compound

    leaf = tl(
        [
            {
                "id": "box",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "box3d", "color": "#ff0000"},
                "transform": {"x": 0.35, "y": 0.5, "width": 0.3, "height": 0.5},
            }
        ]
    )
    middle = tl(
        [
            {
                "id": "m",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "leaf"},
                "effects": [{"name": "perspective", "params": {"rotate_y": 60, "frame_vp": True}}],
            }
        ]
    )
    outer = tl(
        [
            {
                "id": "o",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "middle"},
                "effects": [{"name": "perspective", "params": {"rotate_x": 60, "frame_vp": True}}],
            }
        ]
    )
    catalogs = {"leaf": leaf, "middle": middle}
    expanded = expand_compound(outer, lambda name: catalogs[name])
    frame = Compositor(expanded, no_assets).frame(0)
    # Expected centre: leaf centre (112, 90) through inner yaw 60 then outer pitch 60
    # about the shared centre (160, 90), projected about the VP (160, 90).
    world = _group_world(
        (112.0, 90.0),
        [(0.0, 0.0)],
        90.0,
        [((160.0, 90.0), (0.0, 60.0)), ((160.0, 90.0), (60.0, 0.0))],
        (0.0, 0.0),
        2.0,
        (160.0, 90.0),
        0.0,
    )
    assert world is not None
    ((sx, sy),) = _project_world(world, 2.0, (160.0, 90.0), 90.0)
    assert frame[round(sy), round(sx)][0] > 200 and frame[round(sy), round(sx)][2] < 80
    assert frame[H // 2, 112][0] < 100  # the unrotated centre is vacated by the rigid group turn


def test_sphere_and_cylinder_prims_in_tilted_group_rerender() -> None:
    from vicp.core.precompose import expand_compound

    leaf = tl(
        [
            {
                "id": "sphere",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "sphere3d", "color": "#00ff00"},
                "transform": {"x": 0.3, "y": 0.5, "width": 0.3, "height": 0.4},
                "effects": [{"name": "grayscale", "params": {}}],  # non-perspective fx re-applied to the re-render
            },
            {
                "id": "cyl",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "cylinder3d", "color": "#0000ff"},
                "transform": {"x": 0.7, "y": 0.5, "width": 0.3, "height": 0.4},
            },
        ]
    )
    outer = tl(
        [
            {
                "id": "o",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "leaf"},
                "effects": [{"name": "perspective", "params": {"rotate_y": 50, "frame_vp": True}}],
            }
        ]
    )
    frame = np.asarray(Compositor(expand_compound(outer, lambda name: leaf), no_assets).frame(0))
    grey = (frame[..., 0] == frame[..., 1]) & (frame[..., 1] == frame[..., 2]) & (frame[..., 0] > 60)
    assert (grey & (np.arange(W) < W // 2)).any()  # sphere: grayscale made it neutral
    assert ((frame[..., 2] > 100) & (frame[..., 0] < 100)).any()  # cylinder keeps its blue shades


def test_prim_group_past_viewer_falls_back_to_flat_warp() -> None:
    from vicp.core.precompose import expand_compound

    leaf = tl(
        [
            {
                "id": "box",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "box3d", "color": "#ff0000"},
                "transform": {"x": 0.35, "y": 0.5, "width": 0.3, "height": 0.5},
            }
        ]
    )
    outer = tl(
        [
            {
                "id": "o",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "leaf"},
                # A centre far behind the viewer: _group_world refuses it and the
                # compositor must fall back to the ordinary raster warp, not drop the layer.
                "effects": [{"name": "perspective", "params": {"rotate_y": 30, "depth": -5, "frame_vp": True}}],
            }
        ]
    )
    frame = np.asarray(Compositor(expand_compound(outer, lambda name: leaf), no_assets).frame(0))
    assert (frame[..., 0] > 60).any()


def test_time_varying_cache_is_bounded_and_reused() -> None:
    layer = {"id": "fx", "start_f": 0, "end_f": 60, "source": {"kind": "pixel_fx", "effect": "fire", "seed": 1}}
    c = Compositor(tl([layer], duration_f=60), no_assets)
    first = c.source(c.tl.layers[0], 0)
    for f in range(60):
        c.source(c.tl.layers[0], f)
    assert len(c._time_cache) <= 16  # bounded, not one entry per frame
    assert c.source(c.tl.layers[0], 59) is c._time_cache[("fire", 1, 59)]
    assert first is not None


def test_base_scale_is_memoised_per_layer() -> None:
    t = tl([square(transform={"x": 0.5, "y": 0.5, "width": 0.5})])
    c = Compositor(t, no_assets)
    layer = t.layers[0]
    assert c.base_scale(layer, 32, 18) == c.base_scale(layer, 32, 18)
    assert len(c._base_scales) == 1


def test_gradient_grid_is_cached_per_size() -> None:
    animated = {
        "id": "g",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "gradient", "colors": ["#000000", "#ffffff"], "speed": 45},
    }
    c = Compositor(tl([animated]), no_assets)
    first = c.source(c.tl.layers[0], 0)
    second = c.source(c.tl.layers[0], 10)
    assert len(c._gradient_grids) == 1  # grid reused across frames
    assert first.size == second.size and first.tobytes() != second.tobytes()


def _camera_tl(**camera: Any) -> Any:
    from vicp.core.schemas import Timeline

    return Timeline.model_validate(
        {
            "width": 320,
            "height": 180,
            "duration_f": 30,
            "background": "#000000",
            "camera": camera or None,
            "layers": [
                {
                    "id": "s",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "shape", "shape": "rect", "width": 0.05, "height": 0.05, "color": "#ffffff"},
                }
            ],
        }
    )


def _white_area(frame: np.ndarray) -> int:
    return int((frame[..., 0] > 128).sum())


def test_camera_zoom_enlarges_content() -> None:
    plain = Compositor(_camera_tl(), no_assets).frame(5)
    zoomed = Compositor(_camera_tl(zoom=2.0), no_assets).frame(5)
    assert _white_area(zoomed) > 3 * _white_area(plain)


def test_camera_pan_moves_content() -> None:
    centred = centroid(Compositor(_camera_tl(), no_assets).frame(5))[0]
    panned = centroid(Compositor(_camera_tl(zoom=2.0, x=0.3), no_assets).frame(5))[0]
    assert panned > centred  # the window moved left, so content shifts right


def test_camera_keyframes_interpolate() -> None:
    t = _camera_tl(keyframes=[{"f": 10, "zoom": 3.0, "x": 0.2, "ease": "linear"}])
    c = Compositor(t, no_assets)
    assert c.camera_at(0) == (0.5, 0.5, 1.0)
    x, y, zoom = c.camera_at(5)
    assert zoom == pytest.approx(2.0)
    assert x == pytest.approx(0.35)
    assert y == pytest.approx(0.5)
    assert c.camera_at(10) == (0.2, 0.5, 3.0)


def test_camera_none_is_identity() -> None:
    t = _camera_tl()
    c = Compositor(t, no_assets)
    frame = c.frame(5)
    assert c.camera_at(5) == (0.5, 0.5, 1.0)
    assert np.array_equal(c._apply_camera(frame, 5), frame)
    # An explicit default camera is also an identity (fast path, no crop).
    default_cam = Compositor(_camera_tl(zoom=1.0, x=0.5, y=0.5), no_assets)
    assert default_cam.tl.camera is not None
    assert np.array_equal(default_cam._apply_camera(frame, 5), frame)


def test_camera_validates() -> None:
    from pydantic import ValidationError

    from vicp.core.schemas import Camera

    with pytest.raises(ValidationError):
        Camera(zoom=0)
    with pytest.raises(ValidationError):
        Camera(x=1.5)
    cam = Camera(keyframes=[{"f": 10, "zoom": 2.0}, {"f": 2, "zoom": 1.5}])
    assert [k.f for k in cam.keyframes] == [2, 10]  # sorted


@pytest.mark.parametrize(
    "shape",
    [
        "rect",
        "rounded",
        "circle",
        "ellipse",
        "triangle",
        "star",
        "arrow",
        "line",
        "ring",
        "brace",
        "arc",
        "polygon",
        "grid",
        "cross",
        "annulus",
        "sector",
        "polar_grid",
        "elbow",
        "polygram",
        "double_arrow",
    ],
)
def test_every_shape_supports_dashed_strokes(shape: str) -> None:
    layer = {
        "id": "d",
        "start_f": 0,
        "end_f": 10,
        "source": {"kind": "shape", "shape": shape, "width": 0.4, "height": 0.3, "dash": 0.05, "color": "#ffffff"},
    }
    frame = Compositor(tl([layer]), no_assets).frame(3)
    assert frame.shape == (180, 320, 3) and frame.any()


def test_annulus_degenerate_radii_render() -> None:
    # radius 0 and a 1px box used to invert the hole bbox and crash Pillow;
    # a large radius with an outline used to erase the outline itself.
    for extra in (
        {"radius": 0.0},
        {"width": 0.0001, "height": 0.0001},
        {"radius": 0.5, "outline": "#ff0000", "outline_width": 0.1},
    ):
        layer = {
            "id": "a",
            "start_f": 0,
            "end_f": 10,
            "source": {"kind": "shape", "shape": "annulus", "width": 0.4, "height": 0.3, **extra},
        }
        frame = Compositor(tl([layer]), no_assets).frame(0)
        assert frame.shape == (180, 320, 3)


def test_path_source_renders() -> None:
    layer = {
        "id": "p",
        "start_f": 0,
        "end_f": 10,
        "source": {"kind": "path", "d": "M 0 0 L 10 0 L 10 10 Z", "width": 0.4, "height": 0.4},
    }
    frame = Compositor(tl([layer]), no_assets).frame(0)
    assert frame.shape == (180, 320, 3) and frame.any()


def test_graph_source_renders() -> None:
    layer = {
        "id": "g",
        "start_f": 0,
        "end_f": 10,
        "source": {"kind": "graph", "nodes": ["a", "b"], "edges": [["a", "b"]], "directed": True},
    }
    frame = Compositor(tl([layer]), no_assets).frame(0)
    assert frame.shape == (180, 320, 3) and frame.any()


def test_animated_bar_chart_grows() -> None:
    layer = {
        "id": "c",
        "start_f": 0,
        "end_f": 30,
        "source": {"kind": "chart", "values": [10, 20], "from_values": [0, 5], "width": 0.5, "height": 0.4},
    }
    comp = Compositor(tl([layer]), no_assets)
    first, last = comp.frame(0), comp.frame(29)
    assert int(first.sum()) < int(last.sum())  # change_bar_values interpolates to the target


def test_stroke_shapes_honour_outline() -> None:
    # Stroke-only shapes must use the outline colour when one is set, like dashed mode.
    for shape in ("ring", "arc", "grid", "cross", "polyline", "elbow", "polygram", "double_arrow", "line"):
        source: dict[str, object] = {
            "kind": "shape",
            "shape": shape,
            "width": 0.4,
            "height": 0.3,
            "outline": "#ff0000",
        }
        if shape == "polyline":
            source["vertices"] = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
        layer = {"id": "o", "start_f": 0, "end_f": 10, "source": source}
        frame = Compositor(tl([layer]), no_assets).frame(0)
        # Thin strokes are downscaled from the supersampled image, so accept any
        # clearly red-dominant pixel rather than full-intensity red.
        red = (frame[..., 0] > 90) & (frame[..., 1] < 50) & (frame[..., 2] < 50)
        assert red.any(), shape


def test_polyline_renders() -> None:
    # Open, closed, and a two-point "closed" path (nothing to close) cover every branch.
    for vertices, closed in (
        ([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], False),
        ([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], True),
        ([[0.0, 0.0], [1.0, 1.0]], True),
    ):
        layer = {
            "id": "p",
            "start_f": 0,
            "end_f": 10,
            "source": {
                "kind": "shape",
                "shape": "polyline",
                "width": 0.4,
                "height": 0.3,
                "vertices": vertices,
                "closed": closed,
                "color": "#ffffff",
            },
        }
        frame = Compositor(tl([layer]), no_assets).frame(0)
        assert frame.shape == (180, 320, 3) and frame.any()


def test_dashed_ring_keeps_its_weight() -> None:
    # Dashed mode keeps each shape's own default stroke weight (a ring is thick).
    def frame(shape: str) -> object:
        layer = {
            "id": "d",
            "start_f": 0,
            "end_f": 10,
            "source": {"kind": "shape", "shape": shape, "width": 0.4, "height": 0.3, "dash": 0.05},
        }
        return Compositor(tl([layer]), no_assets).frame(0)

    ring, ellipse = frame("ring"), frame("ellipse")
    assert int(ring.sum()) > int(ellipse.sum())


def test_dash_validation() -> None:
    from pydantic import ValidationError

    from vicp.core.schemas import ShapeSource

    with pytest.raises(ValidationError):
        ShapeSource(shape="line", dash=0)
    with pytest.raises(ValidationError):
        ShapeSource(shape="line", dash=0.6)


def test_grouped_prim_keeps_its_own_orientation() -> None:
    from vicp.core.precompose import expand_compound

    def frame_for(box_yaw: float) -> np.ndarray:
        leaf = tl(
            [
                {
                    "id": "box",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "box3d", "color": "#ff0000", "rotate_y": box_yaw},
                    "transform": {"x": 0.5, "y": 0.5, "width": 0.3, "height": 0.5},
                }
            ]
        )
        outer = tl(
            [
                {
                    "id": "o",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "compound", "timeline": "leaf"},
                    "effects": [{"name": "perspective", "params": {"frame_vp": True}}],
                }
            ]
        )
        return np.asarray(Compositor(expand_compound(outer, lambda name: leaf), no_assets).frame(0))

    # A zero-angle group must not erase the primitive's own turn: a 60-degree box
    # has to look different from an unturned one.
    assert not np.array_equal(frame_for(60), frame_for(0))


def test_scene_in_tilted_group_rerenders_with_composed_camera() -> None:
    from vicp.core.precompose import expand_compound

    leaf = tl(
        [
            {
                "id": "scene",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "scene3d", "objects": [{"shape": {"kind": "box3d", "color": "#ff0000"}, "x": 0.5}]},
                "transform": {"x": 0.5, "y": 0.5, "width": 0.6, "height": 0.6},
            }
        ]
    )
    outer = tl(
        [
            {
                "id": "o",
                "start_f": 0,
                "end_f": 30,
                "source": {"kind": "compound", "timeline": "leaf"},
                "effects": [{"name": "perspective", "params": {"rotate_y": 40, "frame_vp": True}}],
            }
        ]
    )
    frame = np.asarray(Compositor(expand_compound(outer, lambda name: leaf), no_assets).frame(0))
    alpha = frame[..., 0].astype(float)
    _ys, xs = np.nonzero(alpha > 40)
    # The group's yaw orbits the scene camera: the right-offset box swings back
    # toward the axis (projection with camera yaw 40), not a flat-plane warp.
    assert xs.mean() < 200


def test_grouped_prim_with_roll_warp_fallback(tmp_path: Any) -> None:
    from vicp.core.media.box3d import render_box3d
    from vicp.core.precompose import expand_compound
    from vicp.core.schemas import Box3dSource

    shape = {"kind": "box3d", "color": "#ff0000", "rotate_y": 30}

    def build(source: dict[str, Any] | Any) -> Timeline:
        leaf = tl(
            [
                {
                    "id": "box",
                    "start_f": 0,
                    "end_f": 30,
                    "source": source,
                    "transform": {"x": 0.5, "y": 0.5, "width": 0.4, "height": 0.4},
                }
            ]
        )
        outer = tl(
            [
                {
                    "id": "m",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "compound", "timeline": "leaf"},
                    # Group pitch over the child's own yaw composes to a roll,
                    # which the primitive camera cannot express.
                    "effects": [{"name": "perspective", "params": {"rotate_x": 20, "frame_vp": True}}],
                }
            ]
        )
        return expand_compound(outer, lambda name: leaf)

    prim = Compositor(build(shape), no_assets).frame(0)
    image_path = tmp_path / "box.png"
    render_box3d(Box3dSource.model_validate(shape), 320, 180).save(image_path)
    equivalent = Compositor(build({"kind": "image", "asset": "box.png"}), lambda _ref: image_path).frame(0)
    # Falling back to the raster warp makes the primitive layer exactly the
    # equivalent image layer; a re-render with lossy Euler angles would differ.
    assert np.array_equal(prim, equivalent)


def test_scene3d_physics_animates_across_frames() -> None:
    t = tl(
        [
            {
                "id": "ball",
                "start_f": 0,
                "end_f": 30,
                "source": {
                    "kind": "scene3d",
                    "objects": [
                        {
                            "shape": {"kind": "sphere3d", "color": "#ff0000"},
                            "physics": {"height": 2.0, "floor_y": 1.0},
                        }
                    ],
                },
            }
        ]
    )
    c = Compositor(t, no_assets)
    # The scene cache is keyed by time for physics scenes, so frames differ.
    assert not np.array_equal(c.frame(0), c.frame(15))
