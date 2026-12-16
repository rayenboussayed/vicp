"""Easing, colours, registry, video effects, transitions, text and captions."""

from __future__ import annotations

from typing import get_args

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from tests.conftest import rgba
from vicp.core.media import captions, colors, easing, fx, text, transitions
from vicp.core.media.fx import EFFECTS, FxTime
from vicp.core.schemas import Ease, TextSource, Transition, Word

FT = FxTime(f=3, t=0.1, u=0.5)


@pytest.mark.parametrize("name", get_args(Ease))
def test_every_ease_starts_at_0_and_ends_at_1(name: str) -> None:
    assert easing.ease(name, -1) == pytest.approx(0, abs=1e-9)
    assert easing.ease(name, 2) == pytest.approx(1, abs=1e-9)
    assert np.isfinite([easing.ease(name, u / 20) for u in range(21)]).all()


def test_ease_shapes() -> None:
    assert easing.ease("outBack", 0.6) > 1  # overshoot
    assert easing.ease("step", 0.99) == 0
    assert [round(easing.EASES["outBounce"](u), 3) for u in (0.2, 0.5, 0.8, 0.95)] == [0.303, 0.766, 0.94, 0.985]


def test_colors() -> None:
    assert colors.rgba("#ff8000") == (255, 128, 0, 255) and colors.rgba("#00000080") == (0, 0, 0, 128)


def test_registry_hints_and_schema() -> None:
    with pytest.raises(ValueError, match="Did you mean blur"):
        EFFECTS.parse("blurr", {})
    with pytest.raises(ValueError, match=r"unknown effect 'zzzz'\.$"):
        EFFECTS.parse("zzzz", {})
    with pytest.raises(ValidationError):
        EFFECTS.parse("blur", {"radius": -1})
    described = {d["name"]: d for d in EFFECTS.describe()}
    assert described["blur"]["params"]["properties"]["radius"]["default"] == 4.0 and described["blur"]["doc"]


@pytest.mark.parametrize("name", sorted(EFFECTS.entries))
def test_every_effect_returns_rgba_uint8(name: str) -> None:
    entry, params = EFFECTS.parse(name, {})
    out = entry.fn(rgba(), params, FT)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 4


def test_wave_effect_shifts_rows() -> None:
    import numpy as np

    stripes = np.zeros((40, 120, 4), np.uint8)
    stripes[:, :60] = (255, 0, 0, 255)  # left half red
    entry = EFFECTS.entries["wave"]
    out = entry.fn(stripes, entry.params(amplitude=10, wavelength=40, speed=1), FT)
    assert out.shape == stripes.shape
    # Content is preserved (a roll, not a loss) and rows differ from each other.
    assert out[..., 3].sum() == stripes[..., 3].sum()
    assert not np.array_equal(out[0], out[10])
    # Zero amplitude is an exact copy.
    same = entry.fn(stripes, entry.params(amplitude=0), FT)
    assert np.array_equal(same, stripes)


def test_perspective_projection_math() -> None:
    from vicp.core.media.fx import Perspective, _homography, _project, effective_depth

    flat = _project(100, 100, 0.0, 0.0, 2.0)
    assert flat is not None
    assert flat[0] == pytest.approx((0.0, 0.0)) and flat[2] == pytest.approx((100.0, 100.0))
    assert _project(100, 100, 0.0, 80.0, 0.3) is None  # the plane crosses the viewer
    # An off-centre vanishing point is the projection centre: a flat plane shifts with it.
    shifted = _project(100, 100, 0.0, 0.0, 2.0, vanish_x=0.0)
    assert shifted is not None and shifted[0] == pytest.approx((-50.0, 0.0))
    # ...and it moves a tilted plane monotonically (it does not cancel in the fit).
    left = _project(100, 100, 0.0, 45.0, 2.0, vanish_x=0.0)
    right = _project(100, 100, 0.0, 45.0, 2.0, vanish_x=1.0)
    assert left is not None and right is not None
    assert sum(x for x, _ in left) / 4 < sum(x for x, _ in right) / 4
    # Centre depth moves the projection (nearer/farther convergence), and the
    # effective depth follows the layer progress.
    near = _project(100, 100, 0.0, 45.0, 2.0, tz=1.0)
    far = _project(100, 100, 0.0, 45.0, 2.0, tz=-1.0)
    assert near is not None and far is not None and near != far
    params = Perspective(depth=1.0, depth_swing=2.0)
    assert effective_depth(params, FxTime(0, 0.0, 0.5)) == pytest.approx(2.0)
    square = ((0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0))
    assert _homography(square, square) == pytest.approx((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0))


def test_project_quad_shared_vanishing_point() -> None:
    from vicp.core.media.fx import _project_quad

    offsets = [(-50.0, -25.0), (50.0, -25.0), (50.0, 25.0), (-50.0, 25.0)]
    vp = (320.0, 90.0)
    flat = _project_quad((120.0, 90.0), offsets, 90.0, 0.0, 0.0, 2.0, vp, 0.0)
    assert flat == ((70.0, 65.0), (170.0, 65.0), (170.0, 115.0), (70.0, 115.0))  # flat: identity
    assert _project_quad((120.0, 90.0), offsets, 0.0, 0.0, 45.0, 2.0, vp, 0.0) is None
    assert _project_quad((120.0, 90.0), offsets, 90.0, 0.0, 80.0, 0.3, vp, 0.0) is None  # past the viewer
    left = _project_quad((120.0, 90.0), offsets, 90.0, 0.0, 45.0, 2.0, vp, 0.0)
    right = _project_quad((220.0, 90.0), offsets, 90.0, 0.0, 45.0, 2.0, vp, 0.0)
    assert left is not None and right is not None
    # The two top edges are parallel in 3D, so they meet at their vanishing
    # point: vp_x - focal*half (yaw 45 -> cot = 1), at the centre height.
    (x1, y1), (x2, y2) = left[0], left[1]
    (x3, y3), (x4, y4) = right[0], right[1]
    matrix = np.array([[x2 - x1, -(x4 - x3)], [y2 - y1, -(y4 - y3)]], float)
    t = np.linalg.solve(matrix, np.array([x3 - x1, y3 - y1], float))
    ix, iy = x1 + t[0] * (x2 - x1), y1 + t[0] * (y2 - y1)
    assert ix == pytest.approx(320.0 - 2.0 * 90.0, abs=1.0) and iy == pytest.approx(90.0, abs=1.0)


def test_project_group_quad_rigid_parent() -> None:
    from vicp.core.media.fx import _project_group_quad, _project_quad

    offsets = [(-50.0, -25.0), (50.0, -25.0), (50.0, 25.0), (-50.0, 25.0)]
    vp = (320.0, 90.0)
    # Identity parent == the plain shared-VP projection of the child alone.
    grouped_flat = _project_group_quad(
        (120.0, 90.0), offsets, 90.0, (0.0, 0.0), (0.0, 45.0), 2.0, vp, 0.0, (320.0, 90.0)
    )
    plain = _project_quad((120.0, 90.0), offsets, 90.0, 0.0, 45.0, 2.0, vp, 0.0)
    assert grouped_flat == plain
    # Parent yaw 90 about the group centre (the VP itself): the child plane goes
    # edge-on - every corner lands on the group's vertical line x = group x.
    edge_on = _project_group_quad((320.0, 140.0), offsets, 90.0, (0.0, 90.0), (0.0, 0.0), 2.0, vp, 0.0, (320.0, 90.0))
    assert edge_on is not None and all(x == pytest.approx(320.0, abs=1.0) for x, _ in edge_on)
    assert _project_group_quad((120.0, 90.0), offsets, 0.0, (0.0, 45.0), (0.0, 0.0), 2.0, vp, 0.0, vp) is None
    # A group swung past the viewer (centre far right of the VP, parent yaw 80, tiny focal) crosses it.
    assert _project_group_quad((520.0, 90.0), offsets, 90.0, (0.0, 80.0), (0.0, 0.0), 0.3, vp, 0.0, vp) is None


def test_group_world_two_levels_rotate_sequentially() -> None:
    from vicp.core.media.fx import _group_world

    # Centre at the VP, corner offset (half, 0): inner yaw 90 sends +x to -z,
    # then outer pitch 90 sends -z to +y. Two levels compose in order.
    world = _group_world(
        (320.0, 90.0),
        [(90.0, 0.0)],
        90.0,
        [((320.0, 90.0), (0.0, 90.0)), ((320.0, 90.0), (90.0, 0.0))],
        (0.0, 0.0),
        2.0,
        (320.0, 90.0),
        0.0,
    )
    assert world is not None
    assert world[0] == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)


def test_euler_from_matrix_roundtrip() -> None:
    from vicp.core.media.fx import _euler_from_matrix, _rotation_matrix

    pitch, yaw = _euler_from_matrix(_rotation_matrix(20.0, 35.0))
    assert pitch == pytest.approx(20.0) and yaw == pytest.approx(35.0)
    gimbal_pitch, _yaw = _euler_from_matrix(_rotation_matrix(90.0, 45.0))
    assert gimbal_pitch == pytest.approx(90.0, abs=1e-6)


def test_perspective_effect_projects_a_layer() -> None:
    card = np.zeros((90, 160, 4), np.uint8)
    card[20:70, 20:140] = (255, 255, 255, 255)
    entry = EFFECTS.entries["perspective"]
    flat = entry.fn(card, entry.params(), FT)
    assert np.abs(flat.astype(int) - card.astype(int)).max() <= 2  # no tilt: unchanged

    turned = entry.fn(card, entry.params(rotate_y=45.0), FT)
    assert turned[..., 3].any()
    assert int(turned[..., 3].sum()) < int(card[..., 3].sum())  # foreshortened
    ys, xs = np.nonzero(turned[..., 3])
    assert ys.size

    def col_height(image: np.ndarray, col: int) -> int:
        rows = np.nonzero(image[:, col, 3])[0]
        return int(rows.max() - rows.min()) if rows.size else 0

    # A trapezoid, not a rectangle: the receding edge is shorter.
    assert col_height(turned, int(xs.min()) + 1) != col_height(turned, int(xs.max()) - 1)
    pitched = entry.fn(card, entry.params(rotate_x=45.0), FT)
    assert int(pitched[..., 3].sum()) < int(card[..., 3].sum())
    # Past the viewer the frame is left unchanged.
    assert np.array_equal(entry.fn(card, entry.params(rotate_y=80.0, focal=0.3), FT), card)
    # ``swing`` animates the tilt with the layer progress.
    swinging = entry.params(swing=60.0)
    start = entry.fn(card, swinging, FxTime(f=0, t=0.0, u=0.0))
    end = entry.fn(card, swinging, FxTime(f=30, t=1.0, u=1.0))
    assert np.array_equal(start, flat) and not np.array_equal(start, end)
    # ``swing_x`` is the same ramp on the pitch axis.
    pitch_swing = entry.params(swing_x=45.0)
    pitch_start = entry.fn(card, pitch_swing, FxTime(f=0, t=0.0, u=0.0))
    pitch_end = entry.fn(card, pitch_swing, FxTime(f=30, t=1.0, u=1.0))
    assert np.array_equal(pitch_start, flat) and not np.array_equal(pitch_start, pitch_end)
    assert int(pitch_end[..., 3].sum()) < int(card[..., 3].sum())

    # An off-centre vanishing point moves the painted card that way.
    def centroid_x(image: np.ndarray) -> float:
        alpha = image[..., 3].astype(float)
        return float((alpha * np.arange(image.shape[1])[None, :]).sum() / alpha.sum())

    low_vp = entry.fn(card, entry.params(rotate_y=30.0, vanish_x=0.2), FT)
    high_vp = entry.fn(card, entry.params(rotate_y=30.0, vanish_x=0.8), FT)
    assert centroid_x(low_vp) < centroid_x(high_vp)


def test_effect_semantics() -> None:
    img = rgba()
    run = lambda n, **p: EFFECTS.entries[n].fn(img, EFFECTS.entries[n].params(**p), FT)
    assert (run("invert")[..., :3] == 255 - img[..., :3]).all()
    gray = run("grayscale")
    assert (gray[..., 0] == gray[..., 1]).all()
    assert run("crop", left=0.5).shape[1] == 16
    assert run("flip", horizontal=False, vertical=True)[0, 0, 0] == img[-1, 0, 0]
    assert run("sticker").shape[0] > img.shape[0]  # pads evenly
    assert run("drop_shadow", dx=-5, dy=0, blur=0).shape[0] > img.shape[0]
    assert run("sticker", outline=0, shadow=0).shape[0] == img.shape[0] + 4
    assert run("rounded_corners", radius=0.0)[0, 0, 3] == 255 and run("rounded_corners")[0, 0, 3] == 0
    assert run("circle_crop")[0, 0, 3] == 0
    green = np.zeros((4, 4, 4), np.uint8)
    green[..., 1] = green[..., 3] = 255
    keyed = EFFECTS.entries["chroma_key"].fn(green, fx.Key(), FT)
    assert (keyed[..., 3] == 0).all()
    assert (run("film_grain") != run("film_grain", seed=1)).any()  # seeded


@pytest.mark.parametrize("name", sorted(transitions.TRANSITIONS))
@pytest.mark.parametrize("direction", ["left", "right", "up", "down"])
def test_every_transition_keeps_the_frame_shape(name: str, direction: str) -> None:
    img = rgba()[..., :3].copy()
    tr = Transition(at_f=10, type=name, frames=6, direction=direction)  # type: ignore[arg-type]
    for f in range(6, 14):
        out = transitions.apply(img, f, [tr])
        assert out.shape == img.shape and out.dtype == np.uint8
    assert transitions.apply(img, 0, [tr]) is img  # outside the window: untouched


def test_flash_peaks_at_the_cut() -> None:
    img = np.zeros((8, 8, 3), np.uint8)
    tr = Transition(at_f=10, type="flash", frames=2)
    assert transitions.apply(img, 10, [tr]).mean() > transitions.apply(img, 9, [tr]).mean() - 1


def test_rtl_detection_and_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    assert text.is_rtl("مرحبا world") and not text.is_rtl("hello مرحبا") and not text.is_rtl("123")
    assert text.text_direction("مرحبا") == "rtl" and text.text_direction("hi", "auto") == "ltr"
    monkeypatch.setattr(text, "RAQM", False)
    assert text.text_direction("hi") is None
    with pytest.raises(RuntimeError, match="libraqm"):
        text.text_direction("مرحبا")


def test_find_font_by_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    latin = text.find_font("Hello")
    assert latin.endswith((".ttf", ".otf")) and not text.missing_glyphs(latin, "Hello")
    assert not text.missing_glyphs(text.find_font("لمن 15"), "لمن 15")
    assert text._font_rank("/x/DejaVuSans.ttf") < text._font_rank("/x/DejaVuSerif.ttf")
    with pytest.raises(ValueError, match="no installed font"):
        text.find_font("\U0010fffe")  # a Unicode noncharacter: no font maps it
    monkeypatch.setattr(text.shutil, "which", lambda _n: None)
    text._fc_list.cache_clear()
    assert text._fc_list(":charset=41") == ()
    text._fc_list.cache_clear()


def test_render_text_variants() -> None:
    font = text.find_font("Guess what? 15 لمن")
    base = TextSource(text="Guess what", size=0.1)
    plain = text.render_text(base, 640, 360, font)
    fancy = text.render_text(
        base.model_copy(update={"stroke": 0.1, "glow": "#55aaff", "background": "#000000aa", "align": "left"}),
        640,
        360,
        font,
    )
    assert fancy.width > plain.width and fancy.mode == "RGBA"
    wrapped = text.render_text(
        TextSource(text="one two three four five six", max_width=0.2, align="right"), 640, 360, font
    )
    assert wrapped.height > plain.height
    assert text.render_text(base, 640, 360, font, chars=0).size == (1, 1)
    underlined = text.render_text(base.model_copy(update={"underline": True}), 640, 360, font)
    struck = text.render_text(base.model_copy(update={"strike": True}), 640, 360, font)
    both = text.render_text(base.model_copy(update={"underline": True, "strike": True}), 640, 360, font)
    assert np.asarray(underlined)[..., 3].astype(int).sum() > np.asarray(plain)[..., 3].astype(int).sum()
    assert (
        np.asarray(struck)[..., 3].any()
        and np.asarray(both)[..., 3].astype(int).sum() > np.asarray(underlined)[..., 3].astype(int).sum()
    )
    assert text.render_text(TextSource(text="لمن 15", direction="rtl"), 640, 360, font).width > 10
    with pytest.raises(ValueError, match="lacks"):
        text.render_text(TextSource(text="\U000f0000"), 640, 360, font)


def test_render_text_emphasis() -> None:
    font = text.find_font("hello world")
    base = TextSource(text="hello world", size=0.15)
    plain = np.asarray(text.render_text(base, 640, 360, font))
    emphasized = np.asarray(
        text.render_text(base.model_copy(update={"emphasis": ["world"], "emphasis_color": "#ff0000"}), 640, 360, font)
    )
    red = (emphasized[..., 0] > 200) & (emphasized[..., 1] < 60) & (emphasized[..., 2] < 60)
    assert red.any()
    assert not ((plain[..., 0] > 200) & (plain[..., 1] < 60) & (plain[..., 2] < 60)).any()
    highlighted = np.asarray(
        text.render_text(base.model_copy(update={"highlight": {"hello": "#00ff00"}}), 640, 360, font)
    )
    green = (highlighted[..., 1] > 200) & (highlighted[..., 0] < 60) & (highlighted[..., 2] < 60)
    assert green.any()
    # Forcing rtl on Latin text still paints (mirrored), it does not raise.
    forced = np.asarray(
        text.render_text(
            base.model_copy(update={"emphasis": ["world"], "emphasis_color": "#ff0000", "direction": "rtl"}),
            640,
            360,
            font,
        )
    )
    assert ((forced[..., 0] > 200) & (forced[..., 1] < 60)).any()


def test_render_text_rtl_emphasis_and_runs_mirror() -> None:
    font = text.find_font("مرحبا بالعالم")
    base = TextSource(text="مرحبا بالعالم", size=0.15)
    plain = np.asarray(text.render_text(base, 640, 360, font))
    _ys, pxs = np.nonzero(plain[..., 3] > 0)
    plain_cx = float(pxs.mean())

    emphasized = np.asarray(
        text.render_text(base.model_copy(update={"emphasis": ["مرحبا"], "emphasis_color": "#ff0000"}), 640, 360, font)
    )
    red = (emphasized[..., 0] > 200) & (emphasized[..., 1] < 60) & (emphasized[..., 2] < 60)
    _rys, rxs = np.nonzero(red)
    assert red.any() and float(rxs.mean()) > plain_cx  # first logical word sits at the right

    run = np.asarray(
        text.render_text(
            TextSource(text="مرحبا بالعالم", size=0.15, runs=[{"text": "بالعالم", "color": "#00ff00"}]), 640, 360, font
        )
    )
    green = (run[..., 1] > 200) & (run[..., 0] < 60) & (run[..., 2] < 60)
    _gys, gxs = np.nonzero(green)
    assert green.any() and float(gxs.mean()) < plain_cx  # second logical word sits at the left


def test_layout_lines_bullets() -> None:
    font = text.load_font(text.find_font("hello world"), 20)
    plain = text.layout_lines("hello world", font, 500, None)
    assert [(line.text, line.indent, line.bullet) for line in plain] == [("hello world", 0, False)]
    laid = text.layout_lines("alpha beta\ngamma", font, 60, None, bullets=True)
    assert all(line.indent > 0 for line in laid)  # every bulleted line hangs
    assert laid[0].bullet is True and laid[-1].bullet is True and laid[-1].text == "gamma"
    assert any(line.bullet is False for line in laid)  # wrapped continuations are not re-bulleted


def test_render_text_bullets() -> None:
    font = text.find_font("hello world")
    base = TextSource(text="hello world", size=0.15)
    plain = np.asarray(text.render_text(base, 640, 360, font))
    bulleted = np.asarray(text.render_text(base.model_copy(update={"bullets": True}), 640, 360, font))
    assert int(bulleted[..., 3].sum()) > int(plain[..., 3].sum())  # the bullet adds ink
    decorated = text.render_text(
        base.model_copy(update={"bullets": True, "underline": True, "strike": True}), 640, 360, font
    )
    assert decorated.size[0] > 0


def test_render_text_colour_runs() -> None:
    font = text.find_font("hello world")
    plain = np.asarray(text.render_text(TextSource(text="hello world", size=0.15), 640, 360, font))
    run = np.asarray(
        text.render_text(
            TextSource(text="hello world", size=0.15, runs=[{"text": "world", "color": "#00ff00"}]), 640, 360, font
        )
    )
    green = (run[..., 1] > 200) & (run[..., 0] < 60) & (run[..., 2] < 60)
    assert green.any() and not ((plain[..., 1] > 200) & (plain[..., 0] < 60) & (plain[..., 2] < 60)).any()
    # Every occurrence of a run is painted, not just the first.
    twice = np.asarray(
        text.render_text(
            TextSource(text="foo foo", size=0.15, runs=[{"text": "foo", "color": "#00ff00"}]), 640, 360, font
        )
    )
    once = np.asarray(
        text.render_text(
            TextSource(text="foo bar", size=0.15, runs=[{"text": "foo", "color": "#00ff00"}]), 640, 360, font
        )
    )
    green_twice = (twice[..., 1] > 200) & (twice[..., 0] < 60) & (twice[..., 2] < 60)
    green_once = (once[..., 1] > 200) & (once[..., 0] < 60) & (once[..., 2] < 60)
    assert int(green_twice.sum()) > int(green_once.sum())
    # A run that is not on the line is skipped without changing the render.
    missing = np.asarray(
        text.render_text(TextSource(text="hello world", size=0.15, runs=[{"text": "zzz"}]), 640, 360, font)
    )
    assert missing.tobytes() == plain.tobytes()


def test_line_x_hanging_indent() -> None:
    from vicp.core.media.text import line_x

    assert line_x("left", 100, 2, 40, 10) == 12
    assert line_x("center", 100, 2, 40, 10) == pytest.approx(40.0)  # centers the 40px item, then indents
    assert line_x("right", 100, 2, 40, 10) == pytest.approx(68.0)
    assert line_x("center", 100, 2, 40, 0) == pytest.approx(30.0)


def test_word_key_normalizes() -> None:
    from vicp.core.media.text import word_key

    assert word_key("(World),") == "world"
    assert word_key("\u00abhello\u00bb") == "hello"
    assert word_key("...") == ""


def test_render_text_normalizes_line_endings_and_tabs() -> None:
    font = text.find_font("ab cd")
    crlf = np.asarray(text.render_text(TextSource(text="ab\r\ncd"), 640, 360, font))
    lf = np.asarray(text.render_text(TextSource(text="ab\ncd"), 640, 360, font))
    assert crlf.tobytes() == lf.tobytes()
    tabbed = np.asarray(text.render_text(TextSource(text="a\tb"), 640, 360, font))
    spaced = np.asarray(text.render_text(TextSource(text="a   b"), 640, 360, font))  # tab stop of 4
    assert tabbed.tobytes() == spaced.tobytes()


def test_layout_lines_empty_paragraph_has_no_bullet() -> None:
    font = text.load_font(text.find_font("ab"), 20)
    laid = text.layout_lines("a\n\nb", font, 500, None, bullets=True)
    assert [(line.text, line.bullet) for line in laid] == [("a", True), ("", False), ("b", True)]


def test_highlight_matches_normalized_words() -> None:
    font = text.find_font("hello world")
    base = TextSource(text="(hello) world", size=0.15)
    plain = np.asarray(text.render_text(base, 640, 360, font))
    painted = np.asarray(text.render_text(base.model_copy(update={"highlight": {"hello": "#00ff00"}}), 640, 360, font))
    green = (painted[..., 1] > 200) & (painted[..., 0] < 60) & (painted[..., 2] < 60)
    assert green.any() and not ((plain[..., 1] > 200) & (plain[..., 0] < 60) & (plain[..., 2] < 60)).any()
    white = (painted[..., 0] > 200) & (painted[..., 1] > 200) & (painted[..., 2] > 200)
    assert white.any()  # only the matched word is repainted; the rest stays white


def test_run_spans_maps_across_wrapped_lines() -> None:
    from vicp.core.media.text import run_spans

    assert run_spans(["aaa", "bbb"], "aaa bbb") == [(0, 0, 3), (1, 0, 3)]
    # A needle copied verbatim from the source text carries the line break itself.
    assert run_spans(["aaa", "bbb"], "aaa\nbbb") == [(0, 0, 3), (1, 0, 3)]
    assert run_spans(["aaa", "bbb"], "aaa\r\nbbb") == [(0, 0, 3), (1, 0, 3)]  # CRLF copy
    assert run_spans(["aaa", "bbb"], "aaa\rbbb") == [(0, 0, 3), (1, 0, 3)]  # CR copy
    assert run_spans(["aaa"], "") == []  # an empty needle matches nothing (and must not hang)
    assert run_spans(["aaa"], "aa") == [(0, 0, 2), (0, 1, 3)]  # overlapping occurrences
    # Lines the run does not touch contribute nothing.
    assert run_spans(["aaa", "bbb", "ccc"], "bbb") == [(1, 0, 3)]
    assert run_spans(["foo foo"], "foo") == [(0, 0, 3), (0, 4, 7)]
    assert run_spans(["abc"], "zzz") == []


def test_render_text_run_across_wrapped_lines() -> None:
    font = text.find_font("aaa bbb")
    base = TextSource(text="aaa bbb", size=0.15, max_width=0.12)  # forces a wrap
    plain = np.asarray(text.render_text(base, 640, 360, font))
    painted = np.asarray(
        text.render_text(
            TextSource(text="aaa bbb", size=0.15, max_width=0.12, runs=[{"text": "aaa bbb", "color": "#00ff00"}]),
            640,
            360,
            font,
        )
    )
    green = (painted[..., 1] > 200) & (painted[..., 0] < 60) & (painted[..., 2] < 60)
    rows = np.nonzero(green)[0]
    assert rows.size and rows.min() < plain.shape[0] / 2 < rows.max()  # both wrapped lines painted


def test_render_text_run_across_newline_break() -> None:
    font = text.find_font("aaa bbb")
    base = TextSource(text="aaa\nbbb", size=0.15, max_width=0.9)
    plain = np.asarray(text.render_text(base, 640, 360, font))
    painted = np.asarray(
        text.render_text(
            TextSource(text="aaa\nbbb", size=0.15, max_width=0.9, runs=[{"text": "aaa\nbbb", "color": "#00ff00"}]),
            640,
            360,
            font,
        )
    )
    green = (painted[..., 1] > 200) & (painted[..., 0] < 60) & (painted[..., 2] < 60)
    rows = np.nonzero(green)[0]
    assert rows.size and rows.min() < plain.shape[0] / 2 < rows.max()  # both lines painted


def test_text_wrap_keeps_long_words() -> None:
    font = text.load_font(text.find_font("x"), 20)
    assert text.wrap("supercalifragilistic tiny", font, 10, None) == ["supercalifragilistic", "tiny"]
    assert text.wrap("a\nb", font, 1000, None) == ["a", "b"]


WORDS = [Word(w="Hi", start=0, end=0.2), Word(w="there", start=0.2, end=0.5), Word(w="again", start=1.5, end=1.9)]


def test_captions_formats() -> None:
    assert captions.group_words(WORDS, 4, 0.35) == [WORDS[:2], WORDS[2:]]
    assert captions.group_words(WORDS, 1, 5) == [[w] for w in WORDS]
    srt = captions.to_srt(WORDS)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:00,500\nHi there") and "2\n00:00:01,500" in srt
    assert captions.to_vtt(WORDS).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:00.500")
    ass = captions.to_ass(WORDS, 1080, 1920)
    assert ass.count("Dialogue:") == 3 and ",-1\n" in ass and "PlayResY: 1920" in ass
    assert ",-1\n" in captions.to_ass(WORDS, 1920, 1080)
    assert captions.load_words({"words": [{"w": "a", "start": 0, "end": 1}]})[0].w == "a"
    assert captions.load_words([{"w": "b", "start": 0, "end": 1}])[0].w == "b"


def test_caption_track_lookup() -> None:
    track = captions.CaptionTrack(WORDS, 4, 0.35)
    assert track.active(-1) is None and track.active(0.25) == (0, 1) and track.active(1.0) is None
    assert track.active(1.6) == (1, 0) and track.active(5) is None


def test_premultiplied_blur_has_no_dark_fringe() -> None:
    img = np.zeros((20, 20, 4), np.uint8)
    img[5:15, 5:15] = (255, 255, 255, 255)
    out = EFFECTS.entries["blur"].fn(img, fx.Radius(radius=3), FT)
    edge = out[4, 10]
    assert edge[3] > 0 and edge[0] > 240  # semi-transparent edge stays white, not grey
    Image.fromarray(out)  # valid image
