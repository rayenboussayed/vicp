"""Draft renders, onion-skin composites, one-frame pops and the text measurement API."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from PIL import Image

from tests.conftest import FF, FP
from vicp.core.media import qc, render, text
from vicp.core.schemas import Timeline


def _tl(width: int = 1920, height: int = 1080) -> Timeline:
    return Timeline.model_validate({"width": width, "height": height, "duration_f": 60, "fps": 30})


def _spec(tmp_path: Path, **kw: object) -> render.RenderSpec:
    base: dict[str, object] = {
        "timeline_json": _tl().model_dump_json(),
        "assets": {},
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffprobe",
        "encoder": "libx264",
        "crf": 23,
        "preset": "veryfast",
        "workers": 1,
        "work_dir": str(tmp_path),
    }
    return render.RenderSpec(**(base | kw))


# --- draft renders -----------------------------------------------------------


def test_draft_defaults_false(tmp_path: Path) -> None:
    assert _spec(tmp_path).draft is False


def test_draft_timeline_halves_evenly() -> None:
    halved = render._draft_timeline(_tl())
    assert (halved.width, halved.height) == (960, 540)
    odd_half = render._draft_timeline(_tl(96, 54))  # 54 -> 27 would be odd for yuv420p, rounds down
    assert (odd_half.width, odd_half.height) == (48, 26)
    tiny = render._draft_timeline(_tl(16, 16).model_copy(update={"width": 6, "height": 4}))
    assert (tiny.width, tiny.height) == (2, 2)  # never below 2px


def test_draft_timeline_leaves_original_alone() -> None:
    tl = _tl()
    render._draft_timeline(tl)
    assert (tl.width, tl.height) == (1920, 1080)


@pytest.mark.parametrize(
    ("draft", "preset", "expected"),
    [
        (True, "veryfast", "ultrafast"),  # server default sentinel: not explicitly chosen
        (True, "medium", "medium"),  # explicitly set preset is never silently overridden
        (True, "ultrafast", "ultrafast"),
        (True, "slow", "slow"),
        (False, "veryfast", "veryfast"),
        (False, "medium", "medium"),
    ],
)
def test_effective_preset(tmp_path: Path, draft: bool, preset: str, expected: str) -> None:
    assert render._effective_preset(_spec(tmp_path, draft=draft, preset=preset)) == expected


def test_draft_spec_json_round_trip(tmp_path: Path) -> None:
    spec = _spec(tmp_path, draft=True)
    restored = render.RenderSpec(**json.loads(json.dumps(dataclasses.asdict(spec))))
    assert restored.draft is True  # workers receive the flag through the spec JSON


def test_draft_render_is_half_size(tmp_path: Path) -> None:
    tl = Timeline.model_validate(
        {
            "width": 96,
            "height": 54,
            "duration_f": 30,
            "fps": 30,
            "layers": [
                {
                    "id": "bg",
                    "start_f": 0,
                    "end_f": 30,
                    "source": {"kind": "gradient", "colors": ["#000000", "#ffffff"], "speed": 180},
                }
            ],
        }
    )
    spec = render.RenderSpec(
        timeline_json=tl.model_dump_json(),
        assets={},
        ffmpeg=FF,
        ffprobe=FP,
        encoder="libx264",
        crf=23,
        preset="veryfast",
        workers=1,
        work_dir=str(tmp_path / "w"),
        draft=True,
    )
    out = tmp_path / "draft.mp4"
    result = render.render(spec, out, lambda *_: None)
    assert result["size"] == [48, 26] and result["frames"] == 30 and out.exists()


# --- onion skin --------------------------------------------------------------


def _solid(color: tuple[int, int, int, int], size: tuple[int, int] = (2, 2)) -> Image.Image:
    return Image.new("RGBA", size, color)


def test_onion_empty_raises() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        qc.onion_sheet([])


def test_onion_size_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same size"):
        qc.onion_sheet([_solid((255, 0, 0, 255)), _solid((0, 0, 255, 255), (3, 2))])


def test_onion_single_frame_is_itself() -> None:
    frame = _solid((10, 20, 30, 40))
    out = qc.onion_sheet([frame])
    assert out.size == frame.size and out.getpixel((0, 0)) == (10, 20, 30, 40)


def test_onion_two_frame_blend_pixel_math() -> None:
    # older red opaque (scaled to alpha 128), newest blue at alpha 128 over it
    out = qc.onion_sheet([_solid((255, 0, 0, 255)), _solid((0, 0, 255, 128))])
    r, g, b, a = out.getpixel((0, 0))
    assert g == 0
    assert abs(a - 192) <= 2  # 128 + 128 * (1 - 128/255), scaled to 255
    assert abs(b - 170) <= 2  # newest dominates
    assert abs(r - 85) <= 2  # older red ghosts through


def test_onion_newest_full_opacity_covers() -> None:
    out = qc.onion_sheet([_solid((255, 0, 0, 255)), _solid((0, 0, 255, 255))])
    assert out.getpixel((0, 0)) == (0, 0, 255, 255)


def test_onion_accepts_rgb_frames() -> None:
    out = qc.onion_sheet([Image.new("RGB", (2, 2), (255, 0, 0)), Image.new("RGB", (2, 2), (0, 0, 255))])
    assert out.mode == "RGBA" and out.getpixel((0, 0)) == (0, 0, 255, 255)


# --- one-frame pops ----------------------------------------------------------


def test_pops_flash_detected() -> None:
    assert qc.one_frame_pops([0.0, 30.0, 30.0, 0.0], 25.0) == [2]


def test_pops_sustained_cut_not_detected() -> None:
    assert qc.one_frame_pops([0.0, 0.0, 50.0, 0.0, 0.0], 25.0) == []


def test_pops_gradual_change_not_detected() -> None:
    assert qc.one_frame_pops([0.0, 5.0, 10.0, 15.0, 10.0, 5.0, 0.0], 6.0) == []
    assert qc.one_frame_pops([30.0, 30.0, 30.0, 30.0], 25.0) == []  # sustained motion: neighbours high


def test_pops_requires_comparable_diffs() -> None:
    assert qc.one_frame_pops([0.0, 100.0, 10.0, 0.0], 5.0) == []  # 10x apart: not a return-to-original flash
    assert qc.one_frame_pops([0.0, 40.0, 20.0, 0.0], 10.0) == [2]  # 2x apart: detected


def test_pops_edge_indices() -> None:
    assert qc.one_frame_pops([30.0, 30.0, 0.0], 25.0) == [1]  # pop at the first interior frame
    assert qc.one_frame_pops([0.0, 30.0, 30.0], 25.0) == [2]  # pop at the last interior frame


def test_pops_short_and_threshold_edges() -> None:
    assert qc.one_frame_pops([], 25.0) == []
    assert qc.one_frame_pops([30.0], 25.0) == []
    assert qc.one_frame_pops([0.0, 25.0, 25.0, 0.0], 25.0) == []  # at, not above, the threshold


# --- text measurement API ----------------------------------------------------


@pytest.fixture
def font_path() -> str:
    try:
        return text.find_font("Hello 123 …")
    except ValueError:
        pytest.skip("no installed font covers the test text")


def test_text_width_monotonic(font_path: str) -> None:
    widths = [text.text_width("x" * n, font_path, 20) for n in range(1, 6)]
    assert widths == sorted(widths) and widths[0] > 0
    assert text.text_width("", font_path, 20) == 0.0
    assert text.text_width("Hello", font_path, 40) > text.text_width("Hello", font_path, 20)


def test_text_break_lines_respects_max_width(font_path: str) -> None:
    max_w = text.text_width("one two", font_path, 20)
    lines = text.text_break_lines("one two three four five", font_path, 20, max_w)
    assert " ".join(lines) == "one two three four five"
    assert all(text.text_width(line, font_path, 20) <= max_w + 1e-6 for line in lines)


def test_text_break_lines_breaks_overlong_token(font_path: str) -> None:
    max_w = text.text_width("super", font_path, 20)
    lines = text.text_break_lines("supercalifragilistic", font_path, 20, max_w)
    assert "".join(lines) == "supercalifragilistic" and len(lines) > 1
    assert all(text.text_width(line, font_path, 20) <= max_w + 1e-6 for line in lines)


def test_wrap_still_keeps_overlong_words(font_path: str) -> None:
    # render_text relies on wrap's original behaviour: long words stay whole on their own line
    font = text.load_font(font_path, 20)
    assert text.wrap("supercalifragilistic tiny", font, 10, None) == ["supercalifragilistic", "tiny"]
    assert text.wrap("a\nb", font, 1000, None) == ["a", "b"]


def test_text_fit_clip(font_path: str) -> None:
    source = "one two three four five six"
    max_w = text.text_width("one two", font_path, 20)
    lines, chosen = text.text_fit(source, font_path, 20, max_w, 2, "clip")
    assert chosen == 20 and len(lines) == 2
    assert source.startswith(" ".join(lines))  # clip keeps a verbatim prefix of the text
    assert all(text.text_width(line, font_path, 20) <= max_w + 1e-6 for line in lines)


def test_text_fit_ellipsis(font_path: str) -> None:
    max_w = text.text_width("one two", font_path, 20)
    lines, chosen = text.text_fit("one two three four five six", font_path, 20, max_w, 2, "ellipsis")
    assert chosen == 20 and len(lines) == 2
    assert lines[-1].endswith("…")
    assert all(text.text_width(line, font_path, 20) <= max_w + 1e-6 for line in lines)
    fits, _ = text.text_fit("one two", font_path, 20, max_w, 2, "ellipsis")
    assert fits == ["one two"]  # no truncation, no ellipsis, when it already fits
    one, _ = text.text_fit("one two three", font_path, 20, max_w, 1, "ellipsis")
    assert len(one) == 1 and one[0].endswith("…") and one[0] != "one two…"
    assert text.text_width(one[0], font_path, 20) <= max_w + 1e-6
    tiny, _ = text.text_fit("one two", font_path, 20, text.text_width("…", font_path, 20) / 2, 1, "ellipsis")
    assert tiny == [""]  # not even the ellipsis fits: the last line empties rather than overflowing


def test_text_fit_shrink(font_path: str) -> None:
    source = "one two three four five six seven"
    max_w = text.text_width(source, font_path, 10)
    lines, chosen = text.text_fit(source, font_path, 30, max_w, 1, "shrink")
    assert 1 <= chosen < 30 and len(lines) == 1
    assert text.text_width(lines[0], font_path, chosen) <= max_w + 1e-6
    already, size = text.text_fit("one two", font_path, 20, max_w, 5, "shrink")
    assert (already, size) == (["one two"], 20)


def test_text_fit_shrink_floors_at_one(font_path: str) -> None:
    lines, chosen = text.text_fit("one two three", font_path, 5, 1.0, 1, "shrink")
    assert chosen == 1 and len(lines) > 1  # best effort at the floor size


def test_pops_gate_uses_flash_allowance() -> None:
    # Same allowance as flash_safe (max 3 events/s): one permitted flash-pop
    # in a short clip passes; a pop storm fails.
    assert qc._pops_gate_ok([10], 1.0) is True
    assert qc._pops_gate_ok([10, 20, 30], 1.0) is True
    assert qc._pops_gate_ok([10, 20, 30, 40], 1.0) is False
    assert qc._pops_gate_ok([], 0.0) is True
    assert qc._pops_gate_ok([10], 10.0) is True


def test_text_fit_rejects_bad_arguments(font_path: str) -> None:
    with pytest.raises(ValueError, match="overflow"):
        text.text_fit("one two", font_path, 20, 100.0, 2, "bogus")
    with pytest.raises(ValueError, match="size"):
        text.text_fit("one two", font_path, 0, 100.0, 2, "clip")
    with pytest.raises(ValueError, match="max_lines"):
        text.text_fit("one two", font_path, 20, 100.0, 0, "clip")
    with pytest.raises(ValueError, match="max_width"):
        text.text_fit("one two", font_path, 20, 0.0, 2, "clip")
