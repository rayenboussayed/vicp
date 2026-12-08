"""Render options: motion-blur samples, supersampling and segment resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FF, FP
from vicp.media import ffmpeg, render
from vicp.schemas import Timeline

TL = Timeline.model_validate(
    {
        "width": 96,
        "height": 54,
        "duration_f": 60,
        "fps": 30,
        "layers": [
            {
                "id": "bg",
                "start_f": 0,
                "end_f": 60,
                "source": {"kind": "gradient", "colors": ["#000000", "#ffffff"], "speed": 180},
            }
        ],
    }
)


def spec(tmp_path: Path, **kw: object) -> render.RenderSpec:
    base = {
        "timeline_json": TL.model_dump_json(),
        "assets": {},
        "ffmpeg": FF,
        "ffprobe": FP,
        "encoder": "libx264",
        "crf": 23,
        "preset": "ultrafast",
        "workers": 2,
        "work_dir": str(tmp_path / "w"),
    }
    return render.RenderSpec(**(base | kw))  # type: ignore[arg-type]


def compositor() -> render.Compositor:
    return render.Compositor(TL, lambda ref: Path(ref))


class _Finished:
    """A worker process that has already exited cleanly."""

    returncode = 0

    def poll(self) -> int:
        return 0

    def terminate(self) -> None:
        pass

    def wait(self) -> int:
        return 0


def test_samples_one_is_the_plain_frame() -> None:
    comp = compositor()
    assert np.array_equal(render.render_frame(comp, 12), comp.frame(12))
    assert np.array_equal(render.render_frame(comp, 12, 1), comp.frame(12))


def test_samples_three_changes_pixels_but_not_size() -> None:
    comp = compositor()
    plain, blurred = render.render_frame(comp, 12, 1), render.render_frame(comp, 12, 3)
    assert blurred.shape == plain.shape and blurred.dtype == np.uint8
    assert not np.array_equal(blurred, plain)


def test_supersample_two_renders_at_target_size(tmp_path: Path) -> None:
    out = tmp_path / "ss.mp4"
    render.render_segment(spec(tmp_path, supersample=2), 0, 4, out, 1)
    stream = ffmpeg.probe(FP, out)["streams"][0]
    assert (stream["width"], stream["height"]) == (96, 54)


def test_options_reject_values_below_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="motion_blur_samples"):
        spec(tmp_path, motion_blur_samples=0)
    with pytest.raises(ValueError, match="supersample"):
        spec(tmp_path, supersample=0)


def test_draft_off_keeps_the_spec_unchanged(tmp_path: Path) -> None:
    s = spec(tmp_path, preset="veryfast", crf=18)
    assert render.effective_spec(s) is s


def test_draft_halves_dimensions_to_even_values(tmp_path: Path) -> None:
    odd_half = TL.model_copy(update={"width": 94, "height": 54})
    s = spec(tmp_path, timeline_json=odd_half.model_dump_json(), draft=True)
    tl = Timeline.model_validate_json(render.effective_spec(s).timeline_json)
    assert (tl.width, tl.height) == (46, 26)  # 94 // 2 = 47 and 54 // 2 = 27, both rounded down to even
    small = TL.model_copy(update={"width": 32, "height": 36})
    s = spec(tmp_path, timeline_json=small.model_dump_json(), draft=True)
    tl = Timeline.model_validate_json(render.effective_spec(s).timeline_json)
    assert (tl.width, tl.height) == (16, 18)
    assert render._halve(3) == 2  # never below 2 pixels


def test_draft_uses_the_fastest_encoder_settings(tmp_path: Path) -> None:
    s = render.effective_spec(spec(tmp_path, preset="veryfast", crf=18, draft=True))
    assert (s.preset, s.crf) == ("ultrafast", 28)
    assert ffmpeg.encoder_args("libx264", s.crf, s.preset) == ["-preset", "ultrafast", "-crf", "28"]


def test_draft_render_is_half_size_and_skips_loudness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_loudness(*_args: object) -> None:
        pytest.fail("draft renders must not run the loudness pass")

    monkeypatch.setattr(ffmpeg, "measure_loudness", no_loudness)
    tl = TL.model_copy(update={"width": 64, "height": 48})
    out = tmp_path / "draft.mp4"
    report = render.render(
        spec(tmp_path, timeline_json=tl.model_dump_json(), draft=True, workers=1), out, lambda *_: None
    )
    stream = ffmpeg.probe(FP, out)["streams"][0]
    assert (stream["width"], stream["height"]) == (32, 24)
    assert report["size"] == [32, 24]


def test_resume_skips_complete_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = spec(tmp_path, resume=True)
    work = tmp_path / "w"
    work.mkdir()
    spawned: list[tuple[int, int]] = []

    def fake_spawn(_spec_file: Path, seg: render._Segment, threads: int) -> _Finished:
        spawned.append((seg.a, seg.b))
        render.render_segment(s, seg.a, seg.b, seg.part, threads)
        return _Finished()

    monkeypatch.setattr(render, "_spawn_segment", fake_spawn)
    assert render.render_video(s, 0, 60, work, lambda *_: None)[1] == 2
    assert spawned == [(0, 30), (30, 60)]

    spawned.clear()
    render.render_video(s, 0, 60, work, lambda *_: None)  # every segment is finished: nothing to render
    assert spawned == []

    (work / "seg000.mp4").write_bytes(b"")  # a crashed segment is not complete and renders again
    render.render_video(s, 0, 60, work, lambda *_: None)
    assert spawned == [(0, 30)]


def test_resume_off_renders_every_segment_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = spec(tmp_path)
    work = tmp_path / "w"
    work.mkdir()
    spawned: list[tuple[int, int]] = []

    def fake_spawn(_spec_file: Path, seg: render._Segment, threads: int) -> _Finished:
        spawned.append((seg.a, seg.b))
        render.render_segment(s, seg.a, seg.b, seg.part, threads)
        return _Finished()

    monkeypatch.setattr(render, "_spawn_segment", fake_spawn)
    render.render_video(s, 0, 60, work, lambda *_: None)
    render.render_video(s, 0, 60, work, lambda *_: None)
    assert spawned == [(0, 30), (30, 60), (0, 30), (30, 60)]


def test_complete_rejects_short_and_mismatched_segments(tmp_path: Path) -> None:
    s = spec(tmp_path)
    full = tmp_path / "full.mp4"
    render.render_segment(s, 0, 60, full, 1)
    files = (full.with_suffix(".progress"), full.with_suffix(".log"))
    assert render._complete(render._Segment(0, 60, full, *files), TL.fps, FP)

    partial = tmp_path / "partial.mp4"
    partial.write_bytes(full.read_bytes()[: full.stat().st_size // 2])  # crashed mid-write: non-zero, unreadable
    assert not render._complete(render._Segment(0, 60, partial, *files), TL.fps, FP)

    ten = tmp_path / "ten.mp4"
    render.render_segment(s, 0, 10, ten, 1)
    assert not render._complete(render._Segment(0, 60, ten, *files), TL.fps, FP)  # complete but the wrong range
    assert render._complete(render._Segment(0, 10, ten, *files), TL.fps, FP)


def test_complete_without_a_file_or_frame_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing.mp4"
    assert not render._complete(render._Segment(0, 10, missing, missing, missing), TL.fps, FP)

    part = tmp_path / "p.mp4"
    part.write_bytes(b"x")
    seg = render._Segment(0, 60, part, part, part)
    monkeypatch.setattr(render.ffmpeg, "probe", lambda _fp, _p: {"streams": [{"duration": "2.0"}]})
    assert render._complete(seg, 30, FP)  # no nb_frames metadata: 2 s of video at 30 fps
    assert not render._complete(render._Segment(0, 61, part, part, part), 30, FP)
    monkeypatch.setattr(render.ffmpeg, "probe", lambda _fp, _p: {})
    assert not render._complete(seg, 30, FP)
