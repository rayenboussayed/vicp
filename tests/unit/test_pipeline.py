"""ffmpeg wrappers, quality control and the segmented renderer."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.conftest import FF, FP
from vicp.media import ffmpeg, qc, render
from vicp.schemas import Timeline


def spec(tmp_path: Path, tl: Timeline, assets: dict[str, str] | None = None, **kw: object) -> render.RenderSpec:
    base = {
        "timeline_json": tl.model_dump_json(),
        "assets": assets or {},
        "ffmpeg": FF,
        "ffprobe": FP,
        "encoder": "libx264",
        "crf": 23,
        "preset": "ultrafast",
        "workers": 2,
        "work_dir": str(tmp_path / "w"),
    }
    return render.RenderSpec(**(base | kw))  # type: ignore[arg-type]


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


def test_probe_and_errors(media: dict[str, Path], tmp_path: Path) -> None:
    ffmpeg._probe_cached.cache_clear()
    info = ffmpeg.probe(FP, media["clip"])
    assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"}
    assert ffmpeg.has_audio(FP, media["clip"]) and not ffmpeg.has_audio(FP, media["silent"])
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(ffmpeg.FFmpegError, match="could not read"):
        ffmpeg.probe(FP, bad)
    with pytest.raises(ffmpeg.FFmpegError, match="failed"):
        ffmpeg.run([FF, "-v", "error", "-i", str(bad), "-f", "null", "-"])


def test_probe_memoizes_by_content_identity(
    media: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated probes of an unchanged file spawn ffprobe once; edits re-probe."""
    ffmpeg._probe_cached.cache_clear()
    calls = 0
    real_run = subprocess.run

    def counting_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        nonlocal calls
        calls += 1
        return real_run(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ffmpeg.subprocess, "run", counting_run)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(media["clip"].read_bytes())
    assert ffmpeg.probe(FP, clip) == ffmpeg.probe(FP, clip)
    assert ffmpeg.has_audio(FP, clip)
    assert calls == 1, calls
    with clip.open("ab") as fh:
        fh.write(b"\0")
    ffmpeg.probe(FP, clip)
    assert calls == 2, calls
    ffmpeg._probe_cached.cache_clear()


def test_encoder_args_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "-cq" in ffmpeg.encoder_args("h264_nvenc", 18, "fast")
    assert ffmpeg.encoder_args("h264_qsv", 18, "fast") == ["-global_quality", "18"]
    assert ffmpeg.encoder_args("h264_videotoolbox", 18, "fast") == ["-q:v", "64"]
    assert ffmpeg.encoder_args("libx264", 18, "fast") == ["-preset", "fast", "-crf", "18"]
    assert ffmpeg.pick_encoder(FF, "libx264") == "libx264"
    assert ffmpeg.encoder_works(FF, "libx264") and not ffmpeg.encoder_works(FF, "no_such_encoder")
    monkeypatch.setattr(ffmpeg, "encoder_works", lambda _ff, enc: enc == "h264_qsv")
    assert ffmpeg.pick_encoder(FF, "auto") == "h264_qsv"
    monkeypatch.setattr(ffmpeg, "encoder_works", lambda _ff, _enc: False)
    assert ffmpeg.pick_encoder(FF, "auto") == "libx264"


def test_encoder_probe_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*_a: object, **_k: object) -> None:
        raise subprocess.TimeoutExpired("ffmpeg", 60)

    monkeypatch.setattr(ffmpeg, "run", hang)
    ffmpeg.encoder_works.cache_clear()
    assert not ffmpeg.encoder_works("ffmpeg-timeout", "x")
    ffmpeg.encoder_works.cache_clear()


def test_audio_round_trip_and_frames(media: dict[str, Path], tmp_path: Path) -> None:
    x = ffmpeg.decode_audio(FF, media["tone"], duration_s=0.5)
    assert x.shape == (24000, 2)
    ffmpeg.write_wav(FF, tmp_path / "o.wav", x)
    assert ffmpeg.decode_audio(FF, tmp_path / "o.wav").shape == (24000, 2)
    assert ffmpeg.measure_loudness(FF, media["silence"], -14) is None
    assert float(ffmpeg.measure_loudness(FF, media["tone"], -14)["input_i"]) < 0  # type: ignore[index]
    png = ffmpeg.frame_png(FF, media["clip"], 0.5, 80)
    assert Image.open(io.BytesIO(png)).size == (80, 46)
    assert Image.open(io.BytesIO(ffmpeg.frame_png(FF, media["clip"], 0.1, None))).size == (160, 90)
    with pytest.raises(ffmpeg.FFmpegError, match="no frame"):
        ffmpeg.frame_png(FF, media["clip"], 9.0, None)


def test_split() -> None:
    assert render.split(0, 90, 2, 30) == [(0, 45), (45, 90)]
    assert render.split(0, 20, 8, 30) == [(0, 20)]
    assert render.split(10, 100, 3, 1) == [(10, 40), (40, 70), (70, 100)]


def test_render_in_parallel_segments_with_audio(tmp_path: Path, media: dict[str, Path]) -> None:
    tl = Timeline.model_validate({**TL.model_dump(), "audio": [{"asset": "tone", "role": "voice"}]})
    seen: list[float] = []
    out = tmp_path / "o.mp4"
    result = render.render(spec(tmp_path, tl, {"tone": str(media["tone"])}), out, lambda p, _m: seen.append(p))
    assert result["frames"] == 60 and result["segments"] == 2 and seen[-1] == 0.95
    report = qc.report(FF, FP, out, 1.9, 2.1)
    assert report["pass"], report["gates"]
    assert report["pace"]["moving_pct"] > 90


TEXT_TL = Timeline.model_validate(
    {
        "width": 64,
        "height": 36,
        "duration_f": 30,
        "layers": [{"id": "t", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi", "size": 0.5}}],
    }
)


def invert_cube(path: Path) -> Path:
    """A 2x2x2 inverting LUT, written red index fastest as .cube expects."""
    rows = "\n".join(f"{1 - r} {1 - g} {1 - b}" for b in (0, 1) for g in (0, 1) for r in (0, 1))
    path.write_text(f"LUT_3D_SIZE 2\n{rows}\n", encoding="utf-8")
    return path


def frame_mean(path: Path) -> float:
    png = ffmpeg.frame_png(FF, path, 0.0, None)
    return float(np.asarray(Image.open(io.BytesIO(png)).convert("L")).mean())


def test_render_without_a_grade_is_unchanged(tmp_path: Path) -> None:
    plain, explicit_none = tmp_path / "plain.mp4", tmp_path / "none.mp4"
    first = render.render(spec(tmp_path, TEXT_TL), plain, lambda *_: None)
    second = render.render(spec(tmp_path, TEXT_TL.model_copy(update={"grade": None})), explicit_none, lambda *_: None)
    assert first["graded"] is False and second["graded"] is False
    assert plain.read_bytes() == explicit_none.read_bytes()


def test_render_applies_the_timeline_grade(tmp_path: Path) -> None:
    lut = invert_cube(tmp_path / "invert.cube")
    plain, graded = tmp_path / "plain.mp4", tmp_path / "graded.mp4"
    render.render(spec(tmp_path, TEXT_TL), plain, lambda *_: None)
    result = render.render(spec(tmp_path, TEXT_TL.model_copy(update={"grade": str(lut)})), graded, lambda *_: None)
    assert result["graded"] is True
    # The inverted picture is far brighter than the dark background of the plain one.
    assert frame_mean(graded) > frame_mean(plain) + 100


def test_render_fails_on_an_invalid_grade_lut(tmp_path: Path) -> None:
    bad = tmp_path / "bad.cube"
    bad.write_text("not a lut", encoding="utf-8")
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="grade failed"):
        render.render(spec(tmp_path, TEXT_TL.model_copy(update={"grade": str(bad)})), out, lambda *_: None)
    assert not out.exists()


def test_timeline_grade_requires_an_existing_lut(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="LUT file not found"):
        Timeline.model_validate({**TEXT_TL.model_dump(), "grade": str(tmp_path / "missing.cube")})


def test_render_range_uses_timeline_loudness(tmp_path: Path) -> None:
    tl = TL.model_copy(update={"loudness_lufs": -16.0})
    result = render.render(spec(tmp_path, tl, workers=1, start_f=30, end_f=45), tmp_path / "r.mp4", lambda *_: None)
    assert result["frames"] == 15 and result["segments"] == 1
    with pytest.raises(ValueError, match="empty frame range"):
        render.render(spec(tmp_path, tl, start_f=50, end_f=40), tmp_path / "x.mp4", lambda *_: None)


def test_render_surfaces_worker_crash_and_cancels(tmp_path: Path) -> None:
    broken = Timeline.model_validate(
        {
            "width": 64,
            "height": 36,
            "duration_f": 30,
            "layers": [{"id": "i", "start_f": 0, "end_f": 30, "source": {"kind": "image", "asset": "missing"}}],
        }
    )
    with pytest.raises(RuntimeError, match="render worker failed"):
        render.render(spec(tmp_path, broken, {"missing": "/nope.png"}), tmp_path / "o.mp4", lambda *_: None)

    def cancel(_p: float, _m: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        render.render(spec(tmp_path, TL), tmp_path / "c.mp4", cancel)


def test_render_worker_that_dies_silently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = tmp_path / "w"
    work.mkdir()
    monkeypatch.setattr(render.sys, "executable", "false")  # exits 1 and prints nothing
    with pytest.raises(RuntimeError, match="exit code 1"):
        render.render_video(spec(tmp_path, TL), 0, 30, work, lambda *_: None)


def test_render_segment_and_main_in_process(tmp_path: Path) -> None:
    s = spec(tmp_path, TL)
    render.render_segment(s, 0, 7, tmp_path / "a.mp4", 1)
    (tmp_path / "s.json").write_text(json.dumps(render.dataclasses.asdict(s)))
    render.main([str(tmp_path / "s.json"), "0", "7", str(tmp_path / "b.mp4"), "1", str(tmp_path / "p")])
    assert (tmp_path / "p").read_text() == "7"
    assert ffmpeg.probe(FP, tmp_path / "b.mp4")["streams"][0]["nb_frames"] == "7"
    assert render._done(tmp_path / "missing") == 0


def test_qc_pace_and_flash_definitions() -> None:
    still = np.zeros(90)
    stats = qc.pace_stats(still, np.full(90, 20.0))
    assert stats["moving_pct"] == 0 and stats["longest_still_s"] == pytest.approx(2.97, abs=0.01)
    assert stats["mean_luma"] == 20.0
    cuts = np.zeros(90)
    cuts[[10, 12, 40, 70]] = 30
    s2 = qc.pace_stats(cuts)
    assert s2["hard_cuts_per_min"] == 60.0 and s2["events_per_min"] == 60.0 and "mean_luma" not in s2
    assert qc.pace_stats(np.zeros(1))["moving_pct"] == 0
    luma = np.full(60, 50.0)
    luma[[5, 10, 15, 20]] = 250
    assert qc.flash_scan(luma) == {"flashes": 4, "max_flashes_per_s": 4}
    assert qc.flash_scan(np.full(30, 50.0)) == {"flashes": 0, "max_flashes_per_s": 0}


def test_qc_on_silent_and_vertical_files(tmp_path: Path, media: dict[str, Path]) -> None:
    rep = qc.report(FF, FP, media["silent"])
    assert rep["integrated_lufs"] is None and not rep["gates"]["audio_aac_48k"]
    vertical = tmp_path / "v.mp4"
    subprocess.run(
        [
            FF,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=36x64:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(vertical),
        ],
        check=True,
    )
    vrep = qc.report(FF, FP, vertical)
    assert vrep["black_starts"] and not vrep["gates"]["no_black_over_0.5s"]
    assert qc.loudness(FF, media["tone"])["integrated_lufs"] is not None
    sheet = Image.open(io.BytesIO(qc.contact_sheet(FF, FP, media["clip"], cols=2, rows=1, tile_w=80)))
    assert sheet.size == (168, 48)  # tiles 80x44: round(22.5) is 22
