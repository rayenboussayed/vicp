"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest12.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every suggested API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first, and all of them
were already covered: ``decision_log.DecisionLog`` (``test_memory_latest7.py``,
and ``audit.DecisionLog`` in ``test_memory_latest11.py``),
``job_events.JobEventLog`` (``test_memory_latest7.py``),
``media.captions.CaptionTrack`` and ``film.vtt.parse_vtt``
(``test_memory_last.py``), ``backlot_board.update_stage`` and
``audio_dsp.resample_sinc`` (``test_memory_final.py``) and
``svg_scene.validate`` (``test_memory_latest4.py``); ``text_layout`` has no
public ``justify`` - only the private ``_justify_line``, inside the already
covered ``layout_block`` path. What remains here is uncovered:
``enhance.onnx_runner`` helpers, ``pipelines.runner``, the
``pipelines.handlers`` coercion helpers, ``voice_enroll_upload``,
``color_grade``, ``media.finish`` and ``audio_enhance``.
"""

from __future__ import annotations

import gc
import subprocess
import tracemalloc
import weakref
from pathlib import Path

import pytest

MIB = 1024 * 1024


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _make_clip(path: Path) -> None:
    """A 0.4 s 32x32 clip with both a video and an audio stream."""
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=32x32:rate=10:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ]
    )


def _make_tone(path: Path) -> None:
    _run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:duration=0.4", str(path)])


def test_onnx_runner_helpers_do_not_grow_memory(tmp_path: Path) -> None:
    from PIL import Image

    from vicp.core.enhance.onnx_runner import (
        ENHANCE_MODELS,
        ModelSpec,
        available_models,
        model_info,
        model_path,
        run_onnx,
    )

    names = available_models()
    assert names == sorted(ENHANCE_MODELS)  # warm-up
    assert model_info("u2net") is not None
    assert model_info("nope") is None

    probe = ModelSpec("probe", "org/probe", "onnx/model.onnx")
    spec_ref = weakref.ref(probe)
    del probe
    gc.collect()

    image = Image.new("RGB", (8, 8), (10, 20, 30))
    tracemalloc.start()
    for index in range(2000):
        name = names[index % len(names)]
        info = model_info(name)
        assert info is not None and info["name"] == name
        spec = ENHANCE_MODELS[name]
        local = model_path(spec, tmp_path / f"cache{index % 3}")
        assert local.name == Path(spec.filename).name
        # Weights are never downloaded in tests, so the run falls back to None.
        assert run_onnx(image, spec, tmp_path / "cache") is None
    _, peak = tracemalloc.get_traced_memory()
    del info, local, spec
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert spec_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_pipeline_runner_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.pipelines.checkpoint import CheckpointStore
    from vicp.core.pipelines.manifest import PipelineManifest, Stage
    from vicp.core.pipelines.runner import PipelineRunner, StageResult

    manifest = PipelineManifest(
        name="memory13",
        stages=[Stage(name="plan"), Stage(name="render", produces=["clip"]), Stage(name="gate", human_gate=True)],
    )
    store = CheckpointStore(tmp_path / "state")
    handlers = {
        "plan": lambda cp: StageResult(stage="plan", ok=True, message="plan", data={"n": 1}),
        "render": lambda cp: StageResult(stage="render", ok=True, message="render", data={"clip": {"id": "c1"}}),
        "gate": lambda cp: StageResult(stage="gate", ok=True, message="gate"),
    }
    runner = PipelineRunner(manifest, store)
    assert [r.stage for r in runner.run(handlers)] == ["plan", "render", "gate"]  # warm-up

    probe = StageResult(stage="probe", ok=True)
    result_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(300):
        results = runner.run(handlers, stop_on_gate=bool(index % 2))
        assert [r.stage for r in results] == ["plan", "render", "gate"]
        assert all(r.ok for r in results)
    _, peak = tracemalloc.get_traced_memory()
    del results
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert store.load("gate") is not None
    assert result_ref() is None
    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_pipeline_handler_helpers_do_not_grow_memory() -> None:
    from vicp.core.pipelines.handlers import (
        _as_float,
        _as_int,
        _asset_name,
        _beat_times,
        _cue_tuples,
        _finite_numbers,
        _items,
        _line_numbers,
        _mapping,
        _publish_platform,
        _shot_key,
        _storyboard_shots,
        _word_cues,
    )

    assert _as_float("1.5") == 1.5  # warm-up
    assert _as_int("x", 7) == 7
    assert _mapping({"a": 1}) == {"a": 1}
    assert _items([1, 2]) == [1, 2]
    assert _asset_name("shot 1/2") == "shot_1_2"
    assert _line_numbers("10 apples, 2.5 kg") == ["10", "2.5"]
    assert _finite_numbers([1, float("nan"), True, "2"]) == [1.0]
    assert _beat_times([2, 1, 2, -1, "x"]) == [1.0, 2.0]
    assert _storyboard_shots({"scenes": [{"id": 1}, "x"]}) == [{"id": 1}]
    assert _shot_key({"index": 3}, 0) == "3"
    assert _publish_platform("youtube_shorts") == "youtube"
    assert _cue_tuples([{"start": 0, "end": 1, "text": "hi"}, "x"]) == [(0.0, 1.0, "hi")]
    assert len(_word_cues([{"w": f"w{i}", "start": i, "end": i + 1} for i in range(10)])) == 2

    tracemalloc.start()
    for index in range(2000):
        assert _as_float(str(index)) == float(index)
        assert _as_float(object(), 2.5) == 2.5
        assert _as_int(str(index)) == index
        assert _as_int([], 7) == 7
        assert _mapping({"a": index}) == {"a": index}
        assert _mapping([1]) == {}
        assert _items([index]) == [index]
        assert _items((index,)) == []
        assert _asset_name(f"shot {index}/x") == f"shot_{index}_x"
        assert _line_numbers(f"{index} apples and 2.5 kg") == [str(index), "2.5"]
        assert _finite_numbers([index, float("inf"), True, "2"]) == [float(index)]
        assert _beat_times([index, 1, index, -1, "x"]) == sorted({1.0, round(float(index), 3)})
        assert _storyboard_shots({"shots": [{"index": index}, "x"]}) == [{"index": index}]
        assert _shot_key({"id": index}, 0) == str(index)
        assert _shot_key({}, index) == str(index)
        assert _publish_platform("tiktok_ads") == "tiktok"
        cues = _cue_tuples([{"start": index, "end": index + 1, "text": "hi"}, {"text": ""}])
        assert cues == [(float(index), float(index + 1), "hi")]
        words = _word_cues([{"w": f"w{i}", "start": i, "end": i + 1} for i in range(10)])
        assert len(words) == 2
    _, peak = tracemalloc.get_traced_memory()
    del cues, words
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_enroll_voice_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.db import Store
    from vicp.core.uploads import UploadStore
    from vicp.core.voice_enroll_upload import enroll_voice

    store = Store(tmp_path / "enroll.db")
    uploads = UploadStore(tmp_path / "uploads", store)
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"RIFF" + b"\x00" * 60)
    assert enroll_voice(uploads, "s0", "warm.wav", sample)["ok"] is True  # warm-up

    tracemalloc.start()
    for index in range(300):
        result = enroll_voice(uploads, f"session{index % 3}", f"voice{index % 4}.wav", sample)
        assert result["ok"] is True and result["size"] == sample.stat().st_size
        missing = enroll_voice(uploads, "session0", "missing.wav", tmp_path / "missing.wav")
        assert missing["ok"] is False and "sample not found" in missing["error"]
    _, peak = tracemalloc.get_traced_memory()
    del result, missing
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    store.close()

    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_color_grade_lut_does_not_grow_memory(tmp_path: Path) -> None:
    import numpy as np

    from vicp.core.color_grade import _cube1d_text, _cube_text, _transfer_curve, apply_lut

    clip = tmp_path / "clip.mp4"
    _run_ffmpeg(["-f", "lavfi", "-i", "testsrc=size=32x32:rate=10:duration=0.4", "-pix_fmt", "yuv420p", str(clip)])
    size = 2
    table = np.zeros((size, size, size, 3), dtype=np.float32)
    for b in range(size):
        for g in range(size):
            for r in range(size):
                table[b, g, r] = (r / (size - 1), g / (size - 1), b / (size - 1))
    lut = tmp_path / "identity.cube"
    lut.write_text(_cube_text(table), encoding="utf-8")
    out = tmp_path / "out.mp4"

    assert apply_lut(clip, lut, out)["ok"] is True  # warm-up
    assert _transfer_curve("sdr") is None
    assert _transfer_curve("hlg").shape == (1024,)

    tracemalloc.start()
    for index in range(1000):
        assert _transfer_curve("sdr") is None
        curve = _transfer_curve("pq" if index % 2 else "hlg")
        assert curve is not None and curve.shape == (1024,)
        assert _cube1d_text(curve).startswith("LUT_1D_SIZE 1024")
        with pytest.raises(ValueError, match="input_transfer must be one of"):
            apply_lut(clip, lut, out, input_transfer="srgb")
        broken = apply_lut(clip, tmp_path / "missing.cube", out)
        assert broken["ok"] is False and "lut not found" in broken["error"]
        if index % 250 == 0:
            assert apply_lut(clip, lut, out, input_transfer="hlg")["ok"] is True
            assert apply_lut(clip, lut, out)["ok"] is True
    _, peak = tracemalloc.get_traced_memory()
    del curve, broken
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_media_finish_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.media.finish import apply_audio_mix, apply_reframe, apply_silence_cut

    clip = tmp_path / "clip.mp4"
    _make_clip(clip)
    tone = tmp_path / "tone.wav"
    _make_tone(tone)
    out = tmp_path / "out.mp4"

    assert apply_reframe(clip, out, "crop=32:32:0:0")["ok"] is True  # warm-up
    assert apply_silence_cut(clip, out, [(0.0, 0.2)])["ok"] is True
    assert apply_audio_mix(clip, [(str(tone), -3.0)], out)["ok"] is True

    tracemalloc.start()
    for index in range(1000):
        empty_cut = apply_silence_cut(clip, out, [])
        assert empty_cut["ok"] is False and empty_cut["error"] == "no kept ranges"
        empty_mix = apply_audio_mix(clip, [], out)
        assert empty_mix["ok"] is False and empty_mix["error"] == "no tracks"
        if index % 250 == 0:
            assert apply_reframe(clip, out, f"crop=32:32:{index % 2}:0")["ok"] is True
            assert apply_silence_cut(clip, out, [(0.0, 0.2)])["ok"] is True
            assert apply_audio_mix(clip, [(str(tone), -6.0)], out)["ok"] is True
    _, peak = tracemalloc.get_traced_memory()
    del empty_cut, empty_mix
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 16 * MIB
    assert current < 8 * MIB


def test_audio_enhance_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.audio_enhance import enhance

    tone = tmp_path / "tone.wav"
    _make_tone(tone)
    out = tmp_path / "out.wav"
    assert enhance(tone, out)["ok"] is True  # warm-up

    tracemalloc.start()
    for index in range(20):
        result = enhance(tone, out, denoise=bool(index % 2), normalize_lufs=-16.0 - index % 3)
        assert result["ok"] is True and result["returncode"] == 0
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 10 * MIB
    assert current < 5 * MIB
