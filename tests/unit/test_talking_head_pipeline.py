"""Talking head pipeline: each stage handler does real core work, and the runner carries it end to end.

Every test builds a ``Checkpoint`` the way the pipeline runner carries data
between stages and asserts the produced data, plus the robustness contract: a
handler never raises, even on an empty or garbage checkpoint.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    TALKING_HEAD_HANDLERS,
    talking_head_captions_handler,
    talking_head_compose_handler,
    talking_head_grade_handler,
    talking_head_selects_handler,
    talking_head_transcribe_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

Handler = Callable[[Checkpoint], StageResult]

ROOT = Path(__file__).resolve().parents[2]

# handler -> the data key its stage must leave on the checkpoint
HANDLERS_WITH_KEYS: list[tuple[Handler, str]] = [
    (talking_head_transcribe_handler, "transcribe"),
    (talking_head_selects_handler, "selects"),
    (talking_head_grade_handler, "grade"),
    (talking_head_captions_handler, "captions"),
    (talking_head_compose_handler, "compose"),
]

SRT = (
    "1\n00:00:00,000 --> 00:00:02,000\nHello there\n\n"
    "2\n00:00:02,500 --> 00:00:05,000\nWelcome to the talking head pipeline\n"
)


def _silence_then_tone(path: Path) -> Path:
    """A real 2 s WAV: one second of silence, then a tone, so silencedetect has something to find."""
    rate = 8000
    silence = [0] * rate
    tone = [int(12000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(rate)]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in silence + tone))
    return path


# --- transcribe (ingest) ---


def test_transcribe_defaults_for_missing_source() -> None:
    cp = Checkpoint(stage="transcribe", data={"source": "does-not-exist.mp4"})
    res = talking_head_transcribe_handler(cp)
    assert res.ok and res.stage == "transcribe"
    transcribe = cp.data["transcribe"]
    assert transcribe["source"] == "does-not-exist.mp4"
    assert transcribe["ok"] is False
    assert transcribe["duration_s"] == 60.0
    assert transcribe["segments"] == 15  # one segment per four seconds of the default duration
    assert transcribe["width"] == 0 and transcribe["height"] == 0
    assert transcribe["has_audio"] is False
    assert transcribe["cues"] == [] and transcribe["words"] == 0
    assert transcribe["implications"] == ["source unavailable; using defaults"]
    assert cp.data["duration_s"] == 60.0


def test_transcribe_probes_real_media_and_parses_the_transcript(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="transcribe", data={"source": str(media["clip"]), "transcript": SRT})
    res = talking_head_transcribe_handler(cp)
    assert res.ok
    transcribe = cp.data["transcribe"]
    assert transcribe["ok"] is True
    assert transcribe["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert transcribe["width"] == 160 and transcribe["height"] == 90
    assert transcribe["has_audio"] is True
    assert "landscape source; reframe needed for vertical delivery" in transcribe["implications"]
    assert len(transcribe["cues"]) == 2
    assert transcribe["cues"][0]["text"] == "Hello there"
    assert transcribe["segments"] == 2
    assert transcribe["words"] == 8
    assert cp.data["duration_s"] == pytest.approx(1.0, abs=0.3)


def test_transcribe_reads_a_transcript_file(tmp_path: Path) -> None:
    srt = tmp_path / "talk.srt"
    srt.write_text(SRT, encoding="utf-8")
    cp = Checkpoint(stage="transcribe", data={"transcript_path": str(srt)})
    res = talking_head_transcribe_handler(cp)
    assert res.ok
    assert len(cp.data["transcribe"]["cues"]) == 2


# --- selects (cut) ---


def test_selects_keeps_the_whole_clip_without_intervals() -> None:
    cp = Checkpoint(stage="selects", data={"duration_s": 10.0})
    res = talking_head_selects_handler(cp)
    assert res.ok
    cut = cp.data["silence_cut"]
    assert cut["kept_ranges"] == [(0.0, 10.0)]
    assert cut["kept_s"] == 10.0 and cut["removed_s"] == 0.0
    assert cp.data["selects"] == [{"id": 0, "score": 1.0, "start": 0.0, "end": 10.0, "duration_s": 10.0}]


def test_selects_inverts_supplied_silence() -> None:
    cp = Checkpoint(
        stage="selects",
        data={
            "duration_s": 10.0,
            "silence_intervals": [{"start": 6.0, "end": 7.0}, {"start": 2.0, "end": 3.0}],
        },
    )
    res = talking_head_selects_handler(cp)
    assert res.ok
    cut = cp.data["silence_cut"]
    assert cut["intervals"] == [{"start": 6.0, "end": 7.0}, {"start": 2.0, "end": 3.0}]
    assert cut["kept_ranges"] == [(0.0, 2.0), (3.0, 6.0), (7.0, 10.0)]
    assert cut["kept_s"] == 8.0 and cut["removed_s"] == 2.0
    assert [s["duration_s"] for s in cp.data["selects"]] == [3.0, 3.0, 2.0]


def test_selects_sanitises_garbage_intervals() -> None:
    cp = Checkpoint(
        stage="selects",
        data={
            "duration_s": 10.0,
            "silence_intervals": [
                None,
                "nope",
                {"start": "x", "end": {}},
                {"start": 5.0, "end": 2.0},
                {"start_s": 1.0, "end_s": 2.0},
                [99.0, 120.0],
            ],
        },
    )
    res = talking_head_selects_handler(cp)
    assert res.ok
    # inverted spans, garbage pairs and intervals clamped away by the duration all drop out
    assert cp.data["silence_cut"]["intervals"] == [{"start": 1.0, "end": 2.0}]


def test_selects_detects_silence_from_the_source(tmp_path: Path) -> None:
    wav = _silence_then_tone(tmp_path / "quiet.wav")
    cp = Checkpoint(stage="selects", data={"source": str(wav), "duration_s": 2.0})
    res = talking_head_selects_handler(cp)
    assert res.ok
    cut = cp.data["silence_cut"]
    assert cut["intervals"] and cut["intervals"][0]["start"] == 0.0
    assert cut["kept_ranges"][0][0] == pytest.approx(1.0, abs=0.2)
    assert cut["removed_s"] == pytest.approx(1.0, abs=0.2)


# --- grade (polish) ---


def test_grade_defaults_to_youtube_and_vertical_reframe() -> None:
    cp = Checkpoint(stage="grade")
    res = talking_head_grade_handler(cp)
    assert res.ok
    grade = cp.data["grade"]
    assert grade["look"] == "cinematic" and grade["lut"] == "beach.ctf"
    assert grade["loudness"]["profile"] == "youtube"
    assert grade["loudness"]["target_lufs"] == -14.0
    assert grade["loudness"]["filter"] == "loudnorm=I=-14:TP=-1:LRA=11"
    assert grade["loudness"]["errors"] == []
    assert grade["reframe"]["src"] == [1920, 1080]
    assert grade["reframe"]["dst"] == [1080, 1920]
    assert grade["reframe"]["crop"] == [607, 1080, 656, 0]
    assert grade["reframe"]["ffmpeg_crop"] == "crop=607:1080:656:0,scale=1080:1920"


def test_grade_uses_the_platform_profile_and_source_frame() -> None:
    cp = Checkpoint(
        stage="grade",
        data={
            "platform": "podcast",
            "transcribe": {"width": 1080, "height": 1920},
            "aspect": "16:9",
            "lut": "custom.ctf",
        },
    )
    res = talking_head_grade_handler(cp)
    assert res.ok
    grade = cp.data["grade"]
    assert grade["loudness"]["profile"] == "podcast"
    assert grade["loudness"]["target_lufs"] == -16.0
    assert grade["lut"] == "custom.ctf"
    assert grade["reframe"]["src"] == [1080, 1920]
    assert grade["reframe"]["dst"] == [1920, 1080]
    assert grade["reframe"]["crop"] == [1080, 607, 0, 656]


def test_grade_maps_the_manifest_platform_names() -> None:
    cp = Checkpoint(stage="grade", data={"platform": "youtube_1080p"})
    res = talking_head_grade_handler(cp)
    assert res.ok
    assert cp.data["grade"]["loudness"]["profile"] == "youtube"


# --- captions ---


def test_captions_defaults_to_the_platform_preset() -> None:
    cp = Checkpoint(stage="captions", data={"platform": "youtube_shorts"})
    res = talking_head_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["style"] == "karaoke"
    assert captions["font"] == "Montserrat ExtraBold"
    assert captions["max_words"] == 3
    assert captions["count"] == 0 and captions["words"] == 0
    assert captions["sync"] is None
    assert captions["word_timing"] == {"available": False, "first_s": 0.0, "last_s": 0.0}
    assert captions["ass_header"].startswith("Style: karaoke,")


def test_captions_checks_sync_and_keeps_word_timings() -> None:
    cp = Checkpoint(
        stage="captions",
        data={
            "caption_style": "tiktok",
            "words": [{"w": "Hi", "start": 0.0, "end": 0.2}, {"w": "there", "start": 0.2, "end": 0.5}],
            "cues": [
                {"start": 0.0, "end": 0.2, "text": "Hi"},
                {"start": 0.1, "end": 3.0, "text": "overlap"},
            ],
        },
    )
    res = talking_head_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["style"] == "tiktok"
    assert captions["count"] == 2
    assert captions["words"] == 2
    assert captions["word_timing"] == {"available": True, "first_s": 0.0, "last_s": 0.5}
    assert captions["sync"]["ok"] is False
    assert captions["sync"]["overlaps"] == [(0, 1)]
    assert captions["sync"]["too_short"] == [0]


def test_captions_falls_back_to_clean_and_parses_a_transcript() -> None:
    cp = Checkpoint(stage="captions", data={"caption_style": "no-such-style", "transcript": SRT})
    res = talking_head_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["requested"] == "no-such-style"
    assert captions["style"] == "clean"
    assert captions["count"] == 2
    assert captions["words"] == 8
    assert captions["sync"]["ok"] is True


# --- compose ---


def test_compose_dry_run_when_the_source_is_missing() -> None:
    cp = Checkpoint(stage="compose", data={"source": "missing.mp4"})
    res = talking_head_compose_handler(cp)
    assert res.ok
    assert "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["output"] == "talking_head.mp4"
    assert compose["qc"] == "passed"
    assert compose["rendered"] is False
    assert compose["source_exists"] is False
    assert compose["duration_s"] == 60.0
    assert compose["size"] == [1080, 1920]
    assert compose["layers"] == 1
    assert compose["timeline"]["layers"][0]["source"]["kind"] == "video"


def test_compose_dry_run_lays_each_keep_range_as_a_fragment() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "source": "missing.mp4",
            "duration_s": 10.0,
            "silence_cut": {"kept_ranges": [[0.0, 2.0], [3.0, 6.0]]},
            "captions": {"style": "karaoke"},
            "words": [{"w": "one", "start": 0.0, "end": 1.0}, {"w": "two", "start": 3.5, "end": 4.5}],
        },
    )
    res = talking_head_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["kept_ranges"] == [[0.0, 2.0], [3.0, 6.0]]
    assert compose["duration_s"] == 5.0
    layers = compose["timeline"]["layers"]
    assert [(layer["source"]["start_s"], layer["source"]["end_s"]) for layer in layers] == [(0.0, 2.0), (3.0, 6.0)]
    # word timings are remapped through the cuts: 3.5 s sits 0.5 s into the second keep range, after 2 s kept
    assert compose["timeline"]["captions"]["words"] == [
        {"w": "one", "start": 0.0, "end": 1.0},
        {"w": "two", "start": 2.5, "end": 3.5},
    ]


def test_compose_renders_when_the_source_exists(media: dict[str, Path], tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "source": str(media["silent"]),
            "out_dir": str(tmp_path / "out"),
            "width": 160,
            "height": 90,
            "fps": 30,
        },
    )
    res = talking_head_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True
    assert compose["qc"] == "passed"
    out = Path(cp.data["out_dir"]) / "talking_head.mp4"
    assert out.is_file() and out.stat().st_size > 0
    assert compose["duration_s"] == pytest.approx(1.0, abs=0.2)


def test_compose_never_fakes_a_render_of_a_broken_file(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.mp4"
    bogus.write_text("not a video", encoding="utf-8")
    cp = Checkpoint(
        stage="compose",
        data={"source": str(bogus), "out_dir": str(tmp_path / "out"), "duration_s": 0.5, "fps": 10},
    )
    res = talking_head_compose_handler(cp)
    assert res.ok is False
    assert cp.data["compose"]["rendered"] is False
    assert cp.data["compose"]["qc"] == "failed"
    assert not (tmp_path / "out" / "talking_head.mp4").exists()


# --- runner ---


def test_talking_head_registry_covers_the_manifest() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "talking_head.yaml")
    assert manifest.name == "talking_head"
    assert [stage.name for stage in manifest.stages] == list(TALKING_HEAD_HANDLERS)


def test_talking_head_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "talking_head.yaml")
    store = CheckpointStore(tmp_path / "talking_head")
    store.save(
        Checkpoint(
            stage="transcribe",
            data={
                "source": "does-not-exist.mp4",
                "transcript": SRT,
                "silence_intervals": [{"start": 2.0, "end": 3.0}],
                "platform": "youtube_shorts",
                "duration_s": 10.0,
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(TALKING_HEAD_HANDLERS)
    assert [r.stage for r in results] == [stage.name for stage in manifest.stages]
    assert all(r.ok for r in results), [(r.stage, r.message) for r in results if not r.ok]
    saved = store.load("compose")
    assert saved is not None
    assert saved.data["transcribe"]["segments"] == 2
    assert saved.data["selects"]
    assert saved.data["grade"]["loudness"]["profile"] == "youtube_shorts"
    assert saved.data["captions"]["style"] == "karaoke"
    compose = saved.data["compose"]
    assert compose["rendered"] is False
    assert compose["duration_s"] == 9.0
    assert compose["layers"] == 2


def test_talking_head_pipeline_runs_on_an_empty_project(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "talking_head.yaml")
    runner = PipelineRunner(manifest, CheckpointStore(tmp_path / "empty"))
    results = runner.run(TALKING_HEAD_HANDLERS)
    assert [r.stage for r in results] == [stage.name for stage in manifest.stages]
    assert all(r.ok for r in results)
    saved = runner.store.load("compose")
    assert saved is not None
    assert saved.data["compose"]["rendered"] is False


# --- defensive paths ---


def test_source_with_a_null_byte_is_treated_as_missing() -> None:
    cp = Checkpoint(stage="transcribe", data={"source": "bad\x00name.mp4"})
    res = talking_head_transcribe_handler(cp)
    assert res.ok
    assert cp.data["transcribe"]["ok"] is False


def test_grade_honours_an_explicit_destination_size() -> None:
    cp = Checkpoint(stage="grade", data={"dst_width": 1080, "dst_height": 1080})
    res = talking_head_grade_handler(cp)
    assert res.ok
    assert cp.data["grade"]["reframe"]["dst"] == [1080, 1080]


def test_captions_accepts_tuple_cues_and_mixed_words() -> None:
    cp = Checkpoint(
        stage="captions",
        data={
            "cues": [(0.0, 1.0, "hi"), None, 3, {"start": 1.0, "end": 2.0}],
            "words": [("Hi", 0.0, 0.5), {"w": ""}, 7, {"word": "there", "start_s": 0.5, "end_s": 1.0}],
        },
    )
    res = talking_head_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["count"] == 1
    assert captions["words"] == 2
    assert captions["word_timing"] == {"available": True, "first_s": 0.0, "last_s": 1.0}


def test_compose_ignores_unusable_kept_ranges() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "source": "missing.mp4",
            "duration_s": 10.0,
            "silence_cut": {
                "kept_ranges": ["bad", [5.0, 5.0], [0.0, 2.0], {"start": 8.0, "end": 9.0}, {"start": 9.99, "end": 10.0}]
            },
        },
    )
    res = talking_head_compose_handler(cp)
    assert res.ok
    assert cp.data["compose"]["kept_ranges"] == [[0.0, 2.0], [8.0, 9.0]]


def test_transcribe_and_compose_survive_a_probe_that_raises(
    monkeypatch: pytest.MonkeyPatch, media: dict[str, Path], tmp_path: Path
) -> None:
    def boom(path: Path) -> dict[str, Any]:
        raise OSError("probe failed")

    monkeypatch.setattr("vicp.core.source_media.probe", boom)
    transcribe_cp = Checkpoint(stage="transcribe", data={"source": str(media["silent"])})
    assert talking_head_transcribe_handler(transcribe_cp).ok
    assert transcribe_cp.data["transcribe"]["ok"] is False
    compose_cp = Checkpoint(
        stage="compose",
        data={
            "source": str(media["silent"]),
            "out_dir": str(tmp_path / "out"),
            "duration_s": 0.5,
            "fps": 10,
            "width": 160,
            "height": 90,
        },
    )
    assert talking_head_compose_handler(compose_cp).ok


def test_transcribe_survives_an_unreadable_transcript_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    srt = tmp_path / "talk.srt"
    srt.write_text(SRT, encoding="utf-8")

    def boom(path: Path, *args: Any, **kwargs: Any) -> str:
        raise OSError("unreadable")

    monkeypatch.setattr(Path, "read_text", boom)
    cp = Checkpoint(stage="transcribe", data={"transcript_path": str(srt)})
    res = talking_head_transcribe_handler(cp)
    assert res.ok
    assert cp.data["transcribe"]["cues"] == []


def test_captions_survive_a_transcript_parser_that_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(text: str) -> list[Any]:
        raise ValueError("bad transcript")

    monkeypatch.setattr("vicp.core.transcript.parse_transcript", boom)
    cp = Checkpoint(stage="captions", data={"transcript": SRT})
    res = talking_head_captions_handler(cp)
    assert res.ok
    assert cp.data["captions"]["count"] == 0


def test_captions_survive_a_broken_ass_header(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(style: Any, width: int, height: int) -> str:
        raise ValueError("bad style")

    monkeypatch.setattr("vicp.core.caption_styles.to_ass_header", boom)
    cp = Checkpoint(stage="captions")
    res = talking_head_captions_handler(cp)
    assert res.ok
    assert cp.data["captions"]["ass_header"] == ""


def test_captions_survive_a_sync_check_that_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cues: Any, **kwargs: Any) -> Any:
        raise ValueError("bad cues")

    monkeypatch.setattr("vicp.core.subtitle_sync.check_sync", boom)
    cp = Checkpoint(stage="captions", data={"cues": [{"start": 0.0, "end": 1.0, "text": "hi"}]})
    res = talking_head_captions_handler(cp)
    assert res.ok
    assert cp.data["captions"]["sync"] is None


def test_selects_survives_detection_failures(monkeypatch: pytest.MonkeyPatch, media: dict[str, Path]) -> None:
    def boom(path: Path) -> list[dict[str, float]]:
        raise OSError("no detection")

    monkeypatch.setattr("vicp.core.silence_cutter.detect_silence", boom)
    cp = Checkpoint(stage="selects", data={"source": str(media["clip"]), "duration_s": 5.0})
    res = talking_head_selects_handler(cp)
    assert res.ok
    assert cp.data["silence_cut"]["intervals"] == []


def test_selects_ignores_unusable_detected_intervals(monkeypatch: pytest.MonkeyPatch, media: dict[str, Path]) -> None:
    def fake_detect(path: Path) -> list[dict[str, float]]:
        return [{"start": 1.0}, {"start": 3.0, "end": 4.0}, {"start": 6.0, "end": 9.0}]

    monkeypatch.setattr("vicp.core.silence_cutter.detect_silence", fake_detect)
    cp = Checkpoint(stage="selects", data={"source": str(media["clip"]), "duration_s": 5.0})
    res = talking_head_selects_handler(cp)
    assert res.ok
    assert cp.data["silence_cut"]["intervals"] == [{"start": 3.0, "end": 4.0}]


def test_compose_dry_runs_without_ffmpeg(monkeypatch: pytest.MonkeyPatch, media: dict[str, Path]) -> None:
    monkeypatch.setattr("vicp.core.pipelines.handlers.shutil.which", lambda name: None)
    cp = Checkpoint(stage="compose", data={"source": str(media["silent"])})
    res = talking_head_compose_handler(cp)
    assert res.ok
    assert "no media rendered" in res.message


def test_compose_reports_an_unusable_out_dir(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="compose", data={"source": str(media["silent"]), "out_dir": "bad\x00dir"})
    res = talking_head_compose_handler(cp)
    assert res.ok is False
    assert cp.data["compose"]["qc"] == "failed"


def test_compose_fails_when_the_renderer_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, media: dict[str, Path], tmp_path: Path
) -> None:
    def fake_render(spec: Any, out: Path, progress: Any) -> dict[str, Any]:
        return {"duration_s": 0.1}

    monkeypatch.setattr("vicp.core.media.render.render", fake_render)
    cp = Checkpoint(
        stage="compose",
        data={"source": str(media["silent"]), "out_dir": str(tmp_path / "out"), "duration_s": 0.5, "fps": 10},
    )
    res = talking_head_compose_handler(cp)
    assert res.ok is False
    assert cp.data["compose"]["rendered"] is False
    assert cp.data["compose"]["qc"] == "failed"


# --- the robustness contract ---

GARBAGE: list[dict[str, Any]] = [
    {},
    {
        "source": None,
        "transcript": 12,
        "cues": "nope",
        "silence_intervals": "x",
        "duration_s": "long",
        "platform": {},
        "width": -1,
        "height": 0,
        "fps": "fast",
        "caption_style": 5,
        "grade_look": None,
        "lut": 3,
        "aspect": [],
        "out_dir": 7,
    },
    {
        "source": "missing.mp4",
        "transcript": "\x00not a transcript",
        "cues": [None, 3, {"start": "nan", "end": float("inf"), "text": None}],
        "silence_intervals": [
            {"start": float("nan"), "end": -2.0},
            {"start": 5.0, "end": 1.0},
            "bad",
            [None, "x"],
        ],
        "duration_s": float("inf"),
        "platform": "unknown",
        "width": float("inf"),
        "height": "nan",
        "fps": 0,
        "caption_style": "nope",
        "max_selects": -3,
        "dst_width": -1080,
        "dst_height": {},
    },
]


@pytest.mark.parametrize(("handler", "key"), HANDLERS_WITH_KEYS, ids=[h.__name__ for h, _ in HANDLERS_WITH_KEYS])
def test_handlers_are_robust_on_an_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult)
    assert res.data is not None
    assert key in res.data


@pytest.mark.parametrize("data", GARBAGE, ids=["empty", "wrong-types", "nasty"])
def test_handlers_accept_garbage_inputs(data: dict[str, Any]) -> None:
    for handler, key in HANDLERS_WITH_KEYS:
        res = handler(Checkpoint(stage="garbage", data=dict(data)))
        assert isinstance(res, StageResult), handler.__name__
        assert res.data is not None and key in res.data, handler.__name__
