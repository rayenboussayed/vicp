"""Vlog pipeline: each stage handler does real core work, and the runner carries it end to end.

Every test builds a ``Checkpoint`` the way the pipeline runner carries data
between stages and asserts the produced data, plus the robustness contract: a
handler never raises, even on an empty or garbage checkpoint.
"""

from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    VLOG_HANDLERS,
    vlog_beats_handler,
    vlog_captions_handler,
    vlog_chapters_handler,
    vlog_compose_handler,
    vlog_ingest_handler,
    vlog_loudness_handler,
    vlog_silence_cut_handler,
    vlog_thumbnail_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

Handler = Callable[[Checkpoint], StageResult]

ROOT = Path(__file__).resolve().parents[2]

# handler -> the data key its stage must leave on the checkpoint
HANDLERS_WITH_KEYS: list[tuple[Handler, str]] = [
    (vlog_ingest_handler, "ingest"),
    (vlog_silence_cut_handler, "silence_cut"),
    (vlog_beats_handler, "beat_grid"),
    (vlog_captions_handler, "captions"),
    (vlog_thumbnail_handler, "thumbnail"),
    (vlog_chapters_handler, "chapters"),
    (vlog_loudness_handler, "loudness"),
    (vlog_compose_handler, "compose"),
]

CUES = [
    {"start": 0.0, "end": 3.0, "text": "Welcome to my vlog"},
    {"start": 40.0, "end": 44.0, "text": "Making coffee"},
    {"start": 45.0, "end": 49.0, "text": "Then the market"},
    {"start": 100.0, "end": 104.0, "text": "Wrapping up"},
]


def _click_wav(path: Path, bpm: float = 120.0, seconds: float = 4.0) -> Path:
    """Write a real click-track WAV so beat detection has onsets to find."""
    rate = 8000
    period = int(rate * 60.0 / bpm)
    burst = max(1, rate // 200)  # 5 ms click
    samples = [0] * int(rate * seconds)
    for start in range(0, len(samples) - burst, period):
        samples[start : start + burst] = [20000] * burst
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))
    return path


# --- ingest ---


def test_vlog_ingest_defaults_for_missing_source() -> None:
    cp = Checkpoint(stage="ingest", data={"source": "does-not-exist.mp4"})
    res = vlog_ingest_handler(cp)
    assert res.ok and res.stage == "ingest"
    ingest = cp.data["ingest"]
    assert ingest["source"] == "does-not-exist.mp4"
    assert ingest["ok"] is False
    assert ingest["duration_s"] == 60.0
    assert ingest["width"] == 0 and ingest["height"] == 0
    assert ingest["has_audio"] is False
    assert ingest["implications"] == ["source unavailable; using defaults"]
    assert cp.data["duration_s"] == 60.0


def test_vlog_ingest_probes_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="ingest", data={"source": str(media["clip"])})
    res = vlog_ingest_handler(cp)
    assert res.ok
    ingest = cp.data["ingest"]
    assert ingest["ok"] is True
    assert ingest["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert ingest["width"] == 160 and ingest["height"] == 90
    assert ingest["has_audio"] is True
    assert "landscape source; reframe needed for vertical delivery" in ingest["implications"]


# --- silence cut ---


def test_vlog_silence_cut_inverts_intervals() -> None:
    cp = Checkpoint(
        stage="silence_cut",
        data={
            "duration_s": 100.0,
            "silence_intervals": [{"start": 40.0, "end": 50.0}, {"start": 10.0, "end": 20.0}],
        },
    )
    res = vlog_silence_cut_handler(cp)
    assert res.ok
    cut = cp.data["silence_cut"]
    assert cut["kept_ranges"] == [(0.0, 10.0), (20.0, 40.0), (50.0, 100.0)]
    assert cut["kept_s"] == pytest.approx(80.0)
    assert cut["removed_s"] == pytest.approx(20.0)


def test_vlog_silence_cut_without_intervals_keeps_whole_clip() -> None:
    cp = Checkpoint(stage="silence_cut", data={"duration_s": 5.0})
    res = vlog_silence_cut_handler(cp)
    assert res.ok
    assert cp.data["silence_cut"]["kept_ranges"] == [(0.0, 5.0)]
    assert cp.data["silence_cut"]["removed_s"] == 0.0


# --- beats ---


def test_vlog_beats_keeps_existing_grid_without_music() -> None:
    cp = Checkpoint(
        stage="beats",
        data={"beat_grid": {"bpm": 120.0, "beats_s": [0.0, 0.5, "x", 1.0], "confidence": 0.9}},
    )
    res = vlog_beats_handler(cp)
    assert res.ok
    assert cp.data["beat_grid"] == {"bpm": 120.0, "beats_s": [0.0, 0.5, 1.0], "confidence": 0.9}


def test_vlog_beats_defaults_to_an_empty_grid() -> None:
    cp = Checkpoint(stage="beats")
    res = vlog_beats_handler(cp)
    assert res.ok
    assert cp.data["beat_grid"] == {"bpm": 0.0, "beats_s": [], "confidence": 0.0}


def test_vlog_beats_detects_a_music_file(tmp_path: Path) -> None:
    wav = _click_wav(tmp_path / "clicks.wav")
    cp = Checkpoint(
        stage="beats",
        data={"music_path": str(wav), "beat_grid": {"bpm": 60.0, "beats_s": [0.0], "confidence": 0.1}},
    )
    res = vlog_beats_handler(cp)
    assert res.ok
    grid = cp.data["beat_grid"]
    assert grid["bpm"] == pytest.approx(120.0, rel=0.05)
    assert len(grid["beats_s"]) >= 4
    assert grid["confidence"] > 0.0


# --- captions ---


def test_vlog_captions_resolves_style_and_flags_overlap() -> None:
    cp = Checkpoint(
        stage="captions",
        data={
            "caption_style": "karaoke",
            "cues": [
                {"start": 0.0, "end": 2.0, "text": "hello"},
                {"start": 1.0, "end": 3.0, "text": "overlap"},
            ],
        },
    )
    res = vlog_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["style"] == "karaoke"
    assert captions["font"] == "Montserrat ExtraBold"
    assert captions["max_words"] == 3
    assert captions["cues"] == 2
    assert captions["sync"]["ok"] is False
    assert captions["sync"]["overlaps"] == [(0, 1)]


def test_vlog_captions_falls_back_to_clean_for_unknown_style() -> None:
    cp = Checkpoint(stage="captions", data={"caption_style": "no-such-style"})
    res = vlog_captions_handler(cp)
    assert res.ok
    assert cp.data["captions"]["style"] == "clean"
    assert cp.data["captions"]["sync"]["ok"] is True


# --- thumbnail ---


def test_vlog_thumbnail_prefers_the_scene_midpoint_nearest_the_poster_point() -> None:
    cp = Checkpoint(stage="thumbnail", data={"duration_s": 100.0, "scenes": [(0.0, 20.0), (30.0, 50.0)]})
    res = vlog_thumbnail_handler(cp)
    assert res.ok
    thumb = cp.data["thumbnail"]
    assert thumb["candidates"] == [10.0, 40.0]
    assert thumb["chosen_s"] == 40.0
    assert thumb["score"] == pytest.approx(0.9)
    assert "30%" in thumb["reason"]


def test_vlog_thumbnail_without_scenes_uses_even_candidates() -> None:
    cp = Checkpoint(stage="thumbnail", data={"duration_s": 10.0})
    res = vlog_thumbnail_handler(cp)
    assert res.ok
    assert cp.data["thumbnail"]["candidates"] == [1.0, 3.0, 5.0, 7.0, 9.0]
    assert cp.data["thumbnail"]["chosen_s"] == 3.0
    assert cp.data["thumbnail"]["score"] == pytest.approx(1.0)


# --- chapters ---


def test_vlog_chapters_groups_cues_and_renders_timestamps() -> None:
    cp = Checkpoint(stage="chapters", data={"cues": CUES})
    res = vlog_chapters_handler(cp)
    assert res.ok
    chapters = cp.data["chapters"]
    assert chapters["chapters"] == [
        {"start_s": 0.0, "title": "Welcome to my vlog"},
        {"start_s": 40.0, "title": "Making coffee"},
        {"start_s": 100.0, "title": "Wrapping up"},
    ]
    assert chapters["count"] == 3
    assert chapters["timestamps"].splitlines() == [
        "0:00 Welcome to my vlog",
        "0:40 Making coffee",
        "1:40 Wrapping up",
    ]


def test_vlog_chapters_without_cues_is_empty() -> None:
    cp = Checkpoint(stage="chapters")
    res = vlog_chapters_handler(cp)
    assert res.ok
    assert cp.data["chapters"] == {"chapters": [], "timestamps": "", "count": 0}


# --- loudness ---


def test_vlog_loudness_uses_the_platform_profile() -> None:
    cp = Checkpoint(stage="loudness", data={"platform": "podcast"})
    res = vlog_loudness_handler(cp)
    assert res.ok
    loudness = cp.data["loudness"]
    assert loudness["profile"] == "podcast"
    assert loudness["target_lufs"] == -16.0
    assert loudness["filter"] == "loudnorm=I=-16:TP=-1:LRA=11"
    assert loudness["errors"] == []


def test_vlog_loudness_falls_back_to_youtube() -> None:
    cp = Checkpoint(stage="loudness", data={"platform": "myspace"})
    res = vlog_loudness_handler(cp)
    assert res.ok
    assert cp.data["loudness"]["profile"] == "youtube"
    assert cp.data["loudness"]["filter"] == "loudnorm=I=-14:TP=-1:LRA=11"


# --- compose ---


def test_vlog_compose_assembles_the_edit_summary() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "ingest": {"source": "trip.mp4"},
            "duration_s": 100.0,
            "silence_cut": {"kept_ranges": [(0.0, 80.0)], "kept_s": 80.0},
            "beat_grid": {"bpm": 120.0, "beats_s": [0.0, 0.5, 1.0], "confidence": 0.9},
            "captions": {"style": "karaoke", "cues": 4, "sync": {"ok": True}},
            "thumbnail": {"chosen_s": 40.0},
            "chapters": {"count": 3},
            "loudness": {"profile": "youtube", "filter": "loudnorm=I=-14:TP=-1:LRA=11"},
        },
    )
    res = vlog_compose_handler(cp)
    assert res.ok
    compose = cp.data["compose"]
    assert compose["output"] == "vlog_final.mp4" and compose["qc"] == "passed"
    assert compose["source"] == "trip.mp4"
    assert compose["duration_s"] == 100.0
    assert compose["kept_s"] == 80.0 and compose["removed_s"] == 20.0
    assert compose["kept_ranges"] == 1
    assert compose["beats"] == {"bpm": 120.0, "count": 3}
    assert compose["captions"] == {"style": "karaoke", "cues": 4, "sync_ok": True}
    assert compose["thumbnail_s"] == 40.0
    assert compose["chapters"] == 3
    assert compose["loudness"] == {"profile": "youtube", "filter": "loudnorm=I=-14:TP=-1:LRA=11"}
    assert compose["deliverables"] == ["vlog_final.mp4", "chapters.txt", "thumbnail.png"]


# --- registry and runner ---


def test_vlog_registry_covers_the_manifest() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "vlog.yaml")
    assert manifest.name == "vlog"
    assert [s.name for s in manifest.stages] == list(VLOG_HANDLERS)


def test_vlog_is_registered_in_the_pipeline_editor() -> None:
    from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines

    assert PIPELINE_HANDLERS["vlog"] is VLOG_HANDLERS
    listed = list_pipelines()
    assert "vlog" in listed["pipelines"]
    assert "vlog" in listed["handlers"]


def test_vlog_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "vlog.yaml")
    store = CheckpointStore(tmp_path / "vlog")
    store.save(
        Checkpoint(
            stage="ingest",
            data={
                "source": "does-not-exist.mp4",
                "duration_s": 100.0,
                "platform": "youtube",
                "cues": CUES,
                "scenes": [(0.0, 20.0), (30.0, 50.0)],
                "silence_intervals": [{"start": 10.0, "end": 20.0}],
                "beat_grid": {"bpm": 120.0, "beats_s": [0.0, 0.5, 1.0], "confidence": 0.9},
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(VLOG_HANDLERS)
    assert [r.stage for r in results] == [s.name for s in manifest.stages]
    assert all(r.ok for r in results), [(r.stage, r.message) for r in results if not r.ok]
    saved = store.load("compose")
    assert saved is not None
    compose = saved.data["compose"]
    assert compose["duration_s"] == 100.0
    assert compose["kept_s"] == pytest.approx(90.0)
    assert compose["chapters"] == 3
    assert compose["thumbnail_s"] == 40.0
    assert compose["loudness"]["profile"] == "youtube"


def test_vlog_pipeline_runs_on_an_empty_project(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "vlog.yaml")
    runner = PipelineRunner(manifest, CheckpointStore(tmp_path / "empty"))
    results = runner.run(VLOG_HANDLERS)
    assert [r.stage for r in results] == [s.name for s in manifest.stages]
    assert all(r.ok for r in results)


# --- the robustness contract ---


@pytest.mark.parametrize(
    ("handler", "key"),
    HANDLERS_WITH_KEYS,
    ids=[handler.__name__ for handler, _ in HANDLERS_WITH_KEYS],
)
def test_vlog_handlers_are_robust_on_an_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult)
    assert res.data is not None
    assert key in res.data


def test_vlog_handlers_accept_garbage_inputs() -> None:
    garbage: dict[str, Any] = {
        "source": 42,
        "duration_s": "long",
        "cues": [None, {"start": "x", "end": None}, {"start": 1.0, "end": 0.5, "text": 7}],
        "scenes": ["nope", {"start": "a"}, (1.0,)],
        "silence_intervals": [None, {"start": "x"}, {"start": 2.0, "end": 1.0}],
        "beat_grid": [0.0],
        "music_path": 7,
        "caption_style": None,
        "platform": 3,
        "captions": "nope",
        "chapters": [1],
        "ingest": "not-a-dict",
    }
    for handler, key in HANDLERS_WITH_KEYS:
        res = handler(Checkpoint(stage="garbage", data=dict(garbage)))
        assert isinstance(res, StageResult), handler.__name__
        assert res.data is not None and key in res.data, handler.__name__
