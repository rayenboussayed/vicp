"""Unit: the pipeline stages that run real core logic (OpenMontage audit P1 rows 1/2/6/8/9/11).

Each changed handler is exercised with an empty checkpoint, realistic data and the
garbage sweep, and every stage that could claim an output asserts the honest
dry-run instead when its media is missing.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.handlers import (
    ANIMATION_HANDLERS,
    CINEMATIC_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    HANDLERS,
    HYBRID_HANDLERS,
    LOCALIZATION_HANDLERS,
    MUSIC_HANDLERS,
    PODCAST_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    animation_asset_gen_handler,
    animation_compose_handler,
    assets_handler,
    cinematic_asset_gen_handler,
    cinematic_compose_handler,
    cinematic_concept_handler,
    cinematic_research_handler,
    cinematic_storyboard_handler,
    clip_compose_handler,
    clip_cut_handler,
    clip_ingest_handler,
    clip_rank_handler,
    compose_handler,
    edit_handler,
    hybrid_compose_handler,
    hybrid_source_ingest_handler,
    hybrid_support_visuals_handler,
    localization_compose_handler,
    localization_lipsync_handler,
    localization_tts_handler,
    music_beats_handler,
    music_compose_handler,
    music_cut_plan_handler,
    podcast_audiogram_handler,
    podcast_compose_handler,
    podcast_highlights_handler,
    podcast_selects_handler,
    podcast_transcribe_handler,
    screen_demo_captions_handler,
    screen_demo_capture_handler,
    screen_demo_compose_handler,
    screen_demo_cut_handler,
    screen_demo_zoom_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import StageResult

Handler = Callable[[Checkpoint], StageResult]

ROOT = Path(__file__).resolve().parents[2]

# handler -> the data key its stage must leave on the checkpoint
CHANGED: list[tuple[Handler, str]] = [
    (assets_handler, "assets"),
    (edit_handler, "edit"),
    (compose_handler, "compose"),
    (animation_asset_gen_handler, "assets"),
    (animation_compose_handler, "compose"),
    (clip_cut_handler, "cut"),
    (clip_compose_handler, "compose"),
    (hybrid_source_ingest_handler, "source_ingest"),
    (hybrid_support_visuals_handler, "support_visuals"),
    (localization_tts_handler, "tts"),
    (localization_lipsync_handler, "lipsync"),
    (localization_compose_handler, "compose"),
    (screen_demo_capture_handler, "capture"),
    (screen_demo_cut_handler, "cut"),
    (screen_demo_zoom_handler, "zoom"),
    (screen_demo_captions_handler, "captions"),
    (screen_demo_compose_handler, "compose"),
]
IDS = [handler.__name__ for handler, _ in CHANGED]

GARBAGE: dict[str, Any] = {
    "topic": None,
    "source": 42,
    "script": "not-a-dict",
    "scene_plan": [1, 2],
    "assets": "nope",
    "edit": 7,
    "storyboard": {"shots": [None, 3, {"id": None}]},
    "rank": {"candidates": [None, {"id": None, "start": "x", "end": None}]},
    "ingest": "not-a-dict",
    "cut": [1, 2],
    "platform": 12,
    "caption_style": None,
    "cues": [None, {"start": "x", "end": None, "text": 5}],
    "width": "wide",
    "height": -5,
    "fps": "fast",
    "clicks_s": ["x", None, -3],
    "events": [None, {"type": "click", "t": "soon"}],
    "keep_ranges": ["x", [1]],
    "corpus_clips": [None, 3, {"tags": "a b"}],
    "transcript": 5,
    "translated_lines": [None, 3],
    "voice_sample": 5,
    "target_language": None,
    "duration_s": "long",
    "frames": "many",
    "region": ["a", 1, 2, 3],
    "capture_method": 5,
    "out_dir": 5,
}


# --- registries match their manifests (and no publish stage is invented) ---


@pytest.mark.parametrize(
    ("manifest_name", "registry"),
    [
        ("animated_explainer", HANDLERS),
        ("animation", ANIMATION_HANDLERS),
        ("clip_factory", CLIP_FACTORY_HANDLERS),
        ("hybrid", HYBRID_HANDLERS),
        ("localization", LOCALIZATION_HANDLERS),
        ("screen_demo", SCREEN_DEMO_HANDLERS),
    ],
)
def test_registry_covers_manifest_stages(manifest_name: str, registry: dict[str, Any]) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / f"{manifest_name}.yaml")
    assert [stage.name for stage in manifest.stages] == list(registry)


def test_animated_explainer_has_no_publish_stage() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "animated_explainer.yaml")
    assert "publish" not in [stage.name for stage in manifest.stages]


# --- robustness contract: empty and garbage checkpoints never raise ---


@pytest.mark.parametrize(("handler", "key"), CHANGED, ids=IDS)
def test_changed_handler_on_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


@pytest.mark.parametrize(("handler", "key"), CHANGED, ids=IDS)
def test_changed_handler_survives_garbage(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="garbage", data=dict(GARBAGE)))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


# --- ANIMATED_EXPLAINER ---


def _explainer_cp() -> Checkpoint:
    return Checkpoint(
        stage="scene_plan",
        data={
            "topic": "tides",
            "platform": "youtube_shorts",
            "script": {"lines": ["The moon pulls the sea", "Twice a day"]},
            "scene_plan": {
                "shots": [
                    {"index": 0, "line": "The moon pulls the sea", "shot_type": "wide", "duration_s": 2.5},
                    {"index": 1, "line": "Twice a day", "shot_type": "detail", "duration_s": 2.0},
                ]
            },
        },
    )


def test_explainer_assets_plan_layout_typography_and_captions() -> None:
    cp = _explainer_cp()
    res = assets_handler(cp)
    assert res.ok
    assets = cp.data["assets"]
    assert [asset["scene"] for asset in assets] == ["0", "1"]
    assert assets[0]["layout"] == "full" and assets[0]["typography"] == "blur_in"
    assert assets[1]["layout"] == "sidebar" and assets[1]["typography"] == "highlight_sweep"
    assert assets[0]["layout_errors"] == []
    assert assets[0]["text"]["lines"]  # text really measured and wrapped
    style = cp.data["asset_style"]
    assert style["caption_style"] == "karaoke"  # youtube_shorts preset
    assert style["ass_header"].startswith("Style: karaoke,")
    assert "title_center" in style["available_layouts"]


def test_explainer_edit_builds_a_real_timeline() -> None:
    cp = _explainer_cp()
    assets_handler(cp)
    edit_handler(cp)
    edit = cp.data["edit"]
    assert edit["profile"] == "youtube_shorts"
    timeline = edit["timeline"]
    assert timeline["width"] == 1080 and timeline["height"] == 1920
    assert [layer["id"] for layer in timeline["layers"]] == ["bg", "shot_0", "shot_1"]
    assert timeline["captions"]["words"]
    assert edit["duration_s"] == pytest.approx(4.5)


def test_explainer_compose_dry_runs_without_out_dir() -> None:
    cp = _explainer_cp()
    assets_handler(cp)
    edit_handler(cp)
    res = compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["gate"]["ok"] is True
    assert compose["output"] == "final.mp4"


# --- ANIMATION ---


def _animation_cp() -> Checkpoint:
    return Checkpoint(
        stage="asset_gen",
        data={
            "fps": 30,
            "width": 640,
            "height": 360,
            "storyboard": {
                "shots": [
                    {"id": 1, "type": "title", "line": "Hello", "duration_s": 1.0},
                    {"id": 2, "type": "kinetic_text", "line": "World", "duration_s": 2.0},
                ]
            },
        },
    )


def test_animation_assets_carry_typography_presets() -> None:
    cp = _animation_cp()
    res = animation_asset_gen_handler(cp)
    assert res.ok
    assert [asset["typography"] for asset in cp.data["assets"]] == ["scale_snap", "word_pop"]


def test_animation_compose_plans_keyframes_and_dry_runs_without_media() -> None:
    cp = _animation_cp()
    animation_asset_gen_handler(cp)
    res = animation_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["media"] == []
    assert compose["duration_s"] == pytest.approx(3.0)
    assert [track["shot"] for track in compose["tracks"]] == [1, 2]
    assert all(track["errors"] == [] for track in compose["tracks"])
    scale = compose["tracks"][0]["tracks"]["scale"]["keyframes"]
    assert scale[-1]["value"] == pytest.approx(1.02)


# --- CLIP_FACTORY ---


def test_clip_cut_builds_per_clip_timelines() -> None:
    cp = Checkpoint(
        stage="cut",
        data={
            "rank": {"candidates": [{"id": "a"}, {"id": "b"}]},
            "ingest": {"duration_s": 60.0},
            "clip_length_s": 10.0,
            "platform": "tiktok",
        },
    )
    res = clip_cut_handler(cp)
    assert res.ok
    cut = cp.data["cut"]
    assert [clip["start"] for clip in cut["clips"]] == [0.0, 30.0]
    assert [entry["id"] for entry in cut["timelines"]] == ["a", "b"]
    timeline = cut["timelines"][0]["timeline"]
    assert timeline["width"] == 1080 and timeline["height"] == 1920
    assert timeline["layers"][0]["source"]["start_s"] == 0.0
    assert timeline["layers"][0]["source"]["end_s"] == 10.0


def test_clip_cut_keeps_declared_candidate_ranges() -> None:
    cp = Checkpoint(
        stage="cut",
        data={"rank": {"candidates": [{"id": "x", "start": 12.0, "end": 20.0}]}, "ingest": {"duration_s": 60.0}},
    )
    clip_cut_handler(cp)
    assert cp.data["cut"]["clips"] == [{"id": "x", "start": 12.0, "end": 20.0}]


def test_clip_compose_dry_runs_without_source(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={"cut": {"clips": [{"id": "0"}], "timelines": []}, "out_dir": str(tmp_path)},
    )
    res = clip_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] == [] and compose["dry_run"] is True
    assert compose["reason"] == "source media not found"


def test_clip_factory_compose_renders_when_media_exists(media: dict[str, Path], tmp_path: Path) -> None:
    cp = Checkpoint(stage="ingest", data={"source": str(media["clip"])})
    clip_ingest_handler(cp)
    cp.data.update(
        {"clip_length_s": 0.4, "platform": "youtube_shorts", "width": 320, "height": 180, "fps": 10, "max_clips": 1}
    )
    clip_rank_handler(cp)
    clip_cut_handler(cp)
    cp.data["out_dir"] = str(tmp_path)
    res = clip_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["dry_run"] is False
    assert len(compose["rendered"]) == 1
    assert Path(compose["rendered"][0]["path"]).is_file()


# --- HYBRID ---


def test_hybrid_ingest_probes_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="source_ingest", data={"source": str(media["clip"])})
    res = hybrid_source_ingest_handler(cp)
    assert res.ok
    ingest = cp.data["source_ingest"]
    assert ingest["ok"] is True
    assert ingest["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert ingest["width"] == 160 and ingest["height"] == 90
    assert ingest["has_audio"] is True


def test_hybrid_support_visuals_derive_from_corpus_and_scenes() -> None:
    cp = Checkpoint(
        stage="support_visuals",
        data={
            "topic": "ocean",
            "source_ingest": {"scenes": 2, "duration_s": 10.0},
            "corpus_clips": [
                {"source": "nasa", "url": "https://example.test/ocean.mp4", "tags": ["ocean", "water"]},
                {"source": "pexels", "url": "https://example.test/city.mp4", "tags": ["city"]},
            ],
            "transcript": "1\n00:00:00,000 --> 00:00:04,000\nthe tide comes in\n",
        },
    )
    res = hybrid_support_visuals_handler(cp)
    assert res.ok
    visuals = cp.data["support_visuals"]
    assert len(visuals) == 2
    assert visuals[0]["source"] == "nasa" and visuals[1]["source"] == "pexels"
    assert visuals[0]["start_s"] == 0.0 and visuals[0]["end_s"] == pytest.approx(5.0)
    assert visuals[0]["layout"] == "lower_third" and visuals[1]["layout"] == "pip_corner"
    assert visuals[0]["caption"] == "the tide comes in"
    meta = cp.data["support_meta"]
    assert meta["corpus_clips"] == 2 and meta["scene_errors"] == []


# --- LOCALIZATION ---


def test_localization_tts_plans_segments_and_dry_runs() -> None:
    cp = Checkpoint(
        stage="tts",
        data={
            "source": "does-not-exist.mp4",
            "translate": {"target": "ar"},
            "transcribe": {"segments": 2},
            "translated_lines": ["hola", "mundo"],
        },
    )
    res = localization_tts_handler(cp)
    assert res.ok and "no media rendered" in res.message
    tts = cp.data["tts"]
    assert tts["language"] == "ar" and tts["locale"] == "Arabic" and tts["rtl"] is True
    assert tts["dry_run"] is True and tts["clips"] == []
    assert [segment["text"] for segment in tts["planned_segments"]] == ["hola", "mundo"]


def test_localization_tts_reuses_supplied_clips(tmp_path: Path) -> None:
    clip = tmp_path / "vo.wav"
    clip.write_bytes(b"RIFF")
    cp = Checkpoint(
        stage="tts",
        data={
            "source": "does-not-exist.mp4",
            "translate": {"target": "es"},
            "transcribe": {"segments": 1},
            "translated_lines": ["hola"],
            "tts_clip_0": str(clip),
        },
    )
    localization_tts_handler(cp)
    assert cp.data["tts"]["clips"] == [str(clip)]


def test_localization_lipsync_validates_plan_and_dry_runs() -> None:
    cp = Checkpoint(
        stage="lipsync", data={"source": "does-not-exist.mp4", "transcribe": {"duration_s": 4.0}, "fps": 25}
    )
    res = localization_lipsync_handler(cp)
    assert res.ok and "no media rendered" in res.message
    lipsync = cp.data["lipsync"]
    assert lipsync["video"] is None and lipsync["planned_output"] == "dubbed.mp4"
    assert lipsync["plan"]["end_f"] == 100
    assert lipsync["dry_run"] is True


def test_localization_compose_builds_timeline_and_dry_runs_without_media() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "target_language": "fr",
            "translate": {"target": "fr"},
            "transcribe": {"duration_s": 2.0},
            "width": 640,
            "height": 360,
        },
    )
    res = localization_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["language"] == "fr" and compose["rtl"] is False
    assert compose["layers"] == 0 and compose["audio_tracks"] == 0
    assert compose["timeline"]["duration_f"] == 60
    assert compose["subtitles"] == ["srt", "vtt"]


# --- SCREEN_DEMO ---


def test_screen_demo_capture_builds_a_plan_and_command() -> None:
    cp = Checkpoint(
        stage="capture",
        data={"url": "https://example.com", "fps": 24, "duration_s": 5.0, "region": [0, 0, 1280, 720]},
    )
    res = screen_demo_capture_handler(cp)
    assert res.ok
    capture = cp.data["capture"]
    assert capture["frames"] == 120
    assert capture["errors"] == []
    assert capture["plan"]["fps"] == 24 and capture["plan"]["region"] == [0, 0, 1280, 720]
    if capture["ffmpeg"]:
        assert capture["ffmpeg"][:2] == ["ffmpeg", "-y"]
        assert capture["ffmpeg"][-1] == "capture_120.mp4"


def test_screen_demo_cut_keeps_ranges_and_drops_the_rest() -> None:
    cp = Checkpoint(stage="cut", data={"capture": {"frames": 100, "fps": 25}, "keep_ranges": [[0.0, 1.0], [2.0, 3.0]]})
    res = screen_demo_cut_handler(cp)
    assert res.ok
    cut = cp.data["cut"]
    assert cut["kept_frames"] == 50
    assert cut["kept_ranges"] == [{"start_f": 0, "end_f": 25}, {"start_f": 50, "end_f": 75}]
    assert cut["dropped_ranges"] == [{"start_f": 25, "end_f": 50}, {"start_f": 75, "end_f": 100}]


def test_screen_demo_zoom_builds_keyframe_pushes() -> None:
    cp = Checkpoint(stage="zoom", data={"cut": {"kept_frames": 300, "fps": 30}, "clicks_s": [1.0, 1.0, 3.0]})
    res = screen_demo_zoom_handler(cp)
    assert res.ok
    zoom = cp.data["zoom"]
    assert zoom["cursor_clicks"] == 2 and zoom["focus_pushes"] == 2
    push = zoom["pushes"][0]
    assert push["at_s"] == 1.0 and push["errors"] == []
    assert [key["value"] for key in push["tracks"]["scale"]["keyframes"]] == [1.0, 1.15, 1.0]


def test_screen_demo_captions_build_ass_and_srt() -> None:
    cp = Checkpoint(
        stage="captions",
        data={
            "cues": [
                {"start": 0.0, "end": 1.0, "text": "hello world"},
                {"start": 1.2, "end": 2.0, "text": "bye"},
            ]
        },
    )
    res = screen_demo_captions_handler(cp)
    assert res.ok
    captions = cp.data["captions"]
    assert captions["style"] == "clean" and captions["count"] == 2
    assert captions["ass"].startswith("[Script Info]") and "Dialogue:" in captions["ass"]
    assert captions["srt"].startswith("1\n")
    assert captions["sync"]["ok"] is True


def test_screen_demo_compose_dry_runs_without_recording() -> None:
    cp = Checkpoint(stage="compose", data={"capture": {"frames": 60, "fps": 30}})
    res = screen_demo_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["timeline"]["duration_f"] == 60


# --- Round two: the MUSIC, CINEMATIC and PODCAST pipelines ---

ROUND_TWO: list[tuple[Handler, str]] = [
    (music_beats_handler, "beat_grid"),
    (music_cut_plan_handler, "cut_plan"),
    (music_compose_handler, "compose"),
    (cinematic_research_handler, "research"),
    (cinematic_concept_handler, "concept"),
    (cinematic_storyboard_handler, "storyboard"),
    (cinematic_asset_gen_handler, "assets"),
    (cinematic_compose_handler, "compose"),
    (podcast_transcribe_handler, "transcribe"),
    (podcast_highlights_handler, "highlights"),
    (podcast_selects_handler, "selects"),
    (podcast_audiogram_handler, "audiogram"),
    (podcast_compose_handler, "compose"),
]
ROUND_TWO_IDS = [handler.__name__ for handler, _ in ROUND_TWO]

GARBAGE_ROUND_TWO: dict[str, Any] = {
    "music_path": 42,
    "beat_grid": ["not", "a", "grid"],
    "cut_plan": "nope",
    "references": [None, 3],
    "transcript": 5,
    "mood": ["dark"],
    "tone": {"epic": True},
    "title": 7,
    "shot_count": "many",
    "storyboard": {"shots": [None, 3, {"id": None, "duration_s": "long"}], "transitions": [None, {"from": "x"}]},
    "assets": "nope",
    "highlights": [None, {"id": None, "start": "x", "end": None}],
    "selects": "none",
    "caption_style": 5,
    "silence_intervals": ["x", {"start": "a", "end": None}],
    "silence": [None, {"start": float("nan"), "end": float("inf")}],
    "source_stats": {"mean_r": "x"},
    "reference_stats": [1, 2],
    "duration_s": float("inf"),
    "width": float("inf"),
    "height": float("nan"),
    "fps": [],
}


@pytest.mark.parametrize(
    ("manifest_name", "registry"),
    [("music", MUSIC_HANDLERS), ("cinematic", CINEMATIC_HANDLERS), ("podcast", PODCAST_HANDLERS)],
)
def test_round_two_pipeline_registry_covers_manifest_stages(manifest_name: str, registry: dict[str, Any]) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / f"{manifest_name}.yaml")
    assert [stage.name for stage in manifest.stages] == list(registry)


@pytest.mark.parametrize(("handler", "key"), ROUND_TWO, ids=ROUND_TWO_IDS)
def test_round_two_handler_on_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


@pytest.mark.parametrize(("handler", "key"), ROUND_TWO, ids=ROUND_TWO_IDS)
def test_round_two_handler_survives_garbage(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="garbage", data=dict(GARBAGE_ROUND_TWO)))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


# --- MUSIC ---


def _click_track(path: Path, *, rate: int = 8000, seconds: float = 2.0, interval: float = 0.25) -> Path:
    """A mono 16-bit WAV with one click every ``interval`` seconds, for beat detection."""
    import wave

    import numpy as np

    samples = np.zeros(int(rate * seconds), dtype=np.int16)
    for t in np.arange(0.05, seconds, interval):
        i = int(t * rate)
        samples[i : i + 40] = 20000
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples.tobytes())
    return path


def test_music_beats_handler_detects_a_click_track(tmp_path: Path) -> None:
    track = _click_track(tmp_path / "clicks.wav")
    cp = Checkpoint(stage="beats", data={"music_path": str(track)})
    res = music_beats_handler(cp)
    assert res.ok
    grid = cp.data["beat_grid"]
    assert grid["origin"] == "detected" and grid["bpm"] > 0
    assert len(grid["beats_s"]) >= 4
    assert grid["beats_s"] == sorted(grid["beats_s"])
    assert grid["interval_s"] == pytest.approx(60.0 / grid["bpm"], abs=1e-3)


def test_music_beats_handler_normalises_a_supplied_grid() -> None:
    cp = Checkpoint(
        stage="beats",
        data={"beat_grid": {"bpm": 100.0, "beats_s": [0.6, "x", 0.3, 0.6, -1.0, float("nan")], "confidence": 0.5}},
    )
    res = music_beats_handler(cp)
    assert res.ok
    assert cp.data["beat_grid"]["beats_s"] == [0.3, 0.6]
    assert cp.data["beat_grid"]["origin"] == "checkpoint"


def test_music_cut_plan_handler_lays_shots_on_beats() -> None:
    cp = Checkpoint(
        stage="cut_plan",
        data={"beat_grid": {"bpm": 120.0, "beats_s": [0.5, 1.0, 1.5]}, "duration_s": 2.0},
    )
    res = music_cut_plan_handler(cp)
    assert res.ok
    plan = cp.data["cut_plan"]
    assert plan["cuts_s"] == [0.5, 1.0, 1.5]
    assert plan["first_beat_s"] == 0.5 and plan["bpm"] == 120.0
    assert plan["shots"] == len(plan["shot_list"]) == 4
    assert [shot["start_s"] for shot in plan["shot_list"]] == [0.0, 0.5, 1.0, 1.5]
    assert plan["shot_list"][-1]["end_s"] == 2.0
    assert all(span > 0 for span in plan["durations_s"])


def test_music_compose_handler_dry_runs_without_the_track() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "cut_plan": {"shot_list": [{"index": 0, "start_s": 0.0, "end_s": 1.0, "duration_s": 1.0}], "total_s": 1.0},
            "music_path": "does-not-exist.wav",
        },
    )
    res = music_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["dry_run"] is True
    assert compose["reason"] == "music track not found"
    assert compose["timeline"]["layers"][0]["id"] == "bg"
    assert [layer["id"] for layer in compose["timeline"]["layers"][1:]] == ["shot_0"]
    assert compose["timeline"]["audio"] == []
    assert compose["loudness"]["profile"] == "youtube"


def test_music_compose_handler_renders_when_the_track_exists(media: dict[str, Path], tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "cut_plan": {"shot_list": [{"index": 0, "start_s": 0.0, "end_s": 1.0, "duration_s": 1.0}], "total_s": 1.0},
            "music_path": str(media["tone"]),
            "out_dir": str(tmp_path),
            "width": 160,
            "height": 90,
            "fps": 10,
        },
    )
    res = music_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert compose["timeline"]["audio"][0]["asset"] == "music"
    assert Path(compose["output_path"]).is_file()


# --- CINEMATIC ---

_SRT = "1\n00:00:00,000 --> 00:00:02,000\nhello world\n\n2\n00:00:02,500 --> 00:00:04,000\nbye now\n"


def test_cinematic_handler_research_plans_queries_and_counts_cues() -> None:
    cp = Checkpoint(
        stage="research",
        data={"topic": "the ocean", "references": ["https://example.test/ref"], "transcript": _SRT},
    )
    res = cinematic_research_handler(cp)
    assert res.ok
    research = cp.data["research"]
    assert research["topic"] == "the ocean"
    assert research["references"] == ["https://example.test/ref"]
    assert research["queries"] and research["sources"]
    assert research["cues"] == 2


def test_cinematic_handler_concept_follows_research_and_beats() -> None:
    cp = Checkpoint(
        stage="concept",
        data={"topic": "space", "beat_grid": {"bpm": 120.0}, "research": {"references": ["a", "b"]}},
    )
    res = cinematic_concept_handler(cp)
    assert res.ok
    concept = cp.data["concept"]
    assert concept["title"] == "space trailer"
    assert "2 reference(s)" in concept["logline"] and "120 BPM" in concept["logline"]
    assert concept["bpm"] == 120.0


def test_cinematic_handler_storyboard_uses_beats_and_plans_transitions() -> None:
    cp = Checkpoint(
        stage="storyboard",
        data={
            "topic": "space",
            "beat_grid": {"bpm": 120.0, "beats_s": [0.5, 1.0, 1.5]},
            "duration_s": 2.0,
            "concept": {"title": "Space trailer"},
        },
    )
    res = cinematic_storyboard_handler(cp)
    assert res.ok
    board = cp.data["storyboard"]
    assert [shot["start_s"] for shot in board["shots"]] == [0.0, 0.5, 1.0, 1.5]
    assert board["shots"][0]["tags"] == ["establish"] and board["shots"][-1]["tags"] == ["payoff"]
    assert board["transition_errors"] == []
    assert len(board["transitions"]) == len(board["shots"]) - 1
    assert board["transitions"][0]["transition"] == "whip_pan"  # different tags -> topic change


def test_cinematic_handler_asset_gen_plans_clips_with_transitions() -> None:
    cp = Checkpoint(
        stage="asset_gen",
        data={
            "storyboard": {
                "shots": [{"id": 1, "duration_s": 1.0}, {"id": 2, "duration_s": 1.0}],
                "transitions": [{"from": 0, "to": 1, "transition": "whip_pan", "duration_f": 8}],
            }
        },
    )
    res = cinematic_asset_gen_handler(cp)
    assert res.ok
    assert [asset["clip"] for asset in cp.data["assets"]] == ["shot_1.mp4", "shot_2.mp4"]
    assert cp.data["assets"][0]["transition_in"] == "whip_pan"
    assert cp.data["assets"][1]["transition_in"] is None


def test_cinematic_handler_compose_plans_colour_loudness_and_poster() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "storyboard": {
                "shots": [{"id": 1, "desc": "a", "duration_s": 1.0}, {"id": 2, "desc": "b", "duration_s": 1.0}]
            },
            "source_stats": {"mean_r": 90, "mean_g": 80, "mean_b": 70, "mean_luma": 82, "std_luma": 10},
            "reference_stats": {"mean_r": 100, "mean_g": 90, "mean_b": 80, "mean_luma": 92, "std_luma": 12},
            "platform": "youtube_1080p",
        },
    )
    res = cinematic_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["dry_run"] is True and compose["rendered"] is False
    assert compose["color"]["match"]["r"] > 1.0
    assert compose["color"]["filter"].startswith("colorbalance=")
    assert compose["color"]["summary"].startswith("color match:")
    assert compose["loudness"]["profile"] == "youtube"
    assert compose["thumbnail"]["chosen_s"] >= 0.0
    assert compose["timeline"]["duration_f"] == 60


# --- PODCAST ---


def test_podcast_handler_transcribe_probes_media_and_parses_cues(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="transcribe", data={"source": str(media["clip"]), "transcript": _SRT})
    res = podcast_transcribe_handler(cp)
    assert res.ok
    transcribe = cp.data["transcribe"]
    assert transcribe["ok"] is True
    assert transcribe["duration_s"] == pytest.approx(1.0, abs=0.3)
    assert transcribe["segments"] == 2 and transcribe["words"] == 4
    assert transcribe["cues"][0]["text"] == "hello world"
    assert isinstance(transcribe["silence"], list)


def test_podcast_handler_transcribe_reads_a_transcript_file(tmp_path: Path) -> None:
    srt = tmp_path / "episode.srt"
    srt.write_text(_SRT, encoding="utf-8")
    cp = Checkpoint(stage="transcribe", data={"transcript_path": str(srt), "duration_s": 30.0})
    res = podcast_transcribe_handler(cp)
    assert res.ok
    assert cp.data["transcribe"]["duration_s"] == 30.0
    assert cp.data["transcribe"]["segments"] == 2


def test_podcast_handler_highlights_rank_cues() -> None:
    cp = Checkpoint(
        stage="highlights",
        data={
            "topic": "tides",
            "transcribe": {
                "duration_s": 60.0,
                "cues": [
                    {"start": 0.0, "end": 5.0, "text": "unrelated chatter"},
                    {"start": 5.0, "end": 20.0, "text": "how tides work"},
                ],
            },
        },
    )
    res = podcast_highlights_handler(cp)
    assert res.ok
    highlights = cp.data["highlights"]
    assert len(highlights) == 2
    assert highlights[0]["text"] == "how tides work"  # matches the topic, ranks first
    assert all(highlight["end"] > highlight["start"] for highlight in highlights)


def test_podcast_handler_selects_keep_non_silent_highlights() -> None:
    cp = Checkpoint(
        stage="selects",
        data={
            "transcribe": {"duration_s": 10.0, "silence": [{"start": 0.0, "end": 5.0}]},
            "highlights": [
                {"id": 0, "score": 0.9, "start": 1.0, "end": 2.0},
                {"id": 1, "score": 0.8, "start": 5.5, "end": 7.0},
            ],
        },
    )
    res = podcast_selects_handler(cp)
    assert res.ok
    assert [select["id"] for select in cp.data["selects"]] == [1]
    assert cp.data["selects"][0]["duration_s"] == pytest.approx(1.5)
    assert cp.data["select_ranges"]["kept_ranges"] == [[5.0, 10.0]]
    assert cp.data["select_ranges"]["rejected"] == 1


def test_podcast_handler_audiogram_plans_style_loudness_and_timeline() -> None:
    cp = Checkpoint(stage="audiogram", data={"platform": "podcast", "caption_style": "boxed", "duration_s": 2.0})
    res = podcast_audiogram_handler(cp)
    assert res.ok
    audiogram = cp.data["audiogram"]
    assert audiogram["format"] == "1:1" and audiogram["style"] == "boxed"
    assert audiogram["ass_header"].startswith("Style: boxed,")
    assert audiogram["caption_size"] > 0
    assert audiogram["loudness"]["profile"] == "podcast"
    assert audiogram["timeline"]["width"] == 1080 and audiogram["timeline"]["height"] == 1080
    assert audiogram["timeline"]["duration_f"] == 60


def test_podcast_handler_compose_builds_chapters_thumbnail_and_dry_runs() -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "transcribe": {
                "duration_s": 90.0,
                "cues": [
                    {"start": 0.0, "end": 5.0, "text": "intro", "words": [{"w": "intro", "start": 0.0, "end": 5.0}]},
                    {
                        "start": 40.0,
                        "end": 45.0,
                        "text": "middle",
                        "words": [{"w": "middle", "start": 40.0, "end": 45.0}],
                    },
                    {"start": 80.0, "end": 85.0, "text": "end", "words": [{"w": "end", "start": 80.0, "end": 85.0}]},
                ],
            },
            "selects": [{"id": 0, "start": 40.0, "end": 45.0, "text": "middle"}],
        },
    )
    res = podcast_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["dry_run"] is True
    assert compose["reason"] == "source media not found"
    assert compose["outputs"] == ["podcast_highlight.mp4"]
    assert compose["selects"] == 1 and compose["duration_s"] == pytest.approx(5.0)
    assert compose["caption_style"] == "documentary" and compose["caption_words"] == 1
    assert compose["timeline"]["captions"]["words"][0]["w"] == "middle"
    assert compose["chapters"]["count"] == 2
    assert compose["chapters"]["timestamps"].startswith("0:00")
    assert compose["thumbnail"]["chosen_s"] >= 0.0
    assert compose["loudness"]["profile"] == "youtube"


# --- Compose stages that render media when it exists (OpenMontage audit partial pipeline rows) ---


def test_clip_factory_compose_keeps_the_dry_run_without_source(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={"cut": {"clips": [{"id": "0"}], "timelines": []}, "out_dir": str(tmp_path)},
    )
    res = clip_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] == [] and compose["files"] == []
    assert compose["dry_run"] is True and compose["reason"] == "source media not found"


def test_hybrid_compose_keeps_the_dry_run_without_footage() -> None:
    cp = Checkpoint(stage="compose", data={"source_ingest": {"scenes": 2, "duration_s": 4.0}, "fps": 10})
    res = hybrid_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["output"] == "hybrid.mp4" and compose["qc"] == "passed"
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True and compose["reason"] == "source footage not found"
    assert compose["duration_s"] == pytest.approx(4.0)
    assert compose["timeline"]["duration_f"] == 40


def test_screen_demo_compose_keeps_the_dry_run_without_recording() -> None:
    cp = Checkpoint(stage="compose", data={"capture": {"frames": 60, "fps": 30}})
    res = screen_demo_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True


def test_localization_compose_keeps_the_dry_run_without_source_media() -> None:
    cp = Checkpoint(
        stage="compose",
        data={"target_language": "fr", "translate": {"target": "fr"}, "transcribe": {"duration_s": 2.0}},
    )
    res = localization_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True


def test_explainer_compose_keeps_the_dry_run_without_out_dir() -> None:
    cp = _explainer_cp()
    assets_handler(cp)
    edit_handler(cp)
    res = compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True


def _colour_clip(path: Path, *, seconds: float = 1.0) -> Path:
    """A tiny real colour clip made with ffmpeg; skips the test when ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is not installed")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=teal:s=160x90:r=10:d={seconds}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_hybrid_compose_renders_when_footage_exists(tmp_path: Path) -> None:
    clip = _colour_clip(tmp_path / "footage.mp4")
    cp = Checkpoint(stage="source_ingest", data={"source": str(clip)})
    hybrid_source_ingest_handler(cp)
    cp.data.update({"fps": 10, "width": 160, "height": 90, "out_dir": str(tmp_path / "out")})
    res = hybrid_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert compose["files"] == [compose["output_path"]]
    assert Path(compose["files"][0]).is_file()
    assert compose["timeline"]["layers"][0]["source"]["kind"] == "video"
