"""Unit: the pipeline stages that run real core logic (OpenMontage audit P1 rows 1/2/6/8/9/11).

Each changed handler is exercised with an empty checkpoint, realistic data and the
garbage sweep, and every stage that could claim an output asserts the honest
dry-run instead when its media is missing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    ANALYSIS_HANDLERS,
    ANIMATION_HANDLERS,
    AVATAR_ARTIFACT_HANDLERS,
    AVATAR_HANDLERS,
    CHARACTER_ANIMATION_HANDLERS,
    CHARACTER_HANDLERS,
    CINEMATIC_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    HANDLERS,
    HYBRID_HANDLERS,
    LOCALIZATION_HANDLERS,
    MUSIC_HANDLERS,
    PODCAST_HANDLERS,
    POLISH_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    analyze_audio_handler,
    analyze_pacing_handler,
    analyze_scenes_handler,
    animation_asset_gen_handler,
    animation_compose_handler,
    animation_storyboard_handler,
    assets_handler,
    audio_mix_handler,
    avatar_compose_handler,
    avatar_compose_handler2,
    avatar_lipsync_handler,
    avatar_lipsync_handler2,
    avatar_script_handler,
    avatar_select_handler,
    avatar_select_handler2,
    avatar_voice_handler,
    avatar_voice_handler2,
    character_actions_handler,
    character_animation_assets_handler,
    character_animation_compose_handler,
    character_animation_design_handler,
    character_animation_rig_handler,
    character_animation_scene_handler,
    character_design_handler,
    character_poses_handler,
    character_qa_handler,
    character_rig_handler,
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
    publish_handler,
    reframe_handler,
    screen_demo_captions_handler,
    screen_demo_capture_handler,
    screen_demo_compose_handler,
    screen_demo_cut_handler,
    screen_demo_zoom_handler,
    silence_cut_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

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


# --- registries match their manifests ---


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


def test_animated_explainer_publish_stage_follows_compose() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "animated_explainer.yaml")
    names = [stage.name for stage in manifest.stages]
    assert "publish" in names and names.index("publish") == names.index("compose") + 1
    publish = manifest.stage_by_name("publish")
    assert publish is not None and publish.produces == ["publish"] and publish.artifact == "publish_log"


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
    # no out_dir: the planned names are the deliverable and nothing is claimed rendered
    assert all(asset["rendered"] is False for asset in assets)
    assert assets[0]["image"] == "img_0.png"
    assert cp.data["asset_render"]["rendered"] == 0 and cp.data["asset_render"]["dry_run"] is True


def _assert_png(path: Path, size: tuple[int, int]) -> None:
    """The file really is a PNG of ``size`` (not just a name someone wrote down)."""
    from PIL import Image

    assert path.is_file()
    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.size == size


def test_explainer_assets_render_text_number_and_data_stills(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="assets",
        data={
            "topic": "tides",
            "platform": "youtube_shorts",
            "width": 320,
            "height": 180,
            "out_dir": str(tmp_path),
            "scene_plan": {
                "shots": [
                    {"index": 0, "line": "The moon pulls the sea", "shot_type": "wide"},
                    {"index": 1, "line": "Up to 12 metres", "shot_type": "detail"},
                    {
                        "index": 2,
                        "line": "Tide heights",
                        "shot_type": "detail",
                        "values": [1.2, 3.4, 2.1],
                        "labels": ["low", "high", "mid"],
                    },
                ]
            },
        },
    )
    res = assets_handler(cp)
    assert res.ok
    assets = cp.data["assets"]
    assert all(asset["rendered"] is True for asset in assets)
    for index, asset in enumerate(assets):
        path = Path(asset["image"])
        assert path == tmp_path / "assets" / f"{index}.png"
        _assert_png(path, (320, 180))
    summary = cp.data["asset_render"]
    assert summary["rendered"] == 3 and summary["dry_run"] is False
    assert summary["files"] == [asset["image"] for asset in assets]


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
    # no out_dir: planned graphic names only, an explicit dry run
    assert all(asset["rendered"] is False for asset in cp.data["assets"])
    assert [asset["graphic"] for asset in cp.data["assets"]] == ["gfx_1.svg", "gfx_2.svg"]
    assert cp.data["asset_render"]["dry_run"] is True and cp.data["asset_render"]["files"] == []


def test_animation_assets_render_text_number_and_data_stills(tmp_path: Path) -> None:
    cp = _animation_cp()
    cp.data["out_dir"] = str(tmp_path)
    cp.data["storyboard"]["shots"].extend(
        [
            {"id": 3, "type": "kinetic_text", "line": "42 words", "duration_s": 1.0},
            {"id": 4, "type": "kinetic_text", "line": "Growth", "data": [1, 2, 3], "labels": ["a", "b", "c"]},
        ]
    )
    res = animation_asset_gen_handler(cp)
    assert res.ok
    assets = cp.data["assets"]
    assert all(asset["rendered"] is True for asset in assets)
    for shot_id, asset in zip((1, 2, 3, 4), assets, strict=True):
        path = Path(asset["graphic"])
        assert path == tmp_path / "assets" / f"{shot_id}.png"
        _assert_png(path, (640, 360))
    assert cp.data["asset_render"]["rendered"] == 4 and cp.data["asset_render"]["dry_run"] is False


def test_animation_compose_uses_a_rendered_still_as_media(tmp_path: Path) -> None:
    cp = _animation_cp()
    cp.data["out_dir"] = str(tmp_path)
    animation_asset_gen_handler(cp)
    del cp.data["out_dir"]  # keep compose a dry run: only the media wiring is under test
    animation_compose_handler(cp)
    compose = cp.data["compose"]
    assert compose["rendered"] is False
    assert compose["media"] == ["shot_0", "shot_1"]
    assert compose["timeline"]["layers"][0]["source"]["kind"] == "image"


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


# --- Round three: ANALYSIS, POLISH, AVATAR, CHARACTER and CHARACTER_ANIMATION ---

ROUND_THREE: list[tuple[Handler, str]] = [
    (analyze_scenes_handler, "scenes"),
    (analyze_audio_handler, "audio_analysis"),
    (analyze_pacing_handler, "pacing"),
    (audio_mix_handler, "audio_mix"),
    (silence_cut_handler, "silence_cut"),
    (reframe_handler, "reframe"),
    (avatar_select_handler2, "avatar"),
    (avatar_voice_handler2, "voice"),
    (avatar_lipsync_handler2, "lip_sync"),
    (avatar_compose_handler2, "compose"),
    (avatar_script_handler, "script"),
    (avatar_select_handler, "avatar"),
    (avatar_voice_handler, "voice"),
    (avatar_lipsync_handler, "lip_sync"),
    (avatar_compose_handler, "compose"),
    (character_design_handler, "character_design"),
    (character_rig_handler, "rig"),
    (character_poses_handler, "poses"),
    (character_actions_handler, "actions"),
    (character_qa_handler, "character_qa"),
    (character_animation_design_handler, "character_design"),
    (character_animation_rig_handler, "rig_plan"),
    (character_animation_scene_handler, "scene_plan"),
    (character_animation_assets_handler, "assets"),
    (character_animation_compose_handler, "compose"),
]
ROUND_THREE_IDS = [handler.__name__ for handler, _ in ROUND_THREE]

GARBAGE_ROUND_THREE: dict[str, Any] = {
    "source": 42,
    "scenes": [1, 2],
    "shot_durations": ["x", None, float("nan")],
    "audio_tracks": [None, {"path": 5, "gain_db": "loud", "duck_under": 7}, {"gain_db": float("inf")}],
    "silence_intervals": ["x", {"start": "a", "end": None}, {"start": float("nan"), "end": float("inf")}],
    "duration_s": float("inf"),
    "width": "wide",
    "height": -5,
    "src_width": None,
    "src_height": "tall",
    "dst_width": float("nan"),
    "dst_height": 0,
    "source_stats": {"mean_r": "x"},
    "reference_stats": [1, 2],
    "lut": 5,
    "input_transfer": None,
    "caption_style": None,
    "platform": 12,
    "script": "not-a-dict",
    "avatar_id": None,
    "provider": 5,
    "voice_id": [],
    "avatar": "nope",
    "voice": 7,
    "lip_sync": "nope",
    "voice_clips": [None, 3],
    "fps": "fast",
    "character_id": None,
    "character_name": 3,
    "palette": "red",
    "proportions": {"head": "big"},
    "rig_parts": [None, 3, {"name": None}, "root"],
    "rig_views": "front",
    "pose_names": [None, 5],
    "poses": "nope",
    "actions": 7,
    "scene_plan": [1, 2],
    "assets": "nope",
    "out_dir": 5,
}


@pytest.mark.parametrize(
    ("manifest_name", "registry"),
    [
        ("analysis", ANALYSIS_HANDLERS),
        ("polish", POLISH_HANDLERS),
        ("avatar", AVATAR_ARTIFACT_HANDLERS),
        ("avatar_spokesperson", AVATAR_HANDLERS),
        ("character", CHARACTER_HANDLERS),
        ("character_animation", CHARACTER_ANIMATION_HANDLERS),
    ],
)
def test_round_three_pipeline_registry_covers_manifest_stages(manifest_name: str, registry: dict[str, Any]) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / f"{manifest_name}.yaml")
    assert [stage.name for stage in manifest.stages] == list(registry)


@pytest.mark.parametrize(("handler", "key"), ROUND_THREE, ids=ROUND_THREE_IDS)
def test_round_three_handler_on_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


@pytest.mark.parametrize(("handler", "key"), ROUND_THREE, ids=ROUND_THREE_IDS)
def test_round_three_handler_survives_garbage(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="garbage", data=dict(GARBAGE_ROUND_THREE)))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


# --- ANALYSIS ---


def test_analysis_handler_scenes_detects_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="scenes", data={"source": str(media["clip"])})
    res = analyze_scenes_handler(cp)
    assert res.ok
    scenes = cp.data["scenes"]
    assert scenes["source"] == str(media["clip"])
    assert scenes["count"] == len(scenes["scenes"])
    assert scenes["threshold"] == 0.3


def test_analysis_handler_scenes_keeps_the_supplied_plan_without_a_source() -> None:
    cp = Checkpoint(stage="scenes", data={"scenes": {"scenes": [{"start": 0.0, "end": 2.0}]}})
    res = analyze_scenes_handler(cp)
    assert res.ok
    assert cp.data["scenes"] == {"count": 1, "scenes": [{"start": 0.0, "end": 2.0}]}


def test_analysis_handler_audio_measures_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="audio_analysis", data={"source": str(media["tone"])})
    res = analyze_audio_handler(cp)
    assert res.ok
    audio = cp.data["audio_analysis"]
    assert audio["ok"] is True and audio["lufs"] is not None and audio["lufs"] < 0
    assert audio["silence_ratio"] >= 0.0 and audio["source"] == str(media["tone"])


def test_analysis_handler_audio_defaults_without_a_source() -> None:
    cp = Checkpoint(stage="audio_analysis", data={"source": 42})
    res = analyze_audio_handler(cp)
    assert res.ok
    audio = cp.data["audio_analysis"]
    assert audio["ok"] is False and audio["lufs"] is None and audio["source"] is None
    assert audio["errors"] == ["no source"]


def test_analysis_handler_pacing_reads_scene_spans() -> None:
    cp = Checkpoint(
        stage="pacing",
        data={"scenes": {"scenes": [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 5.0}]}},
    )
    res = analyze_pacing_handler(cp)
    assert res.ok
    pacing = cp.data["pacing"]
    assert pacing["shots"] == 2 and pacing["avg_shot_s"] == 2.5 and pacing["rhythm"] == "medium"
    assert pacing["issues"] == []


def test_analysis_handler_pacing_defaults_to_no_shots() -> None:
    res = analyze_pacing_handler(Checkpoint(stage="pacing"))
    assert res.ok and res.data is not None
    assert res.data["pacing"]["shots"] == 0 and res.data["pacing"]["rhythm"] == "unknown"
    assert res.data["pacing"]["issues"] == ["no shots"]


# --- POLISH ---


def test_polish_handler_audio_mix_uses_loudness_and_ducking() -> None:
    cp = Checkpoint(
        stage="audio_mix",
        data={
            "platform": "tiktok",
            "audio_tracks": [{"path": "vo.wav"}, {"path": "music.wav", "duck_under": "vo", "gain_db": -6}],
        },
    )
    res = audio_mix_handler(cp)
    assert res.ok
    mix = cp.data["audio_mix"]
    assert mix["tracks"] == 2 and "sidechaincompress" in mix["filter"]
    assert mix["loudness"]["profile"] == "tiktok"
    assert mix["loudness"]["filter"].startswith("loudnorm=")
    assert mix["loudness"]["errors"] == [] and mix["errors"] == []


def test_polish_handler_audio_mix_survives_bad_tracks() -> None:
    cp = Checkpoint(
        stage="audio_mix",
        data={"audio_tracks": [None, {"path": 5, "gain_db": "loud", "duck_under": 7}]},
    )
    res = audio_mix_handler(cp)
    assert res.ok
    mix = cp.data["audio_mix"]
    assert mix["tracks"] == 1 and mix["errors"] == ["track 0: not a mapping"]
    assert "amix" in mix["filter"]


def test_polish_handler_silence_cut_plans_captions_poster_and_qc() -> None:
    cp = Checkpoint(
        stage="silence_cut",
        data={"duration_s": 6.0, "silence_intervals": [{"start": 1.0, "end": 2.0}]},
    )
    res = silence_cut_handler(cp)
    assert res.ok
    section = cp.data["silence_cut"]
    assert section["kept_ranges"] == [(0.0, 1.0), (2.0, 6.0)]
    assert section["kept_s"] == 5.0 and section["removed_s"] == 1.0 and section["cuts"] == 1
    assert section["captions"]["style"] == "karaoke"
    assert section["captions"]["ass_header"].startswith("Style: karaoke,")
    assert section["thumbnail"]["candidates"]
    assert section["qc"]["level"] in {"low", "medium", "high", "critical"}


def test_polish_handler_reframe_matches_colour() -> None:
    cp = Checkpoint(
        stage="reframe",
        data={
            "src_width": 1920,
            "src_height": 1080,
            "dst_width": 1080,
            "dst_height": 1920,
            "source_stats": {"mean_r": 90, "mean_g": 80, "mean_b": 70, "mean_luma": 82, "std_luma": 10},
            "reference_stats": {"mean_r": 100, "mean_g": 90, "mean_b": 80, "mean_luma": 92, "std_luma": 12},
        },
    )
    res = reframe_handler(cp)
    assert res.ok
    section = cp.data["reframe"]
    assert section["src"] == [1920, 1080] and section["dst"] == [1080, 1920]
    assert section["ffmpeg_crop"].startswith("crop=")
    assert section["color"]["match"]["r"] > 1.0
    assert section["color"]["filter"].startswith("colorbalance=")
    assert section["color"]["summary"].startswith("color match:")


def test_polish_handler_silence_cut_detects_from_real_media(media: dict[str, Path]) -> None:
    cp = Checkpoint(stage="silence_cut", data={"source": str(media["clip"]), "duration_s": 1.0})
    res = silence_cut_handler(cp)
    assert res.ok
    section = cp.data["silence_cut"]
    assert all(item["end"] > item["start"] for item in section["intervals"])
    assert section["kept_ranges"]


# --- AVATAR ---


def test_avatar_handler_select_validates_the_model() -> None:
    cp = Checkpoint(stage="avatar_select", data={"avatar_id": "a1", "provider": "heygen", "voice_id": "v1"})
    res = avatar_select_handler(cp)
    assert res.ok
    avatar = cp.data["avatar"]
    assert avatar["id"] == "a1" and avatar["provider"] == "heygen" and avatar["voice_id"] == "v1"
    assert avatar["valid"] is True and avatar["errors"] == []


def test_avatar_handler_script_uses_supplied_lines() -> None:
    cp = Checkpoint(stage="script", data={"script": {"lines": ["one", "two"]}})
    res = avatar_script_handler(cp)
    assert res.ok
    assert cp.data["script"]["lines"] == ["one", "two"]
    assert cp.data["script"]["word_count"] == 2 and cp.data["script"]["source"] == "checkpoint"


def test_avatar_handler_voice_derives_clips_from_script_lines() -> None:
    cp = Checkpoint(stage="voice", data={"script": {"lines": ["hello world", "bye"]}, "avatar": {"voice_id": "v1"}})
    res = avatar_voice_handler(cp)
    assert res.ok
    voice = cp.data["voice"]
    assert voice["clips"] == ["vo_0.wav", "vo_1.wav"]
    assert [segment["text"] for segment in voice["segments"]] == ["hello world", "bye"]
    assert voice["voice_id"] == "v1" and voice["words"] == 3 and voice["dry_run"] is True


def test_avatar_handler_lipsync_validates_the_plan() -> None:
    cp = Checkpoint(
        stage="lip_sync",
        data={"avatar": {"id": "a1"}, "voice": {"clips": ["vo_0.wav"], "words": 2}, "fps": 25},
    )
    res = avatar_lipsync_handler(cp)
    assert res.ok
    plan = cp.data["lip_sync"]
    assert plan["avatar_id"] == "a1" and plan["audio_asset"] == "vo_0.wav"
    assert plan["end_f"] == 25 and plan["duration_s"] == 1.0
    assert plan["valid"] is True and plan["errors"] == []


def test_avatar_handler_compose_dry_runs_without_media() -> None:
    cp = Checkpoint(
        stage="compose",
        data={"script": {"lines": ["hello world"]}, "avatar": {"id": "a1"}, "lip_sync": {"duration_s": 1.0}},
    )
    res = avatar_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["files"] == []
    assert compose["dry_run"] is True and compose["reason"] == "no avatar or voice media"
    assert compose["timeline"]["layers"][1]["source"]["kind"] == "text"


def test_avatar_handler_compose_renders_when_voice_exists(media: dict[str, Path], tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "script": {"lines": ["hello world"]},
            "avatar": {"id": "a1"},
            "voice": {"clips": [str(media["tone"])]},
            "lip_sync": {"duration_s": 1.0},
            "fps": 10,
            "width": 320,
            "height": 180,
            "out_dir": str(tmp_path),
        },
    )
    res = avatar_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert Path(compose["output_path"]).is_file()
    assert compose["timeline"]["audio"][0]["role"] == "voice"


def test_avatar_handler_artifact_registry_substitutes_real_handlers() -> None:
    cp = Checkpoint(stage="avatar_select", data={"avatar_id": "a1", "provider": "heygen"})
    res = avatar_select_handler2(cp)
    assert res.ok and cp.data["avatar"]["valid"] is True
    cp = Checkpoint(stage="voice", data={"script": {"lines": ["hi"]}})
    avatar_voice_handler2(cp)
    assert cp.data["voice"]["clips"] == ["vo_0.wav"]
    cp = Checkpoint(stage="lip_sync", data={"avatar": {"id": "a1"}, "voice": {"clips": ["vo.wav"]}})
    assert avatar_lipsync_handler2(cp).ok
    cp = Checkpoint(stage="compose")
    assert avatar_compose_handler2(cp).ok


def test_avatar_handler_compose_renders_a_presenter_image(media: dict[str, Path], tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "avatar": {"id": "a1", "image_asset": str(media["head"])},
            "lip_sync": {"duration_s": 0.5},
            "fps": 10,
            "width": 320,
            "height": 180,
            "out_dir": str(tmp_path / "avatar_image"),
        },
    )
    res = avatar_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert compose["timeline"]["layers"][1]["source"]["kind"] == "image"


# --- CHARACTER ---


def test_character_handler_design_artifact() -> None:
    cp = Checkpoint(
        stage="design",
        data={
            "character_id": "c1",
            "character_name": "Hero",
            "palette": ["#fff000"],
            "proportions": {"head": 1.2, "arm": -1},
        },
    )
    res = character_design_handler(cp)
    assert res.ok
    design = cp.data["character_design"]
    assert design["id"] == "c1" and design["name"] == "Hero"
    assert design["palette"] == ["#fff000"] and design["proportions"] == {"head": 1.2}
    assert design["valid"] is True and design["errors"] == []
    assert design["height_px"] == 512 and design["sheet"] == "c1_sheet.svg"


def test_character_handler_rig_poses_actions_and_qa() -> None:
    cp = Checkpoint(stage="design", data={"character_id": "c1", "fps": 24})
    assert character_design_handler(cp).ok
    assert character_rig_handler(cp).ok
    assert character_poses_handler(cp).ok
    assert character_actions_handler(cp).ok
    assert character_qa_handler(cp).ok
    rig = cp.data["rig"]
    assert [part["name"] for part in rig["parts"]] == ["root", "torso", "head", "arm_l", "arm_r"]
    assert rig["views"] == ["front"] and rig["errors"] == []
    assert [pose["name"] for pose in cp.data["poses"]["poses"]] == ["idle", "walk", "wave"]
    assert cp.data["actions"]["total_duration_f"] == 3 * 24
    assert cp.data["character_qa"]["verdict"] == "pass"


def test_character_handler_qa_reports_missing_artifacts() -> None:
    res = character_qa_handler(Checkpoint(stage="qa"))
    assert res.ok is False and res.data is not None
    qa = res.data["character_qa"]
    assert qa["verdict"] == "fail" and "no character artifacts to review" in qa["issues"]


def test_character_handler_bad_rig_parts_validate_honestly() -> None:
    cp = Checkpoint(stage="rig", data={"rig_parts": [{"name": "arm", "parent": "missing"}]})
    res = character_rig_handler(cp)
    assert res.ok is False
    assert cp.data["rig"]["errors"] == ["unknown parent 'missing' for part 'arm'"]


# --- CHARACTER_ANIMATION ---


def test_character_animation_handler_design_and_rig_artifacts() -> None:
    cp = Checkpoint(stage="character_design", data={"character": "hero"})
    assert character_animation_design_handler(cp).ok
    assert cp.data["character_design"]["name"] == "hero"
    assert cp.data["character_design"]["sheet"] == "c1_sheet.svg"
    assert character_animation_rig_handler(cp).ok
    assert cp.data["rig_plan"]["rig"] == "svg_rig" and cp.data["rig_plan"]["bones"] == 5
    assert cp.data["rig_plan"]["valid"] is True


def test_character_animation_handler_scene_plan_and_assets() -> None:
    cp = Checkpoint(
        stage="scene_plan",
        data={
            "fps": 10,
            "scene_plan": {"scenes": [{"id": 1, "action": "wave", "start_f": 0, "end_f": 20}]},
        },
    )
    assert character_animation_design_handler(cp).ok
    assert character_animation_rig_handler(cp).ok
    assert character_animation_scene_handler(cp).ok
    assert cp.data["scene_plan"]["scenes"] == [
        {"id": 1, "action": "wave", "start_f": 0, "end_f": 20, "duration_s": 2.0}
    ]
    assert character_animation_assets_handler(cp).ok
    asset = cp.data["assets"][0]
    assert asset["scene"] == 1 and asset["pose"] == "wave" and asset["rig"] == "c1_rig.svg"
    assert asset["joints"]["arm_r"] == [0.73, 0.5]
    assert asset["rendered"] is False and asset["graphic"] == "1.png"


def test_character_animation_assets_render_pose_stills(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="assets",
        data={
            "fps": 10,
            "width": 320,
            "height": 180,
            "out_dir": str(tmp_path),
            "scene_plan": {
                "scenes": [
                    {"id": 1, "action": "wave", "start_f": 0, "end_f": 20},
                    {"id": 2, "action": "idle", "start_f": 20, "end_f": 40},
                ]
            },
        },
    )
    assert character_animation_design_handler(cp).ok
    assert character_animation_rig_handler(cp).ok
    res = character_animation_assets_handler(cp)
    assert res.ok
    assets = cp.data["assets"]
    for index, asset in enumerate(assets, start=1):
        path = Path(asset["graphic"])
        assert path == tmp_path / "assets" / f"{index}.png"
        assert asset["rendered"] is True
        _assert_png(path, (320, 180))
    assert cp.data["asset_render"]["rendered"] == 2 and cp.data["asset_render"]["dry_run"] is False


# --- Asset handlers keep their keys and never raise on garbage, even while rendering ---


def test_asset_handlers_render_garbage_shots_without_raising(tmp_path: Path) -> None:
    shots = [None, 3, {"id": None, "line": 7, "values": ["x", None, float("nan"), -2]}]
    cp = Checkpoint(
        stage="assets",
        data={"out_dir": str(tmp_path / "explainer"), "width": 160, "height": 90, "scene_plan": {"shots": shots}},
    )
    assert assets_handler(cp).ok
    assert [asset["scene"] for asset in cp.data["assets"]] == ["None"]
    assert "image" in cp.data["assets"][0] and "rendered" in cp.data["assets"][0]

    cp = Checkpoint(
        stage="asset_gen",
        data={"out_dir": str(tmp_path / "animation"), "width": "wide", "height": -5, "storyboard": {"shots": shots}},
    )
    assert animation_asset_gen_handler(cp).ok
    assert [asset["shot"] for asset in cp.data["assets"]] == [None]
    assert "graphic" in cp.data["assets"][0] and "rendered" in cp.data["assets"][0]

    cp = Checkpoint(
        stage="assets",
        data={
            "out_dir": str(tmp_path / "character"),
            "width": 160,
            "height": 90,
            "scene_plan": {"scenes": [None, 3, {"id": None, "action": 5, "start_f": "x", "end_f": None}]},
        },
    )
    assert character_animation_assets_handler(cp).ok
    assert cp.data["assets"] and cp.data["assets"][0]["pose"] == "idle"
    assert "graphic" in cp.data["assets"][0] and "rendered" in cp.data["assets"][0]


def test_asset_handler_keeps_the_plan_when_out_dir_cannot_be_written(tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    cp = _animation_cp()
    cp.data["out_dir"] = str(blocker)
    res = animation_asset_gen_handler(cp)
    assert res.ok
    assert all(asset["rendered"] is False for asset in cp.data["assets"])
    assert cp.data["assets"][0]["graphic"] == "gfx_1.svg"
    assert cp.data["asset_render"]["rendered"] == 0 and cp.data["asset_render"]["dry_run"] is True


def test_character_animation_handler_compose_builds_transform_tracks_and_dry_runs() -> None:
    cp = Checkpoint(stage="compose", data={"fps": 10, "width": 320, "height": 180})
    character_animation_design_handler(cp)
    character_animation_rig_handler(cp)
    character_animation_scene_handler(cp)
    character_animation_assets_handler(cp)
    res = character_animation_compose_handler(cp)
    assert res.ok and "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is False and compose["dry_run"] is True
    assert compose["reason"] == "no out_dir"
    assert [track["errors"] for track in compose["tracks"]] == [[], []]
    first = compose["tracks"][0]
    assert set(first["track"]) == {"opacity", "y", "rotation"}
    assert first["track"]["opacity"][-1]["value"] == 1.0
    assert compose["timeline"]["layers"][1]["keyframes"]


def test_character_animation_handler_compose_renders_with_out_dir(tmp_path: Path) -> None:
    cp = Checkpoint(stage="compose", data={"fps": 10, "width": 320, "height": 180, "out_dir": str(tmp_path)})
    character_animation_design_handler(cp)
    character_animation_rig_handler(cp)
    character_animation_scene_handler(cp)
    character_animation_assets_handler(cp)
    res = character_animation_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True and compose["dry_run"] is False
    assert Path(compose["output_path"]).is_file()


# --- PUBLISH ---


def _publish_cp(tmp_path: Path) -> Checkpoint:
    """The animated-explainer checkpoint the publish stage sees after compose."""
    return Checkpoint(
        stage="publish",
        data={
            "topic": "How tides work",
            "summary": "The moon pulls the ocean. Tides rise twice a day.",
            "platform": "youtube_shorts",
            "project_dir": str(tmp_path),
            "compose": {"duration_s": 42.0},
            "cues": [
                {"start": 0.0, "end": 5.0, "text": "intro to tides"},
                {"start": 35.0, "end": 40.0, "text": "the moon pulls"},
                {"start": 70.0, "end": 75.0, "text": "twice a day"},
            ],
        },
    )


def test_publish_handler_plans_metadata_chapters_thumbnail_and_log(tmp_path: Path) -> None:
    from vicp.core.publish_log import PublishLog

    cp = _publish_cp(tmp_path)
    res = publish_handler(cp)
    assert res.ok and isinstance(res.data, dict)
    section = cp.data["publish"]
    for key in ("metadata", "chapters", "thumbnail", "log_path"):
        assert key in section
    assert section["platforms"] == ["youtube"] and section["external"] is False
    assert section["metadata"]["title"] == "How tides work"
    assert section["metadata"]["tags"]
    assert section["chapters"]["count"] == 3
    assert section["chapters"]["timestamps"].splitlines()[0].startswith("0:00")
    assert section["thumbnail"]["chosen_s"] >= 0.0
    log_path = Path(section["log_path"])
    assert log_path == tmp_path / "publish_log.json"
    entries = PublishLog(log_path).read()
    assert len(entries) == 1
    assert entries[0]["status"] == "queued" and entries[0]["platform"] == "youtube"
    assert entries[0]["title"] == "How tides work"


def test_publish_handler_on_empty_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    cp = Checkpoint(stage="empty")
    res = publish_handler(cp)
    assert res.ok and isinstance(res.data, dict)
    section = cp.data["publish"]
    for key in ("metadata", "chapters", "thumbnail", "log_path"):
        assert key in section
    assert section["platforms"] == ["youtube"] and section["chapters"]["count"] == 0
    assert Path(section["log_path"]) == tmp_path / "data" / "publish" / "publish_log.json"
    assert Path(section["log_path"]).is_file()


def test_publish_handler_survives_garbage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    cp = Checkpoint(stage="garbage", data=dict(GARBAGE))
    res = publish_handler(cp)
    assert res.ok and isinstance(res.data, dict)
    section = cp.data["publish"]
    for key in ("metadata", "chapters", "thumbnail", "log_path"):
        assert key in section
    assert section["chapters"]["count"] == 0


def test_publish_handler_groups_word_level_captions(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="publish",
        data={
            "project_dir": str(tmp_path),
            "edit": {
                "timeline": {
                    "captions": {
                        "words": [
                            {"w": "the", "start": 0.0, "end": 0.4},
                            {"w": "moon.", "start": 0.4, "end": 0.8},
                            {"w": "twice", "start": 40.0, "end": 40.4},
                            {"w": "a", "start": 40.4, "end": 40.6},
                            {"w": "day", "start": 40.6, "end": 41.0},
                        ]
                    }
                }
            },
        },
    )
    publish_handler(cp)
    chapters = cp.data["publish"]["chapters"]
    assert chapters["count"] == 2
    assert chapters["markers"][1] == {"start_s": 40.0, "title": "twice a day"}


# --- PUBLISH CONNECTORS ---


@dataclass
class FakeConnectorTool:
    """The mcp Tool fields McpConnector reads."""

    name: str
    description: str | None = None
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeConnectorListResult:
    """The mcp ListToolsResult field McpConnector reads."""

    tools: list[FakeConnectorTool]


class FakeConnectorSession:
    """Minimal stand-in for mcp.ClientSession: records the call, can fail on purpose."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.connected = False
        self.closed = False

    async def connect(self) -> None:
        self.connected = True

    async def list_tools(self) -> FakeConnectorListResult:
        return FakeConnectorListResult([FakeConnectorTool("publish"), FakeConnectorTool("echo")])

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((name, arguments or {}))
        if self.fail:
            raise RuntimeError("server exploded")
        return {"tool": name, "arguments": arguments or {}}

    async def close(self) -> None:
        self.closed = True


def _load_connector_registry(root: Path, monkeypatch: pytest.MonkeyPatch, connectors: list[str]) -> Any:
    """Load one demo plugin declaring ``connectors`` and point the shared registry at it."""
    import vicp.core.plugin_runtime as plugin_runtime
    from vicp.core.plugin_runtime import PluginRegistry

    plugin_dir = root / "demo"
    plugin_dir.mkdir(parents=True)
    manifest = {"name": "demo", "version": "1.0.0", "kind": "editor", "entry": "main.py", "connectors": connectors}
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text("def run(params):\n    return {}\n", encoding="utf-8")
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(root))
    monkeypatch.setattr(plugin_runtime, "shared_registry", lambda: registry)
    return registry


def test_publish_handler_without_a_connector_keeps_the_queued_log(tmp_path: Path) -> None:
    from vicp.core.publish_log import PublishLog

    cp = _publish_cp(tmp_path)
    res = publish_handler(cp)
    assert res.ok and res.message == "publish queued: nothing sent externally"
    section = cp.data["publish"]
    assert "connector" not in section and section["external"] is False
    entries = PublishLog(tmp_path / "publish_log.json").read()
    assert len(entries) == 1 and entries[0]["status"] == "queued"


def test_publish_handler_dispatches_to_a_loaded_connector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.pipelines.handlers as handlers_module

    descriptors: list[Any] = []
    sessions: list[FakeConnectorSession] = []

    def factory(descriptor: Any) -> FakeConnectorSession:
        descriptors.append(descriptor)
        sessions.append(FakeConnectorSession())
        return sessions[-1]

    registry = _load_connector_registry(tmp_path / "plugins", monkeypatch, ["github", "social"])
    monkeypatch.setattr(handlers_module, "_CONNECTOR_SESSION_FACTORY", factory)
    cp = _publish_cp(tmp_path)
    cp.data.update({"publish_connector": "github", "connector_tool": "upload"})
    res = publish_handler(cp)
    assert res.ok
    section = cp.data["publish"]
    connector = section["connector"]
    assert connector["name"] == "github" and connector["tool"] == "upload" and connector["ok"] is True
    payload = {"platform": "youtube", "metadata": section["metadata"], "chapters": section["chapters"]}
    assert sessions[0].calls == [("upload", payload)]
    assert sessions[0].connected is True and sessions[0].closed is True
    assert connector["result"] == {"tool": "upload", "arguments": payload}
    assert descriptors[0].name == "github"
    assert registry.list("connector") == ["github", "social"]
    assert section["external"] is True


def test_publish_handler_records_connector_failure_and_keeps_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.pipelines.handlers as handlers_module
    from vicp.core.publish_log import PublishLog

    _load_connector_registry(tmp_path / "plugins", monkeypatch, ["github"])
    monkeypatch.setattr(
        handlers_module, "_CONNECTOR_SESSION_FACTORY", lambda descriptor: FakeConnectorSession(fail=True)
    )
    cp = _publish_cp(tmp_path)
    cp.data["connector"] = "github"
    res = publish_handler(cp)
    assert res.ok
    section = cp.data["publish"]
    assert section["connector"]["name"] == "github" and section["connector"]["tool"] == "publish"
    assert section["connector"]["ok"] is False
    assert "server exploded" in section["connector"]["error"]
    assert section["external"] is False
    entries = PublishLog(tmp_path / "publish_log.json").read()
    assert len(entries) == 1 and entries[0]["status"] == "queued"


def test_publish_handler_records_a_missing_connector_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.pipelines.handlers as handlers_module

    _load_connector_registry(tmp_path / "plugins", monkeypatch, ["github"])
    monkeypatch.setattr(handlers_module, "_CONNECTOR_SESSION_FACTORY", None)
    cp = _publish_cp(tmp_path)
    cp.data["connector"] = "github"
    res = publish_handler(cp)
    assert res.ok
    section = cp.data["publish"]
    assert section["connector"]["ok"] is False
    assert "no connector session factory" in section["connector"]["error"]
    assert section["external"] is False
    assert Path(section["log_path"]).is_file()


def test_publish_handler_records_a_real_connector_connection_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production factory builds a real McpConnector; a stdio connector with no command fails first."""
    import vicp.core.pipelines.handlers as handlers_module
    from vicp.server.mcp_client import publish_connector_factory

    _load_connector_registry(tmp_path / "plugins", monkeypatch, ["github"])
    monkeypatch.setattr(handlers_module, "_CONNECTOR_SESSION_FACTORY", publish_connector_factory)
    cp = _publish_cp(tmp_path)
    cp.data["connector"] = "github"
    res = publish_handler(cp)
    assert res.ok
    section = cp.data["publish"]
    assert section["connector"]["ok"] is False
    assert "no command" in section["connector"]["error"]
    assert section["external"] is False


def test_publish_handler_records_an_unknown_connector_as_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.pipelines.handlers as handlers_module
    import vicp.core.plugin_runtime as plugin_runtime
    from vicp.core.plugin_runtime import PluginRegistry

    monkeypatch.setattr(plugin_runtime, "shared_registry", lambda: PluginRegistry())
    monkeypatch.setattr(
        handlers_module, "_CONNECTOR_SESSION_FACTORY", lambda descriptor: pytest.fail("no connector should be opened")
    )
    cp = _publish_cp(tmp_path)
    cp.data["connector"] = "missing"
    res = publish_handler(cp)
    assert res.ok
    section = cp.data["publish"]
    assert section["connector"] == {
        "name": "missing",
        "tool": "publish",
        "ok": False,
        "error": "connector 'missing' is not loaded",
    }
    assert Path(section["log_path"]).is_file()


def test_explainer_pipeline_runs_through_to_publish(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "animated_explainer.yaml")
    store = CheckpointStore(tmp_path / "explainer")
    store.save(
        Checkpoint(
            stage="research",
            data={
                "topic": "tides",
                "platform": "youtube_shorts",
                "project_dir": str(tmp_path),
                "cues": [
                    {"start": 0.0, "end": 3.0, "text": "tides intro"},
                    {"start": 40.0, "end": 44.0, "text": "twice a day"},
                ],
            },
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(HANDLERS, stop_on_gate=False)
    assert [result.stage for result in results] == [stage.name for stage in manifest.stages]
    assert all(result.ok for result in results), [(r.stage, r.message) for r in results if not r.ok]
    saved = store.load("publish")
    assert saved is not None and saved.status == "completed"
    publish = saved.data["publish"]
    assert publish["platforms"] == ["youtube"]
    assert publish["chapters"]["count"] == 2
    assert Path(publish["log_path"]).is_file()


# --- Closings: the animation storyboard, localized TTS and screen capture use the real tools ---


def test_animation_storyboard_handler_uses_the_real_planner() -> None:
    cp = Checkpoint(
        stage="storyboard",
        data={
            "topic": "tides",
            "duration_s": 10.0,
            "lines": [
                "the moon pulls the sea",
                "twice a day it rises",
                "and falls back again slowly",
                "the shore never stays still",
                "one long endless calm rhythm",
            ],
            "storyboard": {"approved": False},
        },
    )
    res = animation_storyboard_handler(cp)
    assert res.ok
    board = cp.data["storyboard"]
    assert board["approved"] is False  # keys already on the checkpoint survive
    assert len(board["shots"]) == 5  # one real shot per line, not the fixed three
    assert [shot["index"] for shot in board["shots"]] == [0, 1, 2, 3, 4]
    assert all(shot["prompt"] and shot["duration_s"] > 0 for shot in board["shots"])
    assert board["total_s"] == pytest.approx(10.0)  # duration_s drove the pace (25 words / 10 s)


def test_localization_tts_handler_dry_runs_without_a_local_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.pipelines.handlers as handlers_module

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: None)
    cp = Checkpoint(
        stage="tts",
        data={"translate": {"target": "es"}, "transcribe": {"segments": 2}, "translated_lines": ["hola", "mundo"]},
    )
    res = localization_tts_handler(cp)
    assert res.ok and "no media rendered" in res.message
    tts = cp.data["tts"]
    assert tts["engine"] is None and tts["clips"] == []
    assert "no local TTS engine installed" in tts["reason"]
    assert tts["dry_run"] is True


def test_localization_tts_handler_synthesizes_segments_into_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.engines.models as models_module
    import vicp.core.engines.speech as speech_module
    import vicp.core.pipelines.handlers as handlers_module

    calls: list[dict[str, Any]] = []

    class FakeModelManager:
        def __init__(self, root: Path) -> None:
            self.root = root

    def fake_synthesize(models: Any, cache: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        if kwargs["text"] == "explodes":
            raise RuntimeError("no voice for this text")
        if kwargs["text"] == "silent":
            return {"model": kwargs["model"]}
        Path(kwargs["out"]).write_bytes(b"RIFF fake wav")
        return {"model": kwargs["model"]}

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: "coqui-tts")
    monkeypatch.setattr(models_module, "ModelManager", FakeModelManager)
    monkeypatch.setattr(speech_module, "synthesize", fake_synthesize)
    cp = Checkpoint(
        stage="tts",
        data={
            "out_dir": str(tmp_path),
            "translate": {"target": "es"},
            "transcribe": {"segments": 3},
            "translated_lines": ["hola", "explodes", "silent"],
        },
    )
    res = localization_tts_handler(cp)
    assert res.ok
    tts = cp.data["tts"]
    assert [Path(clip).name for clip in tts["clips"]] == ["tts_es_000.wav"]
    assert Path(tts["clips"][0]).read_bytes() == b"RIFF fake wav"
    assert [call["text"] for call in calls] == ["hola", "explodes", "silent"]
    assert all(call["language"] == "es" for call in calls)
    assert "segment 1: no voice for this text" in tts["reason"]
    assert "segment 2: no audio was written" in tts["reason"]
    assert tts["dry_run"] is True  # no source media yet
    # An engine with nowhere to write keeps the plan with an explicit reason.
    no_dir = Checkpoint(stage="tts", data={"translate": {"target": "es"}, "translated_lines": ["hola"]})
    localization_tts_handler(no_dir)
    assert "no out_dir for synthesized audio" in no_dir.data["tts"]["reason"]
    assert no_dir.data["tts"]["clips"] == []


def test_screen_demo_capture_handler_refuses_to_record_without_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import screen_recorder

    monkeypatch.setattr(screen_recorder, "record_available", lambda _plan: (True, "mocked capture host"))
    monkeypatch.setattr(screen_recorder, "record", lambda *args, **kwargs: pytest.fail("capture started"))
    cp = Checkpoint(stage="capture", data={"fps": 24, "duration_s": 2.0, "capture_method": "ffmpeg_x11grab"})
    res = screen_demo_capture_handler(cp)
    assert res.ok
    capture = cp.data["capture"]
    assert capture["recordable"] is True
    assert capture["record_result"] is None and capture["recording"] is None
    assert capture["ffmpeg"] and capture["ffmpeg"][-1] == "capture_48.mp4"


def test_screen_demo_capture_handler_records_when_confirmed_and_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.core import screen_recorder

    calls: list[dict[str, Any]] = []

    def fake_record(
        plan: Any, out: str, duration_s: float, *, timeout_s: float | None = None, ffmpeg: str = "ffmpeg"
    ) -> dict[str, Any]:
        calls.append({"out": out, "duration_s": duration_s, "timeout_s": timeout_s, "ffmpeg": ffmpeg})
        Path(out).write_bytes(b"fake capture")
        return {"ok": True, "out": out, "duration_s": duration_s, "error": None}

    monkeypatch.setattr(screen_recorder, "record_available", lambda _plan: (True, "mocked capture host"))
    monkeypatch.setattr(screen_recorder, "record", fake_record)
    cp = Checkpoint(
        stage="capture",
        data={
            "fps": 24,
            "duration_s": 2.0,
            "confirmed": True,
            "out_dir": str(tmp_path),
            "capture_method": "ffmpeg_x11grab",
        },
    )
    res = screen_demo_capture_handler(cp)
    assert res.ok
    capture = cp.data["capture"]
    assert capture["recording"] == str(tmp_path / "capture_48.mp4")
    assert capture["record_result"]["ok"] is True
    assert calls == [
        {"out": str(tmp_path / "capture_48.mp4"), "duration_s": 2.0, "timeout_s": 32.0, "ffmpeg": "ffmpeg"}
    ]


GARBAGE_CLOSINGS: dict[str, Any] = {
    **GARBAGE,
    "lines": [None, 3, {"not": "a line"}, "kept"],
    "confirmed": "yes",  # not the boolean the capture gate requires
    "tts_model": 7,
    "device": None,
}


@pytest.mark.parametrize(
    ("handler", "key"),
    [
        (animation_storyboard_handler, "storyboard"),
        (localization_tts_handler, "tts"),
        (screen_demo_capture_handler, "capture"),
    ],
    ids=["animation_storyboard_handler", "localization_tts_handler", "screen_demo_capture_handler"],
)
def test_closings_handlers_survive_garbage(handler: Handler, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import screen_recorder

    monkeypatch.setattr(screen_recorder, "record", lambda *args, **kwargs: pytest.fail("capture started"))
    res = handler(Checkpoint(stage="garbage", data=dict(GARBAGE_CLOSINGS)))
    assert isinstance(res, StageResult), handler.__name__
    assert res.data is not None and key in res.data, handler.__name__


# --- Animated explainer voiceover: synthesized only when an engine and out_dir exist ---


def _fake_voice_engine(
    monkeypatch: pytest.MonkeyPatch, *, fail_on: str | None = None, silent_on: str | None = None
) -> list[dict[str, Any]]:
    """A fake local TTS: writes ``out`` unless the text is scripted to fail or stay silent."""
    import vicp.core.engines.models as models_module
    import vicp.core.engines.speech as speech_module
    import vicp.core.pipelines.handlers as handlers_module

    calls: list[dict[str, Any]] = []

    class FakeModelManager:
        def __init__(self, root: Path) -> None:
            self.root = root

    def fake_synthesize(models: Any, cache: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        if kwargs["text"] == fail_on:
            raise RuntimeError("no voice for this text")
        if kwargs["text"] == silent_on:
            return {"model": kwargs["model"]}
        Path(kwargs["out"]).write_bytes(b"RIFF fake wav")
        return {"model": kwargs["model"]}

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: "coqui-tts")
    monkeypatch.setattr(models_module, "ModelManager", FakeModelManager)
    monkeypatch.setattr(speech_module, "synthesize", fake_synthesize)
    return calls


def test_explainer_edit_records_why_nothing_was_voiced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vicp.core.engines.speech as speech_module
    import vicp.core.pipelines.handlers as handlers_module

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: None)
    monkeypatch.setattr(speech_module, "synthesize", lambda *args, **kwargs: pytest.fail("synthesis started"))
    cp = _explainer_cp()
    cp.data["out_dir"] = str(tmp_path)
    assets_handler(cp)
    edit_handler(cp)
    vo = cp.data["vo"]
    assert vo["engine"] is None and vo["vo_files"] == [] and vo["dry_run"] is True
    assert "no local TTS engine installed" in vo["reasons"]
    assert cp.data["edit"]["timeline"]["audio"] == []

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: "coqui-tts")
    no_dir = _explainer_cp()
    edit_handler(no_dir)
    assert "no out_dir for synthesized audio" in no_dir.data["vo"]["reasons"]
    assert no_dir.data["vo"]["vo_files"] == [] and no_dir.data["edit"]["timeline"]["audio"] == []


def test_explainer_edit_synthesizes_voiceover_per_shot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_voice_engine(monkeypatch)
    cp = _explainer_cp()
    cp.data["out_dir"] = str(tmp_path)
    assets_handler(cp)
    edit_handler(cp)
    vo = cp.data["vo"]
    assert vo["engine"] == "coqui-tts" and vo["dry_run"] is False and vo["reasons"] == []
    assert [Path(path).name for path in vo["vo_files"]] == ["vo_0.wav", "vo_1.wav"]
    assert Path(vo["vo_files"][0]).parent == tmp_path / "vo"
    assert Path(vo["vo_files"][0]).read_bytes() == b"RIFF fake wav"
    assert [call["text"] for call in calls] == ["The moon pulls the sea", "Twice a day"]
    assert all(call["language"] == "en" for call in calls)
    tracks = cp.data["edit"]["timeline"]["audio"]
    assert [(track["asset"], track["start_f"], track["role"]) for track in tracks] == [
        ("vo_0", 0, "voice"),
        ("vo_1", 75, "voice"),
    ]
    assert cp.data["edit"]["audio_tracks"] == 2
    assert [(entry["shot"], entry["frames"]) for entry in vo["tracks"]] == [("0", 75), ("1", 60)]


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("fail", "shot 1: no voice for this text"), ("silent", "shot 1: no audio was written")],
)
def test_explainer_edit_records_voiceover_failures_per_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, reason: str
) -> None:
    _fake_voice_engine(
        monkeypatch,
        fail_on="Twice a day" if mode == "fail" else None,
        silent_on="Twice a day" if mode == "silent" else None,
    )
    cp = _explainer_cp()
    cp.data["out_dir"] = str(tmp_path)
    edit_handler(cp)
    vo = cp.data["vo"]
    assert [Path(path).name for path in vo["vo_files"]] == ["vo_0.wav"]
    assert reason in vo["reasons"]
    assert [track["asset"] for track in cp.data["edit"]["timeline"]["audio"]] == ["vo_0"]


def test_explainer_edit_without_engine_keeps_the_timeline_voiceless(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.engines.speech as speech_module
    import vicp.core.pipelines.handlers as handlers_module

    monkeypatch.setattr(handlers_module, "_tts_engine", lambda: None)
    monkeypatch.setattr(speech_module, "synthesize", lambda *args, **kwargs: pytest.fail("synthesis started"))
    cp = _explainer_cp()
    cp.data["out_dir"] = str(tmp_path)
    res = edit_handler(cp)
    assert res.ok
    vo = cp.data["vo"]
    assert vo["engine"] is None and vo["vo_files"] == [] and vo["tracks"] == []
    assert vo["dry_run"] is True and "no local TTS engine installed" in vo["reasons"]
    assert cp.data["edit"]["timeline"]["audio"] == [] and cp.data["edit"]["audio_tracks"] == 0
    assert not (tmp_path / "vo").exists()


def test_explainer_edit_skips_shots_without_lines_and_resolves_vo_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.core.pipelines.handlers import _synthesize_tts_clips, _vo_assets

    _fake_voice_engine(monkeypatch)
    cp = Checkpoint(
        stage="edit",
        data={
            "out_dir": str(tmp_path),
            "scene_plan": {
                "shots": [
                    {"index": 0, "line": "hello", "duration_s": 1.0},
                    {"index": 1, "duration_s": 1.0},  # no line: nothing to voice
                ]
            },
        },
    )
    edit_handler(cp)
    vo = cp.data["vo"]
    assert [Path(path).name for path in vo["vo_files"]] == ["vo_0.wav"]
    assert "shot 1: no line to voice" in vo["reasons"]
    assert _vo_assets(cp) == {"vo_0": vo["vo_files"][0]}
    # A stale or malformed track contributes no asset to the renderer.
    vo["tracks"].extend([{"asset": "vo_9", "path": str(tmp_path / "missing.wav")}, 5])
    assert _vo_assets(cp) == {"vo_0": vo["vo_files"][0]}
    # An empty plan has nothing to voice, and an empty request writes nothing.
    empty = Checkpoint(stage="edit", data={"out_dir": str(tmp_path / "empty")})
    edit_handler(empty)
    assert "no shots to voice" in empty.data["vo"]["reasons"]
    clips, reasons = _synthesize_tts_clips(
        cp, [{"label": "blank", "file": "blank.wav", "text": "  "}], "en", tmp_path, None
    )
    assert clips == [] and reasons == [] and not (tmp_path / "blank.wav").exists()


# --- Animated explainer remote asset generation: opt-in, keyed, out_dir, local fallback ---


def _clear_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """No provider key is inherited from the machine running the tests."""
    from vicp.core.routing import PROVIDER_ENV_KEYS

    for variable in PROVIDER_ENV_KEYS.values():
        monkeypatch.delenv(variable, raising=False)


def _image_result(url: str | None, *, ok: bool = True, dry_run: bool = False, error: str = "") -> Any:
    """A GenerationResult shaped like the provider engine's image_gen outcome."""
    from vicp.core.provider_engine import GenerationResult

    return GenerationResult(provider="fal", capability="image_gen", ok=ok, asset_url=url, dry_run=dry_run, error=error)


def _fake_image_engine(monkeypatch: pytest.MonkeyPatch, results: list[Any]) -> list[dict[str, Any]]:
    """Replace provider_engine.generate with a recorder; each call gets the next scripted result.

    The last result repeats, so one scripted failure covers every shot. A scripted
    exception is raised from the fake, exactly like a broken dependency would.
    """
    from vicp.core import provider_engine

    calls: list[dict[str, Any]] = []

    def fake_generate(capability: str, payload: dict[str, Any], **kwargs: Any) -> Any:
        calls.append({"capability": capability, "payload": payload, **kwargs})
        result = results[min(len(calls) - 1, len(results) - 1)]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(provider_engine, "generate", fake_generate)
    return calls


def test_explainer_assets_stay_local_without_remote_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured key alone never switches the stage to remote generation."""
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "sk-test-secret")
    calls = _fake_image_engine(monkeypatch, [_image_result("https://cdn.example/remote.png")])
    cp = _explainer_cp()
    cp.data.update({"out_dir": str(tmp_path), "width": 320, "height": 180})
    res = assets_handler(cp)
    assert res.ok
    assert calls == []
    assets = cp.data["assets"]
    assert [asset["asset_source"] for asset in assets] == ["local", "local"]
    for index, asset in enumerate(assets):
        assert asset["rendered"] is True
        assert Path(asset["image"]) == tmp_path / "assets" / f"{index}.png"
        _assert_png(Path(asset["image"]), (320, 180))
    summary = cp.data["asset_render"]
    assert summary["remote"] == 0 and summary["remote_files"] == []
    assert summary["dry_run"] is False and summary["rendered"] == 2
    assert "sk-test-secret" not in json.dumps(cp.data)


def test_explainer_assets_use_remote_generation_when_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """remote_assets + a key + out_dir: each shot asks the provider and records its source."""
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "sk-test-secret")
    calls = _fake_image_engine(
        monkeypatch,
        [_image_result("https://cdn.example/0.png"), _image_result("https://cdn.example/1.png")],
    )
    cp = _explainer_cp()
    cp.data.update({"out_dir": str(tmp_path), "remote_assets": True})
    res = assets_handler(cp)
    assert res.ok
    assert [(call["capability"], call["payload"]) for call in calls] == [
        ("image_gen", {"prompt": "The moon pulls the sea"}),
        ("image_gen", {"prompt": "Twice a day"}),
    ]
    assets = cp.data["assets"]
    assert [asset["asset_source"] for asset in assets] == ["remote", "remote"]
    assert [asset["remote_url"] for asset in assets] == ["https://cdn.example/0.png", "https://cdn.example/1.png"]
    assert [asset["image"] for asset in assets] == ["https://cdn.example/0.png", "https://cdn.example/1.png"]
    assert all(asset["rendered"] is False for asset in assets)
    assert not (tmp_path / "assets").exists()  # the remote still replaced the local render
    summary = cp.data["asset_render"]
    assert summary["remote"] == 2 and summary["remote_files"] == [asset["image"] for asset in assets]
    assert summary["rendered"] == 0 and summary["dry_run"] is False
    assert "sk-test-secret" not in json.dumps(cp.data)


def test_explainer_assets_remote_requires_a_provider_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    calls = _fake_image_engine(monkeypatch, [_image_result("https://cdn.example/remote.png")])
    cp = _explainer_cp()
    cp.data.update({"out_dir": str(tmp_path), "remote_assets": True, "width": 320, "height": 180})
    assets_handler(cp)
    assert calls == []
    assert [asset["asset_source"] for asset in cp.data["assets"]] == ["local", "local"]
    assert all(asset["rendered"] is True for asset in cp.data["assets"])


def test_explainer_assets_remote_requires_an_out_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "sk-test-secret")
    calls = _fake_image_engine(monkeypatch, [_image_result("https://cdn.example/remote.png")])
    cp = _explainer_cp()
    cp.data["remote_assets"] = True
    assets_handler(cp)
    assert calls == []
    assets = cp.data["assets"]
    assert [asset["asset_source"] for asset in assets] == ["local", "local"]
    assert [asset["image"] for asset in assets] == ["img_0.png", "img_1.png"]
    assert all(asset["rendered"] is False for asset in assets)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("error", "provider exploded"),
        ("dry_run", "provider dry run"),
        ("raises", "RuntimeError: connection lost"),
        ("no_url", "provider returned no image asset"),
    ],
)
def test_explainer_assets_remote_failure_falls_back_to_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, reason: str
) -> None:
    """A failed, dry or empty remote result records why and keeps the local PNG; it never raises."""
    _clear_provider_keys(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "sk-test-secret")
    scripted: Any = {
        "error": _image_result(None, ok=False, error="provider exploded"),
        "dry_run": _image_result(None, dry_run=True),
        "raises": RuntimeError("connection lost"),
        "no_url": _image_result(None),
    }[mode]
    calls = _fake_image_engine(monkeypatch, [scripted])
    cp = _explainer_cp()
    cp.data.update({"out_dir": str(tmp_path), "remote_assets": True, "width": 320, "height": 180})
    res = assets_handler(cp)
    assert res.ok
    assert len(calls) == 2  # one remote attempt per shot
    assets = cp.data["assets"]
    assert [asset["asset_source"] for asset in assets] == ["local", "local"]
    assert all(reason in asset["remote_error"] for asset in assets)
    for index, asset in enumerate(assets):
        assert asset["rendered"] is True
        assert Path(asset["image"]) == tmp_path / "assets" / f"{index}.png"
        _assert_png(Path(asset["image"]), (320, 180))
    summary = cp.data["asset_render"]
    assert summary["remote"] == 0 and summary["rendered"] == 2 and summary["dry_run"] is False
    assert "sk-test-secret" not in json.dumps(cp.data)
