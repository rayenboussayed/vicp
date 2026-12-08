"""Unit: the pipeline stages that run real core logic (OpenMontage audit P1 rows 1/2/6/8/9/11).

Each changed handler is exercised with an empty checkpoint, realistic data and the
garbage sweep, and every stage that could claim an output asserts the honest
dry-run instead when its media is missing.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.handlers import (
    ANIMATION_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    HANDLERS,
    HYBRID_HANDLERS,
    LOCALIZATION_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    animation_asset_gen_handler,
    animation_compose_handler,
    assets_handler,
    clip_compose_handler,
    clip_cut_handler,
    clip_ingest_handler,
    clip_rank_handler,
    compose_handler,
    edit_handler,
    hybrid_source_ingest_handler,
    hybrid_support_visuals_handler,
    localization_compose_handler,
    localization_lipsync_handler,
    localization_tts_handler,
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
