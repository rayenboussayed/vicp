"""Framework smoke pipeline: the smallest real run of the framework end to end.

The manifest, its handler registry and the pipeline editor must agree; every
handler must survive an empty or garbage checkpoint; and a full runner pass must
assemble a one second Timeline, rendering it when ``out_dir`` is given.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    SMOKE_HANDLERS,
    smoke_compose_handler,
    smoke_research_handler,
    smoke_script_handler,
)
from vicp.core.pipelines.manifest import load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

Handler = Callable[[Checkpoint], StageResult]

ROOT = Path(__file__).resolve().parents[2]

# handler -> the data key its stage must leave on the checkpoint
HANDLERS_WITH_KEYS: list[tuple[Handler, str]] = [
    (smoke_research_handler, "research"),
    (smoke_script_handler, "script"),
    (smoke_compose_handler, "compose"),
]


# --- manifest and registry ---


def test_manifest_loads() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "framework_smoke.yaml")
    assert manifest.name == "framework_smoke"
    assert [stage.name for stage in manifest.stages] == ["research", "script", "compose"]
    assert manifest.render_runtime == "ffmpeg"


def test_registry_matches_the_manifest() -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "framework_smoke.yaml")
    assert [stage.name for stage in manifest.stages] == list(SMOKE_HANDLERS)


# --- research ---


def test_research_records_defaults() -> None:
    cp = Checkpoint(stage="research", data={"topic": "  smoke  "})
    res = smoke_research_handler(cp)
    assert res.ok and res.stage == "research"
    assert cp.data["research"] == {"topic": "smoke", "sources": [], "brief": "smoke brief for smoke"}


def test_research_without_topic_uses_the_default() -> None:
    cp = Checkpoint(stage="research")
    res = smoke_research_handler(cp)
    assert res.ok
    assert cp.data["research"]["topic"] == "topic"


# --- script ---


def test_script_checks_the_supplied_lines() -> None:
    cp = Checkpoint(stage="script", data={"script": {"lines": ["Short hook?", "Body text here.", "Subscribe now!"]}})
    res = smoke_script_handler(cp)
    assert res.ok
    script = cp.data["script"]
    assert script["lines"] == ["Short hook?", "Body text here.", "Subscribe now!"]
    assert script["word_count"] == 7
    assert script["reading_time_s"] == pytest.approx(7 / 150.0 * 60.0, abs=0.01)
    assert script["has_hook"] is True
    assert script["issues"] == []


def test_script_accepts_a_multiline_string() -> None:
    cp = Checkpoint(stage="script", data={"script": "Short hook?\nBody line.\nLike and subscribe."})
    res = smoke_script_handler(cp)
    assert res.ok
    assert cp.data["script"]["lines"] == ["Short hook?", "Body line.", "Like and subscribe."]


def test_script_reports_issues_without_failing() -> None:
    cp = Checkpoint(stage="script", data={"script": {"lines": ["", " ".join(["word"] * 45), "no cta here"]}})
    res = smoke_script_handler(cp)
    assert res.ok
    issues = cp.data["script"]["issues"]
    assert any("empty" in issue.lower() for issue in issues)
    assert any("too long" in issue.lower() for issue in issues)
    assert any("cta" in issue.lower() for issue in issues)


def test_script_drafts_one_from_the_topic() -> None:
    cp = Checkpoint(stage="script", data={"topic": "rain"})
    res = smoke_script_handler(cp)
    assert res.ok
    lines = cp.data["script"]["lines"]
    assert lines[0] == "What if rain?"
    assert lines[-1].lower().startswith("subscribe")


# --- compose ---


def test_compose_assembles_a_one_second_timeline_without_out_dir() -> None:
    cp = Checkpoint(stage="compose", data={"script": {"lines": ["Short hook?", "Body line."]}})
    res = smoke_compose_handler(cp)
    assert res.ok
    assert "no media rendered" in res.message
    compose = cp.data["compose"]
    assert compose["duration_s"] == 1.0
    assert compose["rendered"] is False and compose["dry_run"] is True
    assert compose["layers"] == 2
    assert 0 < compose["caption_words"] <= 4
    timeline = compose["timeline"]
    assert timeline["duration_f"] == timeline["fps"]
    assert [layer["id"] for layer in timeline["layers"]] == ["bg", "title"]
    assert all(word["end"] <= 1.0 for word in timeline["captions"]["words"])


def test_compose_renders_a_tiny_file_when_out_dir_is_given(tmp_path: Path) -> None:
    cp = Checkpoint(
        stage="compose",
        data={
            "script": {"lines": ["Short hook?", "Body line."]},
            "out_dir": str(tmp_path / "out"),
            "fps": 10,
            "width": 160,
            "height": 90,
        },
    )
    res = smoke_compose_handler(cp)
    assert res.ok, res.message
    compose = cp.data["compose"]
    assert compose["rendered"] is True
    assert compose["dry_run"] is False
    out = Path(cp.data["out_dir"]) / "framework_smoke.mp4"
    assert out.is_file() and out.stat().st_size > 0
    assert compose["files"] == [str(out)]


def test_compose_reports_an_unusable_out_dir() -> None:
    cp = Checkpoint(stage="compose", data={"out_dir": "bad\x00dir"})
    res = smoke_compose_handler(cp)
    assert res.ok is False
    assert cp.data["compose"]["qc"] == "failed"


# --- runner ---


def test_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "framework_smoke.yaml")
    store = CheckpointStore(tmp_path / "smoke")
    store.save(Checkpoint(stage="research", data={"topic": "the framework"}))
    runner = PipelineRunner(manifest, store)
    results = runner.run(SMOKE_HANDLERS)
    assert [result.stage for result in results] == [stage.name for stage in manifest.stages]
    assert all(result.ok for result in results), [(r.stage, r.message) for r in results if not r.ok]
    saved = store.load("compose")
    assert saved is not None
    compose = saved.data["compose"]
    assert compose["duration_s"] == 1.0
    assert compose["rendered"] is False


def test_pipeline_renders_end_to_end(tmp_path: Path) -> None:
    manifest = load_manifest(ROOT / "pipeline_defs" / "framework_smoke.yaml")
    store = CheckpointStore(tmp_path / "smoke")
    store.save(
        Checkpoint(
            stage="research",
            data={"topic": "the framework", "out_dir": str(tmp_path / "out"), "fps": 10, "width": 160, "height": 90},
        )
    )
    runner = PipelineRunner(manifest, store)
    results = runner.run(SMOKE_HANDLERS)
    assert all(result.ok for result in results), [(r.stage, r.message) for r in results if not r.ok]
    saved = store.load("compose")
    assert saved is not None
    assert saved.data["compose"]["rendered"] is True
    assert (tmp_path / "out" / "framework_smoke.mp4").is_file()


def test_pipeline_appears_in_the_list_endpoint() -> None:
    from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines

    assert PIPELINE_HANDLERS["framework_smoke"] is SMOKE_HANDLERS
    listed = list_pipelines()
    assert "framework_smoke" in listed["pipelines"]
    assert "framework_smoke" in listed["handlers"]


# --- the robustness contract ---


@pytest.mark.parametrize(
    ("handler", "key"),
    HANDLERS_WITH_KEYS,
    ids=[handler.__name__ for handler, _ in HANDLERS_WITH_KEYS],
)
def test_handlers_are_robust_on_an_empty_checkpoint(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="empty"))
    assert isinstance(res, StageResult)
    assert res.data is not None
    assert key in res.data


GARBAGE: dict[str, Any] = {
    "topic": ["not", "a", "string"],
    "script": {"lines": [None, 3, {"text": "nope"}, ""]},
    "fps": "fast",
    "width": float("inf"),
    "height": "nan",
    "out_dir": "bad\x00dir",
}


@pytest.mark.parametrize(
    ("handler", "key"),
    HANDLERS_WITH_KEYS,
    ids=[handler.__name__ for handler, _ in HANDLERS_WITH_KEYS],
)
def test_handlers_accept_garbage_inputs(handler: Handler, key: str) -> None:
    res = handler(Checkpoint(stage="garbage", data=dict(GARBAGE)))
    assert isinstance(res, StageResult)
    assert res.data is not None and key in res.data
