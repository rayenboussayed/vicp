"""Unit: named artifact schemas and their use by the pipeline runner (OpenMontage audit #70)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from vicp.core.artifact_schema import SCHEMAS, ArtifactSchema, schema_for, validate_named
from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import SMOKE_HANDLERS
from vicp.core.pipelines.manifest import PipelineManifest, Stage, load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

# One minimal payload satisfying every typed key of each registered schema.
GOOD: dict[str, dict[str, Any]] = {
    "research_brief": {"topic": "rust", "sources": ["doc"], "brief": "short"},
    "proposal_packet": {"title": "packet", "concepts": ["a"], "chosen": "a"},
    "brief": {"title": "brief", "topic": "rust", "audience": "devs", "duration_s": 12.5},
    "script": {"lines": ["hook"], "word_count": 1},
    "scene_plan": {"scenes": []},
    "asset_manifest": {"assets": []},
    "edit_decisions": {"decisions": []},
    "render_report": {"output": "final.mp4", "ok": True, "duration_s": 1.5, "layers": 2},
    "publish_log": {"platforms": ["youtube"]},
    "review": {"verdict": "pass", "score": 8, "notes": []},
    "cost_log": {"entries": [], "total_usd": 0.5},
    "decision_log": {"decisions": []},
    "final_review": {"verdict": "pass", "approved": True},
    "source_media_review": {"files": []},
    "video_analysis_brief": {"path": "in.mp4", "duration_s": 2.0, "scenes": []},
    "character_design": {"characters": []},
    "rig_plan": {"parts": []},
    "pose_library": {"poses": []},
    "action_timeline": {"actions": []},
    "character_qa_report": {"verdict": "pass", "character_id": "c1", "issues": []},
}


def _wrong(expected: type) -> object:
    """A value that is definitely not of *expected* type."""
    if expected is str:
        return 1
    if expected in (int, float):
        return "1"
    if expected is bool:
        return 1
    if expected is list:
        return {}
    return object()


def test_registry_covers_the_canonical_artifact_names() -> None:
    from vicp.core.artifacts import ARTIFACT_TYPES

    assert sorted(SCHEMAS) == sorted(ARTIFACT_TYPES)
    assert set(GOOD) == set(SCHEMAS)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_accepts_good_data(name: str) -> None:
    assert SCHEMAS[name].validate(GOOD[name]) == []
    assert validate_named(name, GOOD[name]) == []


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_reports_every_missing_required_key(name: str) -> None:
    schema = SCHEMAS[name]
    data = {key: value for key, value in GOOD[name].items() if key not in schema.required_keys}
    errors = schema.validate(data)
    for key in schema.required_keys:
        assert any(key in error for error in errors), (key, errors)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_rejects_every_wrongly_typed_key(name: str) -> None:
    schema = SCHEMAS[name]
    for key, expected in schema.key_types.items():
        errors = schema.validate({**GOOD[name], key: _wrong(expected)})
        assert any(key in error for error in errors), (key, errors)


def test_validate_details_and_lookup() -> None:
    schema = ArtifactSchema(name="demo", required_keys=["id"], key_types={"id": str, "count": int})
    assert schema.validate({"id": "x"}) == []
    assert schema.validate({"count": 2}) == ["demo: missing required key: id"]
    assert schema.validate({"id": 3}) == ["demo: key 'id' expected str, got int"]
    assert schema.validate({"id": "x", "count": True}) == ["demo: key 'count' expected int, got bool"]
    assert schema.validate({"id": "x", "count": 2.5}) == ["demo: key 'count' expected int, got float"]
    assert schema_for("script") is SCHEMAS["script"]
    assert schema_for("nope") is None
    assert validate_named("nope", {}) == ["unknown artifact schema: nope"]


# --- the runner validates before the checkpoint write ---


def _runner(
    tmp_path: Path,
    *,
    validate: bool | None = None,
    artifact: str = "script",
    produces: list[str] | None = None,
    manifest_asks: bool = False,
) -> tuple[PipelineRunner, CheckpointStore]:
    store = CheckpointStore(tmp_path)
    stage = Stage(name="make_script", produces=["script"] if produces is None else produces, artifact=artifact)
    manifest = PipelineManifest(name="fake", stages=[stage], validate_artifacts=manifest_asks)
    runner = PipelineRunner(manifest, store, validate_artifacts=validate)
    return runner, store


def _handler(data: dict[str, Any]) -> Callable[[Checkpoint], StageResult]:
    def handler(_cp: Checkpoint) -> StageResult:
        return StageResult(stage="make_script", ok=True, data=data)

    return handler


def _script_handler(payload: dict[str, Any]) -> Callable[[Checkpoint], StageResult]:
    return _handler({"script": payload})


def test_runner_validation_on_accepts_good_stage(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=True)
    results = runner.run({"make_script": _script_handler({"lines": ["hook"], "word_count": 1})})
    assert [result.ok for result in results] == [True]
    assert results[0].errors == []
    assert results[0].validated is True
    cp = store.load("make_script")
    assert cp is not None and cp.status == "completed"
    assert cp.data["script"] == {"lines": ["hook"], "word_count": 1}


def test_runner_validation_on_rejects_bad_stage_and_skips_checkpoint(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=True)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [False]
    assert any("lines" in error for error in results[0].errors)
    assert results[0].message.startswith("artifact validation failed")
    cp = store.load("make_script")
    # Only the pre-run checkpoint exists: the stage output was never persisted.
    assert cp is not None and cp.status != "completed"
    assert "script" not in cp.data


def test_runner_validation_on_reports_missing_produced_key(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, validate=True)

    def handler(_cp: Checkpoint) -> StageResult:
        return StageResult(stage="make_script", ok=True, data={})

    results = runner.run({"make_script": handler})
    assert [result.ok for result in results] == [False]
    assert any("missing produced key: script" in error for error in results[0].errors)


def test_runner_validation_on_rejects_unknown_schema(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, validate=True, artifact="no_such_artifact")
    results = runner.run({"make_script": _script_handler({"lines": []})})
    assert [result.ok for result in results] == [False]
    assert any("unknown artifact schema: no_such_artifact" in error for error in results[0].errors)


def test_runner_validation_off_keeps_old_behaviour(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=False)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [True]
    assert results[0].errors == []
    assert results[0].validated is False
    cp = store.load("make_script")
    assert cp is not None and cp.status == "completed"
    assert cp.data["script"] == {"lines": "not-a-list"}


def test_runner_validation_on_rejects_non_mapping_produced_value(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, validate=True)
    results = runner.run({"make_script": _handler({"script": ["not", "a", "dict"]})})
    assert [result.ok for result in results] == [False]
    assert any("is not a mapping" in error for error in results[0].errors)


def test_runner_validates_whole_data_when_stage_declares_no_produces(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path / "good", validate=True, produces=[], artifact="script")
    results = runner.run({"make_script": _handler({"lines": ["hook"]})})
    assert [result.ok for result in results] == [True]
    assert store.load("make_script") is not None
    runner_bad, _store = _runner(tmp_path / "bad", validate=True, produces=[], artifact="script")
    results_bad = runner_bad.run({"make_script": _handler({"lines": "nope"})})
    assert [result.ok for result in results_bad] == [False]


def test_runner_without_artifact_or_produces_skips_schema_check(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=True, produces=[], artifact="")
    results = runner.run({"make_script": _handler({"anything": object()})})
    assert [result.ok for result in results] == [True]
    assert store.load("make_script") is not None


def test_runner_infers_schema_from_produced_key_and_ignores_unknown_keys(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path / "script", validate=True, artifact="")
    bad = runner.run({"make_script": _handler({"script": {"lines": "nope"}})})
    assert [result.ok for result in bad] == [False]
    runner_free, _store = _runner(tmp_path / "free", validate=True, artifact="", produces=["notes"])
    free = runner_free.run({"make_script": _handler({"notes": ["anything"]})})
    assert [result.ok for result in free] == [True]


def test_runner_validation_on_keeps_failed_stage_behaviour(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=True)

    def handler(_cp: Checkpoint) -> StageResult:
        return StageResult(stage="make_script", ok=False, message="boom")

    results = runner.run({"make_script": handler})
    assert [result.ok for result in results] == [False]
    assert results[0].errors == []
    cp = store.load("make_script")
    assert cp is not None and cp.status == "failed"


def test_manifest_loads_artifact_names(tmp_path: Path) -> None:
    path = tmp_path / "demo.yaml"
    path.write_text(
        "name: demo\n"
        "stages:\n"
        "  - name: research\n"
        "    produces: [research]\n"
        "    artifact: research_brief\n"
        "  - name: compose\n"
        "    produces: compose\n"
        "    artifact: render_report\n",
        encoding="utf-8",
    )
    manifest = load_manifest(path)
    research = manifest.stage_by_name("research")
    assert research is not None
    assert research.produces == ["research"] and research.artifact == "research_brief"
    compose = manifest.stage_by_name("compose")
    assert compose is not None
    assert compose.produces == ["compose"] and compose.artifact == "render_report"


# --- the manifest can ask for validation itself ---


def test_manifest_validate_artifacts_defaults_off_and_parses_true(tmp_path: Path) -> None:
    silent = tmp_path / "silent.yaml"
    silent.write_text("name: demo\nstages:\n  - name: research\n", encoding="utf-8")
    assert load_manifest(silent).validate_artifacts is False
    asking = tmp_path / "asking.yaml"
    asking.write_text("name: demo\nvalidate_artifacts: true\nstages:\n  - name: research\n", encoding="utf-8")
    assert load_manifest(asking).validate_artifacts is True


def test_runner_validates_when_the_manifest_asks(tmp_path: Path) -> None:
    # No validate_artifacts argument: the manifest alone turns validation on.
    runner, store = _runner(tmp_path, manifest_asks=True)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [False]
    assert results[0].validated is True
    assert any("lines" in error for error in results[0].errors)
    assert results[0].message.startswith("artifact validation failed")
    cp = store.load("make_script")
    assert cp is not None and cp.status != "completed"
    assert "script" not in cp.data


def test_manifest_validation_failure_stops_without_a_checkpoint(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    stages = [Stage(name="make_script", produces=["script"], artifact="script"), Stage(name="later")]
    runner = PipelineRunner(PipelineManifest(name="fake", stages=stages, validate_artifacts=True), store)
    ran: list[str] = []

    def later(_cp: Checkpoint) -> StageResult:
        ran.append("later")
        return StageResult(stage="later", ok=True)

    results = runner.run({"make_script": _script_handler({"lines": "nope"}), "later": later})
    assert [result.stage for result in results] == ["make_script"]
    assert results[0].ok is False
    assert ran == []
    cp = store.load("make_script")
    assert cp is not None and cp.status != "completed"
    assert "script" not in cp.data


# --- validation is automatic by default ---


def test_runner_validates_automatically_when_a_stage_declares_an_artifact(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path / "good")
    results = runner.run({"make_script": _script_handler({"lines": ["hook"], "word_count": 1})})
    assert [result.ok for result in results] == [True]
    assert results[0].validated is True
    assert store.load("make_script") is not None

    bad_runner, bad_store = _runner(tmp_path / "bad")
    bad = bad_runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in bad] == [False]
    assert bad[0].validated is True
    assert any("lines" in error for error in bad[0].errors)
    cp = bad_store.load("make_script")
    assert cp is not None and cp.status != "completed"
    assert "script" not in cp.data


def test_runner_explicit_false_disables_validation_even_with_artifact_stages(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, validate=False)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [True]
    assert results[0].validated is False
    cp = store.load("make_script")
    assert cp is not None and cp.status == "completed"


def test_runner_explicit_false_disables_validation_a_manifest_asks_for(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, validate=False, manifest_asks=True)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [True]
    assert results[0].validated is False


def test_runner_explicit_true_forces_validation_without_a_declared_artifact(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, validate=True, artifact="", produces=["script"])
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [False]
    assert results[0].validated is True
    assert any("lines" in error for error in results[0].errors)


def test_manifest_flag_still_validates_without_artifact_stages(tmp_path: Path) -> None:
    runner, _store = _runner(tmp_path, artifact="", produces=["script"], manifest_asks=True)
    results = runner.run({"make_script": _script_handler({"lines": "not-a-list"})})
    assert [result.ok for result in results] == [False]
    assert results[0].validated is True


def test_manifest_without_artifacts_never_validates(tmp_path: Path) -> None:
    runner, store = _runner(tmp_path, artifact="", produces=["notes"])
    results = runner.run({"make_script": _handler({"notes": ["anything"]})})
    assert [result.ok for result in results] == [True]
    assert results[0].validated is False
    assert store.load("make_script") is not None


def test_framework_smoke_pipeline_runs_green_with_manifest_validation(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    manifest = load_manifest(root / "pipeline_defs" / "framework_smoke.yaml")
    assert manifest.validate_artifacts is True
    assert [(stage.name, stage.produces, stage.artifact) for stage in manifest.stages] == [
        ("research", ["research"], "research_brief"),
        ("script", ["script"], "script"),
        ("compose", ["compose"], "render_report"),
    ]
    store = CheckpointStore(tmp_path / "smoke")
    store.save(Checkpoint(stage="research", data={"topic": "the framework"}))
    results = PipelineRunner(manifest, store).run(SMOKE_HANDLERS)
    assert [result.stage for result in results] == [stage.name for stage in manifest.stages]
    assert all(result.ok for result in results), [(r.stage, r.message) for r in results if not r.ok]
