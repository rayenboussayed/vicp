"""Integration: every pipeline is green with artifact validation forced on (parity guard).

Validation now runs automatically for stages that declare an artifact (and the manifest can ask for
it), so one stage declaration can drift away from the data its handler writes without any other test
noticing.  This guard runs EVERY manifest in ``pipeline_defs/`` through
:class:`~vicp.core.pipelines.runner.PipelineRunner` with validation forced on and requires each one to
finish green -- or to be listed in :data:`DISABLED` with a reason, which must also be a comment in the
pipeline's YAML and a note in ``docs/remaining-gaps.md``.

A pipeline whose forced run fails is never silently tolerated: fix the handler data (only missing
required artifact keys may be added) or disable the manifest explicitly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.artifact_schema import schema_for
from vicp.core.pipelines import Checkpoint, CheckpointStore, PipelineRunner, load_manifest
from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS

PIPELINE_DEFS = Path(__file__).resolve().parents[2] / "pipeline_defs"
PIPELINES = sorted(path.stem for path in PIPELINE_DEFS.glob("*.yaml"))

# Pipelines that keep validate_artifacts off on purpose: name -> why it cannot be enabled.
# An entry here must also be a comment in its YAML and a note in docs/remaining-gaps.md, and the
# pipeline must genuinely still fail the forced run (the parity test below enforces that).
DISABLED: dict[str, str] = {}


def _run_forced(name: str, root: Path) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Run one pipeline with validation forced on; return stage order, manifest order and failures."""
    manifest = load_manifest(PIPELINE_DEFS / f"{name}.yaml")
    store = CheckpointStore(root / name)
    store.save(Checkpoint(stage=manifest.stages[0].name, data={"topic": "topic"}))
    runner = PipelineRunner(manifest, store, validate_artifacts=True)
    results = runner.run(PIPELINE_HANDLERS[name], stop_on_gate=False)
    for result in results:
        if result.ok:
            store.approve(result.stage)
    failures = [(result.stage, result.message) for result in results if not result.ok]
    return [result.stage for result in results], [stage.name for stage in manifest.stages], failures


@pytest.mark.parametrize("name", PIPELINES)
def test_pipeline_passes_with_artifact_validation_forced_on(name: str, tmp_path: Path) -> None:
    ran, planned, failures = _run_forced(name, tmp_path)
    if name in DISABLED:
        assert failures, f"{name} is documented as disabled ({DISABLED[name]}) but passes; enable it and drop the entry"
        return
    assert not failures, (
        f"{name} fails artifact validation: {failures}. Fix the handler data, or add the pipeline to "
        f"DISABLED with a YAML comment and a docs/remaining-gaps.md note."
    )
    assert ran == planned


def test_enabled_manifests_declare_known_artifacts() -> None:
    assert PIPELINES, "no pipeline manifests found"
    for name in PIPELINES:
        manifest = load_manifest(PIPELINE_DEFS / f"{name}.yaml")
        declared = [stage for stage in manifest.stages if stage.artifact or stage.produces]
        for stage in declared:
            if stage.artifact:
                assert schema_for(stage.artifact) is not None, (name, stage.name, stage.artifact)
        if manifest.validate_artifacts:
            assert declared, f"{name} opts into validation but declares no artifact"
