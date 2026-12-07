"""Integration: avatar + character pipelines run end-to-end with real artifacts."""

from __future__ import annotations

from pathlib import Path

from vicp.core.pipelines import (
    AVATAR_ARTIFACT_HANDLERS,
    CHARACTER_HANDLERS,
    Checkpoint,
    CheckpointStore,
    PipelineRunner,
    load_manifest,
)
from vicp.server.web.pipeline_editor import PIPELINE_HANDLERS, list_pipelines


def test_avatar_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("pipeline_defs/avatar.yaml"))
    store = CheckpointStore(tmp_path / "avatar")
    store.save(Checkpoint(stage="avatar_select", data={"avatar_id": "a1", "provider": "heygen"}))
    runner = PipelineRunner(manifest, store)
    results = runner.run(AVATAR_ARTIFACT_HANDLERS)
    assert [r.stage for r in results] == ["avatar_select", "voice", "lip_sync", "compose"]
    assert all(r.ok for r in results)
    saved = store.load("lip_sync")
    assert saved is not None and saved.data["lip_sync"]["valid"] is True


def test_character_pipeline_runs(tmp_path: Path) -> None:
    manifest = load_manifest(Path("pipeline_defs/character.yaml"))
    store = CheckpointStore(tmp_path / "character")
    store.save(Checkpoint(stage="design", data={"character_id": "c1", "character_name": "Hero"}))
    runner = PipelineRunner(manifest, store)
    results = runner.run(CHARACTER_HANDLERS)
    assert [r.stage for r in results] == ["design", "rig", "poses", "actions", "qa"]
    assert all(r.ok for r in results)
    saved = store.load("qa")
    assert saved is not None and saved.data["character_qa"]["verdict"] == "pass"


def test_pipeline_editor_lists_avatar_and_character() -> None:
    out = list_pipelines()
    assert "avatar" in out["pipelines"] and "character" in out["pipelines"]
    assert "avatar" in PIPELINE_HANDLERS and "character" in PIPELINE_HANDLERS
