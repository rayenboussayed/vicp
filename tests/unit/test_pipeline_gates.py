"""Pipeline approval gates and checkpoint safety."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from vicp.core.pipelines import (
    Checkpoint,
    CheckpointStore,
    PipelineManifest,
    PipelineRunner,
    Stage,
    StageResult,
)
from vicp.core.providers.adapters import all_providers
from vicp.server.web.pipeline_editor import _providers_by_stage


def _handler(calls: list[str]) -> Callable[[Checkpoint], StageResult]:
    def handler(cp: Checkpoint) -> StageResult:
        calls.append(cp.stage)
        return StageResult(stage=cp.stage, ok=True, data={"ran": cp.stage})

    return handler


def test_gated_stage_pauses_before_execution(tmp_path: Path) -> None:
    manifest = PipelineManifest(
        name="p",
        stages=[Stage(name="s1"), Stage(name="gate1", human_gate=True), Stage(name="s3")],
    )
    store = CheckpointStore(tmp_path)
    calls: list[str] = []
    handler = _handler(calls)
    results = PipelineRunner(manifest, store).run(
        {"s1": handler, "gate1": handler, "s3": handler},
        stop_on_gate=True,
    )
    assert calls == ["s1"]
    assert [r.stage for r in results] == ["s1", "gate1"]
    assert results[-1].ok is False
    assert "awaiting approval" in results[-1].message
    saved = store.load("gate1")
    assert saved is not None
    assert saved.status == "awaiting_approval"
    assert saved.approved is False


def test_human_approval_resumes_gated_stage(tmp_path: Path) -> None:
    manifest = PipelineManifest(name="p", stages=[Stage(name="gate1", human_gate=True)])
    store = CheckpointStore(tmp_path)
    calls: list[str] = []
    handler = _handler(calls)
    runner = PipelineRunner(manifest, store)
    runner.run({"gate1": handler}, stop_on_gate=True)
    assert calls == []
    assert store.approve("missing_stage") is None
    approved = store.approve("gate1", by="alice")
    assert approved is not None
    assert approved.approved is True
    assert approved.status == "pending"
    results = runner.run({"gate1": handler}, stop_on_gate=True)
    assert calls == ["gate1"]
    assert results[0].ok is True
    saved = store.load("gate1")
    assert saved is not None
    assert saved.status == "completed"
    assert saved.approved_by == "alice"


def test_auto_policy_preapproval_allows_completion(tmp_path: Path) -> None:
    manifest = PipelineManifest(name="p", stages=[Stage(name="gate1", human_gate=True)])
    store = CheckpointStore(tmp_path)
    calls: list[str] = []
    handler = _handler(calls)
    results = PipelineRunner(manifest, store).run({"gate1": handler}, stop_on_gate=False)
    assert calls == ["gate1"]
    assert all(r.ok for r in results)
    saved = store.load("gate1")
    assert saved is not None
    assert saved.status == "completed"
    assert saved.approved is True
    assert saved.approved_by == "auto-policy"
    again = store.approve("gate1", by="alice")
    assert again is not None and again.status == "completed"


def test_auto_policy_failure_skips_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = PipelineManifest(name="p", stages=[Stage(name="gate1", human_gate=True)])
    store = CheckpointStore(tmp_path)
    monkeypatch.setattr(store, "approve", lambda stage, by="auto-policy": None)
    calls: list[str] = []
    handler = _handler(calls)
    results = PipelineRunner(manifest, store).run({"gate1": handler}, stop_on_gate=False)
    assert calls == []
    assert results[-1].ok is False
    assert "auto-policy" in results[-1].message


def test_save_rejects_unapproved_completed_gated_checkpoint(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    with pytest.raises(ValueError, match="gated stage cannot complete without approval"):
        store.save(Checkpoint(stage="gate1", status="completed", human_gate=True))
    assert store.load("gate1") is None
    store.save(Checkpoint(stage="gate1", status="completed", human_gate=True, approved=True, approved_by="alice"))
    saved = store.load("gate1")
    assert saved is not None and saved.status == "completed"
    with pytest.raises(ValueError, match="invalid checkpoint status"):
        store.save(Checkpoint(stage="s1", status="bogus"))


def test_stage_name_traversal_rejected_on_save_and_load(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    with pytest.raises(ValueError, match="invalid stage name"):
        store.save(Checkpoint(stage="../evil"))
    with pytest.raises(ValueError, match="invalid stage name"):
        store.load("../evil")
    assert not (tmp_path.parent / "evil.json").exists()


def test_symlinked_checkpoint_escaping_root_rejected(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    target = tmp_path.parent / f"{tmp_path.name}-target.json"
    target.write_text(json.dumps({"stage": "s1", "status": "running"}), encoding="utf-8")
    (tmp_path / "s1.json").symlink_to(target)
    with pytest.raises(ValueError, match="escapes store root"):
        store.load("s1")


def test_superseded_checkpoint_archived_on_second_save(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    store.save(Checkpoint(stage="s1", status="running", data={"v": 1}))
    store.save(Checkpoint(stage="s1", status="running", data={"v": 2}))
    archived = sorted((tmp_path / "archive").glob("s1.*.json"))
    assert len(archived) == 1
    first = json.loads(archived[0].read_text(encoding="utf-8"))
    assert first["data"] == {"v": 1}
    saved = store.load("s1")
    assert saved is not None and saved.data == {"v": 2}


def test_failed_atomic_save_cleans_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CheckpointStore(tmp_path)

    def boom(src: object, dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        store.save(Checkpoint(stage="s1", status="running"))
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    assert store.load("s1") is None


def test_load_tolerates_unknown_keys(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    (tmp_path / "s1.json").write_text(
        json.dumps({"stage": "s1", "mystery": 123, "future_field": {"x": 1}}),
        encoding="utf-8",
    )
    saved = store.load("s1")
    assert saved is not None
    assert saved.stage == "s1"
    assert saved.status == "pending"


def test_load_rejects_invalid_status(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    (tmp_path / "s1.json").write_text(json.dumps({"stage": "s1", "status": "bogus"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid checkpoint status"):
        store.load("s1")


def test_load_rejects_non_object_checkpoint(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    (tmp_path / "s1.json").write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        store.load("s1")


def test_editor_providers_use_real_catalog_grouped_by_tools() -> None:
    manifest = PipelineManifest(
        name="p",
        stages=[Stage(name="voice", tools=["tts"]), Stage(name="research")],
    )
    providers = _providers_by_stage(manifest)
    catalog_names = {p.name for p in all_providers()}
    assert providers["voice"]
    assert all("tts" in p.capabilities for p in providers["voice"])
    assert {p.name for p in providers["voice"]} <= catalog_names
    assert {p.name for p in providers["research"]} == catalog_names
    assert all(not p.name.endswith("-provider") for p in providers["voice"])


def test_failed_replace_preserves_live_checkpoint_and_archives_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CheckpointStore(tmp_path)
    store.save(Checkpoint(stage="s1", status="running", data={"v": 1}))

    def boom(src: object, dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        store.save(Checkpoint(stage="s1", status="running", data={"v": 2}))
    monkeypatch.undo()
    # The live checkpoint is still v1 (archive-by-hardlink, not rename), and
    # the superseded copy exists in the archive.
    saved = store.load("s1")
    assert saved is not None and saved.data == {"v": 1}
    archived = sorted((tmp_path / "archive").glob("s1.*.json"))
    assert len(archived) == 1
    assert json.loads(archived[0].read_text(encoding="utf-8"))["data"] == {"v": 1}


def test_load_rejects_stage_mismatch(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    (tmp_path / "s1.json").write_text(json.dumps({"stage": "other", "status": "pending"}), encoding="utf-8")
    with pytest.raises(ValueError, match="stage mismatch"):
        store.load("s1")


def test_archive_symlink_escape_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    store_root = tmp_path / "store"
    store_root.mkdir()
    (store_root / "archive").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="archive escapes"):
        CheckpointStore(store_root)
