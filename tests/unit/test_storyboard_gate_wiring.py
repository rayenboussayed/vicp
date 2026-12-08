"""Unit: the storyboard gate blocks unapproved scenes in the asset_gen stage."""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.pipelines import Checkpoint
from vicp.core.pipelines.handlers import animation_asset_gen_handler, cinematic_asset_gen_handler
from vicp.core.storyboard_gate import GateStore, StoryboardGate, approve, gate_blocks, reject


def _store(tmp_path: Path) -> GateStore:
    return GateStore(tmp_path / "storyboard_gates")


def test_gate_blocks_missing_pending_and_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(StoryboardGate(scene_id="approved", status="approved"))
    store.save(StoryboardGate(scene_id="pending"))
    rejected = StoryboardGate(scene_id="rejected")
    store.save(reject(rejected, reason="bad framing"))

    assert gate_blocks(["approved", "pending", "rejected", "missing"], store) == [
        "pending",
        "rejected",
        "missing",
    ]
    assert gate_blocks([], store) == []


def test_gate_blocks_reports_a_repeated_scene_once(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(StoryboardGate(scene_id="s1"))

    assert gate_blocks(["s1", "s1"], store) == ["s1"]


def test_cinematic_asset_gen_blocks_until_every_scene_is_approved(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(StoryboardGate(scene_id="1", status="approved"))
    store.save(StoryboardGate(scene_id="2"))
    cp = Checkpoint(
        stage="asset_gen",
        data={
            "storyboard": {"shots": [{"id": 1}, {"id": 2}]},
            "require_storyboard_approval": True,
            "gate_store_path": str(store.path),
        },
    )

    blocked = cinematic_asset_gen_handler(cp)
    assert blocked.ok is False
    assert "2" in blocked.message and "1," not in blocked.message
    assert "assets" not in cp.data

    gate = store.get("2")
    assert gate is not None
    store.save(approve(gate))

    done = cinematic_asset_gen_handler(cp)
    assert done.ok is True
    assert [asset["shot"] for asset in done.data["assets"]] == [1, 2]


def test_animation_asset_gen_blocks_unapproved_scenes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(StoryboardGate(scene_id="3"))
    cp = Checkpoint(
        stage="asset_gen",
        data={
            "storyboard": {"shots": [{"id": 3}]},
            "require_storyboard_approval": True,
            "gate_store_path": str(store.path),
        },
    )

    result = animation_asset_gen_handler(cp)
    assert result.ok is False
    assert "3" in result.message


def test_asset_gen_without_the_flag_is_not_gated(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.save(StoryboardGate(scene_id="1"))
    cp = Checkpoint(
        stage="asset_gen",
        data={"storyboard": {"shots": [{"id": 1}]}, "gate_store_path": str(store.path)},
    )

    assert cinematic_asset_gen_handler(cp).ok is True
    assert animation_asset_gen_handler(cp).ok is True


def test_asset_gen_gate_store_defaults_to_the_service_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    store = GateStore(tmp_path / "data" / "storyboard_gates")
    store.save(StoryboardGate(scene_id="1"))
    cp = Checkpoint(
        stage="asset_gen",
        data={"storyboard": {"shots": [{"id": 1}]}, "require_storyboard_approval": True},
    )

    assert cinematic_asset_gen_handler(cp).ok is False
