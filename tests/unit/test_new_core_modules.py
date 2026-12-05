"""Tests for pipelines, providers, profiles, plugins, qc, budget, audit."""

from __future__ import annotations

import json
from pathlib import Path

from vicp.core.audit import Decision, DecisionLog
from vicp.core.budget import Budget, BudgetMode
from vicp.core.pipelines import CheckpointStore, PipelineManifest, load_manifest
from vicp.core.plugins import discover_plugins, load_plugin
from vicp.core.profiles import get_profile, list_profiles
from vicp.core.providers import ProviderSpec, select_provider


def test_load_manifest(tmp_path: Path) -> None:
    p = tmp_path / "m.yaml"
    p.write_text("name: x\ndescription: d\nstages:\n  - name: s1\n    human_gate: true\nrender_runtime: hyperframes\n")
    m = load_manifest(p)
    assert isinstance(m, PipelineManifest)
    assert m.name == "x"
    assert m.stages[0].name == "s1"
    assert m.stages[0].human_gate is True
    assert m.render_runtime == "hyperframes"


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    cp = store.load("s1")
    assert cp is None
    from vicp.core.pipelines import Checkpoint

    store.save(Checkpoint(stage="s1", status="running"))
    cp2 = store.load("s1")
    assert cp2 is not None and cp2.status == "running"
    store.approve("s1", by="alice")
    cp3 = store.load("s1")
    assert cp3 is not None and cp3.approved is True and cp3.approved_by == "alice"


def test_select_provider() -> None:
    cands = [
        ProviderSpec(name="a", capabilities={"tts"}, quality=0.9, cost_per_unit=0.1, latency_ms=100),
        ProviderSpec(name="b", capabilities={"tts"}, quality=0.5, cost_per_unit=0.01, latency_ms=50),
    ]
    r = select_provider("tts", cands, required_capabilities={"tts"})
    assert r is not None
    assert r.provider in {"a", "b"}


def test_select_provider_none() -> None:
    assert select_provider("tts", [], required_capabilities={"tts"}) is None


def test_profiles() -> None:
    assert "youtube_shorts" in list_profiles()
    p = get_profile("tiktok")
    assert p is not None and p.width == 1080 and p.height == 1920


def test_budget() -> None:
    b = Budget(cap_usd=1.0, mode=BudgetMode.CAP)
    assert b.reserve(0.5) is True
    assert b.reserve(0.6) is False
    b.reconcile(0.5, 0.4)
    assert b.spent_usd == 0.4


def test_plugin_discover(tmp_path: Path) -> None:
    (tmp_path / "p1").mkdir()
    (tmp_path / "p1" / "plugin.json").write_text(json.dumps({"name": "p1", "version": "1.0"}))
    plugins = discover_plugins(tmp_path)
    assert len(plugins) == 1
    assert plugins[0].name == "p1"
    assert load_plugin(tmp_path / "p1") is not None


def test_audit_log(tmp_path: Path) -> None:
    log = DecisionLog(tmp_path / "d.json")
    log.record(Decision(kind="provider_selection", chosen="a", alternatives=["b"]))
    assert len(log.all()) == 1
    assert log.by_kind("provider_selection")[0].chosen == "a"
    # reload
    log2 = DecisionLog(tmp_path / "d.json")
    assert len(log2.all()) == 1


def test_slideshow_risk() -> None:
    from vicp.core.qc import slideshow_risk_score

    r = slideshow_risk_score(repetition=1.0, shot_intent=1.0)
    assert 0.0 <= r.score <= 1.0
    assert r.level in {"low", "medium", "high", "critical"}
