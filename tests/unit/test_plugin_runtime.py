"""Tests for the plugin runtime registry (workbenches, services and connectors)."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

from vicp.core import sandbox
from vicp.core.plugin_runtime import RUNTIME_KINDS, LoadedPlugin, PluginRegistry

ENTRY = """\
def run(params):
    return {"params": params, "ok": True}
"""

BROKEN_ENTRY = """\
raise RuntimeError("boom")
"""


def _manifest(**overrides: object) -> dict[str, object]:
    """A complete manifest declaring one workbench, one service and one connector."""
    data: dict[str, object] = {
        "name": "demo",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "workbenches": ["edit"],
        "services": [{"name": "tts", "kind": "speech"}],
        "connectors": ["github"],
    }
    data.update(overrides)
    return data


def _write_plugin(root: Path, dirname: str, payload: object, source: str = ENTRY, entry: str = "main.py") -> None:
    """Write ``root/dirname/plugin.json`` plus its entry module."""
    folder = root / dirname
    folder.mkdir()
    (folder / "plugin.json").write_text(json.dumps(payload), encoding="utf-8")
    (folder / entry).write_text(source, encoding="utf-8")


@pytest.fixture
def sandbox_ready() -> bool:
    """Skip the calling test when the sandbox cannot run in this environment."""
    try:
        sandbox.execute(
            "data",
            "def run(params):\n    return params\n",
            {},
            input_path=None,
            output_path=None,
            ffmpeg="",
            timeout_s=20.0,
            memory_mb=512,
        )
    except Exception:
        pytest.skip("the sandbox cannot run in this test environment")
    return True


def test_runtime_kinds() -> None:
    assert RUNTIME_KINDS == ("workbench", "service", "connector")


def test_load_registers_all_three_kinds_sandboxed(tmp_path: Path, sandbox_ready: bool) -> None:
    assert sandbox_ready
    _write_plugin(tmp_path, "demo", _manifest())
    registry = PluginRegistry()
    loaded = registry.load(str(tmp_path))
    assert len(loaded) == 1
    plugin = loaded[0]
    assert isinstance(plugin, LoadedPlugin)
    assert plugin.manifest.name == "demo"
    assert plugin.errors == []
    assert set(plugin.workbenches) == {"edit"}
    assert set(plugin.services) == {"tts"}
    assert set(plugin.connectors) == {"github"}
    # A sandboxed entry yields run({})'s JSON result.
    assert registry.get("workbench", "edit") == {"params": {}, "ok": True}
    assert registry.get("service", "tts") == {"params": {}, "ok": True}
    assert registry.get("connector", "github") == {"params": {}, "ok": True}
    assert registry.list("connector") == ["github"]
    assert registry.summary() == {"workbench": 1, "service": 1, "connector": 1}


def test_load_direct_mode_imports_modules(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest())
    registry = PluginRegistry(sandboxed=False)
    (plugin,) = registry.load(str(tmp_path))
    workbench = registry.get("workbench", "edit")
    assert isinstance(workbench, ModuleType)
    assert workbench.run({}) == {"params": {}, "ok": True}
    assert plugin.workbenches["edit"] is workbench


def test_load_records_a_broken_entry_instead_of_raising(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "broken", _manifest(name="broken"), source=BROKEN_ENTRY)
    registry = PluginRegistry(sandboxed=False)
    (plugin,) = registry.load(str(tmp_path))
    assert len(plugin.errors) == 3
    assert all("boom" in error for error in plugin.errors)
    assert plugin.workbenches == {}
    assert plugin.services == {}
    assert plugin.connectors == {}
    assert registry.get("workbench", "edit") is None
    assert registry.summary() == {"workbench": 0, "service": 0, "connector": 0}


def test_load_without_runtime_entries_does_not_load_the_entry(tmp_path: Path) -> None:
    payload = _manifest(name="plain", workbenches=[], services=[], connectors=[])
    _write_plugin(tmp_path, "plain", payload, source=BROKEN_ENTRY)
    (plugin,) = PluginRegistry().load(str(tmp_path))
    assert plugin.errors == []
    assert plugin.workbenches == plugin.services == plugin.connectors == {}


def test_load_records_a_nameless_service(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(services=[{"kind": "speech"}, {"name": "tts"}]))
    registry = PluginRegistry(sandboxed=False)
    (plugin,) = registry.load(str(tmp_path))
    assert any("service entry 0" in error for error in plugin.errors)
    assert registry.list("service") == ["tts"]


def test_load_missing_directory(tmp_path: Path) -> None:
    registry = PluginRegistry(sandboxed=False)
    assert registry.load(str(tmp_path / "does-not-exist")) == []
    assert registry.summary() == {"workbench": 0, "service": 0, "connector": 0}


def test_get_unknown_name(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest())
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert registry.get("workbench", "missing") is None
    assert registry.list("workbench") == ["edit"]


def test_get_rejects_an_invalid_kind() -> None:
    with pytest.raises(ValueError, match="widget"):
        PluginRegistry().get("widget", "edit")


def test_list_rejects_an_invalid_kind() -> None:
    with pytest.raises(ValueError, match="widget"):
        PluginRegistry().list("widget")


def test_unload_removes_an_entry_and_then_the_plugin(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest())
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    # A single registered entry, by name.
    assert registry.unload("edit")
    assert registry.get("workbench", "edit") is None
    assert registry.get("service", "tts") is not None
    # The whole plugin, by manifest name.
    assert registry.unload("demo")
    assert registry.summary() == {"workbench": 0, "service": 0, "connector": 0}
    assert not registry.unload("demo")
