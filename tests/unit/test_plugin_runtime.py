"""Tests for the plugin runtime registry (workbenches, services and connectors)."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import pytest

from vicp.core import sandbox
from vicp.core.plugin_runtime import (
    RUNTIME_KINDS,
    ConnectorDescriptor,
    LoadedPlugin,
    PluginRegistry,
    PluginTool,
    ServiceDescriptor,
    call_plugin_tool,
    find_connector,
    find_plugin_tool,
    find_service,
    list_plugin_tools,
    plugin_tools_state,
    service_status,
)

ENTRY = """\
def run(params):
    return {"params": params, "ok": True}
"""

BROKEN_ENTRY = """\
raise RuntimeError("boom")
"""

TOOL_ENTRY = """\
def double(x):
    return {"doubled": x * 2}


def tool_ping():
    return {"pong": True}


TOOLS = {"double": double}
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


def test_describe_services_and_connectors_from_a_plugin_tree(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "demo",
        _manifest(
            services=[
                {
                    "name": "tts",
                    "kind": "speech",
                    "api_key_env": "DEMO_TTS_KEY",
                    "models": "voice-a, voice-b",
                    "base_url": "https://tts.example",
                },
                {"name": "stt"},
            ],
        ),
    )
    _write_plugin(tmp_path, "alpha", _manifest(name="alpha", services=[], connectors=["slack"]))
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert registry.describe_services() == [
        ServiceDescriptor(
            name="tts",
            plugin="demo",
            api_key_env="DEMO_TTS_KEY",
            models=["voice-a", "voice-b"],
            base_url="https://tts.example",
        ),
        ServiceDescriptor(name="stt", plugin="demo"),
    ]
    # Plugins in manifest-name order (alpha before demo), connectors in declaration order.
    assert registry.describe_connectors() == [
        ConnectorDescriptor(name="slack", plugin="alpha"),
        ConnectorDescriptor(name="github", plugin="demo"),
    ]


def test_descriptors_tolerate_missing_keys(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(services=[{"name": "tts"}], connectors=["github"]))
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    (service,) = registry.describe_services()
    assert service == ServiceDescriptor(name="tts", plugin="demo", api_key_env=None, models=[], base_url=None)
    (connector,) = registry.describe_connectors()
    assert connector == ConnectorDescriptor(name="github", plugin="demo", target="", operations=[])


def test_service_status_reads_env_presence_never_the_value(monkeypatch: pytest.MonkeyPatch) -> None:
    descriptor = ServiceDescriptor(
        name="tts", plugin="demo", api_key_env="VICP_TEST_TTS_KEY", models=["m1"], base_url="https://tts.example"
    )
    monkeypatch.delenv("VICP_TEST_TTS_KEY", raising=False)
    assert service_status(descriptor) == {
        "name": "tts",
        "configured": False,
        "models": ["m1"],
        "base_url": "https://tts.example",
    }
    monkeypatch.setenv("VICP_TEST_TTS_KEY", "super-secret")
    status = service_status(descriptor)
    assert status["configured"] is True
    # The key's value never reaches the status view.
    assert "super-secret" not in json.dumps(status)
    assert service_status(ServiceDescriptor(name="no-key", plugin="demo"))["configured"] is False


def test_find_service_and_connector_by_name(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(services=[{"name": "tts"}, {"name": "stt"}], connectors=["github"]))
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert find_service(registry, "tts") == ServiceDescriptor(name="tts", plugin="demo")
    assert find_service(registry, "stt") == ServiceDescriptor(name="stt", plugin="demo")
    assert find_service(registry, "missing") is None
    assert find_connector(registry, "github") == ConnectorDescriptor(name="github", plugin="demo")
    assert find_connector(registry, "missing") is None


def test_descriptors_skip_malformed_entries(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest())
    registry = PluginRegistry(sandboxed=False)
    (plugin,) = registry.load(str(tmp_path))
    plugin.manifest.services = [
        {"name": "tts"},
        {"kind": "speech"},
        {"name": ""},
        {"name": 3},
        {"name": "typed", "api_key_env": 5, "models": 7, "base_url": []},
        ["name", "bad"],
        "nope",
    ]
    plugin.manifest.connectors = [
        "github",
        "",
        7,
        {"name": ""},
        {"name": "custom", "target": "api", "operations": ["read", 5]},
    ]
    assert registry.describe_services() == [
        ServiceDescriptor(name="tts", plugin="demo"),
        ServiceDescriptor(name="typed", plugin="demo"),
    ]
    assert registry.describe_connectors() == [
        ConnectorDescriptor(name="github", plugin="demo"),
        ConnectorDescriptor(name="custom", plugin="demo", target="api", operations=["read"]),
    ]


def test_descriptors_on_an_empty_registry() -> None:
    registry = PluginRegistry()
    assert registry.describe_services() == []
    assert registry.describe_connectors() == []
    assert find_service(registry, "tts") is None
    assert find_connector(registry, "github") is None


def test_plugin_tools_lists_tools_and_reads_each_entry_once(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(), source=TOOL_ENTRY)
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    tools = list_plugin_tools(registry)
    assert all(isinstance(tool, PluginTool) for tool in tools)
    # One entry object registered under three kinds is read once, as the first kind.
    assert [(tool.name, tool.plugin, tool.kind) for tool in tools] == [
        ("double", "demo", "workbench"),
        ("tool_ping", "demo", "workbench"),
    ]
    assert plugin_tools_state(registry) == [
        {"name": "double", "plugin": "demo", "kind": "workbench"},
        {"name": "tool_ping", "plugin": "demo", "kind": "workbench"},
    ]


def test_plugin_tools_skips_malformed_declarations(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "bad-mapping", _manifest(name="bad-mapping"), source='TOOLS = ["nope"]\n')
    _write_plugin(
        tmp_path,
        "bad-items",
        _manifest(name="bad-items"),
        source="TOOLS = {7: lambda: 1, 'bad': 3, 'ok': lambda: 1}\ntool_bad = 3\n",
    )
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert plugin_tools_state(registry) == [{"name": "ok", "plugin": "bad-items", "kind": "workbench"}]


def test_plugin_tools_on_an_empty_registry() -> None:
    registry = PluginRegistry()
    assert list_plugin_tools(registry) == []
    assert find_plugin_tool(registry, "anything") is None


def test_find_plugin_tool_resolves_duplicates_by_plugin_name(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "b", _manifest(name="b"), source=TOOL_ENTRY)
    _write_plugin(tmp_path, "a", _manifest(name="a"), source=TOOL_ENTRY)
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    tool = find_plugin_tool(registry, "double")
    assert tool is not None and tool.plugin == "a"  # manifest-name order, not load order


def test_call_plugin_tool_dispatches_and_validates(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(), source=TOOL_ENTRY)
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert call_plugin_tool(registry, "double", {"x": 4}) == {"doubled": 8}
    assert call_plugin_tool(registry, "tool_ping") == {"pong": True}
    with pytest.raises(ValueError, match=r"unknown plugin tool 'nope'.*double.*tool_ping"):
        call_plugin_tool(registry, "nope")
    with pytest.raises(TypeError, match=r"invalid arguments for plugin tool 'double'.*missing a required argument"):
        call_plugin_tool(registry, "double", {"y": 1})
    with pytest.raises(TypeError, match=r"invalid arguments for plugin tool 'tool_ping'.*'y'"):
        call_plugin_tool(registry, "tool_ping", {"y": 1})
    # Dispatch reads the registry at call time: an unload is visible immediately.
    registry.unload("demo")
    with pytest.raises(ValueError, match="available: none"):
        call_plugin_tool(registry, "double", {"x": 1})


def test_call_plugin_tool_calls_when_signature_is_unavailable(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "demo", _manifest(), source="TOOLS = {'locals': vars}\n")
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    assert isinstance(call_plugin_tool(registry, "locals"), dict)
