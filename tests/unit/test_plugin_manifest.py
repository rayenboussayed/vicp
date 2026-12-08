"""Tests for the OpenFilm plugin manifest schema, discovery and entry loading."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from vicp.core import sandbox
from vicp.core.plugin_manifest import (
    KINDS,
    PluginManifest,
    by_capability,
    connector_plugins,
    discover,
    discover_entries,
    load_entry,
    parse_manifest,
    service_plugins,
    to_dict,
    validate_manifest,
    workbench_plugins,
)

DIRECT_ENTRY = """\
import math


def area(radius: float) -> float:
    return round(math.pi * radius * radius, 2)
"""

SANDBOXED_ENTRY = """\
def run(params):
    return {"total": sum(range(5))}
"""


def _manifest(**overrides: object) -> dict[str, object]:
    """A complete, valid manifest, with ``overrides`` applied on top."""
    data: dict[str, object] = {
        "name": "subtitle-burner",
        "version": "1.2.0",
        "kind": "effect",
        "entry": "plugin.py",
        "capabilities": ["subtitle_burn"],
        "description": "Burn subtitles into a clip.",
        "workbenches": ["edit"],
        "services": [{"name": "tts", "kind": "speech"}],
        "connectors": ["github"],
        "requires": ["ffmpeg"],
    }
    data.update(overrides)
    return data


def _write_plugin(root: Path, dirname: str, payload: object) -> Path:
    """Write ``payload`` as JSON to ``root/dirname/plugin.json`` and return the path."""
    folder = root / dirname
    folder.mkdir()
    path = folder / "plugin.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _plugin_with_entry(tmp_path: Path, source: str, *, name: str = "demo", entry: str = "main.py") -> PluginManifest:
    """Write a plugin directory with ``source`` as its entry and return the discovered manifest."""
    _write_plugin(tmp_path, name, _manifest(name=name, entry=entry))
    (tmp_path / name / entry).write_text(source, encoding="utf-8")
    return discover_entries(tmp_path)[0][0]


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


def test_kinds() -> None:
    assert sorted(KINDS) == ["connector", "editor", "effect"]


def test_parse_manifest_full() -> None:
    m = parse_manifest(_manifest())
    assert m == PluginManifest(
        name="subtitle-burner",
        version="1.2.0",
        kind="effect",
        entry="plugin.py",
        capabilities=["subtitle_burn"],
        description="Burn subtitles into a clip.",
        workbenches=["edit"],
        services=[{"name": "tts", "kind": "speech"}],
        connectors=["github"],
        requires=["ffmpeg"],
    )


def test_parse_manifest_defaults() -> None:
    m = parse_manifest({"name": "minimal", "version": "0.1.0", "kind": "editor", "entry": "main.py"})
    assert m.capabilities == []
    assert m.description == ""
    assert m.workbenches == []
    assert m.services == []
    assert m.connectors == []
    assert m.requires == []
    assert m.root is None


def test_parse_manifest_ignores_extra_keys() -> None:
    m = parse_manifest(_manifest(author="someone", homepage="https://example.com"))
    assert m.name == "subtitle-burner"


@pytest.mark.parametrize("key", ["name", "version", "kind", "entry"])
def test_parse_manifest_missing_required_key(key: str) -> None:
    data = _manifest()
    del data[key]
    with pytest.raises(ValueError, match=key):
        parse_manifest(data)


@pytest.mark.parametrize("key", ["name", "version", "kind", "entry"])
def test_parse_manifest_rejects_non_string_required_key(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        parse_manifest(_manifest(**{key: 3}))


@pytest.mark.parametrize("key", ["capabilities", "workbenches", "connectors", "requires"])
def test_parse_manifest_rejects_non_list(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        parse_manifest(_manifest(**{key: "subtitle_burn"}))


@pytest.mark.parametrize("key", ["capabilities", "workbenches", "connectors", "requires"])
def test_parse_manifest_rejects_non_string_item(key: str) -> None:
    with pytest.raises(ValueError, match=key):
        parse_manifest(_manifest(**{key: ["ok", 1]}))


def test_parse_manifest_rejects_non_string_description() -> None:
    with pytest.raises(ValueError, match="description"):
        parse_manifest(_manifest(description=None))


def test_parse_manifest_rejects_non_list_services() -> None:
    with pytest.raises(ValueError, match="services"):
        parse_manifest(_manifest(services="tts"))


def test_parse_manifest_rejects_non_object_service() -> None:
    with pytest.raises(ValueError, match="services"):
        parse_manifest(_manifest(services=[["name", "tts"]]))


@pytest.mark.parametrize("service", [{"name": 3}, {1: "tts"}])
def test_parse_manifest_rejects_non_string_service_mapping(service: dict[object, object]) -> None:
    with pytest.raises(ValueError, match="services"):
        parse_manifest(_manifest(services=[service]))


def test_validate_manifest_ok() -> None:
    assert validate_manifest(parse_manifest(_manifest())) == []


def test_validate_manifest_reports_every_problem() -> None:
    errors = validate_manifest(PluginManifest(name="", version="", kind="widget", entry="  "))
    assert len(errors) == 4
    assert any("name" in e for e in errors)
    assert any("version" in e for e in errors)
    assert any("entry" in e for e in errors)
    assert any("unknown kind" in e and "widget" in e for e in errors)


def test_to_dict_round_trips() -> None:
    m = parse_manifest(_manifest())
    data = to_dict(m)
    assert data == _manifest()
    assert parse_manifest(data) == m


def test_by_capability() -> None:
    manifests = [
        parse_manifest(_manifest(name="a", capabilities=["subtitle_burn", "grade"])),
        parse_manifest(_manifest(name="b", capabilities=["grade"])),
        parse_manifest(_manifest(name="c", capabilities=[])),
    ]
    assert [m.name for m in by_capability(manifests, "grade")] == ["a", "b"]
    assert [m.name for m in by_capability(manifests, "subtitle_burn")] == ["a"]
    assert by_capability(manifests, "missing") == []


def test_workbench_plugins() -> None:
    manifests = [
        parse_manifest(_manifest(name="with", workbenches=["edit"])),
        parse_manifest(_manifest(name="without", workbenches=[])),
    ]
    assert [m.name for m in workbench_plugins(manifests)] == ["with"]


def test_service_plugins() -> None:
    manifests = [
        parse_manifest(_manifest(name="with", services=[{"name": "tts"}])),
        parse_manifest(_manifest(name="without", services=[])),
    ]
    assert [m.name for m in service_plugins(manifests)] == ["with"]


def test_connector_plugins() -> None:
    manifests = [
        parse_manifest(_manifest(name="with", connectors=["github"])),
        parse_manifest(_manifest(name="without", connectors=[])),
    ]
    assert [m.name for m in connector_plugins(manifests)] == ["with"]


def test_discover_missing_directory(tmp_path: Path) -> None:
    assert discover(tmp_path / "does-not-exist") == []


def test_discover_finds_valid_plugins_sorted_by_name(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "zeta", _manifest(name="zeta"))
    _write_plugin(tmp_path, "alpha", _manifest(name="alpha"))
    # A manifest at the root itself is not a plugin directory and is ignored.
    (tmp_path / "plugin.json").write_text(json.dumps(_manifest(name="root")), encoding="utf-8")
    assert [p.name for p in discover(tmp_path)] == ["alpha", "zeta"]


def test_discover_accepts_old_manifests(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "old", {"name": "old", "version": "0.1.0", "kind": "editor", "entry": "main.py"})
    found = discover(tmp_path)
    assert len(found) == 1
    assert found[0].workbenches == []
    assert found[0].services == []
    assert found[0].connectors == []
    assert found[0].requires == []


def test_discover_skips_invalid_manifests(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "valid", _manifest(name="valid"))
    _write_plugin(tmp_path, "missing-key", {"name": "no-entry", "version": "1.0", "kind": "editor"})
    _write_plugin(tmp_path, "bad-kind", _manifest(name="bad-kind", kind="widget"))
    _write_plugin(tmp_path, "bad-type", _manifest(name=5))
    _write_plugin(tmp_path, "not-object", ["name", "version"])
    (tmp_path / "bad-json").mkdir()
    (tmp_path / "bad-json" / "plugin.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "not-utf8").mkdir()
    (tmp_path / "not-utf8" / "plugin.json").write_bytes(b"\xff\xfe\x00")
    # A directory named plugin.json is not readable as a file.
    (tmp_path / "dir-manifest" / "plugin.json").mkdir(parents=True)
    assert [p.name for p in discover(tmp_path)] == ["valid"]


def test_discover_entries_missing_directory(tmp_path: Path) -> None:
    assert discover_entries(tmp_path / "does-not-exist") == []


def test_discover_entries_returns_pairs_without_importing(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "alpha", _manifest(name="alpha", entry="main.py"))
    source = (
        "from pathlib import Path\n\n"
        'Path(__file__).with_name("imported.marker").write_text("imported", encoding="utf-8")\n\n\n'
        "def run(params):\n    return {}\n"
    )
    (tmp_path / "alpha" / "main.py").write_text(source, encoding="utf-8")
    # No entry file: the plugin is valid but has nothing to load.
    _write_plugin(tmp_path, "beta", _manifest(name="beta", entry="missing.py"))
    # Invalid manifest: skipped like in discover().
    _write_plugin(tmp_path, "gamma", _manifest(name="gamma", kind="widget"))
    pairs = discover_entries(tmp_path)
    assert [(m.name, path) for m, path in pairs] == [("alpha", tmp_path / "alpha" / "main.py")]
    assert pairs[0][0].root == tmp_path / "alpha"
    assert not (tmp_path / "alpha" / "imported.marker").exists()


@pytest.mark.parametrize(("entry", "expected"), [("pkg.mod", "pkg/mod.py"), ("pkg", "pkg/__init__.py")])
def test_discover_entries_resolves_module_entries(tmp_path: Path, entry: str, expected: str) -> None:
    _write_plugin(tmp_path, "pkg", _manifest(name="pkg", entry=entry))
    target = tmp_path / "pkg" / expected
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("def run(params):\n    return {}\n", encoding="utf-8")
    assert discover_entries(tmp_path)[0][1] == target


def test_to_dict_omits_root(tmp_path: Path) -> None:
    manifest = _plugin_with_entry(tmp_path, SANDBOXED_ENTRY)
    assert manifest.root is not None
    assert "root" not in to_dict(manifest)


def test_load_entry_direct_imports_the_module(tmp_path: Path) -> None:
    manifest = _plugin_with_entry(tmp_path, DIRECT_ENTRY)
    module = load_entry(manifest, sandboxed=False)
    assert module.area(2) == 12.57


def test_load_entry_sandboxed_runs_the_entry(tmp_path: Path, sandbox_ready: bool) -> None:
    assert sandbox_ready
    manifest = _plugin_with_entry(tmp_path, SANDBOXED_ENTRY)
    assert load_entry(manifest) == {"total": 10}


def test_load_entry_requires_a_root() -> None:
    with pytest.raises(ValueError, match="root"):
        load_entry(parse_manifest(_manifest()))


def test_load_entry_rejects_a_missing_entry(tmp_path: Path) -> None:
    manifest = parse_manifest(_manifest(entry="missing.py"))
    manifest.root = tmp_path
    with pytest.raises(FileNotFoundError, match=r"missing\.py"):
        load_entry(manifest)


def test_load_entry_direct_rejects_an_unknown_entry_type(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "odd", _manifest(name="odd", entry="main.weird"))
    (tmp_path / "odd" / "main.weird").write_text("x = 1\n", encoding="utf-8")
    manifest = discover_entries(tmp_path)[0][0]
    with pytest.raises(ImportError, match=r"main\.weird"):
        load_entry(manifest, sandboxed=False)


def test_load_entry_direct_import_failure_is_not_left_in_sys_modules(tmp_path: Path) -> None:
    manifest = _plugin_with_entry(tmp_path, "raise RuntimeError('boom')\n", name="broken")
    with pytest.raises(RuntimeError, match="boom"):
        load_entry(manifest, sandboxed=False)
    assert not any(name.startswith("vicp_plugin_broken_") for name in sys.modules)
