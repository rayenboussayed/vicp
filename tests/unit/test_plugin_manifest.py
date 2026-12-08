"""Tests for the OpenFilm plugin manifest schema and discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vicp.core.plugin_manifest import KINDS, PluginManifest, discover, parse_manifest, to_dict, validate_manifest


def _manifest(**overrides: object) -> dict[str, object]:
    """A complete, valid manifest, with ``overrides`` applied on top."""
    data: dict[str, object] = {
        "name": "subtitle-burner",
        "version": "1.2.0",
        "kind": "effect",
        "entry": "plugin.py",
        "capabilities": ["subtitle_burn"],
        "description": "Burn subtitles into a clip.",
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
    )


def test_parse_manifest_defaults() -> None:
    m = parse_manifest({"name": "minimal", "version": "0.1.0", "kind": "editor", "entry": "main.py"})
    assert m.capabilities == []
    assert m.description == ""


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


def test_parse_manifest_rejects_non_list_capabilities() -> None:
    with pytest.raises(ValueError, match="capabilities"):
        parse_manifest(_manifest(capabilities="subtitle_burn"))


def test_parse_manifest_rejects_non_string_capability() -> None:
    with pytest.raises(ValueError, match="capabilities"):
        parse_manifest(_manifest(capabilities=["ok", 1]))


def test_parse_manifest_rejects_non_string_description() -> None:
    with pytest.raises(ValueError, match="description"):
        parse_manifest(_manifest(description=None))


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


def test_discover_missing_directory(tmp_path: Path) -> None:
    assert discover(tmp_path / "does-not-exist") == []


def test_discover_finds_valid_plugins_sorted_by_name(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "zeta", _manifest(name="zeta"))
    _write_plugin(tmp_path, "alpha", _manifest(name="alpha"))
    # A manifest at the root itself is not a plugin directory and is ignored.
    (tmp_path / "plugin.json").write_text(json.dumps(_manifest(name="root")), encoding="utf-8")
    assert [p.name for p in discover(tmp_path)] == ["alpha", "zeta"]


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
    assert [p.name for p in discover(tmp_path)] == ["valid"]
