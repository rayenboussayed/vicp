"""Plugin loader plus residual uncovered core: config, db cache, decision/local-AI logs."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

import vicp.core.config as config_mod
from vicp.core.config import Settings, skia_available
from vicp.core.db import Store
from vicp.core.decision_log import Decision, DecisionLog
from vicp.core.local_ai_store import LocalAIStore
from vicp.core.plugins.loader import ALLOWED_MANIFEST_KEYS, PluginManifest, discover_plugins, load_plugin, order_plugins


def _plugin_dir(root: Path, dirname: str, payload: str) -> Path:
    directory = root / dirname
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plugin.json").write_text(payload, encoding="utf-8")
    return directory


def _plugin(root: Path, dirname: str, payload: dict[str, object]) -> Path:
    return _plugin_dir(root, dirname, json.dumps(payload))


# --- load_plugin: rejection paths ------------------------------------------------------------


def test_load_plugin_missing_manifest_returns_none(tmp_path: Path) -> None:
    empty = tmp_path / "bare"
    empty.mkdir()
    assert load_plugin(empty) is None
    assert load_plugin(tmp_path / "does-not-exist") is None


def test_load_plugin_bad_json_returns_none(tmp_path: Path) -> None:
    assert load_plugin(_plugin_dir(tmp_path, "broken", "{not json")) is None
    assert load_plugin(_plugin_dir(tmp_path, "empty", "")) is None


@pytest.mark.parametrize("payload", ["[1, 2]", '"a name"', "42", "null", "true", '{"version": "1.0"}', "{}"])
def test_load_plugin_non_dict_or_nameless_returns_none(tmp_path: Path, payload: str) -> None:
    assert load_plugin(_plugin_dir(tmp_path, "p", payload)) is None


# --- load_plugin: happy paths -------------------------------------------------------------------


def test_load_plugin_minimal_manifest_defaults(tmp_path: Path) -> None:
    directory = _plugin(tmp_path, "p1", {"name": "p1"})
    manifest = load_plugin(directory)
    assert manifest is not None
    assert manifest.name == "p1"
    assert manifest.version == "0.0.0"
    assert manifest.requires == [] and manifest.provides == [] and manifest.permissions == []
    assert manifest.entry is None
    assert manifest.root == directory


def test_load_plugin_full_manifest_and_unknown_key_stripping(tmp_path: Path) -> None:
    directory = _plugin(
        tmp_path,
        "full",
        {
            "name": "full",
            "version": "1.2.3",
            "requires": ["core>=1"],
            "provides": ["tts"],
            "permissions": ["network"],
            "entry": "main.py",
            "evil": "rm -rf /",
            "unknown": 123,
        },
    )
    manifest = load_plugin(directory)
    assert manifest is not None
    assert (manifest.version, manifest.requires, manifest.provides, manifest.permissions, manifest.entry) == (
        "1.2.3",
        ["core>=1"],
        ["tts"],
        ["network"],
        "main.py",
    )
    assert not hasattr(manifest, "evil")
    assert not hasattr(manifest, "unknown")
    assert set(manifest.__dict__) <= ALLOWED_MANIFEST_KEYS | {"root", "errors"}


def test_load_plugin_accepts_string_path(tmp_path: Path) -> None:
    directory = _plugin(tmp_path, "p1", {"name": "p1"})
    manifest = load_plugin(str(directory))
    assert manifest is not None and manifest.name == "p1"


def test_load_plugin_coerces_name_and_version_to_str(tmp_path: Path) -> None:
    manifest = load_plugin(_plugin(tmp_path, "p", {"name": 123, "version": 2}))
    assert manifest is not None
    assert manifest.name == "123"
    assert manifest.version == "2"


@pytest.mark.parametrize("field", ["requires", "provides", "permissions"])
def test_load_plugin_null_list_fields_become_empty(tmp_path: Path, field: str) -> None:
    manifest = load_plugin(_plugin(tmp_path, "p", {"name": "p", field: None}))
    assert manifest is not None
    assert getattr(manifest, field) == []


def test_load_plugin_non_list_list_field_is_coerced_safely(tmp_path: Path) -> None:
    # A bare string is one requirement (not splatted into characters) and a
    # non-iterable coerces to [] instead of raising out of discovery.
    single = load_plugin(_plugin(tmp_path, "s", {"name": "s", "requires": "ab"}))
    assert single is not None and single.requires == ["ab"]
    bad = load_plugin(_plugin(tmp_path, "i", {"name": "i", "requires": 123}))
    assert bad is not None and bad.requires == []
    empty = load_plugin(_plugin(tmp_path, "e", {"name": "e", "requires": ""}))
    assert empty is not None and empty.requires == []
    mixed = load_plugin(_plugin(tmp_path, "m", {"name": "m", "requires": ["ok", 7, None]}))
    assert mixed is not None and mixed.requires == ["ok"]


def test_load_plugin_entry_is_coerced_to_str_or_none(tmp_path: Path) -> None:
    manifest = load_plugin(_plugin(tmp_path, "p", {"name": "p", "entry": 123}))
    assert manifest is not None
    assert manifest.entry is None


# --- discover_plugins ---------------------------------------------------------------------------


def test_discover_plugins_non_dir_root_returns_empty(tmp_path: Path) -> None:
    assert discover_plugins(tmp_path / "missing") == []
    a_file = tmp_path / "file.txt"
    a_file.write_text("x", encoding="utf-8")
    assert discover_plugins(a_file) == []


def test_discover_plugins_empty_dir_returns_empty(tmp_path: Path) -> None:
    assert discover_plugins(tmp_path) == []


def test_discover_plugins_sorted_by_directory_not_manifest_name(tmp_path: Path) -> None:
    # Directory "aaa" sorts first even though its manifest name sorts last.
    _plugin(tmp_path, "zzz", {"name": "aaa"})
    _plugin(tmp_path, "aaa", {"name": "zzz"})
    _plugin(tmp_path, "mmm", {"name": "mmm"})
    assert [p.name for p in discover_plugins(tmp_path)] == ["zzz", "mmm", "aaa"]


def test_discover_plugins_skips_files_and_invalid_dirs(tmp_path: Path) -> None:
    _plugin(tmp_path, "good", {"name": "good"})
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "no-manifest").mkdir()
    _plugin_dir(tmp_path, "bad-json", "{oops")
    _plugin_dir(tmp_path, "nameless", '{"version": "1"}')
    assert [p.name for p in discover_plugins(tmp_path)] == ["good"]


def test_discover_plugins_tolerates_malformed_list_field(tmp_path: Path) -> None:
    # One malformed plugin (provides: <int>) must not kill discovery of the rest.
    _plugin(tmp_path, "good", {"name": "good"})
    _plugin(tmp_path, "malformed", {"name": "malformed", "provides": 123})
    assert [p.name for p in discover_plugins(tmp_path)] == ["good", "malformed"]


# --- plugin entry confinement + dependency ordering ----------------------------------------------


def test_load_plugin_entry_must_stay_inside_the_plugin(tmp_path: Path) -> None:
    missing = _plugin(tmp_path, "missing", {"name": "missing", "entry": "main.py"})
    manifest = load_plugin(missing)
    assert manifest is not None and manifest.errors == ["entry not found: main.py"]
    (missing / "main.py").write_text("x", encoding="utf-8")
    assert load_plugin(missing).errors == []  # type: ignore[union-attr]
    absolute = load_plugin(_plugin(tmp_path, "abs", {"name": "abs", "entry": "/etc/passwd"}))
    assert absolute is not None and "relative" in absolute.errors[0]
    escaping = load_plugin(_plugin(tmp_path, "esc", {"name": "esc", "entry": "../other/main.py"}))
    assert escaping is not None and "relative" in escaping.errors[0]


def test_order_plugins_dependency_order_and_version_constraints() -> None:
    base = PluginManifest(name="base")
    middle = PluginManifest(name="middle", requires=["base>=1"])
    top = PluginManifest(name="top", requires=["middle"])
    ordered, errors = order_plugins([top, middle, base])
    assert [p.name for p in ordered] == ["base", "middle", "top"] and errors == []


def test_order_plugins_reports_duplicates_missing_and_cycles() -> None:
    manifests = [
        PluginManifest(name="a"),
        PluginManifest(name="a"),
        PluginManifest(name="b", requires=["nope"]),
        PluginManifest(name="c", requires=["d"]),
        PluginManifest(name="d", requires=["c"]),
    ]
    ordered, errors = order_plugins(manifests)
    assert {p.name for p in ordered} == {"a", "b", "c", "d"}  # every manifest is still listed
    assert any("duplicate plugin name: a" in error for error in errors)
    assert any("missing plugin: nope" in error for error in errors)
    assert any("plugin cycle" in error for error in errors)


# --- config: skia_available + graphics_backend (lines 26, 129-132) -------------------------------


def test_skia_available_matches_find_spec() -> None:
    assert skia_available() is (importlib.util.find_spec("skia") is not None)


@pytest.mark.parametrize(("spec_present", "expected"), [(True, True), (False, False)])
def test_skia_available_branches(monkeypatch: pytest.MonkeyPatch, spec_present: bool, expected: bool) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object() if spec_present else None)
    assert skia_available() is expected


def _settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", _env_file=None)


def test_graphics_backend_defaults_to_pillow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VICP_GRAPHICS_BACKEND", raising=False)
    assert _settings(tmp_path).graphics_backend == "pillow"


@pytest.mark.parametrize("requested", ["skia", "SKIA", "  Skia  "])
def test_graphics_backend_skia_only_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: str
) -> None:
    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", requested)
    monkeypatch.setattr(config_mod, "skia_available", lambda: True)
    assert _settings(tmp_path).graphics_backend == "skia"
    monkeypatch.setattr(config_mod, "skia_available", lambda: False)
    assert _settings(tmp_path).graphics_backend == "pillow"


def test_graphics_backend_other_values_stay_pillow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_GRAPHICS_BACKEND", "metal")
    monkeypatch.setattr(config_mod, "skia_available", lambda: True)
    assert _settings(tmp_path).graphics_backend == "pillow"


# --- db: update_job no-op, corrupt cache rows, cache_clear(None) --------------------------------


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    s = Store(tmp_path / "vicp.sqlite3")
    yield s
    s.close()


def test_update_job_with_no_fields_is_noop(store: Store) -> None:
    session = store.create_session("demo")
    job = store.create_job(session.id, "render", "render", {"i": 1})
    store.update_job(job.id)  # line 396: early return, no UPDATE issued
    after = store.get_job(job.id)
    assert after.status == job.status
    assert after.params == {"i": 1}
    assert after.result is None and after.error is None


def test_cache_get_corrupt_row_is_miss_and_evicts(store: Store) -> None:
    store.cache_set("k", {"a": 1})
    assert store.cache_get("k") == (True, {"a": 1})
    # Simulate a corrupt/tampered cache payload directly in the table.
    store._run("UPDATE cache_entries SET value=? WHERE key=?", "not-json{", "k")
    assert store.cache_get("k") == (False, None)
    # The corrupt row was deleted, so a clear afterwards removes nothing.
    assert store.cache_clear() == 0


def test_cache_clear_without_prefix_removes_everything(store: Store) -> None:
    store.cache_set("a", 1)
    store.cache_set("b", 2)
    assert store.cache_clear() == 2
    assert store.cache_get("a") == (False, None)
    assert store.cache_get("b") == (False, None)
    assert store.cache_clear() == 0


def test_cache_clear_with_prefix_only_removes_matching(store: Store) -> None:
    store.cache_set("pre-1", 1)
    store.cache_set("other", 2)
    assert store.cache_clear("pre-") == 1
    assert store.cache_get("pre-1") == (False, None)
    assert store.cache_get("other") == (True, 2)


# --- decision_log: corrupt / missing / non-list reads --------------------------------------------


def test_decision_log_read_tolerates_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "decisions.json"
    log = DecisionLog(path)
    path.write_text("{not json", encoding="utf-8")
    assert log.read() == []
    assert log.for_stage("s1") == []
    # append() recovers onto the empty read instead of crashing.
    log.append(Decision(stage="s1", choice="cutaway"))
    items = log.read()
    assert len(items) == 1 and items[0]["choice"] == "cutaway"


def test_decision_log_read_tolerates_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "decisions.json"
    log = DecisionLog(path)
    path.unlink()
    assert log.read() == []


def test_decision_log_reinit_on_existing_file_preserves_contents(tmp_path: Path) -> None:
    path = tmp_path / "decisions.json"
    DecisionLog(path).append(Decision(stage="s1", choice="cutaway"))
    assert DecisionLog(path).read()[0]["choice"] == "cutaway"


def test_decision_log_read_non_list_json_returns_empty(tmp_path: Path) -> None:
    path = tmp_path / "decisions.json"
    log = DecisionLog(path)
    path.write_text('{"stage": "s1"}', encoding="utf-8")
    assert log.read() == []


# --- local_ai_store: corrupt / missing / non-dict reads ------------------------------------------


def test_local_ai_store_read_tolerates_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "ai.json"
    store = LocalAIStore(path)
    path.write_text("{bad json", encoding="utf-8")
    assert store.read() == {}
    store.set("tts", "model-x")
    assert store.read() == {"tts": "model-x"}


def test_local_ai_store_read_tolerates_missing_and_non_dict(tmp_path: Path) -> None:
    path = tmp_path / "ai.json"
    store = LocalAIStore(path)
    path.write_text("[1, 2]", encoding="utf-8")
    assert store.read() == {}
    path.write_text('"hello"', encoding="utf-8")
    assert store.read() == {}
    path.unlink()
    assert store.read() == {}


def test_local_ai_store_reinit_on_existing_file_preserves_contents(tmp_path: Path) -> None:
    path = tmp_path / "ai.json"
    LocalAIStore(path).set("tts", "model-x")
    assert LocalAIStore(path).read() == {"tts": "model-x"}


def test_local_ai_store_clear_after_corruption(tmp_path: Path) -> None:
    path = tmp_path / "ai.json"
    store = LocalAIStore(path)
    store.set("tts", "model-x")
    path.write_text("garbage", encoding="utf-8")
    store.clear("tts")
    assert store.read() == {}
    assert store.build(tier="cpu").overrides == {}
