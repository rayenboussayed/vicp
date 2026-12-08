"""3-way merge, newest-first listing and non-destructive restore for version history."""

from __future__ import annotations

from pathlib import Path

import pytest

from vicp.core.version_history import VersionStore, list_versions, merge3, restore_version


def _store(tmp_path: Path) -> VersionStore:
    return VersionStore(tmp_path / "versions")


def _snapshot(store: VersionStore, tmp_path: Path, version: str, text: str) -> None:
    src = tmp_path / f"{version}.txt"
    src.write_text(text, encoding="utf-8")
    store.snapshot(version, [src], summary=version)


# --- merge3 ---------------------------------------------------------------


def test_merge3_no_change() -> None:
    base = {"a": 1, "b": {"c": 2}}
    merged, conflicts = merge3(base, dict(base), dict(base))
    assert merged == base
    assert conflicts == []


def test_merge3_one_side_change() -> None:
    base = {"a": 1, "b": 2}
    merged, conflicts = merge3(base, {"a": 10, "b": 2}, {"a": 1, "b": 2})
    assert merged == {"a": 10, "b": 2}
    assert conflicts == []
    merged, conflicts = merge3(base, {"a": 1, "b": 2}, {"a": 1, "b": 20})
    assert merged == {"a": 1, "b": 20}
    assert conflicts == []


def test_merge3_both_same_change() -> None:
    merged, conflicts = merge3({"a": 1, "b": 2}, {"a": 5, "b": 2}, {"a": 5, "b": 2})
    assert merged == {"a": 5, "b": 2}
    assert conflicts == []


def test_merge3_conflict_keeps_ours() -> None:
    merged, conflicts = merge3({"a": 1}, {"a": 2}, {"a": 3})
    assert merged == {"a": 2}
    assert conflicts == ["conflict at 'a': kept ours"]


def test_merge3_nested_dict() -> None:
    base = {"cfg": {"x": 1, "y": {"z": 2}}, "keep": True}
    ours = {"cfg": {"x": 10, "y": {"z": 2}}, "keep": True}
    theirs = {"cfg": {"x": 1, "y": {"z": 20}}, "keep": True}
    merged, conflicts = merge3(base, ours, theirs)
    assert merged == {"cfg": {"x": 10, "y": {"z": 20}}, "keep": True}
    assert conflicts == []


def test_merge3_nested_conflict_reports_path() -> None:
    merged, conflicts = merge3({"cfg": {"x": 1}}, {"cfg": {"x": 2}}, {"cfg": {"x": 3}})
    assert merged == {"cfg": {"x": 2}}
    assert conflicts == ["conflict at 'cfg.x': kept ours"]


def test_merge3_nested_both_added() -> None:
    merged, conflicts = merge3({}, {"cfg": {"a": 1}}, {"cfg": {"b": 2}})
    assert merged == {"cfg": {"a": 1, "b": 2}}
    assert conflicts == []


def test_merge3_key_add_and_remove() -> None:
    base = {"a": 1, "b": 2}
    # ours adds c, theirs removes b: both edits survive
    merged, conflicts = merge3(base, {"a": 1, "b": 2, "c": 3}, {"a": 1})
    assert merged == {"a": 1, "c": 3}
    assert conflicts == []
    # both add the same key with the same value
    merged, conflicts = merge3({}, {"k": 1}, {"k": 1})
    assert merged == {"k": 1}
    assert conflicts == []
    # both add the same key differently -> conflict, ours kept
    merged, conflicts = merge3({}, {"k": 1}, {"k": 2})
    assert merged == {"k": 1}
    assert len(conflicts) == 1
    # ours removes a key theirs changed -> conflict, the removal is kept
    merged, conflicts = merge3({"a": 1}, {}, {"a": 2})
    assert merged == {}
    assert len(conflicts) == 1
    # both sides remove the same key -> removed, no conflict
    merged, conflicts = merge3({"a": 1}, {}, {})
    assert merged == {}
    assert conflicts == []
    # one side removes a key the other side left untouched -> removed
    merged, conflicts = merge3({"a": 1}, {"a": 1}, {})
    assert merged == {}
    assert conflicts == []
    merged, conflicts = merge3({"a": 1}, {}, {"a": 1})
    assert merged == {}
    assert conflicts == []


def test_merge3_list_is_atomic() -> None:
    base = {"tags": ["a", "b"]}
    ours = {"tags": ["a", "b", "c"]}
    theirs = {"tags": ["a", "b", "d"]}
    merged, conflicts = merge3(base, ours, theirs)
    assert merged == ours
    assert len(conflicts) == 1
    # one side changes a list -> the whole list from that side wins
    merged, conflicts = merge3(base, ours, base)
    assert merged == ours
    assert conflicts == []


# --- list_versions / restore_version ----------------------------------------


def test_list_versions_newest_first(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert list_versions(store) == []
    _snapshot(store, tmp_path, "v1", "one")
    _snapshot(store, tmp_path, "v2", "two")
    _snapshot(store, tmp_path, "v3", "three")
    versions = list_versions(store)
    assert [v["version"] for v in versions] == ["v3", "v2", "v1"]
    assert all("timestamp" in v and "files" in v for v in versions)


def test_restore_version_appends_a_version(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _snapshot(store, tmp_path, "v1", "one")
    _snapshot(store, tmp_path, "v2", "two")
    restored = restore_version(store, "v1")
    assert restored["version"].startswith("v1-restored-")
    assert restored["summary"] == "restored from v1"
    assert restored["files"] == ["v1.txt"]
    # a NEW version exists, nothing was deleted
    versions = list_versions(store)
    assert len(versions) == 3
    assert versions[0]["version"] == restored["version"]
    assert {v["version"] for v in versions} >= {"v1", "v2"}
    assert (store.root / restored["version"] / "v1.txt").read_text(encoding="utf-8") == "one"
    assert (store.root / "v2" / "v2.txt").read_text(encoding="utf-8") == "two"


def test_restore_version_twice_gets_unique_ids(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _snapshot(store, tmp_path, "v1", "one")
    first = restore_version(store, "v1")
    second = restore_version(store, "v1")
    assert first["version"] != second["version"]
    assert len(list_versions(store)) == 3


def test_restore_version_unknown(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(KeyError):
        restore_version(store, "nope")


def test_restore_version_rejects_path_traversal(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _snapshot(store, tmp_path, "v1", "one")
    for bad in ("", "..", "../versions.json", str(store.root / "v1")):
        with pytest.raises(KeyError):
            restore_version(store, bad)
