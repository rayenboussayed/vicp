"""Autosave snapshots: atomic writes, rotation, restore, throttling and safe labels."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from vicp.core import autosave as autosave_mod
from vicp.core.autosave import Autosaver, Snapshot


def test_save_writes_json_and_lists_newest_first(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    first = saver.save({"n": 1}, label="first")
    second = saver.save({"n": 2}, label="second")

    assert Path(first.path).is_file() and first.size_bytes > 0
    assert second.created_at >= first.created_at
    assert [snap.path for snap in saver.list()] == [second.path, first.path]
    assert saver.latest() == second
    assert isinstance(saver.latest(), Snapshot)
    assert json.loads(Path(second.path).read_text(encoding="utf-8")) == {"n": 2}


def test_filenames_sort_by_time(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    names = [Path(saver.save({"n": i}).path).name for i in range(3)]
    assert names == sorted(names)


def test_rotation_keeps_only_newest(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path, keep=2)
    snapshots = [saver.save({"n": i}) for i in range(4)]

    assert [snap.path for snap in saver.list()] == [snapshots[3].path, snapshots[2].path]
    assert not Path(snapshots[0].path).exists()
    assert not Path(snapshots[1].path).exists()


def test_save_replaces_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saver = Autosaver(tmp_path)
    real_replace = os.replace
    seen: list[tuple[Path, Path]] = []

    def tracked(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        source, target = Path(src), Path(dst)
        assert source.name.startswith(".") and source.name.endswith(".tmp")
        assert json.loads(source.read_text(encoding="utf-8")) == {"ok": True}
        seen.append((source, target))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", tracked)
    snapshot = saver.save({"ok": True})

    assert seen and seen[0][1] == Path(snapshot.path)
    assert Path(snapshot.path).is_file()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_failed_replace_leaves_no_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    saver = Autosaver(tmp_path)

    def boom(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        saver.save({"n": 1})

    assert saver.list() == [] and saver.latest() is None
    assert list(tmp_path.iterdir()) == []


def test_same_timestamp_still_gets_a_newer_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(autosave_mod.time, "time", lambda: 1_700_000_000.0)
    saver = Autosaver(tmp_path)
    first = saver.save({"n": 1})
    second = saver.save({"n": 2})  # same clock reading: must not overwrite the first

    assert second.path != first.path
    assert second.created_at > first.created_at
    # A second instance has no memory of the last save, so it hits the existing file and steps forward.
    third = Autosaver(tmp_path).save({"n": 3})
    assert third.created_at > second.created_at
    assert [snap.path for snap in saver.list()] == [third.path, second.path, first.path]


def test_latest_and_restore_when_empty(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    assert saver.latest() is None
    assert saver.restore() == {}


def test_restore_latest_and_specific(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    first = saver.save({"n": 1})
    saver.save({"n": 2})

    assert saver.restore() == {"n": 2}
    assert saver.restore(first) == {"n": 1}


def test_restore_unreadable_or_corrupt_returns_empty(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    snapshot = saver.save({"n": 1})
    Path(snapshot.path).unlink()
    assert saver.restore(snapshot) == {}
    Path(snapshot.path).write_text("{not json", encoding="utf-8")
    assert saver.restore(snapshot) == {}
    Path(snapshot.path).write_text("[1, 2]", encoding="utf-8")
    assert saver.restore(snapshot) == {}


def test_should_save_throttles_by_interval(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path, interval_s=60)
    assert saver.should_save(0.0) is True
    saved = saver.save({"n": 1})

    assert saver.should_save(saved.created_at + 59) is False
    assert saver.should_save(saved.created_at + 60) is True
    assert saver.should_save(saved.created_at - 5) is True  # a clock going backwards also saves


def test_clear_removes_everything(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    saver.save({"n": 1})
    saver.save({"n": 2})

    assert saver.clear() == 2
    assert saver.list() == [] and saver.restore() == {}
    assert saver.should_save(0.0) is True  # throttling starts over
    assert saver.clear() == 0


@pytest.mark.parametrize(
    ("label", "slug"),
    [
        ("../../etc/passwd", "etc-passwd"),
        ("Bản nháp #1", "ban-nhap-1"),
        ("!!!", ""),
        ("a" * 60, "a" * 48),
    ],
)
def test_labels_are_slugified_and_stay_inside(tmp_path: Path, label: str, slug: str) -> None:
    snapshot = Autosaver(tmp_path).save({"n": 1}, label=label)
    path = Path(snapshot.path)

    assert snapshot.label == slug
    assert path.parent == tmp_path
    assert path.name.endswith(f"-{slug}.json" if slug else ".json")
    if not slug:
        assert "-" not in path.name


def test_list_ignores_foreign_files_and_directories(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path)
    kept = saver.save({"n": 1})
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    (tmp_path / "20260101T000000.000000-fake.json").mkdir()

    assert [snap.path for snap in saver.list()] == [kept.path]


def test_constructor_creates_directory_and_validates(tmp_path: Path) -> None:
    nested = tmp_path / "projects" / "autosave"
    assert Autosaver(nested).directory == nested and nested.is_dir()
    with pytest.raises(ValueError, match="keep"):
        Autosaver(tmp_path, keep=0)
    with pytest.raises(ValueError, match="interval_s"):
        Autosaver(tmp_path, interval_s=-1.0)


def test_save_recreates_a_deleted_directory(tmp_path: Path) -> None:
    saver = Autosaver(tmp_path / "autosave")
    shutil.rmtree(saver.directory)

    snapshot = saver.save({"n": 1})

    assert Path(snapshot.path).is_file()
    assert [snap.path for snap in saver.list()] == [snapshot.path]
