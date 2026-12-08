"""The ``vicp new`` and ``vicp projects`` command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vicp.server.__main__ import main


def _meta(project: Path) -> dict[str, object]:
    raw = json.loads((project / "project.json").read_text())
    assert isinstance(raw, dict)
    return raw


def test_new_creates_a_ready_to_run_project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "demo"
    main(["new", str(target)])
    out = capsys.readouterr().out
    assert "demo" in out
    assert "talking_head" in out

    meta = _meta(target)
    assert meta["name"] == "demo"
    assert meta["pipeline"] == "talking_head"
    assert meta["version"]
    assert meta["created_at"]
    assert (target / "media" / ".gitkeep").is_file()
    film = (target / "film.html").read_text()
    assert 'content="width=1080,height=1920"' in film
    readme = (target / "README.md").read_text()
    assert "vicp serve" in readme
    assert "/api/pipeline/run" in readme
    assert "media/" in readme
    recipe = json.loads(readme.split("-d '", 1)[1].split("'", 1)[0])
    assert recipe["manifest_path"] == "pipeline_defs/talking_head.yaml"
    assert recipe["project_dir"] == str(target.resolve())


def test_new_refuses_a_non_empty_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "busy"
    target.mkdir()
    (target / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit) as stop:
        main(["new", str(target)])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "non-empty" in err
    assert "--force" in err
    assert not (target / "project.json").exists()
    assert (target / "notes.txt").read_text() == "mine"


def test_new_force_overwrites_scaffold_files_and_keeps_others(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "demo"
    target.mkdir()
    (target / "film.html").write_text("<html>old</html>")
    (target / "keep.txt").write_text("keep")
    main(["new", str(target), "--force"])
    assert "created demo" in capsys.readouterr().out
    assert "<!doctype html>" in (target / "film.html").read_text()
    assert (target / "keep.txt").read_text() == "keep"


def test_new_pipeline_selects_the_manifest(tmp_path: Path) -> None:
    vertical = tmp_path / "clips"
    main(["new", str(vertical), "--pipeline", "clip_factory"])
    assert _meta(vertical)["pipeline"] == "clip_factory"
    # clip_factory only targets vertical platforms, so the stage is portrait.
    assert 'content="width=1080,height=1920"' in (vertical / "film.html").read_text()

    landscape = tmp_path / "film"
    main(["new", str(landscape), "--pipeline", "cinematic"])
    assert _meta(landscape)["pipeline"] == "cinematic"
    assert 'content="width=1920,height=1080"' in (landscape / "film.html").read_text()


def test_new_rejects_an_unknown_pipeline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "demo"
    with pytest.raises(SystemExit) as stop:
        main(["new", str(target), "--pipeline", "no_such_pipeline"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "unknown pipeline" in err
    assert "talking_head" in err
    assert not target.exists()


def test_projects_lists_the_created_project(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "root" / "demo"
    main(["new", str(target)])
    capsys.readouterr()
    main(["projects", str(target.parent)])
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.startswith("demo")]
    assert len(lines) == 1
    assert "created" in lines[0]
    assert "NAME" in out


def test_projects_on_a_missing_root_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["projects", str(tmp_path / "gone")])
    assert stop.value.code == 2
    assert "not a directory" in capsys.readouterr().err


def test_projects_on_an_empty_root_prints_nothing_found(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["projects", str(tmp_path)])
    assert "no projects under" in capsys.readouterr().out
