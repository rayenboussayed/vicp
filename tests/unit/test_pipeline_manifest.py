"""Pipeline manifest loader: bundled defs, path guard, defaults and malformed YAML."""

from __future__ import annotations

from pathlib import Path

import pytest

import vicp.core.pipelines.manifest as manifest_mod
from vicp.core.pipelines.manifest import (
    PIPELINE_DEFS_DIR,
    PipelineManifest,
    Stage,
    list_pipeline_names,
    load_manifest,
    pipeline_defs_dir,
    pipeline_manifest_path,
)


def _write(tmp_path: Path, text: str, name: str = "m.yaml") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# --- bundled directory helpers -------------------------------------------------------------


def test_pipeline_defs_dir_points_at_bundled_defs() -> None:
    directory = pipeline_defs_dir()
    assert directory == PIPELINE_DEFS_DIR
    assert directory.name == "pipeline_defs"
    assert directory.is_dir()
    assert directory == Path(manifest_mod.__file__).resolve().parent.parent / "pipeline_defs"


def test_list_pipeline_names_returns_sorted_bundled_stems() -> None:
    names = list_pipeline_names()
    assert names == sorted(names)
    assert "polish" in names
    for stem in names:
        assert (PIPELINE_DEFS_DIR / f"{stem}.yaml").is_file()


def test_list_pipeline_names_empty_when_dir_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manifest_mod, "PIPELINE_DEFS_DIR", tmp_path / "missing-defs")
    assert list_pipeline_names() == []


def test_list_pipeline_names_empty_when_path_is_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    a_file = tmp_path / "not-a-dir"
    a_file.write_text("x", encoding="utf-8")
    monkeypatch.setattr(manifest_mod, "PIPELINE_DEFS_DIR", a_file)
    assert list_pipeline_names() == []


@pytest.mark.parametrize("name", ["polish", "animated_explainer", "x"])
def test_pipeline_manifest_path_for_plain_stem(name: str) -> None:
    path = pipeline_manifest_path(name)
    assert path == PIPELINE_DEFS_DIR / f"{name}.yaml"
    assert path.parent == PIPELINE_DEFS_DIR


@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".", "..", "a\\b", "..\\x", "/", "a/b/c", "../polish"])
def test_pipeline_manifest_path_rejects_traversal_and_separators(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid pipeline name"):
        pipeline_manifest_path(bad)


def test_bundled_manifest_loads_via_helpers() -> None:
    manifest = load_manifest(pipeline_manifest_path("polish"))
    assert manifest.name == "polish"
    assert manifest.stages
    assert manifest.stage_by_name(manifest.stages[0].name) is manifest.stages[0]


# --- stage_by_name --------------------------------------------------------------------------


def test_stage_by_name_hit_and_miss() -> None:
    stages = [Stage(name="first"), Stage(name="second", human_gate=True), Stage(name="third")]
    manifest = PipelineManifest(name="p", stages=stages)
    assert manifest.stage_by_name("first") is stages[0]
    assert manifest.stage_by_name("second") is stages[1]
    assert manifest.stage_by_name("third") is stages[2]
    assert manifest.stage_by_name("missing") is None
    assert manifest.stage_by_name("Second") is None  # case-sensitive
    assert manifest.stage_by_name("") is None


def test_stage_by_name_on_empty_manifest() -> None:
    assert PipelineManifest(name="p").stage_by_name("anything") is None


# --- load_manifest error paths ---------------------------------------------------------------


def test_load_manifest_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError) as excinfo:
        load_manifest(missing)
    assert str(missing) in str(excinfo.value)


def test_load_manifest_directory_path_raises_filenotfound(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)


@pytest.mark.parametrize("text", ["- a\n- b\n", "just a string\n", "", "42\n", "null\n"])
def test_load_manifest_rejects_non_mapping_yaml(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="manifest must be a mapping"):
        load_manifest(_write(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        "stages:\n  - director_skill: x\n",  # mapping without name
        "stages:\n  - s1\n",  # non-mapping stage
        "stages:\n  - 123\n",
        "stages:\n  - name: ok\n  - tools: [tts]\n",  # second stage lacks name
    ],
)
def test_load_manifest_rejects_stage_without_name(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="stage missing name"):
        load_manifest(_write(tmp_path, text))


# --- load_manifest defaults and explicit fields ----------------------------------------------


def test_load_manifest_defaults_name_to_file_stem(tmp_path: Path) -> None:
    path = _write(tmp_path, "stages:\n  - name: s1\n", name="my_pipe.yaml")
    manifest = load_manifest(path)
    assert manifest.name == "my_pipe"
    assert manifest.description == ""
    assert manifest.render_runtime == "remotion"
    assert manifest.platform_profiles == []
    stage = manifest.stages[0]
    assert stage.director_skill == ""
    assert stage.tools == []
    assert stage.review_criteria == []
    assert stage.human_gate is False
    assert stage.success_gate == ""


def test_load_manifest_empty_mapping_uses_all_defaults(tmp_path: Path) -> None:
    manifest = load_manifest(_write(tmp_path, "{}\n", name="blank.yaml"))
    assert manifest == PipelineManifest(name="blank", stages=[], render_runtime="remotion")


def test_load_manifest_explicit_fields(tmp_path: Path) -> None:
    text = (
        "name: full\n"
        "description: a pipeline\n"
        "render_runtime: hyperframes\n"
        "platform_profiles: [youtube, tiktok]\n"
        "stages:\n"
        "  - name: research\n"
        "    director_skill: research/x\n"
        "    tools: [search, fetch]\n"
        "    review_criteria: [cited]\n"
        "    human_gate: true\n"
        "    success_gate: sources>=3\n"
        "  - name: render\n"
    )
    manifest = load_manifest(_write(tmp_path, text))
    assert manifest.name == "full"
    assert manifest.description == "a pipeline"
    assert manifest.render_runtime == "hyperframes"
    assert manifest.platform_profiles == ["youtube", "tiktok"]
    first = manifest.stage_by_name("research")
    assert first == Stage(
        name="research",
        director_skill="research/x",
        tools=["search", "fetch"],
        review_criteria=["cited"],
        human_gate=True,
        success_gate="sources>=3",
    )
    second = manifest.stage_by_name("render")
    assert second is not None and second.human_gate is False and second.tools == []


@pytest.mark.parametrize("text", ["name: x\n", "name: x\nstages: []\n", "name: x\nstages:\n"])
def test_load_manifest_no_stages(tmp_path: Path, text: str) -> None:
    assert load_manifest(_write(tmp_path, text)).stages == []


def test_load_manifest_null_stage_lists_become_empty(tmp_path: Path) -> None:
    text = "name: x\nstages:\n  - name: s1\n    tools:\n    review_criteria:\n"
    stage = load_manifest(_write(tmp_path, text)).stages[0]
    assert stage.tools == []
    assert stage.review_criteria == []


def test_load_manifest_coerces_scalars_to_str(tmp_path: Path) -> None:
    text = "name: 123\nrender_runtime: 456\nstages:\n  - name: 7\n    director_skill: 42\n    success_gate: 9\n"
    manifest = load_manifest(_write(tmp_path, text))
    assert manifest.name == "123"
    assert manifest.render_runtime == "456"
    stage = manifest.stages[0]
    assert stage.name == "7"
    assert stage.director_skill == "42"
    assert stage.success_gate == "9"
    # Lookup also goes through the coerced string name.
    assert manifest.stage_by_name("7") is stage
