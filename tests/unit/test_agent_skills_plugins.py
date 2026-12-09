"""Tests for plugin-declared agent skills (skills-as-plugins, OpenFilm #25)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vicp.core import sandbox
from vicp.core.agent_skills import (
    AgentSkill,
    register_plugin_skills,
    skills_for_provider,
    skills_from_directory,
)
from vicp.core.plugin_runtime import PluginRegistry


def _manifest(**overrides: object) -> dict[str, object]:
    """A manifest declaring one workbench, one service and one connector."""
    data: dict[str, object] = {
        "name": "skillbox",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "workbenches": ["board"],
        "services": [{"name": "svc"}],
        "connectors": ["conn"],
    }
    data.update(overrides)
    return data


def _write_plugin(root: Path, dirname: str, payload: object, source: str, entry: str = "main.py") -> Path:
    """Write ``root/dirname/plugin.json`` plus its entry module and return the entry path."""
    folder = root / dirname
    folder.mkdir()
    (folder / "plugin.json").write_text(json.dumps(payload), encoding="utf-8")
    entry_path = folder / entry
    entry_path.write_text(source, encoding="utf-8")
    return entry_path


DECLARING_ENTRY = """\
SKILLS = [
    {"name": "voiceover", "description": "Narrate the script", "requires": ["script", "script", "", 7]},
    {"name": "script", "description": "Write the script"},
    {"name": "script", "description": "duplicate, ignored"},
    {"description": "no name"},
    {"name": ""},
    {"name": 5},
    "not-an-object",
    7,
]

skills = [{"name": "captions", "description": "Burn captions"}]


def run(params):
    return {}
"""


def test_register_plugin_skills_reads_declarations(tmp_path: Path) -> None:
    entry = _write_plugin(tmp_path, "skillbox", _manifest(), DECLARING_ENTRY)
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    target: dict[tuple[str, str], AgentSkill] = {}
    registered = register_plugin_skills(registry, target)
    # SKILLS first, then skills; the duplicate name is kept once and malformed items are skipped.
    assert [(s.provider, s.name) for s in registered] == [
        ("skillbox", "voiceover"),
        ("skillbox", "script"),
        ("skillbox", "captions"),
    ]
    assert registered[0].requires == ["script"]
    assert all(s.path == str(entry) for s in registered)
    assert set(target) == {("skillbox", "voiceover"), ("skillbox", "script"), ("skillbox", "captions")}
    # The same entry object is registered under three kinds but read once; a
    # second call is stable and replaces the previous registration.
    assert register_plugin_skills(registry, target) == registered


def test_register_plugin_skills_defaults_to_the_module_registry(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "globalbox",
        _manifest(name="globalbox"),
        'SKILLS = [{"name": "zeta", "description": "z"}, {"name": "alpha", "description": "a"}]\n',
    )
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    registered = register_plugin_skills(registry)
    assert [s.name for s in registered] == ["zeta", "alpha"]  # declaration order
    assert [s.name for s in skills_for_provider("globalbox")] == ["alpha", "zeta"]  # registry order


def test_register_plugin_skills_skips_malformed(tmp_path: Path) -> None:
    _write_plugin(
        tmp_path,
        "messy",
        _manifest(name="messy"),
        'SKILLS = "nope"\n'
        "skills = {\n"
        "    'mapped': 'From a mapping',\n"
        "    'typed': {'description': 'Typed mapping entry'},\n"
        "    'bad': 7,\n"
        "    '': 'empty name',\n"
        "    5: 'bad key',\n"
        "}\n",
    )
    _write_plugin(tmp_path, "plain", _manifest(name="plain"), "def run(params):\n    return {}\n")
    _write_plugin(tmp_path, "broken", _manifest(name="broken"), 'raise RuntimeError("boom")\n')
    _write_plugin(
        tmp_path,
        "tupled",
        _manifest(name="tupled"),
        'SKILLS = ({"name": "t", "description": 7},)\nskills = 7\n',
    )
    registry = PluginRegistry(sandboxed=False)
    registry.load(str(tmp_path))
    registered = register_plugin_skills(registry, {})
    assert [(s.provider, s.name, s.description) for s in registered] == [
        ("messy", "mapped", "From a mapping"),
        ("messy", "typed", "Typed mapping entry"),
        ("tupled", "t", ""),  # a non-string description becomes empty
    ]


def test_register_plugin_skills_reads_sandboxed_json_entries(tmp_path: Path) -> None:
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
    entry = _write_plugin(
        tmp_path,
        "jsonbox",
        _manifest(name="jsonbox"),
        "def run(params):\n"
        '    return {"SKILLS": [{"name": "json", "description": "From JSON", "requires": ["dep"]}]}\n',
    )
    registry = PluginRegistry()
    registry.load(str(tmp_path))
    (registered,) = register_plugin_skills(registry, {})
    assert (registered.name, registered.provider, registered.path) == ("json", "jsonbox", str(entry))
    assert registered.requires == ["dep"]


def test_register_plugin_skills_entry_without_a_path(tmp_path: Path) -> None:
    _write_plugin(tmp_path, "pathless", _manifest(name="pathless"), 'SKILLS = [{"name": "s", "description": "d"}]\n')
    registry = PluginRegistry(sandboxed=False)
    (plugin,) = registry.load(str(tmp_path))
    plugin.entry_path = None
    (registered,) = register_plugin_skills(registry, {})
    assert registered.path == ""


def test_register_plugin_skills_on_an_empty_registry() -> None:
    assert register_plugin_skills(PluginRegistry(), {}) == []


def test_skills_from_directory_loads_skill_md_files(tmp_path: Path) -> None:
    root = tmp_path / "myplugin"
    (root / "skills" / "narration").mkdir(parents=True)
    (root / "skills" / "captions").mkdir()
    (root / "SKILL.md").write_text("# Root skill\n\n## Instructions\nUse the root.\n", encoding="utf-8")
    (root / "skills" / "narration" / "SKILL.md").write_text(
        "# Narration\n\n## Instructions\nSpeak it.\n\n## Tools\n- tts\n", encoding="utf-8"
    )
    (root / "skills" / "captions.md").write_text("# Captions\n\n## Instructions\nBurn them.\n", encoding="utf-8")
    (root / "README.md").write_text("# Readme\n\n## Instructions\nNot a skill.\n", encoding="utf-8")
    skills = skills_from_directory(str(root))
    assert [(s.provider, s.name, s.description) for s in skills] == [
        ("myplugin", "root_skill", "Root skill"),
        ("myplugin", "captions", "Captions"),
        ("myplugin", "narration", "Narration"),
    ]
    assert skills[0].path == str(root / "SKILL.md")
    assert all(s.requires == [] for s in skills)


def test_skills_from_directory_fallbacks_and_dedup(tmp_path: Path) -> None:
    root = tmp_path / "fallback"
    (root / "skills" / "empty").mkdir(parents=True)
    (root / "skills" / "no-title").mkdir()
    (root / "skills" / "empty" / "SKILL.md").write_text("", encoding="utf-8")
    # No heading: the folder names the skill and the first instruction line is the description.
    (root / "skills" / "no-title" / "SKILL.md").write_text(
        "## Instructions\nDo the thing.\n\n## Tools\n- tts\n", encoding="utf-8"
    )
    (root / "skills" / "untitled.md").write_text("## Instructions\nNo heading here.\n", encoding="utf-8")
    # Same parsed name twice: kept once (again.md is read first).
    (root / "skills" / "again.md").write_text("# Same\n\n## Instructions\nSecond.\n", encoding="utf-8")
    (root / "skills" / "dup.md").write_text("# Same\n\n## Instructions\nFirst.\n", encoding="utf-8")
    skills = skills_from_directory(str(root))
    assert [(s.name, s.description) for s in skills] == [
        ("same", "Same"),
        ("no-title", "Do the thing."),
        ("untitled", "No heading here."),
    ]
    assert skills_from_directory(str(tmp_path / "does-not-exist")) == []


def test_skills_from_directory_skips_unreadable_documents(tmp_path: Path) -> None:
    root = tmp_path / "unreadable"
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "binary.md").write_bytes(b"\xff\xfe\x00")
    (root / "skills" / "a-directory.md").mkdir()  # read_text raises IsADirectoryError (OSError)
    (root / "skills" / "good.md").write_text("# Good\n\n## Instructions\nStill read.\n", encoding="utf-8")
    assert [s.name for s in skills_from_directory(str(root))] == ["good"]
