"""Tests for the editor command palette registry."""

from __future__ import annotations

import pytest

from vicp.core import editor_commands
from vicp.core.editor_commands import (
    CATEGORIES,
    COMMANDS,
    Command,
    by_category,
    executable,
    find,
    search,
    to_dict,
    validate_registry,
)

REQUIRED_IDS = {
    "play",
    "pause",
    "seek",
    "split",
    "trim",
    "delete",
    "select_all",
    "undo",
    "redo",
    "zoom_in",
    "zoom_out",
    "export",
}


def test_registry_contains_required_editor_actions() -> None:
    ids = {command.id for command in COMMANDS}
    assert len(COMMANDS) >= 10
    assert ids >= REQUIRED_IDS
    assert len(ids) == len(COMMANDS)
    assert all(command.category in CATEGORIES for command in COMMANDS)


def test_find() -> None:
    split = find("split")
    assert split is not None
    assert split.label == "Split clip"
    assert find("does-not-exist") is None


def test_by_category() -> None:
    assert {command.id for command in by_category("transport")} == {"play", "pause", "seek"}
    assert by_category("missing") == []


def test_search_is_case_insensitive() -> None:
    assert {command.id for command in search("ZOOM")} == {"zoom_in", "zoom_out"}
    # "history" only appears in the category, not in an id or label.
    assert [command.id for command in search("History")] == ["undo", "redo"]
    assert search("   ") == COMMANDS
    assert search("no such command") == []


def test_executable_respects_selection() -> None:
    split = find("split")
    assert split is not None
    assert executable(split, 0) is False
    assert executable(split, 2) is True

    export = find("export")
    assert export is not None
    assert executable(export, 0) is True


def test_to_dict() -> None:
    command = Command(id="x", label="X", category="view", shortcut=None, needs_selection=True)
    assert to_dict(command) == {
        "id": "x",
        "label": "X",
        "category": "view",
        "shortcut": None,
        "needs_selection": True,
    }


def test_validate_registry_accepts_the_builtin_registry() -> None:
    assert validate_registry() == []


def test_validate_registry_flags_every_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = [
        Command(id="dup", label="First", category="edit", shortcut="X", needs_selection=False),
        Command(id="dup", label="", category="nope", shortcut="X", needs_selection=False),
    ]
    monkeypatch.setattr(editor_commands, "COMMANDS", broken)
    errors = validate_registry()
    assert len(errors) == 4
    assert any("duplicate id" in error for error in errors)
    assert any("empty label" in error for error in errors)
    assert any("unknown category" in error for error in errors)
    assert any("duplicate shortcut" in error for error in errors)
