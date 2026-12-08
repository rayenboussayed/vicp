"""Command palette registry for the editor UI panels.

Extends the shared state model in :mod:`vicp.core.editor_state`: every entry in
:data:`COMMANDS` is one action the editor pages (Screening, Edit, Canvas, Color,
Backlot) can offer, and the helpers here look commands up, filter them for the
palette and decide whether one can run against the current selection. Pure
Python with no framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = ("transport", "edit", "selection", "history", "view", "file")


@dataclass
class Command:
    """One editor action offered by the command palette.

    Attributes:
        id: Stable machine name, unique within the registry.
        label: Human-readable name shown in the palette.
        category: Grouping used by the palette; one of :data:`CATEGORIES`.
        shortcut: Keyboard shortcut, or ``None`` when the command has none.
        needs_selection: Whether the command requires at least one selected item.
    """

    id: str
    label: str
    category: str
    shortcut: str | None
    needs_selection: bool


COMMANDS: list[Command] = [
    Command(id="play", label="Play", category="transport", shortcut="Space", needs_selection=False),
    Command(id="pause", label="Pause", category="transport", shortcut="Shift+Space", needs_selection=False),
    Command(id="seek", label="Seek", category="transport", shortcut=None, needs_selection=False),
    Command(id="split", label="Split clip", category="edit", shortcut="S", needs_selection=True),
    Command(id="trim", label="Trim clip", category="edit", shortcut="T", needs_selection=True),
    Command(id="delete", label="Delete selection", category="edit", shortcut="Delete", needs_selection=True),
    Command(id="select_all", label="Select all", category="selection", shortcut="Ctrl+A", needs_selection=False),
    Command(id="undo", label="Undo", category="history", shortcut="Ctrl+Z", needs_selection=False),
    Command(id="redo", label="Redo", category="history", shortcut="Ctrl+Shift+Z", needs_selection=False),
    Command(id="zoom_in", label="Zoom in", category="view", shortcut="+", needs_selection=False),
    Command(id="zoom_out", label="Zoom out", category="view", shortcut="-", needs_selection=False),
    Command(id="export", label="Export video", category="file", shortcut="Ctrl+E", needs_selection=False),
]


def find(command_id: str) -> Command | None:
    """Return the command with *command_id*, or ``None`` when it is not registered."""
    return next((command for command in COMMANDS if command.id == command_id), None)


def by_category(category: str) -> list[Command]:
    """Return every command in *category*, in registry order."""
    return [command for command in COMMANDS if command.category == category]


def search(query: str) -> list[Command]:
    """Return commands whose id, label or category contains *query*, case-insensitively.

    An empty (or whitespace-only) query matches every command.
    """
    needle = query.strip().lower()
    if not needle:
        return list(COMMANDS)
    return [
        command
        for command in COMMANDS
        if needle in command.id.lower() or needle in command.label.lower() or needle in command.category.lower()
    ]


def executable(command: Command, selection_count: int) -> bool:
    """Return whether *command* can run with *selection_count* items selected."""
    return not command.needs_selection or selection_count > 0


def validate_registry() -> list[str]:
    """Return every problem in :data:`COMMANDS`; an empty list means the registry is valid.

    Flags duplicate ids, empty labels, categories outside :data:`CATEGORIES`
    and shortcuts shared by two commands.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()
    shortcut_owner: dict[str, str] = {}
    for command in COMMANDS:
        if command.id in seen_ids:
            errors.append(f"duplicate id: {command.id!r}")
        seen_ids.add(command.id)
        if not command.label.strip():
            errors.append(f"empty label for command {command.id!r}")
        if command.category not in CATEGORIES:
            errors.append(f"unknown category {command.category!r} for command {command.id!r}")
        if command.shortcut is not None:
            owner = shortcut_owner.get(command.shortcut)
            if owner is not None:
                errors.append(f"duplicate shortcut {command.shortcut!r}: {owner!r} and {command.id!r}")
            else:
                shortcut_owner[command.shortcut] = command.id
    return errors


def to_dict(command: Command) -> dict[str, str | bool | None]:
    """Serialize *command* into a JSON-ready mapping."""
    return {
        "id": command.id,
        "label": command.label,
        "category": command.category,
        "shortcut": command.shortcut,
        "needs_selection": command.needs_selection,
    }
