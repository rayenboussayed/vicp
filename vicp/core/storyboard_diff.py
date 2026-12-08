"""Semantic diff between two storyboards for version history.

Pure-Python comparison of scene lists: scenes are matched by a key field
(``id`` by default) and each matched pair is compared field by field, so the
diff says which scenes were added, removed, changed (and exactly which fields
changed) or left untouched. No framework dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SceneChange:
    """One scene that differs between two storyboards.

    ``kind`` is ``"added"``, ``"removed"`` or ``"changed"``. ``fields`` lists the
    scene field names whose values differ for a changed scene; it stays empty
    for added/removed scenes, whose whole record is new or gone.
    """

    scene_id: str
    kind: str
    fields: list[str] = field(default_factory=list)


@dataclass
class StoryboardDiff:
    """Result of comparing two storyboards scene by scene.

    ``changes`` holds one :class:`SceneChange` per differing scene (added and
    changed scenes in ``new`` order, then removed scenes in ``old`` order),
    while ``added`` / ``removed`` / ``changed`` / ``unchanged`` group the scene
    ids by outcome.
    """

    changes: list[SceneChange] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)


def _scene_id(scene: dict[str, Any], key: str, index: int) -> str:
    """Return the scene's key value as a string, rejecting scenes without it."""
    if key not in scene:
        raise ValueError(f"scene {index} is missing the key field {key!r}")
    return str(scene[key])


def _changed_fields(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Sorted names of fields that differ; a field missing on one side counts as changed."""
    return sorted(f for f in old.keys() | new.keys() if f not in old or f not in new or old[f] != new[f])


def diff_storyboards(old: list[dict[str, Any]], new: list[dict[str, Any]], key: str = "id") -> StoryboardDiff:
    """Compare two storyboards, matching scenes by ``key``.

    Scene ids are coerced to ``str`` and assumed unique (a repeated id keeps its
    last occurrence). Nested values are compared by equality, so a change deep
    inside a field is reported as that top-level field changing. A scene that
    lacks ``key`` raises :class:`ValueError`.
    """
    old_by_id = {_scene_id(scene, key, i): scene for i, scene in enumerate(old)}
    new_by_id = {_scene_id(scene, key, i): scene for i, scene in enumerate(new)}
    diff = StoryboardDiff()
    for scene_id, scene in new_by_id.items():
        previous = old_by_id.get(scene_id)
        if previous is None:
            diff.added.append(scene_id)
            diff.changes.append(SceneChange(scene_id=scene_id, kind="added"))
            continue
        fields = _changed_fields(previous, scene)
        if fields:
            diff.changed.append(scene_id)
            diff.changes.append(SceneChange(scene_id=scene_id, kind="changed", fields=fields))
        else:
            diff.unchanged.append(scene_id)
    for scene_id in old_by_id:
        if scene_id not in new_by_id:
            diff.removed.append(scene_id)
            diff.changes.append(SceneChange(scene_id=scene_id, kind="removed"))
    return diff


def summarize(diff: StoryboardDiff) -> str:
    """One-line human-readable summary of a :class:`StoryboardDiff`."""
    total = len(diff.added) + len(diff.removed) + len(diff.changed) + len(diff.unchanged)
    return (
        f"{total} scenes: {len(diff.added)} added, {len(diff.removed)} removed, "
        f"{len(diff.changed)} changed, {len(diff.unchanged)} unchanged"
    )


def to_dict(diff: StoryboardDiff) -> dict[str, Any]:
    """Serialise a :class:`StoryboardDiff` to plain JSON-ready dicts."""
    return asdict(diff)
