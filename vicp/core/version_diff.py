"""Version diffing for project file sets and text content (OpenFilm version history).

Pure-Python helpers for comparing two project versions: which files were added,
removed, changed or left untouched between two file-name lists, and a line-level
set diff for text content. No framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VersionDiff:
    """Result of comparing two sets of file names between project versions.

    ``added`` / ``removed`` are file names present in only one side, ``changed``
    are file names present in both whose content differs (none can be inferred
    from names alone, so it stays empty for :func:`diff_versions`), and
    ``unchanged`` are file names present in both versions.
    """

    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)


def diff_versions(old_files: list[str], new_files: list[str]) -> VersionDiff:
    """Compare two lists of file names and report added/removed/unchanged names.

    Comparison is by file name only (set semantics); ``changed`` is left empty
    because no content is available. Results are sorted and de-duplicated.
    """
    old_set = set(old_files)
    new_set = set(new_files)
    added = sorted(new_set - old_set)
    removed = sorted(old_set - new_set)
    unchanged = sorted(old_set & new_set)
    return VersionDiff(added=added, removed=removed, changed=[], unchanged=unchanged)


def diff_content(old: str, new: str) -> dict[str, list[str]]:
    """Line-level set diff between two text blobs.

    Returns a dict with ``added_lines`` (lines only in ``new``), ``removed_lines``
    (lines only in ``old``) and ``unchanged_lines`` (lines in both), each sorted
    and de-duplicated. Comparison ignores line endings via :meth:`str.splitlines`.
    """
    old_lines = set(old.splitlines())
    new_lines = set(new.splitlines())
    return {
        "added_lines": sorted(new_lines - old_lines),
        "removed_lines": sorted(old_lines - new_lines),
        "unchanged_lines": sorted(old_lines & new_lines),
    }


def summarize(diff: VersionDiff) -> str:
    """One-line human-readable summary of a :class:`VersionDiff`."""
    return (
        f"added {len(diff.added)}, removed {len(diff.removed)}, "
        f"changed {len(diff.changed)}, unchanged {len(diff.unchanged)}"
    )
