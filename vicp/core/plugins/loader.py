"""Plugin loader (plain folders, manifests). Security: no arbitrary code exec.

A plugin is a folder with a ``plugin.json`` manifest. Loading only reads and
validates the manifest: the ``entry`` file is checked to exist inside the
plugin folder but is never imported or executed. Duplicates, missing
dependencies and cycles are reported by :func:`order_plugins` instead of
raising, so one broken plugin cannot blank the list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_MANIFEST_KEYS = {"name", "version", "requires", "provides", "permissions", "entry"}


@dataclass
class PluginManifest:
    name: str
    version: str = "0.0.0"
    requires: list[str] = field(default_factory=list)
    provides: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    entry: str | None = None
    root: Path | None = None
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        """JSON-safe view for the API (the plugin folder is named by ``root`` only in errors)."""
        return {
            "name": self.name,
            "version": self.version,
            "requires": self.requires,
            "provides": self.provides,
            "permissions": self.permissions,
            "entry": self.entry,
            "errors": self.errors,
        }


def _str_list(value: object) -> list[str]:
    """Coerce a manifest field to a string list; malformed values yield [].

    A manifest is untrusted input: ``list(123)`` would raise out of discovery
    and ``list("ab")`` would splat into characters, so neither is passed on.
    """
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _entry_errors(entry: str | None, root: Path) -> list[str]:
    """An entry must be a relative path that stays inside the plugin folder."""
    if entry is None:
        return []
    path = Path(entry)
    if path.is_absolute() or ".." in path.parts:
        return [f"entry must be relative and inside the plugin: {entry}"]
    if not (root / path).is_file():
        return [f"entry not found: {entry}"]
    return []


def load_plugin(root: str | Path) -> PluginManifest | None:
    root = Path(root)
    mf = root / "plugin.json"
    if not mf.is_file():
        return None
    try:
        raw = json.loads(mf.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(raw, dict) or "name" not in raw:
        return None
    # strip unknown keys
    data = {k: v for k, v in raw.items() if k in ALLOWED_MANIFEST_KEYS}
    entry = data.get("entry")
    entry_str = entry if isinstance(entry, str) else None
    return PluginManifest(
        name=str(data.get("name", root.name)),
        version=str(data.get("version", "0.0.0")),
        requires=_str_list(data.get("requires")),
        provides=_str_list(data.get("provides")),
        permissions=_str_list(data.get("permissions")),
        entry=entry_str,
        root=root,
        errors=_entry_errors(entry_str, root),
    )


def discover_plugins(root: str | Path) -> list[PluginManifest]:
    root = Path(root)
    out: list[PluginManifest] = []
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if child.is_dir():
            pm = load_plugin(child)
            if pm is not None:
                out.append(pm)
    return out


def _requirement_name(requirement: str) -> str:
    """``"core>=1"`` -> ``"core"`` (version constraints are informational)."""
    return re.split(r"[<>=!~ ]", requirement, maxsplit=1)[0].strip()


def order_plugins(manifests: Sequence[PluginManifest]) -> tuple[list[PluginManifest], list[str]]:
    """Dependency order (requirements first) plus problems: duplicates, missing, cycles.

    Every manifest is still returned when possible: a cycle is reported but its
    members stay in the order, so the caller can list them with an error.
    """
    errors: list[str] = []
    by_name: dict[str, PluginManifest] = {}
    for manifest in manifests:
        if manifest.name in by_name:
            errors.append(f"duplicate plugin name: {manifest.name}")
            continue
        by_name[manifest.name] = manifest
    ordered: list[PluginManifest] = []
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    def visit(name: str, chain: tuple[str, ...]) -> None:
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            errors.append(f"plugin cycle: {' -> '.join((*chain, name))}")
            return
        manifest = by_name.get(name)
        if manifest is None:
            errors.append(f"missing plugin: {name} (required by {chain[-1]})")
            return
        state[name] = 1
        for requirement in manifest.requires:
            visit(_requirement_name(requirement), (*chain, name))
        state[name] = 2
        ordered.append(manifest)

    for name in sorted(by_name):
        visit(name, ())
    return ordered, errors
