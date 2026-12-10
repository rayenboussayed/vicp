"""Plugin loader (plain folders, manifests). Security: no arbitrary code exec."""

from __future__ import annotations

import json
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
    return PluginManifest(
        name=str(data.get("name", root.name)),
        version=str(data.get("version", "0.0.0")),
        requires=_str_list(data.get("requires")),
        provides=_str_list(data.get("provides")),
        permissions=_str_list(data.get("permissions")),
        entry=entry if isinstance(entry, str) else None,
        root=root,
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
