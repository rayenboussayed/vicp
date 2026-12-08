"""Plugin manifest schema and discovery for the OpenFilm plugin ecosystem.

A plugin is one directory containing a ``plugin.json`` manifest. This module
parses and validates a manifest (:func:`parse_manifest`,
:func:`validate_manifest`) and discovers every plugin under a root directory
(:func:`discover`). Discovery is tolerant on purpose: one broken plugin must
never hide the rest.

Pure Python, standard library only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Plugin kinds the ecosystem understands.
KINDS: frozenset[str] = frozenset({"editor", "connector", "effect"})

_REQUIRED_KEYS: tuple[str, ...] = ("name", "version", "kind", "entry")


@dataclass
class PluginManifest:
    """One plugin's manifest, as read from its ``plugin.json``.

    Attributes:
        name: Plugin name, unique within a plugin directory.
        version: Plugin version string, e.g. ``"1.2.0"``.
        kind: What the plugin is: ``editor``, ``connector`` or ``effect``.
        entry: Module or file the host loads to run the plugin.
        capabilities: Capability names the plugin provides (optional).
        description: Human-readable summary (optional).
    """

    name: str
    version: str
    kind: str
    entry: str
    capabilities: list[str] = field(default_factory=list)
    description: str = ""


def _required_string(data: dict[str, object], key: str) -> str:
    """Return ``data[key]`` as a string, or raise when it is missing or not a string."""
    if key not in data:
        raise ValueError(f"plugin manifest is missing required key {key!r}")
    value = data[key]
    if not isinstance(value, str):
        raise ValueError(f"plugin manifest key {key!r} must be a string, got {type(value).__name__}")
    return value


def _optional_string(data: dict[str, object], key: str, default: str) -> str:
    """Return ``data[key]`` as a string, ``default`` when absent, or raise when mistyped."""
    value = data.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"plugin manifest key {key!r} must be a string, got {type(value).__name__}")
    return value


def _string_list(data: dict[str, object], key: str) -> list[str]:
    """Return ``data[key]`` as a list of strings (empty when absent), or raise when mistyped."""
    value = data.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"plugin manifest key {key!r} must be a list of strings")
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"plugin manifest key {key!r} must contain only strings, got {type(item).__name__}")
        items.append(item)
    return items


def parse_manifest(data: dict[str, object]) -> PluginManifest:
    """Build a :class:`PluginManifest` from decoded ``plugin.json`` data.

    Reads ``name``, ``version``, ``kind`` and ``entry`` (required) plus
    ``capabilities`` and ``description`` (optional). Raises ``ValueError``
    naming the offending key when a required key is missing or a value has the
    wrong type. Semantics (empty values, unknown kind) are left to
    :func:`validate_manifest`.
    """
    return PluginManifest(
        name=_required_string(data, "name"),
        version=_required_string(data, "version"),
        kind=_required_string(data, "kind"),
        entry=_required_string(data, "entry"),
        capabilities=_string_list(data, "capabilities"),
        description=_optional_string(data, "description", ""),
    )


def validate_manifest(m: PluginManifest) -> list[str]:
    """Return every problem found in ``m``; an empty list means the manifest is valid."""
    errors: list[str] = []
    if not m.name.strip():
        errors.append("name must not be empty")
    if not m.version.strip():
        errors.append("version must not be empty")
    if not m.entry.strip():
        errors.append("entry must not be empty")
    if m.kind not in KINDS:
        errors.append(f"unknown kind {m.kind!r}; expected one of {', '.join(sorted(KINDS))}")
    return errors


def discover(directory: str | Path) -> list[PluginManifest]:
    """Find every valid plugin under ``directory``, sorted by name.

    Scans ``directory/*/plugin.json``. A missing directory yields an empty
    list; manifests that cannot be read, are not JSON, are not an object, fail
    :func:`parse_manifest` or fail :func:`validate_manifest` are skipped.
    """
    root = Path(directory)
    found: list[PluginManifest] = []
    if not root.is_dir():
        return found
    for manifest_path in sorted(root.glob("*/plugin.json")):
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        try:
            manifest = parse_manifest(raw)
        except ValueError:
            continue
        if validate_manifest(manifest):
            continue
        found.append(manifest)
    return sorted(found, key=lambda m: m.name)


def to_dict(m: PluginManifest) -> dict[str, object]:
    """Return a JSON-ready plain-data view of ``m``."""
    return asdict(m)
