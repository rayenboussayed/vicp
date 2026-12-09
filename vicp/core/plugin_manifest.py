"""Plugin manifest schema and discovery for the OpenFilm plugin ecosystem.

A plugin is one directory containing a ``plugin.json`` manifest. This module
parses and validates a manifest (:func:`parse_manifest`,
:func:`validate_manifest`), discovers every plugin under a root directory
(:func:`discover`, :func:`discover_entries`) and loads a plugin's entry
(:func:`load_entry`) only when asked. Discovery is tolerant on purpose: one
broken plugin must never hide the rest, and no plugin code is imported or
executed until :func:`load_entry` is called.

Pure Python, standard library only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from vicp.core import sandbox

#: Plugin kinds the ecosystem understands.
KINDS: frozenset[str] = frozenset({"editor", "connector", "effect"})

#: Entry suffixes that are workbench pages: served to the browser, never executed.
PAGE_SUFFIXES: frozenset[str] = frozenset({".html", ".htm"})

#: Wall-clock limit for one sandboxed entry run.
SANDBOX_TIMEOUT_S = 30.0

#: Memory cap for one sandboxed entry run.
SANDBOX_MEMORY_MB = 512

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
        workbenches: Workbench names the plugin adds (optional).
        services: Service descriptors, each a string-to-string mapping (optional).
        connectors: Connector names the plugin wires in (optional).
        requires: Names of other plugins or tools it depends on (optional).
        root: Plugin directory on disk, set by discovery; not part of ``plugin.json``.
    """

    name: str
    version: str
    kind: str
    entry: str
    capabilities: list[str] = field(default_factory=list)
    description: str = ""
    workbenches: list[str] = field(default_factory=list)
    services: list[dict[str, str]] = field(default_factory=list)
    connectors: list[str] = field(default_factory=list)
    requires: list[str] = field(default_factory=list)
    root: Path | None = field(default=None, compare=False, repr=False)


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


def _string_dict_list(data: dict[str, object], key: str) -> list[dict[str, str]]:
    """Return ``data[key]`` as a list of string-to-string mappings (empty when absent), or raise."""
    value = data.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"plugin manifest key {key!r} must be a list of objects")
    items: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"plugin manifest key {key!r} must contain only objects, got {type(item).__name__}")
        mapping: dict[str, str] = {}
        for map_key, map_value in item.items():
            if not isinstance(map_key, str) or not isinstance(map_value, str):
                raise ValueError(f"plugin manifest key {key!r} entries must map strings to strings")
            mapping[map_key] = map_value
        items.append(mapping)
    return items


def parse_manifest(data: dict[str, object]) -> PluginManifest:
    """Build a :class:`PluginManifest` from decoded ``plugin.json`` data.

    Reads ``name``, ``version``, ``kind`` and ``entry`` (required) plus
    ``capabilities``, ``description``, ``workbenches``, ``services``,
    ``connectors`` and ``requires`` (optional; missing keys become empty
    lists). Raises ``ValueError`` naming the offending key when a required key
    is missing or a value has the wrong type. Semantics (empty values, unknown
    kind) are left to :func:`validate_manifest`.
    """
    return PluginManifest(
        name=_required_string(data, "name"),
        version=_required_string(data, "version"),
        kind=_required_string(data, "kind"),
        entry=_required_string(data, "entry"),
        capabilities=_string_list(data, "capabilities"),
        description=_optional_string(data, "description", ""),
        workbenches=_string_list(data, "workbenches"),
        services=_string_dict_list(data, "services"),
        connectors=_string_list(data, "connectors"),
        requires=_string_list(data, "requires"),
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


def _read_manifest(manifest_path: Path) -> PluginManifest | None:
    """Parse and validate one ``plugin.json``; ``None`` when unreadable or invalid."""
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        manifest = parse_manifest(raw)
    except ValueError:
        return None
    if validate_manifest(manifest):
        return None
    return manifest


def _entry_path(plugin_dir: Path, entry: str) -> Path | None:
    """Resolve ``entry`` (a file path or dotted module) inside ``plugin_dir``."""
    direct = plugin_dir / entry
    if direct.is_file():
        return direct
    dotted = plugin_dir.joinpath(*entry.split("."))
    for candidate in (dotted.with_suffix(".py"), dotted / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def discover(directory: str | Path) -> list[PluginManifest]:
    """Find every valid plugin under ``directory``, sorted by name.

    Scans ``directory/*/plugin.json``. A missing directory yields an empty
    list; manifests that cannot be read, are not JSON, are not an object, fail
    :func:`parse_manifest` or fail :func:`validate_manifest` are skipped.
    Nothing is imported or executed.
    """
    root = Path(directory)
    found: list[PluginManifest] = []
    if not root.is_dir():
        return found
    for manifest_path in sorted(root.glob("*/plugin.json")):
        manifest = _read_manifest(manifest_path)
        if manifest is not None:
            found.append(manifest)
    return sorted(found, key=lambda m: m.name)


def discover_entries(directory: str | Path) -> list[tuple[PluginManifest, Path]]:
    """Find every valid plugin under ``directory`` with its entry path, sorted by name.

    Like :func:`discover`, but each pair carries the resolved entry file and the
    manifest's :attr:`PluginManifest.root`. The entry is only resolved, never
    imported or executed - :func:`load_entry` does that. A plugin whose entry
    cannot be found is skipped.
    """
    root = Path(directory)
    found: list[tuple[PluginManifest, Path]] = []
    if not root.is_dir():
        return found
    for manifest_path in sorted(root.glob("*/plugin.json")):
        manifest = _read_manifest(manifest_path)
        if manifest is None:
            continue
        entry_path = _entry_path(manifest_path.parent, manifest.entry)
        if entry_path is None:
            continue
        manifest.root = manifest_path.parent
        found.append((manifest, entry_path))
    return sorted(found, key=lambda pair: pair[0].name)


def _import_entry(manifest: PluginManifest, entry_path: Path) -> ModuleType:
    """Import the entry file as a module named after the plugin."""
    stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in f"{manifest.name}_{entry_path.stem}")
    module_name = f"vicp_plugin_{stem}"
    spec = importlib.util.spec_from_file_location(module_name, entry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import plugin entry {entry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def load_entry(manifest: PluginManifest, sandboxed: bool = True) -> Any:
    """Load the plugin's entry from its directory, sandboxed by default.

    The manifest must carry a :attr:`PluginManifest.root`, as returned by
    :func:`discover_entries`. A page entry (:data:`PAGE_SUFFIXES`, e.g. an HTML
    workbench) is not code: its text is returned as-is and never executed. With
    ``sandboxed`` (the default) the entry source runs through
    :mod:`vicp.core.sandbox` in a resource-limited subprocess: the entry must
    define a top-level ``run(params)`` and the returned value is ``run({})``'s
    JSON result. With ``sandboxed=False`` the entry is imported with importlib
    and the module is returned.

    Raises:
        ValueError: when the manifest has no root directory.
        FileNotFoundError: when the entry cannot be resolved under the root.
    """
    root = manifest.root
    if root is None:
        raise ValueError("plugin manifest has no root directory; load it with discover_entries() first")
    entry_path = _entry_path(root, manifest.entry)
    if entry_path is None:
        raise FileNotFoundError(f"plugin entry {manifest.entry!r} not found under {root}")
    if entry_path.suffix.lower() in PAGE_SUFFIXES:
        return entry_path.read_text(encoding="utf-8")
    if sandboxed:
        return sandbox.execute(
            "data",
            entry_path.read_text(encoding="utf-8"),
            {},
            input_path=None,
            output_path=None,
            ffmpeg="",
            timeout_s=SANDBOX_TIMEOUT_S,
            memory_mb=SANDBOX_MEMORY_MB,
        )
    return _import_entry(manifest, entry_path)


def by_capability(manifests: list[PluginManifest], capability: str) -> list[PluginManifest]:
    """Return the manifests that provide ``capability``, in order."""
    return [m for m in manifests if capability in m.capabilities]


def workbench_plugins(manifests: list[PluginManifest]) -> list[PluginManifest]:
    """Return the manifests that contribute at least one workbench."""
    return [m for m in manifests if m.workbenches]


def service_plugins(manifests: list[PluginManifest]) -> list[PluginManifest]:
    """Return the manifests that contribute at least one service."""
    return [m for m in manifests if m.services]


def connector_plugins(manifests: list[PluginManifest]) -> list[PluginManifest]:
    """Return the manifests that wire in at least one connector."""
    return [m for m in manifests if m.connectors]


def to_dict(m: PluginManifest) -> dict[str, object]:
    """Return a JSON-ready plain-data view of ``m`` (the root directory is not manifest data)."""
    data = asdict(m)
    data.pop("root", None)
    return data
