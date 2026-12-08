"""Plugin runtime registry for the OpenFilm plugin ecosystem.

A plugin manifest may declare workbenches, services and connectors. This module
turns those declarations into runtime entries: :class:`PluginRegistry`
discovers plugins with :func:`vicp.core.plugin_manifest.discover_entries`,
loads the plugin entry through :func:`vicp.core.plugin_manifest.load_entry`
(sandboxed by default) and keeps the result addressable by kind and name. The
declarations stay metadata only - nothing is mounted, started or registered
globally. Loading is tolerant on purpose: a broken entry is recorded in the
plugin's errors and never raised, so one broken plugin cannot hide the rest.

Pure Python, standard library only.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from typing import Any

from vicp.core.plugin_manifest import PluginManifest, discover_entries, load_entry

#: Entry kinds the runtime registry holds.
RUNTIME_KINDS: tuple[str, ...] = ("workbench", "service", "connector")

_MISSING = object()


@dataclass
class LoadedPlugin:
    """One plugin loaded by :class:`PluginRegistry`.

    Attributes:
        manifest: The plugin's manifest, with its root directory set by discovery.
        workbenches: Loaded workbench entries by declared name.
        services: Loaded service entries by declared name.
        connectors: Loaded connector entries by declared name.
        errors: Human-readable failures; the plugin stays listed even when some entries failed.
    """

    manifest: PluginManifest
    workbenches: dict[str, Any] = field(default_factory=dict)
    services: dict[str, Any] = field(default_factory=dict)
    connectors: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _check_kind(kind: str) -> str:
    """Return ``kind`` when it is a runtime kind, otherwise raise ``ValueError``."""
    if kind not in RUNTIME_KINDS:
        raise ValueError(f"unknown plugin runtime kind {kind!r}; expected one of {', '.join(RUNTIME_KINDS)}")
    return kind


def _entries_by_kind(plugin: LoadedPlugin) -> dict[str, dict[str, Any]]:
    """Return ``plugin``'s entry mappings keyed by runtime kind."""
    return {"workbench": plugin.workbenches, "service": plugin.services, "connector": plugin.connectors}


def _declared(manifest: PluginManifest, errors: list[str]) -> list[tuple[str, str]]:
    """Return ``(kind, name)`` for every runtime entry ``manifest`` declares.

    A service descriptor without a name is recorded in ``errors`` and skipped.
    """
    declared: list[tuple[str, str]] = [("workbench", name) for name in manifest.workbenches]
    for index, service in enumerate(manifest.services):
        name = service.get("name", "").strip()
        if name:
            declared.append(("service", name))
        else:
            errors.append(f"service entry {index} has no name")
    declared += [("connector", name) for name in manifest.connectors]
    return declared


class PluginRegistry:
    """Registry of loaded plugin workbenches, services and connectors.

    Args:
        sandboxed: Load entries in the sandbox (the default) instead of
            importing them directly; see :func:`vicp.core.plugin_manifest.load_entry`.
    """

    def __init__(self, sandboxed: bool = True) -> None:
        self._sandboxed = sandboxed
        self._plugins: dict[str, LoadedPlugin] = {}
        self._entries: dict[str, dict[str, Any]] = {kind: {} for kind in RUNTIME_KINDS}

    def load(self, directory: str, sandboxed: bool | None = None) -> list[LoadedPlugin]:
        """Load every plugin under ``directory`` and register its declared entries.

        Discovers manifests with :func:`vicp.core.plugin_manifest.discover_entries`,
        loads each plugin's entry once through
        :func:`vicp.core.plugin_manifest.load_entry` and registers it under every
        declared workbench, service and connector name. ``sandboxed`` overrides
        the registry's own setting for this call when given. A plugin whose entry
        fails to load keeps its place in the result with the failure in
        :attr:`LoadedPlugin.errors`; nothing is raised. Loading a plugin name
        again replaces its previous registration.
        """
        loaded: list[LoadedPlugin] = []
        sandboxed = self._sandboxed if sandboxed is None else sandboxed
        for manifest, _entry_path in discover_entries(directory):
            self._forget_plugin(manifest.name)
            plugin = LoadedPlugin(manifest=manifest)
            declared = _declared(manifest, plugin.errors)
            if declared:
                try:
                    entry = load_entry(manifest, sandboxed=sandboxed)
                except Exception as exc:  # one broken plugin must never stop the rest
                    plugin.errors.extend(f"{kind} {name!r}: {exc}" for kind, name in declared)
                else:
                    targets = _entries_by_kind(plugin)
                    for kind, name in declared:
                        targets[kind][name] = entry
                        self._entries[kind][name] = entry
            self._plugins[manifest.name] = plugin
            loaded.append(plugin)
        return loaded

    def get(self, kind: str, name: str) -> Any | None:
        """Return the entry registered as ``name`` under ``kind``, or ``None``.

        Raises:
            ValueError: when ``kind`` is not a runtime kind.
        """
        return self._entries[_check_kind(kind)].get(name)

    def list(self, kind: str) -> list[str]:
        """Return the registered entry names under ``kind``, sorted.

        Raises:
            ValueError: when ``kind`` is not a runtime kind.
        """
        return sorted(self._entries[_check_kind(kind)])

    def unload(self, name: str) -> bool:
        """Forget a registered entry or a whole loaded plugin.

        Removes the entry registered as ``name`` under every kind, and a loaded
        plugin whose manifest name is ``name`` together with its entries.
        Returns ``True`` when anything was removed.
        """
        removed = self._forget_plugin(name)
        for entries in self._entries.values():
            if entries.pop(name, _MISSING) is not _MISSING:
                removed = True
        return removed

    def summary(self) -> dict[str, int]:
        """Return how many entries are registered per runtime kind."""
        return {kind: len(entries) for kind, entries in self._entries.items()}

    def loaded(self) -> builtins.list[LoadedPlugin]:
        """Return the loaded plugins, sorted by manifest name.

        The return type qualifies ``list`` because this class defines a ``list`` method.
        """
        return [self._plugins[name] for name in sorted(self._plugins)]

    def _forget_plugin(self, name: str) -> bool:
        """Drop the loaded plugin ``name`` and the entries it still owns."""
        plugin = self._plugins.pop(name, None)
        if plugin is None:
            return False
        for kind, entries in _entries_by_kind(plugin).items():
            for entry_name, value in entries.items():
                if self._entries[kind].get(entry_name) is value:
                    del self._entries[kind][entry_name]
        return True


def to_dict(plugin: LoadedPlugin) -> dict[str, Any]:
    """Return a JSON-ready view of one loaded plugin.

    The entry names loaded per runtime kind sit beside their counts, and
    ``errors`` keeps every failure that left an entry unloaded.
    """
    return {
        "name": plugin.manifest.name,
        "version": plugin.manifest.version,
        "kind": plugin.manifest.kind,
        "workbenches": sorted(plugin.workbenches),
        "services": sorted(plugin.services),
        "connectors": sorted(plugin.connectors),
        "counts": {
            "workbench": len(plugin.workbenches),
            "service": len(plugin.services),
            "connector": len(plugin.connectors),
        },
        "errors": list(plugin.errors),
    }


def registry_state(registry: PluginRegistry) -> dict[str, Any]:
    """Return a JSON-ready snapshot of ``registry``: the per-kind summary and every loaded plugin."""
    return {"summary": registry.summary(), "plugins": [to_dict(plugin) for plugin in registry.loaded()]}


# Process-local registry shared by the runtime host surfaces: the web endpoints in
# ``vicp/server/web/editors.py`` and the MCP tools in ``vicp/server/mcp_server.py`` load
# into the same object, so a plugin loaded from one surface is addressable from the other.
_SHARED_REGISTRY = PluginRegistry()


def shared_registry() -> PluginRegistry:
    """Return the process-local registry every plugin runtime surface shares."""
    return _SHARED_REGISTRY
