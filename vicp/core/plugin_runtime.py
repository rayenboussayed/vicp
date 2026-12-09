"""Plugin runtime registry for the OpenFilm plugin ecosystem.

A plugin manifest may declare workbenches, services and connectors. This module
turns those declarations into runtime entries: :class:`PluginRegistry`
discovers plugins with :func:`vicp.core.plugin_manifest.discover_entries`,
loads the plugin entry through :func:`vicp.core.plugin_manifest.load_entry`
(sandboxed by default) and keeps the result addressable by kind and name. The
same declarations are exposed as plain descriptors
(:class:`ServiceDescriptor`, :class:`ConnectorDescriptor`) that say what each
service and connector needs without starting anything. The declarations stay
metadata only - nothing is mounted, started or registered globally. Loading and
describing are tolerant on purpose: a broken or malformed entry is recorded in
the plugin's errors or skipped, and never raised, so one broken plugin cannot
hide the rest.

Pure Python, standard library only.
"""

from __future__ import annotations

import builtins
import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vicp.core import sandbox
from vicp.core.plugin_manifest import (
    SANDBOX_MEMORY_MB,
    SANDBOX_TIMEOUT_S,
    PluginManifest,
    discover_entries,
    load_entry,
)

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
        entry_path: The resolved entry file the entries were loaded from, when discovery found it.
    """

    manifest: PluginManifest
    workbenches: dict[str, Any] = field(default_factory=dict)
    services: dict[str, Any] = field(default_factory=dict)
    connectors: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    entry_path: Path | None = field(default=None, compare=False, repr=False)


@dataclass
class ServiceDescriptor:
    """One service a loaded plugin declares, as plain metadata.

    Attributes:
        name: Service name, as declared in the manifest.
        plugin: Manifest name of the plugin that declares it.
        api_key_env: Environment variable holding the service's API key, when declared.
        models: Models the service offers, in declaration order.
        base_url: Service endpoint, when declared.
    """

    name: str
    plugin: str
    api_key_env: str | None = None
    models: list[str] = field(default_factory=list)
    base_url: str | None = None


@dataclass
class ConnectorDescriptor:
    """One connector a loaded plugin wires in, as plain metadata.

    Attributes:
        name: Connector name, as declared in the manifest.
        plugin: Manifest name of the plugin that declares it.
        target: What the connector talks to, when declared.
        operations: Operations the connector exposes, in declaration order.
    """

    name: str
    plugin: str
    target: str = ""
    operations: list[str] = field(default_factory=list)


@dataclass
class PluginTool:
    """One tool a loaded plugin entry exposes.

    Attributes:
        name: Tool name, as declared by the entry (see :func:`list_plugin_tools`).
        plugin: Manifest name of the plugin whose entry exposes it.
        kind: Runtime kind of the entry that exposes it: ``workbench``, ``service`` or ``connector``.
        fn: The callable. Kept out of comparison and repr so tools stay plain data.
    """

    name: str
    plugin: str
    kind: str
    fn: Callable[..., Any] = field(compare=False, repr=False)


def _as_str(value: Any, default: str = "") -> str:
    """Return ``value`` when it is a string, otherwise ``default``."""
    return value if isinstance(value, str) else default


def _as_optional_str(value: Any) -> str | None:
    """Return ``value`` stripped when it is a non-empty string, otherwise ``None``."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_str_list(value: Any) -> list[str]:
    """Return ``value`` as a list of non-empty strings.

    A comma-separated string (the manifest mapping shape) is split; a list keeps
    its string items only. Anything else, or a malformed item, is dropped.
    """
    if isinstance(value, str):
        items: list[Any] = value.split(",")
    elif isinstance(value, list):
        items = value
    else:
        return []
    return [item.strip() for item in items if isinstance(item, str) and item.strip()]


def _service_descriptor(plugin: str, entry: Any) -> ServiceDescriptor | None:
    """Build a :class:`ServiceDescriptor` from one manifest service entry, or ``None`` when malformed."""
    if not isinstance(entry, dict):
        return None
    name = _as_str(entry.get("name")).strip()
    if not name:
        return None
    return ServiceDescriptor(
        name=name,
        plugin=plugin,
        api_key_env=_as_optional_str(entry.get("api_key_env")),
        models=_as_str_list(entry.get("models")),
        base_url=_as_optional_str(entry.get("base_url")),
    )


def _connector_descriptor(plugin: str, entry: Any) -> ConnectorDescriptor | None:
    """Build a :class:`ConnectorDescriptor` from one manifest connector entry, or ``None`` when malformed."""
    if isinstance(entry, str):
        name = entry.strip()
        if not name:
            return None
        return ConnectorDescriptor(name=name, plugin=plugin)
    if not isinstance(entry, dict):
        return None
    name = _as_str(entry.get("name")).strip()
    if not name:
        return None
    return ConnectorDescriptor(
        name=name,
        plugin=plugin,
        target=_as_str(entry.get("target")).strip(),
        operations=_as_str_list(entry.get("operations")),
    )


def _check_kind(kind: str) -> str:
    """Return ``kind`` when it is a runtime kind, otherwise raise ``ValueError``."""
    if kind not in RUNTIME_KINDS:
        raise ValueError(f"unknown plugin runtime kind {kind!r}; expected one of {', '.join(RUNTIME_KINDS)}")
    return kind


def _entries_by_kind(plugin: LoadedPlugin) -> dict[str, dict[str, Any]]:
    """Return ``plugin``'s entry mappings keyed by runtime kind."""
    return {"workbench": plugin.workbenches, "service": plugin.services, "connector": plugin.connectors}


def _entry_tools(entry: Any) -> dict[str, Callable[..., Any]]:
    """Return the tools one loaded entry exposes, by name.

    Two conventions are read, in this order:

    * a ``TOOLS`` mapping of tool name to callable, e.g. ``TOOLS = {"greet": greet}``;
    * callables named ``tool_<name>``, e.g. ``def tool_greet(...)``, exposed under their
      full attribute name (``tool_greet``).

    ``TOOLS`` wins when both conventions name the same tool. Malformed declarations (a
    non-mapping ``TOOLS``, a non-string key or a non-callable value) are skipped, never
    raised. Entries loaded in the sandbox are ``run({})``'s JSON result rather than code,
    so only directly imported entries expose tools.
    """
    found: dict[str, Callable[..., Any]] = {}
    tools = getattr(entry, "TOOLS", None)
    if isinstance(tools, dict):
        found.update({name: fn for name, fn in tools.items() if isinstance(name, str) and callable(fn)})
    for name, fn in inspect.getmembers(entry, callable):
        if name.startswith("tool_"):
            found.setdefault(name, fn)
    return found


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
        for manifest, entry_path in discover_entries(directory):
            self._forget_plugin(manifest.name)
            plugin = LoadedPlugin(manifest=manifest, entry_path=entry_path)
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

    def entry_path(self, kind: str, name: str) -> Path | None:
        """Return the entry file behind the loaded ``kind`` entry ``name``, or ``None``.

        The path is the one discovery resolved inside the owning plugin's
        directory, so a host surface can read the entry source without trusting
        a client-supplied path.

        Raises:
            ValueError: when ``kind`` is not a runtime kind.
        """
        _check_kind(kind)
        entry = self._entries[kind].get(name, _MISSING)
        if entry is _MISSING:
            return None
        for plugin in self._plugins.values():
            if _entries_by_kind(plugin)[kind].get(name, _MISSING) is entry:
                return plugin.entry_path
        return None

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

    def describe_services(self) -> builtins.list[ServiceDescriptor]:
        """Return one descriptor per service declared by the loaded manifests.

        Plugins come in manifest-name order and services in declaration order.
        Malformed entries (not an object, no string name) are skipped, never raised.
        """
        services: builtins.list[ServiceDescriptor] = []
        for plugin in self.loaded():
            for entry in plugin.manifest.services:
                descriptor = _service_descriptor(plugin.manifest.name, entry)
                if descriptor is not None:
                    services.append(descriptor)
        return services

    def describe_connectors(self) -> builtins.list[ConnectorDescriptor]:
        """Return one descriptor per connector declared by the loaded manifests.

        Plugins come in manifest-name order and connectors in declaration order.
        Malformed entries (not a string or object, no string name) are skipped, never raised.
        """
        connectors: builtins.list[ConnectorDescriptor] = []
        for plugin in self.loaded():
            for entry in plugin.manifest.connectors:
                descriptor = _connector_descriptor(plugin.manifest.name, entry)
                if descriptor is not None:
                    connectors.append(descriptor)
        return connectors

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


def run_entry(entry: Path, params: dict[str, Any]) -> Any:
    """Run a Python plugin entry's ``run(params)`` in the sandbox and return its JSON result.

    ``entry`` is the resolved entry file of a loaded plugin (see
    :meth:`PluginRegistry.entry_path`). The source is validated and executed in
    a resource-limited child process, exactly like the sandboxed load in
    :func:`vicp.core.plugin_manifest.load_entry`.

    Raises:
        OSError: when the entry cannot be read.
        ValueError: when the source fails the sandbox's static checks.
        RuntimeError: when the entry fails.
        TimeoutError: when it exceeds the sandbox's wall-clock limit.
    """
    return sandbox.execute(
        "data",
        entry.read_text(encoding="utf-8"),
        params,
        input_path=None,
        output_path=None,
        ffmpeg="",
        timeout_s=SANDBOX_TIMEOUT_S,
        memory_mb=SANDBOX_MEMORY_MB,
    )


def service_status(descriptor: ServiceDescriptor) -> dict[str, Any]:
    """Return a JSON-ready status view of one service descriptor.

    ``configured`` only reports whether :attr:`ServiceDescriptor.api_key_env`
    names an environment variable that is set to a non-empty value; the value
    itself is never read into the result. ``models`` and ``base_url`` are copied
    from the descriptor.

    Args:
        descriptor: The service to describe.

    Returns:
        A dict with ``name``, ``configured``, ``models`` and ``base_url``.
    """
    return {
        "name": descriptor.name,
        "configured": bool(descriptor.api_key_env and os.environ.get(descriptor.api_key_env)),
        "models": list(descriptor.models),
        "base_url": descriptor.base_url,
    }


def find_service(registry: PluginRegistry, name: str) -> ServiceDescriptor | None:
    """Return the first service named ``name`` declared in ``registry``, or ``None``."""
    return next((descriptor for descriptor in registry.describe_services() if descriptor.name == name), None)


def find_connector(registry: PluginRegistry, name: str) -> ConnectorDescriptor | None:
    """Return the first connector named ``name`` declared in ``registry``, or ``None``."""
    return next((descriptor for descriptor in registry.describe_connectors() if descriptor.name == name), None)


def service_entry(descriptor: ServiceDescriptor) -> dict[str, Any]:
    """Return one service as JSON-ready data: its status plus the declaring plugin and key env name.

    The environment variable's value is never read into the result (see :func:`service_status`).
    """
    return {"plugin": descriptor.plugin, "api_key_env": descriptor.api_key_env, **service_status(descriptor)}


def connector_entry(descriptor: ConnectorDescriptor) -> dict[str, Any]:
    """Return one connector as JSON-ready data: name, plugin, target and operations."""
    return {
        "name": descriptor.name,
        "plugin": descriptor.plugin,
        "target": descriptor.target,
        "operations": list(descriptor.operations),
    }


def services_state(registry: PluginRegistry) -> builtins.list[dict[str, Any]]:
    """Return every declared service as JSON-ready data, in describe order."""
    return [service_entry(descriptor) for descriptor in registry.describe_services()]


def connectors_state(registry: PluginRegistry) -> builtins.list[dict[str, Any]]:
    """Return every declared connector as JSON-ready data, in describe order."""
    return [connector_entry(descriptor) for descriptor in registry.describe_connectors()]


def list_plugin_tools(registry: PluginRegistry) -> builtins.list[PluginTool]:
    """Return every tool exposed by ``registry``'s loaded plugin entries.

    Entries are read from each :class:`LoadedPlugin`'s workbench, service and connector
    mappings (see :func:`_entry_tools` for the two ways an entry declares tools). A plugin
    loads its entry once and registers it under every declared name, so one entry object
    appearing under several kinds is introspected once and reported under the first kind it
    appears as (workbench, service, connector). Plugins come in manifest-name order and
    tools in declaration order: ``TOOLS`` mapping order first, then ``tool_*`` by name.
    """
    tools: builtins.list[PluginTool] = []
    for plugin in registry.loaded():
        seen: set[int] = set()
        by_kind = _entries_by_kind(plugin)
        for kind in RUNTIME_KINDS:
            for entry_name in sorted(by_kind[kind]):
                entry = by_kind[kind][entry_name]
                if id(entry) in seen:
                    continue
                seen.add(id(entry))
                for tool_name, fn in _entry_tools(entry).items():
                    tools.append(PluginTool(name=tool_name, plugin=plugin.manifest.name, kind=kind, fn=fn))
    return tools


def find_plugin_tool(registry: PluginRegistry, name: str) -> PluginTool | None:
    """Return the first tool named ``name`` in ``registry``, or ``None``.

    Duplicate names across plugins resolve to the first in :func:`list_plugin_tools`
    order (plugin manifest name), so a lookup is deterministic.
    """
    return next((tool for tool in list_plugin_tools(registry) if tool.name == name), None)


def plugin_tool_entry(tool: PluginTool) -> dict[str, Any]:
    """Return one plugin tool as JSON-ready data: its name, declaring plugin and runtime kind."""
    return {"name": tool.name, "plugin": tool.plugin, "kind": tool.kind}


def plugin_tools_state(registry: PluginRegistry) -> builtins.list[dict[str, Any]]:
    """Return every plugin tool as JSON-ready data, in list order."""
    return [plugin_tool_entry(tool) for tool in list_plugin_tools(registry)]


def call_plugin_tool(registry: PluginRegistry, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Call the plugin tool ``name`` with ``arguments`` as keyword arguments and return its result.

    The registry is read on every call, so a tool appears or disappears as soon as its
    plugin is loaded or unloaded - the dynamic half of plugin dispatch, since an MCP
    server's advertised tool list is fixed when it is built. Arguments are checked
    against the callable's signature before the call; a callable whose signature cannot
    be read is called directly. The tool's own exceptions propagate and its result is
    returned as-is.

    Raises:
        ValueError: when no loaded plugin exposes ``name``; the message lists what is available.
        TypeError: when ``arguments`` does not fit the tool's signature.
    """
    tool = find_plugin_tool(registry, name)
    if tool is None:
        available = sorted({item.name for item in list_plugin_tools(registry)})
        raise ValueError(f"unknown plugin tool {name!r}; available: {', '.join(available) or 'none'}")
    kwargs = {} if arguments is None else dict(arguments)
    try:
        signature = inspect.signature(tool.fn)
    except (TypeError, ValueError):
        return tool.fn(**kwargs)
    try:
        bound = signature.bind(**kwargs)
    except TypeError as exc:
        raise TypeError(f"invalid arguments for plugin tool {name!r}: {exc}") from None
    return tool.fn(*bound.args, **bound.kwargs)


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
