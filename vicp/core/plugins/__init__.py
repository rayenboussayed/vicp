"""Plugin loader (plain folders, manifests). Security: no arbitrary code exec."""

from vicp.core.plugins.loader import (
    ALLOWED_MANIFEST_KEYS,
    PluginManifest,
    discover_plugins,
    load_plugin,
    order_plugins,
)

__all__ = [
    "ALLOWED_MANIFEST_KEYS",
    "PluginManifest",
    "discover_plugins",
    "load_plugin",
    "order_plugins",
]
