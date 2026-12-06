"""Tool registry with auto-discovery (OpenMontage).

BaseTool subclasses are auto-discovered via pkgutil; supports get_by_capability,
get_available, find_fallback, support_envelope.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    name: str
    capabilities: set[str] = field(default_factory=set)
    available: bool = True
    fallback: str | None = None
    support_envelope: dict[str, Any] = field(default_factory=dict)
    factory: Callable[[], Any] | None = None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def get_by_capability(self, cap: str) -> list[ToolSpec]:
        return [t for t in self._tools.values() if cap in t.capabilities]

    def get_available(self) -> list[ToolSpec]:
        return [t for t in self._tools.values() if t.available]

    def find_fallback(self, name: str) -> ToolSpec | None:
        spec = self._tools.get(name)
        if spec is None or spec.fallback is None:
            return None
        return self._tools.get(spec.fallback)

    def auto_discover(self, package: str) -> int:
        """Import all modules in a package; modules may call register on a global."""
        try:
            pkg = importlib.import_module(package)
        except ImportError:
            return 0
        count = 0
        for m in pkgutil.iter_modules(getattr(pkg, "__path__", [])):
            try:
                importlib.import_module(f"{package}.{m.name}")
                count += 1
            except ImportError:
                continue
        return count

    def as_dict(self) -> dict[str, Any]:
        return {
            name: {"capabilities": sorted(s.capabilities), "available": s.available, "fallback": s.fallback}
            for name, s in self._tools.items()
        }
