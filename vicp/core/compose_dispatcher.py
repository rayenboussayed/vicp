"""Composition runtime dispatcher (OpenMontage): reads edit_decisions.render_runtime
and dispatches to ffmpeg/hyperframes/remotion renderers. Silent swaps forbidden.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Any


class RenderRuntime(StrEnum):
    FFMPEG = "ffmpeg"
    HYPERFRAMES = "hyperframes"
    REMOTION = "remotion"


class RuntimeSwapError(RuntimeError):
    """Raised when a render runtime swap is attempted after lock."""


class ComposeDispatcher:
    def __init__(self, locked_runtime: RenderRuntime | None = None) -> None:
        self.locked_runtime = locked_runtime
        self._handlers: dict[RenderRuntime, Callable[[dict[str, Any]], dict[str, Any]]] = {}

    def register(self, runtime: RenderRuntime, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._handlers[runtime] = handler

    def lock(self, runtime: RenderRuntime) -> None:
        if self.locked_runtime is not None and self.locked_runtime != runtime:
            raise RuntimeSwapError(f"runtime locked to {self.locked_runtime}, cannot switch to {runtime}")
        self.locked_runtime = runtime

    def dispatch(self, runtime: RenderRuntime, payload: dict[str, Any]) -> dict[str, Any]:
        if self.locked_runtime is not None and self.locked_runtime != runtime:
            raise RuntimeSwapError(f"runtime locked to {self.locked_runtime}, cannot dispatch {runtime}")
        handler = self._handlers.get(runtime)
        if handler is None:
            return {"ok": False, "error": f"no handler for {runtime}"}
        return handler(payload)

    def available(self) -> list[str]:
        return [r.value for r in RenderRuntime if r in self._handlers]
