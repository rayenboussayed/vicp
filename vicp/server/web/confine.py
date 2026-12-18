"""Path confinement for dashboard routes.

The web routers are plain APIRouters without a Service handle, so the app
configures the import roots once at startup (:func:`configure`) and every
path-taking endpoint resolves its inputs here - the same ``VICP_IMPORT_ROOTS``
boundary the MCP and Service layers enforce.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

_import_roots: list[Path] = []


def configure(import_roots: list[Path]) -> None:
    """Set the roots this process confines dashboard paths to."""
    _import_roots.clear()
    _import_roots.extend(import_roots)


def roots() -> list[Path]:
    """The configured roots (empty means nothing is allowed)."""
    return list(_import_roots)


def path(value: str) -> Path:
    """Resolve ``value`` and refuse it outside the configured import roots.

    Existence is left to the core function: it already reports a missing file
    in its own way (a 404 body, an ``{"ok": False}`` result, ...).
    """
    resolved = Path(value).expanduser().resolve()
    if not any(resolved.is_relative_to(root.expanduser().resolve()) for root in _import_roots):
        raise HTTPException(status_code=403, detail="path is outside the server's VICP_IMPORT_ROOTS")
    return resolved
