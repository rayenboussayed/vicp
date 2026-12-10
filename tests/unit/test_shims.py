"""Backward-compat shims: every pre-split import path still resolves to its core/server module."""

from __future__ import annotations

import importlib
import sys

import pytest

SHIMS = {
    "vicp.assets": "vicp.core.assets",
    "vicp.cache": "vicp.core.cache",
    "vicp.catalog": "vicp.core.catalog",
    "vicp.config": "vicp.core.config",
    "vicp.db": "vicp.core.db",
    "vicp.fonts": "vicp.core.fonts",
    "vicp.jobs": "vicp.core.jobs",
    "vicp.log": "vicp.core.log",
    "vicp.sandbox": "vicp.core.sandbox",
    "vicp.sandbox_worker": "vicp.core.sandbox_worker",
    "vicp.schemas": "vicp.core.schemas",
    "vicp.service": "vicp.core.service",
    "vicp.uploads": "vicp.core.uploads",
    "vicp.voices": "vicp.core.voices",
    "vicp.mcp_server": "vicp.server.mcp_server",
    "vicp.engines.blender_worker": "vicp.core.engines.blender_worker",
    "vicp.media.skia_canvas": "vicp.core.media.skia_canvas",
}


@pytest.mark.parametrize(("shim", "impl"), sorted(SHIMS.items()))
def test_shim_aliases_impl_module(shim: str, impl: str) -> None:
    module = importlib.import_module(shim)
    assert module is importlib.import_module(impl)
    simulation = sys.modules[shim]
    assert simulation is module


def test_web_shim_registers_app_submodule() -> None:
    import vicp.web.app as shim_app

    import vicp.server.web.app as impl_app

    assert shim_app is impl_app


def test_blender_worker_shim_delegates_to_main() -> None:
    # The worker entry point is vicp.core.engines.blender_worker (all in-repo
    # callers use it); the legacy name resolves to the same module object.
    shim = importlib.import_module("vicp.engines.blender_worker")
    impl = importlib.import_module("vicp.core.engines.blender_worker")
    assert shim is impl
    assert shim.main is impl.main
