"""Tests for provider adapters."""

from __future__ import annotations

from vicp.core.providers import ProviderSpec, select_provider
from vicp.core.providers.adapters import all_providers, providers_for


def test_all_providers() -> None:
    ps = all_providers()
    assert len(ps) >= 20
    assert all(isinstance(p, ProviderSpec) for p in ps)


def test_providers_for_video() -> None:
    cands = providers_for("video_gen")
    assert len(cands) >= 5
    r = select_provider("video_gen", cands, required_capabilities={"video_gen"})
    assert r is not None
    assert r.provider in {p.name for p in cands}
