"""MT engine probe: without the optional extra, translation reports unavailable."""

from __future__ import annotations

import pytest

from vicp.core.engines import translate as translate_mod
from vicp.core.engines.translate import translate_available, translate_segments


def test_translate_unavailable_without_extra() -> None:
    # The test venv does not install the ``translate`` extra (model-tier dep):
    # the probe must say so and the segment API must return None, not raise.
    assert translate_available() is False
    assert translate_segments(["hola"], "es", "en") is None


def test_translate_segments_delegates_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(translate_mod, "translate_available", lambda: True)
    monkeypatch.setattr(translate_mod, "_run_argos", lambda texts, _s, _t: [text.upper() for text in texts])
    assert translate_segments(["hola"], "es", "en") == ["HOLA"]
