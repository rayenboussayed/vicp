"""Fonts: script detection, coverage rules, preferred handling and shared-font determinism.

All coverage tests run against a tiny fake TTFont (no system fonts are read): two files in a temporary
folder stand in for a Latin-only face and a Latin+Arabic face.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import ClassVar

import pytest

import vicp.core.fonts as fonts

LATIN = "Hello"
ARABIC = "مرحبا"
MIXED = f"{LATIN} {ARABIC}"

LATIN_CPS = {ord(c) for c in string.ascii_letters + string.digits}
ARABIC_CPS = {ord(c) for c in ARABIC}


class _FakeTTFont:
    """Minimal TTFont stand-in: cmap comes from a per-file table set by the fixture."""

    CMAPS: ClassVar[dict[str, set[int]]] = {}

    def __init__(self, path: object, fontNumber: int = 0, lazy: bool = True) -> None:
        self._name = Path(str(path)).name.lower()

    def __enter__(self) -> _FakeTTFont:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def getBestCmap(self) -> dict[int, int]:
        return dict.fromkeys(self.CMAPS.get(self._name, set()), 0)


@pytest.fixture
def fake_fonts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Two fake faces in an isolated index: latin-only and latin+arabic."""
    sys_dir = tmp_path / "sysfonts"
    sys_dir.mkdir()
    latin = sys_dir / "latin.ttf"
    mixed = sys_dir / "mixed.ttf"
    latin.write_bytes(b"fake-latin")
    mixed.write_bytes(b"fake-mixed")
    _FakeTTFont.CMAPS = {"latin.ttf": set(LATIN_CPS), "mixed.ttf": set(LATIN_CPS | ARABIC_CPS)}
    monkeypatch.setattr(fonts, "_user_fonts_dir", lambda: None)
    monkeypatch.setattr(fonts, "font_dirs", lambda _s, _e, _h: [sys_dir])
    monkeypatch.setattr(fonts, "TTFont", _FakeTTFont)
    fonts.refresh_fonts()
    yield {"latin": latin, "mixed": mixed, "dir": sys_dir}
    fonts.refresh_fonts()


def test_scripts_in_mixed_orders_by_frequency() -> None:
    assert fonts.scripts_in(LATIN) == ["LATIN"]
    assert fonts.scripts_in("123 ...") == ["LATIN"]
    mixed = fonts.scripts_in(MIXED)
    assert set(mixed) == {"LATIN", "ARABIC"} and len(mixed) == 2
    # Arabic dominates when it has more letters: most frequent comes first.
    assert fonts.scripts_in(f"{LATIN} {ARABIC} {ARABIC}") == ["ARABIC", "LATIN"]
    assert fonts.dominant_script(MIXED) in {"ARABIC", "LATIN"}
    assert fonts.has_rtl(ARABIC) and fonts.has_rtl(MIXED) and not fonts.has_rtl(LATIN)


def test_covers_text_single_vs_mixed(fake_fonts: dict[str, Path]) -> None:
    latin, mixed = fake_fonts["latin"], fake_fonts["mixed"]
    # Single-script: the 95% rule accepts a face covering the line.
    assert fonts.covers(latin, LATIN) and fonts.covers_text(latin, LATIN)
    assert fonts.covers_text(mixed, LATIN)
    # Mixed-script: every letter must be present, so the Latin-only face fails.
    assert not fonts.covers_text(latin, MIXED)
    assert fonts.covers_text(mixed, MIXED)
    assert fonts.covers_letters(mixed, MIXED) and not fonts.covers_letters(latin, MIXED)
    # The stricter all-glyph check still needs spaces ignored and non-empty text.
    assert fonts.covers_all(mixed, MIXED) and not fonts.covers_all(latin, MIXED)
    assert not fonts.covers_all(mixed, "")


def test_preferred_hit_returns_preferred(fake_fonts: dict[str, Path]) -> None:
    latin, mixed = fake_fonts["latin"], fake_fonts["mixed"]
    assert fonts.find_font(LATIN, preferred="latin.ttf") == latin
    # A direct path that covers the text wins too.
    assert fonts.find_font(LATIN, preferred=str(latin)) == latin
    assert fonts.find_font(MIXED, preferred="mixed.ttf") == mixed


def test_preferred_miss_falls_back(fake_fonts: dict[str, Path]) -> None:
    mixed = fake_fonts["mixed"]
    # latin.ttf cannot draw Arabic: the lookup warns and falls back to a covering face.
    assert fonts.find_font(MIXED, preferred="latin.ttf") == mixed
    assert fonts.find_font(MIXED, preferred="missing-face") == mixed
    assert fonts.find_font(MIXED) == mixed


def test_find_shared_font_is_deterministic(fake_fonts: dict[str, Path]) -> None:
    texts = [LATIN, MIXED]
    first = fonts.find_shared_font(texts)
    second = fonts.find_shared_font(texts)
    assert first == second == fake_fonts["mixed"]
    assert first == fonts.find_font(" ".join(texts))
