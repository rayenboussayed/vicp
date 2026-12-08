"""Loose-context normalization (OpenMontage #24).

A vague brief ("Pixar-style animated short") carries its intent and style
only implicitly, so downstream scorers have little to match on.  This module
makes that context explicit: it expands recognized phrases into a named
intent, a named style and a list of keyword signals, and returns a
scorer-friendly version of the brief.

Pure Python, no framework dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class NormalizedContext:
    """A brief expanded into scorer-friendly intent/style signals."""

    intent: str
    style: str
    signals: list[str] = field(default_factory=list)
    expanded_brief: str = ""


@dataclass(frozen=True)
class _Expansion:
    """One trigger phrase and the context it makes explicit."""

    phrase: str
    intent: str | None = None
    style: str | None = None
    signals: tuple[str, ...] = ()


# Ordered only for readability; matching always follows the brief's own word
# order, so the first phrase the writer used wins.
_EXPANSIONS: tuple[_Expansion, ...] = (
    # formats -> intent
    _Expansion("short", intent="short-form", signals=("vertical", "fast-paced", "hook")),
    _Expansion("reel", intent="short-form", signals=("vertical", "fast-paced", "hook")),
    _Expansion("tiktok", intent="short-form", signals=("vertical", "fast-paced", "hook")),
    _Expansion("ad", intent="advertisement", signals=("persuasive", "call-to-action")),
    _Expansion("commercial", intent="advertisement", signals=("persuasive", "call-to-action")),
    _Expansion("promo", intent="advertisement", signals=("persuasive", "call-to-action")),
    _Expansion("explainer", intent="explainer", signals=("educational", "structured")),
    _Expansion("tutorial", intent="tutorial", signals=("step-by-step", "practical")),
    _Expansion("trailer", intent="trailer", signals=("dramatic", "teaser")),
    _Expansion("music video", intent="music-video", signals=("beat-synced", "stylized")),
    _Expansion("story", intent="storytelling", signals=("narrative", "arc")),
    # looks -> style
    _Expansion("pixar", style="3d-cartoon", signals=("3d", "cartoon", "warm", "character-led")),
    _Expansion("3d", style="3d", signals=("3d", "depth")),
    _Expansion("anime", style="anime", signals=("2d", "cel-shaded", "expressive")),
    _Expansion("animated", style="animation", signals=("animation", "illustrated")),
    _Expansion("cartoon", style="animation", signals=("cartoon", "illustrated")),
    _Expansion("documentary", style="documentary", signals=("real-footage", "interview", "archival")),
    _Expansion("cinematic", style="cinematic", signals=("film-look", "wide-shots", "dramatic")),
    _Expansion("minimal", style="minimal", signals=("clean", "whitespace")),
    _Expansion("retro", style="retro", signals=("vintage", "grain")),
    _Expansion("cyberpunk", style="cyberpunk", signals=("neon", "futuristic")),
    _Expansion("watercolor", style="watercolor", signals=("hand-painted", "soft")),
    _Expansion("stop motion", style="stop-motion", signals=("handmade", "textured", "frame-by-frame")),
    _Expansion("whiteboard", style="whiteboard", signals=("hand-drawn", "marker")),
)


def _normalized(brief: str) -> str:
    """Lower-case *brief* and collapse everything that is not a word or digit."""
    return " ".join(_WORD_RE.findall(brief.lower()))


def _matches(brief: str) -> list[_Expansion]:
    """Return the expansions triggered by *brief*, in the brief's word order."""
    text = f" {_normalized(brief)} "
    found = [(text.find(f" {expansion.phrase} "), expansion) for expansion in _EXPANSIONS]
    return [expansion for index, expansion in sorted(found, key=lambda item: item[0]) if index >= 0]


def _first(values: Iterable[str | None], default: str) -> str:
    """Return the first non-``None`` value, or *default*."""
    return next((value for value in values if value is not None), default)


def extract_signals(brief: str) -> list[str]:
    """Return the keyword signals *brief* implies, de-duplicated in brief order."""
    signals: list[str] = []
    for expansion in _matches(brief):
        signals.extend(signal for signal in expansion.signals if signal not in signals)
    return signals


def normalize(brief: str) -> NormalizedContext:
    """Expand *brief* into an intent, a style, signals and a scorer-friendly text."""
    matches = _matches(brief)
    intent = _first((expansion.intent for expansion in matches), "general")
    style = _first((expansion.style for expansion in matches), "neutral")
    signals = extract_signals(brief)
    details = " | ".join([f"intent: {intent}", f"style: {style}"])
    if signals:
        details = f"{details} | signals: {', '.join(signals)}"
    expanded_brief = f"{brief.strip()} [{details}]".strip()
    return NormalizedContext(intent=intent, style=style, signals=signals, expanded_brief=expanded_brief)


def to_dict(ctx: NormalizedContext) -> dict[str, object]:
    """Serialize *ctx* to a plain dict."""
    return {
        "intent": ctx.intent,
        "style": ctx.style,
        "signals": list(ctx.signals),
        "expanded_brief": ctx.expanded_brief,
    }
