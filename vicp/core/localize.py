"""Localization and dub pipeline artifacts (OpenMontage)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Locale:
    """A supported locale.

    ``lang_code`` is the BCP-47-ish code used as the dictionary key,
    ``display_name`` is the human-readable label and ``rtl`` marks
    right-to-left scripts.
    """

    lang_code: str
    display_name: str
    rtl: bool = False


LOCALES: dict[str, Locale] = {
    "en": Locale("en", "English", False),
    "es": Locale("es", "Spanish", False),
    "fr": Locale("fr", "French", False),
    "de": Locale("de", "German", False),
    "it": Locale("it", "Italian", False),
    "pt": Locale("pt", "Portuguese", False),
    "ja": Locale("ja", "Japanese", False),
    "ko": Locale("ko", "Korean", False),
    "zh": Locale("zh", "Chinese", False),
    "ar": Locale("ar", "Arabic", True),
    "hi": Locale("hi", "Hindi", False),
    "tr": Locale("tr", "Turkish", False),
}


@dataclass
class DubPlan:
    """Plan for localizing a source into one or more target locales."""

    source_lang: str
    target_langs: list[str]
    subtitle_formats: list[str]
    dub: bool
    translate: bool


def plan_localization(
    source_lang: str,
    target_langs: list[str],
    *,
    dub: bool = True,
    subtitle_formats: list[str] | None = None,
) -> DubPlan:
    """Build a :class:`DubPlan` for ``source_lang`` -> ``target_langs``.

    ``subtitle_formats`` defaults to ``["srt", "vtt"]`` when not given.
    ``translate`` is true when at least one target differs from the source.
    """
    formats = list(subtitle_formats) if subtitle_formats is not None else ["srt", "vtt"]
    targets = list(target_langs)
    translate = any(lang != source_lang for lang in targets)
    return DubPlan(
        source_lang=source_lang,
        target_langs=targets,
        subtitle_formats=formats,
        dub=dub,
        translate=translate,
    )


def validate_locale(code: str) -> bool:
    """Return ``True`` when ``code`` is a known locale."""
    return code in LOCALES


def rtl_locales() -> list[str]:
    """Return the codes of all right-to-left locales."""
    return [code for code, locale in LOCALES.items() if locale.rtl]


def estimate_cost(plan: DubPlan, minutes: float, cost_per_min: float = 0.05) -> float:
    """Estimate localization cost: minutes * rate * number of target locales."""
    count = len(plan.target_langs) if plan.target_langs else 1
    return round(float(minutes) * float(cost_per_min) * count, 6)
