"""Offline machine translation (Argos Translate, optional ``translate`` extra).

The engine is probed with :mod:`importlib.util.find_spec` and imported lazily
inside the run, mirroring the other heavy optional engines: vicp imports and
starts without it, and translation simply reports unavailable. Language pairs
are Argos packages downloaded on first use (network, ~100 MB per pair) and
cached by Argos itself; until a pair is installed, translation reports
unavailable instead of pretending.
"""

from __future__ import annotations

import importlib.util


def translate_available() -> bool:
    """True when the ``translate`` extra (argostranslate) is installed."""
    return importlib.util.find_spec("argostranslate") is not None


def translate_segments(texts: list[str], source: str, target: str) -> list[str] | None:
    """Translate every text from ``source`` to ``target``; None when unavailable.

    Unavailable means: the extra is not installed, the language pair cannot be
    installed, or the engine fails - callers block honestly with that reason
    instead of recording untranslated text as a translation.
    """
    if not translate_available():
        return None
    return _run_argos(texts, source, target)


def _run_argos(texts: list[str], source: str, target: str) -> list[str] | None:  # pragma: no cover
    import argostranslate.package
    import argostranslate.translate

    try:
        from_code, to_code = source.lower(), target.lower()
        installed = {(lang.code) for lang in argostranslate.translate.get_installed_languages()}
        if from_code not in installed or to_code not in installed:
            argostranslate.package.update_package_index()
            for package in argostranslate.package.get_available_packages():
                if package.from_code == from_code and package.to_code == to_code:
                    package.install()
                    break
            else:
                return None
        return [argostranslate.translate.translate(text, from_code, to_code) for text in texts]
    except Exception:  # engine failure reads as unavailable, never as a partial translation
        return None
