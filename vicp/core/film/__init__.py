"""Film spec: declarative film.html parser + overrides + WebVTT captions.

OpenFilm protocol (draft): a film is `film.html` with tracks (sections) of clips
(iframe/video/img/audio), CSS placement, media fragments and overrides. This module
parses and validates that spec into typed dataclasses without rendering.
"""

from vicp.core.film.fragments import parse_fragment
from vicp.core.film.models import (
    CaptionTrack,
    Clip,
    Film,
    MediaFragment,
    Override,
    Track,
    WebVTT,
    WebVTTCue,
)
from vicp.core.film.parser import parse_film
from vicp.core.film.vtt import parse_vtt

__all__ = [
    "CaptionTrack",
    "Clip",
    "Film",
    "MediaFragment",
    "Override",
    "Track",
    "WebVTT",
    "WebVTTCue",
    "parse_film",
    "parse_fragment",
    "parse_vtt",
]
