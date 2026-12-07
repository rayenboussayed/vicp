"""Stock source search planning (OpenMontage #48/#49): keyless URL planning.

No network calls and no API keys: builds the canonical search URLs for each
free archive so an agent or a later HTTP step can fetch them. This keeps the
retrieval layer deterministic and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote_plus

from vicp.core.stock_sources import STOCK_SOURCES, StockSource


@dataclass(frozen=True)
class StockQuery:
    source: str
    query: str
    url: str
    media_type: str = "video"


# Per-source search URL templates. `{q}` is the URL-encoded query.
_SEARCH_TEMPLATES: dict[str, str] = {
    "pexels": "https://www.pexels.com/search/videos/{q}/",
    "pixabay": "https://pixabay.com/videos/search/{q}/",
    "archive_org": "https://archive.org/search?query={q}",
    "nasa": "https://images.nasa.gov/search?q={q}",
    "wikimedia": "https://commons.wikimedia.org/w/index.php?search={q}",
    "unsplash": "https://unsplash.com/s/photos/{q}",
    "noaa": "https://www.noaa.gov/search?q={q}",
    "jaxa": "https://global.jaxa.jp/search/?q={q}",
    "esa": "https://www.esa.int/esearch?q={q}",
    "coverr": "https://coverr.co/s?q={q}",
    "dareful": "https://dareful.com/?s={q}",
    "loc": "https://www.loc.gov/search/?q={q}",
    "nara": "https://www.archives.gov/research/catalog?q={q}",
    "pond5_pd": "https://www.pond5.com/search?kw={q}&media=footage&pd=1",
    "videvo": "https://www.videvo.net/search/{q}/",
    "mixkit": "https://mixkit.co/free-stock-video/?q={q}",
    "openverse": "https://openverse.org/search?q={q}",
}


def _template(source: StockSource) -> str:
    return _SEARCH_TEMPLATES.get(source.name, source.url + "?q={q}")


def plan_search(query: str, media_type: str = "video", sources: list[str] | None = None) -> list[StockQuery]:
    """Build canonical search URLs across free archives (no network)."""
    wanted = set(sources) if sources else None
    out: list[StockQuery] = []
    for source in STOCK_SOURCES:
        if wanted is not None and source.name not in wanted:
            continue
        if media_type not in source.media_types:
            continue
        url = _template(source).replace("{q}", quote_plus(query))
        out.append(StockQuery(source=source.name, query=query, url=url, media_type=media_type))
    return out


def search_sources(media_type: str = "video") -> list[str]:
    return sorted(s.name for s in STOCK_SOURCES if media_type in s.media_types)
