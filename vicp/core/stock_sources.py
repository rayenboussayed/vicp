"""Stock sources (OpenMontage): 17 free archives metadata.

Verified 2026-12-09: NOAA's Digital Photo Library (noaa.gov/digital-collections)
is behind AWS WAF and refuses scripted requests, so ``stock_fetch.noaa_search``
reads NOAA Ocean Exploration's keyless WordPress media API
(oceanexplorer.noaa.gov/wp-json/wp/v2/media) instead. JAXA keeps its catalog
entry only: the JAXA Digital Archives is HTML-only, and G-Portal's CSW GET
returns JSON but has no free-text parameter (the filter-capable POST is
WAF-blocked), so there is no ``jaxa_search`` client.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StockSource:
    name: str
    url: str
    license: str
    requires_key: bool = False
    media_types: tuple[str, ...] = ("video",)


STOCK_SOURCES: list[StockSource] = [
    StockSource("pexels", "https://www.pexels.com", "Pexels License", False, ("video", "image")),
    StockSource("pixabay", "https://pixabay.com", "Pixabay License", False, ("video", "image", "audio")),
    StockSource("archive_org", "https://archive.org", "Various (PD/CC)", False, ("video", "audio", "image")),
    StockSource("nasa", "https://images.nasa.gov", "Public Domain", False, ("video", "image")),
    StockSource("wikimedia", "https://commons.wikimedia.org", "Various (CC/PD)", False, ("video", "image", "audio")),
    StockSource("unsplash", "https://unsplash.com", "Unsplash License", False, ("image",)),
    StockSource("noaa", "https://www.noaa.gov", "Public Domain", False, ("video", "image")),
    StockSource("jaxa", "https://www.jaxa.jp", "JAXA terms", False, ("video", "image")),
    StockSource("esa", "https://www.esa.int", "ESA terms", False, ("video", "image")),
    StockSource("coverr", "https://coverr.co", "Coverr License", False, ("video",)),
    StockSource("dareful", "https://dareful.com", "CC0", False, ("video",)),
    StockSource("loc", "https://www.loc.gov", "Public Domain", False, ("video", "image", "audio")),
    StockSource("nara", "https://www.archives.gov", "Public Domain", False, ("video", "image")),
    StockSource("pond5_pd", "https://www.pond5.com", "Public Domain", False, ("video",)),
    StockSource("videvo", "https://www.videvo.net", "Videvo License", False, ("video",)),
    StockSource("mixkit", "https://mixkit.co", "Mixkit License", False, ("video", "audio")),
    StockSource("openverse", "https://openverse.org", "Various (CC)", False, ("video", "image", "audio")),
]


def list_sources() -> list[StockSource]:
    return list(STOCK_SOURCES)


def sources_for(media_type: str) -> list[StockSource]:
    return [s for s in STOCK_SOURCES if media_type in s.media_types]


def free_sources() -> list[StockSource]:
    return [s for s in STOCK_SOURCES if not s.requires_key]
