"""Media fragment parsing (``#t=in,out``, ``#track=n``)."""

from __future__ import annotations

from urllib.parse import parse_qs

from vicp.core.film.models import MediaFragment


def parse_fragment(src: str) -> tuple[str, MediaFragment]:
    """Split ``src`` into (base_path, MediaFragment). Never raises."""
    if "#" not in src:
        return src, MediaFragment()
    base, _, frag = src.partition("#")
    params = parse_qs(frag, keep_blank_values=True)
    start: float | None = None
    end: float | None = None
    if params.get("t"):
        parts = params["t"][0].split(",")
        try:
            if parts and parts[0].strip() != "":
                start = round(float(parts[0]), 3)
            if len(parts) > 1 and parts[1].strip() != "":
                end = round(float(parts[1]), 3)
        except ValueError:
            start, end = None, None
    track: int | None = None
    if params.get("track"):
        try:
            track = int(params["track"][0])
        except ValueError:
            track = None
    return base, MediaFragment(start=start, end=end, track=track)
