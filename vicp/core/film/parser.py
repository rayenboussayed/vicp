"""Parser for film.html (OpenFilm protocol subset)."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from vicp.core.film.fragments import parse_fragment
from vicp.core.film.models import Clip, Film, Override, Track

_VIEWPORT_RE = re.compile(r"width\s*=\s*(\d+)\s*,\s*height\s*=\s*(\d+)", re.I)
_NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _f(v: str | None) -> float | None:
    if v is None:
        return None
    v = v.strip()
    if not _NUM_RE.match(v):
        return None
    # The regex admits only strings float() always parses (huge inputs become
    # inf, they do not raise), so no try/except is needed here.
    return float(v)


def _parse_overrides(raw: str | None) -> list[Override]:
    if not raw:
        return []
    import json

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    out: list[Override] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        tr = entry.get("t")
        translate = None
        if isinstance(tr, (list, tuple)) and len(tr) >= 2:
            translate = (float(tr[0]), float(tr[1]))
        fade_raw = entry.get("fade")
        fade = None
        if isinstance(fade_raw, (list, tuple)) and len(fade_raw) >= 2:
            fade = (float(fade_raw[0]), float(fade_raw[1]))
        vol_raw = entry.get("volume")
        volume = None
        if isinstance(vol_raw, list):
            pts = []
            for p in vol_raw:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    pts.append((float(p[0]), float(p[1])))
            volume = pts or None
        out.append(
            Override(
                at=entry.get("at"),
                n=entry.get("n"),
                translate=translate,
                scale=entry.get("s"),
                rotate=entry.get("r"),
                style=entry.get("style") or {},
                text=entry.get("text"),
                runs=entry.get("runs") or [],
                lock=bool(entry.get("lock", False)),
                split=entry.get("split"),
                fade=fade,
                volume=volume,
            )
        )
    return out


class _FilmParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.width = 1920
        self.height = 1080
        self.styles = ""
        self.tracks: list[Track] = []
        self._current_track: Track | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = {k.lower(): (v or "") for k, v in attrs}
        if tag == "meta":
            vp = d.get("content", "") if d.get("name", "").lower() == "viewport" else ""
            m = _VIEWPORT_RE.search(vp)
            if m:
                self.width = int(m.group(1))
                self.height = int(m.group(2))
            return
        if tag == "style":
            return
        if tag == "section":
            self._current_track = Track(
                hidden="hidden" in d,
                muted="muted" in d,
                locked="locked" in d,
                track_id=d.get("id"),
            )
            self.tracks.append(self._current_track)
            return
        if tag in {"iframe", "video", "img", "audio"}:
            track = self._current_track
            if track is None:
                track = Track()
                self.tracks.append(track)
                self._current_track = track
            src_raw = d.get("src", "")
            base, frag = parse_fragment(src_raw)
            cid = d.get("id") or base.rsplit("/", 1)[-1]
            # placement from style
            style = {}
            # collect style attr
            style_attr = d.get("style", "")
            for part in style_attr.split(";"):
                if ":" in part:
                    k, v = part.split(":", 1)
                    style[k.strip()] = v.strip()
            left = _f(style.get("left"))
            top = _f(style.get("top"))
            width = _f(style.get("width"))
            height = _f(style.get("height"))
            rotate = _f(style.get("rotate")) or 0.0
            dur_raw = _f(d.get("dur"))
            clip = Clip(
                tag=tag,
                src=base,
                clip_id=cid,
                at=float(_f(d.get("at")) or 0.0),
                speed=float(_f(d.get("speed")) or 1.0),
                reverse=d.get("reverse", "").lower() in {"1", "true", "yes"},
                loop=d.get("loop", "").lower() in {"1", "true", "yes"},
                volume=float(_f(d.get("volume")) or 1.0),
                muted="muted" in d,
                disabled="disabled" in d,
                fragment=frag,
                style=style,
                classes=d.get("class", "").split(),
                overrides=_parse_overrides(d.get("overrides")),
                left=left,
                top=top,
                width=width,
                height=height,
                rotate=rotate,
                size=d.get("size"),
                alt=d.get("alt"),
                title=d.get("title"),
                dur=dur_raw if dur_raw is not None and dur_raw > 0 else None,
            )
            track.clips.append(clip)

    def handle_data(self, data: str) -> None:
        # collect style text (best effort)
        pass

    def handle_endtag(self, tag: str) -> None:
        if tag == "section":
            self._current_track = None


def parse_film(html: str) -> Film:
    p = _FilmParser()
    p.feed(html)
    # extract <style> content via regex (HTMLParser handle_data unreliable for style)
    m = re.search(r"<style[^>]*>(.*?)</style>", html, re.S | re.I)
    styles = m.group(1).strip() if m else ""
    return Film(width=p.width, height=p.height, tracks=p.tracks, styles=styles)
