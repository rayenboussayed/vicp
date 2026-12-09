"""Parser for film.html (OpenFilm protocol subset)."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from vicp.core.film.fragments import parse_fragment
from vicp.core.film.models import CaptionTrack, Clip, Film, Override, Track

_VIEWPORT_RE = re.compile(r"width\s*=\s*(\d+)\s*,\s*height\s*=\s*(\d+)", re.I)
_NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")
_PX_RE = re.compile(r"^(-?\d+(?:\.\d+)?)px$", re.I)


def _f(v: str | None) -> float | None:
    if v is None:
        return None
    v = v.strip()
    if not _NUM_RE.match(v):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _css_px(v: str | None) -> float | None:
    """A CSS length in px as a float (``'64px'`` -> 64); a bare number is accepted too."""
    if v is None:
        return None
    match = _PX_RE.match(v.strip())
    return float(match.group(1)) if match else _f(v)


def _attr(attrs: dict[str, str], *names: str) -> str | None:
    """First present attribute among ``names`` (accepts both ``at`` and ``data-at`` spellings)."""
    for name in names:
        value = attrs.get(name)
        if value is not None:
            return value
    return None


def _flag(attrs: dict[str, str], *names: str) -> bool:
    """True when a boolean attribute is present with a truthy (or empty) value."""
    for name in names:
        if name in attrs:
            raw = str(attrs.get(name, "")).strip().lower()
            return raw in {"", "1", "true", "yes", "on"}
    return False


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
        self.caption_tracks: list[CaptionTrack] = []
        self.declared_duration: float | None = None
        self._current_track: Track | None = None
        self._current_clip: Clip | None = None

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
        if tag == "div" and "stage" in d.get("class", "").split():
            declared = _f(d.get("data-duration"))
            if declared is not None:
                self.declared_duration = declared
            return
        if tag == "section":
            self._current_track = Track(
                hidden="hidden" in d,
                muted=_flag(d, "muted", "data-muted"),
                locked="locked" in d,
                track_id=d.get("id"),
            )
            self.tracks.append(self._current_track)
            return
        # A caption track is not a clip: collect its VTT source (offset by its parent clip's start).
        if tag == "track":
            kind = d.get("kind", "subtitles").strip().lower()
            src = d.get("src", "").strip()
            if src and kind in {"captions", "subtitles"}:
                offset = self._current_clip.at if self._current_clip is not None else 0.0
                self.caption_tracks.append(CaptionTrack(src=src, offset=offset))
            return
        # Media elements are clips; a div is a clip only when it carries timing
        # (the exporter writes text and audio-wrapper clips as timed divs).
        if tag in {"iframe", "video", "img", "audio"} or (tag == "div" and _attr(d, "at", "data-at") is not None):
            track = self._current_track
            if track is None:
                track = Track()
                self.tracks.append(track)
                self._current_track = track
            src_raw = d.get("src", "")
            base, frag = parse_fragment(src_raw)
            cid = d.get("id") or (base.rsplit("/", 1)[-1] if base else f"{tag}-{len(track.clips)}")
            # placement from style
            style = {}
            # collect style attr
            style_attr = d.get("style", "")
            for part in style_attr.split(";"):
                if ":" in part:
                    k, v = part.split(":", 1)
                    style[k.strip()] = v.strip()
            left = _css_px(style.get("left"))
            top = _css_px(style.get("top"))
            width = _css_px(style.get("width"))
            height = _css_px(style.get("height"))
            rotate = _css_px(style.get("rotate")) or 0.0
            clip = Clip(
                tag=tag,
                src=base,
                clip_id=cid,
                at=float(_f(_attr(d, "at", "data-at")) or 0.0),
                end=_f(_attr(d, "end", "data-end")),
                speed=float(_f(_attr(d, "speed", "data-speed")) or 1.0),
                reverse=_flag(d, "reverse", "data-reverse"),
                volume=float(_f(_attr(d, "volume", "data-volume")) or 1.0),
                muted=_flag(d, "muted", "data-muted"),
                disabled=_flag(d, "disabled", "data-disabled"),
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
            )
            track.clips.append(clip)
            # Text clips collect their inner text; a void element never gets an end tag.
            self._current_clip = None if tag in {"img", "meta", "link", "br", "hr"} else clip

    def handle_data(self, data: str) -> None:
        if self._current_clip is not None:
            self._current_clip.text += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "section":
            self._current_track = None
            self._current_clip = None
        if self._current_clip is not None and tag == self._current_clip.tag:
            self._current_clip = None


def parse_film(html: str) -> Film:
    p = _FilmParser()
    p.feed(html)
    # extract <style> content via regex (HTMLParser handle_data unreliable for style)
    m = re.search(r"<style[^>]*>(.*?)</style>", html, re.S | re.I)
    styles = m.group(1).strip() if m else ""
    return Film(
        width=p.width,
        height=p.height,
        tracks=p.tracks,
        styles=styles,
        declared_duration=p.declared_duration,
        caption_tracks=p.caption_tracks,
    )
