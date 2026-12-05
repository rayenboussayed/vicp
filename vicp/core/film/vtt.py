"""WebVTT parser with optional word-level timings (``<ts>word``)."""

from __future__ import annotations

import re

from vicp.core.film.models import WebVTT, WebVTTCue

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})\.(\d{3})")
_WORD_RE = re.compile(r"<(\d{1,2}:\d{2}:\d{2}\.\d{3})>([^<]*)")


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _parse_time(tok: str) -> float:
    m = _TIME_RE.fullmatch(tok.strip())
    if not m:
        return 0.0
    return _to_seconds(*m.groups())


def parse_vtt(text: str) -> WebVTT:
    """Parse a WebVTT string into a WebVTT. Tolerates malformed input."""
    cues: list[WebVTTCue] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines) and "-->" not in lines[i]:
        i += 1
    while i < len(lines):
        line = lines[i].strip()
        if "-->" in line:
            matches = _TIME_RE.findall(line)
            if len(matches) >= 2:
                start = _to_seconds(*matches[0])
                end = _to_seconds(*matches[1])
                i += 1
                text_lines: list[str] = []
                while i < len(lines) and lines[i].strip() != "":
                    text_lines.append(lines[i])
                    i += 1
                raw = " ".join(t.strip() for t in text_lines).strip()
                words: list[tuple[float, float, str]] = []
                # word tokens: <ts>word
                for m in _WORD_RE.finditer(raw):
                    wstart = _parse_time(m.group(1))
                    wtext = m.group(2).strip()
                    if wtext:
                        words.append((round(wstart, 3), round(wstart, 3), wtext))
                # pair each word end with next word start (or cue end)
                if words:
                    paired: list[tuple[float, float, str]] = []
                    for idx, (ws, _, wt) in enumerate(words):
                        we = words[idx + 1][0] if idx + 1 < len(words) else end
                        paired.append((ws, round(we, 3), wt))
                    words = paired
                plain = re.sub(r"<[^>]+>", "", raw).strip()
                cues.append(WebVTTCue(start=round(start, 3), end=round(end, 3), text=plain, words=words))
        i += 1
    return WebVTT(cues=cues)
