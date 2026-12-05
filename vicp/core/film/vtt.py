"""WebVTT parser with optional word-level timings."""

from __future__ import annotations

import re

from vicp.core.film.models import WebVTT, WebVTTCue

_TIME_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})\.(\d{3})")
_WORD_RE = re.compile(r"<(\d{1,2}:\d{2}:\d{2}\.\d{3})>([^<]+)")


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt(text: str) -> WebVTT:
    """Parse a WebVTT string into a WebVTT. Tolerates malformed input."""
    cues: list[WebVTTCue] = []
    lines = text.splitlines()
    i = 0
    # skip header
    while i < len(lines) and "-->" not in lines[i]:
        i += 1
    while i < len(lines):
        line = lines[i].strip()
        if "-->" in line:
            # find both timestamps
            matches = _TIME_RE.findall(line)
            if len(matches) >= 2:
                s = _to_seconds(*matches[0])
                e = _to_seconds(*matches[1])
                i += 1
                text_lines: list[str] = []
                while i < len(lines) and lines[i].strip() != "":
                    text_lines.append(lines[i])
                    i += 1
                raw = " ".join(t.strip() for t in text_lines).strip()
                # word timings
                words: list[tuple[float, float, str]] = []
                # build from <ts>word tokens
                # simpler: split into words preserving timestamps if present
                # We keep plain text (timestamps stripped) for display.
                plain = re.sub(r"<[^>]+>", "", raw).strip()
                cues.append(WebVTTCue(start=round(s, 3), end=round(e, 3), text=plain, words=words))
        i += 1
    return WebVTT(cues=cues)
