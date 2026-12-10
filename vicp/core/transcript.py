"""Transcript import: SRT/VTT -> timed words and cues (OpenFilm #11)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class TimedWord:
    w: str
    start_s: float
    end_s: float


@dataclass
class TranscriptCue:
    start_s: float
    end_s: float
    text: str
    words: list[TimedWord] = field(default_factory=list)


_TIME_RE = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})")


def _parse_time(token: str) -> float:
    m = _TIME_RE.search(token)
    if m is None:
        return 0.0
    hours = int(m.group(1) or 0)
    return hours * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0


def parse_transcript(text: str) -> list[TranscriptCue]:
    """Parse SRT or WebVTT into cues with evenly distributed word timings."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if text.startswith("WEBVTT"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    blocks = re.split(r"\n{2,}", text)
    cues: list[TranscriptCue] = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        if "-->" not in block:
            continue
        # Drop a numeric index line (only when a timing line follows it -
        # a lone digit line cannot contain "-->", handled above).
        if len(lines) > 1 and lines[0].strip().isdigit():
            lines = lines[1:]
        timing = lines[0]
        if "-->" not in timing:
            continue
        start_token, end_token = timing.split("-->", 1)
        start = _parse_time(start_token.strip())
        end = _parse_time(end_token.strip().split()[0] if end_token.strip() else "")
        body = " ".join(lines[1:]).strip()
        if not body:
            continue
        tokens = body.split()
        span = max(0.0, end - start)
        step = span / max(1, len(tokens))
        words = [
            TimedWord(w=tok, start_s=round(start + i * step, 3), end_s=round(start + (i + 1) * step, 3))
            for i, tok in enumerate(tokens)
        ]
        cues.append(TranscriptCue(start_s=round(start, 3), end_s=round(end, 3), text=body, words=words))
    return cues


def to_words(cues: list[TranscriptCue]) -> list[TimedWord]:
    """Flatten cues into a single word list."""
    return [word for cue in cues for word in cue.words]


def to_srt(cues: list[TranscriptCue]) -> str:
    """Serialise cues back to SRT."""

    def stamp(t: float) -> str:
        h = int(t // 3600)
        m = int((t % 3600) // 60)
        s = int(t % 60)
        ms = round((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    out: list[str] = []
    for i, cue in enumerate(cues, start=1):
        out.append(str(i))
        out.append(f"{stamp(cue.start_s)} --> {stamp(cue.end_s)}")
        out.append(cue.text)
        out.append("")
    return "\n".join(out).strip() + "\n"
