"""Source media review (OpenMontage): probe user footage, build planning implications."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vicp.core.media.ffmpeg import display_size
from vicp.core.qc import inspect_media


def probe(path: str | Path) -> dict[str, Any]:
    """Return ffprobe-derived facts for a media file (best effort)."""
    info = inspect_media(path)
    if not info:
        return {"path": str(path), "ok": False}
    fmt = info.get("format", {}) or {}
    streams = info.get("streams", []) or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    # Display size: phone footage is stored sideways with a rotation tag.
    width, height = display_size(video) if video else (0, 0)
    return {
        "path": str(path),
        "ok": True,
        "duration_s": float(fmt.get("duration", 0) or 0),
        "size_bytes": int(fmt.get("size", 0) or 0),
        "format": fmt.get("format_name"),
        "video": {
            "width": width if video else None,
            "height": height if video else None,
            "codec": video.get("codec_name") if video else None,
            "fps": video.get("r_frame_rate") if video else None,
        }
        if video
        else None,
        "audio": {
            "codec": audio.get("codec_name") if audio else None,
            "channels": audio.get("channels") if audio else None,
            "sample_rate": audio.get("sample_rate") if audio else None,
        }
        if audio
        else None,
    }


def planning_implications(facts: dict[str, Any]) -> list[str]:
    """Derive planning notes from probe facts (no hallucination)."""
    notes: list[str] = []
    if not facts.get("ok"):
        notes.append("unreadable media; verify file")
        return notes
    v = facts.get("video")
    a = facts.get("audio")
    if v is None:
        notes.append("no video stream; treat as audio-only")
    else:
        w, h = v.get("width") or 0, v.get("height") or 0
        if w and h:
            if w > h:
                notes.append("landscape source; reframe needed for vertical delivery")
            elif h > w:
                notes.append("portrait source; suitable for vertical delivery")
    if a is None:
        notes.append("no audio stream; needs separate VO/music")
    dur = facts.get("duration_s", 0)
    if dur and dur < 3:
        notes.append("very short clip; use as cutaway only")
    elif dur and dur > 300:
        notes.append("long clip; consider clip-factory mining")
    return notes
