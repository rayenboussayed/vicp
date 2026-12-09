"""Playback view over the timeline schema: one contract for clip transforms.

The timeline schema is the single contract for how a clip plays. :class:`schemas.VideoSource`
carries ``speed``, ``reverse``, mute (``audio``) and ``volume_db``; :class:`schemas.Layer`
carries ``enabled`` (a disabled layer keeps its timing), ``volume_points`` automation and the
visual transform; :class:`schemas.AudioTrack` carries ``fade_in_s``/``fade_out_s`` for sound.
This module stores none of that again: :class:`ClipTransform` is a thin view over one
``VideoSource`` that adds only the ffmpeg audio-filter helper (:meth:`ClipTransform.ffmpeg_atempo`)
and the source's dict form (:meth:`ClipTransform.to_dict`). Anything else belongs in the schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .audio_mixer import atempo_chain
from .schemas import VideoSource


@dataclass(frozen=True)
class ClipTransform:
    """A read-only view over one :class:`VideoSource`; it stores no playback state of its own."""

    source: VideoSource

    @classmethod
    def from_source(cls, source: VideoSource) -> ClipTransform:
        """Wrap ``source`` without copying it."""
        return cls(source=source)

    def to_source(self) -> VideoSource:
        """A copy of the wrapped source, safe to mutate without changing this view."""
        return self.source.model_copy()

    @property
    def speed(self) -> float:
        """Playback rate, read from the source."""
        return self.source.speed

    @property
    def reverse(self) -> bool:
        """Whether the source plays backwards, read from the source."""
        return self.source.reverse

    def ffmpeg_atempo(self) -> str:
        """``atempo`` filters that keep the pitch at the source's speed (chained outside 0.5-2)."""
        chain = ",".join(f"atempo={factor:g}" for factor in atempo_chain(self.speed))
        return f"areverse,{chain}" if self.reverse else chain

    def to_dict(self) -> dict[str, Any]:
        """The wrapped source as a plain dict (the schema's own serialization)."""
        return self.source.model_dump()
