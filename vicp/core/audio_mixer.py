"""Audio mixer: multi-track mixing, ducking, fades (OpenMontage audio_mixer)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Track:
    path: str
    gain_db: float = 0.0
    start_s: float = 0.0
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    duck_under: str | None = None  # name of track to duck under
    duck_amount_db: float = -12.0


@dataclass
class MixPlan:
    tracks: list[Track] = field(default_factory=list)
    output: str = "mix.wav"
    sample_rate: int = 48000
    channels: int = 2

    def ffmpeg_filter(self) -> str:
        """Build an ffmpeg filter_complex string for the mix."""
        if not self.tracks:
            return ""
        parts: list[str] = []
        labels: list[str] = []
        for i, t in enumerate(self.tracks):
            chain = f"[{i}:a]"
            if t.fade_in_s > 0:
                chain += f"afade=t=in:st=0:d={t.fade_in_s},"
            if t.fade_out_s > 0:
                chain += f"afade=t=out:st=0:d={t.fade_out_s},"
            if t.gain_db != 0:
                chain += f"volume={t.gain_db}dB,"
            chain = chain.rstrip(",")
            lbl = f"a{i}"
            parts.append(f"{chain}[{lbl}]")
            labels.append(f"[{lbl}]")
        mix = "".join(labels) + f"amix=inputs={len(self.tracks)}:duration=longest:dropout_transition=2[mix]"
        return ";".join([*parts, mix])

    def to_dict(self) -> dict[str, Any]:
        return {
            "tracks": [t.__dict__ for t in self.tracks],
            "output": self.output,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }
