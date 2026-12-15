"""Offline Piper TTS (optional ``piper`` extra): fixed ONNX voices, no torch.

Piper voices are single-speaker ONNX models downloaded into the model cache by
:class:`~vicp.core.engines.models.ModelManager`; synthesis loads the voice once
through the shared model cache and writes WAV via the stdlib ``wave`` module.
Per-sentence timings reuse the coqui path's sentence joiner through a small
adapter with the same ``tts_to_file`` shape, so captions/pacing align the same
way regardless of engine. The ``piper_tts`` package (renamed from ``piper``;
the old alias warns) is imported lazily, mirroring the other optional engines.
"""

from __future__ import annotations

import importlib.util
import wave
from pathlib import Path
from typing import Any

from ..jobs import ModelCache
from . import speech
from .models import ModelManager, optional


def piper_available() -> bool:
    """True when the ``piper`` extra (piper-tts) is installed."""
    return importlib.util.find_spec("piper_tts") is not None


def _load_voice(voice_path: Path) -> Any:
    """Load a Piper voice (seam for tests; the real import is piper_tts.voice)."""
    voice_mod = optional("piper_tts.voice", "piper")
    return voice_mod.PiperVoice.load(str(voice_path))


class _PiperSpeaker:
    """Adapt a PiperVoice to the ``tts_to_file`` shape the sentence joiner expects."""

    def __init__(self, voice: Any) -> None:
        self._voice = voice

    def tts_to_file(self, text: str, file_path: str, **_kwargs: Any) -> None:
        with wave.open(file_path, "wb") as wav_file:
            self._voice.synthesize_wav(text, wav_file)


def synthesize_piper(
    models: ModelManager,
    cache: ModelCache,
    *,
    model: str,
    text: str,
    out: Path,
    limit: int,
    auto_install: bool,
    sentences: list[str] | None = None,
    pause_s: float = 0.0,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Synthesize ``text`` with a Piper voice into ``out`` (WAV); returns engine info."""
    voice_path = models.ensure("tts", model, auto_install)
    with cache.lease(f"piper:{model}", lambda: _load_voice(voice_path), limit) as voice:
        speaker = _PiperSpeaker(voice)
        timings: list[dict[str, Any]] = []
        if sentences is not None and len(sentences) > 1:
            timings = speech._synthesize_sentences(speaker, sentences, out, {}, pause_s, ffmpeg_bin, ffprobe_bin)
        else:
            speaker.tts_to_file(text=text, file_path=str(out))
    info: dict[str, Any] = {"model": model, "engine": "piper"}
    if timings:
        info["sentences"] = timings
    return info
