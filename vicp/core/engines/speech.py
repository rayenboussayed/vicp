"""Text-to-speech (coqui-tts) and speech-to-text (faster-whisper), served from the shared model cache.

Models load once and are reused by later jobs; the queue in front of them sets how many run at once. Audio for
transcription is decoded with ffmpeg into a 16 kHz float array (faster-whisper 1.2.1's own decoder passes an
argument PyAV 19 removed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..jobs import ModelCache
from ..media import ffmpeg
from .models import ModelManager, ct2_device, optional, torch_device


def synthesize(
    models: ModelManager,
    cache: ModelCache,
    *,
    model: str,
    text: str,
    out: Path,
    device: str,
    limit: int,
    auto_install: bool,
    tos_agreed: bool,
    speaker_wav: Path | None = None,
    language: str | None = None,
    speaker: str | None = None,
) -> dict[str, Any]:
    models.ensure("tts", model, auto_install, tos_agreed)
    dev = torch_device(device)

    def load() -> Any:
        api = optional("TTS.api", "tts")
        return api.TTS(model, progress_bar=False).to(dev)

    with cache.lease(f"tts:{model}:{dev}", load, limit) as tts:
        kwargs: dict[str, Any] = {}
        if tts.is_multi_lingual:
            kwargs["language"] = language or "en"
        if speaker_wav is not None:
            kwargs["speaker_wav"] = str(speaker_wav)
        elif tts.is_multi_speaker:
            kwargs["speaker"] = speaker or tts.speakers[0]
        tts.tts_to_file(text=text, file_path=str(out), split_sentences=True, **kwargs)
    return {"model": model, "device": dev, **{k: v for k, v in kwargs.items() if k != "speaker_wav"}}


def transcribe(
    models: ModelManager,
    cache: ModelCache,
    *,
    model: str,
    audio: Path,
    ffmpeg_bin: str,
    device: str,
    limit: int,
    auto_install: bool,
    language: str | None = None,
    vad: bool = True,
) -> dict[str, Any]:
    path = models.ensure("stt", model, auto_install)
    dev = ct2_device(device)
    samples = ffmpeg.decode_audio(ffmpeg_bin, audio, sr=16_000, channels=1)[:, 0]

    def load() -> Any:
        fw = optional("faster_whisper", "stt")
        return fw.WhisperModel(str(path), device=dev, compute_type="float16" if dev == "cuda" else "int8")

    with cache.lease(f"stt:{model}:{dev}", load, limit) as whisper:
        segments, info = whisper.transcribe(samples, language=language, word_timestamps=True, vad_filter=vad)
        segs = list(segments)
    words = [
        {
            "w": w.word.strip(),
            "start": round(float(w.start), 3),
            "end": round(float(w.end), 3),
            "p": round(float(w.probability), 3),
        }
        for s in segs
        for w in (s.words or [])
    ]
    return {
        "language": info.language,
        "duration_s": round(float(info.duration), 3),
        "device": dev,
        "words": words,
        "segments": [
            {"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": s.text.strip()} for s in segs
        ],
    }
