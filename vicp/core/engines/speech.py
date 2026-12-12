"""Text-to-speech (coqui-tts) and speech-to-text (faster-whisper), served from the shared model cache.

Models load once and are reused by later jobs; the queue in front of them sets how many run at once. Audio for
transcription is decoded with ffmpeg into a 16 kHz float array (faster-whisper 1.2.1's own decoder passes an
argument PyAV 19 removed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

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
    sentences: list[str] | None = None,
    pause_s: float = 0.0,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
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
        timings: list[dict[str, Any]] = []
        if sentences is not None and len(sentences) > 1:
            # One call per sentence keeps the join points measurable, so captions
            # and pacing can align to the narration.
            timings = _synthesize_sentences(tts, sentences, out, kwargs, pause_s, ffmpeg_bin, ffprobe_bin)
        else:
            tts.tts_to_file(text=text, file_path=str(out), split_sentences=True, **kwargs)
    info: dict[str, Any] = {"model": model, "device": dev, **{k: v for k, v in kwargs.items() if k != "speaker_wav"}}
    if timings:
        info["sentences"] = timings
    return info


def _synthesize_sentences(
    tts: Any,
    sentences: list[str],
    out: Path,
    kwargs: dict[str, Any],
    pause_s: float,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> list[dict[str, Any]]:
    """One TTS call per sentence, concatenated with pauses; returns per-sentence timings.

    Parts are temporary files next to ``out`` (same filesystem) and are always
    removed; the joined wav keeps the first part's sample rate and channels.
    """
    parts = [out.with_name(f"{out.stem}.{index:04d}{out.suffix}") for index in range(len(sentences))]
    try:
        for sentence, part in zip(sentences, parts, strict=True):
            tts.tts_to_file(text=sentence, file_path=str(part), split_sentences=True, **kwargs)
        stream = next(s for s in ffmpeg.probe(ffprobe_bin, parts[0])["streams"] if s.get("codec_type") == "audio")
        sr, channels = int(stream["sample_rate"]), int(stream["channels"])
        pause = np.zeros((round(pause_s * sr), channels), dtype=np.float32)
        pieces: list[np.ndarray] = []
        timings: list[dict[str, Any]] = []
        cursor = 0.0
        for index, (sentence, part) in enumerate(zip(sentences, parts, strict=True)):
            samples = ffmpeg.decode_audio(ffmpeg_bin, part, sr=sr, channels=channels)
            start = cursor + (len(pause) / sr if index else 0.0)
            end = start + len(samples) / sr
            timings.append({"text": sentence, "start_s": round(start, 3), "end_s": round(end, 3)})
            if index:
                pieces.append(pause)
            pieces.append(samples)
            cursor = end
        ffmpeg.write_wav(ffmpeg_bin, out, np.concatenate(pieces), sr)
        return timings
    finally:
        for part in parts:
            part.unlink(missing_ok=True)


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
