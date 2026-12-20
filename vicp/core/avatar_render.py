"""Builtin talking-head engine: drive a portrait's mouth from the voice envelope.

The mouth region is stretched vertically frame by frame by an openness curve
measured from the audio (RMS, normalized and smoothed), then blended back with
a feathered mask. Pure Python: numpy + Pillow + ffmpeg, no ML weights.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from .media import ffmpeg

SR = 16000  # mono decode rate for the envelope


@dataclass
class MouthRegion:
    """Mouth box as fractions of the image; ``x``/``y`` are the box centre."""

    x: float = 0.5
    y: float = 0.72
    width: float = 0.32
    height: float = 0.14


@dataclass
class TalkingHeadParams:
    """Tuning for the mouth warp and the encoded output."""

    fps: int = 24
    max_open: float = 0.35
    smooth_frames: int = 3
    mouth: MouthRegion = field(default_factory=MouthRegion)
    crf: int = 20
    preset: str = "veryfast"


def openness_curve(samples: np.ndarray, fps: int, smooth_frames: int = 3) -> np.ndarray:
    """Per-frame mouth openness in [0, 1] from mono float samples at :data:`SR`."""
    frame_len = max(1, SR // fps)
    n_frames = max(1, int(np.ceil(samples.shape[0] / frame_len)))
    padded = np.zeros(n_frames * frame_len, np.float32)
    padded[: samples.shape[0]] = samples
    rms = np.sqrt(np.mean(padded.reshape(n_frames, frame_len) ** 2, axis=1))
    # A loud percentile as the reference keeps one spike from flattening the curve.
    reference = float(np.percentile(rms, 95)) or float(rms.max()) or 1.0
    curve = np.clip(rms / reference, 0.0, 1.0).astype(np.float32)
    if smooth_frames > 1:
        kernel = np.ones(smooth_frames, np.float32) / smooth_frames
        curve = np.convolve(curve, kernel, mode="same").astype(np.float32)
    return curve


def _mouth_box(size: tuple[int, int], region: MouthRegion) -> tuple[int, int, int, int]:
    width, height = size
    box_w, box_h = max(2, round(region.width * width)), max(2, round(region.height * height))
    cx, cy = round(region.x * width), round(region.y * height)
    x0, y0 = max(0, cx - box_w // 2), max(0, cy - box_h // 2)
    return x0, y0, min(width, x0 + box_w), min(height, y0 + box_h)


def warp_mouth(image: Image.Image, openness: float, params: TalkingHeadParams) -> Image.Image:
    """Stretch the mouth box vertically by ``openness * max_open`` and blend it back."""
    amount = max(0.0, min(1.0, openness))
    if amount == 0.0:
        return image
    x0, y0, x1, y1 = _mouth_box(image.size, params.mouth)
    box_w, box_h = x1 - x0, y1 - y0
    if box_w < 4 or box_h < 4:
        return image
    stretched = image.crop((x0, y0, x1, y1)).resize(
        (box_w, max(2, round(box_h * (1.0 + amount * params.max_open)))), Image.Resampling.BICUBIC
    )
    # Feathered mask: solid in the middle, soft at the edges, so the seam is invisible.
    mask = Image.new("L", (box_w, stretched.height), 0)
    mask.paste(Image.new("L", (max(1, box_w - 8), max(1, stretched.height - 8)), 255), (4, 4))
    out = image.copy()
    out.paste(stretched, (x0, y0), mask.filter(ImageFilter.GaussianBlur(3)))
    return out


def fit_portrait(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Letterbox ``image`` into ``size`` keeping its aspect ratio (black bars)."""
    width, height = size
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", size, (0, 0, 0))
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas


def render_talking_head(
    ffmpeg_bin: str,
    image: Path,
    audio: Path,
    out: Path,
    *,
    size: tuple[int, int] | None = None,
    params: TalkingHeadParams | None = None,
    encoder: str = "libx264",
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Render a talking-head clip from one portrait and one voice track; returns facts."""
    params = params or TalkingHeadParams()
    voice = ffmpeg.decode_audio(ffmpeg_bin, audio, sr=SR, channels=1)
    curve = openness_curve(voice[:, 0], params.fps, params.smooth_frames)

    portrait = Image.open(image).convert("RGB")
    output_size = size or (min(1280, portrait.width), min(720, portrait.height))
    portrait = fit_portrait(portrait, output_size)

    silent = out.with_name(f"{out.stem}.silent.mp4")
    voice_wav = out.with_name(f"{out.stem}.voice.wav")
    try:
        writer = ffmpeg.RawVideoWriter(ffmpeg_bin, silent, output_size, params.fps, encoder, params.crf, params.preset)
        try:
            for openness in curve:
                writer.write_frame(np.asarray(warp_mouth(portrait, float(openness), params)))
        finally:
            writer.close()
        ffmpeg.write_wav(ffmpeg_bin, voice_wav, voice, SR)
        duration_s = len(curve) / params.fps
        ffmpeg.mux(ffmpeg_bin, silent, voice_wav, out, duration_s, target_lufs)
    finally:
        with contextlib.suppress(OSError):
            silent.unlink()
        with contextlib.suppress(OSError):
            voice_wav.unlink()
    return {
        "output": str(out),
        "frames": len(curve),
        "fps": params.fps,
        "duration_s": round(len(curve) / params.fps, 3),
        "size": list(output_size),
        "peak_openness": round(float(curve.max()), 4),
    }
