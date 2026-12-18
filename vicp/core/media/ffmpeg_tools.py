"""Typed ffmpeg file operations cloned from the ffmpeg-skill toolset.

These are path-in/path-out editing primitives (probe → edit → verify): every
writer guards its destination with :func:`ffmpeg.guard_output`, deletes a
partial output on failure, and returns a probe summary of the written file.
"""

from __future__ import annotations

import io
import itertools
import math
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from ..delivery import PLATFORMS, ExportPreset, get_preset, resolve_platform
from . import ffmpeg, qc

_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


@dataclass(frozen=True)
class MediaInfo:
    """Probe facts the editing operations branch on."""

    width: int
    height: int
    fps: float
    duration_s: float
    has_audio: bool


def _media_info(ffprobe_bin: str, path: Path) -> MediaInfo:
    try:
        info = ffmpeg.probe(ffprobe_bin, path)
    except OSError as exc:
        raise ffmpeg.FFmpegError(f"ffprobe unavailable: {exc}") from exc
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"input has no video stream: {path}")
    duration = float(video.get("duration") or (info.get("format") or {}).get("duration") or 0)
    return MediaInfo(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=ffmpeg._fps_from_rate(str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "")),
        duration_s=duration,
        has_audio=any(s.get("codec_type") == "audio" for s in info.get("streams", [])),
    )


def _require_filter(ffmpeg_bin: str, name: str) -> None:
    if not ffmpeg.has_filter(ffmpeg_bin, name):
        raise ffmpeg.FFmpegError(f"ffmpeg build lacks required filter: {name}")


def _default_ffmpeg(ffmpeg_bin: str | None) -> str:
    resolved = ffmpeg_bin or shutil.which("ffmpeg")
    if resolved is None:
        raise ffmpeg.FFmpegError("ffmpeg not found")
    return resolved


def _default_ffprobe(ffprobe_bin: str | None) -> str:
    resolved = ffprobe_bin or shutil.which("ffprobe")
    if resolved is None:
        raise ffmpeg.FFmpegError("ffprobe not found")
    return resolved


def _codec_args(dest: Path, has_audio: bool, video_codec: str, audio_codec: str, crf: int, preset: str) -> list[str]:
    args = ["-c:v", video_codec, *ffmpeg.encoder_args(video_codec, crf, preset), "-pix_fmt", "yuv420p"]
    if has_audio:
        args += ["-c:a", audio_codec, "-b:a", "192k"]
    if dest.suffix.lower() in {".mp4", ".mov", ".m4v"}:
        args += ["-movflags", "+faststart"]
    return args


def _encode(
    ffprobe_bin: str,
    args: list[str],
    sources: list[Path],
    dest: Path,
    overwrite: bool,
) -> dict[str, Any]:
    ffmpeg.guard_output(sources, dest, overwrite)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        ffmpeg.run(args)
    except (ffmpeg.FFmpegError, OSError):
        dest.unlink(missing_ok=True)  # never leave a partial encode looking finished
        raise
    return {"ok": True, "path": str(dest), "probe": ffmpeg.probe_summary(ffprobe_bin, dest)}


def _apply_video_filter(
    input_path: Path,
    output_path: Path,
    filter_expr: str,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    info = _media_info(fp, input_path)
    args = [ff, "-y", "-v", "error", "-i", str(input_path), "-vf", filter_expr, "-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0"]
    else:
        args += ["-an"]
    args += [*_codec_args(output_path, info.has_audio, video_codec, audio_codec, crf, preset), str(output_path)]
    return _encode(fp, args, [input_path], output_path, overwrite)


def cut_ranges(
    input_path: str | Path,
    ranges: Sequence[tuple[float, float]],
    output_path: str | Path,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Frame-accurate multi-range cut (re-encode), ranges in seconds, sorted, non-overlapping."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    kept = [(float(start), float(end)) for start, end in ranges]
    if not kept:
        raise ValueError("cut_ranges needs at least one range")
    previous_end = 0.0
    for start, end in kept:
        if start < 0 or end <= start:
            raise ValueError(f"invalid range ({start}, {end}): need 0 <= start < end")
        if start < previous_end:
            raise ValueError("ranges must be sorted and non-overlapping")
        if info.duration_s > 0 and end > info.duration_s + 0.05:
            raise ValueError(f"range ({start}, {end}) exceeds duration {info.duration_s:.3f}s")
        previous_end = end
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index, (start, end) in enumerate(kept):
        parts.append(f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[v{index}]")
        video_labels.append(f"[v{index}]")
        if info.has_audio:
            parts.append(f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{index}]")
            audio_labels.append(f"[a{index}]")
    if len(kept) == 1:
        parts.append("[v0]null[vout]")
        if info.has_audio:
            parts.append("[a0]anull[aout]")
    elif info.has_audio:
        parts.append(f"{''.join(video_labels)}concat=n={len(kept)}:v=1:a=0[vraw]")
        parts.append(f"{''.join(audio_labels)}concat=n={len(kept)}:v=0:a=1[araw]")
        parts.append("[vraw]null[vout]")
        parts.append("[araw]anull[aout]")
    else:
        parts.append(f"{''.join(video_labels)}concat=n={len(kept)}:v=1:a=0[vout]")
    args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(parts), "-map", "[vout]"]
    if info.has_audio:
        args += ["-map", "[aout]"]
    args += [*_codec_args(dest, info.has_audio, video_codec, audio_codec, crf, preset), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["ranges"] = kept
    return result


def concat_media(
    inputs: Sequence[str | Path],
    output_path: str | Path,
    *,
    transition: Literal["none", "fade"] = "none",
    transition_duration_s: float = 0.5,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Join clips, normalizing size/fps/audio; optional xfade/acrossfade transitions."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    sources = [Path(p) for p in inputs]
    dest = Path(output_path)
    if not sources:
        raise ValueError("concat_media needs at least one input")
    if transition not in ("none", "fade"):
        raise ValueError(f"unsupported transition: {transition!r}")
    if (width is None) != (height is None):
        raise ValueError("width and height must be given together")
    if width is not None and height is not None and (width <= 0 or height <= 0):
        raise ValueError("width and height must be positive")
    infos = [_media_info(fp, source) for source in sources]
    target_w = width if width is not None else infos[0].width
    target_h = height if height is not None else infos[0].height
    target_fps = fps if fps is not None else (infos[0].fps if infos[0].fps > 0 else 30.0)
    if target_fps <= 0:
        raise ValueError("fps must be positive")
    if transition == "fade":
        _require_filter(ff, "xfade")
        _require_filter(ff, "acrossfade")
        if len(sources) < 2:
            raise ValueError("fade transition needs at least two inputs")
        if transition_duration_s <= 0 or transition_duration_s >= min(info.duration_s for info in infos):
            raise ValueError("transition_duration_s must be positive and shorter than every clip")
    any_audio = any(info.has_audio for info in infos)
    all_audio = all(info.has_audio for info in infos)
    parts: list[str] = []
    for index, info in enumerate(infos):
        # xfade needs a known constant frame rate: setpts after fps would wipe
        # it (frame rate becomes 1/0), so fade inputs end with settb instead.
        tail = (
            f"fps={target_fps:g},settb=AVTB,format=yuv420p"
            if transition == "fade"
            else f"fps={target_fps:g},format=yuv420p,setpts=PTS-STARTPTS"
        )
        parts.append(
            f"[{index}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,{tail}[v{index}]"
        )
        if all_audio or (any_audio and info.has_audio):
            parts.append(
                f"[{index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{index}]"
            )
        elif any_audio:
            parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={info.duration_s:.6f}[a{index}]")
    if transition == "fade":
        current_v, current_a = "v0", "a0"
        elapsed = infos[0].duration_s
        for index in range(1, len(infos)):
            offset = elapsed - transition_duration_s
            video_out, audio_out = f"x{index}", f"ax{index}"
            parts.append(
                f"[{current_v}][v{index}]xfade=transition=fade:duration={transition_duration_s:.6f}:"
                f"offset={offset:.6f}[{video_out}]"
            )
            current_v = video_out
            if any_audio:
                parts.append(f"[{current_a}][a{index}]acrossfade=d={transition_duration_s:.6f}[{audio_out}]")
                current_a = audio_out
            elapsed += infos[index].duration_s - transition_duration_s
        video_label, audio_label = current_v, current_a
    elif len(infos) == 1:
        video_label, audio_label = "v0", "a0"
    else:
        video_labels = "".join(f"[v{i}]" for i in range(len(infos)))
        if any_audio:
            audio_labels = "".join(f"[a{i}]" for i in range(len(infos)))
            parts.append(f"{video_labels}concat=n={len(infos)}:v=1:a=0[cv]")
            parts.append(f"{audio_labels}concat=n={len(infos)}:v=0:a=1[ca]")
            video_label, audio_label = "cv", "ca"
        else:
            parts.append(f"{video_labels}concat=n={len(infos)}:v=1:a=0[cv]")
            video_label, audio_label = "cv", ""
    args = [ff, "-y", "-v", "error"]
    for source in sources:
        args += ["-i", str(source)]
    args += ["-filter_complex", ";".join(parts), "-map", f"[{video_label}]"]
    if any_audio:
        args += ["-map", f"[{audio_label}]"]
    args += [*_codec_args(dest, any_audio, video_codec, audio_codec, crf, preset), str(dest)]
    result = _encode(fp, args, sources, dest, overwrite)
    result["transition"] = transition
    return result


def cropdetect(
    input_path: str | Path,
    *,
    start_s: float = 0.0,
    duration_s: float = 1.0,
    black_threshold: int = 24,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Measure black letterbox/pillarbox bars; returns the crop rectangle that removes them."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    if start_s < 0 or duration_s <= 0:
        raise ValueError("start_s must be >= 0 and duration_s > 0")
    if not 0 <= black_threshold <= 255:
        raise ValueError("black_threshold must be within 0..255")
    _media_info(fp, Path(input_path))  # fail early on unreadable/no-video inputs
    out = ffmpeg.run(
        [
            ff,
            "-v",
            "info",
            "-ss",
            f"{start_s:.6f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration_s:.6f}",
            "-vf",
            f"cropdetect=limit={black_threshold / 255:.6f}:round=2:reset=0",
            "-f",
            "null",
            "-",
        ]
    )
    matches = _CROP_RE.findall(out.stderr.decode(errors="replace"))
    if not matches:
        raise ffmpeg.FFmpegError("cropdetect found no crop rectangle")
    width, height, x, y = (int(value) for value in matches[-1])
    return {
        "width": width,
        "height": height,
        "x": x,
        "y": y,
        "ffmpeg_crop": f"crop={width}:{height}:{x}:{y}",
    }


def deinterlace(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: Literal["frame", "field"] = "frame",
    parity: Literal["auto", "tff", "bff", "0", "1"] | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    **codec_kwargs: Any,
) -> dict[str, Any]:
    """Deinterlace with yadif (frame or field mode, optional parity)."""
    if mode not in ("frame", "field"):
        raise ValueError(f"unsupported deinterlace mode: {mode!r}")
    if parity is not None and parity not in ("auto", "tff", "bff", "0", "1"):
        raise ValueError(f"unsupported parity: {parity!r}")
    ff = _default_ffmpeg(ffmpeg_bin)
    _require_filter(ff, "yadif")
    parity_value = {"auto": -1, "tff": 0, "bff": 1, "0": 0, "1": 1}.get(parity or "auto", -1)
    field = 1 if mode == "field" else 0
    return _apply_video_filter(
        Path(input_path),
        Path(output_path),
        f"yadif=mode={field}:parity={parity_value}:deint=1",
        ffmpeg_bin=ff,
        ffprobe_bin=ffprobe_bin,
        overwrite=overwrite,
        **codec_kwargs,
    )


def denoise_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    strength: Literal["low", "medium", "high"] = "medium",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    **codec_kwargs: Any,
) -> dict[str, Any]:
    """Reduce video noise/grain with hqdn3d at a named strength."""
    presets = {"low": "hqdn3d=1:1:2:2", "medium": "hqdn3d=2:2:4:4", "high": "hqdn3d=4:4:8:8"}
    if strength not in presets:
        raise ValueError(f"unsupported denoise strength: {strength!r}")
    ff = _default_ffmpeg(ffmpeg_bin)
    _require_filter(ff, "hqdn3d")
    return _apply_video_filter(
        Path(input_path),
        Path(output_path),
        presets[strength],
        ffmpeg_bin=ff,
        ffprobe_bin=ffprobe_bin,
        overwrite=overwrite,
        **codec_kwargs,
    )


def redact_rect(
    input_path: str | Path,
    output_path: str | Path,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    mode: Literal["blur", "pixelate", "delogo"] = "blur",
    pixel_size: int = 8,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    **codec_kwargs: Any,
) -> dict[str, Any]:
    """Blur, pixelate, or interpolate away an exact pixel rectangle for the whole clip."""
    if mode not in ("blur", "pixelate", "delogo"):
        raise ValueError(f"unsupported redact mode: {mode!r}")
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("redact rectangle needs x, y >= 0 and positive width/height")
    if pixel_size <= 0:
        raise ValueError("pixel_size must be positive")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    info = _media_info(fp, Path(input_path))
    if x + width > info.width or y + height > info.height:
        raise ValueError(f"redact rectangle exceeds frame {info.width}x{info.height}")
    if mode == "delogo":
        filter_expr = f"delogo=x={x}:y={y}:w={width}:h={height}"
    elif mode == "blur":
        filter_expr = (
            f"[0:v]split=2[base][src];[src]crop={width}:{height}:{x}:{y},gblur=sigma=5[red];"
            f"[base][red]overlay={x}:{y}[vout]"
        )
    else:
        small_w = max(1, round(width / pixel_size))
        small_h = max(1, round(height / pixel_size))
        filter_expr = (
            f"[0:v]split=2[base][src];[src]crop={width}:{height}:{x}:{y},"
            f"scale={small_w}:{small_h}:flags=neighbor,scale={width}:{height}:flags=neighbor[red];"
            f"[base][red]overlay={x}:{y}[vout]"
        )
    if mode == "delogo":
        return _apply_video_filter(
            Path(input_path),
            Path(output_path),
            filter_expr,
            ffmpeg_bin=ff,
            ffprobe_bin=fp,
            overwrite=overwrite,
            **codec_kwargs,
        )
    src = Path(input_path)
    dest = Path(output_path)
    args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", filter_expr, "-map", "[vout]"]
    video_codec = str(codec_kwargs.get("video_codec", "libx264"))
    crf = int(codec_kwargs.get("crf", 18))
    preset = str(codec_kwargs.get("preset", "veryfast"))
    if info.has_audio:
        audio_codec = str(codec_kwargs.get("audio_codec", "aac"))
        args += ["-map", "0:a:0", *_codec_args(dest, True, video_codec, audio_codec, crf, preset)]
    else:
        args += ["-an", *_codec_args(dest, False, video_codec, "aac", crf, preset)]
    args += [str(dest)]
    return _encode(fp, args, [src], dest, overwrite)


def straighten(
    input_path: str | Path,
    output_path: str | Path,
    degrees: float,
    *,
    fit: Literal["crop", "pad"] = "crop",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    **codec_kwargs: Any,
) -> dict[str, Any]:
    """Rotate by an arbitrary angle for horizon correction (crop to frame, or pad)."""
    if fit not in ("crop", "pad"):
        raise ValueError(f"unsupported straighten fit: {fit!r}")
    if degrees == 0 or abs(degrees) > 45:
        raise ValueError("degrees must be non-zero and within ±45")
    ff = _default_ffmpeg(ffmpeg_bin)
    _require_filter(ff, "rotate")
    angle = math.radians(degrees)
    expr = f"rotate={angle:.6f}:ow=iw:oh=ih:c=black" if fit == "crop" else f"rotate={angle:.6f}:c=black"
    return _apply_video_filter(
        Path(input_path),
        Path(output_path),
        expr,
        ffmpeg_bin=ff,
        ffprobe_bin=ffprobe_bin,
        overwrite=overwrite,
        **codec_kwargs,
    )


def reverse_media(
    input_path: str | Path,
    output_path: str | Path,
    *,
    audio: bool = True,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    **codec_kwargs: Any,
) -> dict[str, Any]:
    """Reverse playback (video, and audio unless ``audio=False``)."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", "reverse", "-map", "0:v:0"]
    include_audio = info.has_audio and audio
    if include_audio:
        args += ["-map", "0:a:0", "-af", "areverse"]
    else:
        args += ["-an"]
    args += [
        *_codec_args(
            dest,
            include_audio,
            codec_kwargs.get("video_codec", "libx264"),
            codec_kwargs.get("audio_codec", "aac"),
            codec_kwargs.get("crf", 18),
            codec_kwargs.get("preset", "veryfast"),
        ),
        str(dest),
    ]
    return _encode(fp, args, [src], dest, overwrite)


def pad_timeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    start_s: float = 0.0,
    end_s: float = 0.0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Add black/silent padding at the start and/or end of the timeline."""
    if start_s < 0 or end_s < 0 or (start_s == 0 and end_s == 0):
        raise ValueError("pad_timeline needs a positive start_s and/or end_s")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    fps = info.fps if info.fps > 0 else 30.0
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    if start_s > 0:
        parts.append(f"color=c=black:s={info.width}x{info.height}:r={fps:g}:d={start_s:.6f}[padstartv]")
        video_labels.append("[padstartv]")
        if info.has_audio:
            parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={start_s:.6f}[padstarta]")
            audio_labels.append("[padstarta]")
    parts.append("[0:v]setpts=PTS-STARTPTS[mainv]")
    video_labels.append("[mainv]")
    if info.has_audio:
        parts.append("[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[maina]")
        audio_labels.append("[maina]")
    if end_s > 0:
        parts.append(f"color=c=black:s={info.width}x{info.height}:r={fps:g}:d={end_s:.6f}[padendv]")
        video_labels.append("[padendv]")
        if info.has_audio:
            parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={end_s:.6f}[padenda]")
            audio_labels.append("[padenda]")
    if info.has_audio:
        parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")
        parts.append(f"{''.join(audio_labels)}concat=n={len(audio_labels)}:v=0:a=1[aout]")
    else:
        parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")
    args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(parts), "-map", "[vout]"]
    if info.has_audio:
        args += ["-map", "[aout]"]
    args += [*_codec_args(dest, info.has_audio, video_codec, audio_codec, crf, preset), str(dest)]
    return _encode(fp, args, [src], dest, overwrite)


def freeze_frame(
    input_path: str | Path,
    output_path: str | Path,
    *,
    at_s: float = 0.0,
    hold_s: float = 1.0,
    mode: Literal["insert", "extend"] = "insert",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    video_codec: str = "libx264",
    audio_codec: str = "aac",
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Hold one frame for ``hold_s`` seconds, inserted at ``at_s`` or extending the last frame."""
    if mode not in ("insert", "extend"):
        raise ValueError(f"unsupported freeze mode: {mode!r}")
    if at_s < 0 or hold_s <= 0:
        raise ValueError("at_s must be >= 0 and hold_s > 0")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    if info.fps <= 0:
        raise ValueError("cannot freeze a frame without a measurable frame rate")
    _require_filter(ff, "tpad")
    if mode == "extend":
        args = [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            f"tpad=stop_mode=clone:stop_duration={hold_s:.6f},setpts=PTS-STARTPTS",
            "-map",
            "0:v:0",
        ]
        if info.has_audio:
            args += ["-map", "0:a:0", "-af", f"apad=whole_dur={info.duration_s + hold_s:.6f}"]
        else:
            args += ["-an"]
        args += [*_codec_args(dest, info.has_audio, video_codec, audio_codec, crf, preset), str(dest)]
        return _encode(fp, args, [src], dest, overwrite)

    total_frames = int(info.duration_s * info.fps)
    frame_index = round(at_s * info.fps)
    if frame_index < 0 or frame_index >= total_frames - 1:
        raise ValueError("insert freeze needs at_s before the final frame; use mode='extend' at the end")
    frame_time = frame_index / info.fps
    next_time = (frame_index + 1) / info.fps
    hold_frames = max(1, round(hold_s * info.fps))
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    if frame_index > 0:
        parts.append(f"[0:v]trim=start=0:end={frame_time:.6f},setpts=PTS-STARTPTS[beforev]")
        video_labels.append("[beforev]")
        if info.has_audio:
            parts.append(f"[0:a]atrim=start=0:end={frame_time:.6f},asetpts=PTS-STARTPTS[beforea]")
            audio_labels.append("[beforea]")
    parts.append(
        f"[0:v]trim=start={frame_time:.6f}:end={next_time:.6f},setpts=PTS-STARTPTS,"
        f"loop=loop=-1:size=1,trim=end_frame={hold_frames},setpts=PTS-STARTPTS[frozenv]"
    )
    video_labels.append("[frozenv]")
    parts.append(f"[0:v]trim=start={next_time:.6f},setpts=PTS-STARTPTS[afterv]")
    video_labels.append("[afterv]")
    if info.has_audio:
        parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={hold_s:.6f}[silencea]")
        audio_labels.append("[silencea]")
        parts.append(f"[0:a]atrim=start={next_time:.6f},asetpts=PTS-STARTPTS[aftera]")
        audio_labels.append("[aftera]")
    if info.has_audio:
        parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")
        parts.append(f"{''.join(audio_labels)}concat=n={len(audio_labels)}:v=0:a=1[aout]")
    else:
        parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")
    args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(parts), "-map", "[vout]"]
    if info.has_audio:
        args += ["-map", "[aout]"]
    args += [*_codec_args(dest, info.has_audio, video_codec, audio_codec, crf, preset), str(dest)]
    return _encode(fp, args, [src], dest, overwrite)


# -------------------------------------------------------------------------------------- delivery exports


def _fit_expr(target_w: int | None, target_h: int | None, target_fps: float | None, fit: str) -> str | None:
    parts: list[str] = []
    if target_w is not None and target_h is not None:
        if fit == "pad":
            parts.append(
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
            )
        elif fit == "crop":
            parts.append(
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1"
            )
        else:  # stretch
            parts.append(f"scale={target_w}:{target_h},setsar=1")
    if target_fps is not None:
        parts.append(f"fps={target_fps:g}")
    return ",".join(parts) if parts else None


def export_preset(
    input_path: str | Path,
    output_path: str | Path,
    preset: str,
    *,
    fit: Literal["pad", "crop", "stretch"] = "pad",
    normalize: bool = True,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Encode a delivery preset (platform frame/codecs), optionally loudness-normalized to its platform target."""
    if fit not in ("pad", "crop", "stretch"):
        raise ValueError(f"unsupported fit: {fit!r}")
    chosen: ExportPreset = get_preset(preset)
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    if chosen.copy_stream:
        result = _encode(
            fp, [ff, "-y", "-v", "error", "-i", str(src), "-map", "0", "-c", "copy", str(dest)], [src], dest, overwrite
        )
        return {**result, "preset": chosen.name, "fit": fit, "normalized": False}
    platform = PLATFORMS[chosen.platform] if chosen.platform is not None else None
    do_normalize = bool(normalize and info.has_audio and platform is not None and platform.target_lufs is not None)
    fit_expr = _fit_expr(chosen.width, chosen.height, chosen.fps, fit)
    if do_normalize:
        assert platform is not None
        assert platform.target_lufs is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, wav_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.stem}-", suffix=".wav")
        os.close(fd)
        wav = Path(wav_name)
        wav.unlink()
        try:
            ffmpeg.write_wav(ff, wav, ffmpeg.decode_audio(ff, src))
            measured = ffmpeg.measure_loudness(ff, wav, platform.target_lufs)
            if measured is not None:
                audio_chain = (
                    f"loudnorm=I={platform.target_lufs:g}:TP={platform.true_peak_db:g}:LRA=11:"
                    f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                    f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                    f"offset={measured['target_offset']}:linear=true,aresample=48000,asetpts=PTS-STARTPTS"
                )
            else:
                audio_chain = "asetpts=PTS-STARTPTS"
            video_chain = f"[0:v]{fit_expr + ',' if fit_expr else ''}setpts=PTS-STARTPTS[vout]"
            graph = f"{video_chain};[0:a]{audio_chain}[aout]"
            args = [
                ff,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-filter_complex",
                graph,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                *chosen.video_args,
                *chosen.audio_args,
                str(dest),
            ]
            result = _encode(fp, args, [src], dest, overwrite)
        finally:
            wav.unlink(missing_ok=True)
        return {**result, "preset": chosen.name, "fit": fit, "normalized": True}
    args = [ff, "-y", "-v", "error", "-i", str(src)]
    if fit_expr:
        args += ["-vf", fit_expr]
    args += ["-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0", *chosen.video_args, *chosen.audio_args]
    else:
        args += ["-an", *chosen.video_args]
    args += [str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    return {**result, "preset": chosen.name, "fit": fit, "normalized": False}


def make_proxy(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int | None = None,
    scale: float | None = None,
    quality: int = 30,
    fps: float | None = None,
    no_audio: bool = False,
    gop: int | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Small low-bitrate proxy for analysis/preview, optionally resized or fps-capped.

    ``gop`` sets the keyframe interval: ``1`` makes an all-intra, fast-seeking
    copy (openfilm's seekable copies) at the cost of size; ``None`` keeps
    libx264's default.
    """
    if width is not None and scale is not None:
        raise ValueError("pass only one of width and scale")
    if width is not None and width <= 0:
        raise ValueError("width must be positive")
    if scale is not None and not 0 < scale <= 4:
        raise ValueError("scale must be within (0, 4]")
    if not 0 <= quality <= 51:
        raise ValueError("quality (CRF) must be within 0..51")
    if fps is not None and fps <= 0:
        raise ValueError("fps must be positive")
    if gop is not None and gop < 1:
        raise ValueError("gop must be at least 1")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    parts: list[str] = []
    if width is not None:
        parts.append(f"scale={width}:-2")
    elif scale is not None:
        # Even dimensions (yuv420p): trunc to a multiple of two after scaling.
        parts.append(f"scale='trunc(iw*{scale:g}/2)*2':'trunc(ih*{scale:g}/2)*2'")
    if fps is not None:
        parts.append(f"fps={fps:g}")
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", ",".join(parts) if parts else "null", "-map", "0:v:0"]
    if info.has_audio and not no_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    else:
        args += ["-an"]
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality), "-pix_fmt", "yuv420p"]
    if gop is not None:
        args += ["-g", str(gop), "-keyint_min", str(gop)]
    args += [str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["quality"] = quality
    return result


def _check_row(name: str, status: str, detail: str, fix: str | None = None, basis: str | None = None) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, "fix": fix, "basis": basis}


def delivery_check(
    input_path: str | Path,
    platform: str,
    *,
    max_duration_s: float | None = None,
    max_mb: float | None = None,
    content: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Measure a finished file against a platform spec (encoding facts fail; upload limits only warn)."""
    canonical = resolve_platform(platform)
    spec = PLATFORMS[canonical]
    if max_duration_s is not None and max_duration_s <= 0:
        raise ValueError("max_duration_s must be positive")
    if max_mb is not None and max_mb <= 0:
        raise ValueError("max_mb must be positive")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    path = Path(input_path)
    info = ffmpeg.probe(fp, path)
    summary = ffmpeg.probe_summary(fp, path)
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    duration = float((info.get("format") or {}).get("duration") or (video or {}).get("duration") or 0)
    size = path.stat().st_size if path.exists() else 0
    rows: list[dict[str, Any]] = []
    if spec.width is not None:
        rows.append(
            _check_row(
                "video_stream",
                "pass" if video is not None else "fail",
                "video stream present" if video is not None else "no video stream",
                None if video is not None else "deliver a file with a picture",
            )
        )
    else:
        rows.append(_check_row("video_stream", "pass", "audio destination; video is optional"))
    if max_duration_s is not None:
        ok = duration <= max_duration_s
        rows.append(
            _check_row(
                "duration",
                "pass" if ok else "fail",
                f"{duration:.2f}s vs your {max_duration_s:g}s limit",
                None if ok else "trim to your length limit",
                "caller",
            )
        )
    elif spec.max_duration_s is not None:
        ok = duration <= spec.max_duration_s
        rows.append(
            _check_row(
                "duration",
                "pass" if ok else "warn",
                f"{duration:.2f}s vs {spec.title} limit {spec.max_duration_s:g}s",
                None if ok else "check the current upload limit before posting",
                "guidance",
            )
        )
    else:
        rows.append(_check_row("duration", "pass", "no duration limit"))
    max_bytes_caller = int(max_mb * 1024 * 1024) if max_mb is not None else None
    if max_bytes_caller is not None:
        ok = size <= max_bytes_caller
        rows.append(
            _check_row(
                "file_size",
                "pass" if ok else "fail",
                f"{size} bytes vs your {max_mb:g} MiB limit",
                None if ok else "re-export at a lower bitrate",
                "caller",
            )
        )
    elif spec.max_bytes is not None:
        ok = size <= spec.max_bytes
        rows.append(
            _check_row(
                "file_size",
                "pass" if ok else "warn",
                f"{size} bytes vs {spec.title} limit {spec.max_bytes}",
                None if ok else "check the current upload limit before posting",
                "guidance",
            )
        )
    else:
        rows.append(_check_row("file_size", "pass", "no size limit"))
    if video is not None and spec.aspects:
        width_v, height_v = int(video["width"]), int(video["height"])
        ratio = width_v / height_v if height_v else 0.0
        allowed = [w / h for w, h in spec.aspects]
        ok = any(abs(ratio - a) / a <= 0.02 for a in allowed)
        rows.append(
            _check_row(
                "aspect",
                "pass" if ok else "fail",
                f"{width_v}x{height_v} ratio {ratio:.3f}",
                None if ok else "reframe to an allowed aspect",
            )
        )
    if video is not None and spec.min_height:
        ok = int(video["height"]) >= spec.min_height
        rows.append(
            _check_row(
                "min_height",
                "pass" if ok else "fail",
                f"height {video['height']} vs min {spec.min_height}",
                None if ok else "deliver at the platform frame size",
            )
        )
    if video is not None and spec.fps_max is not None:
        rate = ffmpeg._fps_from_rate(str(video.get("avg_frame_rate") or video.get("r_frame_rate") or ""))
        ok = 0 < rate <= spec.fps_max
        rows.append(
            _check_row(
                "frame_rate",
                "pass" if ok else "fail",
                f"fps {rate:g} vs max {spec.fps_max:g}",
                None if ok else "conform to a constant frame rate",
            )
        )
    if video is not None and spec.codecs:
        codec = str(video.get("codec_name") or "")
        ok = codec in spec.codecs
        rows.append(
            _check_row(
                "video_codec",
                "pass" if ok else "fail",
                f"codec {codec}",
                None if ok else f"use one of {', '.join(spec.codecs)}",
            )
        )
    if video is not None and spec.sdr_only:
        transfer = str(video.get("color_transfer") or "")
        hdr = transfer in {"smpte2084", "arib-std-b67"}
        rows.append(
            _check_row(
                "hdr",
                "fail" if hdr else "pass",
                "HDR transfer detected" if hdr else "SDR",
                "tone-map to SDR BT.709 for this destination" if hdr else None,
            )
        )
    if spec.target_lufs is not None:
        if audio is None:
            rows.append(_check_row("loudness", "fail", "no audio stream", "add a soundtrack"))
            rows.append(_check_row("true_peak", "fail", "no audio stream", "add a soundtrack"))
        else:
            loud = qc.loudness(ff, path)
            lufs, peak = loud["integrated_lufs"], loud["true_peak_dbtp"]
            if lufs is None:
                rows.append(
                    _check_row("loudness", "fail", "could not measure loudness (silence?)", "raise the programme level")
                )
            else:
                ok = abs(lufs - spec.target_lufs) <= spec.lufs_tolerance
                rows.append(
                    _check_row(
                        "loudness",
                        "pass" if ok else "fail",
                        f"{lufs:.1f} LUFS vs target {spec.target_lufs:g} ±{spec.lufs_tolerance:g}",
                        None if ok else "normalize loudness to the platform target",
                    )
                )
            peak_ok = peak is None or peak <= spec.true_peak_db + 0.1
            rows.append(
                _check_row(
                    "true_peak",
                    "pass" if peak_ok else "fail",
                    f"true peak {peak} dBTP vs ceiling {spec.true_peak_db:g}",
                    None if peak_ok else "limit true peak before delivery",
                )
            )
    if content:
        found = qc.black_and_freeze(ff, path)
        rows.append(
            _check_row(
                "black_frames",
                "pass" if not found["black_starts"] else "fail",
                f"{len(found['black_starts'])} black spans",
                None if not found["black_starts"] else "remove black spans",
            )
        )
        rows.append(
            _check_row(
                "freeze_frames",
                "pass" if not found["freeze_starts"] else "fail",
                f"{len(found['freeze_starts'])} freeze spans",
                None if not found["freeze_starts"] else "remove frozen spans",
            )
        )
    passed = all(row["status"] != "fail" for row in rows)
    return {
        "ok": passed,
        "pass": passed,
        "platform": canonical,
        "rows": rows,
        "probe": summary,
        "duration_s": round(duration, 3),
    }


# -------------------------------------------------------------------------------------- generators


def _even(value: float) -> int:
    """Nearest even integer >= 2 (yuv420p-safe)."""
    rounded = round(value)
    if rounded % 2:
        rounded += 1
    return max(2, rounded)


def _parse_hex_color(value: str) -> str:
    """'0xRRGGBB' / '#RRGGBB' / 'RRGGBB' -> '0xRRGGBB' (ffmpeg colour syntax)."""
    text = value.strip().lower().removeprefix("0x").removeprefix("#")
    if len(text) not in (6, 8) or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"invalid colour {value!r}: use 0xRRGGBB")
    return f"0x{text}"


def make_background(
    output_path: str | Path,
    *,
    duration_s: float,
    width: int,
    height: int,
    fps: float = 30.0,
    color: str | None = None,
    gradient: tuple[str, str] | None = None,
    angle_deg: float = 0.0,
    transparent: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a silent background clip: solid colour, two-colour gradient, or a transparent canvas."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if transparent and (color is not None or gradient is not None):
        raise ValueError("pass transparent=True alone, not with color or gradient")
    if color is not None and gradient is not None:
        raise ValueError("pass color or gradient, not both")
    if not transparent and color is None and gradient is None:
        raise ValueError("pass color, gradient or transparent")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    dest = Path(output_path)
    w, h, frames = _even(width), _even(height), max(1, round(duration_s * fps))
    source = f"color=c=black@0.0:s={w}x{h}:r={fps:g}:d={duration_s:.6f},format=rgba"
    if transparent:
        # Alpha line: ProRes 4444 in .mov (the editing-master default), VP9
        # with alpha elsewhere (webm/mkv).
        if dest.suffix.lower() == ".mov":
            codec_args = ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"]
        else:
            codec_args = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "20"]
        args = [ff, "-y", "-v", "error", "-f", "lavfi", "-i", source, *codec_args, "-an", str(dest)]
    elif gradient is not None:
        _require_filter(ff, "gradients")
        c0, c1 = _parse_hex_color(gradient[0]), _parse_hex_color(gradient[1])
        graph = _gradient_source(w, h, fps, c0, c1, angle_deg)
        args = [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{graph},format=yuv420p,trim=duration={duration_s:.6f}",
            "-r",
            f"{fps:g}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-an",
            str(dest),
        ]
    else:
        assert color is not None
        c = _parse_hex_color(color)
        args = [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={c}:s={w}x{h}:r={fps:g}:d={duration_s:.6f}",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dest),
        ]
    return _encode(fp, args, [], dest, overwrite)


def _gradient_source(w: int, h: int, fps: float, c0: str, c1: str, angle_deg: float) -> str:
    """A static `gradients` source covering the frame at any angle (seeded, no rotation)."""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    side = _even(2 * math.ceil((math.hypot(w, h) + 4) / 2))
    half = (w * abs(cos_a) + h * abs(sin_a)) / 2
    mid = side / 2
    x0, y0 = round(mid - half * cos_a), round(mid - half * sin_a)
    x1, y1 = round(mid + half * cos_a), round(mid + half * sin_a)
    # gradients defaults to a random seed and a slow rotation per frame; pin
    # both so the background is deterministic and truly static.
    return (
        f"gradients=s={side}x{side}:r={fps:g}:c0={c0}:c1={c1}:x0={x0}:y0={y0}:x1={x1}:y1={y1}"
        f":seed=0:speed=1e-05,crop={w}:{h}:{(side - w) // 2}:{(side - h) // 2}"
    )


def still_to_clip(
    image_path: str | Path,
    output_path: str | Path,
    *,
    duration_s: float,
    width: int | None = None,
    height: int | None = None,
    fps: float = 30.0,
    zoom: Literal["in", "out"] | None = None,
    zoom_amount: float = 1.3,
    pan: Literal["left", "right", "up", "down"] | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Turn a still image into a silent constant-frame-rate clip (optional Ken Burns zoom/pan)."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if (width is None) != (height is None):
        raise ValueError("width and height must be given together")
    if width is not None and (width < 2 or height is None or height < 2):
        raise ValueError("width and height must be at least 2")
    if zoom is not None and zoom not in ("in", "out"):
        raise ValueError(f"unsupported zoom: {zoom!r}")
    if zoom_amount <= 1.0:
        raise ValueError("zoom_amount must be > 1.0")
    if pan is not None and zoom is None:
        raise ValueError("pan needs zoom (it drifts the window the zoom exposes)")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(image_path), Path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"image not found: {src}")
    width_img, height_img = Image.open(src).size
    target_w = width if width is not None else _even(width_img)
    target_h = height if height is not None else _even(height_img)
    frames = max(1, round(duration_s * fps))
    scale = f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h}"
    if zoom is not None:
        # zoompan renders at the output size; "z" ramps linearly across frames.
        step = (zoom_amount - 1) / frames
        z_expr = f"1+{step:.8f}*on" if zoom == "in" else f"{zoom_amount}-{step:.8f}*on"
        if pan is None:
            x_expr, y_expr = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        else:
            x_expr, y_expr = {
                "left": ("(iw-iw/zoom)*(1-on/{frames})", "ih/2-(ih/zoom/2)"),
                "right": ("(iw-iw/zoom)*on/{frames}", "ih/2-(ih/zoom/2)"),
                "up": ("iw/2-(iw/zoom/2)", "(ih-ih/zoom)*(1-on/{frames})"),
                "down": ("iw/2-(iw/zoom/2)", "(ih-ih/zoom)*on/{frames}"),
            }[pan]
            x_expr, y_expr = x_expr.format(frames=frames), y_expr.format(frames=frames)
        filter_expr = (
            f"{scale},zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={target_w}x{target_h}:fps={fps:g},setsar=1"
        )
    else:
        filter_expr = f"{scale},setsar=1"
    args = [
        ff,
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        f"{fps:g}",
        "-i",
        str(src),
        "-vf",
        filter_expr,
        "-frames:v",
        str(frames),
        "-r",
        f"{fps:g}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dest),
    ]
    return _encode(fp, args, [src], dest, overwrite)


def sequence_to_video(
    frames_dir: str | Path,
    pattern: str,
    output_path: str | Path,
    *,
    fps: float = 30.0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Turn a numbered image sequence or glob into a video (natural name order)."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not pattern:
        raise ValueError("pattern must not be empty")
    if "/" in pattern or "\\" in pattern or ".." in pattern:
        raise ValueError("pattern matches file names inside the frames directory, not paths")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    directory, dest = Path(frames_dir), Path(output_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"frames directory not found: {directory}")
    if "%" in pattern:
        # printf-style: resolve the first frame so a typo fails here, not inside ffmpeg.
        first = directory / (pattern % 1)
        if not first.is_file():
            raise FileNotFoundError(f"first frame not found: {first}")
        input_args = ["-start_number", "1", "-framerate", f"{fps:g}", "-i", str(directory / pattern)]
    else:
        matched = sorted(
            directory.glob(pattern),
            key=lambda p: [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", p.name)],
        )
        if not matched:
            raise FileNotFoundError(f"no files match {pattern!r} in {directory}")
        listing = dest.with_suffix(".frames.txt")
        # Images carry no duration metadata: the concat demuxer needs an
        # explicit per-file duration (and the last file repeated) or it drops
        # frames. One frame per image at the requested rate.
        frame_s = 1 / fps
        entries = "".join(f"file '{(directory / p.name).resolve()}'\nduration {frame_s:.6f}\n" for p in matched)
        listing.write_text(entries + f"file '{(directory / matched[-1].name).resolve()}'\n", encoding="utf-8")
        input_args = ["-f", "concat", "-safe", "0", "-i", str(listing)]
    args = [
        ff,
        "-y",
        "-v",
        "error",
        *input_args,
        # Odd frame sizes are common in PNG sequences; yuv420p needs even.
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(dest),
    ]
    try:
        return _encode(fp, args, [], dest, overwrite)
    finally:
        if "%" not in pattern:
            listing.unlink(missing_ok=True)


_CHAPTER_CONTAINERS = {".mp4", ".m4v", ".m4a", ".mov", ".mkv", ".mka", ".webm"}
_TAG_KEYS = ("title", "artist", "album", "comment", "date", "genre")


def parse_chapters(text: str) -> list[tuple[float, str]]:
    """Parse `TIME TITLE` lines (H:MM:SS.mmm / MM:SS / seconds); sorted, duplicates rejected."""
    chapters: list[tuple[float, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        time_token, _, title = stripped.partition(" ")
        title = title.strip()
        if not title:
            raise ValueError(f"chapter line {number}: missing title: {line!r}")
        if ":" in time_token:
            pieces = time_token.split(":")
            if len(pieces) > 3 or any(not p.replace(".", "", 1).isdigit() for p in pieces):
                raise ValueError(f"chapter line {number}: bad time {time_token!r}")
            seconds = 0.0
            for piece in pieces:
                seconds = seconds * 60 + float(piece)
        else:
            try:
                seconds = float(time_token)
            except ValueError as exc:
                raise ValueError(f"chapter line {number}: bad time {time_token!r}") from exc
        chapters.append((seconds, title))
    chapters.sort()
    for (prev, _), (this, _) in itertools.pairwise(chapters):
        if this - prev < 1.0:
            raise ValueError("chapters must be at least 1 s apart")
    return chapters


def write_metadata(
    input_path: str | Path,
    output_path: str | Path,
    *,
    chapters: list[tuple[float, str]] | None = None,
    tags: dict[str, str] | None = None,
    clear_chapters: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write container chapters and title/artist/... tags, copying every stream bit for bit."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    if (chapters or clear_chapters) and dest.suffix.lower() not in _CHAPTER_CONTAINERS:
        raise ValueError(f"container {dest.suffix} cannot hold chapters; use one of {sorted(_CHAPTER_CONTAINERS)}")
    bad_keys = sorted(set(tags or {}) - set(_TAG_KEYS))
    if bad_keys:
        raise ValueError(f"unsupported tag keys: {bad_keys}; use {list(_TAG_KEYS)}")
    duration = _media_info(fp, src).duration_s
    meta_file: Path | None = None
    # Inputs first, then every output option: -map between two -i flags would
    # be read as an input option of the next input.
    inputs = ["-i", str(src)]
    output_args = ["-map", "0"]
    if chapters or clear_chapters:
        if chapters:
            meta_lines = [";FFmetadata"]  # exact header the ffmetadata demuxer requires
            # Chapter n ends where n+1 starts; the last ends at the file duration.
            for index, (start, title) in enumerate(chapters):
                chapter_end = chapters[index + 1][0] if index + 1 < len(chapters) else duration
                meta_lines += [
                    "[CHAPTER]",
                    "TIMEBASE=1/1000",
                    f"START={round(start * 1000)}",
                    f"END={round(chapter_end * 1000)}",
                    f"title={title}",
                ]
            fd, meta_name = tempfile.mkstemp(dir=src.parent, prefix=f".{src.stem}-", suffix=".ffmeta")
            os.close(fd)
            meta_file = Path(meta_name)
            meta_file.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
            # The .ffmeta extension is not auto-detected: name the demuxer.
            inputs += ["-f", "ffmetadata", "-i", str(meta_file)]
            output_args += ["-map_metadata", "1", "-map_chapters", "1"]
        else:
            output_args += ["-map_chapters", "-1"]
    for key, value in (tags or {}).items():
        output_args += ["-metadata", f"{key}={value}"]
    args = [ff, "-y", "-v", "error", *inputs, *output_args, "-c", "copy", "-movflags", "+faststart", str(dest)]
    try:
        result = _encode(fp, args, [src], dest, overwrite)
    finally:
        if meta_file is not None:
            meta_file.unlink(missing_ok=True)
    result["chapters_written"] = len(chapters or [])
    return result


# -------------------------------------------------------------------------------------- colour


def _color_tag_args(pix_fmt: str = "yuv420p") -> list[str]:
    """BT.709 output tags so players do not guess the matrix after a conversion."""
    return [
        "-pix_fmt",
        pix_fmt,
        # Explicit limited range: otherwise a full-range (yuvj) input's tag is
        # inherited and legal 16..235 values are read back as full range.
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]


def tone_map_to_sdr(
    input_path: str | Path,
    output_path: str | Path,
    *,
    peak_nits: float = 100.0,
    algorithm: Literal["hable", "mobius", "reinhard"] = "hable",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """HDR10/HLG/Dolby Vision → SDR BT.709 tone mapping (zscale + tonemap).

    HDR is detected from the source transfer tag (PQ or HLG). An SDR source
    is not an error: the picture is left as it is and only re-tagged BT.709
    (``hdr_detected`` is False in the result). The output is explicitly
    tagged BT.709 either way.
    """
    if algorithm not in ("hable", "mobius", "reinhard"):
        raise ValueError(f"unsupported tone-map algorithm: {algorithm!r}")
    if peak_nits <= 0:
        raise ValueError("peak_nits must be positive")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    raw_info = ffmpeg.probe(fp, src)
    video: dict[str, Any] = next((s for s in raw_info.get("streams", []) if s.get("codec_type") == "video"), {})
    hdr = str(video.get("color_transfer") or "") in {"smpte2084", "arib-std-b67"}
    if hdr:
        for needed in ("zscale", "tonemap"):
            _require_filter(ff, needed)
        chain = (
            f"zscale=t=linear:npl={peak_nits:g},format=gbrpf32le,"
            f"zscale=p=bt709,tonemap=tonemap={algorithm}:desat=0,"
            "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
        )
    else:
        chain = "format=yuv420p"  # already SDR: only the tag rewrite below applies
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", chain, "-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, preset), *_color_tag_args(), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["algorithm"] = algorithm
    result["hdr_detected"] = hdr
    return result


def legalize_range(
    input_path: str | Path,
    output_path: str | Path,
    *,
    standard: Literal["bt709", "ebu-r103"] = "bt709",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Clamp to broadcast-legal levels after 4:2:0 conversion (BT.709 or EBU R103).

    Both first honour the source range (``in_range=auto``: a full-range source
    is scaled to limited, never merely clipped). ``bt709`` then clamps luma to
    [16, 235] and chroma to [16, 240]; ``ebu-r103`` additionally clamps in RGB
    space, because R103 defines legality on RGB (0..255) after the matrix.
    The written file is measured afterwards and its levels reported - a lossy
    encode can ring a few samples around a clamped edge back out.
    """
    if standard not in ("bt709", "ebu-r103"):
        raise ValueError(f"unsupported standard: {standard!r}")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    chain = "scale=in_range=auto:out_range=tv"
    if standard == "ebu-r103":
        chain += ",format=rgb24,limiter=min=0:max=255,format=yuv420p"
    else:
        chain += ",lutyuv=y=clip(val\\,16\\,235):u=clip(val\\,16\\,240):v=clip(val\\,16\\,240)"
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", chain, "-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, preset), *_color_tag_args(), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["levels"] = measure_levels(dest, ffmpeg_bin=ff, ffprobe_bin=fp)
    result["standard"] = standard
    return result


def measure_levels(
    input_path: str | Path, *, ffmpeg_bin: str | None = None, ffprobe_bin: str | None = None
) -> dict[str, Any]:
    """Min/max luma and chroma of a file (YUV limited-range scale) and how many samples are illegal."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    _media_info(fp, Path(input_path))  # fail early on unreadable/no-video inputs
    out = ffmpeg.run(
        [
            ff,
            "-v",
            "info",
            "-i",
            str(input_path),
            "-vf",
            "signalstats,metadata=print:file=-",
            "-f",
            "null",
            "-",
        ]
    )
    text = out.stdout.decode(errors="replace") + out.stderr.decode(errors="replace")

    def stat(name: str) -> float | None:
        values = [float(v) for v in re.findall(rf"lavfi\.signalstats\.{name}=([\d.]+)", text)]
        return max(values) if values else None

    y_min, y_max = stat("YMIN"), stat("YMAX")
    u_min, u_max = stat("UMIN"), stat("UMAX")
    v_min, v_max = stat("VMIN"), stat("VMAX")
    illegal = (
        (y_min is not None and y_min < 16)
        or (y_max is not None and y_max > 235)
        or (u_min is not None and u_min < 16)
        or (u_max is not None and u_max > 240)
        or (v_min is not None and v_min < 16)
        or (v_max is not None and v_max > 240)
    )
    return {"y": [y_min, y_max], "u": [u_min, u_max], "v": [v_min, v_max], "has_illegal_samples": illegal}


def apply_grade(
    input_path: str | Path,
    output_path: str | Path,
    *,
    exposure: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    gamma: float = 1.0,
    brightness: float = 0.0,
    lut_path: str | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Typed primary correction (exposure/contrast/saturation/gamma/brightness) plus an optional .cube LUT."""
    if contrast <= 0 or saturation < 0 or gamma <= 0:
        raise ValueError("contrast and gamma must be positive; saturation must be >= 0")
    if lut_path is not None and not Path(lut_path).is_file():
        raise ValueError(f"lut not found: {lut_path}")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    # eq works in 0..1-ish terms: contrast/saturation are multipliers, gamma>1 lifts mids.
    chain = f"eq=contrast={contrast:g}:saturation={saturation:g}:gamma={gamma:g}:brightness={brightness:g}"
    if exposure:
        chain += f",exposure=exposure={exposure:g}"
    if lut_path is not None:
        chain += f",lut3d='{Path(lut_path).resolve()}'"
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", chain, "-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, preset), *_color_tag_args(), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["grade"] = {
        "exposure": exposure,
        "contrast": contrast,
        "saturation": saturation,
        "gamma": gamma,
        "brightness": brightness,
        "lut": lut_path,
    }
    return result


# -------------------------------------------------------------------------------------- inspection sheets


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = value.strip().lower().removeprefix("0x").removeprefix("#")
    if len(text) != 6 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError(f"invalid colour {value!r}: use #RRGGBB")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _frame_image(ff: str, path: Path, t: float, width: int) -> Image.Image:
    png = ffmpeg.frame_png(ff, path, max(0.0, t), width)
    return Image.open(io.BytesIO(png)).convert("RGB")


def look_frames(
    input_path: str | Path,
    output_path: str | Path,
    *,
    times: Sequence[float] | None = None,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 320,
    compare_path: str | Path | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Contact sheet of evenly spaced (or given) times as a PNG; optional side-by-side comparison.

    With ``compare_path`` each tile shows the input on the left and the other file at the same
    time on the right, which is how a before/after edit is inspected.
    """
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    if cols < 1 or rows < 1 or tile_w < 16:
        raise ValueError("cols, rows and tile_w must be positive (tile_w >= 16)")
    info = _media_info(fp, src)
    other = Path(compare_path) if compare_path is not None else None
    if other is not None:
        _media_info(fp, other)  # fail early on an unreadable comparison file
    slots = cols * rows
    chosen = list(times) if times is not None else [info.duration_s * (i + 0.5) / slots for i in range(slots)]
    if not chosen or len(chosen) > slots:
        raise ValueError(f"times must hold 1..{slots} entries for a {cols}x{rows} sheet")
    if any(t < 0 for t in chosen):
        raise ValueError("times must be non-negative")
    ffmpeg.guard_output([src, *([other] if other is not None else [])], dest, overwrite)
    first = _frame_image(ff, src, chosen[0], tile_w)
    tile_h = round(first.height * tile_w / first.width / 2) * 2 or 2
    gap = 4
    sheet_w = cols * (tile_w + gap)
    sheet_h = rows * (tile_h + gap)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for index, t in enumerate(chosen):
        left = _frame_image(ff, src, t, tile_w)
        if other is not None:
            right = _frame_image(ff, other, t, tile_w // 2)
            tile = Image.new("RGB", (tile_w, tile_h), (0, 0, 0))
            tile.paste(left.resize((tile_w // 2, tile_h)), (0, 0))
            tile.paste(right.resize((tile_w // 2, tile_h)), (tile_w // 2, 0))
        else:
            tile = left.resize((tile_w, tile_h))
        x, y = (index % cols) * (tile_w + gap), (index // cols) * (tile_h + gap)
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + 92, y + 14), fill=(0, 0, 0))
        draw.text((x + 3, y + 1), f"t={t:.2f}s", fill=(255, 230, 0))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, "PNG")
    return {"ok": True, "path": str(dest), "tiles": len(chosen), "grid": [cols, rows], "compared": other is not None}


def grid_composite(
    inputs: Sequence[str | Path],
    output_path: str | Path,
    *,
    cols: int = 2,
    cell_w: int = 480,
    cell_h: int = 270,
    label: bool = True,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Composite one frame of each input into a labelled cols x rows grid (PNG)."""
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    sources = [Path(p) for p in inputs]
    dest = Path(output_path)
    if not sources:
        raise ValueError("grid_composite needs at least one input")
    for source in sources:
        _media_info(fp, source)  # fail early on unreadable inputs, naming the file
    if cols < 1 or cell_w < 16 or cell_h < 16:
        raise ValueError("cols, cell_w and cell_h must be positive (>= 16 px cells)")
    rows = math.ceil(len(sources) / cols)
    ffmpeg.guard_output(sources, dest, overwrite)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for index, source in enumerate(sources):
        tile = _frame_image(ff, source, 0.0, cell_w)
        tile.thumbnail((cell_w, cell_h))
        cell = Image.new("RGB", (cell_w, cell_h), (0, 0, 0))
        cell.paste(tile, ((cell_w - tile.width) // 2, (cell_h - tile.height) // 2))
        x, y = (index % cols) * cell_w, (index // cols) * cell_h
        sheet.paste(cell, (x, y))
        if label:
            draw.rectangle((x, y, x + min(cell_w, 8 * len(source.name)), y + 14), fill=(0, 0, 0))
            draw.text((x + 3, y + 1), source.name, fill=(255, 230, 0))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, "PNG")
    return {"ok": True, "path": str(dest), "grid": [cols, rows], "cells": len(sources)}


# -------------------------------------------------------------------------------------- visual/audio extras


def waveform_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: Literal["waveform", "spectrum"] = "waveform",
    width: int = 1280,
    height: int = 720,
    color: str = "#00ffcc",
    background: str = "#101018",
    at_s: float | None = None,
    window_s: float = 5.0,
    fps: float = 25.0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render an audio (or a video's soundtrack) as a waveform/spectrum video.

    ``at_s`` renders one PNG still of that ``window_s`` window instead of the
    whole file (a cut-review thumbnail).
    """
    if mode not in ("waveform", "spectrum"):
        raise ValueError(f"unsupported waveform mode: {mode!r}")
    if width < 16 or height < 16 or width % 2 or height % 2:
        raise ValueError("width and height must be even and >= 16")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    if at_s is not None and at_s < 0:
        raise ValueError("at_s must be non-negative")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    if not ffmpeg.has_audio(fp, src):
        raise ValueError(f"input has no audio stream: {src}")
    wave_color, bg_color = _hex_to_rgb(color), _hex_to_rgb(background)
    wave_hex = f"0x{wave_color[0]:02x}{wave_color[1]:02x}{wave_color[2]:02x}"
    source = (
        f"showwaves=s={width}x{height}:mode=cline:rate={fps:g}:colors={wave_hex}"
        if mode == "waveform"
        else f"showfreqs=s={width}x{height}:mode=bar:rate={fps:g}:colors={wave_hex}"
    )
    graph = (
        f"color=c=0x{bg_color[0]:02x}{bg_color[1]:02x}{bg_color[2]:02x}:s={width}x{height}:r={fps:g}[bg];"
        f"[0:a]{source}[wave];[bg][wave]overlay=shortest=1:format=rgb,format=yuv420p[vout]"
    )
    pre = ["-ss", f"{at_s:.6f}", "-t", f"{window_s:.6f}"] if at_s is not None else []
    args = [ff, "-y", "-v", "error", *pre, "-i", str(src), "-filter_complex", graph, "-map", "[vout]"]
    args += (
        ["-frames:v", "1"]
        if dest.suffix.lower() == ".png"
        else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    )
    args += ["-an", str(dest)]
    return _encode(fp, args, [src], dest, overwrite)


def sphere_view(
    input_path: str | Path,
    output_path: str | Path,
    *,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    h_fov: float = 90.0,
    width: int | None = None,
    height: int | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Extract a flat rectilinear viewport from a 360/equirectangular video (v360)."""
    if not -180 <= yaw <= 180 or not -180 <= pitch <= 180:
        raise ValueError("yaw and pitch must be within -180..180")
    if not 0 < h_fov <= 360:
        raise ValueError("h_fov must be within (0, 360]")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    _require_filter(ff, "v360")
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    out_w = width if width is not None else _even(info.width / 2)
    out_h = height if height is not None else _even(info.height / 2)
    if out_w < 2 or out_h < 2:
        raise ValueError("width and height must be at least 2")
    chain = (
        f"v360=input=equirect:output=flat:yaw={yaw:g}:pitch={pitch:g}:roll={roll:g}:h_fov={h_fov:g}:w={out_w}:h={out_h}"
    )
    args = [ff, "-y", "-v", "error", "-i", str(src), "-vf", chain, "-map", "0:v:0"]
    if info.has_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["view"] = {"yaw": yaw, "pitch": pitch, "h_fov": h_fov, "size": [out_w, out_h]}
    return result


def stabilize_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    shakiness: int = 5,
    accuracy: int = 9,
    smoothing: int = 10,
    crop: Literal["black", "keep"] = "black",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Two-pass motion stabilisation (vidstabdetect → vidstabtransform)."""
    if not 1 <= shakiness <= 10:
        raise ValueError("shakiness must be within 1..10")
    if not 1 <= accuracy <= 15:
        raise ValueError("accuracy must be within 1..15")
    if not 0 <= smoothing <= 1000:
        raise ValueError("smoothing must be within 0..1000")
    if crop not in ("black", "keep"):
        raise ValueError(f"unsupported crop mode: {crop!r}")
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    _require_filter(ff, "vidstabdetect")
    _require_filter(ff, "vidstabtransform")
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    ffmpeg.guard_output([src], dest, overwrite)
    fd, trf_name = tempfile.mkstemp(dir=src.parent, prefix=f".{src.stem}-", suffix=".trf")
    os.close(fd)
    trf = Path(trf_name)
    try:
        # Pass 1 analyses motion; pass 2 smooths the camera path and re-encodes.
        ffmpeg.run(
            [
                ff,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vf",
                f"vidstabdetect=shakiness={shakiness}:accuracy={accuracy}:result={trf}",
                "-f",
                "null",
                "-",
            ]
        )
        args = [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            f"vidstabtransform=input={trf}:smoothing={smoothing}:crop={crop}",
            "-map",
            "0:v:0",
        ]
        if info.has_audio:
            args += ["-map", "0:a:0", "-c:a", "copy"]
        args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(dest)]
        result = _encode(fp, args, [src], dest, overwrite)
    finally:
        trf.unlink(missing_ok=True)
    result["passes"] = 2
    return result


def _atempo_chain(factor: float) -> list[str]:
    """atempo stages for an arbitrary rate (atempo accepts 0.5..2.0 per stage)."""
    if factor <= 0:
        raise ValueError("speed factor must be positive")
    stages: list[str] = []
    remaining = factor
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.6f}")
    return stages


def speed_ramp(
    input_path: str | Path,
    output_path: str | Path,
    segments: Sequence[tuple[float, float, float]],
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Play each (start_s, end_s, factor) segment at its own constant speed and join them.

    ``factor`` 2 plays twice as fast, 0.5 half speed; audio is tempo-matched
    (pitch preserved) via staged atempo.
    """
    if not segments:
        raise ValueError("speed_ramp needs at least one segment")
    previous_end = 0.0
    for start, end, factor in segments:
        if start < 0 or end <= start:
            raise ValueError(f"invalid segment ({start}, {end}): need 0 <= start < end")
        if start < previous_end:
            raise ValueError("segments must be sorted and non-overlapping")
        if not 0.1 <= factor <= 10:
            raise ValueError("speed factor must be within 0.1..10")
        previous_end = end
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index, (start, end, factor) in enumerate(segments):
        parts.append(f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=(PTS-STARTPTS)/{factor:g}[v{index}]")
        video_labels.append(f"[v{index}]")
        if info.has_audio:
            tempo = ",".join(_atempo_chain(factor))
            parts.append(f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS,{tempo}[a{index}]")
            audio_labels.append(f"[a{index}]")
    parts.append(f"{''.join(video_labels)}concat=n={len(segments)}:v=1:a=0[vout]")
    if info.has_audio:
        parts.append(f"{''.join(audio_labels)}concat=n={len(segments)}:v=0:a=1[aout]")
    args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(parts), "-map", "[vout]"]
    if info.has_audio:
        args += ["-map", "[aout]"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result["segments"] = [list(segment) for segment in segments]
    return result


def loop_clip(
    input_path: str | Path,
    output_path: str | Path,
    *,
    times: int | None = None,
    duration_s: float | None = None,
    crossfade_s: float = 0.0,
    boomerang: bool = False,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Repeat a clip ``times`` times or to ``duration_s``; optional crossfade or boomerang.

    ``boomerang`` plays forward then backward (audio too), ignoring ``times``.
    ``crossfade_s`` needs an explicit ``times`` (each seam shortens the result).
    """
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    src, dest = Path(input_path), Path(output_path)
    info = _media_info(fp, src)
    if boomerang and (times is not None or duration_s is not None):
        raise ValueError("boomerang takes no times/duration_s")
    if not boomerang:
        if (times is None) == (duration_s is None):
            raise ValueError("pass exactly one of times and duration_s")
        if times is not None and times < 1:
            raise ValueError("times must be >= 1")
        if duration_s is not None and duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if crossfade_s < 0:
            raise ValueError("crossfade_s must be non-negative")
        if times is None:
            assert duration_s is not None
            if info.duration_s <= 0:
                raise ValueError("cannot derive loop count from a zero-duration source")
            times = max(1, math.ceil(duration_s / info.duration_s))
        if crossfade_s > 0 and times < 2:
            raise ValueError("crossfade needs times >= 2")
        if crossfade_s >= info.duration_s:
            raise ValueError("crossfade_s must be shorter than the clip")
    total = info.duration_s * (times or 1) - crossfade_s * max(0, (times or 1) - 1)
    # duration_s is a request for an exact length; times alone yields the full loop.
    target = duration_s if duration_s is not None else total
    if boomerang:
        graph = "[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[vout]"
        if info.has_audio:
            graph += ";[0:a]asplit[aa][ab];[ab]areverse[ar];[aa][ar]concat=n=2:v=0:a=1[aout]"
    elif crossfade_s > 0:
        assert times is not None
        # xfade needs distinct inputs: loop the input N times instead of splitting one stream.
        graph_parts: list[str] = []
        for index in range(times):
            # settb (not setpts): xfade needs a known constant frame rate, which
            # setpts would reset to 1/0 (same trap as concat_media's fade path).
            graph_parts.append(f"[{index}:v]settb=AVTB[v{index}]")
            if info.has_audio:
                graph_parts.append(f"[{index}:a]asetpts=PTS-STARTPTS[a{index}]")
        current_v, current_a = "v0", "a0"
        for index in range(1, times):
            offset = index * (info.duration_s - crossfade_s)
            graph_parts.append(
                f"[{current_v}][v{index}]xfade=transition=fade:duration={crossfade_s:.6f}:offset={offset:.6f}[xv{index}]"
            )
            current_v = f"xv{index}"
            if info.has_audio:
                graph_parts.append(f"[{current_a}][a{index}]acrossfade=d={crossfade_s:.6f}[xa{index}]")
                current_a = f"xa{index}"
        graph = ";".join(graph_parts)
    else:
        graph = ""
    if crossfade_s > 0:
        assert times is not None
        assert not boomerang
        inputs = [item for _ in range(times) for item in ("-i", str(src))]
        args = [ff, "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", f"[{current_v}]"]
        if info.has_audio:
            args += ["-map", f"[{current_a}]"]
    else:
        repeat = times or 1
        args = [ff, "-y", "-v", "error", "-stream_loop", str(repeat - 1), "-i", str(src)]
        if boomerang:
            args = [ff, "-y", "-v", "error", "-i", str(src), "-filter_complex", graph, "-map", "[vout]"]
            if info.has_audio:
                args += ["-map", "[aout]"]
        args += ["-t", f"{target:.6f}"] if not boomerang else []
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(dest)]
    result = _encode(fp, args, [src], dest, overwrite)
    result.update({"times": times, "boomerang": boomerang, "crossfade_s": crossfade_s})
    return result


def broll_insert(
    main_path: str | Path,
    broll_path: str | Path,
    windows: Sequence[tuple[float, float]],
    output_path: str | Path,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Show a B-roll clip over the A-roll during each (start_s, end_s) window.

    The A-roll keeps its length and audio; the B-roll is scaled to the A-roll
    frame and loops underneath (it is visible only inside the windows).
    """
    if not windows:
        raise ValueError("broll_insert needs at least one window")
    previous_end = 0.0
    for start, end in windows:
        if start < 0 or end <= start:
            raise ValueError(f"invalid window ({start}, {end}): need 0 <= start < end")
        if start < previous_end:
            raise ValueError("windows must be sorted and non-overlapping")
        previous_end = end
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    main, broll, dest = Path(main_path), Path(broll_path), Path(output_path)
    info = _media_info(fp, main)
    broll_info = _media_info(fp, broll)
    if windows[-1][1] > info.duration_s + 0.05:
        raise ValueError(f"window end {windows[-1][1]:g}s exceeds the A-roll duration {info.duration_s:g}s")
    # Finite looping: an endless -stream_loop -1 input never reaches EOF, so
    # ffmpeg would never exit after the overlay windows close.
    loops = max(0, math.ceil(windows[-1][1] / max(broll_info.duration_s, 1e-3)) - 1)
    parts = [
        f"[1:v]scale={info.width}:{info.height}:force_original_aspect_ratio=increase,"
        f"crop={info.width}:{info.height},setsar=1[b0]"
    ]
    if len(windows) > 1:
        labels = "".join(f"[bs{i}]" for i in range(len(windows)))
        parts.append(f"[b0]split={len(windows)}{labels}")
        broll_labels = [f"[bs{i}]" for i in range(len(windows))]
    else:
        broll_labels = ["[b0]"]
    current = "[0:v]"
    for index, (start, end) in enumerate(windows):
        out_label = f"[o{index}]"
        parts.append(f"{current}{broll_labels[index]}overlay=enable='between(t,{start:.6f},{end:.6f})'{out_label}")
        current = out_label
    parts.append(f"{current}null[vout]")
    args = [
        ff,
        "-y",
        "-v",
        "error",
        "-i",
        str(main),
        "-stream_loop",
        str(loops),
        "-i",
        str(broll),
        "-filter_complex",
        ";".join(parts),
        "-map",
        "[vout]",
    ]
    if info.has_audio:
        args += ["-map", "0:a:0", "-c:a", "copy"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(dest)]
    result = _encode(fp, args, [main, broll], dest, overwrite)
    result["windows"] = [list(window) for window in windows]
    return result


# -------------------------------------------------------------------------------------- doctor


_DOCTOR_FILTERS = (
    "concat",
    "xfade",
    "acrossfade",
    "loudnorm",
    "sidechaincompress",
    "afftdn",
    "acompressor",
    "alimiter",
    "agate",
    "equalizer",
    "vidstabdetect",
    "vidstabtransform",
    "v360",
    "drawtext",
    "subtitles",
    "ass",
    "signalstats",
    "hqdn3d",
    "yadif",
    "delogo",
    "zoompan",
    "showwaves",
    "showfreqs",
    "cropdetect",
    "tonemap",
    "lut3d",
    "zscale",
    "gradients",
    "gblur",
    "rotate",
    "exposure",
)
_DOCTOR_ENCODERS = (
    "libx264",
    "libx265",
    "libsvtav1",
    "prores_ks",
    "dnxhd",
    "libvpx-vp9",
    "aac",
    "libmp3lame",
    "libopus",
    "pcm_s16le",
)
_DOCTOR_EXTRAS = (
    "pysbd",
    "skia",
    "thorvg_python",
    "opentimelineio",
    "scenedetect",
    "faster_whisper",
    "TTS",
    "bpy",
    "torch",
    "pyo",
)


def doctor(ffmpeg_bin: str | None = None, ffprobe_bin: str | None = None) -> dict[str, Any]:
    """Report this machine's ffmpeg capabilities and optional Python extras before a job fails.

    ``ok`` means every filter and the core software encoders are present; a
    hardware encoder that lists itself but refuses a real encode shows up as
    available=False under ``hw_encoders`` (a real test encode is run).
    """
    import importlib.util

    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    version_out = ffmpeg.run([ff, "-version"])
    version_line = version_out.stdout.decode(errors="replace").splitlines()[0] if version_out.stdout else ""
    filters = {name: ffmpeg.has_filter(ff, name) for name in _DOCTOR_FILTERS}
    encoders = {name: ffmpeg.has_encoder(ff, name) for name in _DOCTOR_ENCODERS}
    hw_encoders = {name: ffmpeg.encoder_works(ff, name) for name in ffmpeg.HW_ENCODERS}
    extras = {name: importlib.util.find_spec(name) is not None for name in _DOCTOR_EXTRAS}
    ffprobe_version = ffmpeg.run([fp, "-version"]).stdout.decode(errors="replace").splitlines()[0]
    ok = all(filters.values()) and encoders["libx264"] and encoders["aac"]
    return {
        "ok": ok,
        "ffmpeg": version_line,
        "ffprobe": ffprobe_version,
        "filters": filters,
        "missing_filters": sorted(name for name, present in filters.items() if not present),
        "encoders": encoders,
        "hw_encoders": hw_encoders,
        "extras": extras,
    }


# -------------------------------------------------------------------------------------- review report


def review_report(
    input_path: str | Path,
    *,
    platform: str | None = None,
    commands: Sequence[str] | None = None,
    title: str = "vicp review",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> str:
    """Single-file HTML delivery report: media facts, loudness, platform compliance rows, commands.

    Self-contained (inline CSS, no scripts, no external requests) and every
    user-supplied string is HTML-escaped.
    """
    from html import escape

    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    path = Path(input_path)
    summary = ffmpeg.probe_summary(fp, path)
    has_sound = any(stream["kind"] == "audio" for stream in summary["streams"])
    loud = qc.loudness(ff, path) if has_sound else {"integrated_lufs": None, "true_peak_dbtp": None}
    rows = delivery_check(path, platform, ffmpeg_bin=ff, ffprobe_bin=fp)["rows"] if platform else []
    colors = {"pass": "#1a7f37", "warn": "#9a6700", "fail": "#cf222e"}
    row_html = "".join(
        f"<tr><td>{escape(row['name'])}</td>"
        f'<td style="color:{colors.get(row["status"], "#444")};font-weight:600">{escape(row["status"])}</td>'
        f"<td>{escape(str(row['detail']))}</td><td>{escape(str(row['fix'] or ''))}</td></tr>"
        for row in rows
    )
    command_html = "".join(f"<li><code>{escape(command)}</code></li>" for command in commands or [])
    streams_html = "".join(
        f"<li>#{stream['index']} {escape(str(stream['kind']))} ({escape(str(stream['codec']))})</li>"
        for stream in summary["streams"]
    )
    facts_html = "".join(
        f"<li>{escape(key)}: {escape(str(value))}</li>" for key, value in summary.items() if key != "streams"
    )
    verdict = "PASS" if (not rows or all(row["status"] != "fail" for row in rows)) else "FAIL"
    platform_html = (
        f"<h2>Delivery: {escape(platform or '')}</h2><p><strong>{verdict}</strong></p>"
        f"<table><tr><th>Gate</th><th>Status</th><th>Detail</th><th>Fix</th></tr>{row_html}</table>"
        if platform
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem auto;max-width:60rem;padding:0 1rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:.4rem;text-align:left}}
code{{background:#f4f4f4;padding:.1rem .3rem}}h1{{margin-bottom:.2rem}}</style></head>
<body><h1>{escape(title)}</h1><p>{escape(path.name)}</p>
<h2>Media facts</h2><ul>{facts_html}</ul><h2>Streams</h2><ul>{streams_html}</ul>
<h2>Loudness</h2><ul><li>Integrated: {escape(str(loud["integrated_lufs"]))} LUFS</li>
<li>True peak: {escape(str(loud["true_peak_dbtp"]))} dBTP</li></ul>
{platform_html}
<h2>Commands run</h2><ol>{command_html}</ol>
</body></html>
"""


# -------------------------------------------------------------------------------------- multicam


def camera_time(t: float, offset_s: float, drift_slope: float = 0.0) -> float:
    """Map a reference-timeline time onto one camera's own clock.

    ``offset_s`` is the camera's start offset (from :func:`sync_cameras`,
    positive when its content is delayed) and ``drift_slope`` its clock drift
    in seconds per second (the slope of the offset, from
    :func:`vicp.core.media.audio.fit_drift`): the camera clock runs
    ``1 + slope`` times the reference clock, so camera time is
    ``(1 + slope) * t + offset``.
    """
    return t + offset_s + drift_slope * t


def sync_cameras(
    cameras: Sequence[str | Path],
    *,
    reference_index: int = 0,
    max_offset_s: float = 10.0,
    windows: float = 0.0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> list[dict[str, Any]]:
    """Align several recordings by audio cross-correlation against one reference.

    Each row: ``{"camera": i, "offset_s": s, "confidence": c, "drift_slope": d,
    "drift_intercept_s": b}`` where a positive offset means camera i's own
    timeline starts s seconds later than the reference (subtract it to map
    reference time to camera time). With ``windows`` (seconds > 0) the offset is
    measured per window and a drift line ``offset(t) = b + d*t`` is fitted, so
    long recordings whose clocks drift apart stay syncable.
    """
    from .audio import align_audio, align_audio_windows, fit_drift

    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    sources = [Path(camera) for camera in cameras]
    if len(sources) < 2:
        raise ValueError("sync_cameras needs at least two cameras")
    for source in sources:
        if not _media_info(fp, source).has_audio:
            raise ValueError(f"camera has no audio to align by: {source.name}")
    if not 0 <= reference_index < len(sources):
        raise ValueError(f"reference_index {reference_index} is out of range")
    if max_offset_s <= 0:
        raise ValueError("max_offset_s must be positive")
    if windows < 0:
        raise ValueError("windows must be >= 0")
    reference = ffmpeg.decode_audio(ff, sources[reference_index])
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(sources):
        samples = ffmpeg.decode_audio(ff, source)
        result = align_audio(reference, samples, max_offset_s=max_offset_s)
        row: dict[str, Any] = {
            "camera": index,
            "offset_s": result["offset_s"],
            "confidence": result["confidence"],
            # A slope of 0 makes the drift line the plain offset.
            "drift_slope": 0.0,
            "drift_intercept_s": result["offset_s"],
        }
        if windows > 0:
            fitted = fit_drift(align_audio_windows(reference, samples, window_s=windows, max_offset_s=max_offset_s))
            row["drift_slope"], row["drift_intercept_s"] = fitted["slope"], fitted["intercept_s"]
        rows.append(row)
    return rows


def multicam_cut(
    cameras: Sequence[str | Path],
    offsets: Sequence[float],
    switch_list: Sequence[tuple[float, float, int]],
    output_path: str | Path,
    *,
    drifts: Sequence[float] | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
    crf: int = 18,
) -> dict[str, Any]:
    """Cut a multicam edit from a switch list of (start_s, end_s, camera) rows.

    Times are in the shared (reference) timeline; ``offsets[i]`` (from
    :func:`sync_cameras`) maps them onto camera i's own clock. ``drifts`` adds
    each camera's clock-drift slope (pass the fitted intercepts as ``offsets``
    when using windowed sync). Segments are normalized to the first camera's
    frame and joined into one file. Each segment is cut to a whole number of
    frames on both streams, so many short cuts cannot accumulate A/V drift.
    """
    ff = _default_ffmpeg(ffmpeg_bin)
    fp = _default_ffprobe(ffprobe_bin)
    sources = [Path(camera) for camera in cameras]
    if len(sources) < 1:
        raise ValueError("multicam_cut needs at least one camera")
    if len(offsets) != len(sources):
        raise ValueError("offsets must have one entry per camera")
    slopes = list(drifts) if drifts is not None else [0.0] * len(sources)
    if len(slopes) != len(sources):
        raise ValueError("drifts must have one entry per camera")
    if any(slope <= -1.0 for slope in slopes):
        raise ValueError("drift slopes must be greater than -1 (a camera clock cannot run backwards)")
    if not switch_list:
        raise ValueError("switch_list is empty")
    infos = [_media_info(fp, source) for source in sources]
    width, height = infos[0].width, infos[0].height
    fps = infos[0].fps if infos[0].fps > 0 else 30.0
    any_audio = any(info.has_audio for info in infos)
    previous_end = 0.0
    previous_end_f = 0
    parts: list[str] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for start, end, camera in switch_list:
        if start < 0 or end <= start:
            raise ValueError(f"invalid switch row ({start}, {end}): need 0 <= start < end")
        if start < previous_end:
            raise ValueError("switch rows must be sorted and non-overlapping")
        if not 0 <= camera < len(sources):
            raise ValueError(f"camera {camera} is out of range")
        previous_end = end
        slope = slopes[camera]
        # Cut on the shared frame grid, cumulatively (rounding each edge, not each
        # span), so the total stays the edit's length and no error accumulates.
        # The same source timestamps drive both streams, keeping them in lockstep;
        # a drift slope is not resampled (the audio keeps the reference span).
        start_f = max(round(start * fps), previous_end_f)
        end_f = round(end * fps)
        if end_f <= start_f:
            continue  # the row is shorter than one frame at this fps: it owns no frames
        previous_end_f = end_f
        source_start = camera_time(start_f / fps, offsets[camera], slope)
        source_end = camera_time(end_f / fps, offsets[camera], slope)
        if source_start < 0 or source_end <= source_start:
            # Clamping would silently shift or empty the segment.
            raise ValueError(
                f"segment ({start}, {end}) maps outside camera {camera}'s timeline "
                f"({source_start:.3f}s..{source_end:.3f}s): check the offsets"
            )
        if infos[camera].duration_s and source_end > infos[camera].duration_s + 0.05:
            raise ValueError(
                f"segment ({start}, {end}) on camera {camera} runs past its duration "
                f"{infos[camera].duration_s:.2f}s (check the offsets)"
            )
        frames = end_f - start_f
        aligned = frames / fps  # both streams get exactly this long, so concat cannot drift
        index = len(video_labels)  # labels count emitted segments, not input rows
        parts.append(
            f"[{camera}:v]trim=start={source_start:.6f}:end={source_end:.6f},setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps:g},"
            f"tpad=stop_mode=clone:stop={frames},trim=end_frame={frames},setpts=PTS-STARTPTS,"
            f"format=yuv420p[v{index}]"
        )
        video_labels.append(f"[v{index}]")
        if any_audio:
            if infos[camera].has_audio:
                parts.append(
                    f"[{camera}:a]atrim=start={source_start:.6f}:end={source_end:.6f},asetpts=PTS-STARTPTS,"
                    f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"apad,atrim=end={aligned:.6f},asetpts=PTS-STARTPTS[a{index}]"
                )
            else:
                parts.append(f"anullsrc=channel_layout=stereo:sample_rate=48000:d={aligned:.6f}[a{index}]")
            audio_labels.append(f"[a{index}]")
    if not video_labels:
        raise ValueError("no switch row spans a whole frame at this fps")
    parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")
    if any_audio:
        parts.append(f"{''.join(audio_labels)}concat=n={len(audio_labels)}:v=0:a=1[aout]")
    args = [ff, "-y", "-v", "error"]
    for source in sources:
        args += ["-i", str(source)]
    args += ["-filter_complex", ";".join(parts), "-map", "[vout]"]
    if any_audio:
        args += ["-map", "[aout]"]
    args += ["-c:v", "libx264", *ffmpeg.encoder_args("libx264", crf, "veryfast"), str(output_path)]
    result = _encode(fp, args, sources, Path(output_path), overwrite)
    result["switch_list"] = [list(row) for row in switch_list]
    return result
