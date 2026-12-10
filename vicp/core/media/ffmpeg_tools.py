"""Typed ffmpeg file operations cloned from the ffmpeg-skill toolset.

These are path-in/path-out editing primitives (probe → edit → verify): every
writer guards its destination with :func:`ffmpeg.guard_output`, deletes a
partial output on failure, and returns a probe summary of the written file.
"""

from __future__ import annotations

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

from PIL import Image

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
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Small low-bitrate proxy for analysis/preview, optionally resized or fps-capped."""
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
    args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality), "-pix_fmt", "yuv420p", str(dest)]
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
