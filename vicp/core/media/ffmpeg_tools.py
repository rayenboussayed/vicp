"""Typed ffmpeg file operations cloned from the ffmpeg-skill toolset.

These are path-in/path-out editing primitives (probe → edit → verify): every
writer guards its destination with :func:`ffmpeg.guard_output`, deletes a
partial output on failure, and returns a probe summary of the written file.
"""

from __future__ import annotations

import math
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from . import ffmpeg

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
