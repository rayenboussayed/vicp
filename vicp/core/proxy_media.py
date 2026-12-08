"""Proxy media plan: low-resolution stand-ins that keep the editor responsive.

An NLE edits the proxy and relinks to the original on export. This module picks
the proxy resolution from a preset and the source frame, builds the ffmpeg
command that generates it and validates a spec before it is queued.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProxySpec:
    """One proxy encode: target size, codec family and quality knobs."""

    width: int
    height: int
    codec: str
    crf: int
    preset: str


# Codec family -> ffmpeg encoder.
ENCODERS: dict[str, str] = {
    "h264": "libx264",
    "hevc": "libx265",
    "prores": "prores_ks",
}

PRESETS: dict[str, ProxySpec] = {
    "quarter": ProxySpec(width=854, height=480, codec="h264", crf=28, preset="veryfast"),
    "half": ProxySpec(width=1280, height=720, codec="h264", crf=26, preset="veryfast"),
    "prores_proxy": ProxySpec(width=1280, height=720, codec="prores", crf=0, preset="medium"),
}


def plan(source_width: int, source_height: int, preset: str = "half") -> ProxySpec:
    """Pick the proxy spec for a source frame.

    The proxy keeps the source aspect ratio, is scaled to the preset height and
    gets even dimensions (encoders reject odd ones). A source no taller than the
    preset keeps the preset untouched.
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source dimensions must be positive")
    try:
        target = PRESETS[preset]
    except KeyError:
        raise ValueError(f"unknown proxy preset: {preset!r}") from None
    if source_height <= target.height:
        return target
    width = round(source_width * target.height / source_height)
    return ProxySpec(
        width=max(2, width - width % 2),
        height=target.height,
        codec=target.codec,
        crf=target.crf,
        preset=target.preset,
    )


def ffmpeg_args(spec: ProxySpec, source: str, output: str) -> list[str]:
    """Return the ffmpeg command that renders ``source`` into a proxy ``spec``.

    Audio is left to ffmpeg's defaults so dialogue stays in sync while editing.
    """
    args = [
        "ffmpeg",
        "-y",
        "-i",
        source,
        "-vf",
        f"scale={spec.width}:{spec.height}:flags=lanczos",
        "-c:v",
        ENCODERS.get(spec.codec, spec.codec),
    ]
    if spec.codec == "prores":
        args += ["-profile:v", "3", "-pix_fmt", "yuv422p10le"]
    else:
        args += ["-crf", str(spec.crf), "-preset", spec.preset, "-pix_fmt", "yuv420p"]
    args.append(output)
    return args


def validate(spec: ProxySpec) -> list[str]:
    """Return human-readable problems with ``spec`` (empty when it is valid)."""
    errors: list[str] = []
    if spec.width <= 0:
        errors.append(f"width must be positive, got {spec.width}")
    if spec.height <= 0:
        errors.append(f"height must be positive, got {spec.height}")
    if spec.codec not in ENCODERS:
        errors.append(f"unknown codec: {spec.codec!r}")
    if not 0 <= spec.crf <= 63:
        errors.append(f"crf must be in 0..63, got {spec.crf}")
    return errors


def to_dict(spec: ProxySpec) -> dict[str, int | str]:
    """Serialise ``spec`` for a timeline or API payload."""
    return {
        "width": spec.width,
        "height": spec.height,
        "codec": spec.codec,
        "crf": spec.crf,
        "preset": spec.preset,
    }
