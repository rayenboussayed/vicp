"""fframes-style frame inspection: probe, strip, frame, onion and audio analyze.

:func:`strip_times`, :func:`onion_times` and :func:`inspect_frame_gaps` are pure
helpers with no dependencies. :func:`probe`, :func:`extract_frame`,
:func:`contact_sheet` and :func:`audio_analyze` shell out to ffprobe/ffmpeg;
Pillow is imported only inside the functions that produce a real image
(:func:`contact_sheet`, :func:`onion_blend`, :func:`frame_to_svg`).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import subprocess
import tempfile
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from .svg_scene import SvgNode, svg

if TYPE_CHECKING:
    from PIL import Image

_AUDIO_PATTERNS = {
    "integrated_lufs": r"I:\s+(-?[\d.]+|-inf) LUFS",
    "true_peak_dbtp": r"Peak:\s+(-?[\d.]+|-inf) dBFS",
    "lra": r"LRA:\s+(-?[\d.]+|-inf) LU",
}


@dataclass
class FrameSpec:
    """Geometry and timing of a video file.

    Attributes:
        path: The file the values were probed from.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Average frame rate (0.0 when ffprobe reports none).
        duration_s: Container duration in seconds.
    """

    path: str
    width: int
    height: int
    fps: float
    duration_s: float


def _rate(value: object) -> float:
    """Evaluate an ffprobe rational rate such as ``30000/1001``; 0.0 when unusable."""
    num, _, den = str(value or "0/1").partition("/")
    try:
        n, d = float(num), float(den or 1)
    except ValueError:
        return 0.0
    return n / d if d else 0.0


def probe(path: str, ffprobe: str = "ffprobe") -> FrameSpec:
    """Read width, height, fps and duration of ``path`` with ffprobe.

    Raises:
        RuntimeError: when ffprobe is missing, fails, or returns no usable video stream.
    """
    cmd = [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffprobe executable not available: {ffprobe!r}: {exc}") from exc
    if out.returncode != 0:
        detail = (out.stderr or "").strip()[-400:] or f"exit code {out.returncode}"
        raise RuntimeError(f"ffprobe failed on {path!r}: {detail}")
    try:
        data = json.loads(out.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path!r}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"ffprobe returned no JSON object for {path!r}")
    streams = data.get("streams") or []
    video = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
    if video is None or "width" not in video or "height" not in video:
        raise RuntimeError(f"no video stream in {path!r}")
    fmt = data.get("format") or {}
    raw_duration = (fmt.get("duration") if isinstance(fmt, dict) else None) or video.get("duration") or 0.0
    try:
        width, height = int(video["width"]), int(video["height"])
        duration_s = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned unusable video metadata for {path!r}") from exc
    fps = _rate(video.get("avg_frame_rate"))
    if fps <= 0:
        fps = _rate(video.get("r_frame_rate"))
    return FrameSpec(path=path, width=width, height=height, fps=fps, duration_s=duration_s)


def strip_times(duration_s: float, n: int) -> list[float]:
    """Return ``n`` evenly spaced interior timestamps of a ``duration_s`` clip.

    The endpoints are excluded, so the timestamps sit at
    ``duration_s / (n + 1), ..., n * duration_s / (n + 1)``. Empty when
    ``duration_s`` or ``n`` is not positive.
    """
    if duration_s <= 0 or n <= 0:
        return []
    step = duration_s / (n + 1)
    return [step * (i + 1) for i in range(n)]


def onion_times(center_s: float, duration_s: float, n: int = 5, step_s: float = 0.1) -> list[float]:
    """Return ``n`` timestamps centred on ``center_s``, clamped to ``[0, duration_s]``.

    Neighbours are ``step_s`` apart: ``n = 5`` gives two on each side of the
    centre, an even ``n`` straddles it. Empty when ``duration_s`` or ``n`` is
    not positive.
    """
    if duration_s <= 0 or n <= 0:
        return []
    first = center_s - (n - 1) * step_s / 2
    return [min(max(first + i * step_s, 0.0), duration_s) for i in range(n)]


def extract_frame(path: str, at_s: float, out: str, ffmpeg: str = "ffmpeg") -> str:
    """Write the single frame at ``at_s`` seconds of ``path`` to ``out``; returns ``out``.

    ``-ss`` is placed before ``-i`` for a fast seek, and negative times are
    clamped to zero.

    Raises:
        RuntimeError: when ffmpeg is missing or fails to extract the frame.
    """
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-v", "error", "-ss", f"{max(0.0, at_s):.6f}", "-i", path, "-frames:v", "1", out]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffmpeg executable not available: {ffmpeg!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-400:] or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed to extract a frame from {path!r}: {detail}")
    return out


def contact_sheet(
    path: str, out: str, n: int = 12, cols: int = 4, ffmpeg: str = "ffmpeg", every: float | None = None
) -> str:
    """Tile ``n`` evenly spaced frames of ``path`` into a ``cols``-wide grid at ``out``.

    Frames are extracted to a temporary directory, then pasted left to right,
    top to bottom, with ``ceil(n / cols)`` rows; every tile takes the size of
    the first frame. With ``every`` (seconds), frames are taken at that interval
    from time zero instead, at most ``n`` of them (see :func:`every_times`).
    Returns ``out``.

    Raises:
        ValueError: when ``n`` or ``cols`` is not positive, or ``every`` is not positive.
        RuntimeError: when the clip has no duration to sample.
    """
    from PIL import Image

    if n <= 0 or cols <= 0:
        raise ValueError(f"n and cols must be positive, got n={n}, cols={cols}")
    duration_s = probe(path).duration_s
    times = strip_times(duration_s, n) if every is None else every_times(duration_s, every, limit=n)
    if not times:
        raise RuntimeError(f"nothing to sample in {path!r}: duration is zero")
    tiles: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="vicp-strip-") as tmp:
        for i, at_s in enumerate(times):
            frame = str(Path(tmp) / f"frame_{i:03d}.png")
            extract_frame(path, at_s, frame, ffmpeg)
            with Image.open(frame) as img:
                tiles.append(img.convert("RGB"))
    tile_w, tile_h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (0, 0, 0))
    for i, tile in enumerate(tiles):
        sheet.paste(tile.resize((tile_w, tile_h)), ((i % cols) * tile_w, (i // cols) * tile_h))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def _last_number(pattern: str, text: str) -> float:
    """Last finite number matched by ``pattern`` in ``text``; 0.0 when none or ``±inf``."""
    found = re.findall(pattern, text)
    if not found:
        return 0.0
    try:
        value = float(found[-1])
    except ValueError:
        return 0.0
    return value if math.isfinite(value) else 0.0


def audio_analyze(path: str, ffmpeg: str = "ffmpeg") -> dict[str, float]:
    """Measure integrated LUFS, true peak and loudness range with ffmpeg's ebur128.

    Returns ``integrated_lufs``, ``true_peak_dbtp`` and ``lra``; each is 0.0
    when ffmpeg prints no matching summary line (digital silence reports
    ``-inf``). Raises :class:`RuntimeError` when ffmpeg is missing or cannot
    read the file.
    """
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise RuntimeError(f"ffmpeg executable not available: {ffmpeg!r}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[-400:] or f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg ebur128 failed on {path!r}: {detail}")
    log = proc.stderr or ""
    return {name: _last_number(pattern, log) for name, pattern in _AUDIO_PATTERNS.items()}


# ------------------------------------------------------------------------------------------ inspect gaps
# Number-like tokens in an attribute such as ``translate(nan 2)``: NaN/inf words (with lookarounds
# so ``banana`` is not read as NaN) or ordinary decimal/scientific numbers.
_NUMBER_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:nan|inf(?:inity)?|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


@dataclass
class InspectIssue:
    """One problem found while inspecting a frame description.

    Attributes:
        kind: Short machine-readable category (``empty_frame``, ``missing_media``,
            ``missing_font``, ``non_finite_transform``, ``glyph_outside_canvas``).
        message: Human-readable detail naming the element or resource.
        fatal: Whether the frame cannot be rendered because of it (NaN/inf values,
            empty frames).
    """

    kind: str
    message: str
    fatal: bool


def _number(value: object) -> float | None:
    """``value`` as a float, or ``None`` when it is not a number (booleans are not numbers)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _canvas_size(value: object) -> tuple[float, float] | None:
    """``(width, height)`` from a two-item sequence of numbers, else ``None``."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        width, height = _number(value[0]), _number(value[1])
        if width is not None and height is not None:
            return width, height
    return None


def _non_finite_tokens(value: object) -> list[str]:
    """Number tokens in ``value`` that are NaN or infinite."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [] if math.isfinite(float(value)) else [str(value)]
    if not isinstance(value, str):
        return []
    bad: list[str] = []
    for token in _NUMBER_TOKEN.findall(value):
        if not math.isfinite(float(token)):
            bad.append(token)
    return bad


def _resource_paths(entries: object) -> list[str]:
    """Local path strings from a frame's ``media``/``fonts`` list.

    Entries are strings or dicts with a ``path``/``src``/``file`` key. URLs and
    ``data:`` URIs are dropped: they are not files on disk.
    """
    if not isinstance(entries, list):
        return []
    paths: list[str] = []
    for entry in entries:
        candidates: list[object] = [entry]
        if isinstance(entry, dict):
            candidates = [entry.get(key) for key in ("path", "src", "file")]
        for candidate in candidates:
            if (
                isinstance(candidate, str)
                and candidate
                and "://" not in candidate
                and not candidate.startswith("data:")
            ):
                paths.append(candidate)
                break
    return paths


def _font_missing(name: str) -> bool:
    """Whether a font reference (a path, or a family/file name) cannot be resolved."""
    from .fonts import FONT_EXTS, font_index

    path = Path(name).expanduser()
    if path.is_file():
        return False
    if path.suffix.lower() in FONT_EXTS or "/" in name or "\\" in name:
        return True
    return name.lower() not in font_index()


def _element_box(element: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """``(x, y, w, h)`` of an element from its own keys or its ``attrs``; ``w``/``h`` default to 0."""
    attrs = element.get("attrs")
    attrs = attrs if isinstance(attrs, dict) else {}

    def pick(*names: str) -> float | None:
        for name in names:
            for source in (element, attrs):
                if name in source:
                    number = _number(source[name])
                    if number is not None:
                        return number
        return None

    x, y = pick("x"), pick("y")
    if x is None or y is None:
        return None
    w, h = pick("w", "width"), pick("h", "height")
    return x, y, 0.0 if w is None else w, 0.0 if h is None else h


def _element_issues(element: object, index: int, size: tuple[float, float] | None) -> list[InspectIssue]:
    """Non-finite values and out-of-canvas glyphs of one element."""
    if not isinstance(element, dict):
        return []
    issues: list[InspectIssue] = []
    tag = element.get("tag")
    label = f"element {index} <{tag}>" if isinstance(tag, str) and tag else f"element {index}"
    bad: list[str] = []
    attrs = element.get("attrs")
    if isinstance(attrs, dict):
        bad += [f"attrs[{name!r}]" for name, value in attrs.items() if _non_finite_tokens(value)]
    bad += [name for name in ("x", "y", "w", "h") if name in element and _non_finite_tokens(element[name])]
    if bad:
        issues.append(InspectIssue("non_finite_transform", f"{label}: NaN/inf in {', '.join(bad)}", True))
    text = element.get("text")
    box = _element_box(element)
    if isinstance(text, str) and text and box is not None and size is not None:
        x, y, w, h = box
        width, height = size
        finite = all(math.isfinite(value) for value in (x, y, w, h, width, height))
        if finite and (x < 0 or y < 0 or w < 0 or h < 0 or x + w > width or y + h > height):
            issues.append(
                InspectIssue(
                    "glyph_outside_canvas",
                    f"{label}: text {text!r} at ({x:g}, {y:g}) size {w:g}x{h:g} leaves the {width:g}x{height:g} canvas",
                    False,
                )
            )
    return issues


def inspect_frame_gaps(frame: Any) -> list[InspectIssue]:
    """Report the assets, glyphs and numbers a frame description is missing.

    ``frame`` describes one rendered frame::

        {"size": (1920, 1080),
         "elements": [{"tag": "text", "attrs": {"transform": "translate(10 20)"},
                       "text": "hello", "x": 10, "y": 20, "w": 120, "h": 24}],
         "fonts": ["Inter"],
         "media": ["assets/photo.png"]}

    Checks, in order: an empty frame (fatal), missing media files, missing
    fonts (a path that is not on disk, or a family/file name the font index
    does not know), NaN/infinite values in an element's attributes or geometry
    (fatal), and text elements whose box leaves the canvas.
    """
    if not isinstance(frame, dict):
        return [InspectIssue("empty_frame", f"frame is not a description dict: {type(frame).__name__}", True)]
    issues: list[InspectIssue] = []
    raw_elements = frame.get("elements")
    elements = raw_elements if isinstance(raw_elements, list) else []
    if not elements:
        issues.append(InspectIssue("empty_frame", "frame has no elements", True))
    for entry in _resource_paths(frame.get("media")):
        if not Path(entry).expanduser().is_file():
            issues.append(InspectIssue("missing_media", f"media file not found: {entry}", False))
    for name in _resource_paths(frame.get("fonts")):
        if _font_missing(name):
            issues.append(InspectIssue("missing_font", f"font not found: {name}", False))
    size = _canvas_size(frame.get("size"))
    for index, element in enumerate(elements):
        issues.extend(_element_issues(element, index, size))
    return issues


def exit_code(issues: list[InspectIssue]) -> int:
    """Process exit code for an inspect run: ``1`` when any issue is fatal, else ``0``."""
    return 1 if any(issue.fatal for issue in issues) else 0


def pops(issues: list[InspectIssue]) -> int:
    """Number of non-fatal issues: the warnings that pop up without failing the run."""
    return sum(1 for issue in issues if not issue.fatal)


def onion_blend(paths: list[str], weights: list[float] | None = None) -> Image.Image:
    """Blend several frames into one onion-skin image, the first frame as the base.

    ``weights`` default to equal shares and are normalised to sum to one; each
    frame's share is applied as an alpha over everything accumulated so far, so
    the result is the weighted average of the frames with the first frame
    underneath. Frames are converted to RGBA and resized to the first frame's
    size when they differ.

    Raises:
        ValueError: for no paths, a weight count that does not match the frames,
            negative weights, or weights that sum to zero.
    """
    from PIL import Image

    if not paths:
        raise ValueError("onion_blend needs at least one frame")
    shares = [1.0] * len(paths) if weights is None else list(weights)
    if len(shares) != len(paths):
        raise ValueError(f"got {len(shares)} weights for {len(paths)} frames")
    if any(weight < 0 for weight in shares):
        raise ValueError("onion_blend weights must be non-negative")
    total = sum(shares)
    if total <= 0:
        raise ValueError("onion_blend weights must sum to a positive value")
    with Image.open(paths[0]) as first:
        base: Image.Image = first.convert("RGBA")
    accumulated = shares[0] / total
    for path, share in zip(paths[1:], shares[1:], strict=True):
        if share == 0:
            continue
        with Image.open(path) as opened:
            layer = opened.convert("RGBA")
        if layer.size != base.size:
            layer = layer.resize(base.size, Image.Resampling.LANCZOS)
        fraction = share / total
        base = Image.blend(base, layer, fraction / (accumulated + fraction))
        accumulated += fraction
    return base


def frame_to_svg(image: Image.Image) -> SvgNode:
    """Wrap a rendered frame as an SVG document, the frame embedded as a PNG data URI.

    The pure-Python analog of Skia's ``save_svg``: the pixels travel inside the
    markup (base64 ``image/png``) at the frame's own width and height, so the
    document is self-contained and opens anywhere.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    width, height = image.size
    href = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    inner = SvgNode("image", {"x": "0", "y": "0", "width": str(width), "height": str(height), "href": href})
    return svg(width, height, [inner])


def every_times(duration_s: float, every_s: float, limit: int | None = None) -> list[float]:
    """Timestamps ``0, every_s, 2*every_s, ...`` strictly below ``duration_s``, at most ``limit``.

    Raises:
        ValueError: when ``every_s`` is not a positive finite number, or ``limit`` is negative.
    """
    if not math.isfinite(every_s) or every_s <= 0:
        raise ValueError(f"every must be a positive number of seconds, got {every_s!r}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit!r}")
    if duration_s <= 0 or limit == 0:
        return []
    count = math.ceil(duration_s / every_s)
    if limit is not None:
        count = min(count, limit)
    return [round(index * every_s, 9) for index in range(count)]


def crop_zoom(
    img: Image.Image, crop: tuple[int, int, int, int] | None, zoom: float
) -> tuple[Image.Image, tuple[int, int]]:
    """Crop then centre-zoom one frame; returns the view and its top-left in ``img``.

    ``crop`` is ``(x, y, w, h)`` in pixels, clamped to the frame; ``zoom`` (>= 1) then keeps
    the centre ``1/zoom`` of it at native pixels, so detail is inspected sharp, not scaled.

    Raises:
        ValueError: when ``zoom`` is not a finite factor >= 1, or the crop has no area.
    """
    if not math.isfinite(zoom) or zoom < 1.0:
        raise ValueError(f"zoom must be a finite factor >= 1.0, got {zoom!r}")
    left = top = 0
    if crop is not None:
        x, y, w, h = crop
        if w <= 0 or h <= 0:
            raise ValueError(f"crop width and height must be positive, got {crop!r}")
        left, top = min(max(x, 0), img.width - 1), min(max(y, 0), img.height - 1)
        img = img.crop((left, top, min(max(x + w, left + 1), img.width), min(max(y + h, top + 1), img.height)))
    if zoom > 1.0:
        w, h = max(1, round(img.width / zoom)), max(1, round(img.height / zoom))
        dx, dy = (img.width - w) // 2, (img.height - h) // 2
        img = img.crop((dx, dy, dx + w, dy + h))
        left, top = left + dx, top + dy
    return img, (left, top)


def label_boxes(
    img: Image.Image, boxes: Iterable[tuple[str, tuple[int, int, int, int]]], origin: tuple[int, int] = (0, 0)
) -> Image.Image:
    """Outline each box (moved by ``origin``) and write its id in the corner: which shape is which."""
    from PIL import ImageDraw

    from .media.text import find_font, load_font

    out = img.convert("RGBA").copy()
    draw = ImageDraw.Draw(out)
    size = max(10, min(48, min(out.width, out.height) // 8))
    font = load_font(find_font("id"), size)
    ox, oy = origin
    for box_id, (bx0, by0, bx1, by1) in boxes:
        x0, y0, x1, y1 = max(0, bx0 - ox), max(0, by0 - oy), min(out.width, bx1 - ox), min(out.height, by1 - oy)
        if x1 <= x0 or y1 <= y0:
            continue
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(255, 64, 64, 255), width=2)
        label_w = draw.textlength(box_id, font=font)
        draw.rectangle((x0, y0, x0 + label_w + 6, y0 + size + 4), fill=(255, 64, 64, 235))
        draw.text((x0 + 3, y0 + 1), box_id, font=font, fill=(255, 255, 255, 255))
    return out


def region_boxes(
    img: Image.Image, *, threshold: int = 32, min_area: int = 16, max_regions: int = 8
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Bounding boxes of the picture's distinct content regions, labelled ``r0``, ``r1``, ...

    The most common colour is taken as the background; every connected run of pixels
    that differs from it by more than ``threshold`` (summed over R, G and B) is one
    region. Regions smaller than ``min_area`` pixels are dropped, the largest
    ``max_regions`` are kept and named in size order. With no timeline to read layer
    ids from, this is what ``--ids`` can honestly show for a plain file.
    """
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    if arr.size == 0:
        return []
    colors, counts = np.unique(arr.reshape(-1, 3), axis=0, return_counts=True)
    background = colors[int(counts.argmax())]
    mask = np.abs(arr - background).sum(axis=2) > threshold
    labels, _ = ndimage.label(mask)
    found: list[tuple[int, tuple[int, int, int, int]]] = []
    for slice_y, slice_x in ndimage.find_objects(labels):
        box = (int(slice_x.start), int(slice_y.start), int(slice_x.stop), int(slice_y.stop))
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area >= min_area:
            found.append((area, box))
    found.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
    return [(f"r{index}", box) for index, (_, box) in enumerate(found[:max_regions])]


# ------------------------------------------------------------------------------------------ one-frame pops


def frame_difference(a: Image.Image, b: Image.Image) -> float:
    """Mean absolute luma difference (0..255) between two frames; the second is resized to the first."""
    from PIL import ImageChops, ImageStat

    left, right = a.convert("L"), b.convert("L")
    if left.size != right.size:
        right = right.resize(left.size)
    return float(ImageStat.Stat(ImageChops.difference(left, right)).mean[0])


@dataclass
class FramePop:
    """One frame that pops: it differs from both neighbours while they agree with each other.

    Attributes:
        frame: Zero-based index of the popping frame.
        t_s: Its time in seconds (0.0 when the fps is unknown).
        score: ``min(before, after) - across``: how isolated the change is.
        before: Mean difference from the previous frame.
        after: Mean difference from the next frame.
        across: Mean difference between the previous and the next frame.
    """

    frame: int
    t_s: float
    score: float
    before: float
    after: float
    across: float


@dataclass
class PopScan:
    """What a pop scan saw: the frames compared and the ones that popped.

    Attributes:
        frames: Number of frames compared.
        pops: The isolated one-frame changes, in order.
    """

    frames: int
    pops: list[FramePop]


def pop_frames(frames: Iterable[Image.Image], fps: float, threshold: float = 12.0, ratio: float = 2.0) -> PopScan:
    """One-frame pops in a sequence: frames that change in a single frame between still ones.

    A pop has a large difference to the frame before and after it while those two
    barely differ from each other (``across``); real motion keeps changing across,
    so it is not reported. A frame is a pop when ``min(before, after)`` is at least
    ``threshold`` (0..255 mean difference) and at least ``ratio`` times ``across``.
    """
    scan = PopScan(frames=0, pops=[])
    window: deque[Image.Image] = deque(maxlen=3)
    for index, frame in enumerate(frames):
        scan.frames += 1
        window.append(frame.convert("L"))
        if len(window) < 3:
            continue
        prev, current, following = window[0], window[1], window[2]
        before, after = frame_difference(prev, current), frame_difference(current, following)
        across = frame_difference(prev, following)
        weakest = min(before, after)
        if weakest >= threshold and weakest >= ratio * across:
            scan.pops.append(
                FramePop(
                    frame=index - 1,
                    t_s=round((index - 1) / fps, 3) if fps > 0 else 0.0,
                    score=round(weakest - across, 2),
                    before=round(before, 2),
                    after=round(after, 2),
                    across=round(across, 2),
                )
            )
    return scan


def _gray_frames(stream: IO[bytes], width: int, height: int) -> Iterator[Image.Image]:
    """Yield the raw 8-bit grey frames ffmpeg writes to ``stream``."""
    from PIL import Image

    size = width * height
    pending = b""
    while chunk := stream.read(size * 16):
        pending += chunk
        while len(pending) >= size:
            yield Image.frombytes("L", (width, height), pending[:size])
            pending = pending[size:]


def detect_pops(
    path: str, *, ffmpeg: str = "ffmpeg", width: int = 64, threshold: float = 12.0, ratio: float = 2.0
) -> dict[str, Any]:
    """Find one-frame pops in a video by comparing small consecutive frames.

    Every frame is decoded once at ``width`` pixels wide in one ffmpeg pass (grey,
    streamed, never a file per frame) and :func:`pop_frames` scores the triplets.
    The result is JSON-ready: ``path``, ``fps``, ``frames``, ``count`` and ``pops``
    (each :class:`FramePop` as a dict).

    Raises:
        ValueError: when ``width`` is not positive.
        RuntimeError: when ffprobe cannot read the file, or ffmpeg is missing or fails.
    """
    if width <= 0:
        raise ValueError(f"width must be positive, got {width!r}")
    spec = probe(path)
    if spec.width <= 0 or spec.height <= 0:
        raise RuntimeError(f"no usable video size in {path!r}")
    height = max(2, round(width * spec.height / spec.width / 2) * 2)
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        path,
        "-vf",
        f"scale={width}:{height},format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    with tempfile.TemporaryFile() as errors:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        except OSError as exc:
            raise RuntimeError(f"ffmpeg executable not available: {ffmpeg!r}: {exc}") from exc
        stdout = proc.stdout
        if stdout is None:  # pragma: no cover - PIPE always gives one
            raise RuntimeError("ffmpeg produced no output stream")
        scan = pop_frames(_gray_frames(stdout, width, height), spec.fps, threshold, ratio)
        code = proc.wait()
        if code != 0:
            errors.seek(0)
            detail = errors.read().decode(errors="replace").strip()[-400:] or f"exit code {code}"
            raise RuntimeError(f"ffmpeg failed to decode {path!r}: {detail}")
    return {
        "path": path,
        "fps": spec.fps,
        "frames": scan.frames,
        "count": len(scan.pops),
        "pops": [asdict(pop) for pop in scan.pops],
    }
