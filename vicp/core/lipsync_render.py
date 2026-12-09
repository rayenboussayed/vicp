"""Deterministic mouth-animation renderer over a still portrait (OpenMontage #57).

Turns a :class:`~vicp.core.avatar.LipSyncPlan` into actual pictures instead of only a bundle:
:func:`mouth_states` derives one mouth pose per frame from the audio envelope, :func:`render`
draws the mouth on every frame of the plan over a still portrait and saves the PNG sequence,
and :func:`ffmpeg_args` builds the command that muxes the frames back with the audio.

Pure Python and numpy arithmetic; only Pillow draws. No model and no randomness, so the same
plan, portrait and audio always produce the same frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from vicp.core.avatar import LipSyncPlan

# Dark lip tone, and the mouth width range: narrow when closed, wide when open,
# with 1.0 (the neutral width) at half openness.
_MOUTH_COLOR = (70, 25, 25)
_WIDTH_CLOSED = 0.6
_WIDTH_OPEN = 1.4
# The ffmpeg image-sequence pattern; frames are saved as frame_00000.png, ...
_FRAME_PATTERN = "frame_%05d.png"


@dataclass
class MouthState:
    """Mouth pose of one rendered frame.

    Attributes:
        openness: How far the mouth is open, 0 (closed) to 1 (fully open).
        width_scale: Horizontal scale of the mouth ellipse: 0.6 closed, 1.0 at
            half open, 1.4 fully open.
        at_s: Timestamp of the frame in seconds.
    """

    openness: float
    width_scale: float
    at_s: float


def _mono(samples: NDArray[np.number]) -> NDArray[np.float64]:
    """Collapse ``(n, channels)`` audio to mono by averaging channels; other shapes flatten."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 2:
        mono: NDArray[np.float64] = values.mean(axis=1)
        return mono
    return values.reshape(-1)


def mouth_states(samples: NDArray[np.number], rate: int, fps: int = 30, *, smoothing: float = 0.3) -> list[MouthState]:
    """Derive one mouth pose per video frame from the audio envelope.

    Each frame covers ``rate / fps`` samples, its level is the RMS of that window, and the
    levels are normalised by the loudest frame, so ``openness`` spans 0..1 whatever the
    recording gain is. ``smoothing`` is the weight kept from the previous frame (an
    exponential moving average seeded closed): 0 follows the envelope exactly, values near 1
    move slowly. ``width_scale`` grows linearly with the smoothed level, from 0.6 (closed)
    through 1.0 (half open) to 1.4 (fully open).

    Returns ``round(duration_s * fps)`` states (at least one for non-empty audio), each
    timestamped at ``frame / fps``; empty audio gives ``[]``.

    Raises:
        ValueError: ``rate`` or ``fps`` is not positive, or ``smoothing`` is outside ``[0, 1)``.
    """
    if rate <= 0:
        raise ValueError(f"rate must be positive, got {rate}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")
    values = _mono(samples)
    if values.size == 0:
        return []
    step = rate / fps
    count = max(1, round(values.size / rate * fps))
    levels: list[float] = []
    for frame in range(count):
        start = min(values.size, round(frame * step))
        end = min(values.size, max(start + 1, round((frame + 1) * step)))
        window = values[start:end]
        levels.append(float(np.sqrt(np.mean(window**2))) if window.size else 0.0)
    loudest = max(levels)
    states: list[MouthState] = []
    previous = 0.0
    for frame, level in enumerate(levels):
        normalised = level / loudest if loudest > 0.0 else 0.0
        previous = smoothing * previous + (1.0 - smoothing) * normalised
        openness = min(1.0, max(0.0, previous))
        states.append(
            MouthState(
                openness=round(openness, 6),
                width_scale=round(_WIDTH_CLOSED + (_WIDTH_OPEN - _WIDTH_CLOSED) * openness, 6),
                at_s=round(frame / fps, 6),
            )
        )
    return states


@dataclass
class LipSyncRender:
    """A rendered mouth-animation frame sequence.

    Attributes:
        frames: PNG paths, one per frame, in playback order.
        fps: Frame rate of the sequence.
        output: ffmpeg image-sequence pattern the frames follow
            (``frame_%05d.png`` inside the output directory), ready for
            :func:`ffmpeg_args`.
    """

    frames: list[str]
    fps: int
    output: str


def _default_mouth_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Mouth box of a portrait, in its lower-centre third.

    The box is a third of the portrait width and a tenth of its height, centred
    horizontally and at two-thirds of the height, where a mouth sits on a
    head-and-shoulders portrait. Clamped to the image so it is always valid.
    """
    box_w = max(2, width // 3)
    box_h = max(2, height // 10)
    cx, cy = width // 2, 2 * height // 3
    return (
        max(0, cx - box_w // 2),
        max(0, cy - box_h // 2),
        min(width, cx + box_w // 2),
        min(height, cy + box_h // 2),
    )


def _mouth_box(size: tuple[int, int], mouth_box: tuple[int, int, int, int] | None) -> tuple[int, int, int, int]:
    """Validated mouth box for a portrait of ``size``: the given one or the default."""
    width, height = size
    if width < 1 or height < 1:
        raise ValueError(f"portrait must be non-empty, got {width}x{height}")
    box = mouth_box if mouth_box is not None else _default_mouth_box(width, height)
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"mouth_box {box} must fit inside the {width}x{height} portrait")
    return box


def _mouth_ellipse(box: tuple[int, int, int, int], state: MouthState) -> tuple[int, int, int, int] | None:
    """Ellipse bounds of ``state`` inside ``box``, or ``None`` for a closed mouth."""
    left, top, right, bottom = box
    cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
    # Scale against the widest pose so width_scale 1.4 exactly fills the box.
    half_w = (right - left) / 2.0 * state.width_scale / _WIDTH_OPEN
    half_h = (bottom - top) / 2.0 * min(max(state.openness, 0.0), 1.0)
    # Pillow's ellipse includes its bounding-box edges, so the far edges stop one
    # pixel short of right/bottom to keep every drawn pixel inside the box.
    ellipse = (
        max(left, round(cx - half_w)),
        max(top, round(cy - half_h)),
        min(right - 1, round(cx + half_w)),
        min(bottom - 1, round(cy + half_h)),
    )
    if ellipse[2] <= ellipse[0] or ellipse[3] <= ellipse[1]:
        return None
    return ellipse


def render(
    plan: LipSyncPlan,
    portrait: str,
    samples: NDArray[np.number],
    rate: int,
    out_dir: str,
    *,
    mouth_box: tuple[int, int, int, int] | None = None,
    fps: int = 30,
) -> LipSyncRender:
    """Draw the mouth animation of ``plan`` over a still ``portrait``, one PNG per frame.

    The plan's frame span is authoritative: ``end_f - start_f`` frames are written to
    ``out_dir`` as ``frame_00000.png``, ``frame_00001.png``...  Mouth poses come from
    :func:`mouth_states` at ``fps``; when the audio is shorter than the plan the last pose is
    held, when it is longer the extra poses are ignored. Stale ``frame_*.png`` files from an
    earlier render are removed first, so the sequence always matches the returned ``frames``.

    The mouth is a dark ellipse whose height follows ``openness`` and whose width follows
    ``width_scale``. Without ``mouth_box`` it is drawn in the lower-centre third of the
    portrait: a box a third of the portrait width and a tenth of its height, centred
    horizontally and at two-thirds of the height.

    Args:
        plan: Lip-sync plan; validated with :meth:`LipSyncPlan.validate`.
        portrait: Path to the still portrait image.
        samples: Decoded audio, mono ``(n,)`` or multichannel ``(n, channels)``.
        rate: Sample rate of ``samples`` in Hz.
        out_dir: Directory that receives the PNG sequence.
        mouth_box: ``(left, top, right, bottom)`` mouth area in pixels, inside the portrait;
            derived from the portrait when omitted.
        fps: Frame rate of the rendered sequence.

    Returns:
        The rendered sequence, ready for :func:`ffmpeg_args`.

    Raises:
        ValueError: The plan is invalid, the portrait cannot be read, the audio is empty, or
            ``mouth_box`` does not fit inside the portrait.
    """
    errors = plan.validate()
    if errors:
        raise ValueError(f"invalid lip-sync plan: {'; '.join(errors)}")
    path = Path(portrait)
    if not path.is_file():
        raise ValueError(f"portrait not found: {portrait}")
    try:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
    except OSError as exc:
        raise ValueError(f"cannot read portrait {portrait!r}: {exc}") from exc
    box = _mouth_box(image.size, mouth_box)
    states = mouth_states(samples, rate, fps)
    if not states:
        raise ValueError("audio has no samples")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("frame_*.png"):
        stale.unlink()
    frames: list[str] = []
    for index in range(plan.end_f - plan.start_f):
        state = states[min(index, len(states) - 1)]
        frame = image.copy()
        ellipse = _mouth_ellipse(box, state)
        if ellipse is not None:
            ImageDraw.Draw(frame).ellipse(ellipse, fill=_MOUTH_COLOR)
        frame_path = out / f"frame_{index:05d}.png"
        frame.save(frame_path, format="PNG")
        frames.append(str(frame_path))
    return LipSyncRender(frames=frames, fps=fps, output=str(out / _FRAME_PATTERN))


def ffmpeg_args(render: LipSyncRender, audio_path: str, out: str) -> list[str]:
    """ffmpeg command that muxes the frames of ``render`` with ``audio_path`` into ``out``.

    The image sequence is read at ``render.fps`` from ``render.output``, encoded as
    H.264/yuv420p, the audio as AAC, and the result is cut to the shorter of the two streams.
    """
    return [
        "ffmpeg",
        "-y",
        "-framerate",
        str(render.fps),
        "-start_number",
        "0",
        "-i",
        render.output,
        "-i",
        audio_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        out,
    ]
