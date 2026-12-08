"""Automated determinism check for rendered frames (OpenFilm audit P0, row #17).

Rendering the same frame range twice must produce the same picture. File bytes are a bad witness
(encoder settings, timestamps and container metadata can differ between identical runs), so every
frame is decoded with Pillow and hashed over its raw RGB pixels. The frame index is read from the
file name and encoded into the digest, so the digest identifies a frame as well as its content.

:func:`compare_runs` digests two runs, matches their frames by index and reports hash mismatches
and frames that are missing from either side. :func:`to_dict` turns the report into plain data
that a QC report can embed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

_DIGITS = re.compile(r"\d+")


@dataclass
class FrameDigest:
    """Content digest of one decoded frame.

    Attributes:
        index: Frame number encoded in the file name (``0`` when it has no digits).
        sha256: Hex digest of the frame index followed by the raw RGB pixel bytes.
        size: Frame ``(width, height)`` in pixels.
    """

    index: int
    sha256: str
    size: tuple[int, int]


def _frame_index(path: str) -> int:
    """Return the frame number encoded in ``path``'s stem, or ``0`` when it has no digits.

    The last run of digits is used because frame counters normally trail the name:
    ``scene2_0042.png`` is frame 42, not frame 2.
    """
    runs = _DIGITS.findall(Path(path).stem)
    return int(runs[-1]) if runs else 0


def digest_image(path: str) -> FrameDigest:
    """Decode ``path`` and hash its pixels together with its frame index.

    Pillow decodes the image and converts it to RGB, so two encoders writing the same picture
    produce the same digest while a single changed pixel changes it.

    Args:
        path: Image file to read.

    Returns:
        The frame's :class:`FrameDigest`.

    Raises:
        PIL.UnidentifiedImageError: When ``path`` is not a decodable image.
    """
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        size = rgb.size
        pixels = rgb.tobytes()
    index = _frame_index(path)
    hasher = hashlib.sha256(index.to_bytes(8, "big"))
    hasher.update(pixels)
    return FrameDigest(index=index, sha256=hasher.hexdigest(), size=size)


def digest_frames(paths: list[str]) -> list[FrameDigest]:
    """Digest every frame in ``paths``, preserving order."""
    return [digest_image(path) for path in paths]


@dataclass
class DeterminismReport:
    """Outcome of comparing two renders frame by frame.

    Attributes:
        ok: ``True`` when no frame differs and neither run has extra frames.
        checked: Number of frame pairs compared (indices present in both runs).
        mismatches: ``(index, first_hash, second_hash)`` for every compared pair whose hashes
            differ.
        missing: Frame indices that do not appear the same number of times in both runs.
    """

    ok: bool
    checked: int
    mismatches: list[tuple[int, str, str]]
    missing: list[int]


def _hashes_by_index(digests: list[FrameDigest]) -> dict[int, list[str]]:
    """Group hashes by frame index, keeping occurrence order."""
    grouped: dict[int, list[str]] = {}
    for frame in digests:
        grouped.setdefault(frame.index, []).append(frame.sha256)
    return grouped


def compare_runs(first: list[str], second: list[str]) -> DeterminismReport:
    """Compare two runs of the same frame range, frame by frame.

    Frames are matched by the index encoded in their file names, so a frame missing in the middle
    of a run is reported as missing instead of shifting every later comparison. Repeated indices
    are compared in occurrence order. Two empty runs pass with nothing checked.

    Args:
        first: Frame files of the first run.
        second: Frame files of the second run.

    Returns:
        A :class:`DeterminismReport`; ``ok`` is ``True`` only when both runs hold the same frames
        with identical pixels.
    """
    first_grouped = _hashes_by_index(digest_frames(first))
    second_grouped = _hashes_by_index(digest_frames(second))
    mismatches: list[tuple[int, str, str]] = []
    missing: list[int] = []
    checked = 0
    for index in sorted(first_grouped.keys() | second_grouped.keys()):
        first_hashes = first_grouped.get(index, [])
        second_hashes = second_grouped.get(index, [])
        for first_hash, second_hash in zip(first_hashes, second_hashes, strict=False):
            checked += 1
            if first_hash != second_hash:
                mismatches.append((index, first_hash, second_hash))
        if len(first_hashes) != len(second_hashes):
            missing.append(index)
    return DeterminismReport(
        ok=not mismatches and not missing,
        checked=checked,
        mismatches=mismatches,
        missing=missing,
    )


def to_dict(report: DeterminismReport) -> dict[str, object]:
    """Serialise ``report`` to a JSON-friendly dict."""
    return {
        "ok": report.ok,
        "checked": report.checked,
        "mismatches": [
            {"index": index, "first": first_hash, "second": second_hash}
            for index, first_hash, second_hash in report.mismatches
        ],
        "missing": list(report.missing),
    }
