"""Determinism check: pixel digests, run comparison and report serialisation."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from vicp.core.determinism import (
    DeterminismReport,
    compare_runs,
    digest_frames,
    digest_image,
    to_dict,
)


def _save(
    folder: Path,
    index: int,
    color: tuple[int, int, int] = (10, 20, 30),
    compress_level: int = 6,
) -> str:
    """Write a tiny 4x3 PNG named after ``index`` and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"frame_{index:04d}.png"
    Image.new("RGB", (4, 3), color).save(path, compress_level=compress_level)
    return str(path)


def _run(folder: Path, count: int) -> list[str]:
    """Write ``count`` identical-content frames and return their paths."""
    return [_save(folder, index) for index in range(count)]


def test_digest_image_reads_index_and_size(tmp_path: Path) -> None:
    path = _save(tmp_path, 7)
    digest = digest_image(path)
    assert digest.index == 7
    assert digest.size == (4, 3)
    assert len(digest.sha256) == 64
    assert digest == digest_image(path)


def test_digest_image_without_digits_uses_index_zero(tmp_path: Path) -> None:
    path = tmp_path / "frame.png"
    Image.new("RGB", (2, 2)).save(path)
    assert digest_image(str(path)).index == 0


def test_digest_image_hashes_pixels_not_file_bytes(tmp_path: Path) -> None:
    first = _save(tmp_path / "a", 0, compress_level=0)
    second = _save(tmp_path / "b", 0, compress_level=9)
    assert Path(first).read_bytes() != Path(second).read_bytes()
    assert digest_image(first).sha256 == digest_image(second).sha256


def test_digest_image_changed_pixel_changes_hash(tmp_path: Path) -> None:
    first = _save(tmp_path / "a", 0, color=(0, 0, 0))
    second = _save(tmp_path / "b", 0, color=(0, 0, 1))
    assert digest_image(first).sha256 != digest_image(second).sha256


def test_index_is_encoded_in_hash(tmp_path: Path) -> None:
    first = _save(tmp_path / "a", 1)
    second = _save(tmp_path / "b", 2)
    assert Path(first).read_bytes() == Path(second).read_bytes()
    assert digest_image(first).sha256 != digest_image(second).sha256


def test_digest_frames_preserves_order(tmp_path: Path) -> None:
    assert [digest.index for digest in digest_frames(_run(tmp_path, 3))] == [0, 1, 2]


def test_compare_runs_identical_passes(tmp_path: Path) -> None:
    report = compare_runs(_run(tmp_path / "first", 3), _run(tmp_path / "second", 3))
    assert report == DeterminismReport(ok=True, checked=3, mismatches=[], missing=[])


def test_compare_runs_one_changed_pixel_fails_with_index(tmp_path: Path) -> None:
    first = _run(tmp_path / "first", 3)
    second = _run(tmp_path / "second", 3)
    second[1] = _save(tmp_path / "second", 1, color=(255, 0, 0))
    report = compare_runs(first, second)
    assert report.ok is False
    assert report.checked == 3
    assert report.missing == []
    assert len(report.mismatches) == 1
    index, first_hash, second_hash = report.mismatches[0]
    assert index == 1
    assert first_hash == digest_image(first[1]).sha256
    assert second_hash == digest_image(second[1]).sha256
    assert first_hash != second_hash


def test_compare_runs_different_lengths_reports_missing(tmp_path: Path) -> None:
    report = compare_runs(_run(tmp_path / "first", 3), _run(tmp_path / "second", 2))
    assert report.ok is False
    assert report.checked == 2
    assert report.mismatches == []
    assert report.missing == [2]


def test_compare_runs_missing_middle_frame(tmp_path: Path) -> None:
    first = _run(tmp_path / "first", 3)
    second = _run(tmp_path / "second", 3)
    second.pop(1)
    report = compare_runs(first, second)
    assert report.mismatches == []
    assert report.checked == 2
    assert report.missing == [1]


def test_compare_runs_empty_input_passes() -> None:
    assert compare_runs([], []) == DeterminismReport(ok=True, checked=0, mismatches=[], missing=[])


def test_to_dict_is_json_friendly() -> None:
    report = DeterminismReport(ok=False, checked=2, mismatches=[(1, "aaa", "bbb")], missing=[2])
    data = to_dict(report)
    assert data == {
        "ok": False,
        "checked": 2,
        "mismatches": [{"index": 1, "first": "aaa", "second": "bbb"}],
        "missing": [2],
    }
    assert json.loads(json.dumps(data)) == data
