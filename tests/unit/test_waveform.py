"""Waveform peaks for the editor timeline: bucketing, SVG bars and ffmpeg decode."""

from __future__ import annotations

import shutil
import subprocess
from xml.etree import ElementTree

import numpy as np
import pytest

from vicp.core.waveform import Peaks, decode_peaks, from_samples, to_dict, to_svg


def test_from_samples_silence() -> None:
    peaks = from_samples([0] * 1000, buckets=10)
    assert peaks.buckets == 10
    assert peaks.min_values == [0.0] * 10
    assert peaks.max_values == [0.0] * 10
    assert peaks.duration_s == 0.0


def test_from_samples_ramp() -> None:
    samples = [-1.0 + 2.0 * i / 99 for i in range(100)]
    peaks = from_samples(samples, buckets=4)
    assert peaks.buckets == 4
    assert len(peaks.min_values) == len(peaks.max_values) == 4
    assert peaks.min_values[0] < peaks.min_values[-1]
    assert peaks.max_values[0] < peaks.max_values[-1]
    assert peaks.max_values[-1] == pytest.approx(1.0)
    assert all(-1.0 <= v <= 1.0 for v in peaks.min_values + peaks.max_values)


def test_from_samples_int16_scaling_and_clamping() -> None:
    # ints are 16-bit PCM: full scale is 32768, and out-of-range values clamp.
    peaks = from_samples([-32768, 16384, 40000, -40000], buckets=4)
    assert peaks.min_values == pytest.approx([-1.0, 0.5, 1.0, -1.0])
    assert peaks.max_values == pytest.approx([-1.0, 0.5, 1.0, -1.0])
    assert from_samples([5.0, -5.0], buckets=1).max_values == [1.0]
    assert from_samples([5.0, -5.0], buckets=1).min_values == [-1.0]


def test_from_samples_empty() -> None:
    assert from_samples([], buckets=10) == Peaks([], [], 0, 0.0)


def test_from_samples_clamps_buckets_to_samples() -> None:
    peaks = from_samples([0.5, -0.5, 1.0], buckets=100)
    assert peaks.buckets == 3
    assert peaks.min_values == [0.5, -0.5, 1.0]
    assert peaks.max_values == [0.5, -0.5, 1.0]


def test_from_samples_rejects_zero_buckets() -> None:
    with pytest.raises(ValueError, match="buckets"):
        from_samples([0.1], buckets=0)


def test_to_svg_is_valid_svg_with_one_bar_per_bucket() -> None:
    peaks = from_samples([0.5, -0.5] * 10, buckets=5)
    svg = to_svg(peaks, width=100, height=40, color="#ff0000")
    root = ElementTree.fromstring(svg)
    assert root.tag.endswith("svg")
    assert root.attrib["viewBox"] == "0 0 100 40"
    rects = root.findall("{http://www.w3.org/2000/svg}rect")
    assert len(rects) == 5
    assert {r.attrib["fill"] for r in rects} == {"#ff0000"}
    # symmetric signal: every bar is centred on the middle of the frame
    for rect in rects:
        assert float(rect.attrib["y"]) + float(rect.attrib["height"]) / 2 == pytest.approx(20.0)
    assert svg == to_svg(peaks, width=100, height=40, color="#ff0000")


def test_to_svg_empty_peaks() -> None:
    svg = to_svg(from_samples([], buckets=5))
    assert ElementTree.fromstring(svg).findall("{http://www.w3.org/2000/svg}rect") == []


def test_to_dict() -> None:
    peaks = from_samples([0.25, -0.25], buckets=2)
    data = to_dict(peaks)
    assert data == {
        "min_values": [0.25, -0.25],
        "max_values": [0.25, -0.25],
        "buckets": 2,
        "duration_s": 0.0,
    }
    # the lists are copies, not the dataclass's own
    assert isinstance(data["min_values"], list) and data["min_values"] is not peaks.min_values


def test_decode_peaks_missing_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        decode_peaks("clip.mp4")


def test_decode_peaks_ffmpeg_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, b"", b"boom")
    )
    with pytest.raises(RuntimeError, match="boom"):
        decode_peaks("clip.mp4")


def test_decode_peaks_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def fail(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise OSError("cannot exec")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="cannot exec"):
        decode_peaks("clip.mp4")


def test_decode_peaks_reads_mono_s16le(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    pcm = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, pcm, b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    peaks = decode_peaks("clip.mp4", buckets=4)
    cmd = commands[0]
    assert cmd[:2] == ["/usr/bin/ffmpeg", "-nostdin"]
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert cmd[cmd.index("-ar") + 1] == "8000"
    assert cmd[cmd.index("-f") + 1] == "s16le"
    assert peaks.buckets == 4
    assert peaks.duration_s == pytest.approx(4 / 8000)
    assert peaks.max_values[1] == pytest.approx(0.5)
    assert peaks.min_values[2] == pytest.approx(-0.5)
