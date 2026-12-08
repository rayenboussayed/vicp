"""Audio spectrum bands: FFT grouping, per-frame slicing and SVG bars."""

from __future__ import annotations

import math
from xml.etree import ElementTree

import numpy as np
import pytest

from vicp.core.spectrum import SpectrumFrame, frames, spectrum_bands, to_dict, to_svg

RATE = 16000
BANDS = 32
SVG_NS = "{http://www.w3.org/2000/svg}"


def _sine(freq: float, seconds: float = 1.0, rate: int = RATE, amplitude: float = 0.8) -> list[float]:
    """A pure sine wave as float samples."""
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).tolist()


def test_sine_peaks_in_band_containing_its_frequency() -> None:
    bars, freqs = spectrum_bands(_sine(440.0), RATE)
    assert len(bars) == len(freqs) == BANDS
    peak = bars.index(max(bars))
    nearest = min(range(len(freqs)), key=lambda i: abs(math.log(freqs[i] / 440.0)))
    assert peak == nearest
    assert bars[peak] == pytest.approx(1.0)
    assert bars[peak] > bars[peak - 1]
    assert bars[peak] > bars[peak + 1]


def test_silence_gives_zero_bars() -> None:
    bars, freqs = spectrum_bands([0.0] * RATE, RATE)
    assert bars == [0.0] * BANDS
    assert len(freqs) == BANDS


def test_bars_are_normalised_to_unit_range() -> None:
    bars, _ = spectrum_bands(_sine(1000.0), RATE)
    assert all(0.0 <= value <= 1.0 for value in bars)
    assert max(bars) == pytest.approx(1.0)


def test_frames_slice_per_video_frame_with_timestamps() -> None:
    result = frames(_sine(100.0, seconds=1.0, rate=1000), rate=1000, fps=10, bands=8)
    assert len(result) == 10
    assert [frame.timestamp_s for frame in result] == pytest.approx([i / 10 for i in range(10)])
    assert all(len(frame.bars) == len(frame.freqs) == 8 for frame in result)
    assert all(0.0 <= frame.rms <= 1.0 for frame in result)


def test_frames_keep_a_trailing_partial_frame() -> None:
    result = frames([0.5] * 105, rate=100, fps=10)
    assert len(result) == 11
    assert result[-1].timestamp_s == pytest.approx(1.0)
    assert result[-1].rms == pytest.approx(0.5)


def test_frames_never_slice_below_one_sample() -> None:
    result = frames([0.5, -0.5, 0.5], rate=2, fps=30)
    assert [frame.timestamp_s for frame in result] == [0.0, 0.5, 1.0]
    assert all(frame.rms == pytest.approx(0.5) for frame in result)


def test_frames_of_empty_clip() -> None:
    assert frames([], RATE) == []


def test_rms_is_the_frame_level() -> None:
    result = frames([1.0] * 100, rate=100, fps=10)
    assert all(frame.rms == pytest.approx(1.0) for frame in result)


def test_to_svg_has_one_rect_per_band() -> None:
    frame = frames(_sine(440.0), RATE, fps=1, bands=16)[0]
    markup = to_svg(frame, width=640, height=200, color="#ff0000")
    root = ElementTree.fromstring(markup)
    assert root.tag == f"{SVG_NS}svg"
    assert root.attrib["viewBox"] == "0 0 640 200"
    rects = root.findall(f"{SVG_NS}rect")
    assert len(rects) == 16
    assert {r.attrib["fill"] for r in rects} == {"#ff0000"}
    # mirrored around the vertical middle: every bar is centred on y = height / 2
    for rect in rects:
        assert float(rect.attrib["y"]) + float(rect.attrib["height"]) / 2 == pytest.approx(100.0)
        assert 0.0 <= float(rect.attrib["x"]) <= 640.0
    assert markup == to_svg(frame, width=640, height=200, color="#ff0000")


def test_to_svg_clamps_out_of_range_bars() -> None:
    frame = SpectrumFrame([2.0, -1.0], [100.0, 200.0], 0.0, 0.0)
    rects = ElementTree.fromstring(to_svg(frame, width=100, height=100)).findall(f"{SVG_NS}rect")
    assert float(rects[0].attrib["height"]) == pytest.approx(100.0)
    assert float(rects[1].attrib["height"]) == pytest.approx(0.0)


def test_to_svg_empty_frame() -> None:
    root = ElementTree.fromstring(to_svg(SpectrumFrame([], [], 0.0, 0.0)))
    assert root.findall(f"{SVG_NS}rect") == []


def test_to_dict_copies_lists() -> None:
    frame = SpectrumFrame([0.5, 1.0], [100.0, 200.0], 0.25, 0.5)
    data = to_dict(frame)
    assert data == {"bars": [0.5, 1.0], "freqs": [100.0, 200.0], "rms": 0.25, "timestamp_s": 0.5}
    assert data["bars"] is not frame.bars
    assert data["freqs"] is not frame.freqs


def test_short_input_still_returns_all_bands() -> None:
    bars, freqs = spectrum_bands([1.0, -1.0], RATE, bands=8)
    assert len(bars) == len(freqs) == 8
    assert sum(bars) > 0.0


def test_empty_input_gives_empty_results() -> None:
    assert spectrum_bands([], RATE) == ([], [])


@pytest.mark.parametrize("rate", [0, -1])
def test_invalid_rate_raises(rate: int) -> None:
    with pytest.raises(ValueError, match="rate"):
        spectrum_bands([0.0, 1.0], rate)
    with pytest.raises(ValueError, match="rate"):
        frames([0.0, 1.0], rate)


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError, match="bands"):
        spectrum_bands([0.0], RATE, bands=0)
    with pytest.raises(ValueError, match="fmin"):
        spectrum_bands([0.0], RATE, fmin=0.0)
    with pytest.raises(ValueError, match="fmin"):
        spectrum_bands([0.0], RATE, fmin=100.0, fmax=50.0)
    with pytest.raises(ValueError, match="fps"):
        frames([0.0], RATE, fps=0)
