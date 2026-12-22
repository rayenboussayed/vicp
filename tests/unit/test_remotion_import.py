"""Unit tests for the Remotion-style JSON composition import."""

from __future__ import annotations

import pytest

from vicp.core.remotion_import import composition_to_timeline
from vicp.core.schemas import ImageSource, TextSource, VideoSource


def _composition() -> dict[str, object]:
    return {
        "fps": 30,
        "durationInFrames": 90,
        "width": 640,
        "height": 360,
        "backgroundColor": "#000000",
        "sequences": [
            {
                "from": 0,
                "durationInFrames": 30,
                "element": {"type": "text", "text": "Hi", "size": 0.2, "x": 0.25, "y": 0.75},
            },
            {"from": 30, "durationInFrames": 30, "element": {"type": "image", "src": "photo.png"}},
            {
                "from": 60,
                "durationInFrames": 30,
                "element": {"type": "video", "src": "clip.mp4", "startFrom": 15, "muted": True},
            },
            {
                "from": 0,
                "durationInFrames": 90,
                "element": {"type": "audio", "src": "voice.wav", "volumeDb": -3, "role": "voice"},
            },
        ],
    }


def test_sequences_map_to_layers_and_audio() -> None:
    tl = composition_to_timeline(_composition())
    assert (tl.fps, tl.width, tl.height, tl.duration_f, tl.background) == (30, 640, 360, 90, "#000000")
    text, image, video = tl.layers
    assert text.id == "text-0" and (text.start_f, text.end_f) == (0, 30)
    assert isinstance(text.source, TextSource) and text.source.text == "Hi" and text.source.size == 0.2
    assert (text.transform.x, text.transform.y) == (0.25, 0.75)
    assert isinstance(image.source, ImageSource) and image.source.asset == "photo.png"
    assert isinstance(video.source, VideoSource)
    assert (video.source.start_s, video.source.end_s, video.source.audio) == (0.5, 1.5, False)
    track = tl.audio[0]
    assert (track.asset, track.start_f, track.role, track.volume_db, track.duration_s) == (
        "voice.wav",
        0,
        "voice",
        -3.0,
        3.0,
    )


def test_solid_and_shape_elements() -> None:
    tl = composition_to_timeline(
        {
            "durationInFrames": 30,
            "sequences": [
                {"from": 0, "durationInFrames": 30, "element": {"type": "solid", "color": "#112233"}},
                {
                    "from": 0,
                    "durationInFrames": 15,
                    "element": {"type": "shape", "shape": "circle", "width": 0.3, "height": 0.2, "x": 0.25},
                },
            ],
        }
    )
    solid, shape = tl.layers
    assert solid.source.kind == "color" and solid.source.color == "#112233"
    assert shape.source.kind == "shape" and shape.source.shape == "circle"
    assert (shape.source.width, shape.source.height) == (0.3, 0.2)
    assert shape.transform.x == 0.25


def test_defaults_and_duration_extension() -> None:
    tl = composition_to_timeline(
        {
            "durationInFrames": 10,
            "sequences": [{"from": 5, "durationInFrames": 20, "element": {"type": "image", "src": "a.png"}}],
        }
    )
    assert tl.fps == 30 and (tl.width, tl.height) == (1920, 1080)
    assert tl.duration_f == 25  # the sequence runs past the composition duration


def test_invalid_compositions_raise() -> None:
    with pytest.raises(ValueError, match="durationInFrames"):
        composition_to_timeline({})
    with pytest.raises(ValueError, match="not an object"):
        composition_to_timeline({"durationInFrames": 10, "sequences": ["x"]})
    with pytest.raises(ValueError, match="from >= 0"):
        composition_to_timeline(
            {"durationInFrames": 10, "sequences": [{"from": -1, "durationInFrames": 5, "element": {}}]}
        )
    with pytest.raises(ValueError, match="element must be an object"):
        composition_to_timeline(
            {"durationInFrames": 10, "sequences": [{"from": 0, "durationInFrames": 5, "element": "x"}]}
        )
    with pytest.raises(ValueError, match="unsupported element type 'sparkles'"):
        composition_to_timeline(
            {"durationInFrames": 10, "sequences": [{"from": 0, "durationInFrames": 5, "element": {"type": "sparkles"}}]}
        )


def test_empty_sequences_use_the_composition_duration() -> None:
    tl = composition_to_timeline({"durationInFrames": 48, "sequences": []})
    assert tl.duration_f == 48 and tl.layers == [] and tl.audio == []
