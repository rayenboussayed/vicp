"""Canvas board → Timeline: source mapping, placement, wires, repairs and validation."""

from __future__ import annotations

from typing import Any

import pytest

from vicp.core.schemas import AudioSource, ImageSource, TextSource, Timeline, VideoSource
from vicp.server.web.canvas_editor import (
    TimelineBoardBody,
    board_to_timeline,
    canvas_to_timeline_endpoint,
    validate_board_timeline,
)


def _nodes(*nodes: dict[str, Any]) -> list[dict[str, Any]]:
    return list(nodes)


def test_each_node_becomes_a_layer_with_its_frames_and_position() -> None:
    timeline = board_to_timeline(
        [{"id": "n1", "kind": "note", "text": "Hello", "start": 10, "end": 40, "x": 192, "y": 108}],
        [],
    )
    assert len(timeline.layers) == 1
    layer = timeline.layers[0]
    assert layer.id == "n1"
    assert (layer.start_f, layer.end_f) == (10, 40)
    assert timeline.duration_f == 40
    assert isinstance(layer.source, TextSource)
    assert layer.source.text == "Hello"
    # Board pixels land as fractions of the frame, anchored top-left like the board card.
    assert layer.transform.x == pytest.approx(0.1)
    assert layer.transform.y == pytest.approx(0.1)
    assert layer.transform.anchor == (0.0, 0.0)


def test_position_is_clamped_to_the_frame() -> None:
    layers = board_to_timeline([{"id": "a", "x": -50, "y": 5000}, {"id": "b", "x": "left", "y": None}], []).layers
    assert (layers[0].transform.x, layers[0].transform.y) == (0.0, 1.0)
    assert (layers[1].transform.x, layers[1].transform.y) == (0.0, 0.0)


def test_kinds_map_to_their_sources() -> None:
    layers = board_to_timeline(
        [
            {"id": "t", "kind": "text", "text": "Title"},
            {"id": "i", "kind": "image", "asset": "photo.png"},
            {"id": "c", "kind": "clip", "asset": "take.mp4"},
            {"id": "v", "kind": "voice", "asset": "line.wav"},
        ],
        [],
    ).layers
    assert isinstance(layers[0].source, TextSource)
    assert layers[1].source == ImageSource(asset="photo.png")
    assert layers[2].source == VideoSource(asset="take.mp4")
    assert layers[3].source == AudioSource(asset="line.wav")
    assert [layer.z for layer in layers] == [0, 1, 2, 3]


def test_media_without_an_asset_keeps_a_text_placeholder() -> None:
    layers = board_to_timeline(
        [
            {"id": "i", "kind": "image", "text": "a caption"},
            {"id": "c", "kind": "clip"},
            {"id": "v", "kind": "voice"},
            {"id": "o", "kind": "hologram", "asset": "x.png", "text": "hi"},
        ],
        [],
    ).layers
    assert all(isinstance(layer.source, TextSource) for layer in layers)
    sources = [layer.source for layer in layers]
    assert [source.text for source in sources if isinstance(source, TextSource)] == [
        "a caption",
        "clip c",
        "voice v",
        "hi",
    ]


def test_asset_fields_are_tried_in_order_and_capped() -> None:
    layers = board_to_timeline(
        [
            {"id": "a", "kind": "image", "src": "from-src.png"},
            {"id": "b", "kind": "image", "path": "from-path.png"},
            {"id": "c", "kind": "image", "url": "from-url.png"},
            {"id": "d", "kind": "image", "asset": "a" * 300},
            {"id": "e", "kind": "image", "asset": 7, "src": "fallback.png"},
        ],
        [],
    ).layers
    assets = [layer.source.asset for layer in layers if isinstance(layer.source, ImageSource)]
    assert assets == ["from-src.png", "from-path.png", "from-url.png", "a" * 200, "fallback.png"]


def test_a_blank_kind_reads_as_a_note() -> None:
    layer = board_to_timeline([{"id": "a", "kind": "  ", "text": "words"}], []).layers[0]
    assert isinstance(layer.source, TextSource)
    assert layer.source.text == "words"


def test_missing_frames_default_from_the_node_order() -> None:
    layers = board_to_timeline([{"id": "a"}, {"id": "b"}], []).layers
    assert [(layer.start_f, layer.end_f) for layer in layers] == [(0, 30), (30, 60)]


def test_one_missing_frame_side_extends_the_other() -> None:
    layers = board_to_timeline([{"id": "a", "start": 10}, {"id": "b", "end": 100}], []).layers
    assert [(layer.start_f, layer.end_f) for layer in layers] == [(10, 40), (70, 100)]


def test_non_numeric_frames_fall_back_to_the_order() -> None:
    layers = board_to_timeline(
        [
            {"id": "a", "start": "later", "end": ""},
            {"id": "b", "start": float("inf"), "end": float("nan")},
            {"id": "c", "start": True, "end": {"frame": 9}},
        ],
        [],
    ).layers
    assert [(layer.start_f, layer.end_f) for layer in layers] == [(0, 30), (30, 60), (60, 90)]


def test_inverted_and_negative_frames_are_clamped() -> None:
    layers = board_to_timeline([{"id": "a", "start": 40, "end": 10}, {"id": "b", "start": -5, "end": -1}], []).layers
    assert (layers[0].start_f, layers[0].end_f) == (40, 41)
    assert (layers[1].start_f, layers[1].end_f) == (0, 1)


def test_ids_are_unique_capped_and_never_blank() -> None:
    long = "x" * 80
    layers = board_to_timeline([{"id": long}, {"id": long}, {"id": "  "}], []).layers
    assert len(layers) == 3
    assert len(layers[0].id) == 64
    assert len(layers[1].id) == 64
    assert layers[0].id != layers[1].id
    assert layers[2].id == "node-2"


def test_a_wire_records_a_fade_hint_on_its_target() -> None:
    timeline = board_to_timeline(
        [{"id": "a"}, {"id": "b"}],
        [{"source": "a", "target": "b"}, {"source": "b", "target": "ghost"}],
    )
    assert timeline.layers[0].enter is None
    enter = timeline.layers[1].enter
    assert enter is not None
    assert (enter.type, enter.frames) == ("fade", 8)


def test_empty_board_is_a_one_frame_timeline() -> None:
    timeline = board_to_timeline([], [])
    assert timeline.layers == []
    assert timeline.duration_f == 1


def test_frame_size_and_fps_follow_the_schema_limits() -> None:
    high = board_to_timeline([], [], fps=999, width=1919, height=15)
    assert (high.fps, high.width, high.height) == (120, 1918, 16)
    low = board_to_timeline([], [], fps=0, width=8, height=99999)
    assert (low.fps, low.width, low.height) == (1, 16, 7680)


def test_the_dumped_timeline_round_trips() -> None:
    timeline = board_to_timeline(_nodes({"id": "a", "kind": "text", "text": "hi"}), [])
    assert Timeline.model_validate(timeline.model_dump(mode="json")) == timeline


def test_validate_accepts_a_clean_board() -> None:
    nodes = [{"id": "a", "start": 0, "end": 10}, {"id": "b"}]
    assert validate_board_timeline(nodes, [{"source": "a", "target": "b"}]) == []


def test_validate_reports_duplicates_inverted_frames_and_missing_wire_ends() -> None:
    nodes = [
        {"id": "a", "start": 0, "end": 10},
        {"id": "a", "start": 20, "end": 10},
        {"id": " ", "start": 0, "end": 5},
    ]
    wires = [{"source": "a", "target": "ghost"}, {"source": "nobody", "target": "a"}, {}]
    errors = validate_board_timeline(nodes, wires)
    assert "duplicate node id 'a'" in errors
    assert "node 'a' has inverted frames: end 10 <= start 20" in errors
    assert "node 2 has no id" in errors
    assert "wire a -> ghost: target 'ghost' is not a node" in errors
    assert "wire nobody -> a: source 'nobody' is not a node" in errors
    assert "wire ? -> ?: source '' is not a node" in errors
    assert "wire ? -> ?: target '' is not a node" in errors


def test_endpoint_returns_the_timeline_and_its_errors() -> None:
    result = canvas_to_timeline_endpoint(
        TimelineBoardBody(
            nodes=[{"id": "a", "start": 0, "end": 30}, {"id": "a"}],
            wires=[{"source": "a", "target": "ghost"}],
        )
    )
    assert len(result["timeline"]["layers"]) == 2
    assert result["timeline"]["duration_f"] == 60
    assert "duplicate node id 'a'" in result["errors"]
