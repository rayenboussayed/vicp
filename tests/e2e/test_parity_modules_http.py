"""E2E parity: the newest parity modules over HTTP where a route exists, directly where none does.

``/api/editors/keyframes/evaluate`` is the only exposed route among these modules, so the
keyframe easing names round-trip through the real FastAPI app; duration kinds, the frame(t)
page protocol, the SVG subtree cache, compound flattening and CSS placement are exercised
through their core functions with realistic inputs.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core import compound, css_transform, duration, frame_protocol, svg_scene
from vicp.core.config import Settings
from vicp.core.schemas import Layer, Timeline
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


@pytest.mark.parametrize(
    ("easing", "expected"),
    [
        # 0 -> 10 over one second, sampled at t = 0, 0.25, 0.5, 0.75 (fps 4).
        ("spring", [0.0, 6.875035, 9.512377, 9.937613]),
        ("cubic_bezier", [0.0, 4.085106, 8.024034, 9.60459]),
    ],
)
def test_keyframes_named_easing_over_http(client: TestClient, easing: str, expected: list[float]) -> None:
    """The keyframes endpoint interpolates the parameterised easing names without errors."""
    r = client.post(
        "/api/editors/keyframes/evaluate",
        json={
            "property_name": "x",
            "keyframes": [{"t": 0.0, "value": 0.0, "easing": easing}, {"t": 1.0, "value": 10.0}],
            "t": 0.5,
            "duration_s": 1.0,
            "fps": 4,
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["errors"] == []
    assert data["value"] == pytest.approx(expected[2], abs=1e-4)
    assert [frame for frame, _ in data["frames"]] == [0, 1, 2, 3]
    assert [value for _, value in data["frames"]] == pytest.approx(expected, abs=1e-4)


def test_parity_modules_over_http(client: TestClient) -> None:
    """duration, frame_protocol, SubtreeCache, compound and css_transform are all reachable over HTTP."""
    resolved = client.post("/api/editors/duration/resolve", json={"kind": "frames", "value": 45, "fps": 30})
    assert resolved.status_code == 200, resolved.text
    assert resolved.json() == {"seconds": pytest.approx(1.5), "frames": 45}

    page = client.post(
        "/api/editors/frame-protocol/parse",
        json={"html": "<script>window.film={width:640,height:360,duration:2.5,ready:true}</script>"},
    )
    assert page.status_code == 200, page.text
    assert page.json() == {"width": 640, "height": 360, "duration_s": 2.5, "ready": True}

    reqs = client.post("/api/editors/frame-protocol/requests", json={"duration_s": 1.0, "fps": 10})
    assert reqs.status_code == 200, reqs.text
    assert reqs.json()["count"] == 10

    placement = client.post(
        "/api/editors/css/placement",
        json={"x": 0.5, "y": 0.25, "w": 0.5, "h": 0.5, "frame_w": 1000, "frame_h": 400},
    )
    assert placement.status_code == 200, placement.text
    assert "left: 500px" in placement.json()["style"]
    assert placement.json()["errors"] == []

    svg = client.post(
        "/api/editors/svg/render-cached",
        json=[{"tag": "svg", "attrs": {"width": "100"}, "children": [{"tag": "rect", "attrs": {"width": "10"}}]}],
    )
    assert svg.status_code == 200, svg.text
    assert svg.json()["stable"] is True
    assert svg.json()["stats"]["cache_hits"] > 0

    flat = client.post(
        "/api/editors/compound/flatten",
        json={
            "outer": {"fps": 30, "width": 320, "height": 180, "duration_f": 90, "layers": []},
            "nested": [
                {
                    "outer_id": "inner",
                    "at_f": 10,
                    "inner_timeline": {
                        "fps": 30,
                        "width": 320,
                        "height": 180,
                        "duration_f": 30,
                        "layers": [{"id": "a", "start_f": 0, "end_f": 10, "source": {"kind": "text", "text": "Hi"}}],
                    },
                }
            ],
        },
    )
    assert flat.status_code == 200, flat.text
    assert "inner/a" in [layer["id"] for layer in flat.json()["timeline"]["layers"]]


def test_duration_kinds_resolve_directly() -> None:
    """Duration kinds (no HTTP route): every kind resolves to seconds with realistic lengths."""
    voiceover = duration.from_audio(12.5)
    broll = duration.from_video(8.0)
    assert duration.resolve(voiceover, fps=30) == pytest.approx(12.5)
    assert duration.resolve(voiceover, fps=30, audio_s=13.25) == pytest.approx(13.25)
    assert duration.resolve(broll, fps=30, video_s=7.5) == pytest.approx(7.5)
    # A frame count is converted once at construction, so it survives another timeline fps.
    assert duration.resolve(duration.frames(45, 30), fps=60) == pytest.approx(1.5)
    assert duration.resolve(duration.auto(), fps=30, scene_total_s=20.0) == pytest.approx(20.0)
    mixed = duration.add(duration.seconds(2.0), duration.frames(30, 30))
    assert (mixed.kind, mixed.value) == ("seconds", pytest.approx(3.0))
    assert duration.sub(duration.from_audio(5.0), duration.from_audio(2.0)).kind == "from_audio"
    assert duration.to_frames(duration.seconds(1.0 / 3), 30) == 10
    assert duration.from_dict(duration.to_dict(duration.frames(45, 30))) == duration.frames(45, 30)
    with pytest.raises(ValueError, match="scene_total_s"):
        duration.resolve(duration.auto(), fps=30)


def test_frame_protocol_parses_and_plans_directly() -> None:
    """The frame(t) page protocol (no HTTP route): parse a stage, plan frames, validate them."""
    html = """<script>window.film = {
      width: 1080, height: 1920, duration: 1.5, ready: true,
    };</script>"""
    page = frame_protocol.parse_page_protocol(html)
    assert (page.width, page.height, page.duration_s, page.ready) == (1080, 1920, 1.5, True)

    export = frame_protocol.frame_requests(page.duration_s, 30.0)
    assert len(export) == 45
    assert export[0].t == 0.0
    assert export[-1].index == 44
    assert all(frame_protocol.validate_request(req, page) == [] for req in export)

    preview = frame_protocol.sample_requests(page.duration_s, 4, how="preview")
    assert [round(req.t, 3) for req in preview] == [0.0, 0.5, 1.0, 1.5]
    assert all(req.how == "preview" for req in preview)

    bad = frame_protocol.FrameRequest(t=2.0, how="bogus", index=-1)
    assert len(frame_protocol.validate_request(bad, page)) == 3

    prelude = frame_protocol.host_clock_prelude()
    assert "FILM_CLOCK" in prelude
    assert "Math.random = lcg" in prelude


def test_svg_subtree_cache_reuses_static_subtrees_directly() -> None:
    """The SVG subtree cache (no HTTP route): static subtrees hit on the second render."""
    leaf = svg_scene.rect(0, 0, 480, 270, fill="#101820")
    tree = svg_scene.svg(
        1920,
        1080,
        [
            svg_scene.group([leaf, svg_scene.text(24, 64, "{title}", size=48)]),
            svg_scene.group([leaf]),
        ],
    )
    cache = svg_scene.SubtreeCache()
    first = svg_scene.RenderStats()
    markup = cache.render(tree, first)
    assert markup == svg_scene.render(tree)
    assert first.frames == 1
    assert first.cache_misses >= 1

    second = svg_scene.RenderStats()
    assert cache.render(tree, second) == markup
    assert second.cache_hits >= 1
    assert second.cache_misses == 0

    dynamic = svg_scene.text(0, 0, "{title}")
    cache.put(dynamic, "<text/>")
    assert cache.get(dynamic) is None
    assert svg_scene.static_hash(svg_scene.group([leaf])) == svg_scene.static_hash(
        svg_scene.group([svg_scene.rect(0, 0, 480, 270, fill="#101820")])
    )


def _layer(layer_id: str, start_f: int, end_f: int, **update: object) -> Layer:
    data: dict[str, object] = {
        "id": layer_id,
        "start_f": start_f,
        "end_f": end_f,
        "source": {"kind": "color", "color": "#000000"},
        **update,
    }
    return Layer.model_validate(data)


def test_compound_flatten_expands_nested_film_directly() -> None:
    """Compound flattening (no HTTP route): a nested film becomes re-timed outer layers."""
    outer = Timeline(duration_f=120, layers=[_layer("bg", 0, 120)])
    inner = Timeline(
        duration_f=40,
        layers=[
            _layer("title", 4, 12, keyframes=[{"f": 2}, {"f": 10}], enter={"type": "pop", "frames": 6}),
        ],
    )
    nest = compound.NestedLayer("intro", inner, at_f=30, duration_f=None, speed=2.0)
    assert compound.validate([nest], outer) == []

    flat = compound.flatten(outer, [nest])
    assert [layer.id for layer in flat.layers] == ["bg", "intro/title"]
    title = flat.layers[1]
    assert (title.start_f, title.end_f) == (32, 36)
    assert [keyframe.f for keyframe in title.keyframes] == [1, 5]
    assert title.enter is not None and title.enter.frames == 3

    assert compound.map_time(nest, 30) == 0
    assert compound.map_time(nest, 34) == 8
    assert compound.map_time(nest, 29) is None
    data = compound.to_dict(nest)
    assert data["outer_id"] == "intro"
    assert data["speed"] == 2.0
    assert isinstance(data["inner_timeline"], dict)
    assert data["inner_timeline"]["duration_f"] == 40


def test_css_transform_places_a_layer_directly() -> None:
    """CSS placement (no HTTP route): fractions become px declarations on a clip snippet."""
    layer = Layer.model_validate(
        {
            "id": "card",
            "start_f": 0,
            "end_f": 60,
            "z": 40,
            "source": {"kind": "color", "color": "#ff8800"},
            "transform": {"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.25, "rotation": -15.0, "opacity": 0.8},
        }
    )
    p = css_transform.from_layer(layer, 1920, 1080)
    assert (p.left, p.top, p.width, p.height) == ("480px", "540px", "960px", "270px")
    assert p.rotate == "-15deg"
    assert p.z == 40.0
    assert css_transform.validate(p) == []

    style = css_transform.to_style(p)
    assert "transform: translateZ(40px) rotateX(0deg) rotateY(0deg) rotate(-15deg)" in style
    assert style.endswith("opacity: 0.8")

    html = css_transform.apply_to_clip_html('<div class="clip" style="left:0px">hello</div>', p)
    assert 'style="left:0px"' not in html
    assert style in html
    assert "hello" in html
