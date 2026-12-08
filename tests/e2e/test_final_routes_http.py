"""E2E: the final editor routes over a real ``TestClient`` round-trip.

Every route here was still unexercised by the other e2e files (checked against
the routers in ``vicp/server/web``): the library registries and template fill,
the colour scopes and image metrics from a real PNG, media probing, the Backlot
board state, the pipeline registry, the platform profile names and CMX EDL
import. The newest routes themselves (canvas versions/groups/generate, plugin
runtime, storyboard gates, version list, timeline thumbnails, scoring,
selectors, budget modes, slideshow risk, cost log, runtime lock, env parse,
duration, frame protocol, compound flatten, css placement, svg render-cached,
localize plan, render report, publish log, shot list, film.html) are already
round-tripped by ``test_editor_ui.py``, ``test_newest_routes_http.py``,
``test_latest_routes_http.py`` and ``test_parity_modules_http.py``. Each test
here asserts the parsed JSON body, never just the status code, so a route that
starts returning an empty payload fails.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # Some routes build their own Settings(), so the data directory has to be
    # in the environment, not only on the service.
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    with TestClient(create_app(Service(settings))) as c:
        yield c


@pytest.fixture
def gray_ramp(tmp_path: Path) -> Path:
    """A 4x1 PNG: black, two grays and white in one row, so scope counts are exact."""
    path = tmp_path / "ramp.png"
    image = Image.new("RGB", (4, 1))
    image.putdata([(0, 0, 0), (85, 85, 85), (170, 170, 170), (255, 255, 255)])
    image.save(path)
    return path


# ---------------------------------------------------------------------------
# Library registries and template fill
# ---------------------------------------------------------------------------


def test_library_registries_return_their_presets(client: TestClient) -> None:
    transitions = client.get("/api/editors/library/transitions")
    assert transitions.status_code == 200
    by_name = {t["name"]: t for t in transitions.json()["transitions"]}
    assert by_name["crossfade"] == {
        "name": "crossfade",
        "family": "dissolve",
        "duration_f": 12,
        "direction": "none",
        "ease": "ease_in_out",
        "xfade": "fade",
    }
    assert by_name["whip_pan"]["xfade"] == "smoothleft"

    templates = client.get("/api/editors/library/templates").json()["templates"]
    intro = next(t for t in templates if t["name"] == "intro_10s")
    assert (intro["fps"], intro["width"], intro["height"], intro["duration_f"]) == (30, 1920, 1080, 300)
    assert intro["slots"] == [
        {"role": "title", "start_f": 0, "end_f": 90},
        {"role": "subtitle", "start_f": 90, "end_f": 180},
        {"role": "logo", "start_f": 180, "end_f": 300},
    ]

    packs = client.get("/api/editors/library/sound-packs").json()["packs"]
    assert packs["minimal"][0] == {"name": "soft_whoosh", "kind": "whoosh", "duration_s": 0.22, "gain_db": -12.0}
    assert all(cues for cues in packs.values())  # no empty pack

    reveals = client.get("/api/editors/library/logo-reveals").json()["reveals"]
    spin = next(r for r in reveals if r["name"] == "spin")
    assert spin == {
        "name": "spin",
        "duration_f": 30,
        "scale_from": 0.9,
        "scale_to": 1.0,
        "opacity_from": 0.0,
        "opacity_to": 1.0,
        "rotation_deg": 360.0,
        "ease": "outCubic",
    }

    styles = client.get("/api/editors/library/caption-styles").json()["styles"]
    clean = next(s for s in styles if s["name"] == "clean")
    assert clean == {
        "name": "clean",
        "font": "Inter SemiBold",
        "size_ratio": 0.045,
        "color": "#FFFFFF",
        "highlight": "#FFD54A",
        "stroke": 3,
        "background": None,
        "max_words": 6,
        "position": "bottom",
        "uppercase": False,
    }

    routes = client.get("/api/editors/library/routes").json()["routes"]
    route_by_capability = {r["capability"]: r for r in routes}
    assert route_by_capability["tts"] == {
        "capability": "tts",
        "chain": [
            "elevenlabs",
            "fish_audio",
            "openai_tts",
            "azure_tts",
            "dashscope_tts",
            "google_tts",
            "coqui",
            "piper",
        ],
        "require_key": False,
        "budget_per_unit": 0.03,
    }
    assert route_by_capability["avatar"]["require_key"] is True


def test_template_instantiate_fills_every_slot(client: TestClient) -> None:
    r = client.post(
        "/api/editors/library/template/instantiate",
        json={"template": "intro_10s", "fills": {"title": "Launch", "subtitle": "VICP", "logo": "logo.png"}},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "intro_10s"
    assert data["duration_f"] == 300
    assert data["slots"][0] == {"role": "title", "start_f": 0, "end_f": 90, "content": "Launch"}
    assert [slot["content"] for slot in data["slots"]] == ["Launch", "VICP", "logo.png"]
    assert data["filled"] == {"title": "Launch", "subtitle": "VICP", "logo": "logo.png"}

    missing = client.post(
        "/api/editors/library/template/instantiate", json={"template": "intro_10s", "fills": {"title": "only"}}
    )
    assert missing.status_code == 400
    assert "subtitle" in missing.json()["detail"]
    assert (
        client.post("/api/editors/library/template/instantiate", json={"template": "nope", "fills": {}}).status_code
        == 404
    )


# ---------------------------------------------------------------------------
# Colour scopes and image analysis from a real PNG
# ---------------------------------------------------------------------------


def test_color_scopes_count_a_real_image(client: TestClient, gray_ramp: Path) -> None:
    histogram = client.post("/api/editors/color/histogram", json={"path": str(gray_ramp), "bins": 4})
    assert histogram.status_code == 200
    # Four bins over 0..256: each of the four pixels lands in its own bin.
    assert histogram.json() == {"bins": [1, 1, 1, 1], "red": [1, 1, 1, 1], "green": [1, 1, 1, 1], "blue": [1, 1, 1, 1]}

    waveform = client.post("/api/editors/color/waveform", json={"path": str(gray_ramp), "bins": 2, "size": 256})
    assert waveform.status_code == 200
    wave = waveform.json()
    assert (wave["columns"], wave["rows"]) == (2, 256)
    assert len(wave["data"]) == 256
    assert all(len(row) == 2 for row in wave["data"])
    assert sum(map(sum, wave["data"])) == 4  # every pixel lands in exactly one cell

    vectorscope = client.post("/api/editors/color/vectorscope", json={"path": str(gray_ramp), "size": 2})
    assert vectorscope.status_code == 200
    # Neutral gray has zero chroma, so all four pixels sit on the one neutral cell.
    assert vectorscope.json() == {"size": 2, "data": [[4, 0], [0, 0]]}

    curved = gray_ramp.with_name("curved.png")
    curve = client.post(
        "/api/editors/color/curve",
        json={"path": str(gray_ramp), "output": str(curved), "points": [[0.0, 0.0], [1.0, 0.5]]},
    )
    assert curve.status_code == 200
    assert curve.json() == {"ok": True, "output": str(curved), "points": [[0.0, 0.0], [1.0, 0.5]]}
    # The LUT halves the top end: 0, 85, 170 and 255 map to 0, 42, 85 and 128.
    assert list(Image.open(curved).convert("RGB").getdata()) == [
        (0, 0, 0),
        (42, 42, 42),
        (85, 85, 85),
        (128, 128, 128),
    ]


def test_media_inspect_and_image_metrics(client: TestClient, gray_ramp: Path) -> None:
    inspected = client.post("/api/editors/media/inspect", json={"path": str(gray_ramp)})
    assert inspected.status_code == 200
    probe = inspected.json()
    assert probe["format"]["format_name"] == "png_pipe"
    stream = probe["streams"][0]
    assert (stream["codec_type"], stream["codec_name"], stream["width"], stream["height"]) == ("video", "png", 4, 1)

    metrics = client.post("/api/editors/analysis/image-metrics", json={"path": str(gray_ramp)})
    assert metrics.status_code == 200
    m = metrics.json()
    assert (m["width"], m["height"]) == (4, 1)
    assert m["brightness"] == 127.5
    assert m["sharpness"] > 0
    assert m["colorfulness"] == 0.0  # a neutral ramp carries no colour
    assert m["overexposed_ratio"] == 0.25
    assert m["underexposed_ratio"] == 0.25
    assert m["issues"] == ["clipped highlights", "crushed shadows"]


# ---------------------------------------------------------------------------
# Backlot board, pipeline registry and platform profiles
# ---------------------------------------------------------------------------


def test_backlot_state_derives_board_totals(client: TestClient, tmp_path: Path) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "board.json").write_text(
        json.dumps(
            [
                {"name": "script", "status": "done", "cost_usd": 1.5, "duration_s": 12.0},
                {"name": "render", "status": "running", "cost_usd": 2.25, "duration_s": 30.5},
            ]
        ),
        encoding="utf-8",
    )
    r = client.get("/api/backlot/state", params={"root": str(project)})
    assert r.status_code == 200
    assert r.json() == {
        "project": "proj",
        "stages": [
            {"name": "script", "status": "done", "cost_usd": 1.5, "duration_s": 12.0, "updated_at": 0.0},
            {"name": "render", "status": "running", "cost_usd": 2.25, "duration_s": 30.5, "updated_at": 0.0},
        ],
        "total_cost_usd": 3.75,
        "total_duration_s": 42.5,
    }

    # A malformed board reads as an empty one instead of failing the page.
    (project / "board.json").write_text("{not json", encoding="utf-8")
    assert client.get("/api/backlot/state", params={"root": str(project)}).json() == {
        "project": "proj",
        "stages": [],
        "total_cost_usd": 0.0,
        "total_duration_s": 0.0,
    }
    assert client.get("/api/backlot/state", params={"root": str(tmp_path / "nope")}).status_code == 404


def test_pipeline_registry_lists_defs_and_handlers(client: TestClient) -> None:
    r = client.get("/api/pipeline/list")
    assert r.status_code == 200
    data = r.json()
    assert data["pipelines"] == sorted(data["pipelines"])
    assert {"talking_head", "vlog", "music"} <= set(data["pipelines"])
    assert data["handlers"] == sorted(data["handlers"])
    assert {"talking_head", "podcast", "analysis"} <= set(data["handlers"])


def test_profile_list_names_every_platform_preset(client: TestClient) -> None:
    r = client.get("/api/editors/profiles/list")
    assert r.status_code == 200
    assert r.json() == {
        "profiles": [
            "cinematic_21_9",
            "instagram_feed",
            "instagram_reels",
            "linkedin",
            "tiktok",
            "youtube_1080p",
            "youtube_4k",
            "youtube_shorts",
        ]
    }


# ---------------------------------------------------------------------------
# Timeline interchange import
# ---------------------------------------------------------------------------


def test_timeline_import_round_trips_an_exported_edl(client: TestClient) -> None:
    timeline = {
        "fps": 30,
        "width": 1920,
        "height": 1080,
        "duration_f": 60,
        "layers": [{"id": "title", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
    }
    exported = client.post(
        "/api/editors/interchange/edl", json={"timeline": timeline, "title": "e2e cut", "reel": "E2E"}
    )
    assert exported.status_code == 200

    r = client.post("/api/edit/timeline/import", json={"format": "edl", "text": exported.json()["edl"]})
    assert r.status_code == 200
    data = r.json()
    assert (data["fps"], data["size"], data["duration_f"], data["duration_s"]) == (30, [1920, 1080], 30, 1.0)
    assert data["scene_count"] == 1
    assert data["layers"] == [{"id": "Hi", "start_f": 0, "end_f": 30, "z": 0, "kind": "video"}]
    layer = data["timeline"]["layers"][0]
    assert layer["source"]["asset"] == "Hi"
    assert (layer["source"]["start_s"], layer["source"]["end_s"]) == (0.0, 1.0)

    bad = client.post("/api/edit/timeline/import", json={"format": "avi", "text": "x"})
    assert bad.status_code == 422
    assert bad.json()["detail"] == "unknown format 'avi': use 'edl' or 'fcpxml'"
