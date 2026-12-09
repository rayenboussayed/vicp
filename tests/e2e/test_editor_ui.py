"""E2E: the transport bar and command palette on the Screening and Edit editor pages."""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    settings = Settings(data_dir=tmp_path_factory.mktemp("data"), allowed_hosts=["testserver"])
    svc = Service(settings)
    with TestClient(create_app(svc)) as c:
        yield c


def test_transport_partial_renders_on_screening_and_edit_only(client: TestClient) -> None:
    for path in ("/ui/screening", "/ui/edit"):
        html = client.get(path).text
        assert 'id="transport-bar"' in html, path
        assert 'id="command-palette"' in html, path
        assert "/static/editor_transport.js" in html, path
    for path in ("/ui/canvas", "/ui/color"):
        html = client.get(path).text
        assert 'id="transport-bar"' not in html, path
        assert 'id="command-palette"' not in html, path


def test_transport_script_is_served(client: TestClient) -> None:
    r = client.get("/static/editor_transport.js")
    assert r.status_code == 200
    assert "state/transport" in r.text
    assert "commands/search" in r.text


def test_transport_endpoint_round_trip(client: TestClient) -> None:
    play = client.post("/api/editors/state/transport?action=play", json={"duration_f": 90})
    assert play.status_code == 200
    assert play.json()["transport"]["playing"] is True
    seek = client.post("/api/editors/state/transport?action=seek", json={"duration_f": 90, "frame": 30})
    assert seek.json()["transport"]["position_f"] == 30
    rate = client.post("/api/editors/state/transport?action=rate", json={"duration_f": 90, "rate": 1.5})
    assert rate.json()["transport"]["rate"] == 1.5


def test_command_search_endpoint(client: TestClient) -> None:
    everything = client.get("/api/editors/commands/search").json()["commands"]
    assert everything
    hits = client.get("/api/editors/commands/search?q=play").json()["commands"]
    assert hits
    assert all(
        "play" in c["id"].lower() or "play" in c["label"].lower() or "play" in c["category"].lower() for c in hits
    )


def test_screening_page_renders_scene_panel_and_inspector(client: TestClient) -> None:
    html = client.get("/ui/screening").text
    # The page body renders (screening.html fills base.html's `body` block).
    assert 'id="html"' in html
    assert 'id="stage"' in html
    assert 'id="scene-list"' in html
    assert 'role="listbox"' in html
    assert 'id="clip-inspector"' in html
    assert 'id="inspector-position"' in html
    assert "/static/screening.js" in html


def test_screening_script_is_served(client: TestClient) -> None:
    r = client.get("/static/screening.js")
    assert r.status_code == 200
    assert "state/scenes" in r.text
    assert "state/select" in r.text


def test_screening_scenes_endpoint_round_trip(client: TestClient) -> None:
    client.post("/api/editors/state/scenes", json={"scenes": []})
    assert client.get("/api/editors/state/scenes").json() == {"scenes": []}

    scenes = [
        {"scene_id": "track-0", "label": "Track 1", "start_s": 0.0, "end_s": 2.5, "clip_ids": ["clip-a"]},
        {"scene_id": "track-1", "label": "Track 2", "start_s": 1.0, "end_s": 4.0, "clip_ids": ["clip-b", "clip-c"]},
    ]
    saved = client.post("/api/editors/state/scenes", json={"scenes": scenes})
    assert saved.status_code == 200
    assert saved.json()["scenes"] == scenes
    assert client.get("/api/editors/state/scenes").json()["scenes"] == scenes

    selected = client.post(
        "/api/editors/state/select",
        json={"scene_id": "track-1", "clip_ids": ["clip-b", "clip-c"], "duration_f": 120},
    )
    assert selected.json()["selection"] == {
        "layer_ids": [],
        "clip_ids": ["clip-b", "clip-c"],
        "scene_id": "track-1",
    }

    # Leave the shared process-local list empty for the other tests.
    client.post("/api/editors/state/scenes", json={"scenes": []})


# ---------------------------------------------------------------------------
# The three editor pages deepened last release: Screening, Edit and Canvas.
# ---------------------------------------------------------------------------


def test_screening_page_renders_listbox_inspector_and_script_tag(client: TestClient) -> None:
    r = client.get("/ui/screening")
    assert r.status_code == 200
    html = r.text
    assert 'id="scene-list"' in html
    assert 'role="listbox"' in html
    assert 'aria-label="Project scenes"' in html
    assert 'id="clip-inspector"' in html
    assert 'id="inspector-scene"' in html
    assert 'src="/static/screening.js"' in html
    # Body-block regression guard: this copy only exists in screening.html's body.
    assert "Paste a film.html to inspect it, scrub its timeline and point at a clip." in html


def test_screening_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/screening.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "renderInspector" in r.text
    assert "renderScenes" in r.text


def test_edit_page_renders_timeline_toolbar_and_actions(client: TestClient) -> None:
    r = client.get("/ui/edit")
    assert r.status_code == 200
    html = r.text
    assert 'id="tl-toolbar"' in html
    assert 'role="toolbar"' in html
    assert 'aria-label="Timeline clip actions"' in html
    for button_id in ("tl-trim-in", "tl-trim-out", "tl-split", "tl-move-left", "tl-move-right"):
        assert f'id="{button_id}"' in html, button_id
    assert 'src="/static/edit_timeline.js"' in html
    # Body-block regression guard: this copy only exists in edit.html's body.
    assert "Timeline, grade, subtitles and VO backed by core media. All local." in html


def test_edit_timeline_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/edit_timeline.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "/api/edit/timeline/trim" in r.text
    assert "/api/edit/timeline/split" in r.text
    assert "/api/edit/timeline/reorder" in r.text


def test_canvas_page_renders_node_palette_and_validate_button(client: TestClient) -> None:
    r = client.get("/ui/canvas")
    assert r.status_code == 200
    html = r.text
    for kind in ("note", "image", "clip", "voice"):
        assert f'data-add-node="{kind}"' in html, kind
    assert 'id="board-validate"' in html
    assert 'id="board"' in html
    assert 'src="/static/canvas_board.js"' in html
    # Body-block regression guard: this copy only exists in canvas.html's body.
    assert "Planning board: notes, images, clips and voices side by side." in html


def test_canvas_board_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/canvas_board.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "/canvas/validate" in r.text
    assert "validateBoard" in r.text


def test_scenes_state_post_then_get_returns_stored_scenes(client: TestClient) -> None:
    scenes = [
        {"scene_id": "intro", "label": "Intro", "start_s": 0.0, "end_s": 3.0, "clip_ids": ["c1"]},
        {"scene_id": "outro", "label": "Outro", "start_s": 3.0, "end_s": 8.5, "clip_ids": []},
    ]
    posted = client.post("/api/editors/state/scenes", json={"scenes": scenes})
    assert posted.status_code == 200
    stored = client.get("/api/editors/state/scenes")
    assert stored.status_code == 200
    assert stored.json()["scenes"] == scenes
    # Leave the shared process-local list empty for the other tests.
    client.post("/api/editors/state/scenes", json={"scenes": []})


def test_canvas_validate_reports_the_invalid_node(client: TestClient) -> None:
    r = client.post(
        "/api/editors/canvas/validate",
        json={
            "nodes": [
                {"id": "good", "kind": "note", "start": 0, "end": 30},
                {"id": "bad-node", "kind": "clip", "start": 40, "end": 10},
            ],
            "wires": [{"source": "good", "target": "bad-node"}],
        },
    )
    assert r.status_code == 200
    result = r.json()
    assert result["ok"] is False
    errors = [issue for issue in result["issues"] if issue["severity"] == "error"]
    assert errors
    assert {issue["node_id"] for issue in errors} == {"bad-node"}
    assert any("end <= start" in issue["message"] for issue in errors)


# ---------------------------------------------------------------------------
# The Backlot (living storyboard) and Library (productions on disk) pages.
# ---------------------------------------------------------------------------


def test_backlot_page_renders_board_controls_and_script(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    html = r.text
    assert 'id="backlot-board"' in html
    assert 'id="backlot-project"' in html
    assert 'id="backlot-status"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'src="/static/backlot.js"' in html
    # Body-block regression guard: this copy only exists in backlot.html's body.
    assert "Living storyboard of one production" in html
    # The two new pages link to each other.
    assert 'href="/ui/library"' in html


def test_backlot_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/backlot.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "/api/backlot/state" in r.text
    assert "setInterval" in r.text


def test_backlot_state_endpoint_derives_stages(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    empty = client.get("/api/backlot/state", params={"root": str(proj)})
    assert empty.status_code == 200
    assert empty.json()["stages"] == []

    (proj / "board.json").write_text(
        json.dumps(
            [
                {"name": "script", "status": "completed", "cost_usd": 1.5, "duration_s": 2.0},
                {"name": "render", "status": "running", "cost_usd": 0.5, "duration_s": 4.0},
                "not a stage",
            ]
        ),
        encoding="utf-8",
    )
    board = client.get("/api/backlot/state", params={"root": str(proj)}).json()
    assert board["project"] == "proj"
    assert [stage["name"] for stage in board["stages"]] == ["script", "render"]
    assert board["total_cost_usd"] == 2.0
    assert board["total_duration_s"] == 6.0

    (proj / "board.json").write_text(json.dumps({"stages": [{"name": "package", "status": "pending"}]}))
    assert [s["name"] for s in client.get("/api/backlot/state", params={"root": str(proj)}).json()["stages"]] == [
        "package"
    ]

    (proj / "board.json").write_text("42")
    assert client.get("/api/backlot/state", params={"root": str(proj)}).json()["stages"] == []

    (proj / "board.json").write_text("{not json")
    assert client.get("/api/backlot/state", params={"root": str(proj)}).json()["stages"] == []

    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/backlot/state", params={"root": bad_root}).status_code == 404


def test_library_page_renders_table_filters_and_script(client: TestClient) -> None:
    r = client.get("/ui/library")
    assert r.status_code == 200
    html = r.text
    assert 'id="library-table"' in html
    assert 'id="library-rows"' in html
    assert 'id="library-status-filter"' in html
    assert 'id="library-sort"' in html
    assert 'id="library-refresh"' in html
    assert 'src="/static/library.js"' in html
    assert '<th scope="col">Production</th>' in html
    # Body-block regression guard: this copy only exists in library.html's body.
    assert "Every production on disk" in html
    # The two new pages link to each other.
    assert 'href="/ui/backlot"' in html


def test_library_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/library.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "/api/editors/library/productions" in r.text
    assert "renderRows" in r.text


def test_library_productions_endpoint_scans_and_sorts(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    root.mkdir()
    alpha = root / "alpha"
    alpha.mkdir()
    (alpha / "project.json").write_text(json.dumps({"status": "done", "updated_at": 20.0, "size_bytes": 42}))
    beta = root / "beta"
    beta.mkdir()
    (beta / "project.json").write_text(json.dumps({"status": "pending", "updated_at": 10.0}))
    (root / "notes").mkdir()  # no marker file: not a production

    data = client.get("/api/editors/library/productions", params={"root": str(root)}).json()
    assert data["count"] == 2
    assert [entry["project"] for entry in data["entries"]] == ["alpha", "beta"]
    assert data["entries"][0]["status"] == "done"
    assert data["entries"][0]["size_bytes"] == 42
    assert data["entries"][1]["updated_at"] == 10.0

    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/editors/library/productions", params={"root": bad_root}).status_code == 404


def test_color_page_body_renders(client: TestClient) -> None:
    """Regression guard: color.html must fill the block base.html actually renders."""
    r = client.get("/ui/color")
    assert r.status_code == 200
    assert "Grade clips with scopes, curves and LUTs" in r.text
    assert 'id="histogram"' in r.text or "Run scopes" in r.text


def test_color_page_renders_wheels_and_script(client: TestClient) -> None:
    r = client.get("/ui/color")
    assert r.status_code == 200
    html = r.text
    for wheel in ("lift", "gamma", "gain"):
        assert f'id="wheel-{wheel}"' in html, wheel
        assert f'id="wheel-{wheel}-label"' in html, wheel
        assert f'aria-labelledby="wheel-{wheel}-label"' in html, wheel
    assert 'id="wheels-apply"' in html
    assert 'id="wheels-status"' in html
    assert 'role="status"' in html
    assert 'id="wheels-result"' in html
    assert 'src="/static/color_wheels.js"' in html
    # Each wheel is a slider inside a labelled group, with a spoken value.
    assert html.count('role="slider"') >= 3
    assert html.count('role="group"') >= 3
    assert html.count("aria-valuetext=") >= 3


def test_color_wheels_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/color_wheels.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    assert "/api/editors/color/wheels" in js
    for key in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"):
        assert key in js, key
    assert "aria-valuetext" in js
    assert "createConicGradient" in js
    # Results are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "textContent" in js
    assert "innerHTML" not in js


def test_color_wheels_route_round_trip(client: TestClient, tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.new("RGBA", (16, 12), (100, 120, 140, 200)).save(source)
    body = {
        "path": str(source),
        "lift": {"hue": 0, "saturation": 1, "lift": 0},
        "gamma": {"hue": 120, "saturation": 0.5, "lift": 0.1},
        "gain": {"hue": 240, "saturation": 0.5, "lift": 0},
    }
    r = client.post("/api/editors/color/wheels", json=body)
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(r.content)) as graded:
        assert graded.format == "PNG"
        assert graded.size == (16, 12)
        assert graded.getchannel("A").getextrema() == (200, 200)
        red, _, blue = graded.convert("RGB").getpixel((0, 0))
        assert red > 100  # the red lift raises red
        assert blue < 140

    missing = client.post("/api/editors/color/wheels", json={"path": str(tmp_path / "missing.png")})
    assert missing.status_code == 404


def test_color_wheels_reject_an_out_of_range_body(client: TestClient) -> None:
    for bad in ({"hue": 400}, {"saturation": 2}, {"lift": -2}):
        body = {"path": "x.png", "lift": bad}
        assert client.post("/api/editors/color/wheels", json=body).status_code == 422, bad


# ---------------------------------------------------------------------------
# The Backlot SSE stream (OpenMontage audit P1 #39): push instead of a 2 s poll.
# ---------------------------------------------------------------------------


def test_backlot_events_streams_the_board_state(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "streamed"
    proj.mkdir()
    (proj / "board.json").write_text(
        json.dumps([{"name": "script", "status": "running", "cost_usd": 1.0}]), encoding="utf-8"
    )
    with client.stream("GET", "/api/backlot/events", params={"root": str(proj)}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = response.iter_lines()
        assert next(lines) == "event: state"
        data = next(lines)
        assert data.startswith("data: ")
        board = json.loads(data.removeprefix("data: "))
        assert board["project"] == "streamed"
        assert [stage["name"] for stage in board["stages"]] == ["script"]
        assert board["stages"][0]["status"] == "running"
        assert board["total_cost_usd"] == 1.0


def test_backlot_events_404s_on_a_missing_root(client: TestClient, tmp_path: Path) -> None:
    for bad_root in ("", str(tmp_path / "missing")):
        r = client.get("/api/backlot/events", params={"root": bad_root})
        assert r.status_code == 404


# ---------------------------------------------------------------------------
# The Plugins page (OpenFilm audit rows #28-#32): the manifest layer, in the UI.
# ---------------------------------------------------------------------------


def _write_plugin(
    root: Path,
    folder: str,
    manifest: dict[str, object],
    entry: str = "main.py",
    source: str = "def run(params):\n    return {}\n",
) -> Path:
    """Create one plugin directory with its plugin.json and entry file."""
    plugin_dir = root / folder
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / entry).write_text(source, encoding="utf-8")
    return plugin_dir


def test_plugins_page_renders_directory_input_cards_and_script(client: TestClient) -> None:
    r = client.get("/ui/plugins")
    assert r.status_code == 200
    html = r.text
    assert 'id="plugins-form"' in html
    assert 'id="plugins-directory"' in html
    assert 'for="plugins-directory"' in html
    assert 'id="plugins-list"' in html
    assert 'id="plugins-status"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'id="plugins-detail"' in html
    assert 'id="plugins-detail-body"' in html
    assert 'src="/static/plugins.js"' in html
    # Body-block regression guard: this copy only exists in plugins.html's body.
    assert "Every plugin manifest under one directory" in html
    # Linked from the pages that already link each other.
    assert 'href="/ui/plugins"' in client.get("/ui/backlot").text
    assert 'href="/ui/plugins"' in client.get("/ui/library").text


def test_plugins_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/plugins.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    assert "/api/editors/plugins/list" in r.text
    assert "/api/editors/plugins/detail" in r.text
    # Cards are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in r.text
    assert "textContent" in r.text


def test_plugins_list_endpoint_missing_and_real_directory(client: TestClient, tmp_path: Path) -> None:
    missing = str(tmp_path / "no-such-plugins")
    for params in ({"directory": missing}, {"directory": ""}, {}):
        r = client.get("/api/editors/plugins/list", params=params)
        assert r.status_code == 200
        assert r.json() == {"plugins": []}

    root = tmp_path / "plugins"
    _write_plugin(
        root,
        "alpha",
        {
            "name": "alpha",
            "version": "1.2.0",
            "kind": "editor",
            "entry": "main.py",
            "description": "Alpha editor",
            "capabilities": ["edit", "render"],
            "workbenches": ["cut"],
            "services": [{"name": "tts", "model": "kokoro"}],
            "connectors": ["github"],
        },
    )
    _write_plugin(root, "beta", {"name": "beta", "version": "0.1.0", "kind": "effect", "entry": "fx.py"}, entry="fx.py")

    data = client.get("/api/editors/plugins/list", params={"directory": str(root)}).json()
    assert [p["name"] for p in data["plugins"]] == ["alpha", "beta"]
    alpha = data["plugins"][0]
    assert alpha["version"] == "1.2.0"
    assert alpha["kind"] == "editor"
    assert alpha["capabilities"] == ["edit", "render"]
    assert alpha["workbenches"] == ["cut"]
    assert alpha["services"] == [{"name": "tts", "model": "kokoro"}]
    assert alpha["connectors"] == ["github"]
    assert alpha["description"] == "Alpha editor"
    assert "root" not in alpha
    beta = data["plugins"][1]
    assert (beta["kind"], beta["capabilities"], beta["workbenches"], beta["services"], beta["connectors"]) == (
        "effect",
        [],
        [],
        [],
        [],
    )


def test_plugins_detail_endpoint_returns_manifest_and_entry_path(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    plugin_dir = _write_plugin(
        root,
        "alpha",
        {"name": "alpha", "version": "1.0.0", "kind": "connector", "entry": "main.py", "capabilities": ["sync"]},
    )

    r = client.get("/api/editors/plugins/detail", params={"directory": str(root), "name": "alpha"})
    assert r.status_code == 200
    data = r.json()
    assert data["plugin"]["name"] == "alpha"
    assert data["plugin"]["kind"] == "connector"
    assert data["plugin"]["capabilities"] == ["sync"]
    assert data["entry"] == str(plugin_dir / "main.py")

    assert client.get("/api/editors/plugins/detail", params={"directory": str(root), "name": "nope"}).status_code == 404
    missing = str(tmp_path / "missing")
    assert client.get("/api/editors/plugins/detail", params={"directory": missing, "name": "alpha"}).status_code == 404


# ---------------------------------------------------------------------------
# The Edit timeline strip (fframes audit P1 #35/#36): filmstrip, markers, scrub.
# ---------------------------------------------------------------------------


def test_edit_page_renders_ruler_markers_and_playhead_grip(client: TestClient) -> None:
    r = client.get("/ui/edit")
    assert r.status_code == 200
    html = r.text
    for element_id in ("tl-ruler", "tl-ruler-ticks", "tl-ruler-head", "tl-markers", "tl-highlight", "tl-playhead-grip"):
        assert f'id="{element_id}"' in html, element_id
    assert 'role="slider"' in html
    assert 'aria-label="Timeline playhead"' in html


def test_edit_timeline_script_has_filmstrip_marker_and_scrub_hooks(client: TestClient) -> None:
    r = client.get("/static/edit_timeline.js")
    assert r.status_code == 200
    js = r.text
    assert "/api/editors/timeline/thumbnails" in js
    assert "tl-filmstrip" in js
    assert "tl-marker" in js
    assert "SEEK_INTERVAL_MS" in js
    assert "seekThrottled" in js
    assert "window.vicpTransport" in js


def test_timeline_thumbnails_empty_for_a_missing_asset(client: TestClient, tmp_path: Path) -> None:
    r = client.post(
        "/api/editors/timeline/thumbnails",
        json={"asset": str(tmp_path / "missing.mp4"), "times_s": [0.0, 1.0]},
    )
    assert r.status_code == 200
    assert r.json() == []


def test_timeline_thumbnails_returns_png_data_uris(client: TestClient, tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    asset = tmp_path / "tiny.png"
    Image.new("RGB", (32, 18), (10, 120, 200)).save(asset)
    r = client.post(
        "/api/editors/timeline/thumbnails",
        json={"asset": str(asset), "times_s": [0.0, 1.0], "width": 16},
    )
    assert r.status_code == 200
    thumbs = r.json()
    # A still has one frame: every requested time gets the same picture back.
    assert [thumb["t"] for thumb in thumbs] == [0.0, 1.0]
    for thumb in thumbs:
        assert thumb["uri"].startswith("data:image/png;base64,")
        raw = base64.b64decode(thumb["uri"].removeprefix("data:image/png;base64,"))
        with Image.open(io.BytesIO(raw)) as img:
            assert img.format == "PNG"
            assert img.width <= 16


def test_timeline_thumbnails_skips_an_unreadable_asset(client: TestClient, tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    r = client.post("/api/editors/timeline/thumbnails", json={"asset": str(broken), "times_s": [0.0]})
    assert r.status_code == 200
    assert r.json() == []


# ---------------------------------------------------------------------------
# The version-history panel (OpenFilm audit row #33): list, diff, merge, restore.
# ---------------------------------------------------------------------------


def test_screening_page_renders_version_history_panel_and_script(client: TestClient) -> None:
    r = client.get("/ui/screening")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "version-history",
        "versions-root",
        "versions-current-files",
        "versions-list",
        "versions-empty",
        "versions-status",
        "versions-merge",
        "merge-base",
        "merge-ours",
        "merge-theirs",
        "merge-run",
        "version-list-summary",
        "version-diff",
        "version-diff-body",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert '<ul id="versions-list"' in html  # list semantics, not a div soup
    assert 'aria-label="Stored versions"' in html
    assert 'id="versions-status" role="status" aria-live="polite"' in html
    assert 'id="version-diff" tabindex="-1" role="region"' in html
    assert 'src="/static/version_history.js"' in html
    # Included in exactly one editor page.
    for path in ("/ui/edit", "/ui/canvas", "/ui/color", "/ui/backlot", "/ui/library"):
        assert 'id="version-history"' not in client.get(path).text, path


def test_version_history_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/version_history.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    for endpoint in ("/versions/list", "/versions/restore", "/versions/merge", "/versions/diff"):
        assert endpoint in js, endpoint
    # Results are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in js
    assert "textContent" in js
    assert "aria-busy" in js
    assert ".focus()" in js


def test_version_history_list_merge_diff_and_restore_round_trip(client: TestClient, tmp_path: Path) -> None:
    from vicp.core.version_history import VersionStore

    root = tmp_path / "versions"
    src = tmp_path / "intro.txt"
    src.write_text("intro", encoding="utf-8")
    store = VersionStore(root)
    store.snapshot("v1", [src], summary="first")
    store.snapshot("v2", [src], summary="second")

    listed = client.get("/api/editors/versions/list", params={"root": str(root)}).json()
    assert listed["count"] == 2
    assert [v["version"] for v in listed["versions"]] == ["v2", "v1"]
    for version in listed["versions"]:
        assert {"version", "timestamp", "files", "summary"} <= set(version)

    # The merge payload the panel sends: base/ours/theirs JSON documents.
    ours = {"files": ["intro.txt", "score.json"]}
    theirs = {"files": ["intro.txt"], "version": "v1", "summary": "first"}
    merged = client.post("/api/editors/versions/merge", json={"base": {}, "ours": ours, "theirs": theirs}).json()
    assert merged["merged"]["files"] == ours["files"]  # a conflicting list keeps ours
    assert merged["merged"]["version"] == "v1"
    assert len(merged["conflicts"]) == 1
    assert merged["conflicts"][0].startswith("conflict at 'files'")

    diff = client.post(
        "/api/editors/versions/diff",
        json={"old_files": listed["versions"][1]["files"], "new_files": ours["files"]},
    ).json()
    assert diff["added"] == ["score.json"]
    assert diff["unchanged"] == ["intro.txt"]
    assert diff["summary"] == "added 1, removed 0, changed 0, unchanged 1"

    restored = client.post("/api/editors/versions/restore", json={"root": str(root), "version_id": "v1"})
    assert restored.status_code == 200
    assert restored.json()["ok"] is True
    assert restored.json()["version"]["version"].startswith("v1-restored-")


# ---------------------------------------------------------------------------
# Edit page gain / speed / fade controls (OpenFilm audit row #20).
# ---------------------------------------------------------------------------


def _edit_timeline() -> dict[str, object]:
    return {
        "fps": 30,
        "width": 320,
        "height": 180,
        "duration_f": 90,
        "layers": [
            {"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "video", "asset": "a.mp4"}},
            {"id": "b", "start_f": 10, "end_f": 40, "source": {"kind": "text", "text": "B"}},
            {"id": "c", "start_f": 0, "end_f": 20, "source": {"kind": "audio", "asset": "vo.wav"}},
        ],
        "audio": [{"asset": "vo.wav", "role": "voice"}],
    }


def test_edit_page_renders_gain_speed_and_fade_controls(client: TestClient) -> None:
    r = client.get("/ui/edit")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "tl-gain",
        "tl-apply-gain",
        "tl-speed",
        "tl-apply-speed",
        "tl-fade-in",
        "tl-fade-out",
        "tl-apply-fade",
    ):
        assert f'id="{element_id}"' in html, element_id
    # Every value field has a label and a numeric input type.
    for label_for in ("tl-gain", "tl-speed", "tl-fade-in", "tl-fade-out"):
        assert f'for="{label_for}"' in html, label_for
    assert html.count('type="number"') >= 4
    # The new controls live inside the existing toolbar.
    toolbar = html.split('id="tl-toolbar"', 1)[1].split("</div>", 1)[0]
    for element_id in ("tl-gain", "tl-speed", "tl-fade-in", "tl-fade-out", "tl-apply-fade"):
        assert f'id="{element_id}"' in toolbar, element_id


def test_edit_timeline_script_wires_gain_speed_and_fade(client: TestClient) -> None:
    r = client.get("/static/edit_timeline.js")
    assert r.status_code == 200
    js = r.text
    for endpoint in ("/api/edit/timeline/gain", "/api/edit/timeline/speed", "/api/edit/timeline/fade"):
        assert endpoint in js, endpoint
    for action in ('run("gain")', 'run("speed")', 'run("fade")'):
        assert action in js, action
    # Enter in a value field applies it, so the controls work without a mouse.
    assert 'event.key !== "Enter"' in js


def test_timeline_gain_action_sets_source_volume_and_clamps(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post("/api/edit/timeline/gain", json={"timeline": tl, "layer_id": "a", "gain": 1.5})
    assert r.status_code == 200
    data = r.json()
    # Same shape as the other actions: summary keys plus the full timeline.
    assert data["duration_f"] == 90
    assert [layer["id"] for layer in data["layers"]] == ["a", "b", "c"]
    assert data["timeline"]["layers"][0]["source"]["volume_db"] == pytest.approx(20 * math.log10(1.5))
    # Other layers keep their source untouched.
    assert data["timeline"]["layers"][1]["source"]["kind"] == "text"
    assert data["timeline"]["layers"][1]["source"]["text"] == "B"

    # 5 clamps to 2 (~ +6 dB) and 0 mutes to the -60 dB audio floor.
    loud = client.post("/api/edit/timeline/gain", json={"timeline": tl, "layer_id": "a", "gain": 5}).json()
    assert loud["timeline"]["layers"][0]["source"]["volume_db"] == pytest.approx(20 * math.log10(2))
    silent = client.post("/api/edit/timeline/gain", json={"timeline": tl, "layer_id": "a", "gain": 0}).json()
    assert silent["timeline"]["layers"][0]["source"]["volume_db"] == -60.0

    # An audio clip carries a source volume too.
    audio = client.post("/api/edit/timeline/gain", json={"timeline": tl, "layer_id": "c", "gain": 1}).json()
    assert audio["timeline"]["layers"][2]["source"]["volume_db"] == 0.0


def test_timeline_speed_action_sets_video_speed(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post("/api/edit/timeline/speed", json={"timeline": tl, "layer_id": "a", "speed": 2.5})
    assert r.status_code == 200
    data = r.json()
    assert data["timeline"]["layers"][0]["source"]["speed"] == 2.5
    # The timing of the clip is unchanged: speed only changes the source playback.
    assert (data["layers"][0]["start_f"], data["layers"][0]["end_f"]) == (0, 30)
    # Both ends of the range are accepted by the real schema.
    for speed in (0.1, 100):
        ok = client.post("/api/edit/timeline/speed", json={"timeline": tl, "layer_id": "a", "speed": speed})
        assert ok.status_code == 200, speed
        assert ok.json()["timeline"]["layers"][0]["source"]["speed"] == speed


def test_timeline_fade_action_sets_enter_and_exit_motions(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post(
        "/api/edit/timeline/fade",
        json={"timeline": tl, "layer_id": "a", "fade_in_s": 0.5, "fade_out_s": 1.0},
    )
    assert r.status_code == 200
    layer = r.json()["timeline"]["layers"][0]
    assert layer["enter"] == {"type": "fade", "frames": 15, "ease": None}
    assert layer["exit"] == {"type": "fade", "frames": 30, "ease": None}

    # One side only: the other motion is left alone.
    only_in = client.post("/api/edit/timeline/fade", json={"timeline": tl, "layer_id": "a", "fade_in_s": 0.5})
    layer = only_in.json()["timeline"]["layers"][0]
    assert layer["enter"]["frames"] == 15
    assert layer["exit"] is None
    only_out = client.post("/api/edit/timeline/fade", json={"timeline": tl, "layer_id": "a", "fade_out_s": 0.5})
    layer = only_out.json()["timeline"]["layers"][0]
    assert layer["enter"] is None
    assert layer["exit"]["frames"] == 15

    # 0 clears an existing fade.
    cleared = client.post(
        "/api/edit/timeline/fade",
        json={"timeline": only_in.json()["timeline"], "layer_id": "a", "fade_in_s": 0, "fade_out_s": 0},
    )
    layer = cleared.json()["timeline"]["layers"][0]
    assert layer["enter"] is None and layer["exit"] is None


def test_timeline_gain_speed_and_fade_reject_bad_input(client: TestClient) -> None:
    tl = _edit_timeline()
    # Unknown clip id -> 404.
    for path, extra in (
        ("/api/edit/timeline/gain", {"gain": 1}),
        ("/api/edit/timeline/speed", {"speed": 1}),
        ("/api/edit/timeline/fade", {"fade_in_s": 1}),
    ):
        r = client.post(path, json={"timeline": tl, "layer_id": "nope", **extra})
        assert r.status_code == 404, path
        assert "nope" in r.json()["detail"]

    # A text clip has no volume and is not a video clip.
    assert client.post("/api/edit/timeline/gain", json={"timeline": tl, "layer_id": "b", "gain": 1}).status_code == 422
    speed_on_text = client.post("/api/edit/timeline/speed", json={"timeline": tl, "layer_id": "b", "speed": 2})
    assert speed_on_text.status_code == 422

    # Speed outside 0.1..100, negative fades and a fade with no value at all.
    for bad in (0, 0.05, 101):
        r = client.post("/api/edit/timeline/speed", json={"timeline": tl, "layer_id": "a", "speed": bad})
        assert r.status_code == 422, bad
        assert "0.1..100" in r.json()["detail"]
    r = client.post("/api/edit/timeline/fade", json={"timeline": tl, "layer_id": "a", "fade_in_s": -1})
    assert r.status_code == 422
    assert client.post("/api/edit/timeline/fade", json={"timeline": tl, "layer_id": "a"}).status_code == 422

    # A malformed timeline is a 422 with the offending field, not a crash.
    r = client.post("/api/edit/timeline/gain", json={"timeline": {"fps": 30}, "layer_id": "a", "gain": 1})
    assert r.status_code == 422
    assert "duration_f" in r.json()["detail"]


# ---------------------------------------------------------------------------
# Canvas node versions, groups and dry-run generation (OpenFilm audit rows #44/#45).
# ---------------------------------------------------------------------------


def test_canvas_page_renders_version_group_and_generate_controls(client: TestClient) -> None:
    r = client.get("/ui/canvas")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "groups",
        "group-name",
        "board-group",
        "node-details",
        "node-details-kind",
        "node-details-versions",
        "node-details-asset",
        "node-details-image",
        "versions-drawer",
        "versions-close",
        "versions-node",
        "versions-list",
        "versions-empty",
        "versions-status",
    ):
        assert f'id="{element_id}"' in html, element_id
    # The drawer is a real dialog with a labelled title and live status, not a div soup.
    assert "<dialog" in html
    assert 'aria-labelledby="versions-title"' in html
    assert 'id="versions-status" class="min-h-4 text-xs" role="status" aria-live="polite"' in html
    # Group boxes are drawn on their own layer behind the wires.
    assert html.index('id="groups"') < html.index('id="wires"')


def test_canvas_board_script_has_version_group_and_generate_hooks(client: TestClient) -> None:
    r = client.get("/static/canvas_board.js")
    assert r.status_code == 200
    js = r.text
    for endpoint in (
        "/canvas/nodes/version",
        "/canvas/nodes/versions?node_id=",
        "/canvas/groups",
        "/canvas/generate",
    ):
        assert endpoint in js, endpoint
    for hook in (
        "saveVersion",
        "openVersions",
        "restoreVersion",
        "generateNode",
        "drawGroups",
        "refreshGroups",
        "showModal",
        "pngDataUri",
    ):
        assert hook in js, hook
    # The drawer and its rows are built with safe DOM APIs.
    assert "textContent" in js
    assert "aria-haspopup" in js
    assert "Saved versions of" in js
    # A generated PNG reaches the details panel through the <img> src property, never innerHTML.
    assert "data_uri" in js
    assert "node-details-image" in js
    assert "detailsImage.src = uri" in js


def test_canvas_node_versions_round_trip_and_empty_state(client: TestClient) -> None:
    node_id = "n-e2e-versions"
    empty = client.get("/api/editors/canvas/nodes/versions", params={"node_id": node_id})
    assert empty.status_code == 200
    assert empty.json() == {"node_id": node_id, "versions": [], "count": 0}

    first = client.post(
        "/api/editors/canvas/nodes/version",
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": "note", "text": "hello"}]},
    )
    assert first.status_code == 200
    payload = first.json()
    assert payload["node_id"] == node_id
    assert payload["version"] == 1
    assert payload["count"] == 1
    assert payload["nodes"] == [{"id": node_id, "kind": "note", "text": "hello"}]
    assert payload["saved_at"] > 0

    second = client.post(
        "/api/editors/canvas/nodes/version",
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": "note", "text": "hello v2"}]},
    )
    assert second.status_code == 200
    assert second.json()["version"] == 2

    listed = client.get("/api/editors/canvas/nodes/versions", params={"node_id": node_id})
    assert listed.status_code == 200
    data = listed.json()
    assert data["count"] == 2
    assert [version["version"] for version in data["versions"]] == [1, 2]
    assert data["versions"][0]["nodes"][0]["text"] == "hello"
    assert data["versions"][1]["nodes"][0]["text"] == "hello v2"
    for version in data["versions"]:
        assert {"version", "nodes", "saved_at"} <= set(version)


def test_canvas_node_versions_reject_an_empty_node_id(client: TestClient) -> None:
    for params in ({}, {"node_id": ""}, {"node_id": "   "}):
        assert client.get("/api/editors/canvas/nodes/versions", params=params).status_code == 400
    assert client.post("/api/editors/canvas/nodes/version", json={"node_id": "", "nodes": []}).status_code == 400


def test_canvas_groups_round_trip_and_empty_state(client: TestClient) -> None:
    # First group test: the process-local store starts empty (tests run in file order).
    assert client.get("/api/editors/canvas/groups").json() == {"groups": [], "count": 0}

    created = client.post("/api/editors/canvas/groups", json={"name": "Intro", "node_ids": ["n1", "n2"]})
    assert created.status_code == 200
    assert created.json() == {"name": "Intro", "node_ids": ["n1", "n2"]}

    updated = client.post("/api/editors/canvas/groups", json={"name": "Intro", "node_ids": ["n2", "n2", "n3"]})
    assert updated.status_code == 200
    assert updated.json()["node_ids"] == ["n2", "n3"]  # de-duplicated

    data = client.get("/api/editors/canvas/groups").json()
    assert data["count"] == 1  # the same name updates instead of duplicating
    assert data["groups"] == [{"name": "Intro", "node_ids": ["n2", "n3"]}]


def test_canvas_groups_reject_bad_input(client: TestClient) -> None:
    assert client.post("/api/editors/canvas/groups", json={"name": "", "node_ids": ["n1"]}).status_code == 400
    assert client.post("/api/editors/canvas/groups", json={"name": "  ", "node_ids": ["n1"]}).status_code == 400
    assert client.post("/api/editors/canvas/groups", json={"name": "Empty", "node_ids": []}).status_code == 400
    assert client.post("/api/editors/canvas/groups", json={"name": "Blank", "node_ids": ["  "]}).status_code == 400


def test_canvas_generate_renders_a_text_node_to_a_png(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The endpoint writes under Settings().data_dir, so point it at this test's own folder.
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    node_id = "n-e2e-generate"
    body = {"node_id": node_id, "kind": "image", "nodes": [{"id": node_id, "kind": "text", "text": "Hello canvas"}]}
    first = client.post("/api/editors/canvas/generate", json=body)
    assert first.status_code == 200
    payload = first.json()
    # The node payload decides the kind, not the legacy body field.
    assert payload["node_id"] == node_id
    assert payload["kind"] == "text"
    assert payload["version"] == 1
    assert payload["dry_run"] is False
    assert payload["asset"] == f"canvas_generated/{node_id}_v1.png"
    assert "error" not in payload
    uri = payload["data_uri"]
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.removeprefix("data:image/png;base64,"))
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(raw)) as img:
        assert img.format == "PNG"
        assert img.size == (1080, 1080)
    # The same pixels are on disk, at the path the endpoint reports relative to the data dir.
    asset = Settings().data_dir / payload["asset"]
    assert asset.is_file()
    assert asset.read_bytes() == raw

    # Same node and version in, same answer out.
    assert client.post("/api/editors/canvas/generate", json=body).json() == payload

    # With no node in the payload, the legacy body kind still renders.
    legacy = client.post("/api/editors/canvas/generate", json={"node_id": f"{node_id}-legacy", "kind": "text"})
    assert legacy.json()["dry_run"] is False
    assert legacy.json()["kind"] == "text"

    for text in ("v1", "v2"):
        saved = client.post(
            "/api/editors/canvas/nodes/version",
            json={"node_id": node_id, "nodes": [{"id": node_id, "text": text}]},
        )
        assert saved.status_code == 200
    latest = client.post("/api/editors/canvas/generate", json=body).json()
    assert latest["version"] == 2
    assert latest["asset"] == f"canvas_generated/{node_id}_v2.png"
    assert latest["dry_run"] is False
    assert (Settings().data_dir / latest["asset"]).is_file()


@pytest.mark.parametrize("kind", ["text", "number", "data"])
def test_canvas_generate_renders_every_renderable_kind(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    node_id = f"n-e2e-kind-{kind}"
    result = client.post(
        "/api/editors/canvas/generate",
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": kind, "text": "93% | 4, 9, 2"}]},
    ).json()
    assert result["kind"] == kind
    assert result["dry_run"] is False
    assert result["data_uri"].startswith("data:image/png;base64,")
    assert (Settings().data_dir / result["asset"]).is_file()


def test_canvas_generate_keeps_the_png_inside_the_generated_dir(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    generated = (Settings().data_dir / "canvas_generated").resolve()
    # Free-form node ids are sanitised: no traversal out of the generated-assets folder.
    for node_id in ("../evil id", "///"):
        result = client.post(
            "/api/editors/canvas/generate",
            json={"node_id": node_id, "nodes": [{"id": node_id, "kind": "text", "text": "hi"}]},
        ).json()
        assert result["dry_run"] is False
        asset = (Settings().data_dir / result["asset"]).resolve()
        assert asset.parent == generated
        assert asset.is_file()


def test_canvas_generate_falls_back_to_a_dry_run_when_the_render_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> dict[str, str]:
        raise RuntimeError("no font")

    monkeypatch.setattr("vicp.server.web.editors._canvas_generate_asset", boom)
    node_id = "n-e2e-broken"
    result = client.post(
        "/api/editors/canvas/generate",
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": "text", "text": "x"}]},
    ).json()
    assert result["dry_run"] is True
    assert result["error"] == "render failed: no font"
    assert result["asset"] == f"{node_id}_v1.png"
    assert "data_uri" not in result


def test_canvas_generate_unknown_kind_stays_a_dry_run(client: TestClient) -> None:
    node_id = "n-e2e-generate-dry"
    result = client.post("/api/editors/canvas/generate", json={"node_id": node_id, "kind": "image"}).json()
    assert result["node_id"] == node_id
    assert result["kind"] == "image"
    assert result["version"] == 1
    assert result["asset"] == f"{node_id}_v1.png"
    assert result["dry_run"] is True
    assert result["error"]
    assert "data_uri" not in result
    assert set(result) == {"node_id", "kind", "version", "asset", "dry_run", "error"}
    # A node payload with an unrenderable kind is still a dry run.
    note = client.post(
        "/api/editors/canvas/generate",
        json={"node_id": node_id, "nodes": [{"id": node_id, "kind": "note", "text": "hi"}]},
    ).json()
    assert note["dry_run"] is True
    assert note["kind"] == "note"
    assert note["error"]


def test_canvas_generate_rejects_a_bad_node_payload(client: TestClient) -> None:
    missing_id = client.post("/api/editors/canvas/generate", json={"node_id": "n-bad", "nodes": [{"kind": "text"}]})
    assert missing_id.status_code == 400
    assert "invalid node payload" in missing_id.json()["detail"]
    blank_id = client.post(
        "/api/editors/canvas/generate", json={"node_id": "n-bad", "nodes": [{"id": "  ", "kind": "text"}]}
    )
    assert blank_id.status_code == 400


def test_canvas_generate_rejects_an_empty_node_id(client: TestClient) -> None:
    assert client.post("/api/editors/canvas/generate", json={"node_id": ""}).status_code == 400
    assert client.post("/api/editors/canvas/generate", json={"node_id": "   "}).status_code == 400
    assert client.post("/api/editors/canvas/generate", json={}).status_code == 422


# ---------------------------------------------------------------------------
# Edit timeline EDL / FCPXML import (OpenFilm audit row #20): core parsing, in the UI.
# ---------------------------------------------------------------------------


EDL_IMPORT = """TITLE: imported cut
FCM: NON-DROP FRAME

001  AX       V     C        00:00:00:00 00:00:02:00 00:00:00:00 00:00:02:00
* FROM CLIP NAME: intro.mp4
002  AX       V     C        00:00:01:00 00:00:03:00 00:00:02:00 00:00:04:00
* FROM CLIP NAME: outro.mp4
"""

FCPXML_IMPORT = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080"/>
    <asset id="r2" name="intro.mp4" start="0s" duration="6000/3000s" hasVideo="1" format="r1"/>
  </resources>
  <library>
    <event name="demo">
      <project name="demo">
        <sequence format="r1" duration="6000/3000s" tcStart="0s" tcFormat="NDF">
          <spine>
            <asset-clip ref="r2" offset="0s" start="0s" duration="3000/3000s" name="intro.mp4"/>
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
"""


def test_edit_page_renders_import_controls(client: TestClient) -> None:
    r = client.get("/ui/edit")
    assert r.status_code == 200
    html = r.text
    for element_id in ("tl-import", "tl-import-file", "tl-import-format", "tl-import-run", "tl-import-status"):
        assert f'id="{element_id}"' in html, element_id
    assert 'accept=".edl,.xml"' in html
    # Every control is labelled and the result is announced.
    assert 'for="tl-import-file"' in html
    assert 'for="tl-import-format"' in html
    assert 'aria-describedby="tl-import-status"' in html
    assert 'id="tl-import-status"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html


def test_edit_timeline_script_wires_the_import_panel(client: TestClient) -> None:
    r = client.get("/static/edit_timeline.js")
    assert r.status_code == 200
    js = r.text
    assert "/api/edit/timeline/import" in js
    for hook in ("runImport", "tl-import-file", "tl-import-format", "tl-import-run", "file.text()"):
        assert hook in js, hook


def test_timeline_import_edl_replaces_the_layers(client: TestClient) -> None:
    r = client.post("/api/edit/timeline/import", json={"format": "edl", "text": EDL_IMPORT})
    assert r.status_code == 200
    data = r.json()
    # Same shape as the other edit actions: summary keys plus the full timeline.
    assert data["fps"] == 30
    assert data["size"] == [1920, 1080]
    assert data["duration_f"] == 120
    assert [(layer["id"], layer["start_f"], layer["end_f"], layer["kind"]) for layer in data["layers"]] == [
        ("intro.mp4", 0, 60, "video"),
        ("outro.mp4", 60, 120, "video"),
    ]
    timeline = data["timeline"]
    assert [layer["id"] for layer in timeline["layers"]] == ["intro.mp4", "outro.mp4"]
    assert timeline["layers"][0]["source"]["asset"] == "intro.mp4"
    assert timeline["layers"][1]["source"]["start_s"] == 1.0


def test_timeline_import_edl_honours_fps(client: TestClient) -> None:
    r = client.post("/api/edit/timeline/import", json={"format": "edl", "text": EDL_IMPORT, "fps": 25})
    assert r.status_code == 200
    data = r.json()
    assert data["fps"] == 25
    assert data["duration_f"] == 100


def test_timeline_import_fcpxml_works(client: TestClient) -> None:
    r = client.post("/api/edit/timeline/import", json={"format": "fcpxml", "text": FCPXML_IMPORT})
    assert r.status_code == 200
    data = r.json()
    assert data["fps"] == 30
    assert data["duration_f"] == 60
    assert [layer["id"] for layer in data["layers"]] == ["intro.mp4"]
    first = data["timeline"]["layers"][0]
    assert (first["start_f"], first["end_f"]) == (0, 30)
    assert first["source"]["kind"] == "video"


def test_timeline_import_invalid_text_is_422(client: TestClient) -> None:
    edl = client.post("/api/edit/timeline/import", json={"format": "edl", "text": "not an edl"})
    assert edl.status_code == 422
    assert "TITLE" in edl.json()["detail"]
    fcpxml = client.post("/api/edit/timeline/import", json={"format": "fcpxml", "text": "<fcpxml"})
    assert fcpxml.status_code == 422
    assert "well-formed" in fcpxml.json()["detail"]
    empty = client.post("/api/edit/timeline/import", json={"format": "edl", "text": "  "})
    assert empty.status_code == 422
    assert "empty" in empty.json()["detail"]


def test_timeline_import_unknown_format_is_422(client: TestClient) -> None:
    r = client.post("/api/edit/timeline/import", json={"format": "aaf", "text": EDL_IMPORT})
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "aaf" in detail
    assert "edl" in detail and "fcpxml" in detail


# ---------------------------------------------------------------------------
# The plugin runtime host surface (OpenFilm audit rows #29-#31): load, list, unload.
# ---------------------------------------------------------------------------


def test_plugins_page_renders_the_runtime_section(client: TestClient) -> None:
    r = client.get("/ui/plugins")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "plugins-runtime",
        "plugins-runtime-load",
        "plugins-runtime-sandboxed",
        "plugins-runtime-status",
        "plugins-runtime-table",
        "plugins-runtime-rows",
        "plugins-runtime-empty",
    ):
        assert f'id="{element_id}"' in html, element_id
    # The table is labelled, the status announces, and the load control is a real button.
    assert 'aria-label="Loaded plugins"' in html
    assert 'id="plugins-runtime-status"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    assert 'for="plugins-runtime-sandboxed"' in html


def test_plugins_runtime_script_wires_load_list_and_unload(client: TestClient) -> None:
    r = client.get("/static/plugins.js")
    assert r.status_code == 200
    js = r.text
    for endpoint in ("/runtime/load", "/runtime/list", "/runtime/unload"):
        assert endpoint in js, endpoint
    for hook in ("renderRuntime", "runtimeLoad", "runtimeRefresh", "runtimeUnload", "runtimeSummaryText"):
        assert hook in js, hook
    # Rows are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in js
    assert "textContent" in js


def test_plugin_runtime_load_list_unload_round_trip(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "runtime-plugins"
    _write_plugin(
        root,
        "alpha",
        {
            "name": "alpha",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "workbenches": ["cut"],
            "services": [{"name": "tts", "model": "kokoro"}],
            "connectors": ["github"],
        },
    )

    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert loaded.status_code == 200
    data = loaded.json()
    assert data["directory"] == str(root)
    assert data["loaded"] == ["alpha"]
    assert data["summary"] == {"workbench": 1, "service": 1, "connector": 1}
    (plugin,) = data["plugins"]
    assert plugin["name"] == "alpha"
    assert plugin["version"] == "1.0.0"
    assert plugin["kind"] == "editor"
    assert plugin["workbenches"] == ["cut"]
    assert plugin["services"] == ["tts"]
    assert plugin["connectors"] == ["github"]
    assert plugin["counts"] == {"workbench": 1, "service": 1, "connector": 1}
    assert plugin["errors"] == []

    listed = client.get("/api/editors/plugins/runtime/list")
    assert listed.status_code == 200
    assert listed.json()["summary"] == data["summary"]
    assert [p["name"] for p in listed.json()["plugins"]] == ["alpha"]

    unloaded = client.post("/api/editors/plugins/runtime/unload", json={"name": "alpha"})
    assert unloaded.status_code == 200
    assert unloaded.json()["name"] == "alpha"
    assert unloaded.json()["removed"] is True
    assert unloaded.json()["summary"] == {"workbench": 0, "service": 0, "connector": 0}
    assert unloaded.json()["plugins"] == []
    assert client.get("/api/editors/plugins/runtime/list").json()["plugins"] == []

    # A missing directory is an empty load, not an error.
    missing = client.post(
        "/api/editors/plugins/runtime/load", json={"directory": str(tmp_path / "missing"), "sandboxed": False}
    )
    assert missing.status_code == 200
    assert missing.json()["plugins"] == []


def test_plugin_runtime_reports_a_broken_plugin_without_failing(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "broken-plugins"
    plugin_dir = _write_plugin(
        root,
        "broken",
        {"name": "broken", "version": "0.0.1", "kind": "editor", "entry": "main.py", "workbenches": ["edit"]},
    )
    (plugin_dir / "main.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")

    r = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert r.status_code == 200  # one broken plugin never fails the request
    data = r.json()
    (plugin,) = data["plugins"]
    assert plugin["name"] == "broken"
    assert plugin["counts"] == {"workbench": 0, "service": 0, "connector": 0}
    assert plugin["errors"]
    assert all("boom" in error for error in plugin["errors"])
    assert data["summary"] == {"workbench": 0, "service": 0, "connector": 0}

    # It stays listed and unloadable by name even though nothing loaded.
    unloaded = client.post("/api/editors/plugins/runtime/unload", json={"name": "broken"})
    assert unloaded.status_code == 200
    assert unloaded.json()["removed"] is True
    assert unloaded.json()["plugins"] == []


# ---------------------------------------------------------------------------
# The Color page before/after split view and the LUT library panel.
# ---------------------------------------------------------------------------


def test_color_page_renders_compare_split_and_lut_panel(client: TestClient) -> None:
    r = client.get("/ui/color")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "compare-stage",
        "compare-before",
        "compare-after",
        "compare-divider",
        "compare-split",
        "compare-before-file",
        "compare-after-file",
        "compare-status",
    ):
        assert f'id="{element_id}"' in html, element_id
    # The split is a labelled range input: keyboard operable by construction.
    assert 'type="range"' in html
    assert 'for="compare-split"' in html
    assert "Split position" in html
    assert 'src="/static/color_compare.js"' in html
    # The LUT library panel with its live status.
    for element_id in ("lut-list", "lut-status", "lut-empty", "lut-refresh"):
        assert f'id="{element_id}"' in html, element_id
    assert 'aria-label="Available LUTs"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html


def test_color_compare_script_has_split_and_lut_hooks(client: TestClient) -> None:
    r = client.get("/static/color_compare.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    for marker in (
        "setSplit",
        "compare-split",
        "clipPath",
        "pointerdown",
        "setPointerCapture",
        "/api/editors/color/luts",
        "/api/editors/lut/load",
    ):
        assert marker in js, marker
    # Rows are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in js
    assert "textContent" in js


def test_color_luts_endpoint_missing_and_configured_directory(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.server.web import editors

    monkeypatch.setattr(editors, "_luts_dir", lambda: tmp_path / "missing")
    r = client.get("/api/editors/color/luts")
    assert r.status_code == 200
    assert r.json() == []

    luts = tmp_path / "luts"
    luts.mkdir()
    cube = luts / "warm.cube"
    cube.write_text(
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
        encoding="utf-8",
    )
    (luts / "cool.cube").write_text("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n", encoding="utf-8")
    (luts / "notes.txt").write_text("not a lut", encoding="utf-8")  # ignored

    monkeypatch.setattr(editors, "_luts_dir", lambda: luts)
    data = client.get("/api/editors/color/luts").json()
    assert [entry["name"] for entry in data] == ["cool.cube", "warm.cube"]
    assert data[1]["path"] == str(cube)
    assert data[1]["size_bytes"] == cube.stat().st_size


def test_color_lut_apply_endpoint_loads_a_cube(client: TestClient, tmp_path: Path) -> None:
    lut = tmp_path / "warm.cube"
    lut.write_text("LUT_3D_SIZE 2\n" + "0 0 0\n" * 8, encoding="utf-8")
    r = client.post("/api/editors/lut/load", json={"path": str(lut)})
    assert r.status_code == 200
    assert r.json() == {"size": 2}


# ---------------------------------------------------------------------------
# Library row actions: open in the editor, rename in place, delete after confirm.
# Every path stays confined to the productions root.
# ---------------------------------------------------------------------------


def _production(root: Path, name: str, *, film: bool = True) -> Path:
    """Create one production folder with a marker file and, by default, a film.html."""
    project = root / name
    project.mkdir(parents=True)
    (project / "project.json").write_text(json.dumps({"status": "done", "updated_at": 1.0}), encoding="utf-8")
    if film:
        (project / "film.html").write_text("<html><body><section></section></body></html>", encoding="utf-8")
    return project


def test_library_page_renders_actions_column(client: TestClient) -> None:
    html = client.get("/ui/library").text
    assert '<th scope="col" class="text-right">Actions</th>' in html


def test_library_script_wires_open_rename_and_delete(client: TestClient) -> None:
    js = client.get("/static/library.js").text
    for marker in (
        "/api/editors/library/open",
        "/api/editors/library/rename",
        "/api/editors/library/delete",
        "openProject",
        "renameProject",
        "deleteProject",
        "Confirm delete",
        "aria-label",
    ):
        assert marker in js, marker
    # Rows are built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in js
    assert "textContent" in js


def test_library_rename_round_trip(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    _production(root, "alpha")

    r = client.post(
        "/api/editors/library/rename",
        json={"root": str(root), "old_name": "alpha", "new_name": "beta"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["old_name"] == "alpha"
    assert data["name"] == "beta"
    assert Path(data["path"]) == (root / "beta").resolve()
    assert not (root / "alpha").exists()
    assert (root / "beta" / "film.html").is_file()

    listed = client.get("/api/editors/library/productions", params={"root": str(root)}).json()
    assert [entry["project"] for entry in listed["entries"]] == ["beta"]


def test_library_rename_rejects_traversal_and_unsafe_names(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    _production(root, "alpha")
    outside = tmp_path / "outside"
    outside.mkdir()

    for bad in ("../outside", "a/b", "a\\b", "..", ".", "", "   "):
        r = client.post(
            "/api/editors/library/rename",
            json={"root": str(root), "old_name": "alpha", "new_name": bad},
        )
        assert r.status_code == 400, bad
    assert (root / "alpha").is_dir()
    assert outside.is_dir()

    # The source name is validated the same way.
    r = client.post(
        "/api/editors/library/rename",
        json={"root": str(root), "old_name": "../outside", "new_name": "moved"},
    )
    assert r.status_code == 400
    assert not (tmp_path / "moved").exists()

    # An existing target is never overwritten.
    _production(root, "gamma")
    r = client.post(
        "/api/editors/library/rename",
        json={"root": str(root), "old_name": "alpha", "new_name": "gamma"},
    )
    assert r.status_code == 400
    assert (root / "alpha").is_dir()
    assert (root / "gamma").is_dir()

    # A missing source or root is a 404.
    missing = client.post(
        "/api/editors/library/rename",
        json={"root": str(root), "old_name": "nope", "new_name": "x"},
    )
    assert missing.status_code == 404
    for bad_root in ("", str(tmp_path / "missing")):
        no_root = client.post(
            "/api/editors/library/rename",
            json={"root": bad_root, "old_name": "alpha", "new_name": "x"},
        )
        assert no_root.status_code == 404, bad_root


def test_library_delete_requires_confirm(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    project = _production(root, "alpha")

    for payload in ({"root": str(root), "name": "alpha"}, {"root": str(root), "name": "alpha", "confirm": False}):
        r = client.post("/api/editors/library/delete", json=payload)
        assert r.status_code == 400
        assert "confirm" in r.json()["detail"]
    assert project.is_dir()


def test_library_delete_with_confirm_removes_the_production(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    project = _production(root, "alpha")

    r = client.post("/api/editors/library/delete", json={"root": str(root), "name": "alpha", "confirm": True})
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["deleted"] is True
    assert data["name"] == "alpha"
    assert not project.exists()
    assert client.get("/api/editors/library/productions", params={"root": str(root)}).json()["entries"] == []

    # A plain file is deleted too, not only a production folder.
    stray = root / "notes.txt"
    stray.write_text("temp", encoding="utf-8")
    r = client.post("/api/editors/library/delete", json={"root": str(root), "name": "notes.txt", "confirm": True})
    assert r.status_code == 200
    assert not stray.exists()


def test_library_delete_refuses_paths_outside_root(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    root.mkdir()
    outside = tmp_path / "keep"
    outside.mkdir()
    (outside / "important.txt").write_text("keep me", encoding="utf-8")
    # A symlink inside the root that resolves outside it must not be followed.
    (root / "link").symlink_to(outside, target_is_directory=True)

    for name in ("../keep", str(outside), "a/b", "link"):
        r = client.post("/api/editors/library/delete", json={"root": str(root), "name": name, "confirm": True})
        assert r.status_code == 400, name
    assert outside.is_dir()
    assert (outside / "important.txt").is_file()


def test_library_open_returns_the_film_url(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    project = _production(root, "alpha")

    r = client.get("/api/editors/library/open", params={"root": str(root), "name": "alpha"})
    assert r.status_code == 200
    data = r.json()
    assert data["project"] == "alpha"
    assert Path(data["film"]) == (project / "film.html").resolve()
    assert data["url"].startswith("/api/editors/library/film?")

    # The URL really serves the project's page, sandboxed away from the dashboard origin.
    served = client.get(data["url"])
    assert served.status_code == 200
    assert "text/html" in served.headers["content-type"]
    assert served.headers["content-security-policy"] == "sandbox allow-scripts"
    assert "<section>" in served.text


def test_library_open_missing_film_is_404(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "productions"
    _production(root, "alpha", film=False)

    r = client.get("/api/editors/library/open", params={"root": str(root), "name": "alpha"})
    assert r.status_code == 404
    assert "film.html" in r.json()["detail"]

    # A missing production, an unsafe name and a missing root are refused too.
    assert client.get("/api/editors/library/open", params={"root": str(root), "name": "nope"}).status_code == 404
    assert client.get("/api/editors/library/open", params={"root": str(root), "name": "../x"}).status_code == 400
    missing_root = client.get("/api/editors/library/open", params={"root": str(tmp_path / "missing"), "name": "a"})
    assert missing_root.status_code == 404
    assert client.get("/api/editors/library/film", params={"root": str(root), "name": "alpha"}).status_code == 404


# ---------------------------------------------------------------------------
# The Backlot events feed (OpenMontage audit rows #39/#42): the board shows the log.
# ---------------------------------------------------------------------------


def test_backlot_page_renders_events_panel_and_script(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    html = r.text
    assert '<ul id="backlot-events"' in html
    assert 'aria-label="Event log"' in html
    assert 'aria-live="off"' in html  # the feed must not chatter at screen readers
    assert 'id="backlot-events-clear"' in html
    assert "Clear view" in html
    assert 'id="backlot-events-empty"' in html
    assert 'src="/static/backlot.js"' in html

    js = client.get("/static/backlot.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"].lower()
    assert "/api/backlot/log" in js.text
    assert "loadEvents" in js.text


def test_backlot_log_is_empty_without_an_events_file(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    r = client.get("/api/backlot/log", params={"root": str(proj)})
    assert r.status_code == 200
    assert r.json() == []
    # The log stays read-only: a missing events.json is not created by the read.
    assert not (proj / "events.json").exists()

    # A missing or blank root is a 404, like the other backlot endpoints.
    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/backlot/log", params={"root": bad_root}).status_code == 404


def test_backlot_log_round_trips_entries_newest_first(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    entries = [
        {"kind": "stage_started", "payload": {"stage": "script"}, "timestamp": 100.0},
        {"kind": "stage_done", "payload": {"stage": "script", "cost_usd": 1.5}, "timestamp": 300.0},
        {"kind": "render_started", "payload": {"frames": 120}, "timestamp": 200.0},
    ]
    (proj / "events.json").write_text(json.dumps(entries), encoding="utf-8")

    data = client.get("/api/backlot/log", params={"root": str(proj)}).json()
    assert [entry["kind"] for entry in data] == ["stage_done", "render_started", "stage_started"]
    assert data[0]["payload"] == {"stage": "script", "cost_usd": 1.5}
    assert data[0]["timestamp"] == 300.0

    # since keeps entries at or after the timestamp, still newest first.
    filtered = client.get("/api/backlot/log", params={"root": str(proj), "since": 200}).json()
    assert [entry["kind"] for entry in filtered] == ["stage_done", "render_started"]


def test_backlot_log_keeps_the_newest_200_entries(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    entries = [{"kind": f"tick-{i}", "payload": {"i": i}, "timestamp": float(i)} for i in range(250)]
    (proj / "events.json").write_text(json.dumps(entries), encoding="utf-8")

    data = client.get("/api/backlot/log", params={"root": str(proj)}).json()
    assert len(data) == 200
    assert data[0]["kind"] == "tick-249"
    assert data[-1]["kind"] == "tick-50"


# ---------------------------------------------------------------------------
# The Backlot replay (OpenMontage audit row #42): the log as a scrubbable run.
# ---------------------------------------------------------------------------


def test_backlot_replay_is_empty_without_an_events_file(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    r = client.get("/api/backlot/replay", params={"root": str(proj)})
    assert r.status_code == 200
    assert r.json() == {"project": "proj", "frames": [], "duration_s": 0.0}
    # The replay stays read-only: a missing events.json is not created by the read.
    assert not (proj / "events.json").exists()

    # A missing or blank root is a 404, like the other backlot endpoints.
    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/backlot/replay", params={"root": bad_root}).status_code == 404


def test_backlot_replay_round_trips_frames_from_the_event_log(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    entries = [
        {"kind": "stage_done", "payload": {"stage": "script", "cost_usd": 1.5}, "timestamp": 300.0},
        {"kind": "stage_started", "payload": {"stage": "script"}, "timestamp": 100.0},
        {"kind": "render_started", "payload": {"frames": 120}, "timestamp": 200.0},
    ]
    (proj / "events.json").write_text(json.dumps(entries), encoding="utf-8")

    data = client.get("/api/backlot/replay", params={"root": str(proj)}).json()
    assert data["project"] == "proj"
    # build_replay sorts by timestamp and maps kind -> event, payload -> payload.
    assert [frame["timestamp_s"] for frame in data["frames"]] == [100.0, 200.0, 300.0]
    assert [frame["event"] for frame in data["frames"]] == ["stage_started", "render_started", "stage_done"]
    assert data["frames"][1]["payload"] == {"frames": 120}
    assert data["frames"][1]["stage"] == ""
    assert data["duration_s"] == 200.0


def test_backlot_replay_at_a_time_returns_the_events_so_far(client: TestClient, tmp_path: Path) -> None:
    """frames_at through the endpoint: `at` keeps the frames at or before t."""
    proj = tmp_path / "proj"
    proj.mkdir()
    entries = [
        {"kind": "open", "payload": {"i": 0}, "timestamp": 10.0},
        {"kind": "cut", "payload": {"i": 1}, "timestamp": 20.0},
        {"kind": "grade", "payload": {"i": 2}, "timestamp": 30.0},
    ]
    (proj / "events.json").write_text(json.dumps(entries), encoding="utf-8")

    def kinds(at: float) -> list[str]:
        params = {"root": str(proj), "at": at}
        return [frame["event"] for frame in client.get("/api/backlot/replay", params=params).json()["frames"]]

    assert kinds(9.0) == []
    assert kinds(20.0) == ["open", "cut"]  # inclusive at the boundary
    assert kinds(25.0) == ["open", "cut"]
    assert kinds(30.0) == ["open", "cut", "grade"]
    assert kinds(999.0) == ["open", "cut", "grade"]


def test_backlot_page_renders_replay_scrubber_and_script(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    html = r.text
    assert 'id="backlot-replay-scrubber"' in html
    assert 'type="range"' in html
    assert 'id="backlot-replay-play"' in html
    assert 'aria-pressed="false"' in html
    assert 'id="backlot-replay-time"' in html
    assert 'id="backlot-replay-stage"' in html
    assert 'id="backlot-replay-event"' in html
    assert 'id="backlot-replay-payload"' in html
    assert 'id="backlot-replay-frames"' in html
    assert 'aria-label="Recent replay frames"' in html

    js = client.get("/static/backlot.js")
    assert js.status_code == 200
    assert "/api/backlot/replay" in js.text
    assert "loadReplay" in js.text
    assert "renderReplay" in js.text
    assert "requestAnimationFrame" in js.text
    assert 'addEventListener("input"' in js.text


# ---------------------------------------------------------------------------
# The Backlot Decisions rail (OpenMontage audit row #26): the decision log.
# ---------------------------------------------------------------------------


def test_backlot_decisions_is_empty_without_a_decision_log(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    r = client.get("/api/backlot/decisions", params={"root": str(proj)})
    assert r.status_code == 200
    assert r.json() == []
    # The rail stays read-only: a missing decisions.json is not created by the read.
    assert not (proj / "decisions.json").exists()

    # A malformed log is an empty rail too, never an error.
    (proj / "decisions.json").write_text("{not json", encoding="utf-8")
    assert client.get("/api/backlot/decisions", params={"root": str(proj)}).json() == []


def test_backlot_decisions_round_trips_newest_first_and_limit(client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    entries = [
        {
            "stage": "script",
            "choice": "short hook",
            "alternatives": ["long intro"],
            "confidence": 0.7,
            "reasoning": "retention",
            "timestamp": 100.0,
        },
        {
            "stage": "render",
            "choice": "prores",
            "alternatives": ["h264"],
            "confidence": 0.9,
            "reasoning": "master",
            "timestamp": 300.0,
        },
        {
            "stage": "music",
            "choice": "piano",
            "alternatives": [],
            "confidence": 0.5,
            "reasoning": "mood",
            "timestamp": 200.0,
        },
        "not a decision",
    ]
    (proj / "decisions.json").write_text(json.dumps(entries), encoding="utf-8")

    data = client.get("/api/backlot/decisions", params={"root": str(proj)}).json()
    assert [d["stage"] for d in data] == ["render", "music", "script"]
    assert data[0] == {
        "stage": "render",
        "choice": "prores",
        "alternatives": ["h264"],
        "confidence": 0.9,
        "reasoning": "master",
        "timestamp": 300.0,
    }

    capped = client.get("/api/backlot/decisions", params={"root": str(proj), "limit": 2}).json()
    assert [d["stage"] for d in capped] == ["render", "music"]


def test_backlot_decisions_404_for_a_bad_root(client: TestClient, tmp_path: Path) -> None:
    for bad_root in ("", str(tmp_path / "missing")):
        assert client.get("/api/backlot/decisions", params={"root": bad_root}).status_code == 404


def test_backlot_page_renders_decisions_panel_and_script(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    html = r.text
    assert 'id="backlot-decisions"' in html
    assert 'aria-label="Decision log"' in html
    assert 'id="backlot-decisions-filter"' in html
    assert 'type="search"' in html
    assert 'id="backlot-decisions-empty"' in html

    js = client.get("/static/backlot.js")
    assert js.status_code == 200
    assert "/api/backlot/decisions" in js.text
    assert "loadDecisions" in js.text
    assert "renderDecisions" in js.text


# ---------------------------------------------------------------------------
# The workbench host surface (OpenFilm audit rows #29-#31): serve and run.
# ---------------------------------------------------------------------------


WORKBENCH_CSP = "sandbox allow-scripts; default-src 'self' data:"


@pytest.fixture
def runtime_registry(client: TestClient) -> Iterator[None]:
    """Leave the process-local plugin registry as the test found it."""
    before = {p["name"] for p in client.get("/api/editors/plugins/runtime/list").json()["plugins"]}
    yield
    for plugin in client.get("/api/editors/plugins/runtime/list").json()["plugins"]:
        if plugin["name"] not in before:
            client.post("/api/editors/plugins/runtime/unload", json={"name": plugin["name"]})


def _load_workbench_plugin(
    client: TestClient, root: Path, folder: str, *, entry: str, source: str, workbench: str
) -> None:
    """Write one plugin declaring ``workbench`` and load it into the shared runtime registry."""
    _write_plugin(
        root,
        folder,
        {"name": folder, "version": "1.0.0", "kind": "editor", "entry": entry, "workbenches": [workbench]},
        entry=entry,
        source=source,
    )
    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert loaded.status_code == 200
    assert loaded.json()["summary"]["workbench"] == 1


@pytest.mark.usefixtures("runtime_registry")
def test_workbench_page_serves_an_html_entry_with_a_strict_csp(client: TestClient, tmp_path: Path) -> None:
    page_html = "<html><body><h1>Hello workbench</h1></body></html>"
    _load_workbench_plugin(
        client, tmp_path / "plugins", "htmlbench", entry="index.html", source=page_html, workbench="html-bench"
    )

    page = client.get("/plugins/workbench", params={"name": "html-bench"})
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert page.headers["content-security-policy"] == WORKBENCH_CSP
    assert page.text == page_html

    # A page is not runnable code.
    ran = client.post("/plugins/workbench/run", json={"name": "html-bench", "params": {}})
    assert ran.status_code == 400
    assert "page" in ran.json()["detail"]


PY_BENCH_ENTRY = '''"""Echo workbench."""


def run(params):
    """Echo the params back."""
    return {"echo": params, "ok": True}
'''


@pytest.mark.usefixtures("runtime_registry")
def test_workbench_page_renders_a_python_entry_and_run_returns_its_json(client: TestClient, tmp_path: Path) -> None:
    _load_workbench_plugin(
        client, tmp_path / "plugins", "pybench", entry="main.py", source=PY_BENCH_ENTRY, workbench="py-bench"
    )

    page = client.get("/plugins/workbench", params={"name": "py-bench"})
    assert page.status_code == 200
    assert page.headers["content-security-policy"] == WORKBENCH_CSP
    assert "Echo workbench." in page.text  # the module docstring
    assert "run(params)" in page.text  # the run signature
    assert 'action="/plugins/workbench/run"' in page.text
    assert 'name="name" value="py-bench"' in page.text
    assert 'name="params"' in page.text

    # The JSON body the API and the workbench page's fetch would send.
    ran = client.post("/plugins/workbench/run", json={"name": "py-bench", "params": {"n": 2}})
    assert ran.status_code == 200
    assert ran.json() == {"echo": {"n": 2}, "ok": True}

    # The generated page's form posts form-encoded params.
    formatted = client.post("/plugins/workbench/run", data={"name": "py-bench", "params": '{"n": 3}'})
    assert formatted.status_code == 200
    assert formatted.json() == {"echo": {"n": 3}, "ok": True}

    bad = client.post("/plugins/workbench/run", data={"name": "py-bench", "params": "not json"})
    assert bad.status_code == 400
    assert "params" in bad.json()["detail"]
    assert client.post("/plugins/workbench/run", json={"name": "py-bench", "params": []}).status_code == 400
    assert client.post("/plugins/workbench/run", json={"params": {}}).status_code == 400
    assert client.post("/plugins/workbench/run", json=[]).status_code == 422


def test_workbench_unknown_name_is_404(client: TestClient) -> None:
    assert client.get("/plugins/workbench", params={"name": "nope"}).status_code == 404
    assert client.post("/plugins/workbench/run", json={"name": "nope", "params": {}}).status_code == 404


@pytest.mark.usefixtures("runtime_registry")
def test_workbench_run_broken_entry_is_400(client: TestClient, tmp_path: Path) -> None:
    _load_workbench_plugin(
        client,
        tmp_path / "plugins",
        "brokenbench",
        entry="main.py",
        source="def run(params):\n    raise ValueError('boom')\n",
        workbench="broken-bench",
    )
    ran = client.post("/plugins/workbench/run", json={"name": "broken-bench", "params": {}})
    assert ran.status_code == 400
    assert "boom" in ran.json()["detail"]


def test_plugins_script_opens_each_loaded_workbench_in_a_sandboxed_tab(client: TestClient) -> None:
    js = client.get("/static/plugins.js").text
    assert "/plugins/workbench?name=" in js
    assert '"_blank"' in js
    assert "noopener" in js


# ---------------------------------------------------------------------------
# The plugin runtime service and connector descriptors (host surface): the
# registry's services and connectors, as the Plugins page and MCP tools read them.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_services_and_connectors_routes_are_empty_without_plugins(client: TestClient) -> None:
    assert client.get("/api/editors/plugins/services").json() == {"services": []}
    assert client.get("/api/editors/plugins/connectors").json() == {"connectors": []}


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_services_and_connectors_routes_describe_a_loaded_plugin(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VICP_E2E_PLUGIN_TTS_KEY", raising=False)
    root = tmp_path / "descriptor-plugins"
    _write_plugin(
        root,
        "alpha",
        {
            "name": "alpha",
            "version": "1.0.0",
            "kind": "editor",
            "entry": "main.py",
            "services": [
                {
                    "name": "tts",
                    "models": "kokoro, sherpa",
                    "api_key_env": "VICP_E2E_PLUGIN_TTS_KEY",
                    "base_url": "https://tts.example",
                },
                {"name": "stt"},
            ],
            "connectors": ["github", "slack"],
        },
    )
    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert loaded.status_code == 200

    services = client.get("/api/editors/plugins/services")
    assert services.status_code == 200
    assert services.json() == {
        "services": [
            {
                "name": "tts",
                "plugin": "alpha",
                "api_key_env": "VICP_E2E_PLUGIN_TTS_KEY",
                "configured": False,
                "models": ["kokoro", "sherpa"],
                "base_url": "https://tts.example",
            },
            {
                "name": "stt",
                "plugin": "alpha",
                "api_key_env": None,
                "configured": False,
                "models": [],
                "base_url": None,
            },
        ]
    }
    connectors = client.get("/api/editors/plugins/connectors")
    assert connectors.status_code == 200
    assert connectors.json() == {
        "connectors": [
            {"name": "github", "plugin": "alpha", "target": "", "operations": []},
            {"name": "slack", "plugin": "alpha", "target": "", "operations": []},
        ]
    }

    monkeypatch.setenv("VICP_E2E_PLUGIN_TTS_KEY", "super-secret")
    configured = client.get("/api/editors/plugins/services").json()
    assert configured["services"][0]["configured"] is True
    assert configured["services"][1]["configured"] is False
    # The key's value is reported as presence only, never echoed back.
    assert "super-secret" not in json.dumps(configured)

    client.post("/api/editors/plugins/runtime/unload", json={"name": "alpha"})
    assert client.get("/api/editors/plugins/services").json() == {"services": []}
    assert client.get("/api/editors/plugins/connectors").json() == {"connectors": []}


def test_plugins_page_renders_the_services_and_connectors_panels(client: TestClient) -> None:
    r = client.get("/ui/plugins")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "plugins-services-title",
        "plugins-services",
        "plugins-services-empty",
        "plugins-connectors-title",
        "plugins-connectors",
        "plugins-connectors-empty",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert 'aria-label="Plugin services"' in html
    assert 'aria-label="Plugin connectors"' in html


def test_plugins_runtime_script_wires_services_and_connectors(client: TestClient) -> None:
    r = client.get("/static/plugins.js")
    assert r.status_code == 200
    js = r.text
    for endpoint in ("/services", "/connectors"):
        assert endpoint in js, endpoint
    for hook in ("runtimeServiceRow", "runtimeConnectorRow", "runtimeRefreshServices", "Configured", "Not configured"):
        assert hook in js, hook


# ---------------------------------------------------------------------------
# The confined service proxy (OpenFilm audit rows #29-#31): a declared service
# is callable - within its base URL, with its own key, never past either.
# ---------------------------------------------------------------------------

SERVICE_KEY_ENV = "VICP_E2E_SERVICE_PROXY_KEY"
SERVICE_KEY = "super-secret-service-key"


def _load_service_plugin(client: TestClient, root: Path, *, plugin: str, service: dict[str, object]) -> None:
    """Write one plugin declaring ``service`` and load it into the shared runtime registry."""
    _write_plugin(
        root,
        plugin,
        {"name": plugin, "version": "1.0.0", "kind": "editor", "entry": "main.py", "services": [service]},
    )
    loaded = client.post("/api/editors/plugins/runtime/load", json={"directory": str(root), "sandboxed": False})
    assert loaded.status_code == 200


def _call_service(client: TestClient, name: str, path: str, **extra: object) -> httpx.Response:
    """POST one service request through the proxy endpoint."""
    return client.post(
        "/api/editors/plugins/services/request",
        json={"name": name, "path": path, **extra},
    )


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_without_its_key_is_400(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(SERVICE_KEY_ENV, raising=False)
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="no-key",
        service={"name": "no-key-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "https://svc.example"},
    )
    _load_service_plugin(client, tmp_path / "proxy-plugins", plugin="anonymous", service={"name": "anonymous-svc"})
    r = _call_service(client, "no-key-svc", "/v1/models")
    assert r.status_code == 400
    assert SERVICE_KEY_ENV in r.json()["detail"]
    assert "not configured" in r.json()["detail"]
    # A service with no key env at all cannot be called either.
    anonymous = _call_service(client, "anonymous-svc", "/v1/models")
    assert anonymous.status_code == 400
    assert "api_key_env" in anonymous.json()["detail"]


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_without_base_url_is_400(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY)
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="no-base",
        service={"name": "no-base-svc", "api_key_env": SERVICE_KEY_ENV},
    )
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="ftp-base",
        service={"name": "ftp-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "ftp://files.example"},
    )
    r = _call_service(client, "no-base-svc", "/v1/models")
    assert r.status_code == 400
    assert "base_url" in r.json()["detail"]
    ftp = _call_service(client, "ftp-svc", "/v1/models")
    assert ftp.status_code == 400
    assert "http(s)" in ftp.json()["detail"]


def test_plugin_service_request_unknown_service_is_404(client: TestClient) -> None:
    r = _call_service(client, "no-such-service", "/v1/models")
    assert r.status_code == 404
    assert "no-such-service" in r.json()["detail"]


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_refuses_paths_that_escape_the_base(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.server.web import editors

    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY)
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={})

    monkeypatch.setattr(editors, "_SERVICE_TRANSPORT", httpx.MockTransport(handler))
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="confined",
        service={"name": "confined-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "https://api.example/v1"},
    )
    for bad in (
        "../admin",
        "a/../b",
        "a/../../admin",
        "https://evil.example/x",
        "//evil.example/x",
        "%2e%2e/admin",
        "a/%2f..%2fb",
    ):
        r = _call_service(client, "confined-svc", bad)
        assert r.status_code == 400, bad
        assert "path" in r.json()["detail"], bad
    # Nothing unsafe ever reached the transport.
    assert calls == []


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_proxies_a_call(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.server.web import editors

    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        payload = json.loads(request.content) if request.content else {}
        return httpx.Response(200, json={"echo": payload, "model": "kokoro"})

    monkeypatch.setattr(editors, "_SERVICE_TRANSPORT", httpx.MockTransport(handler))
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="echo",
        service={"name": "echo-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "https://api.example/v1/"},
    )

    r = _call_service(client, "echo-svc", "/echo", method="post", payload={"input": "hello"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == 200
    assert data["json"] == {"echo": {"input": "hello"}, "model": "kokoro"}
    (request,) = seen
    # base_url (with its trailing slash) + the relative path, method and payload.
    assert str(request.url) == "https://api.example/v1/echo"
    assert request.method == "POST"
    assert request.headers["authorization"] == f"Bearer {SERVICE_KEY}"
    assert SERVICE_KEY not in r.text

    # A GET carries the payload as query parameters instead of a body.
    _call_service(client, "echo-svc", "/models", payload={"limit": 2})
    get_request = seen[-1]
    assert str(get_request.url) == "https://api.example/v1/models?limit=2"
    assert get_request.method == "GET"
    assert not get_request.content

    # A nested GET value is sent as its JSON text.
    _call_service(client, "echo-svc", "/models", payload={"filter": {"a": 1}})
    assert seen[-1].url.params["filter"] == '{"a": 1}'


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_transport_failure_is_502(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.server.web import editors

    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(editors, "_SERVICE_TRANSPORT", httpx.MockTransport(handler))
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="down",
        service={"name": "down-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "https://api.example"},
    )
    r = _call_service(client, "down-svc", "/x")
    assert r.status_code == 502
    assert "service request failed" in r.json()["detail"]
    assert SERVICE_KEY not in r.text


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_request_passes_upstream_errors_through(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.server.web import editors

    monkeypatch.setenv(SERVICE_KEY_ENV, SERVICE_KEY)
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="error",
        service={"name": "error-svc", "api_key_env": SERVICE_KEY_ENV, "base_url": "https://api.example"},
    )

    def json_handler(request: httpx.Request) -> httpx.Response:
        # A hostile upstream that echoes the key back in its body, nested in a list too.
        return httpx.Response(418, json={"error": "teapot", "key": SERVICE_KEY, "items": [SERVICE_KEY, 7]})

    monkeypatch.setattr(editors, "_SERVICE_TRANSPORT", httpx.MockTransport(json_handler))
    r = _call_service(client, "error-svc", "/boom")
    assert r.status_code == 418  # the upstream status is mirrored
    assert r.json() == {
        "status": 418,
        "json": {"error": "teapot", "key": "[redacted]", "items": ["[redacted]", 7]},
    }
    assert SERVICE_KEY not in r.text

    def text_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"boom with {SERVICE_KEY}")

    monkeypatch.setattr(editors, "_SERVICE_TRANSPORT", httpx.MockTransport(text_handler))
    r = _call_service(client, "error-svc", "/boom")
    assert r.status_code == 500
    assert r.json() == {"status": 500, "text": "boom with [redacted]"}
    assert SERVICE_KEY not in r.text


def test_plugin_service_request_validates_its_body(client: TestClient) -> None:
    bad_method = client.post(
        "/api/editors/plugins/services/request",
        json={"name": "svc", "path": "/x", "method": "TRACE"},
    )
    assert bad_method.status_code == 422
    assert "must be one of" in json.dumps(bad_method.json())
    assert client.post("/api/editors/plugins/services/request", json={"name": "svc", "path": "   "}).status_code == 422
    assert client.post("/api/editors/plugins/services/request", json={"name": "svc"}).status_code == 422


@pytest.mark.usefixtures("runtime_registry")
def test_plugin_service_models_route(client: TestClient, tmp_path: Path) -> None:
    _load_service_plugin(
        client,
        tmp_path / "proxy-plugins",
        plugin="models",
        service={"name": "models-svc", "models": "kokoro, sherpa"},
    )
    r = client.get("/api/editors/plugins/services/models-svc/models")
    assert r.status_code == 200
    assert r.json() == {"name": "models-svc", "models": ["kokoro", "sherpa"]}
    assert client.get("/api/editors/plugins/services/nope/models").status_code == 404


def test_plugins_services_panel_offers_a_dom_safe_call_form(client: TestClient) -> None:
    js = client.get("/static/plugins.js").text
    for marker in (
        "/services/request",
        "serviceCallForm",
        "serviceCall",
        'method: "POST"',
        "JSON.parse",
        'setAttribute("role", "status")',
        'setAttribute("aria-live", "polite")',
    ):
        assert marker in js, marker
    # The form is built with safe DOM APIs, never by injecting server strings as HTML.
    assert "innerHTML" not in js
    html = client.get("/ui/plugins").text
    assert 'id="plugins-services"' in html
    assert 'aria-label="Plugin services"' in html


# ---------------------------------------------------------------------------
# The Screening preview player: a PNG frame route and the page that steps it.
# ---------------------------------------------------------------------------


def _preview_session(client: TestClient) -> str:
    """Create a session with one tiny text timeline, the pattern of the service tests."""
    from vicp.schemas import Timeline

    svc = client.app.state.service
    session = svc.create_session("preview player")
    svc.save_timeline(
        session.id,
        "main",
        Timeline.model_validate(
            {
                "width": 64,
                "height": 36,
                "duration_f": 15,
                "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}}],
            }
        ),
    )
    return session.id


def test_preview_frame_route_returns_a_png(client: TestClient) -> None:
    svc = client.app.state.service
    sid = _preview_session(client)
    try:
        r = client.get(
            "/api/editors/preview/frame",
            params={"session_id": sid, "frame": 0, "width": 64},
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/png"
        assert r.content.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(r.content)) as img:
            assert img.format == "PNG"
            assert img.width <= 64
        # The width defaults to 640 and the timeline to "main"; past-the-end frames clamp.
        default = client.get("/api/editors/preview/frame", params={"session_id": sid, "frame": 99})
        assert default.status_code == 200
        with Image.open(io.BytesIO(default.content)) as img:
            assert img.width <= 64  # the 64x36 timeline cannot grow to the requested width
    finally:
        svc.delete_session(sid)


def test_preview_frame_route_unknown_session_is_404(client: TestClient) -> None:
    r = client.get(
        "/api/editors/preview/frame",
        params={"session_id": "00000000-0000-0000-0000-000000000000", "frame": 0},
    )
    assert r.status_code == 404
    assert "not found" in r.json()["error"]


def test_preview_frame_route_validates_its_params(client: TestClient) -> None:
    for params in (
        {"frame": 0},  # session_id is required
        {"session_id": "x", "frame": -1},
        {"session_id": "x", "frame": 0, "width": 1},
        {"session_id": "x", "frame": 0, "width": 5000},
        {"session_id": "x", "frame": "not-a-number"},
    ):
        assert client.get("/api/editors/preview/frame", params=params).status_code == 422, params


def test_screening_page_renders_the_preview_player(client: TestClient) -> None:
    html = client.get("/ui/screening").text
    for element_id in (
        "preview-player",
        "player-session",
        "player-timeline",
        "player-canvas",
        "player-play",
        "player-buffering",
        "player-status",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert 'src="/static/screening_player.js"' in html
    assert 'placeholder="session id"' in html
    assert 'value="main"' in html
    assert 'aria-pressed="false"' in html
    assert 'tabindex="0"' in html  # the canvas takes keyboard focus
    assert 'id="player-status" role="status" aria-live="polite"' in html
    assert 'id="player-buffering"' in html and "hidden" in html


def test_screening_player_script_is_served_with_fetch_markers(client: TestClient) -> None:
    r = client.get("/static/screening_player.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    for marker in (
        "/preview/frame",
        "session_id",
        'searchParams.set("frame"',
        'searchParams.set("width"',
        "requestAnimationFrame",
        "cancelAnimationFrame",
        "setBuffering",
        "No preview frame",
        "ArrowRight",
        "ArrowLeft",
    ):
        assert marker in js, marker
    # The frame is drawn from a fetched blob, and nothing is injected as HTML.
    assert "createObjectURL" in js
    assert "innerHTML" not in js


# ---------------------------------------------------------------------------
# Applying the canvas board to a timeline (OpenFilm audit rows #21/#44).
# ---------------------------------------------------------------------------


def test_canvas_to_timeline_route_composes_the_board(client: TestClient) -> None:
    r = client.post(
        "/api/editors/canvas/to-timeline",
        json={
            "fps": 30,
            "width": 1920,
            "height": 1080,
            "nodes": [
                {"id": "title", "kind": "text", "text": "Hello", "x": 192, "y": 108, "start": 0, "end": 45},
                {"id": "still", "kind": "image", "asset": "cover.png", "x": 480, "y": 216, "start": 15, "end": 60},
            ],
            "wires": [{"source": "title", "target": "still"}],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    timeline = data["timeline"]
    assert timeline["fps"] == 30
    assert (timeline["width"], timeline["height"]) == (1920, 1080)
    assert timeline["duration_f"] == 60
    layers = timeline["layers"]
    assert [layer["id"] for layer in layers] == ["title", "still"]
    assert layers[0]["source"]["kind"] == "text"
    assert layers[0]["source"]["text"] == "Hello"
    assert layers[1]["source"] == {"kind": "image", "asset": "cover.png"}
    assert layers[0]["enter"] is None
    assert layers[1]["enter"]["type"] == "fade"
    assert layers[1]["transform"]["x"] == pytest.approx(0.25)
    assert layers[1]["transform"]["y"] == pytest.approx(0.2)


def test_canvas_to_timeline_route_reports_board_errors(client: TestClient) -> None:
    r = client.post(
        "/api/editors/canvas/to-timeline",
        json={
            "nodes": [{"id": "a", "start": 30, "end": 10}, {"id": "a"}],
            "wires": [{"source": "a", "target": "ghost"}],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["timeline"]["layers"]) == 2
    assert "duplicate node id 'a'" in data["errors"]
    assert "node 'a' has inverted frames: end 10 <= start 30" in data["errors"]
    assert "wire a -> ghost: target 'ghost' is not a node" in data["errors"]


def test_canvas_page_has_the_apply_to_timeline_action(client: TestClient) -> None:
    html = client.get("/ui/canvas").text
    assert 'id="board-to-timeline"' in html
    assert 'id="node-details-timeline"' in html
    js = client.get("/static/canvas_board.js").text
    assert "/canvas/to-timeline" in js
    assert "applyToTimeline" in js
    assert "node-details-timeline" in js


# ---------------------------------------------------------------------------
# Screening interactions (OpenFilm audit row 19): stretch handles, zoom strip,
# point / circle regions from the preview UI.
# ---------------------------------------------------------------------------

_FILM_HTML = (
    '<html><head><meta name="viewport" content="width=100, height=100"></head>'
    '<body><section data-at="0">'
    '<img id="i" src="a.png" data-at="0" data-end="2" style="left: 10px; top: 10px; width: 20px; height: 20px"/>'
    '<video id="v" src="b.mp4" data-at="3" data-end="5" '
    'style="left: 40px; top: 10px; width: 30px; height: 20px"></video>'
    "</section></body></html>"
)


def test_screening_trim_route_round_trip_from_a_dragged_handle(client: TestClient) -> None:
    timeline = {
        "fps": 30,
        "width": 1920,
        "height": 1080,
        "duration_f": 300,
        "layers": [{"id": "clip-a", "start_f": 0, "end_f": 90, "source": {"kind": "color", "color": "#101018"}}],
    }
    # What the strip's handles post after a drag: in point 0 -> 30, out point 90 -> 120.
    r = client.post(
        "/api/edit/timeline/trim",
        json={"timeline": timeline, "layer_id": "clip-a", "start_f": 30, "end_f": 120},
    )
    assert r.status_code == 200
    data = r.json()
    assert [(layer["id"], layer["start_f"], layer["end_f"]) for layer in data["layers"]] == [("clip-a", 30, 120)]
    assert data["timeline"]["layers"][0]["start_f"] == 30
    assert data["timeline"]["layers"][0]["end_f"] == 120

    # The trimmed timeline is a valid input for the next drag.
    again = client.post(
        "/api/edit/timeline/trim",
        json={"timeline": data["timeline"], "layer_id": "clip-a", "start_f": 45, "end_f": 150},
    )
    assert again.status_code == 200
    assert again.json()["layers"][0]["start_f"] == 45
    assert again.json()["layers"][0]["end_f"] == 150


def test_screening_timeline_route_returns_the_working_timeline(client: TestClient) -> None:
    r = client.post("/api/screening/film/timeline", json={"html": _FILM_HTML})
    assert r.status_code == 200
    data = r.json()
    assert [clip["clip_id"] for clip in data["clips"]] == ["i", "v"]
    assert data["clips"][0]["duration"] == 2.0
    # The strip's stretch handles trim this imported Timeline.
    timeline = data["timeline"]
    assert timeline["fps"] == 30
    assert [layer["id"] for layer in timeline["layers"]] == ["i", "v"]
    assert timeline["layers"][0]["start_f"] == 0
    assert timeline["layers"][0]["end_f"] == 60


def test_screening_point_route_returns_facts_for_a_region(client: TestClient) -> None:
    r = client.post("/api/editors/screening/point", json={"html": _FILM_HTML, "x": 15, "y": 15, "r": 6})
    assert r.status_code == 200
    data = r.json()
    assert data["clip_id"] == "i"
    facts = data["facts"]
    assert facts["region"] == {"x": 15.0, "y": 15.0, "r": 6.0}
    assert facts["hit"]["clip_id"] == "i"
    assert facts["hit"]["tag"] == "img"
    assert facts["hit"]["box"] == {"left": 10.0, "top": 10.0, "width": 20.0, "height": 20.0}
    assert facts["count"] == 1
    assert [clip["clip_id"] for clip in facts["overlapping"]] == ["i"]

    # A wide circle reaches both clips; a point outside every box hits nothing.
    wide = client.post("/api/editors/screening/point", json={"html": _FILM_HTML, "x": 35, "y": 20, "r": 30}).json()
    assert [clip["clip_id"] for clip in wide["facts"]["overlapping"]] == ["i", "v"]
    empty = client.post("/api/editors/screening/point", json={"html": _FILM_HTML, "x": 90, "y": 90}).json()
    assert empty["clip_id"] is None
    assert empty["facts"]["count"] == 0
    assert empty["facts"]["region"] == {"x": 90.0, "y": 90.0, "r": None}


def test_screening_point_route_rejects_an_invalid_region(client: TestClient) -> None:
    for region in (
        {"x": 15, "y": 15, "r": 0},
        {"x": 15, "y": 15, "r": -2},
        {"x": -1, "y": 15},
        {"x": 15, "y": -1},
    ):
        r = client.post("/api/editors/screening/point", json={"html": _FILM_HTML, **region})
        assert r.status_code == 422, region


def test_screening_page_renders_zoom_point_and_circle_controls(client: TestClient) -> None:
    html = client.get("/ui/screening").text
    for element_id in (
        "strip-zoom",
        "strip-zoom-value",
        "point-mode",
        "circle-mode",
        "circle-form",
        "circle-x",
        "circle-y",
        "circle-r",
        "circle-point",
        "stage-overlay",
        "screening-ui-status",
        "inspector-point",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert 'id="strip-zoom" type="range" min="1" max="8"' in html
    assert 'aria-label="Circle region"' in html
    assert 'id="inspector-point" aria-live="polite"' in html
    assert 'src="/static/screening_ui.js"' in html


def test_screening_ui_script_is_served_with_interaction_markers(client: TestClient) -> None:
    r = client.get("/static/screening_ui.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    for marker in (
        "screening:timeline",
        "strip-zoom",
        "pxPerFrame",
        "scrollLeft",
        "/api/edit/timeline/trim",
        "/api/editors/screening/point",
        "altKey",
        "circle-form",
        "point-mode",
        'role", "slider"',
        "ArrowRight",
        "pointerdown",
        "aria-valuenow",
        "inspector-point",
    ):
        assert marker in js, marker
    # New behaviour stays in this file; the preview player and scenes panel are untouched.
    assert "replaceChildren" in js


# ---------------------------------------------------------------------------
# Edit page crop / grade / captions / VO controls (OpenFilm audit row #20).
# ---------------------------------------------------------------------------


SRT_CAPTIONS = """1
00:00:00,000 --> 00:00:02,000
Hello world

2
00:00:02,500 --> 00:00:04,000
Second line here
"""


def _write_cube(path: Path) -> Path:
    """Write a tiny valid 2x2x2 .cube LUT."""
    rows = "\n".join(f"{r} {g} {b}" for r in (0, 1) for g in (0, 1) for b in (0, 1))
    path.write_text(f"LUT_3D_SIZE 2\n{rows}\n", encoding="utf-8")
    return path


def test_edit_page_renders_crop_grade_captions_and_vo_controls(client: TestClient) -> None:
    r = client.get("/ui/edit")
    assert r.status_code == 200
    html = r.text
    for element_id in (
        "tl-crop-x",
        "tl-crop-y",
        "tl-crop-w",
        "tl-crop-h",
        "tl-apply-crop",
        "tl-grade",
        "tl-apply-grade",
        "tl-captions",
        "tl-captions-validate",
        "tl-captions-apply",
        "tl-captions-status",
        "tl-vo-path",
        "tl-vo-volume",
        "tl-apply-vo",
        "tl-vo-status",
    ):
        assert f'id="{element_id}"' in html, element_id
    # Every control is labelled, and the caption / VO results are announced.
    for label_for in (
        "tl-crop-x",
        "tl-crop-y",
        "tl-crop-w",
        "tl-crop-h",
        "tl-grade",
        "tl-captions",
        "tl-vo-path",
        "tl-vo-volume",
    ):
        assert f'for="{label_for}"' in html, label_for
    assert '<select id="tl-grade"' in html
    assert '<textarea id="tl-captions"' in html
    assert 'id="tl-captions-status" class="text-xs opacity-70" role="status" aria-live="polite"' in html
    assert 'id="tl-vo-status" class="text-xs opacity-70" role="status" aria-live="polite"' in html
    # Crop and grade are clip actions in the existing toolbar.
    toolbar = html.split('id="tl-toolbar"', 1)[1].split("</div>", 1)[0]
    for element_id in (
        "tl-crop-x",
        "tl-crop-y",
        "tl-crop-w",
        "tl-crop-h",
        "tl-apply-crop",
        "tl-grade",
        "tl-apply-grade",
    ):
        assert f'id="{element_id}"' in toolbar, element_id


def test_edit_timeline_script_wires_crop_grade_captions_and_vo(client: TestClient) -> None:
    r = client.get("/static/edit_timeline.js")
    assert r.status_code == 200
    js = r.text
    for endpoint in (
        "/api/edit/timeline/crop",
        "/api/edit/timeline/grade",
        "/api/edit/timeline/captions",
        "/api/edit/timeline/vo",
    ):
        assert endpoint in js, endpoint
    for hook in ('run("crop")', 'run("grade")', "runCaptions", "runVoiceover", "loadGrades", "/api/editors/color/luts"):
        assert hook in js, hook


def test_timeline_crop_action_sets_the_transform_box(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post(
        "/api/edit/timeline/crop",
        json={"timeline": tl, "layer_id": "a", "x": 80, "y": 45, "w": 160, "h": 90},
    )
    assert r.status_code == 200
    data = r.json()
    transform = data["timeline"]["layers"][0]["transform"]
    assert (transform["x"], transform["y"]) == (pytest.approx(0.5), pytest.approx(0.5))
    assert (transform["width"], transform["height"]) == (pytest.approx(0.5), pytest.approx(0.5))
    # Only the transform changes: the anchor rule and the rest of the layer survive.
    assert transform["anchor"] == [0.5, 0.5]
    assert transform["fit"] == "contain"
    assert data["timeline"]["layers"][0]["start_f"] == 0
    assert data["timeline"]["layers"][1]["source"]["text"] == "B"

    # An off-centre box puts the anchor at the box's own centre.
    corner = client.post(
        "/api/edit/timeline/crop", json={"timeline": tl, "layer_id": "a", "x": 0, "y": 0, "w": 64, "h": 36}
    ).json()
    transform = corner["timeline"]["layers"][0]["transform"]
    assert (transform["x"], transform["y"]) == (pytest.approx(0.1), pytest.approx(0.1))
    assert (transform["width"], transform["height"]) == (pytest.approx(0.2), pytest.approx(0.2))


def test_timeline_crop_rejects_bad_input(client: TestClient) -> None:
    tl = _edit_timeline()
    unknown = client.post(
        "/api/edit/timeline/crop", json={"timeline": tl, "layer_id": "nope", "x": 0, "y": 0, "w": 10, "h": 10}
    )
    assert unknown.status_code == 404
    assert "nope" in unknown.json()["detail"]
    for rect in (
        {"x": 0, "y": 0, "w": 0, "h": 10},
        {"x": -1, "y": 0, "w": 10, "h": 10},
        {"x": 0, "y": 0, "w": 10, "h": -5},
    ):
        assert client.post("/api/edit/timeline/crop", json={"timeline": tl, "layer_id": "a", **rect}).status_code == 422
    outside = client.post(
        "/api/edit/timeline/crop", json={"timeline": tl, "layer_id": "a", "x": 300, "y": 0, "w": 100, "h": 10}
    )
    assert outside.status_code == 422
    assert "320x180" in outside.json()["detail"]
    missing = client.post("/api/edit/timeline/crop", json={"timeline": tl, "layer_id": "a", "x": 0, "y": 0, "w": 10})
    assert missing.status_code == 422
    malformed = client.post(
        "/api/edit/timeline/crop", json={"timeline": {"fps": 30}, "layer_id": "a", "x": 0, "y": 0, "w": 10, "h": 10}
    )
    assert malformed.status_code == 422
    assert "duration_f" in malformed.json()["detail"]


def test_timeline_grade_action_validates_the_lut_and_records_it(client: TestClient, tmp_path: Path) -> None:
    tl = _edit_timeline()
    lut = _write_cube(tmp_path / "warm.cube")
    r = client.post(
        "/api/edit/timeline/grade",
        json={"timeline": tl, "layer_id": "a", "lut_path": str(lut), "brightness": 1.2, "contrast": 0.9},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["grade"] == {
        "lut_path": str(lut),
        "lut_size": 2,
        "brightness": 1.2,
        "contrast": 0.9,
        "layer_id": "a",
        "stored": "timeline",
    }
    # The grade lives on the timeline itself, so the render path can read it back.
    assert data["timeline"]["grade"] == str(lut)
    echoed = client.post("/api/edit/timeline/summary", json={"timeline": data["timeline"]})
    assert echoed.status_code == 200
    assert echoed.json()["timeline"]["grade"] == str(lut)
    assert [layer["id"] for layer in data["timeline"]["layers"]] == ["a", "b", "c"]
    assert data["duration_f"] == 90


def test_timeline_grade_must_point_at_an_existing_lut(client: TestClient, tmp_path: Path) -> None:
    tl = _edit_timeline()
    tl["grade"] = str(tmp_path / "gone.cube")
    r = client.post("/api/edit/timeline/summary", json={"timeline": tl})
    assert r.status_code == 422
    assert "LUT file not found" in r.json()["detail"]


def test_timeline_grade_rejects_bad_input(client: TestClient, tmp_path: Path) -> None:
    tl = _edit_timeline()
    lut = _write_cube(tmp_path / "ok.cube")
    missing = client.post("/api/edit/timeline/grade", json={"timeline": tl, "lut_path": str(tmp_path / "no.cube")})
    assert missing.status_code == 404
    assert "invalid lut" in missing.json()["detail"]
    garbage = tmp_path / "garbage.cube"
    garbage.write_text("not a lut", encoding="utf-8")
    assert client.post("/api/edit/timeline/grade", json={"timeline": tl, "lut_path": str(garbage)}).status_code == 404
    unknown = client.post("/api/edit/timeline/grade", json={"timeline": tl, "layer_id": "nope", "lut_path": str(lut)})
    assert unknown.status_code == 404
    assert "nope" in unknown.json()["detail"]
    assert client.post("/api/edit/timeline/grade", json={"timeline": tl}).status_code == 422
    negative = client.post("/api/edit/timeline/grade", json={"timeline": tl, "lut_path": str(lut), "brightness": -1})
    assert negative.status_code == 422


def test_timeline_captions_action_replaces_the_caption_words(client: TestClient) -> None:
    tl = _edit_timeline()
    tl["captions"] = {"words": [], "max_words": 3, "y": 0.7}
    r = client.post("/api/edit/timeline/captions", json={"timeline": tl, "text": SRT_CAPTIONS})
    assert r.status_code == 200
    data = r.json()
    captions = data["timeline"]["captions"]
    assert [word["w"] for word in captions["words"]] == ["Hello", "world", "Second", "line", "here"]
    assert captions["words"][0] == {"w": "Hello", "start": 0.0, "end": 1.0}
    assert captions["words"][1] == {"w": "world", "start": 1.0, "end": 2.0}
    assert captions["words"][4] == {"w": "here", "start": 3.5, "end": 4.0}
    # The existing caption style is kept; only the words are replaced.
    assert captions["max_words"] == 3
    assert captions["y"] == 0.7
    assert data["captions"] == {"cue_count": 2, "word_count": 5, "applied": True}


def test_timeline_captions_validate_only_leaves_the_timeline_alone(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post("/api/edit/timeline/captions", json={"timeline": tl, "text": SRT_CAPTIONS, "apply": False})
    assert r.status_code == 200
    assert r.json()["timeline"]["captions"] is None
    assert r.json()["captions"] == {"cue_count": 2, "word_count": 5, "applied": False}


def test_timeline_captions_reject_bad_srt(client: TestClient) -> None:
    tl = _edit_timeline()
    no_cues = client.post("/api/edit/timeline/captions", json={"timeline": tl, "text": "just some words"})
    assert no_cues.status_code == 422
    assert "no SRT cues" in no_cues.json()["detail"]
    inverted = client.post(
        "/api/edit/timeline/captions",
        json={"timeline": tl, "text": "1\n00:00:02,000 --> 00:00:01,000\nLate\n"},
    )
    assert inverted.status_code == 422
    assert "cue 0" in inverted.json()["detail"]
    assert "not after" in inverted.json()["detail"]
    overlap = client.post(
        "/api/edit/timeline/captions",
        json={
            "timeline": tl,
            "text": "1\n00:00:00,000 --> 00:00:02,000\nA\n\n2\n00:00:01,000 --> 00:00:03,000\nB\n",
        },
    )
    assert overlap.status_code == 422
    assert "overlap" in overlap.json()["detail"]
    assert client.post("/api/edit/timeline/captions", json={"timeline": tl, "text": "   "}).status_code == 422
    assert client.post("/api/edit/timeline/captions", json={"timeline": tl, "text": ""}).status_code == 422


def test_timeline_vo_action_attaches_a_voice_track(client: TestClient) -> None:
    tl = _edit_timeline()
    r = client.post(
        "/api/edit/timeline/vo", json={"timeline": tl, "path": "voiceover.wav", "volume_db": -6, "start_f": 15}
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["timeline"]["audio"]) == 2
    track = data["timeline"]["audio"][-1]
    assert track["asset"] == "voiceover.wav"
    assert track["role"] == "voice"
    assert track["volume_db"] == -6
    assert track["start_f"] == 15
    # The existing track is kept, and the summary lists both.
    assert data["timeline"]["audio"][0]["asset"] == "vo.wav"
    assert [entry["asset"] for entry in data["audio"]] == ["vo.wav", "voiceover.wav"]

    default = client.post("/api/edit/timeline/vo", json={"timeline": tl, "path": "vo2.wav"}).json()
    track = default["timeline"]["audio"][-1]
    assert (track["volume_db"], track["start_f"], track["role"]) == (0.0, 0, "voice")


def test_timeline_vo_rejects_bad_input(client: TestClient) -> None:
    tl = _edit_timeline()
    for volume in (-61, 25):
        r = client.post("/api/edit/timeline/vo", json={"timeline": tl, "path": "vo.wav", "volume_db": volume})
        assert r.status_code == 422, volume
    blank = client.post("/api/edit/timeline/vo", json={"timeline": tl, "path": "   "})
    assert blank.status_code == 422
    assert "path" in blank.json()["detail"]
    assert client.post("/api/edit/timeline/vo", json={"timeline": tl}).status_code == 422
    late = client.post("/api/edit/timeline/vo", json={"timeline": tl, "path": "vo.wav", "start_f": -1})
    assert late.status_code == 422


# ---------------------------------------------------------------------------
# The Backlot "New project" action: scaffold a production from the board page.
# ---------------------------------------------------------------------------


def test_backlot_new_project_round_trip(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    root.mkdir()
    r = client.post("/api/backlot/projects", json={"root": str(root), "name": "my-film"})
    assert r.status_code == 201, r.text
    data = r.json()
    project = root / "my-film"
    assert data["ok"] is True
    assert data["path"] == str(project.resolve())
    assert data["name"] == "my-film"
    assert data["pipeline"] == "talking_head"  # the default
    assert project.is_dir()
    marker = json.loads((project / "project.json").read_text(encoding="utf-8"))
    assert marker["name"] == "my-film"
    assert marker["pipeline"] == "talking_head"
    assert (project / "film.html").is_file()
    assert (project / "media").is_dir()
    assert sorted(Path(path).name for path in data["files"]) == [".gitkeep", "README.md", "film.html", "project.json"]
    # talking_head is a portrait stage by default.
    assert (data["width"], data["height"]) == (1080, 1920)

    # An explicit pipeline is honoured too, with its own frame size.
    r2 = client.post("/api/backlot/projects", json={"root": str(root), "name": "wide", "pipeline": "cinematic"})
    assert r2.status_code == 201, r2.text
    assert r2.json()["pipeline"] == "cinematic"
    assert (root / "wide" / "project.json").is_file()


def test_backlot_new_project_refuses_an_existing_project_without_force(client: TestClient, tmp_path: Path) -> None:
    root = tmp_path / "projects"
    root.mkdir()
    body = {"root": str(root), "name": "clip"}
    assert client.post("/api/backlot/projects", json=body).status_code == 201
    duplicate = client.post("/api/backlot/projects", json=body)
    assert duplicate.status_code == 400
    assert "already exists" in duplicate.json()["detail"]
    # force rewrites the scaffold in place instead of failing.
    forced = client.post("/api/backlot/projects", json={**body, "force": True})
    assert forced.status_code == 201, forced.text


def test_backlot_new_project_rejects_traversal_unknown_pipeline_and_bad_root(
    client: TestClient, tmp_path: Path
) -> None:
    root = tmp_path / "projects"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    for name in ("../outside", "a/b", "a\\b", "..", ".", "", "   "):
        r = client.post("/api/backlot/projects", json={"root": str(root), "name": name})
        assert r.status_code == 400, name
    assert not (outside / "project.json").exists()

    unknown = client.post("/api/backlot/projects", json={"root": str(root), "name": "x", "pipeline": "nope"})
    assert unknown.status_code == 422
    assert "unknown pipeline" in unknown.json()["detail"]
    assert not (root / "x").exists()

    for bad_root in ("", str(tmp_path / "missing")):
        r = client.post("/api/backlot/projects", json={"root": bad_root, "name": "x"})
        assert r.status_code == 400, bad_root

    # Existing endpoints keep working next to the new one.
    assert client.get("/api/backlot/state", params={"root": str(root)}).status_code == 200


def test_backlot_page_renders_new_project_form_and_script(client: TestClient) -> None:
    html = client.get("/ui/backlot").text
    assert 'id="backlot-new-form"' in html
    assert 'id="backlot-new-root"' in html
    assert 'id="backlot-new-name"' in html
    assert 'id="backlot-new-pipeline"' in html
    assert 'id="backlot-new-create"' in html
    assert 'id="backlot-new-status"' in html
    assert 'aria-live="polite"' in html
    assert 'for="backlot-new-name"' in html

    js = client.get("/static/backlot.js")
    assert js.status_code == 200
    assert "/api/pipeline/list" in js.text
    assert "/api/backlot/projects" in js.text
    assert "loadPipelines" in js.text
    assert "defaultNewRoot" in js.text


# ---------------------------------------------------------------------------
# The Jobs page: queue stats, status badges and per-job events from the log.
# ---------------------------------------------------------------------------


def _jobs_data_dir(client: TestClient) -> Path:
    """The data dir of the service behind the test client (the fixture's tmp dir)."""
    return Path(client.app.state.service.settings.data_dir)


def test_jobs_page_renders_queue_stats_badges_events_and_script(client: TestClient) -> None:
    from vicp.core.job_events import JobEventLog, event
    from vicp.server.web.app import JOB_EVENTS_FILE

    job = client.app.state.service.store.create_job(None, "render", "render", {})
    log = JobEventLog(_jobs_data_dir(client) / JOB_EVENTS_FILE)
    log.append(event(job.id, "started", progress=0.1, message="Booting the renderer", at=100.0))
    log.append(event(job.id, "progress", progress=0.6, message="Halfway through", at=101.0))

    r = client.get("/ui/jobs")
    assert r.status_code == 200
    html = r.text
    assert 'id="jobs-panel"' in html
    assert 'src="/static/jobs.js"' in html
    assert 'id="jobs-live"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html
    # The job table is labelled and its events are listed per job, from the log.
    assert 'aria-label="Jobs and their latest events"' in html
    assert "<caption" in html
    assert job.id[:8] in html
    assert "Booting the renderer" in html and "Halfway through" in html
    # Status badges and the queue lanes come from the service job stats.
    assert "badge-primary" in html
    assert "Rendering" in html

    log.path.unlink()  # leave the shared client's log empty for the next tests


def test_jobs_script_is_served_as_javascript(client: TestClient) -> None:
    r = client.get("/static/jobs.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"].lower()
    js = r.text
    assert "/api/jobs/events" in js
    assert "setInterval" in js and "2000" in js
    # Events are rendered with safe DOM APIs, never by injecting server strings as HTML.
    assert "textContent" in js
    assert "replaceChildren" in js
    assert "innerHTML" not in js


def test_jobs_events_endpoint_reads_the_written_log(client: TestClient) -> None:
    from vicp.core.job_events import JobEventLog, event
    from vicp.server.web.app import JOB_EVENTS_FILE

    assert client.get("/api/jobs/events", params={"job_id": "no-such-job"}).json() == []

    log = JobEventLog(_jobs_data_dir(client) / JOB_EVENTS_FILE)
    log.append(event("job-e2e", "started", progress=0.25, message="Starting", at=10.0))
    log.append(event("job-e2e", "progress", progress=0.5, message="Half way", at=11.0))
    log.append(event("job-other", "log", message="Another job", at=12.0))

    mine = client.get("/api/jobs/events", params={"job_id": "job-e2e"}).json()
    assert [e["kind"] for e in mine] == ["started", "progress"]
    assert mine[1]["message"] == "Half way"
    assert mine[1]["progress"] == 0.5
    assert {e["job_id"] for e in mine} == {"job-e2e"}
    assert {"job_id", "kind", "progress", "message", "at", "payload"} <= set(mine[0])
    # limit keeps the newest matching events; without job_id every job is returned.
    assert [e["kind"] for e in client.get("/api/jobs/events", params={"job_id": "job-e2e", "limit": 1}).json()] == [
        "progress"
    ]
    assert len(client.get("/api/jobs/events").json()) == 3
    assert client.get("/api/jobs/events", params={"job_id": "job-e2e", "limit": 0}).json() == []

    log.path.unlink()


def test_jobs_events_stream_pushes_the_written_log(client: TestClient) -> None:
    from vicp.core.job_events import JobEventLog, event
    from vicp.server.web.app import JOB_EVENTS_FILE

    log = JobEventLog(_jobs_data_dir(client) / JOB_EVENTS_FILE)
    log.append(event("job-stream", "started", message="Streaming job", at=20.0))
    with client.stream("GET", "/api/jobs/events/stream", params={"job_id": "job-stream"}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = response.iter_lines()
        assert next(lines) == "event: events"
        data = next(lines)
        assert data.startswith("data: ")
        payload = json.loads(data.removeprefix("data: "))
        assert payload["job_id"] == "job-stream"
        assert [e["message"] for e in payload["events"]] == ["Streaming job"]

    log.path.unlink()


def test_dashboard_nav_links_to_the_jobs_page(client: TestClient) -> None:
    assert 'href="/ui/jobs"' in client.get("/").text
