"""E2E: the transport bar and command palette on the Screening and Edit editor pages."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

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
