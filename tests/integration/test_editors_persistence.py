"""Integration: session-scoped editor endpoints persist through the Service."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.conftest import b64
from vicp.core.schemas import Layer, Timeline
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(sync_svc: Service) -> Iterator[TestClient]:
    with TestClient(create_app(sync_svc)) as c:
        yield c


def _timeline_dict() -> dict[str, Any]:
    return {
        "fps": 30,
        "width": 320,
        "height": 180,
        "duration_f": 90,
        "layers": [
            {"id": "a", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "A"}},
            {"id": "b", "start_f": 10, "end_f": 40, "source": {"kind": "text", "text": "B"}},
        ],
        "audio": [{"asset": "tone.wav", "role": "voice"}],
    }


def _seed(svc: Service, media: dict[str, Path]) -> str:
    session = svc.create_session("editors")
    svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    svc.save_timeline(session.id, "main", Timeline.model_validate(_timeline_dict()))
    return session.id


def _layer(timeline: Timeline, layer_id: str) -> Layer:
    return next(layer for layer in timeline.layers if layer.id == layer_id)


def test_session_trim_persists_timeline(client: TestClient, sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media)
    r = client.post(
        f"/api/editors/timeline/{sid}/main/trim",
        json={"layer_id": "a", "start_f": 5, "end_f": 20},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["timeline"]["layers"][0]["start_f"] == 5
    assert body["timeline"]["layers"][0]["end_f"] == 20
    assert body["summary"]["layers"][0]["start_f"] == 5
    saved = _layer(sync_svc.get_timeline(sid, "main"), "a")
    assert saved.start_f == 5
    assert saved.end_f == 20


def test_session_edit_ops_persist(client: TestClient, sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media)

    r = client.post(f"/api/editors/timeline/{sid}/main/split", json={"layer_id": "a", "at_f": 15})
    assert r.status_code == 200
    assert [layer["id"] for layer in r.json()["timeline"]["layers"]] == ["a", "a_b", "b"]
    assert [layer.id for layer in sync_svc.get_timeline(sid, "main").layers] == ["a", "a_b", "b"]

    # The /api/edit alias mounts the identical session endpoints.
    r = client.post(f"/api/edit/timeline/{sid}/main/reorder", json={"order": ["b", "a", "a_b"]})
    assert r.status_code == 200
    assert [layer.id for layer in sync_svc.get_timeline(sid, "main").layers] == ["b", "a", "a_b"]

    r = client.post(f"/api/editors/timeline/{sid}/main/set-enabled", json={"layer_id": "b", "enabled": False})
    assert r.status_code == 200
    # set_enabled flips the enforced `enabled` flag (the old negative-z marker
    # was never read by the renderers); z/timing are preserved.
    assert _layer(sync_svc.get_timeline(sid, "main"), "b").enabled is False

    r = client.post(f"/api/editors/timeline/{sid}/main/audio-gain", json={"index": 0, "volume_db": -3.0})
    assert r.status_code == 200
    assert r.json()["timeline"]["audio"][0]["volume_db"] == -3.0
    assert sync_svc.get_timeline(sid, "main").audio[0].volume_db == -3.0


def test_session_edit_missing_timeline_is_404(client: TestClient, sync_svc: Service) -> None:
    sid = sync_svc.create_session("empty").id
    r = client.post(f"/api/editors/timeline/{sid}/main/trim", json={"layer_id": "a", "start_f": 1, "end_f": 2})
    assert r.status_code == 404
    r = client.post(
        "/api/editors/timeline/no-such-session/main/trim",
        json={"layer_id": "a", "start_f": 1, "end_f": 2},
    )
    assert r.status_code == 404


def test_put_timeline_saves_json(client: TestClient, sync_svc: Service, media: dict[str, Path]) -> None:
    sid = _seed(sync_svc, media)
    r = client.put(f"/api/sessions/{sid}/timelines/main", json={"timeline": _timeline_dict()})
    assert r.status_code == 200
    assert r.json()["name"] == "main"
    assert r.json()["frames"] == 90
    assert sync_svc.get_timeline(sid, "main") == Timeline.model_validate(_timeline_dict())

    r = client.put("/api/sessions/no-such-session/timelines/main", json={"timeline": _timeline_dict()})
    assert r.status_code == 404

    r = client.put(f"/api/sessions/{sid}/timelines/bad", json={"timeline": {"fps": "loud"}})
    assert r.status_code == 422

    bad_effect = _timeline_dict()
    bad_effect["layers"][0]["effects"] = [{"name": "no-such-effect", "params": {}}]
    r = client.put(f"/api/sessions/{sid}/timelines/bad-effect", json={"timeline": bad_effect})
    assert r.status_code == 400


def test_screening_timeline_duration_and_point_time(client: TestClient) -> None:
    html = (
        "<html><body>"
        '<iframe id="early" at="0" src="early.mp4#t=0,2" style="left:0;top:0;width:100;height:50"></iframe>'
        '<iframe id="late" at="2" src="late.mp4#t=0,3" style="left:0;top:0;width:100;height:50"></iframe>'
        "</body></html>"
    )
    r = client.post("/api/screening/film/timeline", json={"html": html})
    assert r.status_code == 200
    clips = r.json()["clips"]
    assert clips[0]["clip_id"] == "early"
    assert clips[0]["duration"] == 2.0
    assert clips[0]["end"] == 2.0
    assert clips[1]["clip_id"] == "late"
    assert clips[1]["duration"] == 3.0
    assert clips[1]["end"] == 5.0
    assert r.json()["duration"] == 5.0

    r = client.post("/api/screening/point", json={"html": html, "x": 10, "y": 10})
    assert r.json()["clip_id"] == "early"
    r = client.post("/api/screening/point", json={"html": html, "x": 10, "y": 10, "t": 3.5})
    assert r.json()["clip_id"] == "late"
    r = client.post("/api/screening/point", json={"html": html, "x": 10, "y": 10, "t": 99.0})
    assert r.json()["clip_id"] == "early"
    r = client.post("/api/screening/point", json={"html": html, "x": 9999, "y": 9999})
    assert r.json()["clip_id"] is None

    bare = '<html><body><iframe id="bare" at="0" src="b.mp4#t=0,1"></iframe></body></html>'
    r = client.post("/api/screening/point", json={"html": bare, "x": 10, "y": 10})
    assert r.json()["clip_id"] == "bare"


def test_session_title_capped_at_200(client: TestClient) -> None:
    headers = {"HX-Request": "true"}
    r = client.post("/ui/sessions", data={"title": "x" * 201}, headers=headers)
    assert r.status_code == 422
    r = client.post("/ui/sessions", data={"title": "x" * 200}, headers=headers)
    assert r.status_code == 200


def test_api_cookie_mutation_requires_hx_header(tmp_path: Path) -> None:
    # CSRF: with a token configured, cookie-authenticated /api mutations must
    # carry HX-Request; bearer-authenticated clients are exempt.
    from vicp.core.config import Settings

    svc = Service(Settings(data_dir=tmp_path / "d", token="sekrit", allowed_hosts=["testserver"]))
    try:
        session = svc.create_session("guard")
        body = {"session_id": session.id, "url": "file:///etc/passwd", "name": "x.bin"}
        with TestClient(create_app(svc)) as client:
            client.cookies.set("vicp_token", "sekrit")
            assert client.post("/api/editors/stock/download", json=body).status_code == 403
            with_hx = client.post("/api/editors/stock/download", json=body, headers={"HX-Request": "true"})
            assert with_hx.status_code == 400  # past the Guard, handler validation rejects file://
            bearer = client.post(
                "/api/editors/stock/download",
                json=body,
                headers={"Authorization": "Bearer sekrit"},
            )
            assert bearer.status_code == 400  # bearer exempt from the HX requirement
            # Non-ASCII credentials must not crash compare_digest (httpx will
            # not even send them, so exercise the Guard directly).
            from vicp.server.web.app import Guard, _const_eq

            guard = Guard(None, svc)  # type: ignore[arg-type]
            assert guard.authorized({"authorization": "Bearer café"}, None) is False
            assert _const_eq("café", "café") is True
            assert _const_eq("café", "cafe") is False
    finally:
        svc.store.close()


def test_blank_token_is_unset() -> None:
    from vicp.core.config import Settings

    assert Settings(token="").token is None
    assert Settings(token="   ").token is None
    kept = Settings(token="sekrit")
    assert kept.token is not None and kept.token.get_secret_value() == "sekrit"


def test_tokenless_api_mutation_blocks_cross_site_fetch(client: TestClient, sync_svc: Service) -> None:
    # Tokenless loopback mode: scripted clients (no Sec-Fetch-*) pass; a
    # browser-shaped cross-site request without HX-Request is refused.
    session = sync_svc.create_session("guardless")
    body = {"session_id": session.id, "url": "file:///etc/passwd", "name": "x.bin"}
    assert client.post("/api/editors/stock/download", json=body).status_code == 400
    cross = client.post("/api/editors/stock/download", json=body, headers={"Sec-Fetch-Site": "cross-site"})
    assert cross.status_code == 403
