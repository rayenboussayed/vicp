"""Integration tests for uncovered editor endpoints (second pass)."""

from __future__ import annotations

import base64
import http.client
import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from tests.conftest import b64
from tests.conftest import ffmpeg as ffmpeg_run
from vicp.core.config import Settings
from vicp.core.pipelines import Checkpoint, CheckpointStore, pipeline_manifest_path
from vicp.core.schemas import Timeline
from vicp.core.service import Service
from vicp.server.web import app as web_app
from vicp.server.web.app import create_app

HX = {"HX-Request": "true"}


@pytest.fixture
def client(sync_svc: Service) -> Iterator[TestClient]:
    with TestClient(create_app(sync_svc)) as c:
        yield c


def _cube(tmp_path: Path) -> Path:
    lines = ["LUT_3D_SIZE 2"] + [f"{r} {g} {b}" for r in (0, 1) for g in (0, 1) for b in (0, 1)]
    path = tmp_path / "grade.cube"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_get_profile_unknown_raises_404() -> None:
    from vicp.server.web.editors import get_profile_endpoint

    assert get_profile_endpoint("tiktok")["width"] == 1080
    with pytest.raises(HTTPException) as exc:
        get_profile_endpoint("no-such-profile-xyz")
    assert exc.value.status_code == 404


def test_inspect_media_endpoint(media: dict[str, Path]) -> None:
    from vicp.server.web import confine
    from vicp.server.web.editors import MediaBody, inspect_media_endpoint

    confine.configure([media["clip"].parent])
    result = inspect_media_endpoint(MediaBody(path=str(media["clip"])))
    assert result["streams"]
    assert result["format"]["format_name"]


def test_vtt_parse_and_lut_load_endpoints(tmp_path: Path) -> None:
    from vicp.server.web import confine
    from vicp.server.web.editors import LUTBody, VTTBody, lut_load_endpoint, parse_vtt_endpoint

    confine.configure([tmp_path])  # direct endpoint calls have no app to configure the roots

    vtt = parse_vtt_endpoint(
        VTTBody(text="WEBVTT\n\n00:00:00.000 --> 00:00:01.500\n<00:00:00.000>Hello <00:00:00.500>world\n")
    )
    assert vtt["cues"] == [
        {"start": 0.0, "end": 1.5, "text": "Hello world", "words": [(0.0, 0.5, "Hello"), (0.5, 1.5, "world")]}
    ]
    assert lut_load_endpoint(LUTBody(path=str(_cube(tmp_path)))) == {"size": 2}
    with pytest.raises(HTTPException) as exc:
        lut_load_endpoint(LUTBody(path=str(tmp_path / "missing.cube")))
    assert exc.value.status_code == 404


def test_precompose_gate_endpoint_valid_blocked_and_unknown() -> None:
    from vicp.server.web.editors import PrecomposeBody, precompose_gate_endpoint

    ok = precompose_gate_endpoint(PrecomposeBody(promise_type="motion_led", motion_ratio=0.9))
    assert ok == {"ok": True, "blockers": [], "warnings": []}
    blocked = precompose_gate_endpoint(PrecomposeBody(promise_type="motion_led", motion_ratio=0.1))
    assert blocked["ok"] is False
    assert blocked["blockers"]
    with pytest.raises(HTTPException) as exc:
        precompose_gate_endpoint(PrecomposeBody(promise_type="bogus-promise"))
    assert exc.value.status_code == 400


def test_profile_inspect_endpoint_uses_media_profiles() -> None:
    from vicp.server.web.editors import ProfileBody, profile_inspect_endpoint

    p = profile_inspect_endpoint(ProfileBody(name="tiktok"))
    assert p["name"] == "tiktok"
    assert p["width"] == 1080 and p["height"] == 1920
    assert p["video_codec"] == "libx264" and p["audio_codec"] == "aac"
    assert p["ffmpeg_output_args"][:2] == ["-c:v", "libx264"]
    with pytest.raises(HTTPException) as exc:
        profile_inspect_endpoint(ProfileBody(name="no-such-profile-xyz"))
    assert exc.value.status_code == 404


def test_enhance_endpoints_pillow_fallback(tmp_path: Path, media: dict[str, Path]) -> None:
    from vicp.server.web import confine
    from vicp.server.web.editors import EnhanceBody, remove_bg_endpoint, restore_face_endpoint, upscale_endpoint

    confine.configure([tmp_path, media["head"].parent])

    head = str(media["head"])
    up = upscale_endpoint(EnhanceBody(path=head, scale=2, output=str(tmp_path / "up.png")))
    assert up["ok"] is True and up["size"] == [128, 96]
    assert Image.open(tmp_path / "up.png").size == (128, 96)

    nobg = remove_bg_endpoint(EnhanceBody(path=head, output=str(tmp_path / "nobg.png"), threshold=230))
    assert nobg["ok"] is True
    assert Image.open(tmp_path / "nobg.png").mode == "RGBA"

    restored = restore_face_endpoint(EnhanceBody(path=head, output=str(tmp_path / "restored.png")))
    assert restored["ok"] is True
    assert (tmp_path / "restored.png").is_file()


def test_provider_contract_unknown_raises_404() -> None:
    from vicp.server.web.editors import provider_contract_endpoint

    assert provider_contract_endpoint("fal")["provider"] == "fal"
    with pytest.raises(HTTPException) as exc:
        provider_contract_endpoint("no-such-provider-xyz")
    assert exc.value.status_code == 404
    assert exc.value.detail == "unknown provider"


def test_stock_search_live_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.stock_fetch import StockHit
    from vicp.server.web.editors import StockSearchBody, stock_search_live_endpoint

    calls: list[tuple[str, str, int]] = []

    def fake_nasa(query: str, limit: int = 10) -> list[StockHit]:
        calls.append(("nasa", query, limit))
        return [
            StockHit(
                source="nasa",
                title="Earth",
                url="https://example.invalid/nasa-earth",
                thumb="https://example.invalid/nasa-thumb",
                license="Public Domain",
            )
        ]

    def fake_wikimedia(query: str, limit: int = 10) -> list[StockHit]:
        calls.append(("wikimedia", query, limit))
        return [
            StockHit(
                source="wikimedia",
                title="File:Earth.jpg",
                url="https://example.invalid/wiki-earth",
                thumb=None,
                license="CC BY",
            )
        ]

    monkeypatch.setattr("vicp.core.stock_fetch.nasa_search", fake_nasa)
    monkeypatch.setattr("vicp.core.stock_fetch.wikimedia_search", fake_wikimedia)
    r = stock_search_live_endpoint(StockSearchBody(query="earth", limit=3))
    assert calls == [("nasa", "earth", 3), ("wikimedia", "earth", 3)]
    assert [h["source"] for h in r["hits"]] == ["nasa", "wikimedia"]
    assert r["hits"][0]["title"] == "Earth" and r["hits"][0]["license"] == "Public Domain"
    assert r["hits"][1]["url"] == "https://example.invalid/wiki-earth" and r["hits"][1]["thumb"] is None


def test_validate_grade_valid_and_invalid(tmp_path: Path) -> None:
    from vicp.server.web.edit_editor import GradeBody, validate_grade

    valid = validate_grade(GradeBody(lut_path=str(_cube(tmp_path)), brightness=1.1, contrast=0.9))
    assert valid == {"lut_size": 2, "brightness": 1.1, "contrast": 0.9}
    assert validate_grade(GradeBody(brightness=1.2))["lut_size"] is None
    with pytest.raises(HTTPException) as exc:
        validate_grade(GradeBody(lut_path=str(tmp_path / "missing.cube")))
    assert exc.value.status_code == 404


def test_color_lut_inspect_valid_and_invalid(tmp_path: Path) -> None:
    from vicp.server.web import confine
    from vicp.server.web.color_editor import LUTBody, inspect_lut

    confine.configure([tmp_path])

    assert inspect_lut(LUTBody(path=str(_cube(tmp_path)))) == {"valid": True, "size": 2}
    assert inspect_lut(LUTBody(path=str(tmp_path / "missing.cube"))) == {"valid": False, "size": 0}


def test_finish_silence_cut_success(tmp_path: Path, media: dict[str, Path]) -> None:
    from vicp.server.web.finish_editor import SilenceBody, silence_cut

    zero = silence_cut(
        SilenceBody(input_path=str(media["clip"]), output_path=str(tmp_path / "zero.mp4"), duration_s=0.0)
    )
    assert zero == {"ok": False, "error": "duration_s required"}

    out = tmp_path / "cut.mp4"
    r = silence_cut(SilenceBody(input_path=str(media["clip"]), output_path=str(out), duration_s=1.0, intervals=[]))
    assert r["ok"] is True
    assert out.is_file() and out.stat().st_size > 0


def test_pipeline_run_confines_manifest_and_project(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VICP_PIPELINE_MANIFEST_ROOTS", str(tmp_path / "allowed"))
    r = client.post(
        "/api/pipeline/run",
        json={"manifest_path": "/etc/hosts", "project_dir": str(tmp_path / "proj")},
    )
    assert r.status_code == 403


def test_pipeline_run_existing_checkpoint_and_missing_manifest(client: TestClient, tmp_path: Path) -> None:
    missing = client.post(
        "/api/pipeline/run",
        json={"manifest_path": str(tmp_path / "nope.yaml"), "project_dir": str(tmp_path / "proj")},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "manifest not found"

    project_dir = tmp_path / "proj"
    store = CheckpointStore(project_dir)
    store.save(
        Checkpoint(
            stage="scenes",
            data={
                "source": None,
                "keep_me": "yes",
                "scenes": {"scenes": [{"start": 0.0, "end": 2.0}, {"start": 2.0, "end": 5.0}]},
            },
        )
    )
    r = client.post(
        "/api/pipeline/run",
        json={
            "manifest_path": str(pipeline_manifest_path("analysis")),
            "project_dir": str(project_dir),
            "topic": "recovered topic",
            "approve_gates": True,
            "pipeline": "analysis",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert [s["stage"] for s in body["stages"]] == ["scenes", "audio_analysis", "pacing"]
    assert all(s["ok"] for s in body["stages"])
    loaded = store.load("scenes")
    assert loaded is not None
    assert loaded.data["topic"] == "recovered topic"
    assert loaded.data["keep_me"] == "yes"

    fresh_dir = tmp_path / "fresh"
    fresh = client.post(
        "/api/pipeline/run",
        json={
            "manifest_path": str(pipeline_manifest_path("analysis")),
            "project_dir": str(fresh_dir),
            "topic": "fresh topic",
            "approve_gates": True,
            "pipeline": "analysis",
        },
    )
    assert fresh.status_code == 200
    assert all(s["ok"] for s in fresh.json()["stages"])


def test_login_attempts_eviction(tmp_path: Path) -> None:
    svc = Service(Settings(data_dir=tmp_path / "data", token="sekrit", allowed_hosts=["testserver"]))
    original = dict(web_app._LOGIN_ATTEMPTS)
    try:
        with TestClient(create_app(svc), follow_redirects=False) as locked:
            web_app._LOGIN_ATTEMPTS.clear()
            assert "not valid" in locked.post("/login", data={"token": "wrong"}).text

            web_app._LOGIN_ATTEMPTS.clear()
            now = time.monotonic()
            for i in range(1025):
                web_app._LOGIN_ATTEMPTS[f"seed-{i}"] = (0, now)
            assert "not valid" in locked.post("/login", data={"token": "wrong"}).text
            assert "seed-0" not in web_app._LOGIN_ATTEMPTS
            assert "seed-1024" in web_app._LOGIN_ATTEMPTS
            assert web_app._LOGIN_ATTEMPTS["testclient"][0] == 1
            # A recent failure keeps counting (window branch not taken), then
            # a good token clears the client's entry.
            assert "not valid" in locked.post("/login", data={"token": "wrong"}).text
            assert web_app._LOGIN_ATTEMPTS["testclient"][0] == 2
            assert locked.post("/login", data={"token": "sekrit"}).status_code == 303
            assert "testclient" not in web_app._LOGIN_ATTEMPTS
    finally:
        web_app._LOGIN_ATTEMPTS.clear()
        web_app._LOGIN_ATTEMPTS.update(original)
        svc.store.close()


def test_model_remove_error_alert(client: TestClient, sync_svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom_value(engine: str, name: str) -> None:
        raise ValueError(f"no such model: {engine}/{name}")

    def boom_os(engine: str, name: str) -> None:
        raise OSError(f"disk gone: {engine}/{name}")

    ok = client.post("/ui/models/remove", data={"engine": "stt", "name": "tiny"}, headers=HX)
    assert ok.status_code == 200 and "Speech to text" in ok.text

    monkeypatch.setattr(sync_svc, "remove_model", boom_value)
    r = client.post("/ui/models/remove", data={"engine": "stt", "name": "tiny"}, headers=HX)
    assert r.status_code == 200
    assert "Could not remove tiny" in r.text and "no such model" in r.text
    assert r.headers.get("HX-Reswap") == "none"

    monkeypatch.setattr(sync_svc, "remove_model", boom_os)
    r2 = client.post("/ui/models/remove", data={"engine": "stt", "name": "tiny"}, headers=HX)
    assert r2.status_code == 200
    assert "Could not remove tiny" in r2.text and "disk gone" in r2.text


def test_config_save_nonint_concurrency(client: TestClient) -> None:
    valid = client.post("/ui/config", data={"concurrency.tts": "2"}, headers=HX)
    assert valid.status_code == 200 and "Settings saved" in valid.text
    r = client.post("/ui/config", data={"crf": "20", "concurrency.tts": "not-a-number"}, headers=HX)
    assert r.status_code == 200
    assert "concurrency.tts" in r.text
    assert "Settings saved" not in r.text


def test_stock_download_oserror_is_502(client: TestClient, sync_svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    session = sync_svc.create_session("stock-502")
    body = {"session_id": session.id, "url": "https://example.invalid/x.png", "name": "x.png"}
    rejected = client.post(
        "/api/editors/stock/download",
        json={"session_id": session.id, "url": "file:///etc/passwd", "name": "x.png"},
    )
    assert rejected.status_code == 400

    def boom_os(session_id: str, url: str, name: str, max_bytes: int = 0) -> None:
        raise OSError(f"upstream gone: {session_id} {url} {name} {max_bytes}")

    monkeypatch.setattr(sync_svc, "stock_download", boom_os)
    r = client.post("/api/editors/stock/download", json=body)
    assert r.status_code == 502
    assert r.json() == {"error": "stock download failed"}

    def boom_http(session_id: str, url: str, name: str, max_bytes: int = 0) -> None:
        raise http.client.HTTPException(f"bad response: {session_id} {url} {name} {max_bytes}")

    monkeypatch.setattr(sync_svc, "stock_download", boom_http)
    r2 = client.post("/api/editors/stock/download", json=body)
    assert r2.status_code == 502
    assert r2.json() == {"error": "stock download failed"}

    from vicp.core.db import SessionAsset

    def fake_ok(session_id: str, url: str, name: str, max_bytes: int = 0) -> SessionAsset:
        return SessionAsset(
            session_id=session_id,
            name=name,
            sha256="0" * 64,
            size=3,
            ext=".png",
            kind="image",
            meta={"url": url, "max_bytes": max_bytes},
            created_at=0.0,
        )

    monkeypatch.setattr(sync_svc, "stock_download", fake_ok)
    ok = client.post("/api/editors/stock/download", json=body)
    assert ok.status_code == 200
    assert ok.json()["name"] == "x.png" and ok.json()["size"] == 3


def test_backlot_page(client: TestClient) -> None:
    r = client.get("/ui/backlot")
    assert r.status_code == 200
    assert "Backlot board" in r.text


def test_finish_session_endpoints(
    client: TestClient, sync_svc: Service, media: dict[str, Path], tmp_path: Path
) -> None:
    session = sync_svc.create_session("finish")
    wide = tmp_path / "wide.mp4"
    ffmpeg_run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1920x1080:rate=10:duration=0.2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(wide),
    )
    sync_svc.import_asset(session.id, "wide.mp4", data_base64=base64.b64encode(wide.read_bytes()).decode())
    sync_svc.import_asset(session.id, "clip.mp4", data_base64=b64(media["clip"]))
    sync_svc.import_asset(session.id, "tone.wav", data_base64=b64(media["tone"]))
    base = f"/api/finish/{session.id}"
    reframed = client.post(f"{base}/reframe", json={"asset": "wide.mp4", "output": "vertical.mp4"}).json()
    assert reframed["ok"] is True and reframed["asset"] == "vertical.mp4"
    cut = client.post(f"{base}/silence-cut", json={"asset": "clip.mp4", "output": "cut.mp4"}).json()
    assert cut["ok"] is True and cut["asset"] == "cut.mp4"
    mixed = client.post(
        f"{base}/audio-mix",
        json={"video": "clip.mp4", "tracks": [{"asset": "tone.wav", "gain_db": -6}], "output": "mixed.mp4"},
    ).json()
    assert mixed["ok"] is True and mixed["asset"] == "mixed.mp4"
    assert {asset.name for asset in sync_svc.store.list_assets(session.id)} >= {"vertical.mp4", "cut.mp4", "mixed.mp4"}


def test_corpus_session_index(client: TestClient, sync_svc: Service) -> None:
    session = sync_svc.create_session("corpus")
    clips = [
        {"source": "nasa", "url": "https://example.test/1.mp4", "tags": ["space"]},
        {"source": "wiki", "url": "https://example.test/2.mp4", "tags": ["cat"]},
    ]
    saved = client.put(f"/api/corpus/{session.id}/index", json={"clips": clips}).json()
    assert saved["saved"] is True and saved["count"] == 2
    found = client.get(f"/api/corpus/{session.id}/search", params={"query": "space"}).json()
    assert found["saved"] is True
    if not saved["clip_available"]:  # keyword fallback when the CLIP extra is absent
        assert [hit["source"] for hit in found["hits"]] == ["nasa"]
    empty = sync_svc.create_session("empty")
    assert client.get(f"/api/corpus/{empty.id}/search", params={"query": "x"}).json() == {"saved": False, "hits": []}


def test_screening_circle_region(client: TestClient) -> None:
    html = (
        '<html><body><iframe id="wide" at="0" src="a.mp4#t=0,2" '
        'style="left:0;top:0;width:100;height:50"></iframe></body></html>'
    )
    assert client.post("/api/screening/point", json={"html": html, "x": 5, "y": 5}).json()["clip_id"] == "wide"
    # The corner is inside the box but outside the ellipse inscribed in it.
    assert (
        client.post("/api/screening/point", json={"html": html, "x": 5, "y": 5, "shape": "circle"}).json()["clip_id"]
        is None
    )
    centre = {"html": html, "x": 50, "y": 25, "shape": "circle"}
    assert client.post("/api/screening/point", json=centre).json()["clip_id"] == "wide"
    from vicp.server.web.screening_editor import _contains

    assert _contains(0, 0, 0, 0, 0, 0, "circle") is False  # a zero-size box has no interior


def test_screening_playback(client: TestClient, sync_svc: Service) -> None:
    session = sync_svc.create_session("play")
    tl = Timeline.model_validate(
        {
            "width": 128,
            "height": 72,
            "duration_f": 10,
            "layers": [{"id": "c", "start_f": 0, "end_f": 10, "source": {"kind": "color", "color": "#ff0000"}}],
        }
    )
    sync_svc.save_timeline(session.id, "main", tl)
    r = client.get(f"/api/screening/play/{session.id}/main", params={"max_frames": 2, "fps": 60, "width": 64})
    assert r.status_code == 200 and r.headers["content-type"].startswith("multipart/x-mixed-replace")
    assert r.content.count(b"\xff\xd8") == 2 and r.content.endswith(b"--frame--\r\n")
    # end_f bounds the range; a width above the frame size is a no-op.
    wider = client.get(
        f"/api/screening/play/{session.id}/main", params={"max_frames": 5, "fps": 60, "width": 480, "end_f": 1}
    )
    assert wider.content.count(b"\xff\xd8") == 1
    empty = client.get(f"/api/screening/play/{session.id}/main", params={"start_f": 9, "end_f": 2})
    assert empty.content == b"--frame--\r\n"
    assert client.get(f"/api/screening/play/{session.id}/nope").status_code == 404


def test_canvas_board_and_film_persist(client: TestClient, sync_svc: Service) -> None:
    session = sync_svc.create_session("canvas")
    base = f"/api/canvas/{session.id}"
    assert client.get(f"{base}/board").json() == {"saved": False, "items": []}
    saved = client.put(f"{base}/board", json={"items": [{"kind": "note"}, {"kind": "clip"}]}).json()
    assert saved == {"saved": True, "item_count": 2, "kinds": ["clip", "note"]}
    assert sync_svc.list_documents(session.id) == ["canvas.board"]
    assert client.get(f"{base}/board").json() == {
        "saved": True,
        "items": [{"kind": "note"}, {"kind": "clip"}],
        "item_count": 2,
    }
    assert client.get(f"{base}/film").json() == {"saved": False, "html": ""}
    html = "<html><body><section></section></body></html>"
    assert client.put(f"{base}/film", json={"html": html}).json()["saved"] is True
    film = client.get(f"{base}/film").json()
    assert film["saved"] is True and film["html"] == html and film["width"] > 0
    assert client.get(f"{base}/film").status_code == 200
    assert client.delete(f"{base}/board").json() == {"name": "canvas.board", "deleted": True}
    assert client.get(f"{base}/board").json() == {"saved": False, "items": []}


def test_color_grade_persists(client: TestClient, sync_svc: Service, tmp_path: Path) -> None:
    session = sync_svc.create_session("color")
    base = f"/api/color/{session.id}/main"
    assert client.get(f"{base}/grade").json() == {
        "saved": False,
        "lut_path": None,
        "brightness": 1.0,
        "contrast": 1.0,
    }
    grade = {"lut_path": str(_cube(tmp_path)), "brightness": 1.1, "contrast": 0.9}
    assert client.put(f"{base}/grade", json=grade).json() == {
        "saved": True,
        "lut_size": 2,
        "brightness": 1.1,
        "contrast": 0.9,
    }
    loaded = client.get(f"{base}/grade").json()
    assert loaded["saved"] is True and loaded["lut_size"] == 2 and loaded["lut_path"] == grade["lut_path"]
    assert client.put(f"{base}/grade", json={"lut_path": str(tmp_path / "nope.cube")}).status_code == 404
    # Identity grade (no LUT) persists too, and over-long timeline names are rejected.
    assert client.put(f"{base}/grade", json={"brightness": 1.2}).json()["lut_size"] is None
    assert client.get(f"{base}/grade").json()["brightness"] == 1.2
    long_name = "x" * 200
    assert client.put(f"/api/color/{session.id}/{long_name}/grade", json={}).status_code == 400
    assert client.delete(f"/api/color/{session.id}/{long_name}/grade").status_code == 400
    assert client.delete(f"{base}/grade").json()["deleted"] is True
    assert client.get(f"{base}/grade").json()["saved"] is False


def _event_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "events.json").write_text(
        json.dumps(
            [
                {"timestamp": 2.0, "kind": "started", "payload": {"stage": "compose"}},
                {"timestamp": 1.0, "kind": "completed", "payload": {"stage": "script"}},
                {"timestamp": 3.0, "kind": "note"},
            ]
        ),
        encoding="utf-8",
    )
    return project


def test_backlot_stream_and_replay(client: TestClient, tmp_path: Path) -> None:
    project = _event_project(tmp_path)
    stream = client.get("/api/backlot/stream", params={"root": str(project), "max_polls": 2, "interval_s": 0.05})
    assert stream.status_code == 200
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert "event: board" in stream.text and "data: " in stream.text
    replay = client.get("/api/backlot/replay", params={"root": str(project)}).json()
    steps = replay["projects"][0]["steps"]
    assert [step["kind"] for step in steps] == ["completed", "started", "note"]  # sorted by timestamp
    assert steps[1]["stages"] == {"script": "completed", "compose": "started"}
    assert steps[2]["stages"] == steps[1]["stages"]  # an event without a stage keeps the state
    missing = tmp_path / "nope"
    assert client.get("/api/backlot/stream", params={"root": str(missing)}).status_code == 404
    assert client.get("/api/backlot/replay", params={"root": str(missing)}).status_code == 404


def test_backlot_stream_heartbeat(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.server.web import backlot

    monkeypatch.setattr(backlot, "_SSE_HEARTBEAT_S", 0.0)
    project = tmp_path / "proj"
    project.mkdir()
    (project / "film.html").write_text("<html></html>", encoding="utf-8")
    text = client.get("/api/backlot/stream", params={"root": str(project), "max_polls": 2, "interval_s": 0.05}).text
    assert "event: board" in text and ": heartbeat" in text
