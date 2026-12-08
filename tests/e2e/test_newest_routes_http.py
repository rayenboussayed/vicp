"""E2E: the newest editor routes over a real ``TestClient`` round-trip.

Routes already exercised by the other e2e files are deliberately left out
(version list/merge/restore/diff, plugin list/detail/discover, timeline
thumbnails, backlot events, duration, frame protocol, compound flatten, css
placement, svg render-cached, film parse live in ``test_editor_ui.py`` and
friends). Each test here asserts the parsed JSON body, never just the status
code, so a route that starts returning an empty payload fails.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vicp.core.config import Settings
from vicp.core.service import Service
from vicp.server.web.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # Some routes build their own Settings() (the storyboard gate store), so the
    # data directory has to be in the environment, not only on the service.
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    with TestClient(create_app(Service(settings))) as c:
        yield c


# ---------------------------------------------------------------------------
# Storyboard gates: list / upsert / approve / reject
# ---------------------------------------------------------------------------


def test_storyboard_gate_upsert_list_approve_reject(client: TestClient) -> None:
    empty = client.get("/api/editors/storyboard/gates")
    assert empty.status_code == 200
    assert empty.json() == {"gates": [], "count": 0, "blocked": []}

    created = client.post(
        "/api/editors/storyboard/gates",
        json={
            "scene_id": "scene-a",
            "contact_sheet_path": "sheet.png",
            "takes": ["take-1.mp4", "take-2.mp4"],
            "prompts": ["a city at dusk"],
            "per_asset_cost": {"take-1.mp4": 0.4, "take-2.mp4": 0.2},
            "quality_scores": {"take-1.mp4": 0.8},
        },
    )
    assert created.status_code == 200
    gate = created.json()
    assert gate["scene_id"] == "scene-a"
    assert gate["status"] == "pending"
    assert gate["takes"] == ["take-1.mp4", "take-2.mp4"]
    assert gate["per_asset_cost"] == {"take-1.mp4": 0.4, "take-2.mp4": 0.2}
    assert gate["approved_by"] is None

    listed = client.get("/api/editors/storyboard/gates").json()
    assert listed["count"] == 1
    assert [g["scene_id"] for g in listed["gates"]] == ["scene-a"]
    assert listed["blocked"] == ["scene-a"]  # pending gates block asset generation

    approved = client.post("/api/editors/storyboard/gates/approve", json={"scene_id": "scene-a", "reason": "director"})
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["approved_by"] == "director"
    assert client.get("/api/editors/storyboard/gates").json()["blocked"] == []

    rejected = client.post(
        "/api/editors/storyboard/gates/reject", json={"scene_id": "scene-a", "reason": "wrong framing"}
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert rejected.json()["rejected_reason"] == "wrong framing"
    assert client.get("/api/editors/storyboard/gates").json()["blocked"] == ["scene-a"]

    assert client.post("/api/editors/storyboard/gates/approve", json={"scene_id": "nope"}).status_code == 404
    assert client.post("/api/editors/storyboard/gates", json={"scene_id": "x", "status": "wat"}).status_code == 400


# ---------------------------------------------------------------------------
# Planning and report routes
# ---------------------------------------------------------------------------


def test_localize_plan(client: TestClient) -> None:
    r = client.post(
        "/api/editors/localize/plan",
        json={"source_lang": "en", "target_langs": ["es", "ar"], "dub": False, "subtitle_formats": ["vtt"]},
    )
    assert r.status_code == 200
    plan = r.json()["plan"]
    assert plan == {
        "source_lang": "en",
        "target_langs": ["es", "ar"],
        "subtitle_formats": ["vtt"],
        "dub": False,
        "translate": True,
    }
    same_lang = client.post("/api/editors/localize/plan", json={"source_lang": "en", "target_langs": ["en"]}).json()
    assert same_lang["plan"]["translate"] is False
    assert same_lang["plan"]["subtitle_formats"] == ["srt", "vtt"]  # default formats


def test_render_report_missing_file(client: TestClient, tmp_path: Path) -> None:
    missing = tmp_path / "absent.mp4"
    r = client.post("/api/editors/render/report", json={"path": str(missing), "expected_duration_s": 2.0})
    assert r.status_code == 200
    report = r.json()
    assert report["path"] == str(missing)
    assert report["ok"] is False
    assert report["issues"] == [f"file not found: {missing}"]
    assert report["has_video"] is False
    assert report["frame_count"] == 0


def test_publish_log_appends_entry(client: TestClient) -> None:
    r = client.post(
        "/api/editors/publish/log",
        json={"platform": "e2e", "title": "Newest routes", "url": "https://example.com/v/1", "status": "posted"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == len(data["entries"]) >= 1
    last = data["entries"][-1]
    assert last["platform"] == "e2e"
    assert last["title"] == "Newest routes"
    assert last["url"] == "https://example.com/v/1"
    assert last["status"] == "posted"
    assert last["published_at"]  # timestamp recorded by the log itself


def test_storyboard_shot_list(client: TestClient) -> None:
    r = client.post(
        "/api/editors/storyboard/shot-list",
        json={"text": "1. City wide (dur: 3.5s) [35mm]\n2. Close on hero (dur: 2s)"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["shots"][0] == {
        "index": 1,
        "description": "City wide",
        "duration_s": 3.5,
        "camera": "35mm",
        "notes": "",
    }
    assert [s["index"] for s in data["shots"]] == [1, 2]
    assert data["total_duration"] == 5.5
    assert data["markdown"].splitlines() == ["1. City wide (dur: 3.5s) [35mm]", "2. Close on hero (dur: 2s)"]


def test_film_html_parse_reads_viewport_and_clip(client: TestClient) -> None:
    html = (
        '<html><head><meta name="viewport" content="width=640, height=360"></head><body>'
        '<section id="main">'
        '<img id="pic" src="a.png#t=0,2" data-at="1.0" '
        'style="left: 10px; top: 20px; width: 30px; height: 40px">'
        "</section></body></html>"
    )
    r = client.post("/api/editors/film/html/parse", json={"html": html})
    assert r.status_code == 200
    # The clip lasts 2 s from its media fragment and starts at 1 s.
    assert r.json() == {"width": 640, "height": 360, "duration": 3.0, "tracks": 1, "clips": 1}


def test_thumbnails_plan_scores_scene_midpoints(client: TestClient) -> None:
    r = client.post("/api/editors/thumbnails/plan", json={"duration_s": 100.0, "n": 5})
    assert r.status_code == 200
    plan = r.json()
    assert plan["candidates"] == [10.0, 30.0, 50.0, 70.0, 90.0]
    assert plan["chosen_s"] == 30.0  # the 30% poster point
    assert plan["score"] == 1.0
    assert plan["reason"] == "nearest 30% poster point (30.000s)"

    from_scenes = client.post(
        "/api/editors/thumbnails/plan", json={"duration_s": 100.0, "scenes": [[0.0, 10.0], [20.0, 40.0]]}
    ).json()
    assert from_scenes["candidates"] == [5.0, 30.0]
    assert from_scenes["chosen_s"] == 30.0


# ---------------------------------------------------------------------------
# Provider decisions
# ---------------------------------------------------------------------------


def test_scoring_score_explains_weighted_total(client: TestClient) -> None:
    r = client.post(
        "/api/editors/scoring/score",
        json={"provider": "fal", "dims": {"task_fit": 1.0, "output_quality": 0.5}},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "fal"
    # Default weights: 0.30 * 1.0 + 0.20 * 0.5; every other dimension is 0.
    assert data["total"] == pytest.approx(0.40)
    assert data["score"]["task_fit"] == 1.0
    assert data["score"]["output_quality"] == 0.5
    assert data["score"]["continuity"] == 0.0
    lines = data["explanation"].splitlines()
    assert lines[0] == "Provider: fal"
    assert lines[1] == "Total: 0.4000"


def test_selectors_select_honours_preference_and_lists_capabilities(client: TestClient) -> None:
    caps = client.get("/api/editors/selectors/capabilities")
    assert caps.status_code == 200
    assert caps.json()["capabilities"] == ["image", "music", "stock", "tts", "video"]

    preferred = client.post(
        "/api/editors/selectors/select",
        json={"capability": "tts", "available": ["mytts"], "user_pref": "mytts"},
    )
    assert preferred.status_code == 200
    assert preferred.json() == {"selected": "mytts"}

    nothing = client.post("/api/editors/selectors/select", json={"capability": "tts", "available": []}).json()
    assert nothing == {"selected": None}

    unknown = client.post("/api/editors/selectors/select", json={"capability": "nope", "available": ["a"]}).json()
    assert unknown == {"selected": None}


def test_budget_modes_decide_blocks_only_in_cap_mode(client: TestClient) -> None:
    allowed = client.post(
        "/api/editors/budget/modes/decide",
        json={"mode": "cap", "spent_usd": 1.0, "budget_usd": 10.0, "action_cost_usd": 2.0},
    )
    assert allowed.status_code == 200
    assert allowed.json() == {"allowed": True, "mode": "cap", "reason": "", "overrun_usd": 0.0}

    blocked = client.post(
        "/api/editors/budget/modes/decide",
        json={"mode": "cap", "spent_usd": 9.0, "budget_usd": 10.0, "action_cost_usd": 2.0},
    ).json()
    assert blocked["allowed"] is False
    assert blocked["overrun_usd"] == 1.0
    assert blocked["reason"] == "cap exceeded by 1.0000 USD"

    warned = client.post(
        "/api/editors/budget/modes/decide",
        json={"mode": "warn", "spent_usd": 9.0, "budget_usd": 10.0, "action_cost_usd": 2.0},
    ).json()
    assert warned["allowed"] is True
    assert warned["reason"] == "over budget by 1.0000 USD"

    observed = client.post(
        "/api/editors/budget/modes/decide",
        json={"mode": "observe", "spent_usd": 100.0, "budget_usd": 1.0, "action_cost_usd": 5.0},
    ).json()
    assert observed["allowed"] is True
    assert observed["reason"] == ""


def test_slideshow_risk_verdicts(client: TestClient) -> None:
    r = client.post("/api/editors/risk/slideshow", json={"dims": {"repetition": 0.5, "weak_motion": 0.5}})
    assert r.status_code == 200
    data = r.json()
    assert data["dims"] == {"repetition": 0.5, "weak_motion": 0.5}
    assert data["total"] == 0.5
    assert data["verdict"] == "revise"

    strong = client.post("/api/editors/risk/slideshow", json={"dims": {"repetition": 0.1}}).json()
    assert strong["verdict"] == "strong"


def test_precompose_gate_reports_blockers(client: TestClient) -> None:
    ok = client.post("/api/editors/qc/precompose-gate", json={"promise_type": "motion_led", "motion_ratio": 0.8})
    assert ok.status_code == 200
    assert ok.json() == {"ok": True, "blockers": [], "warnings": []}

    low_motion = client.post(
        "/api/editors/qc/precompose-gate", json={"promise_type": "motion_led", "motion_ratio": 0.1}
    ).json()
    assert low_motion["ok"] is False
    assert low_motion["blockers"] == ["motion_ratio 0.10 < min 0.70"]

    no_renderer = client.post(
        "/api/editors/qc/precompose-gate",
        json={"promise_type": "motion_led", "motion_ratio": 0.8, "renderer_available": False},
    ).json()
    assert no_renderer["blockers"] == ["renderer family missing"]

    assert client.post("/api/editors/qc/precompose-gate", json={"promise_type": "nope"}).status_code == 400


# ---------------------------------------------------------------------------
# Stateful and profile routes
# ---------------------------------------------------------------------------


def test_runtime_lock_post_then_get(client: TestClient) -> None:
    locked = client.post("/api/editors/runtime/lock", json={"runtime": "e2e-render", "locked_by": "tester"})
    assert locked.status_code == 200
    lock = locked.json()
    assert lock["runtime"] == "e2e-render"
    assert lock["locked_by"] == "tester"
    assert lock["locked_at"] > 0

    status = client.get("/api/editors/runtime/lock")
    assert status.status_code == 200
    assert status.json()["locked"] is True
    assert status.json()["lock"]["runtime"] == "e2e-render"


def test_profiles_get_and_inspect(client: TestClient) -> None:
    got = client.post("/api/editors/profiles/get", json={"name": "tiktok"})
    assert got.status_code == 200
    profile = got.json()["profile"]
    assert (profile["name"], profile["width"], profile["height"]) == ("tiktok", 1080, 1920)
    assert client.post("/api/editors/profiles/get", json={"name": "nope"}).json() == {"profile": None}

    inspected = client.post("/api/editors/profiles/inspect", json={"name": "tiktok"})
    assert inspected.status_code == 200
    data = inspected.json()
    assert (data["width"], data["height"], data["fps"]) == (1080, 1920, 30)
    assert data["video_codec"] == "libx264"
    assert data["ffmpeg_output_args"][:4] == ["-c:v", "libx264", "-crf", "20"]
    assert client.post("/api/editors/profiles/inspect", json={"name": "nope"}).status_code == 404


# ---------------------------------------------------------------------------
# Publish helpers
# ---------------------------------------------------------------------------


def test_env_parse_quotes_comments_and_missing(client: TestClient) -> None:
    r = client.post(
        "/api/editors/env/parse",
        json={"text": "A=1\nB='two'\n# comment\nA=3\nNO_EQUALS\n", "required": ["A", "B", "C"]},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["env"] == {"A": "3", "B": "two"}  # last duplicate wins, quotes stripped
    assert data["missing"] == ["C"]


def test_publish_metadata(client: TestClient) -> None:
    r = client.post(
        "/api/editors/publish/metadata",
        json={
            "topic": "AI video editing",
            "summary": (
                "AI video editing turns raw footage into a finished cut. The editor removes silence and adds captions."
            ),
            "platform": "youtube",
            "max_tags": 5,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    meta = data["metadata"]
    assert meta["title"] == "AI video editing"
    assert meta["hashtags"] == ["#youtube", "#video"]
    assert meta["description"].endswith("#youtube #video")
    assert len(meta["tags"]) == 5
    assert all(tag == tag.lower() for tag in meta["tags"])
    assert "video" in meta["tags"]


def test_publish_chapters_and_youtube_timestamps(client: TestClient) -> None:
    r = client.post(
        "/api/editors/publish/chapters",
        json={"cues": [[0.0, 10.0, "Intro"], [10.0, 20.0, "Setup"], [40.0, 60.0, "Body"]], "min_gap_s": 30.0},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["chapters"] == [{"start_s": 0.0, "title": "Intro"}, {"start_s": 40.0, "title": "Body"}]
    assert data["youtube"] == "0:00 Intro\n0:40 Body"


def test_watermark_args(client: TestClient) -> None:
    r = client.post(
        "/api/editors/watermark/args",
        json={
            "image_path": "logo.png",
            "position": "top_left",
            "opacity": 0.5,
            "scale": 0.2,
            "margin_px": 10,
            "width": 1920,
            "height": 1080,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    assert data["args"][:2] == ["-i", "logo.png"]
    assert data["args"][2] == "-filter_complex"
    assert "overlay=x=10:y=10" in data["args"][3]
    assert data["args"][-2:] == ["-map", "[wm]"]


# ---------------------------------------------------------------------------
# Colour and audio scopes from plain data
# ---------------------------------------------------------------------------


def test_color_match_gains_and_filter(client: TestClient) -> None:
    r = client.post("/api/editors/color/match", json={"src": [[100, 50, 25]], "ref": [[120, 60, 30]]})
    assert r.status_code == 200
    data = r.json()
    assert data["gains"]["r"] == pytest.approx(1.2)
    assert data["gains"]["g"] == pytest.approx(1.2)
    assert data["gains"]["b"] == pytest.approx(1.2)
    assert data["gains"]["luma_offset"] == pytest.approx(0.0, abs=1e-6)
    assert data["filter"] == "colorbalance=rs=0.200:gs=0.200:bs=0.200"
    assert data["summary"].startswith("color match: r x1.200")


def test_waveform_peaks_reduce_samples(client: TestClient) -> None:
    r = client.post("/api/editors/waveform/peaks", json={"samples": [0.0, 0.5, -0.5, 1.0], "buckets": 2})
    assert r.status_code == 200
    data = r.json()
    assert data["peaks"]["buckets"] == 2
    assert data["peaks"]["min_values"] == [0.0, -0.5]
    assert data["peaks"]["max_values"] == [0.5, 1.0]
    assert "<svg" in data["svg"]
