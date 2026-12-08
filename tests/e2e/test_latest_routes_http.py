"""E2E: the latest editor routes over a real ``TestClient`` round-trip.

Every route here was still unexercised by the other e2e files (checked against
``editors.py``): profile detail, provider detail, VTT parse, transcript
export, subtitle sync, ducking automation, loudness profiles, locales, the
library registries, cost log, NLE interchange, autosave, film.html overrides
and storyboard generation. Each test asserts the parsed JSON body, never just
the status code, so a route that starts returning an empty payload fails.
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
    # Some routes build their own Settings(), so the data directory has to be
    # in the environment, not only on the service.
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    settings = Settings(data_dir=tmp_path / "data", allowed_hosts=["testserver"])
    with TestClient(create_app(Service(settings))) as c:
        yield c


# One text layer, so the interchange exports carry a real event.
TEXT_TIMELINE = {
    "fps": 30,
    "width": 1920,
    "height": 1080,
    "duration_f": 60,
    "layers": [{"id": "title", "start_f": 0, "end_f": 30, "source": {"kind": "text", "text": "Hi"}}],
}


# ---------------------------------------------------------------------------
# Platform profiles and provider contracts
# ---------------------------------------------------------------------------


def test_profile_detail_and_unknown(client: TestClient) -> None:
    r = client.get("/api/editors/profiles/youtube_1080p")
    assert r.status_code == 200
    assert r.json() == {
        "name": "youtube_1080p",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "aspect": "16:9",
        "codec": "h264",
    }

    missing = client.get("/api/editors/profiles/nope")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "unknown profile"}


def test_provider_contract_detail_and_unknown(client: TestClient) -> None:
    r = client.get("/api/editors/providers/fal")
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "fal"
    assert data["display_name"] == "fal.ai"
    assert data["requires_key"] is True
    assert data["capabilities"] == ["video_gen", "image_gen"]
    assert data["base_url"] == "https://fal.run"
    assert [m["id"] for m in data["models"]] == ["fal-ai/kling-video", "fal-ai/flux/schnell"]

    assert client.get("/api/editors/providers/nope").status_code == 404


# ---------------------------------------------------------------------------
# Captions: WebVTT parse, SRT export and sync checks
# ---------------------------------------------------------------------------


def test_vtt_parse_keeps_word_timings(client: TestClient) -> None:
    vtt = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "<00:00:01.000>Hello <00:00:02.000>brave <00:00:03.000>world\n\n"
        "00:00:05.000 --> 00:00:06.500\n"
        "Plain line\n"
    )
    r = client.post("/api/editors/vtt/parse", json={"text": vtt})
    assert r.status_code == 200
    assert r.json() == {
        "cues": [
            {
                "start": 1.0,
                "end": 4.0,
                "text": "Hello brave world",
                "words": [[1.0, 2.0, "Hello"], [2.0, 3.0, "brave"], [3.0, 4.0, "world"]],
            },
            {"start": 5.0, "end": 6.5, "text": "Plain line", "words": []},
        ]
    }
    # Nothing with a timestamp parses to no cues, not an error.
    assert client.post("/api/editors/vtt/parse", json={"text": "no cues here"}).json() == {"cues": []}


def test_transcript_to_srt_round_trips(client: TestClient) -> None:
    text = "1\n00:00:01,000 --> 00:00:03,000\nHello brave world\n\n2\n00:01:05,500 --> 00:01:07,000\nSecond cue\n"
    r = client.post("/api/editors/transcript/to-srt", json={"text": text})
    assert r.status_code == 200
    assert r.json() == {
        "srt": ("1\n00:00:01,000 --> 00:00:03,000\nHello brave world\n\n2\n00:01:05,500 --> 00:01:07,000\nSecond cue\n")
    }


def test_subtitle_sync_flags_overlap_short_fast_and_gap(client: TestClient) -> None:
    r = client.post(
        "/api/editors/analysis/subtitle-sync",
        json={
            "cues": [
                {"start_s": 0.0, "end_s": 2.0, "text": "A well paced cue"},
                {"start_s": 1.5, "end_s": 1.8, "text": "fast tiny"},
                {"start_s": 5.0, "end_s": 6.0, "text": "later"},
            ]
        },
    )
    assert r.status_code == 200
    assert r.json() == {
        "cues": 3,
        "ok": False,
        "overlaps": [[0, 1]],
        "too_short": [1],
        "too_fast": [1],
        "gaps": [[1.8, 5.0]],
    }

    clean = client.post(
        "/api/editors/analysis/subtitle-sync",
        json={"cues": [{"start_s": 0.0, "end_s": 1.0, "text": "one"}, {"start_s": 1.5, "end_s": 3.0, "text": "two"}]},
    )
    assert clean.json() == {"cues": 2, "ok": True, "overlaps": [], "too_short": [], "too_fast": [], "gaps": []}


# ---------------------------------------------------------------------------
# Audio and delivery
# ---------------------------------------------------------------------------


def test_ducking_plan_ramps_around_voice(client: TestClient) -> None:
    r = client.post(
        "/api/editors/audio/ducking-plan",
        json={"voice_segments": [[1.0, 2.0]], "music_gain_db": -18.0, "total_s": 3.0},
    )
    assert r.status_code == 200
    assert r.json() == {
        "points": [
            {"t": 0.0, "gain_db": -18.0},
            {"t": 0.95, "gain_db": -18.0},  # attack starts before the voice
            {"t": 1.0, "gain_db": -30.0},
            {"t": 2.0, "gain_db": -30.0},
            {"t": 2.35, "gain_db": -18.0},  # release after the voice ends
            {"t": 3.0, "gain_db": -18.0},
        ],
        "filter": "sidechaincompress=threshold=0.0316:ratio=2:attack=50:release=350",
    }


def test_loudness_filter_per_profile(client: TestClient) -> None:
    youtube = client.post("/api/editors/publish/loudness", json={"name": "youtube"})
    assert youtube.status_code == 200
    assert youtube.json() == {
        "name": "youtube",
        "target_lufs": -14.0,
        "true_peak_db": -1.0,
        "lra": 11.0,
        "filter": "loudnorm=I=-14:TP=-1:LRA=11",
    }

    ebu = client.post("/api/editors/publish/loudness", json={"name": "broadcast_ebu"}).json()
    assert (ebu["target_lufs"], ebu["filter"]) == (-23.0, "loudnorm=I=-23:TP=-1:LRA=15")

    missing = client.post("/api/editors/publish/loudness", json={"name": "nope"})
    assert missing.status_code == 404
    assert missing.json() == {"detail": "unknown profile"}


# ---------------------------------------------------------------------------
# Library registries
# ---------------------------------------------------------------------------


def test_localize_locales_marks_rtl(client: TestClient) -> None:
    r = client.get("/api/editors/localize/locales")
    assert r.status_code == 200
    locales = r.json()["locales"]
    assert len(locales) == 12
    assert locales["ar"] == {"lang_code": "ar", "display_name": "Arabic", "rtl": True}
    assert locales["en"] == {"lang_code": "en", "display_name": "English", "rtl": False}
    # The dict key is the locale's own code.
    assert all(locale["lang_code"] == code for code, locale in locales.items())


def test_library_layouts_have_fractional_boxes(client: TestClient) -> None:
    r = client.get("/api/editors/library/layouts")
    assert r.status_code == 200
    layouts = {lay["name"]: lay for lay in r.json()["layouts"]}
    assert len(layouts) == 8
    assert layouts["split_vertical"]["boxes"] == {
        "left": {"x": 0.0, "y": 0.0, "w": 0.5, "h": 1.0},
        "right": {"x": 0.5, "y": 0.0, "w": 0.5, "h": 1.0},
    }
    assert layouts["pip_corner"]["boxes"]["pip"] == {"x": 0.68, "y": 0.68, "w": 0.28, "h": 0.28}


def test_library_palettes_are_css_variables(client: TestClient) -> None:
    r = client.get("/api/editors/library/palettes")
    assert r.status_code == 200
    palettes = r.json()["palettes"]
    assert len(palettes) == 8
    assert palettes["suite"] == {
        "--color-bg": "#0e0e12",
        "--color-fg": "#f4f4f6",
        "--color-accent": "#7c5cff",
        "--color-muted": "#8b8b96",
        "--color-highlight": "#ffd166",
    }


def test_library_typography_lists_animation_presets(client: TestClient) -> None:
    r = client.get("/api/editors/library/typography")
    assert r.status_code == 200
    animations = r.json()["animations"]
    assert len(animations) == 8
    typewriter = next(a for a in animations if a["name"] == "typewriter")
    assert typewriter == {
        "name": "typewriter",
        "enter": "type_on",
        "exit": "cut",
        "stagger_s": 0.05,
        "duration_f": 24,
        "ease": "linear",
    }


# ---------------------------------------------------------------------------
# Ledgers and interchange
# ---------------------------------------------------------------------------


def test_cost_log_accumulates_totals(client: TestClient) -> None:
    # The route logs to its own fixed file; start from empty so the totals are exact.
    Path("/tmp/vicp-costlog.json").unlink(missing_ok=True)

    first = client.post(
        "/api/editors/cost/log",
        json={"provider": "e2e-provider", "capability": "e2e-render", "amount_usd": 1.25},
    )
    assert first.status_code == 200
    assert first.json() == {
        "total_usd": 1.25,
        "by_provider": {"e2e-provider": 1.25},
        "by_capability": {"e2e-render": 1.25},
    }

    second = client.post(
        "/api/editors/cost/log",
        json={"provider": "e2e-provider", "capability": "e2e-score", "amount_usd": 0.75, "note": "second"},
    ).json()
    assert second == {
        "total_usd": 2.0,
        "by_provider": {"e2e-provider": 2.0},
        "by_capability": {"e2e-render": 1.25, "e2e-score": 0.75},
    }


def test_interchange_edl_exports_valid_cmx(client: TestClient) -> None:
    r = client.post(
        "/api/editors/interchange/edl",
        json={"timeline": TEXT_TIMELINE, "title": "e2e cut", "reel": "E2E"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    lines = data["edl"].splitlines()
    assert lines[0] == "TITLE: e2e cut"
    assert lines[1] == "FCM: NON-DROP FRAME"
    assert lines[2] == ""
    assert lines[3] == "001  E2E      V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00"
    assert lines[4] == "* FROM CLIP NAME: Hi"


def test_interchange_fcpxml_exports_valid_document(client: TestClient) -> None:
    r = client.post("/api/editors/interchange/fcpxml", json={"timeline": TEXT_TIMELINE, "project_name": "e2e-project"})
    assert r.status_code == 200
    data = r.json()
    assert data["errors"] == []
    document = data["fcpxml"]
    assert document.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    assert '<fcpxml version="1.10">' in document
    assert (
        '<format id="r1" name="FFVideoFormat1080p30" frameDuration="100/3000s" width="1920" height="1080" />'
        in document
    )
    assert '<project name="e2e-project">' in document
    assert '<sequence format="r1" duration="6000/3000s"' in document
    assert '<asset-clip ref="r2" offset="0s" start="0s" duration="3000/3000s" name="Hi" />' in document


# ---------------------------------------------------------------------------
# Autosave and film.html overrides
# ---------------------------------------------------------------------------


def test_autosave_save_then_restore_returns_payload(client: TestClient) -> None:
    payload = {"project": "e2e", "layers": [{"id": "a", "start_f": 0}], "nested": {"ok": True}}
    saved = client.post(
        "/api/editors/autosave/save",
        json={"payload": payload, "label": "E2E round trip", "keep": 5},
    )
    assert saved.status_code == 200
    snapshot = saved.json()
    assert Path(snapshot["path"]).name.endswith("-e2e-round-trip.json")
    assert snapshot["size_bytes"] == Path(snapshot["path"]).stat().st_size
    assert snapshot["size_bytes"] > 0
    assert snapshot["count"] >= 1

    restored = client.post("/api/editors/autosave/restore")
    assert restored.status_code == 200
    assert restored.json() == {"payload": payload}


def test_film_html_overrides_extracts_json_block(client: TestClient) -> None:
    html = (
        '<html><head><script id="overrides" type="application/json">'
        '{"version": 1, "edits": {"clip-a": {"x": 0.5, "opacity": 0.8}}}'
        "</script></head><body></body></html>"
    )
    r = client.post("/api/editors/film/html/overrides", json={"html": html})
    assert r.status_code == 200
    assert r.json() == {"version": 1, "edits": {"clip-a": {"x": 0.5, "opacity": 0.8}}}

    assert client.post("/api/editors/film/html/overrides", json={"html": "<html><body>none</body></html>"}).json() == {}


# ---------------------------------------------------------------------------
# Storyboard scaffolding
# ---------------------------------------------------------------------------


def test_storyboard_generate_infers_shot_types(client: TestClient) -> None:
    r = client.post(
        "/api/editors/storyboard/generate",
        json={
            "topic": "launch",
            "lines": ["The city wakes up", "You press the button", "Numbers go up: 42 percent"],
            "words_per_second": 2.5,
        },
    )
    assert r.status_code == 200
    assert r.json() == {
        "topic": "launch",
        "total_s": 5.2,
        "shots": [
            {
                "index": 0,
                "line": "The city wakes up",
                "shot_type": "wide",
                "duration_s": 1.6,
                "prompt": "wide shot: The city wakes up",
            },
            {
                "index": 1,
                "line": "You press the button",
                "shot_type": "close",
                "duration_s": 1.6,
                "prompt": "close shot: You press the button",
            },
            {
                "index": 2,
                "line": "Numbers go up: 42 percent",
                "shot_type": "detail",
                "duration_s": 2.0,
                "prompt": "detail shot: Numbers go up: 42 percent",
            },
        ],
    }
