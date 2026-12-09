"""E2E: the newest MCP tools through the SDK's in-memory client.

Every call goes over a real MCP session (``Client(build_server(svc))``): the
server lists its tools, dispatches each call and serialises the structured
content back, so the assertions below check what a client actually receives -
never just that the call did not raise.

Two contracts get special attention:

* dry runs must say so (``dry_run`` true) and must never carry a made-up
  ``asset_url`` / ``audio_url`` - a dry run is a description of the request,
  not a generation;
* the provider status lists key *names* and whether they are configured, never
  a key's value.

``provider_engine_status`` and ``image_generate`` are wired by the provider
engine work landing separately; the provider test skips with their names while
they are absent instead of failing the suite.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from vicp import mcp_server
from vicp.service import Service

pytestmark = pytest.mark.anyio


async def call(c: Client, tool: str, **args: Any) -> Any:
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


def _text_timeline() -> dict[str, Any]:
    return {
        "width": 64,
        "height": 36,
        "duration_f": 15,
        "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "hello"}}],
    }


# ---------------------------------------------------------------------------
# Plugin runtime: load -> list -> unload
# ---------------------------------------------------------------------------


async def test_plugin_runtime_round_trip(svc: Service, tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    plugin_dir = root / "e2e_probe"
    plugin_dir.mkdir(parents=True)
    manifest = {"name": "e2e_probe", "version": "1.0.0", "kind": "editor", "entry": "main.py", "workbenches": ["cut"]}
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text("def run(params):\n    return {}\n", encoding="utf-8")

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        loaded = await call(c, "plugin_runtime_load", directory=str(root), sandboxed=False)
        assert loaded["directory"] == str(root)
        assert loaded["loaded"] == ["e2e_probe"]
        assert loaded["summary"] == {"workbench": 1, "service": 0, "connector": 0}
        entry = next(p for p in loaded["plugins"] if p["name"] == "e2e_probe")
        assert entry == {
            "name": "e2e_probe",
            "version": "1.0.0",
            "kind": "editor",
            "workbenches": ["cut"],
            "services": [],
            "connectors": [],
            "counts": {"workbench": 1, "service": 0, "connector": 0},
            "errors": [],
        }

        listed = await call(c, "plugin_runtime_list")
        assert "e2e_probe" in [plugin["name"] for plugin in listed["plugins"]]
        assert listed["summary"]["workbench"] >= 1

        unloaded = await call(c, "plugin_runtime_unload", name="e2e_probe")
        assert unloaded["name"] == "e2e_probe"
        assert unloaded["removed"] is True
        assert "e2e_probe" not in [plugin["name"] for plugin in unloaded["plugins"]]


# ---------------------------------------------------------------------------
# Command palette search
# ---------------------------------------------------------------------------


async def test_editor_command_search_matches_id_label_and_category(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        by_id = await call(c, "editor_command_search", query="undo")
        assert by_id["commands"] == [
            {"id": "undo", "label": "Undo", "category": "history", "shortcut": "Ctrl+Z", "needs_selection": False}
        ]
        # The category is matched too, so one query returns the whole group.
        by_category = await call(c, "editor_command_search", query="history")
        assert [cmd["id"] for cmd in by_category["commands"]] == ["undo", "redo"]
        # Case-insensitive label match.
        assert [cmd["id"] for cmd in (await call(c, "editor_command_search", query="ZOOM"))["commands"]] == [
            "zoom_in",
            "zoom_out",
        ]
        assert (await call(c, "editor_command_search", query="no-such-command"))["commands"] == []


# ---------------------------------------------------------------------------
# Proxy media plan
# ---------------------------------------------------------------------------


async def test_proxy_media_plan_builds_the_ffmpeg_command(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        half = await call(c, "proxy_media_plan", source_width=1920, source_height=1080, preset="half")
        assert (half["width"], half["height"], half["codec"], half["crf"]) == (1280, 720, "h264", 26)
        assert (half["encoder"], half["preset"], half["errors"]) == ("libx264", "veryfast", [])
        assert half["ffmpeg_args"] == [
            "ffmpeg",
            "-y",
            "-i",
            "source.mp4",
            "-vf",
            "scale=1280:720:flags=lanczos",
            "-c:v",
            "libx264",
            "-crf",
            "26",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "proxy.mp4",
        ]

        # A 4K source keeps its aspect ratio, rounded to even dimensions.
        quarter = await call(c, "proxy_media_plan", source_width=3840, source_height=2160, preset="quarter")
        assert (quarter["width"], quarter["height"]) == (852, 480)
        # ProRes has no CRF; its profile and 10-bit pixel format replace them.
        prores = await call(c, "proxy_media_plan", source_width=1920, source_height=1080, preset="prores_proxy")
        assert (prores["codec"], prores["encoder"], prores["crf"]) == ("prores", "prores_ks", 0)
        assert prores["ffmpeg_args"][8:12] == ["-profile:v", "3", "-pix_fmt", "yuv422p10le"]

        bad = await c.call_tool("proxy_media_plan", {"source_width": 0, "source_height": 1080})
        assert bad.is_error
        assert "source dimensions must be positive" in bad.content[0].text  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# film.html export -> parse round trip
# ---------------------------------------------------------------------------


async def test_film_html_export_round_trips_through_the_parser(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        film = await call(c, "film_html_export", timeline=_text_timeline(), title="demo")
        html = film["html"]
        assert film["chars"] == len(html)
        assert html.startswith("<!doctype html>")
        assert "<title>demo</title>" in html
        assert 'type="application/json"' in html and '"version": 1' in html
        assert "hello" in html

        parsed = await call(c, "film_html_parse", html=html)
        assert (parsed["width"], parsed["height"], parsed["tracks"], parsed["clips"]) == (64, 36, 1, 1)


# ---------------------------------------------------------------------------
# Spectrum SVG
# ---------------------------------------------------------------------------


async def test_spectrum_svg_draws_one_rect_per_band(svc: Service) -> None:
    samples = [math.sin(2 * math.pi * 440 * i / 8000) for i in range(8000)]
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        spectrum = await call(c, "spectrum_svg", samples=samples, rate=8000, bands=16)
        svg, frame = spectrum["svg"], spectrum["frame"]
        assert svg.startswith("<svg")
        assert 'width="1080"' in svg and 'height="320"' in svg
        assert svg.count("<rect") == 16  # one bar per band
        assert len(frame["bars"]) == 16 and len(frame["freqs"]) == 16
        assert all(a < b for a, b in zip(frame["freqs"], frame["freqs"][1:], strict=False))  # log-spaced
        assert frame["rms"] > 0.5  # a full-scale sine
        assert frame["timestamp_s"] == 0.0

        silent = await call(c, "spectrum_svg", samples=[0.0] * 800, rate=8000, bands=8)
        assert silent["frame"]["bars"] == [0.0] * 8
        assert silent["frame"]["rms"] == 0.0


# ---------------------------------------------------------------------------
# Lottie render
# ---------------------------------------------------------------------------


def _animated_lottie() -> dict[str, Any]:
    return {
        "v": "5.7.4",
        "fr": 30,
        "ip": 0,
        "op": 60,
        "w": 200,
        "h": 100,
        "layers": [
            {
                "ty": 4,
                "nm": "box",
                "ind": 1,
                "ip": 0,
                "op": 60,
                "st": 0,
                "ks": {
                    "o": {"a": 0, "k": 100},
                    "p": {"a": 1, "k": [{"t": 0, "s": [100, 50], "e": [140, 50]}, {"t": 30, "s": [140, 50]}]},
                    "s": {"a": 0, "k": [100, 100]},
                },
                "shapes": [
                    {
                        "ty": "gr",
                        "it": [
                            {
                                "ty": "rc",
                                "p": {"a": 0, "k": [0, 0]},
                                "s": {"a": 0, "k": [40, 30]},
                                "r": {"a": 0, "k": 4},
                            },
                            {"ty": "fl", "c": {"a": 0, "k": [1, 0.2, 0.2, 1]}, "o": {"a": 0, "k": 100}},
                            {
                                "ty": "tr",
                                "p": {"a": 0, "k": [0, 0]},
                                "a": {"a": 0, "k": [0, 0]},
                                "s": {"a": 0, "k": [100, 100]},
                                "r": {"a": 0, "k": 0},
                                "o": {"a": 0, "k": 100},
                            },
                        ],
                    }
                ],
            }
        ],
    }


async def test_lottie_render_interpolates_a_keyframed_layer(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        first = await call(c, "lottie_render", data=_animated_lottie(), frame=0)
        assert (first["width"], first["height"], first["fps"], first["layers"]) == (200, 100, 30.0, 1)
        assert first["duration_s"] == 2.0
        assert "translate(100 50)" in first["svg"]
        assert '<rect x="-20.0" y="-15.0" width="40.0" height="30.0" fill="#ff3333" rx="4.0"/>' in first["svg"]

        middle = await call(c, "lottie_render", data=_animated_lottie(), frame=15)
        assert "translate(120 50)" in middle["svg"]  # linear halfway between the two keyframes
        last = await call(c, "lottie_render", data=_animated_lottie(), frame=30)
        assert "translate(140 50)" in last["svg"]


# ---------------------------------------------------------------------------
# Determinism report
# ---------------------------------------------------------------------------


async def test_determinism_compare_reports_mismatches_and_missing_frames(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        dirty = await call(c, "determinism_compare", hashes_a=["a", "b", "c"], hashes_b=["a", "x"])
        assert dirty == {
            "ok": False,
            "checked": 2,
            "mismatches": [{"index": 1, "first": "b", "second": "x"}],
            "missing": [2],
        }
        clean = await call(c, "determinism_compare", hashes_a=["a", "b"], hashes_b=["a", "b"])
        assert clean == {"ok": True, "checked": 2, "mismatches": [], "missing": []}


# ---------------------------------------------------------------------------
# SFX synthesis (local, no provider path is wired) and a provider dry run
# ---------------------------------------------------------------------------


async def test_sfx_synthesizes_a_real_audio_asset(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="sfx e2e"))["id"]
        job = await call(c, "sfx", session_id=sid, name="pop", wait_s=60)
        assert job["status"] == "done", job
        assert job["kind"] == "sfx" and job["pool"] == "audio"
        assert job["result"]["asset"] == "pop.wav"
        assert job["result"]["duration_s"] > 0
        assert len(job["result"]["sha256"]) == 64

        assets = (await call(c, "asset_list", session_id=sid))["result"]
        assert [(a["name"], a["kind"]) for a in assets] == [("pop.wav", "audio")]
        assert assets[0]["size"] > 44  # more than a bare WAV header
        assert assets[0]["meta"]["source"] == "sfx"


async def test_tts_provider_dry_run_reports_the_request_without_an_asset(
    svc: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create", title="dry run"))["id"]
        job = await call(c, "tts", session_id=sid, text="hello", provider="openai", wait_s=60)
        assert job["status"] == "done", job
        result = job["result"]
        assert result["provider"] == "openai" and result["capability"] == "tts"
        assert result["ok"] is True
        assert result["dry_run"] is True
        assert result["error"] == ""
        # A dry run describes the request; it never invents an output asset.
        assert result["asset_url"] is None
        assert result["audio_url"] is None
        request = result["meta"]["request"]
        assert (request["method"], request["path"]) == ("POST", "/v1/audio/speech")
        assert request["payload"] == {"text": "hello"}
        assert request["headers"] == {"Authorization": "Bearer <redacted>"}
        assert (await call(c, "asset_list", session_id=sid))["result"] == []


# ---------------------------------------------------------------------------
# Provider engine status and image dry run (wired separately)
# ---------------------------------------------------------------------------


async def test_provider_engine_status_and_image_dry_run(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    missing: list[str] = []
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        names = {tool.name for tool in (await c.list_tools()).tools}
        missing = sorted({"provider_engine_status", "image_generate"} - names)
        if not missing:
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
            status = await call(c, "provider_engine_status")
            assert status["providers"]["openai"] == {"key_env": "OPENAI_API_KEY", "configured": False}
            assert set(status["local_engines"]) == {"providers", "transformers", "device_tier", "capabilities"}

            secret = "sk-e2e-must-never-appear"
            monkeypatch.setenv("OPENAI_API_KEY", secret)
            configured = await call(c, "provider_engine_status")
            assert configured["providers"]["openai"]["configured"] is True
            assert secret not in str(configured)  # key names only, never values
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)

            image = await call(c, "image_generate", prompt="a red fox on a beach")
            assert image["ok"] is True
            assert image["dry_run"] is True
            assert image["asset_url"] is None and image["audio_url"] is None
            assert image["meta"]["request"]["path"]
    if missing:
        pytest.skip(f"provider engine tools not wired yet: {missing}")
