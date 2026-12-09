"""Every MCP tool through the SDK's in-memory client."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.server.mcpserver import Image

from tests.conftest import b64
from vicp import mcp_server
from vicp.service import Service

pytestmark = pytest.mark.anyio


@dataclass
class FakeConnectorTool:
    """The mcp Tool fields :class:`McpConnector` reads."""

    name: str
    description: str | None
    input_schema: dict[str, Any]


@dataclass
class FakeConnectorListResult:
    """The mcp ListToolsResult field the connector reads."""

    tools: list[FakeConnectorTool]


@dataclass
class FakeConnectorText:
    """A text content block."""

    text: str


@dataclass
class FakeConnectorCallResult:
    """The mcp CallToolResult fields the connector reads."""

    content: list[FakeConnectorText] = field(default_factory=list)
    structured_content: dict[str, Any] | None = None
    is_error: bool = False


class FakeConnectorSession:
    """Minimal stand-in for ``mcp.ClientSession`` injected through ``_CONNECTOR_SESSION_FACTORY``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> FakeConnectorListResult:
        return FakeConnectorListResult(
            [
                FakeConnectorTool(name="echo", description="Echo the arguments", input_schema={"type": "object"}),
                FakeConnectorTool(name="noop", description=None, input_schema={}),
            ]
        )

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> FakeConnectorCallResult:
        self.calls.append((name, arguments or {}))
        return FakeConnectorCallResult(structured_content={"echo": arguments or {}})


async def call_connector(c: Client, **args: Any) -> Any:
    """Call connector_call (its ``tool`` argument collides with the call() helper's parameter)."""
    r = await c.call_tool("connector_call", args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


# The count assertion pins the total; these names pin the tools this module never
# exercises, so a rename or a drop cannot hide behind the count.
REMAINING_TOOL_NAMES = frozenset(
    {
        "analysis_audio",
        "analysis_beats",
        "analysis_image_metrics",
        "analysis_pacing",
        "analysis_scenes",
        "analysis_subtitle_sync",
        "audio_dsp_shelf",
        "audio_ducking_plan",
        "audio_enhance",
        "autosave_snapshot",
        "avatar_bundle",
        "batch_render_execute",
        "beauty_filter",
        "budget_mode_decide",
        "bundle_build",
        "character_bundle",
        "chroma_key_filter",
        "color_apply_curve",
        "color_grade",
        "color_histogram",
        "cost_log_entry",
        "duration_resolve",
        "editor_commands",
        "editor_state",
        "editor_state_transport",
        "enhance_image",
        "enhance_remove_bg",
        "enhance_restore_face",
        "enhance_upscale",
        "env_parse",
        "face_tracks",
        "film_html_overrides",
        "film_html_parse",
        "film_overrides_apply",
        "finish_audio_mix",
        "finish_reframe",
        "finish_silence_cut",
        "frame_protocol_parse",
        "gpu_info",
        "image_generate",
        "interchange_edl",
        "interchange_fcpxml",
        "keyframes_evaluate",
        "library_caption_styles",
        "library_layouts",
        "library_logo_reveals",
        "library_palettes",
        "library_routes",
        "library_sound_packs",
        "library_templates",
        "library_transitions",
        "library_typography",
        "lottie_render",
        "media_profile_inspect",
        "media_profile_list",
        "multicam_plan",
        "music_generate",
        "parity_compound_flatten",
        "parity_css_placement",
        "parity_svg_render_cached",
        "platform_profile_list",
        "plugin_discover",
        "profile_get",
        "provider_contracts",
        "provider_engine_status",
        "proxy_media_plan",
        "proxy_plan",
        "publish_chapters",
        "publish_localize",
        "publish_log_entry",
        "publish_loudness",
        "publish_metadata",
        "publish_render_report",
        "qc_precompose_gate",
        "qc_slideshow_risk",
        "reference_analyze",
        "reframe",
        "reframe_plan",
        "runtime_lock",
        "scene_render_info",
        "score_provider",
        "select_provider",
        "silence_cut",
        "silence_detect",
        "slideshow_risk",
        "stock_download",
        "stock_search_live",
        "stock_search_plan",
        "storyboard_generate",
        "storyboard_shot_list",
        "thumbnails_plan",
        "timeline_summary",
        "timeline_trim",
        "transcript_parse",
        "version_diff",
        "version_list",
        "version_merge",
        "version_restore",
        "video_generate",
        "voice_delete",
        "voice_enroll",
        "voice_list",
        "watermark_args",
        "waveform_peaks",
    }
)


async def call(c: Client, tool: str, **args: Any) -> Any:
    r = await c.call_tool(tool, args)
    assert not r.is_error, r.content[0].text  # type: ignore[union-attr]
    return r.structured_content if r.structured_content is not None else r.content


async def test_tools_end_to_end(svc: Service, media: dict[str, Path]) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert len(names) == 168
        assert {"render", "tts", "function_run", "catalog_get", "film_parse", "profile_list", "corpus_search"} <= names
        assert {"stage_skill_parse", "library_scan", "action_timeline", "checkpoint_status"} <= names
        assert names >= REMAINING_TOOL_NAMES
        sid = (await call(c, "session_create", title="demo"))["id"]
        assert (await call(c, "session_list"))["result"][0]["id"] == sid
        await call(c, "asset_import", session_id=sid, name="head.png", data_base64=b64(media["head"]))
        await call(c, "asset_import", session_id=sid, name="tone.wav", data_base64=b64(media["tone"]))
        assert len((await call(c, "asset_list", session_id=sid))["result"]) == 2
        assert "pop" in (await call(c, "catalog_get", section="motions"))["motions"]
        assert set(await call(c, "catalog_get")) >= {"effects", "sfx", "style"}
        tl = {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "h", "start_f": 0, "end_f": 15, "source": {"kind": "image", "asset": "head.png"}}],
        }
        assert (await call(c, "timeline_save", session_id=sid, name="main", timeline=tl))["frames"] == 15
        assert (await call(c, "timeline_get", session_id=sid, name="main"))["duration_f"] == 15
        preview = await call(c, "preview_frame", session_id=sid, timeline="main", frame=3)
        assert preview[0].mime_type == "image/png"
        assert (await call(c, "still_save", session_id=sid, timeline="main", frame=0))["name"] == "still.png"
        job = await call(c, "render", session_id=sid, timeline="main", wait_s=120)
        assert job["status"] == "done", job
        assert (await call(c, "job_status", job_id=job["id"]))["status"] == "done"
        assert (await call(c, "job_cancel", job_id=job["id"]))["status"] == "done"
        queued = await call(c, "render", session_id=sid, timeline="main", output="second", wait_s=0)
        assert (await call(c, "job_status", job_id=queued["id"], wait_s=120))["status"] == "done"
        assert (await call(c, "sfx", session_id=sid, name="pop"))["status"] == "done"
        fx = await call(c, "audio_effects", session_id=sid, asset="tone.wav", effects=[{"name": "reverse"}])
        assert fx["result"]["asset"] == "processed.wav"
        frame = await call(c, "inspect_frame", session_id=sid, asset="render.mp4", t=0.1)
        assert frame[0].mime_type == "image/png"
        detail = await call(
            c, "inspect_frame", session_id=sid, asset="render.mp4", t=0.1, crop=[0, 0, 16, 16], zoom=2.0, ids=True
        )
        assert detail[0].mime_type == "image/png"
        assert (await call(c, "still_save", session_id=sid, timeline="main", frame=1, output="marked.png", ids=True))[
            "name"
        ] == "marked.png"
        assert (await call(c, "contact_sheet", session_id=sid, asset="render.mp4"))[0].type == "image"
        assert "gates" in await call(c, "quality_check", session_id=sid, asset="render.mp4")
        info = await call(c, "session_info", session_id=sid)
        assert info["timelines"] == ["main"] and len(info["actions"]) >= 10
        assert "queues" in await call(c, "server_status")
        fn = await call(
            c,
            "function_create",
            name="triple_it",
            kind="data",
            description="Triples a number",
            source="def run(p):\n    return p['x'] * 3\n",
        )
        assert fn["sha256"]
        assert (await call(c, "function_list"))["result"][0]["name"] == "triple_it"
        assert "return" in (await call(c, "function_get", name="triple_it"))["source"]
        assert (await call(c, "function_run", session_id=sid, name="triple_it", params={"x": 2}))["result"] == {
            "result": 6
        }
        assert (await call(c, "function_delete", name="triple_it")) == {"deleted": "triple_it"}
        prompt = await c.get_prompt("explainer_video", {"topic": "octopus hearts"})
        assert "octopus hearts" in prompt.messages[0].content.text  # type: ignore[union-attr]


async def test_preview_stats_tool(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core import service as service_mod

    zeros = dict.fromkeys(service_mod._PREVIEW_STAT_KEYS, 0)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        unknown = await call(c, "preview_stats", session_id="00000000-0000-0000-0000-000000000000")
        assert unknown == zeros
        sid = (await call(c, "session_create", title="preview"))["id"]
        monkeypatch.setattr(svc.settings, "preview_prefetch", 2)
        tl = {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "Hi"}}],
        }
        await call(c, "timeline_save", session_id=sid, name="main", timeline=tl)
        await call(c, "preview_frame", session_id=sid, timeline="main", frame=0, width=64)
        first = await call(c, "preview_stats", session_id=sid)
        assert first["rendered"] >= 1 and first["hits"] == 0
        await call(c, "preview_frame", session_id=sid, timeline="main", frame=0, width=64)
        assert (await call(c, "preview_stats", session_id=sid))["hits"] > 0


async def test_core_module_tools(svc: Service, tmp_path: Path) -> None:
    from vicp.core.checkpoint import Checkpoint, CheckpointStore

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        skill = await call(
            c, "stage_skill_parse", text="# Research\n\n## Instructions\nDo research.\n\n## Tools\n- search\n"
        )
        assert skill["stage"] == "research" and skill["tools"] == ["search"] and skill["errors"] == []
        board = await call(
            c, "backlot_state", project="p", stages=[{"name": "render", "status": "done", "cost_usd": 0.2}]
        )
        assert board["total_cost_usd"] == 0.2 and board["stages"][0]["status"] == "done"
        cp = await call(c, "checkpoint_status", stage="script", path=str(tmp_path))
        assert cp["stage"] == "script" and cp["found"] is False and cp["checkpoints"] == []
        await call(c, "checkpoint_status", stage="script")
        CheckpointStore(tmp_path).save(Checkpoint(stage="script"))
        assert (await call(c, "checkpoint_status", stage="script", path=str(tmp_path)))["found"] is True
        gate = await call(c, "creative_gate_hold", name="look", reason="waiting on the client")
        assert gate == {"name": "look", "waiting": True, "reason": "waiting on the client", "answer": None}
        replay = await call(
            c, "replay_build", project="p", events=[{"ts": 2.0, "stage": "b"}, {"ts": 1.0, "stage": "a"}]
        )
        assert replay["count"] == 2 and replay["start_s"] == 1.0 and replay["frames"][0]["stage"] == "a"
        empty_replay = await call(c, "replay_build", project="p", events=[])
        assert empty_replay["start_s"] == 0.0 and empty_replay["end_s"] == 0.0
        (tmp_path / "alpha").mkdir()
        (tmp_path / "alpha" / "project.json").write_text('{"status": "done", "updated_at": 20.0}')
        lib = await call(c, "library_scan", root=str(tmp_path))
        assert lib["count"] == 1 and lib["entries"][0]["project"] == "alpha"
        design = await call(c, "character_design", character_id="c1", name="Hero", palette=["#fff"])
        assert design["id"] == "c1" and design["errors"] == []
        rig = await call(c, "rig_plan", character_id="c1", parts=[{"name": "root", "pivot": [0, 0]}], views=["front"])
        assert rig["character_id"] == "c1" and rig["errors"] == []
        poses = await call(c, "pose_library", character_id="c1", poses=[{"name": "idle", "joints": {"head": [0, 1]}}])
        assert poses["character_id"] == "c1" and poses["errors"] == []
        actions = await call(
            c, "action_timeline", character_id="c1", poses=[{"pose": "idle", "start_f": 0, "end_f": 30}]
        )
        assert actions["total_duration_f"] == 30 and actions["errors"] == []


async def test_reframe_plan_tool_follows_faces(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        static = await call(c, "reframe_plan", src_w=1920, src_h=1080, dst_w=1080, dst_h=1920)
        assert static["crop_w"] == 607 and "frames" not in static
        detections = [
            [{"x": 900.0, "y": 400.0, "w": 100.0, "h": 100.0}],
            [{"x": 920.0, "y": 400.0, "w": 100.0, "h": 100.0}],
        ]
        tracked = await call(
            c, "reframe_plan", src_w=1920, src_h=1080, dst_w=1080, dst_h=1920, face_detections=detections
        )
        assert len(tracked["frames"]) == 2
        assert tracked["frames"][0] != tracked["frames"][1]
        assert "crop=" in tracked["ffmpeg_crop"]
        bad = await c.call_tool(
            "reframe_plan",
            {
                "src_w": 1920,
                "src_h": 1080,
                "dst_w": 1080,
                "dst_h": 1920,
                "face_detections": [[{"x": 1.0, "y": 2.0, "w": 3.0}]],
            },
        )
        assert bad.is_error
        assert "face_detections[0][0]" in bad.content[0].text and "h" in bad.content[0].text  # type: ignore[union-attr]


async def test_plugin_runtime_tools(svc: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.delenv("VICP_TEST_PLUGIN_TTS_KEY", raising=False)
    root = tmp_path / "plugins"
    plugin_dir = root / "demo"
    plugin_dir.mkdir(parents=True)
    manifest = {
        "name": "demo",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "workbenches": ["cut"],
        "services": [
            {
                "name": "tts",
                "models": "kokoro, sherpa",
                "api_key_env": "VICP_TEST_PLUGIN_TTS_KEY",
                "base_url": "https://tts.example",
            }
        ],
        "connectors": ["github"],
    }
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text(
        "SKILLS = [\n"
        '    {"name": "voice", "description": "Speak the line", "requires": ["script", "script", 7]},\n'
        '    {"name": "script", "description": "Write the line"},\n'
        '    {"name": "script", "description": "duplicate, ignored"},\n'
        "]\n\n"
        "def run(params):\n    return {}\n",
        encoding="utf-8",
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        loaded = await call(c, "plugin_runtime_load", directory=str(root), sandboxed=False)
        assert loaded["loaded"] == ["demo"]
        assert loaded["summary"] == {"workbench": 1, "service": 1, "connector": 1}
        assert loaded["plugins"][0]["counts"] == {"workbench": 1, "service": 1, "connector": 1}
        listed = await call(c, "plugin_runtime_list")
        assert [plugin["name"] for plugin in listed["plugins"]] == ["demo"]
        skills = await call(c, "plugin_skills")
        mine = [skill for skill in skills["skills"] if skill["provider"] == "demo"]
        assert [skill["name"] for skill in mine] == ["voice", "script"]
        assert mine[0]["requires"] == ["script"]
        assert mine[0]["path"].endswith("main.py")
        assert skills["count"] == len(skills["skills"])
        services = await call(c, "plugin_services")
        assert services == {
            "services": [
                {
                    "name": "tts",
                    "plugin": "demo",
                    "api_key_env": "VICP_TEST_PLUGIN_TTS_KEY",
                    "configured": False,
                    "models": ["kokoro", "sherpa"],
                    "base_url": "https://tts.example",
                }
            ]
        }
        monkeypatch.setenv("VICP_TEST_PLUGIN_TTS_KEY", "super-secret")
        configured = await call(c, "plugin_services")
        assert configured["services"][0]["configured"] is True
        # The key's value is reported as presence only, never echoed back.
        assert "super-secret" not in json.dumps(configured)
        found = await call(c, "plugin_service_find", name="tts")
        assert found["name"] == "tts" and found["configured"] is True
        missing = await c.call_tool("plugin_service_find", {"name": "nope"})
        assert missing.is_error
        assert "unknown plugin service" in missing.content[0].text  # type: ignore[union-attr]
        connectors = await call(c, "plugin_connectors")
        assert connectors == {"connectors": [{"name": "github", "plugin": "demo", "target": "", "operations": []}]}
        unloaded = await call(c, "plugin_runtime_unload", name="demo")
        assert unloaded["removed"] is True
        assert unloaded["plugins"] == []
        assert (await call(c, "plugin_services")) == {"services": []}
        assert (await call(c, "plugin_connectors")) == {"connectors": []}
        assert (await call(c, "plugin_skills")) == {"skills": [], "count": 0}


async def test_plugin_tool_dispatch(svc: Service, tmp_path: Path) -> None:
    import json

    root = tmp_path / "plugins"
    plugin_dir = root / "toolbox"
    plugin_dir.mkdir(parents=True)
    manifest = {"name": "toolbox", "version": "1.0.0", "kind": "editor", "entry": "main.py", "workbenches": ["tools"]}
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text(
        'def double(x):\n    return {"doubled": x * 2}\n\n\ndef tool_ping():\n    return {"pong": True}\n\n\n'
        'def tool_hello():\n    return "hello"\n\n\nTOOLS = {"double": double}\n',
        encoding="utf-8",
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        try:
            await call(c, "plugin_runtime_load", directory=str(root), sandboxed=False)
            # Both conventions are listed, read from the registry when the tool runs.
            listing = await call(c, "plugin_tools")
            mine = [tool for tool in listing["tools"] if tool["plugin"] == "toolbox"]
            assert {tool["name"] for tool in mine} == {"double", "tool_ping", "tool_hello"}
            assert all(tool["kind"] == "workbench" for tool in mine)
            assert listing["count"] == len(listing["tools"])
            assert await call(c, "plugin_tool_call", name="double", arguments={"x": 3}) == {"doubled": 6}
            assert await call(c, "plugin_tool_call", name="tool_ping") == {"pong": True}
            # A non-object JSON result comes back under "result".
            assert await call(c, "plugin_tool_call", name="tool_hello") == {"result": "hello"}
            unknown = await c.call_tool("plugin_tool_call", {"name": "nope"})
            assert unknown.is_error
            text = unknown.content[0].text  # type: ignore[union-attr]
            assert "unknown plugin tool" in text and "double" in text and "tool_ping" in text
            bad = await c.call_tool("plugin_tool_call", {"name": "double", "arguments": {"y": 1}})
            assert bad.is_error
            assert "invalid arguments for plugin tool 'double'" in bad.content[0].text  # type: ignore[union-attr]
        finally:
            await call(c, "plugin_runtime_unload", name="toolbox")
        # Dispatch reads the registry at call time: an unloaded plugin's tools are gone at once.
        gone = await call(c, "plugin_tools")
        assert all(tool["plugin"] != "toolbox" for tool in gone["tools"])
        stale = await c.call_tool("plugin_tool_call", {"name": "double", "arguments": {"x": 1}})
        assert stale.is_error and "unknown plugin tool" in stale.content[0].text  # type: ignore[union-attr]


async def test_actions_tools(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.core.actions import ActionDescriptor, ActionRegistry

    monkeypatch.setattr(mcp_server, "_ACTION_REGISTRY", ActionRegistry())
    spent: list[dict[str, Any]] = []
    mcp_server.action_registry().register(
        ActionDescriptor(
            name="test-spend",
            summary="Spend a little",
            input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
            effects=frozenset({"spend"}),
            handler=spent.append,
        )
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        listed = await call(c, "actions_list")
        assert listed["count"] == len(listed["actions"])
        assert listed["count"] >= 3
        by_name = {action["name"]: action for action in listed["actions"]}
        assert {"list-pipelines", "list-projects", "test-spend"} <= set(by_name)
        assert by_name["list-pipelines"]["effects"] == ["read"]
        assert by_name["list-pipelines"]["input_schema"] == {"type": "object", "properties": {}}
        assert by_name["test-spend"]["effects"] == ["spend"]
        reads = {action["name"] for action in (await call(c, "actions_list", effect="read"))["actions"]}
        assert {"list-pipelines", "list-projects"} <= reads and "test-spend" not in reads
        bad_effect = await c.call_tool("actions_list", {"effect": "delete"})
        assert bad_effect.is_error and "unknown effect" in bad_effect.content[0].text  # type: ignore[union-attr]
        pipelines = await call(c, "actions_invoke", name="list-pipelines")
        assert pipelines["count"] >= 1
        assert "talking_head" in {item["name"] for item in pipelines["pipelines"]}
        projects = await call(c, "actions_invoke", name="list-projects")
        assert projects == {"root": str(svc.settings.data_dir / "projects"), "count": 0, "projects": []}
        rooted = await call(c, "actions_invoke", name="list-projects", arguments={"root": str(svc.settings.data_dir)})
        assert rooted["root"] == str(svc.settings.data_dir)
        unknown = await c.call_tool("actions_invoke", {"name": "nope"})
        assert unknown.is_error and "unknown action 'nope'" in unknown.content[0].text  # type: ignore[union-attr]
        invalid = await c.call_tool("actions_invoke", {"name": "test-spend", "arguments": {"note": 3}})
        assert invalid.is_error and "must be of type string" in invalid.content[0].text  # type: ignore[union-attr]
        refused = await c.call_tool("actions_invoke", {"name": "test-spend"})
        assert refused.is_error and "requires confirmation" in refused.content[0].text  # type: ignore[union-attr]
        assert spent == []
        confirmed = await call(c, "actions_invoke", name="test-spend", arguments={"note": "ok", "confirmed": True})
        assert confirmed == {"result": None}
        assert spent == [{"note": "ok"}]


async def test_connector_call_dry_run_without_config(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call_connector(c, connector="missing", tool="echo")
        assert result["dry_run"] is True
        assert result["connector"] == "missing" and result["tool"] == "echo"
        assert "no connector named 'missing'" in result["reason"]
        assert any("plugin_runtime_load" in hint for hint in result["how_to_configure"])
        # A name that is not JSON and a JSON value that is not an object also fall through to the dry run.
        assert (await call_connector(c, connector="[1, 2]", tool="echo"))["dry_run"] is True


async def test_connector_call_dispatches_with_a_fake_session(svc: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    configs: list[Any] = []
    sessions: list[FakeConnectorSession] = []

    def factory(config: Any) -> FakeConnectorSession:
        configs.append(config)
        sessions.append(FakeConnectorSession())
        return sessions[-1]

    monkeypatch.setattr(mcp_server, "_CONNECTOR_SESSION_FACTORY", factory)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        connector = '{"name": "fake", "transport": "stdio", "command": "fake-server", "args": ["--x"]}'
        assert await call_connector(c, connector=connector, tool="echo", arguments={"x": 1}) == {"echo": {"x": 1}}
        assert configs[0].name == "fake" and configs[0].command == "fake-server" and configs[0].args == ["--x"]
        assert sessions[0].calls == [("echo", {"x": 1})]
        # A JSON config without a name still gets one.
        await call_connector(c, connector='{"transport": "stdio", "command": "other"}', tool="noop")
        assert configs[1].name == "connector" and configs[1].command == "other"
        unknown = await c.call_tool("connector_call", {"connector": connector, "tool": "nope"})
        assert unknown.is_error
        text = unknown.content[0].text  # type: ignore[union-attr]
        assert "unknown tool 'nope'" in text and "echo" in text and "noop" in text


async def test_connector_call_finds_a_plugin_connector(
    svc: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vicp.core.plugin_runtime as plugin_runtime
    from vicp.core.plugin_runtime import PluginRegistry

    root = tmp_path / "plugins"
    plugin_dir = root / "demo"
    plugin_dir.mkdir(parents=True)
    manifest = {
        "name": "demo",
        "version": "1.0.0",
        "kind": "editor",
        "entry": "main.py",
        "connectors": ["github"],
    }
    (plugin_dir / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (plugin_dir / "main.py").write_text("def run(params):\n    return {}\n", encoding="utf-8")
    # A direct-loading registry stands in for the shared one so no sandbox process is needed.
    registry = PluginRegistry(sandboxed=False)
    monkeypatch.setattr(plugin_runtime, "shared_registry", lambda: registry)
    monkeypatch.setattr(mcp_server, "_CONNECTOR_SESSION_FACTORY", lambda config: FakeConnectorSession())
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call_connector(c, connector="github", tool="echo", directory=str(root))
        assert result == {"echo": {}}
        assert registry.list("connector") == ["github"]


async def test_connector_call_without_a_factory_connects_for_real(
    svc: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_server, "_CONNECTOR_SESSION_FACTORY", None)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        # A stdio connector with no command fails before any process is started.
        result = await c.call_tool(
            "connector_call", {"connector": '{"name": "broken", "transport": "stdio"}', "tool": "echo"}
        )
        assert result.is_error and "no command" in result.content[0].text  # type: ignore[union-attr]


async def test_film_import_tool(svc: Service) -> None:
    from vicp.core.film_html import timeline_to_film_html
    from vicp.core.schemas import Timeline

    tl = {
        "width": 64,
        "height": 36,
        "duration_f": 30,
        "layers": [
            {"id": "a", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "hello"}},
            {"id": "b", "start_f": 15, "end_f": 30, "source": {"kind": "image", "asset": "head.png"}},
        ],
    }
    film = timeline_to_film_html(Timeline.model_validate(tl))
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        imported = await call(c, "film_import", html=film, fps=30)
    assert imported == {"layers": 2, "duration_f": 30, "width": 64, "height": 36, "errors": []}


async def test_film_override_and_editor_tools(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        tl = {
            "width": 64,
            "height": 36,
            "duration_f": 15,
            "layers": [{"id": "t", "start_f": 0, "end_f": 15, "source": {"kind": "text", "text": "hello"}}],
        }
        film = await call(c, "film_html_export", timeline=tl, title="demo")
        assert film["html"].startswith("<!doctype html>") and "hello" in film["html"]
        applied = await call(
            c, "timeline_overrides_apply", timeline=tl, overrides={"t": {"text": "changed", "speed": 2}}
        )
        assert applied["layers"] == 1 and applied["changed"] == ["t"] and applied["unsupported"] == ["speed"]
        hits = await call(c, "editor_command_search", query="undo")
        assert [item["id"] for item in hits["commands"]] == ["undo"]


async def test_spectrum_provider_and_determinism_tools(svc: Service) -> None:
    import math

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        samples = [math.sin(2 * math.pi * 440 * i / 8000) for i in range(8000)]
        spectrum = await call(c, "spectrum_svg", samples=samples, rate=8000, bands=16)
        assert spectrum["svg"].startswith("<svg") and len(spectrum["frame"]["bars"]) == 16
        request = await call(
            c, "provider_request", provider="openai", capability="tts", payload={"input": "hi"}, api_key="sk-secret"
        )
        assert request["headers"] == {"Authorization": "<redacted>"}
        assert "sk-secret" not in str(request)
        report = await call(c, "determinism_compare", hashes_a=["a", "b", "c"], hashes_b=["a", "x"])
        assert report == {
            "ok": False,
            "checked": 2,
            "mismatches": [{"index": 1, "first": "b", "second": "x"}],
            "missing": [2],
        }


async def test_speech_blender_and_captions_tools(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import shutil

    if importlib.util.find_spec("bpy") is None and shutil.which("blender") is None:
        pytest.skip("needs bpy wheel or Blender binary (vicp[blender])")

    def synthesize(*_a: Any, out: Path, **_k: Any) -> dict[str, Any]:
        out.write_bytes(media["tone"].read_bytes())
        return {"model": "m", "device": "cpu"}

    monkeypatch.setattr("vicp.service.speech.synthesize", synthesize)
    monkeypatch.setattr(
        "vicp.service.speech.transcribe", lambda *a, **k: {"words": [{"w": "hi", "start": 0.0, "end": 0.4}]}
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        assert (await call(c, "tts", session_id=sid, text="hello"))["status"] == "done"
        assert (await call(c, "stt", session_id=sid, asset="voice.wav"))["result"]["asset"] == "words.json"
        sub = await call(c, "captions_export", session_id=sid, words_asset="words.json", format="srt")
        assert sub["name"] == "words.srt"
        scene = {"width": 32, "height": 18, "frames": 1, "samples": 1, "objects": [{"name": "c", "type": "cube"}]}
        assert (await call(c, "blender_render", session_id=sid, scene=scene, output="cube.png", wait_s=120))[
            "status"
        ] == "done"


async def test_screen_record_tool_gates_and_bounds(
    svc: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from vicp.core import screen_recorder

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        Path(args[-1]).write_bytes(b"fake capture")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(screen_recorder.subprocess, "run", fake_run)
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        # Unavailable on this host: the reason comes back, nothing is started, no confirmation needed.
        monkeypatch.setattr(screen_recorder, "record_available", lambda _plan: (False, "x11grab needs DISPLAY"))
        blocked = await call(c, "screen_record", out=str(tmp_path / "blocked.mp4"))
        assert blocked["ok"] is False and "DISPLAY" in blocked["error"]
        assert calls == []
        # Available but not confirmed: refused before ffmpeg runs.
        monkeypatch.setattr(screen_recorder, "record_available", lambda _plan: (True, "fake capture is available"))
        refused = await c.call_tool("screen_record", {"out": str(tmp_path / "capture.mp4")})
        assert refused.is_error
        assert "confirmed=True" in refused.content[0].text  # type: ignore[union-attr]
        assert calls == []
        # Confirmed: record() runs once, bounded by duration_s + 30 s.
        out = str(tmp_path / "capture.mp4")
        result = await call(c, "screen_record", out=out, duration_s=2.0, confirmed=True)
        assert result == {"ok": True, "out": out, "duration_s": 2.0, "error": None}
        assert Path(out).read_bytes() == b"fake capture"
        argv, kwargs = calls[0]
        assert argv[-3:] == ["-t", "2.0", out]
        assert kwargs["timeout"] == 32.0


async def test_lipsync_render_tool_dry_run_and_render(svc: Service, media: dict[str, Path], tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        missing = await call(
            c,
            "lipsync_render",
            portrait=str(tmp_path / "missing.png"),
            audio=str(tmp_path / "missing.wav"),
            out_dir=str(frames_dir),
        )
        assert missing["dry_run"] is True
        assert "portrait" in missing["reason"] and "audio" in missing["reason"]
        assert not frames_dir.exists()  # no fake portrait, no output directory
        result = await call(
            c, "lipsync_render", portrait=str(media["head"]), audio=str(media["tone"]), out_dir=str(frames_dir)
        )
        assert len(result["frames"]) == 30  # one PNG per frame of one second at 30 fps
        assert all(Path(frame).is_file() for frame in result["frames"])
        assert result["output"] == str(frames_dir / "frame_%05d.png")
        assert result["ffmpeg_args"][0] == "ffmpeg"
        assert str(media["tone"]) in result["ffmpeg_args"]
        assert result["ffmpeg_args"][-1] == str(frames_dir / "lipsync.mp4")


async def test_local_video_generate_tool_is_always_a_dry_run(
    svc: Service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vicp.core import local_video_gen

    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        result = await call(c, "local_video_generate", prompt="a fox in snow", out_dir=str(tmp_path / "out"))
        assert result["dry_run"] is True
        assert result["plan"]["model"] == "ltx-video"
        assert result["plan"]["prompt"] == "a fox in snow"
        assert isinstance(result["available"], bool) and isinstance(result["hint"], str)
        assert not (tmp_path / "out").exists()  # nothing is written on a dry run
        bad = await c.call_tool(
            "local_video_generate", {"prompt": "x", "out_dir": str(tmp_path), "model": "sora-local"}
        )
        assert bad.is_error
        assert "unknown model" in bad.content[0].text  # type: ignore[union-attr]
        # Even with the ML stack present and the person's yes, the MCP tool never builds a pipeline.
        monkeypatch.setattr(local_video_gen, "available", lambda: (True, ""))
        confirmed = await call(
            c, "local_video_generate", prompt="a fox", out_dir=str(tmp_path / "out2"), confirmed=True
        )
        assert confirmed["dry_run"] is True
        assert confirmed["available"] is True and confirmed["confirmed"] is True
        assert not (tmp_path / "out2").exists()


def test_confirmed_gate() -> None:
    mcp_server._confirmed("tts", 0.25, confirmed=False)  # under the default 0.50 threshold
    with pytest.raises(RuntimeError, match=r"tts.*0\.75.*confirmed=True"):
        mcp_server._confirmed("tts", 0.75, confirmed=False)
    mcp_server._confirmed("tts", 0.75, confirmed=True)
    mcp_server._confirmed("tts", 0.75, confirmed=False, threshold=mcp_server.ApprovalThreshold(5.0, True))


async def test_spend_tool_needs_confirmation(
    svc: Service, media: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def synthesize(*_a: Any, out: Path, **_k: Any) -> dict[str, Any]:
        out.write_bytes(media["tone"].read_bytes())
        return {"model": "m", "device": "cpu"}

    monkeypatch.setattr("vicp.service.speech.synthesize", synthesize)
    monkeypatch.setattr(
        mcp_server, "APPROVAL_THRESHOLD", mcp_server.ApprovalThreshold(threshold_usd=0.0, require_approval_above=True)
    )
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        sid = (await call(c, "session_create"))["id"]
        refused = await c.call_tool("tts", {"session_id": sid, "text": "hello"})
        assert refused.is_error
        assert "tts" in refused.content[0].text and "confirmed=True" in refused.content[0].text  # type: ignore[union-attr]
        assert (await call(c, "tts", session_id=sid, text="hello", confirmed=True))["status"] == "done"


async def test_errors_and_the_off_switch(svc: Service) -> None:
    async with Client(mcp_server.build_server(svc), raise_exceptions=True) as c:
        bad = await c.call_tool("session_info", {"session_id": "00000000-0000-0000-0000-000000000000"})
        assert bad.is_error and "NotFoundError" in bad.content[0].text  # type: ignore[union-attr]
        actions = svc.store.list_actions("x")
        assert actions == []
        await svc.update_runtime({"mcp_enabled": False})
        off = await c.call_tool("session_list", {})
        assert off.is_error and "switched off" in off.content[0].text  # type: ignore[union-attr]


def test_result_summaries() -> None:
    assert mcp_server._jsonable(Image(data=b"x", format="png")) == {"image": "png"}
    assert mcp_server._jsonable("x" * 3000).endswith("(3000 chars)")
    assert mcp_server._jsonable({"a": [1, "b"]}) == {"a": [1, "b"]}
    assert mcp_server._summary({"a": "y" * 1999}) == {"a": "y" * 1999}
    assert mcp_server._summary(["y" * 1900] * 20)["truncated"] is True
