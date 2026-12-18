"""Backlot board derivation + approval endpoints (router-only, no Service)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vicp.core.cost_tracker import CostTracker
from vicp.core.decision_log import Decision, DecisionLog
from vicp.core.events import EventLog
from vicp.core.pipelines import Checkpoint, CheckpointStore
from vicp.server.web.backlot import derive_board, router


def _client(roots: list[Path] | None = None) -> TestClient:
    from vicp.server.web import confine

    confine.configure(roots or [])  # the app normally does this from the import roots
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _build_library(tmp_path: Path) -> tuple[Path, Path]:
    """lib/demo project via the real writers; lib/broken with a corrupt checkpoint."""
    lib = tmp_path / "lib"
    proj = lib / "demo"
    proj.mkdir(parents=True)

    store = CheckpointStore(proj)
    store.save(Checkpoint(stage="research", status="completed", data={"topic": "x"}, cost_usd=0.25))
    store.save(Checkpoint(stage="script", status="awaiting_approval", human_gate=True, data={"lines": ["a"]}))
    store.save(
        Checkpoint(stage="render", status="completed", human_gate=True, approved=True, approved_by="bob", cost_usd=1.5)
    )
    approved = store.approve("research", by="alice")
    assert approved is not None and approved.status == "completed"  # completed stays completed

    DecisionLog(proj / "decisions.json").append(Decision(stage="script", choice="cutaway", confidence=0.9))

    tracker = CostTracker(log_path=proj / "cost_log.json")
    entry = tracker.estimate("gen", 0.3)
    assert tracker.reserve(entry, 0.3) is True
    tracker.reconcile(entry, 0.25)
    tracker.persist()

    EventLog(proj / "events.json").emit("stage_started", {"stage": "script"})

    (proj / "storyboard.json").write_text(
        json.dumps({"title": "Demo Film", "scenes": [{"title": "Opening"}, {"title": "Chase"}]}),
        encoding="utf-8",
    )
    (proj / "film.html").write_text(
        '<html><head><meta name="viewport" content="width=1920, height=1080"></head>'
        '<body><section><video id="a" src="a.mp4#t=0,2" at="0"></video>'
        '<img id="b" src="b.png" at="2"></section></body></html>',
        encoding="utf-8",
    )

    broken = lib / "broken"
    broken.mkdir()
    (broken / "script.json").write_text("{not json", encoding="utf-8")
    (broken / "film.html").write_text("<html></html>", encoding="utf-8")
    return lib, proj


def _project(board: dict, name: str) -> dict:
    matches = [p for p in board["projects"] if p["name"] == name]
    assert len(matches) == 1
    return matches[0]


def test_derive_board_groups_projects_and_stages(tmp_path: Path) -> None:
    lib, _proj = _build_library(tmp_path)
    board = derive_board(lib)
    assert board["generated_from"] == str(lib)
    assert board["library_count"] == 2  # archive/ inside demo is not a project
    assert [p["name"] for p in board["projects"]] == ["broken", "demo"]

    demo = _project(board, "demo")
    stages = {s["stage"]: s for s in demo["stages"]}
    assert stages["research"]["status"] == "completed"
    assert stages["research"]["approved_by"] == "alice"
    assert stages["research"]["data_keys"] == ["topic"]
    assert stages["research"]["updated_ts"] is not None
    assert stages["script"]["status"] == "awaiting_approval"
    assert stages["script"]["human_gate"] is True
    assert stages["script"]["data_keys"] == ["lines"]
    assert stages["render"]["status"] == "completed"
    assert stages["render"]["approved_by"] == "bob"

    assert demo["costs"]["spent_usd"] == pytest.approx(0.25)
    assert demo["costs"]["reserved_usd"] == pytest.approx(0.3)
    assert demo["costs"]["entries"] == 1
    assert demo["decisions"]["count"] == 1
    assert demo["decisions"]["recent"][0]["choice"] == "cutaway"
    assert demo["events"]["count"] == 1
    assert demo["events"]["latest_kind"] == "stage_started"
    assert demo["storyboard"]["scene_count"] == 2
    assert demo["storyboard"]["titles"] == ["Opening", "Chase"]
    assert demo["storyboard"]["title"] == "Demo Film"
    assert demo["film"]["clip_count"] == 2
    assert demo["film"]["track_count"] == 1

    timeline = demo["timeline_events"]
    assert [e["ts"] for e in timeline] == sorted(e["ts"] for e in timeline)
    assert any(e["stage"] == "script" and e["kind"] == "awaiting_approval" for e in timeline)
    assert any(e["kind"] == "stage_started" for e in timeline)
    assert demo["errors"] == []


def test_derive_board_corrupt_project_still_returns(tmp_path: Path) -> None:
    lib, _proj = _build_library(tmp_path)
    board = derive_board(lib)
    broken = _project(board, "broken")
    assert broken["stages"] == []
    assert any("script.json" in error for error in broken["errors"])
    assert broken["film"]["present"] is True


def test_derive_board_missing_root_never_raises(tmp_path: Path) -> None:
    board = derive_board(tmp_path / "nope")
    assert board["projects"] == []
    assert board["library_count"] == 0
    assert "error" in board


def test_derive_board_root_as_project_keeps_legacy_keys(tmp_path: Path) -> None:
    _lib, proj = _build_library(tmp_path)
    board = derive_board(proj)
    # Legacy single-project POST shape (asserted by tests/e2e/test_editors_backlot.py).
    assert board["has_film"] is True
    assert board["has_storyboard"] is True
    assert board["film_bytes"] > 0
    assert "film.html" in board["files"]
    assert board["root"] == str(proj)
    assert board["generated_from"] == str(proj)
    assert [p["name"] for p in board["projects"]] == ["demo"]


def test_board_root_confined_when_allowlist_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib, _proj = _build_library(tmp_path)
    monkeypatch.setenv("VICP_BACKLOT_ROOTS", str(lib))
    client = _client([tmp_path])
    assert client.get("/api/backlot/board", params={"root": str(lib)}).status_code == 200
    assert client.get("/api/backlot/board", params={"root": str(tmp_path)}).status_code == 403


def test_board_endpoints_get_post_and_missing_root(tmp_path: Path) -> None:
    lib, _proj = _build_library(tmp_path)
    client = _client([tmp_path])
    got = client.get("/api/backlot/board", params={"root": str(lib)})
    assert got.status_code == 200
    assert got.json()["library_count"] == 2

    posted = client.post("/api/backlot/board", json={"root": str(lib)})
    assert posted.status_code == 200
    assert posted.json()["library_count"] == 2

    assert client.get("/api/backlot/board", params={"root": str(tmp_path / "nope")}).status_code == 404
    assert client.post("/api/backlot/board", json={"root": str(tmp_path / "nope")}).status_code == 404


def test_approve_endpoint_awaiting_becomes_pending(tmp_path: Path) -> None:
    lib, proj = _build_library(tmp_path)
    client = _client([tmp_path])
    r = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "demo", "stage": "script", "by": "dashboard"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "pending"  # awaiting -> pending, ready to run
    assert body["approved_by"] == "dashboard"
    saved = CheckpointStore(proj).load("script")
    assert saved is not None
    assert saved.status == "pending"
    assert saved.approved_by == "dashboard"

    # Completed checkpoints stay completed (approval is consent, not a rerun).
    r2 = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "demo", "stage": "render", "by": "carol"},
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "completed"
    assert r2.json()["approved_by"] == "carol"


def test_approve_endpoint_rejects_traversal_and_unknowns(tmp_path: Path) -> None:
    lib, _proj = _build_library(tmp_path)
    client = _client([tmp_path])
    traversal = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "../x", "stage": "script", "by": "dashboard"},
    )
    assert traversal.status_code in (400, 404)

    bad_stage = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "demo", "stage": "../evil", "by": "dashboard"},
    )
    assert bad_stage.status_code in (400, 404)

    missing_project = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "nope", "stage": "script", "by": "dashboard"},
    )
    assert missing_project.status_code == 404

    missing_stage = client.post(
        "/api/backlot/approve",
        json={"root": str(lib), "project": "demo", "stage": "nope", "by": "dashboard"},
    )
    assert missing_stage.status_code == 404

    missing_root = client.post(
        "/api/backlot/approve",
        json={"root": str(tmp_path / "nope"), "project": "demo", "stage": "script", "by": "dashboard"},
    )
    assert missing_root.status_code == 404


def _lib_with(tmp_path: Path, name: str) -> tuple[Path, Path]:
    lib = tmp_path / "lib"
    proj = lib / name
    proj.mkdir(parents=True)
    return lib, proj


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def _write_json(path: Path, value: object) -> None:
    _write(path, json.dumps(value))


def test_derive_board_bool_numbers_wrappers_and_event_order(tmp_path: Path) -> None:
    lib, proj = _lib_with(tmp_path, "boolproj")
    _write(proj / "film.html", "<html></html>")
    _write_json(
        proj / "alpha.json",
        {
            "stage": "alpha",
            "status": "completed",
            "approved_at": True,
            "timestamp": True,
            "cost_usd": True,
            "data": {"k": 1},
            "decision_log": [
                {"choice": "embedded", "confidence": True, "timestamp": True},
                "junk",
            ],
        },
    )
    _write_json(
        proj / "decisions.json",
        {
            "decisions": [
                {"stage": "alpha", "choice": "kept", "confidence": 0.5, "timestamp": 200},
                "junk",
                {"stage": "beta", "choice": "old", "confidence": 0.1, "timestamp": 100.0},
            ]
        },
    )
    _write_json(
        proj / "costs.json",
        {
            "entries": [
                {"estimated": 1, "reserved": True, "actual": 2},
                "junk",
                {"estimated": 0.5, "reserved": 0.25, "actual": 0.5},
            ]
        },
    )
    _write_json(
        proj / "events.json",
        {
            "events": [
                {"timestamp": 300, "kind": "late", "payload": {"stage": "alpha"}},
                {"timestamp": 100.0, "kind": "early"},
                "junk",
                {"kind": "notime"},
                {"timestamp": True, "kind": "boolts"},
                {"timestamp": 300.0, "kind": "tie", "payload": {"other": 1}},
            ]
        },
    )

    demo = _project(derive_board(lib), "boolproj")
    stage = demo["stages"][0]
    # bool is not a number: every bool-valued numeric field degrades to None/0.
    assert stage["approved_at"] is None
    assert stage["timestamp"] is None
    assert stage["cost_usd"] == 0.0
    assert stage["decision_count"] == 2  # junk embedded item counted in the raw list length
    # Wrapper files parsed; the non-dict decisions/costs/events items are skipped
    # for the derived views but still counted in the raw file counts.
    assert demo["decisions"]["file_count"] == 3
    assert demo["decisions"]["checkpoint_count"] == 1
    assert demo["decisions"]["count"] == 4
    assert [d["choice"] for d in demo["decisions"]["recent"]] == ["embedded", "old", "kept"]
    assert demo["decisions"]["latest_ts"] == pytest.approx(200.0)
    assert demo["costs"]["entries"] == 3
    assert demo["costs"]["spent_usd"] == pytest.approx(2.5)
    assert demo["costs"]["reserved_usd"] == pytest.approx(0.25)
    assert demo["costs"]["estimated_usd"] == pytest.approx(1.5)
    # Out-of-order events: the earlier "early" event must not displace "late";
    # the equal-timestamp "tie" event (>=) becomes the latest.
    assert demo["events"]["count"] == 6
    assert demo["events"]["latest_ts"] == pytest.approx(300.0)
    assert demo["events"]["latest_kind"] == "tie"
    assert demo["errors"] == []


def test_derive_board_log_parse_errors_and_cost_summary_shapes(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()

    def make(name: str, files: dict[str, str]) -> Path:
        proj = lib / name
        proj.mkdir()
        _write(proj / "film.html", "<html></html>")
        for fname, content in files.items():
            _write(proj / fname, content)
        return proj

    make("corruptdec", {"decisions.json": "{bad"})
    make("wrongdec", {"decisions.json": json.dumps({"nope": []})})
    make("corruptcost", {"cost_log.json": "{bad"})
    make("wrongcost", {"costs.json": json.dumps("oops")})
    make("summarycost", {"cost.json": json.dumps({"estimated_usd": 1.5, "reserved_usd": 2.5, "spent_usd": 3.5})})
    make("altcost", {"cost_log.json": json.dumps({"estimated": 0.5, "reserved": 0.25, "actual": 0.75})})
    make("emptycost", {"costs.json": json.dumps({})})
    make("corruptevents", {"events.json": "{bad"})
    make("wrongevents", {"events.json": json.dumps({"nope": 1})})

    board = derive_board(lib)

    corruptdec = _project(board, "corruptdec")
    assert any("decisions decisions.json: invalid JSON" in e for e in corruptdec["errors"])
    assert corruptdec["decisions"]["count"] == 0
    wrongdec = _project(board, "wrongdec")
    assert any("decisions decisions.json: expected a JSON list" in e for e in wrongdec["errors"])

    corruptcost = _project(board, "corruptcost")
    assert any("costs cost_log.json: invalid JSON" in e for e in corruptcost["errors"])
    wrongcost = _project(board, "wrongcost")
    assert any("costs costs.json: expected a JSON list" in e for e in wrongcost["errors"])
    assert wrongcost["costs"]["spent_usd"] == 0.0

    summarycost = _project(board, "summarycost")
    assert summarycost["costs"]["spent_usd"] == pytest.approx(3.5)
    assert summarycost["costs"]["reserved_usd"] == pytest.approx(2.5)
    assert summarycost["costs"]["estimated_usd"] == pytest.approx(1.5)
    assert summarycost["costs"]["entries"] == 0
    assert summarycost["errors"] == []
    altcost = _project(board, "altcost")
    assert altcost["costs"]["spent_usd"] == pytest.approx(0.75)
    assert altcost["costs"]["reserved_usd"] == pytest.approx(0.25)
    assert altcost["costs"]["estimated_usd"] == pytest.approx(0.5)
    emptycost = _project(board, "emptycost")
    assert emptycost["costs"]["spent_usd"] == 0.0
    assert emptycost["errors"] == []

    corruptevents = _project(board, "corruptevents")
    assert any("events events.json: invalid JSON" in e for e in corruptevents["errors"])
    assert corruptevents["events"]["source"] == "events.json"
    assert corruptevents["events"]["count"] == 0
    wrongevents = _project(board, "wrongevents")
    assert any("events events.json: expected a JSON list" in e for e in wrongevents["errors"])


def test_derive_board_checkpoints_subdir_and_tolerant_checkpoint_shapes(tmp_path: Path) -> None:
    lib, proj = _lib_with(tmp_path, "shapes")
    # Root checkpoint wins the "alpha" stage name; the checkpoints/ copy is a duplicate.
    _write_json(proj / "aaa_dup.json", {"stage": "alpha", "status": "root-alpha", "data": {"root": 1}, "cost_usd": 2})
    _write_json(proj / "beta.checkpoint.json", {"status": "pending", "data": [1, 2], "decision_log": "junk"})
    _write_json(proj / "gamma.checkpoint.json", [1, 2])
    _write_json(proj / "other.json", {"foo": 1})  # non-checkpoint artifact: skipped silently
    _write_json(proj / "listroot.json", [9])  # non-dict root JSON: also skipped silently
    ck = proj / "checkpoints"
    ck.mkdir()
    _write_json(ck / "alpha.json", {"stage": "alpha", "status": "completed", "data": {"sub": 1}})
    _write_json(ck / "listcp.json", [3])
    _write_json(ck / "nostage.json", {"status": "running", "data": {}})
    _write_json(ck / "numstage.json", {"stage": 123, "status": "pending"})
    archive = proj / "archive"
    archive.mkdir()
    _write_json(archive / "archived.json", {"stage": "archivedstage", "status": "completed"})
    lib_archive = lib / "archive"
    lib_archive.mkdir()
    _write(lib_archive / "film.html", "<html></html>")  # a library-level archive/ is never a project

    board = derive_board(lib)
    assert [p["name"] for p in board["projects"]] == ["shapes"]
    shapes = _project(board, "shapes")
    stages = {s["stage"]: s for s in shapes["stages"]}
    assert stages["alpha"]["status"] == "root-alpha"
    assert "archivedstage" not in stages  # archive/ checkpoints are not collected
    assert stages["beta"]["data_keys"] == []  # non-dict data degrades to no keys
    assert stages["beta"]["data_key_count"] == 0
    assert stages["beta"]["decision_count"] == 0  # non-list decision_log degrades to empty
    assert stages["nostage"]["status"] == "running"  # stage name falls back to the file stem
    assert stages["numstage"]["status"] == "pending"  # non-str stage also falls back to the stem
    assert any("gamma.checkpoint.json: must be a JSON object" in e for e in shapes["errors"])
    assert any("listcp.json: must be a JSON object" in e for e in shapes["errors"])
    assert not any("other.json" in e for e in shapes["errors"])
    assert not any("listroot.json" in e for e in shapes["errors"])
    assert shapes["film"]["present"] is False  # no film.html in this project
    assert shapes["costs"]["spent_usd"] == pytest.approx(2.0)  # checkpoint cost fallback


def test_derive_board_discovers_projects_by_unknown_json_markers(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()

    def make(name: str, files: dict[str, str]) -> Path:
        proj = lib / name
        proj.mkdir()
        for fname, content in files.items():
            _write(proj / fname, content)
        return proj

    make("bystage", {"mystery.json": json.dumps({"stage": "x", "status": "pending"})})
    make("bysuffix", {"solo.checkpoint.json": json.dumps({"status": "pending"})})
    make("bycorrupt", {"broken.json": "{oops"})
    # versions.json sorts before zzstage.json, so the probe must skip the known
    # non-checkpoint file before reaching the stage-bearing one.
    make(
        "knownskip", {"versions.json": json.dumps({"stage": "ignored"}), "zzstage.json": json.dumps({"stage": "real"})}
    )
    make("bylog", {"decisions.json": "[]"})
    make("nonproject", {"plain.json": json.dumps({"hello": 1}), "versions.json": "{}"})
    ghost = lib / "ghostproj"
    (ghost / "ghost.json").mkdir(parents=True)  # a directory where a checkpoint file is expected
    make("bigproj", {"huge.json": '{"stage": "big", "pad": "' + "x" * ((1 << 20) + 1) + '"}'})

    board = derive_board(lib)
    assert [p["name"] for p in board["projects"]] == [
        "bigproj",
        "bycorrupt",
        "bylog",
        "bystage",
        "bysuffix",
        "ghostproj",
        "knownskip",
    ]
    assert [s["stage"] for s in _project(board, "bystage")["stages"]] == ["x"]
    assert [s["stage"] for s in _project(board, "bysuffix")["stages"]] == ["solo"]
    assert any("broken.json" in e and "invalid JSON" in e for e in _project(board, "bycorrupt")["errors"])
    assert [s["stage"] for s in _project(board, "knownskip")["stages"]] == ["real"]
    assert _project(board, "bylog")["decisions"]["source"] == "decisions.json"
    assert any("ghost.json" in e and "unreadable" in e for e in _project(board, "ghostproj")["errors"])
    bigproj = _project(board, "bigproj")
    assert bigproj["stages"] == []
    assert any("huge.json" in e and "exceeds" in e for e in bigproj["errors"])


def test_derive_board_storyboard_shapes(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()

    def make(name: str, content: str) -> None:
        proj = lib / name
        proj.mkdir()
        _write(proj / "storyboard.json", content)

    make(
        "barelist",
        json.dumps(["Intro", {"name": "Named"}, {"title": "", "id": "id7"}, {"foo": 1}, 42, "   "]),
    )
    make("shotsfallback", json.dumps({"title": "T2", "scenes": "nope", "shots": [{"title": "Shot1"}]}))
    make("nosections", json.dumps({"title": "Empty", "scenes": "nope", "clips": 42}))
    make("scalarboard", "42")
    make("corruptboard", "{bad")

    board = derive_board(lib)

    barelist = _project(board, "barelist")
    assert barelist["storyboard"]["scene_count"] == 6
    assert barelist["storyboard"]["titles"] == ["Intro", "Named", "id7", "Scene 4", "Scene 5", "Scene 6"]
    assert barelist["storyboard"]["title"] is None
    assert barelist["film"]["present"] is False

    shots = _project(board, "shotsfallback")
    assert shots["storyboard"]["title"] == "T2"
    assert shots["storyboard"]["scene_count"] == 1
    assert shots["storyboard"]["titles"] == ["Shot1"]
    assert shots["errors"] == []

    nosections = _project(board, "nosections")
    assert nosections["storyboard"]["present"] is True
    assert nosections["storyboard"]["scene_count"] == 0
    assert any("no scenes/shots list found" in e for e in nosections["errors"])

    scalar = _project(board, "scalarboard")
    assert scalar["storyboard"]["scene_count"] == 0
    assert any("no scenes/shots list found" in e for e in scalar["errors"])

    corrupt = _project(board, "corruptboard")
    assert corrupt["storyboard"]["present"] is True
    assert corrupt["storyboard"]["scene_count"] == 0
    assert any("storyboard.json" in e and "invalid JSON" in e for e in corrupt["errors"])


def test_derive_board_film_unreadable_and_parse_error(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    unreadable = lib / "unreadable"
    unreadable.mkdir()
    _write_json(unreadable / "stage.json", {"stage": "alpha"})
    _write(unreadable / "film.html", "<html></html>")
    parseerror = lib / "parseerror"
    parseerror.mkdir()
    _write(
        parseerror / "film.html",
        '<section><video id="a" src="a.mp4" at="0" overrides=\'[{"t": ["bad", 1]}]\'></video></section>',
    )

    (unreadable / "film.html").chmod(0o000)
    try:
        board = derive_board(lib)
    finally:
        (unreadable / "film.html").chmod(0o644)

    unread = _project(board, "unreadable")
    assert unread["film"]["present"] is True
    assert unread["film"]["clip_count"] is None
    assert unread["film"]["error"] is not None and unread["film"]["error"].startswith("unreadable")
    assert any("film.html" in e and "unreadable" in e for e in unread["errors"])

    bad = _project(board, "parseerror")
    assert bad["film"]["present"] is True
    assert bad["film"]["clip_count"] is None
    assert bad["film"]["error"] is not None and "could not convert" in bad["film"]["error"]
    assert any("film.html" in e for e in bad["errors"])


def test_derive_project_section_failures_are_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vicp.server.web import backlot

    lib, _proj = _build_library(tmp_path)

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("boom")

    with monkeypatch.context() as m:
        m.setattr(backlot, "_collect_stages", _boom)
        demo = _project(derive_board(lib), "demo")
        assert demo["stages"] == []
        assert any("checkpoints: boom" in e for e in demo["errors"])

    with monkeypatch.context() as m:
        m.setattr(backlot, "_decisions_section", _boom)
        demo = _project(derive_board(lib), "demo")
        assert demo["decisions"] == {
            "count": 0,
            "file_count": 0,
            "checkpoint_count": 0,
            "latest_ts": None,
            "recent": [],
            "source": None,
        }
        assert any("decisions: boom" in e for e in demo["errors"])

    with monkeypatch.context() as m:
        m.setattr(backlot, "_costs_section", _boom)
        demo = _project(derive_board(lib), "demo")
        # Fallback costs keep the checkpoint total (0.25 + 1.5) already collected.
        assert demo["costs"]["spent_usd"] == pytest.approx(1.75)
        assert demo["costs"]["reserved_usd"] == 0.0
        assert demo["costs"]["source"] is None
        assert any("costs: boom" in e for e in demo["errors"])

    with monkeypatch.context() as m:
        m.setattr(backlot, "_events_section", _boom)
        demo = _project(derive_board(lib), "demo")
        assert demo["events"] == {"count": 0, "latest_ts": None, "latest_kind": None, "source": None}
        assert any("events: boom" in e for e in demo["errors"])

    with monkeypatch.context() as m:
        m.setattr(backlot, "_storyboard_section", _boom)
        demo = _project(derive_board(lib), "demo")
        assert demo["storyboard"] == {"present": False, "scene_count": 0, "titles": [], "title": None}
        assert any("storyboard: boom" in e for e in demo["errors"])

    with monkeypatch.context() as m:
        m.setattr(backlot, "_film_section", _boom)
        demo = _project(derive_board(lib), "demo")
        assert demo["film"]["present"] is False
        assert demo["film"]["error"] == "boom"
        assert any("film: boom" in e for e in demo["errors"])


def test_derive_board_checkpoint_mtime_failure_skips_mtime_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    lib, proj = _lib_with(tmp_path, "mtproj")
    _write(proj / "film.html", "<html></html>")
    _write_json(proj / "alpha.json", {"stage": "alpha", "status": "completed", "approved_at": 123.0, "data": {}})
    target = proj / "alpha.json"
    original_stat = Path.stat

    def flaky_stat(self: Path, *args: object, **kwargs: object) -> object:
        if self == target and inspect.stack()[1].function == "_mtime":
            raise OSError("stat boom")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    demo = _project(derive_board(lib), "mtproj")
    stage = demo["stages"][0]
    assert stage["updated_ts"] is None
    # No mtime-derived entry; the approved_at entry is still recorded.
    assert [e for e in demo["timeline_events"] if e["stage"] == "alpha"] == [
        {"ts": 123.0, "stage": "alpha", "kind": "approved"}
    ]


def test_derive_board_iterdir_failures_are_tolerated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    root = tmp_path / "proj"
    root.mkdir()
    _write(root / "film.html", "<html></html>")
    _write_json(root / "alpha.json", {"stage": "alpha", "status": "pending"})
    original_iterdir = Path.iterdir

    def flaky_iterdir(self: Path) -> object:
        if self == root and inspect.stack()[1].function in {"_derive_project", "derive_board"}:
            raise OSError("iterdir boom")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", flaky_iterdir)
    board = derive_board(root)
    entry = _project(board, root.name)
    assert entry["files"] == []
    assert any("files: iterdir boom" in e for e in entry["errors"])
    assert [s["stage"] for s in entry["stages"]] == ["alpha"]
    assert board["files"] == []
    assert any("root: iterdir boom" in e for e in board["errors"])


def test_derive_board_glob_failure_hides_only_that_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    lib, proj = _lib_with(tmp_path, "globproj")
    _write_json(proj / "mystery.json", {"stage": "x"})
    other = lib / "other"
    other.mkdir()
    _write(other / "film.html", "<html></html>")
    original_glob = Path.glob

    def flaky_glob(self: Path, *args: object, **kwargs: object) -> object:
        pattern = args[0] if args else kwargs.get("pattern", "")
        if self == proj and pattern == "*.json" and inspect.stack()[1].function == "_looks_like_project":
            raise OSError("glob boom")
        return original_glob(self, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", flaky_glob)
    board = derive_board(lib)
    assert [p["name"] for p in board["projects"]] == ["other"]


def test_derive_board_child_is_dir_failure_skips_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    lib = tmp_path / "lib"
    bad = lib / "badchild"
    bad.mkdir(parents=True)
    _write(bad / "film.html", "<html></html>")
    good = lib / "goodchild"
    good.mkdir()
    _write(good / "film.html", "<html></html>")
    original_is_dir = Path.is_dir

    def flaky_is_dir(self: Path, *args: object, **kwargs: object) -> bool:
        if self == bad and inspect.stack()[1].function == "derive_board":
            raise OSError("is_dir boom")
        return original_is_dir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_dir", flaky_is_dir)
    board = derive_board(lib)
    assert [p["name"] for p in board["projects"]] == ["goodchild"]


def test_derive_board_root_film_stat_failure_falls_back_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    root = tmp_path / "proj"
    root.mkdir()
    _write(root / "film.html", "<html></html>")
    _write_json(root / "alpha.json", {"stage": "alpha", "status": "pending"})
    film = root / "film.html"
    original_stat = Path.stat

    def flaky_stat(self: Path, *args: object, **kwargs: object) -> object:
        if self == film and inspect.stack()[1].function == "derive_board":
            raise OSError("stat boom")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    board = derive_board(root)
    assert board["film_bytes"] == 0
    assert board["has_film"] is True
    assert [p["name"] for p in board["projects"]] == ["proj"]


def test_approve_endpoint_root_as_project_shapes(tmp_path: Path) -> None:
    _lib, proj = _build_library(tmp_path)
    client = _client([tmp_path])

    # Root-as-project: the bare project name equals root's own name (no separators).
    r = client.post(
        "/api/backlot/approve",
        json={"root": str(proj), "project": "demo", "stage": "script", "by": "dashboard"},
    )
    assert r.status_code == 200
    assert r.json()["project"] == "demo"
    assert r.json()["status"] == "pending"

    # The candidate resolves to the root itself via "..": also the root-as-project shape.
    r2 = client.post(
        "/api/backlot/approve",
        json={"root": str(proj), "project": "../demo", "stage": "research", "by": "carol"},
    )
    assert r2.status_code == 200
    assert r2.json()["project"] == "demo"
    assert r2.json()["approved_by"] == "carol"
