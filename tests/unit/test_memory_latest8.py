"""Memory/leak tests for further modules no other ``test_memory*.py`` covers.

Same style as ``test_memory_latest7.py``: a warm-up call so module imports and
shared caches are not counted as growth, then ``tracemalloc`` over a repeated
loop, plus a weakref where retention is the risk. Bounds are deliberately
generous (whole mebibytes, never absolute allocation counts) - these tests
catch leaks and unbounded growth, they do not measure exact allocations.

Every API was grepped across all ``test_memory*.py`` (and the older
``test_phase3_memory.py`` / ``test_server_memory.py``) first. Of the suggested
APIs, ``job_events.since`` is already exercised by ``test_memory_latest7.py``,
``canvas_editor``'s board validation by the same file (``board_to_timeline`` /
``validate_board_timeline``), ``color_scopes.wheel_to_rgb_offset`` belongs to a
module ``test_memory_last.py`` covers (``curve_lut``), ``agent_skills
.register_skill`` to ``test_memory_latest6.py``, ``playback.to_dict`` to
``test_memory_remaining.py``, ``overrides.read_store`` to
``test_memory_latest2.py`` and ``plugin_runtime.find_connector`` to
``test_memory_final2.py`` - all modules another memory test already covers, so
they are left out. What remains here is uncovered: ``actions``,
``media.registry``, ``pipelines.checkpoint``, ``cost_tracker``,
``local_ai_store``, ``character``, ``providers.adapters`` and
``image_metrics``.
"""

from __future__ import annotations

import gc
import tracemalloc
import weakref
from pathlib import Path

from pydantic import BaseModel

MIB = 1024 * 1024


class _RegistryParams(BaseModel):
    size: int = 4
    label: str = "x"


def _registry_effect(p: _RegistryParams) -> int:
    return p.size


def test_action_registry_invoke_does_not_grow_memory() -> None:
    from vicp.core.actions import ActionDescriptor, ActionRegistry

    class Result:
        pass

    def handler(arguments: dict[str, object]) -> Result:
        return Result()

    registry = ActionRegistry()
    for step in range(5):
        registry.register(
            ActionDescriptor(
                name=f"act{step}",
                summary="demo action",
                input_schema={"properties": {"n": {"type": "integer"}}, "required": ["n"]},
                effects=frozenset({"read"}),
                handler=handler,
            )
        )
    assert isinstance(registry.invoke("act0", {"n": 0}), Result)  # warm-up

    probe = ActionDescriptor(name="probe", summary="probe", input_schema={}, effects=frozenset())
    descriptor_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        result = registry.invoke(f"act{index % 5}", {"n": index})
        assert isinstance(result, Result)
        assert registry.get(f"act{index % 5}") is not None
        assert len(registry.list()) == 5 and len(registry.list("read")) == 5
        assert registry.list("spend") == []
    _, peak = tracemalloc.get_traced_memory()
    del result
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert descriptor_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_media_registry_parse_does_not_grow_memory() -> None:
    from vicp.core.media.registry import Registry

    registry = Registry("effect")
    registry.register("numpy")(_registry_effect)
    entry, parsed = registry.parse("_registry_effect", {"size": 8})
    assert entry.name == "_registry_effect" and parsed.size == 8  # warm-up

    tracemalloc.start()
    for index in range(5000):
        entry, parsed = registry.parse("_registry_effect", {"size": index % 16, "label": f"x{index}"})
        assert entry.engine == "numpy" and parsed.size == index % 16
        assert isinstance(parsed, _RegistryParams)
        if index % 500 == 0:
            described = registry.describe()
            assert len(described) == 1 and described[0]["name"] == "_registry_effect"
    model_ref = weakref.ref(parsed)
    _, peak = tracemalloc.get_traced_memory()
    del parsed, entry, described
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert model_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_pipeline_checkpoint_store_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints")
    store.save(Checkpoint(stage="warm", status="running"))  # warm-up
    store.save(Checkpoint(stage="main", status="running", data={"i": 0}))

    probe = Checkpoint(stage="probe")
    checkpoint_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(2000):
        loaded = store.load("main")
        assert loaded is not None and loaded.stage == "main" and loaded.data == {"i": 0}
        assert store.load("absent") is None
        assert store.list_stages() == ["main", "warm"]
    # approve() archives the previous file on every save, so only a few real rounds.
    for index in range(10):
        approved = store.approve("main", by=f"user{index % 3}")
        assert approved is not None and approved.approved and approved.status == "completed"
    # Same-millisecond saves reuse an archive file name, so only the presence is stable.
    assert list((tmp_path / "checkpoints" / "archive").glob("*.json"))
    _, peak = tracemalloc.get_traced_memory()
    del loaded, approved
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert checkpoint_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_cost_tracker_does_not_grow_memory() -> None:
    from vicp.core.cost_tracker import CostEntry, CostTracker, ToolRequest, ToolStatus

    tracker = CostTracker(cap_usd=100.0, approval_threshold=0.5)
    assert tracker.request_tool("warm", 0.1).status is ToolStatus.APPROVED  # warm-up

    probe = ToolRequest(tool="probe", cost_usd=1.0)
    request_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        entry = CostEntry(action="render", estimated=0.01, reserved=0.0)
        assert tracker.reserve(entry, 0.01)
        tracker.reconcile(entry, 0.005)
        request = tracker.request_tool(f"tool{index % 5}", (index % 10) / 10.0, approved=index % 3 == 0)
        assert request.tool == f"tool{index % 5}"
        assert tracker.needs_approval(0.5) and not tracker.needs_approval(0.1)
        assert tracker.reserve_holdback_usd() == 10.0 and tracker.effective_budget_usd() == 90.0
    assert abs(tracker.total_spent() - 10.0) < 1e-6
    assert not tracker.over_cap()
    _, peak = tracemalloc.get_traced_memory()
    del entry, request
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert request_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_local_ai_store_does_not_grow_memory(tmp_path: Path) -> None:
    from vicp.core.local_ai import LocalAI
    from vicp.core.local_ai_store import LocalAIStore

    store = LocalAIStore(tmp_path / "overrides.json")
    store.set("cap0", "model-warm")
    assert store.read() == {"cap0": "model-warm"}  # warm-up

    probe = LocalAI(overrides={"probe": "model"}, tier="weak")
    client_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        store.set(f"cap{index % 5}", f"model-{index}")
        data = store.read()
        assert data[f"cap{index % 5}"] == f"model-{index}"
        if index % 100 == 99:
            store.clear(f"cap{index % 5}")
            assert f"cap{index % 5}" not in store.read()
    built = store.build(tier="weak")
    assert built.tier == "weak" and built.resolve("text_generation") is not None
    _, peak = tracemalloc.get_traced_memory()
    del data, built
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert client_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_character_bundle_does_not_grow_memory() -> None:
    from vicp.core.character import (
        Action,
        ActionTimeline,
        CharacterDesign,
        Pose,
        PoseLibrary,
        RigPart,
        RigPlan,
        build_character_bundle,
    )

    design = CharacterDesign(id="hero", name="Hero", palette=["#f00", "#0f0"])
    rig = RigPlan(character_id="hero", parts=[RigPart(name="root"), RigPart(name="arm", parent="root")])
    poses = PoseLibrary(character_id="hero", poses=[Pose(name="idle"), Pose(name="wave", expression="happy")])
    timeline = ActionTimeline(character_id="hero", actions=[Action(pose="idle", start_f=0, end_f=10)])
    assert build_character_bundle(design, rig, poses, timeline)["ok"] is True  # warm-up

    probe = CharacterDesign(id="probe", name="Probe")
    design_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for index in range(2000):
        moved = ActionTimeline(
            character_id="hero",
            actions=[Action(pose="idle", start_f=0, end_f=10 + index % 5), Action(pose="wave", start_f=20, end_f=30)],
        )
        bundle = build_character_bundle(design, rig, poses, moved)
        assert bundle["ok"] is True
        assert len(bundle["actions"]["actions"]) == 2
        assert poses.get("wave") is not None and poses.get("missing") is None
    _, peak = tracemalloc.get_traced_memory()
    del bundle, moved
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert design_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_provider_adapters_do_not_grow_memory() -> None:
    from vicp.core.providers.adapters import all_providers, providers_for
    from vicp.core.providers.selector import ProviderSpec

    assert all_providers() and providers_for("video_gen")  # warm-up

    probe = ProviderSpec(name="probe")
    spec_ref = weakref.ref(probe)
    del probe
    gc.collect()

    tracemalloc.start()
    for _ in range(5000):
        every = all_providers()
        video = providers_for("video_gen")
        stock = providers_for("stock")
        unknown = providers_for("no-such-capability")
        assert len(video) == sum(1 for p in every if "video_gen" in p.capabilities)
        assert len(stock) == sum(1 for p in every if "stock" in p.capabilities)
        assert unknown == []
    _, peak = tracemalloc.get_traced_memory()
    del every, video, stock, unknown
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert spec_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB


def test_image_metrics_does_not_grow_memory(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    from vicp.core.image_metrics import analyze_image

    pixels = np.zeros((32, 48, 3), np.uint8)
    pixels[:, :24] = (30, 60, 120)
    pixels[:, 24:] = (200, 180, 40)
    image_path = tmp_path / "probe.png"
    Image.fromarray(pixels).save(image_path)
    assert analyze_image(str(image_path)).width == 48  # warm-up

    tracemalloc.start()
    for _ in range(500):
        metrics = analyze_image(str(image_path))
        assert metrics.width == 48 and metrics.height == 32
        assert metrics.brightness > 0 and metrics.sharpness > 0
    metrics_ref = weakref.ref(metrics)
    _, peak = tracemalloc.get_traced_memory()
    del metrics
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert metrics_ref() is None
    assert peak < 10 * MIB
    assert current < 5 * MIB
