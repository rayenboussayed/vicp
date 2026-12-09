"""Actions framework (OpenFilm #24): effects, registration, schema validation, confirmation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from vicp.core.actions import (
    ACTIONS,
    CONFIRMATION_EFFECTS,
    EFFECTS,
    ActionDescriptor,
    ActionRegistry,
    default_registry,
    from_tool_spec,
    validate_effects,
)
from vicp.core.tool_registry import ToolSpec


def descriptor(
    name: str = "demo",
    effects: frozenset[str] = frozenset({"read"}),
    schema: dict[str, Any] | None = None,
    handler: Callable[[dict[str, Any]], Any] | None = None,
) -> ActionDescriptor:
    return ActionDescriptor(
        name=name,
        summary=f"{name} action",
        input_schema={} if schema is None else schema,
        effects=effects,
        handler=handler,
    )


# effects ---------------------------------------------------------------------------------------


def test_effects_constants_are_the_documented_set() -> None:
    assert set(EFFECTS) == {"read", "write", "spend", "send"}
    assert set(CONFIRMATION_EFFECTS) == {"spend", "send"}


def test_validate_effects_accepts_known_effects() -> None:
    assert validate_effects(["read", "write", "spend", "send"]) == []
    assert validate_effects([]) == []


def test_validate_effects_reports_unknown_effects() -> None:
    errors = validate_effects(["read", "delete", "charge"])
    assert len(errors) == 2
    assert "'delete'" in errors[0]
    assert "'charge'" in errors[1]


# registration, lookup and filtering -----------------------------------------------------------


def test_registry_register_get_and_filter() -> None:
    registry = ActionRegistry()
    read = descriptor("inspect_clip")
    spend = descriptor("generate_clip", effects=frozenset({"spend"}))
    send = descriptor("publish_clip", effects=frozenset({"send"}))
    for action in (read, spend, send):
        registry.register(action)
    assert registry.get("inspect_clip") is read
    assert registry.get("missing") is None
    assert registry.list() == [read, spend, send]
    assert registry.list("spend") == [spend]
    assert registry.list("send") == [send]
    assert registry.list("write") == []


def test_registry_register_replaces_same_name() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("a"))
    replacement = descriptor("a", effects=frozenset({"write"}))
    registry.register(replacement)
    assert registry.get("a") is replacement
    assert registry.list("read") == []


def test_registry_rejects_unknown_effects() -> None:
    with pytest.raises(ValueError, match="delete"):
        ActionRegistry().register(descriptor("bad", effects=frozenset({"read", "delete"})))


# invoke ----------------------------------------------------------------------------------------

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["fast", "slow"]},
        "count": {"type": "integer"},
        "ratio": {"type": "number"},
        "flag": {"type": "boolean"},
        "tags": {"type": "array"},
        "meta": {"type": "object"},
        "nothing": {"type": "null"},
        "when": {"type": "date"},
    },
    "required": ["mode"],
}


def test_invoke_runs_handler_with_arguments() -> None:
    seen: list[dict[str, Any]] = []

    def handler(arguments: dict[str, Any]) -> str:
        seen.append(arguments)
        return str(arguments["text"]).upper()

    registry = ActionRegistry()
    registry.register(
        descriptor(
            "echo",
            schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            handler=handler,
        )
    )
    assert registry.invoke("echo", {"text": "hi"}) == "HI"
    assert seen == [{"text": "hi"}]


def test_invoke_without_handler_returns_none() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("declarative"))
    assert registry.invoke("declarative", {}) is None


def test_invoke_rejects_missing_required_argument() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("config", schema=SCHEMA))
    with pytest.raises(ValueError, match="missing required argument: mode"):
        registry.invoke("config", {"count": 1})


def test_invoke_rejects_wrong_type() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("config", schema=SCHEMA))
    with pytest.raises(ValueError, match="must be of type integer"):
        registry.invoke("config", {"mode": "fast", "count": "three"})


def test_invoke_treats_bool_as_not_an_integer() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("config", schema=SCHEMA))
    with pytest.raises(ValueError, match="must be of type integer"):
        registry.invoke("config", {"mode": "fast", "count": True})


def test_invoke_rejects_enum_violation() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("config", schema=SCHEMA))
    with pytest.raises(ValueError, match="must be one of"):
        registry.invoke("config", {"mode": "medium"})


def test_invoke_accepts_every_supported_type() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("config", schema=SCHEMA))
    arguments = {
        "mode": "slow",
        "count": 2,
        "ratio": 0.5,
        "flag": True,
        "tags": ["a"],
        "meta": {"k": 1},
        "nothing": None,
        "when": "tomorrow",
    }
    assert registry.invoke("config", arguments) is None


def test_invoke_unknown_action_lists_available_names() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("alpha"))
    registry.register(descriptor("beta"))
    with pytest.raises(KeyError) as excinfo:
        registry.invoke("gamma", {})
    message = str(excinfo.value)
    assert "gamma" in message
    assert "alpha" in message
    assert "beta" in message


# confirmation for spend/send ------------------------------------------------------------------


def test_spend_action_requires_confirmation() -> None:
    calls: list[dict[str, Any]] = []
    registry = ActionRegistry()
    registry.register(descriptor("generate_clip", effects=frozenset({"spend"}), handler=calls.append))
    with pytest.raises(PermissionError, match="requires confirmation"):
        registry.invoke("generate_clip", {})
    assert calls == []
    assert registry.invoke("generate_clip", {"confirmed": True}) is None
    assert calls == [{}]


def test_send_action_requires_confirmation() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("publish_post", effects=frozenset({"send"})))
    with pytest.raises(PermissionError):
        registry.invoke("publish_post", {})
    assert registry.invoke("publish_post", {"confirmed": True}) is None


def test_confirmation_requires_the_boolean_true() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("publish_post", effects=frozenset({"send"})))
    with pytest.raises(PermissionError):
        registry.invoke("publish_post", {"confirmed": "yes"})


def test_read_and_write_actions_need_no_confirmation() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("inspect", handler=lambda args: "ok"))
    registry.register(descriptor("save", effects=frozenset({"write"}), handler=lambda args: "saved"))
    assert registry.invoke("inspect", {}) == "ok"
    assert registry.invoke("save", {}) == "saved"


def test_invoke_does_not_mutate_caller_arguments() -> None:
    registry = ActionRegistry()
    registry.register(descriptor("publish", effects=frozenset({"send"}), handler=lambda args: sorted(args)))
    arguments = {"confirmed": True, "target": "feed"}
    assert registry.invoke("publish", arguments) == ["target"]
    assert arguments == {"confirmed": True, "target": "feed"}


# from_tool_spec -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "effect"),
    [
        ("generate_clip", "spend"),
        ("tts_speech", "spend"),
        ("music_bed", "spend"),
        ("video_compose", "spend"),
        ("image_draw", "spend"),
        ("publish_post", "send"),
        ("upload_asset", "send"),
        ("render_film", "write"),
        ("save_project", "write"),
        ("create_scene", "write"),
        ("search_web", "read"),
        ("inspect_media", "read"),
    ],
)
def test_from_tool_spec_maps_name_prefix_to_effect(tool_name: str, effect: str) -> None:
    action = from_tool_spec(ToolSpec(name=tool_name))
    assert action.name == tool_name
    assert action.effects == frozenset({effect})


def test_from_tool_spec_checks_spend_before_write() -> None:
    assert from_tool_spec(ToolSpec(name="video_render")).effects == frozenset({"spend"})


def test_from_tool_spec_carries_capabilities_schema_and_handler() -> None:
    def handler(arguments: dict[str, Any]) -> dict[str, Any]:
        return arguments

    spec = ToolSpec(name="generate_clip", capabilities={"video_gen", "audio_gen"})
    action = from_tool_spec(spec, handler)
    assert action.summary == "Tool 'generate_clip' (capabilities: audio_gen, video_gen)"
    assert action.input_schema == {}
    assert action.handler is handler
    assert from_tool_spec(ToolSpec(name="plain")).summary == "Tool 'plain' (capabilities: none)"


# default registry -----------------------------------------------------------------------------


def test_default_registry_is_a_fresh_empty_registry() -> None:
    first = default_registry()
    second = default_registry()
    assert isinstance(first, ActionRegistry)
    assert first is not second
    assert first.list() == []


def test_actions_is_the_shared_empty_default_registry() -> None:
    assert isinstance(ACTIONS, ActionRegistry)
    assert ACTIONS.list() == []
