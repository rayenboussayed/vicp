"""Declarative actions framework (OpenFilm #24, ``docs/remaining-gaps.md``).

An action is one callable operation described by an :class:`ActionDescriptor`: a name, a
one-line summary, a JSON-schema input, the effects it has on the outside world
(``read``/``write``/``spend``/``send``) and an optional handler. :class:`ActionRegistry`
stores descriptors, validates arguments before dispatch, and refuses ``spend``/``send``
actions that were not explicitly confirmed, using :mod:`vicp.core.per_action_approval`.

This module is pure Python - no MCP, web or database dependency. ``vicp.core.tool_registry``
does not list the MCP tool names, so the default :data:`ACTIONS` registry is empty and callers
register their own descriptors, or build them from ``ToolSpec`` objects with
:func:`from_tool_spec`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .per_action_approval import ApprovalThreshold, decide
from .tool_registry import ToolSpec

#: Every effect an action may declare. ``read`` inspects, ``write`` changes stored state,
#: ``spend`` costs money or credits, ``send`` pushes something to the outside world.
EFFECTS: frozenset[str] = frozenset({"read", "write", "spend", "send"})

#: Effects that require the caller's explicit confirmation before the handler runs.
CONFIRMATION_EFFECTS: frozenset[str] = frozenset({"spend", "send"})

# A spend/send action has no price known at dispatch time, so its cost is treated as
# unbounded: with a zero threshold, decide() then requires approval for it unless the
# caller passed confirmed=True.
_CONFIRMATION_THRESHOLD = ApprovalThreshold(threshold_usd=0.0, require_approval_above=True)
_UNBOUNDED_COST = float("inf")


@dataclass
class ActionDescriptor:
    """One declarative action.

    Attributes:
        name: Unique action name, e.g. ``"render_film"``.
        summary: One line the user or an agent reads to choose the action.
        input_schema: JSON schema for the arguments. :meth:`ActionRegistry.invoke` understands
            a documented subset: top-level ``properties``/``required`` and, per property,
            ``type`` (a JSON type name) and ``enum`` (allowed values).
        effects: What the action does outside its own return value; a subset of :data:`EFFECTS`.
            Any overlap with :data:`CONFIRMATION_EFFECTS` makes confirmation mandatory.
        handler: Callable receiving the validated arguments (minus ``confirmed``). ``None``
            marks a declarative action that only exists for discovery/approval.
    """

    name: str
    summary: str
    input_schema: dict[str, Any]
    effects: frozenset[str]
    handler: Callable[[dict[str, Any]], Any] | None = None


def validate_effects(effects: Iterable[str]) -> list[str]:
    """Return one error per effect not in :data:`EFFECTS`; an empty list means valid."""
    known = ", ".join(sorted(EFFECTS))
    return [f"unknown effect {effect!r}; expected one of: {known}" for effect in effects if effect not in EFFECTS]


def _matches_type(value: Any, json_type: str) -> bool:
    """Check one value against a JSON type name; keywords outside the subset are ignored."""
    if json_type == "boolean":
        return isinstance(value, bool)
    if json_type == "integer":
        # bool is an int subclass in Python but not an integer in JSON.
        return isinstance(value, int) and not isinstance(value, bool)
    if json_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if json_type == "string":
        return isinstance(value, str)
    if json_type == "array":
        return isinstance(value, list)
    if json_type == "object":
        return isinstance(value, dict)
    if json_type == "null":
        return value is None
    return True


def _validate_arguments(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> list[str]:
    """Validate arguments against the documented JSON-schema subset.

    Checks ``required`` presence at the top level and ``type``/``enum`` for each declared
    property. Arguments not declared in ``properties`` are allowed (``confirmed`` travels
    this way); unknown schema keywords are ignored.
    """
    errors: list[str] = []
    required = schema.get("required")
    if isinstance(required, list):
        errors.extend(f"missing required argument: {name}" for name in required if name not in arguments)
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return errors
    for name, subschema in properties.items():
        if name not in arguments or not isinstance(subschema, dict):
            continue
        value = arguments[name]
        expected = subschema.get("type")
        if isinstance(expected, str) and not _matches_type(value, expected):
            errors.append(f"argument {name!r} must be of type {expected}, got {type(value).__name__}")
            continue
        allowed = subschema.get("enum")
        if isinstance(allowed, list) and value not in allowed:
            errors.append(f"argument {name!r} must be one of {allowed!r}, got {value!r}")
    return errors


class ActionRegistry:
    """Name-indexed collection of :class:`ActionDescriptor` objects.

    Registration validates the declared effects; invocation validates the arguments and
    enforces confirmation. Handlers are called with a copy of the arguments, so the caller's
    dict is never mutated.
    """

    def __init__(self) -> None:
        self._actions: dict[str, ActionDescriptor] = {}

    def register(self, descriptor: ActionDescriptor) -> None:
        """Add or replace ``descriptor``; raises ValueError when it declares unknown effects."""
        errors = validate_effects(descriptor.effects)
        if errors:
            raise ValueError(f"cannot register action {descriptor.name!r}: {'; '.join(errors)}")
        self._actions[descriptor.name] = descriptor

    def get(self, name: str) -> ActionDescriptor | None:
        """The descriptor registered under ``name``, or None."""
        return self._actions.get(name)

    def list(self, effect: str | None = None) -> list[ActionDescriptor]:
        """All descriptors in registration order, or only those carrying ``effect``."""
        descriptors = list(self._actions.values())
        if effect is None:
            return descriptors
        return [d for d in descriptors if effect in d.effects]

    def invoke(self, name: str, arguments: dict[str, Any]) -> Any:
        """Validate ``arguments`` and run the action's handler.

        ``confirmed: True`` in ``arguments`` approves a ``spend``/``send`` action and is not
        forwarded to the handler.

        Raises:
            KeyError: No action is registered under ``name`` (the message lists the known ones).
            ValueError: ``arguments`` violate the descriptor's ``input_schema``.
            PermissionError: The action spends or sends and was not confirmed.
        """
        descriptor = self._actions.get(name)
        if descriptor is None:
            available = ", ".join(sorted(self._actions)) or "none"
            raise KeyError(f"unknown action {name!r}; available actions: {available}")
        errors = _validate_arguments(descriptor.input_schema, arguments)
        if errors:
            raise ValueError(f"invalid arguments for action {name!r}: {'; '.join(errors)}")
        call_arguments = dict(arguments)
        confirmed = call_arguments.pop("confirmed", False) is True
        if descriptor.effects & CONFIRMATION_EFFECTS:
            allowed, reason = decide(_UNBOUNDED_COST, _CONFIRMATION_THRESHOLD, approved=confirmed)
            if not allowed:
                raise PermissionError(f"action {name!r} requires confirmation: {reason}")
        if descriptor.handler is None:
            return None
        return descriptor.handler(call_arguments)


_SPEND_PREFIXES = ("generate", "tts", "music", "video", "image")
_SEND_PREFIXES = ("publish", "upload")
_WRITE_PREFIXES = ("render", "save", "create")


def _effects_for_name(name: str) -> frozenset[str]:
    """Effects for a tool name by leading prefix: spend, then send, then write, else read."""
    for prefixes, effect in ((_SPEND_PREFIXES, "spend"), (_SEND_PREFIXES, "send"), (_WRITE_PREFIXES, "write")):
        if name.startswith(prefixes):
            return frozenset({effect})
    return frozenset({"read"})


def from_tool_spec(spec: ToolSpec, handler: Callable[[dict[str, Any]], Any] | None = None) -> ActionDescriptor:
    """Adapt a :class:`~vicp.core.tool_registry.ToolSpec` to an :class:`ActionDescriptor`.

    Effects come from the tool name's leading prefix, checked in this order:

    * ``spend`` for names starting with ``generate``, ``tts``, ``music``, ``video`` or ``image``;
    * ``send`` for ``publish`` or ``upload``;
    * ``write`` for ``render``, ``save`` or ``create``;
    * ``read`` for everything else.

    ``ToolSpec`` carries no JSON schema, so the descriptor's ``input_schema`` is empty
    (any arguments are accepted); the summary lists the spec's capabilities.
    """
    capabilities = ", ".join(sorted(spec.capabilities)) or "none"
    return ActionDescriptor(
        name=spec.name,
        summary=f"Tool {spec.name!r} (capabilities: {capabilities})",
        input_schema={},
        effects=_effects_for_name(spec.name),
        handler=handler,
    )


def default_registry() -> ActionRegistry:
    """Return a fresh default registry.

    ``vicp.core.tool_registry`` does not list the MCP tool names, so it is empty; a caller
    that has tool specs registers them with :meth:`ActionRegistry.register` and
    :func:`from_tool_spec`.
    """
    return ActionRegistry()


#: Shared default registry (empty until a caller registers actions).
ACTIONS = default_registry()
