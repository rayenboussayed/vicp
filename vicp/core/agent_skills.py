"""Agent skills surfacing (OpenMontage #25): provider-scoped Layer 3 skill registry.

The provider selector picks a provider; this registry surfaces the external
"agent skills" that provider's agent can read (Layer 3 knowledge), optionally
narrowed to a capability the provider serves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from vicp.core.provider_contracts import get_contract


@dataclass
class AgentSkill:
    """One external skill a provider's agent can read."""

    name: str
    provider: str
    description: str
    path: str


_SKILLS: dict[tuple[str, str], AgentSkill] = {}


def register_skill(name: str, provider: str, description: str, path: str) -> AgentSkill:
    """Register (or replace) one provider skill and return it."""
    skill = AgentSkill(name=name, provider=provider, description=description, path=path)
    _SKILLS[(provider, name)] = skill
    return skill


def skills_for_provider(provider: str) -> list[AgentSkill]:
    """Every registered skill of ``provider``, sorted by skill name."""
    return sorted((s for s in _SKILLS.values() if s.provider == provider), key=lambda s: s.name)


def skills_for_capability(capability: str, provider: str) -> list[AgentSkill]:
    """Skills of ``provider`` that serve ``capability``.

    A provider serves a capability when its provider contract declares it
    (``video_gen``, ``tts`` ...); a skill also serves a capability when the
    skill itself is named after it.
    """
    contract = get_contract(provider)
    provider_serves = contract is not None and capability in contract.capabilities
    return [s for s in skills_for_provider(provider) if provider_serves or s.name == capability]


def list_all() -> list[AgentSkill]:
    """Every registered skill, sorted by provider then name."""
    return sorted(_SKILLS.values(), key=lambda s: (s.provider, s.name))


def to_dict(skill: AgentSkill) -> dict[str, Any]:
    """JSON-ready view of one skill."""
    return asdict(skill)
