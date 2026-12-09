"""Agent skills surfacing (OpenMontage #25): provider-scoped Layer 3 skill registry.

The provider selector picks a provider; this registry surfaces the external
"agent skills" that provider's agent can read (Layer 3 knowledge), optionally
narrowed to a capability the provider serves. A skill may declare the other
skills of the same provider it ``requires``; :func:`resolve_requirements`
orders them so dependencies load first.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from vicp.core.provider_contracts import get_contract

#: Identity of one registered skill: ``(provider, name)``.
SkillKey = tuple[str, str]


@dataclass
class AgentSkill:
    """One external skill a provider's agent can read.

    Attributes:
        name: Skill name, unique within its provider.
        provider: Provider the skill belongs to.
        description: Human-readable summary.
        path: Location of the skill document.
        requires: Names of other skills of the same provider that must load first.
    """

    name: str
    provider: str
    description: str
    path: str
    requires: list[str] = field(default_factory=list)


_SKILLS: dict[SkillKey, AgentSkill] = {}


def register_skill(
    name: str,
    provider: str,
    description: str,
    path: str,
    requires: list[str] | None = None,
) -> AgentSkill:
    """Register (or replace) one provider skill and return it.

    ``requires`` names other skills of the same provider that must load first;
    malformed entries are skipped rather than raising.
    """
    skill = AgentSkill(
        name=name,
        provider=provider,
        description=description,
        path=path,
        requires=_clean_requires(requires),
    )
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


def _sort_key(key: SkillKey) -> tuple[str, str]:
    """Deterministic tie-break: skill name first, then provider."""
    return (key[1], key[0])


def _clean_requires(requires: object) -> list[str]:
    """Dependency names from ``requires``; malformed entries are skipped, never raised."""
    if not isinstance(requires, (list, tuple)):
        return []
    cleaned: list[str] = []
    for entry in requires:
        if isinstance(entry, str) and entry.strip() and entry not in cleaned:
            cleaned.append(entry)
    return cleaned


def _valid_skills(skills: object) -> dict[SkillKey, AgentSkill]:
    """Well-formed skills of a manifest, keyed by ``(provider, name)``.

    Malformed entries are skipped instead of raising: a non-mapping manifest, a
    key that is not a two-tuple of non-empty strings, a value that is not an
    :class:`AgentSkill`, or a key that disagrees with the skill's own
    provider/name.
    """
    if not isinstance(skills, dict):
        return {}
    valid: dict[SkillKey, AgentSkill] = {}
    for key, skill in skills.items():
        if not isinstance(skill, AgentSkill):
            continue
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        provider, name = key[0], key[1]
        if not isinstance(provider, str) or not isinstance(name, str):
            continue
        if not provider or not name or (skill.provider, skill.name) != (provider, name):
            continue
        valid[(provider, name)] = skill
    return valid


def _strongly_connected(nodes: list[SkillKey], adjacency: dict[SkillKey, set[SkillKey]]) -> list[list[SkillKey]]:
    """Strongly connected components of the subgraph (iterative Tarjan).

    ``nodes`` and the returned components are deterministically ordered; the
    explicit work stack keeps very long dependency chains off the recursion
    limit.
    """
    index: dict[SkillKey, int] = {}
    low: dict[SkillKey, int] = {}
    on_stack: set[SkillKey] = set()
    stack: list[SkillKey] = []
    components: list[list[SkillKey]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work: list[tuple[SkillKey, Iterator[SkillKey]]] = [
            (root, iter(sorted(adjacency[root], key=_sort_key))),
        ]
        while work:
            node, neighbours = work[-1]
            descended = False
            for neighbour in neighbours:
                if neighbour not in index:
                    index[neighbour] = low[neighbour] = counter
                    counter += 1
                    stack.append(neighbour)
                    on_stack.add(neighbour)
                    work.append((neighbour, iter(sorted(adjacency[neighbour], key=_sort_key))))
                    descended = True
                    break
                if neighbour in on_stack:
                    low[node] = min(low[node], index[neighbour])
            if descended:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[SkillKey] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component, key=_sort_key))
    return components


def resolve_requirements(
    skills: dict[SkillKey, AgentSkill] | None = None,
) -> tuple[list[AgentSkill], list[str]]:
    """Order skills so every ``requires`` dependency loads first.

    ``skills`` defaults to the global registry. A dependency names another
    skill of the same provider. The order is deterministic (ties break by
    skill name, then provider) and computed iteratively, so long dependency
    chains cannot hit the recursion limit.

    Returns ``(ordered_skills, errors)``. Errors name missing dependencies and
    every dependency cycle by its members. Skills in a cycle, and anything that
    depends on one, are still returned - appended after the acyclic ones in
    deterministic order - so no skill is silently dropped. Malformed manifest
    entries are skipped, never raised.
    """
    registry = _valid_skills(_SKILLS if skills is None else skills)
    errors: list[str] = []

    dependencies: dict[SkillKey, set[SkillKey]] = {key: set() for key in registry}
    for key in sorted(registry, key=_sort_key):
        for required in sorted(_clean_requires(registry[key].requires)):
            dependency = (key[0], required)
            if dependency not in registry:
                errors.append(f"missing dependency: {key[0]}/{key[1]} requires {required}")
                continue
            dependencies[key].add(dependency)

    dependents: dict[SkillKey, set[SkillKey]] = {key: set() for key in registry}
    indegree: dict[SkillKey, int] = dict.fromkeys(registry, 0)
    for key, requirements in dependencies.items():
        for dependency in requirements:
            dependents[dependency].add(key)
            indegree[key] += 1

    ready: list[tuple[str, str, SkillKey]] = [(*_sort_key(key), key) for key in registry if indegree[key] == 0]
    heapq.heapify(ready)
    ordered: list[SkillKey] = []
    while ready:
        _, _, key = heapq.heappop(ready)
        ordered.append(key)
        for dependent in dependents[key]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(ready, (*_sort_key(dependent), dependent))

    remaining = sorted((key for key in registry if indegree[key] > 0), key=_sort_key)
    if remaining:
        remaining_set = set(remaining)
        adjacency = {
            key: {dependency for dependency in dependencies[key] if dependency in remaining_set} for key in remaining
        }
        for component in _strongly_connected(remaining, adjacency):
            if len(component) > 1 or component[0] in adjacency[component[0]]:
                members = ", ".join(f"{key[0]}/{key[1]}" for key in component)
                errors.append(f"dependency cycle: {members}")
        ordered.extend(remaining)

    return [registry[key] for key in ordered], errors


def load_order(provider: str) -> list[str]:
    """Skill names of ``provider`` in dependency load order (dependencies first)."""
    provider_skills = {key: skill for key, skill in _SKILLS.items() if key[0] == provider}
    ordered, _ = resolve_requirements(provider_skills)
    return [skill.name for skill in ordered]


def to_dict(skill: AgentSkill) -> dict[str, Any]:
    """JSON-ready view of one skill."""
    return asdict(skill)
