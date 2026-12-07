"""Procedural sound-design packs (OpenMontage/OpenFilm): cue libraries and cue planning.

A pack is a named, license-free set of abstract cues — whooshes, impacts, clicks, risers, ambience beds and
music — each with a nominal length and gain. ``cue_plan`` turns timed events into concrete cue assignments,
preferring the cue whose length best fits the gap until the next event; sound renderers lay those cues under
speech. Nothing here reads or writes audio: the packs are pure description.
"""

from __future__ import annotations

from dataclasses import dataclass

KINDS: tuple[str, ...] = ("whoosh", "impact", "click", "riser", "ambience", "music")


@dataclass(frozen=True)
class SoundCue:
    """One reusable sound cue.

    ``kind`` is a member of ``KINDS``, ``duration_s`` is the nominal cue length in seconds and ``gain_db`` is
    the recommended mix gain (negative: cues sit under dialogue).
    """

    name: str
    kind: str
    duration_s: float
    gain_db: float


PACKS: dict[str, list[SoundCue]] = {
    "minimal": [
        SoundCue("soft_whoosh", "whoosh", 0.22, -12.0),
        SoundCue("tick", "click", 0.04, -18.0),
        SoundCue("sub_impact", "impact", 0.45, -10.0),
        SoundCue("air_riser", "riser", 1.10, -15.0),
        SoundCue("room_tone", "ambience", 8.00, -30.0),
        SoundCue("sparse_pad", "music", 12.00, -24.0),
    ],
    "documentary": [
        SoundCue("paper_whoosh", "whoosh", 0.55, -12.0),
        SoundCue("soft_boom", "impact", 0.85, -8.0),
        SoundCue("hard_boom", "impact", 1.60, -6.0),
        SoundCue("page_click", "click", 0.06, -16.0),
        SoundCue("tension_riser", "riser", 2.40, -12.0),
        SoundCue("field_room", "ambience", 20.00, -28.0),
        SoundCue("string_bed", "music", 30.00, -20.0),
    ],
    "commercial": [
        SoundCue("snap_whoosh", "whoosh", 0.25, -8.0),
        SoundCue("swell_whoosh", "whoosh", 0.90, -10.0),
        SoundCue("punch_impact", "impact", 0.50, -4.0),
        SoundCue("ui_pop", "click", 0.05, -10.0),
        SoundCue("hype_riser", "riser", 1.80, -8.0),
        SoundCue("city_air", "ambience", 10.00, -32.0),
        SoundCue("upbeat_bed", "music", 15.00, -18.0),
    ],
    "playful": [
        SoundCue("cartoon_whoosh", "whoosh", 0.40, -10.0),
        SoundCue("boing", "impact", 0.70, -7.0),
        SoundCue("bubble_pop", "click", 0.07, -12.0),
        SoundCue("slide_whistle", "riser", 1.00, -11.0),
        SoundCue("park_air", "ambience", 12.00, -30.0),
        SoundCue("ukulele_bed", "music", 18.00, -20.0),
    ],
}


def get_pack(name: str) -> list[SoundCue] | None:
    """Return the cue list called ``name`` (shared, do not mutate), or ``None`` when it does not exist."""
    return PACKS.get(name)


def list_packs() -> list[str]:
    """Return every pack name in alphabetical order."""
    return sorted(PACKS)


def _as_float(value: object) -> float:
    """Read a numeric event field, treating anything else (including ``bool``) as time zero."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return 0.0


def cue_plan(pack: str, events: list[dict[str, object]]) -> list[dict[str, float | str]]:
    """Assign a cue from ``pack`` to every event, in timeline order.

    Events look like ``{"t": seconds, "kind": cue kind}``. The chosen cue has the same kind and its
    ``duration_s`` is nearest the gap to the next event, so a one-second hole gets the long whoosh and a tight
    cut the short one. The final event has no gap and takes the shortest cue of its kind. Events whose kind the
    pack does not carry are dropped; an unknown pack yields an empty plan.
    """
    cues = PACKS.get(pack)
    if not cues:
        return []
    by_kind: dict[str, list[SoundCue]] = {}
    for cue in cues:
        by_kind.setdefault(cue.kind, []).append(cue)
    timeline = sorted(
        ((_as_float(event.get("t", 0.0)), str(event.get("kind", ""))) for event in events),
        key=lambda event: event[0],
    )
    plan: list[dict[str, float | str]] = []
    for index, (t, kind) in enumerate(timeline):
        candidates = by_kind.get(kind)
        if not candidates:
            continue
        gap = timeline[index + 1][0] - t if index + 1 < len(timeline) else None
        if gap is None:
            cue = min(candidates, key=lambda c: c.duration_s)
        else:
            cue = min(candidates, key=lambda c: abs(c.duration_s - gap))
        plan.append({"t": round(t, 3), "name": cue.name, "gain_db": cue.gain_db})
    return plan


def total_duration(pack: str) -> float:
    """Summed cue length of a pack in seconds, or ``0.0`` when the pack does not exist."""
    cues = PACKS.get(pack)
    if not cues:
        return 0.0
    return round(sum(cue.duration_s for cue in cues), 3)
