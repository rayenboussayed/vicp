"""Timeline schema rules and the catalog."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import vicp.core.catalog as catalog
from vicp.core.schemas import Timeline

LAYER = {"id": "a", "start_f": 0, "end_f": 5, "source": {"kind": "color", "color": "#000000"}}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"width": 101}, "must be even"),
        ({"layers": [LAYER, LAYER]}, "unique"),
        ({"layers": [{**LAYER, "end_f": 0}]}, "greater than 0"),
        ({"layers": [{**LAYER, "start_f": 5}]}, "end_f must be greater than start_f"),
        ({"layers": [{**LAYER, "source": {"kind": "color", "color": "red"}}]}, "pattern"),
        ({"layers": [{**LAYER, "source": {"kind": "hologram"}}]}, "does not match any of the expected tags"),
    ],
)
def test_invalid_timelines_are_rejected(patch: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Timeline.model_validate({"duration_f": 10, **patch})


def test_keyframes_are_sorted_and_duration() -> None:
    tl = Timeline.model_validate(
        {"duration_f": 60, "fps": 30, "layers": [{**LAYER, "keyframes": [{"f": 4, "x": 1}, {"f": 1, "x": 0}]}]}
    )
    assert [k.f for k in tl.layers[0].keyframes] == [1, 4] and tl.duration_s == 2.0


def test_catalog_sections_and_checks() -> None:
    everything = catalog.catalog()
    assert set(everything) == {
        "effects",
        "audio_effects",
        "sfx",
        "transitions",
        "motions",
        "idles",
        "mobject_animations",
        "eases",
        "sources",
        "function_kinds",
        "style",
        "ease_specs",
        "camera",
    }
    assert catalog.catalog("eases") == {"eases": everything["eases"]}
    tl = Timeline.model_validate(
        {
            "duration_f": 10,
            "audio": [{"asset": "a.wav", "effects": [{"name": "gain"}]}],
            "layers": [{**LAYER, "effects": [{"name": "blur"}]}],
        }
    )
    catalog.check_timeline(tl)
    bad = Timeline.model_validate({"duration_f": 10, "audio": [{"asset": "a.wav", "effects": [{"name": "nope"}]}]})
    with pytest.raises(ValueError, match="unknown audio effect"):
        catalog.check_timeline(bad)
    assert catalog.asset_refs(tl) == {"a.wav"} and catalog.font_refs(tl) == set()
