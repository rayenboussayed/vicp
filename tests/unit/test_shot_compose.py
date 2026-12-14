"""Shot-recipe composition: duration parsing and staged multi-layer timelines."""

from __future__ import annotations

import pytest

from vicp.core.shot_compose import _is_high_energy, compose_shot, parse_duration_frames
from vicp.core.shot_recipes import ShotRecipe, get


def _recipe(**overrides: str) -> ShotRecipe:
    base = {
        "id": "demo-shot",
        "category": "camera",
        "one_liner": "a demo",
        "duration": "3s",
        "energy": "中",
        "tags": "",
    }
    base.update(overrides)
    return ShotRecipe(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        ("7.5s (225f@30fps)", 225),  # seconds win over the frame hint
        ("动作 6-11f", 60),  # no seconds: largest frame value, clamped to the floor
        ("", 150),  # default
        ("0.5s", 60),  # clamped to the floor
        ("1000s", 600),  # clamped to the ceiling
    ],
)
def test_parse_duration_frames(duration: str, expected: int) -> None:
    assert parse_duration_frames(duration) == expected


def test_is_high_energy() -> None:
    assert _is_high_energy("高") is True
    assert _is_high_energy("峰值\uff08全片最高点\uff09") is True  # the peak label is high energy too
    assert _is_high_energy("中") is False
    # The parenthetical explanation does not count: a calm card can mention 高.
    assert _is_high_energy("中\uff08偶有高能动作\uff09") is False


def test_compose_shot_stages_layers() -> None:
    timeline = compose_shot(_recipe(duration="4s"))
    assert timeline.duration_f == 120
    assert [layer.id for layer in timeline.layers] == ["bg", "accent", "frame", "title", "subtitle"]
    by_id = {layer.id: layer for layer in timeline.layers}
    title_anim = by_id["title"].animation
    assert title_anim is not None and title_anim.group  # composed, not a single kind
    assert [child.kind for child in title_anim.group] == ["fade_in", "focus_on"]
    assert title_anim.lag == pytest.approx(0.3)
    assert by_id["title"].enter is not None and by_id["title"].enter.type == "fade"
    assert by_id["subtitle"].start_f > 0
    assert by_id["bg"].source.kind == "color"


def test_compose_shot_high_energy_uses_write() -> None:
    timeline = compose_shot(_recipe(energy="高", duration="5s"))
    title = next(layer for layer in timeline.layers if layer.id == "title")
    assert title.animation is not None
    assert [child.kind for child in title.animation.group] == ["write", "focus_on"]
    assert title.enter is not None and title.enter.type == "pop"


def test_title_animation_follows_recipe_idiom() -> None:
    from vicp.core.shot_compose import title_animation
    from vicp.core.shot_recipes import ShotRecipe

    def recipe(one_liner: str, energy: str = "中") -> ShotRecipe:
        return ShotRecipe(id="x", category="typography", one_liner=one_liner, duration="1s", energy=energy, tags="")

    assert title_animation(recipe("打字机敲命令")).kind == "write"
    assert title_animation(recipe("屏幕故障闪烁")).kind == "wiggle"
    assert title_animation(recipe("相机旋转")).kind == "rotate"
    zoom = title_animation(recipe("急推到特写"))
    assert zoom.kind == "scale_in_place" and zoom.target_scale == pytest.approx(1.15)
    # No idiom in the prose: the energy decides.
    assert title_animation(recipe("安静地出现")).kind == "fade_in"
    assert title_animation(recipe("快速出现", energy="高")).kind == "write"
    # Each call returns its own copy (the catalogue templates are shared).
    assert title_animation(recipe("打字")) is not title_animation(recipe("打字"))


def test_category_prop_motion_follows_energy() -> None:
    from vicp.core.shot_compose import _category_layers

    fast = _category_layers("effects", 200, "#ff0000", True)[0].animation
    calm = _category_layers("effects", 200, "#ff0000", False)[0].animation
    assert fast is not None and calm is not None
    assert fast.end_f == 24 and calm.end_f == 48  # punchy props are snappier
    assert _category_layers("unknown-category", 200, "#ff0000", True) == []


def test_compose_shot_deterministic_and_default_palette() -> None:
    recipe = _recipe(category="unknown-category")
    first, second = compose_shot(recipe), compose_shot(recipe)
    assert first.model_dump() == second.model_dump()
    assert first.background == "#101018"


def test_compose_shot_real_recipe() -> None:
    recipe = get("crash-zoom-punch")
    assert recipe is not None
    timeline = compose_shot(recipe)
    assert len(timeline.layers) == 5  # camera adds its frame prop
    assert 60 <= timeline.duration_f <= 600


@pytest.mark.parametrize(
    ("category", "extra_id", "animation"),
    [
        ("data", "meter", "grow_from_edge"),
        ("effects", "burst", "flash"),
        ("ui-entrance", "card", "grow_from_center"),
        ("camera", "frame", "move_along_path"),
        ("typography", "kicker", "wiggle"),
    ],
)
def test_compose_shot_category_variants(category: str, extra_id: str, animation: str) -> None:
    timeline = compose_shot(_recipe(category=category, duration="4s"))
    ids = [layer.id for layer in timeline.layers]
    assert ids[:2] == ["bg", "accent"] and extra_id in ids and ids.index(extra_id) < ids.index("title")
    extra = next(layer for layer in timeline.layers if layer.id == extra_id)
    assert extra.animation is not None and extra.animation.kind == animation


def test_compose_shot_unknown_category_has_no_extras() -> None:
    timeline = compose_shot(_recipe(category="unknown-category"))
    assert [layer.id for layer in timeline.layers] == ["bg", "accent", "title", "subtitle"]
