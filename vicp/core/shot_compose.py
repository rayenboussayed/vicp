"""Compose a shot recipe into a real multi-layer timeline.

Each recipe card (see :mod:`vicp.core.shot_recipes`) becomes a small staged
composition instead of a single title card:

* ``bg`` - full-frame colour backdrop (category palette),
* ``accent`` - a thin rule under the title with an ``indicate`` pulse,
* ``title`` - the recipe name, revealed with ``write`` (high energy) or
  ``fade_in`` (calm), plus a matching enter motion,
* ``subtitle`` - the recipe's one-liner, fading in after the title.

The composition is deterministic: same recipe in, same timeline out. It is a
pure mapping and never touches the filesystem, so it is cheap to unit test.
"""

from __future__ import annotations

import re

from .schemas import ColorSource, Layer, MobjectAnimation, Motion, ShapeSource, TextSource, Timeline
from .shot_recipes import ShotRecipe

# Category -> (background, title, accent) palette. Kept local so the
# composition never depends on a theme or on the server.
_PALETTE: dict[str, tuple[str, str, str]] = {
    "camera": ("#101018", "#ffffff", "#7aa2ff"),
    "typography": ("#141014", "#ffffff", "#ffb86c"),
    "ui-entrance": ("#0d1414", "#ffffff", "#64d8cb"),
    "effects": ("#140d10", "#ffffff", "#ff6e9c"),
    "transition": ("#0d1014", "#ffffff", "#8be9fd"),
    "interaction": ("#0d140d", "#ffffff", "#8dff8d"),
    "opening": ("#14120d", "#ffffff", "#ffd866"),
    "outro": ("#14120d", "#ffffff", "#ffd866"),
    "rhythm": ("#101014", "#ffffff", "#bd93f9"),
    "data": ("#0d1214", "#ffffff", "#79c0ff"),
}
_DEFAULT_PALETTE = ("#101018", "#ffffff", "#7aa2ff")

_MIN_FRAMES, _MAX_FRAMES = 60, 600


def parse_duration_frames(duration: str, fps: int = 30, default: int = 150) -> int:
    """Best-effort frame count from a recipe's free-text duration.

    Cards mix prose and numbers (``"7.5s (225f@30fps)"``), so the rule is:
    the first seconds value wins (``N s`` x ``fps``), else the largest frame
    value (``N f``, the cards often mention sub-move lengths like ``6-11f``),
    else ``default``. Clamped to ``60..600`` so a weird card can never produce
    a degenerate timeline.
    """
    seconds = re.search(r"(\d+(?:\.\d+)?)\s*s", duration)
    if seconds:
        frames = round(float(seconds.group(1)) * fps)
    else:
        frame_values = [int(n) for n in re.findall(r"(\d+)\s*f(?!p)", duration)]
        frames = max(frame_values) if frame_values else default
    return max(_MIN_FRAMES, min(frames, _MAX_FRAMES))


def _is_high_energy(energy: str) -> bool:
    """Recipe energies are Chinese descriptors; only the leading token counts.

    Cards often explain themselves in the parenthetical (a low-energy card
    can mention "high-energy shots"), so a substring search would
    misclassify them. Only the leading token counts.
    """
    head = energy.split("\uff08", maxsplit=1)[0].split("(", maxsplit=1)[0]
    return "\u9ad8" in head or "\u5cf0" in head  # 高 or 峰 (peak)


# Motion idioms named by the recipe prose, checked in order (specific first).
_TITLE_IDIOMS: tuple[tuple[tuple[str, ...], MobjectAnimation], ...] = (
    (("打字", "typewriter"), MobjectAnimation(kind="write")),
    (("故障", "glitch", "抖动", "shake"), MobjectAnimation(kind="wiggle")),
    (("旋转", "spin"), MobjectAnimation(kind="rotate")),
    (("缩放", "zoom", "急推", "拉远"), MobjectAnimation(kind="scale_in_place", target_scale=1.15)),
)


def title_animation(recipe: ShotRecipe) -> MobjectAnimation:
    """Title animation matching the recipe's own motion idiom, else its energy.

    The prose names the move (typewriter, glitch, spin, zoom...), so the staged
    timeline echoes that instead of using one template for every recipe.
    """
    prose = f"{recipe.one_liner} {recipe.energy} {recipe.id}"
    for keywords, animation in _TITLE_IDIOMS:
        if any(keyword in prose for keyword in keywords):
            return animation.model_copy()
    return MobjectAnimation(kind="write" if _is_high_energy(recipe.energy) else "fade_in")


def _category_layers(category: str, frames: int, accent: str, punchy: bool) -> list[Layer]:
    """Category-specific staging extras, inserted under the title.

    Each recipe family gets one extra prop that hints at its motion idiom:
    a meter for data, a burst ring for effects, a card for UI entrances, a
    moving frame for camera moves and a kicker for typography. High-energy
    recipes get a snappier prop than calm ones. Unknown categories get no
    extras, so the base composition is always valid.
    """
    short = min(frames, 24 if punchy else 48)
    if category == "data":
        return [
            Layer(
                id="meter",
                start_f=0,
                end_f=frames,
                z=1,
                source=ShapeSource(shape="rect", width=0.5, height=0.02, color=accent),
                transform={"x": 0.5, "y": 0.68},
                animation=MobjectAnimation(kind="grow_from_edge", edge="left", end_f=frames),
            )
        ]
    if category == "effects":
        return [
            Layer(
                id="burst",
                start_f=0,
                end_f=frames,
                z=1,
                source=ShapeSource(shape="ring", width=0.3, height=0.3, color=accent, outline_width=0.02),
                transform={"x": 0.5, "y": 0.3},
                animation=MobjectAnimation(kind="flash", end_f=short),
            )
        ]
    if category == "ui-entrance":
        return [
            Layer(
                id="card",
                start_f=0,
                end_f=frames,
                z=1,
                source=ShapeSource(shape="rounded", width=0.5, height=0.3, color="#1c1c24"),
                transform={"x": 0.5, "y": 0.5},
                animation=MobjectAnimation(kind="grow_from_center", end_f=short),
            )
        ]
    if category == "camera":
        return [
            Layer(
                id="frame",
                start_f=0,
                end_f=frames,
                z=1,
                source=ShapeSource(
                    shape="rect", width=0.9, height=0.9, color=accent, outline=accent, outline_width=0.005
                ),
                transform={"x": 0.5, "y": 0.5},
                animation=MobjectAnimation(
                    kind="move_along_path", path=[(-0.02, 0.0), (0.02, 0.01), (0.0, 0.0)], end_f=frames
                ),
            )
        ]
    if category == "typography":
        return [
            Layer(
                id="kicker",
                start_f=0,
                end_f=frames,
                z=1,
                source=TextSource(text="TYPOGRAPHY", size=0.03, color=accent),
                transform={"x": 0.5, "y": 0.3},
                animation=MobjectAnimation(kind="wiggle", end_f=short),
            )
        ]
    return []


def compose_shot(recipe: ShotRecipe, *, width: int = 1280, height: int = 720, fps: int = 30) -> Timeline:
    """Build the staged timeline for one recipe card."""
    recipe_id, category = recipe.id, recipe.category
    one_liner, duration, energy = recipe.one_liner, recipe.duration, recipe.energy
    frames = parse_duration_frames(duration, fps)
    background, title_color, accent = _PALETTE.get(category, _DEFAULT_PALETTE)
    punchy = _is_high_energy(energy)
    title_end = min(frames - 1, max(30, frames // 2))

    layers = [
        Layer(id="bg", start_f=0, end_f=frames, z=0, source=ColorSource(color=background)),
        Layer(
            id="accent",
            start_f=0,
            end_f=frames,
            z=1,
            source=ShapeSource(shape="line", width=0.6, height=0.004, color=accent),
            transform={"x": 0.5, "y": 0.62},
            animation=MobjectAnimation(kind="indicate", end_f=frames),
        ),
        *_category_layers(category, frames, accent, punchy),
        Layer(
            id="title",
            start_f=0,
            end_f=title_end,
            z=2,
            source=TextSource(text=recipe_id.replace("-", " ").title(), size=0.12, color=title_color),
            transform={"x": 0.5, "y": 0.42},
            enter=Motion(type="pop" if punchy else "fade", frames=8),
            # The title composes two Manim primitives: a write/fade entrance
            # with a focus pulse shortly after (LaggedStart).
            animation=MobjectAnimation(group=[title_animation(recipe), MobjectAnimation(kind="focus_on")], lag=0.3),
        ),
        Layer(
            id="subtitle",
            start_f=title_end,
            end_f=frames,
            z=3,
            source=TextSource(text=one_liner[:200] or recipe_id, size=0.045, color="#d0d0d8", max_width=0.8),
            transform={"x": 0.5, "y": 0.55},
            animation=MobjectAnimation(kind="fade_in", end_f=max(1, frames - title_end)),
        ),
    ]
    return Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=frames,
        background=background,
        layers=layers,
    )
