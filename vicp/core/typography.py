"""Kinetic typography presets (OpenMontage): reusable text animation recipes.

A preset names the entrance and exit behaviour of a text layer plus its word
stagger, animation length in frames and easing curve, so storyboard tools and
renderers share one vocabulary. ``word_times`` and ``stagger_offsets`` derive
timing for captions and per-word reveals from a speaking rate.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextAnimation:
    """One kinetic typography preset.

    ``enter``/``exit`` are renderer animation identifiers, ``stagger_s`` is the
    delay between successive words or letters, ``duration_f`` is the animation
    length in frames and ``ease`` is the easing curve name.
    """

    name: str
    enter: str
    exit: str
    stagger_s: float
    duration_f: int
    ease: str


ANIMATIONS: dict[str, TextAnimation] = {
    "typewriter": TextAnimation("typewriter", "type_on", "cut", 0.05, 24, "linear"),
    "word_pop": TextAnimation("word_pop", "scale_overshoot", "fade", 0.08, 18, "back_out"),
    "slide_mask": TextAnimation("slide_mask", "mask_wipe_up", "mask_wipe_down", 0.04, 20, "ease_out"),
    "blur_in": TextAnimation("blur_in", "blur_rise", "blur_fall", 0.06, 16, "ease_out_cubic"),
    "scale_snap": TextAnimation("scale_snap", "scale_snap", "scale_out", 0.0, 12, "back_out"),
    "letter_wave": TextAnimation("letter_wave", "letter_rise", "letter_fall", 0.03, 30, "sine_in_out"),
    "highlight_sweep": TextAnimation("highlight_sweep", "highlight_wipe", "fade", 0.02, 15, "ease_in_out"),
    "caption_karaoke": TextAnimation("caption_karaoke", "word_fill", "cut", 0.12, 8, "linear"),
}


def get_animation(name: str) -> TextAnimation | None:
    """Return the preset called ``name``, or ``None`` when it does not exist."""
    return ANIMATIONS.get(name)


def list_animations() -> list[str]:
    """Return every preset name in alphabetical order."""
    return sorted(ANIMATIONS)


def word_times(words: list[str], start_s: float, wps: float = 2.5) -> list[dict[str, float | str]]:
    """Lay ``words`` out at ``wps`` words per second from ``start_s``.

    Every word gets an equal slot of ``1 / wps`` seconds, so the result reads as
    evenly paced caption timing: ``[{"w": word, "start_s": ..., "end_s": ...}]``.
    """
    if wps <= 0:
        raise ValueError("wps must be positive")
    slot = 1.0 / wps
    timed: list[dict[str, float | str]] = []
    for index, word in enumerate(words):
        slot_start = start_s + index * slot
        timed.append({"w": word, "start_s": slot_start, "end_s": slot_start + slot})
    return timed


def stagger_offsets(count: int, stagger_s: float) -> list[float]:
    """Return per-word start offsets: ``0, stagger_s, 2 * stagger_s, ...``."""
    return [index * stagger_s for index in range(max(0, count))]
