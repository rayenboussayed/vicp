"""Publish metadata generation (OpenFilm publishing).

A finished film still needs a title, a description, tags and hashtags before it
can be uploaded. :func:`build_metadata` derives all four from a topic and a
summary in one deterministic pass, clipped to the caps each platform enforces
(:data:`PLATFORM_LIMITS`); :func:`validate_metadata` re-checks an edited result
before it is sent, and :func:`to_dict` returns the plain mapping a publishing
API expects.

Tags are the search keywords of a summary: lowercased, de-duplicated, in order
of first appearance, with function words dropped. Hashtags are the platform's
own tag line and are appended to the description, so one call returns a ready
to paste payload for any of the supported platforms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Character caps a platform enforces for the title and the description, plus
# the number of tags worth sending. Hashtags live inside the description text.
PLATFORM_LIMITS: dict[str, dict[str, int]] = {
    "youtube": {"title_max": 100, "desc_max": 5000, "tags_max": 15},
    "tiktok": {"title_max": 100, "desc_max": 2200, "tags_max": 20},
    "instagram": {"title_max": 100, "desc_max": 2200, "tags_max": 30},
    "linkedin": {"title_max": 200, "desc_max": 3000, "tags_max": 10},
}

# Hashtags that read as native on each platform; appended as one trailing line.
_PLATFORM_HASHTAGS: dict[str, tuple[str, ...]] = {
    "youtube": ("#youtube", "#video"),
    "tiktok": ("#fyp", "#tiktok"),
    "instagram": ("#reels", "#instagram"),
    "linkedin": ("#linkedin", "#business"),
}

# Function words that carry no search value as a tag.
_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "much",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class PublishMetadata:
    """Everything a publishing API needs for one upload.

    ``title`` is the headline, ``description`` the summary plus a trailing
    hashtag line, ``tags`` the lowercased search keywords and ``hashtags`` the
    platform's ``#``-prefixed tag line.
    """

    title: str
    description: str
    tags: list[str]
    hashtags: list[str]


def build_metadata(topic: str, summary: str, platform: str = "youtube", max_tags: int = 8) -> PublishMetadata:
    """Derive publishable metadata for ``topic`` and ``summary``.

    The title is the topic clipped to 100 characters (a word boundary when one
    exists, then an ellipsis). The description is the summary followed by the
    platform's hashtag line, clipped to that platform's description cap. Tags
    are the summary's keywords, lowercased and de-duplicated, capped at
    ``max_tags`` and at the platform's tag cap. ``ValueError`` is raised for an
    unknown platform name.
    """
    limits = _limits(platform)
    hashtags = list(_PLATFORM_HASHTAGS[platform])
    return PublishMetadata(
        title=_truncate(" ".join(topic.split()), min(100, limits["title_max"])),
        description=_description(summary, hashtags, limits["desc_max"]),
        tags=_keywords(summary, min(max_tags, limits["tags_max"])),
        hashtags=hashtags,
    )


def validate_metadata(meta: PublishMetadata, platform: str) -> list[str]:
    """Return every limit ``meta`` breaks on ``platform``; empty means it fits.

    An unknown platform is reported as a violation instead of raising, so an
    edited payload can be checked without a separate lookup.
    """
    limits = PLATFORM_LIMITS.get(platform)
    if limits is None:
        return [f"unknown platform: {platform!r}"]
    issues: list[str] = []
    if len(meta.title) > limits["title_max"]:
        issues.append(f"title: {len(meta.title)} chars > max {limits['title_max']}")
    if len(meta.description) > limits["desc_max"]:
        issues.append(f"description: {len(meta.description)} chars > max {limits['desc_max']}")
    if len(meta.tags) > limits["tags_max"]:
        issues.append(f"tags: {len(meta.tags)} > max {limits['tags_max']}")
    return issues


def to_dict(meta: PublishMetadata) -> dict[str, Any]:
    """Return ``meta`` as a plain, JSON-ready mapping with copied lists."""
    return {
        "title": meta.title,
        "description": meta.description,
        "tags": list(meta.tags),
        "hashtags": list(meta.hashtags),
    }


def _limits(platform: str) -> dict[str, int]:
    """Return the caps for ``platform``; raise ``ValueError`` when unknown."""
    limits = PLATFORM_LIMITS.get(platform)
    if limits is None:
        known = ", ".join(sorted(PLATFORM_LIMITS))
        raise ValueError(f"unknown platform: {platform!r}; expected one of {known}")
    return limits


def _truncate(text: str, limit: int) -> str:
    """Clip ``text`` to ``limit`` characters, at a word boundary when possible."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    boundary = cut.rfind(" ")
    if boundary > 0:
        cut = cut[:boundary]
    return f"{cut.rstrip()}…"


def _description(summary: str, hashtags: list[str], limit: int) -> str:
    """Join the summary and the hashtag line, clipping the summary so both fit."""
    hashtag_line = " ".join(hashtags)
    body = _truncate(" ".join(summary.split()), limit - len(hashtag_line) - 2)
    return f"{body}\n\n{hashtag_line}" if body else hashtag_line


def _keywords(summary: str, limit: int) -> list[str]:
    """Return the lowercased, de-duplicated keywords of ``summary``, up to ``limit``."""
    if limit <= 0:
        return []
    tags: list[str] = []
    seen: set[str] = set()
    for word in _WORD_RE.findall(summary.lower()):
        if len(word) < 2 or word in _STOPWORDS or word in seen:
            continue
        seen.add(word)
        tags.append(word)
        if len(tags) >= limit:
            break
    return tags
