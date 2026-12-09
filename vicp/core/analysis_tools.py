"""Analysis tools (OpenMontage feature #56).

Pure helpers for transcript statistics, scene summaries, frame sampling plans,
visual-QA result aggregation, CLIP-style semantic frame understanding and frame
captioning. No framework dependencies at import time; torch/open_clip are only
reached through the lazy :class:`~vicp.core.corpus.embedder.ClipEmbedder` and
BLIP through :class:`~vicp.core.local_ai.LocalAI`, never imported here.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from vicp.core.corpus.embedder import ClipEmbedder, Embedder, cosine
from vicp.core.local_ai import LocalAI, transformers_available

__all__ = [
    "COLORS",
    "LABELS",
    "build_index",
    "caption_frame",
    "caption_frames",
    "describe_frames",
    "frame_sampler_plan",
    "scene_summary",
    "semantic_search",
    "transcript_stats",
    "visual_qa_summary",
]

_READING_WPM = 150

_PASSED_STATUSES = {"pass", "passed", "ok", "success", "true"}

#: Nearest-neighbour tag set for :func:`describe_frames`: label -> text prompt.
#: Each prompt's embedding is computed lazily through the active embedder, never
#: at import time, so the module works without torch/open_clip installed.
LABELS: dict[str, str] = {
    "action": "a video frame showing motion, sport or an action",
    "animal": "a video frame showing an animal",
    "city": "a video frame showing a city, buildings or a street",
    "food": "a video frame showing food or a drink",
    "indoor": "a video frame showing an indoor room or office",
    "nature": "a video frame showing nature, plants or a landscape",
    "person": "a video frame showing a person or people",
    "text": "a video frame showing text, a document or a screen",
}

#: Small palette for the deterministic caption fallback: name -> RGB centre.
#: A frame's dominant colour is the mean of its pixels matched to the nearest
#: entry by squared RGB distance (ties broken by name).
COLORS: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 20),
    "grey": (128, 128, 128),
    "white": (240, 240, 240),
    "red": (210, 40, 40),
    "orange": (240, 140, 30),
    "yellow": (240, 220, 50),
    "green": (50, 160, 70),
    "teal": (30, 160, 160),
    "blue": (40, 90, 200),
    "purple": (130, 60, 180),
    "pink": (240, 120, 170),
    "brown": (120, 75, 35),
    "beige": (215, 195, 160),
}

_MAX_TAGS = 3
_TAG_THRESHOLD = 0.2
_DARK_LUMA = 64.0
_BRIGHT_LUMA = 160.0
_EMBEDDING_HINT = (
    "semantic frame understanding needs CLIP embeddings: pip install torch open_clip_torch (or pip install -e '.[ai]')"
)
_FILENAME_TOKEN = re.compile(r"[a-z]{2,}")


def transcript_stats(text: str) -> dict[str, Any]:
    """Compute basic statistics for a transcript.

    Returns a dict with ``word_count``, ``sentence_count``,
    ``avg_word_length`` and ``reading_time_s`` (at 150 wpm).
    """
    words = text.split()
    word_count = len(words)
    stripped = text.strip()
    if not stripped:
        sentence_count = 0
    else:
        parts = re.split(r"[.!?]+", stripped)
        sentence_count = sum(1 for part in parts if part.strip())
        if sentence_count == 0:
            sentence_count = 1
    avg_word_length = sum(len(word) for word in words) / word_count if word_count else 0.0
    reading_time_s = word_count / _READING_WPM * 60.0
    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_word_length": avg_word_length,
        "reading_time_s": reading_time_s,
    }


def _scene_duration(scene: Any) -> float:
    """Extract a duration (seconds) from a scene-like value."""
    if isinstance(scene, bool):
        return 0.0
    if isinstance(scene, (int, float)):
        return float(scene)
    if isinstance(scene, str):
        try:
            return float(scene)
        except ValueError:
            return 0.0
    if isinstance(scene, (list, tuple)) and len(scene) == 2:
        start, end = scene
        if (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and not isinstance(start, bool)
            and not isinstance(end, bool)
        ):
            return float(end) - float(start)
    if isinstance(scene, dict):
        for key in ("duration", "duration_s", "length", "seconds", "dur", "time"):
            value = scene.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    continue
        start = scene.get("start", scene.get("begin"))
        end = scene.get("end", scene.get("finish"))
        if (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and not isinstance(start, bool)
            and not isinstance(end, bool)
        ):
            return float(end) - float(start)
        return 0.0
    for attr in ("duration", "duration_s", "length", "seconds"):
        value = getattr(scene, attr, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                continue
    return 0.0


def scene_summary(scenes: Any) -> dict[str, Any]:
    """Summarise a collection of scenes.

    Each scene may be a number (duration in seconds), a two-item
    ``[start, end]`` sequence, a mapping carrying a duration field, or an
    object exposing a duration attribute.
    """
    if scenes is None:
        scene_list: list[Any] = []
    elif isinstance(scenes, (list, tuple, set)):
        scene_list = list(scenes)
    else:
        scene_list = [scenes]
    durations = [_scene_duration(scene) for scene in scene_list]
    count = len(scene_list)
    total_duration = float(sum(durations))
    avg_duration = total_duration / count if count else 0.0
    return {
        "count": count,
        "avg_duration": avg_duration,
        "total_duration": total_duration,
    }


def frame_sampler_plan(duration: float, n: int) -> list[float]:
    """Return ``n`` evenly spaced sample timestamps across ``duration``.

    The first sample is at 0 and the last at ``duration`` when ``n > 1``.
    Returns an empty list for non-positive ``duration`` or ``n``.
    """
    n_int = 0 if isinstance(n, bool) else int(n)
    if n_int <= 0 or duration <= 0:
        return []
    if n_int == 1:
        return [0.0]
    step = float(duration) / (n_int - 1)
    return [i * step for i in range(n_int)]


def _issue_text(issue: Any) -> str:
    if isinstance(issue, str):
        return issue
    if isinstance(issue, dict):
        for key in ("message", "issue", "description", "text", "error", "detail", "msg"):
            value = issue.get(key)
            if isinstance(value, str) and value:
                return value
        return str(issue)
    for attr in ("message", "issue", "description", "text", "error", "detail", "msg"):
        value = getattr(issue, attr, None)
        if isinstance(value, str) and value:
            return value
    return str(issue)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _is_passed(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    if isinstance(result, str):
        return result.strip().lower() in _PASSED_STATUSES
    if isinstance(result, dict):
        for key in ("ok", "passed", "pass", "success", "passed_qa"):
            if key in result:
                value = result.get(key)
                if isinstance(value, bool):
                    return value
                if isinstance(value, str):
                    return value.strip().lower() in _PASSED_STATUSES
                return bool(value)
        status = result.get("status", result.get("result"))
        if isinstance(status, bool):
            return status
        if isinstance(status, str):
            return status.strip().lower() in _PASSED_STATUSES
        return False
    for attr in ("ok", "passed", "pass", "success"):
        value = getattr(result, attr, None)
        if value is not None:
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in _PASSED_STATUSES
            return bool(value)
    status = getattr(result, "status", getattr(result, "result", None))
    if isinstance(status, bool):
        return status
    if isinstance(status, str):
        return status.strip().lower() in _PASSED_STATUSES
    return False


def _result_issues(result: Any) -> list[str]:
    raw: Any = None
    if isinstance(result, dict):
        for key in ("issues", "issue_list", "errors", "problems", "findings", "warnings", "messages"):
            if key in result:
                raw = result.get(key)
                break
    else:
        for attr in ("issues", "issue_list", "errors", "problems", "findings", "warnings", "messages"):
            value = getattr(result, attr, None)
            if value is not None:
                raw = value
                break
    if isinstance(raw, str):
        return [raw] if raw else []
    if raw is None:
        return []
    return [_issue_text(item) for item in _as_list(raw)]


def visual_qa_summary(results: Any) -> dict[str, Any]:
    """Aggregate visual QA results into a summary dict."""
    if results is None:
        result_list: list[Any] = []
    elif isinstance(results, (list, tuple, set)):
        result_list = list(results)
    else:
        result_list = [results]
    total = len(result_list)
    passed = sum(1 for r in result_list if _is_passed(r))
    failed = total - passed
    all_issues: list[str] = []
    for r in result_list:
        all_issues.extend(_result_issues(r))
    issue_counts: dict[str, int] = {}
    for issue in all_issues:
        issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "total": total,
        "count": total,
        "passed": passed,
        "failed": failed,
        "issue_count": len(all_issues),
        "total_issues": len(all_issues),
        "issues": all_issues,
        "issue_counts": issue_counts,
    }


def _resolve_embedder(embedder: Embedder | None) -> Embedder:
    """Return ``embedder`` or a lazily constructed CLIP embedder.

    Raises ``RuntimeError`` with an install hint when neither is available.
    """
    if embedder is not None:
        return embedder
    if ClipEmbedder.available():
        return ClipEmbedder()
    raise RuntimeError(_EMBEDDING_HINT)


def _label_embeddings(embedder: Embedder) -> dict[str, list[float]]:
    """Embed every :data:`LABELS` prompt with ``embedder`` (once per call)."""
    return {label: embedder.embed_text(prompt) for label, prompt in LABELS.items()}


def _tags_for(vector: list[float], label_vectors: dict[str, list[float]]) -> list[str]:
    """Nearest labels above the threshold, capped, never empty for a non-empty set."""
    scored = sorted(
        ((cosine(vector, label_vector), label) for label, label_vector in label_vectors.items()),
        key=lambda item: (-item[0], item[1]),
    )
    tags = [label for score, label in scored if score >= _TAG_THRESHOLD][:_MAX_TAGS]
    if tags:
        return tags
    return [scored[0][1]] if scored else []


def _vector_summary(vector: list[float]) -> dict[str, float | int]:
    """Compact summary of an embedding: dimension, L2 norm and mean."""
    dim = len(vector)
    norm = math.sqrt(math.fsum(v * v for v in vector))
    mean = math.fsum(vector) / dim if dim else 0.0
    return {"dim": dim, "norm": round(norm, 6), "mean": round(mean, 6)}


def _filename_tags(path: str) -> list[str]:
    """Keyword-only fallback tags: lowercase words from the file stem, deduped."""
    return list(dict.fromkeys(_FILENAME_TOKEN.findall(Path(path).stem.lower())))


def semantic_search(
    index: dict[str, list[list[float]]], query_vec: list[float], k: int = 10
) -> list[tuple[str, float]]:
    """Return the ``k`` best ``(name, cosine)`` matches for ``query_vec``.

    ``index`` maps a name to one or more precomputed embeddings (a clip may
    have several); a name keeps its best score. Every indexed vector must have
    the query's dimension and no vector may be empty or zero, otherwise
    ``ValueError`` is raised. Hits are ordered by descending similarity, ties
    by name. ``k <= 0`` or an empty index returns ``[]``.
    """
    if k <= 0 or not index:
        return []
    if not query_vec:
        raise ValueError("query vector must not be empty")
    best: dict[str, float] = {}
    for name, vectors in index.items():
        for vector in vectors:
            if len(vector) != len(query_vec):
                raise ValueError(f"embedding dimension mismatch for {name!r}: {len(vector)} != {len(query_vec)}")
            score = cosine(query_vec, vector)
            if name not in best or score > best[name]:
                best[name] = score
    return sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]


def build_index(paths: list[str], embedder: Embedder | None = None) -> dict[str, list[list[float]]]:
    """Embed every frame at ``paths`` into ``{path: [vector]}`` for :func:`semantic_search`.

    Without an ``embedder``, CLIP is resolved lazily (``RuntimeError`` with an
    install hint when torch/open_clip are missing). Repeated paths collapse
    onto one key holding the last embedding.
    """
    active = _resolve_embedder(embedder)
    return {path: [active.embed_image(path)] for path in paths}


def describe_frames(paths: list[str], embedder: Embedder | None = None) -> list[dict[str, Any]]:
    """Describe frames semantically as ``{path, tags, vector_summary}``.

    Tags are the nearest neighbours from :data:`LABELS` (cosine, at most three
    above ``0.2``, always at least the best one); ``vector_summary`` holds the
    embedding's ``dim``, ``norm`` and ``mean``. Without an ``embedder``, CLIP is
    resolved lazily and a ``RuntimeError`` with an install hint is raised when
    torch/open_clip are missing.

    Fallback: when a frame cannot be embedded (unreadable file, ``OSError``),
    that frame gets keyword-only tags from its filename and a zero summary
    instead of failing the whole batch.
    """
    active = _resolve_embedder(embedder)
    label_vectors = _label_embeddings(active)
    described: list[dict[str, Any]] = []
    for path in paths:
        try:
            vector = active.embed_image(path)
        except OSError:
            described.append({"path": path, "tags": _filename_tags(path), "vector_summary": _vector_summary([])})
            continue
        described.append(
            {"path": path, "tags": _tags_for(vector, label_vectors), "vector_summary": _vector_summary(vector)}
        )
    return described


def _color_name(rgb: tuple[int, int, int]) -> str:
    """Nearest :data:`COLORS` name for ``rgb`` (squared distance, ties by name)."""
    distances = {
        name: sum((channel - target) ** 2 for channel, target in zip(rgb, centre, strict=True))
        for name, centre in COLORS.items()
    }
    return min(distances, key=lambda name: (distances[name], name))


def _brightness_word(luma: float) -> str:
    """``dark`` / ``dim`` / ``bright`` from mean luma (0..255)."""
    if luma < _DARK_LUMA:
        return "dark"
    if luma < _BRIGHT_LUMA:
        return "dim"
    return "bright"


def _image_stats(path: str) -> tuple[str, str] | None:
    """``(dominant colour name, brightness word)`` for the image at ``path``.

    ``None`` when the file is missing or not a readable image. Pillow is
    imported lazily like the ML engines, keeping this module's import graph
    light.
    """
    from PIL import Image, ImageStat

    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
    except (OSError, ValueError):
        return None
    means = ImageStat.Stat(rgb.resize((1, 1), Image.Resampling.BOX)).mean
    luma = ImageStat.Stat(rgb.convert("L")).mean[0]
    return _color_name((round(means[0]), round(means[1]), round(means[2]))), _brightness_word(luma)


def _semantic_tags(path: str, embedder: Embedder | None) -> list[str]:
    """Nearest :data:`LABELS` tags, or filename keywords when no embedder resolves."""
    if embedder is None and not ClipEmbedder.available():
        return _filename_tags(path)
    return [str(tag) for tag in describe_frames([path], embedder)[0]["tags"]]


def _blip_caption(path: str) -> str | None:
    """Caption from the local BLIP image-to-text model, or ``None`` when unavailable.

    transformers/torch are only imported inside
    :class:`~vicp.core.local_ai.LocalAI` on first use, never at module import.
    """
    if not transformers_available():
        return None
    result = LocalAI().run("image_to_text", path)
    if not result.get("ok"):
        return None
    payload = result.get("result")
    first = payload[0] if isinstance(payload, list) and payload else None
    text = first.get("generated_text") if isinstance(first, dict) else None
    if isinstance(text, str) and text.strip():
        return text.strip()
    return None


def caption_frame(path: str, embedder: Embedder | None = None) -> str:
    """One short caption for the frame at ``path``.

    With transformers/torch installed the local BLIP image-to-text model is
    tried first (lazily, through :class:`~vicp.core.local_ai.LocalAI`).
    Otherwise the caption is deterministic and built from the image itself:
    its dominant colour (nearest :data:`COLORS` entry), its brightness and the
    nearest :data:`LABELS` tags from :func:`describe_frames`.

    Fallbacks: an unreadable frame (missing or corrupt file) captions as ``""``
    instead of raising; without an ``embedder`` and without CLIP installed the
    labels come from the filename's keywords.
    """
    caption = _blip_caption(path)
    if caption is not None:
        return caption
    stats = _image_stats(path)
    if stats is None:
        return ""
    colour, brightness = stats
    tags = _semantic_tags(path, embedder)
    subject = ", ".join(tags) if tags else "an unknown scene"
    return f"{brightness} {colour} frame showing {subject}"


def caption_frames(paths: list[str], embedder: Embedder | None = None) -> list[dict[str, str]]:
    """Caption every path in order as ``[{"path", "caption"}]``.

    One entry per input path; unreadable frames keep their entry with an empty
    caption (see :func:`caption_frame`), and an empty input returns ``[]``.
    """
    return [{"path": path, "caption": caption_frame(path, embedder)} for path in paths]
