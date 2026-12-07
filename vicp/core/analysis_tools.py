"""Analysis tools (OpenMontage feature #56).

Pure helpers for transcript statistics, scene summaries, frame sampling plans
and visual-QA result aggregation. No framework dependencies.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = [
    "frame_sampler_plan",
    "scene_summary",
    "transcript_stats",
    "visual_qa_summary",
]

_READING_WPM = 150

_PASSED_STATUSES = {"pass", "passed", "ok", "success", "true"}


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
