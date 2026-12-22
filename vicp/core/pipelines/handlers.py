"""Stage handlers for the pipeline manifests.

Each handler is a pure function over a Checkpoint that performs real core
work and returns a StageResult. Handlers never claim outputs they did not
produce: planning stages label their output as a scaffold, processing
stages either run the real core tool on caller-supplied inputs or return
``ok=False`` with a ``blocked: ...`` reason, and compose stages only
report success after actually rendering a timeline to a file on disk and
running QC on that file.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from vicp.core.audio_analysis import analyze_audio
from vicp.core.catalog import asset_refs
from vicp.core.engines.translate import translate_segments
from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.runner import StageResult
from vicp.core.profiles import get_profile
from vicp.core.qc import SlideshowRisk, inspect_media, slideshow_risk_score
from vicp.core.scene_detect import detect_scenes
from vicp.core.schemas import Captions, ImageSource, Layer, Timeline, Transform, VideoSource, Word
from vicp.core.silence_cutter import cut_plan, detect_silence
from vicp.core.stock_fetch import (
    StockHit,
    archive_org_search,
    download,
    nasa_search,
    openverse_search,
    pexels_search,
    pixabay_search,
    unsplash_search,
    wikimedia_search,
)
from vicp.core.web_research import site_research, web_research

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
_MEDIA_SUFFIXES = _IMAGE_SUFFIXES | _VIDEO_SUFFIXES | {".mp3", ".wav"}


def _blocked(stage: str, cp: Checkpoint, reason: str) -> StageResult:
    return StageResult(stage=stage, ok=False, message=f"blocked: {reason}", data=cp.data)


def _str_or_none(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _int_or_default(value: object, default: int) -> int:
    try:
        return int(str(value))
    except ValueError:
        return default


def _float_or_default(value: object, default: float) -> float:
    try:
        return float(str(value))
    except ValueError:
        return default


def _even_dim(value: int) -> int:
    clamped = max(16, min(7680, value))
    return clamped if clamped % 2 == 0 else clamped - 1


def _existing_path(value: object) -> Path | None:
    text = _str_or_none(value)
    if text is None:
        return None
    path = Path(text)
    return path if path.is_file() else None


def _existing_dir(value: object) -> Path | None:
    if isinstance(value, Path):
        return value if value.is_dir() else None
    text = _str_or_none(value)
    if text is None:
        return None
    path = Path(text)
    return path if path.is_dir() else None


def _data_dict(cp: Checkpoint, key: str) -> dict[str, Any]:
    value = cp.data.get(key)
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def _data_list(cp: Checkpoint, key: str) -> list[Any]:
    value = cp.data.get(key)
    return list(value) if isinstance(value, list) else []


def _dict_list(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result: list[dict[str, Any]] = []
    for item in value:
        if isinstance(item, dict):
            result.append({str(k): v for k, v in item.items()})
    return result


def _topic_or_none(cp: Checkpoint) -> str | None:
    return _str_or_none(cp.data.get("topic"))


def _hit_to_dict(hit: object) -> dict[str, Any] | None:
    if isinstance(hit, StockHit):
        return {
            "source": hit.source,
            "title": hit.title,
            "url": hit.url,
            "thumb": hit.thumb,
            "license": hit.license,
        }
    if isinstance(hit, Mapping):
        return {
            "source": _str_or_none(hit.get("source")) or "",
            "title": _str_or_none(hit.get("title")) or "",
            "url": _str_or_none(hit.get("url")) or "",
            "license": _str_or_none(hit.get("license")) or "",
        }
    return None


def _search_stock(topic: str, limit: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Run every keyless stock search; failures are noted, never faked into hits."""
    hits: list[dict[str, Any]] = []
    errors: list[str] = []
    searches = (
        ("nasa", nasa_search),
        ("wikimedia", wikimedia_search),
        ("archive_org", archive_org_search),
        ("openverse", openverse_search),
        ("pexels", pexels_search),
        ("pixabay", pixabay_search),
        ("unsplash", unsplash_search),
    )
    for name, search in searches:
        try:
            results = search(topic, limit=limit)
        except Exception as exc:  # patched/real backends may raise; record, don't invent hits
            errors.append(f"{name}_search failed: {exc}")
            continue
        for hit in results:
            converted = _hit_to_dict(hit)
            if converted is not None:
                hits.append(converted)
    return hits, errors


def _inspect_source(cp: Checkpoint) -> tuple[dict[str, Any] | None, list[str]]:
    """Probe cp.data['source'] when present; a missing file is an error note, not a guess."""
    if _str_or_none(cp.data.get("source")) is None:
        return None, []
    path = _existing_path(cp.data.get("source"))
    if path is None:
        return None, [f"source not found: {cp.data.get('source')}"]
    return inspect_media(path), []


def _media_duration_s(info: Mapping[str, Any]) -> float:
    raw_format = info.get("format")
    fmt: dict[Any, Any] = raw_format if isinstance(raw_format, dict) else {}
    try:
        return float(fmt.get("duration", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _stock_hits(cp: Checkpoint) -> list[dict[str, Any]]:
    from_research = _dict_list(_data_dict(cp, "research").get("hits"))
    if from_research:
        return from_research
    return _dict_list(cp.data.get("stock_hits"))


def _provided_lines(cp: Checkpoint) -> list[str] | None:
    candidates: list[object] = [cp.data.get("script_lines"), cp.data.get("lines")]
    script = cp.data.get("script")
    if isinstance(script, dict):
        candidates.append(script.get("lines"))
    for candidate in candidates:
        if isinstance(candidate, list):
            lines = [item.strip() for item in candidate if isinstance(item, str) and item.strip()]
            if lines:
                return lines
    text = cp.data.get("text")
    if isinstance(text, str) and text.strip():
        # Paragraph script: segment into spoken lines with pySBD.
        from vicp.core.text_segment import segment_sentences

        raw_language = cp.data.get("language")
        language = raw_language if isinstance(raw_language, str) else "en"
        try:
            lines = segment_sentences(text, language)
        except ValueError:
            return None  # unsupported language: fall back to the scaffold
        assert lines  # nonempty stripped text always yields at least one segment
        return lines
    return None


def _script_result(cp: Checkpoint, scaffold_lines: list[str]) -> StageResult:
    provided = _provided_lines(cp)
    lines = provided if provided is not None else scaffold_lines
    cp.data["script"] = {
        "lines": lines,
        "word_count": sum(len(line.split()) for line in lines),
        "scaffold": provided is None,
        "note": (
            "template scaffold - supply script via cp.data['script_lines'] to use real lines"
            if provided is None
            else "caller-provided lines used verbatim"
        ),
    }
    return StageResult(stage="script", ok=True, data=cp.data)


def _slideshow_risk(scene_count: int, durations: list[float]) -> SlideshowRisk:
    # Documented heuristic: unknown/steadier pacing reads riskier; more planned
    # scenes with shot intent read less so. Defaults are neutral when no real
    # durations are available yet (scene_plan before edit).
    weak_motion = 0.4
    if durations:
        avg = sum(durations) / len(durations)
        weak_motion = 0.6 if avg >= 5 else 0.2
    shot_intent = 0.7 if scene_count > 1 else 0.3
    return slideshow_risk_score(decorative_visuals=0.2, weak_motion=weak_motion, shot_intent=shot_intent)


def _download_stock_hits(
    hits: list[dict[str, Any]], dest_dir: Path, prefix: str, id_key: str, ids: list[Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    assets: list[dict[str, Any]] = []
    errors: list[str] = []
    for i, hit in enumerate(hits):
        url = _str_or_none(hit.get("url"))
        if url is None:
            errors.append(f"hit {i}: missing url")
            continue
        parsed = urlparse(url)
        # Reject non-http(s) schemes (e.g. file://) here, before download() runs.
        if parsed.scheme not in ("http", "https"):
            errors.append(f"hit {i}: unsupported url scheme {parsed.scheme!r}")
            continue
        suffix = Path(parsed.path).suffix.lower()
        if suffix not in _IMAGE_SUFFIXES | _VIDEO_SUFFIXES:
            suffix = ".bin"
        dest = dest_dir / f"{prefix}_{i}{suffix}"
        result = download(url, dest)
        if not result.get("ok") or not dest.is_file():
            errors.append(f"hit {i}: download failed: {result.get('error', 'unknown error')}")
            continue
        kind = "image" if suffix in _IMAGE_SUFFIXES else "video" if suffix in _VIDEO_SUFFIXES else "file"
        assets.append(
            {
                id_key: ids[i] if i < len(ids) else i,
                "path": str(dest),
                "name": dest.name,
                "bytes": dest.stat().st_size,
                "url": url,
                "title": hit.get("title", ""),
                "source": hit.get("source", ""),
                "license": hit.get("license", ""),
                "kind": kind,
            }
        )
    return assets, errors


def _assets_stage(cp: Checkpoint, stage: str, entries: list[dict[str, Any]], prefix: str, id_key: str) -> StageResult:
    project_dir = _str_or_none(cp.data.get("project_dir"))
    if project_dir is None:
        return _blocked(stage, cp, "no project_dir in cp.data; downloads need a destination directory")
    hits = _stock_hits(cp)
    if not hits:
        return _blocked(stage, cp, "no stock hits; run research/search first or supply cp.data['stock_hits']")
    ids = [entry.get("id", i) for i, entry in enumerate(entries)]
    assets, errors = _download_stock_hits(hits, Path(project_dir) / "assets", prefix, id_key, ids)
    if not assets:
        return _blocked(stage, cp, "all stock downloads failed: " + "; ".join(errors))
    cp.data["assets"] = assets
    if errors:
        cp.data["asset_errors"] = errors
    return StageResult(stage=stage, ok=True, data=cp.data)


def _existing_asset_entries(cp: Checkpoint) -> list[Path]:
    paths: list[Path] = []
    for entry in _data_list(cp, "assets"):
        if isinstance(entry, dict):
            path = _existing_path(entry.get("path"))
        elif isinstance(entry, str):
            path = _existing_path(entry)
        else:
            path = None
        if path is not None:
            paths.append(path)
    return paths


def _parse_words(value: object) -> list[Word]:
    words: list[Word] = []
    if not isinstance(value, list):
        return words
    for item in value:
        if not isinstance(item, dict):
            continue
        text = _str_or_none(item.get("w")) or _str_or_none(item.get("text"))
        start = _float_or_default(item.get("start"), -1.0)
        end = _float_or_default(item.get("end"), -1.0)
        if text is None or start < 0 or end < start:
            continue
        words.append(Word(w=text, start=start, end=end))
    return words


def _transcript_segments(cp: Checkpoint) -> list[Any] | None:
    raw = cp.data.get("transcript")
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        segments = raw.get("segments")
        if isinstance(segments, list):
            return segments
    segments = _data_dict(cp, "transcribe").get("segments")
    return segments if isinstance(segments, list) else None


def _words_from_data(cp: Checkpoint) -> list[Word] | None:
    direct = _parse_words(cp.data.get("words"))
    if direct:
        return direct
    segments = _transcript_segments(cp)
    if segments:
        flattened: list[Word] = []
        for segment in segments:
            if isinstance(segment, dict):
                flattened.extend(_parse_words(segment.get("words")))
        if flattened:
            return flattened
    return None


def _timeline_asset_map(cp: Checkpoint, tl: Timeline) -> tuple[dict[str, str], list[str]]:
    mapping: dict[str, str] = {}
    for path in _existing_asset_entries(cp):
        mapping[path.name] = str(path)
        mapping[str(path)] = str(path)
    for ref, dest in _data_dict(cp, "asset_map").items():
        existing = _existing_path(dest)
        if existing is not None:
            mapping[ref] = str(existing)
            mapping[existing.name] = str(existing)
    missing: list[str] = []
    for ref in sorted(asset_refs(tl)):
        if ref in mapping:
            continue
        direct = _existing_path(ref)
        if direct is not None:
            mapping[ref] = str(direct)
            mapping[direct.name] = str(direct)
        else:
            missing.append(ref)
    return mapping, missing


def _precompose_check(cp: Checkpoint, tl: Timeline) -> list[str]:
    """Evaluate the delivery-promise gate; pipelines opt in with ``promise_type``.

    Stores the outcome in ``cp.data['precompose']`` and returns the blockers
    (empty when the gate passes or no promise is declared).
    """
    promise_type = _str_or_none(cp.data.get("promise_type"))
    if promise_type is None:
        return []
    from vicp.core.delivery_promise import PROMISES, PromiseType
    from vicp.core.precompose import motion_ratio, precompose_gate

    try:
        promise = PROMISES[PromiseType(promise_type)]
    except (KeyError, ValueError):
        blockers = [f"unknown promise_type: {promise_type!r}"]
        cp.data["precompose"] = {"promise_type": promise_type, "ok": False, "blockers": blockers, "warnings": []}
        return blockers
    risk = cp.data.get("slideshow_risk")
    gate = precompose_gate(
        promise=promise,
        motion_ratio=motion_ratio(tl),
        has_source=any(layer.source.kind in {"image", "video"} for layer in tl.layers),
        has_avatar=bool(cp.data.get("has_avatar")),
        has_screen=bool(cp.data.get("has_screen")),
        slideshow_risk=risk if isinstance(risk, dict) else None,
    )
    cp.data["precompose"] = {
        "promise_type": promise_type,
        "ok": gate.ok,
        "blockers": gate.blockers,
        "warnings": gate.warnings,
    }
    return gate.blockers


def _render_compose(cp: Checkpoint, output_name: str) -> StageResult:
    """Render cp.data['timeline'] for real, then run real QC; never claim unrun success."""
    raw = cp.data.get("timeline")
    if not isinstance(raw, dict):
        return _blocked("compose", cp, "no timeline in cp.data['timeline']")
    try:
        tl = Timeline.model_validate(raw)
    except Exception as exc:
        return _blocked("compose", cp, f"invalid timeline: {exc}")
    max_frames = _int_or_default(cp.data.get("max_render_frames"), 900)
    if tl.duration_f > max_frames:
        return _blocked("compose", cp, f"timeline duration {tl.duration_f}f exceeds max_render_frames={max_frames}")
    project_dir = _str_or_none(cp.data.get("project_dir"))
    if project_dir is None:
        return _blocked("compose", cp, "no project_dir in cp.data; rendered output needs a destination")
    asset_map, missing = _timeline_asset_map(cp, tl)
    if missing:
        return _blocked("compose", cp, f"timeline assets missing on disk: {', '.join(missing)}")
    ff = _str_or_none(cp.data.get("ffmpeg")) or shutil.which("ffmpeg")
    ffprobe_bin = _str_or_none(cp.data.get("ffprobe")) or shutil.which("ffprobe")
    if ff is None or ffprobe_bin is None:
        return _blocked("compose", cp, "ffmpeg/ffprobe not found")
    blockers = _precompose_check(cp, tl)
    if blockers:
        cp.data["compose"] = {"ok": False, "blockers": blockers}
        return _blocked("compose", cp, "pre-compose gate: " + "; ".join(blockers))
    out = Path(project_dir) / "renders" / output_name
    out.parent.mkdir(parents=True, exist_ok=True)

    def _progress(_fraction: float, _message: str) -> None:
        return None

    try:
        # Heavy render stack imports lazily (PLC0415 is ignored project-wide).
        from vicp.core.media import ffmpeg as media_ffmpeg
        from vicp.core.media import qc as media_qc
        from vicp.core.media.render import RenderSpec
        from vicp.core.media.render import render as render_file
        from vicp.core.self_review import self_review

        spec = RenderSpec(
            timeline_json=tl.model_dump_json(),
            assets=asset_map,
            ffmpeg=ff,
            ffprobe=ffprobe_bin,
            encoder=media_ffmpeg.pick_encoder(ff, _str_or_none(cp.data.get("encoder")) or "auto"),
            crf=_int_or_default(cp.data.get("crf"), 23),
            preset=_str_or_none(cp.data.get("preset")) or "ultrafast",
            workers=max(1, _int_or_default(cp.data.get("render_workers"), 1)),
            work_dir=str(out.parent / "work"),
            loudness_lufs=_float_or_default(cp.data.get("loudness_lufs"), -14.0),
            draft=False,
        )
        render_result = render_file(spec, out, _progress)
    except Exception as exc:
        cp.data["compose"] = {"output": str(out), "ok": False, "error": str(exc)}
        return StageResult(stage="compose", ok=False, message=f"blocked: render failed: {exc}", data=cp.data)
    if not out.is_file() or out.stat().st_size == 0:
        cp.data["compose"] = {"output": str(out), "ok": False, "error": "render produced no output file"}
        return _blocked("compose", cp, "render produced no output file")
    try:
        qc_report = media_qc.report(ff, ffprobe_bin, out)
    except Exception as exc:
        qc_report = {"pass": False, "error": f"qc report failed: {exc}"}
    try:
        review = self_review(out, has_subtitles=tl.captions is not None, require_subtitles=tl.captions is not None)
        review_data: dict[str, Any] = {"ok": review.ok, "issues": review.issues}
    except Exception as exc:
        review_data = {"ok": False, "issues": [f"self-review failed: {exc}"]}
    qc_passed = bool(qc_report.get("pass"))
    cp.data["compose"] = {
        "output": str(out),
        "ok": qc_passed and review_data["ok"],
        "render": render_result,
        "qc": qc_report,
        "qc_passed": qc_passed,
        "self_review": review_data,
    }
    cp.data["qc"] = qc_report
    if not qc_passed:
        failed_gates = [name for name, passed in (qc_report.get("gates") or {}).items() if not passed]
        detail = ", ".join(failed_gates) or str(qc_report.get("error", "qc failed"))
        return StageResult(stage="compose", ok=False, message=f"rendered {out} but QC failed: {detail}", data=cp.data)
    if not review_data["ok"]:
        return StageResult(
            stage="compose",
            ok=False,
            message=f"rendered {out} but self-review failed: {review_data['issues']}",
            data=cp.data,
        )
    return StageResult(stage="compose", ok=True, data=cp.data)


def _voice_clips_result(cp: Checkpoint, stage: str, dest_key: str) -> StageResult:
    clips: list[str] = []
    for key in ("voice_clips", "tts_clips"):
        for entry in _data_list(cp, key):
            path = _existing_path(entry)
            if path is not None:
                clips.append(str(path))
        if clips:
            break
    if not clips:
        return _blocked(
            stage, cp, "no existing voice clip files; supply cp.data['voice_clips'] (TTS is not run by this handler)"
        )
    cp.data[dest_key] = {"clips": clips, "language": _str_or_none(cp.data.get("language")) or "en"}
    return StageResult(stage=stage, ok=True, data=cp.data)


def _lipsync_result(cp: Checkpoint, stage: str, dest_key: str) -> StageResult:
    for key in ("avatar_video", "dubbed_video"):
        path = _existing_path(cp.data.get(key))
        if path is not None:
            cp.data[dest_key] = {
                "video": str(path),
                "model": _str_or_none(cp.data.get("lip_sync_model")) or "provider-supplied",
                "note": "video supplied by caller; lip-sync was not rendered by this handler",
            }
            return StageResult(stage=stage, ok=True, data=cp.data)
    # Local fallback: the builtin talking-head engine renders a portrait driven
    # by the voice track instead of only accepting a pre-made video.
    portrait = _existing_path(cp.data.get("avatar_image")) or _existing_path(cp.data.get("image"))
    voice = _existing_path(cp.data.get("dubbed_audio")) or _existing_path(cp.data.get("voice"))
    if portrait is not None and voice is not None:
        project_dir = _str_or_none(cp.data.get("project_dir"))
        if project_dir is None:
            return _blocked(stage, cp, "local lip-sync needs project_dir for its output")
        ff = _str_or_none(cp.data.get("ffmpeg")) or shutil.which("ffmpeg")
        if ff is None:
            return _blocked(stage, cp, "ffmpeg not found for the local lip-sync engine")
        out = Path(project_dir) / "renders" / "lipsync.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            from vicp.core.avatar_render import TalkingHeadParams, render_talking_head

            facts = render_talking_head(
                ff, portrait, voice, out, params=TalkingHeadParams(fps=_int_or_default(cp.data.get("fps"), 24))
            )
        except Exception as exc:
            return _blocked(stage, cp, f"local lip-sync failed: {exc}")
        cp.data[dest_key] = {
            "video": str(out),
            "model": "lipsync-2d",
            "frames": facts.get("frames"),
            "note": "rendered locally by the builtin talking-head engine",
        }
        return StageResult(stage=stage, ok=True, data=cp.data)
    return _blocked(
        stage,
        cp,
        "no avatar video and no portrait+voice for the local engine; "
        "supply cp.data['avatar_video'] or cp.data['avatar_image']+cp.data['dubbed_audio']",
    )


def _transcript_result(cp: Checkpoint, stage: str) -> StageResult:
    segments = _transcript_segments(cp)
    if segments is not None:
        cp.data["transcribe"] = {"segments": segments, "count": len(segments), "source": "caller-provided"}
        return StageResult(stage=stage, ok=True, data=cp.data)
    source = _existing_path(cp.data.get("source"))
    if source is None:
        return _blocked(
            stage, cp, "no transcript segments and no source media; supply cp.data['transcript'] or an existing source"
        )
    # Real audio analysis runs, but it is not a transcript: record it and block honestly.
    analysis = analyze_audio(source)
    cp.data["transcribe"] = {
        "source": str(source),
        "duration_s": _media_duration_s(inspect_media(source)),
        "segments": [],
        "audio_analysis": {
            "ok": analysis.ok,
            "lufs": analysis.lufs,
            "true_peak_db": analysis.true_peak_db,
            "clipping": analysis.clipping,
            "silence_ratio": analysis.silence_ratio,
            "errors": analysis.errors,
        },
        "note": "STT transcription not run by this handler; audio analysis recorded instead",
    }
    return _blocked(stage, cp, "no transcript segments; STT not run by this handler (supply cp.data['transcript'])")


def _captions_result(cp: Checkpoint, stage: str, default_style: str) -> StageResult:
    words = _words_from_data(cp)
    if words is None:
        return _blocked(stage, cp, "no word timings; supply cp.data['words'] or transcript segments with words")
    cp.data["captions"] = {
        "words": [w.model_dump() for w in words],
        "count": len(words),
        "style": _str_or_none(cp.data.get("caption_style")) or default_style,
    }
    return StageResult(stage=stage, ok=True, data=cp.data)


def _analyze_source_scenes(cp: Checkpoint) -> dict[str, Any] | None:
    """Real scene detection on cp.data['source']; None when no existing source file."""
    source = _existing_path(cp.data.get("source"))
    if source is None:
        return None
    duration = _media_duration_s(inspect_media(source))
    detection = detect_scenes(source)
    scene_list: list[dict[str, Any]] = [{"start": s.start_s, "end": s.end_s} for s in detection.scenes]
    # detect_scenes reports up to the last cut; append the real tail to the probed duration.
    if duration > 0 and (not scene_list or float(scene_list[-1]["end"]) < duration - 1e-6):
        last_end = float(scene_list[-1]["end"]) if scene_list else 0.0
        scene_list.append({"start": last_end, "end": duration})
    return {
        "source": str(source),
        "duration_s": duration,
        "scenes": len(scene_list),
        "scene_count": len(scene_list),
        "scene_list": scene_list,
    }


def _non_silent_ranges(cp: Checkpoint) -> list[tuple[float, float]] | None:
    source = _existing_path(cp.data.get("source"))
    if source is None:
        return None
    duration = _media_duration_s(inspect_media(source))
    return cut_plan(detect_silence(source), duration)


def _rank_ranges(ranges: list[tuple[float, float]], limit: int) -> list[dict[str, Any]]:
    # Deterministic heuristic, documented as such: prefer ~30s ranges.
    candidates = [
        {
            "id": i,
            "start": start,
            "end": end,
            "score": round(max(0.0, 1.0 - abs((end - start) - 30.0) / 30.0), 3),
        }
        for i, (start, end) in enumerate(ranges)
    ]
    candidates.sort(key=lambda c: float(c["score"]), reverse=True)
    return candidates[:limit]


def research_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp)
    if topic is None:
        return _blocked("research", cp, "no topic in cp.data['topic']")
    hits, errors = _search_stock(topic, _int_or_default(cp.data.get("search_limit"), 5))
    info, source_errors = _inspect_source(cp)
    errors.extend(source_errors)
    web_hits: list[dict[str, Any]] = []
    raw_sources = cp.data.get("web_sources")
    web_sources = (
        list(dict.fromkeys(source.strip() for source in raw_sources if isinstance(source, str) and source.strip()))
        if isinstance(raw_sources, list)
        else []
    )
    if web_sources:
        site = site_research(topic, sources=web_sources, limit=_int_or_default(cp.data.get("search_limit"), 5))
        web_hits.extend(site["hits"])
        errors.extend(f"web research failed: {error}" for error in site.get("errors", []))
    searxng_url = _str_or_none(cp.data.get("searxng_url"))
    if searxng_url:
        raw_engines = cp.data.get("web_engines")
        engines = (
            [engine.strip() for engine in raw_engines if isinstance(engine, str) and engine.strip()]
            if isinstance(raw_engines, list)
            else []
        )
        outcome = web_research(
            topic,
            base_url=searxng_url,
            limit=_int_or_default(cp.data.get("search_limit"), 5),
            engines=engines or None,
        )
        web_hits.extend(outcome["hits"])
        if not outcome["ok"]:
            errors.append(f"web_research failed: {outcome['error']}")
    if web_hits:  # the same URL can come from a site pass and SearXNG: keep the first
        seen_urls: set[str] = set()
        unique_hits: list[dict[str, Any]] = []
        for hit in web_hits:
            if hit["url"] not in seen_urls:
                seen_urls.add(hit["url"])
                unique_hits.append(hit)
        web_hits = unique_hits
    cp.data["research"] = {
        "topic": topic,
        "hits": hits,
        "sources": hits,
        "web_hits": web_hits,
        "errors": errors,
        "brief": f"{len(hits)} stock hits for {topic}",
    }
    if info:
        cp.data["source_media"] = info
    return StageResult(stage="research", ok=True, data=cp.data)


def proposal_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp) or "topic"
    provided = cp.data.get("proposal_concepts")
    concepts = (
        [c for c in provided if isinstance(c, str) and c.strip()]
        if isinstance(provided, list)
        else [f"concept A for {topic}", f"concept B for {topic}"]
    )
    cp.data["proposal"] = {
        "concepts": concepts,
        "chosen": concepts[0] if concepts else "concept A",
        "scaffold": not isinstance(provided, list) or not concepts,
        "note": "template scaffold - supply cp.data['proposal_concepts'] to use real concepts",
    }
    return StageResult(stage="proposal", ok=True, data=cp.data)


def script_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp) or "topic"
    return _script_result(cp, [f"Hook about {topic}", f"Body about {topic}", f"CTA about {topic}"])


def scene_plan_handler(cp: Checkpoint) -> StageResult:
    lines = _provided_lines(cp)
    if lines is None:
        return _blocked("scene_plan", cp, "no script lines in cp.data['script'] or cp.data['script_lines']")
    durations_raw = cp.data.get("scene_durations_s")
    durations: list[float] = []
    scenes: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        scene: dict[str, Any] = {"id": i, "line": line}
        if isinstance(durations_raw, list) and i < len(durations_raw):
            duration = _float_or_default(durations_raw[i], 0.0)
            if duration > 0:
                scene["duration_s"] = duration
                durations.append(duration)
        scenes.append(scene)
    cp.data["scene_plan"] = {"scenes": scenes}
    risk = _slideshow_risk(len(scenes), durations)
    cp.data["slideshow_risk"] = risk.score
    cp.data["slideshow_risk_detail"] = {"score": risk.score, "level": risk.level, "dimensions": risk.dimensions}
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


def assets_handler(cp: Checkpoint) -> StageResult:
    scenes = _dict_list(_data_dict(cp, "scene_plan").get("scenes"))
    return _assets_stage(cp, "assets", scenes, "asset", "scene")


def edit_handler(cp: Checkpoint) -> StageResult:
    profile_name = _str_or_none(cp.data.get("profile")) or "youtube_1080p"
    profile = get_profile(profile_name)
    fps = max(1, min(120, _int_or_default(cp.data.get("fps"), profile.fps if profile else 30)))
    width = _even_dim(_int_or_default(cp.data.get("width"), profile.width if profile else 1920))
    height = _even_dim(_int_or_default(cp.data.get("height"), profile.height if profile else 1080))
    seconds_per_asset = _float_or_default(cp.data.get("scene_duration_s"), 2.0)
    if seconds_per_asset <= 0:
        seconds_per_asset = 2.0
    assets = _existing_asset_entries(cp)
    usable = [p for p in assets if p.suffix.lower() in _IMAGE_SUFFIXES | _VIDEO_SUFFIXES]
    if not usable:
        return _blocked("edit", cp, "no downloaded asset files on disk (image/video) to build a timeline from")
    layers: list[Layer] = []
    durations: list[float] = []
    cursor = 0
    frames_each = max(1, round(seconds_per_asset * fps))
    for i, path in enumerate(usable):
        source: ImageSource | VideoSource = (
            ImageSource(asset=path.name)
            if path.suffix.lower() in _IMAGE_SUFFIXES
            else VideoSource(asset=path.name, audio=False)
        )
        layers.append(
            Layer(
                id=f"asset_{i}",
                start_f=cursor,
                end_f=cursor + frames_each,
                source=source,
                transform=Transform(width=1.0, height=1.0, fit="cover"),
            )
        )
        cursor += frames_each
        durations.append(frames_each / fps)
    words = _words_from_data(cp)
    timeline = Timeline(
        fps=fps,
        width=width,
        height=height,
        duration_f=cursor,
        layers=layers,
        captions=Captions(words=words) if words else None,
    )
    cp.data["timeline"] = timeline.model_dump(mode="json")
    risk = _slideshow_risk(len(layers), durations)
    cp.data["slideshow_risk"] = risk.score
    cp.data["slideshow_risk_detail"] = {"score": risk.score, "level": risk.level, "dimensions": risk.dimensions}
    cp.data["edit"] = {
        "profile": profile.name if profile else None,
        "timeline": cp.data["timeline"],
        "asset_refs": [p.name for p in usable],
        "note": "session catalog validation skipped: assets are files on disk, not session assets",
    }
    return StageResult(stage="edit", ok=True, data=cp.data)


def compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "final.mp4")


def avatar_script_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp) or "topic"
    return _script_result(cp, [f"Welcome to {topic}", f"Today we discuss {topic}"])


def avatar_select_handler(cp: Checkpoint) -> StageResult:
    provided = _data_dict(cp, "avatar")
    avatar_id = _str_or_none(cp.data.get("avatar_id")) or _str_or_none(provided.get("id")) or "avatar-1"
    cp.data["avatar"] = {
        "id": avatar_id,
        "voice_id": _str_or_none(provided.get("voice_id")) or "voice-1",
        "style": _str_or_none(provided.get("style")) or "professional",
        "scaffold": not provided and _str_or_none(cp.data.get("avatar_id")) is None,
        "note": "selection plan only; no avatar provider was called",
    }
    return StageResult(stage="avatar_select", ok=True, data=cp.data)


def avatar_voice_handler(cp: Checkpoint) -> StageResult:
    return _voice_clips_result(cp, "voice", "voice")


def avatar_lipsync_handler(cp: Checkpoint) -> StageResult:
    return _lipsync_result(cp, "lip_sync", "lip_sync")


def avatar_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "avatar_final.mp4")


HANDLERS: dict[str, Any] = {
    "research": research_handler,
    "proposal": proposal_handler,
    "script": script_handler,
    "scene_plan": scene_plan_handler,
    "assets": assets_handler,
    "edit": edit_handler,
    "compose": compose_handler,
}


def cinematic_research_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp)
    if topic is None:
        return _blocked("research", cp, "no topic in cp.data['topic']")
    hits, errors = _search_stock(topic, _int_or_default(cp.data.get("search_limit"), 5))
    cp.data["research"] = {"topic": topic, "references": hits, "hits": hits, "errors": errors, "mood": "cinematic"}
    return StageResult(stage="research", ok=True, data=cp.data)


def cinematic_concept_handler(cp: Checkpoint) -> StageResult:
    supplied = _data_dict(cp, "concept")
    if supplied:
        cp.data["concept"] = {**supplied, "scaffold": False, "note": "caller-supplied concept"}
        return StageResult(stage="concept", ok=True, data=cp.data)
    topic = _topic_or_none(cp) or "topic"
    # Deterministic concept ideas grounded in the topic (the same scaffold
    # paste_video uses; an env-configured LLM upgrades them when present).
    from vicp.core.reference import ReferenceAnalysis, env_llm, propose_concepts

    concepts = propose_concepts(ReferenceAnalysis(path="", facts={"topic": topic}), topic, llm=env_llm())
    top = concepts[0] if concepts else {}
    cp.data["concept"] = {
        "title": str(top.get("title") or f"{topic} trailer"),
        "logline": f"A cinematic take on {topic}",
        "tone": "epic",
        "keeps": list(top.get("keeps", []) or []),
        "changes": list(top.get("changes", []) or []),
        "alternatives": [str(concept.get("title", "")) for concept in concepts[1:]],
        "scaffold": False,
        "note": "concepts from the deterministic scaffold (or the configured LLM); "
        "supply cp.data['concept'] to override",
    }
    return StageResult(stage="concept", ok=True, data=cp.data)


def cinematic_storyboard_handler(cp: Checkpoint) -> StageResult:
    concept = _data_dict(cp, "concept")
    beats = [str(item) for item in concept.get("changes", []) or []] or ["the idea", "the detail", "the payoff"]
    shots: list[dict[str, Any]] = [
        {"id": 0, "desc": f"wide establishing: {concept.get('title') or 'the film'}", "duration_s": 3.0}
    ]
    shots += [
        {"id": i + 1, "desc": f"beat: {beat}", "duration_s": round(1.5 + 0.5 * ((i + 1) % 3), 2)}
        for i, beat in enumerate(beats[:6])
    ]
    shots.append({"id": len(shots), "desc": "title card", "duration_s": 2.0})
    cp.data["storyboard"] = {
        "shots": shots,
        "scaffold": False,
        "note": "shot list derived from the concept beats",
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def cinematic_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = _dict_list(_data_dict(cp, "storyboard").get("shots"))
    return _assets_stage(cp, "asset_gen", shots, "shot", "shot")


def cinematic_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "cinematic_final.mp4")


def clip_ingest_handler(cp: Checkpoint) -> StageResult:
    data = _analyze_source_scenes(cp)
    if data is None:
        return _blocked("ingest", cp, "no existing source media in cp.data['source'] for scene detection")
    cp.data["ingest"] = data
    return StageResult(stage="ingest", ok=True, data=cp.data)


def clip_rank_handler(cp: Checkpoint) -> StageResult:
    scene_list = _dict_list(_data_dict(cp, "ingest").get("scene_list"))
    ranges = [(float(s.get("start", 0) or 0), float(s.get("end", 0) or 0)) for s in scene_list]
    if not ranges:
        return _blocked("rank", cp, "no scenes from ingest to rank")
    cp.data["rank"] = {"candidates": _rank_ranges(ranges, _int_or_default(cp.data.get("rank_limit"), 5))}
    return StageResult(stage="rank", ok=True, data=cp.data)


def clip_cut_handler(cp: Checkpoint) -> StageResult:
    candidates = _dict_list(_data_dict(cp, "rank").get("candidates"))
    if not candidates:
        return _blocked("cut", cp, "no ranked candidates to cut")
    cp.data["cut"] = {"clips": [{"id": c.get("id"), "start": c.get("start"), "end": c.get("end")} for c in candidates]}
    return StageResult(stage="cut", ok=True, data=cp.data)


def clip_caption_handler(cp: Checkpoint) -> StageResult:
    words = _words_from_data(cp)
    if words is None:
        return _blocked("caption", cp, "no word timings; supply cp.data['words'] or transcript segments with words")
    clips = _dict_list(_data_dict(cp, "cut").get("clips"))
    cp.data["caption"] = {
        "words": [w.model_dump() for w in words],
        "clips": [{"id": c.get("id")} for c in clips],
    }
    return StageResult(stage="caption", ok=True, data=cp.data)


def clip_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "final.mp4")


def podcast_transcribe_handler(cp: Checkpoint) -> StageResult:
    # A caller transcript (from the stt tool) takes the shared transcript path;
    # otherwise the stage keeps its documented source-only audio analysis.
    if _transcript_segments(cp) is not None:
        return _transcript_result(cp, "transcribe")
    source = _existing_path(cp.data.get("source"))
    if source is None:
        return _blocked("transcribe", cp, "no existing source media in cp.data['source'] for audio analysis")
    analysis = analyze_audio(source)
    cp.data["transcribe"] = {
        "source": str(source),
        "duration_s": _media_duration_s(inspect_media(source)),
        "ok": analysis.ok,
        "lufs": analysis.lufs,
        "true_peak_db": analysis.true_peak_db,
        "clipping": analysis.clipping,
        "silence_ratio": analysis.silence_ratio,
        "errors": analysis.errors,
    }
    if not analysis.ok or analysis.lufs is None:
        return _blocked(
            "transcribe", cp, "audio analysis failed: " + "; ".join(analysis.errors or ["no loudness measured"])
        )
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def podcast_highlights_handler(cp: Checkpoint) -> StageResult:
    ranges = _non_silent_ranges(cp)
    if ranges is None:
        return _blocked("highlights", cp, "no existing source media in cp.data['source'] for highlight detection")
    if not ranges:
        return _blocked("highlights", cp, "no non-silent ranges detected in source")
    cp.data["highlights"] = _rank_ranges(ranges, _int_or_default(cp.data.get("rank_limit"), 8))
    return StageResult(stage="highlights", ok=True, data=cp.data)


def podcast_selects_handler(cp: Checkpoint) -> StageResult:
    highlights = _dict_list(cp.data.get("highlights"))
    if not highlights:
        return _blocked("selects", cp, "no highlights to select from")
    cp.data["selects"] = [{"id": h.get("id"), "start": h.get("start"), "end": h.get("end")} for h in highlights[:4]]
    return StageResult(stage="selects", ok=True, data=cp.data)


def _seed_asset_map(cp: Checkpoint, source: Path) -> None:
    """Register a seeded timeline's media so the compose stage can resolve it."""
    asset_map = cp.data.get("asset_map")
    if not isinstance(asset_map, dict):
        asset_map = {}
        cp.data["asset_map"] = asset_map
    asset_map[source.name] = str(source)


def _audiogram_size(aspect: str) -> tuple[int, int]:
    """Frame size for a ``W:H`` aspect label (short side 720; square on bad input)."""
    try:
        w, h = (int(part) for part in aspect.split(":", 1))
    except ValueError:
        return 720, 720
    if w <= 0 or h <= 0:
        return 720, 720
    short = 720
    if w >= h:
        return round(short * w / h), short
    return short, round(short * h / w)


def podcast_audiogram_handler(cp: Checkpoint) -> StageResult:
    source = _existing_path(cp.data.get("source"))
    aspect = _str_or_none(cp.data.get("audiogram_format")) or "1:1"
    if source is not None:
        # Real pixels: seed a visualizer timeline over the voice track so the
        # compose stage renders an audiogram instead of a plan.
        fps = _int_or_default(cp.data.get("fps"), 30)
        duration_f = max(1, round((_media_duration_s(inspect_media(source)) or 0.0) * fps))
        width, height = _audiogram_size(aspect)
        cp.data["timeline"] = {
            "width": width,
            "height": height,
            "duration_f": duration_f,
            "layers": [
                {
                    "id": "wave",
                    "start_f": 0,
                    "end_f": duration_f,
                    "source": {
                        "kind": "visualizer",
                        "asset": source.name,
                        "mode": "bars",
                        "bars": _int_or_default(cp.data.get("audiogram_bars"), 48),
                    },
                }
            ],
            "audio": [{"asset": source.name, "role": "voice", "start_f": 0}],
        }
        _seed_asset_map(cp, source)
        cp.data["audiogram"] = {
            "format": aspect,
            "waveform": True,
            "scaffold": False,
            "note": "visualizer timeline seeded over the voice track; compose renders it",
        }
        return StageResult(stage="audiogram", ok=True, data=cp.data)
    cp.data["audiogram"] = {
        "format": aspect,
        "waveform": True,
        "scaffold": True,
        "note": "audiogram layout plan only; supply cp.data['source'] to render via compose",
    }
    return StageResult(stage="audiogram", ok=True, data=cp.data)


def podcast_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "final.mp4")


def screen_demo_capture_handler(cp: Checkpoint) -> StageResult:
    source = _existing_path(cp.data.get("source")) or _existing_path(cp.data.get("capture_file"))
    if source is None:
        return _blocked(
            "capture", cp, "no existing screen recording in cp.data['source']; capture is not executed by this handler"
        )
    duration = _media_duration_s(inspect_media(source))
    fps = max(1, _int_or_default(cp.data.get("fps"), 30))
    cp.data["capture"] = {
        "source": str(source),
        "url": _str_or_none(cp.data.get("url")),
        "duration_s": duration,
        "frames": round(duration * fps),
        "estimated_frames": True,
    }
    return StageResult(stage="capture", ok=True, data=cp.data)


def screen_demo_cut_handler(cp: Checkpoint) -> StageResult:
    ranges = _non_silent_ranges(cp)
    if ranges is None:
        return _blocked("cut", cp, "no existing source media in cp.data['source'] for silence cutting")
    cp.data["cut"] = {
        "kept_ranges": [[start, end] for start, end in ranges],
        "kept_s": round(sum(end - start for start, end in ranges), 3),
    }
    return StageResult(stage="cut", ok=True, data=cp.data)


def screen_demo_zoom_handler(cp: Checkpoint) -> StageResult:
    regions = cp.data.get("focus_regions")
    source = _existing_path(cp.data.get("source"))
    if isinstance(regions, list) and regions and source is not None:
        # Real pixels: seed a timeline whose camera zooms into each focus region,
        # so the compose stage renders the pushes instead of a plan.
        fps = _int_or_default(cp.data.get("fps"), 30)
        info = inspect_media(source)
        duration_f = max(1, round((_media_duration_s(info) or 0.0) * fps))
        video = next((s for s in info.get("streams", []) or [] if s.get("codec_type") == "video"), None)
        keyframes: list[dict[str, Any]] = []
        for region in regions:
            if not isinstance(region, dict):
                continue
            keyframes.append(
                {
                    "f": max(0, min(duration_f, round(_float_or_default(region.get("t"), 0.0) * fps))),
                    "zoom": max(1.0, min(20.0, _float_or_default(region.get("zoom"), 2.0))),
                    "x": max(0.0, min(1.0, _float_or_default(region.get("x"), 0.5))),
                    "y": max(0.0, min(1.0, _float_or_default(region.get("y"), 0.5))),
                }
            )
        if not keyframes:
            return _blocked("zoom", cp, "focus_regions had no usable entries")
        cp.data["timeline"] = {
            "width": int((video or {}).get("width", 1920)),
            "height": int((video or {}).get("height", 1080)),
            "duration_f": duration_f,
            "layers": [
                {"id": "screen", "start_f": 0, "end_f": duration_f, "source": {"kind": "video", "asset": source.name}}
            ],
            "camera": {"zoom": 1.0, "x": 0.5, "y": 0.5, "keyframes": keyframes},
        }
        _seed_asset_map(cp, source)
        cp.data["zoom"] = {
            "keyframes": len(keyframes),
            "scaffold": False,
            "note": "camera keyframes seeded from focus_regions onto the source video",
        }
        return StageResult(stage="zoom", ok=True, data=cp.data)
    cp.data["zoom"] = {
        "focus_pushes": _int_or_default(cp.data.get("focus_pushes"), 5),
        "cursor_clicks": _int_or_default(cp.data.get("cursor_clicks"), 8),
        "scaffold": True,
        "note": "zoom plan only; no pixels were zoomed by this handler (supply focus_regions to render pushes)",
    }
    return StageResult(stage="zoom", ok=True, data=cp.data)


def screen_demo_captions_handler(cp: Checkpoint) -> StageResult:
    return _captions_result(cp, "captions", "step_chips")


def screen_demo_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "screen_demo.mp4")


def animation_research_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp)
    if topic is None:
        return _blocked("research", cp, "no topic in cp.data['topic']")
    hits, errors = _search_stock(topic, _int_or_default(cp.data.get("search_limit"), 5))
    cp.data["research"] = {
        "topic": topic,
        "hits": hits,
        "sources": hits,
        "errors": errors,
        "motion_style": "kinetic",
        "palette": "bold",
        "scaffold": True,
        "note": "motion_style/palette are template choices; hits are real stock search results",
    }
    return StageResult(stage="research", ok=True, data=cp.data)


def animation_storyboard_handler(cp: Checkpoint) -> StageResult:
    research = _data_dict(cp, "research")
    hits = _dict_list(research.get("hits"))
    topic = _str_or_none(research.get("topic")) or _topic_or_none(cp) or "the topic"
    shots: list[dict[str, Any]] = [{"id": 0, "type": "title", "desc": topic}]
    shots += [
        {"id": i + 1, "type": "kinetic_text", "desc": str(hit.get("title") or hit.get("url") or topic)}
        for i, hit in enumerate(hits[:4])
    ]
    shots.append({"id": len(shots), "type": "outro", "desc": "outro"})
    cp.data["storyboard"] = {
        "shots": shots,
        "scaffold": False,
        "note": "shot list derived from the research hits",
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def animation_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = _dict_list(_data_dict(cp, "storyboard").get("shots"))
    return _assets_stage(cp, "asset_gen", shots, "gfx", "shot")


def animation_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "animation.mp4")


def hybrid_source_ingest_handler(cp: Checkpoint) -> StageResult:
    data = _analyze_source_scenes(cp)
    if data is None:
        return _blocked("source_ingest", cp, "no existing source media in cp.data['source'] for scene detection")
    cp.data["source_ingest"] = data
    return StageResult(stage="source_ingest", ok=True, data=cp.data)


def hybrid_support_visuals_handler(cp: Checkpoint) -> StageResult:
    ingest = _data_dict(cp, "source_ingest")
    scene_list = _dict_list(ingest.get("scene_list"))
    source = _existing_path(ingest.get("source")) or _existing_path(cp.data.get("source"))
    if not scene_list or source is None:
        return _blocked("support_visuals", cp, "no ingested scenes to plan support visuals for")
    # Real overlays: a source layer plus one text label per detected scene,
    # seeded as a timeline so the compose stage renders them.
    fps = _int_or_default(cp.data.get("fps"), 30)
    info = inspect_media(source)
    streams = info.get("streams", []) or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    duration_f = max(1, round((_media_duration_s(info) or 0.0) * fps))
    layers: list[dict[str, Any]] = [
        {"id": "source", "start_f": 0, "end_f": duration_f, "source": {"kind": "video", "asset": source.name}}
    ]
    overlays: list[dict[str, Any]] = []
    for i, scene in enumerate(scene_list[:4]):
        start_f = max(0, round(_float_or_default(scene.get("start"), 0.0) * fps))
        end_f = max(start_f + 1, round(_float_or_default(scene.get("end"), start_f / fps + 1.0) * fps))
        layer_id = f"label-{i}"
        layers.append(
            {
                "id": layer_id,
                "start_f": start_f,
                "end_f": end_f,
                "source": {"kind": "text", "text": f"Scene {i + 1}", "size": 0.06},
                "transform": {"x": 0.18, "y": 0.9},
            }
        )
        overlays.append({"scene": i, "start_f": start_f, "end_f": end_f, "layer": layer_id})
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    cp.data["timeline"] = {
        "width": int((video or {}).get("width", 1920)),
        "height": int((video or {}).get("height", 1080)),
        "duration_f": max(layer["end_f"] for layer in layers),
        "layers": layers,
        "audio": [{"asset": source.name, "role": "voice", "start_f": 0}] if has_audio else [],
    }
    _seed_asset_map(cp, source)
    cp.data["support_visuals"] = overlays
    return StageResult(stage="support_visuals", ok=True, data=cp.data)


def hybrid_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "hybrid.mp4")


# Default palettes per character style (callers can override via cp.data['palette']).
_STYLE_PALETTES: dict[str, list[str]] = {
    "cartoon": ["#ffcc00", "#ff6688", "#333333", "#ffffff"],
    "ink": ["#111111", "#eeeeee", "#666666"],
    "pastel": ["#ffd1dc", "#c1e1ff", "#d5f5d5", "#333333"],
}


def character_animation_design_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterDesign

    name = _str_or_none(cp.data.get("character")) or "hero"
    style = _str_or_none(cp.data.get("style")) or "cartoon"
    supplied_palette = [str(entry) for entry in _data_list(cp, "palette")]
    design = CharacterDesign(
        id=name,
        name=name,
        palette=supplied_palette or _STYLE_PALETTES.get(style, _STYLE_PALETTES["cartoon"]),
        features={"style": style},
    )
    errors = design.validate()
    cp.data["character_design"] = {
        "id": design.id,
        "name": design.name,
        "style": style,
        "palette": design.palette,
        "features": design.features,
        "planned_sheet": f"{name}_sheet.svg",
        "errors": errors,
        "scaffold": False,
        "note": "validated design; the sheet itself is still a plan",
    }
    return StageResult(stage="character_design", ok=not errors, data=cp.data)


# Standard biped rig: part name -> (parent, pivot as fractions of the frame).
_RIG_TEMPLATE: tuple[tuple[str, str | None, tuple[float, float]], ...] = (
    ("root", None, (0.5, 0.9)),
    ("spine", "root", (0.5, 0.6)),
    ("head", "spine", (0.5, 0.35)),
    ("arm_l", "spine", (0.35, 0.55)),
    ("arm_r", "spine", (0.65, 0.55)),
    ("leg_l", "root", (0.42, 0.9)),
    ("leg_r", "root", (0.58, 0.9)),
)


def character_animation_rig_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import RigPart, RigPlan

    design = _data_dict(cp, "character_design")
    character_id = _str_or_none(design.get("id")) or _str_or_none(cp.data.get("character")) or "hero"
    rig = RigPlan(
        character_id=character_id,
        parts=[RigPart(name=name, parent=parent, pivot=pivot) for name, parent, pivot in _RIG_TEMPLATE],
        constraints={"root": "fixed"},
    )
    errors = rig.validate()
    cp.data["rig_plan"] = {
        "character_id": rig.character_id,
        "rig": "svg_rig",
        "parts": [{"name": part.name, "parent": part.parent, "pivot": list(part.pivot)} for part in rig.parts],
        "constraints": rig.constraints,
        "poses": ["idle", "walk", "talk"],
        "bones": len(rig.parts),
        "errors": errors,
        "scaffold": False,
        "note": "rig plan built from the standard biped template",
    }
    return StageResult(stage="rig_plan", ok=not errors, data=cp.data)


def character_animation_scene_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Action, ActionTimeline

    plan = _data_dict(cp, "rig_plan")
    character_id = _str_or_none(plan.get("character_id")) or "hero"
    fps = _int_or_default(cp.data.get("fps"), 30)
    duration_f = max(len(_RIG_TEMPLATE), _int_or_default(cp.data.get("duration_f"), fps * 4))
    cycle = ["idle", "walk", "talk"]
    step = max(1, duration_f // len(cycle))
    actions: list[Action] = []
    start = 0
    for i, pose in enumerate(cycle):
        end = duration_f if i == len(cycle) - 1 else start + step
        actions.append(Action(pose=pose, start_f=start, end_f=end))
        start = end
    timeline = ActionTimeline(character_id=character_id, actions=actions)
    errors = timeline.validate()
    cp.data["scene_plan"] = {
        "character_id": character_id,
        "scenes": [
            {"id": i, "action": action.pose, "start_f": action.start_f, "end_f": action.end_f}
            for i, action in enumerate(actions)
        ],
        "actions": [
            {"pose": action.pose, "start_f": action.start_f, "end_f": action.end_f, "ease": action.ease}
            for action in actions
        ],
        "fps": fps,
        "duration_f": duration_f,
        "errors": errors,
        "scaffold": False,
        "note": "action timeline built from the rig's pose set",
    }
    return StageResult(stage="scene_plan", ok=not errors, data=cp.data)


def character_animation_assets_handler(cp: Checkpoint) -> StageResult:
    rig_asset = _existing_path(cp.data.get("rig_asset"))
    if rig_asset is None:
        return _blocked("assets", cp, "no existing rig asset in cp.data['rig_asset']; assets are not generated here")
    scenes = _dict_list(_data_dict(cp, "scene_plan").get("scenes"))
    cp.data["assets"] = [{"scene": s.get("id"), "path": str(rig_asset), "rig_asset": rig_asset.name} for s in scenes]
    return StageResult(stage="assets", ok=True, data=cp.data)


def character_animation_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "character_animation.mp4")


AVATAR_HANDLERS: dict[str, Any] = {
    "script": avatar_script_handler,
    "avatar_select": avatar_select_handler,
    "voice": avatar_voice_handler,
    "lip_sync": avatar_lipsync_handler,
    "compose": avatar_compose_handler,
}


CHARACTER_ANIMATION_HANDLERS: dict[str, Any] = {
    "character_design": character_animation_design_handler,
    "rig_plan": character_animation_rig_handler,
    "scene_plan": character_animation_scene_handler,
    "assets": character_animation_assets_handler,
    "compose": character_animation_compose_handler,
}


ANIMATION_HANDLERS: dict[str, Any] = {
    "research": animation_research_handler,
    "storyboard": animation_storyboard_handler,
    "asset_gen": animation_asset_gen_handler,
    "compose": animation_compose_handler,
}


HYBRID_HANDLERS: dict[str, Any] = {
    "source_ingest": hybrid_source_ingest_handler,
    "support_visuals": hybrid_support_visuals_handler,
    "compose": hybrid_compose_handler,
}


PODCAST_HANDLERS: dict[str, Any] = {
    "transcribe": podcast_transcribe_handler,
    "highlights": podcast_highlights_handler,
    "selects": podcast_selects_handler,
    "audiogram": podcast_audiogram_handler,
    "compose": podcast_compose_handler,
}


SCREEN_DEMO_HANDLERS: dict[str, Any] = {
    "capture": screen_demo_capture_handler,
    "cut": screen_demo_cut_handler,
    "zoom": screen_demo_zoom_handler,
    "captions": screen_demo_captions_handler,
    "compose": screen_demo_compose_handler,
}


CLIP_FACTORY_HANDLERS: dict[str, Any] = {
    "ingest": clip_ingest_handler,
    "rank": clip_rank_handler,
    "cut": clip_cut_handler,
    "caption": clip_caption_handler,
    "compose": clip_compose_handler,
}


def localization_transcribe_handler(cp: Checkpoint) -> StageResult:
    return _transcript_result(cp, "transcribe")


def _segment_texts(segments: list[Any]) -> list[str]:
    """Spoken text of each usable transcript segment, in order."""
    return [str(seg["text"]) for seg in segments if isinstance(seg, dict) and seg.get("text")]


def localization_translate_handler(cp: Checkpoint) -> StageResult:
    translations = cp.data.get("translations")
    segments = _transcript_segments(cp) or []
    target = _str_or_none(cp.data.get("target_language")) or "es"
    if translations is None:
        texts = _segment_texts(segments)
        translated = (
            translate_segments(texts, _str_or_none(cp.data.get("source_language")) or "en", target) if texts else None
        )
        if translated is None:
            return _blocked(
                "translate",
                cp,
                "no translations in cp.data['translations'] and no MT engine/language pair available; "
                "supply translations or install the 'translate' extra with the language pair",
            )
        translations = translated
    cp.data["translate"] = {
        "target": target,
        "segments": len(segments),
        "translations": translations,
    }
    return StageResult(stage="translate", ok=True, data=cp.data)


def localization_tts_handler(cp: Checkpoint) -> StageResult:
    return _voice_clips_result(cp, "tts", "tts")


def localization_lipsync_handler(cp: Checkpoint) -> StageResult:
    return _lipsync_result(cp, "lipsync", "lipsync")


def localization_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "localized_final.mp4")


LOCALIZATION_HANDLERS: dict[str, Any] = {
    "transcribe": localization_transcribe_handler,
    "translate": localization_translate_handler,
    "tts": localization_tts_handler,
    "lipsync": localization_lipsync_handler,
    "compose": localization_compose_handler,
}


def talking_head_transcribe_handler(cp: Checkpoint) -> StageResult:
    return _transcript_result(cp, "transcribe")


def talking_head_selects_handler(cp: Checkpoint) -> StageResult:
    segments = _transcript_segments(cp)
    if not segments:
        return _blocked("selects", cp, "no transcript segments to select from")
    selects: list[dict[str, Any]] = []
    for i, segment in enumerate(segments[:6]):
        if isinstance(segment, dict):
            selects.append(
                {"index": i, "start": segment.get("start"), "end": segment.get("end"), "text": segment.get("text")}
            )
        else:
            selects.append({"index": i, "text": str(segment)})
    cp.data["selects"] = selects
    return StageResult(stage="selects", ok=True, data=cp.data)


def talking_head_grade_handler(cp: Checkpoint) -> StageResult:
    return _grade_result(cp, "grade", "cinematic")


def talking_head_captions_handler(cp: Checkpoint) -> StageResult:
    return _captions_result(cp, "captions", "word_by_word")


def talking_head_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "talking_head.mp4")


# Cap on local clips embedded into the corpus index (keeps the checkpoint JSON small).
_CORPUS_INDEX_LIMIT = 200


def documentary_montage_corpus_handler(cp: Checkpoint) -> StageResult:
    raw_dir = cp.data.get("corpus_dir")
    if raw_dir is not None:
        dir_path = _existing_dir(raw_dir)
        if dir_path is None:
            return _blocked("corpus", cp, f"corpus_dir is not an existing directory: {raw_dir}")
        media = sorted(p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in _MEDIA_SUFFIXES)
        # Index the local clips so the search stage can rank them by topic:
        # keyword-only without the optional CLIP extra, embeddings with it.
        from vicp.core.corpus.models import CorpusClip
        from vicp.core.corpus.search import CorpusIndex

        index = CorpusIndex()
        indexed = index.build(
            [
                CorpusClip(
                    source="local",
                    url=str(path),
                    title=path.stem,
                    tags=path.stem.replace("_", " ").replace("-", " ").split(),
                )
                for path in media[:_CORPUS_INDEX_LIMIT]
            ]
        )
        cp.data["corpus"] = {
            "sources": ["nasa", "wikimedia"],
            "clips": len(media),
            "indexed": indexed,
            "index_json": index.to_json(),
            "corpus_dir": str(dir_path),
            "note": "local media indexed in corpus_dir; stock sources are searched by the search stage",
        }
        return StageResult(stage="corpus", ok=True, data=cp.data)
    cp.data["corpus"] = {
        "sources": ["nasa", "wikimedia"],
        "clips": 0,
        "note": "no local corpus_dir configured; corpus stage lists searchable stock sources only",
    }
    return StageResult(stage="corpus", ok=True, data=cp.data)


def documentary_montage_search_handler(cp: Checkpoint) -> StageResult:
    topic = _topic_or_none(cp)
    if topic is None:
        return _blocked("search", cp, "no topic in cp.data['topic']")
    limit = _int_or_default(cp.data.get("search_limit"), 5)
    hits, errors = _search_stock(topic, limit)
    index_json = _data_dict(cp, "corpus").get("index_json")
    if isinstance(index_json, str) and index_json:
        from vicp.core.corpus.search import CorpusIndex

        local = CorpusIndex.from_json(index_json).search(topic, limit)
        hits = [{"source": "corpus", "url": clip.url, "title": clip.title, "tags": clip.tags} for clip in local] + hits
    cp.data["search"] = {"query": topic, "hits": hits, "count": len(hits), "errors": errors}
    return StageResult(stage="search", ok=True, data=cp.data)


def documentary_montage_select_handler(cp: Checkpoint) -> StageResult:
    search = _data_dict(cp, "search")
    hits = search.get("hits")
    if isinstance(hits, list):
        if not hits:
            return _blocked("select", cp, "no search hits to select from")
        cp.data["select"] = [
            {"id": i, "url": hit.get("url") if isinstance(hit, dict) else None} for i, hit in enumerate(hits[:5])
        ]
        return StageResult(stage="select", ok=True, data=cp.data)
    if isinstance(hits, int):
        # Legacy seeded shape: an integer hit count with no URLs to reference.
        cp.data["select"] = [{"id": i} for i in range(min(hits, 5))]
        return StageResult(stage="select", ok=True, data=cp.data)
    return _blocked("select", cp, "no search hits to select from")


# Named looks for the color_grade effect (lift, gamma, gain, temperature).
_GRADE_LOOKS: dict[str, dict[str, float]] = {
    "filmic": {"lift": 0.03, "gamma": 1.1, "gain": 0.95, "temperature": 0.05},
    "cinematic": {"lift": -0.02, "gamma": 1.05, "gain": 1.05, "temperature": -0.08},
    "warm": {"lift": 0.01, "gamma": 1.0, "gain": 1.02, "temperature": 0.25},
}


def _grade_result(cp: Checkpoint, stage: str, default_look: str) -> StageResult:
    """Apply a real color grade to every layer of a seeded timeline (plan otherwise)."""
    look = _str_or_none(cp.data.get("grade_look")) or default_look
    params = dict(_GRADE_LOOKS.get(look, _GRADE_LOOKS["filmic"]))
    for key in ("lift", "gamma", "gain", "temperature"):
        explicit = cp.data.get(f"grade_{key}")
        if isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
            params[key] = float(explicit)
    raw = cp.data.get("timeline")
    graded = 0
    if isinstance(raw, dict):
        for layer in raw.get("layers", []) or []:
            if isinstance(layer, dict):
                effects = layer.setdefault("effects", [])
                if isinstance(effects, list):
                    effects.append({"name": "color_grade", "params": dict(params)})
                    graded += 1
    cp.data["grade"] = {
        "look": look,
        "lut": _str_or_none(cp.data.get("lut")),
        "params": params,
        "layers": graded,
        "scaffold": graded == 0,
        "note": (
            "color_grade applied to every timeline layer; compose renders it"
            if graded
            else "grade plan only; supply cp.data['timeline'] to grade pixels"
        ),
    }
    return StageResult(stage=stage, ok=True, data=cp.data)


def documentary_montage_grade_handler(cp: Checkpoint) -> StageResult:
    return _grade_result(cp, "grade", "filmic")


def documentary_montage_compose_handler(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "doc_montage.mp4")


TALKING_HEAD_HANDLERS: dict[str, Any] = {
    "transcribe": talking_head_transcribe_handler,
    "selects": talking_head_selects_handler,
    "grade": talking_head_grade_handler,
    "captions": talking_head_captions_handler,
    "compose": talking_head_compose_handler,
}


DOCUMENTARY_MONTAGE_HANDLERS: dict[str, Any] = {
    "corpus": documentary_montage_corpus_handler,
    "search": documentary_montage_search_handler,
    "select": documentary_montage_select_handler,
    "grade": documentary_montage_grade_handler,
    "compose": documentary_montage_compose_handler,
}


CINEMATIC_HANDLERS: dict[str, Any] = {
    "research": cinematic_research_handler,
    "concept": cinematic_concept_handler,
    "storyboard": cinematic_storyboard_handler,
    "asset_gen": cinematic_asset_gen_handler,
    "compose": cinematic_compose_handler,
}


# --- Phase 3 polish handlers: audio mix, silence cut, auto-reframe ---
def audio_mix_handler(cp: Checkpoint) -> StageResult:
    """Plan a multi-track audio mix (ducking + fades) for the compose stage."""
    from vicp.core.audio_mixer import MixPlan, Track

    scaffold = "audio_tracks" not in cp.data
    tracks = cp.data.get("audio_tracks") or [
        {"path": "vo.wav", "gain_db": 0.0},
        {"path": "music.wav", "gain_db": -18.0, "duck_under": "vo", "duck_amount_db": -12.0},
    ]
    plan = MixPlan(
        tracks=[
            Track(
                path=str(t.get("path", "")),
                gain_db=float(t.get("gain_db", 0.0)),
                fade_in_s=float(t.get("fade_in_s", 0.0)),
                fade_out_s=float(t.get("fade_out_s", 0.0)),
                duck_under=t.get("duck_under"),
            )
            for t in tracks
        ]
    )
    cp.data["audio_mix"] = {
        "filter": plan.ffmpeg_filter(),
        "tracks": len(plan.tracks),
        "scaffold": scaffold,
        "note": (
            "default track names are placeholders; supply cp.data['audio_tracks'] with real paths"
            if scaffold
            else "mix planned from caller-provided audio_tracks"
        ),
    }
    return StageResult(stage="audio_mix", ok=True, data=cp.data)


def silence_cut_handler(cp: Checkpoint) -> StageResult:
    """Detect silence and record a cut plan for the edit stage."""
    source = cp.data.get("source")
    if _str_or_none(source) is not None and _existing_path(source) is None:
        cp.data["silence_cut"] = {"intervals": [], "kept_ranges": [], "error": f"source not found: {source}"}
        return _blocked("silence_cut", cp, f"source not found: {source}")
    duration = float(cp.data.get("duration_s", 0.0))
    intervals = detect_silence(source) if source else cp.data.get("silence_intervals", [])
    cp.data["silence_cut"] = {
        "intervals": intervals,
        "kept_ranges": cut_plan(intervals, duration) if duration else [],
    }
    return StageResult(stage="silence_cut", ok=True, data=cp.data)


def reframe_handler(cp: Checkpoint) -> StageResult:
    """Plan an auto-reframe crop to the target aspect."""
    from vicp.core.reframe import plan_reframe

    sw, sh = int(cp.data.get("src_width", 1920)), int(cp.data.get("src_height", 1080))
    dw, dh = int(cp.data.get("dst_width", 1080)), int(cp.data.get("dst_height", 1920))
    plan = plan_reframe(sw, sh, dw, dh)
    cp.data["reframe"] = {
        "src": [sw, sh],
        "dst": [dw, dh],
        "crop": [plan.crop_w, plan.crop_h, plan.crop_x, plan.crop_y],
        "ffmpeg_crop": plan.ffmpeg_crop(),
    }
    return StageResult(stage="reframe", ok=True, data=cp.data)


POLISH_HANDLERS: dict[str, Any] = {
    "audio_mix": audio_mix_handler,
    "silence_cut": silence_cut_handler,
    "reframe": reframe_handler,
}


# --- Analysis pipeline: scene detect, audio analysis, pacing, image metrics ---
def analyze_scenes_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source")
    existing = cp.data.get("scenes", {})
    if source:
        if _existing_path(source) is None:
            cp.data["scenes"] = {"count": 0, "scenes": [], "error": f"source not found: {source}"}
            return _blocked("scenes", cp, f"source not found: {source}")
        detection = detect_scenes(source)
        cp.data["scenes"] = {
            "count": detection.count,
            "scenes": [{"start": s.start_s, "end": s.end_s} for s in detection.scenes],
        }
    else:
        cp.data["scenes"] = existing or {"count": 0, "scenes": []}
    return StageResult(stage="scenes", ok=True, data=cp.data)


def analyze_audio_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source")
    if source and _existing_path(source) is None:
        cp.data["audio_analysis"] = {
            "ok": False,
            "lufs": None,
            "true_peak_db": None,
            "clipping": False,
            "silence_ratio": 0.0,
            "errors": [f"source not found: {source}"],
        }
        return _blocked("audio_analysis", cp, f"source not found: {source}")
    r = analyze_audio(source) if source else None
    cp.data["audio_analysis"] = {
        "ok": r.ok if r else False,
        "lufs": r.lufs if r else None,
        "true_peak_db": r.true_peak_db if r else None,
        "clipping": r.clipping if r else False,
        "silence_ratio": r.silence_ratio if r else 0.0,
    }
    return StageResult(stage="audio_analysis", ok=True, data=cp.data)


def analyze_pacing_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.pacing import analyze_pacing

    scenes = cp.data.get("scenes", {}).get("scenes", [])
    durations = [float(s.get("end", 0)) - float(s.get("start", 0)) for s in scenes]
    report = analyze_pacing(durations)
    cp.data["pacing"] = {
        "shots": report.shots,
        "avg_shot_s": report.avg_shot_s,
        "rhythm": report.rhythm,
        "issues": report.issues,
    }
    return StageResult(stage="pacing", ok=True, data=cp.data)


ANALYSIS_HANDLERS: dict[str, Any] = {
    "scenes": analyze_scenes_handler,
    "audio_analysis": analyze_audio_handler,
    "pacing": analyze_pacing_handler,
}


# --- Avatar pipeline: select avatar, voice, lip-sync, compose ---
def avatar_select_handler2(cp: Checkpoint) -> StageResult:
    from vicp.core.avatar import Avatar

    provided_provider = _str_or_none(cp.data.get("provider"))
    avatar = Avatar(
        id=_str_or_none(cp.data.get("avatar_id")) or "avatar-1", provider=provided_provider or "unspecified"
    )
    errors = avatar.validate()
    cp.data["avatar"] = {
        **avatar.__dict__,
        "valid": not errors,
        "errors": errors,
        "scaffold": provided_provider is None,
        "note": "avatar selection validated as a plan; no avatar provider was called",
    }
    return StageResult(stage="avatar_select", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_voice_handler2(cp: Checkpoint) -> StageResult:
    return _voice_clips_result(cp, "voice", "voice")


def avatar_lipsync_handler2(cp: Checkpoint) -> StageResult:
    from vicp.core.avatar import LipSyncPlan, estimate_duration_s

    raw_clips = _data_dict(cp, "voice").get("clips")
    entries: list[Any] = raw_clips if isinstance(raw_clips, list) else []
    clips = [str(path) for entry in entries if (path := _existing_path(entry)) is not None]
    if not clips:
        return _blocked(
            "lip_sync", cp, "no existing voice clips; supply clips via the voice stage (TTS is not run here)"
        )
    fps = _int_or_default(cp.data.get("fps"), 30)
    plan = LipSyncPlan(
        avatar_id=_str_or_none(_data_dict(cp, "avatar").get("id")) or "avatar-1",
        audio_asset=clips[0],
        start_f=0,
        end_f=_int_or_default(cp.data.get("duration_f"), fps * 5),
    )
    errors = plan.validate()
    cp.data["lip_sync"] = {
        **plan.__dict__,
        "duration_s": estimate_duration_s(plan, fps),
        "valid": not errors,
        "note": "lip-sync plan only; no lip-sync render was executed by this handler",
    }
    return StageResult(stage="lip_sync", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_compose_handler2(cp: Checkpoint) -> StageResult:
    return _render_compose(cp, "avatar_final.mp4")


# --- Character animation pipeline: design, rig, poses, actions, QA ---
def character_design_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterDesign

    design = CharacterDesign(
        id=_str_or_none(cp.data.get("character_id")) or "c1",
        name=_str_or_none(cp.data.get("character_name")) or "Hero",
        palette=cp.data.get("palette", ["#ffffff", "#111111"]),
    )
    errors = design.validate()
    cp.data["character_design"] = {**design.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="design", ok=not errors, message="; ".join(errors), data=cp.data)


def character_rig_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import RigPart, RigPlan

    parts = [RigPart(name=n) for n in cp.data.get("rig_parts", ["root", "torso", "head", "arm_l", "arm_r"])]
    rig = RigPlan(character_id=_data_dict(cp, "character_design").get("id", "c1"), parts=parts)
    errors = rig.validate()
    cp.data["rig"] = {
        "character_id": rig.character_id,
        "parts": [p.__dict__ for p in rig.parts],
        "valid": not errors,
        "errors": errors,
    }
    return StageResult(stage="rig", ok=not errors, message="; ".join(errors), data=cp.data)


def character_poses_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Pose, PoseLibrary

    names = cp.data.get("pose_names", ["idle", "walk", "wave"])
    poses = PoseLibrary(
        character_id=_data_dict(cp, "character_design").get("id", "c1"),
        poses=[Pose(name=n) for n in names],
    )
    cp.data["poses"] = {
        "character_id": poses.character_id,
        "poses": [p.__dict__ for p in poses.poses],
    }
    return StageResult(stage="poses", ok=True, data=cp.data)


def character_actions_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Action, ActionTimeline

    pose_names = [p["name"] for p in _dict_list(_data_dict(cp, "poses").get("poses"))] or ["idle"]
    fps = _int_or_default(cp.data.get("fps"), 30)
    actions = [Action(pose=name, start_f=i * fps, end_f=(i + 1) * fps) for i, name in enumerate(pose_names)]
    timeline = ActionTimeline(character_id=_data_dict(cp, "character_design").get("id", "c1"), actions=actions)
    errors = timeline.validate()
    cp.data["actions"] = {
        "character_id": timeline.character_id,
        "actions": [a.__dict__ for a in timeline.actions],
        "valid": not errors,
        "errors": errors,
    }
    return StageResult(stage="actions", ok=not errors, message="; ".join(errors), data=cp.data)


def character_qa_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterQA

    # Verdict is derived from earlier stages' validation flags, not asserted.
    failing = [
        key
        for key in ("character_design", "rig", "actions")
        if key in cp.data and _data_dict(cp, key).get("valid") is not True
    ]
    verdict = "fail" if failing else "pass"
    qa = CharacterQA(
        character_id=_data_dict(cp, "character_design").get("id", "c1"),
        verdict=verdict,
        notes=[f"stage {key} not valid" for key in failing],
    )
    errors = qa.validate()
    cp.data["character_qa"] = {**qa.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="qa", ok=verdict == "pass", message="; ".join(errors), data=cp.data)


AVATAR_ARTIFACT_HANDLERS: dict[str, Any] = {
    "avatar_select": avatar_select_handler2,
    "voice": avatar_voice_handler2,
    "lip_sync": avatar_lipsync_handler2,
    "compose": avatar_compose_handler2,
}


CHARACTER_HANDLERS: dict[str, Any] = {
    "design": character_design_handler,
    "rig": character_rig_handler,
    "poses": character_poses_handler,
    "actions": character_actions_handler,
    "qa": character_qa_handler,
}
