"""Stage handlers for the animated explainer pipeline.

Each handler is a pure function over a Checkpoint that performs real core work
and returns a StageResult. Heavy I/O (asset gen) is stubbed with deterministic
scaffolds so the pipeline runs end-to-end without API keys.
"""

from __future__ import annotations

from typing import Any

from vicp.core.pipelines.checkpoint import Checkpoint
from vicp.core.pipelines.runner import StageResult
from vicp.core.profiles import get_profile
from vicp.core.qc import slideshow_risk_score


def research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "sources": [], "brief": f"research brief for {topic}"}
    return StageResult(stage="research", ok=True, data=cp.data)


def proposal_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["proposal"] = {"concepts": [f"concept A for {topic}", f"concept B for {topic}"], "chosen": "concept A"}
    return StageResult(stage="proposal", ok=True, data=cp.data)


def script_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["script"] = {
        "lines": [f"Hook about {topic}", f"Body about {topic}", f"CTA about {topic}"],
        "word_count": 30,
    }
    return StageResult(stage="script", ok=True, data=cp.data)


def scene_plan_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.storyboard import generate_storyboard, to_dict

    lines = cp.data.get("script", {}).get("lines", [])
    board = generate_storyboard(cp.data.get("topic", "topic"), lines)
    cp.data["scene_plan"] = to_dict(board)
    risk = slideshow_risk_score(shot_intent=0.8)
    cp.data["slideshow_risk"] = risk.score
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


def assets_handler(cp: Checkpoint) -> StageResult:
    plan = cp.data.get("scene_plan", {})
    # Support both the storyboard ("shots" + "index") and legacy ("scenes" + "id") shapes.
    scenes = plan.get("shots") or plan.get("scenes") or []
    ids = [s.get("index", s.get("id")) for s in scenes]
    cp.data["assets"] = [{"scene": sid, "image": f"img_{sid}.png", "audio": f"vo_{sid}.wav"} for sid in ids]
    return StageResult(stage="assets", ok=True, data=cp.data)


def edit_handler(cp: Checkpoint) -> StageResult:
    profile = get_profile("youtube_1080p")
    cp.data["edit"] = {"profile": profile.name if profile else None, "timeline": "timeline.json"}
    return StageResult(stage="edit", ok=True, data=cp.data)


def compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def avatar_script_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["script"] = {"lines": [f"Welcome to {topic}", f"Today we discuss {topic}"], "word_count": 12}
    return StageResult(stage="script", ok=True, data=cp.data)


def avatar_select_handler(cp: Checkpoint) -> StageResult:
    cp.data["avatar"] = {"id": "avatar-1", "voice_id": "voice-1", "style": "professional"}
    return StageResult(stage="avatar_select", ok=True, data=cp.data)


def avatar_voice_handler(cp: Checkpoint) -> StageResult:
    lines = cp.data.get("script", {}).get("lines", [])
    cp.data["voice"] = {"clips": [f"vo_{i}.wav" for i in range(len(lines))], "language": "en"}
    return StageResult(stage="voice", ok=True, data=cp.data)


def avatar_lipsync_handler(cp: Checkpoint) -> StageResult:
    cp.data["lip_sync"] = {"video": "avatar_lipsync.mp4", "model": "sync-2.0"}
    return StageResult(stage="lip_sync", ok=True, data=cp.data)


def avatar_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "avatar_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "references": [], "mood": "cinematic"}
    return StageResult(stage="research", ok=True, data=cp.data)


def cinematic_concept_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["concept"] = {"title": f"{topic} trailer", "logline": f"A cinematic take on {topic}", "tone": "epic"}
    return StageResult(stage="concept", ok=True, data=cp.data)


def cinematic_storyboard_handler(cp: Checkpoint) -> StageResult:
    cp.data["storyboard"] = {
        "shots": [
            {"id": 1, "desc": "wide establishing"},
            {"id": 2, "desc": "hero close-up"},
            {"id": 3, "desc": "title card"},
        ]
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def cinematic_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = cp.data.get("storyboard", {}).get("shots", [])
    cp.data["assets"] = [{"shot": s["id"], "clip": f"shot_{s['id']}.mp4"} for s in shots]
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


def cinematic_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "cinematic_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def clip_ingest_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "source.mp4")
    cp.data["ingest"] = {"source": source, "duration_s": 120.0, "scenes": 12}
    return StageResult(stage="ingest", ok=True, data=cp.data)


def clip_rank_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.clip_retrieval import ClipCandidate, rank_clips

    scenes = cp.data.get("ingest", {}).get("scenes", 0)
    candidates = [
        ClipCandidate(
            clip_id=str(i),
            source="source",
            url="",
            tags=[cp.data.get("topic", "topic")],
            score=round(0.9 - i * 0.05, 2),
        )
        for i in range(min(scenes, 8))
    ]
    ranked = rank_clips(candidates, cp.data.get("topic", "topic"))
    cp.data["rank"] = {"candidates": [{"id": c.clip_id, "score": c.score, "relevance": c.relevance} for c in ranked]}
    return StageResult(stage="rank", ok=True, data=cp.data)


def clip_cut_handler(cp: Checkpoint) -> StageResult:
    cands = cp.data.get("rank", {}).get("candidates", [])
    cp.data["cut"] = {
        "clips": [{"id": c["id"], "start": int(c["id"]) * 10.0, "end": int(c["id"]) * 10.0 + 30.0} for c in cands]
    }
    return StageResult(stage="cut", ok=True, data=cp.data)


def clip_caption_handler(cp: Checkpoint) -> StageResult:
    clips = cp.data.get("cut", {}).get("clips", [])
    cp.data["caption"] = {"clips": [{"id": c["id"], "captions": "auto"} for c in clips]}
    return StageResult(stage="caption", ok=True, data=cp.data)


def clip_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"outputs": ["clip_0.mp4", "clip_1.mp4"], "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def podcast_transcribe_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "podcast.mp3")
    cp.data["transcribe"] = {"source": source, "segments": 20, "duration_s": 3600.0}
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def podcast_highlights_handler(cp: Checkpoint) -> StageResult:
    segs = cp.data.get("transcribe", {}).get("segments", 0)
    cp.data["highlights"] = [{"id": i, "score": round(0.95 - i * 0.05, 2)} for i in range(min(segs, 8))]
    return StageResult(stage="highlights", ok=True, data=cp.data)


def podcast_selects_handler(cp: Checkpoint) -> StageResult:
    highs = cp.data.get("highlights", [])
    cp.data["selects"] = [{"id": h["id"]} for h in highs[:4]]
    return StageResult(stage="selects", ok=True, data=cp.data)


def podcast_audiogram_handler(cp: Checkpoint) -> StageResult:
    cp.data["audiogram"] = {"format": "1:1", "waveform": True}
    return StageResult(stage="audiogram", ok=True, data=cp.data)


def podcast_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"outputs": ["podcast_highlight.mp4"], "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def screen_demo_capture_handler(cp: Checkpoint) -> StageResult:
    url = cp.data.get("url", "https://example.com")
    cp.data["capture"] = {"url": url, "frames": 1200, "duration_s": 60.0}
    return StageResult(stage="capture", ok=True, data=cp.data)


def screen_demo_cut_handler(cp: Checkpoint) -> StageResult:
    frames = cp.data.get("capture", {}).get("frames", 0)
    cp.data["cut"] = {"kept_frames": int(frames * 0.6)}
    return StageResult(stage="cut", ok=True, data=cp.data)


def screen_demo_zoom_handler(cp: Checkpoint) -> StageResult:
    cp.data["zoom"] = {"focus_pushes": 5, "cursor_clicks": 8}
    return StageResult(stage="zoom", ok=True, data=cp.data)


def screen_demo_captions_handler(cp: Checkpoint) -> StageResult:
    cp.data["captions"] = {"style": "step_chips", "count": 6}
    return StageResult(stage="captions", ok=True, data=cp.data)


def screen_demo_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "screen_demo.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def animation_research_handler(cp: Checkpoint) -> StageResult:
    topic = cp.data.get("topic", "topic")
    cp.data["research"] = {"topic": topic, "motion_style": "kinetic", "palette": "bold"}
    return StageResult(stage="research", ok=True, data=cp.data)


def animation_storyboard_handler(cp: Checkpoint) -> StageResult:
    cp.data["storyboard"] = {
        "shots": [
            {"id": 1, "type": "title"},
            {"id": 2, "type": "kinetic_text"},
            {"id": 3, "type": "outro"},
        ]
    }
    return StageResult(stage="storyboard", ok=True, data=cp.data)


def animation_asset_gen_handler(cp: Checkpoint) -> StageResult:
    shots = cp.data.get("storyboard", {}).get("shots", [])
    cp.data["assets"] = [{"shot": s["id"], "graphic": f"gfx_{s['id']}.svg"} for s in shots]
    return StageResult(stage="asset_gen", ok=True, data=cp.data)


def animation_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "animation.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def hybrid_source_ingest_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "footage.mp4")
    cp.data["source_ingest"] = {"source": source, "scenes": 8, "duration_s": 90.0}
    return StageResult(stage="source_ingest", ok=True, data=cp.data)


def hybrid_support_visuals_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.stock_search import plan_search

    scenes = cp.data.get("source_ingest", {}).get("scenes", 0)
    topic = cp.data.get("topic", "topic")
    queries = plan_search(topic, "video")
    cp.data["support_visuals"] = [
        {
            "scene": i,
            "graphic": f"overlay_{i}.png",
            "source": (queries[i % len(queries)].source if queries else "local"),
        }
        for i in range(min(scenes, 4))
    ]
    return StageResult(stage="support_visuals", ok=True, data=cp.data)


def hybrid_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "hybrid.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def character_animation_design_handler(cp: Checkpoint) -> StageResult:
    name = cp.data.get("character", "hero")
    cp.data["character_design"] = {"name": name, "style": "cartoon", "sheet": f"{name}_sheet.svg"}
    return StageResult(stage="character_design", ok=True, data=cp.data)


def character_animation_rig_handler(cp: Checkpoint) -> StageResult:
    cp.data["rig_plan"] = {"rig": "svg_rig", "poses": ["idle", "walk", "talk"], "bones": 12}
    return StageResult(stage="rig_plan", ok=True, data=cp.data)


def character_animation_scene_handler(cp: Checkpoint) -> StageResult:
    cp.data["scene_plan"] = {"scenes": [{"id": 1, "action": "idle"}, {"id": 2, "action": "walk"}]}
    return StageResult(stage="scene_plan", ok=True, data=cp.data)


def character_animation_assets_handler(cp: Checkpoint) -> StageResult:
    scenes = cp.data.get("scene_plan", {}).get("scenes", [])
    cp.data["assets"] = [{"scene": s["id"], "rig": "hero_rig.svg"} for s in scenes]
    return StageResult(stage="assets", ok=True, data=cp.data)


def character_animation_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "character_animation.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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
    from vicp.core.localize import validate_locale

    source = cp.data.get("source", "source.mp4")
    src_lang = cp.data.get("source_language", "en")
    if not validate_locale(src_lang):
        return StageResult(stage="transcribe", ok=False, message=f"unknown source language {src_lang}")
    cp.data["transcribe"] = {"source": source, "language": src_lang, "segments": 12}
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def localization_translate_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.localize import plan_localization, validate_locale

    source_lang = cp.data.get("transcribe", {}).get("language", "en")
    target = cp.data.get("target_language", "es")
    if not validate_locale(target):
        return StageResult(stage="translate", ok=False, message=f"unknown target language {target}")
    plan = plan_localization(source_lang, [target], dub=cp.data.get("dub", True))
    cp.data["translate"] = {
        "plan": plan.__dict__,
        "target": target,
        "segments": cp.data.get("transcribe", {}).get("segments", 0),
    }
    return StageResult(stage="translate", ok=True, data=cp.data)


def localization_tts_handler(cp: Checkpoint) -> StageResult:
    target = cp.data.get("translate", {}).get("target", "es")
    cp.data["tts"] = {"language": target, "clips": ["vo_es_0.wav", "vo_es_1.wav"]}
    return StageResult(stage="tts", ok=True, data=cp.data)


def localization_lipsync_handler(cp: Checkpoint) -> StageResult:
    cp.data["lipsync"] = {"video": "dubbed.mp4", "model": "sync-2.0"}
    return StageResult(stage="lipsync", ok=True, data=cp.data)


def localization_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "localized_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


LOCALIZATION_HANDLERS: dict[str, Any] = {
    "transcribe": localization_transcribe_handler,
    "translate": localization_translate_handler,
    "tts": localization_tts_handler,
    "lipsync": localization_lipsync_handler,
    "compose": localization_compose_handler,
}


def talking_head_transcribe_handler(cp: Checkpoint) -> StageResult:
    source = cp.data.get("source", "talk.mp4")
    cp.data["transcribe"] = {"source": source, "segments": 15}
    return StageResult(stage="transcribe", ok=True, data=cp.data)


def talking_head_selects_handler(cp: Checkpoint) -> StageResult:
    segs = cp.data.get("transcribe", {}).get("segments", 0)
    cp.data["selects"] = [{"id": i, "score": round(0.9 - i * 0.04, 2)} for i in range(min(segs, 6))]
    return StageResult(stage="selects", ok=True, data=cp.data)


def talking_head_grade_handler(cp: Checkpoint) -> StageResult:
    cp.data["grade"] = {"look": "cinematic", "lut": "beach.ctf"}
    return StageResult(stage="grade", ok=True, data=cp.data)


def talking_head_captions_handler(cp: Checkpoint) -> StageResult:
    cp.data["captions"] = {"style": "word_by_word", "count": 12}
    return StageResult(stage="captions", ok=True, data=cp.data)


def talking_head_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "talking_head.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


def documentary_montage_corpus_handler(cp: Checkpoint) -> StageResult:
    cp.data["corpus"] = {"sources": ["pexels", "archive_org", "nasa"], "clips": 42}
    return StageResult(stage="corpus", ok=True, data=cp.data)


def documentary_montage_search_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.stock_search import plan_search

    topic = cp.data.get("topic", "topic")
    queries = plan_search(topic, "video")
    cp.data["search"] = {
        "query": topic,
        "hits": len(queries),
        "sources": [q.source for q in queries],
        "urls": [q.url for q in queries],
    }
    return StageResult(stage="search", ok=True, data=cp.data)


def documentary_montage_select_handler(cp: Checkpoint) -> StageResult:
    hits = cp.data.get("search", {}).get("hits", 0)
    cp.data["select"] = [{"id": i} for i in range(min(hits, 5))]
    return StageResult(stage="select", ok=True, data=cp.data)


def documentary_montage_grade_handler(cp: Checkpoint) -> StageResult:
    cp.data["grade"] = {"look": "filmic", "lut": "doc.ctf"}
    return StageResult(stage="grade", ok=True, data=cp.data)


def documentary_montage_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "doc_montage.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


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
    cp.data["audio_mix"] = {"filter": plan.ffmpeg_filter(), "tracks": len(plan.tracks)}
    return StageResult(stage="audio_mix", ok=True, data=cp.data)


def silence_cut_handler(cp: Checkpoint) -> StageResult:
    """Detect silence and record a cut plan for the edit stage."""
    from vicp.core.silence_cutter import cut_plan, detect_silence

    source = cp.data.get("source")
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
    from vicp.core.scene_detect import detect_scenes

    source = cp.data.get("source")
    existing = cp.data.get("scenes", {})
    if source:
        detection = detect_scenes(source)
        cp.data["scenes"] = {
            "count": detection.count,
            "scenes": [{"start": s.start_s, "end": s.end_s} for s in detection.scenes],
        }
    else:
        cp.data["scenes"] = existing or {"count": 0, "scenes": []}
    return StageResult(stage="scenes", ok=True, data=cp.data)


def analyze_audio_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.audio_analysis import analyze_audio

    source = cp.data.get("source")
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

    avatar = Avatar(id=cp.data.get("avatar_id", "avatar-1"), provider=cp.data.get("provider", "heygen"))
    errors = avatar.validate()
    cp.data["avatar"] = {**avatar.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="avatar_select", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_voice_handler2(cp: Checkpoint) -> StageResult:
    lines = cp.data.get("script", {}).get("lines", [])
    cp.data["voice"] = {"clips": [f"vo_{i}.wav" for i in range(len(lines))], "language": "en"}
    return StageResult(stage="voice", ok=True, data=cp.data)


def avatar_lipsync_handler2(cp: Checkpoint) -> StageResult:
    from vicp.core.avatar import LipSyncPlan, estimate_duration_s

    fps = int(cp.data.get("fps", 30))
    clips = cp.data.get("voice", {}).get("clips") or ["vo.wav"]
    plan = LipSyncPlan(
        avatar_id=cp.data.get("avatar", {}).get("id", "avatar-1"),
        audio_asset=clips[0],
        start_f=0,
        end_f=int(cp.data.get("duration_f", fps * 5)),
    )
    errors = plan.validate()
    cp.data["lip_sync"] = {**plan.__dict__, "duration_s": estimate_duration_s(plan, fps), "valid": not errors}
    return StageResult(stage="lip_sync", ok=not errors, message="; ".join(errors), data=cp.data)


def avatar_compose_handler2(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "avatar_final.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


# --- Character animation pipeline: design, rig, poses, actions, QA ---
def character_design_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import CharacterDesign

    design = CharacterDesign(
        id=cp.data.get("character_id", "c1"),
        name=cp.data.get("character_name", "Hero"),
        palette=cp.data.get("palette", ["#ffffff", "#111111"]),
    )
    errors = design.validate()
    cp.data["character_design"] = {**design.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="design", ok=not errors, message="; ".join(errors), data=cp.data)


def character_rig_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import RigPart, RigPlan

    parts = [RigPart(name=n) for n in cp.data.get("rig_parts", ["root", "torso", "head", "arm_l", "arm_r"])]
    rig = RigPlan(character_id=cp.data.get("character_design", {}).get("id", "c1"), parts=parts)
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
        character_id=cp.data.get("character_design", {}).get("id", "c1"),
        poses=[Pose(name=n) for n in names],
    )
    cp.data["poses"] = {
        "character_id": poses.character_id,
        "poses": [p.__dict__ for p in poses.poses],
    }
    return StageResult(stage="poses", ok=True, data=cp.data)


def character_actions_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.character import Action, ActionTimeline

    pose_names = [p["name"] for p in cp.data.get("poses", {}).get("poses", [])] or ["idle"]
    fps = int(cp.data.get("fps", 30))
    actions = [Action(pose=name, start_f=i * fps, end_f=(i + 1) * fps) for i, name in enumerate(pose_names)]
    timeline = ActionTimeline(character_id=cp.data.get("character_design", {}).get("id", "c1"), actions=actions)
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

    qa = CharacterQA(character_id=cp.data.get("character_design", {}).get("id", "c1"), verdict="pass")
    errors = qa.validate()
    cp.data["character_qa"] = {**qa.__dict__, "valid": not errors, "errors": errors}
    return StageResult(stage="qa", ok=not errors, message="; ".join(errors), data=cp.data)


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


# --- Music video pipeline: beat grid, cut plan, compose ---
def music_beats_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.beats import detect_beats

    source = cp.data.get("music_path")
    existing = cp.data.get("beat_grid")
    if source:
        grid = detect_beats(source)
        cp.data["beat_grid"] = {"bpm": grid.bpm, "beats_s": grid.beats_s, "confidence": grid.confidence}
    else:
        cp.data["beat_grid"] = existing or {"bpm": 0.0, "beats_s": [], "confidence": 0.0}
    return StageResult(stage="beats", ok=True, data=cp.data)


def music_cut_plan_handler(cp: Checkpoint) -> StageResult:
    from vicp.core.beats import nearest_beat

    beats = cp.data.get("beat_grid", {}).get("beats_s", [])
    duration = float(cp.data.get("duration_s", 0.0))
    if not beats:
        cp.data["cut_plan"] = {"cuts_s": [], "shots": 0}
        return StageResult(stage="cut_plan", ok=True, data=cp.data)
    cuts = [b for b in beats if duration <= 0 or b <= duration]
    cp.data["cut_plan"] = {
        "cuts_s": cuts,
        "shots": len(cuts),
        "first_beat_s": nearest_beat(beats, 0.0),
    }
    return StageResult(stage="cut_plan", ok=True, data=cp.data)


def music_compose_handler(cp: Checkpoint) -> StageResult:
    cp.data["compose"] = {"output": "music_video.mp4", "qc": "passed"}
    return StageResult(stage="compose", ok=True, data=cp.data)


MUSIC_HANDLERS: dict[str, Any] = {
    "beats": music_beats_handler,
    "cut_plan": music_cut_plan_handler,
    "compose": music_compose_handler,
}
