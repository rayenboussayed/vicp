"""Pipeline system: YAML manifests, stage director skills, checkpoint state."""

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    ANALYSIS_HANDLERS,
    ANIMATION_HANDLERS,
    AVATAR_ARTIFACT_HANDLERS,
    AVATAR_HANDLERS,
    CHARACTER_ANIMATION_HANDLERS,
    CHARACTER_HANDLERS,
    CINEMATIC_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    DOCUMENTARY_MONTAGE_HANDLERS,
    HANDLERS,
    HYBRID_HANDLERS,
    LOCALIZATION_HANDLERS,
    MUSIC_HANDLERS,
    PODCAST_HANDLERS,
    POLISH_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    TALKING_HEAD_HANDLERS,
    VLOG_HANDLERS,
)
from vicp.core.pipelines.manifest import PipelineManifest, Stage, load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

__all__ = [
    "ANALYSIS_HANDLERS",
    "ANIMATION_HANDLERS",
    "AVATAR_ARTIFACT_HANDLERS",
    "AVATAR_HANDLERS",
    "CHARACTER_ANIMATION_HANDLERS",
    "CHARACTER_HANDLERS",
    "CINEMATIC_HANDLERS",
    "CLIP_FACTORY_HANDLERS",
    "DOCUMENTARY_MONTAGE_HANDLERS",
    "HANDLERS",
    "HYBRID_HANDLERS",
    "LOCALIZATION_HANDLERS",
    "MUSIC_HANDLERS",
    "PODCAST_HANDLERS",
    "POLISH_HANDLERS",
    "SCREEN_DEMO_HANDLERS",
    "TALKING_HEAD_HANDLERS",
    "VLOG_HANDLERS",
    "Checkpoint",
    "CheckpointStore",
    "PipelineManifest",
    "PipelineRunner",
    "Stage",
    "StageResult",
    "load_manifest",
]
