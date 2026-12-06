"""Pipeline system: YAML manifests, stage director skills, checkpoint state."""

from vicp.core.pipelines.checkpoint import Checkpoint, CheckpointStore
from vicp.core.pipelines.handlers import (
    AVATAR_HANDLERS,
    CINEMATIC_HANDLERS,
    CLIP_FACTORY_HANDLERS,
    DOCUMENTARY_MONTAGE_HANDLERS,
    HANDLERS,
    LOCALIZATION_HANDLERS,
    PODCAST_HANDLERS,
    SCREEN_DEMO_HANDLERS,
    TALKING_HEAD_HANDLERS,
)
from vicp.core.pipelines.manifest import PipelineManifest, Stage, load_manifest
from vicp.core.pipelines.runner import PipelineRunner, StageResult

__all__ = [
    "AVATAR_HANDLERS",
    "CINEMATIC_HANDLERS",
    "CLIP_FACTORY_HANDLERS",
    "DOCUMENTARY_MONTAGE_HANDLERS",
    "HANDLERS",
    "LOCALIZATION_HANDLERS",
    "PODCAST_HANDLERS",
    "SCREEN_DEMO_HANDLERS",
    "TALKING_HEAD_HANDLERS",
    "Checkpoint",
    "CheckpointStore",
    "PipelineManifest",
    "PipelineRunner",
    "Stage",
    "StageResult",
    "load_manifest",
]
