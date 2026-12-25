"""Real-time RTSP/CCTV video analytics and PPE compliance detection pipeline."""

from ppe_analytics.config import PipelineSettings
from ppe_analytics.models import (
    BoundingBox,
    Detection,
    FrameResult,
    StreamHealth,
    TrackedObject,
    ViolationEvent,
    ViolationType,
    ZoneConfig,
)

__all__ = [
    "BoundingBox",
    "Detection",
    "FrameResult",
    "PipelineSettings",
    "StreamHealth",
    "TrackedObject",
    "ViolationEvent",
    "ViolationType",
    "ZoneConfig",
]

__version__ = "0.1.0"
