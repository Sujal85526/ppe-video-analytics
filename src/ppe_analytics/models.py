"""Core domain models for detections, tracks, zones, alerts, and stream health."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class ViolationType(StrEnum):
    """Supported safety and PPE violation categories."""

    MISSING_HELMET = "missing_helmet"
    MISSING_VEST = "missing_vest"
    ZONE_INTRUSION = "zone_intrusion"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def _validate_bounds(self) -> BoundingBox:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"Invalid bounding box coordinates: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def footpoint(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, self.y2)

    def intersection_area(self, other: BoundingBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        return (ix2 - ix1) * (iy2 - iy1)

    def iou(self, other: BoundingBox) -> float:
        inter = self.intersection_area(other)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def containment_of(self, inner: BoundingBox) -> float:
        """Fraction of `inner` box area contained within `self`."""
        if inner.area <= 0.0:
            return 0.0
        return self.intersection_area(inner) / inner.area

    def as_int_tuple(self) -> tuple[int, int, int, int]:
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))


class Detection(BaseModel):
    """Single object detection emitted by a detector backend."""

    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str


class TrackedObject(BaseModel):
    """Detection associated with a persistent multi-object track ID."""

    track_id: int
    bbox: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str
    hits: int = 1
    age: int = 1


class ZoneConfig(BaseModel):
    """Polygon safety zone definition."""

    zone_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    polygon: list[tuple[float, float]] = Field(min_length=3)
    normalized: bool = False
    restricted: bool = False
    required_ppe: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    anchor: Literal["footpoint", "center"] = "footpoint"


class ViolationEvent(BaseModel):
    """Deduplicated safety violation emitted by the analytics pipeline."""

    alert_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    track_id: int
    violation_type: ViolationType
    zone_id: str
    zone_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    snapshot_path: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class StreamHealth(BaseModel):
    """Operational telemetry for the decoupled RTSP frame grabber."""

    source: str
    connected: bool = False
    running: bool = False
    fps: float = 0.0
    frames_grabbed: int = 0
    frames_dropped: int = 0
    reconnect_count: int = 0
    frame_staleness_ms: float | None = None
    last_error: str | None = None


class FrameResult(BaseModel):
    """Per-frame analytics output returned by `PPEAnalyticsPipeline.process_frame`."""

    frame_index: int
    detections: list[Detection] = Field(default_factory=list)
    tracks: list[TrackedObject] = Field(default_factory=list)
    alerts: list[ViolationEvent] = Field(default_factory=list)
    inference_ms: float = 0.0
