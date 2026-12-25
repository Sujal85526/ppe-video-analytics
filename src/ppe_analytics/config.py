"""Pydantic configuration and YAML/JSON safety-zone loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ppe_analytics.models import ZoneConfig

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "helmet",
    2: "vest",
    3: "no_helmet",
    4: "no_vest",
}


class PipelineSettings(BaseSettings):
    """Runtime settings for the PPE video analytics pipeline and API."""

    model_config = SettingsConfigDict(
        env_prefix="PPE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Stream source: RTSP URL, local video file path, or webcam index ("0")
    source: str = Field(default="0", description="RTSP URL, video file path, or camera index.")
    reconnect_initial_delay_s: float = Field(default=0.5, gt=0.0)
    reconnect_max_delay_s: float = Field(default=15.0, gt=0.0)
    stream_fps_window: int = Field(default=30, ge=2)

    # Detector settings
    model_path: Path = Field(default=Path("models/ppe_yolo11s.onnx"))
    backend: Literal["auto", "ultralytics", "rtdetr", "onnx"] = "auto"
    device: str = Field(default="cpu", description="Execution device ('cpu', 'cuda:0', 'mps').")
    imgsz: int = Field(default=640, ge=160)
    conf_threshold: float = Field(default=0.35, ge=0.01, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.01, le=1.0)
    fp16: bool = Field(default=False, description="Enable FP16 inference when supported.")
    class_names: dict[int, str] = Field(default_factory=lambda: dict(DEFAULT_CLASS_NAMES))

    # PPE pairing and tracking
    required_ppe: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    ppe_match_iou: float = Field(default=0.05, ge=0.0, le=1.0)
    ppe_containment_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    tracker_backend: Literal["auto", "bytetrack", "iou"] = "auto"
    track_high_thresh: float = Field(default=0.5, ge=0.05, le=1.0)
    track_low_thresh: float = Field(default=0.15, ge=0.01, le=1.0)
    track_match_iou: float = Field(default=0.3, ge=0.05, le=1.0)
    track_max_age: int = Field(default=30, ge=1)

    # Safety zones and alert cooldowns
    zones_path: Path | None = Field(default=None, description="Optional YAML/JSON polygon zones.")
    zones: list[ZoneConfig] = Field(default_factory=list)
    alert_cooldown_seconds: float = Field(default=30.0, ge=0.0)
    max_recent_alerts: int = Field(default=500, ge=1)

    # Snapshots & API
    snapshots_dir: Path = Field(default=Path("snapshots"))
    save_snapshots: bool = True
    loop_interval_ms: float = Field(default=5.0, ge=0.0)
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @field_validator("required_ppe")
    @classmethod
    def _normalize_required_ppe(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]

    def resolved_zones(self) -> list[ZoneConfig]:
        """Return inline zones plus any zones loaded from `zones_path`."""
        loaded: list[ZoneConfig] = list(self.zones)
        if self.zones_path is not None:
            loaded.extend(load_zones_file(self.zones_path))
        return loaded

    def inferred_backend(self) -> Literal["ultralytics", "rtdetr", "onnx"]:
        """Resolve `backend='auto'` from the model file extension or filename."""
        if self.backend != "auto":
            return self.backend
        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            return "onnx"
        if "rtdetr" in self.model_path.stem.lower():
            return "rtdetr"
        return "ultralytics"


def load_zones_file(path: str | Path) -> list[ZoneConfig]:
    """Load polygon safety zones from a YAML or JSON configuration file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Zones config file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        payload = json.loads(raw_text)
    else:
        payload = yaml.safe_load(raw_text)

    if payload is None:
        return []
    raw_zones = payload.get("zones", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_zones, list):
        raise ValueError(f"Expected a list of zones in {file_path}")

    return [ZoneConfig.model_validate(item) for item in raw_zones]
