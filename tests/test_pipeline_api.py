"""Integration tests for PPEAnalyticsPipeline and FastAPI REST + WebSocket endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from ppe_analytics.api import create_app
from ppe_analytics.config import PipelineSettings
from ppe_analytics.detector import BaseDetector
from ppe_analytics.models import BoundingBox, Detection, ViolationType, ZoneConfig
from ppe_analytics.pipeline import PPEAnalyticsPipeline


class StubDetector(BaseDetector):
    backend_name = "stub"

    def __init__(self, detections: list[Detection]) -> None:
        self._detections = detections

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return list(self._detections)


def _build_test_pipeline(tmp_path: Path, detections: list[Detection]) -> PPEAnalyticsPipeline:
    zone = ZoneConfig(
        zone_id="crane_zone",
        name="Crane Exclusion Zone",
        polygon=[(0.0, 0.0), (640.0, 0.0), (640.0, 480.0), (0.0, 480.0)],
        normalized=False,
        restricted=True,
        required_ppe=["helmet", "vest"],
    )
    settings = PipelineSettings(
        source="mock://cam01",
        zones=[zone],
        alert_cooldown_seconds=60.0,
        snapshots_dir=tmp_path / "snapshots",
        save_snapshots=True,
    )
    return PPEAnalyticsPipeline(settings, detector=StubDetector(detections))


def test_pipeline_emits_deduplicated_alerts_and_saves_snapshot(tmp_path: Path) -> None:
    person = Detection(
        bbox=BoundingBox(x1=120, y1=100, x2=220, y2=360),
        confidence=0.92,
        class_id=0,
        class_name="person",
    )
    vest = Detection(
        bbox=BoundingBox(x1=135, y1=170, x2=205, y2=260),
        confidence=0.87,
        class_id=2,
        class_name="vest",
    )
    pipeline = _build_test_pipeline(tmp_path, [person, vest])
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1: restricted zone intrusion + missing helmet (vest is present)
    res1 = pipeline.process_frame(frame, now=10.0)
    assert len(res1.tracks) == 1
    types = {a.violation_type for a in res1.alerts}
    assert types == {ViolationType.ZONE_INTRUSION, ViolationType.MISSING_HELMET}
    assert all(a.snapshot_path is not None and Path(a.snapshot_path).is_file() for a in res1.alerts)

    # Frame 2 within cooldown: zero duplicate alerts emitted
    res2 = pipeline.process_frame(frame, now=25.0)
    assert res2.alerts == []

    # Frame 3 after 60s cooldown: alerts re-emit
    res3 = pipeline.process_frame(frame, now=80.0)
    assert {a.violation_type for a in res3.alerts} == {
        ViolationType.ZONE_INTRUSION,
        ViolationType.MISSING_HELMET,
    }


def test_fastapi_health_alerts_snapshots_and_websocket(tmp_path: Path) -> None:
    person = Detection(
        bbox=BoundingBox(x1=150, y1=120, x2=240, y2=350),
        confidence=0.91,
        class_id=0,
        class_name="person",
    )
    pipeline = _build_test_pipeline(tmp_path, [person])
    app = create_app(pipeline=pipeline, start_pipeline=False)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with TestClient(app) as client:
        # 1. Health endpoint
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "ok"
        assert body["backend"] == "stub"
        assert body["zones_configured"] == 1
        assert body["stream"]["source"] == "mock://cam01"

        # 2. Live WebSocket receives alerts published while connected
        with client.websocket_connect("/ws/alerts") as ws:
            res = pipeline.process_frame(frame, now=5.0)
            assert len(res.alerts) == 3  # zone_intrusion, missing_helmet, missing_vest

            received_ids: set[str] = set()
            for _ in range(3):
                msg = ws.receive_json()
                assert msg["zone_id"] == "crane_zone"
                received_ids.add(msg["alert_id"])
            assert received_ids == {a.alert_id for a in res.alerts}

        # 3. Alerts endpoint with filter
        alerts_resp = client.get(
            "/alerts", params={"zone_id": "crane_zone", "violation_type": "missing_helmet"}
        )
        assert alerts_resp.status_code == 200
        filtered = alerts_resp.json()
        assert len(filtered) == 1
        alert_id = filtered[0]["alert_id"]

        # 4. Snapshot endpoint returns JPEG bytes, rejects invalid/missing IDs
        snap_resp = client.get(f"/snapshots/{alert_id}")
        assert snap_resp.status_code == 200
        assert snap_resp.headers["content-type"] == "image/jpeg"
        assert len(snap_resp.content) > 100

        assert client.get("/snapshots/nonexistent123").status_code == 404
        assert client.get("/snapshots/..%2Fetc%2Fpasswd").status_code == 404
