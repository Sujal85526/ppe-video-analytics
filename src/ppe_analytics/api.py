"""FastAPI REST & WebSocket service for live PPE violation monitoring."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ppe_analytics import __version__
from ppe_analytics.config import PipelineSettings
from ppe_analytics.models import StreamHealth, ViolationEvent, ViolationType
from ppe_analytics.pipeline import PPEAnalyticsPipeline


class HealthResponse(BaseModel):
    status: str
    version: str
    backend: str
    tracker: str
    zones_configured: int
    recent_alerts_count: int
    stream: StreamHealth


def create_app(
    pipeline: PPEAnalyticsPipeline | None = None,
    *,
    settings: PipelineSettings | None = None,
    start_pipeline: bool = True,
) -> FastAPI:
    """Create a FastAPI application bound to an existing or lazily constructed pipeline."""
    resolved_settings = settings or (pipeline.settings if pipeline else PipelineSettings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_pipeline = pipeline or PPEAnalyticsPipeline(resolved_settings)
        app.state.pipeline = active_pipeline
        if start_pipeline:
            active_pipeline.start()
        try:
            yield
        finally:
            if start_pipeline:
                active_pipeline.stop()

    app = FastAPI(
        title="PPE Video Analytics API",
        version=__version__,
        description="Real-time RTSP/CCTV safety-zone intrusion & PPE compliance service.",
        lifespan=lifespan,
    )

    if pipeline is not None:
        app.state.pipeline = pipeline

    def _get_pipeline() -> PPEAnalyticsPipeline:
        active = getattr(app.state, "pipeline", None)
        if active is None:
            raise HTTPException(status_code=503, detail="Analytics pipeline is not initialized.")
        return active

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        active = _get_pipeline()
        stream = active.stream_health()
        status = "ok" if stream.connected or not stream.running else "degraded"
        return HealthResponse(
            status=status,
            version=__version__,
            backend=active.backend_name,
            tracker=active.tracker.active_backend,
            zones_configured=len(active.zone_checker.zones),
            recent_alerts_count=len(active.recent_alerts(limit=active.settings.max_recent_alerts)),
            stream=stream,
        )

    @app.get("/alerts", response_model=list[ViolationEvent])
    def get_alerts(
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        zone_id: Annotated[str | None, Query()] = None,
        violation_type: Annotated[ViolationType | None, Query()] = None,
    ) -> list[ViolationEvent]:
        active = _get_pipeline()
        return active.recent_alerts(limit=limit, zone_id=zone_id, violation_type=violation_type)

    @app.get("/snapshots/{alert_id}")
    def get_snapshot(alert_id: str) -> FileResponse:
        active = _get_pipeline()
        path = active.get_snapshot_path(alert_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Snapshot not found for alert '{alert_id}'.")
        return FileResponse(path=path, media_type="image/jpeg", filename=f"{alert_id}.jpg")

    @app.websocket("/ws/alerts")
    async def ws_alerts(websocket: WebSocket) -> None:
        active = _get_pipeline()
        await websocket.accept()
        queue = active.broadcaster.subscribe()
        try:
            while True:
                event = await queue.get()
                await websocket.send_json(event.model_dump(mode="json"))
        except WebSocketDisconnect:
            pass
        finally:
            active.broadcaster.unsubscribe(queue)

    return app


app = create_app()
