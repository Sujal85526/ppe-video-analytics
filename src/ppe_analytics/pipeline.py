"""End-to-end real-time video analytics pipeline: grab -> detect -> track -> zone/PPE -> alert."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ppe_analytics.config import PipelineSettings
from ppe_analytics.detector import BaseDetector, create_detector, evaluate_ppe_compliance
from ppe_analytics.models import (
    FrameResult,
    StreamHealth,
    TrackedObject,
    ViolationEvent,
    ViolationType,
    ZoneConfig,
)
from ppe_analytics.stream import RTSPFrameGrabber
from ppe_analytics.tracker import AlertCooldownManager, MultiObjectTracker
from ppe_analytics.zones import ZoneChecker

logger = logging.getLogger(__name__)


class AlertBroadcaster:
    """Thread-safe fan-out broadcaster for async WebSocket alert subscribers."""

    def __init__(self, max_queue_size: int = 128) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[ViolationEvent]]] = []
        self._max_queue_size = max_queue_size

    def subscribe(self) -> asyncio.Queue[ViolationEvent]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[ViolationEvent] = asyncio.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[ViolationEvent]) -> None:
        with self._lock:
            self._subscribers = [(lp, q) for lp, q in self._subscribers if q is not queue]

    def publish(self, event: ViolationEvent) -> None:
        with self._lock:
            targets = list(self._subscribers)

        for loop, queue in targets:
            if loop.is_closed():
                continue

            def _put(q: asyncio.Queue[ViolationEvent] = queue, ev: ViolationEvent = event) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


def annotate_frame(
    frame: np.ndarray,
    *,
    zones: list[ZoneConfig],
    zone_checker: ZoneChecker,
    tracks: list[TrackedObject],
    alerts: list[ViolationEvent],
) -> np.ndarray:
    """Draw safety-zone polygons, tracked person boxes, and active violation badges."""
    canvas = frame.copy()
    frame_shape = canvas.shape[:2]

    for zone in zones:
        poly = zone_checker.resolve_polygon(zone, frame_shape=frame_shape)
        pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
        color = (0, 0, 220) if zone.restricted else (0, 180, 255)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
        if poly:
            lx, ly = int(poly[0][0]), max(18, int(poly[0][1]) - 6)
            cv2.putText(
                canvas,
                zone.name,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    violated_tracks: dict[int, list[str]] = {}
    for alert in alerts:
        violated_tracks.setdefault(alert.track_id, []).append(alert.violation_type.value)

    for track in tracks:
        x1, y1, x2, y2 = track.bbox.as_int_tuple()
        violations = violated_tracks.get(track.track_id)
        box_color = (0, 0, 255) if violations else (40, 200, 60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        label = f"ID {track.track_id} {track.class_name} {track.confidence:.2f}"
        if violations:
            label = f"{label} [{','.join(violations)}]"
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            box_color,
            2,
            cv2.LINE_AA,
        )

    return canvas


class PPEAnalyticsPipeline:
    """Orchestrates frame capture, detection, tracking, zone/PPE rules, and alerting."""

    def __init__(
        self,
        settings: PipelineSettings,
        *,
        detector: BaseDetector | None = None,
        grabber: RTSPFrameGrabber | None = None,
        tracker: MultiObjectTracker | None = None,
        zone_checker: ZoneChecker | None = None,
        cooldown_manager: AlertCooldownManager | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self._clock = clock
        self._zones = settings.resolved_zones()

        self.detector: BaseDetector = detector or create_detector(settings)
        self.grabber: RTSPFrameGrabber = grabber or RTSPFrameGrabber(
            settings.source,
            reconnect_initial_delay_s=settings.reconnect_initial_delay_s,
            reconnect_max_delay_s=settings.reconnect_max_delay_s,
            fps_window=settings.stream_fps_window,
        )
        self.tracker: MultiObjectTracker = tracker or MultiObjectTracker(
            backend=settings.tracker_backend,
            high_thresh=settings.track_high_thresh,
            low_thresh=settings.track_low_thresh,
            match_iou=settings.track_match_iou,
            max_age=settings.track_max_age,
        )
        self.zone_checker: ZoneChecker = zone_checker or ZoneChecker(self._zones)
        self.cooldown_manager: AlertCooldownManager = cooldown_manager or AlertCooldownManager(
            cooldown_seconds=settings.alert_cooldown_seconds,
            clock=clock,
        )

        self.broadcaster = AlertBroadcaster()
        self._alerts_lock = threading.Lock()
        self._recent_alerts: deque[ViolationEvent] = deque(maxlen=settings.max_recent_alerts)
        self._snapshot_index: dict[str, Path] = {}

        self._frame_index = 0
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def backend_name(self) -> str:
        return getattr(self.detector, "backend_name", "custom")

    def start(self) -> PPEAnalyticsPipeline:
        """Start the background RTSP grabber and analytics processing thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return self
        self._stop_event.clear()
        self.grabber.start()
        self._worker_thread = threading.Thread(
            target=self._run_loop,
            name="ppe-analytics-loop",
            daemon=True,
        )
        self._worker_thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        """Stop analytics processing and frame capture threads."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self.grabber.stop(timeout=timeout)

    def _run_loop(self) -> None:
        last_seq: int | None = None
        while not self._stop_event.is_set():
            frame, seq, _ = self.grabber.read_latest(wait_timeout_s=0.25, last_seq=last_seq)
            if frame is None:
                continue
            last_seq = seq
            try:
                self.process_frame(frame)
            except Exception:
                logger.exception("Error while processing frame %d", self._frame_index)
            if self.settings.loop_interval_ms > 0:
                self._stop_event.wait(timeout=self.settings.loop_interval_ms / 1000.0)

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        now: float | None = None,
    ) -> FrameResult:
        """Run detection, tracking, zone/PPE evaluation, and snapshot saving on one frame."""
        t0 = time.perf_counter()
        self._frame_index += 1
        frame_shape = frame.shape[:2]

        detections = self.detector.detect(frame)
        person_dets = [d for d in detections if d.class_name.lower() == "person"]
        tracks = self.tracker.update(person_dets)

        emitted: list[ViolationEvent] = []
        eval_ts = self._clock() if now is None else now

        for track in tracks:
            matched_zones = self.zone_checker.matching_zones(track.bbox, frame_shape=frame_shape)

            # If zones are configured, evaluate inside each matched zone.
            # If no zones are configured, evaluate global PPE compliance across the full frame.
            if self.zone_checker.zones:
                for zone in matched_zones:
                    if zone.restricted:
                        self._maybe_record_alert(
                            emitted=emitted,
                            track=track,
                            violation_type=ViolationType.ZONE_INTRUSION,
                            zone_id=zone.zone_id,
                            zone_name=zone.name,
                            now=eval_ts,
                        )
                    required = zone.required_ppe or self.settings.required_ppe
                    if required:
                        compliance = evaluate_ppe_compliance(
                            track.bbox,
                            detections,
                            required_ppe=required,
                            min_iou=self.settings.ppe_match_iou,
                            min_containment=self.settings.ppe_containment_threshold,
                        )
                        for vtype in compliance.missing_violations:
                            self._maybe_record_alert(
                                emitted=emitted,
                                track=track,
                                violation_type=vtype,
                                zone_id=zone.zone_id,
                                zone_name=zone.name,
                                now=eval_ts,
                            )
            else:
                compliance = evaluate_ppe_compliance(
                    track.bbox,
                    detections,
                    required_ppe=self.settings.required_ppe,
                    min_iou=self.settings.ppe_match_iou,
                    min_containment=self.settings.ppe_containment_threshold,
                )
                for vtype in compliance.missing_violations:
                    self._maybe_record_alert(
                        emitted=emitted,
                        track=track,
                        violation_type=vtype,
                        zone_id="global",
                        zone_name="Full Frame",
                        now=eval_ts,
                    )

        if emitted:
            annotated: np.ndarray | None = None
            if self.settings.save_snapshots:
                self.settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
                annotated = annotate_frame(
                    frame,
                    zones=self.zone_checker.zones,
                    zone_checker=self.zone_checker,
                    tracks=tracks,
                    alerts=emitted,
                )

            for alert in emitted:
                if annotated is not None:
                    snap_path = self.settings.snapshots_dir / f"{alert.alert_id}.jpg"
                    if cv2.imwrite(str(snap_path), annotated):
                        alert.snapshot_path = str(snap_path)
                        with self._alerts_lock:
                            self._snapshot_index[alert.alert_id] = snap_path

                with self._alerts_lock:
                    self._recent_alerts.appendleft(alert)
                self.broadcaster.publish(alert)

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return FrameResult(
            frame_index=self._frame_index,
            detections=detections,
            tracks=tracks,
            alerts=emitted,
            inference_ms=inference_ms,
        )

    def _maybe_record_alert(
        self,
        *,
        emitted: list[ViolationEvent],
        track: TrackedObject,
        violation_type: ViolationType,
        zone_id: str,
        zone_name: str,
        now: float,
    ) -> None:
        if not self.cooldown_manager.should_emit(
            track.track_id, violation_type, zone_id, now=now
        ):
            return
        emitted.append(
            ViolationEvent(
                track_id=track.track_id,
                violation_type=violation_type,
                zone_id=zone_id,
                zone_name=zone_name,
                confidence=track.confidence,
                bbox=track.bbox,
                metadata={"frame_index": self._frame_index},
            )
        )

    def recent_alerts(
        self,
        *,
        limit: int = 50,
        zone_id: str | None = None,
        violation_type: ViolationType | None = None,
    ) -> list[ViolationEvent]:
        with self._alerts_lock:
            items = list(self._recent_alerts)
        if zone_id is not None:
            items = [a for a in items if a.zone_id == zone_id]
        if violation_type is not None:
            items = [a for a in items if a.violation_type == violation_type]
        return items[: max(1, limit)]

    def get_snapshot_path(self, alert_id: str) -> Path | None:
        if not alert_id.isalnum():
            return None
        with self._alerts_lock:
            path = self._snapshot_index.get(alert_id)
        if path is not None and path.is_file():
            return path
        candidate = self.settings.snapshots_dir / f"{alert_id}.jpg"
        return candidate if candidate.is_file() else None

    def stream_health(self) -> StreamHealth:
        return self.grabber.health()
