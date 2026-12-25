"""Multi-object tracking (ByteTrack / IoU-Kalman fallback) and alert cooldown manager."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ppe_analytics.models import BoundingBox, Detection, TrackedObject, ViolationType


@dataclass
class _TrackState:
    track_id: int
    bbox: BoundingBox
    confidence: float
    class_id: int
    class_name: str
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    age: int = 1
    missed: int = 0

    def predict(self) -> BoundingBox:
        """Constant-velocity center shift prediction for the next frame."""
        cx, cy = self.bbox.center
        w = self.bbox.width
        h = self.bbox.height
        ncx = cx + self.vx
        ncy = cy + self.vy
        return BoundingBox(
            x1=ncx - w * 0.5,
            y1=ncy - h * 0.5,
            x2=ncx + w * 0.5,
            y2=ncy + h * 0.5,
        )

    def update(self, det: Detection, alpha: float = 0.6) -> None:
        old_cx, old_cy = self.bbox.center
        new_cx, new_cy = det.bbox.center
        self.vx = alpha * (new_cx - old_cx) + (1.0 - alpha) * self.vx
        self.vy = alpha * (new_cy - old_cy) + (1.0 - alpha) * self.vy
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.hits += 1
        self.age += 1
        self.missed = 0


def _greedy_iou_match(
    tracks: list[_TrackState],
    detections: list[Detection],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match predicted track boxes against detections by descending IoU."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    predicted = [t.predict() for t in tracks]
    pairs: list[tuple[float, int, int]] = []
    for t_idx, pbox in enumerate(predicted):
        for d_idx, det in enumerate(detections):
            if tracks[t_idx].class_id != det.class_id:
                continue
            score = pbox.iou(det.bbox)
            if score >= iou_threshold:
                pairs.append((score, t_idx, d_idx))

    pairs.sort(key=lambda item: item[0], reverse=True)
    matched: list[tuple[int, int]] = []
    used_tracks: set[int] = set()
    used_dets: set[int] = set()

    for _, t_idx, d_idx in pairs:
        if t_idx in used_tracks or d_idx in used_dets:
            continue
        used_tracks.add(t_idx)
        used_dets.add(d_idx)
        matched.append((t_idx, d_idx))

    unmatched_tracks = [i for i in range(len(tracks)) if i not in used_tracks]
    unmatched_dets = [i for i in range(len(detections)) if i not in used_dets]
    return matched, unmatched_tracks, unmatched_dets


class IoUByteTracker:
    """Lightweight two-stage (high/low confidence) ByteTrack-style tracker.

    Stage 1 matches high-confidence detections against existing tracks.
    Stage 2 recovers occluded tracks using low-confidence detections before expiring them.
    """

    def __init__(
        self,
        *,
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        match_iou: float = 0.3,
        max_age: int = 30,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.max_age = max_age
        self._tracks: list[_TrackState] = []
        self._next_id: int = 1

    def update(self, detections: list[Detection]) -> list[TrackedObject]:
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: match high-confidence detections
        matched_hi, unmatched_t_idx, unmatched_hi_idx = _greedy_iou_match(
            self._tracks, high_dets, self.match_iou
        )
        active_indices: set[int] = set()
        for t_idx, d_idx in matched_hi:
            self._tracks[t_idx].update(high_dets[d_idx])
            active_indices.add(t_idx)

        # Stage 2: recover remaining tracks with low-confidence detections
        remaining_tracks = [self._tracks[i] for i in unmatched_t_idx]
        matched_lo, still_unmatched_rel, _ = _greedy_iou_match(
            remaining_tracks, low_dets, max(0.15, self.match_iou * 0.7)
        )
        for rel_t_idx, d_idx in matched_lo:
            orig_t_idx = unmatched_t_idx[rel_t_idx]
            self._tracks[orig_t_idx].update(low_dets[d_idx])
            active_indices.add(orig_t_idx)

        # Age unmatched tracks
        for rel_t_idx in still_unmatched_rel:
            orig_t_idx = unmatched_t_idx[rel_t_idx]
            self._tracks[orig_t_idx].missed += 1
            self._tracks[orig_t_idx].age += 1

        # Create new tracks for unmatched high-confidence detections
        for d_idx in unmatched_hi_idx:
            det = high_dets[d_idx]
            state = _TrackState(
                track_id=self._next_id,
                bbox=det.bbox,
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
            )
            self._next_id += 1
            self._tracks.append(state)
            active_indices.add(len(self._tracks) - 1)

        outputs = [
            TrackedObject(
                track_id=self._tracks[i].track_id,
                bbox=self._tracks[i].bbox,
                confidence=self._tracks[i].confidence,
                class_id=self._tracks[i].class_id,
                class_name=self._tracks[i].class_name,
                hits=self._tracks[i].hits,
                age=self._tracks[i].age,
            )
            for i in sorted(active_indices)
        ]

        # Prune expired tracks
        self._tracks = [t for t in self._tracks if t.missed <= self.max_age]
        return outputs

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1


class MultiObjectTracker:
    """Unified multi-object tracker using `supervision.ByteTrack` when enabled/installed
    with automatic fallback to `IoUByteTracker`."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        high_thresh: float = 0.5,
        low_thresh: float = 0.15,
        match_iou: float = 0.3,
        max_age: int = 30,
        frame_rate: int = 30,
    ) -> None:
        self._sv = None
        self._sv_tracker = None
        self._fallback = IoUByteTracker(
            high_thresh=high_thresh,
            low_thresh=low_thresh,
            match_iou=match_iou,
            max_age=max_age,
        )

        if backend in ("auto", "bytetrack"):
            try:
                import supervision as sv  # type: ignore[import-not-found]

                self._sv = sv
                self._sv_tracker = sv.ByteTrack(
                    track_activation_threshold=high_thresh,
                    lost_track_buffer=max_age,
                    minimum_matching_threshold=1.0 - match_iou,
                    frame_rate=frame_rate,
                )
                self.active_backend = "supervision_bytetrack"
            except ImportError as exc:
                if backend == "bytetrack":
                    raise ImportError(
                        "supervision is required for tracker_backend='bytetrack'. "
                        "Install with `pip install 'ppe-video-analytics[tracking]'`."
                    ) from exc
                self.active_backend = "iou_bytetrack"
        else:
            self.active_backend = "iou_bytetrack"

    def update(self, detections: list[Detection]) -> list[TrackedObject]:
        if self._sv_tracker is None or self._sv is None:
            return self._fallback.update(detections)

        if not detections:
            empty = self._sv.Detections.empty()
            self._sv_tracker.update_with_detections(empty)
            return []

        xyxy = np.array(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections],
            dtype=np.float32,
        )
        conf = np.array([d.confidence for d in detections], dtype=np.float32)
        cls_ids = np.array([d.class_id for d in detections], dtype=int)
        id_to_name = {d.class_id: d.class_name for d in detections}

        sv_dets = self._sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls_ids)
        tracked = self._sv_tracker.update_with_detections(sv_dets)

        results: list[TrackedObject] = []
        if tracked.tracker_id is None:
            return results

        for idx in range(len(tracked)):
            tid = int(tracked.tracker_id[idx])
            x1, y1, x2, y2 = tracked.xyxy[idx].tolist()
            cid = int(tracked.class_id[idx]) if tracked.class_id is not None else 0
            score = float(tracked.confidence[idx]) if tracked.confidence is not None else 1.0
            results.append(
                TrackedObject(
                    track_id=tid,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=min(1.0, max(0.0, score)),
                    class_id=cid,
                    class_name=id_to_name.get(cid, str(cid)),
                )
            )
        return results

    def reset(self) -> None:
        if self._sv_tracker is not None and hasattr(self._sv_tracker, "reset"):
            self._sv_tracker.reset()
        self._fallback.reset()


CooldownKey = tuple[int, str, str]


class AlertCooldownManager:
    """Suppresses duplicate alerts for the same `(track_id, violation_type, zone_id)`
    within a configurable cooldown window."""

    def __init__(
        self,
        cooldown_seconds: float = 30.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative")
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._last_emitted: dict[CooldownKey, float] = {}

    @staticmethod
    def _make_key(
        track_id: int,
        violation_type: ViolationType | str,
        zone_id: str,
    ) -> CooldownKey:
        v_str = (
            violation_type.value
            if isinstance(violation_type, ViolationType)
            else str(violation_type)
        )
        return (track_id, v_str, zone_id)

    def should_emit(
        self,
        track_id: int,
        violation_type: ViolationType | str,
        zone_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        """Return True and record the timestamp if the alert is outside cooldown."""
        ts = self._clock() if now is None else now
        key = self._make_key(track_id, violation_type, zone_id)
        previous = self._last_emitted.get(key)
        if previous is not None and (ts - previous) < self.cooldown_seconds:
            return False
        self._last_emitted[key] = ts
        return True

    def prune(self, *, now: float | None = None) -> int:
        """Remove expired cooldown entries to keep memory bounded on long streams."""
        ts = self._clock() if now is None else now
        expired = [
            key
            for key, emitted_at in self._last_emitted.items()
            if (ts - emitted_at) >= self.cooldown_seconds
        ]
        for key in expired:
            del self._last_emitted[key]
        return len(expired)

    def reset(self) -> None:
        self._last_emitted.clear()
