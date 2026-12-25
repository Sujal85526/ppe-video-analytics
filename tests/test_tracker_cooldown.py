"""Tests for ByteTrack-style multi-object tracking and alert cooldown deduplication."""

from __future__ import annotations

from ppe_analytics.models import BoundingBox, Detection, ViolationType
from ppe_analytics.tracker import AlertCooldownManager, IoUByteTracker, MultiObjectTracker


def _person(x1: float, y1: float, conf: float = 0.85) -> Detection:
    return Detection(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x1 + 80, y2=y1 + 180),
        confidence=conf,
        class_id=0,
        class_name="person",
    )


def test_tracker_preserves_id_across_motion_and_low_conf_occlusion() -> None:
    tracker = IoUByteTracker(high_thresh=0.5, low_thresh=0.15, match_iou=0.3, max_age=5)

    t1 = tracker.update([_person(100, 100, conf=0.9)])
    assert len(t1) == 1
    first_id = t1[0].track_id

    # Slight motion on frame 2 -> same ID
    t2 = tracker.update([_person(110, 100, conf=0.88)])
    assert len(t2) == 1
    assert t2[0].track_id == first_id

    # Partial occlusion lowers confidence to 0.25 -> stage-2 ByteTrack association retains same ID
    t3 = tracker.update([_person(120, 100, conf=0.25)])
    assert len(t3) == 1
    assert t3[0].track_id == first_id
    assert t3[0].hits == 3


def test_tracker_expires_lost_tracks_after_max_age() -> None:
    tracker = MultiObjectTracker(backend="iou", high_thresh=0.5, max_age=2)
    t1 = tracker.update([_person(50, 50, conf=0.9)])
    original_id = t1[0].track_id

    # 3 empty frames exceed max_age=2
    for _ in range(3):
        assert tracker.update([]) == []

    # Re-appearance gets a new track ID
    t_new = tracker.update([_person(50, 50, conf=0.9)])
    assert t_new[0].track_id != original_id


def test_cooldown_manager_deduplicates_per_track_violation_and_zone() -> None:
    now = 100.0
    mgr = AlertCooldownManager(cooldown_seconds=30.0, clock=lambda: now)

    # First emission allowed
    assert mgr.should_emit(1, ViolationType.MISSING_HELMET, "zone_a") is True
    # Duplicate within cooldown suppressed
    now = 115.0
    assert mgr.should_emit(1, ViolationType.MISSING_HELMET, "zone_a") is False
    # Different violation type on same track allowed
    assert mgr.should_emit(1, ViolationType.MISSING_VEST, "zone_a") is True
    # Different zone on same track allowed
    assert mgr.should_emit(1, ViolationType.MISSING_HELMET, "zone_b") is True
    # Different track allowed
    assert mgr.should_emit(2, ViolationType.MISSING_HELMET, "zone_a") is True

    # After cooldown elapses, original key can fire again
    now = 131.0
    assert mgr.should_emit(1, ViolationType.MISSING_HELMET, "zone_a") is True

    # Pruning removes stale entries once cooldown expires
    now = 200.0
    pruned = mgr.prune()
    assert pruned == 4
