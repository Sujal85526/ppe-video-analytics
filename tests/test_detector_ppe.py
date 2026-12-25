"""Tests for detector preprocessing, NMS, ONNX decoding, and PPE pairing logic."""

from __future__ import annotations

import numpy as np

from ppe_analytics.config import DEFAULT_CLASS_NAMES
from ppe_analytics.detector import (
    decode_yolo_onnx_output,
    evaluate_ppe_compliance,
    letterbox,
    nms_boxes,
)
from ppe_analytics.models import BoundingBox, Detection, ViolationType


def test_letterbox_preserves_aspect_ratio_and_target_shape() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, ratio, (dw, dh) = letterbox(img, new_shape=640)
    assert padded.shape == (640, 640, 3)
    assert ratio == 1.0
    assert dw == 0.0
    assert dh == 80.0


def test_nms_boxes_suppresses_overlapping_lower_score() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],
            [14.0, 14.0, 112.0, 112.0],  # high overlap with box 0
            [300.0, 300.0, 400.0, 400.0],  # distinct box
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.75, 0.88], dtype=np.float32)
    kept = nms_boxes(boxes, scores, iou_threshold=0.5)
    assert kept == [0, 2]


def test_decode_yolo_onnx_output_rescales_and_filters() -> None:
    # Build synthetic [1, 4 + 5, 3] YOLO ONNX output for a 640x480 image letterboxed to 640x640 (dh=80)
    raw = np.zeros((1, 9, 3), dtype=np.float32)
    # Anchor 0: person at letterbox center (320, 320), size (100, 200) -> orig y in [140, 340]
    raw[0, 0:4, 0] = [320.0, 320.0, 100.0, 200.0]
    raw[0, 4 + 0, 0] = 0.90  # person
    # Anchor 1: duplicate overlapping person with lower conf (should be suppressed by NMS)
    raw[0, 0:4, 1] = [322.0, 322.0, 100.0, 200.0]
    raw[0, 4 + 0, 1] = 0.65
    # Anchor 2: helmet below threshold (should be filtered out)
    raw[0, 0:4, 2] = [320.0, 230.0, 40.0, 30.0]
    raw[0, 4 + 1, 2] = 0.10

    dets = decode_yolo_onnx_output(
        raw,
        orig_shape=(480, 640),
        ratio=1.0,
        pad=(0.0, 80.0),
        conf_threshold=0.35,
        iou_threshold=0.45,
        class_names=DEFAULT_CLASS_NAMES,
    )
    assert len(dets) == 1
    assert dets[0].class_name == "person"
    assert dets[0].bbox.x1 == 270.0
    assert dets[0].bbox.y1 == 140.0
    assert dets[0].bbox.x2 == 370.0
    assert dets[0].bbox.y2 == 340.0


def test_ppe_compliance_fully_compliant_person() -> None:
    person = BoundingBox(x1=100, y1=100, x2=200, y2=340)
    detections = [
        Detection(bbox=person, confidence=0.95, class_id=0, class_name="person"),
        Detection(
            bbox=BoundingBox(x1=125, y1=95, x2=175, y2=135),
            confidence=0.88,
            class_id=1,
            class_name="helmet",
        ),
        Detection(
            bbox=BoundingBox(x1=115, y1=155, x2=185, y2=245),
            confidence=0.84,
            class_id=2,
            class_name="vest",
        ),
    ]
    res = evaluate_ppe_compliance(person, detections, required_ppe=["helmet", "vest"])
    assert res.has_helmet is True
    assert res.has_vest is True
    assert res.missing_violations == []


def test_ppe_compliance_detects_missing_helmet_and_rejects_misplaced_helmet() -> None:
    person = BoundingBox(x1=100, y1=100, x2=200, y2=340)
    detections = [
        Detection(bbox=person, confidence=0.95, class_id=0, class_name="person"),
        # Helmet sitting on the ground near person's feet -> must NOT count as worn helmet
        Detection(
            bbox=BoundingBox(x1=125, y1=305, x2=175, y2=340),
            confidence=0.90,
            class_id=1,
            class_name="helmet",
        ),
        Detection(
            bbox=BoundingBox(x1=115, y1=160, x2=185, y2=240),
            confidence=0.85,
            class_id=2,
            class_name="vest",
        ),
    ]
    res = evaluate_ppe_compliance(person, detections, required_ppe=["helmet", "vest"])
    assert res.has_helmet is False
    assert res.has_vest is True
    assert res.missing_violations == [ViolationType.MISSING_HELMET]


def test_ppe_compliance_detects_missing_both() -> None:
    person = BoundingBox(x1=100, y1=100, x2=200, y2=340)
    detections = [
        Detection(bbox=person, confidence=0.93, class_id=0, class_name="person"),
        Detection(
            bbox=BoundingBox(x1=125, y1=100, x2=175, y2=140),
            confidence=0.82,
            class_id=3,
            class_name="no_helmet",
        ),
    ]
    res = evaluate_ppe_compliance(person, detections, required_ppe=["helmet", "vest"])
    assert res.missing_violations == [ViolationType.MISSING_HELMET, ViolationType.MISSING_VEST]
