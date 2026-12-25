"""Unified PPE object detection backends (Ultralytics YOLO, RT-DETR, ONNX Runtime)
and person-to-PPE compliance pairing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ppe_analytics.config import DEFAULT_CLASS_NAMES, PipelineSettings
from ppe_analytics.models import BoundingBox, Detection, ViolationType


class BaseDetector(ABC):
    """Common interface implemented by all inference backends."""

    backend_name: str = "base"

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run object detection on a BGR image (`H x W x 3`)."""


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image while preserving aspect ratio (YOLO-compatible)."""
    shape = image.shape[:2]  # (height, width)
    target = (new_shape, new_shape) if isinstance(new_shape, int) else new_shape

    ratio = min(target[0] / shape[0], target[1] / shape[1])
    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw = (target[1] - new_unpad[0]) / 2.0
    dh = (target[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = image.copy()

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (dw, dh)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Pure-NumPy greedy Non-Maximum Suppression returning kept indices."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return keep


def decode_yolo_onnx_output(
    raw_output: np.ndarray,
    *,
    orig_shape: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
    conf_threshold: float,
    iou_threshold: float,
    class_names: dict[int, str],
) -> list[Detection]:
    """Decode Ultralytics YOLOv8/YOLO11 ONNX output tensors into `Detection` objects.

    Supports `[1, 4 + C, N]` (standard YOLOv8/v11 export) and `[1, N, 4 + C]`.
    """
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        raise ValueError(f"Expected 2D squeezed ONNX output, got shape {preds.shape}")

    # Standard YOLOv8/v11 export shape is (4 + num_classes, num_anchors)
    expected_channels = 4 + len(class_names)
    if preds.shape[0] == expected_channels and preds.shape[1] != expected_channels:
        preds = preds.T  # -> (N, 4 + C)
    elif (
        preds.shape[1] != expected_channels
        and preds.shape[0] < preds.shape[1]
        and preds.shape[0] <= max(100, expected_channels + 8)
    ):
        preds = preds.T  # -> (N, 4 + C)

    if preds.shape[1] < 5:
        return []

    boxes_cxcywh = preds[:, :4]
    class_scores = preds[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(preds)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    boxes_cxcywh = boxes_cxcywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterboxed space, then rescale
    dw, dh = pad
    orig_h, orig_w = orig_shape
    x1 = np.clip((boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5 - dw) / ratio, 0.0, orig_w)
    y1 = np.clip((boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5 - dh) / ratio, 0.0, orig_h)
    x2 = np.clip((boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5 - dw) / ratio, 0.0, orig_w)
    y2 = np.clip((boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5 - dh) / ratio, 0.0, orig_h)
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    detections: list[Detection] = []
    for cid in np.unique(class_ids):
        cls_mask = class_ids == cid
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = confidences[cls_mask]
        keep = nms_boxes(cls_boxes, cls_scores, iou_threshold)
        for idx in keep:
            bx1, by1, bx2, by2 = cls_boxes[idx].tolist()
            if bx2 <= bx1 or by2 <= by1:
                continue
            cid_int = int(cid)
            detections.append(
                Detection(
                    bbox=BoundingBox(x1=bx1, y1=by1, x2=bx2, y2=by2),
                    confidence=float(np.clip(cls_scores[idx], 0.0, 1.0)),
                    class_id=cid_int,
                    class_name=class_names.get(cid_int, str(cid_int)),
                )
            )
    return detections


class UltralyticsDetector(BaseDetector):
    """Inference wrapper for Ultralytics YOLOv8, YOLO11, RT-DETR, and TensorRT `.engine`."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        model_type: str = "ultralytics",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        fp16: bool = False,
        class_names: dict[int, str] | None = None,
    ) -> None:
        try:
            from ultralytics import RTDETR, YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for PyTorch/TensorRT YOLO or RT-DETR inference. "
                "Install with `pip install 'ppe-video-analytics[train]'`."
            ) from exc

        self.backend_name = "rtdetr" if model_type == "rtdetr" else "ultralytics"
        loader = RTDETR if model_type == "rtdetr" else YOLO
        self._model = loader(str(model_path))
        self._conf = conf_threshold
        self._iou = iou_threshold
        self._imgsz = imgsz
        self._device = device
        self._fp16 = fp16
        self._class_names = class_names or dict(DEFAULT_CLASS_NAMES)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self._model.predict(
            source=frame,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            half=self._fp16,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(result, "names", None) or self._class_names
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for box, conf, cid in zip(xyxy, confs, clss, strict=True):
            x1, y1, x2, y2 = box.tolist()
            if x2 <= x1 or y2 <= y1:
                continue
            cid_int = int(cid)
            cname = names.get(cid_int, str(cid_int)) if isinstance(names, dict) else str(cid_int)
            detections.append(
                Detection(
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=float(np.clip(conf, 0.0, 1.0)),
                    class_id=cid_int,
                    class_name=str(cname).lower(),
                )
            )
        return detections


class ONNXRuntimeDetector(BaseDetector):
    """ONNX Runtime inference backend with CPU/CUDA providers and optional FP16."""

    backend_name = "onnxruntime"

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        fp16: bool = False,
        class_names: dict[int, str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for ONNX inference. "
                "Install with `pip install 'ppe-video-analytics[onnx]'`."
            ) from exc

        providers = self._resolve_providers(ort.get_available_providers(), device)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=providers
        )
        self._input_meta = self._session.get_inputs()[0]
        self._input_name = self._input_meta.name
        self._expects_fp16 = fp16 or "float16" in str(self._input_meta.type).lower()
        self._conf = conf_threshold
        self._iou = iou_threshold
        self._imgsz = imgsz
        self._class_names = class_names or dict(DEFAULT_CLASS_NAMES)
        self.providers = self._session.get_providers()

    @staticmethod
    def _resolve_providers(available: list[str], device: str) -> list[str]:
        wants_cuda = device.lower().startswith("cuda")
        ordered: list[str] = []
        if wants_cuda and "CUDAExecutionProvider" in available:
            ordered.append("CUDAExecutionProvider")
        if "CPUExecutionProvider" in available:
            ordered.append("CPUExecutionProvider")
        return ordered or available

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float]]:
        padded, ratio, pad = letterbox(frame, new_shape=self._imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        dtype = np.float16 if self._expects_fp16 else np.float32
        tensor = np.ascontiguousarray(chw[None, ...], dtype=dtype) / dtype(255.0)
        return tensor, ratio, pad

    def detect(self, frame: np.ndarray) -> list[Detection]:
        orig_h, orig_w = frame.shape[:2]
        tensor, ratio, pad = self.preprocess(frame)
        outputs = self._session.run(None, {self._input_name: tensor})
        return decode_yolo_onnx_output(
            np.asarray(outputs[0], dtype=np.float32),
            orig_shape=(orig_h, orig_w),
            ratio=ratio,
            pad=pad,
            conf_threshold=self._conf,
            iou_threshold=self._iou,
            class_names=self._class_names,
        )


def create_detector(settings: PipelineSettings) -> BaseDetector:
    """Instantiate the configured detector backend from `PipelineSettings`."""
    backend = settings.inferred_backend()
    if backend == "onnx":
        return ONNXRuntimeDetector(
            settings.model_path,
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
            imgsz=settings.imgsz,
            device=settings.device,
            fp16=settings.fp16,
            class_names=settings.class_names,
        )
    return UltralyticsDetector(
        settings.model_path,
        model_type=backend,
        conf_threshold=settings.conf_threshold,
        iou_threshold=settings.iou_threshold,
        imgsz=settings.imgsz,
        device=settings.device,
        fp16=settings.fp16,
        class_names=settings.class_names,
    )


@dataclass(frozen=True)
class PPEComplianceResult:
    """Outcome of pairing a single person box against detected PPE items."""

    has_helmet: bool
    has_vest: bool
    missing_violations: list[ViolationType]


_PPE_VIOLATION_MAP: dict[str, ViolationType] = {
    "helmet": ViolationType.MISSING_HELMET,
    "vest": ViolationType.MISSING_VEST,
}


def _item_matches_person(
    person_box: BoundingBox,
    item_box: BoundingBox,
    *,
    item_kind: str,
    min_iou: float,
    min_containment: float,
) -> bool:
    """Check whether a PPE item (helmet/vest) spatially belongs to `person_box`."""
    iou = person_box.iou(item_box)
    containment = person_box.containment_of(item_box)
    if iou < min_iou and containment < min_containment:
        return False

    # Anatomical plausibility guard so a helmet near someone's feet doesn't count
    _, item_cy = item_box.center
    person_h = max(person_box.height, 1.0)
    rel_y = (item_cy - person_box.y1) / person_h
    if item_kind == "helmet":
        return -0.25 <= rel_y <= 0.45
    if item_kind == "vest":
        return 0.12 <= rel_y <= 0.85
    return True


def evaluate_ppe_compliance(
    person_box: BoundingBox,
    detections: list[Detection],
    *,
    required_ppe: list[str] | None = None,
    min_iou: float = 0.05,
    min_containment: float = 0.45,
) -> PPEComplianceResult:
    """Pair a person's bounding box against detected PPE items and return missing violations."""
    required = {item.lower() for item in (required_ppe or ["helmet", "vest"])}

    helmets = [d for d in detections if d.class_name.lower() in {"helmet", "hardhat"}]
    vests = [d for d in detections if d.class_name.lower() in {"vest", "safety_vest"}]
    no_helmets = [d for d in detections if d.class_name.lower() in {"no_helmet", "no_hardhat"}]
    no_vests = [d for d in detections if d.class_name.lower() in {"no_vest", "no_safety_vest"}]

    has_helmet = any(
        _item_matches_person(
            person_box,
            d.bbox,
            item_kind="helmet",
            min_iou=min_iou,
            min_containment=min_containment,
        )
        for d in helmets
    )
    has_vest = any(
        _item_matches_person(
            person_box,
            d.bbox,
            item_kind="vest",
            min_iou=min_iou,
            min_containment=min_containment,
        )
        for d in vests
    )

    explicit_no_helmet = any(
        _item_matches_person(
            person_box,
            d.bbox,
            item_kind="helmet",
            min_iou=min_iou,
            min_containment=min_containment,
        )
        for d in no_helmets
    )
    explicit_no_vest = any(
        _item_matches_person(
            person_box,
            d.bbox,
            item_kind="vest",
            min_iou=min_iou,
            min_containment=min_containment,
        )
        for d in no_vests
    )

    if explicit_no_helmet and not has_helmet:
        has_helmet = False
    if explicit_no_vest and not has_vest:
        has_vest = False

    missing: list[ViolationType] = []
    if "helmet" in required and not has_helmet:
        missing.append(_PPE_VIOLATION_MAP["helmet"])
    if "vest" in required and not has_vest:
        missing.append(_PPE_VIOLATION_MAP["vest"])

    return PPEComplianceResult(
        has_helmet=has_helmet,
        has_vest=has_vest,
        missing_violations=missing,
    )
