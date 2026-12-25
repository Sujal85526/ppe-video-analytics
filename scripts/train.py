#!/usr/bin/env python3
"""Training and evaluation entrypoint for Ultralytics YOLOv8/YOLO11 and RT-DETR PPE models.

Reads dataset config (`configs/ppe_dataset.yaml`) and augmentation config
(`configs/augmentations.yaml`), runs fine-tuning + validation, and logs
Precision, Recall, F1, mAP@50, and mAP@50:95.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def compute_f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def build_albumentations_transforms(cfg: dict[str, Any]) -> list[Any] | None:
    """Build optional Albumentations transforms for CCTV compression/lighting jitter."""
    if not cfg:
        return None
    try:
        import albumentations as A  # type: ignore[import-not-found]
    except ImportError:
        return None

    q_min, q_max = cfg.get("jpeg_quality_range", [45, 95])
    return [
        A.Blur(blur_limit=(3, 5), p=float(cfg.get("blur_prob", 0.15))),
        A.MotionBlur(blur_limit=(3, 7), p=float(cfg.get("motion_blur_prob", 0.15))),
        A.RandomBrightnessContrast(p=float(cfg.get("brightness_contrast_prob", 0.35))),
        A.ImageCompression(
            quality_range=(int(q_min), int(q_max)),
            p=float(cfg.get("jpeg_compression_prob", 0.25)),
        ),
        A.CLAHE(p=float(cfg.get("clahe_prob", 0.1))),
    ]


def extract_validation_metrics(val_result: Any) -> dict[str, float]:
    """Extract Precision, Recall, F1, mAP@50, and mAP@50:95 from an Ultralytics validator result."""
    box = getattr(val_result, "box", None)
    if box is None:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "map50": 0.0, "map50_95": 0.0}

    precision = float(getattr(box, "mp", 0.0))
    recall = float(getattr(box, "mr", 0.0))
    map50 = float(getattr(box, "map50", 0.0))
    map50_95 = float(getattr(box, "map", 0.0))
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(compute_f1(precision, recall), 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
    }


def load_yaml_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from ultralytics import RTDETR, YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for training. "
            "Install with `pip install 'ppe-video-analytics[train]'`."
        ) from exc

    aug_cfg = load_yaml_config(args.aug_config)
    ultra_cfg = dict(aug_cfg.get("ultralytics", {}))
    albu_transforms = build_albumentations_transforms(aug_cfg.get("albumentations", {}))

    if args.epochs is not None:
        ultra_cfg["epochs"] = args.epochs
    if args.batch is not None:
        ultra_cfg["batch"] = args.batch
    if args.imgsz is not None:
        ultra_cfg["imgsz"] = args.imgsz

    # RT-DETR does not use close_mosaic in the same way across all versions; keep clean kwargs
    if args.model_family == "rtdetr":
        model = RTDETR(args.weights)
        ultra_cfg.pop("copy_paste", None)
    else:
        model = YOLO(args.weights)

    if albu_transforms is not None:
        ultra_cfg["augmentations"] = albu_transforms

    if not args.eval_only:
        model.train(
            data=str(args.data),
            project=str(args.project),
            name=args.name,
            device=args.device,
            seed=args.seed,
            **ultra_cfg,
        )

    val_result = model.val(
        data=str(args.data),
        split=args.eval_split,
        imgsz=ultra_cfg.get("imgsz", 640),
        device=args.device,
    )
    metrics = extract_validation_metrics(val_result)
    report = {
        "model_family": args.model_family,
        "weights": args.weights,
        "data": str(args.data),
        "eval_split": args.eval_split,
        "metrics": metrics,
    }

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate YOLOv8/YOLO11 or RT-DETR PPE detection models."
    )
    parser.add_argument(
        "--model-family",
        choices=["yolov8", "yolo11", "rtdetr"],
        default="yolo11",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11s.pt",
        help="Pretrained checkpoint (e.g., yolo11s.pt, yolov8s.pt, rtdetr-l.pt).",
    )
    parser.add_argument("--data", type=Path, default=Path("configs/ppe_dataset.yaml"))
    parser.add_argument("--aug-config", type=Path, default=Path("configs/augmentations.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("runs/ppe"))
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument("--metrics-out", type=Path, default=Path("runs/ppe/metrics.json"))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = run_training(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
