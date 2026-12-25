#!/usr/bin/env python3
"""Video-grouped train/val/test splitter and label validator for YOLO-format datasets.

Consecutive frames extracted from CCTV clips are nearly identical; random frame-level
splitting leaks background and subject appearance into val/test and inflates mAP.
This script groups frames by `video_id` / clip prefix so every clip stays strictly in
one split, and validates YOLO bounding-box labels before writing output splits.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_GROUP_REGEX = re.compile(r"^(?P<group>.+?)(?:_frame|_f|-frame|-f)?[_-]?\d+$", re.IGNORECASE)


@dataclass(frozen=True)
class LabelIssue:
    file: str
    line_number: int
    reason: str


@dataclass
class ValidationReport:
    total_images: int = 0
    total_labels: int = 0
    empty_label_files: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    issues: list[LabelIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.issues and not self.missing_labels and not self.orphan_labels


def extract_video_group(filename: str, pattern: re.Pattern[str] = DEFAULT_GROUP_REGEX) -> str:
    """Derive a clip/video group identifier from an image filename stem.

    Examples:
        - `cam01_clip04_frame_00123.jpg` -> `cam01_clip04`
        - `warehouse_a-00042.png`        -> `warehouse_a`
        - `vid7_001.jpg`                 -> `vid7`
    """
    stem = Path(filename).stem
    match = pattern.match(stem)
    if match and match.group("group"):
        return match.group("group").rstrip("_- ")
    return stem


def validate_yolo_label_file(
    label_path: Path,
    *,
    num_classes: int | None = None,
) -> tuple[list[LabelIssue], bool]:
    """Validate a single YOLO `.txt` label file.

    Returns `(issues, is_empty)`. Each non-empty line must be:
        `<class_id:int> <cx> <cy> <w> <h>`
    with `cx, cy in [0, 1]` and `w, h in (0, 1]`, plus bounding box edges within `[0, 1]`
    (allowing tiny floating-point tolerance `1e-4`).
    """
    issues: list[LabelIssue] = []
    try:
        raw = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [LabelIssue(str(label_path), 0, f"unreadable file: {exc}")], False

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return [], True

    eps = 1e-4
    for idx, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            issues.append(
                LabelIssue(str(label_path), idx, f"expected 5 tokens, found {len(parts)}")
            )
            continue

        try:
            class_id = int(parts[0])
        except ValueError:
            issues.append(
                LabelIssue(str(label_path), idx, f"non-integer class_id '{parts[0]}'")
            )
            continue

        if class_id < 0 or (num_classes is not None and class_id >= num_classes):
            issues.append(
                LabelIssue(
                    str(label_path),
                    idx,
                    f"class_id {class_id} out of range [0, {num_classes})",
                )
            )

        try:
            cx, cy, w, h = (float(tok) for tok in parts[1:])
        except ValueError:
            issues.append(LabelIssue(str(label_path), idx, "non-numeric box coordinates"))
            continue

        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            issues.append(LabelIssue(str(label_path), idx, "NaN or Inf box coordinates"))
            continue

        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            issues.append(
                LabelIssue(str(label_path), idx, f"center ({cx}, {cy}) outside [0, 1]")
            )
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            issues.append(
                LabelIssue(str(label_path), idx, f"width/height ({w}, {h}) must be in (0, 1]")
            )
        if (
            cx - w / 2.0 < -eps
            or cy - h / 2.0 < -eps
            or cx + w / 2.0 > 1.0 + eps
            or cy + h / 2.0 > 1.0 + eps
        ):
            issues.append(
                LabelIssue(
                    str(label_path),
                    idx,
                    f"box edges out of [0, 1] bounds (cx={cx}, cy={cy}, w={w}, h={h})",
                )
            )

    return issues, False


def validate_yolo_dataset(
    images_dir: Path,
    labels_dir: Path,
    *,
    num_classes: int | None = None,
) -> ValidationReport:
    """Validate image/label pairing and YOLO annotation syntax across a dataset."""
    report = ValidationReport()
    images = {
        p.stem: p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    labels = {
        p.stem: p
        for p in sorted(labels_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    report.total_images = len(images)
    report.total_labels = len(labels)

    for stem, img_path in images.items():
        if stem not in labels:
            report.missing_labels.append(str(img_path))

    for stem, lbl_path in labels.items():
        if stem not in images:
            report.orphan_labels.append(str(lbl_path))
        file_issues, is_empty = validate_yolo_label_file(lbl_path, num_classes=num_classes)
        report.issues.extend(file_issues)
        if is_empty:
            report.empty_label_files.append(str(lbl_path))

    return report


def grouped_split_items(
    items: list[Path],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_pattern: re.Pattern[str] = DEFAULT_GROUP_REGEX,
) -> dict[str, list[Path]]:
    """Assign image paths to `train`, `val`, and `test` with zero video-group overlap."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f})")

    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(items):
        gid = extract_video_group(path.name, pattern=group_pattern)
        groups[gid].append(path)

    rng = random.Random(seed)
    group_keys = list(groups.keys())
    rng.shuffle(group_keys)
    # Place larger clips first for tighter ratio adherence
    group_keys.sort(key=lambda k: len(groups[k]), reverse=True)

    total_frames = len(items)
    targets = {
        "train": total_frames * train_ratio,
        "val": total_frames * val_ratio,
        "test": total_frames * test_ratio,
    }
    active_splits = [name for name, ratio in (("train", train_ratio), ("val", val_ratio), ("test", test_ratio)) if ratio > 0]

    buckets: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for gid in group_keys:
        clip_frames = groups[gid]
        # Pick the split with the largest relative deficit
        best_split = max(
            active_splits,
            key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
        )
        buckets[best_split].extend(clip_frames)
        counts[best_split] += len(clip_frames)

    return buckets


def build_grouped_split(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    num_classes: int | None = None,
    symlink: bool = False,
    allow_issues: bool = False,
) -> tuple[dict[str, list[Path]], ValidationReport]:
    """Validate dataset, split by video group, and materialize YOLO train/val/test folders."""
    report = validate_yolo_dataset(images_dir, labels_dir, num_classes=num_classes)
    if not report.is_valid and not allow_issues:
        raise ValueError(
            f"Dataset validation failed: {len(report.issues)} label issues, "
            f"{len(report.missing_labels)} missing labels, {len(report.orphan_labels)} orphan labels."
        )

    images = [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    splits = grouped_split_items(
        images,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    for split_name, split_images in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in split_images:
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            _transfer(img_path, img_out / img_path.name, symlink=symlink)
            if lbl_path.exists():
                _transfer(lbl_path, lbl_out / lbl_path.name, symlink=symlink)

    manifest = {
        split_name: [p.name for p in paths]
        for split_name, paths in splits.items()
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    dataset_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "person", 1: "helmet", 2: "vest", 3: "no_helmet", 4: "no_vest"},
    }
    (output_dir / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8"
    )
    return splits, report


def _transfer(src: Path, dst: Path, *, symlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate YOLO labels and split dataset by video/clip group."
    )
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--symlink", action="store_true")
    parser.add_argument("--allow-issues", action="store_true")
    args = parser.parse_args(argv)

    splits, report = build_grouped_split(
        args.images_dir,
        args.labels_dir,
        args.output_dir,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
        num_classes=args.num_classes,
        symlink=args.symlink,
        allow_issues=args.allow_issues,
    )
    summary = {
        "total_images": report.total_images,
        "empty_background_frames": len(report.empty_label_files),
        "issues": len(report.issues),
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
