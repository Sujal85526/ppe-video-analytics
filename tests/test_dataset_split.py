"""Tests for video-grouped dataset splitting (zero leakage) and YOLO label validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.split_dataset import (
    build_grouped_split,
    extract_video_group,
    grouped_split_items,
    validate_yolo_dataset,
    validate_yolo_label_file,
)


def test_extract_video_group_patterns() -> None:
    assert extract_video_group("cam01_clip04_frame_00123.jpg") == "cam01_clip04"
    assert extract_video_group("warehouse_north-0042.png") == "warehouse_north"
    assert extract_video_group("site2_vid9_f0007.jpg") == "site2_vid9"


def test_grouped_split_has_zero_video_leakage(tmp_path: Path) -> None:
    images_dir = tmp_path / "raw" / "images"
    labels_dir = tmp_path / "raw" / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    # Create 10 distinct video clips with 8 consecutive frames each (80 frames total)
    for clip_idx in range(10):
        for frame_idx in range(8):
            stem = f"cam01_clip{clip_idx:02d}_frame_{frame_idx:04d}"
            (images_dir / f"{stem}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (labels_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")

    out_dir = tmp_path / "split"
    splits, report = build_grouped_split(
        images_dir,
        labels_dir,
        out_dir,
        train_ratio=0.7,
        val_ratio=0.2,
        test_ratio=0.1,
        seed=42,
        num_classes=5,
    )

    assert report.is_valid is True
    assert sum(len(v) for v in splits.values()) == 80
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0

    # Verify zero clip overlap across train, val, and test
    train_groups = {extract_video_group(p.name) for p in splits["train"]}
    val_groups = {extract_video_group(p.name) for p in splits["val"]}
    test_groups = {extract_video_group(p.name) for p in splits["test"]}

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert len(train_groups | val_groups | test_groups) == 10
    assert (out_dir / "dataset.yaml").is_file()
    assert (out_dir / "split_manifest.json").is_file()


def test_grouped_split_is_deterministic_with_seed() -> None:
    paths = [Path(f"vid{c:02d}_frame_{f:03d}.jpg") for c in range(12) for f in range(5)]
    s1 = grouped_split_items(paths, seed=123)
    s2 = grouped_split_items(paths, seed=123)
    assert s1 == s2


def test_yolo_label_validation_catches_corrupt_and_out_of_bounds(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    good.write_text("0 0.5 0.5 0.2 0.4\n1 0.5 0.2 0.1 0.1\n", encoding="utf-8")
    issues, empty = validate_yolo_label_file(good, num_classes=5)
    assert issues == []
    assert empty is False

    bg = tmp_path / "background.txt"
    bg.write_text("\n", encoding="utf-8")
    issues, empty = validate_yolo_label_file(bg, num_classes=5)
    assert issues == []
    assert empty is True

    bad = tmp_path / "bad.txt"
    bad.write_text(
        "\n".join(
            [
                "0 0.5 0.5 0.2",  # missing height token
                "9 0.5 0.5 0.2 0.2",  # class_id out of range [0, 5)
                "0 0.95 0.5 0.3 0.2",  # right edge 1.1 > 1.0
                "0 0.5 0.5 -0.1 0.2",  # negative width
                "0 nan 0.5 0.2 0.2",  # NaN coordinate
            ]
        ),
        encoding="utf-8",
    )
    issues, empty = validate_yolo_label_file(bad, num_classes=5)
    assert empty is False
    assert len(issues) == 5


def test_validate_yolo_dataset_reports_missing_and_orphan_labels(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    (images_dir / "cam1_001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (labels_dir / "orphan_999.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_yolo_dataset(images_dir, labels_dir, num_classes=5)
    assert report.is_valid is False
    assert len(report.missing_labels) == 1
    assert len(report.orphan_labels) == 1

    with pytest.raises(ValueError, match="Dataset validation failed"):
        build_grouped_split(images_dir, labels_dir, tmp_path / "out", num_classes=5)
