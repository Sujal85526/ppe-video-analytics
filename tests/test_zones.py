"""Tests for polygon safety-zone intrusion detection and YAML/JSON config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ppe_analytics.config import load_zones_file
from ppe_analytics.models import BoundingBox, ZoneConfig
from ppe_analytics.zones import ZoneChecker, point_in_polygon, point_in_polygon_raycast


@pytest.mark.parametrize("use_opencv", [True, False])
def test_point_in_polygon_square_and_boundary(use_opencv: bool) -> None:
    square = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    assert point_in_polygon((50.0, 50.0), square, use_opencv=use_opencv) is True
    assert point_in_polygon((0.0, 50.0), square, use_opencv=use_opencv) is True
    assert point_in_polygon((100.0, 100.0), square, use_opencv=use_opencv) is True
    assert point_in_polygon((105.0, 50.0), square, use_opencv=use_opencv) is False
    assert point_in_polygon((-1.0, -1.0), square, use_opencv=use_opencv) is False


def test_point_in_concave_polygon_raycast_matches_opencv() -> None:
    # L-shaped concave polygon
    l_shape = [
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 40.0),
        (40.0, 40.0),
        (40.0, 100.0),
        (0.0, 100.0),
    ]
    samples = [
        (20.0, 20.0, True),
        (20.0, 80.0, True),
        (80.0, 20.0, True),
        (80.0, 80.0, False),  # inside concave cutout
        (120.0, 20.0, False),
    ]
    for x, y, expected in samples:
        assert point_in_polygon_raycast((x, y), l_shape) is expected
        assert point_in_polygon((x, y), l_shape, use_opencv=True) is expected


def test_zone_checker_footpoint_vs_center_and_normalized_coords() -> None:
    foot_zone = ZoneConfig(
        zone_id="z_foot",
        name="Floor Zone",
        polygon=[(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)],
        normalized=True,
        anchor="footpoint",
    )
    center_zone = ZoneConfig(
        zone_id="z_center",
        name="Lower Center Zone",
        polygon=[(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)],
        normalized=True,
        anchor="center",
    )
    checker = ZoneChecker([foot_zone, center_zone])

    # Person standing on the lower half (y2=600) while center is above midline (cy=450)
    person = BoundingBox(x1=400, y1=300, x2=500, y2=600)
    matched = checker.matching_zones(person, frame_shape=(1000, 1000))
    assert [z.zone_id for z in matched] == ["z_foot"]


def test_load_zones_yaml_and_json(tmp_path: Path) -> None:
    json_path = tmp_path / "zones.json"
    json_path.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "crane_a",
                        "name": "Crane A",
                        "restricted": True,
                        "polygon": [[10, 10], [200, 10], [200, 200], [10, 200]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_json = load_zones_file(json_path)
    assert len(loaded_json) == 1
    assert loaded_json[0].zone_id == "crane_a"
    assert loaded_json[0].restricted is True

    example_yaml = Path(__file__).resolve().parents[1] / "configs" / "zones.example.yaml"
    loaded_yaml = load_zones_file(example_yaml)
    assert len(loaded_yaml) == 2
    assert {z.zone_id for z in loaded_yaml} == {"loading_bay_ppe", "crane_exclusion"}
