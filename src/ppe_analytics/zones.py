"""Polygon safety-zone intrusion detection with OpenCV + ray-casting fallback."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ppe_analytics.models import BoundingBox, ZoneConfig

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback when cv2 is absent
    cv2 = None  # type: ignore[assignment]


def _point_on_segment(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    eps: float = 1e-9,
) -> bool:
    cross = (py - y1) * (x2 - x1) - (px - x1) * (y2 - y1)
    if abs(cross) > eps * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
        return False
    return (
        min(x1, x2) - eps <= px <= max(x1, x2) + eps
        and min(y1, y2) - eps <= py <= max(y1, y2) + eps
    )


def point_in_polygon_raycast(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Pure-Python ray-casting point-in-polygon check (boundary inclusive)."""
    if len(polygon) < 3:
        return False

    px, py = point
    inside = False
    n = len(polygon)

    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]

        if _point_on_segment(px, py, x1, y1, x2, y2):
            return True

        intersects = (y1 > py) != (y2 > py)
        if intersects:
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside

    return inside


def point_in_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
    *,
    use_opencv: bool = True,
) -> bool:
    """Check whether `(x, y)` lies inside or on the boundary of `polygon`."""
    if len(polygon) < 3:
        return False

    if use_opencv and cv2 is not None:
        contour = np.asarray(polygon, dtype=np.float32).reshape((-1, 1, 2))
        result = cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False)
        return result >= 0.0

    return point_in_polygon_raycast(point, polygon)


class ZoneChecker:
    """Evaluates bounding boxes against configured polygon safety zones."""

    def __init__(self, zones: Iterable[ZoneConfig], *, use_opencv: bool = True) -> None:
        self._zones = list(zones)
        self._use_opencv = use_opencv

    @property
    def zones(self) -> list[ZoneConfig]:
        return list(self._zones)

    def resolve_polygon(
        self,
        zone: ZoneConfig,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Resolve normalized `[0..1]` coordinates into pixel coordinates when needed."""
        if not zone.normalized:
            return list(zone.polygon)
        if frame_shape is None:
            raise ValueError(f"Zone '{zone.zone_id}' uses normalized coordinates; frame_shape is required.")
        height, width = frame_shape[:2]
        return [(x * width, y * height) for x, y in zone.polygon]

    def anchor_point(self, bbox: BoundingBox, anchor: str = "footpoint") -> tuple[float, float]:
        if anchor == "center":
            return bbox.center
        return bbox.footpoint

    def contains_bbox(
        self,
        zone: ZoneConfig,
        bbox: BoundingBox,
        frame_shape: tuple[int, int] | None = None,
    ) -> bool:
        """Return True if the bbox anchor point falls inside `zone`."""
        polygon = self.resolve_polygon(zone, frame_shape=frame_shape)
        anchor = self.anchor_point(bbox, anchor=zone.anchor)
        return point_in_polygon(anchor, polygon, use_opencv=self._use_opencv)

    def matching_zones(
        self,
        bbox: BoundingBox,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[ZoneConfig]:
        """Return all configured zones containing `bbox`."""
        return [
            zone for zone in self._zones if self.contains_bbox(zone, bbox, frame_shape=frame_shape)
        ]
