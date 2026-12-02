"""Bounding box type alias, intersection area, and union helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

BBox = tuple[float, float, float, float]


def valid_bbox(bbox: BBox) -> bool:
    """Return True when all four coordinates are finite and non-inverted."""
    x0, y0, x1, y1 = bbox
    return (
        math.isfinite(x0)
        and math.isfinite(y0)
        and math.isfinite(x1)
        and math.isfinite(y1)
        and x1 >= x0
        and y1 >= y0
    )


def intersection_area(
    bbox1: BBox,
    bbox2: BBox,
) -> float:
    """Calculate the rectangular intersection area between two bounding boxes (x0, y0, x1, y1)."""
    ix0 = max(bbox1[0], bbox2[0])
    iy0 = max(bbox1[1], bbox2[1])
    ix1 = min(bbox1[2], bbox2[2])
    iy1 = min(bbox1[3], bbox2[3])
    if ix1 > ix0 and iy1 > iy0:
        return float((ix1 - ix0) * (iy1 - iy0))
    return 0.0


def bbox_union(boxes: Iterable[BBox]) -> BBox:
    """Return the bounding box enclosing all given bounding boxes.

    Raises:
        ValueError: If boxes is empty.
    """
    box_list = list(boxes)
    if not box_list:
        raise ValueError("bbox_union requires at least one bounding box.")
    return (
        min(b[0] for b in box_list),
        min(b[1] for b in box_list),
        max(b[2] for b in box_list),
        max(b[3] for b in box_list),
    )


__all__ = [
    "BBox",
    "bbox_union",
    "intersection_area",
    "valid_bbox",
]
