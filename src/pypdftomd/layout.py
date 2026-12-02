"""Spatial reconstruction of extracted page content: row-major grouping and two-column prose detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

# Guard threshold below which incremental Neumaier sums and y-pruning cannot
# overflow to infinity even across tens of thousands of items.
_FINITE_FAST_LIMIT: Final = 1e150


@dataclass(slots=True)
class _RowState:
    """Incremental vertical statistics for one row bucket.

    Maintains ``cy_total`` and ``cy_comp`` with Neumaier compensated summation
    so ``(cy_total + cy_comp) / len(items)`` matches Python 3.12's built-in
    ``sum((b["bbox"][1] + b["bbox"][3]) / 2.0 for b in row) / len(row)``
    bit-for-bit when every centroid is an exact ``float``. CPython's compensated
    ``sum`` path runs only for exact ``float`` items, so callers route float
    subclasses (such as ``numpy.float64``) to the exact fallback instead.
    """

    items: list[dict[str, Any]]
    y0: float
    y1: float
    h: float
    cy_total: float
    cy_comp: float
    cy: float
    expire_y: float


def _row_expire_y(y1: float, cy: float, h: float) -> float:
    """Upper ``y0`` bound beyond which no non-degenerate item can match the row.

    Adds a 1.0 pt safety cushion above ``max(y1, cy + max(2.0, 0.3 * h))`` so
    floating-point rounding never retires a row prematurely.
    """
    cy_limit = cy + (2.0 if 2.0 > 0.3 * h else 0.3 * h)
    bound = y1 if y1 > cy_limit else cy_limit
    return bound + 1.0


def _group_items_rows_row_major_fallback(
    items: list[dict[str, Any]],
    tolerance_ratio: float,
) -> list[list[dict[str, Any]]]:
    """Exact fallback path for non-finite, extreme-magnitude or non-``float`` coordinates."""
    sorted_by_y = sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []

    for item in sorted_by_y:
        y0, y1 = item["bbox"][1], item["bbox"][3]
        height = max(1.0, y1 - y0)
        cy = (y0 + y1) / 2.0

        matched_row: list[dict[str, Any]] | None = None
        for row in rows:
            row_y0 = min(b["bbox"][1] for b in row)
            row_y1 = max(b["bbox"][3] for b in row)
            row_h = max(1.0, row_y1 - row_y0)
            row_cy = sum((b["bbox"][1] + b["bbox"][3]) / 2.0 for b in row) / len(row)

            vertical_overlap = max(0.0, min(y1, row_y1) - max(y0, row_y0))
            min_h = min(height, row_h)
            max_h = max(height, row_h)

            if max_h > 2.5 * min_h:
                continue

            if vertical_overlap >= tolerance_ratio * min_h or abs(cy - row_cy) <= max(
                2.0, 0.3 * min_h
            ):
                matched_row = row
                break

        if matched_row is not None:
            matched_row.append(item)
        else:
            rows.append([item])

    for row in rows:
        row.sort(key=lambda b: b["bbox"][0])
    return rows


def group_items_rows_row_major(
    items: list[dict[str, Any]],
    tolerance_ratio: float = 0.4,
) -> list[list[dict[str, Any]]]:
    """Group items into horizontal rows based on vertical overlap and sort each row left-to-right.

    Iterates through vertically sorted positioned items, clustering them into horizontal row
    buckets when vertical overlap or centroid alignment falls within the vertical coordinate
    tolerance ratio, and sorting each row bucket in ascending horizontal order (x0).

    Args:
        items: Sequence of positioned block/span items, each containing a 'bbox' key (x0, y0, x1, y1).
        tolerance_ratio: Vertical coordinate overlap/tolerance ratio in points for clustering
            items into the same row bucket.

    Returns:
        list[list[dict[str, Any]]]: Grouped into horizontal row buckets, with items within each
        bucket sorted left-to-right.
    """
    if not items:
        return []

    if not math.isfinite(tolerance_ratio):
        return _group_items_rows_row_major_fallback(items, tolerance_ratio)

    all_non_degenerate = True
    for item in items:
        bbox = item["bbox"]
        x0 = bbox[0]
        y0 = bbox[1]
        y1 = bbox[3]
        if not (
            math.isfinite(x0)
            and math.isfinite(y0)
            and math.isfinite(y1)
            and abs(y0) < _FINITE_FAST_LIMIT
            and abs(y1) < _FINITE_FAST_LIMIT
            and type((y0 + y1) / 2.0) is float
        ):
            return _group_items_rows_row_major_fallback(items, tolerance_ratio)
        if y1 < y0:
            all_non_degenerate = False

    can_prune = tolerance_ratio > 0.0 and all_non_degenerate

    # Filter/sort items by vertical position first
    sorted_by_y = sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    active: list[_RowState] = []

    for item in sorted_by_y:
        bbox = item["bbox"]
        y0 = bbox[1]
        y1 = bbox[3]
        span_h = y1 - y0
        height = 1.0 if span_h < 1.0 else span_h
        cy = (y0 + y1) / 2.0

        matched: _RowState | None = None
        has_expired = False
        for state in active:
            if can_prune and y0 > state.expire_y:
                has_expired = True
                continue

            row_h = state.h
            if height < row_h:
                min_h = height
                max_h = row_h
            else:
                min_h = row_h
                max_h = height

            if max_h > 2.5 * min_h:
                continue

            row_y0 = state.y0
            row_y1 = state.y1
            top = y0 if y0 > row_y0 else row_y0
            bottom = y1 if y1 < row_y1 else row_y1
            vertical_overlap = bottom - top
            if vertical_overlap < 0.0:
                vertical_overlap = 0.0

            cy_thresh = 0.3 * min_h
            if cy_thresh < 2.0:
                cy_thresh = 2.0

            if (
                vertical_overlap >= tolerance_ratio * min_h
                or abs(cy - state.cy) <= cy_thresh
            ):
                matched = state
                break

        if has_expired:
            active = [state for state in active if y0 <= state.expire_y]

        if matched is not None:
            matched.items.append(item)
            if y0 < matched.y0:
                matched.y0 = y0
            if y1 > matched.y1:
                matched.y1 = y1
            new_span = matched.y1 - matched.y0
            matched.h = 1.0 if new_span < 1.0 else new_span
            # Neumaier compensated addition matching Python 3.12 builtin sum().
            prev_total = matched.cy_total
            new_total = prev_total + cy
            if abs(prev_total) >= abs(cy):
                matched.cy_comp += (prev_total - new_total) + cy
            else:
                matched.cy_comp += (cy - new_total) + prev_total
            matched.cy_total = new_total
            matched.cy = (new_total + matched.cy_comp) / len(matched.items)
            if can_prune:
                matched.expire_y = _row_expire_y(matched.y1, matched.cy, matched.h)
        else:
            row_items = [item]
            rows.append(row_items)
            cy_init = 0.0 + cy
            expire_y = _row_expire_y(y1, cy_init, height) if can_prune else 0.0
            active.append(
                _RowState(
                    items=row_items,
                    y0=y0,
                    y1=y1,
                    h=height,
                    cy_total=cy_init,
                    cy_comp=0.0,
                    cy=cy_init,
                    expire_y=expire_y,
                )
            )

    for row in rows:
        row.sort(key=lambda b: b["bbox"][0])
    return rows


def sort_items_row_major(
    items: list[dict[str, Any]],
    tolerance_ratio: float = 0.4,
) -> list[dict[str, Any]]:
    """Group items into horizontal rows based on vertical overlap and return flattened list sorted left-to-right.

    Args:
        items: Sequence of positioned block/span items, each containing a 'bbox' key (x0, y0, x1, y1).
        tolerance_ratio: Vertical coordinate overlap/tolerance ratio for clustering items into rows.

    Returns:
        list[dict[str, Any]]: Flattened list of items sorted in row-major reading order
        (top-to-bottom rows, left-to-right within rows).
    """
    rows = group_items_rows_row_major(items, tolerance_ratio=tolerance_ratio)
    result: list[dict[str, Any]] = []
    for row in rows:
        result.extend(row)
    return result


def is_two_column_prose(
    bboxes: Sequence[tuple[float, float, float, float]],
    page_width: float = 612.0,
    *,
    min_per_side: int = 2,
) -> bool:
    """Detect whether bounding boxes form two vertically overlapping prose columns."""
    if not bboxes or page_width <= 0:
        return False
    mid_x = page_width / 2.0
    min_w = page_width * 0.25
    left_cands = [
        b for b in bboxes if (b[0] + b[2]) / 2.0 < mid_x and (b[2] - b[0]) >= min_w
    ]
    right_cands = [
        b for b in bboxes if (b[0] + b[2]) / 2.0 >= mid_x and (b[2] - b[0]) >= min_w
    ]
    if len(left_cands) < min_per_side or len(right_cands) < min_per_side:
        return False
    return any(
        max(l_box[1], r_box[1]) < min(l_box[3], r_box[3])
        for l_box in left_cands
        for r_box in right_cands
    )


__all__ = [
    "group_items_rows_row_major",
    "is_two_column_prose",
    "sort_items_row_major",
]
