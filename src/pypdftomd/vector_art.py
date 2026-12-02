"""Dense vector-art page detection and bounding-box figure clustering.

Pages with thousands of vector drawing operations (maps, scatterplots, complex
illustrations) allocate hundreds of megabytes if materialized through
``page.get_cdrawings()``. This module provides:

- :func:`is_dense_vector_page`: a fast C-level ``mupdf.FzDevice2`` op counter
  that aborts immediately once ``op_cap`` fill/stroke path operations are
  exceeded.
- :func:`detect_dense_vector_figures`: a ``page.get_bboxlog()`` spatial
  clusterer that filters out invalid rects, enclosing callout/background
  frames, and low-density decorative bars to locate dense vector figures in
  unrotated page coordinates.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from pypdftomd.geometry import BBox, valid_bbox
from pypdftomd.page_model import VectorFigureBlock

logger = logging.getLogger(__name__)

_VECTOR_TAGS = frozenset({"fill-path", "stroke-path"})
_MIN_FIGURE_DIM_PT = 30.0


def is_dense_vector_page(page: Any, *, op_cap: int = 5000) -> bool:
    """Return True when ``page`` exceeds ``op_cap`` vector fill/stroke ops.

    Uses a C-level ``mupdf.FzDevice2`` callback that sets
    ``cookie.m_internal.abort = 1`` on op ``op_cap + 1`` so dense vector pages
    abort in milliseconds without materializing Python drawing dicts. Returns
    ``False`` gracefully on mock or non-PyMuPDF page objects.
    """
    page_this = getattr(page, "this", None)
    if page_this is None:
        return False

    try:
        from pymupdf import mupdf
    except Exception:
        return False

    class _VectorOpCounter(mupdf.FzDevice2):
        def __init__(self, cookie: Any, cap: int) -> None:
            super().__init__()
            self._cookie = cookie
            self._cap = cap
            self.ops = 0
            self.tripped = False
            self.use_virtual_fill_path()
            self.use_virtual_stroke_path()

        def fill_path(self, *_args: Any) -> None:
            self.ops += 1
            if self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

        def stroke_path(self, *_args: Any) -> None:
            self.ops += 1
            if self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

    try:
        cookie = mupdf.FzCookie()
        device = _VectorOpCounter(cookie, op_cap)
    except Exception:
        return False

    try:
        mupdf.fz_run_page(page_this, device, mupdf.FzMatrix(), cookie)
    except Exception as error:
        if not device.tripped:
            logger.debug(
                "Unable to count vector ops on page: run failed", exc_info=error
            )
        return device.tripped
    finally:
        mupdf.fz_close_device(device)

    return device.tripped


def _fallback_full_page(page_rect: BBox) -> tuple[VectorFigureBlock, ...]:
    if not valid_bbox(page_rect):
        return ()
    x0, y0, x1, y1 = page_rect
    if (x1 - x0) < _MIN_FIGURE_DIM_PT or (y1 - y0) < _MIN_FIGURE_DIM_PT:
        return ()
    return (VectorFigureBlock(bbox=page_rect),)


def _cluster_boxes(
    boxes: list[BBox],
    margin_pt: float,
) -> list[list[int]]:
    """Cluster bounding boxes expanded by ``margin_pt`` via O(N) grid union-find."""
    count = len(boxes)
    if count == 0:
        return []

    parent = list(range(count))
    rank = [0] * count

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    min_x = boxes[0][0]
    min_y = boxes[0][1]
    max_x = boxes[0][2]
    max_y = boxes[0][3]
    for x0, y0, x1, y1 in boxes:
        if x0 < min_x:
            min_x = x0
        if y0 < min_y:
            min_y = y0
        if x1 > max_x:
            max_x = x1
        if y1 > max_y:
            max_y = y1

    max_span = max(max_x - min_x, max_y - min_y)
    cell = max(margin_pt, 4.0)
    cell = max(cell, max_span / 256.0)
    inv_cell = 1.0 / cell
    pad = max(margin_pt, 0.0) * 0.5

    cell_owner: dict[tuple[int, int], int] = {}
    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        gx0 = math.floor((x0 - pad) * inv_cell)
        gy0 = math.floor((y0 - pad) * inv_cell)
        gx1 = math.floor((x1 + pad) * inv_cell)
        gy1 = math.floor((y1 + pad) * inv_cell)

        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                key = (gx, gy)
                owner = cell_owner.get(key)
                if owner is None:
                    cell_owner[key] = idx
                else:
                    union(idx, owner)

    groups: dict[int, list[int]] = {}
    for idx in range(count):
        groups.setdefault(find(idx), []).append(idx)
    return list(groups.values())


def detect_dense_vector_figures(
    page: Any,
    page_rect: BBox,
    *,
    margin_pt: float = 6.0,
    min_cluster_ops: int = 50,
    min_unique_boxes: int = 20,
    max_container_area_frac: float = 0.25,
) -> tuple[VectorFigureBlock, ...]:
    """Detect dense vector-art figure regions on a bypassed page.

    Reads ``page.get_bboxlog()`` in unrotated page coordinates, drops invalid
    rects, full-page backgrounds, and large enclosing container/callout frames
    (``area_frac > max_container_area_frac``), clusters surviving vector boxes
    with an O(N) grid-cell representative union-find (``margin_pt`` expansion), drops
    low-density decorative bars and tiny boxes (``< 30 pt``), and sorts the
    remaining regions top-to-bottom, left-to-right. Falls back to a single
    full-page :class:`VectorFigureBlock` if zero clusters survive.
    """
    if not valid_bbox(page_rect):
        return ()

    px0, py0, px1, py1 = page_rect
    page_area = (px1 - px0) * (py1 - py0)
    if page_area <= 0.0:
        return ()

    try:
        raw_log = page.get_bboxlog()
    except Exception as error:
        logger.warning(
            "Unable to inspect dense vector bounding boxes; falling back to full page",
            exc_info=error,
        )
        return _fallback_full_page(page_rect)

    # Deduplicate by 1-pt quantized key while retaining exact float union bbox
    # and raw op count so density filtering matches the un-deduplicated stream.
    dedup: dict[tuple[int, int, int, int], list[Any]] = {}
    max_box_area = page_area * max_container_area_frac

    for entry in raw_log:
        if not isinstance(entry, tuple) or len(entry) < 2:
            continue
        tag = entry[0]
        if tag not in _VECTOR_TAGS:
            continue
        raw_box = entry[1]
        if len(raw_box) != 4:
            continue
        x0 = float(raw_box[0])
        y0 = float(raw_box[1])
        x1 = float(raw_box[2])
        y1 = float(raw_box[3])
        if not (
            math.isfinite(x0)
            and math.isfinite(y0)
            and math.isfinite(x1)
            and math.isfinite(y1)
            and x1 >= x0
            and y1 >= y0
        ):
            continue

        cx0 = max(x0, px0)
        cy0 = max(y0, py0)
        cx1 = min(x1, px1)
        cy1 = min(y1, py1)
        if cx1 < cx0 or cy1 < cy0:
            continue

        box_area = (cx1 - cx0) * (cy1 - cy0)
        if box_area > max_box_area:
            continue

        key = (round(cx0), round(cy0), round(cx1), round(cy1))
        existing = dedup.get(key)
        if existing is None:
            dedup[key] = [cx0, cy0, cx1, cy1, 1]
        else:
            if cx0 < existing[0]:
                existing[0] = cx0
            if cy0 < existing[1]:
                existing[1] = cy0
            if cx1 > existing[2]:
                existing[2] = cx1
            if cy1 > existing[3]:
                existing[3] = cy1
            existing[4] += 1

    if not dedup:
        return _fallback_full_page(page_rect)

    boxes: list[BBox] = []
    op_counts: list[int] = []
    for item in dedup.values():
        boxes.append((item[0], item[1], item[2], item[3]))
        op_counts.append(item[4])

    groups = _cluster_boxes(boxes, margin_pt)
    surviving: list[BBox] = []
    for group in groups:
        unique_count = len(group)
        if unique_count < min_unique_boxes:
            continue
        total_ops = sum(op_counts[i] for i in group)
        if total_ops < min_cluster_ops:
            continue
        gx0 = min(boxes[i][0] for i in group)
        gy0 = min(boxes[i][1] for i in group)
        gx1 = max(boxes[i][2] for i in group)
        gy1 = max(boxes[i][3] for i in group)
        if (gx1 - gx0) < _MIN_FIGURE_DIM_PT or (gy1 - gy0) < _MIN_FIGURE_DIM_PT:
            continue
        surviving.append((gx0, gy0, gx1, gy1))

    if not surviving:
        return _fallback_full_page(page_rect)

    surviving.sort(key=lambda b: (b[1], b[0], b[3], b[2]))
    return tuple(VectorFigureBlock(bbox=bbox) for bbox in surviving)


__all__ = ["detect_dense_vector_figures", "is_dense_vector_page"]
