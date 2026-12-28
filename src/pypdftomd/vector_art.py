"""Dense vector-art and tiled-image page detection and figure clustering.

Pages with thousands of vector drawing operations (maps, scatterplots, complex
illustrations) or thousands of tiled raster image placements allocate hundreds
of megabytes or stall for minutes if materialized through
``page.get_cdrawings()``, ``TEXT_PRESERVE_IMAGES``, or
``page.get_image_info()``. This module provides:

- :func:`is_dense_vector_page`: a fast C-level ``mupdf.FzDevice2`` op counter
  that aborts immediately once ``op_cap`` fill/stroke path operations are
  exceeded.
- :func:`is_dense_image_page`: a fast C-level ``mupdf.FzDevice2`` op counter
  that aborts immediately once ``op_cap`` image placement operations
  (``fill_image`` / ``fill_image_mask``) are exceeded.
- :func:`scan_dense_artwork`: a single-pass C-level ``mupdf.FzDevice2`` scan
  returning both dense-vector and dense-image bypass flags plus whether the
  page has any image placements at all.
- :func:`detect_dense_vector_figures`: a ``page.get_bboxlog()`` spatial
  clusterer that filters out invalid rects, enclosing callout/background
  frames, and low-density decorative bars to locate dense artwork figures in
  unrotated page coordinates.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from pypdftomd.geometry import BBox, valid_bbox
from pypdftomd.page_model import VectorFigureBlock

logger = logging.getLogger(__name__)

_VECTOR_TAGS = frozenset({"fill-path", "stroke-path"})
_IMAGE_TAGS = frozenset({"fill-image", "fill-image-mask"})
_MIN_FIGURE_DIM_PT = 30.0
_MAX_IMAGE_AREA_FRAC = 0.90
DEFAULT_VECTOR_OP_CAP = 5000
DEFAULT_IMAGE_OP_CAP = 500


@dataclass(frozen=True, slots=True)
class DenseArtworkScan:
    """Result of a C-level scan; ``has_images`` means observed or unknown."""

    dense_vector: bool
    dense_images: bool
    has_images: bool
    has_shading: bool = False


def is_dense_vector_page(page: Any, *, op_cap: int = DEFAULT_VECTOR_OP_CAP) -> bool:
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


def _count_image_ops(
    page: Any, *, op_cap: int = DEFAULT_IMAGE_OP_CAP
) -> tuple[bool, bool]:
    """Return ``(dense_images, has_images)`` via a C-level ``FzDevice2`` pass."""
    page_this = getattr(page, "this", None)
    if page_this is None:
        return False, True

    try:
        from pymupdf import mupdf
    except Exception:
        return False, True

    class _ImageOpCounter(mupdf.FzDevice2):
        def __init__(self, cookie: Any, cap: int) -> None:
            super().__init__()
            self._cookie = cookie
            self._cap = cap
            self.ops = 0
            self.tripped = False
            self.use_virtual_fill_image()
            self.use_virtual_fill_image_mask()

        def fill_image(self, *_args: Any) -> None:
            self.ops += 1
            if self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

        def fill_image_mask(self, *_args: Any) -> None:
            self.ops += 1
            if self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

    try:
        cookie = mupdf.FzCookie()
        device = _ImageOpCounter(cookie, op_cap)
    except Exception:
        return False, True

    try:
        mupdf.fz_run_page(page_this, device, mupdf.FzMatrix(), cookie)
    except Exception as error:
        if not device.tripped:
            logger.debug(
                "Unable to count image ops on page: run failed", exc_info=error
            )
        return device.tripped, (device.ops > 0 or not device.tripped)
    finally:
        mupdf.fz_close_device(device)

    return device.tripped, bool(
        device.ops or cookie.m_internal.errors or cookie.m_internal.incomplete
    )


def is_dense_image_page(page: Any, *, op_cap: int = DEFAULT_IMAGE_OP_CAP) -> bool:
    """Return True when ``page`` exceeds ``op_cap`` image placement ops.

    Counts ``fill_image`` and ``fill_image_mask`` callbacks through a C-level
    ``mupdf.FzDevice2`` and sets ``cookie.m_internal.abort = 1`` on op
    ``op_cap + 1`` so pages with thousands of tiled image placements abort in
    milliseconds. Returns ``False`` gracefully on mock or non-PyMuPDF pages.
    """
    if getattr(page, "this", None) is None:
        return False
    tripped, _has_images = _count_image_ops(page, op_cap=op_cap)
    return tripped


def scan_dense_artwork(
    page: Any,
    *,
    vector_op_cap: int = DEFAULT_VECTOR_OP_CAP,
    image_op_cap: int = DEFAULT_IMAGE_OP_CAP,
) -> DenseArtworkScan:
    """Scan vector and image placement counts in one C-level pass on normal pages.

    On normal pages (neither cap exceeded), runs a single ``mupdf.FzDevice2``
    pass and returns ``dense_vector`` and ``dense_images`` flags. ``has_images``
    is true when an image op is observed or MuPDF reports an incomplete scan,
    since malformed images can emit no callback. When one cap aborts early,
    runs a fast targeted check for the other category. On mock or
    non-PyMuPDF pages, returns ``DenseArtworkScan(False, False, True)``.
    """
    page_this = getattr(page, "this", None)
    if page_this is None:
        return DenseArtworkScan(dense_vector=False, dense_images=False, has_images=True)

    try:
        from pymupdf import mupdf
    except Exception:
        return DenseArtworkScan(dense_vector=False, dense_images=False, has_images=True)

    class _ArtworkOpCounter(mupdf.FzDevice2):
        def __init__(self, cookie: Any, v_cap: int, i_cap: int) -> None:
            super().__init__()
            self._cookie = cookie
            self._v_cap = v_cap
            self._i_cap = i_cap
            self.vector_ops = 0
            self.image_ops = 0
            self.vector_tripped = False
            self.image_tripped = False
            self.shaded = False
            self.use_virtual_fill_path()
            self.use_virtual_stroke_path()
            self.use_virtual_fill_image()
            self.use_virtual_fill_image_mask()
            self.use_virtual_fill_shade()

        def fill_shade(self, *_args: Any) -> None:
            self.shaded = True

        def fill_path(self, *_args: Any) -> None:
            self.vector_ops += 1
            if self.vector_ops > self._v_cap:
                self.vector_tripped = True
                self._cookie.m_internal.abort = 1

        def stroke_path(self, *_args: Any) -> None:
            self.vector_ops += 1
            if self.vector_ops > self._v_cap:
                self.vector_tripped = True
                self._cookie.m_internal.abort = 1

        def fill_image(self, *_args: Any) -> None:
            self.image_ops += 1
            if self.image_ops > self._i_cap:
                self.image_tripped = True
                self._cookie.m_internal.abort = 1

        def fill_image_mask(self, *_args: Any) -> None:
            self.image_ops += 1
            if self.image_ops > self._i_cap:
                self.image_tripped = True
                self._cookie.m_internal.abort = 1

    try:
        cookie = mupdf.FzCookie()
        device = _ArtworkOpCounter(cookie, vector_op_cap, image_op_cap)
    except Exception:
        return DenseArtworkScan(dense_vector=False, dense_images=False, has_images=True)

    failed_unaborted = False
    try:
        mupdf.fz_run_page(page_this, device, mupdf.FzMatrix(), cookie)
    except Exception as error:
        if not (device.vector_tripped or device.image_tripped):
            failed_unaborted = True
            logger.debug(
                "Unable to scan artwork ops on page: run failed", exc_info=error
            )
    finally:
        mupdf.fz_close_device(device)

    if failed_unaborted:
        return DenseArtworkScan(dense_vector=False, dense_images=False, has_images=True)

    dense_vector = device.vector_tripped
    dense_images = device.image_tripped
    has_images = bool(
        device.image_ops or cookie.m_internal.errors or cookie.m_internal.incomplete
    )

    if dense_images and not dense_vector:
        dense_vector = is_dense_vector_page(page, op_cap=vector_op_cap)
    elif dense_vector and not dense_images:
        dense_images, targeted_has_images = _count_image_ops(page, op_cap=image_op_cap)
        has_images = has_images or targeted_has_images

    return DenseArtworkScan(
        dense_vector=dense_vector,
        dense_images=dense_images,
        has_images=has_images,
        has_shading=device.shaded,
    )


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
    include_images: bool = False,
) -> tuple[VectorFigureBlock, ...]:
    """Detect dense artwork figure regions on a bypassed page.

    Reads ``page.get_bboxlog()`` in unrotated page coordinates, drops invalid
    rects, full-page backgrounds, and large enclosing container/callout frames
    (``area_frac > max_container_area_frac``), clusters surviving artwork boxes
    with an O(N) grid-cell representative union-find (``margin_pt`` expansion), drops
    low-density decorative bars and tiny boxes (``< 30 pt``), and sorts the
    remaining regions top-to-bottom, left-to-right. When ``include_images`` is
    True, ``fill-image`` and ``fill-image-mask`` entries are clustered alongside
    vector paths (allowing larger non-background image boxes up to 90% of page
    area and letting image-bearing clusters bypass the vector density thresholds
    while keeping the ``>= 30 pt`` dimension gate) so dense tiled-image pages
    export composite raster figures and preserve isolated ordinary images.
    Falls back to a single full-page :class:`VectorFigureBlock` if zero
    clusters survive.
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

    # Deduplicate by 1-pt quantized key while retaining exact float union bbox,
    # raw op count, and whether any entry in the box is an image placement.
    allowed_tags = (_VECTOR_TAGS | _IMAGE_TAGS) if include_images else _VECTOR_TAGS
    dedup: dict[tuple[int, int, int, int], list[Any]] = {}
    max_vector_box_area = page_area * max_container_area_frac
    max_image_box_area = page_area * max(max_container_area_frac, _MAX_IMAGE_AREA_FRAC)

    for entry in raw_log:
        if not isinstance(entry, tuple) or len(entry) < 2:
            continue
        tag = entry[0]
        if tag not in allowed_tags:
            continue
        is_image = include_images and tag in _IMAGE_TAGS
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
        max_box_area = max_image_box_area if is_image else max_vector_box_area
        if box_area > max_box_area:
            continue

        key = (round(cx0), round(cy0), round(cx1), round(cy1))
        existing = dedup.get(key)
        if existing is None:
            dedup[key] = [cx0, cy0, cx1, cy1, 1, is_image]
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
            if is_image:
                existing[5] = True

    if not dedup:
        return _fallback_full_page(page_rect)

    boxes: list[BBox] = []
    op_counts: list[int] = []
    has_image_flags: list[bool] = []
    for item in dedup.values():
        boxes.append((item[0], item[1], item[2], item[3]))
        op_counts.append(item[4])
        has_image_flags.append(bool(item[5]))

    groups = _cluster_boxes(boxes, margin_pt)
    surviving: list[BBox] = []
    for group in groups:
        has_image = include_images and any(has_image_flags[i] for i in group)
        if not has_image:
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


__all__ = [
    "DEFAULT_IMAGE_OP_CAP",
    "DEFAULT_VECTOR_OP_CAP",
    "DenseArtworkScan",
    "detect_dense_vector_figures",
    "is_dense_image_page",
    "is_dense_vector_page",
    "scan_dense_artwork",
]
