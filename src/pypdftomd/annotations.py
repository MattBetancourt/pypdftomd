"""Read visible PDF comments, FreeText annotations, and StrikeOut quads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from pypdftomd.page_model import PageAnnotation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox

_HIDDEN_ANNOT_MASK: Final[int] = 2 | 32  # PDF_ANNOT_IS_HIDDEN | PDF_ANNOT_IS_NO_VIEW
_STRIKEOUT_PADDING_PT: Final[float] = 1.0
_COMMENT_TYPES: Final[frozenset[str]] = frozenset(
    {"Text", "Highlight", "Underline", "Squiggly", "StrikeOut", "Caret"}
)


def _rect_bbox(rect: Any) -> BBox | None:
    if rect is None:
        return None
    try:
        x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
    except Exception:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _quad_bboxes(vertices: Any, fallback_rect: BBox | None = None) -> tuple[BBox, ...]:
    """Convert MuPDF quad ``vertices`` (groups of 4 points) into axis-aligned bboxes."""
    if not vertices or len(vertices) < 4:
        return (fallback_rect,) if fallback_rect is not None else ()
    quads: list[BBox] = []
    for index in range(0, len(vertices) - 3, 4):
        group = vertices[index : index + 4]
        try:
            xs = [float(pt[0]) for pt in group]
            ys = [float(pt[1]) for pt in group]
        except Exception:
            continue
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if x1 > x0 and y1 > y0:
            quads.append((x0, y0, x1, y1))
    if quads:
        return tuple(quads)
    return (fallback_rect,) if fallback_rect is not None else ()


def read_page_annotations(page: Any) -> tuple[PageAnnotation, ...]:
    """Read visible non-link, non-widget annotations in unrotated page coordinates.

    Skips annotations with ``PDF_ANNOT_IS_HIDDEN`` (bit 2) or
    ``PDF_ANNOT_IS_NO_VIEW`` (bit 32). Returns an empty tuple when the page has
    no annotations or cannot be inspected.
    """
    annots_fn = getattr(page, "annots", None)
    if annots_fn is None:
        return ()
    try:
        raw_annots = list(annots_fn() or ())
    except Exception:
        return ()
    if not raw_annots:
        return ()

    result: list[PageAnnotation] = []
    for annot in raw_annots:
        try:
            flags = int(getattr(annot, "flags", 0) or 0)
            if flags & _HIDDEN_ANNOT_MASK:
                continue
            annot_type = getattr(annot, "type", None)
            if not isinstance(annot_type, tuple) or len(annot_type) < 2:
                continue
            type_name = str(annot_type[1])
            info = getattr(annot, "info", None)
            raw_content = info.get("content", "") if isinstance(info, dict) else ""
            content = str(raw_content).strip() if raw_content else ""
            if type_name == "StrikeOut":
                quads = _quad_bboxes(getattr(annot, "vertices", None))
                if quads:
                    bbox: BBox | None = (
                        min(q[0] for q in quads),
                        min(q[1] for q in quads),
                        max(q[2] for q in quads),
                        max(q[3] for q in quads),
                    )
                else:
                    bbox = _rect_bbox(getattr(annot, "rect", None))
                    if bbox is None:
                        continue
                    quads = (bbox,)
                result.append(
                    PageAnnotation(
                        kind="strikeout",
                        bbox=bbox,
                        text=content,
                        quads=quads,
                    )
                )
            else:
                bbox = _rect_bbox(getattr(annot, "rect", None))
                if bbox is None:
                    continue
                if type_name == "FreeText":
                    if content:
                        result.append(
                            PageAnnotation(kind="freetext", bbox=bbox, text=content)
                        )
                elif type_name in _COMMENT_TYPES and content:
                    result.append(
                        PageAnnotation(kind="comment", bbox=bbox, text=content)
                    )
        except Exception:
            continue
    return tuple(result)


def strikeout_quads(annotations: Sequence[PageAnnotation]) -> tuple[BBox, ...]:
    """Return all StrikeOut quad bboxes from ``annotations``."""
    quads: list[BBox] = []
    for annot in annotations:
        if annot.kind == "strikeout":
            quads.extend(annot.quads if annot.quads else (annot.bbox,))
    return tuple(quads)


def bbox_center_in_quads(
    bbox: BBox,
    quads: Sequence[BBox],
    *,
    padding: float = _STRIKEOUT_PADDING_PT,
) -> bool:
    """Return whether the center of ``bbox`` falls within any quad in ``quads``."""
    if not quads:
        return False
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    for qx0, qy0, qx1, qy1 in quads:
        if (
            qx0 - padding <= cx <= qx1 + padding
            and qy0 - padding <= cy <= qy1 + padding
        ):
            return True
    return False


__all__ = [
    "bbox_center_in_quads",
    "read_page_annotations",
    "strikeout_quads",
]
