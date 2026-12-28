"""Page geometry intake: one PyMuPDF page read into typed page values."""

from __future__ import annotations

import logging
import math
from array import array
from typing import TYPE_CHECKING, Any, Final

from pypdftomd.annotations import (
    bbox_center_in_quads,
    read_page_annotations,
    strikeout_quads,
)
from pypdftomd.font_semantics import (
    find_glyph_evidence,
    restyle_characters,
    unresolved_block_count,
)
from pypdftomd.fonts import (
    page_uses_unsafe_type3_fonts,
    read_texttrace_sizes,
    span_axis_size,
)
from pypdftomd.form_fields import (
    checkbox_marker,
    match_form_widget,
    read_form_widgets,
)
from pypdftomd.glyphs import normalize_adobe_math_pieces
from pypdftomd.links import read_link_annotations
from pypdftomd.page_model import (
    SEGMENT_KIND_CURVE,
    SEGMENT_KIND_LINE,
    SEGMENT_KIND_QUAD,
    SEGMENT_KIND_RECT,
    Char,
    DrawnPath,
    ImageBlock,
    PackedSegments,
    PageGeometry,
    SourceLine,
    Span,
)
from pypdftomd.structured_text import (
    without_clipped_rawdict_copies,
    without_overprint_rawdict_copies,
)
from pypdftomd.types import BlockType
from pypdftomd.vector_art import (
    DEFAULT_VECTOR_OP_CAP,
    detect_dense_vector_figures,
    scan_dense_artwork,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pypdftomd.font_semantics import DocumentFontCache, GlyphKey
    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import PathPaint, PathSegment, VectorFigureBlock

_PAINTS: Final[dict[str, PathPaint]] = {
    "f": "fill",
    "s": "stroke",
    "fs": "fill_stroke",
}
_MAX_METRIC_SPAN: Final[float] = 2.0
_FALLBACK_ASCENDER: Final[float] = 0.8
_FALLBACK_DESCENDER: Final[float] = -0.2
_METRIC_SYMMETRY_TOLERANCE: Final[float] = 0.05
_AXIS_ZERO_EPS: Final[float] = 1e-6
_AXIS_MAJOR_MIN: Final[float] = 0.5
_UNSET: Final[object] = object()
_Y_BAND_PT: Final[float] = 32.0
_MAX_INDEXED_BANDS: Final[int] = 16

_OpaqueShape = tuple[
    int, tuple[float, float, float, float], tuple[float, float, float], bool
]
_IndexedShape = tuple[
    int, int, tuple[float, float, float, float], tuple[float, float, float], bool
]


def _bbox(value: Any) -> BBox:
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _oversized_metrics(span: dict[str, Any]) -> tuple[float, float] | None:
    """Return ``(ascender, descender)`` when rawdict font metrics are oversized."""
    asc_raw = span.get("ascender")
    desc_raw = span.get("descender")
    if asc_raw is None or desc_raw is None:
        return None
    try:
        asc = float(asc_raw)
        desc = float(desc_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(asc) and math.isfinite(desc)):
        return None
    return (asc, desc) if asc - desc > _MAX_METRIC_SPAN else None


def _ascender_on_low_side(
    low_reach: float,
    high_reach: float,
    ascender: float,
    descender: float,
    v_scale: float,
    default: bool,
) -> bool:
    """Say whether the ascender lies on the low-coordinate side of the baseline.

    The raw box reaches ``ascender * v_scale`` on the ascender side and
    ``-descender * v_scale`` on the other, so whichever reading fits the raw
    reaches better wins, which holds for mirrored text where the line direction
    does not say. When the two metrics are about equal the reaches cannot
    tell, and ``default`` (from the line direction) decides.
    """
    metric_span = ascender - descender
    if abs(ascender + descender) <= _METRIC_SYMMETRY_TOLERANCE * metric_span:
        return default
    ascender_reach = ascender * v_scale
    descender_reach = -descender * v_scale
    ascender_low_misfit = abs(low_reach - ascender_reach) + abs(
        high_reach - descender_reach
    )
    ascender_high_misfit = abs(low_reach - descender_reach) + abs(
        high_reach - ascender_reach
    )
    return ascender_low_misfit <= ascender_high_misfit


def _clamp_perpendicular_span(
    low: float,
    high: float,
    origin: float,
    ascender: float,
    descender: float,
    default_ascender_low: bool,
) -> tuple[float, float] | None:
    """Return clamped ``(low, high)`` bounds around ``origin``, or ``None``."""
    extent = high - low
    if extent <= 0.0:
        return None
    v_scale = extent / (ascender - descender)
    if _ascender_on_low_side(
        origin - low, high - origin, ascender, descender, v_scale, default_ascender_low
    ):
        return (
            origin - _FALLBACK_ASCENDER * v_scale,
            origin - _FALLBACK_DESCENDER * v_scale,
        )
    return (
        origin + _FALLBACK_DESCENDER * v_scale,
        origin + _FALLBACK_ASCENDER * v_scale,
    )


def _clamp_axis_bbox(
    bbox: BBox,
    origin: tuple[float, float],
    direction: tuple[float, float],
    metrics: tuple[float, float],
) -> BBox | None:
    """Clamp perpendicular bbox bounds around ``origin`` for oversized metrics."""
    dir_x, dir_y = direction
    x0, y0, x1, y1 = bbox
    ox, oy = origin
    ascender, descender = metrics
    if abs(dir_y) < _AXIS_ZERO_EPS and abs(dir_x) > _AXIS_MAJOR_MIN:
        clamped = _clamp_perpendicular_span(
            y0, y1, oy, ascender, descender, default_ascender_low=dir_x > 0.0
        )
        return None if clamped is None else (x0, clamped[0], x1, clamped[1])
    if abs(dir_x) < _AXIS_ZERO_EPS and abs(dir_y) > _AXIS_MAJOR_MIN:
        clamped = _clamp_perpendicular_span(
            x0, x1, ox, ascender, descender, default_ascender_low=dir_y < 0.0
        )
        return None if clamped is None else (clamped[0], y0, clamped[1], y1)
    return None


def _union_bboxes(bboxes: Sequence[BBox]) -> BBox:
    return (
        min(box[0] for box in bboxes),
        min(box[1] for box in bboxes),
        max(box[2] for box in bboxes),
        max(box[3] for box in bboxes),
    )


_ZERO_WIDTH_SPACE: Final = "\u200b"


def _dict_text(text: str) -> str:
    """Substitute U+FFFD for lone surrogates, as MuPDF's ``dict`` output does.

    Also drop zero-width spaces (U+200B): a Cf format control, not Python
    whitespace, so no downstream ``strip`` or ``\\s`` collapse removes it and
    it would otherwise reach words, table cells and both outputs. U+200B is
    only a line-break opportunity (UAX #14 class ZW) with no width, glyph or
    shaping join, so removing it never changes the visible words. The
    script-sensitive neighbours U+200C/U+200D (joiner controls) are preserved:
    dropping a joiner would alter Perso-Arabic and Indic shaping and emoji
    ZWJ sequences.

    Finally read Adobe's private-use extensible math pieces as the Unicode math
    pieces they stand for, one scalar for one scalar.
    """
    cleaned = "".join(
        ""
        if character == _ZERO_WIDTH_SPACE
        else "\ufffd"
        if 0xD800 <= ord(character) <= 0xDFFF
        else character
        for character in text
    )
    return normalize_adobe_math_pieces(cleaned)


def _points_bbox(raw_points: Sequence[Any]) -> BBox:
    """Fallback bbox computation for non-standard point-sequence arities."""
    points = [(float(x), float(y)) for x, y in raw_points]
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return (min(xs), min(ys), max(xs), max(ys))


def _append_synthetic_widget_text(
    chars: list[Char],
    spans: list[Span],
    lines: list[SourceLine],
    *,
    block_no: int,
    widget_id: int,
    bbox: BBox,
    text: str,
) -> None:
    """Append synthetic ``SourceLine``, ``Span``, and ``Char`` records for a widget."""
    text_lines = [part.strip() for part in text.splitlines() if part.strip()]
    if not text_lines:
        return
    x0, y0, x1, y1 = bbox
    width = max(1.0, x1 - x0)
    total_height = max(1.0, y1 - y0)
    row_height = total_height / len(text_lines)
    font_size = min(max(row_height * 0.8, 8.0), 12.0)
    for row_index, row_text in enumerate(text_lines):
        ly0 = y0 + row_index * row_height
        ly1 = ly0 + row_height
        baseline = ly0 + 0.8 * row_height
        line_id = len(lines)
        span_id = len(spans)
        step = width / len(row_text)
        for char_index, ch in enumerate(row_text):
            cx0 = x0 + char_index * step
            cx1 = cx0 + step
            chars.append(
                Char(
                    text=ch,
                    bbox=(cx0, ly0, cx1, ly1),
                    origin=(cx0, baseline),
                    span_id=span_id,
                )
            )
        line_box: BBox = (x0, ly0, x1, ly1)
        spans.append(
            Span(
                id=span_id,
                line_id=line_id,
                block_no=block_no,
                font="Helvetica",
                size=font_size,
                flags=0,
                bbox=line_box,
                origin=(x0, baseline),
                axis_size=font_size,
                form_widget_id=widget_id,
            )
        )
        lines.append(
            SourceLine(
                id=line_id,
                block_no=block_no,
                bbox=line_box,
                direction=(1.0, 0.0),
            )
        )


_CLIPPED_CHAR_FLAG: Final[int] = 64
_WHITE_LUMINANCE_MIN: Final[float] = 0.95
_SAME_COLOR_DISTANCE_MAX: Final[float] = 0.08
_COVER_RATIO_MIN: Final[float] = 0.6


def _color_rgb_tuple(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, int):
        r = ((value >> 16) & 0xFF) / 255.0
        g = ((value >> 8) & 0xFF) / 255.0
        b = (value & 0xFF) / 255.0
        return (r, g, b)
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            g = float(value[0])
            return (g, g, g)
        if len(value) >= 3:
            return (float(value[0]), float(value[1]), float(value[2]))
    return None


def _luminance(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _color_distance(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _overlap_ratio(inner: BBox, outer: BBox) -> float:
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if area <= 0.0:
        return 0.0
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return (ix * iy) / area


def _is_solid_rect_drawing(drawing: dict[str, Any]) -> bool:
    """Return True when a drawing's items form a single solid axis-aligned box."""
    items = drawing.get("items") or ()
    if len(items) == 1:
        return items[0][0] in ("re", "qu")
    if len(items) != 4 or not all(item[0] == "l" and len(item) >= 3 for item in items):
        return False
    rect = drawing.get("rect")
    if rect is None:
        return False
    x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
    if x1 <= x0 or y1 <= y0:
        return False
    tol = 0.5
    h_ys: list[float] = []
    v_xs: list[float] = []
    for item in items:
        p0, p1 = item[1], item[2]
        ax, ay = float(p0[0]), float(p0[1])
        bx, by = float(p1[0]), float(p1[1])
        if abs(ay - by) <= tol and abs(ax - bx) > tol:
            if abs(min(ax, bx) - x0) > tol or abs(max(ax, bx) - x1) > tol:
                return False
            h_ys.append(0.5 * (ay + by))
        elif abs(ax - bx) <= tol and abs(ay - by) > tol:
            if abs(min(ay, by) - y0) > tol or abs(max(ay, by) - y1) > tol:
                return False
            v_xs.append(0.5 * (ax + bx))
        else:
            return False
    if len(h_ys) != 2 or len(v_xs) != 2:
        return False
    h_ys.sort()
    v_xs.sort()
    return (
        abs(h_ys[0] - y0) <= tol
        and abs(h_ys[1] - y1) <= tol
        and abs(v_xs[0] - x0) <= tol
        and abs(v_xs[1] - x1) <= tol
    )


def _filled_drawing_bboxes(drawing: dict[str, Any]) -> list[tuple[BBox, bool]]:
    """Return ``(bbox, is_solid_rect)`` entries for an opaque filled drawing.

    Multi-rectangle paths (such as table header rows emitted in one drawing)
    decompose into their exact individual ``re`` rectangles; non-rectangular
    filled shapes (charts, curved panels) return their bounding box with
    ``is_solid_rect=False`` so they act as contrasting backgrounds without
    falsely triggering covered or same-color warnings from loose bounds.
    """
    if _is_solid_rect_drawing(drawing):
        rect = drawing.get("rect")
        if rect is None:
            return []
        rbbox: BBox = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        return [(rbbox, True)] if rbbox[2] > rbbox[0] and rbbox[3] > rbbox[1] else []
    items = drawing.get("items") or ()
    if items and all(item[0] == "re" and len(item) >= 2 for item in items):
        sub_rects: list[BBox] = []
        for item in items:
            sub = item[1]
            sbbox: BBox = (float(sub[0]), float(sub[1]), float(sub[2]), float(sub[3]))
            if sbbox[2] > sbbox[0] and sbbox[3] > sbbox[1]:
                sub_rects.append(sbbox)
        # Overlapping rectangles under even-odd fill (e.g. concentric border
        # frames) carve a hollow interior rather than filling their outer bounds.
        if drawing.get("even_odd"):
            for idx, left in enumerate(sub_rects):
                for right in sub_rects[idx + 1 :]:
                    if min(left[2], right[2]) > max(left[0], right[0]) and min(
                        left[3], right[3]
                    ) > max(left[1], right[1]):
                        return []
        return [(sbbox, True) for sbbox in sub_rects]
    rect = drawing.get("rect")
    if rect is None:
        return []
    rbbox = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
    return [(rbbox, False)] if rbbox[2] > rbbox[0] and rbbox[3] > rbbox[1] else []


def _y_band_range(bbox: BBox) -> tuple[int, int] | None:
    """Return inclusive vertical band indices for ``bbox``, or None if non-finite."""
    y0, y1 = bbox[1], bbox[3]
    if not (math.isfinite(y0) and math.isfinite(y1)):
        return None
    return (math.floor(y0 / _Y_BAND_PT), math.floor(y1 / _Y_BAND_PT))


def _index_text_bboxes(
    text_bboxes: Sequence[BBox],
) -> tuple[dict[int, list[BBox]], list[BBox]]:
    """Bucket text bounding boxes into vertical bands plus a tall-box overflow list."""
    bands: dict[int, list[BBox]] = {}
    tall: list[BBox] = []
    for bbox in text_bboxes:
        band_range = _y_band_range(bbox)
        if band_range is None or band_range[1] - band_range[0] > _MAX_INDEXED_BANDS:
            tall.append(bbox)
            continue
        for band in range(band_range[0], band_range[1] + 1):
            bands.setdefault(band, []).append(bbox)
    return bands, tall


def _overlaps_any_text(
    rbbox: BBox, text_bands: dict[int, list[BBox]], tall_text: Sequence[BBox]
) -> bool:
    """Return whether ``rbbox`` overlaps at least one indexed text bounding box."""
    rx0, ry0, rx1, ry1 = rbbox
    for tb in tall_text:
        if min(tb[2], rx1) > max(tb[0], rx0) and min(tb[3], ry1) > max(tb[1], ry0):
            return True
    band_range = _y_band_range(rbbox)
    if band_range is None:
        return False
    b0, b1 = band_range
    if b1 - b0 > _MAX_INDEXED_BANDS:
        for band_key, band_boxes in text_bands.items():
            if b0 <= band_key <= b1:
                for tb in band_boxes:
                    if min(tb[2], rx1) > max(tb[0], rx0) and min(tb[3], ry1) > max(
                        tb[1], ry0
                    ):
                        return True
        return False
    for band_key in range(b0, b1 + 1):
        band_boxes = text_bands.get(band_key)
        if not band_boxes:
            continue
        for tb in band_boxes:
            if min(tb[2], rx1) > max(tb[0], rx0) and min(tb[3], ry1) > max(tb[1], ry0):
                return True
    return False


def _index_opaque_shapes(
    opaque_shapes: Sequence[_OpaqueShape],
) -> tuple[dict[int, list[_IndexedShape]], list[_IndexedShape]]:
    """Bucket opaque drawing shapes into vertical bands plus a tall-shape list."""
    bands: dict[int, list[_IndexedShape]] = {}
    tall: list[_IndexedShape] = []
    for idx, (dseq, rbbox, fill_rgb, is_solid_rect) in enumerate(opaque_shapes):
        entry: _IndexedShape = (idx, dseq, rbbox, fill_rgb, is_solid_rect)
        band_range = _y_band_range(rbbox)
        if band_range is None or band_range[1] - band_range[0] > _MAX_INDEXED_BANDS:
            tall.append(entry)
            continue
        for band in range(band_range[0], band_range[1] + 1):
            bands.setdefault(band, []).append(entry)
    return bands, tall


def _iter_candidate_shapes(
    bbox: BBox,
    shape_bands: dict[int, list[_IndexedShape]],
    tall_shapes: Sequence[_IndexedShape],
) -> Iterator[_OpaqueShape]:
    """Yield unique opaque shapes whose vertical bands intersect ``bbox``."""
    for _, dseq, rbbox, fill_rgb, is_solid_rect in tall_shapes:
        yield (dseq, rbbox, fill_rgb, is_solid_rect)
    band_range = _y_band_range(bbox)
    if band_range is None:
        return
    b0, b1 = band_range
    if b0 == b1:
        for _, dseq, rbbox, fill_rgb, is_solid_rect in shape_bands.get(b0, ()):
            yield (dseq, rbbox, fill_rgb, is_solid_rect)
        return
    seen: set[int] = set()
    if b1 - b0 > _MAX_INDEXED_BANDS:
        for band_key, entries in shape_bands.items():
            if b0 <= band_key <= b1:
                for idx, dseq, rbbox, fill_rgb, is_solid_rect in entries:
                    if idx not in seen:
                        seen.add(idx)
                        yield (dseq, rbbox, fill_rgb, is_solid_rect)
        return
    for band_key in range(b0, b1 + 1):
        entries = shape_bands.get(band_key)
        if not entries:
            continue
        for idx, dseq, rbbox, fill_rgb, is_solid_rect in entries:
            if idx not in seen:
                seen.add(idx)
                yield (dseq, rbbox, fill_rgb, is_solid_rect)


def _detect_hidden_text_reasons(
    page: Any,
    blocks: Sequence[dict[str, Any]],
    *,
    dense_vector_bypassed: bool,
    raw_drawings: Any = _UNSET,
) -> tuple[str, ...]:
    """Detect invisible, white-on-white, same-color, or covered text on ``page``.

    Legitimate invisible OCR text layers (pages with no non-whitespace visible
    text) are not flagged. Calls ``get_texttrace()`` only when an invisible
    span candidate, a white span, or an opaque filled rectangle overlapping
    text is present.
    """
    visible_count = 0
    invisible_count = 0
    has_white_span = False
    text_bboxes: list[BBox] = []
    white_bboxes: list[BBox] = []
    image_bboxes: list[BBox] = []
    for block in blocks:
        if block.get("type", BlockType.TEXT) == BlockType.IMAGE:
            if "bbox" in block:
                ibbox = _bbox(block["bbox"])
                if ibbox[2] > ibbox[0] and ibbox[3] > ibbox[1]:
                    image_bboxes.append(ibbox)
            continue
        for line in block.get("lines", ()):
            for span in line.get("spans", ()):
                chars = span.get("chars", ())
                if not any(char.get("c", "").strip() for char in chars):
                    continue
                alpha = int(span.get("alpha", 255))
                char_flags = int(span.get("char_flags", 0))
                if alpha == 0 and not (char_flags & _CLIPPED_CHAR_FLAG):
                    invisible_count += 1
                    continue
                visible_count += 1
                sbbox = _bbox(span["bbox"])
                text_bboxes.append(sbbox)
                rgb = _color_rgb_tuple(span.get("color"))
                if rgb is not None and _luminance(rgb) >= _WHITE_LUMINANCE_MIN:
                    has_white_span = True
                    white_bboxes.append(sbbox)

    if visible_count == 0:
        return ()

    opaque_shapes: list[tuple[int, BBox, tuple[float, float, float], bool]] = []
    drawings_inspected = False
    if not dense_vector_bypassed and text_bboxes:
        text_bands, tall_text = _index_text_bboxes(text_bboxes)
        if raw_drawings is _UNSET:
            try:
                drawings = page.get_cdrawings() or ()
            except Exception:
                drawings = ()
            else:
                drawings_inspected = True
        elif raw_drawings is not None:
            drawings = raw_drawings
            drawings_inspected = True
        else:
            drawings = ()
        for drawing in drawings:
            if not isinstance(drawing, dict):
                continue
            if drawing.get("type") not in ("f", "fs"):
                continue
            fill_rgb = _color_rgb_tuple(drawing.get("fill"))
            if fill_rgb is None:
                continue
            fill_opacity = drawing.get("fill_opacity")
            if fill_opacity is not None and float(fill_opacity) < 0.9:
                continue
            dseq = int(drawing.get("seqno", -1))
            for rbbox, is_solid_rect in _filled_drawing_bboxes(drawing):
                if _overlaps_any_text(rbbox, text_bands, tall_text):
                    opaque_shapes.append((dseq, rbbox, fill_rgb, is_solid_rect))

    has_solid_rect = any(shape[3] for shape in opaque_shapes)
    reasons: set[str] = set()
    if invisible_count > 0 or has_white_span or has_solid_rect:
        shape_bands, tall_shapes = _index_opaque_shapes(opaque_shapes)
        if has_white_span:
            try:
                raw_images = page.get_image_info(hashes=False) or ()
            except Exception:
                raw_images = ()
            for info in raw_images:
                if not isinstance(info, dict) or "bbox" not in info:
                    continue
                ibbox = _bbox(info["bbox"])
                if ibbox[2] > ibbox[0] and ibbox[3] > ibbox[1]:
                    image_bboxes.append(ibbox)
        try:
            traces = page.get_texttrace() or ()
        except Exception:
            traces = ()
        type3_fonts: set[str] = set()
        if any(int(trace.get("type", 0)) == 3 for trace in traces):
            try:
                page_fonts = page.get_fonts() or ()
            except Exception:
                page_fonts = ()
            for font_entry in page_fonts:
                if len(font_entry) >= 4 and font_entry[2] == "Type3":
                    type3_fonts.add(str(font_entry[3]))
        if drawings_inspected and not traces and has_white_span and not opaque_shapes:
            if any(
                not any(
                    _overlap_ratio(wb, ib) >= _COVER_RATIO_MIN for ib in image_bboxes
                )
                for wb in white_bboxes
            ):
                reasons.add("white_on_white")
        has_invisible_trace = False
        has_visible_trace = False
        for trace in traces:
            chars = trace.get("chars", ())
            if not any(
                0 <= (code := int(ch[0])) <= 0x10FFFF and chr(code).strip()
                for ch in chars
            ):
                continue
            if int(trace.get("type", 0)) == 3:
                if str(trace.get("font", "")) in type3_fonts:
                    has_visible_trace = True
                    continue
                has_invisible_trace = True
                continue
            has_visible_trace = True
            if not (has_white_span or has_solid_rect):
                continue
            tbbox = _bbox(trace["bbox"])
            tseq = int(trace.get("seqno", 0))
            trgb = _color_rgb_tuple(trace.get("color"))
            if trgb is None:
                continue
            covered = False
            behind_shapes: list[tuple[int, tuple[float, float, float], bool]] = []
            for dseq, rbbox, fill_rgb, is_solid_rect in _iter_candidate_shapes(
                tbbox, shape_bands, tall_shapes
            ):
                if _overlap_ratio(tbbox, rbbox) < _COVER_RATIO_MIN:
                    continue
                if dseq > tseq:
                    if is_solid_rect:
                        covered = True
                elif dseq < tseq:
                    behind_shapes.append((dseq, fill_rgb, is_solid_rect))
            if covered:
                reasons.add("covered")
                continue
            if behind_shapes:
                _, top_fill, top_is_solid_rect = max(
                    behind_shapes, key=lambda item: item[0]
                )
                if (
                    top_is_solid_rect
                    and _color_distance(trgb, top_fill) <= _SAME_COLOR_DISTANCE_MAX
                ):
                    reasons.add("same_color")
            elif drawings_inspected and _luminance(trgb) >= _WHITE_LUMINANCE_MIN:
                if any(
                    _overlap_ratio(tbbox, ib) >= _COVER_RATIO_MIN for ib in image_bboxes
                ):
                    continue
                char_bboxes = [
                    _bbox(ch[3])
                    for ch in chars
                    if len(ch) >= 4
                    and 0 <= (code := int(ch[0])) <= 0x10FFFF
                    and chr(code).strip()
                    and ch[3][2] > ch[3][0]
                    and ch[3][3] > ch[3][1]
                ]
                if not char_bboxes or any(
                    not any(
                        dseq < tseq
                        and _overlap_ratio(cbbox, rbbox) >= _COVER_RATIO_MIN
                        and _color_distance(trgb, fill_rgb) > _SAME_COLOR_DISTANCE_MAX
                        for dseq, rbbox, fill_rgb, _ in _iter_candidate_shapes(
                            cbbox, shape_bands, tall_shapes
                        )
                    )
                    and not any(
                        _overlap_ratio(cbbox, ib) >= _COVER_RATIO_MIN
                        for ib in image_bboxes
                    )
                    for cbbox in char_bboxes
                ):
                    reasons.add("white_on_white")
        if has_invisible_trace and has_visible_trace:
            reasons.add("invisible")

    return tuple(sorted(reasons))


def read_drawn_paths(
    page: Any,
    *,
    raw_drawings: Any = _UNSET,
) -> tuple[DrawnPath, ...] | None:
    """Return the page's vector drawings as typed paths, or None on failure.

    The read is the raw ``get_cdrawings`` list; ``get_drawings`` only wraps it
    in ``Rect``, ``Quad`` and ``Point`` objects, whose conversions of the
    consumed fields (including ``Rect.normalize`` for ``re`` and ``Quad.rect``
    over ``ul, ur, lr, ll`` for ``qu``) are reproduced directly on the raw
    tuples and stored in compact :class:`PackedSegments` buffers. Drawings
    without a known paint type or bounding box are skipped. Any exception
    while reading or converting drawings yields None.
    """
    try:
        if raw_drawings is _UNSET:
            raw_drawings = page.get_cdrawings()
        elif raw_drawings is None:
            return None
        if not raw_drawings:
            return ()
        paints = _PAINTS
        paths: list[DrawnPath] = []
        append_path = paths.append
        drawn_path_cls = DrawnPath
        packed_from_trusted = PackedSegments._from_trusted_buffers
        float_cls = float
        dict_cls = dict
        tuple_cls = tuple
        array_cls = array
        bytearray_cls = bytearray
        bytes_cls = bytes
        line_code = SEGMENT_KIND_LINE
        curve_code = SEGMENT_KIND_CURVE
        rect_code = SEGMENT_KIND_RECT
        quad_code = SEGMENT_KIND_QUAD
        copysign = math.copysign
        color_cache: dict[tuple[float, ...], tuple[float, ...]] = {}
        scalar_cache: dict[float, float] = {}

        def _intern_scalar(raw: Any) -> float | None:
            if raw is None:
                return None
            val = float_cls(raw)
            if val != val or (val == 0.0 and copysign(1.0, val) < 0.0):
                return copysign(val, val)
            cached = scalar_cache.get(val)
            if cached is None:
                cached = copysign(val, val)
                scalar_cache[cached] = cached
            return cached

        def _intern_color(raw: Any) -> tuple[float, ...] | None:
            if raw is None:
                return None
            key = (
                raw
                if type(raw) is tuple_cls and all(type(v) is float_cls for v in raw)
                else tuple_cls(float_cls(v) for v in raw)
            )
            if any(v != v or (v == 0.0 and copysign(1.0, v) < 0.0) for v in key):
                return tuple_cls(copysign(v, v) for v in key)
            cached = color_cache.get(key)
            if cached is None:
                cached = tuple_cls(copysign(v, v) for v in key)
                color_cache[cached] = cached
            return cached

        index = 0
        for drawing in raw_drawings:
            if not isinstance(drawing, dict_cls):
                continue
            path_id = index
            index += 1
            paint = paints.get(drawing.get("type", ""))
            if paint is None:
                continue
            rect = drawing.get("rect")
            if rect is None:
                continue
            rx0, ry0, rx1, ry1 = rect
            # Allocate fresh bit-exact floats/tuple (preserving -0.0 and NaN)
            # so PyMuPDF's temporary get_cdrawings pymalloc arenas are not pinned.
            fx0 = float_cls(rx0)
            fy0 = float_cls(ry0)
            fx1 = float_cls(rx1)
            fy1 = float_cls(ry1)
            bbox: BBox = (
                copysign(fx0, fx0),
                copysign(fy0, fy0),
                copysign(fx1, fx1),
                copysign(fy1, fy1),
            )

            fill = _intern_color(drawing.get("fill"))
            stroke = _intern_color(drawing.get("color"))

            items = drawing.get("items")
            segments: Sequence[PathSegment]
            if items:
                kinds = bytearray_cls()
                coords: list[float] = []
                append_kind = kinds.append
                extend_coords = coords.extend
                for item in items:
                    op = item[0]
                    if op == "l":
                        if len(item) == 3:
                            x0, y0 = item[1]
                            x1, y1 = item[2]
                            if type(x0) is not float_cls:
                                x0 = float_cls(x0)
                            if type(y0) is not float_cls:
                                y0 = float_cls(y0)
                            if type(x1) is not float_cls:
                                x1 = float_cls(x1)
                            if type(y1) is not float_cls:
                                y1 = float_cls(y1)
                            if x1 < x0:
                                min_x, max_x = x1, x0
                            elif x1 > x0:
                                min_x, max_x = x0, x1
                            else:
                                min_x = max_x = x0
                            if y1 < y0:
                                min_y, max_y = y1, y0
                            elif y1 > y0:
                                min_y, max_y = y0, y1
                            else:
                                min_y = max_y = y0
                            append_kind(line_code)
                            extend_coords((min_x, min_y, max_x, max_y))
                        else:
                            append_kind(line_code)
                            extend_coords(_points_bbox(item[1:]))
                    elif op == "c":
                        if len(item) == 5:
                            x0, y0 = item[1]
                            x1, y1 = item[2]
                            x2, y2 = item[3]
                            x3, y3 = item[4]
                            if type(x0) is not float_cls:
                                x0 = float_cls(x0)
                            if type(y0) is not float_cls:
                                y0 = float_cls(y0)
                            if type(x1) is not float_cls:
                                x1 = float_cls(x1)
                            if type(y1) is not float_cls:
                                y1 = float_cls(y1)
                            if type(x2) is not float_cls:
                                x2 = float_cls(x2)
                            if type(y2) is not float_cls:
                                y2 = float_cls(y2)
                            if type(x3) is not float_cls:
                                x3 = float_cls(x3)
                            if type(y3) is not float_cls:
                                y3 = float_cls(y3)
                            min_x = max_x = x0
                            if x1 < min_x:
                                min_x = x1
                            if x1 > max_x:
                                max_x = x1
                            if x2 < min_x:
                                min_x = x2
                            if x2 > max_x:
                                max_x = x2
                            if x3 < min_x:
                                min_x = x3
                            if x3 > max_x:
                                max_x = x3
                            min_y = max_y = y0
                            if y1 < min_y:
                                min_y = y1
                            if y1 > max_y:
                                max_y = y1
                            if y2 < min_y:
                                min_y = y2
                            if y2 > max_y:
                                max_y = y2
                            if y3 < min_y:
                                min_y = y3
                            if y3 > max_y:
                                max_y = y3
                            append_kind(curve_code)
                            extend_coords((min_x, min_y, max_x, max_y))
                        else:
                            append_kind(curve_code)
                            extend_coords(_points_bbox(item[1:]))
                    elif op == "re":
                        x0, y0, x1, y1 = item[1]
                        if type(x0) is not float_cls:
                            x0 = float_cls(x0)
                        if type(y0) is not float_cls:
                            y0 = float_cls(y0)
                        if type(x1) is not float_cls:
                            x1 = float_cls(x1)
                        if type(y1) is not float_cls:
                            y1 = float_cls(y1)
                        if x1 < x0:
                            x0, x1 = x1, x0
                        if y1 < y0:
                            y0, y1 = y1, y0
                        append_kind(rect_code)
                        extend_coords((x0, y0, x1, y1))
                    elif op == "qu":
                        ul, ur, ll, lr = item[1]
                        ux, uy = ul
                        rx, ry = ur
                        lx, ly = lr
                        bx, by = ll
                        if type(ux) is not float_cls:
                            ux = float_cls(ux)
                        if type(uy) is not float_cls:
                            uy = float_cls(uy)
                        if type(rx) is not float_cls:
                            rx = float_cls(rx)
                        if type(ry) is not float_cls:
                            ry = float_cls(ry)
                        if type(lx) is not float_cls:
                            lx = float_cls(lx)
                        if type(ly) is not float_cls:
                            ly = float_cls(ly)
                        if type(bx) is not float_cls:
                            bx = float_cls(bx)
                        if type(by) is not float_cls:
                            by = float_cls(by)
                        min_x = max_x = ux
                        if rx < min_x:
                            min_x = rx
                        if rx > max_x:
                            max_x = rx
                        if lx < min_x:
                            min_x = lx
                        if lx > max_x:
                            max_x = lx
                        if bx < min_x:
                            min_x = bx
                        if bx > max_x:
                            max_x = bx
                        min_y = max_y = uy
                        if ry < min_y:
                            min_y = ry
                        if ry > max_y:
                            max_y = ry
                        if ly < min_y:
                            min_y = ly
                        if ly > max_y:
                            max_y = ly
                        if by < min_y:
                            min_y = by
                        if by > max_y:
                            max_y = by
                        append_kind(quad_code)
                        extend_coords((min_x, min_y, max_x, max_y))
                segments = (
                    packed_from_trusted(bytes_cls(kinds), array_cls("d", coords))
                    if kinds
                    else ()
                )
            else:
                segments = ()

            fill_opacity = _intern_scalar(drawing.get("fill_opacity"))
            stroke_opacity = _intern_scalar(drawing.get("stroke_opacity"))
            width = _intern_scalar(drawing.get("width"))

            append_path(
                drawn_path_cls(
                    id=path_id,
                    bbox=bbox,
                    paint=paint,
                    fill=fill,
                    fill_opacity=fill_opacity,
                    stroke=stroke,
                    stroke_opacity=stroke_opacity,
                    width=width,
                    segments=segments,
                )
            )
        return tuple_cls(paths)
    except Exception:
        return None


def read_page_geometry(
    page: Any,
    document: Any,
    *,
    axis_sizes: bool = False,
    collect_vector_figures: bool = False,
    collect_images: bool = False,
    font_cache: DocumentFontCache | None = None,
) -> PageGeometry:
    """Read a page's characters, spans, lines, images and drawn paths.

    Text comes from one ``rawdict`` read. ``TEXT_PRESERVE_IMAGES`` is enabled
    on ``rawdict`` only when ``materialize_images = preserve_images and
    collect_images`` (i.e. image-bearing, non-dense pages when image bytes are
    requested). On image-free pages, dense-image pages, and
    ``collect_images=False`` pages, ``rawdict`` is read with ``flags=0``; when
    ``preserve_images and not collect_images``, image block bounding boxes are
    gathered separately via
    ``get_textpage(flags=pymupdf.TEXT_PRESERVE_IMAGES).extractBLOCKS()`` with
    ``data=None``. Proven glyph
    replacements apply to characters by origin key; a lone surrogate reads as
    U+FFFD, as in ``dict`` output. Drawings without a known paint type or
    bounding box are skipped. With ``axis_sizes``, one ``get_texttrace`` read
    gives each span its larger-axis size, joined by the origin of its first
    non-space character; an unmatched span, or a failed or unavailable read,
    keeps the ``dict`` size and never fails the page. ``axis_sizes`` is off by
    default because nothing reads ``axis_size`` yet and the extra read slows
    every extraction; without it ``axis_size`` is the ``dict`` size.

    Raises:
        pymupdf.mupdf.FzErrorBase: If MuPDF cannot read the page's structured
            text. MuPDF and I/O errors (``OSError``) from that read propagate
            unchanged, as does ``KeyError`` for a line or span missing a
            required key.
    """
    import pymupdf

    artwork = scan_dense_artwork(page)
    dense_vector_bypassed = artwork.dense_vector
    dense_images_bypassed = artwork.dense_images
    # Materialize image bytes via TEXT_PRESERVE_IMAGES only when the page has
    # non-dense images AND the caller is collecting image payloads. On text-only
    # runs of image-bearing pages, read text with flags=0 and gather image
    # bboxes/block numbers from get_textpage + extractBLOCKS without decoding
    # raster bytes into Python.
    preserve_images = artwork.has_images and not dense_images_bypassed
    materialize_images = preserve_images and collect_images
    raw_flags = pymupdf.TEXT_PRESERVE_IMAGES if materialize_images else 0
    raw = page.get_text("rawdict", flags=raw_flags)
    blocks = without_overprint_rawdict_copies(
        without_clipped_rawdict_copies(
            raw.get("blocks", []) if isinstance(raw, dict) else []
        )
    )
    annotations = read_page_annotations(page)
    strike_quads = strikeout_quads(annotations)
    raw_drawings: Any = _UNSET
    if not dense_vector_bypassed:
        try:
            raw_drawings = page.get_cdrawings() or ()
        except Exception:
            raw_drawings = None
    hidden_text_reasons = _detect_hidden_text_reasons(
        page,
        blocks,
        dense_vector_bypassed=dense_vector_bypassed,
        raw_drawings=raw_drawings,
    )
    # With small glyph heights on, raw boxes are ``size`` tall whatever the font
    # metrics say, so there is no oversized box to clamp.
    small_glyph_heights = bool(pymupdf.TOOLS.set_small_glyph_heights())
    trace_sizes = read_texttrace_sizes(page) if axis_sizes else {}
    findings = find_glyph_evidence(
        page,
        document,
        [
            [
                "".join(char["c"] for char in span.get("chars", []))
                for line in block.get("lines", [])
                for span in line.get("spans", [])
            ]
            for block in blocks
        ],
        style=True,
        op_cap=DEFAULT_VECTOR_OP_CAP,
        font_cache=font_cache,
    )

    chars: list[Char] = []
    spans: list[Span] = []
    lines: list[SourceLine] = []
    images: list[ImageBlock] = []
    form_widgets = read_form_widgets(page, document)
    matched_widget_ids: set[int] = set()
    if preserve_images and not collect_images:
        get_textpage = getattr(page, "get_textpage", None)
        if get_textpage is not None:
            raw_blocks = (
                get_textpage(flags=pymupdf.TEXT_PRESERVE_IMAGES).extractBLOCKS() or []
            )
            non_empty_index = 0
            for block in raw_blocks:
                if len(block) < 7:
                    continue
                bx0, by0, bx1, by1 = block[0], block[1], block[2], block[3]
                if bx0 > bx1 or by0 > by1:
                    continue
                if block[6] == BlockType.IMAGE:
                    # block_no here comes from the TEXT_PRESERVE_IMAGES block
                    # index, whereas SourceLine.block_no comes from the flags=0
                    # rawdict index. Those namespaces are not shared when
                    # collect_images=False, which is safe because
                    # ImageBlock.block_no is only consumed for image-context
                    # rendering when collect_images=True.
                    images.append(
                        ImageBlock(
                            block_no=non_empty_index,
                            bbox=_bbox(block[:4]),
                            ext="png",
                            data=None,
                        )
                    )
                non_empty_index += 1
    applied: set[GlyphKey] = set()
    for index, block in enumerate(blocks):
        block_no = block.get("number", index)
        if block.get("type", BlockType.TEXT) == BlockType.IMAGE:
            images.append(
                ImageBlock(
                    block_no=block_no,
                    bbox=_bbox(block.get("bbox", (0, 0, 0, 0))),
                    ext=block.get("ext", "png"),
                    data=block.get("image") if collect_images else None,
                )
            )
            continue
        for line in block.get("lines", []):
            line_id = len(lines)
            direction = (float(line["dir"][0]), float(line["dir"][1]))
            horizontal_wmode = line.get("wmode", 0) == 0
            line_span_start = len(spans)
            line_clamped = False
            for span in line.get("spans", []):
                span_id = len(spans)
                font = span.get("font", "")
                characters = span.get("chars", [])
                size = float(span["size"])
                first_ink = next(
                    (char for char in characters if char["c"].strip()), None
                )
                span_origin = (float(span["origin"][0]), float(span["origin"][1]))
                raw_span_bbox = _bbox(span["bbox"])
                matched_widget = (
                    match_form_widget(raw_span_bbox, form_widgets)
                    if form_widgets
                    else None
                )
                if matched_widget is not None and (
                    matched_widget.kind in ("checkbox", "radio")
                    or matched_widget.is_password
                ):
                    matched_widget_ids.add(matched_widget.id)
                    continue
                metrics = (
                    _oversized_metrics(span)
                    if horizontal_wmode and not small_glyph_heights
                    else None
                )
                restyled = (
                    restyle_characters(
                        [(char["c"], char["origin"]) for char in characters],
                        findings.replacements,
                    )
                    if findings.replacements
                    else None
                )
                replacements: tuple[str | None, ...] = (None,) * len(characters)
                if restyled is not None:
                    replacements, span_keys = restyled
                    applied.update(span_keys)
                span_char_start = len(chars)
                span_clamped = False
                for char, replacement in zip(characters, replacements, strict=True):
                    char_bbox = _bbox(char["bbox"])
                    char_origin = (float(char["origin"][0]), float(char["origin"][1]))
                    if metrics is not None:
                        clamped_char = _clamp_axis_bbox(
                            char_bbox, char_origin, direction, metrics
                        )
                        if clamped_char is not None:
                            char_bbox = clamped_char
                            span_clamped = True
                    chars.append(
                        Char(
                            text=_dict_text(
                                char["c"] if replacement is None else replacement
                            ),
                            bbox=char_bbox,
                            origin=char_origin,
                            span_id=span_id,
                            struck_out=(
                                bbox_center_in_quads(char_bbox, strike_quads)
                                if strike_quads
                                else False
                            ),
                        )
                    )
                if metrics is None:
                    span_bbox = raw_span_bbox
                elif span_clamped:
                    span_bbox = _union_bboxes(
                        [char.bbox for char in chars[span_char_start:]]
                    )
                    line_clamped = True
                elif not characters:
                    clamped_span = _clamp_axis_bbox(
                        raw_span_bbox, span_origin, direction, metrics
                    )
                    if clamped_span is not None:
                        span_bbox = clamped_span
                        line_clamped = True
                    else:
                        span_bbox = raw_span_bbox
                else:
                    span_bbox = raw_span_bbox
                spans.append(
                    Span(
                        id=span_id,
                        line_id=line_id,
                        block_no=block_no,
                        font=font,
                        size=size,
                        flags=int(span["flags"]),
                        bbox=span_bbox,
                        origin=span_origin,
                        axis_size=(
                            size
                            if first_ink is None
                            else span_axis_size(trace_sizes, first_ink["origin"], size)
                        ),
                        form_widget_id=(
                            None if matched_widget is None else matched_widget.id
                        ),
                    )
                )
                if matched_widget is not None and first_ink is not None:
                    matched_widget_ids.add(matched_widget.id)
            if len(spans) == line_span_start:
                continue
            line_bbox = (
                _union_bboxes([span.bbox for span in spans[line_span_start:]])
                if line_clamped and len(spans) > line_span_start
                else _bbox(line["bbox"])
            )
            lines.append(
                SourceLine(
                    id=line_id,
                    block_no=block_no,
                    bbox=line_bbox,
                    direction=direction,
                )
            )

    if form_widgets:
        next_block_no = max((line.block_no for line in lines), default=-1) + 1
        for widget in form_widgets:
            if widget.kind in ("checkbox", "radio") and widget.checked is not None:
                _append_synthetic_widget_text(
                    chars,
                    spans,
                    lines,
                    block_no=next_block_no,
                    widget_id=widget.id,
                    bbox=widget.bbox,
                    text=checkbox_marker(widget.checked),
                )
                next_block_no += 1
            elif (
                widget.kind in ("text", "combobox")
                and widget.id not in matched_widget_ids
                and widget.value
                and not widget.is_password
            ):
                _append_synthetic_widget_text(
                    chars,
                    spans,
                    lines,
                    block_no=next_block_no,
                    widget_id=widget.id,
                    bbox=widget.bbox,
                    text=widget.value,
                )
                next_block_no += 1

    vector_figures: tuple[VectorFigureBlock, ...] = ()
    paths: tuple[DrawnPath, ...] | None = (
        ()
        if dense_vector_bypassed
        else read_drawn_paths(page, raw_drawings=raw_drawings)
    )
    if (dense_vector_bypassed or dense_images_bypassed) and collect_vector_figures:
        # bboxlog, text and image boxes share a zero-origin native frame.
        # Derotated displayed dimensions also retain PDF UserUnit scaling.
        native_rect = page.rect * page.derotation_matrix
        unrotated_rect: BBox = (
            0.0,
            0.0,
            float(native_rect.width),
            float(native_rect.height),
        )
        vector_figures = detect_dense_vector_figures(
            page, unrotated_rect, include_images=dense_images_bypassed
        )
    return PageGeometry(
        page_number=page.number + 1,
        width=float(page.rect.width),
        height=float(page.rect.height),
        chars=tuple(chars),
        spans=tuple(spans),
        lines=tuple(lines),
        images=tuple(images),
        paths=() if paths is None else paths,
        drawings_ok=True if dense_vector_bypassed else (paths is not None),
        type3_unsafe=page_uses_unsafe_type3_fonts(page, document),
        unresolved_glyph_blocks=unresolved_block_count(findings, blocks, applied),
        links=read_link_annotations(page, document),
        annotations=annotations,
        vector_figures=vector_figures,
        dense_vector_bypassed=dense_vector_bypassed,
        dense_images_bypassed=dense_images_bypassed,
        has_shading=artwork.has_shading,
        hidden_text_reasons=hidden_text_reasons,
    )


__all__ = ["read_drawn_paths", "read_page_geometry"]
