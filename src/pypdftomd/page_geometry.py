"""Page geometry intake: one PyMuPDF page read into typed page values."""

from __future__ import annotations

import logging
import math
from array import array
from typing import TYPE_CHECKING, Any, Final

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
from pypdftomd.types import BlockType
from pypdftomd.vector_art import (
    DEFAULT_VECTOR_OP_CAP,
    detect_dense_vector_figures,
    scan_dense_artwork,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    """
    return "".join(
        ""
        if character == _ZERO_WIDTH_SPACE
        else "\ufffd"
        if 0xD800 <= ord(character) <= 0xDFFF
        else character
        for character in text
    )


def _points_bbox(raw_points: Sequence[Any]) -> BBox:
    """Fallback bbox computation for non-standard point-sequence arities."""
    points = [(float(x), float(y)) for x, y in raw_points]
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    return (min(xs), min(ys), max(xs), max(ys))


def read_drawn_paths(page: Any) -> tuple[DrawnPath, ...] | None:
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
        raw_drawings = page.get_cdrawings()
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


def _character_keys(span: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Return one (character, font, size, origin) key per character of a span."""
    font = span.get("font", "")
    size = span["size"]
    return [
        (char["c"], font, size, tuple(char["origin"])) for char in span.get("chars", [])
    ]


def _without_clipped_copies(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the extra copy MuPDF reports for text drawn in a clip render mode.

    Text drawn with render mode 4, 5 or 6 (fill, stroke or invisible, plus
    clip) comes back as the visible text plus a second copy whose span carries
    ``FZ_STEXT_CLIPPED`` in ``char_flags`` (and ``alpha`` 0); mode 7 text is
    only the flagged copy. A flagged character is dropped only when an
    unflagged twin on the page has the same character, font, size and origin,
    so mode 7 text, which has no unclipped twin, stays. The twins come from one
    set built per page, so the filter is linear and does not depend on line
    order. Unflagged text is never touched: a same-origin redraw or a
    fake-bold overprint keeps both drawings in every mode. A span is wholly
    flagged or wholly unflagged, as PyMuPDF starts a new span whenever
    ``char_flags`` changes, but one flagged span can mix a clip-mode copy with
    mode 7 text on the same baseline (both report the same flags and alpha), so
    the filter works per character. A flagged span left with some characters is
    rebuilt from them (characters, box and origin); one left with none is dropped. A
    line left with no span is dropped, and so is a block left with no line. A
    page with no flagged span is returned as is, before anything is built.
    """
    import pymupdf.mupdf as mupdf

    clipped = mupdf.FZ_STEXT_CLIPPED
    if not any(
        span.get("char_flags", 0) & clipped
        for block in blocks
        if block.get("type", BlockType.TEXT) != BlockType.IMAGE
        for line in block.get("lines", [])
        for span in line.get("spans", [])
    ):
        return blocks
    unclipped: set[tuple[Any, ...]] = {
        key
        for block in blocks
        if block.get("type", BlockType.TEXT) != BlockType.IMAGE
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if not span.get("char_flags", 0) & clipped
        for key in _character_keys(span)
    }

    def without_copies(span: dict[str, Any]) -> dict[str, Any] | None:
        """Return the span minus its copied characters, or None if none remain."""
        if not span.get("char_flags", 0) & clipped:
            return span
        chars = span.get("chars", [])
        keys = _character_keys(span)
        kept = [
            char for char, key in zip(chars, keys, strict=True) if key not in unclipped
        ]
        if len(kept) == len(chars):
            return span
        if not kept:
            return None
        boxes = [char["bbox"] for char in kept]
        return {
            **span,
            "chars": kept,
            "origin": kept[0]["origin"],
            "bbox": (
                min(box[0] for box in boxes),
                min(box[1] for box in boxes),
                max(box[2] for box in boxes),
                max(box[3] for box in boxes),
            ),
        }

    result: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("type", BlockType.TEXT) == BlockType.IMAGE:
            result.append(block)
            continue
        lines = []
        for line in block.get("lines", []):
            original = line.get("spans", [])
            spans = [
                kept
                for kept in (without_copies(span) for span in original)
                if kept is not None
            ]
            unchanged = len(spans) == len(original) and all(
                kept is span for kept, span in zip(spans, original, strict=True)
            )
            if unchanged:
                lines.append(line)
            elif spans:
                lines.append({**line, "spans": spans})
        if lines or not block.get("lines"):
            result.append({**block, "lines": lines} if lines else block)
    return result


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
    blocks = _without_clipped_copies(
        raw.get("blocks", []) if isinstance(raw, dict) else []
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
                    )
                )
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

    vector_figures: tuple[VectorFigureBlock, ...] = ()
    paths: tuple[DrawnPath, ...] | None = (
        () if dense_vector_bypassed else read_drawn_paths(page)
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
        vector_figures=vector_figures,
        dense_vector_bypassed=dense_vector_bypassed,
        dense_images_bypassed=dense_images_bypassed,
    )


__all__ = ["read_drawn_paths", "read_page_geometry"]
