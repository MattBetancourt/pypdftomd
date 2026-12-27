"""Document metadata extraction, page range parsing, and structure assessment."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from pypdftomd.concurrency import (
    parallel_process_pages,
    resolve_worker_count,
)
from pypdftomd.font_semantics import (
    DocumentFontCache,
    _is_suspect_character,
    inspect_unresolved_glyphs,
)
from pypdftomd.fonts import page_type3_font_diagnostics
from pypdftomd.glyphs import normalize_adobe_math_pieces
from pypdftomd.quality import (
    has_readable_words,
    is_broadly_unmapped,
    is_tabular_page,
    is_text_corrupted,
    routing_text,
    should_route_page_to_ocr,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.structured_text import without_clipped_dict_copies
from pypdftomd.types import PageResult, require_positive_int
from pypdftomd.vector_art import scan_dense_artwork

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
    from pathlib import Path


logger = logging.getLogger(__name__)

_ASSESS_PARALLEL_MIN_PAGES = 16
_STORE_SHRINK_PAGES = 50
_LARGE_IMAGE_MIN_AREA_FRACTION = 0.05
_LARGE_IMAGE_MAX_BG_AREA_FRACTION = 0.90
_LARGE_IMAGE_MIN_SIDE_PT = 72.0
_LARGE_IMAGE_REPEATED_XREF_MIN_PAGES = 3


def _shrink_mupdf_store() -> None:
    """Release cached MuPDF page resources to bound RSS on large documents."""
    try:
        import pymupdf

        pymupdf.TOOLS.store_shrink(100)
    except Exception:  # noqa: BLE001 - best-effort cache release
        pass


def _qualifying_large_image_xrefs(page: Any) -> list[int | None]:
    """Return per-page qualifying large raster xrefs for advisory mixed-content hints.

    Excludes thin strips (min side < 72 pt), small images (< 5% page area), and
    full-page backgrounds (>= 90% page area). Repeated xrefs across >= 3 pages
    are filtered during document aggregation.
    """
    # page.get_image_info(xrefs=True) returns unrotated CropBox-relative bbox
    # coordinates, whereas page.rect has /Rotate applied. Clip against unrotated
    # cropbox dimensions when available so /Rotate 90/270 pages do not drop images.
    cropbox = getattr(page, "cropbox", None)
    rect = getattr(page, "rect", None)
    if cropbox is not None:
        rx0, ry0 = 0.0, 0.0
        rx1, ry1 = float(cropbox.width), float(cropbox.height)
    elif rect is not None:
        rx0, ry0 = float(rect.x0), float(rect.y0)
        rx1, ry1 = float(rect.x1), float(rect.y1)
    else:
        return []
    page_area = max(0.0, rx1 - rx0) * max(0.0, ry1 - ry0)
    if page_area <= 0.0:
        return []
    try:
        infos = page.get_image_info(xrefs=True)
    except Exception:  # noqa: BLE001 - advisory diagnostic must not fail assessment
        return []
    qualifying: list[int | None] = []
    for info in infos or ():
        if not isinstance(info, dict):
            continue
        bbox = info.get("bbox")
        if bbox is None or len(bbox) < 4:
            continue
        cx0 = max(rx0, float(bbox[0]))
        cy0 = max(ry0, float(bbox[1]))
        cx1 = min(rx1, float(bbox[2]))
        cy1 = min(ry1, float(bbox[3]))
        width = max(0.0, cx1 - cx0)
        height = max(0.0, cy1 - cy0)
        if min(width, height) < _LARGE_IMAGE_MIN_SIDE_PT:
            continue
        area_fraction = (width * height) / page_area
        if (
            area_fraction < _LARGE_IMAGE_MIN_AREA_FRACTION
            or area_fraction >= _LARGE_IMAGE_MAX_BG_AREA_FRACTION
        ):
            continue
        raw_xref = info.get("xref")
        xref = int(raw_xref) if isinstance(raw_xref, int) and raw_xref > 0 else None
        if xref not in qualifying:
            qualifying.append(xref)
    return qualifying


def _assess_single_page(
    page: Any,
    document: Any,
    page_number: int,
    *,
    font_cache: DocumentFontCache | None = None,
) -> dict[str, Any]:
    """Assess one page into a JSON-serializable per-page record."""
    record: dict[str, Any] = {
        "page_number": page_number,
        "type3_diagnostics": [],
        "dense_vector": False,
        "dense_images": False,
        "large_image_xrefs": [],
        "image_only": False,
        "low_text": False,
        "blank": False,
        "corrupted_text": False,
        "tabular": False,
        "unmapped_glyph": False,
        "severe_unmapped_glyph": False,
        "assessment_failed": False,
    }
    image_info_failed = False
    try:
        font_records: list[Any] | None
        font_scan_failed = False
        try:
            font_records = list(page.get_fonts(full=True))
        except Exception:  # noqa: BLE001 - font scan is advisory for Type3, fail-closed for unresolved glyphs
            font_records = None
            font_scan_failed = True

        diagnostics = (
            []
            if font_scan_failed
            else page_type3_font_diagnostics(page, document, font_records=font_records)
        )
        if diagnostics:
            record["type3_diagnostics"] = diagnostics

        page_text, blocks, raw_dict = _page_text_views(page)
        clean_text = page_text.strip()
        char_count = len(clean_text)
        raw_blocks = raw_dict.get("blocks") or []
        layer_text = routing_text(
            "".join(
                str(span.get("text", ""))
                for span in line.get("spans") or ()
                if isinstance(span, dict)
            )
            for block in raw_blocks
            if isinstance(block, dict)
            for line in block.get("lines") or ()
            if isinstance(line, dict)
        ) or routing_text(clean_text.splitlines())

        if font_scan_failed:
            unresolved_blocks = sum(
                1
                for block in raw_blocks
                if isinstance(block, dict)
                and any(
                    _is_suspect_character(ch)
                    for line in block.get("lines") or ()
                    if isinstance(line, dict)
                    for span in line.get("spans") or ()
                    if isinstance(span, dict)
                    for ch in str(span.get("text", ""))
                )
            )
            recovered_lines = None
        else:
            unresolved_blocks, recovered_lines = inspect_unresolved_glyphs(
                page,
                document,
                raw_blocks,
                op_cap=5000,
                font_records=font_records,
                font_cache=font_cache,
            )
        if recovered_lines is not None:
            layer_text = routing_text(recovered_lines) or layer_text
        # Read the routed text like the extracted text: Adobe's private-use math
        # pieces count as the Unicode math pieces they stand for.
        layer_text = normalize_adobe_math_pieces(layer_text)

        artwork = scan_dense_artwork(page)
        if artwork.dense_vector:
            record["dense_vector"] = True
        if artwork.dense_images:
            record["dense_images"] = True

        images: list[Any] = []
        dense_image_only = False
        if char_count == 0:
            if artwork.dense_images:
                dense_image_only = True
            elif artwork.has_images and hasattr(page, "get_image_info"):
                try:
                    images = page.get_image_info(xrefs=True)
                except Exception as exc:
                    image_info_failed = True
                    emit_warning(
                        logger,
                        f"[extract_pdf_text] Image inspection failed for page "
                        f"{page_number}: {type(exc).__name__}: {exc}",
                    )
            elif artwork.has_images and hasattr(page, "get_images"):
                try:
                    images = page.get_images()
                except Exception as exc:
                    image_info_failed = True
                    emit_warning(
                        logger,
                        f"[extract_pdf_text] Image inspection failed for page "
                        f"{page_number}: {type(exc).__name__}: {exc}",
                    )

        elif (
            char_count > 0
            and artwork.has_images
            and not artwork.dense_images
            and hasattr(page, "get_image_info")
        ):
            record["large_image_xrefs"] = _qualifying_large_image_xrefs(page)

        if image_info_failed:
            record["assessment_failed"] = True

        has_images = dense_image_only or len(images) > 0

        if char_count == 0 and has_images:
            record["image_only"] = True
        elif char_count > 0 and not has_readable_words(layer_text):
            record["low_text"] = True
        elif char_count == 0 and not has_images and not image_info_failed:
            record["blank"] = True

        if char_count > 0 and is_text_corrupted(layer_text):
            record["corrupted_text"] = True

        line_bboxes: list[tuple[float, float, float, float]] = []
        line_texts: list[str] = []
        for block in raw_blocks:
            if not isinstance(block, dict):
                continue
            for line in block.get("lines") or ():
                bbox = line.get("bbox") if isinstance(line, dict) else None
                if (
                    bbox is not None
                    and len(bbox) >= 4
                    and bbox[2] >= bbox[0]
                    and bbox[3] >= bbox[1]
                ):
                    line_bboxes.append(
                        (
                            float(bbox[0]),
                            float(bbox[1]),
                            float(bbox[2]),
                            float(bbox[3]),
                        )
                    )
                    spans = line.get("spans") or ()
                    line_texts.append(
                        "".join(
                            str(span.get("text", ""))
                            for span in spans
                            if isinstance(span, dict)
                        )
                    )
        if not line_bboxes:
            line_bboxes = [
                (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                for b in blocks
                if len(b) >= 4 and b[2] >= b[0] and b[3] >= b[1]
            ]
            line_texts = [
                str(b[4]) if len(b) > 4 else ""
                for b in blocks
                if len(b) >= 4 and b[2] >= b[0] and b[3] >= b[1]
            ]
        if is_tabular_page(page_text, line_bboxes, line_texts=line_texts):
            record["tabular"] = True
        if unresolved_blocks:
            record["unmapped_glyph"] = True
            if is_broadly_unmapped(layer_text):
                record["severe_unmapped_glyph"] = True
    except Exception as exc:
        if not image_info_failed:
            record["assessment_failed"] = True
        emit_warning(
            logger,
            f"[extract_pdf_text] Assessment failed for page {page_number}: "
            f"{type(exc).__name__}: {exc}",
        )
    return record


def _aggregate_assessment(
    records: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    page_count: int,
    no_heuristics: bool = False,
) -> Assessment:
    """Aggregate per-page assessment records in page order into an Assessment."""
    type3_fonts: dict[str, dict[str, Any]] = {}
    type3_pages: list[int] = []
    unsafe_type3_pages: list[int] = []
    tabular_pages: list[int] = []
    tabular_pages_needing_visual_verification: list[int] = []
    image_only_pages: list[int] = []
    low_text_pages: list[int] = []
    blank_pages: list[int] = []
    assessment_failed_pages: list[int] = []
    unmapped_glyph_pages: list[int] = []
    severe_unmapped_glyph_pages: list[int] = []
    corrupted_text_pages: list[int] = []
    dense_vector_pages: list[int] = []
    dense_image_pages: list[int] = []
    large_image_pages: list[int] = []

    xref_page_counts: dict[int, int] = {}
    for rec in records:
        for xref in set(rec.get("large_image_xrefs") or ()):
            if isinstance(xref, int) and xref > 0:
                xref_page_counts[xref] = xref_page_counts.get(xref, 0) + 1
    repeated_xrefs = {
        xref
        for xref, count in xref_page_counts.items()
        if count >= _LARGE_IMAGE_REPEATED_XREF_MIN_PAGES
    }

    for rec in sorted(records, key=lambda item: int(item["page_number"])):
        page_number = int(rec["page_number"])
        diagnostics = rec.get("type3_diagnostics") or ()
        if diagnostics:
            type3_pages.append(page_number)
            if any(not font["has_to_unicode"] for font in diagnostics):
                unsafe_type3_pages.append(page_number)
            for font in diagnostics:
                type3_fonts.setdefault(str(font["xref"]), font)
        if rec.get("dense_vector"):
            dense_vector_pages.append(page_number)
        if rec.get("dense_images"):
            dense_image_pages.append(page_number)
        page_large_xrefs = rec.get("large_image_xrefs") or ()
        if any(
            not (isinstance(xref, int) and xref in repeated_xrefs)
            for xref in page_large_xrefs
        ):
            large_image_pages.append(page_number)
        if rec.get("assessment_failed"):
            assessment_failed_pages.append(page_number)
        if rec.get("image_only"):
            image_only_pages.append(page_number)
        elif rec.get("low_text"):
            low_text_pages.append(page_number)
        elif rec.get("blank"):
            blank_pages.append(page_number)
        if rec.get("corrupted_text"):
            corrupted_text_pages.append(page_number)
        if rec.get("tabular"):
            tabular_pages.append(page_number)
            tabular_pages_needing_visual_verification.append(page_number)
        if rec.get("unmapped_glyph"):
            unmapped_glyph_pages.append(page_number)
            if rec.get("severe_unmapped_glyph"):
                severe_unmapped_glyph_pages.append(page_number)

    assessment: Assessment = {
        "font_diagnostics_available": True,
        "page_count": page_count,
        "legacy_dvi_dvips_indicators": legacy_dvi_dvips_indicators(metadata),
        "type3_pages": type3_pages,
        "unsafe_type3_pages": unsafe_type3_pages,
        "unmapped_glyph_pages": unmapped_glyph_pages,
        "severe_unmapped_glyph_pages": severe_unmapped_glyph_pages,
        "corrupted_text_pages": corrupted_text_pages,
        "tabular_pages": tabular_pages,
        "tabular_pages_needing_visual_verification": tabular_pages_needing_visual_verification,
        "image_only_pages": image_only_pages,
        "low_text_pages": low_text_pages,
        "assessment_failed_pages": assessment_failed_pages,
        "dense_vector_pages": dense_vector_pages,
        "dense_image_pages": dense_image_pages,
        "large_image_pages": large_image_pages,
        "type3_fonts": type3_fonts,
    }
    assessment["routing"] = classify_pdf(
        assessment, blank_pages=blank_pages, no_heuristics=no_heuristics
    )
    return assessment


def _assess_page_chunk(
    pdf_path: Path, page_numbers: list[int]
) -> list[tuple[int, str]]:
    """Worker entry point: assess one chunk of pages and return JSON records."""
    import pymupdf as fitz

    results: list[tuple[int, str]] = []
    font_cache = DocumentFontCache()
    with fitz.open(str(pdf_path)) as doc:
        for idx, page_number in enumerate(page_numbers, start=1):
            record = _assess_single_page(
                doc[page_number - 1], doc, page_number, font_cache=font_cache
            )
            results.append((page_number, json.dumps(record)))
            if idx % _STORE_SHRINK_PAGES == 0:
                _shrink_mupdf_store()
    _shrink_mupdf_store()
    return results


class RoutingVerdict(TypedDict):
    """Document-level routing verdict from an extraction assessment."""

    verdict: Literal["text_based", "needs_ocr", "mixed"]
    pages_needing_ocr: list[int]
    confidence: float
    reasons: list[str]


class Assessment(TypedDict):
    """Document-level extraction assessment mapping per-signal page lists."""

    font_diagnostics_available: bool
    page_count: int
    legacy_dvi_dvips_indicators: list[str]
    type3_pages: list[int]
    unsafe_type3_pages: list[int]
    unmapped_glyph_pages: list[int]
    severe_unmapped_glyph_pages: list[int]
    corrupted_text_pages: list[int]
    tabular_pages: list[int]
    tabular_pages_needing_visual_verification: list[int]
    image_only_pages: list[int]
    low_text_pages: list[int]
    assessment_failed_pages: list[int]
    dense_vector_pages: list[int]
    dense_image_pages: list[int]
    large_image_pages: list[int]
    type3_fonts: dict[str, Any]
    routing: NotRequired[RoutingVerdict]


def format_pages(
    pages: Sequence[tuple[int, str] | PageResult], *, page_breaks: bool
) -> str:
    """Format extracted page content into a contiguous Markdown string.

    Page markers are 1-indexed HTML comments (``<!-- Page 1 -->`` is the
    first page), so a caller can map ``<!-- Page N -->`` markers and
    ``*_page_NNN_*`` fallback filenames back to the 1-indexed ``--pages``
    selector. Comments are invisible in rendered Markdown and are not parsed
    as Markdown headings, so they add no spurious heading nodes to the
    document outline.

    Args:
        pages: A list of tuples containing (page_number, extracted_text).
        page_breaks: If True, prepends each page's text with an HTML
            comment marker and separates pages with '---'. If False,
            concatenates raw text.
            Inline reliability markers (``extraction-warning``,
            ``extraction-confidence``, OCR provenance) are page text and
            survive in both modes.

    Returns:
        A Markdown-formatted string representing the extracted document text.
    """
    if page_breaks:
        formatted = [
            f"<!-- Page {page_number} -->\n\n{text.strip()}"
            for page_number, text in pages
        ]
        return "\n\n---\n\n".join(formatted).strip() + "\n"

    return "\n\n".join(text.strip() for _, text in pages).strip() + "\n"


_MAX_UNBOUNDED_PAGE_NUMBER = 1_000_000


def _is_ascii_digits(text: str) -> bool:
    """Return True if ``text`` is a non-empty string of ASCII decimal digits."""
    return text.isascii() and text.isdigit()


def _page_number_from_digits(text: str, kind: str) -> int:
    """Convert ASCII digits to an int, rejecting strings too long to convert.

    Raises:
        ValueError: If the interpreter refuses to convert a digit string that long.
    """
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"Invalid page {kind}: too many digits.") from None


def _iter_page_range_segments(value: str) -> Iterator[tuple[int, int, str, bool]]:
    """Validate and yield ``(start, end, segment, is_range)`` for each entry.

    Raises:
        ValueError: If any entry is empty, malformed, non-positive, inverted, or
            has more digits than the interpreter converts.
    """
    for raw_segment in value.split(","):
        segment = raw_segment.strip()
        if not segment:
            raise ValueError("Page ranges cannot contain empty entries.")
        if "-" in segment:
            start_text, end_text = segment.split("-", maxsplit=1)
            if not _is_ascii_digits(start_text) or not _is_ascii_digits(end_text):
                raise ValueError(f"Invalid page range: {segment!r}")
            start = _page_number_from_digits(start_text, "range")
            end = _page_number_from_digits(end_text, "range")
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: {segment!r}")
            yield start, end, segment, True
        elif _is_ascii_digits(segment):
            page = _page_number_from_digits(segment, "number")
            if page < 1:
                raise ValueError(f"Invalid page number: {segment!r}")
            yield page, page, segment, False
        else:
            raise ValueError(f"Invalid page number: {segment!r}")


def validate_page_range_syntax(value: str) -> None:
    """Validate 1-indexed page-range syntax without expanding ranges.

    Args:
        value: Comma-separated string of 1-indexed page numbers and/or ranges
            (e.g., '1-3,5,8-10').

    Raises:
        ValueError: If the syntax is empty, malformed, contains non-positive
            page numbers, contains an inverted range, or has a number with
            more digits than the interpreter converts.
    """
    for _ in _iter_page_range_segments(value):
        pass


def parse_page_range(value: str) -> list[int]:
    """Parse a 1-indexed page specification such as ``1-3,5``.

    Args:
        value: Comma-separated string of 1-indexed page numbers and/or ranges
            (e.g., '1-3,5,8-10').

    Returns:
        Sorted, deduplicated list of 1-indexed page numbers.

    Raises:
        ValueError: If the range format is invalid, empty, or contains
            non-positive integers or inverted ranges, or a range ends above
            1,000,000 (no document bound is available to limit it).
    """
    return _parse_page_range(value, page_count=None)


def _parse_page_range(value: str, *, page_count: int | None) -> list[int]:
    """Parse a selection, checking document bounds before expanding ranges.

    Raises:
        ValueError: If the selection is invalid or exceeds the document bounds.
    """
    pages: set[int] = set()
    for start, end, segment, is_range in _iter_page_range_segments(value):
        if page_count is not None and end > page_count:
            raise ValueError(
                f"Requested page(s) {end} exceed the document's {page_count} page(s)."
            )
        if is_range:
            if page_count is None and end > _MAX_UNBOUNDED_PAGE_NUMBER:
                raise ValueError(
                    f"Page range {segment!r} exceeds {_MAX_UNBOUNDED_PAGE_NUMBER} pages."
                )
            pages.update(range(start, end + 1))
        else:
            pages.add(start)
    return sorted(pages)


def format_page_ranges(pages: Iterable[int]) -> str:
    """Compress 1-indexed page numbers into sorted, deduplicated range notation.

    Matches the ``--pages`` grammar: contiguous runs of two or more
    pages become ``start-end`` (e.g., ``"1-93"``, ``"1-3,5,8-10"``); an empty
    iterable returns ``""``.
    """
    ordered = sorted(set(pages))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for page in ordered[1:]:
        if page == prev + 1:
            prev = page
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = page
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)


def selected_page_numbers(page_count: int, pages: str | None) -> list[int]:
    """Validate and return 1-indexed page numbers within the document bounds.

    Args:
        page_count: Total number of pages in the document.
        pages: Optional comma-separated page range string (e.g., '1-3,5'). If
            None, all pages from 1 to page_count are selected.

    Returns:
        List of 1-indexed page numbers to extract.

    Raises:
        ValueError: If the page specification is invalid or if any requested
            page number exceeds page_count.
    """
    return (
        list(range(1, page_count + 1))
        if pages is None
        else _parse_page_range(pages, page_count=page_count)
    )


def _normalize_assessment_pages(page_count: int, pages: Sequence[int]) -> list[int]:
    """Validate, deduplicate, and sort 1-indexed page numbers against ``page_count``."""
    invalid = [page for page in pages if page < 1]
    if invalid:
        raise ValueError(f"Invalid page number(s): {', '.join(map(str, invalid))}.")
    out_of_range = [page for page in pages if page > page_count]
    if out_of_range:
        raise ValueError(
            f"Requested page(s) {', '.join(map(str, out_of_range))} exceed the "
            f"document's {page_count} page(s)."
        )
    return sorted(set(pages))


def legacy_dvi_dvips_indicators(metadata: dict[str, str]) -> list[str]:
    """Return conservative DVI/dvips provenance clues from PDF metadata."""
    normalized = {str(key).lower(): str(value) for key, value in metadata.items()}
    indicators: list[str] = []
    title = normalized.get("title", "")
    creator = normalized.get("creator", "")
    producer = normalized.get("producer", "")
    if title.lower().endswith(".dvi"):
        indicators.append(f"title identifies a DVI artifact: {title}")
    if "dvips" in creator.lower():
        indicators.append(f"creator identifies dvips: {creator}")
    producer_lower = producer.lower()
    for clue in ("dvips", "ghostscript", "miktex"):
        if clue in producer_lower:
            indicators.append(f"producer identifies {clue}: {producer}")
    return indicators


def _page_text_views(page: Any) -> tuple[str, list[Any], dict[str, Any]]:
    """Return one page's text, blocks, and flags=0 dict views from a single read.

    One ``get_textpage(flags=0)`` walks the content stream once. The dict view
    filters clip-mode twins using character origins from the same text page.
    Keeping ``flags=0`` preserves
    unmapped glyphs as U+FFFD for the glyph scan and expands ligatures
    consistently with ``extractDICT()``, at the trade-off of dropping the
    default ``get_text("text")``/``get_text("blocks")`` flags
    (``TEXT_PRESERVE_LIGATURES``, ``TEXT_PRESERVE_WHITESPACE``, and
    ``TEXT_MEDIABOX_CLIP``). Because ``TEXT_MEDIABOX_CLIP`` is disabled,
    off-mediabox text may emit inverted ``FZ_EMPTY_RECT`` blocks that callers
    must filter before geometric layout checks. Pages without
    ``get_textpage`` keep the legacy per-view reads.
    """
    get_textpage = getattr(page, "get_textpage", None)
    if get_textpage is None:
        page_text = page.get_text("text") or ""
        blocks = page.get_text("blocks") or []
        try:
            raw_dict = page.get_text("dict", flags=0) or {}
        except TypeError:
            raw_dict = {}
        return page_text, blocks, raw_dict
    textpage = get_textpage(flags=0)
    page_text = textpage.extractTEXT() or ""
    raw_dict = textpage.extractDICT() or {}
    if raw_blocks := raw_dict.get("blocks"):
        filtered = without_clipped_dict_copies(
            raw_blocks, lambda: textpage.extractRAWDICT().get("blocks", [])
        )
        if filtered is not raw_blocks:
            raw_dict["blocks"] = filtered
            page_text = "\n".join(
                "".join(span["text"] for span in line["spans"])
                for block in filtered
                for line in block.get("lines", ())
            )
    return page_text, textpage.extractBLOCKS() or [], raw_dict


def build_extraction_assessment(
    document: Any,
    metadata: dict[str, str],
    *,
    pages: Sequence[int] | None = None,
    on_page: Callable[[int, int, int], None] | None = None,
    no_heuristics: bool = False,
) -> Assessment:
    """Summarize local font, tabular layout, and provenance risks without inferring a font map.

    Args:
        document: Open PyMuPDF (fitz) document instance to inspect.
        metadata: Mapping of extracted PDF metadata keys and values.
        pages: Optional document page numbers (1-indexed) to assess.
            None (the default) assesses the whole document with zero
            behavior change. A subset is validated against document bounds,
            deduplicated, and sorted ascending before assessing only those
            pages in the loop below — never post-filtered, so ``blank_pages``
            still feeds the verdict. Page lists keep document page numbers;
            ``page_count`` covers the assessed pages.
        on_page: Optional per-assessed-page progress callback invoked as
            ``on_page(page_number, pages_done, pages_total)`` with the
            document page number. Reporting only; never affects routing.
        no_heuristics: Apply the routing that ``--ocr-fallback
            --no-heuristics`` performs: corrupted and wordless pages no
            longer feed ``routing``. The per-signal page lists are unchanged.

    Returns:
        A dictionary of extraction assessment keys (all page lists are
        1-indexed):
            - 'font_diagnostics_available': True if PyMuPDF font inspection ran.
            - 'legacy_dvi_dvips_indicators': Conservative DVI/dvips provenance clues.
            - 'type3_pages': Pages containing Type 3 fonts.
            - 'unsafe_type3_pages': Pages with Type 3 fonts lacking ToUnicode maps.
            - 'unmapped_glyph_pages': Pages whose extraction warns about
              unmapped glyphs (rendered-glyph evidence, as in extraction).
            - 'severe_unmapped_glyph_pages': Subset of ``unmapped_glyph_pages``
              whose text is broadly unmapped or lacks readable words and
              therefore routes to full-page OCR.
            - 'corrupted_text_pages': Pages whose embedded text fails
              corruption checks (excessive CID codes, replacement characters,
              private-use/control characters, or low alphanumeric density).
            - 'tabular_pages': Pages classified as tabular columnar layout.
            - 'tabular_pages_needing_visual_verification': Tabular pages to eyeball
              against a render (eyeball, not OCR — never in the routing set).
            - 'image_only_pages': Zero embedded chars but raster images present.
            - 'low_text_pages': Non-empty embedded text lacking readable words.
            - 'assessment_failed_pages': Pages whose inspection raised; routed to
              OCR conservatively.
            - 'dense_vector_pages': Pages with dense vector artwork.
            - 'dense_image_pages': Pages with dense image placements.
            - 'large_image_pages': Native-text pages with large embedded raster images
              (>= 5% page area, min side >= 72 pt, excluding >= 90% backgrounds and
              repeated xrefs on >= 3 pages) for visual inspection.
            - 'type3_fonts': Mapping of font XREFs to diagnostic dicts.
            - 'routing': The advisory :func:`classify_pdf` verdict. Advisory:
              extraction never auto-routes on it, and a ``text_based`` verdict
              never proves equations safe (deterministically-wrong glyph maps
              carry no markers — render-verify math).

    Raises:
        ValueError: If ``pages`` contains any page number less than 1 or
            greater than ``len(document)``.
    """

    selected_pages: list[int] | None = (
        None if pages is None else _normalize_assessment_pages(len(document), pages)
    )
    if selected_pages is None:
        indexed_pages = enumerate(document, start=1)
        pages_total = len(document)
    else:
        pages_total = len(selected_pages)
        indexed_pages = (
            (page_number, document[page_number - 1]) for page_number in selected_pages
        )
    font_cache = DocumentFontCache()
    records: list[dict[str, Any]] = []
    page_count = 0
    pages_done = 0
    for page_number, page in indexed_pages:
        pages_done += 1
        page_count = page_number
        records.append(
            _assess_single_page(page, document, page_number, font_cache=font_cache)
        )
        if pages_done % _STORE_SHRINK_PAGES == 0:
            _shrink_mupdf_store()
        if on_page is not None:
            on_page(page_number, pages_done, pages_total)

    if selected_pages is not None:
        # A subset verdict covers the assessed pages only: the lists keep
        # document page numbers, but page_count scopes classify_pdf totals
        # to the assessed pages.
        page_count = len(selected_pages)

    return _aggregate_assessment(
        records, metadata, page_count=page_count, no_heuristics=no_heuristics
    )


def classify_pdf(
    assessment: Assessment | dict[str, Any],
    *,
    blank_pages: Collection[int] = (),
    no_heuristics: bool = False,
) -> RoutingVerdict:
    """Return a single routing verdict from an extraction assessment.

    Collapses the per-signal page lists into one document-level verdict an
    orchestrator can act on without interpreting individual lists:
    ``text_based`` (extract natively), ``needs_ocr`` (route listed pages
    to OCR), or ``mixed`` (native text plus OCR pages). ``reasons`` names
    the signals behind the verdict so callers can explain the routing
    decision. Only OCR-driving signals feed ``pages_needing_ocr``
    (``image_only_pages``, ``unsafe_type3_pages``,
    ``severe_unmapped_glyph_pages`` — falling back to ``unmapped_glyph_pages``
    only when ``severe_unmapped_glyph_pages`` is omitted from a manual
    assessment dict — ``low_text_pages``, ``corrupted_text_pages``, and
    ``assessment_failed_pages``); isolated ``unmapped_glyph_pages`` and
    ``tabular_pages_needing_visual_verification`` and ``large_image_pages`` only append advisory reasons
    on an otherwise ``text_based`` verdict.

    A blank page (``blank_pages``: neither text nor images, found by
    successful inspection) is left out
    of the verdict: it is not flagged and does not count as a page, so an
    image-only scan with a blank back page is ``needs_ocr``, not
    ``mixed``. A page also flagged by an OCR signal is not blank. A
    document of only blank pages is ``text_based``.

    ``confidence`` is 1.0 when the verdict is unanimous: either every
    page is clean (``text_based``) or every page needs OCR
    (``needs_ocr``). For ``mixed`` it is the share of clean pages among
    the non-blank pages,
    ``round(1.0 - len(pages_needing_ocr) / verdict_pages, 2)``.

    Args:
        assessment: Mapping with the page lists produced by
            :func:`build_extraction_assessment` (missing keys default
            to empty).
        blank_pages: 1-indexed pages with neither text nor images, left
            out of the verdict. Not part of the assessment mapping.
        no_heuristics: Route as ``--ocr-fallback --no-heuristics`` does:
            ``low_text_pages`` and ``corrupted_text_pages`` neither route a
            page nor appear in ``reasons``.

    Returns:
        dict[str, Any]: Mapping with ``verdict`` (``text_based``,
        ``needs_ocr``, or ``mixed``), ``pages_needing_ocr`` (sorted
        1-indexed page numbers), ``confidence`` (0.0–1.0), and
        ``reasons`` (signal names driving the verdict).
    """
    image_only = set(assessment.get("image_only_pages") or ())
    unsafe_type3 = set(assessment.get("unsafe_type3_pages") or ())
    unmapped_all = set(assessment.get("unmapped_glyph_pages") or ())
    has_severe_key = "severe_unmapped_glyph_pages" in assessment
    severe_unmapped = (
        set(assessment.get("severe_unmapped_glyph_pages") or ())
        if has_severe_key
        else unmapped_all
    )
    low_text = set(assessment.get("low_text_pages") or ())
    corrupted = set(assessment.get("corrupted_text_pages") or ())
    failed = set(assessment.get("assessment_failed_pages") or ())

    candidate_pages = (
        image_only
        | unsafe_type3
        | unmapped_all
        | severe_unmapped
        | low_text
        | corrupted
        | failed
    )
    ocr_pages: set[int] = {
        page_number
        for page_number in candidate_pages
        if page_number in failed
        or should_route_page_to_ocr(
            has_meaningful_text=page_number not in image_only,
            has_readable_words=page_number not in low_text,
            is_corrupted=page_number in corrupted,
            has_unsafe_type3=page_number in unsafe_type3,
            has_unmapped_glyphs=page_number in (unmapped_all | severe_unmapped),
            is_broadly_unmapped=page_number in severe_unmapped,
            has_images=page_number in image_only,
            exclude_blank=True,
            no_heuristics=no_heuristics,
        )
    }

    unmapped_reason_key = (
        "severe_unmapped_glyph_pages" if has_severe_key else "unmapped_glyph_pages"
    )
    reasons: list[str] = []
    for key, flagged in (
        ("image_only_pages", image_only),
        ("unsafe_type3_pages", unsafe_type3),
        (unmapped_reason_key, severe_unmapped),
        ("low_text_pages", set() if no_heuristics else low_text),
        ("corrupted_text_pages", set() if no_heuristics else corrupted),
        ("assessment_failed_pages", failed),
    ):
        if flagged:
            reasons.append(key)
    flagged_tabular = assessment.get("tabular_pages_needing_visual_verification") or []
    flagged_large_images = assessment.get("large_image_pages") or []
    blank = set(blank_pages) - ocr_pages
    total_pages = (assessment.get("page_count", 0) or 0) - len(blank)
    pages_needing_ocr = sorted(ocr_pages)
    if not pages_needing_ocr:
        verdict = "text_based"
        confidence = 1.0
    elif total_pages and len(pages_needing_ocr) >= total_pages:
        verdict = "needs_ocr"
        confidence = 1.0
    else:
        verdict = "mixed"
        ocr_share = len(pages_needing_ocr) / total_pages if total_pages else 1.0
        confidence = round(1.0 - ocr_share, 2)
    if unmapped_all and verdict == "text_based":
        reasons.append("unmapped_glyph_pages")
    if flagged_tabular and verdict == "text_based":
        reasons.append("tabular_pages_needing_visual_verification")
    if flagged_large_images and verdict == "text_based":
        reasons.append("large_image_pages")
    return {
        "verdict": verdict,
        "pages_needing_ocr": pages_needing_ocr,
        "confidence": confidence,
        "reasons": reasons,
    }


def require_unlocked_pdf(pdf_path: Path, metadata: dict[str, Any]) -> None:
    """Refuse a PDF whose content is locked behind a user password.

    Args:
        pdf_path: The document, named in the error message.
        metadata: A ``get_pdf_metadata`` result (``assess=False`` suffices).

    Raises:
        RuntimeError: If the page count is unavailable or ``needs_password``.
    """
    if metadata["page_count"] is None or metadata["needs_password"]:
        raise RuntimeError(f"PDF is password-protected: {pdf_path}. Decrypt it first.")


def get_pdf_metadata(
    pdf_path: Path,
    *,
    assess: bool = True,
    pages: Sequence[int] | None = None,
    on_page: Callable[[int, int, int], None] | None = None,
    no_heuristics: bool = False,
    workers: int | None = None,
) -> dict[str, Any]:
    """Extract metadata and extraction assessment from a PDF file.

    Uses PyMuPDF for header inspection, encryption detection, and per-page
    extraction assessment.

    Encryption is reported without raising.
    ``is_encrypted`` is True whenever the file uses PDF encryption;
    ``needs_password`` is True only when the content is locked behind a
    user password. Owner-password-only (permissions) PDFs open without a
    password, so they report ``needs_password`` False, are fully assessed,
    and extract normally. A locked PDF still reports its integer
    ``page_count``; its
    ``metadata`` is empty and ``extraction_assessment`` is None: the
    assessment needs decrypted pages, so it is skipped rather than guessed.

    Args:
        pdf_path: Path to the PDF file.
        assess: If True (the default), build the full advisory extraction
            assessment. If False, take the lightweight page-count/header
            path used by extraction startup: the dict carries only
            ``path``, ``file_size_bytes``, ``page_count``, ``is_encrypted``,
            and ``needs_password`` (no ``metadata``/``extraction_assessment``
            keys) and the per-page advisory assessment is never built, so
            extraction requests make zero advisory-assessment calls.
        pages: Optional document page numbers (1-indexed) to assess.
            None (the default) assesses the whole document. Forwarded to
            :func:`build_extraction_assessment`.
        on_page: Optional per-assessed-page progress callback invoked as
            ``on_page(page_number, pages_done, pages_total)``. In parallel
            mode, pages may be reported out of ascending page order as worker
            chunks complete, while still reporting each assessed page's real
            1-based page number once with monotonically increasing
            ``pages_done``. Reporting only; stderr policy lives in cli.py.
        no_heuristics: Forwarded to :func:`build_extraction_assessment` so the
            routing verdict matches ``--ocr-fallback --no-heuristics``.
        workers: Optional worker process count for parallel per-page assessment
            when at least ``_ASSESS_PARALLEL_MIN_PAGES`` pages are assessed
            and :func:`resolve_worker_count` selects more than one worker.
            None (the default) auto-selects workers; 1 forces the single-open
            sequential path.

    Returns:
        A dict with 'path', 'file_size_bytes', 'page_count',
        'is_encrypted', 'needs_password', 'metadata'
        (author/title/creator/producer), and 'extraction_assessment'
        (None when 'needs_password' is True). Callers MUST check
        'needs_password' first: locked documents raise ``RuntimeError``
        from the extraction entry points — decrypt before extracting.
        With ``assess=False`` the dict carries only 'path',
        'file_size_bytes', 'page_count', 'is_encrypted', and
        'needs_password'.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        RuntimeError: If PyMuPDF is not installed in the active environment.
        ValueError: If ``workers`` is not a positive integer (checked
            unconditionally before ``pdf_path.exists()`` or ``assess=False``),
            or if ``assess`` is True and ``pages`` contains any page number
            less than 1 or greater than the document's page count.
    """
    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias
    except ImportError as exc:
        raise RuntimeError(
            "PDF metadata extraction requires PyMuPDF (`pymupdf`, a core dependency "
            "of pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc

    if workers is not None:
        require_positive_int(workers, "workers")
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    file_size = pdf_path.stat().st_size
    try:
        doc_ctx = fitz.open(str(pdf_path))
    except fitz.FileNotFoundError as exc:
        raise FileNotFoundError(str(exc)) from exc

    target_pages: list[int] = []
    doc_page_count = 0
    with doc_ctx as doc:
        # PyMuPDF keeps ``is_encrypted`` True only while the document is
        # still locked; owner-only files auto-authenticate with the empty
        # user password and expose their scheme in metadata instead.
        needs_password = bool(doc.is_encrypted)
        raw_metadata = {} if needs_password else (doc.metadata or {})
        is_encrypted = needs_password or bool(raw_metadata.get("encryption"))
        doc_page_count = len(doc)
        header = {
            "path": str(pdf_path),
            "file_size_bytes": file_size,
            "page_count": doc_page_count,
            "is_encrypted": is_encrypted,
            "needs_password": needs_password,
        }
        if not assess:
            # Lightweight extraction startup: header/page-count
            # fields only; the advisory assessment is never built.
            return header
        metadata = {
            str(key): str(value)
            for key, value in raw_metadata.items()
            if value is not None and value != ""
        }
        if needs_password:
            return {
                **header,
                "metadata": metadata,
                "extraction_assessment": None,
            }
        selected_pages = (
            None
            if pages is None
            else _normalize_assessment_pages(doc_page_count, pages)
        )
        candidate_pages = (
            list(range(1, doc_page_count + 1))
            if selected_pages is None
            else selected_pages
        )
        use_parallel = (
            workers != 1
            and len(candidate_pages) >= _ASSESS_PARALLEL_MIN_PAGES
            and resolve_worker_count(workers, len(candidate_pages)) > 1
        )
        if not use_parallel:
            return {
                **header,
                "metadata": metadata,
                "extraction_assessment": build_extraction_assessment(
                    doc,
                    metadata,
                    pages=selected_pages,
                    on_page=on_page,
                    no_heuristics=no_heuristics,
                ),
            }
        target_pages = candidate_pages

    running_done = 0
    total_pages = len(target_pages)

    def _on_chunk_complete(chunk_pages: list[int]) -> None:
        nonlocal running_done
        if on_page is None:
            return
        for page_number in chunk_pages:
            running_done += 1
            on_page(page_number, running_done, total_pages)

    chunk_items = parallel_process_pages(
        _assess_page_chunk,
        pdf_path,
        target_pages,
        workers=workers,
        on_chunk_complete=_on_chunk_complete if on_page is not None else None,
    )
    records: list[dict[str, Any]] = []
    for item in chunk_items:
        if isinstance(item, PageResult):
            records.append(
                {
                    "page_number": item.page_number,
                    "type3_diagnostics": [],
                    "dense_vector": False,
                    "dense_images": False,
                    "large_image_xrefs": [],
                    "image_only": False,
                    "low_text": False,
                    "blank": False,
                    "corrupted_text": False,
                    "tabular": False,
                    "unmapped_glyph": False,
                    "severe_unmapped_glyph": False,
                    "assessment_failed": True,
                }
            )
        else:
            records.append(json.loads(item[1]))

    assessment_page_count = len(target_pages) if pages is not None else doc_page_count
    return {
        **header,
        "metadata": metadata,
        "extraction_assessment": _aggregate_assessment(
            records,
            metadata,
            page_count=assessment_page_count,
            no_heuristics=no_heuristics,
        ),
    }


def has_extracted_content(text: str) -> bool:
    """Return True if the extraction result string contains non-trivial text content."""
    return any(
        line.strip()
        and not line.startswith("# Page")
        and line != "---"
        and not line.startswith("<!--")
        and not line.startswith("![Visual fallback")
        for line in text.splitlines()
    )


__all__ = [
    "Assessment",
    "RoutingVerdict",
    "format_pages",
    "parse_page_range",
    "validate_page_range_syntax",
    "selected_page_numbers",
    "require_unlocked_pdf",
    "legacy_dvi_dvips_indicators",
    "build_extraction_assessment",
    "classify_pdf",
    "get_pdf_metadata",
    "has_extracted_content",
]
