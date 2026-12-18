"""Document metadata extraction, page range parsing, and structure assessment."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from pypdftomd.font_semantics import inspect_unresolved_glyphs
from pypdftomd.fonts import page_type3_font_diagnostics
from pypdftomd.quality import (
    has_readable_words,
    is_broadly_unmapped,
    is_tabular_page,
    is_text_corrupted,
    routing_text,
    should_route_page_to_ocr,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.vector_art import scan_dense_artwork

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
    from pathlib import Path

    from pypdftomd.types import PageResult


logger = logging.getLogger(__name__)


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

    One ``get_textpage(flags=0)`` walks the content stream once; the three
    extracts only convert that shared page. Keeping ``flags=0`` preserves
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
    return (
        textpage.extractTEXT() or "",
        textpage.extractBLOCKS() or [],
        textpage.extractDICT() or {},
    )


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
            - 'type3_fonts': Mapping of font XREFs to diagnostic dicts.
            - 'routing': The advisory :func:`classify_pdf` verdict. Advisory:
              extraction never auto-routes on it, and a ``text_based`` verdict
              never proves equations safe (deterministically-wrong glyph maps
              carry no markers — render-verify math).

    Raises:
        ValueError: If ``pages`` contains any page number less than 1 or
            greater than ``len(document)``.
    """

    type3_fonts: dict[str, dict[str, Any]] = {}
    type3_pages: list[int] = []
    unsafe_type3_pages: list[int] = []
    tabular_pages: list[int] = []
    tabular_pages_needing_visual_verification: list[int] = []
    image_only_pages: list[int] = []
    low_text_pages: list[int] = []
    blank_pages: list[int] = []  # internal: feeds the verdict, not returned
    assessment_failed_pages: list[int] = []
    unmapped_glyph_pages: list[int] = []
    severe_unmapped_glyph_pages: list[int] = []
    corrupted_text_pages: list[int] = []
    dense_vector_pages: list[int] = []
    dense_image_pages: list[int] = []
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
    page_count = 0
    pages_done = 0
    for page_number, page in indexed_pages:
        pages_done += 1
        page_count = page_number
        image_info_failed = False
        try:
            diagnostics = page_type3_font_diagnostics(page, document)
            if diagnostics:
                type3_pages.append(page_number)
                if any(not font["has_to_unicode"] for font in diagnostics):
                    unsafe_type3_pages.append(page_number)
                for font in diagnostics:
                    type3_fonts.setdefault(str(font["xref"]), font)

            page_text, blocks, raw_dict = _page_text_views(page)
            clean_text = page_text.strip()
            char_count = len(clean_text)
            layer_text = routing_text(
                "".join(
                    str(span.get("text", ""))
                    for span in line.get("spans") or ()
                    if isinstance(span, dict)
                )
                for block in raw_dict.get("blocks") or ()
                if isinstance(block, dict)
                for line in block.get("lines") or ()
                if isinstance(line, dict)
            ) or routing_text(clean_text.splitlines())

            # Unmapped-glyph scan: the shared read above keeps flags=0, which
            # disables MuPDF's default suppression of unmapped glyphs and
            # surfaces them as U+FFFD. The page is flagged exactly when
            # extraction would warn: the same rendered-glyph evidence decides,
            # and only pages with a suspect character run the device pass.
            # The pass aborts past 5000 vector ops like is_dense_vector_page
            # and fails closed to its suspect-block count. Glyphs it recovers
            # read as their recovered text, as they do in extraction, before
            # any routing signal scores the layer.
            unresolved_blocks, recovered_lines = inspect_unresolved_glyphs(
                page, document, raw_dict.get("blocks") or [], op_cap=5000
            )
            if recovered_lines is not None:
                layer_text = routing_text(recovered_lines) or layer_text

            artwork = scan_dense_artwork(page)
            if artwork.dense_vector:
                dense_vector_pages.append(page_number)
            if artwork.dense_images:
                dense_image_pages.append(page_number)

            images: list[Any] = []
            dense_image_only = False
            if char_count == 0:
                # Images only decide image-only versus blank pages, so pages
                # with text skip image enumeration. Dense tiled image pages
                # short-circuit without enumerating; image-free pages skip it.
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

            if image_info_failed:
                assessment_failed_pages.append(page_number)

            has_images = dense_image_only or len(images) > 0

            if char_count == 0 and has_images:
                image_only_pages.append(page_number)
            elif char_count > 0 and not has_readable_words(layer_text):
                low_text_pages.append(page_number)
            elif char_count == 0 and not has_images and not image_info_failed:
                blank_pages.append(page_number)

            if char_count > 0 and is_text_corrupted(layer_text):
                corrupted_text_pages.append(page_number)

            # get_textpage(flags=0) disables TEXT_MEDIABOX_CLIP, so off-mediabox
            # text can emit inverted FZ_EMPTY_RECT sentinels (x1 < x0 or y1 < y0).
            line_bboxes: list[tuple[float, float, float, float]] = []
            line_texts: list[str] = []
            for block in raw_dict.get("blocks") or ():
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
                tabular_pages.append(page_number)
                tabular_pages_needing_visual_verification.append(page_number)
            if unresolved_blocks:
                unmapped_glyph_pages.append(page_number)
                if is_broadly_unmapped(layer_text):
                    severe_unmapped_glyph_pages.append(page_number)
        except Exception as exc:
            if not image_info_failed and page_number not in assessment_failed_pages:
                assessment_failed_pages.append(page_number)
            emit_warning(
                logger,
                f"[extract_pdf_text] Assessment failed for page {page_number}: "
                f"{type(exc).__name__}: {exc}",
            )

        if on_page is not None:
            on_page(page_number, pages_done, pages_total)

    if selected_pages is not None:
        # A subset verdict covers the assessed pages only: the lists keep
        # document page numbers, but page_count scopes classify_pdf totals
        # to the assessed pages.
        page_count = len(selected_pages)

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
        "type3_fonts": type3_fonts,
    }
    assessment["routing"] = classify_pdf(
        assessment, blank_pages=blank_pages, no_heuristics=no_heuristics
    )
    return assessment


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
    ``tabular_pages_needing_visual_verification`` only append advisory reasons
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
            ``on_page(page_number, pages_done, pages_total)``. Reporting
            only; stderr policy lives in cli.py.
        no_heuristics: Forwarded to :func:`build_extraction_assessment` so the
            routing verdict matches ``--ocr-fallback --no-heuristics``.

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
        ValueError: If ``assess`` is True and ``pages`` contains any page
            number less than 1 or greater than the document's page count.
    """
    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias
    except ImportError as exc:
        raise RuntimeError(
            "PDF metadata extraction requires PyMuPDF (`pymupdf`, a core dependency "
            "of pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    file_size = pdf_path.stat().st_size
    try:
        doc_ctx = fitz.open(str(pdf_path))
    except fitz.FileNotFoundError as exc:
        raise FileNotFoundError(str(exc)) from exc

    with doc_ctx as doc:
        # PyMuPDF keeps ``is_encrypted`` True only while the document is
        # still locked; owner-only files auto-authenticate with the empty
        # user password and expose their scheme in metadata instead.
        needs_password = bool(doc.is_encrypted)
        raw_metadata = {} if needs_password else (doc.metadata or {})
        is_encrypted = needs_password or bool(raw_metadata.get("encryption"))
        header = {
            "path": str(pdf_path),
            "file_size_bytes": file_size,
            "page_count": len(doc),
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
        return {
            **header,
            "metadata": metadata,
            "extraction_assessment": (
                None
                if needs_password
                else build_extraction_assessment(
                    doc,
                    metadata,
                    pages=pages,
                    on_page=on_page,
                    no_heuristics=no_heuristics,
                )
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
