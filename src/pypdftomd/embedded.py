"""Native PDF page extraction: text blocks, tables, images, and reliability warnings from embedded font streams."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pypdftomd.page_model import SequenceHeading, SidebarHeading, TableGrid

from pypdftomd.concurrency import parallel_process_pages
from pypdftomd.content_streams import ContentStreamCheck, MessageMark
from pypdftomd.font_semantics import DocumentFontCache
from pypdftomd.fontstats import extract_document_statistics
from pypdftomd.line_breaks import (
    NO_LINE_BREAK_EVIDENCE,
    LineBreakAccumulator,
    LineBreakEvidence,
)
from pypdftomd.markers import (
    DAMAGED_PAGE_WARNING,
    EMBEDDED_EXTRACTION_FAILED_WARNING,
    has_marker_line,
)
from pypdftomd.metadata import (
    format_pages,
    get_pdf_metadata,
    require_unlocked_pdf,
)
from pypdftomd.page_analysis import analyze_page
from pypdftomd.page_assembly import PageImageContext, render_page
from pypdftomd.page_model import DocumentFontStats
from pypdftomd.running_furniture import (
    FurnitureAccumulator,
    FurnitureKeys,
    scan_document_furniture,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.types import PageResult, ProgressCallback

logger = logging.getLogger(__name__)

_DAMAGED_PAGE_PREFIX = DAMAGED_PAGE_WARNING[: DAMAGED_PAGE_WARNING.index("{")]


@dataclass(eq=False)
class _PageWithTables(PageResult):
    """A rendered page carrying the tables it rendered inline.

    Picklable, so a worker process can hand its pages' tables back with the
    page text. Equality is :class:`PageResult` equality; tables are not compared.
    """

    tables: tuple[TableGrid, ...] = ()


def mark_damaged_page(page: PageResult) -> PageResult:
    """Return ``page`` with the ``damaged_page`` marker first in its text, once."""
    if has_marker_line(page.text, _DAMAGED_PAGE_PREFIX):
        return page
    marker = DAMAGED_PAGE_WARNING.format(page_number=page.page_number)
    return replace(
        page,
        text=f"{marker}\n\n{page.text}" if page.text else marker,
        warnings=page.warnings | {"damaged_page"},
    )


def process_embedded_chunk(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None = None,
    output_file: Path | None = None,
    base_size: float | None = None,
    heading_tiers: list[list[float]] | None = None,
    fast: bool = False,
    tables: list[tuple[int, TableGrid]] | None = None,
    heading_sequences: frozenset[SequenceHeading] = frozenset(),
    caption_paragraph_threshold: float | None = None,
    heading_base_size: float | None = None,
    sidebar_headings: frozenset[SidebarHeading] = frozenset(),
    furniture: FurnitureKeys | None = None,
    emit_unmapped_fallback: bool = True,
    line_breaks: LineBreakEvidence | None = None,
) -> list[PageResult]:
    """Worker function to extract embedded text and images from a chunk of pages.

    Region-first pipeline: each page is analyzed with :func:`analyze_page` and
    rendered with :func:`render_page`. Whole-document font
    statistics from the pre-pass feed the renderer; in fast mode a default
    stats object is used because the staged renderer skips heading
    classification, so the tiers are never read. ``heading_sequences`` are
    the pre-pass's numbered heading sequences and ``sidebar_headings`` its
    displaced-sidebar labels. ``furniture`` is the extraction's running-header
    repetition map over all pages, built once by the caller and shared by
    every chunk; when omitted, this chunk reads it once from its own open
    document. ``line_breaks`` is the all-pages word evidence for line-end
    hyphens, handled the same way; fast mode joins no words and reads none.

    A page whose structured-text read or render raises propagates only a
    per-page ``embedded_extraction_failed`` marker; surviving pages are still
    returned. Table-typing and drawing-read failures are contained inside
    :func:`analyze_page` and surface as the per-page ``table_detection_failed``
    marker via ``analysis.failed``.

    ``tables``, when given (in-process callers only), receives
    ``(page_number, table)`` for each table rendered inline, committed only
    for pages that render successfully.

    Raises:
        pymupdf.mupdf.FzErrorBase: If the document cannot be opened. Per-page
            read or analysis failures are contained and surfaced as markers.
    """
    import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias

    font_stats: DocumentFontStats
    if fast or base_size is None or heading_tiers is None:
        font_stats = DocumentFontStats(10.0, ())
    else:
        font_stats = DocumentFontStats(
            base_size,
            tuple(tuple(tier) for tier in heading_tiers),
            heading_sequences,
            caption_paragraph_threshold,
            0.0 if heading_base_size is None else heading_base_size,
            sidebar_headings,
        )

    pages: list[PageResult] = []
    doc = fitz.open(str(pdf_path))
    with doc:
        font_cache = DocumentFontCache()
        damage = ContentStreamCheck(doc, pdf_path)
        breaks = LineBreakAccumulator() if line_breaks is None and not fast else None
        if furniture is None or breaks is not None:
            scanned = scan_document_furniture(doc, breaks)
            furniture = scanned if furniture is None else furniture
        if breaks is not None:
            line_breaks = NO_LINE_BREAK_EVIDENCE if breaks.failed else breaks.finish()
        font_stats = replace(
            font_stats, line_breaks=line_breaks or NO_LINE_BREAK_EVIDENCE
        )
        selected_pages = page_numbers or list(range(1, len(doc) + 1))
        for page_number in selected_pages:
            page = None
            analysis = None
            image_context = None
            page_tables: list[TableGrid] = []
            try:
                mark = MessageMark()
                page = doc[page_number - 1]
                analysis = analyze_page(
                    page,
                    doc,
                    collect_vector_figures=images_output is not None,
                    collect_images=images_output is not None,
                    furniture=furniture,
                    font_cache=font_cache,
                )
                image_context = (
                    PageImageContext(
                        document=doc,
                        page=page,
                        pdf_path=pdf_path,
                        images_output=images_output,
                        output_file=output_file,
                        emit_unmapped_fallback=emit_unmapped_fallback,
                    )
                    if images_output is not None
                    else None
                )
                result = render_page(
                    analysis,
                    font_stats,
                    fast=fast,
                    image_context=image_context,
                    tables=page_tables,
                )
                # A syntax error always leaves a message, so a page that left
                # none needs no second parse.
                if damage.is_damaged(page, parse=bool(mark.new())):
                    result = mark_damaged_page(result)
                pages.append(result)
                if tables is not None:
                    tables.extend((page_number, table) for table in page_tables)
            except Exception as exc:
                emit_warning(
                    logger,
                    f"Warning: embedded text extraction failed on page "
                    f"{page_number}: {exc}",
                )
                pages.append(
                    PageResult(
                        page_number=page_number,
                        text=EMBEDDED_EXTRACTION_FAILED_WARNING.format(
                            page_number=page_number
                        ),
                        warnings=frozenset({"embedded_extraction_failed"}),
                        has_meaningful_text=False,
                        has_readable_words=False,
                        provenance="embedded",
                    )
                )
            finally:
                del analysis, page, image_context, page_tables
    return pages


def _process_embedded_chunk_with_tables(
    pdf_path: Path,
    page_numbers: list[int],
    **kwargs: Any,
) -> list[_PageWithTables]:
    """Run :func:`process_embedded_chunk` and attach each page's inline tables.

    Unlike the ``tables=`` collector, the tables travel inside the returned
    pages, so this works in worker processes. A page that failed has none.
    """
    collected: list[tuple[int, TableGrid]] = []
    pages = process_embedded_chunk(pdf_path, page_numbers, tables=collected, **kwargs)
    by_page: dict[int, list[TableGrid]] = {}
    for page_number, table in collected:
        by_page.setdefault(page_number, []).append(table)
    results: list[_PageWithTables] = []
    for page in pages:
        values = {field.name: getattr(page, field.name) for field in fields(page)}
        results.append(
            _PageWithTables(**values, tables=tuple(by_page.get(page.page_number, ())))
        )
    return results


def collected_tables(
    pages: Sequence[PageResult | tuple[int, str]],
) -> list[tuple[int, TableGrid]]:
    """Return ``(page_number, table)`` in page and output order from pages."""
    return [
        (page[0], table)
        for page in pages
        if isinstance(page, _PageWithTables)
        for table in page.tables
    ]


def document_furniture_keys(
    pdf_path: Path, line_breaks: LineBreakAccumulator | None = None
) -> FurnitureKeys:
    """Return the all-pages running-furniture map from one read of the file.

    A failed read degrades to an empty map: every line is kept.
    ``line_breaks``, when given, collects the pages' words from the same read
    and is marked ``failed`` when any page or the read fails.
    """
    try:
        import pymupdf as fitz

        with fitz.open(str(pdf_path)) as d:
            return scan_document_furniture(d, line_breaks)
    except Exception as exc:
        if line_breaks is not None:
            line_breaks.failed = True
        emit_warning(
            logger,
            f"Running-furniture scan failed for {pdf_path}; keeping all lines: {exc}",
        )
        return FurnitureKeys({}, {})


def _document_statistics(
    pdf_path: Path,
    page_numbers: list[int],
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[DocumentFontStats, FurnitureKeys | None, LineBreakEvidence | None]:
    """Return the selected pages' font statistics and, when free, the all-pages evidence.

    The pre-pass reads larger-axis sizes (one ``get_texttrace`` per page) for
    the displaced-sidebar rule, only for a document whose trace-free stream
    could yield a sidebar label (``SidebarPreCheck``). A failed pre-pass degrades to the default body
    font size with no tiers and no sequences.

    When the selection covers every page, the same read also yields the
    running-furniture map and the line-end hyphens' word evidence. A selection
    of fewer pages cannot (both cover all pages), so they are ``None`` and the
    caller reads them once.
    """
    try:
        import pymupdf as fitz

        with fitz.open(str(pdf_path)) as d:
            accumulator = (
                FurnitureAccumulator()
                if list(page_numbers) == list(range(1, len(d) + 1))
                else None
            )
            breaks = LineBreakAccumulator() if accumulator is not None else None
            stats = extract_document_statistics(
                d,
                page_numbers,
                axis_sizes=True,
                gate_axis_sizes=True,
                on_progress=on_progress,
                furniture=accumulator,
                line_breaks=breaks,
            )
            keys: FurnitureKeys | None = None
            if accumulator is not None and not accumulator.failed:
                try:
                    keys = accumulator.finish(page_numbers)
                except Exception as exc:
                    emit_warning(
                        logger,
                        f"Running-furniture map failed for {pdf_path}; "
                        f"re-reading it: {exc}",
                    )
            evidence = (
                breaks.finish() if breaks is not None and not breaks.failed else None
            )
            return stats, keys, evidence
    except Exception as exc:
        emit_warning(
            logger,
            f"Document font statistics calculation failed for {pdf_path}; "
            f"degrading to default body font size: {exc}",
        )
        return DocumentFontStats(10.0, ()), None, None


def extract_embedded_pages(
    pdf_path: Path,
    page_numbers: list[int] | None = None,
    images_output: Path | None = None,
    output_file: Path | None = None,
    workers: int | None = None,
    fast: bool = False,
    collect_tables: bool = False,
    *,
    on_progress: ProgressCallback | None = None,
) -> list[PageResult]:
    """Extract native embedded text and images from selected PDF pages in parallel.

    With ``collect_tables``, each returned page also carries the tables it
    rendered inline; read them with :func:`collected_tables`.

    Raises:
        RuntimeError: If the PDF is password-protected.
    """
    require_unlocked_pdf(pdf_path, get_pdf_metadata(pdf_path, assess=False))
    return read_embedded_pages(
        pdf_path,
        page_numbers,
        images_output,
        output_file,
        workers,
        fast,
        collect_tables,
        on_progress=on_progress,
    )


def read_embedded_pages(
    pdf_path: Path,
    page_numbers: list[int] | None = None,
    images_output: Path | None = None,
    output_file: Path | None = None,
    workers: int | None = None,
    fast: bool = False,
    collect_tables: bool = False,
    *,
    on_progress: ProgressCallback | None = None,
    emit_unmapped_fallback: bool = True,
) -> list[PageResult]:
    """Extract embedded pages without the locked-PDF check.

    For callers that already inspected the document's metadata and own the
    locked-PDF outcome, such as the extraction pipeline.
    """
    if page_numbers is None:
        # Lightweight startup: page count only, no advisory assessment.
        meta = get_pdf_metadata(pdf_path, assess=False)
        page_numbers = list(range(1, meta["page_count"] + 1))

    heading_tiers: list[list[float]] | None = None
    base_size: float | None = None
    heading_sequences: frozenset[SequenceHeading] = frozenset()
    caption_paragraph_threshold: float | None = None
    heading_base_size: float | None = None
    sidebar_headings: frozenset[SidebarHeading] = frozenset()
    # Precompute document-wide font statistics once before dispatching chunks.
    furniture: FurnitureKeys | None = None
    line_breaks: LineBreakEvidence | None = None
    if fast:
        line_breaks = NO_LINE_BREAK_EVIDENCE
    else:
        stats, furniture, line_breaks = _document_statistics(
            pdf_path, page_numbers, on_progress=on_progress
        )
        base_size = stats.base_size
        heading_tiers = [list(tier) for tier in stats.heading_tiers]
        heading_sequences = stats.heading_sequences
        caption_paragraph_threshold = stats.caption_paragraph_threshold
        heading_base_size = stats.heading_base_size
        sidebar_headings = stats.sidebar_headings

    if furniture is None or line_breaks is None:
        breaks = LineBreakAccumulator() if line_breaks is None else None
        keys = document_furniture_keys(pdf_path, breaks)
        furniture = keys if furniture is None else furniture
        if breaks is not None:
            line_breaks = NO_LINE_BREAK_EVIDENCE if breaks.failed else breaks.finish()

    extract_progress = (
        (lambda done, total: on_progress("extract", done, total))
        if on_progress is not None
        else None
    )
    worker_kwargs: dict[str, Any] = {
        "images_output": images_output,
        "output_file": output_file,
        "heading_tiers": heading_tiers,
        "base_size": base_size,
        "heading_sequences": heading_sequences,
        "caption_paragraph_threshold": caption_paragraph_threshold,
        "heading_base_size": heading_base_size,
        "sidebar_headings": sidebar_headings,
        "furniture": furniture,
        "line_breaks": line_breaks,
        "fast": fast,
        "emit_unmapped_fallback": emit_unmapped_fallback,
    }
    if collect_tables:
        return list(
            parallel_process_pages(
                _process_embedded_chunk_with_tables,
                pdf_path,
                page_numbers,
                workers=workers,
                on_progress=extract_progress,
                **worker_kwargs,
            )
        )
    return parallel_process_pages(
        process_embedded_chunk,
        pdf_path,
        page_numbers,
        workers=workers,
        on_progress=extract_progress,
        **worker_kwargs,
    )


def extract_embedded_text(
    pdf_path: Path,
    *,
    page_breaks: bool = True,
    page_numbers: list[int] | None = None,
    images_output: Path | None = None,
    output_file: Path | None = None,
    workers: int | None = None,
) -> str:
    """Extract embedded text from a PDF, formatting page markers and separators.

    Raises:
        RuntimeError: If the PDF is password-protected.
    """
    extracted_pages = extract_embedded_pages(
        pdf_path,
        page_numbers=page_numbers,
        images_output=images_output,
        output_file=output_file,
        workers=workers,
    )
    return format_pages(extracted_pages, page_breaks=page_breaks)


__all__ = [
    "collected_tables",
    "document_furniture_keys",
    "mark_damaged_page",
    "process_embedded_chunk",
    "extract_embedded_pages",
    "extract_embedded_text",
    "read_embedded_pages",
]
