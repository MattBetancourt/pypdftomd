"""Public table entry points over the region-first page analysis."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from pypdftomd.concurrency import MAX_PAGES_PER_CHUNK
from pypdftomd.core import extract_with_tables
from pypdftomd.embedded import document_font_stats, process_embedded_chunk
from pypdftomd.metadata import (
    get_pdf_metadata,
    require_unlocked_pdf,
    selected_page_numbers,
)

if TYPE_CHECKING:
    from pypdftomd.page_model import TableGrid
    from pypdftomd.types import ExtractionOptions, ProgressCallback

#: Provenance of one extracted table: ``"vector-grid"`` for a grid built from
#: drawn rules, ``"borderless"`` for one inferred from word alignment.
TableProvenance = Literal["vector-grid", "borderless"]


class DetectedTable(NamedTuple):
    """Detected table with 1-indexed page number, bounding box, cell matrix, and provenance."""

    page: int
    bbox: tuple[float, float, float, float]
    rows: list[list[str | None]]
    provenance: TableProvenance | None = None


def extract_tables_with_bboxes(
    pdf_path: Path | str,
    pages: str | list[int] | None = None,
) -> list[DetectedTable]:
    """Extract the tables the Markdown output renders inline, with bounding boxes.

    Each selected page is analyzed and rendered exactly as the embedded
    Markdown path does, and the tables it renders inline are returned in
    page and output order, so both outputs share one table source and one
    empty-table filter. Empty cells are ``""``. A page whose analysis or
    rendering fails contributes no tables, as it contributes none inline.
    Pages are analyzed in bounded chunks of at most ``MAX_PAGES_PER_CHUNK``;
    the document font statistics are read once over all selected pages.

    Raises:
        RuntimeError: If the PDF is password-protected.
        ValueError: If the page range specification is invalid or out of bounds.
    """
    pdf_path = Path(pdf_path)
    metadata = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, metadata)
    page_count = metadata["page_count"]
    if pages is None or isinstance(pages, str):
        page_numbers = selected_page_numbers(page_count, pages)
    else:
        page_spec = ",".join(str(page) for page in sorted(set(pages)))
        page_numbers = selected_page_numbers(page_count, page_spec) if page_spec else []
    if not page_numbers:
        return []

    base_size, heading_tiers = document_font_stats(pdf_path, page_numbers)
    detected: list[DetectedTable] = []
    for start in range(0, len(page_numbers), MAX_PAGES_PER_CHUNK):
        rendered: list[tuple[int, TableGrid]] = []
        process_embedded_chunk(
            pdf_path,
            page_numbers[start : start + MAX_PAGES_PER_CHUNK],
            base_size=base_size,
            heading_tiers=heading_tiers,
            tables=rendered,
        )
        detected.extend(_detected_tables(rendered))
    return detected


def _detected_tables(rendered: list[tuple[int, TableGrid]]) -> list[DetectedTable]:
    """Convert rendered ``(page, grid)`` pairs to public tables with ``""`` cells."""
    return [
        DetectedTable(
            page_number,
            table.bbox,
            [["" if cell is None else cell for cell in row] for row in table.rows],
            table.provenance,
        )
        for page_number, table in rendered
    ]


def _numbered_tables(
    detected: list[DetectedTable],
) -> list[tuple[int, int, list[list[str | None]]]]:
    """Number each page's tables from one, in output order."""
    tables: list[tuple[int, int, list[list[str | None]]]] = []
    counters: dict[int, int] = {}
    for table in detected:
        counters[table.page] = counters.get(table.page, 0) + 1
        tables.append((table.page, counters[table.page], table.rows))
    return tables


def extract_tables_from_pdf(
    pdf_path: Path, *, pages: str | None = None
) -> list[tuple[int, int, list[list[str | None]]]]:
    """Extract detected tables locally, returning page number, table number, and rows.

    Raises:
        RuntimeError: If the PDF is password-protected.
        ValueError: If the page range specification is invalid or out of bounds.
    """
    return _numbered_tables(extract_tables_with_bboxes(pdf_path, pages=pages))


def extract_text_and_tables(
    pdf_path: Path,
    options: ExtractionOptions,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, list[tuple[int, int, list[list[str | None]]]]]:
    """Return the Markdown and the tables it renders inline, from one analysis.

    The tables are collected from the Markdown pass itself (INV-23), honoring
    ``options.workers`` and ``options.pages``. Only when that pass analyzed no
    page (the text came from the result cache, or ``force_ocr`` skipped the
    embedded path) are the pages analyzed once here instead, so no page is ever
    analyzed twice.

    Raises:
        RuntimeError: If extraction fails, the PDF is password-protected, or no text is recoverable.
        ValueError: If the page range specification or ``ocr_dpi`` is invalid.
    """
    text, rendered = extract_with_tables(
        pdf_path, options, collect_tables=True, on_progress=on_progress
    )
    if rendered is None:
        detected = extract_tables_with_bboxes(pdf_path, pages=options.pages)
    else:
        detected = _detected_tables(rendered)
    return text, _numbered_tables(detected)


__all__ = [
    "DetectedTable",
    "TableProvenance",
    "extract_tables_from_pdf",
    "extract_tables_with_bboxes",
]
