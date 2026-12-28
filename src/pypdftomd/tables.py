"""Public table entry points over the region-first page analysis."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from pypdftomd.core import extract_with_tables
from pypdftomd.embedded import (
    collected_tables,
    read_embedded_pages,
)
from pypdftomd.glyphs import strip_script_markup
from pypdftomd.metadata import (
    get_pdf_metadata,
    require_unlocked_pdf,
    selected_page_numbers,
)
from pypdftomd.types import require_positive_int

if TYPE_CHECKING:
    from pypdftomd.page_model import TableGrid
    from pypdftomd.types import ExtractionOptions, ProgressCallback

#: Extraction source for a detected table: ``"vector-grid"`` when built from
#: drawn rules, or ``"borderless"`` when inferred from word alignment.
TableProvenance = Literal["vector-grid", "borderless"]


class DetectedTable(NamedTuple):
    """A detected table with its page location, cell grid, and extraction source.

    Attributes:
        page: 1-indexed page number where the table appears.
        bbox: Bounding box ``(x0, top, x1, bottom)`` in PDF points.
        rows: Rectangular 2D matrix of cell strings (empty cells are ``""``).
            A raised or lowered run is plain text here, without the page text's
            ``<sub>`` and ``<sup>`` tags.
        provenance: ``"vector-grid"`` for rule-backed tables, ``"borderless"``
            for alignment-inferred tables, or ``None`` if unspecified.
    """

    page: int
    bbox: tuple[float, float, float, float]
    rows: list[list[str | None]]
    provenance: TableProvenance | None = None


def extract_tables_with_bboxes(
    pdf_path: Path | str,
    pages: str | list[int] | None = None,
    workers: int | None = None,
) -> list[DetectedTable]:
    """Extract the tables the Markdown output renders inline, with bounding boxes.

    Each selected page is analyzed and rendered exactly as the embedded
    Markdown path does, via a fused document pre-pass (font statistics,
    heading sequences, sidebar labels, and running furniture when all pages
    are selected; when a subset of pages is selected so ``furniture`` is
    ``None``, running furniture is scanned across all pages separately) and
    bounded parallel page chunks. The tables rendered inline
    are returned in page and output order, so both outputs share one table
    source and one empty-table filter. Empty cells are ``""``. A page whose
    analysis or rendering fails contributes no tables, as it contributes none
    inline.

    Args:
        pdf_path: Path to the input PDF file.
        pages: Optional 1-indexed page selector string (e.g. ``"1-3,5"``),
            list of 1-indexed page numbers, or ``None`` for all pages.
        workers: Explicit worker process count, or ``None`` for automatic
            RAM-capped sizing.

    Raises:
        RuntimeError: If the PDF is password-protected.
        ValueError: If ``workers`` is not a positive integer, or if the page
            range specification is invalid or out of bounds.
    """
    if workers is not None:
        require_positive_int(workers, "workers")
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

    extracted_pages = read_embedded_pages(
        pdf_path,
        page_numbers,
        workers=workers,
        collect_tables=True,
    )
    return _detected_tables(collected_tables(extracted_pages))


def _detected_tables(rendered: list[tuple[int, TableGrid]]) -> list[DetectedTable]:
    """Convert rendered ``(page, grid)`` pairs to public tables with ``""`` cells."""
    return [
        DetectedTable(
            page_number,
            table.bbox,
            [
                ["" if cell is None else strip_script_markup(cell) for cell in row]
                for row in table.rows
            ],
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
    pdf_path: Path, *, pages: str | None = None, workers: int | None = None
) -> list[tuple[int, int, list[list[str | None]]]]:
    """Extract detected tables locally, returning page number, table number, and rows.

    Args:
        pdf_path: Path to the input PDF file.
        pages: Optional 1-indexed page selector string (e.g. ``"1-3,5"``), or
            ``None`` for all pages.
        workers: Explicit worker process count, or ``None`` for automatic
            RAM-capped sizing.

    Raises:
        RuntimeError: If the PDF is password-protected.
        ValueError: If ``workers`` is not a positive integer, or if the page
            range specification is invalid or out of bounds.
    """
    return _numbered_tables(
        extract_tables_with_bboxes(pdf_path, pages=pages, workers=workers)
    )


def extract_text_and_tables(
    pdf_path: Path,
    options: ExtractionOptions,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, list[tuple[int, int, list[list[str | None]]]]]:
    """Return the Markdown and the tables it renders inline, from one analysis.

    The tables are collected from the Markdown pass itself, honoring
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
        detected = extract_tables_with_bboxes(
            pdf_path, pages=options.pages, workers=options.workers
        )
    else:
        detected = _detected_tables(rendered)
    return text, _numbered_tables(detected)


__all__ = [
    "DetectedTable",
    "TableProvenance",
    "extract_tables_from_pdf",
    "extract_tables_with_bboxes",
]
