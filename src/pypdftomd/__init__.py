"""pypdftomd - A versatile PDF text extraction library and CLI tool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pypdftomd._version import __version__ as __version__

if TYPE_CHECKING:
    from pypdftomd.cli import main, parse_args
    from pypdftomd.core import (
        extract_text_from_pdf,
        extract_text_from_pdf as extract_pdf_text,
    )
    from pypdftomd.embedded import (
        extract_embedded_pages,
        extract_embedded_text,
    )
    from pypdftomd.fontstats import (
        cluster_heading_tiers,
        discover_base_font_size,
        extract_document_font_stats,
    )
    from pypdftomd.geometry import BBox, intersection_area
    from pypdftomd.markers import (
        CHART_GRID_TABLE_WARNING,
        OCR_BACKEND_UNAVAILABLE_WARNING,
        OCR_TIMEOUT_WARNING,
        TYPE3_FONT_WARNING,
        UNALIGNED_TABLE_WARNING,
        format_extraction_summary,
        summarize_page_warnings,
    )
    from pypdftomd.metadata import (
        Assessment,
        RoutingVerdict,
        classify_pdf,
        get_pdf_metadata,
    )
    from pypdftomd.ocr import (
        OCR_DPI,
        OCR_PROVENANCE,
        extract_ocr_pages,
        extract_ocr_text,
        extract_rapid_pages,
    )
    from pypdftomd.probes import (
        find_in_pdf,
        get_pdf_toc,
    )
    from pypdftomd.rendering import (
        extract_page_images,
        list_page_images,
        render_page_images,
        write_contact_sheets,
    )
    from pypdftomd.table_format import (
        sanitize_cell,
        table_quality_issues,
        to_markdown_table,
        write_extracted_tables,
    )
    from pypdftomd.tables import (
        DetectedTable,
        TableProvenance,
        extract_tables_from_pdf,
        extract_tables_with_bboxes,
    )
    from pypdftomd.tesseract import probe_ocr_backend
    from pypdftomd.types import (
        ExtractionOptions,
        PageResult,
    )

# Lazily re-exported public API so callers can rely on the obvious import:
#     from pypdftomd import extract_text_from_pdf, get_pdf_metadata, ...
# Lazy (PEP 562) rather than eager to avoid circular imports — the
# submodules import each other, never this package's attributes.
_LAZY_EXPORTS: dict[str, str] = {
    # Public types & core orchestration
    "ExtractionOptions": "pypdftomd.types",
    "PageResult": "pypdftomd.types",
    "DetectedTable": "pypdftomd.tables",
    "TableProvenance": "pypdftomd.tables",
    "extract_text_from_pdf": "pypdftomd.core",
    "extract_pdf_text": "pypdftomd.core",
    # CLI
    "main": "pypdftomd.cli",
    "parse_args": "pypdftomd.cli",
    # Metadata & preflight classification
    "Assessment": "pypdftomd.metadata",
    "RoutingVerdict": "pypdftomd.metadata",
    "classify_pdf": "pypdftomd.metadata",
    "get_pdf_metadata": "pypdftomd.metadata",
    "find_in_pdf": "pypdftomd.probes",
    "get_pdf_toc": "pypdftomd.probes",
    # Embedded extraction & font statistics
    "extract_embedded_pages": "pypdftomd.embedded",
    "extract_embedded_text": "pypdftomd.embedded",
    "cluster_heading_tiers": "pypdftomd.fontstats",
    "discover_base_font_size": "pypdftomd.fontstats",
    "extract_document_font_stats": "pypdftomd.fontstats",
    # OCR & Tesseract backend
    "OCR_DPI": "pypdftomd.ocr",
    "OCR_PROVENANCE": "pypdftomd.ocr",
    "extract_ocr_pages": "pypdftomd.ocr",
    "extract_ocr_text": "pypdftomd.ocr",
    "extract_rapid_pages": "pypdftomd.ocr",
    "probe_ocr_backend": "pypdftomd.tesseract",
    # Rendering & image extraction
    "render_page_images": "pypdftomd.rendering",
    "extract_page_images": "pypdftomd.rendering",
    "list_page_images": "pypdftomd.rendering",
    "write_contact_sheets": "pypdftomd.rendering",
    # Tables, formatting, and geometry
    "extract_tables_from_pdf": "pypdftomd.tables",
    "extract_tables_with_bboxes": "pypdftomd.tables",
    "to_markdown_table": "pypdftomd.table_format",
    "write_extracted_tables": "pypdftomd.table_format",
    "sanitize_cell": "pypdftomd.table_format",
    "table_quality_issues": "pypdftomd.table_format",
    "BBox": "pypdftomd.geometry",
    "intersection_area": "pypdftomd.geometry",
    # Markers & diagnostics
    "TYPE3_FONT_WARNING": "pypdftomd.markers",
    "OCR_BACKEND_UNAVAILABLE_WARNING": "pypdftomd.markers",
    "OCR_TIMEOUT_WARNING": "pypdftomd.markers",
    "CHART_GRID_TABLE_WARNING": "pypdftomd.markers",
    "UNALIGNED_TABLE_WARNING": "pypdftomd.markers",
    "format_extraction_summary": "pypdftomd.markers",
    "summarize_page_warnings": "pypdftomd.markers",
}

__all__ = [
    "ExtractionOptions",
    "PageResult",
    "DetectedTable",
    "Assessment",
    "RoutingVerdict",
    "BBox",
    "extract_text_from_pdf",
    "extract_pdf_text",
    "classify_pdf",
    "get_pdf_metadata",
    "find_in_pdf",
    "get_pdf_toc",
    "extract_embedded_pages",
    "extract_embedded_text",
    "extract_ocr_pages",
    "extract_ocr_text",
    "extract_rapid_pages",
    "probe_ocr_backend",
    "render_page_images",
    "extract_page_images",
    "list_page_images",
    "write_contact_sheets",
    "extract_tables_from_pdf",
    "extract_tables_with_bboxes",
    "to_markdown_table",
    "write_extracted_tables",
    "sanitize_cell",
    "format_extraction_summary",
    "summarize_page_warnings",
    "main",
    "parse_args",
    "TableProvenance",
    "cluster_heading_tiers",
    "discover_base_font_size",
    "extract_document_font_stats",
    "OCR_DPI",
    "OCR_PROVENANCE",
    "table_quality_issues",
    "intersection_area",
    "TYPE3_FONT_WARNING",
    "OCR_BACKEND_UNAVAILABLE_WARNING",
    "OCR_TIMEOUT_WARNING",
    "CHART_GRID_TABLE_WARNING",
    "UNALIGNED_TABLE_WARNING",
    "__version__",
]


def __dir__() -> list[str]:
    """List module attributes together with the lazily resolved public names."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


def __getattr__(name: str) -> Any:
    """Resolve public API names from their defining submodules on first use.

    Raises:
        AttributeError: If name is not a recognized lazy export.
    """
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    target_attr = "extract_text_from_pdf" if name == "extract_pdf_text" else name
    value = getattr(importlib.import_module(module_name), target_attr)
    globals()[name] = value
    return value
