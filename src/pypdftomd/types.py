"""Domain types, dataclasses, and warning literals for PDF text extraction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

WarningKind = Literal[
    "type3",
    "unmapped_glyphs",
    "ocr_timeout",
    "ocr_page_render_failed",
    "ocr_backend_unavailable",
    "low_confidence",
    "empty_ocr",
    "chart_grid_table",
    "unaligned_table",
    "embedded_extraction_failed",
    "table_detection_failed",
    "no_text_layer",
    "damaged_page",
    "layout_fallback",
    "hidden_text",
]

ProgressPhase = Literal["fonts", "fonts_pass2", "extract", "ocr"]
ProgressCallback = Callable[[ProgressPhase, int, int], None]


class BlockType(IntEnum):
    """Block type enumeration matching PyMuPDF block type codes."""

    TEXT = 0
    IMAGE = 1


DEFAULT_CACHE_SENTINEL = "..."


def require_positive_int(value: object, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is a positive ``int`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def require_positive_int_dpi(value: object, name: str) -> None:
    """Raise ``ValueError`` unless resolution ``value`` is a positive ``int``."""
    require_positive_int(value, name)


@dataclass(frozen=True)
class ExtractionOptions:
    """Options governing PDF extraction behavior, caching, and OCR fallback.

    Non-obvious fields:
        pages: 1-indexed page selector (e.g. ``"1-3,5"``), or ``None`` for all pages.
        workers: Explicit worker process count, or ``None`` for RAM-capped auto sizing.
        no_heuristics: Disable heuristic corruption and wordless OCR routing
            while keeping deterministic font warnings.
        fast: Skip heading-tier clustering and paragraph reflow while keeping
            reading order, tables, and embedded text.
        include_summary: Prepend ``<!-- extraction-summary: ... -->`` on line 1;
            applied on return so it does not split cache keys.
        images_output: Directory for exported images; setting it bypasses the result cache.
        output_file: Destination path for Markdown output; setting it bypasses the
            result cache, and OCR fallback images write beside it.
        cache_dir: Defaults to ``DEFAULT_CACHE_SENTINEL``, which resolves lazily via
            ``PYPDFTOMD_CACHE_DIR`` (or disabled if unset); pass ``None`` to
            explicitly disable caching.
    """

    page_breaks: bool = True
    ocr_fallback: bool = False
    force_ocr: bool = False
    no_heuristics: bool = False
    pages: str | None = None
    workers: int | None = None
    ocr_dpi: int = 300
    ocr_timeout: int = 60
    ocr_engine: str = "tesseract"
    fast: bool = False
    include_summary: bool = False
    images_output: Path | None = None
    output_file: Path | None = None
    cache_dir: Path | str | None = DEFAULT_CACHE_SENTINEL


@dataclass
class PageResult:
    """Result of extracting a single page, supporting 2-tuple ``(page_number, text)`` unpacking.

    Non-obvious fields:
        page_number: 1-indexed document page number.
        warnings: Per-page diagnostic flags (e.g. ``type3``, ``unmapped_glyphs``,
            ``ocr_timeout``, ``embedded_extraction_failed``) that feed document-level
            warnings and ``failed_pages`` reporting.
        is_corrupted: True when text-corruption detection flags the page for OCR fallback.
        has_meaningful_text: False when extracted text is empty or below minimum signal.
        has_readable_words: False when extracted text lacks readable words.
        provenance: Origin of ``text`` (``"embedded"`` or ``"ocr"`` during extraction;
            defaults to ``"native"`` on a bare dataclass instance).
        has_severe_unmapped_glyphs: True when unmapped glyphs are broad enough
            to justify full-page OCR rather than preserving native embedded text.
    """

    page_number: int
    text: str
    warnings: frozenset[WarningKind] = frozenset()
    is_corrupted: bool = False
    has_meaningful_text: bool = True
    has_readable_words: bool = True
    provenance: str = "native"
    has_severe_unmapped_glyphs: bool = field(default=False, kw_only=True)
    # Actual generated embedded-image links, tracked separately from drawn text.
    _image_references: tuple[str, ...] = field(default=(), repr=False, kw_only=True)

    def __iter__(self) -> Iterator[Any]:
        """Yield page_number and text for backwards-compatible 2-tuple unpacking."""
        yield self.page_number
        yield self.text

    def __getitem__(self, index: int) -> Any:
        """Support 2-tuple indexing for backwards compatibility."""
        if index in (0, -2):
            return self.page_number
        if index in (1, -1):
            return self.text
        raise IndexError(f"PageResult index out of range: {index}")

    def __len__(self) -> int:
        """Return 2 for backwards-compatible 2-tuple behavior."""
        return 2

    def __eq__(self, other: object) -> bool:
        """Support equality with PageResult and 2-tuples for backwards compatibility."""
        if isinstance(other, PageResult):
            return (
                self.page_number == other.page_number
                and self.text == other.text
                and self.warnings == other.warnings
                and self.is_corrupted == other.is_corrupted
                and self.has_meaningful_text == other.has_meaningful_text
                and self.has_readable_words == other.has_readable_words
                and self.provenance == other.provenance
                and self.has_severe_unmapped_glyphs == other.has_severe_unmapped_glyphs
            )
        if isinstance(other, tuple) and len(other) == 2:
            return (self.page_number, self.text) == other
        return NotImplemented


__all__ = [
    "BlockType",
    "ExtractionOptions",
    "PageResult",
    "ProgressCallback",
    "ProgressPhase",
    "WarningKind",
]
