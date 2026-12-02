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
    "embedded_extraction_failed",
    "table_detection_failed",
]

ProgressPhase = Literal["fonts", "fonts_pass2", "extract", "ocr"]
ProgressCallback = Callable[[ProgressPhase, int, int], None]


class BlockType(IntEnum):
    """Block type enumeration matching PyMuPDF block type codes."""

    TEXT = 0
    IMAGE = 1


DEFAULT_CACHE_SENTINEL = "..."


def require_positive_int(value: object, name: str) -> None:
    """Validate that an option value is a positive integer.

    Args:
        value: The value passed by the caller.
        name: The option or parameter name used in the error message.

    Raises:
        ValueError: If ``value`` is not an ``int`` (a ``bool`` is rejected)
            or is not positive.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def require_positive_int_dpi(value: object, name: str) -> None:
    """Validate a resolution option.

    Args:
        value: The resolution passed by the caller.
        name: The option name used in the error message.

    Raises:
        ValueError: If ``value`` is not an ``int`` (a ``bool`` is not one here)
            or is not positive.
    """
    require_positive_int(value, name)


@dataclass(frozen=True)
class ExtractionOptions:
    """Options governing PDF extraction behavior, caching, and OCR fallback."""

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
    """Result of extracting a single page, supporting 2-tuple unpacking."""

    page_number: int
    text: str
    warnings: frozenset[WarningKind] = frozenset()
    is_corrupted: bool = False
    has_meaningful_text: bool = True
    has_readable_words: bool = True
    provenance: str = "native"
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
            )
        if isinstance(other, tuple) and len(other) == 2:
            return (self.page_number, self.text) == other
        return False


__all__ = [
    "BlockType",
    "ExtractionOptions",
    "PageResult",
    "ProgressCallback",
    "ProgressPhase",
    "WarningKind",
]
