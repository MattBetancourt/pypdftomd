"""Markdown table formatting, cell sanitization, quality checks, and CSV output."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from typing import TYPE_CHECKING, Any

from pypdftomd.artefacts import make_output_directory, publish_output
from pypdftomd.links import normalize_cell, render_inline
from pypdftomd.stderr_warnings import emit_warning

if TYPE_CHECKING:
    from pathlib import Path

    from pypdftomd.page_model import TableGrid

logger = logging.getLogger(__name__)

_MAX_FILENAME_BYTES = 255
_DUPLICATE_COLUMN_RATIO_MAX = 0.60
_MARKDOWN_CELL_ESCAPES = frozenset("\\|`*_~[]<>&")


def sanitize_cell(text: object) -> str:
    """Sanitize cell text for Markdown table emission.

    Collapse whitespace and escape literal backslashes, table separators,
    and inline Markdown, HTML and entity syntax in a single pass.
    """
    if text is None:
        return ""
    normalized = re.sub(r"[\r\n\t\s]+", " ", str(text)).strip()
    escaped: list[str] = []
    for index, char in enumerate(normalized):
        # Bare URL autolinks otherwise consume later backslash escapes as text.
        autolink_start = (
            char == ":"
            and normalized[max(0, index - 5) : index]
            .lower()
            .endswith(("http", "https", "ftp"))
        ) or (char == "." and normalized[max(0, index - 3) : index].lower() == "www")
        if char in _MARKDOWN_CELL_ESCAPES or autolink_start:
            escaped.append("\\")
        escaped.append(char)
    return "".join(escaped)


def to_markdown_table(
    rows: list[list[Any]],
    *,
    has_header: bool = True,
) -> str:
    """Convert a 2D matrix of cell values into a GitHub Flavored Markdown (GFM) pipe table."""
    if not rows:
        return ""

    sanitized_grid: list[list[str]] = [
        [sanitize_cell(cell) for cell in row] for row in rows
    ]
    return _markdown_grid(sanitized_grid, has_header=has_header)


def render_table_grid(table: TableGrid) -> str:
    """Render typed cell provenance without changing arbitrary-string APIs."""
    if not any(cell.linked for row in table.cell_inlines for cell in row):
        return to_markdown_table([list(row) for row in table.rows])
    rendered = [
        [
            render_inline(normalize_cell(cell), literal=True)
            if cell.linked
            else sanitize_cell(cell.text)
            for cell in row
        ]
        for row in table.cell_inlines
    ]
    return _markdown_grid(rendered, has_header=True)


def _markdown_grid(sanitized_grid: list[list[str]], *, has_header: bool) -> str:

    if not sanitized_grid:
        return ""

    num_cols = max((len(r) for r in sanitized_grid), default=0)
    if num_cols == 0:
        return ""

    for row in sanitized_grid:
        if len(row) < num_cols:
            row.extend([""] * (num_cols - len(row)))

    lines: list[str] = []
    for idx, row in enumerate(sanitized_grid):
        lines.append("| " + " | ".join(row) + " |")
        if idx == 0 and has_header:
            lines.append("| " + " | ".join(["---"] * num_cols) + " |")

    return "\n".join(lines) + "\n"


def is_table_empty(rows: list[list[str | None]]) -> bool:
    """Return True if all cells are None or whitespace-only."""
    return all(cell is None or not str(cell).strip() for row in rows for cell in row)


def _duplicate_grid_signature(rows: list[list[str | None]]) -> list[str]:
    """Return figure-grid duplicate reasons for a cell matrix, if any.

    A heatmap/panel grid repeats near-identical cell text across columns
    (the p9 Figure 4 CSV is 1 row x 5 byte-identical multi-line fields);
    genuine data tables vary across columns and rows. Shared by the
    vector-path reject gate and the advisory quality reporter.
    """
    if len(rows) < 1:
        return []
    max_columns = max((len(row) for row in rows), default=0)
    if max_columns < 2:
        return []
    reality = [[(cell or "").strip() for cell in row] for row in rows]
    pairs = 0
    identical = 0
    for left in range(max_columns):
        for right in range(left + 1, max_columns):
            pairs += 1
            if all(
                (reality[i][left] if left < len(reality[i]) else "")
                == (reality[i][right] if right < len(reality[i]) else "")
                for i in range(len(reality))
            ):
                identical += 1
    if pairs and identical / pairs > _DUPLICATE_COLUMN_RATIO_MAX:
        return ["table columns are mostly duplicated"]
    if len(reality) >= 2:
        first = reality[0]
        if all(row == first for row in reality[1:]):
            return ["table rows are all duplicated"]
    return []


def table_quality_issues(rows: list[list[str | None]]) -> list[str]:
    """Return conservative warnings for table grids that may be unreliable.

    PDF table detection can identify a visual region while failing to assign
    text to the intended columns. This helper reports only high-confidence
    problems and never discards extracted data.

    Single-row matrices are evaluated over all rows (not ``rows[1:]``) so a
    1-row duplicate-field figure grid cannot slip through silently; the
    duplicate-column/row figure-grid signature that
    ``_vector_table_quality`` rejects on the vector path is also
    reported here.
    """
    if not rows:
        return ["table has no rows"]
    if is_table_empty(rows):
        return ["table contains no populated cells"]

    max_columns = max((len(row) for row in rows), default=0)
    if max_columns < 2:
        return []

    data_rows = rows[1:] if len(rows) > 1 else rows
    populated_counts = [
        sum(cell is not None and bool(str(cell).strip()) for cell in row)
        for row in data_rows
    ]
    issues: list[str] = []
    if populated_counts and max(populated_counts) <= 1:
        issues.append("data rows populate at most one column")

    if max_columns >= 8 and populated_counts:
        average_populated = sum(populated_counts) / len(populated_counts)
        if average_populated <= 2:
            issues.append("wide table is sparsely populated")

    if not issues:
        issues.extend(_duplicate_grid_signature(rows))

    return issues


def source_id(pdf_path: Path) -> str:
    """Return the 12-hex id of the resolved ``pdf_path`` used in qualified names."""
    source_path = pdf_path.expanduser().resolve(strict=False)
    return hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:12]


def source_qualified_name(pdf_path: Path | None, suffix: str) -> str:
    """Return ``suffix`` prefixed by a bounded source stem and a path-derived id.

    The id hashes the resolved ``pdf_path``, so the same document always maps to
    the same name and a same-named PDF from another folder maps to a disjoint
    one. Without ``pdf_path`` the bare ``suffix`` is returned. The readable stem
    is shortened so the whole name fits ``_MAX_FILENAME_BYTES``.
    """
    if pdf_path is None:
        return suffix

    return _bounded_source_name(pdf_path, f"{source_id(pdf_path)}_{suffix}")


def source_qualified_stem(pdf_path: Path, extension: str) -> str:
    """Return a byte-bounded report name with a path-derived id and extension."""
    return _bounded_source_name(pdf_path, f"{source_id(pdf_path)}.{extension}")


def _bounded_source_name(pdf_path: Path, suffix: str) -> str:
    """Keep the full suffix and fit the readable stem in the remaining bytes."""
    available_stem_bytes = _MAX_FILENAME_BYTES - len(suffix.encode("utf-8")) - 1
    stem = pdf_path.stem.encode("utf-8")[:available_stem_bytes].decode(
        "utf-8", errors="ignore"
    )
    return f"{stem}_{suffix}"


def _table_filename(pdf_path: Path | None, page_number: int, table_number: int) -> str:
    """Return a deterministic, bounded filename for an extracted table."""
    return source_qualified_name(
        pdf_path, f"page_{page_number:03d}_table_{table_number:03d}.csv"
    )


def write_extracted_tables(
    tables: list[tuple[int, int, list[list[str | None]]]],
    output_dir: Path,
    pdf_path: Path | None = None,
) -> list[Path]:
    """Write non-empty extracted tables to collision-safe UTF-8 CSV files."""
    make_output_directory(output_dir)
    paths: list[Path] = []
    for page_number, table_number, table in tables:
        filename = _table_filename(pdf_path, page_number, table_number)
        output_path = output_dir / filename
        if is_table_empty(table):
            output_path.unlink(missing_ok=True)
            continue

        issues = table_quality_issues(table)
        if issues:
            msg = (
                f"Warning: table page {page_number}, table {table_number} may be "
                f"unreliable ({'; '.join(issues)}); verify it against a rendered page."
            )
            emit_warning(logger, msg)

        with publish_output(output_path) as temporary:
            with temporary.open("w", encoding="utf-8", newline="") as output_file:
                csv.writer(output_file).writerows(table)
        paths.append(output_path)
    return paths


__all__ = [
    "_DUPLICATE_COLUMN_RATIO_MAX",
    "_MAX_FILENAME_BYTES",
    "_duplicate_grid_signature",
    "is_table_empty",
    "_table_filename",
    "sanitize_cell",
    "source_id",
    "source_qualified_name",
    "source_qualified_stem",
    "table_quality_issues",
    "to_markdown_table",
    "write_extracted_tables",
]
