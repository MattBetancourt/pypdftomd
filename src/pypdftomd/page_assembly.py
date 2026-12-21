"""Render an analyzed page's owned terminal regions to Markdown."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Any

from pypdftomd.links import (
    join_inline,
    join_wrapped_inlines,
    render_inline,
    strip_inline,
    word_inline,
)
from pypdftomd.markers import (
    CHART_GRID_TABLE_WARNING,
    TABLE_DETECTION_FAILED_WARNING,
    TYPE3_FONT_WARNING,
    UNALIGNED_TABLE_WARNING,
    UNMAPPED_GLYPH_WARNING,
    neutralize_marker_lookalikes,
)
from pypdftomd.page_model import (
    FlowAtomic,
    InlineText,
    PageAnalysis,
    RegionResult,
)
from pypdftomd.paragraphs import (
    flow_joinable,
    join_wrapped_lines,
    paragraph_lines,
)
from pypdftomd.quality import (
    has_meaningful_text,
    has_readable_words,
    is_broadly_unmapped,
    is_text_corrupted,
    routing_text,
)
from pypdftomd.reading_order import terminal_results
from pypdftomd.rendering import (
    persist_page_image,
    persist_vector_figure,
    render_page_pixmap,
    write_ocr_page_visual_fallback,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.table_format import (
    is_table_empty,
    render_table_grid,
    source_qualified_name,
    to_markdown_table,
)
from pypdftomd.types import PageResult
from pypdftomd.visual_lines import (
    VisualBypass,
    VisualRule,
    build_visual_layout,
    eligible_prose,
    pieces_inline,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    import pymupdf

    from pypdftomd.flow_headings import FlowHeadings
    from pypdftomd.page_model import (
        DocumentFontStats,
        FlowLayout,
        ImageBlock,
        PageGeometry,
        TableGrid,
        VectorFigureBlock,
        Word,
    )
    from pypdftomd.paragraphs import ParagraphLine
    from pypdftomd.types import WarningKind
    from pypdftomd.visual_lines import VisualLayout

logger = logging.getLogger(__name__)

_DOT_LEADER_RE = re.compile(r"(?:\.{3,}|·{3,}|…)")
_CURRENCY_SYMBOL_RE = re.compile(r"^(?:[$€£¥]|US\$)$")
_FORMATTED_NUMERIC_RE = re.compile(
    r"^(?:"
    r"(?:[$€£¥]|US\$)\s*\(?[-+]?\d[\d,]*(?:\.\d+)?\)?%?"
    r"|\((?:[$€£¥]|US\$)\s*\d[\d,]*(?:\.\d+)?\)%?"
    r"|\(\d{1,3}(?:,\d{3})+(?:\.\d+)?%?\)"
    r"|\(\d+\.\d+%?\)"
    r"|\(\d{2,3}%?\)"
    r"|[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?"
    r"|[-+]?\d+\.\d+%?"
    r"|[-+]?\d+(?:\.\d+)?%"
    r"|[-+]\d[\d,]*"
    r")$"
)
_PLAIN_INT_RE = re.compile(r"^\d[\d,]*$")
_NUMERIC_PLACEHOLDER_RE = re.compile(r"^(?:-|—|–|n/a|nil)$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class _RowToken:
    """One horizontal token on a row, merging standalone currency symbols with values."""

    x0: float
    x1: float
    text: str
    is_numeric: bool
    is_formatted: bool
    is_placeholder: bool


@dataclass(frozen=True, slots=True)
class _LeafRowSummary:
    """Compact row geometry and classification for unaligned-table detection."""

    cy: float
    height: float
    is_pure_numeric: bool
    is_strong_numeric: bool
    is_short_alpha_label: bool


def _word_text(word: Word) -> str:
    return word.staged_text if word.staged_text is not None else word.text


def _classify_row_tokens(words: Sequence[Word]) -> list[_RowToken]:
    """Group row words into numeric/label tokens, merging standalone currency symbols."""
    tokens: list[_RowToken] = []
    i = 0
    n = len(words)
    while i < n:
        word = words[i]
        text = _word_text(word).strip()
        if not text:
            i += 1
            continue
        if _CURRENCY_SYMBOL_RE.match(text) and i + 1 < n:
            nxt = words[i + 1]
            nxt_text = _word_text(nxt).strip()
            if _FORMATTED_NUMERIC_RE.match(nxt_text) or _PLAIN_INT_RE.match(nxt_text):
                tokens.append(
                    _RowToken(
                        x0=word.bbox[0],
                        x1=nxt.bbox[2],
                        text=f"{text}{nxt_text}",
                        is_numeric=True,
                        is_formatted=True,
                        is_placeholder=False,
                    )
                )
                i += 2
                continue
        is_formatted = bool(_FORMATTED_NUMERIC_RE.match(text))
        is_plain_int = not is_formatted and bool(_PLAIN_INT_RE.match(text))
        is_placeholder = (
            not is_formatted
            and not is_plain_int
            and bool(_NUMERIC_PLACEHOLDER_RE.match(text))
        )
        tokens.append(
            _RowToken(
                x0=word.bbox[0],
                x1=word.bbox[2],
                text=text,
                is_numeric=is_formatted or is_plain_int,
                is_formatted=is_formatted,
                is_placeholder=is_placeholder,
            )
        )
        i += 1
    return tokens


def _has_abstained_numeric_table(
    leaves: Sequence[RegionResult], adapter: _TextAdapter
) -> bool:
    """Detect an abstained ruled or aligned region with repeated numeric-tabular rows."""
    for result in leaves:
        if (
            result.table is not None
            or result.abstention is None
            or result.region.kind not in ("ruled_frame", "aligned_block")
            or len(result.text_rows) < 4
        ):
            continue
        numeric_tabular_rows = 0
        strong_numeric_rows = 0
        dot_leader_rows = 0
        for row in result.text_rows:
            words = adapter.row_words(row)
            if not words:
                continue
            row_text = " ".join(_word_text(w) for w in words)
            if _DOT_LEADER_RE.search(row_text):
                dot_leader_rows += 1
                continue
            tokens = _classify_row_tokens(words)
            if len(tokens) < 2:
                continue
            font_size = max(6.0, max(w.size for w in words))
            gap_threshold = max(12.0, 1.2 * font_size)
            first_gap_idx: int | None = None
            for idx in range(1, len(tokens)):
                if tokens[idx].x0 - tokens[idx - 1].x1 >= gap_threshold:
                    first_gap_idx = idx
                    break
            if first_gap_idx is None:
                continue
            leading_text = " ".join(t.text for t in tokens[:first_gap_idx])
            lead_alpha = sum(1 for ch in leading_text if ch.isalpha())
            lead_digit = sum(1 for ch in leading_text if ch.isdigit())
            if lead_alpha < 2 or lead_alpha <= lead_digit:
                continue
            trailing = tokens[first_gap_idx:]
            trailing_numeric = [t for t in trailing if t.is_numeric]
            if not trailing_numeric:
                continue
            non_placeholder_trailing = [t for t in trailing if not t.is_placeholder]
            if not non_placeholder_trailing:
                continue
            if len(trailing_numeric) / len(non_placeholder_trailing) < 0.75:
                continue
            numeric_tabular_rows += 1
            if len(trailing_numeric) >= 2 or any(
                t.is_formatted for t in trailing_numeric
            ):
                strong_numeric_rows += 1
        if (
            dot_leader_rows < 2
            and numeric_tabular_rows >= 4
            and strong_numeric_rows >= 2
        ):
            return True
    return False


def _summarize_flow_leaf(
    result: RegionResult, adapter: _TextAdapter
) -> tuple[list[_LeafRowSummary], int]:
    """Summarize each non-empty row of a non-table flow leaf."""
    summaries: list[_LeafRowSummary] = []
    dot_leader_rows = 0
    for row in result.text_rows:
        words = adapter.row_words(row)
        if not words:
            continue
        row_text = " ".join(_word_text(w) for w in words).strip()
        if not row_text:
            continue
        if _DOT_LEADER_RE.search(row_text):
            dot_leader_rows += 1
            continue
        y0 = min(w.bbox[1] for w in words)
        y1 = max(w.bbox[3] for w in words)
        cy = (y0 + y1) / 2.0
        height = max(1.0, y1 - y0)
        tokens = _classify_row_tokens(words)
        if not tokens:
            continue
        numeric_tokens = [t for t in tokens if t.is_numeric]
        is_pure_numeric = bool(numeric_tokens) and all(
            t.is_numeric or t.is_placeholder or _CURRENCY_SYMBOL_RE.match(t.text)
            for t in tokens
        )
        is_strong_numeric = is_pure_numeric and (
            len(numeric_tokens) >= 2 or any(t.is_formatted for t in numeric_tokens)
        )
        alpha_chars = sum(1 for ch in row_text if ch.isalpha())
        digit_chars = sum(1 for ch in row_text if ch.isdigit())
        is_short_alpha_label = (
            not is_pure_numeric
            and alpha_chars >= 2
            and alpha_chars > digit_chars
            and len(row_text) <= 80
            and len(words) <= 12
        )
        summaries.append(
            _LeafRowSummary(
                cy=cy,
                height=height,
                is_pure_numeric=is_pure_numeric,
                is_strong_numeric=is_strong_numeric,
                is_short_alpha_label=is_short_alpha_label,
            )
        )
    return summaries, dot_leader_rows


def _has_split_label_value_columns(
    leaves: Sequence[RegionResult], adapter: _TextAdapter
) -> bool:
    """Detect two side-by-side baseline-aligned flow leaves splitting labels and values."""
    label_leaves: list[tuple[int, RegionResult, list[_LeafRowSummary]]] = []
    value_leaves: list[tuple[int, RegionResult, list[_LeafRowSummary]]] = []
    for idx, result in enumerate(leaves):
        if (
            result.table is not None
            or result.interpretation not in ("prose", "row_text")
            or len(result.text_rows) < 4
        ):
            continue
        summaries, dot_leader_rows = _summarize_flow_leaf(result, adapter)
        if dot_leader_rows >= 2 or len(summaries) < 4:
            continue
        pure_numeric_count = sum(1 for s in summaries if s.is_pure_numeric)
        strong_numeric_count = sum(1 for s in summaries if s.is_strong_numeric)
        short_alpha_count = sum(1 for s in summaries if s.is_short_alpha_label)
        if (
            pure_numeric_count >= 4
            and pure_numeric_count / len(summaries) >= 0.60
            and strong_numeric_count >= 2
        ):
            value_leaves.append((idx, result, summaries))
        elif short_alpha_count >= 4 and short_alpha_count / len(summaries) >= 0.65:
            label_leaves.append((idx, result, summaries))

    for l_idx, l_res, l_rows in label_leaves:
        lx0, _, lx1, _ = l_res.region.bbox
        alpha_rows = sorted(
            (r for r in l_rows if r.is_short_alpha_label), key=lambda r: r.cy
        )
        for v_idx, v_res, v_rows in value_leaves:
            if l_idx == v_idx:
                continue
            vx0, _, vx1, _ = v_res.region.bbox
            # Require horizontally separated side-by-side columns.
            if min(lx1, vx1) - max(lx0, vx0) > 4.0:
                continue
            num_rows = sorted(
                (r for r in v_rows if r.is_pure_numeric), key=lambda r: r.cy
            )
            matched_pairs = 0
            matched_strong = 0
            li = 0
            vi = 0
            while li < len(alpha_rows) and vi < len(num_rows):
                lr = alpha_rows[li]
                vr = num_rows[vi]
                tol = max(3.5, 0.45 * min(lr.height, vr.height))
                diff = lr.cy - vr.cy
                if abs(diff) <= tol:
                    matched_pairs += 1
                    if vr.is_strong_numeric:
                        matched_strong += 1
                    li += 1
                    vi += 1
                elif diff < 0:
                    li += 1
                else:
                    vi += 1
            if matched_pairs >= 4 and matched_strong >= 2:
                return True
    return False


def _has_unaligned_numeric_table(analysis: PageAnalysis) -> bool:
    """Return whether the page has an abstained numeric table or split label/value columns."""
    leaves = terminal_results(analysis.results)
    if not leaves:
        return False
    adapter = _TextAdapter.from_analysis(analysis)
    return _has_abstained_numeric_table(
        leaves, adapter
    ) or _has_split_label_value_columns(leaves, adapter)


@dataclass(frozen=True, slots=True)
class PageImageContext:
    """Live rendering dependencies, kept outside the worker analysis value."""

    document: pymupdf.Document
    page: pymupdf.Page
    pdf_path: Path
    images_output: Path
    output_file: Path | None = None
    emit_unmapped_fallback: bool = True


class _ImageReference(str):
    """An embedded image link emitted by the renderer, distinct from drawn text."""


@dataclass(slots=True)
class _TextAdapter:
    words: dict[int, Word]

    @classmethod
    def from_analysis(cls, analysis: PageAnalysis) -> _TextAdapter:
        return cls({word.id: word for word in analysis.text.words})

    def row_words(self, row: Sequence[int]) -> tuple[Word, ...]:
        return tuple(
            sorted((self.words[i] for i in row), key=lambda w: (w.bbox[0], w.id))
        )


def _image_for_result(
    result: RegionResult, geometry: PageGeometry
) -> ImageBlock | None:
    # Stage 3 assigns each raster figure the original image occurrence index,
    # and ownership retains it. Equal boxes must not collapse placements.
    if "vector_figure" in result.region.evidence:
        return None
    index = result.region.id
    if 0 <= index < len(geometry.images):
        image = geometry.images[index]
        if image.bbox == result.region.bbox:
            return image
    return None


def _vector_figure_for_result(
    result: RegionResult, geometry: PageGeometry
) -> VectorFigureBlock | None:
    if "vector_figure" not in result.region.evidence:
        return None
    index = result.region.id - len(geometry.images)
    if 0 <= index < len(geometry.vector_figures):
        figure = geometry.vector_figures[index]
        if figure.bbox == result.region.bbox:
            return figure
    return None


def _render_unmapped_page_fallback(
    page: pymupdf.Page,
    pdf_path: Path,
    page_number: int,
    images_output: Path,
    output_file: Path | None = None,
) -> str | None:
    """Render and persist one 150-DPI visual fallback PNG for an unmapped-glyph page."""
    try:
        pixmap = render_page_pixmap(page, dpi=150)
        return write_ocr_page_visual_fallback(
            pixmap,
            page_number,
            images_output,
            output_file,
            fallback_stem=source_qualified_name(
                pdf_path, f"page_{page_number:03d}_unmapped_fallback.png"
            ).removesuffix(".png"),
        )
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: failed to render unmapped-glyph fallback for page {page_number}: {exc}",
        )
        return None


def _visual_fallback(context: PageImageContext, page_number: int) -> str | None:
    if not context.emit_unmapped_fallback:
        return None
    return _render_unmapped_page_fallback(
        context.page,
        context.pdf_path,
        page_number,
        context.images_output,
        context.output_file,
    )


def render_unmapped_fallbacks(
    pdf_path: Path,
    page_numbers: Sequence[int],
    images_output: Path,
    output_file: Path | None = None,
) -> dict[int, str]:
    """Render and persist 150-DPI visual fallback PNGs for unmapped-glyph pages.

    Opens the PDF once and returns a mapping of 1-indexed page numbers to their
    Markdown image links. Document-open or per-page render failures emit a
    warning and omit only the failed page(s).
    """
    if not page_numbers:
        return {}
    links: dict[int, str] = {}
    try:
        import pymupdf as fitz

        with fitz.open(str(pdf_path)) as document:
            for page_number in page_numbers:
                try:
                    if page_number < 1:
                        raise IndexError(f"Page number must be >= 1, got {page_number}")
                    page = document[page_number - 1]
                except Exception as exc:
                    emit_warning(
                        logger,
                        "Warning: failed to render unmapped-glyph fallback for "
                        f"page {page_number}: {exc}",
                    )
                    continue
                reference = _render_unmapped_page_fallback(
                    page,
                    pdf_path,
                    page_number,
                    images_output,
                    output_file,
                )
                if reference:
                    links[page_number] = reference
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: failed to render unmapped-glyph fallback for {pdf_path}: {exc}",
        )
    return links


def render_unmapped_fallback(
    pdf_path: Path,
    page_number: int,
    images_output: Path,
    output_file: Path | None = None,
) -> str | None:
    """Render and persist a 150-DPI visual fallback PNG for one unmapped-glyph page.

    Returns the Markdown image link on success, or ``None`` after emitting a
    warning if the document cannot be opened or the page cannot be rendered.
    """
    return render_unmapped_fallbacks(
        pdf_path, (page_number,), images_output, output_file
    ).get(page_number)


def render_page(
    analysis: PageAnalysis,
    font_stats: DocumentFontStats,
    *,
    fast: bool,
    image_context: PageImageContext | None = None,
    diagnostics: dict[str, Any] | None = None,
    tables: list[TableGrid] | None = None,
) -> PageResult:
    """Render the staged flow layout, retaining only each result's owned word IDs.

    Image metadata and persistence failures warn and leave other page content
    available. Without an image context rendering performs no writes. A page
    without a staged layout warns and renders terminal leaves.
    ``tables``, when given, receives each table rendered inline, in output
    order; tables whose cells are all blank are neither rendered nor recorded.
    """
    if analysis.flow is None:
        emit_warning(
            logger,
            "Warning: staged flow layout missing on page "
            f"{analysis.geometry.page_number}; rendering terminal leaves",
        )
    return _render_flow_page(
        analysis,
        analysis.flow,
        font_stats,
        fast=fast,
        image_context=image_context,
        diagnostics=diagnostics,
        tables=tables,
    )


def _render_table(
    table: TableGrid,
    chunks: list[str],
    text_chunks: list[str],
    warnings: set[WarningKind],
    tables: list[TableGrid] | None,
) -> None:
    """Render one accepted table inline and record it for the table API.

    The single emission point, so the inline pipe tables and the API/CSV
    tables share one source and one empty-table filter.
    """
    rows = [list(row) for row in table.rows]
    if is_table_empty(rows):
        return
    table_text = to_markdown_table(rows, has_header=True).strip()
    chunks.append(render_table_grid(table).strip())
    text_chunks.append(table_text)
    if table.chart_marks:
        chunks.append(CHART_GRID_TABLE_WARNING)
        warnings.add("chart_grid_table")
    if tables is not None:
        tables.append(table)


def _trailing_token(parts: list[str]) -> str:
    chunks: list[str] = []
    for piece in reversed(parts):
        idx = len(piece) - 1
        while idx >= 0 and not piece[idx].isspace():
            idx -= 1
        if idx >= 0:
            chunks.append(piece[idx + 1 :])
            break
        chunks.append(piece)
    chunks.reverse()
    return "".join(chunks)


def _join_wrapped_paragraph(lines: list[str]) -> str:
    parts: list[str] = [lines[0]]
    for following in lines[1:]:
        while parts:
            stripped = parts[-1].rstrip()
            if stripped:
                parts[-1] = stripped
                break
            parts.pop()
        tail = following.strip()
        if parts and parts[-1].endswith("-"):
            suffix = _trailing_token(parts)
            if join_wrapped_lines(suffix, tail) == suffix[:-1] + tail:
                if len(parts[-1]) == 1:
                    parts.pop()
                else:
                    parts[-1] = parts[-1][:-1]
                if tail:
                    parts.append(tail)
                continue
        parts.append(" ")
        if tail:
            parts.append(tail)
    return "".join(parts)


def _render_flow_page(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    font_stats: DocumentFontStats,
    *,
    fast: bool,
    image_context: PageImageContext | None,
    diagnostics: dict[str, Any] | None,
    tables: list[TableGrid] | None = None,
) -> PageResult:
    """Render the staged flow leaves; barriers flush paragraph state."""
    geometry = analysis.geometry
    adapter = _TextAdapter.from_analysis(analysis)
    leaves = terminal_results(analysis.results)
    visual, headings, lines, reasons = _flow_evidence(
        analysis, flow, font_stats, geometry, fast=fast
    )
    plain = bool(reasons)
    image_info = _flow_image_info(geometry, image_context)
    vector_indices = count()
    chunks: list[str] = []
    text_chunks: list[str] = []
    warnings: set[WarningKind] = set()
    required, required_atomics = _required_members(leaves, flow)
    emitted: set[tuple[int, int]] = set()
    recovered: set[tuple[int, int]] = set()
    atomic_emitted: set[int] = set()
    absorbed: set[tuple[int, int]] = set()
    caption_anchors = (
        {
            unit.keys[0]: unit
            for unit in headings.captions
            if len(unit.keys[0]) == 2 and unit.members <= required
        }
        if headings is not None
        else {}
    )
    if headings is not None:
        for covered in headings.members.values():
            absorbed.update(covered)
        for unit in caption_anchors.values():
            absorbed.update(unit.members)

    def _append(
        text: str,
        members: set[tuple[int, int]],
        inline: InlineText | None = None,
        prefix: str = "",
    ) -> None:
        if text.strip():
            chunks.append(
                neutralize_marker_lookalikes(
                    prefix + render_inline(inline).strip()
                    if inline is not None and prefix + inline.text == text
                    else text.strip()
                )
            )
            text_chunks.append(text.strip())
            emitted.update(members)

    for leaf_no, leaf in enumerate(visual.leaves if visual is not None else ()):
        paragraph: list[str] = []
        paragraph_inlines: list[InlineText] = []
        pending: set[tuple[int, int]] = set()
        bounds: list[ParagraphLine] = []

        def _flush() -> None:
            if paragraph:
                has_links = any(item.linked for item in paragraph_inlines)
                if fast:
                    _append(
                        " ".join(paragraph),
                        pending,
                        join_inline(paragraph_inlines, " ") if has_links else None,
                    )
                else:
                    joined_text = _join_wrapped_paragraph(paragraph)
                    combined = (
                        join_wrapped_inlines(paragraph_inlines, join_wrapped_lines)
                        if has_links
                        else None
                    )
                    _append(joined_text, pending, combined)
                paragraph.clear()
                paragraph_inlines.clear()
                pending.clear()
                bounds.clear()

        for position, entry in enumerate(leaf.entries):
            if isinstance(entry, VisualRule):
                _flush()
                continue
            if isinstance(entry, FlowAtomic):
                _flush()
                occurrence = entry.occurrence
                if occurrence in atomic_emitted or not 0 <= occurrence < len(leaves):
                    continue
                owned = {member for member in required if member[0] == occurrence}
                if owned & emitted:
                    continue
                _render_flow_atomic(
                    leaves,
                    occurrence,
                    geometry,
                    adapter,
                    image_context,
                    image_info,
                    vector_indices,
                    leaf_no,
                    position,
                    headings,
                    chunks,
                    text_chunks,
                    warnings,
                    tables,
                )
                emitted.update(owned)
                atomic_emitted.add(occurrence)
                continue
            members = {
                (piece.occurrence, piece.word_id) for piece in entry.pieces
            } & required
            available = members - emitted - pending
            if not available:
                continue
            key = (leaf_no, position)
            if key in caption_anchors:
                _flush()
                unit = caption_anchors[key]
                if not unit.members & emitted:
                    _append(unit.text, set(unit.members), unit.inline)
                    continue
                # Partial ownership falls back to the ordinary per-piece path;
                # never suppress un-emitted followers of a rejected unit.
                absorbed.difference_update(unit.members)
            if isinstance(entry, VisualBypass):
                _flush()
                _append(
                    " ".join(
                        piece.text
                        for piece in entry.pieces
                        if (piece.occurrence, piece.word_id) in available
                    ),
                    available,
                    join_inline(
                        (
                            word_inline(
                                adapter.words[piece.word_id],
                                staged=True,
                                char_ids=piece.char_ids,
                            )
                            for piece in entry.pieces
                            if (piece.occurrence, piece.word_id) in available
                        ),
                        " ",
                    ),
                )
                continue
            if headings is not None and key in headings.tiers:
                _flush()
                covered = set(headings.members.get(key, frozenset(members))) & required
                if not covered & emitted:
                    tier = headings.tiers[key]
                    _append(
                        f"{'#' * (tier + 1)} {headings.texts.get(key, entry.text)}",
                        covered,
                        headings.inlines.get(
                            key, pieces_inline(entry.pieces, adapter.words)
                        ),
                        prefix="#" * (tier + 1) + " ",
                    )
                    continue
                # Partial ownership falls back to the ordinary per-piece path;
                # never suppress un-emitted followers of a rejected heading.
                absorbed.difference_update(covered)
            # A preceding number or following wrapped line is emitted only by
            # its owning heading; coverage is credited when that heading emits.
            available -= absorbed
            if not available:
                continue
            text = (
                entry.text
                if available == members
                else " ".join(
                    piece.text
                    for piece in entry.pieces
                    if (piece.occurrence, piece.word_id) in available
                )
            )
            inline = join_inline(
                join_inline(
                    (
                        InlineText(((piece.display_separator, None),)),
                        word_inline(
                            adapter.words[piece.word_id],
                            staged=True,
                            char_ids=piece.char_ids,
                        ),
                    )
                )
                for piece in entry.pieces
                if (piece.occurrence, piece.word_id) in available
            )
            if available != members:
                inline = join_inline(
                    (
                        word_inline(
                            adapter.words[piece.word_id],
                            staged=True,
                            char_ids=piece.char_ids,
                        )
                        for piece in entry.pieces
                        if (piece.occurrence, piece.word_id) in available
                    ),
                    " ",
                )
            if plain or available != members:
                _flush()
                _append(text, available, inline)
                continue
            line = lines.get(key)
            if line is None:
                _flush()
                reasons.append("missing_line_evidence")
                _append(text, available, inline)
                continue
            if paragraph and not flow_joinable(bounds[-1], line):
                _flush()
            paragraph.append(text)
            paragraph_inlines.append(inline)
            pending.update(available)
            bounds.append(line)
        _flush()
    source_order = sorted(
        range(len(leaves)),
        key=lambda i: (
            analysis.occurrences[i].source_index
            if len(analysis.occurrences) == len(leaves)
            else i
        ),
    )
    for occurrence in source_order:
        owned = {member for member in required if member[0] == occurrence}
        missing = owned - emitted
        if (
            occurrence in required_atomics
            and occurrence not in atomic_emitted
            and not owned & emitted
        ):
            _render_flow_atomic(
                leaves,
                occurrence,
                geometry,
                adapter,
                image_context,
                image_info,
                vector_indices,
                -1,
                -1,
                None,
                chunks,
                text_chunks,
                warnings,
                tables,
            )
            emitted.update(owned)
            recovered.update(missing)
            atomic_emitted.add(occurrence)
        elif missing:
            ids = sorted(word_id for _, word_id in missing if word_id in adapter.words)
            remaining = {(occurrence, word_id) for word_id in ids}
            _append(
                " ".join(
                    str(
                        adapter.words[i].staged_text
                        if adapter.words[i].staged_text is not None
                        else adapter.words[i].text
                    )
                    for i in ids
                ),
                remaining,
                join_inline(
                    (word_inline(adapter.words[i], staged=True) for i in ids), " "
                ),
            )
            recovered.update(remaining)
        if occurrence in required_atomics and owned <= emitted:
            atomic_emitted.add(occurrence)
    if diagnostics is not None:
        diagnostics.update(
            visual_layout=visual,
            headings=headings,
            required_members=frozenset(required),
            emitted_members=frozenset(emitted),
            recovered_members=frozenset(recovered),
            required_atomics=frozenset(required_atomics),
            emitted_atomics=frozenset(atomic_emitted),
            fallback_reasons=tuple(reasons),
            row_bypasses=headings.row_bypasses if headings else (),
        )
    return _finish_flow_page(
        analysis, geometry, chunks, text_chunks, warnings, image_context
    )


def _flow_evidence(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    font_stats: DocumentFontStats,
    geometry: PageGeometry,
    *,
    fast: bool,
) -> tuple[
    VisualLayout | None,
    FlowHeadings | None,
    dict[tuple[int, int], ParagraphLine],
    list[str],
]:
    """Build the visual, heading and line evidence and the fallback reasons."""
    reasons: list[str] = []
    visual: VisualLayout | None = None
    try:
        visual = build_visual_layout(analysis, flow)
    except Exception:
        logger.debug(
            "Staged visual evidence failed on page %d",
            geometry.page_number,
            exc_info=True,
        )
        reasons.append("visual_evidence_failure")
    if flow is None:
        reasons.append("missing_flow")
    if analysis.failed:
        reasons.append("degraded_analysis")
    headings = None
    lines: dict[tuple[int, int], ParagraphLine] = {}
    if visual is not None and not reasons:
        if not fast:
            headings = _staged_headings(analysis, flow, font_stats, visual)
            if headings is None:
                reasons.append("classifier_failure")
        if not reasons:
            resolved_lines = _staged_lines(analysis, flow, headings, visual)
            if resolved_lines is None:
                headings = None
                reasons.append("paragraph_evidence_failure")
            else:
                lines = resolved_lines
    return visual, headings, lines, reasons


def _required_members(
    leaves: Sequence[RegionResult], flow: FlowLayout | None
) -> tuple[set[tuple[int, int]], set[int]]:
    """Collect the word members and the atomic occurrences that must be emitted."""
    required = {
        (occurrence, word_id)
        for occurrence, result in enumerate(leaves)
        for row in (result.table.cell_word_ids if result.table is not None else ())
        for cell in row
        for word_id in cell
    }
    required.update(
        (occurrence, word_id)
        for occurrence, result in enumerate(leaves)
        if result.table is None
        for row in result.text_rows
        for word_id in row
    )
    projected = flow.projected_row_text if flow is not None else frozenset()
    required_atomics = {
        i
        for i, result in enumerate(leaves)
        if not eligible_prose(result) and i not in projected
    }
    return required, required_atomics


def _text_layer_routing_text(geometry: PageGeometry) -> str:
    """Return the page's text-layer lines as the text that OCR routing scores.

    The routing signals read the glyphs the page draws, not the rendered
    Markdown, so heading prefixes, table syntax and line-end trimming cannot
    move them.
    """
    line_of_span = {span.id: span.line_id for span in geometry.spans}
    lines: dict[int, list[str]] = {}
    for char in geometry.chars:
        lines.setdefault(line_of_span[char.span_id], []).append(char.text)
    return routing_text("".join(parts) for parts in lines.values())


def _finish_flow_page(
    analysis: PageAnalysis,
    geometry: PageGeometry,
    chunks: list[str],
    text_chunks: list[str],
    warnings: set[WarningKind],
    image_context: PageImageContext | None,
) -> PageResult:
    """Add the page-level warnings and the glyph fallback, then build the PageResult."""
    substantive = "\n\n".join(text_chunks)
    layer_text = _text_layer_routing_text(geometry)
    prefixes: list[str] = []
    if analysis.failed:
        prefixes.append(
            TABLE_DETECTION_FAILED_WARNING.format(page_number=geometry.page_number)
        )
        warnings.add("table_detection_failed")
    elif _has_unaligned_numeric_table(analysis):
        prefixes.append(UNALIGNED_TABLE_WARNING)
        warnings.add("unaligned_table")
    if geometry.type3_unsafe:
        prefixes.append(TYPE3_FONT_WARNING)
        warnings.add("type3")
    if geometry.unresolved_glyph_blocks:
        prefixes.append(
            UNMAPPED_GLYPH_WARNING.format(count=geometry.unresolved_glyph_blocks)
        )
        warnings.add("unmapped_glyphs")
        if image_context is not None and image_context.emit_unmapped_fallback:
            reference = _visual_fallback(image_context, geometry.page_number)
            if reference:
                chunks.append(_ImageReference(reference))
    return PageResult(
        page_number=geometry.page_number,
        text="\n\n".join(chunk for chunk in (*prefixes, *chunks) if chunk).strip(),
        warnings=frozenset(warnings),
        is_corrupted=is_text_corrupted(layer_text),
        has_meaningful_text=has_meaningful_text(substantive),
        has_readable_words=has_readable_words(layer_text),
        provenance="embedded",
        has_severe_unmapped_glyphs=(
            bool(geometry.unresolved_glyph_blocks) and is_broadly_unmapped(layer_text)
        ),
        _image_references=(
            tuple(str(chunk) for chunk in chunks if isinstance(chunk, _ImageReference))
            if image_context is not None
            else ()
        ),
    )


def _staged_headings(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    font_stats: DocumentFontStats,
    visual: VisualLayout | None = None,
) -> FlowHeadings | None:
    from pypdftomd.flow_headings import classify_flow_headings

    try:
        return classify_flow_headings(analysis, flow, font_stats, visual=visual)
    except Exception:
        # Fail-graceful: the page keeps every word as plain staged prose.
        logger.debug(
            "Staged heading classification failed on page %d",
            analysis.geometry.page_number,
            exc_info=True,
        )
        return None


def _staged_lines(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    headings: FlowHeadings | None,
    visual: VisualLayout | None = None,
) -> dict[tuple[int, int], ParagraphLine] | None:
    if headings is not None:
        return headings.lines
    try:
        return paragraph_lines(analysis, flow, visual=visual)
    except Exception:
        # Fail-graceful: joins fall back to word-only paragraph evidence.
        logger.debug(
            "Staged paragraph evidence failed on page %d",
            analysis.geometry.page_number,
            exc_info=True,
        )
        return None


def _flow_image_info(
    geometry: PageGeometry, image_context: PageImageContext | None
) -> Callable[[], list[dict[str, Any]]]:
    """Return a per-page memo of ``page.get_image_info(xrefs=True)``.

    The metadata is read on the first call, which only the image fallback makes
    (raw image bytes missing or unwritable), and at most once per page. A failed
    read warns once and is remembered as an empty list.
    """
    memo: list[list[dict[str, Any]]] = []

    def _read() -> list[dict[str, Any]]:
        if memo:
            return memo[0]
        info: list[dict[str, Any]] = []
        if image_context is not None and geometry.images:
            try:
                info = list(image_context.page.get_image_info(xrefs=True))
            except Exception as exc:
                emit_warning(
                    logger,
                    f"Warning: image metadata failed on page {geometry.page_number}: {exc}",
                )
        memo.append(info)
        return info

    return _read


def _render_flow_atomic(
    leaves: Sequence[RegionResult],
    occurrence: int,
    geometry: PageGeometry,
    adapter: _TextAdapter,
    image_context: PageImageContext | None,
    image_info: Callable[[], list[dict[str, Any]]],
    vector_indices: Iterator[int],
    leaf_no: int,
    position: int,
    headings: FlowHeadings | None,
    chunks: list[str],
    text_chunks: list[str],
    warnings: set[WarningKind],
    tables: list[TableGrid] | None = None,
) -> None:
    if occurrence < 0 or occurrence >= len(leaves):
        return
    result = leaves[occurrence]
    if result.interpretation == "image":
        if image_context is None:
            return
        image = _image_for_result(result, geometry)
        if image is not None:
            try:
                reference = persist_page_image(
                    image_context.document,
                    image_context.page,
                    geometry.page_number,
                    image.block_no,
                    image.bbox,
                    image_context.images_output,
                    image_info,
                    raw_image_bytes=image.data,
                    raw_image_ext=image.ext,
                    output_file=image_context.output_file,
                    pdf_path=image_context.pdf_path,
                )
                if reference:
                    chunks.append(_ImageReference(reference))
            except Exception as exc:
                emit_warning(
                    logger,
                    f"Warning: image extraction failed on page {geometry.page_number}: {exc}",
                )
            return
        vector_figure = _vector_figure_for_result(result, geometry)
        if vector_figure is not None:
            # Consume the identity before rendering, so a failed write cannot
            # renumber later figures or make a retry overwrite a different one.
            vector_index = next(vector_indices)
            try:
                reference = persist_vector_figure(
                    image_context.page,
                    geometry.page_number,
                    vector_index,
                    vector_figure.bbox,
                    image_context.images_output,
                    output_file=image_context.output_file,
                    pdf_path=image_context.pdf_path,
                )
                if reference:
                    chunks.append(_ImageReference(reference))
            except Exception as exc:
                emit_warning(
                    logger,
                    f"Warning: vector figure extraction failed on page {geometry.page_number}: {exc}",
                )
        return
    if result.interpretation == "table" and result.table is not None:
        _render_table(result.table, chunks, text_chunks, warnings, tables)
        return
    row_inlines = [
        strip_inline(
            join_inline((word_inline(word) for word in adapter.row_words(row)), " ")
        )
        for row in result.text_rows
    ]
    rows = [value.text for value in row_inlines]

    def _append_rows(values: Sequence[InlineText], prefixes: Sequence[str]) -> None:
        visible = "\n".join(
            prefix + value.text
            for value, prefix in zip(values, prefixes, strict=True)
            if value.text
        )
        if visible:
            chunks.append(
                neutralize_marker_lookalikes(
                    "\n".join(
                        prefix + render_inline(value)
                        for value, prefix in zip(values, prefixes, strict=True)
                        if value.text
                    )
                )
            )
            text_chunks.append(visible)

    if result.interpretation == "row_text" or result.region.kind == "chart":
        if headings is not None and leaf_no >= 0 and position >= 0:
            row_members = {
                (occurrence, word_id) for row in result.text_rows for word_id in row
            }
            caption_anchors = {
                unit.keys[0][2]: unit
                for unit in headings.captions
                if len(unit.keys[0]) == 3
                and unit.keys[0][:2] == (leaf_no, position)
                and unit.members <= row_members
                and all(0 <= key[2] < len(rows) for key in unit.keys)
            }
            caption_rows = {
                key[2] for unit in caption_anchors.values() for key in unit.keys
            }
            runs: list[InlineText] = []
            prefixes: list[str] = []
            for row_no, inline in enumerate(row_inlines):
                if row_no in caption_anchors:
                    _append_rows(runs, prefixes)
                    runs.clear()
                    prefixes.clear()
                    unit = caption_anchors[row_no]
                    chunks.append(
                        neutralize_marker_lookalikes(
                            render_inline(unit.inline)
                            if unit.inline.text == unit.text
                            else unit.text
                        )
                    )
                    text_chunks.append(unit.text)
                elif row_no not in caption_rows and inline.text:
                    tier = headings.row_tiers.get((leaf_no, position, row_no))
                    runs.append(inline)
                    prefixes.append("#" * (tier + 1) + " " if tier is not None else "")
            _append_rows(runs, prefixes)
            return
    _append_rows(row_inlines, [""] * len(row_inlines))
