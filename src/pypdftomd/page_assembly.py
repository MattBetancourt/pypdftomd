"""Render an analyzed page's owned terminal regions to Markdown."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Any

from pypdftomd.code_blocks import (
    code_block_groups,
    code_row_groups,
    format_code_block,
    format_code_rows,
    words_all_monospace,
)
from pypdftomd.contents_page import looks_like_toc_entry
from pypdftomd.geometry import BBox, bbox_union
from pypdftomd.glyphs import (
    SUB_CLOSE,
    SUB_OPEN,
    SUP_CLOSE,
    SUP_OPEN,
    render_script_markup,
    replace_last_visible,
    strip_script_markup,
    wrapped_line_break,
    wrapped_line_space,
)
from pypdftomd.line_breaks import (
    NO_LINE_BREAK_EVIDENCE,
    SOFT_HYPHEN,
    LineJoin,
    ends_with_hyphen,
    line_join,
)
from pypdftomd.links import (
    join_inline,
    join_wrapped_inlines,
    render_inline,
    strip_inline,
    word_inline,
)
from pypdftomd.list_items import list_item_starts, list_nesting_level
from pypdftomd.markers import (
    CHART_GRID_TABLE_WARNING,
    HIDDEN_TEXT_WARNING,
    LAYOUT_FALLBACK_WARNING,
    NO_TEXT_LAYER_WARNING,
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
    vote_block_centred,
    word_paragraph_line,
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
from pypdftomd.text_flow import is_contents_page
from pypdftomd.types import PageResult
from pypdftomd.visual_lines import (
    VisualBypass,
    VisualLine,
    VisualRule,
    build_visual_layout,
    eligible_prose,
    pieces_inline,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
    from pathlib import Path

    import pymupdf

    from pypdftomd.flow_headings import CaptionUnit, FlowHeadings
    from pypdftomd.line_breaks import LineBreakEvidence
    from pypdftomd.page_model import (
        DocumentFontStats,
        DrawnPath,
        FlowLayout,
        ImageBlock,
        PageGeometry,
        TableGrid,
        VectorFigureBlock,
        Word,
    )
    from pypdftomd.paragraphs import ParagraphLine
    from pypdftomd.types import WarningKind
    from pypdftomd.visual_lines import VisualLayout, VisualPiece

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


def _join_wrapped_paragraph(lines: list[str], evidence: LineBreakEvidence) -> str:
    parts: list[str] = [lines[0]]
    for following in lines[1:]:
        while parts:
            stripped = parts[-1].rstrip()
            if stripped:
                parts[-1] = stripped
                break
            parts.pop()
        tail = following.strip()
        if (
            parts
            and tail
            and (
                ends_with_hyphen(parts[-1])
                or not (parts[-1].isascii() or tail.isascii())
            )
        ):
            join = line_join(
                _trailing_token(parts) if ends_with_hyphen(parts[-1]) else parts[-1],
                tail,
                evidence,
            )
            if join is LineJoin.DROP_HYPHEN:
                parts[-1] = replace_last_visible(parts[-1], "")
                if not parts[-1]:
                    parts.pop()
            elif join is LineJoin.KEEP_HYPHEN and strip_script_markup(
                parts[-1]
            ).endswith(SOFT_HYPHEN):
                parts[-1] = replace_last_visible(parts[-1], "-")
            elif join is LineJoin.JOIN:
                if sep := wrapped_line_break(parts[-1], tail):
                    parts.append(sep)
            if join is not LineJoin.SPACE:
                parts.append(tail)
                continue
        parts.append(wrapped_line_space(parts[-1], tail) if parts else " ")
        if tail:
            parts.append(tail)
    return "".join(parts)


def _pieces_form_widget_ids(
    geometry: PageGeometry,
    adapter: _TextAdapter,
    pieces: Sequence[VisualPiece],
    allowed: set[tuple[int, int]] | None = None,
) -> frozenset[int]:
    """Return distinct form widget ids referenced by ``pieces``."""
    found: set[int] = set()
    for piece in pieces:
        if allowed is not None and (piece.occurrence, piece.word_id) not in allowed:
            continue
        word = adapter.words[piece.word_id]
        for char_id in word.char_ids:
            if 0 <= char_id < len(geometry.chars):
                span_id = geometry.chars[char_id].span_id
                if 0 <= span_id < len(geometry.spans):
                    wid = geometry.spans[span_id].form_widget_id
                    if wid is not None:
                        found.add(wid)
    return frozenset(found)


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
        body = (
            text[len(prefix) :].strip()
            if prefix and text.startswith(prefix)
            else text.strip()
        )
        if body:
            chunks.append(
                neutralize_marker_lookalikes(
                    prefix + render_inline(inline).strip()
                    if inline is not None and prefix + inline.text == text
                    else prefix + body
                )
            )
            chunk_members[len(chunks) - 1] = set(members)
            text_chunks.append(prefix + body)
            emitted.update(members)

    chunk_members: dict[int, set[tuple[int, int]]] = {}
    has_form_widgets = any(span.form_widget_id is not None for span in geometry.spans)
    flat_code_keys: dict[tuple[int, int], int] = {}
    atomic_code_rows: dict[tuple[int, int], list[tuple[int, list[Word]]]] = {}
    if visual is not None and not plain:
        eligible_code_lines: dict[int, VisualLine | Sequence[Word]] = {}
        flat_pos_to_key: dict[int, tuple[int, int]] = {}
        atomic_candidates: dict[
            tuple[int, int], tuple[list[int], list[list[Word]]]
        ] = {}
        flat_idx = 0
        for leaf_no, leaf in enumerate(visual.leaves):
            for position, entry in enumerate(leaf.entries):
                key = (leaf_no, position)
                if isinstance(entry, VisualLine) and entry.all_monospace:
                    if (
                        key not in caption_anchors
                        and not (headings is not None and key in headings.tiers)
                        and _is_code_safe_text(entry.text)
                    ):
                        entry_members = {
                            (piece.occurrence, piece.word_id) for piece in entry.pieces
                        } & required
                        if (
                            entry_members
                            and not (entry_members & absorbed)
                            and not (entry_members & emitted)
                            and not pieces_inline(entry.pieces, adapter.words).linked
                            and not (
                                has_form_widgets
                                and _pieces_form_widget_ids(
                                    geometry, adapter, entry.pieces
                                )
                            )
                        ):
                            eligible_code_lines[flat_idx] = entry
                            flat_pos_to_key[flat_idx] = key
                    flat_idx += 1
                elif isinstance(entry, FlowAtomic):
                    enrolled_atomic = False
                    occurrence = entry.occurrence
                    if 0 <= occurrence < len(leaves):
                        result = leaves[occurrence]
                        owned = {
                            member for member in required if member[0] == occurrence
                        }
                        if owned and not (owned & absorbed):
                            analysis_rows = _analyze_atomic_code_rows(
                                result,
                                geometry,
                                adapter,
                                leaf_no,
                                position,
                                headings,
                                occurrence=occurrence,
                            )
                            if analysis_rows is not None and len(
                                analysis_rows.eligible
                            ) == len(analysis_rows.rows_words):
                                row_positions: list[int] = []
                                for words in analysis_rows.rows_words:
                                    eligible_code_lines[flat_idx] = words
                                    row_positions.append(flat_idx)
                                    flat_idx += 1
                                atomic_candidates[key] = (
                                    row_positions,
                                    analysis_rows.rows_words,
                                )
                                enrolled_atomic = True
                    if not enrolled_atomic:
                        flat_idx += 1
                else:
                    flat_idx += 1
        while True:
            groups = code_block_groups(eligible_code_lines)
            rejected_positions: list[int] = []
            for key, (row_positions, _) in list(atomic_candidates.items()):
                if not all(fp in groups for fp in row_positions):
                    rejected_positions.extend(row_positions)
                    del atomic_candidates[key]
            if not rejected_positions:
                break
            for fp in rejected_positions:
                eligible_code_lines.pop(fp, None)
        for flat_pos, group_id in groups.items():
            if flat_pos in flat_pos_to_key:
                flat_code_keys[flat_pos_to_key[flat_pos]] = group_id
        for key, (row_positions, rows_words) in atomic_candidates.items():
            atomic_code_rows[key] = [
                (groups[fp], words)
                for fp, words in zip(row_positions, rows_words, strict=True)
            ]
    code_entries: list[VisualLine | Sequence[Word]] = []
    code_pending: set[tuple[int, int]] = set()
    active_code_group: int | None = None

    def _flush_code() -> None:
        nonlocal active_code_group
        if code_entries:
            if len(code_entries) < 2:
                single = code_entries[0]
                if isinstance(single, VisualLine):
                    single_inline = pieces_inline(single.pieces, adapter.words)
                    single_body = single.text.strip()
                else:
                    single_inline = strip_inline(
                        join_inline((word_inline(word) for word in single), " ")
                    )
                    single_body = single_inline.text.strip()
                if single_body:
                    rendered = (
                        render_inline(single_inline).strip()
                        if single_inline.text.strip() == single_body
                        else single_body
                    )
                    chunks.append(neutralize_marker_lookalikes(rendered))
                    chunk_members[len(chunks) - 1] = set(code_pending)
                    text_chunks.append(single_body)
            else:
                block = format_code_block(code_entries, geometry.chars)
                chunks.append(block)
                chunk_members[len(chunks) - 1] = set(code_pending)
                text_chunks.append(block)
            emitted.update(code_pending)
            code_entries.clear()
            code_pending.clear()
            active_code_group = None

    contents_page = is_contents_page(analysis)
    for leaf_no, leaf in enumerate(visual.leaves if visual is not None else ()):
        paragraph = _ParagraphAccumulator(
            fast=fast,
            line_breaks=font_stats.line_breaks,
            emit=lambda joined_text, combined, prefix, pending_members: _append(
                prefix + joined_text,
                pending_members,
                combined,
                prefix=prefix,
            ),
        )
        pending = paragraph.pending
        item_starts = list_item_starts(
            {
                position: (entry.text, entry.bbox)
                for position, entry in enumerate(leaf.entries)
                if isinstance(entry, VisualLine)
            }
        )

        def _flush(*, reset_list: bool = False, flush_code: bool = True) -> None:
            nonlocal active_widget_ids
            if flush_code:
                _flush_code()
            paragraph.flush(reset_list=reset_list)
            active_widget_ids = frozenset()

        active_widget_ids: frozenset[int] = frozenset()

        for position, entry in enumerate(leaf.entries):
            if isinstance(entry, VisualRule):
                _flush(reset_list=True)
                continue
            if isinstance(entry, FlowAtomic):
                key = (leaf_no, position)
                occurrence = entry.occurrence
                if key in atomic_code_rows:
                    if occurrence in atomic_emitted or not 0 <= occurrence < len(
                        leaves
                    ):
                        continue
                    owned = {member for member in required if member[0] == occurrence}
                    if owned & emitted:
                        continue
                    if paragraph:
                        _flush(reset_list=True, flush_code=False)
                    for code_group, row_words in atomic_code_rows[key]:
                        if (
                            active_code_group is not None
                            and active_code_group != code_group
                        ):
                            _flush_code()
                        active_code_group = code_group
                        code_entries.append(row_words)
                        code_pending.update(
                            (occurrence, word.id)
                            for word in row_words
                            if (occurrence, word.id) in owned
                        )
                    code_pending.update(owned - emitted)
                    atomic_emitted.add(occurrence)
                    continue
                _flush(reset_list=True)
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
                    fast=fast,
                    line_breaks=font_stats.line_breaks,
                    plain=plain,
                    contents_page=contents_page,
                    chunk_members=chunk_members,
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
                _flush(reset_list=True)
                unit = caption_anchors[key]
                if not unit.members & emitted:
                    _append(unit.text, set(unit.members), unit.inline)
                    continue
                # Partial ownership falls back to the ordinary per-piece path;
                # never suppress un-emitted followers of a rejected unit.
                absorbed.difference_update(unit.members)
            if isinstance(entry, VisualBypass):
                _flush(reset_list=True)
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
                _flush(reset_list=True)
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
                _flush(reset_list=True)
                _append(text, available, inline)
                continue
            code_group = flat_code_keys.get(key)
            if code_group is not None:
                if paragraph:
                    _flush(reset_list=True, flush_code=False)
                elif active_code_group is not None and active_code_group != code_group:
                    _flush_code()
                active_code_group = code_group
                code_entries.append(entry)
                code_pending.update(available)
                continue
            if code_entries:
                _flush_code()
            line = lines.get(key)
            if line is None:
                _flush(reset_list=True)
                reasons.append("missing_line_evidence")
                _append(text, available, inline)
                continue
            widget_ids = (
                _pieces_form_widget_ids(geometry, adapter, entry.pieces, available)
                if has_form_widgets
                else frozenset()
            )
            if has_form_widgets and paragraph and (widget_ids or active_widget_ids):
                if not (len(widget_ids) == 1 and widget_ids == active_widget_ids):
                    _flush(reset_list=True, flush_code=False)
            paragraph.push(
                text,
                inline,
                line,
                is_item_start=position in item_starts,
                item_indent_x=line.bbox[0],
                members=available,
            )
            active_widget_ids = widget_ids
            if contents_page and looks_like_toc_entry(text, require_leader=True):
                _flush(reset_list=False, flush_code=False)
        _flush(reset_list=True, flush_code=False)
    _flush_code()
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
                fast=fast,
                line_breaks=font_stats.line_breaks,
                plain=plain,
                contents_page=contents_page,
                chunk_members=chunk_members,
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
        analysis,
        geometry,
        chunks,
        text_chunks,
        warnings,
        image_context,
        reasons,
        chunk_members=chunk_members,
        line_breaks=font_stats.line_breaks,
        fast=fast,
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


def _is_visible(path: DrawnPath, width: float, height: float) -> bool:
    """Return whether a path paints a color other than white on the page.

    Paths use unrotated coordinates and the page size is the displayed one, so
    a path is off the page only when it misses the page in both orientations.
    """
    x0, y0, x1, y1 = path.bbox
    if x1 < 0.0 or y1 < 0.0:
        return False
    if (x0 > width or y0 > height) and (x0 > height or y0 > width):
        return False
    return any(
        color is not None and opacity != 0.0 and min(color, default=0.0) < 1.0
        for color, opacity in (
            (path.fill, path.fill_opacity),
            (path.stroke, path.stroke_opacity),
        )
    )


def _draws_without_text(geometry: PageGeometry) -> bool:
    """Return whether the page paints something visible but has no text.

    Whitespace is no text. Evidence comes from the page read already made. A
    border or rule counts, because nothing in the page tells an empty frame
    from a diagram built of lines.
    """
    if any(char.text.strip() for char in geometry.chars):
        return False
    return bool(
        geometry.images
        or geometry.has_shading
        or geometry.vector_figures
        or geometry.dense_vector_bypassed
        or geometry.dense_images_bypassed
        or any(
            _is_visible(path, geometry.width, geometry.height)
            for path in geometry.paths
        )
    )


_SCRIPT_MARKER_PAIRS: dict[str, str] = {
    SUP_OPEN: SUP_CLOSE,
    SUB_OPEN: SUB_CLOSE,
}
_SCRIPT_CLOSE_TO_OPEN: dict[str, str] = {
    SUP_CLOSE: SUP_OPEN,
    SUB_CLOSE: SUB_OPEN,
}
_SCRIPT_MARKERS: frozenset[str] = frozenset(_SCRIPT_MARKER_PAIRS) | frozenset(
    _SCRIPT_CLOSE_TO_OPEN
)


def _balance_script_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Adjust ``(start, end)`` so ``text[start:end]`` has no unbalanced script markers."""
    stack: list[tuple[str, int]] = []
    unmatched_closers: list[tuple[str, int]] = []
    for idx in range(start, end):
        ch = text[idx]
        if ch in _SCRIPT_MARKER_PAIRS:
            stack.append((ch, idx))
        elif ch in _SCRIPT_CLOSE_TO_OPEN:
            expected_open = _SCRIPT_CLOSE_TO_OPEN[ch]
            if stack and stack[-1][0] == expected_open:
                stack.pop()
            else:
                unmatched_closers.append((ch, idx))

    if unmatched_closers:
        closer, closer_idx = unmatched_closers[0]
        opener = _SCRIPT_CLOSE_TO_OPEN[closer]
        open_idx = text.rfind(opener, 0, start)
        if open_idx != -1 and all(
            ch in _SCRIPT_MARKERS for ch in text[open_idx + 1 : start]
        ):
            start = open_idx
        else:
            left = _balance_script_bounds(text, start, closer_idx)
            right = _balance_script_bounds(text, closer_idx + 1, end)
            if left is None:
                return right
            if right is None:
                return left
            left_vis = sum(
                1 for ch in text[left[0] : left[1]] if ch not in _SCRIPT_MARKERS
            )
            right_vis = sum(
                1 for ch in text[right[0] : right[1]] if ch not in _SCRIPT_MARKERS
            )
            return right if right_vis > left_vis else left

    for opener, open_idx in reversed(stack):
        if open_idx >= end:
            continue
        closer = _SCRIPT_MARKER_PAIRS[opener]
        close_idx = text.find(closer, end)
        if close_idx != -1 and all(ch in _SCRIPT_MARKERS for ch in text[end:close_idx]):
            end = close_idx + 1
        else:
            end = open_idx

    return (start, end) if start < end else None


def _word_struck_bounds(word: Word, geometry: PageGeometry) -> tuple[int, int] | None:
    """Return ``(start, end)`` slice of struck-out characters in ``word``, or ``None``."""
    flags = [
        0 <= cid < len(geometry.chars) and geometry.chars[cid].struck_out
        for cid in word.char_ids
    ]
    if not flags or not any(flags):
        return None
    total = sum(
        1
        for cid in word.char_ids
        if 0 <= cid < len(geometry.chars) and geometry.chars[cid].text.strip()
    )
    struck = sum(
        1
        for cid, is_struck in zip(word.char_ids, flags, strict=True)
        if is_struck
        and 0 <= cid < len(geometry.chars)
        and geometry.chars[cid].text.strip()
    )
    if total == 0 or struck * 2 < total:
        return None
    text = _word_text(word)
    visible_indices = [i for i, ch in enumerate(text) if ch not in _SCRIPT_MARKERS]
    if len(flags) != len(visible_indices):
        return (0, len(text))
    first_struck = next(i for i, f in enumerate(flags) if f)
    last_struck = len(flags) - 1 - next(i for i, f in enumerate(reversed(flags)) if f)
    start = visible_indices[first_struck]
    end = visible_indices[last_struck] + 1
    if len(visible_indices) != len(text):
        return _balance_script_bounds(text, start, end)
    return (start, end) if start < end else None


_MARKDOWN_LINK_DEST_RE = re.compile(r"(\]\((?:<[^>\n]*>|[^)\s\n]*)\))")


def _apply_strikeout_markup(
    chunks: list[str],
    analysis: PageAnalysis,
    geometry: PageGeometry,
    chunk_members: Mapping[int, Collection[tuple[int, int]]] | None = None,
    *,
    line_breaks: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE,
    fast: bool = False,
) -> None:
    """Wrap exact struck-out word runs in GFM strikethrough (``~~...~~``)."""
    if not any(ch.struck_out for ch in geometry.chars):
        return

    def _build_strikeout_matcher(
        words: Sequence[Word],
    ) -> tuple[re.Pattern[str], dict[str, set[int]]] | None:
        words_by_line: dict[int, list[Word]] = {}
        for word in words:
            words_by_line.setdefault(word.line_id, []).append(word)

        ordered_lines = sorted(
            words_by_line.values(),
            key=lambda lw: (
                min(w.bbox[1] for w in lw),
                min(w.bbox[0] for w in lw),
                lw[0].line_id,
            ),
        )
        line_data: list[tuple[str, list[tuple[int, int]]]] = []
        phrase_set: set[str] = set()
        for raw_line_words in ordered_lines:
            line_words = sorted(raw_line_words, key=lambda w: (w.bbox[0], w.id))
            tokens = [_word_text(w) for w in line_words]
            bounds = [_word_struck_bounds(w, geometry) for w in line_words]
            offsets: list[int] = []
            pos = 0
            for tok in tokens:
                offsets.append(pos)
                pos += len(tok) + 1
            struck_spans: list[tuple[int, int]] = []
            i = 0
            while i < len(line_words):
                if bounds[i] is None:
                    i += 1
                    continue
                j = i + 1
                while j < len(line_words) and bounds[j] is not None:
                    j += 1
                first_b = bounds[i]
                last_b = bounds[j - 1]
                first_start = first_b[0] if first_b is not None else 0
                last_end = last_b[1] if last_b is not None else len(tokens[j - 1])
                if (
                    j - i > 1
                    and first_b is not None
                    and first_b != (0, len(tokens[i]))
                    and any(ch in _SCRIPT_MARKERS for ch in tokens[i])
                ):
                    open_b = _balance_script_bounds(
                        tokens[i], first_b[0], len(tokens[i])
                    )
                    if open_b is not None and open_b[1] == len(tokens[i]):
                        first_start = open_b[0]
                    else:
                        j = i + 1
                        last_b = first_b
                        last_end = first_b[1]
                while (
                    j - i > 1
                    and last_b is not None
                    and last_b != (0, len(tokens[j - 1]))
                    and any(ch in _SCRIPT_MARKERS for ch in tokens[j - 1])
                ):
                    close_b = _balance_script_bounds(tokens[j - 1], 0, last_b[1])
                    if close_b is not None and close_b[0] == 0:
                        last_end = close_b[1]
                        break
                    j -= 1
                    last_b = bounds[j - 1]
                    last_end = last_b[1] if last_b is not None else len(tokens[j - 1])
                    if i == j - 1 and first_b is not None:
                        first_start = first_b[0]
                parts = list(tokens[i:j])
                if i == j - 1 and first_b is not None:
                    parts[0] = parts[0][first_b[0] : first_b[1]]
                else:
                    if first_b is not None:
                        parts[0] = parts[0][first_start:]
                    if last_b is not None:
                        parts[-1] = parts[-1][:last_end]
                phrase = " ".join(parts).strip()
                if phrase:
                    phrase_set.add(phrase)
                s_start = offsets[i] + first_start
                s_end = offsets[j - 1] + last_end
                struck_spans.append((s_start, s_end))
                i = j
            line_data.append((" ".join(tokens), struck_spans))

        if not fast and len(line_data) > 1:
            merged_line_data: list[tuple[str, list[tuple[int, int]]]] = []
            for line_text, struck_spans in line_data:
                if (
                    merged_line_data
                    and struck_spans
                    and merged_line_data[-1][1]
                    and struck_spans[0][0] == 0
                    and merged_line_data[-1][1][-1][1] == len(merged_line_data[-1][0])
                    and ends_with_hyphen(merged_line_data[-1][0])
                ):
                    prev_text, prev_spans = merged_line_data[-1]
                    prev_token = prev_text.rsplit(None, 1)[-1]
                    tail_token = line_text.split(None, 1)[0]
                    join = line_join(prev_token, tail_token, line_breaks)
                    if join is LineJoin.DROP_HYPHEN:
                        head = replace_last_visible(prev_text, "")
                    elif join is LineJoin.KEEP_HYPHEN and strip_script_markup(
                        prev_text
                    ).endswith(SOFT_HYPHEN):
                        head = replace_last_visible(prev_text, "-")
                    elif join is LineJoin.KEEP_HYPHEN:
                        head = prev_text
                    else:
                        merged_line_data.append((line_text, struck_spans))
                        continue
                    head_len = len(head)
                    prev_last_start = prev_spans[-1][0]
                    if prev_last_start <= head_len:
                        merged_text = head + line_text
                        first_end = struck_spans[0][1]
                        merged_spans = [
                            *prev_spans[:-1],
                            (prev_last_start, head_len + first_end),
                            *(
                                (head_len + s0, head_len + s1)
                                for s0, s1 in struck_spans[1:]
                            ),
                        ]
                        merged_phrase = merged_text[
                            prev_last_start : head_len + first_end
                        ].strip()
                        if merged_phrase:
                            phrase_set.add(merged_phrase)
                        merged_line_data[-1] = (merged_text, merged_spans)
                        continue
                merged_line_data.append((line_text, struck_spans))
            line_data = merged_line_data

        if not phrase_set:
            return None
        sorted_phrases = sorted(phrase_set, key=lambda p: (-len(p), p))
        pattern = re.compile("|".join(re.escape(p) for p in sorted_phrases))
        targets: dict[str, set[int]] = {}
        running: dict[str, int] = dict.fromkeys(sorted_phrases, 0)
        for line_text, struck_spans in line_data:
            for match in pattern.finditer(line_text):
                matched = match.group(0)
                occ = running[matched]
                running[matched] = occ + 1
                if any(
                    s0 <= match.start() and match.end() <= s1 for s0, s1 in struck_spans
                ):
                    targets.setdefault(matched, set()).add(occ)
        if not targets:
            return None
        return pattern, targets

    def _apply_matcher(
        text: str,
        pattern: re.Pattern[str],
        targets: dict[str, set[int]],
        counters: dict[str, int],
    ) -> str:
        def _replace(match: re.Match[str]) -> str:
            matched = match.group(0)
            occ = counters.get(matched, 0)
            counters[matched] = occ + 1
            if occ in targets.get(matched, ()):
                return f"~~{matched}~~"
            return matched

        if "](" not in text:
            return pattern.sub(_replace, text)
        parts = _MARKDOWN_LINK_DEST_RE.split(text)
        for i in range(0, len(parts), 2):
            if parts[i]:
                parts[i] = pattern.sub(_replace, parts[i])
        return "".join(parts)

    def _advance_counters(
        text: str,
        pattern: re.Pattern[str],
        counters: dict[str, int],
    ) -> None:
        for line in text.splitlines():
            if line.lstrip().startswith("```"):
                continue
            for match in pattern.finditer(line):
                matched = match.group(0)
                counters[matched] = counters.get(matched, 0) + 1

    if chunk_members:
        words_by_id: dict[int, Word] = {w.id: w for w in analysis.text.words}
        claimed_word_ids: set[int] = set()
        for idx, chunk in enumerate(chunks):
            if isinstance(chunk, _ImageReference):
                continue
            members = chunk_members.get(idx)
            if members is None:
                continue
            cwords = [words_by_id[wid] for _, wid in members if wid in words_by_id]
            claimed_word_ids.update(w.id for w in cwords)
            if chunk.lstrip().startswith("```"):
                continue
            matcher = _build_strikeout_matcher(cwords)
            if matcher is not None:
                pattern, targets = matcher
                chunks[idx] = _apply_matcher(chunk, pattern, targets, {})
        remaining_words = [
            w for w in analysis.text.words if w.id not in claimed_word_ids
        ]
        unmapped_indices = [
            idx
            for idx, chunk in enumerate(chunks)
            if idx not in chunk_members and not isinstance(chunk, _ImageReference)
        ]
        if remaining_words and any(
            not chunks[idx].lstrip().startswith("```") for idx in unmapped_indices
        ):
            matcher = _build_strikeout_matcher(remaining_words)
            if matcher is not None:
                pattern, targets = matcher
                counters: dict[str, int] = {}
                for idx in unmapped_indices:
                    if chunks[idx].lstrip().startswith("```"):
                        _advance_counters(chunks[idx], pattern, counters)
                        continue
                    chunks[idx] = _apply_matcher(
                        chunks[idx], pattern, targets, counters
                    )
        return

    matcher = _build_strikeout_matcher(analysis.text.words)
    if matcher is None:
        return
    pattern, targets = matcher
    counters = {}
    for idx, chunk in enumerate(chunks):
        if isinstance(chunk, _ImageReference):
            continue
        if chunk.lstrip().startswith("```"):
            _advance_counters(chunk, pattern, counters)
            continue
        chunks[idx] = _apply_matcher(chunk, pattern, targets, counters)


def _freetext_present_in_text(needle: str, haystack: str) -> bool:
    """Return True when ``needle`` appears in ``haystack`` at word boundaries."""
    parts = [re.escape(part) for part in needle.split()]
    if not parts or not haystack:
        return False
    body = r"\s+".join(parts)
    prefix = r"(?<!\w)" if needle[0].isalnum() else ""
    suffix = r"(?!\w)" if needle[-1].isalnum() else ""
    return re.search(f"{prefix}{body}{suffix}", haystack) is not None


def _annotation_comment_blocks(geometry: PageGeometry, existing_text: str) -> list[str]:
    """Return Markdown comment blocks for visible annotations not already in page text."""
    if not geometry.annotations:
        return []
    blocks: list[str] = []
    seen_texts: set[str] = set()
    for annot in geometry.annotations:
        text = annot.text.strip()
        if not text:
            continue
        if annot.kind == "freetext" and _freetext_present_in_text(text, existing_text):
            continue
        if text in seen_texts:
            continue
        seen_texts.add(text)
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        quoted = "\n> ".join(normalized.split("\n"))
        blocks.append(neutralize_marker_lookalikes(f"> [Note: {quoted}]"))
    return blocks


def _finish_flow_page(
    analysis: PageAnalysis,
    geometry: PageGeometry,
    chunks: list[str],
    text_chunks: list[str],
    warnings: set[WarningKind],
    image_context: PageImageContext | None,
    reasons: Sequence[str] = (),
    *,
    chunk_members: Mapping[int, Collection[tuple[int, int]]] | None = None,
    line_breaks: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE,
    fast: bool = False,
) -> PageResult:
    """Add the page-level warnings and the glyph fallback, then build the PageResult.

    ``reasons`` are the staged-layout fallback reasons. A ``degraded_analysis``
    reason repeats the table-detection failure, so it does not add a second
    warning; any other reason marks a layout stage that failed.
    """
    _apply_strikeout_markup(
        chunks,
        analysis,
        geometry,
        chunk_members=chunk_members,
        line_breaks=line_breaks,
        fast=fast,
    )
    existing_body = "\n\n".join(text_chunks)
    comment_blocks = _annotation_comment_blocks(geometry, existing_body)
    if comment_blocks:
        chunks.extend(comment_blocks)
        text_chunks.extend(comment_blocks)

    substantive = strip_script_markup("\n\n".join(text_chunks))
    layer_text = _text_layer_routing_text(geometry)
    prefixes: list[str] = []
    if _draws_without_text(geometry):
        prefixes.append(NO_TEXT_LAYER_WARNING.format(page_number=geometry.page_number))
        warnings.add("no_text_layer")
    if geometry.hidden_text_reasons:
        prefixes.append(
            HIDDEN_TEXT_WARNING.format(
                page_number=geometry.page_number,
                reasons=", ".join(geometry.hidden_text_reasons),
            )
        )
        warnings.add("hidden_text")
    if any(reason != "degraded_analysis" for reason in reasons):
        prefixes.append(
            LAYOUT_FALLBACK_WARNING.format(page_number=geometry.page_number)
        )
        warnings.add("layout_fallback")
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
        text=render_script_markup(
            "\n\n".join(chunk for chunk in (*prefixes, *chunks) if chunk).strip()
        ),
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
    *,
    fast: bool = False,
    line_breaks: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE,
    plain: bool = False,
    contents_page: bool = False,
    chunk_members: dict[int, set[tuple[int, int]]] | None = None,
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
    row_members_list: list[set[tuple[int, int]]] = [
        {(occurrence, word_id) for word_id in row} for row in result.text_rows
    ]

    def _append_rows(
        values: Sequence[InlineText],
        prefixes: Sequence[str],
        members_list: Sequence[set[tuple[int, int]]],
    ) -> None:
        if (
            contents_page
            and result.interpretation == "row_text"
            and result.region.kind != "chart"
        ):
            for value, prefix, members in zip(
                values, prefixes, members_list, strict=True
            ):
                if not value.text:
                    continue
                chunks.append(
                    neutralize_marker_lookalikes(prefix + render_inline(value))
                )
                text_chunks.append(prefix + value.text)
                if chunk_members is not None and members:
                    chunk_members[len(chunks) - 1] = set(members)
            return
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
            if chunk_members is not None:
                combined = {
                    member
                    for value, members in zip(values, members_list, strict=True)
                    if value.text
                    for member in members
                }
                if combined:
                    chunk_members[len(chunks) - 1] = combined

    if (
        not plain
        and result.region.kind not in ("chart", "list_like")
        and _render_code_rows(
            result,
            geometry,
            adapter,
            leaf_no,
            position,
            headings,
            chunks,
            text_chunks,
            occurrence=occurrence,
            chunk_members=chunk_members,
        )
    ):
        return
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
            run_members: list[set[tuple[int, int]]] = []
            for row_no, inline in enumerate(row_inlines):
                if row_no in caption_anchors:
                    _append_rows(runs, prefixes, run_members)
                    runs.clear()
                    prefixes.clear()
                    run_members.clear()
                    unit = caption_anchors[row_no]
                    chunks.append(
                        neutralize_marker_lookalikes(
                            render_inline(unit.inline)
                            if unit.inline.text == unit.text
                            else unit.text
                        )
                    )
                    text_chunks.append(unit.text)
                    if chunk_members is not None and unit.members:
                        chunk_members[len(chunks) - 1] = set(unit.members)
                elif row_no not in caption_rows and inline.text:
                    tier = headings.row_tiers.get((leaf_no, position, row_no))
                    runs.append(inline)
                    prefixes.append("#" * (tier + 1) + " " if tier is not None else "")
                    run_members.append(row_members_list[row_no])
            _append_rows(runs, prefixes, run_members)
            return
    if result.region.kind == "list_like" and _render_list_like_rows(
        result,
        adapter,
        chunks,
        text_chunks,
        fast=fast,
        line_breaks=line_breaks,
    ):
        return
    _append_rows(row_inlines, [""] * len(row_inlines), row_members_list)


def _is_code_safe_text(text: str) -> bool:
    """Return whether monospace text is unchanged by marker-lookalike neutralization."""
    cleaned = strip_script_markup(text)
    return (
        neutralize_marker_lookalikes(text) == text
        and neutralize_marker_lookalikes(cleaned) == cleaned
    )


@dataclass(frozen=True, slots=True)
class _AtomicCodeRows:
    rows_words: list[list[Word]]
    row_inlines: list[InlineText]
    caption_anchors: dict[int, CaptionUnit]
    caption_rows: set[int]
    eligible: dict[int, list[Word]]


def _is_code_eligible_atomic(result: RegionResult) -> bool:
    """Return whether a ``FlowAtomic`` region can contribute monospace code rows."""
    return (
        result.interpretation != "image"
        and not (result.interpretation == "table" and result.table is not None)
        and result.region.kind not in ("chart", "list_like")
        and bool(result.text_rows)
    )


def _analyze_atomic_code_rows(
    result: RegionResult,
    geometry: PageGeometry,
    adapter: _TextAdapter,
    leaf_no: int,
    position: int,
    headings: FlowHeadings | None,
    *,
    occurrence: int = 0,
) -> _AtomicCodeRows | None:
    """Compute caption ownership, inline text, and monospace-eligible rows for a ``FlowAtomic``."""
    if not _is_code_eligible_atomic(result):
        return None
    rows_words: list[list[Word]] = [
        list(adapter.row_words(row)) for row in result.text_rows
    ]
    row_inlines: list[InlineText] = [
        strip_inline(join_inline((word_inline(word) for word in words), " "))
        for words in rows_words
    ]
    caption_anchors: dict[int, CaptionUnit] = {}
    caption_rows: set[int] = set()
    if headings is not None and leaf_no >= 0 and position >= 0:
        row_members = {
            (occurrence, word_id) for row in result.text_rows for word_id in row
        }
        for unit in headings.captions:
            if (
                len(unit.keys[0]) == 3
                and unit.keys[0][:2] == (leaf_no, position)
                and unit.members <= row_members
                and all(0 <= key[2] < len(row_inlines) for key in unit.keys)
            ):
                caption_anchors[unit.keys[0][2]] = unit
                caption_rows.update(key[2] for key in unit.keys)
    has_form_widgets = any(span.form_widget_id is not None for span in geometry.spans)
    eligible: dict[int, list[Word]] = {}
    for idx, (words, inline) in enumerate(zip(rows_words, row_inlines, strict=True)):
        if (
            words
            and inline.text
            and not inline.linked
            and _is_code_safe_text(inline.text)
            and idx not in caption_rows
            and not (
                headings is not None and (leaf_no, position, idx) in headings.row_tiers
            )
            and not (
                has_form_widgets
                and any(
                    0 <= char_id < len(geometry.chars)
                    and 0
                    <= (span_id := geometry.chars[char_id].span_id)
                    < len(geometry.spans)
                    and geometry.spans[span_id].form_widget_id is not None
                    for word in words
                    for char_id in word.char_ids
                )
            )
            and words_all_monospace(words, geometry.chars, geometry.spans)
        ):
            eligible[idx] = words
    return _AtomicCodeRows(
        rows_words=rows_words,
        row_inlines=row_inlines,
        caption_anchors=caption_anchors,
        caption_rows=caption_rows,
        eligible=eligible,
    )


def _render_code_rows(
    result: RegionResult,
    geometry: PageGeometry,
    adapter: _TextAdapter,
    leaf_no: int,
    position: int,
    headings: FlowHeadings | None,
    chunks: list[str],
    text_chunks: list[str],
    *,
    occurrence: int = 0,
    chunk_members: dict[int, set[tuple[int, int]]] | None = None,
) -> bool:
    """Render non-chart ``FlowAtomic`` regions with ``text_rows`` containing multi-line monospace code blocks."""
    analysis_rows = _analyze_atomic_code_rows(
        result,
        geometry,
        adapter,
        leaf_no,
        position,
        headings,
        occurrence=occurrence,
    )
    if analysis_rows is None:
        return False
    groups = code_row_groups(analysis_rows.eligible)
    if not groups:
        return False
    rows_words = analysis_rows.rows_words
    row_inlines = analysis_rows.row_inlines
    caption_anchors = analysis_rows.caption_anchors
    caption_rows = analysis_rows.caption_rows
    plain_runs: list[InlineText] = []
    plain_prefixes: list[str] = []
    plain_members: set[tuple[int, int]] = set()
    code_buf: list[list[Word]] = []
    code_members: set[tuple[int, int]] = set()
    active_group: int | None = None

    def _flush_plain() -> None:
        if not plain_runs:
            return
        visible_lines = [
            prefix + item.text
            for prefix, item in zip(plain_prefixes, plain_runs, strict=True)
            if item.text
        ]
        rendered_lines = [
            prefix + render_inline(item)
            for prefix, item in zip(plain_prefixes, plain_runs, strict=True)
            if item.text
        ]
        if visible_lines:
            chunks.append(neutralize_marker_lookalikes("\n".join(rendered_lines)))
            text_chunks.append("\n".join(visible_lines))
            if chunk_members is not None and plain_members:
                chunk_members[len(chunks) - 1] = set(plain_members)
        plain_runs.clear()
        plain_prefixes.clear()
        plain_members.clear()

    def _flush_code_buf() -> None:
        nonlocal active_group
        if code_buf:
            block = format_code_rows(code_buf, geometry.chars)
            chunks.append(block)
            text_chunks.append(block)
            if chunk_members is not None and code_members:
                chunk_members[len(chunks) - 1] = set(code_members)
            code_buf.clear()
            code_members.clear()
            active_group = None

    for idx, (words, inline) in enumerate(zip(rows_words, row_inlines, strict=True)):
        group_id = groups.get(idx)
        if group_id is not None:
            _flush_plain()
            if active_group is not None and active_group != group_id:
                _flush_code_buf()
            active_group = group_id
            code_buf.append(words)
            code_members.update((occurrence, word.id) for word in words)
            continue
        _flush_code_buf()
        if idx in caption_anchors:
            _flush_plain()
            unit = caption_anchors[idx]
            chunks.append(
                neutralize_marker_lookalikes(
                    render_inline(unit.inline)
                    if unit.inline.text == unit.text
                    else unit.text
                )
            )
            text_chunks.append(unit.text)
            if chunk_members is not None and unit.members:
                chunk_members[len(chunks) - 1] = set(unit.members)
            continue
        if idx in caption_rows:
            continue
        if inline.text:
            tier = (
                headings.row_tiers.get((leaf_no, position, idx))
                if headings is not None and leaf_no >= 0 and position >= 0
                else None
            )
            plain_runs.append(inline)
            plain_prefixes.append("#" * (tier + 1) + " " if tier is not None else "")
            plain_members.update((occurrence, word.id) for word in words)
    _flush_code_buf()
    _flush_plain()
    return True


class _ParagraphAccumulator:
    """Buffer wrapped paragraph lines and nested list items with shared flush logic."""

    def __init__(
        self,
        *,
        fast: bool,
        line_breaks: LineBreakEvidence,
        emit: Callable[[str, InlineText | None, str, set[tuple[int, int]]], None],
    ) -> None:
        self._fast = fast
        self._line_breaks = line_breaks
        self._emit = emit
        self.lines: list[str] = []
        self.inlines: list[InlineText] = []
        self.pending: set[tuple[int, int]] = set()
        self.bounds: list[ParagraphLine] = []
        self.in_list_item = False
        self.first_item_indent: float | None = None
        self.prefix = ""

    def __bool__(self) -> bool:
        return bool(self.lines)

    def flush(self, *, reset_list: bool = False) -> None:
        if self.lines:
            has_links = any(item.linked for item in self.inlines)
            if self._fast:
                joined_text = " ".join(self.lines)
                combined = join_inline(self.inlines, " ") if has_links else None
            else:
                joined_text = _join_wrapped_paragraph(self.lines, self._line_breaks)
                combined = (
                    join_wrapped_inlines(
                        self.inlines,
                        partial(join_wrapped_lines, evidence=self._line_breaks),
                    )
                    if has_links
                    else None
                )
            self._emit(joined_text, combined, self.prefix, self.pending)
            self.lines.clear()
            self.inlines.clear()
            self.pending.clear()
            self.bounds.clear()
            self.prefix = ""
        if reset_list:
            self.in_list_item = False
            self.first_item_indent = None

    def push(
        self,
        text: str,
        inline: InlineText,
        line: ParagraphLine,
        *,
        is_item_start: bool,
        item_indent_x: float,
        members: set[tuple[int, int]] | None = None,
    ) -> None:
        if is_item_start:
            self.flush(
                reset_list=bool(self.bounds)
                and not flow_joinable(self.bounds[-1], line, list_item=True)
            )
            if self.first_item_indent is None:
                self.first_item_indent = item_indent_x
            level = list_nesting_level(item_indent_x, self.first_item_indent)
            self.prefix = "  " * level
            self.in_list_item = True
        elif self.lines and not flow_joinable(
            self.bounds[-1], line, list_item=self.in_list_item
        ):
            self.flush(reset_list=True)
        elif not self.lines:
            self.in_list_item = False
            self.first_item_indent = None
        self.lines.append(text)
        self.inlines.append(inline)
        if members:
            self.pending.update(members)
        self.bounds.append(line)


def _render_list_like_rows(
    result: RegionResult,
    adapter: _TextAdapter,
    chunks: list[str],
    text_chunks: list[str],
    *,
    fast: bool,
    line_breaks: LineBreakEvidence,
) -> bool:
    """Pair bullet-column rows with their text and join hanging continuations."""
    raw_rows: list[tuple[list[Word], InlineText, BBox]] = []
    for row in result.text_rows:
        words = list(adapter.row_words(row))
        if not words:
            continue
        inline = strip_inline(join_inline((word_inline(word) for word in words), " "))
        if not inline.text:
            continue
        raw_rows.append((words, inline, bbox_union([word.bbox for word in words])))
    if not raw_rows:
        return False

    # Pair fragments that share a baseline (e.g. a column-0 bullet and its
    # same-row text in column 1) left-to-right.
    merged: list[tuple[list[Word], InlineText, BBox]] = []
    for words, inline, box in sorted(
        raw_rows, key=lambda item: ((item[2][1] + item[2][3]) / 2.0, item[2][0])
    ):
        mid = (box[1] + box[3]) / 2.0
        height = max(box[3] - box[1], 1.0)
        if merged:
            prev_words, prev_inline, prev_box = merged[-1]
            prev_mid = (prev_box[1] + prev_box[3]) / 2.0
            prev_height = max(prev_box[3] - prev_box[1], 1.0)
            if abs(mid - prev_mid) <= 0.5 * min(height, prev_height):
                combined_words = sorted(
                    [*prev_words, *words], key=lambda word: word.bbox[0]
                )
                combined_inline = strip_inline(
                    join_inline((word_inline(word) for word in combined_words), " ")
                )
                merged[-1] = (
                    combined_words,
                    combined_inline,
                    bbox_union([prev_box, box]),
                )
                continue
        merged.append((words, inline, box))

    item_starts = list_item_starts(
        {index: (inline.text, box) for index, (_, inline, box) in enumerate(merged)}
    )
    if not item_starts:
        return False

    extent = bbox_union([box for _, _, box in merged])
    para_lines = vote_block_centred(
        [word_paragraph_line(words, extent) for words, _, _ in merged]
    )

    def _emit_paragraph(
        joined_text: str,
        combined: InlineText | None,
        prefix: str,
        _pending: set[tuple[int, int]],
    ) -> None:
        body = joined_text.strip()
        if body:
            rendered = (
                prefix + render_inline(combined).strip()
                if combined is not None and combined.text == joined_text
                else prefix + body
            )
            chunks.append(neutralize_marker_lookalikes(rendered))
            text_chunks.append(prefix + body)

    para = _ParagraphAccumulator(
        fast=fast,
        line_breaks=line_breaks,
        emit=_emit_paragraph,
    )
    for index, (_, inline, box) in enumerate(merged):
        para.push(
            inline.text,
            inline,
            para_lines[index],
            is_item_start=index in item_starts,
            item_indent_x=box[0],
        )
    para.flush(reset_list=True)
    return True
