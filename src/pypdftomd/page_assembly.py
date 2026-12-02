"""Render an analyzed page's owned terminal regions to Markdown."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import reduce
from itertools import count
from typing import TYPE_CHECKING, Any

from pypdftomd.links import (
    join_inline,
    render_inline,
    slice_inline,
    strip_inline,
    word_inline,
)
from pypdftomd.markers import (
    CHART_GRID_TABLE_WARNING,
    TABLE_DETECTION_FAILED_WARNING,
    TYPE3_FONT_WARNING,
    UNMAPPED_GLYPH_WARNING,
    neutralise_marker_lookalikes,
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
    is_text_corrupted,
)
from pypdftomd.reading_order import terminal_results
from pypdftomd.rendering import (
    persist_page_image,
    persist_vector_figure,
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


@dataclass(frozen=True, slots=True)
class PageImageContext:
    """Live rendering dependencies, kept outside the worker analysis value."""

    document: pymupdf.Document
    page: pymupdf.Page
    pdf_path: Path
    images_output: Path
    output_file: Path | None = None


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


def _visual_fallback(context: PageImageContext, page_number: int) -> str | None:
    import pymupdf

    try:
        pixmap = context.page.get_pixmap(
            matrix=pymupdf.Matrix(150 / 72, 150 / 72), alpha=False
        )
        return write_ocr_page_visual_fallback(
            pixmap,
            page_number,
            context.images_output,
            context.output_file,
            fallback_stem=source_qualified_name(
                context.pdf_path, f"page_{page_number:03d}_unmapped_fallback.png"
            ).removesuffix(".png"),
        )
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: failed to render unmapped-glyph fallback for page {page_number}: {exc}",
        )
        return None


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
                neutralise_marker_lookalikes(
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
                if fast:
                    _append(
                        " ".join(paragraph),
                        pending,
                        join_inline(paragraph_inlines, " "),
                    )
                else:
                    combined = paragraph_inlines[0]
                    for following in paragraph_inlines[1:]:
                        joined = join_wrapped_lines(combined.text, following.text)
                        head = slice_inline(combined, 0, len(combined.text.rstrip()))
                        tail = slice_inline(
                            following,
                            len(following.text) - len(following.text.lstrip()),
                            len(following.text.rstrip()),
                        )
                        # The existing plain join is the sole dehyphenation
                        # decision; apply its exact deletion to provenance.
                        if joined == head.text[:-1] + tail.text and head.text.endswith(
                            "-"
                        ):
                            combined = join_inline(
                                (slice_inline(head, 0, len(head.text) - 1), tail)
                            )
                        else:
                            combined = join_inline((head, tail), " ")
                    _append(reduce(join_wrapped_lines, paragraph), pending, combined)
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
    prefixes: list[str] = []
    if analysis.failed:
        prefixes.append(
            TABLE_DETECTION_FAILED_WARNING.format(page_number=geometry.page_number)
        )
        warnings.add("table_detection_failed")
    if geometry.type3_unsafe:
        prefixes.append(TYPE3_FONT_WARNING)
        warnings.add("type3")
    if geometry.unresolved_glyph_blocks:
        prefixes.append(
            UNMAPPED_GLYPH_WARNING.format(count=geometry.unresolved_glyph_blocks)
        )
        warnings.add("unmapped_glyphs")
        if image_context is not None:
            reference = _visual_fallback(image_context, geometry.page_number)
            if reference:
                chunks.append(reference)
    return PageResult(
        page_number=geometry.page_number,
        text="\n\n".join(chunk for chunk in (*prefixes, *chunks) if chunk).strip(),
        warnings=frozenset(warnings),
        is_corrupted=is_text_corrupted(substantive),
        has_meaningful_text=has_meaningful_text(substantive),
        has_readable_words=has_readable_words(substantive),
        provenance="embedded",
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
) -> dict[tuple[int, int], ParagraphLine]:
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
        return {}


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
                neutralise_marker_lookalikes(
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
                        neutralise_marker_lookalikes(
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
