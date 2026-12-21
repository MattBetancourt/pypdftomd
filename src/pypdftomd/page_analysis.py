"""Analyze one page into typed, owned region results and a staged flow layout."""

from __future__ import annotations

import logging
import statistics
from typing import TYPE_CHECKING

from pypdftomd.column_stage import (
    column_part_lines,
    column_splits,
    index_lines_by_word,
    region_line_views,
)
from pypdftomd.geometry import bbox_union
from pypdftomd.layout_cuts import GUTTER_EM
from pypdftomd.open_edge_header import join_open_edge_headers
from pypdftomd.ownership import assign_owners
from pypdftomd.page_geometry import read_page_geometry
from pypdftomd.page_model import (
    FlowFragment,
    PageAnalysis,
    Region,
    RegionResult,
)
from pypdftomd.reading_order import order_occurrences, terminal_results
from pypdftomd.region_interpretation import interpret_region
from pypdftomd.regions import type_regions
from pypdftomd.running_furniture import suppress_running_furniture
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.text_flow import build_flow
from pypdftomd.text_lines import build_text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import pymupdf

    from pypdftomd.font_semantics import DocumentFontCache
    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import PageGeometry, PageText, Word
    from pypdftomd.running_furniture import FurnitureKeys

logger = logging.getLogger(__name__)


def _fallback(text: PageText, geometry: PageGeometry) -> tuple[RegionResult, ...]:
    """Keep each source word and image without rerunning a failed stage."""
    results = [
        RegionResult(
            Region(i, "figure", image.bbox, ("image",)), "image", None, (), (), None
        )
        for i, image in enumerate(geometry.images)
    ]
    vector_offset = len(results)
    results.extend(
        RegionResult(
            Region(
                vector_offset + i,
                "figure",
                figure.bbox,
                ("vector_figure",),
            ),
            "image",
            None,
            (),
            (),
            None,
        )
        for i, figure in enumerate(geometry.vector_figures)
    )
    lines = {line.id: line for line in text.lines}
    blocks: dict[int, dict[int, list[Word]]] = {}
    for word in text.words:
        line = lines.get(word.line_id)
        block = line.source_block if line is not None else -word.line_id - 1
        blocks.setdefault(block, {}).setdefault(word.line_id, []).append(word)
    for grouped in blocks.values():
        line_ids = tuple(grouped)
        words = [word for row in grouped.values() for word in row]
        rows = tuple(
            tuple(word.id for word in sorted(row, key=lambda w: (w.bbox[0], w.id)))
            for row in grouped.values()
        )
        results.append(
            RegionResult(
                Region(len(results), "prose", bbox_union(w.bbox for w in words), ()),
                "prose",
                None,
                line_ids,
                rows,
                None,
            )
        )
    return tuple(results)


def _analysis(
    geometry: PageGeometry,
    text: PageText,
    results: Sequence[RegionResult],
    *,
    failed: bool,
) -> PageAnalysis:
    heights = [word.bbox[3] - word.bbox[1] for word in text.words]
    gutter = GUTTER_EM * statistics.median(heights) if heights else 0.0
    occurrences = order_occurrences(
        results, geometry.width, geometry.height, gutter=gutter
    )
    analysis = PageAnalysis(
        geometry,
        text,
        tuple(item.result for item in occurrences),
        failed,
        occurrences=occurrences,
    )
    return _with_staged_flow(analysis)


def _with_staged_flow(analysis: PageAnalysis) -> PageAnalysis:
    """Attach the staged flow layout, keeping the live path untouched.

    A build failure is logged at debug level (live stderr stays unchanged) and
    leaves ``flow`` unset; the staged renderer warns when it meets that state.
    """
    try:
        flow = build_flow(analysis)
    except Exception:
        logger.debug(
            "Staged flow build failed on page %d",
            analysis.geometry.page_number,
            exc_info=True,
        )
        return analysis
    return PageAnalysis(
        analysis.geometry,
        analysis.text,
        analysis.results,
        analysis.failed,
        flow,
        analysis.occurrences,
    )


def _assemble_regions(
    regions: Sequence[Region],
    by_owner: Mapping[int, Sequence[Word]],
    text: PageText,
    geometry: PageGeometry,
    originals: Mapping[int, RegionResult],
    splits: Mapping[int, tuple[tuple[Region, list[Word]], ...]],
    cache: dict[tuple[Region, tuple[int, ...]], RegionResult],
    word_boxes: Mapping[int, BBox],
    line_index: Mapping[int, tuple[int, ...]],
) -> tuple[RegionResult, ...]:
    """Interpret each distinct region view once across candidate and fallback."""
    collected: list[RegionResult] = []
    for region in regions:
        parts = splits.get(region.id)
        if parts is None:
            collected.append(originals[region.id])
            continue
        part_ids = [{word.id for word in part[1]} for part in parts]
        owned_ids = {word.id for word in by_owner.get(region.id, ())}
        claimed = set().union(*part_ids)
        if claimed != owned_ids or sum(map(len, part_ids)) != len(claimed):
            raise ValueError(
                f"column-split halves of region {region.id} mispartition words"
            )
        region_views = region_line_views(text.lines, owned_ids, word_boxes, line_index)
        for part_region, part_words in parts:
            key = (part_region, tuple(word.id for word in part_words))
            if key not in cache:
                cache[key] = interpret_region(
                    part_region,
                    part_words,
                    column_part_lines(
                        text.lines,
                        owned_ids,
                        {word.id for word in part_words},
                        word_boxes,
                        line_index,
                        region_views,
                    ),
                    geometry,
                )
            collected.append(cache[key])
    return join_open_edge_headers(collected, text, geometry)


def _flow_word_orders(analysis: PageAnalysis) -> dict[frozenset[int], tuple[int, ...]]:
    """Index terminal emission order by exact owned words, ignoring generated ids."""
    if analysis.flow is None:
        return {}
    terminals = terminal_results(analysis.results)
    emitted: dict[int, list[int]] = {}
    for leaf in analysis.flow.leaves:
        for entry in leaf.entries:
            ids = (
                entry.word_ids
                if isinstance(entry, FlowFragment)
                else tuple(
                    word_id
                    for row in terminals[entry.occurrence].text_rows
                    for word_id in row
                )
            )
            emitted.setdefault(entry.occurrence, []).extend(ids)
    return {
        frozenset(word_id for row in result.text_rows for word_id in row): tuple(
            emitted.get(occurrence, ())
        )
        for occurrence, result in enumerate(terminals)
        if result.text_rows
    }


def preserves_untouched_order(previous: PageAnalysis, current: PageAnalysis) -> bool:
    """New column choices may not reorder words of an unchanged terminal owner."""
    if previous.flow is None or current.flow is None:
        return False
    old, new = _flow_word_orders(previous), _flow_word_orders(current)
    return all(old[owned] == new[owned] for owned in old.keys() & new.keys())


def analyze_page(
    page: pymupdf.Page,
    document: pymupdf.Document,
    *,
    collect_vector_figures: bool = False,
    collect_images: bool = False,
    furniture: FurnitureKeys | None = None,
    font_cache: DocumentFontCache | None = None,
) -> PageAnalysis:
    """Analyze one page without formatting or writes.

    ``furniture`` is the extraction's running-furniture repetition map, built
    once over all pages (:func:`scan_document_furniture`) and shared by every
    page; ``None`` keeps every line, so a caller that wants suppression
    supplies the map.

    Intake and ownership errors propagate to the caller. Unexpected typing or
    interpretation failures discard every page table and retain source words.
    """
    geometry = read_page_geometry(
        page,
        document,
        collect_vector_figures=collect_vector_figures,
        collect_images=collect_images,
        font_cache=font_cache,
    )
    text = build_text(geometry)
    text = suppress_running_furniture(text, geometry.page_number, page, furniture)
    try:
        typed = type_regions(text, geometry)
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: table detection failed on page {geometry.page_number}: {exc}",
        )
        return _analysis(geometry, text, _fallback(text, geometry), failed=True)

    regions, ownership = assign_owners(text, typed)
    by_owner: dict[int, list[Word]] = {}
    for word in text.words:
        by_owner.setdefault(ownership.owners[word.id], []).append(word)
    try:
        originals = {
            region.id: interpret_region(
                region, by_owner.get(region.id, ()), text.lines, geometry
            )
            for region in regions
        }
        global_splits: dict[int, tuple[tuple[Region, list[Word]], ...]] = {}
        splits = column_splits(
            regions, by_owner, text, geometry, originals, global_splits=global_splits
        )
        cache: dict[tuple[Region, tuple[int, ...]], RegionResult] = {}
        word_boxes = {word.id: word.bbox for word in text.words}
        line_index = index_lines_by_word(text.lines)
        results = _assemble_regions(
            regions,
            by_owner,
            text,
            geometry,
            originals,
            splits,
            cache,
            word_boxes,
            line_index,
        )
        analysis = _analysis(geometry, text, results, failed=not geometry.drawings_ok)
        if splits != global_splits:
            previous_results = _assemble_regions(
                regions,
                by_owner,
                text,
                geometry,
                originals,
                global_splits,
                cache,
                word_boxes,
                line_index,
            )
            previous = _analysis(
                geometry, text, previous_results, failed=not geometry.drawings_ok
            )
            if not preserves_untouched_order(previous, analysis):
                return previous
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: table detection failed on page {geometry.page_number}: {exc}",
        )
        return _analysis(geometry, text, _fallback(text, geometry), failed=True)
    return analysis
