# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/hr.rs and markdown_layout/classify.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Guarded horizontal-rule interruptions of the shared visual prose sequence.

Adapted from liteparse 2.16.0 (Apache-2.0), commit 9f17a9d979a8:
markdown_layout/hr.rs and classify.rs. Rules are non-emitting barriers here;
table interpretation and word ownership remain unchanged.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.page_model import (
    SEGMENT_KIND_LINE,
    SEGMENT_KIND_RECT,
    FlowAtomic,
    PackedSegments,
)
from pypdftomd.reading_order import terminal_results
from pypdftomd.visual_lines import (
    VisualBypass,
    VisualEntry,
    VisualLayout,
    VisualLeaf,
    VisualLine,
    VisualRule,
    valid_bbox,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import PageAnalysis, PathSegment, RegionResult

_MAX_THICKNESS_PT: Final = 2.0
_MIN_WIDTH_FRACTION: Final = 0.3
_UNDERLINE_PROXIMITY_PT: Final = 3.0
_UNDERLINE_EDGE_PT: Final = 2.0
_DEDUP_Y_PT: Final = 1.0
_TABLE_HEADROOM_ROWS: Final = 4.0
_MIN_ROW_HEIGHT_PT: Final = 8.0
_TABLE_ALLOWANCE_PT: Final = 2.0


def _entry_box(entry: VisualEntry, results: Sequence[RegionResult]) -> BBox:
    if isinstance(entry, FlowAtomic):
        return results[entry.occurrence].region.bbox
    if isinstance(entry, VisualBypass):
        return (
            bbox_union(piece.bbox for piece in entry.pieces)
            if entry.pieces
            else (math.nan, math.nan, math.nan, math.nan)
        )
    return entry.bbox


def _stroke_boxes(segment: PathSegment) -> tuple[BBox, ...]:
    """Map retained line and rectangle commands to possible horizontal strokes."""
    if not valid_bbox(segment.bbox):
        return ()
    if segment.kind == "line":
        return (segment.bbox,)
    if segment.kind == "rect":
        left, top, right, bottom = segment.bbox
        # The rectangle's vertical sides cannot pass the HR width guard.
        return ((left, top, right, top), (left, bottom, right, bottom))
    # The peer also ignores curves. Quad bounding boxes lose their endpoints,
    # so they cannot establish which edges are horizontal.
    return ()


def _rules(analysis: PageAnalysis, visual: VisualLayout) -> list[BBox]:
    """Port the complete stroke, width, underline and duplicate guard chain."""
    geometry = analysis.geometry
    if not math.isfinite(geometry.width) or geometry.width <= 0:
        return []
    results = terminal_results(analysis.results)
    lines = [
        _entry_box(entry, results)
        for leaf in visual.leaves
        for entry in leaf.entries
        if isinstance(entry, (VisualLine, VisualBypass))
    ]
    # Table/caption/list lines are atomic in our visual layout. They still
    # participate in the peer's page-wide underline rejection.
    atomic_words = {
        word_id
        for leaf in visual.leaves
        for entry in leaf.entries
        if isinstance(entry, FlowAtomic)
        for row in results[entry.occurrence].text_rows
        for word_id in row
    }
    atomic_lines: dict[int, list[BBox]] = {}
    for word in analysis.text.words:
        if word.id in atomic_words:
            atomic_lines.setdefault(word.line_id, []).append(word.bbox)
    lines.extend(bbox_union(row) for row in atomic_lines.values())
    rules: list[BBox] = []
    for path in geometry.paths:
        if path.paint not in {"stroke", "fill_stroke"}:
            continue
        width = path.width
        if width is None or not math.isfinite(width) or width < 0:
            continue
        if width > _MAX_THICKNESS_PT:
            continue
        min_width = geometry.width * _MIN_WIDTH_FRACTION
        segments = path.segments
        if isinstance(segments, PackedSegments):
            kinds, coords = segments.raw_buffers()
            isfinite = math.isfinite
            offset = 0
            for code in kinds:
                if code == SEGMENT_KIND_LINE or code == SEGMENT_KIND_RECT:
                    left = coords[offset]
                    top = coords[offset + 1]
                    right = coords[offset + 2]
                    bottom = coords[offset + 3]
                    if (
                        isfinite(left)
                        and isfinite(top)
                        and isfinite(right)
                        and isfinite(bottom)
                        and right >= left
                        and bottom >= top
                        and right - left >= min_width
                    ):
                        if code == SEGMENT_KIND_LINE:
                            if bottom - top <= _MAX_THICKNESS_PT:
                                y = (top + bottom) / 2
                                if not any(
                                    abs(y - line[3]) < _UNDERLINE_PROXIMITY_PT
                                    and left >= line[0] - _UNDERLINE_EDGE_PT
                                    and right <= line[2] + _UNDERLINE_EDGE_PT
                                    for line in lines
                                ):
                                    rules.append(
                                        (left, y, right, y + max(bottom - top, width))
                                    )
                        else:
                            for edge_y in (top, bottom):
                                if not any(
                                    abs(edge_y - line[3]) < _UNDERLINE_PROXIMITY_PT
                                    and left >= line[0] - _UNDERLINE_EDGE_PT
                                    and right <= line[2] + _UNDERLINE_EDGE_PT
                                    for line in lines
                                ):
                                    rules.append(
                                        (left, edge_y, right, edge_y + max(0.0, width))
                                    )
                offset += 4
        else:
            for segment in segments:
                for left, top, right, bottom in _stroke_boxes(segment):
                    if bottom - top > _MAX_THICKNESS_PT:
                        continue
                    if right - left < min_width:
                        continue
                    y = (top + bottom) / 2
                    if any(
                        abs(y - line[3]) < _UNDERLINE_PROXIMITY_PT
                        and left >= line[0] - _UNDERLINE_EDGE_PT
                        and right <= line[2] + _UNDERLINE_EDGE_PT
                        for line in lines
                    ):
                        continue
                    rules.append((left, y, right, y + max(bottom - top, width)))
    rules.sort(key=lambda box: box[1])
    # Vec::dedup_by compares the next candidate with the last retained one.
    kept: list[BBox] = []
    for box in rules:
        if not kept or abs(box[1] - kept[-1][1]) >= _DEDUP_Y_PT:
            kept.append(box)
    return kept


def _table_band(
    analysis: PageAnalysis, result: RegionResult
) -> tuple[float, float] | None:
    """Translate an accepted table's owned text lines to the peer run extent."""
    table = result.table
    if table is None:
        return None
    owned = {word_id for row in table.cell_word_ids for cell in row for word_id in cell}
    by_line: dict[int, list[BBox]] = {}
    for word in analysis.text.words:
        if word.id in owned:
            by_line.setdefault(word.line_id, []).append(word.bbox)
    boxes = sorted(
        (bbox_union(row) for row in by_line.values()), key=lambda box: box[1]
    )
    if not boxes:
        return None
    first = boxes[0]
    height = max(first[3] - first[1], _MIN_ROW_HEIGHT_PT)
    return (
        first[1] - height * _TABLE_HEADROOM_ROWS - _TABLE_ALLOWANCE_PT,
        max(box[3] for box in boxes) + _TABLE_ALLOWANCE_PT,
    )


def with_rule_barriers(analysis: PageAnalysis, visual: VisualLayout) -> VisualLayout:
    """Route each admitted rule once, suppressing accepted-table interruptions.

    The forward-only cursor and per-leaf padded table bands match liteparse.
    Empty/degraded layouts and invalid word, character or piece geometry keep
    the existing fallback. Non-emitting barriers separate heading neighbours
    and flush the renderer's open paragraph.
    """
    if analysis.failed or not visual.leaves:
        return visual
    if analysis.geometry.invalid_char_ids or any(
        not valid_bbox(word.bbox) for word in analysis.text.words
    ):
        return visual
    results = terminal_results(analysis.results)
    for leaf in visual.leaves:
        for entry in leaf.entries:
            if isinstance(entry, VisualBypass) and (
                entry.reason == "invalid_geometry"
                or any(not valid_bbox(piece.bbox) for piece in entry.pieces)
            ):
                return visual
            if not valid_bbox(_entry_box(entry, results)):
                return visual
    rules = _rules(analysis, visual)
    if not rules:
        return visual
    cursor = 0
    leaves: list[VisualLeaf] = []
    for leaf in visual.leaves:
        bounds = [_entry_box(entry, results) for entry in leaf.entries]
        if not bounds:
            leaves.append(leaf)
            continue
        low = min(box[1] for box in bounds)
        high = max(box[3] for box in bounds)
        entries: list[VisualEntry] = []
        while cursor < len(rules) and rules[cursor][1] < low:
            entries.append(VisualRule(rules[cursor]))
            cursor += 1
        bands = [
            band
            for entry in leaf.entries
            if isinstance(entry, FlowAtomic)
            and (band := _table_band(analysis, results[entry.occurrence])) is not None
        ]
        local: list[BBox] = []
        while cursor < len(rules) and rules[cursor][1] <= high:
            box = rules[cursor]
            if not any(top <= box[1] <= bottom for top, bottom in bands):
                local.append(box)
            cursor += 1
        position = 0
        for entry, box in zip(leaf.entries, bounds, strict=True):
            while position < len(local) and local[position][1] <= box[1]:
                entries.append(VisualRule(local[position]))
                position += 1
            entries.append(entry)
        entries.extend(VisualRule(box) for box in local[position:])
        # Position keys must agree between classifier candidates and renderer.
        placed: list[VisualEntry] = []
        segment = 0
        for position, entry in enumerate(entries):
            if isinstance(entry, (FlowAtomic, VisualRule)):
                placed.append(entry)
                segment += 1
            elif isinstance(entry, VisualBypass):
                placed.append(
                    replace(entry, position=position, segment_index=segment + 1)
                )
                segment += 2
            else:
                placed.append(replace(entry, position=position, segment_index=segment))
        leaves.append(VisualLeaf(tuple(placed), leaf.under_cut))
    if cursor < len(rules):
        last = leaves[-1]
        leaves[-1] = replace(
            last,
            entries=last.entries + tuple(VisualRule(box) for box in rules[cursor:]),
        )
    return VisualLayout(tuple(leaves))
