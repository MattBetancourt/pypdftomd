# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# projection.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Text-flow layout: guarded recursive cuts over prose runs.

The cutter decomposes ordinary prose into column-sized leaves while keeping
accepted tables, figures and other typed results atomic. Public extraction
uses ``render_page`` and the pre-interpretation column stage edge
(``page_early_forest``/``column_parts``, via ``analyze_page``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from pypdftomd.contents_page import is_rotated_direction, page_is_contents
from pypdftomd.geometry import bbox_union
from pypdftomd.layout import group_items_rows_row_major
from pypdftomd.layout_cuts import GUTTER_TOLERANCE_PT
from pypdftomd.page_model import (
    FlowAtomic,
    FlowEntry,
    FlowFragment,
    FlowLayout,
    FlowLeaf,
)
from pypdftomd.reading_order import terminal_results
from pypdftomd.row_text import (
    build_flow_index,
    row_bypass_reason,
    row_text_eligible,
)
from pypdftomd.visual_lines import eligible_prose, valid_bbox

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import PageAnalysis, RegionResult, TextLine, Word

_STOP_ITEMS: Final = 4
_MAX_DEPTH: Final = 12
_RUN_GAP_PT: Final = 15.0
_BUCKET_PT: Final = 2.0
_MAX_BUCKETS: Final = 1 << 16
_DENSITY_FRACTION: Final = 0.10
MIN_V_VALLEY_PT: Final = 8.0
_MIN_H_VALLEY_FACTOR: Final = 1.4
_V_PREFERENCE_MARGIN: Final = 1.1
_MEDIAN_FALLBACK_PT: Final = 10.0
_RUN_HEIGHT_FLOOR_PT: Final = 0.5
_HISTOGRAM_SCORE: Final = 1.0e9
_HISTOGRAM_BUCKETS: Final = 5.0
_HISTOGRAM_MIN_ITEMS: Final = 8
_HISTOGRAM_MIN_STARTS: Final = 8
_HISTOGRAM_MAX_PEAK: Final = 10
_RESCUE_ALIGN_PT: Final = 1.5
_NEAR_GAP_FRACTION: Final = 0.6
_FILL_FLOOR: Final = 0.38
_MIN_FILL: Final = 0.55
_PEAK_DOMINANCE: Final = 0.55
_PEAK_BALANCE: Final = 0.4
_MIN_GAP_FRACTION: Final = 0.25
_PHANTOM_BAND_FRACTION: Final = 0.25
_STRADDLE_FRACTION: Final = 0.25
BANNER_WIDTH_FRACTION: Final = 0.6
_BANNER_CLEARANCE_FACTOR: Final = 1.5
_MIN_CLEARANCE_PT: Final = 8.0
MIN_LINES_PER_SIDE: Final = 2
_EDGE_TOLERANCE_PT: Final = 1.0
_GUTTER_CROSS_PT: Final = 1.0
_MIN_EXTENT_PT: Final = 1.0

# pdf-inspector ef52f77, layout.rs L2623-L2918 and L558-L640.
_BAND_MIN_GAP_PT: Final = 14.0
_BAND_LEADING_FACTOR: Final = 1.4
_BAND_WIDE_FRACTION: Final = 0.6
_BAND_MIN_INTERVALS: Final = 10
_BAND_MIN_RUNS: Final = 40
_BAND_PROSE_MIN_WIDTH_PT: Final = 120.0
_BAND_PROSE_MIN_LINES: Final = 8
_BAND_PROSE_Y_TOL_PT: Final = 3.0
_BAND_PROSE_FILL: Final = 0.45
_BAND_PROSE_RATIO: Final = 0.40
_BAND_PROSE_RUN: Final = 6
_BAND_PROSE_MAX_ITEMS: Final = 3.5
_BAND_PROSE_LEADING: Final = 2.5

# Cross-leaf fuse-or-split gate (cross_region.rs L26-L63; classify prose gate).
# The peer's constants are adopted, never fitted to one document.
_FUSE_MIN_OVERLAP: Final = 0.5
_FUSE_MIN_SEPARATION_PT: Final = 8.0
_FUSE_MIN_BASELINES: Final = 3
_FUSE_MIN_COVERAGE: Final = 0.4
_FUSE_MAX_LONG_CELL_FRACTION: Final = 0.3
_FUSE_LONG_CELL_WORDS: Final = 5
_PROSE_MIN_LINES: Final = 3
_PROSE_MIN_WIDTH_FRACTION: Final = 0.7
_PROSE_MIN_FILL: Final = 0.55
_PROSE_MAX_SPLIT_FRACTION: Final = 0.3

_Axis = Literal["h", "v"]


@dataclass(frozen=True, slots=True)
class Run:
    """One decomposable prose run: consecutive same-line words of one occurrence."""

    bbox: BBox
    word_ids: tuple[int, ...]
    line_id: int
    weight: float
    source_index: int
    occurrence: int


@dataclass(frozen=True, slots=True)
class _Barrier:
    """One atomic terminal occurrence, placed as a whole obstacle.

    ``line_tops`` holds one top per contained text line and ``text_extent``
    the x-extent of its words, so the side guards count its text lines as
    liteparse counts a table's own items.
    """

    bbox: BBox
    occurrence: int
    source_index: int
    traversal_index: int
    line_tops: tuple[float, ...] = ()
    text_extent: tuple[float, float] | None = None
    fragment: FlowFragment | None = None


@dataclass(frozen=True, slots=True)
class _Cut:
    axis: _Axis
    position: float
    score: float
    histogram: bool


@dataclass(frozen=True, slots=True)
class Node:
    runs: tuple[int, ...]
    barriers: tuple[int, ...]
    bbox: BBox


@dataclass(frozen=True, slots=True)
class ColumnCut:
    cut: _Cut
    first: Node
    second: Node


@dataclass(frozen=True, slots=True)
class Forest:
    runs: tuple[Run, ...]
    barriers: tuple[_Barrier, ...]
    scale: float
    projected_row_text: frozenset[int] = frozenset()
    line_words: Mapping[int, tuple[int, ...]] | None = None
    has_table: bool = False
    has_chart: bool = False


def _atomic_source_index(result: RegionResult, words: Sequence[Word]) -> int | None:
    if not words:
        return None
    if result.interpretation == "table" and result.table is not None:
        owned = {
            word_id
            for row in result.table.cell_word_ids
            for cell in row
            for word_id in cell
        }
        ids = [word.id for word in words if word.id in owned]
        return min(ids) if ids else None
    return min(word.id for word in words)


def build_forest(analysis: PageAnalysis) -> Forest | None:
    leaves = terminal_results(analysis.results)
    has_table = any(result.interpretation == "table" for result in leaves)
    has_chart = any(result.region.kind == "chart" for result in leaves)
    words = {word.id: word for word in analysis.text.words}
    positions = {
        word_id: position
        for line in analysis.text.lines
        for position, word_id in enumerate(line.word_ids)
    }
    if not valid_bbox((0.0, 0.0, analysis.geometry.width, analysis.geometry.height)):
        return None
    directions = {line.id: line.direction for line in analysis.geometry.lines}
    invalid_char_ids = analysis.geometry.invalid_char_ids
    for result in leaves:
        if not valid_bbox(result.region.bbox):
            return None
        for row in result.text_rows:
            for word_id in row:
                word = words.get(word_id)
                if word is None or not valid_bbox(word.bbox):
                    return None
                if invalid_char_ids and any(
                    i in invalid_char_ids for i in word.char_ids
                ):
                    return None
    runs: list[Run] = []
    barriers: list[_Barrier] = []
    projected = _projected_occurrences(analysis, leaves, positions)
    for occurrence, result in enumerate(leaves):
        owned = tuple(words[word_id] for row in result.text_rows for word_id in row)
        by_line: dict[int, list[Word]] = {}
        for word in owned:
            by_line.setdefault(word.line_id, []).append(word)
        if not eligible_prose(result) and occurrence not in projected:
            source_index = _atomic_source_index(result, owned)
            barriers.append(
                _Barrier(
                    result.region.bbox,
                    occurrence,
                    source_index if source_index is not None else occurrence,
                    occurrence,
                    tuple(
                        min(word.bbox[1] for word in line_words)
                        for _, line_words in sorted(by_line.items())
                    ),
                    (
                        (
                            min(word.bbox[0] for word in owned),
                            max(word.bbox[2] for word in owned),
                        )
                        if owned
                        else None
                    ),
                )
            )
            continue
        for line_id in sorted(by_line):
            if directions.get(line_id, (1.0, 0.0)) != (1.0, 0.0):
                line_words = sorted(by_line[line_id], key=lambda word: word.id)
                ids = tuple(word.id for word in line_words)
                box = bbox_union([word.bbox for word in line_words])
                barriers.append(
                    _Barrier(
                        box,
                        occurrence,
                        min(ids),
                        occurrence,
                        (box[1],),
                        (box[0], box[2]),
                        FlowFragment(
                            occurrence, line_id, ids, "unsupported_orientation"
                        ),
                    )
                )
                continue
            ordered = sorted(by_line[line_id], key=lambda word: (word.bbox[0], word.id))
            current: list[Word] = []
            for word in ordered:
                gap = word.bbox[0] - current[-1].bbox[2] if current else 0.0
                if current and gap > _RUN_GAP_PT:
                    runs.append(_to_run(current, positions, occurrence))
                    current = []
                current.append(word)
            if current:
                runs.append(_to_run(current, positions, occurrence))
    if not runs and not barriers:
        return Forest(
            (), (), _MEDIAN_FALLBACK_PT, has_table=has_table, has_chart=has_chart
        )
    heights = sorted(
        run.bbox[3] - run.bbox[1]
        for run in runs
        if run.bbox[3] - run.bbox[1] > _RUN_HEIGHT_FLOOR_PT
    )
    scale = heights[len(heights) // 2] if heights else _MEDIAN_FALLBACK_PT
    full_lines: dict[int, tuple[int, ...]] = {
        line.id: line.word_ids for line in analysis.text.lines
    }
    return Forest(
        tuple(runs), tuple(barriers), scale, projected, full_lines, has_table, has_chart
    )


def _is_contents_page(analysis: PageAnalysis) -> bool:
    """Return whether the page's unrotated visual rows form a contents page.

    A right-aligned page number is usually its own source line, so the source
    lines are grouped into whole visual rows (the peer's ``projected_lines``)
    and each row is joined left to right before detection.
    """
    directions = {line.id: line.direction for line in analysis.geometry.lines}
    items = [
        {"bbox": line.bbox, "text": line.text}
        for line in analysis.text.lines
        if not is_rotated_direction(directions.get(line.id, (1.0, 0.0)))
    ]
    return page_is_contents(
        [
            " ".join(str(item["text"]) for item in row)
            for row in group_items_rows_row_major(items)
        ]
    )


def _projected_occurrences(
    analysis: PageAnalysis,
    leaves: Sequence[RegionResult],
    positions: dict[int, int],
) -> frozenset[int]:
    """Project row-text leaves into the flow, except on a contents page.

    A ``row_text`` leaf without a table enters the reading-order flow, so
    side-by-side short columns or cards read column by column rather than row
    by row. On a contents page (liteparse ``page_is_toc``, see
    :func:`pypdftomd.contents_page.page_is_contents`) the earlier rule
    applies: only aligned blocks the atomic heading path does not use enter the
    flow, and other rows stay atomic.
    """
    candidates = frozenset(
        occurrence
        for occurrence, result in enumerate(leaves)
        if result.interpretation == "row_text" and result.table is None
    )
    if not candidates or not _is_contents_page(analysis):
        return candidates
    index = build_flow_index(analysis)
    projected: set[int] = set()
    for occurrence, result in enumerate(leaves):
        if (
            result.region.kind != "aligned_block"
            or result.interpretation != "row_text"
            or result.table is not None
            or result.region.frames
        ):
            continue
        rows = [
            [index.words[word_id] for word_id in row if word_id in index.words]
            for row in result.text_rows
        ]
        if not any(rows):
            continue
        if any(row_bypass_reason(index, row) is not None for row in rows if row):
            continue
        if any(row_text_eligible(index, row, positions) for row in rows):
            continue
        projected.add(occurrence)
    return frozenset(projected)


def page_early_forest(
    words: Sequence[Word],
    lines: Sequence[TextLine],
    obstacles: Sequence[BBox],
    page_bbox: BBox,
    *,
    positions: Mapping[int, int] | None = None,
    line_words: Mapping[int, tuple[int, ...]] | None = None,
) -> Forest | None:
    """Build the pre-interpretation page forest for the column stage edge.

    Runs come from the given decomposable words (prose and ``aligned_block``
    owned words at the call site), cut into same-line runs at
    ``_RUN_GAP_PT``; every obstacle box (``figure``, ``chart``,
    ``ruled_frame`` at the call site) stamps density as a wordless barrier.
    Returns ``None`` when any geometry is invalid, mirroring ``build_forest``.
    ``positions`` (word id to index within its line) and ``line_words`` (line
    id to word ids) are page-level indexes of ``lines``; callers building many
    forests over one page pass them once instead of rebuilding them each time.
    """
    if not valid_bbox(page_bbox):
        return None
    for word in words:
        if not valid_bbox(word.bbox):
            return None
    if positions is None:
        positions = {
            word_id: position
            for line in lines
            for position, word_id in enumerate(line.word_ids)
        }
    if line_words is None:
        line_words = {line.id: line.word_ids for line in lines}
    by_line: dict[int, list[Word]] = {}
    for word in words:
        by_line.setdefault(word.line_id, []).append(word)
    runs: list[Run] = []
    for line_id in sorted(by_line):
        ordered = sorted(by_line[line_id], key=lambda word: (word.bbox[0], word.id))
        current: list[Word] = []
        for word in ordered:
            gap = word.bbox[0] - current[-1].bbox[2] if current else 0.0
            if current and gap > _RUN_GAP_PT:
                runs.append(_to_run(current, positions, 0))
                current = []
            current.append(word)
        if current:
            runs.append(_to_run(current, positions, 0))
    barriers = [
        _Barrier(box, index, index, index, (), None)
        for index, box in enumerate(obstacles, start=len(runs))
        if valid_bbox(box)
    ]
    if len(barriers) != len(tuple(obstacles)):
        return None
    if not runs and not barriers:
        return Forest((), (), _MEDIAN_FALLBACK_PT)
    heights = sorted(
        run.bbox[3] - run.bbox[1]
        for run in runs
        if run.bbox[3] - run.bbox[1] > _RUN_HEIGHT_FLOOR_PT
    )
    scale = heights[len(heights) // 2] if heights else _MEDIAN_FALLBACK_PT
    return Forest(
        tuple(runs),
        tuple(barriers),
        scale,
        line_words=line_words,
    )


@dataclass(frozen=True, slots=True)
class ColumnPart:
    """One horizontal band, containing one or more ordered whole-run columns."""

    sides: tuple[frozenset[int], ...]
    position: float | None = None


def _node_word_ids(forest: Forest, node: Node) -> frozenset[int]:
    return frozenset(
        word_id for index in node.runs for word_id in forest.runs[index].word_ids
    )


def column_parts(
    forest: Forest,
    accept: Callable[
        [Forest, Sequence[Node], Sequence[float], Sequence[ColumnCut]], bool
    ],
) -> tuple[ColumnPart, ...]:
    """Keep horizontal bands and jointly validate each complete column set.

    Consecutive vertical cuts recurse before validation, so a three-column
    band is measured against its three gutter-defined slots. Horizontal cuts
    encountered inside one column stay local to that column's interpreter.
    """
    boxes = [run.bbox for run in forest.runs] + [item.bbox for item in forest.barriers]
    if not boxes:
        return ()
    # Same root box as ``build_flow``: the item union, origin clamped at 0
    # and at least 1 pt on each axis.
    left, top, right, bottom = bbox_union(boxes)
    left, top = max(left, 0.0), max(top, 0.0)
    root = Node(
        tuple(range(len(forest.runs))),
        tuple(range(len(forest.barriers))),
        (left, top, max(right, left + 1.0), max(bottom, top + 1.0)),
    )
    parts: list[ColumnPart] = []
    _walk_columns(forest, root, 0, accept, parts)
    return tuple(parts)


def _walk_columns(
    forest: Forest,
    node: Node,
    depth: int,
    accept: Callable[
        [Forest, Sequence[Node], Sequence[float], Sequence[ColumnCut]], bool
    ],
    parts: list[ColumnPart],
) -> None:
    chosen = None
    if len(node.runs) > _STOP_ITEMS and depth < _MAX_DEPTH:
        chosen = _cut_children(forest, node, depth)
    if chosen is not None:
        cut, (first, second) = chosen
        if cut.axis == "h":
            _walk_columns(forest, first, depth + 1, accept, parts)
            _walk_columns(forest, second, depth + 1, accept, parts)
            return
        cuts = [ColumnCut(cut, first, second)]
        columns = _vertical_columns(forest, first, depth + 1, cuts) + _vertical_columns(
            forest, second, depth + 1, cuts
        )
        items = [forest.runs[i] for i in node.runs]
        edges = [min(item.bbox[0] for item in items)]
        edges.extend(column.bbox[2] for column in columns[:-1])
        edges.append(max(item.bbox[2] for item in items))
        if accept(forest, columns, edges, cuts):
            sides = tuple(_node_word_ids(forest, column) for column in columns)
            parts.append(ColumnPart(sides, cut.position))
            return
    band = _node_word_ids(forest, node)
    if band:
        parts.append(ColumnPart((band,)))


def _vertical_columns(
    forest: Forest, node: Node, depth: int, cuts: list[ColumnCut]
) -> list[Node]:
    chosen = None
    if len(node.runs) > _STOP_ITEMS and depth < _MAX_DEPTH:
        chosen = _cut_children(forest, node, depth)
    if chosen is None or chosen[0].axis != "v":
        return [node]
    first, second = chosen[1]
    cuts.append(ColumnCut(chosen[0], first, second))
    return _vertical_columns(forest, first, depth + 1, cuts) + _vertical_columns(
        forest, second, depth + 1, cuts
    )


def _to_run(ordered: list[Word], positions: Mapping[int, int], occurrence: int) -> Run:
    ids = tuple(word.id for word in ordered)
    weight = float(sum(len(word.text) for word in ordered))
    return Run(
        bbox_union([word.bbox for word in ordered]),
        ids,
        ordered[0].line_id,
        weight,
        min(positions.get(word.id, word.id) for word in ordered),
        occurrence,
    )


def _band_tol(scale: float) -> float:
    return max(0.5 * scale, 2.0)


def _bucket_pt(length: float) -> float:
    return max(_BUCKET_PT, length / _MAX_BUCKETS)


def _bucket_span(
    origin: float, edge0: float, edge1: float, width: float, count: int
) -> tuple[int, int]:
    # liteparse ``xy_find_best_cut``: b0 = floor clamped at 0; b1 = max(ceil,
    # floor + 1) saturated at 0 and capped at the bucket count, so an extent
    # wholly before the origin stamps nothing.
    first = math.floor((edge0 - origin) / width)
    last = math.ceil((edge1 - origin) / width)
    return (max(0, first), min(count, max(0, last, first + 1)))


def _obstacles(forest: Forest, bbox: BBox) -> list[BBox]:
    """Return every barrier box meeting ``bbox``, clipped to it.

    liteparse passes the page's whole obstacle set to each node and keeps
    those intersecting the node box, whichever side owns them.
    """
    x0, y0, x1, y1 = bbox
    clipped: list[BBox] = []
    for barrier in forest.barriers:
        box = barrier.bbox
        clip = (max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1))
        if clip[2] > clip[0] and clip[3] > clip[1]:
            clipped.append(clip)
    return clipped


def density_cut(forest: Forest, node: Node, axis: _Axis) -> _Cut | None:
    x0, y0, x1, y1 = node.bbox
    origin, length = (y0, y1 - y0) if axis == "h" else (x0, x1 - x0)
    if length <= 0.0:
        return None
    width = _bucket_pt(length)
    count = max(1, math.ceil(length / width))
    density = [0.0] * count
    for index in node.runs:
        run = forest.runs[index]
        edge0, edge1 = (
            (run.bbox[1], run.bbox[3]) if axis == "h" else (run.bbox[0], run.bbox[2])
        )
        start, stop = _bucket_span(origin, edge0, edge1, width, count)
        weight = max(run.weight, 1.0)
        density[start:stop] = [value + weight for value in density[start:stop]]
    obstacles = _obstacles(forest, node.bbox)
    for box in obstacles:
        clip0, clip1, perp = (
            (box[1], box[3], box[2] - box[0])
            if axis == "h"
            else (box[0], box[2], box[3] - box[1])
        )
        start, stop = _bucket_span(origin, clip0, clip1, width, count)
        extent = max(perp, 1.0)
        density[start:stop] = [value + extent for value in density[start:stop]]
    nonzero = sorted(value for value in density if value > 0.0)
    if not nonzero:
        return None
    median = nonzero[len(nonzero) // 2]
    if median <= 0.0:
        return None
    threshold = median * _DENSITY_FRACTION
    dense = [index for index, value in enumerate(density) if value > threshold]
    if not dense:
        return None
    first, last = dense[0], dense[-1]
    if last <= first + 1:
        return None
    minimum = MIN_V_VALLEY_PT if axis == "v" else forest.scale * _MIN_H_VALLEY_FACTOR
    width_buckets = max(1, math.ceil(minimum / width))
    best: _Cut | None = None
    cursor = first + 1
    while cursor <= last:
        if density[cursor] > threshold:
            cursor += 1
            continue
        start = cursor
        while cursor <= last and density[cursor] <= threshold:
            cursor += 1
        span = cursor - start
        if span < width_buckets:
            continue
        mean = sum(density[start:cursor]) / span
        depth = max(0.0, 1.0 - mean / median)
        score = float(span) * depth
        position = origin + (start + cursor) * 0.5 * width
        if crosses_barrier(obstacles, axis, position):
            continue
        if best is None or score > best.score:
            best = _Cut(axis, position, score, False)
    return best


def crosses_barrier(obstacles: Sequence[BBox], axis: _Axis, position: float) -> bool:
    for edge0, top0, edge1, top1 in obstacles:
        if axis == "v":
            if (
                position > edge0 + _EDGE_TOLERANCE_PT
                and position < edge1 - _EDGE_TOLERANCE_PT
            ):
                return True
        elif (
            position > top0 + _EDGE_TOLERANCE_PT
            and position < top1 - _EDGE_TOLERANCE_PT
        ):
            return True
    return False


def _distinct_lines(
    forest: Forest, runs: Sequence[int], barriers: Sequence[int] = ()
) -> int:
    tops = sorted(
        [forest.runs[index].bbox[1] for index in runs]
        + [top for index in barriers for top in forest.barriers[index].line_tops]
    )
    if not tops:
        return 0
    tol = _band_tol(forest.scale)
    lines = 1
    last = tops[0]
    for top in tops[1:]:
        if abs(top - last) > tol:
            lines += 1
            last = top
    return lines


def _bands(forest: Forest, runs: Sequence[int]) -> list[list[int]]:
    ordered = sorted(
        runs, key=lambda i: (forest.runs[i].bbox[1], forest.runs[i].bbox[0])
    )
    groups: list[list[int]] = []
    for index in ordered:
        if groups:
            first = forest.runs[groups[-1][0]].bbox[1]
            if abs(forest.runs[index].bbox[1] - first) <= _band_tol(forest.scale):
                groups[-1].append(index)
                continue
        groups.append([index])
    return groups


def _column_probe(forest: Forest, node: Node) -> tuple[_Cut | None, bool]:
    x0, _y0, x1, _y1 = node.bbox
    if x1 - x0 <= _MIN_EXTENT_PT or len(node.runs) < _HISTOGRAM_MIN_ITEMS:
        return (None, False)
    gap = max(forest.scale, 4.0)
    floor = gap * _NEAR_GAP_FRACTION
    starts: list[float] = []
    near: list[float] = []
    for band in _bands(forest, node.runs):
        ordered = sorted(band, key=lambda i: forest.runs[i].bbox[0])
        previous = math.inf
        first = True
        for index in ordered:
            left = forest.runs[index].bbox[0]
            distance = left - previous if not first else math.inf
            if distance > gap:
                starts.append(left)
            elif distance > floor:
                near.append(left)
            previous = max(
                previous if not first else -math.inf, forest.runs[index].bbox[2]
            )
            first = False
    if len(starts) < _HISTOGRAM_MIN_STARTS:
        return (None, False)
    left = min(forest.runs[i].bbox[0] for i in node.runs)
    right = max(forest.runs[i].bbox[2] for i in node.runs)
    if right <= left + _MIN_EXTENT_PT:
        return (None, False)
    total = right - left
    buckets = max(1, math.ceil(total / _HISTOGRAM_BUCKETS))
    counts = [0] * buckets
    for value in starts:
        bucket = min(
            buckets - 1, max(0, math.floor((value - left) / _HISTOGRAM_BUCKETS))
        )
        counts[bucket] += 1
    counted = list(starts)
    for value in near:
        support = sum(1 for strict in starts if abs(strict - value) <= _RESCUE_ALIGN_PT)
        if support >= 2:
            bucket = min(
                buckets - 1, max(0, math.floor((value - left) / _HISTOGRAM_BUCKETS))
            )
            counts[bucket] += 1
            counted.append(value)
    peaks: list[tuple[float, int]] = []
    cursor = 0
    while cursor < buckets:
        if counts[cursor] == 0:
            cursor += 1
            continue
        start = cursor
        total_count = 0
        last = cursor
        while cursor < buckets:
            if counts[cursor] > 0:
                total_count += counts[cursor]
                last = cursor
                cursor += 1
            elif cursor - last <= 2:
                cursor += 1
            else:
                break
        center = left + _HISTOGRAM_BUCKETS * (start + last + 1) * 0.5
        peaks.append((center, total_count))
    raw = list(peaks)
    minimum = min(_HISTOGRAM_MAX_PEAK, max(4, len(counted) // 6))
    peaks = [peak for peak in peaks if peak[1] >= minimum]
    tabular = False
    if len(peaks) < 2:
        if len(raw) >= 3:
            counts_only = [count for _, count in raw]
            smallest, largest = min(counts_only), max(counts_only)
            balanced = (
                largest > 0 and smallest >= 2 and smallest / largest >= _PEAK_BALANCE
            )
            dominance = sum(counts_only) / max(1, len(counted))
            if balanced and dominance >= _PEAK_DOMINANCE:
                ordered_raw = sorted(raw, key=lambda peak: peak[0])
                worst, mean = _peak_fills(
                    forest, node, [peak[0] for peak in ordered_raw], right
                )
                if worst < _FILL_FLOOR or mean < _MIN_FILL:
                    tabular = True
        return (None, tabular)
    peaks.sort(key=lambda peak: peak[0])
    if len(peaks) > 2:
        by_count = sorted(peaks, key=lambda peak: peak[1], reverse=True)
        second = float(by_count[1][1])
        third = float(by_count[2][1])
        largest = float(by_count[0][1])
        if second <= 0.0 or third / second >= _PEAK_BALANCE:
            peaks = [
                peak
                for peak in peaks
                if largest <= 0.0 or peak[1] / largest >= _PEAK_BALANCE
            ]
            if len(peaks) < 2:
                return (None, tabular)
        else:
            peaks = sorted(by_count[:2], key=lambda peak: peak[0])
    kept = _fill_gate(forest, node, peaks, right)
    if kept is None:
        return (None, True)
    peaks = kept
    peak_sum = sum(count for _, count in peaks)
    if peak_sum / max(1, len(counted)) < _PEAK_DOMINANCE:
        return (None, tabular)
    counts_only = [count for _, count in peaks]
    if min(counts_only) / max(counts_only) < _PEAK_BALANCE:
        return (None, tabular)
    threshold = total * _MIN_GAP_FRACTION
    cut_index: int | None = None
    for index in range(len(peaks) - 1):
        if peaks[index + 1][0] - peaks[index][0] >= threshold:
            cut_index = index
            break
    if cut_index is None:
        return (None, tabular)
    middle = (peaks[cut_index][0] + peaks[cut_index + 1][0]) * 0.5
    following = [value for value in counted if value > middle]
    boundary = min(following) if following else peaks[cut_index + 1][0]
    gutter = -math.inf
    for index in node.runs:
        right_edge = forest.runs[index].bbox[2]
        if right_edge <= boundary - _MIN_EXTENT_PT and right_edge > gutter:
            gutter = right_edge
    if math.isfinite(gutter) and gutter > peaks[cut_index][0]:
        position = (gutter + boundary) * 0.5
    else:
        position = middle
    if position <= left + _MIN_EXTENT_PT or position >= right - _MIN_EXTENT_PT:
        return (None, tabular)
    return (_Cut("v", position, _HISTOGRAM_SCORE, True), tabular)


def _peak_fills(
    forest: Forest, node: Node, centers: list[float], right: float
) -> tuple[float, float]:
    """Port liteparse ``xy_peak_fill_stats``: (min fill, band-weighted mean).

    Both are infinite when no column has a filled band.
    """
    ordered = sorted(centers)
    covered = [0.0] * len(ordered)
    bands = [0] * len(ordered)
    for band in _bands(forest, node.runs):
        lows = [math.inf] * len(ordered)
        highs = [-math.inf] * len(ordered)
        for index in band:
            run = forest.runs[index]
            column = 0
            while (
                column + 1 < len(ordered)
                and run.bbox[0] >= ordered[column + 1] - _HISTOGRAM_BUCKETS
            ):
                column += 1
            lows[column] = min(lows[column], run.bbox[0])
            highs[column] = max(highs[column], run.bbox[2])
        for column in range(len(ordered)):
            if highs[column] <= lows[column]:
                continue
            width = (
                ordered[column + 1] - ordered[column]
                if column + 1 < len(ordered)
                else right - ordered[column]
            )
            if width > _MIN_EXTENT_PT:
                covered[column] += min(1.0, (highs[column] - lows[column]) / width)
                bands[column] += 1
    filled = [i for i in range(len(ordered)) if bands[i] > 0]
    if not filled:
        return (math.inf, math.inf)
    fills = [covered[i] / bands[i] for i in filled]
    weight = sum(bands[i] for i in filled)
    mean = sum(fill * bands[i] for fill, i in zip(fills, filled, strict=True)) / weight
    return (min(fills), mean)


def _fill_gate(
    forest: Forest, node: Node, peaks: list[tuple[float, int]], right: float
) -> list[tuple[float, int]] | None:
    centers = [peak[0] for peak in peaks]
    ordered = sorted(centers)
    covered = [0.0] * len(ordered)
    bands = [0] * len(ordered)
    for band in _bands(forest, node.runs):
        lows = [math.inf] * len(ordered)
        highs = [-math.inf] * len(ordered)
        for index in band:
            run = forest.runs[index]
            column = 0
            while (
                column + 1 < len(ordered)
                and run.bbox[0] >= ordered[column + 1] - _HISTOGRAM_BUCKETS
            ):
                column += 1
            lows[column] = min(lows[column], run.bbox[0])
            highs[column] = max(highs[column], run.bbox[2])
        for column in range(len(ordered)):
            if highs[column] <= lows[column]:
                continue
            width = (
                ordered[column + 1] - ordered[column]
                if column + 1 < len(ordered)
                else right - ordered[column]
            )
            if width > _MIN_EXTENT_PT:
                covered[column] += min(1.0, (highs[column] - lows[column]) / width)
                bands[column] += 1
    fills = [
        covered[i] / bands[i] if bands[i] > 0 else 0.0 for i in range(len(ordered))
    ]
    kept = list(range(len(ordered)))
    if len(ordered) > 2:
        most = max(bands) if bands else 0
        if most > 0:
            floor = math.ceil(most * _PHANTOM_BAND_FRACTION)
            survivors = [
                column
                for column in kept
                if not (bands[column] < floor and fills[column] < _FILL_FLOOR)
            ]
            if (
                len(survivors) >= 2
                and len(survivors) < len(ordered)
                and all(fills[column] >= _FILL_FLOOR for column in survivors)
            ):
                kept = survivors
    active = [fills[column] for column in kept if bands[column] > 0]
    weights = [bands[column] for column in kept if bands[column] > 0]
    worst = min(active) if active else math.inf
    mean = (
        sum(f * w for f, w in zip(active, weights, strict=True)) / sum(weights)
        if weights
        else math.inf
    )
    if len(kept) > 2 and math.isfinite(worst) and worst < _FILL_FLOOR:
        return None
    if math.isfinite(mean) and mean < _MIN_FILL:
        return None
    by_center = {peak[0]: peak for peak in peaks}
    return [by_center[ordered[column]] for column in kept]


def _line_gutters(boxes: Sequence[BBox]) -> list[tuple[float, float]]:
    """List gaps no box spans, with ``MIN_LINES_PER_SIDE`` runs on each side."""
    ordered = sorted(boxes, key=lambda box: box[0])
    gaps: list[tuple[float, float]] = []
    covered = ordered[0][2] if ordered else 0.0
    for position, box in enumerate(ordered[1:], start=1):
        if (
            box[0] - covered >= MIN_V_VALLEY_PT
            and position >= MIN_LINES_PER_SIDE
            and len(ordered) - position >= MIN_LINES_PER_SIDE
        ):
            gaps.append((covered, box[0]))
        covered = max(covered, box[2])
    return gaps


def _band_boxes(boxes: Sequence[BBox], top: float, bottom: float) -> list[BBox]:
    return [box for box in boxes if top <= (box[1] + box[3]) * 0.5 <= bottom]


def _stacks_columns(
    boxes: Sequence[BBox],
    stack: Sequence[tuple[float, float, float, float]],
    neighbour: tuple[float, float, float, float],
) -> bool:
    """Tell whether a wide stack and its neighbour share a column gutter.

    A real banner has a run crossing every interior x. Wide bands that merely
    union side-by-side column runs leave a gap no box spans, and the band
    across the would-be cut keeps part of that gap open too. The peer
    (opendataloader ``XYCutPlusPlusSorter.recursiveSegment``) has no banner
    cut and lets the vertical gutter win, so a cut here would split columns.
    """
    inside = _band_boxes(boxes, stack[0][0], stack[-1][1])
    beside = _line_gutters(_band_boxes(boxes, neighbour[0], neighbour[1]))
    return any(
        min(hi, other_hi) - max(lo, other_lo) >= MIN_V_VALLEY_PT
        for lo, hi in _line_gutters(inside)
        for other_lo, other_hi in beside
    )


def _banner_cut(forest: Forest, node: Node) -> _Cut | None:
    x0, y0, x1, y1 = node.bbox
    if x1 - x0 <= _MIN_EXTENT_PT or len(node.runs) < 2:
        return None
    tol = _band_tol(forest.scale)
    clearance = max(_BANNER_CLEARANCE_FACTOR * forest.scale, _MIN_CLEARANCE_PT)
    threshold = BANNER_WIDTH_FRACTION * (x1 - x0)
    # Each barrier joins the y-bands as one whole box (clipped to the node), so
    # a banner cut always falls in a gap between bands and never inside one.
    boxes = [forest.runs[index].bbox for index in node.runs]
    for index in node.barriers:
        box = forest.barriers[index].bbox
        clipped = (max(box[0], x0), max(box[1], y0), min(box[2], x1), min(box[3], y1))
        if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
            boxes.append(clipped)
    bands: list[tuple[float, float, float, float]] = []
    for box in sorted(boxes, key=lambda item: item[1]):
        if bands:
            top, bottom, left, right = bands[-1]
            center = (top + bottom) * 0.5
            if abs(box[1] - center) <= tol or box[1] <= bottom + tol:
                bands[-1] = (
                    min(top, box[1]),
                    max(bottom, box[3]),
                    min(left, box[0]),
                    max(right, box[2]),
                )
                continue
        bands.append((box[1], box[3], box[0], box[2]))
    wide = [band[3] - band[2] >= threshold for band in bands]
    cursor = 0
    while cursor < len(bands):
        if not wide[cursor]:
            cursor += 1
            continue
        end = cursor
        while (
            end + 1 < len(bands)
            and wide[end + 1]
            and bands[end + 1][0] - bands[end][1] < clearance
        ):
            end += 1
        top = bands[cursor][0]
        bottom = bands[end][1]
        above = bands[cursor - 1][1] if cursor > 0 else None
        below = bands[end + 1][0] if end + 1 < len(bands) else None
        neighbour: tuple[float, float, float, float] | None = None
        if below is not None or above is not None:
            # The neighbour spans the wide bands the clearance connects, as the
            # stack does, so one row never stands in for a whole paragraph.
            first = last = end + 1 if below is not None else cursor - 1
            while (
                last + 1 < len(bands)
                and below is not None
                and wide[last + 1]
                and bands[last + 1][0] - bands[last][1] < clearance
            ):
                last += 1
            while (
                first > 0
                and below is None
                and wide[first - 1]
                and bands[first][0] - bands[first - 1][1] < clearance
            ):
                first -= 1
            neighbour = (
                bands[first][0],
                bands[last][1],
                min(band[2] for band in bands[first : last + 1]),
                max(band[3] for band in bands[first : last + 1]),
            )
        if neighbour is not None and _stacks_columns(
            boxes, bands[cursor : end + 1], neighbour
        ):
            cursor = end + 1
            continue
        if (above is None or top - above >= clearance) and (
            below is None or below - bottom >= clearance
        ):
            if below is not None:
                position = (bottom + below) * 0.5
            elif above is not None:
                position = (above + top) * 0.5
            else:
                cursor = end + 1
                continue
            if position > y0 + _MIN_EXTENT_PT and position < y1 - _MIN_EXTENT_PT:
                return _Cut("h", position, math.inf, False)
        cursor = end + 1
    return None


def _column_gutter_x(forest: Forest, runs: Sequence[int], bbox: BBox) -> float | None:
    node = Node(tuple(runs), (), bbox)
    direct = density_cut(forest, node, "v")
    if direct is not None:
        return direct.position
    probe, _ = _column_probe(forest, node)
    return probe.position if probe is not None else None


def _partition(
    forest: Forest, node: Node, cut: _Cut
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
    left_runs: list[int] = []
    right_runs: list[int] = []
    if cut.histogram:
        bands = _bands(forest, node.runs)
        rows = 0
        straddling = 0
        for band in bands:
            has_left = any(forest.runs[i].bbox[0] < cut.position for i in band)
            has_right = any(forest.runs[i].bbox[0] >= cut.position for i in band)
            # A barrier beside the row occupies the side it reaches, so a figure
            # holding one column does not dilute the census (scoped input
            # translation of the peer's text-only census).
            top = min(forest.runs[i].bbox[1] for i in band)
            bottom = max(forest.runs[i].bbox[3] for i in band)
            for barrier in node.barriers:
                box = forest.barriers[barrier].bbox
                if box[1] < bottom and box[3] > top:
                    has_left = has_left or box[0] < cut.position
                    has_right = has_right or box[2] > cut.position
            rows += 1
            if has_left and has_right:
                straddling += 1
        if rows > 0 and straddling / rows >= _STRADDLE_FRACTION:
            for index in node.runs:
                (
                    left_runs
                    if forest.runs[index].bbox[0] < cut.position
                    else right_runs
                ).append(index)
        else:
            for band in bands:
                leftmost = min(forest.runs[i].bbox[0] for i in band)
                target = left_runs if leftmost < cut.position else right_runs
                target.extend(band)
    else:
        for index in node.runs:
            box = forest.runs[index].bbox
            middle = (
                (box[1] + box[3]) * 0.5 if cut.axis == "h" else (box[0] + box[2]) * 0.5
            )
            (left_runs if middle < cut.position else right_runs).append(index)
    left_barriers: list[int] = []
    right_barriers: list[int] = []
    for index in node.barriers:
        box = forest.barriers[index].bbox
        if cut.histogram:
            # Histogram cuts place every item by its left x, as for runs above.
            key = box[0]
        elif cut.axis == "h":
            key = (box[1] + box[3]) * 0.5
        else:
            key = (box[0] + box[2]) * 0.5
        (left_barriers if key < cut.position else right_barriers).append(index)
    if (not left_runs and not left_barriers) or (not right_runs and not right_barriers):
        return None
    if len(left_runs) + len(left_barriers) >= len(node.runs) + len(node.barriers):
        return None
    if len(right_runs) + len(right_barriers) >= len(node.runs) + len(node.barriers):
        return None
    return (
        tuple(left_runs),
        tuple(right_runs),
        tuple(left_barriers),
        tuple(right_barriers),
    )


def _split_bbox(bbox: BBox, cut: _Cut) -> tuple[BBox, BBox]:
    x0, y0, x1, y1 = bbox
    if cut.axis == "h":
        return ((x0, y0, x1, cut.position), (x0, cut.position, x1, y1))
    return ((x0, y0, cut.position, y1), (cut.position, y0, x1, y1))


def _spanning_rescue(
    forest: Forest,
    partition: tuple[
        tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
    ],
    left_box: BBox,
    right_box: BBox,
) -> bool:
    left, right, left_barriers, right_barriers = partition
    left_lines = _distinct_lines(forest, left, left_barriers)
    right_lines = _distinct_lines(forest, right, right_barriers)
    thin: tuple[Sequence[int], Sequence[int]] | None = None
    wide: Sequence[int] = ()
    wide_box: BBox = left_box
    if left_lines < MIN_LINES_PER_SIDE and right_lines >= MIN_LINES_PER_SIDE:
        thin, wide, wide_box = ((left, left_barriers), right, right_box)
        thin_lines = left_lines
    elif right_lines < MIN_LINES_PER_SIDE and left_lines >= MIN_LINES_PER_SIDE:
        thin, wide, wide_box = ((right, right_barriers), left, left_box)
        thin_lines = right_lines
    else:
        return False
    extents = [(forest.runs[i].bbox[0], forest.runs[i].bbox[2]) for i in thin[0]] + [
        extent
        for i in thin[1]
        if (extent := forest.barriers[i].text_extent) is not None
    ]
    if not extents or thin_lines > 1:
        return False
    gutter = _column_gutter_x(forest, wide, wide_box)
    if gutter is None:
        return False
    thin_left = min(extent[0] for extent in extents)
    thin_right = max(extent[1] for extent in extents)
    return (
        thin_left < gutter - _GUTTER_CROSS_PT and thin_right > gutter + _GUTTER_CROSS_PT
    )


def _side_evidence(
    forest: Forest, runs: Sequence[int], barriers: Sequence[int]
) -> bool:
    """Return whether one cut side meets the minimum-lines guard.

    liteparse counts distinct lines over the side's items, a table's own
    text lines included; a barrier contributes its contained text lines,
    so a wordless image adds none.
    """
    return _distinct_lines(forest, runs, barriers) >= MIN_LINES_PER_SIDE


def _side_line_tops(
    forest: Forest, runs: Sequence[int], barriers: Sequence[int]
) -> list[float]:
    """Distinct y-band tops over one cut side, within the row y-tolerance."""
    tops = sorted(
        [forest.runs[index].bbox[1] for index in runs]
        + [top for index in barriers for top in forest.barriers[index].line_tops]
    )
    out: list[float] = []
    for top in tops:
        if not out or abs(top - out[-1]) > _band_tol(forest.scale):
            out.append(top)
    return out


def _side_source_lines(forest: Forest, runs: Sequence[int]) -> dict[int, list[Run]]:
    """Group one cut side's owned runs by source line."""
    grouped: dict[int, list[Run]] = {}
    for index in runs:
        run = forest.runs[index]
        grouped.setdefault(run.line_id, []).append(run)
    return grouped


def _run_cells(line: Sequence[Run]) -> int:
    """Count 15-point-gap cells inside one SourceLine slice."""
    ordered = sorted(line, key=lambda run: run.bbox[0])
    cells = 1 if ordered else 0
    for first, second in zip(ordered, ordered[1:], strict=False):
        if second.bbox[0] - first.bbox[2] > _RUN_GAP_PT:
            cells += 1
    return cells


def _union_height(intervals: Sequence[tuple[float, float]]) -> float:
    """Total vertical height of the union of y-intervals."""
    merged: list[tuple[float, float]] = []
    for low, high in sorted(intervals):
        if high <= low:
            continue
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return sum(high - low for low, high in merged)


def is_prose_side(
    forest: Forest,
    runs: Sequence[int],
    line_words: Mapping[int, Sequence[int]],
) -> bool:
    """Port the peer's anti-prose gate onto one cut side (SourceLine slices)."""
    grouped = _side_source_lines(forest, runs)
    if len(grouped) < _PROSE_MIN_LINES or not runs:
        return False
    slices = {line_id: line_words.get(line_id, ()) for line_id in grouped}
    if any(not words for words in slices.values()):
        return False
    width = max(forest.runs[i].bbox[2] for i in runs) - min(
        forest.runs[i].bbox[0] for i in runs
    )
    if width <= 0.0:
        return False
    line_widths = sorted(
        max(run.bbox[2] for run in line) - min(run.bbox[0] for run in line)
        for line in grouped.values()
    )
    if (
        not line_widths
        or line_widths[len(line_widths) // 2] < _PROSE_MIN_WIDTH_FRACTION * width
    ):
        return False
    y_min = min(forest.runs[i].bbox[1] for i in runs)
    y_max = max(forest.runs[i].bbox[3] for i in runs)
    height = max(0.0, y_max - y_min)
    intervals = [
        (min(run.bbox[1] for run in line), max(run.bbox[3] for run in line))
        for line in grouped.values()
    ]
    filled = _union_height(intervals)
    if height <= 0.0 or filled < _PROSE_MIN_FILL * height:
        return False
    tol = _band_tol(forest.scale)
    slice_tops = {
        line_id: min(run.bbox[1] for run in line) for line_id, line in grouped.items()
    }
    split = sum(
        1
        for line_id, line in grouped.items()
        if _run_cells(
            [
                run
                for other_id, other_line in grouped.items()
                if abs(slice_tops[other_id] - slice_tops[line_id]) <= tol
                for run in other_line
            ]
        )
        >= 2
    )
    return split < _PROSE_MAX_SPLIT_FRACTION * len(grouped)


def _merge_test(
    forest: Forest,
    left_runs: Sequence[int],
    right_runs: Sequence[int],
) -> bool:
    """Port the peer's cross-region table re-merge guards (SourceLine slices)."""
    if not left_runs or not right_runs:
        return False
    left_y0 = min(forest.runs[i].bbox[1] for i in left_runs)
    left_y1 = max(forest.runs[i].bbox[3] for i in left_runs)
    right_y0 = min(forest.runs[i].bbox[1] for i in right_runs)
    right_y1 = max(forest.runs[i].bbox[3] for i in right_runs)
    smaller = min(max(0.0, left_y1 - left_y0), max(0.0, right_y1 - right_y0))
    if smaller <= 0.0:
        return False
    overlap = min(left_y1, right_y1) - max(left_y0, right_y0)
    if overlap < _FUSE_MIN_OVERLAP * smaller:
        return False
    left_extent = max(forest.runs[i].bbox[2] for i in left_runs)
    right_extent = min(forest.runs[i].bbox[0] for i in right_runs)
    if right_extent - left_extent < _FUSE_MIN_SEPARATION_PT:
        return False
    left_tops = _side_line_tops(forest, left_runs, ())
    right_tops = _side_line_tops(forest, right_runs, ())
    tol = _band_tol(forest.scale)
    remaining = list(right_tops)
    aligned = 0
    for top in left_tops:
        for index, other in enumerate(remaining):
            if abs(top - other) <= tol:
                aligned += 1
                del remaining[index]
                break
    if aligned < _FUSE_MIN_BASELINES:
        return False
    sparser = min(len(left_tops), len(right_tops))
    if sparser <= 0 or aligned < _FUSE_MIN_COVERAGE * sparser:
        return False
    cells = len(left_runs) + len(right_runs)
    if cells <= 0:
        return False
    long = sum(
        1
        for index in (*left_runs, *right_runs)
        if len(forest.runs[index].word_ids) >= _FUSE_LONG_CELL_WORDS
    )
    return long <= _FUSE_MAX_LONG_CELL_FRACTION * cells


def _cut_verdict(
    forest: Forest,
    left_runs: Sequence[int],
    right_runs: Sequence[int],
    line_words: Mapping[int, Sequence[int]],
) -> str:
    """Fuse, split, or neither for one cut through a projected occurrence."""
    if is_prose_side(forest, left_runs, line_words) or is_prose_side(
        forest, right_runs, line_words
    ):
        return "split"
    if _merge_test(forest, left_runs, right_runs):
        return "fuse"
    return "neither"


def _separated_projected(
    forest: Forest,
    partition: tuple[
        tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
    ],
) -> tuple[int, ...]:
    """Return projected occurrences separated across the cut's two sides."""
    if not forest.projected_row_text:
        return ()
    left_runs, right_runs, _, _ = partition
    if not left_runs or not right_runs:
        return ()
    left_occurrences = {forest.runs[i].occurrence for i in left_runs}
    right_occurrences = {forest.runs[i].occurrence for i in right_runs}
    return tuple(
        sorted((left_occurrences & right_occurrences) & set(forest.projected_row_text))
    )


def _accept_cut(
    forest: Forest,
    node: Node,
    cut: _Cut,
    partition: tuple[
        tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
    ],
    *,
    depth: int,
) -> tuple[Node, Node] | None:
    # Density cuts already skip obstacle-crossing valleys; banner and histogram
    # cuts are exempt from the obstacle check, as in the peer.
    left_runs, right_runs, left_barriers, right_barriers = partition
    left_box, right_box = _split_bbox(node.bbox, cut)
    for occurrence in _separated_projected(forest, partition):
        if cut.axis != "v":
            return None
        occ_left = tuple(
            i for i in left_runs if forest.runs[i].occurrence == occurrence
        )
        occ_right = tuple(
            i for i in right_runs if forest.runs[i].occurrence == occurrence
        )
        verdict = _cut_verdict(forest, occ_left, occ_right, forest.line_words or {})
        # Fuse and neither keep the occurrence whole: veto the cut so the
        # occurrence stays in a single leaf and emits FlowAtomic.
        if verdict != "split":
            return None
    sides_ok = _side_evidence(forest, left_runs, left_barriers) and _side_evidence(
        forest, right_runs, right_barriers
    )
    if cut.axis == "h":
        root_banner = math.isinf(cut.score) and depth == 0 and not cut.histogram
        if not root_banner and not sides_ok:
            if not _spanning_rescue(forest, partition, left_box, right_box):
                return None
    elif not sides_ok:
        return None
    return (
        Node(left_runs, left_barriers, left_box),
        Node(right_runs, right_barriers, right_box),
    )


def _cut_children(
    forest: Forest, node: Node, depth: int
) -> tuple[_Cut, tuple[Node, Node]] | None:
    banner = _banner_cut(forest, node)
    horizontal = density_cut(forest, node, "h")
    vertical = density_cut(forest, node, "v")
    probe, tabular = _column_probe(forest, node)
    early_probe = probe if horizontal is None and vertical is None else None
    if tabular:
        vertical = None
    prefer_h = True
    if horizontal is not None and vertical is not None:
        prefer_h = vertical.score <= horizontal.score * _V_PREFERENCE_MARGIN
    candidates: list[_Cut] = []
    if banner is not None:
        candidates.append(banner)
    if early_probe is not None:
        candidates.append(early_probe)
    if prefer_h:
        candidates.extend(c for c in (horizontal, vertical) if c is not None)
    else:
        candidates.extend(c for c in (vertical, horizontal) if c is not None)
    if probe is not None and not any(item.histogram for item in candidates):
        candidates.append(probe)
    for cut in candidates:
        partition = _partition(forest, node, cut)
        if partition is None:
            continue
        accepted = _accept_cut(forest, node, cut, partition, depth=depth)
        if accepted is not None:
            return cut, accepted
    return None


def _children(forest: Forest, node: Node, depth: int) -> tuple[Node, Node] | None:
    chosen = _cut_children(forest, node, depth)
    return None if chosen is None else chosen[1]


def _y_band_gaps(forest: Forest, node: Node) -> list[tuple[float, float]]:
    """Find peer-sized blank strips using non-wide run boxes as em boxes."""
    boxes = [forest.runs[i].bbox for i in node.runs]
    if not boxes or any(not math.isfinite(box[3]) for box in boxes):
        return []
    wide = _BAND_WIDE_FRACTION * (
        max(box[2] for box in boxes) - min(box[0] for box in boxes)
    )
    intervals = sorted((box[1], box[3]) for box in boxes if box[2] - box[0] <= wide)
    if len(intervals) < _BAND_MIN_INTERVALS:
        return []
    baselines = sorted(bottom for _, bottom in intervals)
    steps = sorted(
        step
        for first, second in zip(baselines, baselines[1:])
        if (step := second - first) > 1.0
    )
    leading = steps[len(steps) // 2] if steps else 12.0
    threshold = max(_BAND_MIN_GAP_PT, _BAND_LEADING_FACTOR * leading)
    gaps: list[tuple[float, float]] = []
    run_bottom = intervals[0][1]
    for top, bottom in intervals[1:]:
        if top - run_bottom >= threshold:
            gaps.append((run_bottom, top))
            run_bottom = bottom
        else:
            run_bottom = max(run_bottom, bottom)
    return gaps


def _band_columns(forest: Forest, node: Node) -> list[Node] | None:
    """Use the existing histogram as the missing peer column detector (D3)."""
    probe, _ = _column_probe(forest, node)
    if probe is None:
        return None
    partition = _partition(forest, node, probe)
    # A text-bearing barrier can satisfy the general cut's side evidence, but
    # column extents and prose validation require actual runs on both sides.
    if partition is None or not partition[0] or not partition[1]:
        return None
    children = _accept_cut(forest, node, probe, partition, depth=1)
    if children is None:
        return None
    columns: list[Node] = []
    for child in children:
        columns.extend(_band_columns(forest, child) or [child])
    return columns


def _column_extent(forest: Forest, node: Node) -> tuple[float, float]:
    """Return the horizontal extent of a column's text runs."""
    return (
        min(forest.runs[i].bbox[0] for i in node.runs),
        max(forest.runs[i].bbox[2] for i in node.runs),
    )


def _columns_have_prose(forest: Forest, columns: Sequence[Node]) -> bool:
    """Port the peer's width, line-fill, leading and item-density guards."""
    for column in columns:
        x0, x1 = _column_extent(forest, column)
        width = x1 - x0
        if width < _BAND_PROSE_MIN_WIDTH_PT:
            return False
        runs = sorted(
            (forest.runs[i] for i in column.runs), key=lambda run: run.bbox[3]
        )
        lines: list[tuple[float, list[Run]]] = []
        for run in runs:
            if lines and abs(lines[-1][0] - run.bbox[3]) < _BAND_PROSE_Y_TOL_PT:
                lines[-1][1].append(run)
            else:
                lines.append((run.bbox[3], [run]))
        if len(lines) < _BAND_PROSE_MIN_LINES:
            return False
        full = best = current = items = 0
        previous_y: float | None = None
        previous_height = 0.0
        for y, line in lines:
            items += len(line)  # No is_script input: every run counts.
            height = max(max(run.bbox[3] - run.bbox[1] for run in line), 1.0)
            if previous_y is not None and abs(previous_y - y) > (
                max(previous_height, height) * _BAND_PROSE_LEADING
            ):
                current = 0
            previous_y, previous_height = y, height
            span = max(run.bbox[2] for run in line) - min(run.bbox[0] for run in line)
            if span >= width * _BAND_PROSE_FILL:
                full += 1
                current += 1
                best = max(best, current)
            else:
                current = 0
        if full / len(lines) < _BAND_PROSE_RATIO and best < _BAND_PROSE_RUN:
            return False
        if items / len(lines) > _BAND_PROSE_MAX_ITEMS:
            return False
    return True


def _column_gutters(forest: Forest, columns: Sequence[Node]) -> list[float]:
    """Return gutter midpoints between adjacent text extents."""
    extents = [_column_extent(forest, column) for column in columns]
    return [(left[1] + right[0]) / 2 for left, right in zip(extents, extents[1:])]


def _columns_match(first: Sequence[float], second: Sequence[float]) -> bool:
    """Match nonempty gutter sets against the peer's shared tolerance."""
    return (
        bool(first)
        and len(first) == len(second)
        and all(
            abs(left - right) <= GUTTER_TOLERANCE_PT
            for left, right in zip(first, second)
        )
    )


def _band_nodes(forest: Forest, root: Node) -> list[Node] | None:
    """Plan page-root bands, retaining peer guards and departures D1-D3."""
    if forest.has_table or forest.has_chart or len(root.runs) < _BAND_MIN_RUNS:
        return None
    gaps = _y_band_gaps(forest, root)
    if not gaps:
        return None

    def centre(box: BBox) -> float:
        return (box[1] + box[3]) / 2

    edges = [root.bbox[1], *((low + high) / 2 for low, high in gaps), root.bbox[3]]
    last = len(edges) - 2
    nodes: list[Node] = []
    plans: list[list[float]] = []
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        runs = tuple(
            i
            for i in root.runs
            if (centre(forest.runs[i].bbox) >= low or index == 0)
            and (centre(forest.runs[i].bbox) < high or index == last)
        )
        barriers = tuple(
            i
            for i in root.barriers
            if (centre(forest.barriers[i].bbox) >= low or index == 0)
            and (centre(forest.barriers[i].bbox) < high or index == last)
        )
        node = Node(runs, barriers, (root.bbox[0], low, root.bbox[2], high))
        nodes.append(node)
        columns = _band_columns(forest, node) if runs else None
        plans.append(
            _column_gutters(forest, columns)
            if columns is not None and _columns_have_prose(forest, columns)
            else []
        )
    page_columns = _band_columns(forest, root)
    page_gutters = _column_gutters(forest, page_columns) if page_columns else []
    # D1: our page histogram is not PI detect_columns; compare gutter positions too.
    if not any(plan and not _columns_match(plan, page_gutters) for plan in plans):
        return None
    merged = [[nodes[0]]]
    anchors = [plans[0]]
    for index in range(1, len(nodes)):
        plan = plans[index]
        low, high = gaps[index - 1]
        gap_has_content = any(
            low < centre(forest.runs[i].bbox) < high for i in root.runs
        ) or any(
            forest.barriers[i].text_extent is not None
            and low < centre(forest.barriers[i].bbox) < high
            for i in root.barriers
        )
        if plan and _columns_match(anchors[-1], plan) and not gap_has_content:
            merged[-1].append(nodes[index])
        elif not plan:
            # D2: no page-level PI columns to fall back to; retain the prior group.
            merged[-1].append(nodes[index])
            anchors[-1] = []
        else:
            merged.append([nodes[index]])
            anchors.append(plan)
    if len(merged) < 2:
        return None
    groups = [
        Node(
            tuple(i for node in group for i in node.runs),
            tuple(i for node in group for i in node.barriers),
            (root.bbox[0], group[0].bbox[1], root.bbox[2], group[-1].bbox[3]),
        )
        for group in merged
    ]
    if any(not group.runs and not group.barriers for group in groups):
        return None
    for index in range(len(groups) - 1):
        above = tuple(i for group in groups[: index + 1] for i in group.runs)
        below = tuple(i for group in groups[index + 1 :] for i in group.runs)
        if _separated_projected(forest, (above, below, (), ())):
            return None
    return groups


def _leaves_below(forest: Forest, root: Node, depth: int) -> list[Node]:
    ordered: list[Node] = []
    stack: list[tuple[Node, int]] = [(root, depth)]
    while stack:
        node, depth = stack.pop()
        if len(node.runs) <= _STOP_ITEMS or depth >= _MAX_DEPTH:
            ordered.append(node)
            continue
        children = _children(forest, node, depth)
        if children is None:
            ordered.append(node)
            continue
        first, second = children
        stack.append((second, depth + 1))
        stack.append((first, depth + 1))
    return ordered


def _leaves(forest: Forest, root: Node) -> list[Node]:
    groups = _band_nodes(forest, root)
    if groups is None:
        return _leaves_below(forest, root, 0)
    boxes = [forest.runs[i].bbox for i in root.runs]
    wide = _BAND_WIDE_FRACTION * (
        max(box[2] for box in boxes) - min(box[0] for box in boxes)
    )
    ordered: list[Node] = []
    for group in groups:
        body_boxes = [
            forest.runs[i].bbox
            for i in group.runs
            if forest.runs[i].bbox[2] - forest.runs[i].bbox[0] <= wide
        ]
        top = min((box[1] for box in body_boxes), default=-math.inf)
        bottom = max((box[3] for box in body_boxes), default=math.inf)
        before_runs = tuple(i for i in group.runs if forest.runs[i].bbox[3] <= top)
        after_runs = tuple(i for i in group.runs if forest.runs[i].bbox[1] >= bottom)
        outside_runs = set(before_runs + after_runs)
        core_runs = tuple(i for i in group.runs if i not in outside_runs)
        if _separated_projected(
            forest, (before_runs, core_runs + after_runs, (), ())
        ) or _separated_projected(
            forest, (before_runs + core_runs, after_runs, (), ())
        ):
            before_runs = after_runs = ()
            core_runs = group.runs
        core = Node(core_runs, group.barriers, group.bbox)
        columns = _band_columns(forest, core) if core.runs else None
        if columns is not None and _columns_have_prose(forest, columns):
            # The peer emits spanning text above/below all column bodies.
            # Keep wide runs out of the body envelope and column histogram;
            # atomic text needs the same explicit ownership at either edge.
            before = tuple(
                i
                for i in group.barriers
                if forest.barriers[i].text_extent is not None
                and forest.barriers[i].bbox[3] <= top
            )
            after = tuple(
                i
                for i in group.barriers
                if forest.barriers[i].text_extent is not None
                and forest.barriers[i].bbox[1] >= bottom
            )
            outside = set(before + after)
            if before_runs or before:
                ordered.extend(
                    _leaves_below(forest, Node(before_runs, before, group.bbox), 1)
                )
            for column in columns:
                column = Node(
                    column.runs,
                    tuple(i for i in column.barriers if i not in outside),
                    column.bbox,
                )
                ordered.extend(_leaves_below(forest, column, 2))
            if after_runs or after:
                ordered.extend(
                    _leaves_below(forest, Node(after_runs, after, group.bbox), 1)
                )
        else:
            ordered.extend(_leaves_below(forest, group, 1))
    return ordered


def _leaf_entries(forest: Forest, node: Node) -> tuple[FlowEntry, ...]:
    by_line: dict[int, list[Run]] = {}
    for index in node.runs:
        run = forest.runs[index]
        by_line.setdefault(run.line_id, []).append(run)
    fragments: list[tuple[float, float, int, int, FlowFragment]] = []
    for line_id, runs in by_line.items():
        ordered = sorted(runs, key=lambda run: (run.bbox[0], run.source_index))
        current: list[Run] = []
        for run in ordered:
            if current:
                previous = current[-1]
                adjacent = run.source_index == previous.source_index + len(
                    previous.word_ids
                )
                same_owner = run.occurrence == previous.occurrence
                if not (adjacent and same_owner):
                    fragments.append(_fragment(line_id, current))
                    current = []
            current.append(run)
        if current:
            fragments.append(_fragment(line_id, current))
    atomics = [_atomic_entry(forest.barriers[index]) for index in node.barriers]
    return tuple(
        entry
        for _, _, _, _, entry in sorted(fragments + atomics, key=lambda item: item[:4])
    )


def _fragment(
    line_id: int, runs: list[Run]
) -> tuple[float, float, int, int, FlowFragment]:
    ids = tuple(word_id for run in runs for word_id in run.word_ids)
    box = bbox_union([run.bbox for run in runs])
    occurrence = runs[0].occurrence
    source_index = min(run.source_index for run in runs)
    return (
        box[1],
        box[0],
        source_index,
        occurrence,
        FlowFragment(
            occurrence, line_id, ids, run_word_ids=tuple(run.word_ids for run in runs)
        ),
    )


def _atomic_entry(
    barrier: _Barrier,
) -> tuple[float, float, int, int, FlowAtomic | FlowFragment]:
    return (
        barrier.bbox[1],
        barrier.bbox[0],
        barrier.source_index,
        barrier.occurrence,
        barrier.fragment or FlowAtomic(barrier.occurrence),
    )


def build_flow(analysis: PageAnalysis) -> FlowLayout:
    """Build the staged flow layout for one analyzed page.

    Ordinary prose runs enter the guarded cutter; every other terminal result
    stays an atomic barrier. Invalid geometry keeps terminal traversal order
    with every word retained.
    """
    forest = build_forest(analysis)
    leaves = terminal_results(analysis.results)
    if forest is None:
        return _traversal_flow(analysis, leaves)
    if not forest.runs and not forest.barriers:
        return FlowLayout(())
    boxes = [run.bbox for run in forest.runs] + [item.bbox for item in forest.barriers]
    # liteparse ``xy_root_bbox``: the item union, origin clamped at 0 and at
    # least 1 pt on each axis; never clamped down to the page size.
    left, top, right, bottom = bbox_union(boxes)
    left, top = max(left, 0.0), max(top, 0.0)
    root = Node(
        tuple(range(len(forest.runs))),
        tuple(range(len(forest.barriers))),
        (left, top, max(right, left + 1.0), max(bottom, top + 1.0)),
    )
    ordered: list[FlowLeaf] = []
    for node in _leaves(forest, root):
        entries = _leaf_entries(forest, node)
        fragments = sum(isinstance(entry, FlowFragment) for entry in entries)
        ordered.append(FlowLeaf(entries, fragments > 1))
    single = {
        occurrence
        for occurrence in forest.projected_row_text
        if len(
            {
                leaf_no
                for leaf_no, leaf in enumerate(ordered)
                for entry in leaf.entries
                if isinstance(entry, FlowFragment) and entry.occurrence == occurrence
            }
        )
        <= 1
    }
    collapsed: list[FlowLeaf] = []
    for leaf in ordered:
        kept: list[FlowEntry] = []
        for entry in leaf.entries:
            if isinstance(entry, FlowFragment) and entry.occurrence in single:
                if not any(
                    isinstance(item, FlowAtomic) and item.occurrence == entry.occurrence
                    for item in kept
                ):
                    kept.append(FlowAtomic(entry.occurrence))
                continue
            kept.append(entry)
        fragments = sum(isinstance(entry, FlowFragment) for entry in kept)
        collapsed.append(FlowLeaf(tuple(kept), fragments > 1))
    return FlowLayout(tuple(collapsed), forest.projected_row_text - single)


def _traversal_flow(analysis: PageAnalysis, leaves: list[RegionResult]) -> FlowLayout:
    words = {word.id: word for word in analysis.text.words}
    entries: list[FlowEntry] = []
    for occurrence, result in enumerate(leaves):
        if eligible_prose(result):
            by_line: dict[int, list[int]] = {}
            for row in result.text_rows:
                for word_id in row:
                    word = words.get(word_id)
                    if word is not None:
                        by_line.setdefault(word.line_id, []).append(word_id)
            for line_id in sorted(by_line):
                ids = tuple(sorted(by_line[line_id]))
                entries.append(
                    FlowFragment(occurrence, line_id, ids, "invalid_geometry")
                )
        else:
            entries.append(FlowAtomic(occurrence))
    if not entries:
        return FlowLayout(())
    fragments = sum(isinstance(entry, FlowFragment) for entry in entries)
    return FlowLayout((FlowLeaf(tuple(entries), fragments > 1),))


__all__ = ["build_flow"]
