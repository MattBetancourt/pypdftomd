"""Split aligned blocks into ordered bands and validated columns before region interpretation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.reading_order import terminal_results
from pypdftomd.region_interpretation import interpret_region
from pypdftomd.text_flow import (
    BANNER_WIDTH_FRACTION,
    MIN_LINES_PER_SIDE,
    MIN_V_VALLEY_PT,
    column_parts,
    is_prose_side,
    page_early_forest,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        PageGeometry,
        PageText,
        Region,
        RegionResult,
        TextLine,
        Word,
    )
    from pypdftomd.text_flow import (
        ColumnCut,
        ColumnPart,
        Forest,
        Node,
        Run,
    )

_COLUMN_OBSTACLE_KINDS: Final = ("figure", "chart", "ruled_frame")
_COLUMN_MIN_HALF_WORDS: Final = 2


def index_lines_by_word(lines: Sequence[TextLine]) -> dict[int, tuple[int, ...]]:
    """Index each word id to the positions of the source lines that hold it."""
    held: dict[int, list[int]] = {}
    for position, line in enumerate(lines):
        for word_id in line.word_ids:
            held.setdefault(word_id, []).append(position)
    return {word_id: tuple(positions) for word_id, positions in held.items()}


def region_line_views(
    lines: Sequence[TextLine],
    owned_ids: set[int],
    word_boxes: Mapping[int, BBox],
    line_index: Mapping[int, tuple[int, ...]],
) -> dict[int, TextLine]:
    """Return each line holding an owned word, restricted to external words."""
    affected = sorted({i for word_id in owned_ids for i in line_index.get(word_id, ())})
    return {
        position: _restricted_line(lines[position], owned_ids, word_boxes)
        for position in affected
    }


def _restricted_line(
    line: TextLine, removed: set[int], word_boxes: Mapping[int, BBox]
) -> TextLine:
    kept = tuple(i for i in line.word_ids if i not in removed)
    return replace(
        line,
        word_ids=kept,
        bbox=bbox_union(word_boxes[i] for i in kept) if kept else line.bbox,
    )


def column_part_lines(
    lines: Sequence[TextLine],
    owned_ids: set[int],
    part_ids: set[int],
    word_boxes: Mapping[int, BBox],
    line_index: Mapping[int, tuple[int, ...]],
    region_views: Mapping[int, TextLine],
) -> tuple[TextLine, ...]:
    """Subtract other parts of this region, preserving external-owner vetoes.

    Source line ids and external word ids survive. A restricted line's bbox
    is the union of its remaining words; empty views are never consulted by
    a nonempty part's interpreter. ``region_views`` holds the page-level
    restriction to the region's external words; only lines that hold this
    part's words differ from it.
    """
    views = list(lines)
    for position, view in region_views.items():
        views[position] = view
    other_part_ids = owned_ids - part_ids
    for position in sorted(
        {i for word_id in part_ids for i in line_index.get(word_id, ())}
    ):
        line = lines[position]
        if other_part_ids.intersection(line.word_ids):
            views[position] = _restricted_line(line, other_part_ids, word_boxes)
        else:
            views[position] = line
    return tuple(views)


def _column_side_holds(
    words: Sequence[Word], line_index: Mapping[int, tuple[int, ...]]
) -> bool:
    """Return whether one cut side keeps 2+ words across 2+ distinct lines.

    Distinct lines are counted through ``TextLine.word_ids``: a source line
    counts when it holds at least one of the side's words.
    """
    if len(words) < _COLUMN_MIN_HALF_WORDS:
        return False
    holding = {i for word in words for i in line_index.get(word.id, ())}
    return len(holding) >= MIN_LINES_PER_SIDE


def _band_extent(band: Sequence[Word]) -> tuple[float, float, float, float]:
    """Return a band's left, right, lowest bottom and highest top edges."""
    return (
        min(word.bbox[0] for word in band),
        max(word.bbox[2] for word in band),
        min(word.bbox[3] for word in band),
        max(word.bbox[1] for word in band),
    )


def _column_bands(words: Sequence[Word], obstacles: Sequence[BBox]) -> list[list[Word]]:
    """Separate words above and below a spanning, word-free drawn obstacle.

    This happens before interpretation: a surrounding aligned block cannot
    later become one projected atomic occurrence crossing its own figure.
    Each band keeps its extent, so an obstacle only rescans bands it can cut.
    """
    bands = [(list(words), _band_extent(words))] if words else []
    for box in sorted(obstacles, key=lambda item: (item[1], item[0])):
        separated: list[tuple[list[Word], tuple[float, float, float, float]]] = []
        for band, extent in bands:
            left, right, lowest_bottom, highest_top = extent
            overlap = min(right, box[2]) - max(left, box[0])
            if (
                lowest_bottom <= box[1]
                and highest_top >= box[3]
                and overlap >= BANNER_WIDTH_FRACTION * (right - left)
            ):
                above = [word for word in band if word.bbox[3] <= box[1]]
                below = [word for word in band if word.bbox[1] >= box[3]]
                if len(above) + len(below) == len(band):
                    separated.append((above, _band_extent(above)))
                    separated.append((below, _band_extent(below)))
                    continue
            separated.append((band, extent))
        bands = separated
    return [band for band, _ in bands]


@dataclass(frozen=True, slots=True)
class _IndexedWalk:
    """A column walk with an index from each word id to the parts holding it."""

    parts: tuple[ColumnPart, ...]
    owners: Mapping[int, tuple[int, ...]]


def _indexed_walk(walk: Sequence[ColumnPart]) -> _IndexedWalk:
    owners: dict[int, list[int]] = {}
    for position, part in enumerate(walk):
        for side in part.sides:
            for word_id in side:
                owners.setdefault(word_id, []).append(position)
    return _IndexedWalk(
        tuple(walk), {word_id: tuple(sorted(set(p))) for word_id, p in owners.items()}
    )


def _column_groups(
    words: Sequence[Word],
    walk: _IndexedWalk,
    line_index: Mapping[int, tuple[int, ...]],
) -> list[list[list[Word]]]:
    """Intersect a validated page or local walk with one region's owned words."""
    members: dict[int, list[Word]] = {}
    for word in words:
        for position in walk.owners.get(word.id, ()):
            members.setdefault(position, []).append(word)
    grouped: list[list[list[Word]]] = []
    for position in sorted(members):
        part = walk.parts[position]
        held = members[position]
        sides = [[word for word in held if word.id in side] for side in part.sides]
        if len(sides) > 1 and all(
            _column_side_holds(side, line_index) for side in sides
        ):
            grouped.append(sides)
            continue
        band_ids = frozenset().union(*part.sides)
        if kept := [word for word in held if word.id in band_ids]:
            grouped.append([kept])
    return grouped


def column_splits(
    regions: Sequence[Region],
    by_owner: dict[int, list[Word]],
    text: PageText,
    geometry: PageGeometry,
    originals: Mapping[int, RegionResult] | None = None,
    *,
    global_splits: dict[int, tuple[tuple[Region, list[Word]], ...]] | None = None,
) -> dict[int, tuple[tuple[Region, list[Word]], ...]]:
    """Replace aligned blocks with flat ordered bands and validated columns.

    Preserve every decomposition admitted by the original page-global PI
    route before trying a local forest. An unsplit non-table aligned block's
    fallback forest uses its owned words and drawn obstacles in its vertical
    span, so unrelated prose cannot suppress a newly supported gutter. Intersect
    those whole-run parts with one region's owned words; a split stands only
    when each column keeps two words across two source lines. Part bboxes are
    word unions. Regions with no qualifying split stay whole, and ruled frames
    are never split. Only parts of this region may leave its source-line view.
    """
    obstacles = [
        region.bbox for region in regions if region.kind in _COLUMN_OBSTACLE_KINDS
    ]
    line_index = index_lines_by_word(text.lines)
    baselines = {line.id: line.baseline for line in text.lines}
    line_words = {line.id: line.word_ids for line in text.lines}
    positions = {
        word_id: position
        for line in text.lines
        for position, word_id in enumerate(line.word_ids)
    }
    page_bbox = (0.0, 0.0, geometry.width, geometry.height)
    next_id = max([region.id for region in regions] + [len(geometry.images) - 1]) + 1
    edge: dict[int, tuple[tuple[Region, list[Word]], ...]] = {}
    global_words = [
        word
        for region in regions
        if region.kind in ("prose", "aligned_block")
        for word in by_owner.get(region.id, ())
    ]
    global_forest = page_early_forest(
        global_words,
        text.lines,
        obstacles,
        page_bbox,
        positions=positions,
        line_words=line_words,
    )
    compatibility_walk = _indexed_walk(
        column_parts(
            global_forest,
            column_cut_validator(
                {word.id: word.text for word in global_words},
                baselines,
                frozenset(word.id for word in global_words if word.script == "base"),
                allow_lp_prose=False,
                legacy_membership=True,
            ),
        )
        if global_forest is not None
        else ()
    )
    legacy: dict[int, tuple[tuple[Region, list[Word]], ...]] = {}
    for region in regions:
        if region.kind != "aligned_block":
            continue
        owned = by_owner.get(region.id, ())
        grouped = _column_groups(owned, compatibility_walk, line_index)
        if not any(len(group) > 1 for group in grouped):
            continue
        if sum(len(side) for group in grouped for side in group) != len(owned):
            continue
        built: list[tuple[Region, list[Word]]] = []
        for group in grouped:
            for part_words in group:
                built.append(
                    (
                        region.with_bbox(
                            bbox_union(word.bbox for word in part_words), id=next_id
                        ),
                        part_words,
                    )
                )
                next_id += 1
        legacy[region.id] = tuple(built)
    if global_splits is not None:
        global_splits.update(legacy)
    for region in regions:
        if region.kind != "aligned_block":
            continue
        owned = by_owner.get(region.id, ())
        original = originals.get(region.id) if originals is not None else None
        if original is None:
            original = interpret_region(region, owned, text.lines, geometry)
        # An admitted table may use only the original page-global PI path,
        # including its membership veto. This preserves existing prose cuts
        # without expanding them through the new local/short-column route.
        admitted_table = any(
            result.table is not None for result in terminal_results((original,))
        )
        if admitted_table:
            if region.id in legacy:
                edge[region.id] = legacy[region.id]
            continue
        local_obstacles = [
            box
            for box in obstacles
            if box[1] < region.bbox[3] and box[3] > region.bbox[1]
        ]
        # A word-free drawn obstacle establishes a band boundary before either
        # column route. Admitted tables retain the original compatibility path.
        bands = _column_bands(owned, local_obstacles)
        if len(bands) == 1 and region.id in legacy:
            edge[region.id] = legacy[region.id]
            continue
        grouped: list[list[list[Word]]] = []
        for band in bands:
            global_groups = _column_groups(band, compatibility_walk, line_index)
            if any(len(group) > 1 for group in global_groups):
                grouped.extend(global_groups)
                continue
            band_top = min(w.bbox[1] for w in band)
            band_bottom = max(w.bbox[3] for w in band)
            band_obstacles = [
                box
                for box in local_obstacles
                if box[1] < band_bottom and box[3] > band_top
            ]
            forest = page_early_forest(
                band,
                text.lines,
                band_obstacles,
                page_bbox,
                positions=positions,
                line_words=line_words,
            )
            if forest is None:
                grouped.append([band])
                continue
            accept = column_cut_validator(
                {word.id: word.text for word in band},
                baselines,
                frozenset(word.id for word in band if word.script == "base"),
            )
            walk = _indexed_walk(column_parts(forest, accept))
            grouped.extend(_column_groups(band, walk, line_index))
        if len(bands) < 2 and not any(len(group) > 1 for group in grouped):
            continue
        if sum(len(side) for group in grouped for side in group) != len(owned):
            continue
        built = []
        reusable = {
            frozenset(word.id for word in words): part
            for part, words in legacy.get(region.id, ())
        }
        for group in grouped:
            for part_words in group:
                part_region = reusable.get(frozenset(word.id for word in part_words))
                if part_region is None:
                    part_region = region.with_bbox(
                        bbox_union(word.bbox for word in part_words), id=next_id
                    )
                    next_id += 1
                built.append((part_region, part_words))
        edge[region.id] = tuple(built)
    return edge


# Complete pdf-inspector prose evidence (ef52f77 layout.rs L478-L641).
# Applying it before table typing to LP cuts is a local hybrid departure.
_PI_LINE_TOL_PT: Final = 3.0
_PI_MIN_COLUMN_WIDTH_PT: Final = 120.0
_PI_MIN_PROSE_LINES: Final = 8
_PI_LINE_FILL: Final = 0.45
_PI_MIN_PROSE_RATIO: Final = 0.40
_PI_MIN_PROSE_RUN: Final = 6
_PI_MAX_LEADING_FACTOR: Final = 2.5
_PI_MAX_ITEMS_PER_LINE: Final = 3.5
_PI_MARKER_FRACTION: Final = 0.8
_PI_LIST_MARKERS: Final = frozenset("•●○◦▪▫◆◇■□")


def column_cut_validator(
    word_texts: Mapping[int, str],
    baselines: Mapping[int, float],
    base_word_ids: frozenset[int],
    *,
    allow_lp_prose: bool = True,
    legacy_membership: bool = False,
) -> Callable[[Forest, Sequence[Node], Sequence[float], Sequence[ColumnCut]], bool]:
    """Translate PI's complete prose gate and list-marker veto onto LP runs.

    PI source: ef52f77 ``layout.rs`` L478-L641, L798-L818. Items are our
    same-source-line runs; baseline and script status come from their words.
    A mixed base/script run counts as one item, a script-only run as zero.
    Slot edges are gutters with the participating items' outer x extent.
    Membership is the actual LP partition, including histogram band voting.
    PI's original eight-line/120 pt path stays available. When no original
    terminal table was admitted, short/narrow columns on clean density cuts
    may instead use LP's complete anti-prose gate, including its three-line
    minimum and relative width/fill guards. Histogram cuts keep the PI path.
    This is a conservative pre-table hybrid, not PI's post-table pipeline.
    """

    def run_y(run: Run) -> float:
        return baselines.get(run.line_id, run.bbox[3])

    def is_list_marker_column(runs: Sequence[Run]) -> bool:
        if not runs:
            return False
        markers = 0
        for run in runs:
            text = " ".join(word_texts.get(i, "") for i in run.word_ids).strip()
            if len(text) == 1 and text in _PI_LIST_MARKERS:
                markers += 1
        return markers / len(runs) >= _PI_MARKER_FRACTION

    def accept(
        forest: Forest,
        columns: Sequence[Node],
        edges: Sequence[float],
        cuts: Sequence[ColumnCut],
    ) -> bool:
        indices = [i for column in columns for i in column.runs]
        if len(indices) != len(set(indices)):
            return False
        clean_density = allow_lp_prose and bool(cuts)
        for split in cuts:
            first, second = split.first, split.second
            smaller = min((first, second), key=lambda column: len(column.runs))
            if is_list_marker_column([forest.runs[i] for i in smaller.runs]):
                return False
            gap = min(
                (forest.runs[i].bbox[0] for i in second.runs), default=-math.inf
            ) - max((forest.runs[i].bbox[2] for i in first.runs), default=math.inf)
            clean_density &= not split.cut.histogram and gap >= MIN_V_VALLEY_PT
        for column, left, right in zip(columns, edges, edges[1:], strict=False):
            width = right - left
            assigned = column.runs
            if legacy_membership and {
                i
                for i in indices
                if left
                <= (forest.runs[i].bbox[0] + forest.runs[i].bbox[2]) / 2
                <= right
            } != set(assigned):
                return False
            grouped: list[list[Run]] = []
            for item in sorted((forest.runs[i] for i in assigned), key=run_y):
                if (
                    not grouped
                    or abs(run_y(item) - run_y(grouped[-1][0])) >= _PI_LINE_TOL_PT
                ):
                    grouped.append([])
                grouped[-1].append(item)
            if width < _PI_MIN_COLUMN_WIDTH_PT or len(grouped) < _PI_MIN_PROSE_LINES:
                if not clean_density or not is_prose_side(
                    forest, column.runs, forest.line_words or {}
                ):
                    return False
            full = current = best = item_count = 0
            previous: tuple[float, float] | None = None
            for line in grouped:
                y = run_y(line[0])
                height = max(1.0, *(item.bbox[3] - item.bbox[1] for item in line))
                if (
                    previous is not None
                    and abs(y - previous[0])
                    > max(height, previous[1]) * _PI_MAX_LEADING_FACTOR
                ):
                    current = 0
                previous = y, height
                item_count += sum(
                    bool(base_word_ids.intersection(item.word_ids)) for item in line
                )
                span = max(
                    0.0,
                    min(right, max(item.bbox[2] for item in line))
                    - max(left, min(item.bbox[0] for item in line)),
                )
                if span >= width * _PI_LINE_FILL:
                    full += 1
                    current += 1
                    best = max(best, current)
                else:
                    current = 0
            if full / len(grouped) < _PI_MIN_PROSE_RATIO and best < _PI_MIN_PROSE_RUN:
                return False
            if item_count / len(grouped) > _PI_MAX_ITEMS_PER_LINE:
                return False
        return True

    return accept
