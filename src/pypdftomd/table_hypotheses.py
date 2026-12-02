# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Build region-local table hypotheses from rules, gutters and baselines.

No PDF objects or legacy table finder enter this stage. Word ids stay attached
to cells until every geometric and ownership check has passed.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.layout_cuts import GUTTER_EM
from pypdftomd.links import join_inline, word_inline
from pypdftomd.page_model import InlineText, TableGrid
from pypdftomd.table_continuations import (
    ASCII_DIGITS,
    bare_integer_under_no_letters,
    is_value_like,
    merge_continuations,
    soft_wrap,
)
from pypdftomd.table_tracks import (
    TABLE_MIN_COLUMNS,
    TABLE_TRACK_TOLERANCE_PT,
    HeaderMisaligned,
    adjacent,
    assign_tracks,
    cell_span,
    column_spans,
    extents_adjacent,
    match_track,
    seed_tracks,
    split_row_cells,
    track_column,
)
from pypdftomd.track_runs import header_start
from pypdftomd.vector_grid import chart_signals, page_drawn_rules

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Set

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        AbstentionReason,
        PageGeometry,
        Region,
        Rule,
        TextLine,
        Word,
    )

# Same baseline grouping and rule snapping definitions as region typing.
_ROW_TOLERANCE: Final = 0.5
_RULE_JOIN_PT: Final = 3.0
# Partial-row spacing, ported from Liteparse (run-llama/liteparse commit
# 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e, crates/liteparse/src/markdown_layout/
# tables.rs L1296-1349). Both are multiples of the row line height, which is
# the larger of the two physical row heights and 1.0 pt.
# A multi-cell row at least this far below the previous row's bottom is sparse.
_SPARSE_ROW_GAP: Final = 0.5
# A partial row within this top-to-top pitch of the previous row wraps into it.
_WRAP_PITCH: Final = 1.5
# Row floor (prose-rejection.md S3.1-S3.2; LP L7-L11, L1411-L1415).
TABLE_MIN_ROWS: Final = 2
# Row-spacing regularity cap (table-rows.md S2; LP L55, L1415-L1435).
TABLE_ROW_SPACING_MAX_CV: Final = 0.5
# Straddle census: a span crossing an interior boundary by this margin on both
# sides counts; the grid is rejected past the sample size and fraction
# (table-structure.md S2.2; prose-rejection.md S3.3; LP L3657-L3661, L3814-L3819).
STRADDLE_MARGIN_PT: Final = 3.0
STRADDLE_MIN_SPANS: Final = 6
STRADDLE_MAX_FRAC: Final = 0.45
# Fill/density gate base threshold (prose-rejection.md S3.3; LP L4083-L4085;
# density semantics L4066-L4085).
TABLE_MAX_EMPTY_CELL_FRACTION: Final = 0.30
# First-column spine relaxation: a label column (>=70% filled, each cell
# <=60 UTF-8 bytes, as liteparse's `str::len` counts) lifts the
# empty-fraction ceiling to 0.75 (prose-rejection S3.3; LP L3162-L3180,
# L4087-L4135).
TABLE_SPINE_MIN_FILL: Final = 0.70
TABLE_SPINE_MAX_CHARS: Final = 60
TABLE_MAX_EMPTY_CELL_FRACTION_WITH_SPINE: Final = 0.75
# Long-prose-table relaxation: at least this many rows and columns, a header
# band of the first rows covering this many columns, all bold, and one inner
# column at the spine fill (LP L4095-L4121, L4133).
_LONG_PROSE_MIN_ROWS: Final = 5
_LONG_PROSE_MIN_COLUMNS: Final = 3
_LONG_PROSE_HEADER_ROWS: Final = 4
_LONG_PROSE_MIN_HEADER_COLUMNS: Final = 3
# Phantom collapse (table-structure.md S7.2; LP `collapse_phantom_cols`
# L3602-L3637, `collapse_phantom_rows` L3573-L3600): a text-less column is a
# border strip when narrower than this fraction of the median text-bearing
# column; a text-less row when shorter than `_PHANTOM_ROW_FRACTION` of the
# median text-bearing row.
_PHANTOM_COLUMN_FRACTION: Final = 0.3
_PHANTOM_ROW_FRACTION: Final = 0.8
# Ruled grid tolerances (LP L3143, L3184, L3656). A line reaching past the
# grid's outer edges by more than the slack is not consumed; the rowspan mask
# matches rules at a boundary within the cluster tolerance; a grid covering
# more of the page than the coverage cap is a page border, not a table.
TABLE_GRID_X_SLACK_PT: Final = 6.0
TABLE_GRID_CLUSTER_PT: Final = 2.0
# LP column-boundary clustering floor, also the strict minimum extension
# (LP L3154, L4267-L4310). Existing boundary clustering stays unchanged.
TABLE_COL_BOUNDARY_CLUSTER_PT: Final = 6.0
TABLE_MAX_PAGE_COVERAGE: Final = 0.95
# Ruled grid vertical rule floor: a vertical segment or collinear cluster covering
# less than this fraction of the table extent is a stub or icon box, not a column
# divider (LP tables.rs L3205, L4222-L4243).
RULED_VLINE_MIN_COVERAGE: Final = 0.20
# Evidence kinds that carry drawn rules, which license row relaxations.
_RULE_EVIDENCE: Final = ("rule_frame", "rule_band", "filled_cells")


@dataclass(frozen=True, slots=True)
class TableHypothesis:
    """A checked table or the reason its geometry cannot be accepted.

    ``split_after`` accompanies an abstention when header absorption stopped
    (`track_runs.header_start`): the y of the gap under the stop, below which
    the rows may form a table and above which they are text.
    """

    table: TableGrid | None
    abstention: AbstentionReason | None
    split_after: float | None = None


def baseline_rows(
    words: Sequence[Word], lines: Mapping[int, TextLine]
) -> tuple[tuple[Word, ...], ...]:
    """Visual rows using the accepted smaller-line-height tolerance."""
    rows: list[list[Word]] = []
    baseline = height = 0.0
    for word in sorted(
        words, key=lambda w: (lines[w.line_id].baseline, w.bbox[0], w.id)
    ):
        line = lines[word.line_id]
        line_height = line.bbox[3] - line.bbox[1]
        if rows and abs(line.baseline - baseline) <= _ROW_TOLERANCE * min(
            height, line_height
        ):
            rows[-1].append(word)
        else:
            rows.append([word])
            baseline, height = line.baseline, line_height
    return tuple(tuple(sorted(row, key=lambda w: (w.bbox[0], w.id))) for row in rows)


def aligned_columns(rows: Sequence[Sequence[Word]]) -> tuple[float, ...]:
    """Maximal common gutters supported by at least two visual rows.

    These cuts are the columns of the two-column rule-band path only
    (liteparse's rule-band floor of two, LP L1674-L1771). A spanning
    heading must not erase a column boundary: a word crossing a cut on both
    sides has no column home, and the abstention allows the one bounded gap
    split. Seeded borderless grids take liteparse's tracks instead
    (`assign_tracks`).
    """
    starts: dict[float, int] = {}
    ends: dict[float, int] = {}
    for row in rows:
        if not row:
            continue
        gutter = GUTTER_EM * statistics.median(w.bbox[3] - w.bbox[1] for w in row)
        ordered = sorted(row, key=lambda w: (w.bbox[0], w.bbox[2], w.id))
        right = ordered[0].bbox[2]
        for word in ordered[1:]:
            if word.bbox[0] - right >= gutter and word.bbox[0] > right:
                starts[right] = starts.get(right, 0) + 1
                ends[word.bbox[0]] = ends.get(word.bbox[0], 0) + 1
            right = max(right, word.bbox[2])
    # A row's gaps have disjoint interiors, so support counts distinct rows.
    support = 0
    start: float | None = None
    added_gap = False
    cuts: list[float] = []
    for x in sorted(starts.keys() | ends.keys()):
        # Close the preceding open strip before adding gaps at this x.
        # After a gap ends, further endings give only subsets of that
        # overlap; a new start is needed for another maximal common gutter.
        if x in ends:
            if added_gap and support >= 2 and start is not None and start < x:
                cuts.append((start + x) / 2)
            support -= ends[x]
            added_gap = False
        if x in starts:
            support += starts[x]
            start = x
            added_gap = True
    return tuple(cuts)


def banded_two_column_cuts(
    rows: Sequence[Sequence[Word]],
) -> tuple[float, ...]:
    """Fallback two-column cut for rule bands with blank response cells.

    When body rows have empty response cells (e.g. column 1 has no text),
    `aligned_columns` finds only one row supporting the gutter, failing its
    two-row floor. If a row (e.g. header) contains a wide gutter cleanly
    separating all words in all rows into two non-straddling columns, return
    that cut.
    """
    if len(rows) < 2:
        return ()
    for row in rows:
        if len(row) < 2:
            continue
        ordered = sorted(row, key=lambda w: (w.bbox[0], w.bbox[2], w.id))
        height = statistics.median(w.bbox[3] - w.bbox[1] for w in ordered)
        gaps = [b.bbox[0] - a.bbox[2] for a, b in zip(ordered, ordered[1:])]
        normal_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
        floor = max(height * 0.2, 1.0)
        min_gutter = max(GUTTER_EM * height, 3.0)
        candidates: list[tuple[float, float]] = []
        for a, b in zip(ordered, ordered[1:]):
            gap = b.bbox[0] - a.bbox[2]
            if gap >= min_gutter or (
                gap >= 3.0 and gap / max(normal_gap, floor) >= 2.5
            ):
                candidates.append((gap, (a.bbox[2] + b.bbox[0]) / 2.0))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _gap, cut in candidates:
            if any(
                w.bbox[0] < cut - TABLE_TRACK_TOLERANCE_PT
                and w.bbox[2] > cut + TABLE_TRACK_TOLERANCE_PT
                for r in rows
                for w in r
            ):
                continue
            left_rows = sum(
                1
                for r in rows
                if any(w.bbox[2] <= cut + TABLE_TRACK_TOLERANCE_PT for w in r)
            )
            right_rows = sum(
                1
                for r in rows
                if any(w.bbox[0] >= cut - TABLE_TRACK_TOLERANCE_PT for w in r)
            )
            if left_rows >= 2 and right_rows >= 1:
                return (cut,)
    return ()


def _coordinates(
    values: Sequence[float], lower: float, upper: float
) -> tuple[float, ...]:
    groups: list[list[float]] = []
    for value in sorted(values):
        if not lower + _RULE_JOIN_PT < value < upper - _RULE_JOIN_PT:
            continue
        if groups and value - groups[-1][0] <= _RULE_JOIN_PT:
            groups[-1].append(value)
        else:
            groups.append([value])
    return (lower, *(statistics.median(group) for group in groups), upper)


def _distinct_coordinates(values: Sequence[float]) -> int:
    """Count coordinate clusters, each within ``TABLE_GRID_CLUSTER_PT`` of its first.

    Mirrors liteparse ``cluster_v_segments`` (tables.rs, pinned 9f17a9d), which
    compares each value against the first coordinate of the current cluster
    rather than chaining against the previous value.

    Args:
        values: Coordinates along one axis, in any order.

    Returns:
        The number of clusters.
    """
    count = 0
    first: float | None = None
    for value in sorted(values):
        if first is None or value - first > TABLE_GRID_CLUSTER_PT:
            count += 1
            first = value
    return count


def _inside(inner: BBox, outer: BBox) -> bool:
    return (
        outer[0] <= inner[0] <= inner[2] <= outer[2]
        and outer[1] <= inner[1] <= inner[3] <= outer[3]
    )


def _covers_rule_fallback(
    rules: Sequence[Rule], x: float, top: float, bottom: float
) -> bool:
    """Exact fallback for non-finite rule or query coordinates."""
    reach = top
    for rule in sorted(rules, key=lambda r: r.bbox[1]):
        if (
            rule.orientation != "v"
            or abs((rule.bbox[0] + rule.bbox[2]) / 2 - x) > _RULE_JOIN_PT
        ):
            continue
        if rule.bbox[1] > reach + _RULE_JOIN_PT:
            continue
        if rule.bbox[3] >= reach:
            reach = rule.bbox[3]
    return reach >= bottom - _RULE_JOIN_PT


class _VerticalRuleIndex:
    """Reusable spatial index over vertical rules for ``_covers_rule`` queries.

    Indexes vertical rules once by ``mid_x = (x0 + x1) / 2`` and lazily caches
    merged vertical coverage chains per queried column coordinate ``x``.
    Falls back to ``_covers_rule_fallback`` whenever any rule or query value is
    non-finite, preserving bit-for-bit parity with the original linear scan.
    """

    __slots__ = (
        "_chains_by_x",
        "_fallback",
        "_mid_xs",
        "_raw_by_x",
        "_rules",
        "_v_segments",
    )

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules: Sequence[Rule] = rules
        self._chains_by_x: dict[
            float, tuple[tuple[float, ...], tuple[float, ...]] | None
        ] = {}
        self._raw_by_x: dict[float, tuple[tuple[float, float], ...]] = {}

        v_segments: list[tuple[float, float, float]] = []
        for rule in rules:
            bbox = rule.bbox
            if not (
                math.isfinite(bbox[0])
                and math.isfinite(bbox[1])
                and math.isfinite(bbox[2])
                and math.isfinite(bbox[3])
            ):
                self._fallback = True
                self._mid_xs: tuple[float, ...] = ()
                self._v_segments: tuple[tuple[float, float, float], ...] = ()
                return
            if rule.orientation == "v":
                mid_x = (bbox[0] + bbox[2]) / 2
                if not math.isfinite(mid_x):
                    self._fallback = True
                    self._mid_xs = ()
                    self._v_segments = ()
                    return
                v_segments.append((mid_x, bbox[1], bbox[3]))

        self._fallback = False
        v_segments.sort(key=lambda seg: seg[0])
        self._v_segments = tuple(v_segments)
        self._mid_xs = tuple(seg[0] for seg in v_segments)

    def _populate_x(
        self, x: float
    ) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        # Widen bisect window by a ULP-safe margin, then filter with the exact
        # original abs(mid_x - x) <= _RULE_JOIN_PT predicate.
        margin = _RULE_JOIN_PT + max(1.0, abs(x)) * 1e-12
        lo = bisect.bisect_left(self._mid_xs, x - margin)
        hi = bisect.bisect_right(self._mid_xs, x + margin)
        matched = [
            (y0, y1)
            for mid_x, y0, y1 in self._v_segments[lo:hi]
            if abs(mid_x - x) <= _RULE_JOIN_PT
        ]
        matched.sort(key=lambda interval: interval[0])
        if all(y0 <= y1 for y0, y1 in matched):
            starts: list[float] = []
            ends: list[float] = []
            for y0, y1 in matched:
                if ends and y0 <= ends[-1] + _RULE_JOIN_PT:
                    if y1 > ends[-1]:
                        ends[-1] = y1
                else:
                    starts.append(y0)
                    ends.append(y1)
            chains = (tuple(starts), tuple(ends))
            self._chains_by_x[x] = chains
            return chains
        self._chains_by_x[x] = None
        self._raw_by_x[x] = tuple(matched)
        return None

    def covers(self, x: float, top: float, bottom: float) -> bool:
        """Return whether vertical rules at ``x`` cover ``[top, bottom]``."""
        if self._fallback or not (
            math.isfinite(x) and math.isfinite(top) and math.isfinite(bottom)
        ):
            return _covers_rule_fallback(self._rules, x, top, bottom)
        if top >= bottom - _RULE_JOIN_PT:
            return True
        if x in self._chains_by_x:
            chains = self._chains_by_x[x]
        else:
            chains = self._populate_x(x)
        if chains is not None:
            starts, ends = chains
            idx = bisect.bisect_left(ends, top)
            if idx < len(ends) and starts[idx] <= top + _RULE_JOIN_PT:
                return ends[idx] >= bottom - _RULE_JOIN_PT
            return False
        reach = top
        for y0, y1 in self._raw_by_x[x]:
            if y0 > reach + _RULE_JOIN_PT:
                break
            if y1 >= reach:
                reach = y1
        return reach >= bottom - _RULE_JOIN_PT


def _covers_rule(rules: Sequence[Rule], x: float, top: float, bottom: float) -> bool:
    if not (math.isfinite(x) and math.isfinite(top) and math.isfinite(bottom)):
        return _covers_rule_fallback(rules, x, top, bottom)
    matched: list[tuple[float, float]] = []
    for rule in rules:
        bbox = rule.bbox
        if not (
            math.isfinite(bbox[0])
            and math.isfinite(bbox[1])
            and math.isfinite(bbox[2])
            and math.isfinite(bbox[3])
        ):
            return _covers_rule_fallback(rules, x, top, bottom)
        if (
            rule.orientation == "v"
            and abs((bbox[0] + bbox[2]) / 2 - x) <= _RULE_JOIN_PT
        ):
            matched.append((bbox[1], bbox[3]))
    if top >= bottom - _RULE_JOIN_PT:
        return True
    matched.sort(key=lambda interval: interval[0])
    reach = top
    for y0, y1 in matched:
        if y0 > reach + _RULE_JOIN_PT:
            break
        if y1 >= reach:
            reach = y1
    return reach >= bottom - _RULE_JOIN_PT


def _horizontal_barriers(
    rules: Sequence[Rule], left: float, right: float
) -> tuple[float, ...]:
    groups: list[list[Rule]] = []
    for rule in sorted(
        (rule for rule in rules if rule.orientation == "h"),
        key=lambda rule: (rule.bbox[1] + rule.bbox[3]) / 2,
    ):
        y = (rule.bbox[1] + rule.bbox[3]) / 2
        if (
            groups
            and y - (groups[-1][0].bbox[1] + groups[-1][0].bbox[3]) / 2 <= _RULE_JOIN_PT
        ):
            groups[-1].append(rule)
        else:
            groups.append([rule])
    barriers: list[float] = []
    for group in groups:
        reach = left
        for rule in sorted(group, key=lambda rule: rule.bbox[0]):
            if rule.bbox[0] > reach + _RULE_JOIN_PT:
                break
            reach = max(reach, rule.bbox[2])
        if reach >= right - _RULE_JOIN_PT:
            barriers.append(
                statistics.median((r.bbox[1] + r.bbox[3]) / 2 for r in group)
            )
    return tuple(barriers)


def _column(word: Word, xs: Sequence[float]) -> int | None:
    """Column whose half-open interval holds the word's horizontal centroid.

    Liteparse does not consume a line reaching past the grid's outer edges by
    more than `TABLE_GRID_X_SLACK_PT` (LP L3656, L3693-L3706). A line overhangs
    exactly when one of its words does, so such a word has no column, and the
    caller abstains: an unconsumed line cannot stay outside a region-local
    table. A word within the slack goes to the outer column, as liteparse
    clamps a span to the grid. A word overhanging an interior divider within
    the straddle clearance goes to the column holding its centre; the caller
    vetoes a word crossing it further (`_straddles`).
    """
    slack = TABLE_GRID_X_SLACK_PT
    if word.bbox[0] < xs[0] - slack or word.bbox[2] > xs[-1] + slack:
        return None
    centre = (word.bbox[0] + word.bbox[2]) / 2
    return bisect.bisect_right(xs, centre, 1, len(xs) - 1) - 1


def _has_sole_text_column(xs: Sequence[float], words: Sequence[Word]) -> bool:
    """Whether phantom border strips leave exactly one column.

    Liteparse drops a column that holds no text and is narrower than
    `_PHANTOM_COLUMN_FRACTION` of the median text-bearing column (LP
    `collapse_phantom_cols`, L3602-L3637; the median is the upper middle,
    falling back to all columns when none holds text). A doubled frame border
    draws an outer rule and an inset fill rect, so a one-column table shows
    as three or more columns around thin empty strips. Callers pass only the
    words inside the frame's vertical extent, as LP counts only grid text.
    """
    count = len(xs) - 1
    widths = [xs[i + 1] - xs[i] for i in range(count)]
    texted = {
        bisect.bisect_right(xs, (word.bbox[0] + word.bbox[2]) / 2, 1, count) - 1
        for word in words
        if xs[0] <= (word.bbox[0] + word.bbox[2]) / 2 <= xs[-1]
    }
    sample = sorted(widths[i] for i in texted) or sorted(widths)
    median = sample[len(sample) // 2]
    survivors = [
        i
        for i in range(count)
        if i in texted or widths[i] >= _PHANTOM_COLUMN_FRACTION * median
    ]
    return len(survivors) == 1


def _straddles(word: Word, xs: Sequence[float], clearance: float) -> bool:
    """Whether the word reaches past an interior divider by `clearance` each side."""
    return any(
        word.bbox[0] < divider - clearance and word.bbox[2] > divider + clearance
        for divider in xs[1:-1]
    )


def _has_gutter(
    row: Sequence[Word], x: float, *, row_height: float | None = None
) -> bool:
    left_max: float | None = None
    right_min: float | None = None
    for word in row:
        if word.bbox[2] <= x and (left_max is None or word.bbox[2] > left_max):
            left_max = word.bbox[2]
        if word.bbox[0] >= x and (right_min is None or word.bbox[0] < right_min):
            right_min = word.bbox[0]
    # With no word on one side the empty strip is unbounded on that side.
    if left_max is None or right_min is None:
        return True
    height = (
        statistics.median(word.bbox[3] - word.bbox[1] for word in row)
        if row_height is None
        else row_height
    )
    return right_min - left_max >= GUTTER_EM * height


def _gutter_at(
    row: Sequence[Word], x: float, *, row_height: float | None = None
) -> bool:
    """Whether no word crosses `x` and the inter-word gap meets the gutter floor."""
    if any(word.bbox[0] < x < word.bbox[2] for word in row):
        return False
    return _has_gutter(row, x, row_height=row_height)


def _merged_homes(
    visual_rows: Sequence[Sequence[Word]],
    xs: Sequence[float],
    rules: Sequence[Rule],
    *,
    v_index: _VerticalRuleIndex | None = None,
) -> dict[int, int]:
    """Column homes for words a divider would split out of one piece.

    This is a local departure from Liteparse, whose ruled assignment first
    buckets verified words, then splits at whitespace, and uses a whole-span
    centre only as fallback (table-structure.md S2.1; LP L3767-L3790).
    Frozen source-built caption controls require the phrase to stay intact
    when a divider is not drawn through its row and the row has no geometric
    gutter at that cut: a word crosses it or the inter-word gap is below the
    existing gutter floor. The merged unit, within one piece, takes the column holding
    its centre. A drawn divider and a row's real gutter keep their cut, so a
    short header divider does not collapse the body rows below it. Only words
    of merged units are returned; every other word keeps `_column`.
    """
    homes: dict[int, int] = {}
    interior_xs = xs[1:-1]
    if not visual_rows or not interior_xs:
        return homes
    index = _VerticalRuleIndex(rules) if v_index is None else v_index
    for row in visual_rows:
        top = min(word.bbox[1] for word in row)
        bottom = max(word.bbox[3] for word in row)
        row_height: float | None = None
        dissolved: set[float] = set()
        for x in interior_xs:
            if index.covers(x, top, bottom):
                continue
            if row_height is None:
                row_height = statistics.median(
                    word.bbox[3] - word.bbox[1] for word in row
                )
            if not _gutter_at(row, x, row_height=row_height):
                dissolved.add(x)
        if not dissolved:
            continue
        for piece in split_row_cells(row):
            units: list[list[Word]] = [[piece[0]]]
            for before, word in itertools.pairwise(piece):
                # `bisect_right` less one is `_column`; the dividers between the
                # two words' columns are `xs[k]` for `k` in this range.
                low = bisect.bisect_right(
                    xs, (before.bbox[0] + before.bbox[2]) / 2, 1, len(xs) - 1
                )
                high = bisect.bisect_right(
                    xs, (word.bbox[0] + word.bbox[2]) / 2, 1, len(xs) - 1
                )
                if all(xs[k] in dissolved for k in range(low, high)):
                    units[-1].append(word)
                else:
                    units.append([word])
            for unit in units:
                if len(unit) < 2:
                    continue
                centre = (
                    min(w.bbox[0] for w in unit) + max(w.bbox[2] for w in unit)
                ) / 2
                home = bisect.bisect_right(xs, centre, 1, len(xs) - 1) - 1
                for word in unit:
                    homes[word.id] = home
    return homes


def _homed_column(
    word: Word, xs: Sequence[float], homes: Mapping[int, int]
) -> int | None:
    """`_column`, except a merged unit's word takes its unit's column."""
    return homes[word.id] if word.id in homes else _column(word, xs)


def _rule_between(
    rules: Sequence[Rule],
    spans: Sequence[tuple[float, float]],
    columns: set[int | None],
    upper: float,
    lower: float,
) -> bool:
    """Whether a horizontal rule separates two physical rows in these columns.

    The rule's centre must lie in the vertical gap from `upper` (the earlier
    row's bottom) to `lower` (the later row's top), widened by
    `_RULE_JOIN_PT` at each end. Horizontally it must cover the full span of
    at least one of the later row's columns, within `_RULE_JOIN_PT` at each
    end, like a cell border. A shorter underline does not divide the rows.
    """
    widths = [spans[column] for column in columns if column is not None]
    return any(
        rule.orientation == "h"
        and upper - _RULE_JOIN_PT <= (rule.bbox[1] + rule.bbox[3]) / 2
        and (rule.bbox[1] + rule.bbox[3]) / 2 <= lower + _RULE_JOIN_PT
        and any(
            rule.bbox[0] <= left + _RULE_JOIN_PT
            and rule.bbox[2] >= right - _RULE_JOIN_PT
            for left, right in widths
        )
        for rule in rules
    )


def _wraps(
    head: Sequence[Word],
    row: Sequence[Word],
    columns: set[int | None],
) -> bool:
    """Whether a borderless single-column row wraps into the row above it.

    Uses liteparse's wrap test (table-rows.md S3; LP L1292-L1361). Every
    cell aligns to a track (`table_tracks._normal_row`), and the top-to-top pitch is
    within `_WRAP_PITCH` line heights. Liteparse measures both from the line
    that opened the row above (``head``; `rows.last()`, L1300-L1304), not
    from a wrapped line. Only a row
    on one column folds here. A row on two or more columns stays a data row
    whatever its blank cells, which is the frozen borderless blank-cell
    control. Liteparse states that geometry cannot tell a wrap from a new
    row, and settles multi-column continuations from text once the grid
    exists (table-rows.md S4; LP L5032-L5055). `merge_continuations` runs
    that pass on this path.
    """
    if len(columns) != 1 or None in columns:
        return False
    head_top = min(word.bbox[1] for word in head)
    head_height = max(word.bbox[3] for word in head) - head_top
    top = min(word.bbox[1] for word in row)
    height = max(word.bbox[3] for word in row) - top
    line_height = max(head_height, height, 1.0)
    return top - head_top <= _WRAP_PITCH * line_height


def _track_overlap(
    rows: Sequence[Sequence[Word]], column: Callable[[Word], int | None], count: int
) -> bool:
    """Whether a column's consecutive occupied cells overlap vertically.

    Main's per-track order check on ruled grids (`_track_edges` returned
    None on `main`). Liteparse makes a ruled band one row (LP L3673-L3686)
    and has no such test; the band subdivision is ours (docs/decisions.md,
    track-admission departures), and the frozen
    control `test_same_column_vertical_overlap_abstains_as_row_overlap`
    requires two rows that overlap within one column to abstain.
    """
    return any(
        before[1] > after[0]
        for track in _track_extents(rows, column, count)
        for before, after in itertools.pairwise(e for e in track if e is not None)
    )


def _logical_rows(
    rows: Sequence[Sequence[Word]],
    column: Callable[[Word], int | None],
    wraps: bool,
    wrap_only: Set[int] = frozenset(),
) -> tuple[list[list[Word]], int]:
    """Group visual rows into logical rows under the adjacency window.

    A non-adjacent row ends the run (LP L1278-L1280; the caller abstains as
    `row_overlap`). Only a single-column wrap (`_wraps`) merges upward.
    Without ``wraps`` (liteparse's inferred pass, which pushes every
    assigned line as a row, LP L1131-L1149) nothing wraps. A row in
    ``wrap_only`` that does not wrap ends the run. Every other row starts a
    new logical row. Returns the groups plus the number of visual rows
    consumed; a short count means the run broke early.
    """
    logical: list[list[Word]] = []
    head: Sequence[Word] = ()
    consumed = 0
    for row in rows:
        columns = {column(word) for word in row}
        # Liteparse measures adjacency from the line that opened the row above
        # (`rows.last()`, LP L1278-L1280).
        if logical and not adjacent(head, row):
            break
        if logical and wraps and _wraps(head, row, columns):
            logical[-1].extend(row)
        elif logical and row[0].id in wrap_only:
            break
        else:
            logical.append(list(row))
            head = row
        consumed += 1
    return logical, consumed


def _track_extents(
    rows: Sequence[Sequence[Word]], column: Callable[[Word], int | None], count: int
) -> tuple[tuple[tuple[float, float] | None, ...], ...]:
    """Each column's vertical word extent in each row; None for an empty cell."""
    extents: list[tuple[tuple[float, float] | None, ...]] = []
    for col in range(count):
        track: list[tuple[float, float] | None] = []
        for row in rows:
            cell = [word for word in row if column(word) == col]
            track.append(
                (min(w.bbox[1] for w in cell), max(w.bbox[3] for w in cell))
                if cell
                else None
            )
        extents.append(tuple(track))
    return tuple(extents)


def _track_edges(
    track: Sequence[tuple[float, float] | None],
    reference: Sequence[float],
    top: float,
    bottom: float,
) -> tuple[float, ...]:
    """One column's row edges from the band top to the band bottom.

    Between two occupied rows the edge is the midpoint of the track's own
    gap. Beside an empty cell the shared reference edge is clamped into the
    gap between the nearest occupied rows, or the band edge, so the column's
    cells stay contiguous and disjoint. Distance ends runs upstream; overlap
    within a track no longer vetoes (table-rows.md S1).
    """
    edges = [top]
    for k, guide in enumerate(reference):
        above = next((e for e in reversed(track[: k + 1]) if e is not None), None)
        below = next((e for e in track[k + 1 :] if e is not None), None)
        lower = top if above is None else above[1]
        upper = bottom if below is None else below[0]
        if track[k] is not None and track[k + 1] is not None:
            edges.append((lower + upper) / 2)
        else:
            edges.append(min(max(guide, lower), upper))
    edges.append(bottom)
    return tuple(edges)


def _row_boxes(
    rows: Sequence[Sequence[Word]],
    column: Callable[[Word], int | None],
    count: int,
    top: float,
    bottom: float,
    ruled: bool,
) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Per-row, per-column vertical cell extents within one band.

    Distance decides runs upstream (`adjacent` breaks non-adjacent rows
    into separate bands, and the caller abstains as `row_overlap`). Within
    a band every row gets midpoint edges; rule evidence licenses per-track
    edges, otherwise every column shares the row midpoints. Interleaving
    rows no longer veto (table-rows.md S1).
    """
    interleaved = any(
        max(w.bbox[3] for w in before) > min(w.bbox[1] for w in after)
        for before, after in itertools.pairwise(rows)
    )
    per_track = ruled and interleaved
    # The whole-row midpoints, made monotonic, level empty cells with the
    # other tracks.
    reference = tuple(
        itertools.accumulate(
            (
                (max(w.bbox[3] for w in before) + min(w.bbox[1] for w in after)) / 2
                for before, after in itertools.pairwise(rows)
            ),
            max,
        )
    )
    if not per_track:
        edges = (top, *reference, bottom)
        return tuple(((edges[k], edges[k + 1]),) * count for k in range(len(rows)))
    tracks = [
        _track_edges(track, reference, top, bottom)
        for track in _track_extents(rows, column, count)
    ]
    return tuple(
        tuple((edges[k], edges[k + 1]) for edges in tracks) for k in range(len(rows))
    )


def _subdivide_runs(
    band: Sequence[Sequence[Word]],
    xs: Sequence[float],
    rules: Sequence[Rule],
    occupied: Set[int | None] | None,
) -> list[tuple[list[list[Word]], float, float]]:
    """Split a ruled band's visual rows into runs, one per logical row.

    Each visual row's pieces (`split_row_cells`, split again where consecutive
    words sit in different drawn columns) map to the drawn columns
    (`match_track`), which are liteparse's ruled cells (LP L3745-L3795).

    ``occupied`` is the set of columns holding a word in the grid, or None
    when the grid has no inner row rule. A band is a drawn row when it holds
    at most one complete line: every piece aligned to a drawn column and every
    occupied column covered. An open outer band, whose lower edge comes from
    the vertical rules alone, is a row like any other: liteparse extends its
    row boundaries to the perpendicular rules' extent and buckets every line
    by those boundaries (LP L4267-L4300, L4439-L4447, L3675-L3686). Liteparse
    makes every band one row (LP L3673-L3686) and requires TABLE_MIN_COLUMNS = 3
    for normal tables. A band with fewer than TABLE_MIN_COLUMNS occupied columns
    holds parallel wrapped text or lists (control R8) rather than multi-track
    records and is always a drawn row. In grids with at least TABLE_MIN_COLUMNS
    occupied columns, two complete lines in one band are independently labelled
    records (the counterexample class of control R4), so such a band keeps the
    subdivision below.

    In a drawn row every line joins the run above, as liteparse's and
    pdf-inspector's ruled assignment put every line between two drawn row
    edges in one row (table-rows.md S7; LP L3673-L3686). In-band partial
    rules and the value and sparse-row tests below do not apply. Only a far
    line, whose top lies more than `_WRAP_PITCH` line heights below the top
    of the line above, can start a run, and only when it is a second record
    in a cell the run already holds: a piece is unaligned, or maps to a
    column that holds a word in the run (a local guard the frozen control
    ``inside`` in `scripts/evaluate_ruled_row_cell_semantics.py` requires: a
    lone line far below a record, landing in a filled cell, is its own row).
    A far line that lands only in columns still empty in the run is another
    vertical alignment of the same record (a middle-aligned value) and joins
    it. A far line in a filled cell also joins when it reads as that cell's
    wrapped tail (`_far_wrap`): it lies within liteparse's row adjacency
    window of the line above, and each piece in a filled column passes
    liteparse's text continuation terms against that column's last line.

    Otherwise bands are row groups, not rows: rules under-specify rows when
    horizontal strokes do not span the full width. Liteparse's line order
    applies (table-rows.md S3; LP L1292-L1406). A row on every track is
    always a new row (LP L1391-L1407). A partial on two or more distinct
    tracks starts a new row past the sparse gap. A partial folds into the row
    above only within wrap pitch with every piece aligned (LP L1349-L1360);
    where liteparse would end the run (L1361, L1391-L1393) the line starts a
    row, since a ruled grid consumes every line in its band (L3673-L3686). A
    fold is also blocked when one of its cells is value-like: numbers never
    soft-wrap, so a partial carrying a value is a data row (liteparse's
    continuation value veto, table-rows.md S4; LP L5119-L5126; a local
    guard the control `test_frame_only_partial_row_at_normal_pitch_stays_
    its_own_row` requires). A horizontal rule between the rows in the row's
    own columns is a row boundary (a local guard main's frozen control
    `test_sparse_row_below_a_row_rule_is_not_a_continuation` requires).
    Returns per-run rows plus tight top/bottom edges.
    """
    ranges = [(xs[i], xs[i + 1]) for i in range(len(xs) - 1)]
    analysed = []
    for row in band:
        # A piece spanning a drawn divider splits by each word's own column,
        # as liteparse buckets a span crossing ruled columns (LP L3763-L3777).
        pieces = tuple(
            tuple(group)
            for piece in split_row_cells(row)
            for _, group in itertools.groupby(piece, key=lambda w: _column(w, xs))
        )
        analysed.append(
            (pieces, [match_track(*cell_span(piece), ranges) for piece in pieces])
        )
    one_row = occupied is not None and (
        len(occupied) < TABLE_MIN_COLUMNS
        or sum(
            1
            for _, mapping in analysed
            if None not in mapping and set(mapping) >= occupied
        )
        < 2
    )
    runs: list[list[list[Word]]] = []
    held: set[int | None] = set()
    last_text: dict[int, str] = {}
    line_tracks: set[int] = set()
    for row, (pieces, mapping) in zip(band, analysed, strict=True):
        tracks = {m for m in mapping if m is not None}
        start_new = not runs
        if runs and one_row:
            above = runs[-1][-1]
            above_top = min(w.bbox[1] for w in above)
            row_top = min(w.bbox[1] for w in row)
            line_height = max(
                max(w.bbox[3] for w in above) - above_top,
                max(w.bbox[3] for w in row) - row_top,
                1.0,
            )
            start_new = (
                row_top - above_top > _WRAP_PITCH * line_height
                and (None in mapping or not held.isdisjoint(tracks))
                and not _far_wrap(above, row, pieces, mapping, last_text, line_tracks)
            )
        elif runs:
            # Liteparse's partial-line terms read the line that opened the
            # row above (`rows.last()`, LP L1300-L1305); the local rule split
            # below reads the line just above.
            head = runs[-1][0]
            head_bottom = max(w.bbox[3] for w in head)
            prev_bottom = max(w.bbox[3] for w in runs[-1][-1])
            row_top = min(w.bbox[1] for w in row)
            prev_top = min(w.bbox[1] for w in head)
            line_height = max(
                head_bottom - prev_top,
                max(w.bbox[3] for w in row) - row_top,
                1.0,
            )
            aligned = None not in mapping
            full = aligned and len(tracks) == len(ranges)
            multi = len(mapping) >= 2 and aligned and len(tracks) == len(mapping)
            sparse = row_top - head_bottom >= _SPARSE_ROW_GAP * line_height
            past_wrap = row_top - prev_top > _WRAP_PITCH * line_height
            valued = multi and any(
                is_value_like(" ".join(w.text for w in piece)) for piece in pieces
            )
            row_cols: set[int | None] = set(tracks)
            wraps = aligned and not past_wrap
            start_new = (
                full
                or (multi and sparse)
                or not wraps
                or valued
                or (
                    bool(row_cols)
                    and _rule_between(rules, ranges, row_cols, prev_bottom, row_top)
                )
            )
        if start_new:
            runs.append([])
            held = set()
            last_text = {}
        runs[-1].append(list(row))
        held |= tracks
        line_tracks = tracks
        for piece, track in zip(pieces, mapping, strict=True):
            if track is not None:
                last_text[track] = " ".join(w.text for w in piece)
    return [
        (
            run,
            min(w.bbox[1] for row in run for w in row),
            max(w.bbox[3] for row in run for w in row),
        )
        for run in runs
    ]


def _row_spacing_cv(tops: Sequence[float]) -> float:
    """Coefficient of variation of top-to-top pitches; 0 under three rows.

    Ports liteparse's `row_spacing_cv` (table-rows.md S2; LP L479-L496): the
    population deviation over the mean, and infinity, which rejects, when the
    mean pitch is not positive (L490-L493).
    """
    if len(tops) < 3:
        return 0.0
    pitches = [abs(b - a) for a, b in itertools.pairwise(tops)]
    mean = statistics.fmean(pitches)
    if mean <= 0:
        return math.inf
    return statistics.pstdev(pitches) / mean


def _far_wrap(
    above: Sequence[Word],
    row: Sequence[Word],
    pieces: Sequence[Sequence[Word]],
    mapping: Sequence[int | None],
    last_text: Mapping[int, str],
    above_tracks: Set[int],
) -> bool:
    """Whether a far line in a drawn row's filled cell is that cell's wrapped tail.

    Liteparse settles wrap against new row from text once the cells exist
    (table-rows.md S4; LP L5032-L5055), and its ruled grid keeps every line
    of a band in one row (LP L3673-L3686). The far line must stay within
    liteparse's row adjacency window of the line above (`adjacent`; LP
    L466-L477): a line beyond it is not part of the same run, which keeps a
    lone line set well below a complete record its own row (frozen control
    ``inside``). Every piece must be aligned.

    Ports these terms of liteparse's `is_continuation_row` (LP L5101-L5130)
    for the far line: its filled columns are a subset of the columns filled
    in the line above; no piece is value-like (numbers and ``1.2`` style
    labels never soft-wrap, LP L767-L786); no piece is a bare integer under
    a cell with no letters (`bare_integer_under_no_letters`); and each
    piece reads as a soft wrap of its column's last line (`soft_wrap`, LP
    L5136-L5143).

    One departure: liteparse requires the first cell to be blank, which would
    keep the lowercase wrapped lines of document 120 in column 0 as rows. A
    piece in the first column joins only when it starts with a lowercase
    letter, so a second record there (``Beta`` under ``Alpha``, ``2. Beta``)
    stays a row. Pieces in later columns carry only the terms above.
    """
    if None in mapping or not adjacent(above, row):
        return False
    if not set(mapping) <= above_tracks:
        return False
    for piece, track in zip(pieces, mapping, strict=True):
        if track is None or track not in last_text:
            continue
        text = " ".join(w.text for w in piece)
        if (
            is_value_like(text)
            or bare_integer_under_no_letters(text, last_text[track])
            or not soft_wrap(last_text[track], text)
            or (track == 0 and not text.lstrip()[:1].islower())
        ):
            return False
    return True


def _has_spine(rows: Sequence[Sequence[Sequence[Word]]]) -> bool:
    """Whether the first column is a label spine licensing sparse cells.

    (prose-rejection.md S3.3; LP L4087-L4094.) ≥70% of first-column cells
    filled, each ≤60 UTF-8 bytes: liteparse measures the cell text with
    Rust's `str::len`, which counts bytes. The cell text is its words joined
    by single spaces.
    """
    if not rows:
        return False
    first = [row[0] for row in rows]
    filled = [cell for cell in first if cell]
    if len(filled) < TABLE_SPINE_MIN_FILL * len(rows):
        return False
    return all(
        len(" ".join(w.text for w in cell).encode()) <= TABLE_SPINE_MAX_CHARS
        for cell in filled
    )


def _span_extents(words: Sequence[Word]) -> list[tuple[float, float]]:
    """Horizontal extent of each MuPDF span holding the words' visible glyphs.

    Liteparse's census counts PDFium text spans (LP L3707-L3743). The nearest
    input in our model is the MuPDF span, a same-font run of one line, read
    through ``Word.span_runs``. Whitespace glyphs are not in any word, as
    liteparse skips whitespace-only spans. A word without recorded runs adds
    no span, as liteparse's span-less lines skip the census (L3714-L3726).
    """
    extents: dict[int, tuple[float, float]] = {}
    for word in words:
        boxes = dict(zip(word.char_ids, word.char_bboxes, strict=False))
        for span_id, _text, char_ids in word.span_runs:
            run = [boxes[i] for i in char_ids if i in boxes]
            if not run:
                continue
            lo = min(box[0] for box in run)
            hi = max(box[2] for box in run)
            if span_id in extents:
                lo = min(lo, extents[span_id][0])
                hi = max(hi, extents[span_id][1])
            extents[span_id] = (lo, hi)
    return list(extents.values())


def _extend_ruled_columns(
    xs: tuple[float, ...],
    rules: Sequence[Rule],
    words: Sequence[Word],
    region: BBox,
    top: float,
    bottom: float,
) -> tuple[float, ...]:
    """LP perpendicular column extension (L4267-L4310, L4387-L4399).

    Our region-local frame replaces LP's connected rule component: horizontal
    strokes overlap the existing columns, lie within the vertical extent and
    are clipped to the owned region. Both endpoint medians use this same pool.
    Owned MuPDF span extents replace PDFium spans. Existing snapped boundaries
    remain intact; LP's later mean clustering and gutter collapse are deferred.
    """
    horizontal = [
        (max(region[0], rule.bbox[0]), min(region[2], rule.bbox[2]))
        for rule in rules
        if rule.orientation == "h"
        and top <= (rule.bbox[1] + rule.bbox[3]) / 2 <= bottom
        and rule.bbox[0] < xs[-1]
        and xs[0] < rule.bbox[2]
    ]
    if not horizontal:
        return xs
    lo = sorted(a for a, _ in horizontal)[len(horizontal) // 2]
    hi = sorted(b for _, b in horizontal)[len(horizontal) // 2]
    centres = [(a + b) / 2 for a, b in _span_extents(words)]
    left = (
        (lo,)
        if lo < xs[0] - TABLE_COL_BOUNDARY_CLUSTER_PT
        and any(lo <= centre < xs[0] for centre in centres)
        else ()
    )
    right = (
        (hi,)
        if hi > xs[-1] + TABLE_COL_BOUNDARY_CLUSTER_PT
        and any(xs[-1] <= centre < hi for centre in centres)
        else ()
    )
    return left + xs + right


def _straddle_frac(
    spans: Sequence[tuple[float, float]], dividers: Sequence[float]
) -> float:
    """Fraction of spans crossing an interior boundary by the census margin.

    (table-structure.md S2.2; LP L3737-L3743.) A span counts when its extent,
    inset by the margin at both ends, still reaches across a divider.
    """
    if not dividers or not spans:
        return 0.0
    margin = STRADDLE_MARGIN_PT
    crossed = sum(
        any(x0 + margin <= divider < x1 - margin for divider in dividers)
        for x0, x1 in spans
    )
    return crossed / len(spans)


def _long_prose_table(
    rows: Sequence[Sequence[Sequence[Word]]], lines: Mapping[int, TextLine]
) -> bool:
    """Whether a sparse ruled grid is a long-prose table under a bold header.

    Ports liteparse's `long_prose_table` (LP L4095-L4121): at least five rows
    and three columns, the first four rows together fill at least three
    columns with every filled cell bold, and some inner column is at the
    spine fill. A cell is bold when every line feeding it is all bold, as
    liteparse clears a cell's flag for any line that is not (L3720-L3792).
    """
    if len(rows) < _LONG_PROSE_MIN_ROWS or len(rows[0]) < _LONG_PROSE_MIN_COLUMNS:
        return False
    band = rows[:_LONG_PROSE_HEADER_ROWS]
    covered = {c for row in band for c, cell in enumerate(row) if cell}
    bold = all(lines[w.line_id].all_bold for row in band for cell in row for w in cell)
    dense = any(
        sum(1 for row in rows if row[c]) >= TABLE_SPINE_MIN_FILL * len(rows)
        for c in range(1, len(rows[0]))
    )
    return len(covered) >= _LONG_PROSE_MIN_HEADER_COLUMNS and bold and dense


def _rowspan_mask(
    rules: Sequence[Rule],
    edges: Sequence[float],
    boundaries: Sequence[tuple[float, float]],
) -> list[list[bool]]:
    """Per-cell 'merged with the cell above' mask, read from the rules.

    A boundary with no horizontal stroke across the column continues a
    rowspan only while a vertical rule runs through it (table-structure.md
    S2.2; LP L4011-L4052). Liteparse tests the drawn row boundaries of its
    grid, never text positions. Each row's top boundary is a ``(upper,
    lower)`` span: a band's drawn top edge is a single y. A run that
    subdivides a band has no drawn edge, so its boundary is the gap between
    the runs, where a partial-width rule may stroke some columns. Rules match
    within ``TABLE_GRID_CLUSTER_PT`` (LP L3143). A stroke counts when it covers
    the column's centre, not the whole column, so a cell rule inset by its
    padding still closes the cell (LP L4041-L4050). Used ONLY as a density
    excuse, never to merge rows or emit spans.
    """
    tol = TABLE_GRID_CLUSTER_PT
    mask = [[False] * (len(edges) - 1) for _ in range(len(boundaries))]
    for r in range(1, len(boundaries)):
        upper, lower = boundaries[r]
        continues = any(
            rule.orientation == "v"
            and rule.bbox[1] <= upper - tol
            and rule.bbox[3] >= lower + tol
            for rule in rules
        )
        if not continues:
            continue
        for c in range(len(edges) - 1):
            centre = (edges[c] + edges[c + 1]) / 2
            stroked = any(
                rule.orientation == "h"
                and upper - tol <= (rule.bbox[1] + rule.bbox[3]) / 2 <= lower + tol
                and rule.bbox[0] <= centre <= rule.bbox[2]
                for rule in rules
            )
            mask[r][c] = not stroked
    return mask


def _cell_text(
    words: Sequence[Word], lines: Mapping[int, TextLine]
) -> tuple[str | None, InlineText]:
    rows = baseline_rows(words, lines)
    plain = "\n".join(" ".join(word.text for word in row) for row in rows) or None
    inline = join_inline(
        (join_inline((word_inline(word) for word in row), " ") for row in rows), "\n"
    )
    return plain, inline


def _two_row_plausible(
    rows: Sequence[Sequence[Word]],
    body: int,
    column: Callable[[Word], int | None],
    count: int,
    region: BBox,
    lines: Sequence[TextLine],
) -> bool:
    """Liteparse's plausibility gates for a header over one body row.

    Ports `two_row_run_plausible` (LP L1207-L1238) whole. The run needs a
    header (L1208-L1214): the rows above the strong row stand in for
    liteparse's absorbed header lines, each column's cells joined top to
    bottom by single spaces (L1576-L1587). The run must be isolated: the
    page line just above its first row and the one just below its last row
    are not table-adjacent to it (L1216-L1221). A region-local run is the
    whole region, so these are the nearest page lines (``lines``, every
    decoded line of the page) outside the region, in baseline order, that
    overlap the region horizontally. At least `TABLE_MIN_COLUMNS` header
    cells are filled, and each starts with a capital or an ASCII digit and
    does not end in ``,`` or ``;`` (L1223-L1238).
    """
    by_line = {line.id: line for line in lines}
    owned = {word.line_id for row in rows for word in row}
    first = min(by_line[word.line_id].baseline for word in rows[0])
    last = max(by_line[word.line_id].baseline for word in rows[-1])
    outside = [
        line
        for line in lines
        if line.id not in owned
        and line.bbox[0] < region[2]
        and region[0] < line.bbox[2]
    ]
    above = max(
        (line for line in outside if line.baseline < first),
        key=lambda line: line.baseline,
        default=None,
    )
    below = min(
        (line for line in outside if line.baseline > last),
        key=lambda line: line.baseline,
        default=None,
    )
    top = (min(w.bbox[1] for w in rows[0]), max(w.bbox[3] for w in rows[0]))
    end = (min(w.bbox[1] for w in rows[-1]), max(w.bbox[3] for w in rows[-1]))
    if above is not None and extents_adjacent((above.bbox[1], above.bbox[3]), top):
        return False
    if below is not None and extents_adjacent(end, (below.bbox[1], below.bbox[3])):
        return False
    filled = 0
    for col in range(count):
        pieces = (
            " ".join(w.text for w in row if column(w) == col) for row in rows[:body]
        )
        text = " ".join(piece for piece in pieces if piece).strip()
        if not text:
            continue
        filled += 1
        if not (text[0].isupper() or text[0] in ASCII_DIGITS):
            return False
        if text.endswith((",", ";")):
            return False
    return filled >= TABLE_MIN_COLUMNS


def _without_header_frame(rules: Sequence[Rule], frame: BBox) -> tuple[Rule, ...]:
    """``rules`` less those of one absorbed ``frame`` (``Region.frames``).

    A frame rule lies inside the frame's box grown by ``_RULE_JOIN_PT``, the
    tolerance region typing joined it with; any rule outside, a body rule
    included, stays. Liteparse sees no frame here: the header lines join the
    borderless run.
    """
    grown = (
        frame[0] - _RULE_JOIN_PT,
        frame[1] - _RULE_JOIN_PT,
        frame[2] + _RULE_JOIN_PT,
        frame[3] + _RULE_JOIN_PT,
    )
    return tuple(
        rule
        for rule in rules
        if not (
            grown[0] <= rule.bbox[0]
            and rule.bbox[2] <= grown[2]
            and grown[1] <= rule.bbox[1]
            and rule.bbox[3] <= grown[3]
        )
    )


def build_table_hypothesis(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
) -> TableHypothesis:
    """Check every owned word against one complete region-local grid.

    Drawn vertical separators take precedence over inferred ones. On the
    ruled path a word past the grid's outer slack has no column, and a word
    crossing an interior divider by more than `_RULE_JOIN_PT` on both sides
    vetoes the grid, as on `main`. With no vertical divider the columns are
    liteparse's borderless tracks: its inferred pass runs first, and when it
    bails the normal pass seeds them from the first row (LP L1786-L1795).
    Each row's cells take liteparse's track assignment. Only the two-column
    path uses common-gutter cuts, where a word crossing a cut vetoes the
    grid. On ruled grids the span straddle census also rejects systematic
    crossing (table-structure.md S2.2; LP L3657-L3661, L3737-L3743). A
    region with ``rule_band`` evidence keeps its full-width horizontal rules
    as row separators. When neither pass yields a table, liteparse's two-row
    last-resort pass retries the inferred pass with its two body-length
    gates lifted (LP L1831-L1895); a header over one body row must then pass
    `_two_row_plausible`. Liteparse runs it only in the gaps where no table
    was found and keeps only a run inside the gap: here the gap is the
    region, and a run that does not hold the whole region leaves the first
    abstention in place.
    """
    hypothesis = _hypothesis(region, words, lines, geometry, True, False)
    if hypothesis is None:
        hypothesis = _hypothesis(region, words, lines, geometry, False, False)
    # Only the inferred pass bails; the normal pass always decides.
    hypothesis = hypothesis or TableHypothesis(None, "row_overlap")
    if hypothesis.table is None:
        retry = _hypothesis(region, words, lines, geometry, True, True)
        if retry is not None and retry.table is not None:
            return retry
    return hypothesis


def _painted_phantom_bands(
    rules: Sequence[Rule],
    xs: Sequence[float],
    ys: Sequence[float],
    bands: Sequence[Sequence[Sequence[Word]]],
    lines: Mapping[int, TextLine],
) -> set[int]:
    """Interior empty paint strips, guarded against authored blank cells.

    Liteparse's empty/short physical-row test uses the upper-middle populated
    height. A strip must additionally be below the distinct-line median in
    *each* nearest populated band. Full fill-edge coverage licenses deletion;
    explicit boundaries, including a bounded cell beside a rowspan, veto it.
    Outer bands retain the frame's geometry even when they contain no words.
    """
    populated = [i for i, band in enumerate(bands) if band]
    if len(populated) < 2:
        return set()
    heights = sorted(ys[i + 1] - ys[i] for i in populated)
    limit = _PHANTOM_ROW_FRACTION * heights[len(heights) // 2]
    explicit = tuple(rule for rule in rules if not rule.fill_edge)
    explicit_edges = _horizontal_barriers(explicit, xs[0], xs[-1])
    fill_edges = _horizontal_barriers(
        tuple(rule for rule in rules if rule.fill_edge), xs[0], xs[-1]
    )
    line_heights = {
        i: statistics.median(
            lines[line_id].bbox[3] - lines[line_id].bbox[1]
            for line_id in {word.line_id for row in bands[i] for word in row}
        )
        for i in populated
    }
    phantom: set[int] = set()
    for i in range(populated[0] + 1, populated[-1]):
        if bands[i]:
            continue
        top, bottom = ys[i], ys[i + 1]
        height = bottom - top
        before = max(j for j in populated if j < i)
        after = min(j for j in populated if j > i)
        if height >= min(limit, line_heights[before], line_heights[after]):
            continue
        # At least one edge must be fill-only: fill-derived and not also
        # explicit. A fully drawn or mixed-provenance band is authored.
        if not any(
            any(abs(edge - y) <= _RULE_JOIN_PT for y in fill_edges)
            and not any(abs(edge - y) <= _RULE_JOIN_PT for y in explicit_edges)
            for edge in (top, bottom)
        ):
            continue
        # Partial explicit borders can close a real blank cell beside a
        # vertically spanning cell even though neither edge spans the grid.
        # Use rowspan's per-column centre coverage and barrier join tolerance.
        if any(
            all(
                any(
                    rule.orientation == "h"
                    and abs((rule.bbox[1] + rule.bbox[3]) / 2 - edge) <= _RULE_JOIN_PT
                    and rule.bbox[0] <= (left + right) / 2 <= rule.bbox[2]
                    for rule in explicit
                )
                for edge in (top, bottom)
            )
            for left, right in itertools.pairwise(xs)
        ):
            continue
        phantom.add(i)
    return phantom


def _hypothesis(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    inferred: bool,
    two_row: bool,
    single_column_ok: bool = True,
) -> TableHypothesis | None:
    """`build_table_hypothesis` with or without the inferred pass.

    None means the inferred pass bailed after assignment (LP L1151-L1168),
    so the caller runs the normal pass. With ``two_row`` (the two-row
    last-resort pass, LP L1831-L1895) None also means that pass found no
    inferred tracks or a header over one body row failed its plausibility
    gates (L1186-L1188). ``single_column_ok`` off forces a borderless
    evaluation; only the track-count check below turns it off.
    """

    def failed(reason: AbstentionReason) -> TableHypothesis:
        return TableHypothesis(None, reason)

    validated = _validated_inputs(region, words, lines, failed)
    if isinstance(validated, TableHypothesis):
        return validated
    by_line, ids = validated
    rules = _region_rules(region, geometry)
    x0, y0, x1, y1 = region.bbox
    rules, vertical, xs = _vertical_rule_columns(rules, x0, y0, x1, y1)
    x0, y0, x1, y1, xs, ruled, single_column = _ruled_frame(
        region, words, geometry, rules, vertical, xs, x0, y0, x1, y1, single_column_ok
    )
    visual_rows = baseline_rows(words, by_line)
    # Departure from liteparse, which builds a one-column ruled grid whenever
    # it has three rows: when a framed region's text seeds three or more
    # column tracks and the borderless pass reads it as a table of at least
    # `TABLE_MIN_COLUMNS` columns, that multi-column table wins over the
    # one-column frame. The cited counterexample control is the frozen
    # `callout-label-value-faithful` (0.2.8 keeps a multi-column table;
    # docs/decisions.md, "Prefer a multi-column track table over a one-column
    # frame"). Otherwise, including when the borderless pass declines, the
    # one-column result stands.
    if not single_column_ok:
        ruled = False
        single_column = False
        x0, y0, x1, y1 = region.bbox
    elif single_column:
        seed = seed_tracks(visual_rows, inferred, two_row)
        if seed is not None and len(seed.tracks) >= TABLE_MIN_COLUMNS:
            tracked = _hypothesis(
                region, words, lines, geometry, inferred, two_row, False
            )
            if tracked is None or (
                tracked.table is not None
                and len(tracked.table.rows[0]) >= TABLE_MIN_COLUMNS
            ):
                return tracked
    # Two-column path: liteparse relaxes its column floor to two only inside a
    # rule band (tables.rs L1674-L1771; prose-versus-table-rejection.md S3.1,
    # S3.5). Elsewhere its normal pass needs three seed cells and its inferred
    # pass three tracks, so a borderless two-column region is not a table. When
    # a `rule_band` region has no track seed and the common gutters give
    # exactly two columns, they are the columns, with no spacing-CV gate.
    two_column = False
    banded_inferred = False
    seeded = None if ruled else seed_tracks(visual_rows, inferred, two_row)
    if two_row and seeded is None:
        # The two-row pass is liteparse's inferred pass alone (LP L1856);
        # with no inferred tracks it finds nothing.
        return None
    if not ruled and seeded is None:
        if "rule_band" not in region.evidence:
            return failed("too_few_columns")
        cuts = aligned_columns(visual_rows)
        if len(cuts) != 1 and visual_rows:
            cuts = banded_two_column_cuts(visual_rows)
            banded_inferred = len(cuts) == 1
        if len(cuts) != 1:
            return failed("too_few_columns")
        xs = (x0, *cuts, x1)
        two_column = True
    count = len(xs) - 1
    wrap_only: set[int] = set()
    spans: list[tuple[float, float]] = list(itertools.pairwise(xs))
    v_index = (
        _VerticalRuleIndex(rules)
        if ruled or (seeded is None and not single_column)
        else None
    )
    homes = (
        _merged_homes(visual_rows, xs, rules, v_index=v_index)
        if seeded is None and not single_column
        else {}
    )
    column: Callable[[Word], int | None] = functools.partial(
        _homed_column, xs=xs, homes=homes
    )
    if seeded is not None:
        # The columns are the tracks (LP L1253-L1255, L1058-L1059), and each
        # row's cells take liteparse's assignment (`assign_tracks`).
        assigned = assign_tracks(visual_rows, seeded)
        if isinstance(assigned, HeaderMisaligned):
            # A header row that fails alignment is not part of the table:
            # liteparse's absorption stops at the first such line
            # (`track_runs.header_start`). The rows below it are the table, so
            # the caller cuts at the gap under the stop and interprets each part.
            kept = header_start(visual_rows, seeded.body, seeded.ranges)
            above = [w for row in visual_rows[:kept] for w in row]
            below = [w for row in visual_rows[kept:] for w in row]
            # The cut needs a positive gap, as `_split` does.
            if kept and max(w.bbox[3] for w in above) < min(w.bbox[1] for w in below):
                cut = (
                    max(w.bbox[3] for w in above) + min(w.bbox[1] for w in below)
                ) / 2
                return TableHypothesis(None, "split_word", cut)
            return failed("split_word")
        if isinstance(assigned, str):
            return failed(assigned)
        col_of, wrap_only = assigned
        count = len(seeded.tracks)
        spans = column_spans(words, col_of, seeded.ranges, x0, x1)

        column = functools.partial(track_column, col_of=col_of)
    else:
        if len(xs) < (2 if single_column else 3):
            return failed("too_few_columns")
        if any(_column(word, xs) is None for word in words):
            return failed("split_word")
        # A word reaching past an interior divider on both sides has no
        # column home. On a drawn divider this is main's split-word veto at
        # `_RULE_JOIN_PT` (frozen controls `test_split_word_abstains_and_
        # returns_each_word_as_ordered_text`, `test_padded_grid_divider_
        # still_vetoes_a_split_word`, `test_word_straddling_a_divider_by_
        # more_than_the_clearance_abstains`). Liteparse instead assigns an
        # unsplittable piece by its centre and leaves systematic crossing to
        # the straddle census (table-structure.md S2.1-S2.2; LP L3767-L3790,
        # L3657-L3661); the controls are the recorded counterexample. The
        # two-column path's gutter cuts keep the track tolerance.
        if ruled:
            if any(_ruled_straddles(word, xs, rules) for word in words):
                return failed("split_word")
        else:
            clearance = TABLE_TRACK_TOLERANCE_PT
            if any(_straddles(word, xs, clearance) for word in words):
                return failed("split_word")
    if ruled and v_index is not None and len(xs) > 2:
        interior_xs = xs[1:-1]
        for row in visual_rows:
            row_height = statistics.median(w.bbox[3] - w.bbox[1] for w in row)
            row_top: float | None = None
            row_bottom: float | None = None
            for x in interior_xs:
                if _has_gutter(row, x, row_height=row_height):
                    continue
                if row_top is None or row_bottom is None:
                    row_top = min(w.bbox[1] for w in row)
                    row_bottom = max(w.bbox[3] for w in row)
                if not v_index.covers(x, row_top, row_bottom):
                    return failed("no_gutter")
    # Collinear cell edges can form one full-width barrier. These separate
    # bands inside the vertical extent; they need not be outer frame edges.
    # Incomplete underlines and offset pieces cannot divide columns. A rule
    # band takes its columns from gutters, but its rules still separate rows.
    # A rule band is measured against its rules' own extent, so a region box
    # that grows past the rules cannot make their barriers vanish.
    left, right = x0, x1
    if "rule_band" in region.evidence:
        flat = [r for r in rules if r.orientation == "h"]
        if flat:
            left = min(r.bbox[0] for r in flat)
            right = max(r.bbox[2] for r in flat)
    horizontal = (
        _horizontal_barriers(rules, left, right)
        if ruled or "rule_band" in region.evidence
        else ()
    )
    ys = _coordinates(horizontal, y0, y1)
    rule_evidence = any(kind in region.evidence for kind in _RULE_EVIDENCE)
    logical: list[list[Word]] = []
    boxes: list[tuple[tuple[float, float], ...]] = []
    # Ruled path only, parallel to logical/boxes: geometry-backed blank
    # bands, which index compaction keeps as grid structure (see below),
    # and each row's top boundary for the rowspan mask (`_rowspan_mask`).
    blank_backed: list[bool] = []
    painted_padding: list[bool] = []
    bounds: list[tuple[float, float]] = []
    # Per row: whether it starts a drawn band, a horizontal rule above it.
    drawn_starts: list[bool] = []
    # Single-column route only: a blank band shorter than this is a phantom
    # row (LP `collapse_phantom_rows`) and leaves the output.
    thin_limit = 0.0
    # Liteparse's row assignment (LP L3673-L3686, L3729-L3732): a line whose
    # centre-y lies outside the grid is not consumed, so its words stay
    # homeless and the conservation check below abstains. Each word (our
    # span) then goes to the band holding its own centre-y, clamped to the
    # grid. Intervals are closed and the first match wins (`find_bucket`).
    bands: list[list[tuple[Word, ...]]] = [[] for _ in range(len(ys) - 1)]
    for row in visual_rows:
        middle = (min(w.bbox[1] for w in row) + max(w.bbox[3] for w in row)) / 2
        if not ys[0] <= middle <= ys[-1]:
            continue
        by_band: dict[int, list[Word]] = {}
        for word in row:
            y = min(max((word.bbox[1] + word.bbox[3]) / 2, ys[0]), ys[-1])
            index = next(
                k for k, (a, b) in enumerate(itertools.pairwise(ys)) if a <= y <= b
            )
            by_band.setdefault(index, []).append(word)
        for index, band_words in by_band.items():
            bands[index].append(tuple(band_words))
    # Liteparse's ruled grid needs at least three row boundaries (LP
    # L4468-L4478) and, after it drops text-less border strips, at least two
    # rows (LP L4506-L4518); only then is each drawn band a row (LP
    # L3673-L3686). Our path keeps blank bands, so the second gate counts
    # bands with words. An open outer band holding words is liteparse's
    # extended boundary row (`extend_to_perpendicular_extent`, LP
    # L4267-L4300, called at L4408-L4436 before the L4468 gate) and counts;
    # text-less border strips are its phantom rows and do not, so a doubled
    # frame border has three boundaries but one text band.
    boundaries = sum(
        1 for y in horizontal if y0 - _RULE_JOIN_PT <= y <= y1 + _RULE_JOIN_PT
    )
    # A band is drawn when both edges lie on a horizontal barrier; an open
    # outer band takes its edge from the vertical rules alone.
    drawn_bands = [
        all(any(abs(y - edge) <= _RULE_JOIN_PT for y in horizontal) for edge in edges)
        for edges in itertools.pairwise(ys)
    ]
    row_ruled = ruled and boundaries >= 3 and sum(1 for band in bands if band) >= 2
    occupied = {column(word) for word in words} if row_ruled else set()
    phantom_bands = (
        _painted_phantom_bands(rules, xs, ys, bands, by_line)
        if ruled and not single_column
        else set()
    )
    for band_index, ((top, bottom), band, drawn) in enumerate(
        zip(itertools.pairwise(ys), bands, drawn_bands, strict=True)
    ):
        if not band:
            # Geometry-backed blanks enter compaction with their paint-padding
            # eligibility; authored blanks retain their original cell boxes.
            if ruled and drawn:
                logical.append([])
                boxes.append(((top, bottom),) * count)
                blank_backed.append(True)
                painted_padding.append(band_index in phantom_bands)
                bounds.append((top, top))
                drawn_starts.append(True)
            continue
        if ruled:
            # A band's first run starts at the band's drawn top edge; a later
            # run starts at the gap below the run above it.
            above_bottom: float | None = None
            runs: list[list[Word]] = []
            for run_rows, run_top, run_bottom in _subdivide_runs(
                band, xs, rules, occupied if row_ruled else None
            ):
                run = [word for row in run_rows for word in row]
                runs.append(run)
                blank_backed.append(False)
                painted_padding.append(False)
                bounds.append(
                    (top, top) if above_bottom is None else (above_bottom, run_top)
                )
                drawn_starts.append(
                    above_bottom is None
                    and any(abs(y - top) <= _RULE_JOIN_PT for y in horizontal)
                )
                above_bottom = run_bottom
            if _track_overlap(runs, column, count):
                return failed("row_overlap")
            logical.extend(runs)
            # The runs tile the band from its top edge to its bottom edge,
            # as on `main`: cell boxes are geometry, not tight word boxes
            # (frozen control `test_ruled_padding_is_not_a_column_but_
            # bounded_outer_blanks_survive`).
            boxes.extend(_row_boxes(runs, column, count, top, bottom, True))
        else:
            grouped, consumed = _logical_rows(
                band,
                column,
                (seeded is None or not seeded.inferred) and not banded_inferred,
                wrap_only,
            )
            if consumed < len(band):
                # `_logical_rows` breaks a borderless band at the first
                # non-adjacent row: the region is not one table run. Merging
                # alone never triggers this — only unconsumed rows do.
                return failed("row_overlap")
            logical.extend(grouped)
            boxes.extend(_row_boxes(grouped, column, count, top, bottom, rule_evidence))
    if {word.id for row in logical for word in row} != ids:
        return failed("split_word")
    if single_column:
        # LP's phantom eligibility applies to physical bands, before our
        # baseline subdivisions; the row floor counts the bands that survive.
        heights = [b - a for a, b in itertools.pairwise(ys)]
        populated = [
            height for height, band in zip(heights, bands, strict=True) if band
        ]
        sample = sorted(populated or heights)
        median = sample[len(sample) // 2]
        thin_limit = _PHANTOM_ROW_FRACTION * median
        if (
            sum(
                bool(band) or height >= thin_limit
                for height, band in zip(heights, bands, strict=True)
            )
            < 3
        ):
            return failed("too_few_rows")
    irregular = (
        not ruled
        and not two_column
        and _row_spacing_cv([min(w.bbox[1] for w in row) for row in logical])
        > TABLE_ROW_SPACING_MAX_CV
    )
    if seeded is not None and seeded.inferred and (len(logical) < 2 or irregular):
        # The inferred pass bails to the normal pass on too few rows or
        # irregular spacing (LP L1151-L1154, L1165-L1168).
        return None
    if (
        two_row
        and seeded is not None
        and len(logical) - seeded.body < TABLE_MIN_ROWS
        and not _two_row_plausible(
            visual_rows, seeded.body, column, count, region.bbox, lines
        )
    ):
        # Only a run that exists because the two-row relaxation fired, one
        # body row under a header, meets the plausibility gates (LP L1186).
        return None
    if len(logical) < 2:
        return failed("too_few_rows")
    if irregular:
        # GridFallback equivalent: fall through to downstream prose handling
        # (table-rows.md S2; LP L1415-L1435). Borderless-only: liteparse's
        # ruled path (`build_ruled_table_from`, L4375-L4633) has no CV test;
        # the inferred pass's CV bail (L1165-L1168) is borderless too.
        return failed("row_overlap")
    cell_words = tuple(
        tuple(
            tuple(word for word in row if column(word) == col) for col in range(count)
        )
        for row in logical
    )
    if not ruled:
        # Text-level continuation folds wrapped rows into their predecessor
        # after the grid exists (table-rows.md S4; LP L5032-L5055). Liteparse
        # merges every finished table (L5024-L5028); the ruled grid merges
        # after its gates, below.
        merged, groups = merge_continuations(
            [[cell for cell in row] for row in cell_words]
        )
        boxes = [
            tuple(
                (
                    min(boxes[i][c][0] for i in group),
                    max(boxes[i][c][1] for i in group),
                )
                for c in range(count)
            )
            for group in groups
        ]
        cell_words = tuple(tuple(row) for row in merged)
    census = _span_extents(words) if ruled else []
    if (
        len(census) >= STRADDLE_MIN_SPANS
        and _straddle_frac(census, xs[1:-1]) > STRADDLE_MAX_FRAC
    ):
        # Straddle census, ruled grids only (LP L4502 is its only caller):
        # past the 6-span sample floor, a >45% fraction of spans crossing
        # interior boundaries by 3pt on both sides rejects the grid
        # (table-structure.md S2.2; LP L3657-L3661, L3737-L3743, L3806-L3819).
        return failed("split_word")
    # Index compaction, column side: drop all-empty bands and renumber the
    # surviving offsets (table-structure.md §1.5; DM tf_predictor.py
    # L468-L480; Arm B table_cells_2d.py:564-579). `kept` is the used_cols
    # survivor list: a borderless strip survives only with words, while a
    # ruled column also survives on two physical boundaries across the row
    # extent. A divider alone does not make the region padding a bounded
    # blank cell.
    # Take the widest track extent across the band edges.
    extent_top = min(box[0] for box in boxes[0])
    extent_bottom = max(box[1] for box in boxes[-1])
    kept = [
        col
        for col in range(count)
        if any(row[col] for row in cell_words)
        or (
            ruled
            and v_index is not None
            and all(
                v_index.covers(edge, extent_top, extent_bottom)
                for edge in (xs[col], xs[col + 1])
            )
        )
    ]
    if len(kept) < (
        1 if single_column else 2 if ruled or two_column else TABLE_MIN_COLUMNS
    ):
        return failed("too_few_columns")
    # Index compaction, row side: drop all-empty logical rows — no words in
    # any kept column — except ruled geometry-backed blank bands, which stay
    # as grid structure unless they are guarded interior paint padding
    # (table-structure.md §1.5; DM tf_predictor.py
    # L468-L480; Arm B table_cells_2d.py:564-579). Word conservation means a
    # row with words always lands in a kept column, so only wordless rows
    # compact away; retained geometry-backed blanks stay in the output but out of
    # the fill/spine denominators (see stat_rows below). The xs/ys rebuild
    # has no further 1D counterpart: boxes already carry the row edges, and
    # xs stays full with kept-indexed selection (coordinates, not offsets,
    # so no stale-offset hazard).
    kept_rows = [
        r
        for r in range(len(cell_words))
        if any(cell_words[r][c] for c in kept)
        or (
            ruled
            and blank_backed[r]
            and not painted_padding[r]
            and boxes[r][0][1] - boxes[r][0][0] >= thin_limit
        )
    ]
    if len(kept_rows) < TABLE_MIN_ROWS:
        return failed("too_few_rows")
    cell_words = tuple(cell_words[r] for r in kept_rows)
    boxes = [boxes[r] for r in kept_rows]
    if ruled:
        bounds = [bounds[r] for r in kept_rows]
        drawn_starts = [drawn_starts[r] for r in kept_rows]
    # Density gate, ruled grids only (LP L4575 is its only caller): past the
    # empty-fraction ceiling the grid is prose, not a table (prose-rejection.md
    # S3.3; LP L4056-L4135). A first-column spine (>=70% filled, each cell
    # <=60 chars) lifts the ceiling to 0.75; a long-prose table under a bold
    # header passes at any fraction. Counted over non-padding cells only:
    # rule-bounded outer blank columns and fully empty bands stay in the
    # output (geometry-backed blanks) but out of the denominator, as Docling
    # compacts all-empty rows and columns before its statistics (§1.5,
    # tf_predictor L468-L480). Liteparse counts every row and column left by
    # its phantom collapse (L4066); the frozen blank-geometry controls are the
    # recorded reason (docs/decisions.md, track-admission departures).
    if ruled:
        stat_cols = list(kept)
        while (
            v_index is not None
            and len(stat_cols) > 2
            and not any(row[stat_cols[0]] for row in cell_words)
            and v_index.covers(xs[stat_cols[0]], extent_top, extent_bottom)
        ):
            stat_cols.pop(0)
        while (
            v_index is not None
            and len(stat_cols) > 2
            and not any(row[stat_cols[-1]] for row in cell_words)
            and v_index.covers(xs[stat_cols[-1] + 1], extent_top, extent_bottom)
        ):
            stat_cols.pop()
        # A spanned cell excuses itself only when the head of its merged run
        # carries text (table-structure.md S2.2; LP L4066-L4085). The mask
        # reads the drawn row boundaries, not the runs' word tops (LP
        # L4011-L4052).
        mask_full = _rowspan_mask(rules, xs, bounds)
        mask = [[row[c] for c in stat_cols] for row in mask_full]
        stat_rows = [
            r for r, row in enumerate(cell_words) if any(row[c] for c in stat_cols)
        ]
        total = len(stat_rows) * len(stat_cols)
        empty = 0
        for r in stat_rows:
            row = cell_words[r]
            for j, c in enumerate(stat_cols):
                if row[c]:
                    continue
                head = r
                while head > 0 and mask[head][j]:
                    head -= 1
                if head < r and cell_words[head][c]:
                    continue
                empty += 1
        stats = [[cell_words[r][c] for c in stat_cols] for r in stat_rows]
        ceiling = (
            TABLE_MAX_EMPTY_CELL_FRACTION_WITH_SPINE
            if _has_spine(stats)
            else TABLE_MAX_EMPTY_CELL_FRACTION
        )
        if total and empty / total > ceiling and not _long_prose_table(stats, by_line):
            return failed("too_few_columns")
    cell_boxes = tuple(
        tuple((spans[col][0], row[col][0], spans[col][1], row[col][1]) for col in kept)
        for row in boxes
    )
    selected = tuple(tuple(row[col] for col in kept) for row in cell_words)
    if ruled:
        # Liteparse folds continuation rows in every finished table, after
        # its gates (LP L5024-L5028); the borderless path merged above.
        merged, groups = merge_continuations(
            [list(row) for row in selected],
            header_rule_below=len(drawn_starts) > 1 and drawn_starts[1],
        )
        # Liteparse's `ys.len() < 3` gate calls a grid with no inner row
        # boundary "just a callout box" (LP L4463-L4478), and its row floor
        # (L4506-L4518) wants two rows. Its raw gate fails frozen
        # frame-only controls, so the rule is counted on our subdivided,
        # merged rows: a frame with fewer than three row boundaries and one
        # final row is a callout (docs/decisions.md, "Reject one-row frames
        # with two row boundaries as callout boxes").
        if len(merged) < 2 and boundaries < 3:
            return failed("too_few_rows")
        cell_boxes = tuple(
            tuple(
                (
                    cell_boxes[group[0]][c][0],
                    min(cell_boxes[i][c][1] for i in group),
                    cell_boxes[group[0]][c][2],
                    max(cell_boxes[i][c][3] for i in group),
                )
                for c in range(len(kept))
            )
            for group in groups
        )
        selected = tuple(tuple(row) for row in merged)
    return _grid_hypothesis(by_line, cell_boxes, geometry, ruled, selected)


def _validated_inputs(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    failed: Callable[[AbstentionReason], TableHypothesis],
) -> TableHypothesis | tuple[dict[int, TextLine], set[int]]:
    """Phase 0 of `_hypothesis`: the abstention for bad input, else (by_line, ids)."""
    if not words:
        return failed("too_few_rows")
    by_line = {line.id: line for line in lines}
    if not all(
        all(math.isfinite(value) for value in word.bbox)
        and _inside(word.bbox, region.bbox)
        and word.line_id in by_line
        for word in words
    ) or not all(math.isfinite(value) for value in region.bbox):
        return failed("invalid_geometry")
    ids = {word.id for word in words}
    if any(not set(by_line[word.line_id].word_ids) <= ids for word in words):
        return failed("mixed_line")
    if any(
        not math.isfinite(by_line[word.line_id].baseline)
        or not all(math.isfinite(value) for value in by_line[word.line_id].bbox)
        for word in words
    ):
        return failed("invalid_geometry")
    return by_line, ids


def _region_rules(region: Region, geometry: PageGeometry) -> tuple[Rule, ...]:
    """Phase 1 of `_hypothesis`: visible drawn rules in `region`, header frames out."""
    rules = tuple(
        rule
        for rule in page_drawn_rules(geometry)
        if rule.visible
        and all(math.isfinite(value) for value in rule.bbox)
        and rule.bbox[0] <= region.bbox[2]
        and region.bbox[0] <= rule.bbox[2]
        and rule.bbox[1] <= region.bbox[3]
        and region.bbox[1] <= rule.bbox[3]
    )
    for frame in region.frames:
        rules = _without_header_frame(rules, frame)
    return rules


def _vertical_rule_columns(
    rules: tuple[Rule, ...], x0: float, y0: float, x1: float, y1: float
) -> tuple[tuple[Rule, ...], list[float], tuple[float, ...]]:
    """Phase 2 of `_hypothesis`: (rules, vertical, xs), decorative stubs dropped."""
    v_rules = [r for r in rules if r.orientation == "v"]
    # Liteparse cluster_v_segments (L3313) and filter_short_vlines (L4222-L4243):
    # Collinear vertical segments within TABLE_GRID_CLUSTER_PT (2.0 pt) merge
    # into contiguous spans. Clusters covering less than RULED_VLINE_MIN_COVERAGE
    # (20%) of the region height are decorative stubs when at least three
    # multi-column boundaries survive (two boundaries is one column, not a grid).
    v_clusters: list[tuple[float, list[tuple[float, float]], list[Rule]]] = []
    for r in sorted(v_rules, key=lambda r: (r.bbox[0] + r.bbox[2]) / 2):
        mid_x = (r.bbox[0] + r.bbox[2]) / 2
        r_top = max(r.bbox[1], y0)
        r_bot = min(r.bbox[3], y1)
        if r_bot <= r_top:
            continue
        if v_clusters and abs(v_clusters[-1][0] - mid_x) <= TABLE_GRID_CLUSTER_PT:
            v_clusters[-1][1].append((r_top, r_bot))
            v_clusters[-1][2].append(r)
        else:
            v_clusters.append((mid_x, [(r_top, r_bot)], [r]))

    table_height = max(y1 - y0, 1.0)
    kept_clusters = [
        c
        for c in v_clusters
        if _covered_height(c[1]) / table_height >= RULED_VLINE_MIN_COVERAGE
    ]
    kept_xs = [
        statistics.median((r.bbox[0] + r.bbox[2]) / 2 for r in c[2])
        for c in kept_clusters
    ]
    if (
        len(kept_clusters) >= 3
        and len(_coordinates(kept_xs, max(x0, min(kept_xs)), min(x1, max(kept_xs))))
        >= 3
    ):
        kept_v_rules = tuple(r for c in kept_clusters for r in c[2])
        rules = tuple(r for r in rules if r.orientation != "v") + kept_v_rules
        vertical = [(r.bbox[0] + r.bbox[2]) / 2 for r in kept_v_rules]
    else:
        vertical = [(r.bbox[0] + r.bbox[2]) / 2 for r in v_rules]
    xs = _coordinates(vertical, x0, x1)
    return rules, vertical, xs


def _covered_height(intervals: Sequence[tuple[float, float]]) -> float:
    """Total length of `intervals` after merging those within `_RULE_JOIN_PT`."""
    merged: list[tuple[float, float]] = []
    for top_y, bot_y in sorted(intervals):
        if merged and top_y <= merged[-1][1] + _RULE_JOIN_PT:
            merged[-1] = (merged[-1][0], max(merged[-1][1], bot_y))
        else:
            merged.append((top_y, bot_y))
    return sum(bot_y - top_y for top_y, bot_y in merged)


def _ruled_frame(
    region: Region,
    words: Sequence[Word],
    geometry: PageGeometry,
    rules: tuple[Rule, ...],
    vertical: list[float],
    xs: tuple[float, ...],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    single_column_ok: bool,
) -> tuple[float, float, float, float, tuple[float, ...], bool, bool]:
    """Phases 3-4 of `_hypothesis`: x0, y0, x1, y1, xs, ruled, single_column."""
    single_column = False
    if vertical:
        bounded = _coordinates(vertical, max(x0, min(vertical)), min(x1, max(vertical)))
        # Border strips are not columns but they are the frame's own
        # thickness: a frame whose only text column survives the phantom
        # collapse is a one-column candidate bounded by its outer rules. If
        # that route does not admit it, the old multi-column path runs as it
        # did before.
        top = max(y0, min(r.bbox[1] for r in rules if r.orientation == "v"))
        bottom = min(y1, max(r.bbox[3] for r in rules if r.orientation == "v"))
        framed = [w for w in words if top <= (w.bbox[1] + w.bbox[3]) / 2 <= bottom]
        frame = bounded
        if len(bounded) >= 3 and _has_sole_text_column(bounded, framed):
            frame = (bounded[0], bounded[-1])
        if (
            single_column_ok
            and len(frame) == 2
            and frame[-1] - frame[0] > _RULE_JOIN_PT
            and frame[0] in vertical
            and frame[-1] in vertical
        ):
            # This route needs actual sides and actual horizontal edges: the
            # bounds supplied to _coordinates may otherwise be owner padding.
            extended = _extend_ruled_columns(
                frame, rules, words, region.bbox, top, bottom
            )
            if len(extended) == 2:
                # A barrier a hair outside the side rules' extent is still the
                # frame's edge: rule ends snap within `_RULE_JOIN_PT`.
                edges = tuple(
                    y
                    for y in _horizontal_barriers(rules, *frame)
                    if top - _RULE_JOIN_PT <= y <= bottom + _RULE_JOIN_PT
                )
                if len(edges) >= 3:
                    covered = all(
                        _covers_rule(rules, x, edges[0], edges[-1]) for x in frame
                    )
                    # Sides that do not span the edges (intermittent fill
                    # edges) are not a frame: as for a phantom collapse, the
                    # region goes on to the borderless tracks, which is
                    # liteparse's fall-through to its borderless pass.
                    if covered:
                        xs = frame
                        x0, x1 = frame
                        y0, y1 = edges[0], edges[-1]
                        single_column = True
            # If extension creates extra columns, leave the old path exactly
            # as it was; this is not a new multi-column admission route.
        if not single_column and len(bounded) >= 3:
            # Inherited region padding is not a physically bounded column.
            xs = bounded
            x0, x1 = xs[0], xs[-1]
            # A split leaf can see only one horizontal edge of the frame.
            # Its vertical rules still bound the grid rather than its padding.
            y0 = max(y0, min(r.bbox[1] for r in rules if r.orientation == "v"))
            y1 = min(y1, max(r.bbox[3] for r in rules if r.orientation == "v"))
            xs = _extend_ruled_columns(xs, rules, words, region.bbox, y0, y1)
            x0, x1 = xs[0], xs[-1]
        elif (
            not single_column
            and len(bounded) == 2
            and all(
                bounded[0] <= (w.bbox[0] + w.bbox[2]) / 2 <= bounded[1] for w in words
            )
        ):
            # A lone pair of side rules that did not admit a one-column frame
            # leaves one text column. Region padding beyond them with no word
            # in it is not a column (liteparse collapses text-less columns),
            # so the grid is not ruled and the track pass runs.
            xs = bounded
    ruled = len(xs) >= 3 or single_column
    # Liteparse forms a ruled grid only from a component with at least two
    # horizontal and two vertical segments (`find_grid_components`, LP L3395 and
    # L4899). Only the vertical half is ported: a region whose drawn vertical
    # rules form fewer than two distinct clusters is not ruled, so a shaded box
    # showing one edge no longer reads as a grid. The horizontal half is not
    # ported: with liteparse's fall-through it regresses chart labels (failure
    # type B, cut-first layout) and with abstention it breaks the frozen
    # frame-only controls (docs/decisions.md, "Require two vertical rule
    # clusters before reading a region as ruled").
    if ruled and _distinct_coordinates(vertical) < 2:
        ruled = False
        single_column = False
    # Liteparse rejects a ruled grid covering nearly the whole page as a page
    # border (LP L3184, L4484-L4494); its lines go on to the borderless pass.
    # Liteparse also needs an inner horizontal rule (L4468-L4478); that gate is
    # not ported whole, because ruled frames with no inner rule are frozen
    # ruled controls (docs/decisions.md, track-admission departures). Its
    # narrowing is applied after the continuation merge below: a frame with
    # two row boundaries whose rows fold into one is a callout box.
    if (
        ruled
        and geometry.width > 0
        and geometry.height > 0
        and (x1 - x0) / geometry.width * ((y1 - y0) / geometry.height)
        > TABLE_MAX_PAGE_COVERAGE
    ):
        ruled = False
        single_column = False
        x0, y0, x1, y1 = region.bbox
    return x0, y0, x1, y1, xs, ruled, single_column


def _ruled_straddles(word: Word, xs: tuple[float, ...], rules: Sequence[Rule]) -> bool:
    """Whether the word straddles an interior divider with a drawn rule through it."""
    for divider in xs[1:-1]:
        if (
            word.bbox[0] < divider - _RULE_JOIN_PT
            and word.bbox[2] > divider + _RULE_JOIN_PT
        ):
            # Only veto if a vertical rule actually exists at this divider
            # intersecting the word's vertical span.
            if any(
                r.orientation == "v"
                and abs((r.bbox[0] + r.bbox[2]) / 2 - divider) <= _RULE_JOIN_PT
                and r.bbox[1] < word.bbox[3]
                and r.bbox[3] > word.bbox[1]
                for r in rules
            ):
                return True
    return False


def _grid_hypothesis(
    by_line: Mapping[int, TextLine],
    cell_boxes: tuple[tuple[BBox, ...], ...],
    geometry: PageGeometry,
    ruled: bool,
    selected: tuple[tuple[tuple[Word, ...], ...], ...],
) -> TableHypothesis:
    """Assemble the `TableGrid` from the kept cells and wrap it as the result."""
    # `_column` already holds every word inside the grid's outer edges.
    # A word within the straddle clearance of an interior divider is
    # assigned by centre, so no per-cell containment check follows.
    bbox = bbox_union(box for row in cell_boxes for box in row)
    cells = tuple(tuple(_cell_text(cell, by_line) for cell in row) for row in selected)
    table = TableGrid(
        rows=tuple(tuple(cell[0] for cell in row) for row in cells),
        bbox=bbox,
        provenance="vector-grid" if ruled else "borderless",
        chart_marks=bool(chart_signals(geometry.paths, bbox)),
        cell_word_ids=tuple(
            tuple(tuple(w.id for w in cell) for cell in row) for row in selected
        ),
        cell_bboxes=cell_boxes,
        cell_inlines=tuple(tuple(cell[1] for cell in row) for row in cells),
    )
    return TableHypothesis(table, None)
