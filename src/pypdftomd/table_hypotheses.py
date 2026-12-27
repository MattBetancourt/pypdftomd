# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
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
from pypdftomd.glyphs import strip_script_markup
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
# Partial-row spacing thresholds, in multiples of the row line height
# (max of the two physical row heights and 1.0 pt).
# A multi-cell row at least this far below the previous row's bottom is sparse.
_SPARSE_ROW_GAP: Final = 0.5
# A partial row within this top-to-top pitch of the previous row wraps into it.
_WRAP_PITCH: Final = 1.5
# Minimum logical rows required for a table hypothesis.
TABLE_MIN_ROWS: Final = 2
# Maximum coefficient of variation for borderless row spacing.
TABLE_ROW_SPACING_MAX_CV: Final = 0.5
# Straddle census: a span crossing an interior boundary by this margin on both
# sides counts; the grid is rejected past the sample size and fraction.
STRADDLE_MARGIN_PT: Final = 3.0
STRADDLE_MIN_SPANS: Final = 6
STRADDLE_MAX_FRAC: Final = 0.45
# Base empty-cell fraction ceiling for ruled grids.
TABLE_MAX_EMPTY_CELL_FRACTION: Final = 0.30
# First-column spine relaxation: a label column (>=70% filled, each cell
# <=60 UTF-8 bytes) lifts the empty-cell fraction ceiling to 0.75.
TABLE_SPINE_MIN_FILL: Final = 0.70
TABLE_SPINE_MAX_CHARS: Final = 60
TABLE_MAX_EMPTY_CELL_FRACTION_WITH_SPINE: Final = 0.75
# Long-prose-table relaxation: at least this many rows and columns, a header
# band of the first rows covering this many columns, all bold, and one inner
# column at the spine fill.
_LONG_PROSE_MIN_ROWS: Final = 5
_LONG_PROSE_MIN_COLUMNS: Final = 3
_LONG_PROSE_HEADER_ROWS: Final = 4
_LONG_PROSE_MIN_HEADER_COLUMNS: Final = 3
# Phantom border-strip thresholds: a text-less column narrower than this
# fraction of the median text-bearing column (or text-less row shorter than
# `_PHANTOM_ROW_FRACTION` of the median text-bearing row) is a border strip.
_PHANTOM_COLUMN_FRACTION: Final = 0.3
_PHANTOM_ROW_FRACTION: Final = 0.8
# Ruled grid tolerances: outer x overhang slack, rule clustering tolerance,
# and maximum page-coverage ratio before treating a frame as a page border.
TABLE_GRID_X_SLACK_PT: Final = 6.0
TABLE_GRID_CLUSTER_PT: Final = 2.0
# Minimum column-boundary clustering and perpendicular extension distance.
TABLE_COL_BOUNDARY_CLUSTER_PT: Final = 6.0
TABLE_MAX_PAGE_COVERAGE: Final = 0.95
# Ruled grid vertical rule floor: a vertical segment or collinear cluster covering
# less than this fraction of the table extent is a stub or icon box, not a column
# divider.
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

    Used for the two-column rule-band path only; wider borderless grids use
    track assignment (``assign_tracks``). A word crossing a cut on both sides
    has no column home so a spanning heading cannot erase a column boundary.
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

    Compares each sorted coordinate against the first coordinate of its cluster
    rather than chaining against the previous value.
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
        "_intersect_by_x",
        "_mid_xs",
        "_raw_by_x",
        "_rules",
        "_v_by_y0_starts",
        "_v_prefix_max_y1",
        "_v_segments",
    )

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules: Sequence[Rule] = rules
        self._chains_by_x: dict[
            float, tuple[tuple[float, ...], tuple[float, ...]] | None
        ] = {}
        self._raw_by_x: dict[float, tuple[tuple[float, float], ...]] = {}
        self._intersect_by_x: dict[
            float, tuple[tuple[float, ...], tuple[float, ...]]
        ] = {}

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
                self._v_by_y0_starts: tuple[float, ...] = ()
                self._v_prefix_max_y1: tuple[float, ...] = ()
                return
            if rule.orientation == "v":
                mid_x = (bbox[0] + bbox[2]) / 2
                if not math.isfinite(mid_x):
                    self._fallback = True
                    self._mid_xs = ()
                    self._v_segments = ()
                    self._v_by_y0_starts = ()
                    self._v_prefix_max_y1 = ()
                    return
                v_segments.append((mid_x, bbox[1], bbox[3]))

        self._fallback = False
        v_segments.sort(key=lambda seg: seg[0])
        self._v_segments = tuple(v_segments)
        self._mid_xs = tuple(seg[0] for seg in v_segments)
        by_y0 = sorted(((y0, y1) for _, y0, y1 in v_segments), key=lambda seg: seg[0])
        self._v_by_y0_starts = tuple(y0 for y0, _ in by_y0)
        prefix_max: list[float] = []
        running = -math.inf
        for _, y1 in by_y0:
            if y1 > running:
                running = y1
            prefix_max.append(running)
        self._v_prefix_max_y1 = tuple(prefix_max)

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

    def has_spanning_rule(self, top: float, bottom: float) -> bool:
        """Return whether any vertical rule spans ``[top, bottom]``."""
        if self._fallback or not (math.isfinite(top) and math.isfinite(bottom)):
            return any(
                rule.orientation == "v"
                and rule.bbox[1] <= top
                and rule.bbox[3] >= bottom
                for rule in self._rules
            )
        idx = bisect.bisect_right(self._v_by_y0_starts, top)
        return idx > 0 and self._v_prefix_max_y1[idx - 1] >= bottom

    def intersects(self, x: float, y0: float, y1: float) -> bool:
        """Return whether any vertical rule near ``x`` intersects ``(y0, y1)``."""
        if self._fallback or not (
            math.isfinite(x) and math.isfinite(y0) and math.isfinite(y1)
        ):
            return any(
                r.orientation == "v"
                and abs((r.bbox[0] + r.bbox[2]) / 2 - x) <= _RULE_JOIN_PT
                and r.bbox[1] < y1
                and r.bbox[3] > y0
                for r in self._rules
            )
        cached = self._intersect_by_x.get(x)
        if cached is None:
            margin = _RULE_JOIN_PT + max(1.0, abs(x)) * 1e-12
            lo = bisect.bisect_left(self._mid_xs, x - margin)
            hi = bisect.bisect_right(self._mid_xs, x + margin)
            matched = sorted(
                (
                    (seg_y0, seg_y1)
                    for mid_x, seg_y0, seg_y1 in self._v_segments[lo:hi]
                    if abs(mid_x - x) <= _RULE_JOIN_PT
                ),
                key=lambda interval: interval[0],
            )
            starts = tuple(seg_y0 for seg_y0, _ in matched)
            prefix_max: list[float] = []
            running = -math.inf
            for _, seg_y1 in matched:
                if seg_y1 > running:
                    running = seg_y1
                prefix_max.append(running)
            cached = (starts, tuple(prefix_max))
            self._intersect_by_x[x] = cached
        starts, prefix_max_y1 = cached
        idx = bisect.bisect_left(starts, y1)
        return idx > 0 and prefix_max_y1[idx - 1] > y0


class _HorizontalRuleIndex:
    """Reusable spatial index over horizontal rules sorted by vertical midpoint."""

    __slots__ = ("_fallback", "_h_mid_ys", "_h_segments", "_rules")

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules: Sequence[Rule] = rules
        h_segments: list[tuple[float, float, float]] = []
        for rule in rules:
            bbox = rule.bbox
            if not (
                math.isfinite(bbox[0])
                and math.isfinite(bbox[1])
                and math.isfinite(bbox[2])
                and math.isfinite(bbox[3])
            ):
                self._fallback = True
                self._h_mid_ys: tuple[float, ...] = ()
                self._h_segments: tuple[tuple[float, float, float], ...] = ()
                return
            if rule.orientation == "h":
                mid_y = (bbox[1] + bbox[3]) / 2
                if not math.isfinite(mid_y):
                    self._fallback = True
                    self._h_mid_ys = ()
                    self._h_segments = ()
                    return
                h_segments.append((mid_y, bbox[0], bbox[2]))
        self._fallback = False
        h_segments.sort(key=lambda seg: seg[0])
        self._h_segments = tuple(h_segments)
        self._h_mid_ys = tuple(seg[0] for seg in h_segments)

    def segments_in_y(
        self, y_lo: float, y_hi: float
    ) -> list[tuple[float, float]] | None:
        """Return ``(x0, x1)`` for horizontal rules with ``y_lo <= mid_y <= y_hi``."""
        if self._fallback or not (math.isfinite(y_lo) and math.isfinite(y_hi)):
            return None
        if y_lo > y_hi:
            return []
        eps = max(1.0, abs(y_lo), abs(y_hi)) * 1e-12
        lo = bisect.bisect_left(self._h_mid_ys, y_lo - eps)
        hi = bisect.bisect_right(self._h_mid_ys, y_hi + eps)
        return [
            (x0, x1)
            for mid_y, x0, x1 in self._h_segments[lo:hi]
            if y_lo <= mid_y <= y_hi
        ]


def _has_near_barrier(sorted_barriers: Sequence[float], edge: float) -> bool:
    if not sorted_barriers:
        return False
    if not math.isfinite(edge):
        return any(abs(y - edge) <= _RULE_JOIN_PT for y in sorted_barriers)
    idx = bisect.bisect_left(sorted_barriers, edge)
    if idx < len(sorted_barriers) and abs(sorted_barriers[idx] - edge) <= _RULE_JOIN_PT:
        return True
    return idx > 0 and abs(sorted_barriers[idx - 1] - edge) <= _RULE_JOIN_PT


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

    Words overhanging the grid's outer edges by more than
    ``TABLE_GRID_X_SLACK_PT`` return None so the caller abstains rather than
    dropping owned words; words within the slack clamp to the outer column.
    Words near an interior divider take the column holding their centroid.
    """
    slack = TABLE_GRID_X_SLACK_PT
    if word.bbox[0] < xs[0] - slack or word.bbox[2] > xs[-1] + slack:
        return None
    centre = (word.bbox[0] + word.bbox[2]) / 2
    return bisect.bisect_right(xs, centre, 1, len(xs) - 1) - 1


def _has_sole_text_column(xs: Sequence[float], words: Sequence[Word]) -> bool:
    """Whether phantom border strips leave exactly one column.

    Drops empty columns narrower than ``_PHANTOM_COLUMN_FRACTION`` of the
    upper-middle text-bearing column width (such as doubled frame borders),
    returning True when only one text-bearing column remains.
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

    Keeps an unsplit phrase intact when no vertical rule is drawn through its
    row and no geometric gutter exists at the cut, assigning the merged unit to
    the column holding its centre. Drawn dividers and real gutters still split
    normally. Returns overrides only for words in merged units.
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
    *,
    h_index: _HorizontalRuleIndex | None = None,
) -> bool:
    """Whether a horizontal rule separates two physical rows in these columns.

    The rule's centre must lie in the vertical gap from `upper` (the earlier
    row's bottom) to `lower` (the later row's top), widened by
    `_RULE_JOIN_PT` at each end. Horizontally it must cover the full span of
    at least one of the later row's columns, within `_RULE_JOIN_PT` at each
    end, like a cell border. A shorter underline does not divide the rows.
    """
    widths = [spans[column] for column in columns if column is not None]
    if not widths:
        return False
    if h_index is not None:
        segs = h_index.segments_in_y(upper - _RULE_JOIN_PT, lower + _RULE_JOIN_PT)
        if segs is not None:
            return any(
                x0 <= left + _RULE_JOIN_PT and x1 >= right - _RULE_JOIN_PT
                for x0, x1 in segs
                for left, right in widths
            )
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

    True when the row occupies a single column whose cell aligns to the track
    and its top-to-top pitch from ``head`` (the line that opened the row above)
    is within ``_WRAP_PITCH`` line heights. Multi-column continuations stay
    separate here and are resolved later by ``merge_continuations``.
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

    Prevents two subdivided rows within a ruled band from overlapping vertically
    in the same column; overlapping cells cause the caller to abstain as
    ``row_overlap``.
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

    Ends the run at the first non-adjacent row or unwrappable ``wrap_only``
    row (so the caller abstains as ``row_overlap``). When ``wraps`` is true,
    only single-column wraps (``_wraps``) merge upward; every other row starts
    a new logical row. Returns ``(groups, consumed_count)``.
    """
    logical: list[list[Word]] = []
    head: Sequence[Word] = ()
    consumed = 0
    for row in rows:
        columns = {column(word) for word in row}
        # Measure adjacency from the line that opened the previous logical row.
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
    cells stay contiguous and disjoint.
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

    Within a band every row gets midpoint edges; rule evidence licenses
    per-track edges, otherwise every column shares the row midpoints.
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
    *,
    h_index: _HorizontalRuleIndex | None = None,
    homes: Mapping[int, int] | None = None,
) -> list[tuple[list[list[Word]], float, float]]:
    """Split a ruled band's visual rows into runs, one per logical row.

    Treats a band as a single drawn row when it has fewer than
    ``TABLE_MIN_COLUMNS`` occupied columns or at most one complete line,
    splitting only on a far line (> ``_WRAP_PITCH``) landing in an already
    filled column that is not a wrapped tail (``_far_wrap``). Otherwise
    subdivides row groups on complete lines, sparse multi-track gaps, value-like
    partials, or partial horizontal rules between rows. When ``homes`` is
    provided, words in merged units stay in their homed column so subdivision
    agrees with ``_homed_column`` and ``_track_overlap``. Returns per-run rows
    and tight ``(top, bottom)`` edges.
    """
    ranges = [(xs[i], xs[i + 1]) for i in range(len(xs) - 1)]
    column: Callable[[Word], int | None] = (
        functools.partial(_column, xs=xs)
        if homes is None
        else functools.partial(_homed_column, xs=xs, homes=homes)
    )
    analysed = []
    for row in band:
        # Split pieces that cross a drawn column divider by each word's column.
        grouped = [
            (col, tuple(group))
            for piece in split_row_cells(row)
            for col, group in itertools.groupby(piece, key=column)
        ]
        pieces = tuple(group for _, group in grouped)
        mapping = [
            col
            if homes and any(word.id in homes for word in group)
            else match_track(*cell_span(group), ranges)
            for col, group in grouped
        ]
        analysed.append((pieces, mapping))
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
            # Pitch/gap checks compare against the run's opening line; rule
            # separation below checks the immediately preceding line.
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
                    and _rule_between(
                        rules,
                        ranges,
                        row_cols,
                        prev_bottom,
                        row_top,
                        h_index=h_index,
                    )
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

    Returns population standard deviation divided by mean pitch, or ``inf``
    when the mean pitch is non-positive.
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

    Requires the line to stay within the row adjacency window of the line above,
    align every piece to a subset of the preceding line's columns, contain no
    value-like cell or bare integer under a non-lettered cell, and soft-wrap
    each column's text. A first-column piece joins only if it starts lowercase
    so a new record label starts its own row.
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
            or (track == 0 and not strip_script_markup(text).lstrip()[:1].islower())
        ):
            return False
    return True


def _has_spine(rows: Sequence[Sequence[Sequence[Word]]]) -> bool:
    """Whether the first column is a label spine licensing sparse cells.

    True when at least 70% of first-column cells are filled and each joined
    cell text is at most 60 UTF-8 bytes.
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

    Reads visible non-whitespace runs via ``Word.span_runs``; words without
    recorded span runs contribute no span to the straddle census.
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
    """Extend ruled columns outward to horizontal stroke endpoints.

    Uses horizontal strokes overlapping the existing columns within the
    region's vertical extent (clipped to the region) and owned span extents to
    extend outer edges while keeping existing snapped boundaries intact.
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

    A span counts when its extent, inset by the margin at both ends, still
    reaches across a divider.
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

    True when the grid has at least five rows and three columns, the first four
    rows fill at least three columns with all-bold cells, and at least one
    inner column meets the spine fill threshold.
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
    *,
    v_index: _VerticalRuleIndex | None = None,
    h_index: _HorizontalRuleIndex | None = None,
) -> list[list[bool]]:
    """Per-cell 'merged with the cell above' mask, read from the rules.

    A boundary with no horizontal stroke across the column continues a
    rowspan only while a vertical rule runs through it. Rules match within
    ``TABLE_GRID_CLUSTER_PT`` and close a cell when covering its horizontal
    centre. Used only as a density excuse, never to merge rows or emit spans.
    """
    tol = TABLE_GRID_CLUSTER_PT
    num_cols = len(edges) - 1
    mask = [[False] * num_cols for _ in range(len(boundaries))]
    centres = [(edges[c] + edges[c + 1]) / 2 for c in range(num_cols)]
    for r in range(1, len(boundaries)):
        upper, lower = boundaries[r]
        continues = (
            v_index.has_spanning_rule(upper - tol, lower + tol)
            if v_index is not None
            else any(
                rule.orientation == "v"
                and rule.bbox[1] <= upper - tol
                and rule.bbox[3] >= lower + tol
                for rule in rules
            )
        )
        if not continues:
            continue
        segs = (
            h_index.segments_in_y(upper - tol, lower + tol)
            if h_index is not None
            else None
        )
        if segs is not None:
            valid_segs = sorted((x0, x1) for x0, x1 in segs if x0 <= x1)
            starts: list[float] = []
            ends: list[float] = []
            for x0, x1 in valid_segs:
                if ends and x0 <= ends[-1]:
                    if x1 > ends[-1]:
                        ends[-1] = x1
                else:
                    starts.append(x0)
                    ends.append(x1)
            for c, centre in enumerate(centres):
                idx = bisect.bisect_right(starts, centre) - 1
                stroked = idx >= 0 and ends[idx] >= centre
                mask[r][c] = not stroked
        else:
            for c, centre in enumerate(centres):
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
    """Validate plausibility of a two-row borderless run (header + one body row).

    Requires at least one header row above the body, vertical isolation from
    neighbouring page lines outside the region, and at least
    ``TABLE_MIN_COLUMNS`` filled header cells starting with an uppercase letter
    or ASCII digit and not ending in ``,`` or ``;``.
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
        first = strip_script_markup(text)[:1]
        if not (first.isupper() or first in ASCII_DIGITS):
            return False
        if text.endswith((",", ";")):
            return False
    return filled >= TABLE_MIN_COLUMNS


def _without_header_frame(rules: Sequence[Rule], frame: BBox) -> tuple[Rule, ...]:
    """``rules`` less those of one absorbed ``frame`` (``Region.frames``).

    A frame rule lies inside the frame's box grown by ``_RULE_JOIN_PT``, the
    tolerance region typing joined it with; any rule outside, a body rule
    included, stays.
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


@dataclass(frozen=True, slots=True)
class _HypothesisContext:
    by_line: Mapping[int, TextLine]
    ids: set[int]
    rules: tuple[Rule, ...]
    xs: tuple[float, ...]
    x0: float
    y0: float
    x1: float
    y1: float
    ruled: bool
    single_column: bool
    visual_rows: tuple[tuple[Word, ...], ...]
    v_index: _VerticalRuleIndex | None
    h_index: _HorizontalRuleIndex | None


def _prepare_hypothesis_context(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    by_line: Mapping[int, TextLine] | None,
) -> TableHypothesis | _HypothesisContext:
    def failed(reason: AbstentionReason) -> TableHypothesis:
        return TableHypothesis(None, reason)

    validated = _validated_inputs(region, words, lines, failed, by_line=by_line)
    if isinstance(validated, TableHypothesis):
        return validated
    resolved_by_line, ids = validated
    rules = _region_rules(region, geometry)
    x0, y0, x1, y1 = region.bbox
    rules, vertical, xs = _vertical_rule_columns(rules, x0, y0, x1, y1)
    x0, y0, x1, y1, xs, ruled, single_column = _ruled_frame(
        region, words, geometry, rules, vertical, xs, x0, y0, x1, y1, True
    )
    visual_rows = baseline_rows(words, resolved_by_line)
    v_index = _VerticalRuleIndex(rules) if rules else None
    h_index = _HorizontalRuleIndex(rules) if rules else None
    return _HypothesisContext(
        by_line=resolved_by_line,
        ids=ids,
        rules=rules,
        xs=xs,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        ruled=ruled,
        single_column=single_column,
        visual_rows=visual_rows,
        v_index=v_index,
        h_index=h_index,
    )


def build_table_hypothesis(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    *,
    by_line: Mapping[int, TextLine] | None = None,
) -> TableHypothesis:
    """Check every owned word against one complete region-local grid.

    Drawn vertical separators take precedence over inferred ones. On the
    ruled path a word past the grid's outer slack has no column, and a word
    crossing an interior divider by more than `_RULE_JOIN_PT` on both sides
    vetoes the grid. Without vertical dividers, columns come from borderless
    tracks (inferred pass first, then first-row normal pass), except for
    two-column ``rule_band`` regions which use common-gutter cuts. If neither
    pass succeeds, a two-row fallback retries inferred tracks with body-length
    floors lifted, subject to ``_two_row_plausible``.
    """
    ctx = _prepare_hypothesis_context(region, words, lines, geometry, by_line)
    if isinstance(ctx, TableHypothesis):
        return ctx
    hypothesis = _hypothesis(region, words, lines, geometry, True, False, _ctx=ctx)
    if hypothesis is None:
        hypothesis = _hypothesis(region, words, lines, geometry, False, False, _ctx=ctx)
    # Only the inferred pass bails; the normal pass always decides.
    hypothesis = hypothesis or TableHypothesis(None, "row_overlap")
    if hypothesis.table is None and (not ctx.ruled or ctx.single_column):
        retry = _hypothesis(region, words, lines, geometry, True, True, _ctx=ctx)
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

    A strip is phantom padding only if shorter than the upper-middle populated
    height and below the distinct-line median in each nearest populated band,
    with full fill-edge coverage and no explicit cell boundary vetoing it.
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
    *,
    _ctx: _HypothesisContext | None = None,
) -> TableHypothesis | None:
    """`build_table_hypothesis` with or without the inferred pass.

    Returns None when the inferred pass bails so the caller can fall back to
    the normal pass, or when ``two_row`` fails track inference or plausibility.
    Setting ``single_column_ok=False`` forces borderless evaluation.
    """

    def failed(reason: AbstentionReason) -> TableHypothesis:
        return TableHypothesis(None, reason)

    if _ctx is None:
        prepared = _prepare_hypothesis_context(region, words, lines, geometry, None)
        if isinstance(prepared, TableHypothesis):
            return prepared
        _ctx = prepared
    by_line = _ctx.by_line
    ids = _ctx.ids
    rules = _ctx.rules
    xs = _ctx.xs
    x0, y0, x1, y1 = _ctx.x0, _ctx.y0, _ctx.x1, _ctx.y1
    ruled = _ctx.ruled
    single_column = _ctx.single_column
    visual_rows = _ctx.visual_rows
    # When a one-column ruled frame contains text that seeds a valid
    # multi-column borderless table (>= TABLE_MIN_COLUMNS), prefer that
    # multi-column table; otherwise keep the one-column frame.
    if not single_column_ok:
        ruled = False
        single_column = False
        x0, y0, x1, y1 = region.bbox
    elif single_column:
        seed = seed_tracks(visual_rows, inferred, two_row)
        if seed is not None and len(seed.tracks) >= TABLE_MIN_COLUMNS:
            tracked = _hypothesis(
                region, words, lines, geometry, inferred, two_row, False, _ctx=_ctx
            )
            if tracked is None or (
                tracked.table is not None
                and len(tracked.table.rows[0]) >= TABLE_MIN_COLUMNS
            ):
                return tracked
    # Inside a rule band with no track seed, allow a two-column common-gutter
    # cut without a spacing-CV gate; borderless regions require three columns.
    two_column = False
    banded_inferred = False
    seeded = None if ruled else seed_tracks(visual_rows, inferred, two_row)
    if two_row and seeded is None:
        # The two-row fallback runs only on inferred tracks.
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
        _ctx.v_index
        if _ctx.v_index is not None
        else _VerticalRuleIndex(rules)
        if ruled or (seeded is None and not single_column)
        else None
    )
    h_index = _ctx.h_index if ruled else None
    homes = (
        _merged_homes(visual_rows, xs, rules, v_index=v_index)
        if seeded is None and not single_column
        else {}
    )
    column: Callable[[Word], int | None] = functools.partial(
        _homed_column, xs=xs, homes=homes
    )
    if seeded is not None:
        # Borderless columns come from track seeding and per-row assignment.
        assigned = assign_tracks(visual_rows, seeded)
        if isinstance(assigned, HeaderMisaligned):
            # Stop header absorption at the first misaligned header row and
            # split at the gap below it so the body rows below stay a table.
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
        # Veto grids where a word reaches past an interior divider on both
        # sides beyond clearance (`_RULE_JOIN_PT` for drawn dividers,
        # `TABLE_TRACK_TOLERANCE_PT` for two-column gutter cuts).
        if ruled:
            if any(
                _ruled_straddles(word, xs, rules, v_index=v_index) for word in words
            ):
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
    # Single-column route: blank bands shorter than this are phantom padding.
    thin_limit = 0.0
    # Assign each line whose centre-y lies inside the grid to the first
    # band covering each word's clamped centre-y; out-of-grid lines abstain.
    bands: list[list[tuple[Word, ...]]] = [[] for _ in range(len(ys) - 1)]
    for row in visual_rows:
        middle = (min(w.bbox[1] for w in row) + max(w.bbox[3] for w in row)) / 2
        if not ys[0] <= middle <= ys[-1]:
            continue
        by_band: dict[int, list[Word]] = {}
        for word in row:
            y = min(max((word.bbox[1] + word.bbox[3]) / 2, ys[0]), ys[-1])
            index = min(max(bisect.bisect_left(ys, y) - 1, 0), len(ys) - 2)
            by_band.setdefault(index, []).append(word)
        for index, band_words in by_band.items():
            bands[index].append(tuple(band_words))
    # A ruled grid treats each drawn band as a row only when it has at least
    # three row boundaries and at least two text-bearing bands (open outer
    # bands with words count; empty border strips do not).
    boundaries = sum(
        1 for y in horizontal if y0 - _RULE_JOIN_PT <= y <= y1 + _RULE_JOIN_PT
    )
    # A band is drawn when both edges lie on a horizontal barrier; an open
    # outer band takes its edge from the vertical rules alone.
    drawn_bands = [
        all(_has_near_barrier(horizontal, edge) for edge in edges)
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
                band,
                xs,
                rules,
                occupied if row_ruled else None,
                h_index=h_index,
                homes=homes,
            ):
                run = [word for row in run_rows for word in row]
                runs.append(run)
                blank_backed.append(False)
                painted_padding.append(False)
                bounds.append(
                    (top, top) if above_bottom is None else (above_bottom, run_top)
                )
                drawn_starts.append(
                    above_bottom is None and _has_near_barrier(horizontal, top)
                )
                above_bottom = run_bottom
            if _track_overlap(runs, column, count):
                return failed("row_overlap")
            logical.extend(runs)
            # Tile subdivided runs across the full band height so cell boxes
            # reflect drawn band geometry rather than tight word bounds.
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
        # Evaluate phantom-row eligibility on physical bands before subdivision.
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
        # Bail from the inferred pass to the normal pass on too few rows or
        # irregular row spacing.
        return None
    if (
        two_row
        and seeded is not None
        and len(logical) - seeded.body < TABLE_MIN_ROWS
        and not _two_row_plausible(
            visual_rows, seeded.body, column, count, region.bbox, lines
        )
    ):
        # A two-row fallback run with one body row under a header must pass
        # the plausibility gates.
        return None
    if len(logical) < 2:
        return failed("too_few_rows")
    if irregular:
        # Reject borderless grids with irregular row spacing; ruled grids rely
        # on drawn boundaries rather than spacing CV.
        return failed("row_overlap")
    cell_words = tuple(
        tuple(
            tuple(word for word in row if column(word) == col) for col in range(count)
        )
        for row in logical
    )
    if not ruled:
        # Fold borderless text-continuation rows into their predecessor; ruled
        # grids run the same merge after density and straddle gates below.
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
        # Straddle census (ruled grids only): past the 6-span sample floor,
        # reject when >45% of spans cross interior dividers by 3 pt on both sides.
        return failed("split_word")
    # Column compaction: drop empty borderless strips and unbounded ruled
    # padding; keep ruled empty columns only when bounded by two physical
    # vertical rules across the row extent.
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
    # Row compaction: drop wordless logical rows except geometry-backed blank
    # bands (unless guarded interior paint padding). Retained blank bands stay
    # in the output grid but are excluded from density/spine denominators.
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
    # Density gate (ruled grids only): reject sparse frames above the empty-cell
    # ceiling (lifted to 0.75 with a dense first-column label spine, or bypassed
    # for bold-headed long-prose tables). Excludes geometry-backed blank outer
    # columns and empty bands from the denominator.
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
        # Excuse empty spanned cells only when the head of their vertical merge
        # carries text, using drawn row boundaries rather than word tops.
        mask_full = _rowspan_mask(rules, xs, bounds, v_index=v_index, h_index=h_index)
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
        # Fold continuation rows in finished ruled tables after density gates.
        merged, groups = merge_continuations(
            [list(row) for row in selected],
            header_rule_below=len(drawn_starts) > 1 and drawn_starts[1],
        )
        # Reject single-row frames with no inner horizontal boundary (< 3 row
        # edges and 1 final row) as callout boxes rather than tables.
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
    *,
    by_line: Mapping[int, TextLine] | None = None,
) -> TableHypothesis | tuple[Mapping[int, TextLine], set[int]]:
    """Phase 0 of `_hypothesis`: the abstention for bad input, else (by_line, ids)."""
    if not words:
        return failed("too_few_rows")
    resolved_by_line: Mapping[int, TextLine] = (
        by_line if by_line is not None else {line.id: line for line in lines}
    )
    if not all(
        all(math.isfinite(value) for value in word.bbox)
        and _inside(word.bbox, region.bbox)
        and word.line_id in resolved_by_line
        for word in words
    ) or not all(math.isfinite(value) for value in region.bbox):
        return failed("invalid_geometry")
    ids = {word.id for word in words}
    seen_lines = {word.line_id for word in words}
    for line_id in seen_lines:
        if not all(wid in ids for wid in resolved_by_line[line_id].word_ids):
            return failed("mixed_line")
    for line_id in seen_lines:
        line = resolved_by_line[line_id]
        if not math.isfinite(line.baseline) or not all(
            math.isfinite(value) for value in line.bbox
        ):
            return failed("invalid_geometry")
    return resolved_by_line, ids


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
    # Merge collinear vertical segments within TABLE_GRID_CLUSTER_PT into
    # contiguous spans; drop decorative stubs covering < RULED_VLINE_MIN_COVERAGE
    # of region height whenever at least three column boundaries survive.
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
                    # Sides that do not span the full vertical edges (e.g.
                    # intermittent fill edges) are not a frame; fall through
                    # to borderless tracks.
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
            # A lone pair of side rules without a valid one-column frame leaves
            # only empty region padding outside it; fall back to borderless tracks.
            xs = bounded
    ruled = len(xs) >= 3 or single_column
    # Require at least two distinct vertical rule clusters before treating a
    # region as ruled, so a shaded box with a single vertical edge falls back
    # to borderless tracks.
    if ruled and _distinct_coordinates(vertical) < 2:
        ruled = False
        single_column = False
    # Treat a ruled frame covering nearly the whole page as a page border and
    # fall back to borderless tracks; single-row callout frames without inner
    # horizontal rules are filtered after the continuation merge.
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


def _ruled_straddles(
    word: Word,
    xs: tuple[float, ...],
    rules: Sequence[Rule],
    *,
    v_index: _VerticalRuleIndex | None = None,
) -> bool:
    """Whether the word straddles an interior divider with a drawn rule through it."""
    if len(xs) <= 2:
        return False
    w_left, w_top, w_right, w_bot = word.bbox
    if math.isfinite(w_left) and math.isfinite(w_right):
        eps = max(1.0, abs(w_left), abs(w_right)) * 1e-12
        lo = bisect.bisect_right(xs, w_left + _RULE_JOIN_PT - eps, 1, len(xs) - 1)
        hi = bisect.bisect_left(xs, w_right - _RULE_JOIN_PT + eps, lo, len(xs) - 1)
        dividers = xs[lo:hi]
    else:
        dividers = xs[1:-1]
    for divider in dividers:
        if w_left < divider - _RULE_JOIN_PT and w_right > divider + _RULE_JOIN_PT:
            # Only veto if a vertical rule actually exists at this divider
            # intersecting the word's vertical span.
            if (
                v_index.intersects(divider, w_top, w_bot)
                if v_index is not None
                else any(
                    r.orientation == "v"
                    and abs((r.bbox[0] + r.bbox[2]) / 2 - divider) <= _RULE_JOIN_PT
                    and r.bbox[1] < w_bot
                    and r.bbox[3] > w_top
                    for r in rules
                )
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
