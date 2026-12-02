# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs and projection.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Region typing: a page's words, images and drawings as typed regions.

Stage 3 of the region-first pipeline (plan
``docs/plans/2026-10-22_region-first-redesign.md``). ``type_regions`` decides,
before any table exists, which parts of a page are figures, drawn frames,
charts, aligned blocks, lists, equations, captions and prose, and records the
evidence for each kind. Unclear evidence means ``prose``. Line evidence (math,
prose words, captions) comes from ``line_typing``. Pure: no PyMuPDF.
"""

from __future__ import annotations

import itertools
import math
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.banded_tables import (
    BandedLine,
    BandedSpan,
    BandedWord,
    detect_banded_table,
    line_pieces,
)
from pypdftomd.geometry import bbox_union
from pypdftomd.layout_cuts import (
    GUTTER_EM,
    bands,
    columns,
    horizontal_slices,
)
from pypdftomd.line_typing import (
    carve_captions,
    equation_like,
    is_caption,
    is_prose_word,
    keep_displayed,
    line_segments,
    math_evidence,
    math_font_words,
)
from pypdftomd.page_model import Region
from pypdftomd.track_runs import header_absorbed, table_runs
from pypdftomd.vector_grid import (
    bar_series,
    chart_signals,
    drawn_marks,
    page_drawn_rules,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        EvidenceKind,
        PageGeometry,
        PageText,
        RegionKind,
        RuleOrientation,
        TextLine,
        Word,
    )

# Two baselines share a row when they differ by at most this fraction of the
# smaller line height: the accepted clipped-grid line grouping
# (decisions.md, "Reject fallback grids only when an inferred column splits
# a word").
_ROW_TOLERANCE: Final = 0.5
# Drawn items this close join one component, a component's words may sit
# this far outside it, and a divider lies more than this inside it:
# pdfplumber's default snap, join and intersection tolerance.
_RULE_JOIN_PT: Final = 3.0
# Every bounding rule of a rule band (booktabs) spans at least this fraction
# of the band's widest rule: decisions.md, "Run step 6 as table repair, then
# the switch", item 2.
_BAND_RULE_SPAN: Final = 0.60
# Words that are list bullets on their own (definitional).
_BULLET_MARKERS: Final = frozenset(
    ("•", "◦", "▪", "‣", "⁃", "∙", "·", "–", "—", "*", "-")
)
# Bounded table run merging (Liteparse tables.rs L1770-L1816, L2939-L3103).
# Table rows within this multiple of median word height are adjacent (LP L46, L1297).
_TABLE_ROW_GAP_MULT: Final = 2.5
# Minimum columns for borderless table runs (LP L7-L11, L1245-L1248).
_TABLE_MIN_COLUMNS: Final = 3
# Maximum passes for the bounded fixed-point merge (LP L1770-L1816).
_MAX_TABLE_RUN_MERGE_PASSES: Final = 4
# Liteparse subset track alignment tolerance and ratio (LP L2406-L2433, L2838-L2861).
_TABLE_SUBSET_TRACK_TOLERANCE_PT: Final = 12.0
_TABLE_SUBSET_MATCH_MIN_RATIO: Final = 0.75
# Liteparse XY-cut stop bounds (projection.rs xy_cut_rec).
_MAX_DEPTH: Final = 12
_STOP_ITEMS: Final = 4


@dataclass(frozen=True, slots=True)
class Page:
    """Per-page lookups shared by the typing steps."""

    words: tuple[Word, ...]
    lines: dict[int, TextLine]
    block_lines: dict[int, tuple[TextLine, ...]]
    gutter: float
    math_font_words: frozenset[int]
    height: float = 792.0


@dataclass(frozen=True, slots=True)
class Drawn:
    """A component member: a visible rule (with its orientation) or a mark.

    ``fill_edge`` marks a rule that is only the edge of a filled rectangle.
    """

    bbox: BBox
    rule: RuleOrientation | None
    bar: bool
    fill_edge: bool = False


@dataclass(frozen=True, slots=True)
class _Item:
    """A layout item: one unclaimed word, or one drawn region kept whole."""

    bbox: BBox
    word: Word | None
    order: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Typing:
    """A region kind with the evidence that admits it."""

    kind: RegionKind
    evidence: tuple[EvidenceKind, ...]


@dataclass(frozen=True, slots=True)
class _RuleBand:
    """A kept rule band: its box, the words it claims and its bounding rules.

    ``fence`` is the part of the box no later band may enter.
    """

    box: BBox
    words: list[Word]
    top: int
    bottom: int
    fence: BBox


_PROSE: Final = Typing("prose", ())
_ALIGNED: Final = Typing("aligned_block", ("column_gap", "row_alignment"))
_CAPTION: Final = Typing("caption", ("caption_line",))
_RULE_BAND: Final = Typing("ruled_frame", ("rule_band",))


def build_page(text: PageText, geometry: PageGeometry) -> Page:
    lines = {line.id: line for line in text.lines}
    block_lines: dict[int, list[TextLine]] = {}
    for line in text.lines:
        block_lines.setdefault(line.source_block, []).append(line)
    heights = [word.bbox[3] - word.bbox[1] for word in text.words]
    return Page(
        words=text.words,
        lines=lines,
        block_lines={block: tuple(found) for block, found in block_lines.items()},
        gutter=GUTTER_EM * statistics.median(heights) if heights else 0.0,
        math_font_words=math_font_words(text, geometry),
        height=geometry.height,
    )


def _rows(page: Page, words: Sequence[Word]) -> list[list[Word]]:
    """Group words into baseline rows, top to bottom.

    A word joins the current row when its line's baseline is within
    ``_ROW_TOLERANCE`` of the smaller of its line height and the row's.
    """
    rows: list[list[Word]] = []
    row_baseline = row_height = 0.0
    for word in sorted(
        words, key=lambda w: (page.lines[w.line_id].baseline, w.bbox[0], w.id)
    ):
        line = page.lines[word.line_id]
        height = line.bbox[3] - line.bbox[1]
        if rows and abs(line.baseline - row_baseline) <= _ROW_TOLERANCE * min(
            height, row_height
        ):
            rows[-1].append(word)
            continue
        rows.append([word])
        row_baseline, row_height = line.baseline, height
    return rows


def _touch(a: BBox, b: BBox, margin: float) -> bool:
    return (
        a[0] <= b[2] + margin
        and b[0] <= a[2] + margin
        and a[1] <= b[3] + margin
        and b[1] <= a[3] + margin
    )


# Below this count, the direct active-list sweep avoids segment-tree setup.
_SWEEP_TREE_THRESHOLD: Final = 64


def _sweep_components_small(
    items: Sequence[Drawn],
    union: Callable[[int, int], None],
) -> None:
    """Direct x-sweep for small inputs or degenerate inverted bounding boxes."""
    margin = _RULE_JOIN_PT
    active: list[int] = []
    for index in sorted(range(len(items)), key=lambda i: (items[i].bbox[0], i)):
        item = items[index]
        active = [
            other for other in active if items[other].bbox[2] + margin >= item.bbox[0]
        ]
        for other in active:
            if item.rule == "h" and items[other].rule == "h":
                continue
            if _touch(item.bbox, items[other].bbox, margin):
                union(index, other)
        active.append(index)


def _drain_h_cover(
    cover_h: list[list[tuple[float, int]] | None],
    node: int,
    x0: float,
    index: int,
    union: Callable[[int, int], None],
) -> None:
    """Union ``index`` with active horizontal rules at ``node`` and collapse them."""
    entries = cover_h[node]
    if entries is None:
        return
    if len(entries) == 1:
        hx1m, h_idx = entries[0]
        if hx1m >= x0:
            union(index, h_idx)
        else:
            cover_h[node] = None
        return
    best_x1m = -math.inf
    best_idx = -1
    for hx1m, h_idx in entries:
        if hx1m >= x0:
            union(index, h_idx)
            if hx1m > best_x1m:
                best_x1m = hx1m
                best_idx = h_idx
    cover_h[node] = [(best_x1m, best_idx)] if best_idx >= 0 else None


def _absorb_non_h_subtree(
    root_node: int,
    size: int,
    x0: float,
    index: int,
    cover_x1m: list[float],
    cover_idx: list[int],
    sub_x1m: list[float],
    sub_rep: list[int],
    unified: bytearray,
    stack: list[int],
    union: Callable[[int, int], None],
) -> None:
    """Union ``index`` with all active non-horizontal items in ``root_node``'s subtree."""
    stack.append(root_node)
    while stack:
        node = stack.pop()
        if sub_x1m[node] < x0:
            unified[node] = 1
            continue
        if unified[node]:
            union(index, sub_rep[node])
            continue
        if cover_x1m[node] >= x0:
            union(index, cover_idx[node])
        if node < size:
            left_child = node << 1
            stack.append(left_child)
            stack.append(left_child | 1)
        unified[node] = 1


def _absorb_h_subtree(
    root_node: int,
    size: int,
    x0: float,
    index: int,
    cover_h: list[list[tuple[float, int]] | None],
    sub_x1m: list[float],
    sub_rep: list[int],
    unified: bytearray,
    stack: list[int],
    union: Callable[[int, int], None],
) -> None:
    """Union ``index`` with all active horizontal rules in ``root_node``'s subtree."""
    stack.append(root_node)
    while stack:
        node = stack.pop()
        if sub_x1m[node] < x0:
            cover_h[node] = None
            unified[node] = 1
            continue
        if unified[node]:
            union(index, sub_rep[node])
            continue
        _drain_h_cover(cover_h, node, x0, index, union)
        if node < size:
            left_child = node << 1
            stack.append(left_child)
            stack.append(left_child | 1)
        unified[node] = 1


def _sweep_components_tree(
    items: Sequence[Drawn],
    y0_coords: list[float],
    has_h: bool,
    union: Callable[[int, int], None],
) -> None:
    """O(n log n) x-sweep using compressed-y segment trees with subtree unification.

    Each non-inverted box ``(x0, y0, x1, y1)`` maps to closed x-interval
    ``[x0, x1 + _RULE_JOIN_PT]`` and compressed y-interval ``[ly, ry]`` over
    sorted unique ``y0`` values, which preserves ``_touch`` bit-for-bit.
    Non-horizontal items and horizontal rules live in separate trees so
    horizontal rules never join each other directly; ``unified`` marks
    subtrees whose active items already share one component, preventing
    quadratic re-traversal inside dense overlapping clusters.
    """
    margin = _RULE_JOIN_PT
    y0_index = {y: i for i, y in enumerate(y0_coords)}
    size = 1 << (len(y0_coords) - 1).bit_length()
    tree_len = size << 1
    neg_inf = -math.inf

    cover_a_x1m = [neg_inf] * tree_len
    cover_a_idx = [-1] * tree_len
    sub_a_x1m = [neg_inf] * tree_len
    sub_a_rep = [-1] * tree_len
    unified_a = bytearray(b"\x01") * tree_len

    cover_h: list[list[tuple[float, int]] | None] = [None] * tree_len if has_h else []
    sub_h_x1m = [neg_inf] * tree_len if has_h else []
    sub_h_rep = [-1] * tree_len if has_h else []
    unified_h = bytearray(b"\x01") * tree_len if has_h else bytearray()

    order = sorted(range(len(items)), key=lambda i: (items[i].bbox[0], i))
    canon: list[int] = []
    stack: list[int] = []

    for index in order:
        item = items[index]
        x0, y0, x1, y1 = item.bbox
        x1m = x1 + margin
        ly = y0_index[y0]
        ry = bisect_right(y0_coords, y1 + margin) - 1

        canon.clear()
        l_node = ly + size
        r_node = ry + size
        anc_l = 0
        anc_r = 0
        while l_node <= r_node:
            if l_node & 1:
                if not anc_l:
                    anc_l = l_node >> 1
                canon.append(l_node)
                l_node += 1
            if not (r_node & 1):
                if not anc_r:
                    anc_r = r_node >> 1
                canon.append(r_node)
                r_node -= 1
            l_node >>= 1
            r_node >>= 1

        if item.rule != "h":
            for start_u in (anc_l, anc_r):
                u = start_u
                while u:
                    if cover_a_x1m[u] >= x0:
                        union(index, cover_a_idx[u])
                    if x1m > sub_a_x1m[u]:
                        sub_a_x1m[u] = x1m
                        sub_a_rep[u] = index
                    unified_a[u] = 0
                    u >>= 1
            for v in canon:
                if sub_a_x1m[v] >= x0:
                    if unified_a[v]:
                        union(index, sub_a_rep[v])
                    else:
                        _absorb_non_h_subtree(
                            v,
                            size,
                            x0,
                            index,
                            cover_a_x1m,
                            cover_a_idx,
                            sub_a_x1m,
                            sub_a_rep,
                            unified_a,
                            stack,
                            union,
                        )
                if x1m > cover_a_x1m[v]:
                    cover_a_x1m[v] = x1m
                    cover_a_idx[v] = index
                if x1m > sub_a_x1m[v]:
                    sub_a_x1m[v] = x1m
                    sub_a_rep[v] = index
                unified_a[v] = 1

            if has_h and sub_h_x1m[1] >= x0:
                for start_u in (anc_l, anc_r):
                    u = start_u
                    while u:
                        if cover_h[u] is not None:
                            _drain_h_cover(cover_h, u, x0, index, union)
                        u >>= 1
                for v in canon:
                    if sub_h_x1m[v] >= x0:
                        if unified_h[v]:
                            union(index, sub_h_rep[v])
                        else:
                            _absorb_h_subtree(
                                v,
                                size,
                                x0,
                                index,
                                cover_h,
                                sub_h_x1m,
                                sub_h_rep,
                                unified_h,
                                stack,
                                union,
                            )
        else:
            if sub_a_x1m[1] >= x0:
                for start_u in (anc_l, anc_r):
                    u = start_u
                    while u:
                        if cover_a_x1m[u] >= x0:
                            union(index, cover_a_idx[u])
                        u >>= 1
                for v in canon:
                    if sub_a_x1m[v] >= x0:
                        if unified_a[v]:
                            union(index, sub_a_rep[v])
                        else:
                            _absorb_non_h_subtree(
                                v,
                                size,
                                x0,
                                index,
                                cover_a_x1m,
                                cover_a_idx,
                                sub_a_x1m,
                                sub_a_rep,
                                unified_a,
                                stack,
                                union,
                            )

            for start_u in (anc_l, anc_r):
                u = start_u
                while u:
                    if x1m > sub_h_x1m[u]:
                        sub_h_x1m[u] = x1m
                        sub_h_rep[u] = index
                    unified_h[u] = 0
                    u >>= 1
            for v in canon:
                entries = cover_h[v]
                if entries is None:
                    cover_h[v] = [(x1m, index)]
                else:
                    entries.append((x1m, index))
                if x1m > sub_h_x1m[v]:
                    sub_h_x1m[v] = x1m
                    sub_h_rep[v] = index
                unified_h[v] = 0


def _components(items: Sequence[Drawn]) -> list[list[int]]:
    """Group drawn items into connected components, by a sort-and-sweep on x.

    Items join when their boxes touch within ``_RULE_JOIN_PT``, except two
    horizontal rules, which join only through other items, so a stack of
    horizontal rules alone never forms one component. Members of one bar
    series also join.
    """
    count = len(items)
    if count == 0:
        return []
    if count == 1:
        return [[0]]

    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            if root_a < root_b:
                parent[root_b] = root_a
            else:
                parent[root_a] = root_b

    if count <= _SWEEP_TREE_THRESHOLD:
        _sweep_components_small(items, union)
    else:
        margin = _RULE_JOIN_PT
        has_h = False
        has_non_h = False
        has_inverted = False
        y0_set: set[float] = set()
        for item in items:
            bx0, by0, bx1, by1 = item.bbox
            if (
                not (
                    math.isfinite(bx0)
                    and math.isfinite(by0)
                    and math.isfinite(bx1)
                    and math.isfinite(by1)
                )
                or bx0 > bx1 + margin
                or by0 > by1 + margin
            ):
                has_inverted = True
                break
            if item.rule == "h":
                has_h = True
            else:
                has_non_h = True
            y0_set.add(by0)
        if has_inverted:
            _sweep_components_small(items, union)
        elif has_non_h:
            _sweep_components_tree(items, sorted(y0_set), has_h, union)

    bars = [index for index, item in enumerate(items) if item.bar]
    for run in bar_series([items[index].bbox for index in bars]):
        for a, b in itertools.pairwise(run):
            union(bars[a], bars[b])
    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


class _WordIndex:
    """Words sorted by top and by left edge, for containment queries."""

    def __init__(self, words: Sequence[Word]) -> None:
        self._by_top = sorted(words, key=lambda w: (w.bbox[1], w.id))
        self._tops = [word.bbox[1] for word in self._by_top]
        self._by_left = sorted(words, key=lambda w: (w.bbox[0], w.id))
        self._lefts = [word.bbox[0] for word in self._by_left]

    def inside(self, box: BBox) -> list[Word]:
        """Words whose box lies inside ``box``, in id order."""
        if box[3] - box[1] <= box[2] - box[0]:
            ordered, keys, low, high = self._by_top, self._tops, box[1], box[3]
        else:
            ordered, keys, low, high = self._by_left, self._lefts, box[0], box[2]
        found = [
            word
            for word in ordered[bisect_left(keys, low) : bisect_right(keys, high)]
            if box[0] <= word.bbox[0]
            and box[1] <= word.bbox[1]
            and word.bbox[2] <= box[2]
            and word.bbox[3] <= box[3]
        ]
        return sorted(found, key=lambda w: w.id)


def _has_divider(members: Sequence[Drawn], box: BBox) -> bool:
    """Whether the component has both rule directions and a rule inside ``box``.

    Inside means more than ``_RULE_JOIN_PT`` from the box's edges across the
    rule's direction.
    """
    rules = [member for member in members if member.rule is not None]
    if not {"h", "v"} <= {member.rule for member in rules}:
        return False
    for member in rules:
        low, high = (1, 3) if member.rule == "h" else (0, 2)
        middle = (member.bbox[low] + member.bbox[high]) / 2.0
        if box[low] + _RULE_JOIN_PT < middle < box[high] - _RULE_JOIN_PT:
            return True
    return False


def _drawn_typing(
    geometry: PageGeometry, members: Sequence[Drawn], box: BBox
) -> Typing | None:
    """Type one component with member words as a chart, a frame or nothing."""
    signals = chart_signals(geometry.paths, box)
    chart: list[EvidenceKind] = [
        signal for signal in ("bar_series", "chart_strokes") if signal in signals
    ]
    if chart:
        return Typing("chart", tuple(chart))
    if not _has_divider(members, box):
        return None
    evidence: set[EvidenceKind] = {"rule_frame"}
    if any(member.bar for member in members):
        evidence.add("filled_cells")
    if "invisible_shapes" in signals:
        evidence.add("invisible_shapes")
    return Typing("ruled_frame", tuple(sorted(evidence)))


def _enclosing_top_row(members: Sequence[Drawn], box: BBox) -> BBox | None:
    """The frame's top ruled row when its own rules close it, else None.

    The frame's topmost member is a horizontal rule spanning the component's
    full width (within ``_RULE_JOIN_PT`` at both ends), the next horizontal
    member rule below it closes the row across the same width, and vertical
    member rules at both side edges run from the top rule to that rule. The
    row runs between the two rules' middles and between the side rules.
    """
    horizontal = sorted(
        (member.bbox for member in members if member.rule == "h"),
        key=_middle,
    )
    if len(horizontal) < 2:
        return None
    top = horizontal[0]
    if top[1] > box[1] + _RULE_JOIN_PT or not any(
        _middle(rule) == _middle(top)
        and rule[1] <= box[1] + _RULE_JOIN_PT
        and rule[0] <= box[0] + _RULE_JOIN_PT
        and rule[2] >= box[2] - _RULE_JOIN_PT
        for rule in horizontal
    ):
        return None
    below = [rule for rule in horizontal[1:] if _middle(rule) > top[3] + _RULE_JOIN_PT]
    if not below:
        return None
    lower = _middle(below[0])
    if not any(
        _middle(rule) == lower
        and rule[0] <= box[0] + _RULE_JOIN_PT
        and rule[2] >= box[2] - _RULE_JOIN_PT
        for rule in below
    ):
        return None
    upper = _middle(top)
    sides = [
        member.bbox
        for member in members
        if member.rule == "v"
        and member.bbox[1] <= upper + _RULE_JOIN_PT
        and member.bbox[3] >= lower - _RULE_JOIN_PT
    ]
    left = [side for side in sides if abs(_middle_x(side) - box[0]) <= _RULE_JOIN_PT]
    right = [side for side in sides if abs(_middle_x(side) - box[2]) <= _RULE_JOIN_PT]
    if not left or not right:
        return None
    return (box[0] - _RULE_JOIN_PT, upper, box[2] + _RULE_JOIN_PT, lower)


def _middle_x(box: BBox) -> float:
    """Horizontal middle of a box."""
    return (box[0] + box[2]) / 2.0


def _overlap(a: BBox, b: BBox) -> bool:
    """Whether two boxes share interior area."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _middle(box: BBox) -> float:
    return (box[1] + box[3]) / 2.0


def _joined_rules(
    items: Sequence[Drawn], lone: Sequence[int]
) -> list[tuple[Drawn, int]]:
    """Lone horizontal rules with collinear segments joined, top to bottom.

    Rules whose mid-heights lie within ``_RULE_JOIN_PT`` of a line's first
    rule share that line; on a line, segments at most ``_RULE_JOIN_PT``
    apart join one rule, as ``table_hypotheses`` joins row barriers.

    Returns:
        Each joined rule with the item index of its leftmost segment.
    """
    lines: list[list[int]] = []
    for item in sorted(
        lone, key=lambda i: (_middle(items[i].bbox), items[i].bbox[0], i)
    ):
        if (
            lines
            and _middle(items[item].bbox) - _middle(items[lines[-1][0]].bbox)
            <= _RULE_JOIN_PT
        ):
            lines[-1].append(item)
        else:
            lines.append([item])
    chains: list[list[int]] = []
    for line in lines:
        reach = -float("inf")
        for item in sorted(line, key=lambda i: (items[i].bbox[0], i)):
            if items[item].bbox[0] > reach + _RULE_JOIN_PT:
                chains.append([])
            chains[-1].append(item)
            reach = max(reach, items[item].bbox[2])
    joined = [
        (
            Drawn(
                bbox_union(items[i].bbox for i in chain),
                "h",
                False,
                all(items[i].fill_edge for i in chain),
            ),
            chain[0],
        )
        for chain in chains
    ]
    joined.sort(
        key=lambda found: (
            found[0].bbox[1] + found[0].bbox[3],
            found[0].bbox[0],
            found[1],
        )
    )
    return joined


def _spans(rule: BBox, widest: BBox) -> bool:
    """Whether a rule overlaps ``widest`` and spans ``_BAND_RULE_SPAN`` of it."""
    least = _BAND_RULE_SPAN * (widest[2] - widest[0])
    overlaps = min(rule[2], widest[2]) > max(rule[0], widest[0])
    return overlaps and rule[2] - rule[0] >= least


def _table_columns(page: Page, words: Sequence[Word]) -> list[list[_Item]] | None:
    """The columns of words that read as a table rather than wrapped prose.

    The words must cut into two or more columns at word-scale gutters with
    supported sides (``_columns``), and ``_band_typing`` must type those
    columns ``aligned_block``: two or more rows with words in two or more
    columns, where not every column holds wrapped text. Otherwise None.
    """
    columns = _columns(page, [_Item(word.bbox, word, (1, word.id)) for word in words])
    if len(columns) < 2:
        return None
    typing = _band_typing(page, columns)
    if typing is None or typing.kind != "aligned_block":
        return None
    return columns


def _extents(columns: Sequence[Sequence[_Item]]) -> list[tuple[float, float]]:
    return [
        (min(item.bbox[0] for item in column), max(item.bbox[2] for item in column))
        for column in columns
    ]


def _aligned(
    page: Page, extents: Sequence[tuple[float, float]], words: Sequence[Word]
) -> list[tuple[float, float]] | None:
    """The column extents widened by ``words``, or None if the words break them.

    Extents and word boxes merge across gaps narrower than one gutter, as
    ``columns`` cuts. The words align when every merged span holds exactly
    one extent: none bridges a gutter and none opens a column of its own.
    """
    spans = sorted(
        [
            *((x0, x1, 1) for x0, x1 in extents),
            *((word.bbox[0], word.bbox[2], 0) for word in words),
        ]
    )
    merged: list[tuple[float, float, int]] = []
    for x0, x1, held in spans:
        if merged and not (merged[-1][1] < x0 and x0 - merged[-1][1] >= page.gutter):
            left, right, count = merged[-1]
            merged[-1] = (left, max(right, x1), count + held)
        else:
            merged.append((x0, x1, held))
    if any(count != 1 for _, _, count in merged):
        return None
    return [(left, right) for left, right, _ in merged]


def find_rule_band(
    page: Page,
    index: _WordIndex,
    rules: Sequence[Drawn],
    top: int,
    used: set[int],
    obstacles: Sequence[BBox],
    shared: bool,
) -> tuple[_RuleBand | None, list[int]]:
    """The rule band from ``rules[top]`` down, or None, with rules it takes.

    Lower rules outside the band's x-range are ignored. A rule shorter than
    ``_BAND_RULE_SPAN`` of the widest bounding rule is an interior rule (a
    cmidrule): allowed inside the band, never bounding it. Once column
    ``extents`` are set, a rule failing to span them within ``_RULE_JOIN_PT``
    is likewise interior. Any other rule bounds the next sub-band (the words
    between it and the previous bounding rule) when every bounding rule spans
    it (``_spans``), the grown box enters no ``obstacles`` and the sub-band is
    consistent with one table; otherwise the band stops above it.

    Until the band has columns its sub-bands are pending. A table-like
    sub-band (``_table_columns``) sets the columns when every pending word
    aligns with them (``_aligned``); pending sub-bands that read as a table
    together also set them. A pending run of two or more rows that is not a
    table may be followed only by a table-like sub-band. Once the band has
    columns, a sub-band is consistent when its words align with them and, if
    it is table-like on its own, it has as many columns. An empty sub-band
    stops the band. The band is kept when it has columns and all its words
    still read as a table. When ``rules[top]`` is a kept band's bottom rule
    (``shared``), the band also needs a bounding rule of its own between
    that rule and its bottom: two rules around one sub-band below a table
    are as likely its notes above a lone lower rule. A kept band then
    takes the rows below it that its text table run continues into
    (``_continued``), when its bottom rule is only a fill edge: the run reads
    no rule, so a drawn line stays the band's boundary.

    Returns:
        A kept band with its bounding and interior rules; a band with columns
        whose words do not read as a table as None with its bounding rules
        below ``top``; otherwise None with no rules.
    """
    bounding = [top]
    interior: list[int] = []
    widest = rules[top].bbox
    left, right = widest[0], widest[2]
    pending: list[Word] = []
    stalled = False
    extents: list[tuple[float, float]] | None = None
    count = 0
    for below in range(top + 1, len(rules)):
        rule = rules[below].bbox
        if rule[2] <= left or right <= rule[0]:
            continue
        if below in used:
            break
        if rule[2] - rule[0] < _BAND_RULE_SPAN * (widest[2] - widest[0]) or (
            extents is not None
            and (
                rule[0] > extents[0][0] + _RULE_JOIN_PT
                or rule[2] < extents[-1][1] - _RULE_JOIN_PT
            )
        ):
            interior.append(below)
            continue
        wider = max(widest, rule, key=lambda b: b[2] - b[0])
        if not all(_spans(rules[i].bbox, wider) for i in [*bounding, below]):
            break
        box = (min(left, rule[0]), rules[top].bbox[1], max(right, rule[2]), rule[3])
        if any(_overlap(box, other) for other in obstacles):
            break
        upper = rules[bounding[-1]].bbox
        sub = [
            word
            for word in index.inside(
                (
                    box[0] - _RULE_JOIN_PT,
                    upper[1] - _RULE_JOIN_PT,
                    box[2] + _RULE_JOIN_PT,
                    rule[3] + _RULE_JOIN_PT,
                )
            )
            if (len(bounding) == 1 or _middle(word.bbox) > _middle(upper))
            and _middle(word.bbox) <= _middle(rule)
        ]
        if not sub:
            break
        own = _table_columns(page, sub) if len(_rows(page, sub)) >= 2 else None
        if extents is None:
            if own is not None:
                extents = _aligned(page, _extents(own), pending)
                if extents is None:
                    break
                count = len(own)
            elif stalled:
                break
            else:
                pending.extend(sub)
                if len(_rows(page, pending)) >= 2:
                    columns = _table_columns(page, pending)
                    if columns is None:
                        stalled = True
                    else:
                        extents, count = _extents(columns), len(columns)
        else:
            if own is not None and len(own) != count:
                break
            widened = _aligned(page, extents, sub)
            if widened is None:
                break
            extents = widened
        bounding.append(below)
        widest, left, right = wider, box[0], box[2]
    if extents is None or (shared and len(bounding) < 3):
        return None, []
    bottom = bounding[-1]
    box = (left, rules[top].bbox[1], right, rules[bottom].bbox[3])
    inside = index.inside(
        (
            box[0] - _RULE_JOIN_PT,
            box[1] - _RULE_JOIN_PT,
            box[2] + _RULE_JOIN_PT,
            box[3] + _RULE_JOIN_PT,
        )
    )
    if _table_columns(page, inside) is None:
        return None, bounding[1:]
    members = [*bounding, *(i for i in interior if i < bottom)]
    grown: BBox = box
    words: list[Word] = []
    if rules[bottom].fill_edge:
        grown, words = _continued(
            page, index, box, inside, rules[bottom].bbox, obstacles
        )
    fence = grown if words else (*box[:3], rules[bottom].bbox[1])
    return _RuleBand(grown, [*inside, *words], top, bottom, fence), members


def _continued(
    page: Page,
    index: _WordIndex,
    box: BBox,
    words: Sequence[Word],
    bottom: BBox,
    obstacles: Sequence[BBox],
) -> tuple[BBox, list[Word]]:
    """The band's box grown down over the rows its text table run continues into.

    liteparse finds a table of three or more columns by its text-alignment
    scan, which reads no drawn rule or fill (LP L988-L1190, L1778-L1817): a
    row joins the run while it is adjacent to the run's last row,
    assignable to the tracks and not empty. The band's baseline rows,
    followed by the rows of the free words below the middle of its bottom
    rule that overlap its x-range, go to that scan (``table_runs``). When a
    run's body rows (its growth, not its header walk) hold the band's last
    row and go on past it, the band takes the run's rows below, up to the
    first one that would carry the grown box into ``obstacles``. A band
    absorbed as the header of a table below is the header walk's case,
    ported with its own guard in ``_absorb_header_frames``. The run needs
    the scan's three tracks; liteparse's two-column band pass stays inside
    its rules (LP L1621-L1725).

    Returns:
        The grown box and the words it took, none when the run ends in the
        band.
    """
    held = {word.id for word in words}
    line = _middle(bottom)
    below = [
        word
        for word in index.inside((-math.inf, -math.inf, math.inf, math.inf))
        if word.id not in held
        and _middle(word.bbox) > line
        and word.bbox[0] < box[2]
        and box[0] < word.bbox[2]
    ]
    if not below:
        return box, []
    own = _rows(page, words)
    rows = [*own, *_rows(page, below)]
    last = len(own) - 1
    end = next(
        (run.end for run in table_runs(rows) if run.body <= last < run.end),
        last + 1,
    )
    grown, taken = box, []
    for row in rows[last + 1 : end]:
        found = bbox_union([grown, *(word.bbox for word in row)])
        if any(_overlap(found, other) for other in obstacles):
            break
        grown = found
        taken.extend(row)
    return grown, taken


def recover_banded_table(
    page: Page,
    rules: Sequence[Drawn],
    verticals: Sequence[Drawn],
    top: int,
    used: set[int],
    obstacles: Sequence[BBox],
    shared: bool = False,
    words: Sequence[Word] | None = None,
) -> tuple[_RuleBand | None, list[int]]:
    """Recover two-column banded tables with blank response cells.

    When normal rule band discovery fails (e.g. worksheet with blank
    response cells), invokes `detect_banded_table` to find candidates.
    Enforces lateral line preservation outside the table column and strict
    2D conservation veto within the candidate bounding box.
    """
    if shared:
        return None, []
    unclaimed = words if words is not None else page.words
    unclaimed_by_id = {w.id: w for w in unclaimed}
    unclaimed_ids = set(unclaimed_by_id)
    rule_top = rules[top]
    for below in range(top + 1, len(rules)):
        if below in used:
            break
        rule_bot = rules[below]
        y0 = min(rule_top.bbox[1], rule_top.bbox[3])
        y1 = max(rule_bot.bbox[1], rule_bot.bbox[3])
        sep = y1 - y0
        if not (10.0 <= sep < 0.5 * page.height):
            continue
        overlap = max(
            min(rule_top.bbox[2], rule_bot.bbox[2])
            - max(rule_top.bbox[0], rule_bot.bbox[0]),
            0.0,
        )
        extent = max(
            rule_top.bbox[2] - rule_top.bbox[0],
            rule_bot.bbox[2] - rule_bot.bbox[0],
            1.0,
        )
        if overlap / extent < 0.6:
            continue
        if any(v.bbox[1] < y1 - 1.0 and v.bbox[3] > y0 + 1.0 for v in verticals):
            continue
        rule_box = (
            min(rule_top.bbox[0], rule_bot.bbox[0]),
            y0,
            max(rule_top.bbox[2], rule_bot.bbox[2]),
            y1,
        )
        if any(_overlap(rule_box, other) for other in obstacles):
            continue

        cand_lines = [
            line
            for line in page.lines.values()
            if line.word_ids
            and all(wid in unclaimed_ids for wid in line.word_ids)
            and y0 < (line.bbox[1] + line.bbox[3]) / 2.0 < y1
            and line.bbox[2] >= rule_box[0] - _RULE_JOIN_PT
            and line.bbox[0] <= rule_box[2] + _RULE_JOIN_PT
        ]
        cand_lines.sort(key=lambda l: (l.bbox[1], l.bbox[0]))
        if len(cand_lines) < 3:
            continue

        all_banded: list[BandedLine] = []
        for cl in cand_lines:
            lwords = [
                unclaimed_by_id[wid] for wid in cl.word_ids if wid in unclaimed_by_id
            ]
            lwords.sort(key=lambda w: w.bbox[0])
            if not lwords:
                continue
            bwords = tuple(
                BandedWord(
                    text=w.text,
                    x=w.bbox[0],
                    width=max(w.bbox[2] - w.bbox[0], 0.0),
                    ids=(w.id,),
                )
                for w in lwords
            )
            bspan = BandedSpan(
                text=cl.text,
                x=min(w.bbox[0] for w in lwords),
                width=max(w.bbox[2] for w in lwords) - min(w.bbox[0] for w in lwords),
                height=cl.bbox[3] - cl.bbox[1],
                font=cl.size,
                bold=cl.any_bold or any(w.bold for w in lwords),
                words=bwords,
                source_id=cl.id,
            )
            all_banded.append(
                BandedLine(
                    x=bspan.x,
                    y=cl.bbox[1],
                    height=bspan.height,
                    font=cl.size,
                    spans=(bspan,),
                    source_id=cl.id,
                )
            )

        if len(all_banded) < 3:
            continue

        pieces = line_pieces(all_banded[0])
        if len(pieces) != 2:
            continue

        x_tab_0 = min(p.x for p in pieces)
        x_tab_1 = max(p.end_x for p in pieces)

        # Lateral line preservation: lines outside [x_tab_0 - gutter, x_tab_1 + gutter]
        # are not claimed by the table band.
        gutter = max(page.gutter, 10.0)
        table_b_lines = [
            bl
            for bl in all_banded
            if not (
                bl.x > x_tab_1 + gutter
                or bl.spans[-1].x + bl.spans[-1].width < x_tab_0 - gutter
            )
        ]
        if len(table_b_lines) < 3:
            continue

        candidate = detect_banded_table(
            table_b_lines, band=(y0, y1), height=page.height
        )
        if candidate is None:
            continue

        admitted_words = [
            unclaimed_by_id[wid]
            for lid in candidate.consumed_line_ids
            if lid in page.lines
            for wid in page.lines[lid].word_ids
            if wid in unclaimed_by_id
        ]
        admitted_word_ids = {w.id for w in admitted_words}

        tab_x0 = min(candidate.bbox[0], *(w.bbox[0] for w in admitted_words))
        tab_x1 = max(candidate.bbox[2], *(w.bbox[2] for w in admitted_words))
        tab_y0 = min(candidate.bbox[1], *(w.bbox[1] for w in admitted_words))
        tab_y1 = max(candidate.bbox[3], *(w.bbox[3] for w in admitted_words))
        band_box = (tab_x0, tab_y0, tab_x1, tab_y1)

        # Strict 2D conservation veto:
        # Check all words in unclaimed intersecting (tab_x0, tab_y0, tab_x1, tab_y1)
        vetoed = False
        for w in unclaimed:
            if (
                w.bbox[2] > tab_x0
                and w.bbox[0] < tab_x1
                and w.bbox[3] > tab_y0
                and w.bbox[1] < tab_y1
            ):
                if w.id not in admitted_word_ids:
                    vetoed = True
                    break
        if vetoed:
            continue

        members = [
            top,
            below,
            *(
                i
                for i in range(top + 1, below)
                if rules[i].bbox[1] >= y0 and rules[i].bbox[3] <= y1
            ),
        ]
        fence = (*band_box[:3], rules[below].bbox[1])
        return (
            _RuleBand(band_box, admitted_words, top, below, fence),
            members,
        )

    return None, []


def find_rule_bands(
    page: Page,
    rules: Sequence[Drawn],
    verticals: Sequence[Drawn],
    words: Sequence[Word],
    blocked: Sequence[BBox],
) -> list[_RuleBand]:
    """Booktabs bands: stacked horizontal rules enclosing a table's words.

    ``rules`` are lone horizontal rules with collinear segments joined, top
    to bottom; ``words`` are the words no drawn component claims. Each rule
    not yet in a kept band starts a band (``find_rule_band``) that extends down
    only across sub-bands consistent with one table. Its box spans its
    bounding rules' x-range and its words are those inside that box grown by
    ``_RULE_JOIN_PT``. No vertical rule, ``blocked`` box or kept band may
    enter the box. A kept band's rules start no other, except its bottom
    rule: a table directly below may share it as its top rule, so a kept
    band fences off its box only down to that rule, or all of it once it
    took rows below that rule. The bounding rules of a
    band with columns whose words do not read as a table start no other
    either, so ruled lines of prose cost one pass.
    """
    index = _WordIndex(words)
    kept: list[_RuleBand] = []
    used: set[int] = set()
    spent: set[int] = set()
    for top in range(len(rules)):
        if top in used or top in spent:
            continue
        shared = any(band.bottom == top for band in kept)
        band, members = find_rule_band(
            page,
            index,
            rules,
            top,
            used,
            [
                *blocked,
                *(rule.bbox for rule in verticals),
                *(band.fence for band in kept),
            ],
            shared,
        )
        if band is None:
            band, recovered = recover_banded_table(
                page,
                rules,
                verticals,
                top,
                used,
                [
                    *blocked,
                    *(rule.bbox for rule in verticals),
                    *(b.fence for b in kept),
                ],
                shared=shared,
                words=words,
            )
            if band is not None:
                members = recovered
        if band is None:
            spent.update(members)
        else:
            kept.append(band)
            used.update(member for member in members if member != band.bottom)
    return kept


def _drawn_regions(
    page: Page, geometry: PageGeometry, first_id: int
) -> tuple[list[tuple[Region, list[Word]]], set[int]]:
    """Charts, ruled frames and rule bands from drawings, and the words they claim.

    Components come from visible rules and bar, stroke and curve marks. A
    component's words are those inside its box grown by ``_RULE_JOIN_PT``; a
    component with none is dropped. The region box is the component box
    united with its words. Lone horizontal rules, which never join one
    another as components, are joined where collinear (``_joined_rules``)
    and may then bound rule bands (``find_rule_bands``) over the words no
    component claims; each band is a ``ruled_frame`` with ``rule_band``
    evidence. The horizontal rules of a multi-member component with words
    that types to nothing (a filled header bar fused with a thin rule, or a
    plain box) join the lone rules, as every horizontal rule is a band
    candidate for liteparse; its vertical rules stay obstacles to the bands.
    A caption at a ruled frame's top or bottom member line leaves it as a
    ``caption`` region (``carve_captions``). Each region comes with its own
    words (a carved caption's words go with the caption).
    """
    if not geometry.drawings_ok or not geometry.paths:
        return [], set()
    items = [
        Drawn(rule.bbox, rule.orientation, False, rule.fill_edge)
        for rule in page_drawn_rules(geometry)
        if rule.visible
    ]
    items.extend(
        Drawn(mark.bbox, None, mark.kind == "bar")
        for mark in drawn_marks(geometry.paths)
        if mark.kind != "fill"
    )
    index = _WordIndex(page.words)
    typed: list[tuple[BBox, Typing, list[Word], int]] = []

    def add(
        box: BBox,
        typing: Typing,
        words: list[Word],
        first: int,
        enclosing: BBox | None = None,
    ) -> None:
        region_box = bbox_union([box, *(word.bbox for word in words)])
        captions: list[list[Word]] = []
        if typing.kind == "ruled_frame":
            region_box, captions = carve_captions(page, words, region_box, enclosing)
        carved = {word.id for caption in captions for word in caption}
        typed.append(
            (region_box, typing, [w for w in words if w.id not in carved], first)
        )
        typed.extend(
            (bbox_union(word.bbox for word in caption), _CAPTION, caption, first)
            for caption in captions
        )

    lone: list[int] = []
    for group in _components(items):
        if len(group) == 1 and items[group[0]].rule == "h":
            lone.append(group[0])
        members = [items[member] for member in group]
        box = bbox_union(member.bbox for member in members)
        words = index.inside(
            (
                box[0] - _RULE_JOIN_PT,
                box[1] - _RULE_JOIN_PT,
                box[2] + _RULE_JOIN_PT,
                box[3] + _RULE_JOIN_PT,
            )
        )
        if not words:
            continue
        typing = _drawn_typing(geometry, members, box)
        if typing is not None:
            add(box, typing, words, group[0], _enclosing_top_row(members, box))
        elif len(group) > 1:
            lone.extend(member for member in group if items[member].rule == "h")
    joined = _joined_rules(items, lone)
    claimed = {word.id for _box, _typing, words, _first in typed for word in words}
    for band in find_rule_bands(
        page,
        [rule for rule, _first in joined],
        [item for item in items if item.rule == "v"],
        [word for word in page.words if word.id not in claimed],
        [found[0] for found in typed],
    ):
        add(band.box, _RULE_BAND, band.words, joined[band.top][1])
    typed.sort(key=lambda found: (found[0][1], found[0][0], found[3]))
    regions = [
        (Region(first_id + offset, typing.kind, box, typing.evidence), words)
        for offset, (box, typing, words, _first) in enumerate(typed)
    ]
    claimed = {word.id for _box, _typing, words, _first in typed for word in words}
    return regions, claimed


def _slices(items: Sequence[_Item]) -> list[list[_Item]]:
    """Split items at every empty horizontal strip of positive height."""
    return horizontal_slices(
        items, bbox=lambda item: item.bbox, order=lambda item: item.order
    )


def _side_holds_column(page: Page, items: Sequence[_Item]) -> bool:
    """A drawn region, or words on at least two distinct baselines."""
    words = [item.word for item in items if item.word is not None]
    return len(words) < len(items) or len(_rows(page, words)) >= 2


def _columns(page: Page, items: Sequence[_Item]) -> list[list[_Item]]:
    """Cut at word-scale gutters with the existing baseline support."""
    return columns(
        items,
        gutter=page.gutter,
        bbox=lambda item: item.bbox,
        order=lambda item: item.order,
        holds_column=lambda side: _side_holds_column(page, side),
    )


def _bands(page: Page, items: Sequence[_Item]) -> list[list[_Item]]:
    """Merge horizontal slices that share a supported column set.

    Where every column of either slice holds a wrapped paragraph, slices merge
    only with matching column counts and gutters (see ``layout_cuts.bands``);
    otherwise a union that keeps a gutter merges, so a table stays whole.
    """
    return bands(
        items,
        gutter=page.gutter,
        bbox=lambda item: item.bbox,
        order=lambda item: item.order,
        holds_column=lambda side: _side_holds_column(page, side),
        holds_prose=lambda cut: _cut_holds_wrapped_text(page, cut),
    )


def _cut_holds_wrapped_text(page: Page, cut: Sequence[Sequence[_Item]]) -> bool:
    """Whether every column of a slice's cut holds a wrapped paragraph."""
    for column in cut:
        words = [item.word for item in column if item.word is not None]
        if not words or not _holds_wrapped_text(page, words):
            return False
    return True


def _holds_wrapped_text(
    page: Page, words: Sequence[Word], scope: frozenset[int] | None = None
) -> bool:
    """Whether a column holds a wrapped paragraph.

    True when some source block lies wholly in the column, has two or more
    lines, and a non-final line has two or more words and ends within one
    gutter of the column's right edge. With ``scope`` (line ids), a block
    counts only by its lines in the scope.
    """
    ids = {word.id for word in words}
    right = max(word.bbox[2] for word in words)
    for block in sorted({page.lines[word.line_id].source_block for word in words}):
        lines = [
            line
            for line in page.block_lines[block]
            if scope is None or line.id in scope
        ]
        if len(lines) < 2 or not all(
            word_id in ids for line in lines for word_id in line.word_ids
        ):
            continue
        for line in lines[:-1]:
            if (
                len(line.word_ids) >= 2
                and max(page.words[word_id].bbox[2] for word_id in line.word_ids)
                >= right - page.gutter
            ):
                return True
    return False


def _band_typing(page: Page, columns: Sequence[Sequence[_Item]]) -> Typing | None:
    """Type a band of two or more columns, or None to recurse into them.

    In order: a column holding a drawn region recurses; a first column of
    bullet tokens on two or more baselines is ``list_like``; lines that are
    all equation-like or prose-free, at least one equation-like, are
    ``equation``; two or more rows with words in two or more columns, where
    not every column holds wrapped text, are an ``aligned_block``.
    """
    if any(item.word is None for column in columns for item in column):
        return None
    word_columns = [
        [item.word for item in column if item.word is not None] for column in columns
    ]
    first = word_columns[0]
    if (
        all(word.text in _BULLET_MARKERS for word in first)
        and len(_rows(page, first)) >= 2
    ):
        return Typing("list_like", ("list_marker",))
    words = [word for column in word_columns for word in column]
    by_line: dict[int, list[Word]] = {}
    for word in sorted(words, key=lambda w: w.id):
        by_line.setdefault(word.line_id, []).append(word)
    equation_lines = [
        line_words for line_words in by_line.values() if equation_like(page, line_words)
    ]
    if equation_lines and all(
        equation_like(page, line_words)
        or not any(is_prose_word(page, word) for word in line_words)
        for line_words in by_line.values()
    ):
        evidence = math_evidence(page, words)
        return Typing("equation", tuple(sorted(evidence)))
    column_of = {
        word.id: position
        for position, column in enumerate(word_columns)
        for word in column
    }
    aligned_rows = sum(
        len({column_of[word.id] for word in row}) >= 2 for row in _rows(page, words)
    )
    if aligned_rows >= 2 and not all(
        _holds_wrapped_text(page, column) for column in word_columns
    ):
        return _ALIGNED
    return None


def _leaf_runs(items: Sequence[_Item]) -> list[list[Word]]:
    """Split a leaf's words, top to bottom, at the slices holding a drawn region.

    Words sharing a slice with a drawn region form a run of their own, so no
    run's box spans a drawn region above or below it.
    """
    runs: list[list[Word]] = [[]]
    for current in _slices(items):
        words = [item.word for item in current if item.word is not None]
        if len(words) < len(current):
            runs.extend((words, []))
        else:
            runs[-1].extend(words)
    return [run for run in runs if run]


def _run_typing(page: Page, words: Sequence[Word]) -> Typing | None:
    """How a borderless table run is typed, or None to leave it prose.

    The run's words cut into columns (``_columns``). Columns that each hold
    a wrapped paragraph, judged by their source blocks' lines in the run
    (``_holds_wrapped_text``), are prose columns sharing baselines: None. A
    cut that ``_band_typing`` types ``list_like`` or ``equation`` keeps that
    kind, as a band would. Anything else is an ``aligned_block``.
    """
    cut = _columns(page, [_Item(word.bbox, word, (1, word.id)) for word in words])
    typing = _band_typing(page, cut)
    if typing is not None and typing.kind in ("list_like", "equation"):
        return typing
    if len(cut) < 2:
        return _ALIGNED
    scope = frozenset(word.line_id for word in words)
    if all(
        _holds_wrapped_text(page, [item.word for item in column if item.word], scope)
        for column in cut
    ):
        return None
    return _ALIGNED


def _seeded_runs(page: Page, run: list[Word]) -> list[tuple[Typing | None, list[Word]]]:
    """Split a leaf run at the borderless tables ``track_runs`` finds in it.

    The run's baseline rows go to liteparse's borderless scan. A caption at
    a table run's top or bottom line leaves it as a ``caption``
    (``carve_captions``); the rest is typed by ``_run_typing``. Rows outside
    the table runs, and runs typed None, stay untyped (None). Words keep the
    run's order.
    """
    rows = _rows(page, run)
    found = table_runs(rows)
    if not found:
        return [(None, run)]
    order = {word.id: index for index, word in enumerate(run)}
    pieces: list[tuple[Typing | None, list[Word]]] = []
    done = 0
    for table in found:
        before = [word for row in rows[done : table.start] for word in row]
        words = sorted(
            (word for row in rows[table.start : table.end] for word in row),
            key=lambda w: order[w.id],
        )
        done = table.end
        _box, captions = carve_captions(
            page, words, bbox_union(word.bbox for word in words)
        )
        carved = {word.id for caption in captions for word in caption}
        kept = [word for word in words if word.id not in carved]
        typing = _run_typing(page, kept) if kept else None
        if typing is None:
            pieces.append((None, before + words))
            continue
        upper = min(word.bbox[1] for word in kept)
        top = [caption for caption in captions if caption[0].bbox[1] < upper]
        pieces.append((None, before))
        pieces.extend((_CAPTION, caption) for caption in top)
        pieces.append((typing, kept))
        pieces.extend((_CAPTION, c) for c in captions if c[0].bbox[1] >= upper)
    pieces.append((None, [word for row in rows[done:] for word in row]))
    merged: list[tuple[Typing | None, list[Word]]] = []
    for typing, words in pieces:
        if not words:
            continue
        if typing is None and merged and merged[-1][0] is None:
            merged[-1][1].extend(words)
        else:
            merged.append((typing, list(words)))
    return [
        (typing, sorted(words, key=lambda w: order[w.id])) for typing, words in merged
    ]


type _Piece = tuple[Typing, list[Word]]


def _layout(page: Page, items: list[_Item]) -> list[tuple[Typing | None, list[Word]]]:
    """XY-cut the layout items into typed bands and leaf runs, in layout order.

    Several bands recurse band by band; one band with gutters is typed by
    ``_band_typing`` or recursed column by column; one band without a gutter
    is a leaf, whose word runs (``_leaf_runs``) come back untyped (None)
    except the borderless tables found in them (``_seeded_runs``).
    """
    pieces: list[tuple[Typing | None, list[Word]]] = []
    stack: list[tuple[list[_Item], int]] = [(items, 0)] if items else []
    while stack:
        node, depth = stack.pop()
        if len(node) <= _STOP_ITEMS or depth >= _MAX_DEPTH:
            columns = _columns(page, node)
            typing = _band_typing(page, columns) if len(columns) > 1 else None
            if typing is not None:
                pieces.append(
                    (typing, [item.word for item in node if item.word is not None])
                )
            else:
                for run in _leaf_runs(node):
                    pieces.extend(_seeded_runs(page, run))
            continue
        bands = _bands(page, node)
        if len(bands) > 1:
            if all(0 < len(child) < len(node) for child in bands):
                stack.extend((child, depth + 1) for child in reversed(bands))
            else:
                for run in _leaf_runs(node):
                    pieces.extend(_seeded_runs(page, run))
            continue
        columns = _columns(page, node)
        if len(columns) <= 1 or not all(
            0 < len(child) < len(node) for child in columns
        ):
            for run in _leaf_runs(node):
                pieces.extend(_seeded_runs(page, run))
        elif (typing := _band_typing(page, columns)) is not None:
            pieces.append(
                (typing, [item.word for item in node if item.word is not None])
            )
        else:
            stack.extend((child, depth + 1) for child in reversed(columns))
    return pieces


def _word_bridges_gutter(words: Sequence[Word], left: float, right: float) -> bool:
    """Whether any word spans across an interior column gutter [left, right]."""
    return any(w.bbox[0] < left and w.bbox[2] > right for w in words)


def _gutters(columns: Sequence[Sequence[_Item]]) -> list[tuple[float, float]]:
    """Interior gutters between adjacent column cuts."""
    result: list[tuple[float, float]] = []
    for c1, c2 in itertools.pairwise(columns):
        right = max(item.bbox[2] for item in c1)
        left = min(item.bbox[0] for item in c2)
        if left > right:
            result.append((right, left))
    return result


def _subset_match(ta: tuple[float, float], tb: tuple[float, float]) -> bool:
    """Whether track ta matches tb within Liteparse tolerance or interior half."""
    if min(abs(ta[0] - tb[0]), abs(ta[1] - tb[1])) <= _TABLE_SUBSET_TRACK_TOLERANCE_PT:
        return True
    ca = (ta[0] + ta[1]) * 0.5
    span_b = tb[1] - tb[0]
    return tb[0] + 0.25 * span_b <= ca <= tb[1] - 0.25 * span_b


def _tracks_compatible(
    cols1: Sequence[Sequence[_Item]], cols2: Sequence[Sequence[_Item]]
) -> bool:
    """Require >= 75% of narrower run's tracks to align to wider run's tracks (LP L2406-L2433)."""
    t1 = _extents(cols1)
    t2 = _extents(cols2)
    if not t1 or not t2:
        return False
    narrow, wide = (t1, t2) if len(t1) <= len(t2) else (t2, t1)
    matched = sum(any(_subset_match(n, w) for w in wide) for n in narrow)
    return matched >= len(narrow) * _TABLE_SUBSET_MATCH_MIN_RATIO


def _can_merge_aligned_blocks(
    page: Page,
    prev_words: list[Word],
    next_words: list[Word],
    anchors: Sequence[BBox],
) -> Typing | None:
    """Check if two consecutive aligned_block runs satisfy Liteparse merge criteria."""
    if not prev_words or not next_words:
        return None
    box1 = bbox_union(w.bbox for w in prev_words)
    box2 = bbox_union(w.bbox for w in next_words)
    if not (box1[0] < box2[2] and box2[0] < box1[2]):
        return None
    gap = box2[1] - box1[3]
    heights = [w.bbox[3] - w.bbox[1] for w in prev_words + next_words]
    max_gap = _TABLE_ROW_GAP_MULT * statistics.median(heights) if heights else 30.0
    if not (0.0 <= gap <= max_gap):
        return None
    left = min(box1[0], box2[0])
    right = max(box1[2], box2[2])
    if any(
        a[2] > left and a[0] < right and a[3] > box1[3] and a[1] < box2[1]
        for a in anchors
    ):
        return None
    cols1 = _columns(page, [_Item(w.bbox, w, (1, w.id)) for w in prev_words])
    cols2 = _columns(page, [_Item(w.bbox, w, (1, w.id)) for w in next_words])
    if len(cols1) < _TABLE_MIN_COLUMNS or len(cols2) < _TABLE_MIN_COLUMNS:
        return None
    if not _tracks_compatible(cols1, cols2):
        return None
    g1 = _gutters(cols1)
    g2 = _gutters(cols2)
    if any(_word_bridges_gutter(prev_words, gl, gr) for gl, gr in g2) or any(
        _word_bridges_gutter(next_words, gl, gr) for gl, gr in g1
    ):
        return None
    combined = prev_words + next_words
    cols_c = _columns(page, [_Item(w.bbox, w, (1, w.id)) for w in combined])
    if len(cols_c) < max(len(cols1), len(cols2)):
        return None
    comb_typing = _band_typing(page, cols_c)
    if comb_typing is None or comb_typing.kind != "aligned_block":
        return None
    return comb_typing


def merge_consecutive_aligned_blocks(
    page: Page,
    pieces: list[tuple[Typing | None, list[Word]]],
    anchors: Sequence[BBox],
) -> list[tuple[Typing | None, list[Word]]]:
    """Merge consecutive aligned_block runs with compatible column tracks (LP L1770-L1816)."""
    current = pieces
    for _ in range(_MAX_TABLE_RUN_MERGE_PASSES):
        merged: list[tuple[Typing | None, list[Word]]] = []
        changed = False
        i = 0
        while i < len(current):
            typing, words = current[i]
            if (
                typing is not None
                and typing.kind == "aligned_block"
                and merged
                and merged[-1][0] is not None
                and merged[-1][0].kind == "aligned_block"
            ):
                comb_typing = _can_merge_aligned_blocks(
                    page, merged[-1][1], words, anchors
                )
                if comb_typing is not None:
                    prev_words = merged[-1][1]
                    combined = prev_words + words
                    merged[-1] = (comb_typing, combined)
                    changed = True
                    i += 1
                    continue
            merged.append((typing, words))
            i += 1
        current = merged
        if not changed:
            break
    return current


def _text_regions(
    page: Page, items: list[_Item], anchors: Sequence[BBox], first_id: int
) -> list[tuple[Region, list[Word]]]:
    """Type the layout's bands and leaf runs as text regions, with their words.

    Leaf runs are split by ``line_segments``. A caption candidate is a
    ``caption`` when ``is_caption`` finds it beside one of ``anchors`` or
    a non-prose text region; otherwise it joins the prose beside it.
    Caption rejection and the displayed-equation gap gate repeat until
    neither demotes a segment; each pass rebuilds the surviving anchors.
    """
    layout_pieces = merge_consecutive_aligned_blocks(
        page, _layout(page, items), anchors
    )
    pieces = [
        [(typing, words)]
        if typing is not None
        else [
            (Typing(kind, evidence), segment)
            for kind, evidence, segment in line_segments(page, words)
        ]
        for typing, words in layout_pieces
    ]
    while True:
        current_anchors = [
            *anchors,
            *(
                bbox_union(word.bbox for word in words)
                for piece in pieces
                for typing, words in piece
                if typing.kind not in ("prose", "caption")
            ),
        ]
        changed = False
        for piece in pieces:
            for index, (typing, words) in enumerate(piece):
                if typing.kind == "caption" and not is_caption(
                    page, words, current_anchors
                ):
                    piece[index] = (_PROSE, words)
                    changed = True
            equations = [typing.kind == "equation" for typing, _ in piece]
            keep_displayed(
                [words for _, words in piece],
                [typing.kind == "caption" for typing, _ in piece],
                equations,
            )
            for index, (typing, words) in enumerate(piece):
                if typing.kind == "equation" and not equations[index]:
                    piece[index] = (_PROSE, words)
                    changed = True
        if not changed:
            break
    regions: list[tuple[Region, list[Word]]] = []
    for piece in pieces:
        resolved: list[_Piece] = []
        for typing, words in piece:
            if typing.kind == "prose" and resolved and resolved[-1][0].kind == "prose":
                resolved[-1][1].extend(words)
            else:
                resolved.append((typing, words))
        for typing, words in resolved:
            box = bbox_union(word.bbox for word in words)
            region = Region(first_id + len(regions), typing.kind, box, typing.evidence)
            regions.append((region, words))
    return regions


def _text_bands(box: BBox, words: Sequence[Word], rules: Sequence[BBox]) -> int:
    """How many bands between a frame's horizontal rules hold text.

    The frame's rules are the horizontal ``rules`` inside ``box`` grown by
    ``_RULE_JOIN_PT``; mid-heights within ``_RULE_JOIN_PT`` of the previous
    boundary share it. A band holds text when a word's middle lies in it.
    """
    grown = (
        box[0] - _RULE_JOIN_PT,
        box[1] - _RULE_JOIN_PT,
        box[2] + _RULE_JOIN_PT,
        box[3] + _RULE_JOIN_PT,
    )
    boundaries: list[float] = []
    for y in sorted(
        _middle(rule)
        for rule in rules
        if grown[0] <= rule[0]
        and rule[2] <= grown[2]
        and grown[1] <= rule[1]
        and rule[3] <= grown[3]
    ):
        if not boundaries or y - boundaries[-1] > _RULE_JOIN_PT:
            boundaries.append(y)
    return sum(
        any(top < _middle(word.bbox) < bottom for word in words)
        for top, bottom in itertools.pairwise(boundaries)
    )


def _region_below(frame: Region, regions: Sequence[Region]) -> Region | None:
    """The region directly below ``frame``: the nearest one sharing its x-range.

    Candidates are the other non-figure regions that overlap the frame
    horizontally and start no higher than ``_RULE_JOIN_PT`` above its bottom.
    """
    below = [
        region
        for region in regions
        if region.id != frame.id
        and region.kind != "figure"
        and region.bbox[0] < frame.bbox[2]
        and frame.bbox[0] < region.bbox[2]
        and region.bbox[1] >= frame.bbox[3] - _RULE_JOIN_PT
    ]
    return min(below, key=lambda r: (r.bbox[1], r.id), default=None)


def _region_above(frame: Region, regions: Sequence[Region]) -> Region | None:
    """The region directly above ``frame``: the nearest one sharing its x-range.

    Candidates are the other non-figure regions that overlap the frame
    horizontally and end no lower than ``_RULE_JOIN_PT`` below its top.
    """
    above = [
        region
        for region in regions
        if region.id != frame.id
        and region.kind != "figure"
        and region.bbox[0] < frame.bbox[2]
        and frame.bbox[0] < region.bbox[2]
        and region.bbox[3] <= frame.bbox[1] + _RULE_JOIN_PT
    ]
    return max(above, key=lambda r: (r.bbox[3], -r.id), default=None)


def _clear(
    box: BBox,
    regions: Sequence[Region],
    members: Collection[int],
    figures: Sequence[Region] = (),
) -> bool:
    """Whether ``box`` overlaps no region of ``regions`` outside ``members``.

    ``figures`` are the figure regions, held apart from ``regions``; ``box``
    must overlap none of them either.
    """
    return not any(
        _overlap(box, other.bbox)
        for other in (*(r for r in regions if r.id not in members), *figures)
    )


@dataclass(frozen=True, slots=True)
class _Join:
    """A header frame joined to the block below and the walk that joined it."""

    frame: Region
    block: int
    header: list[list[Word]]
    body: list[Word]
    after: list[list[Word]]
    tracks: list[tuple[float, float]]


def _join_across_frames(
    page: Page,
    current: dict[int, Region],
    words: dict[int, list[Word]],
    joins: Sequence[_Join],
    anchors: Sequence[BBox],
    figures: Sequence[Region],
) -> dict[int, int]:
    """Merge each frame-joined block into the aligned block directly above.

    liteparse sees no one-band frame, so a frame row between two aligned
    blocks is a body row of one run; the consecutive-run merge
    (``_can_merge_aligned_blocks``, LP L1770-L1816) then decides whether
    the blocks are one table. Here the block above the frame
    (``_region_above``) merges with the joined region below it when that
    test holds with the absorbed frames removed from ``anchors`` and the
    merged box overlaps no other region or figure. The merged region keeps the
    upper id, takes the merge's typing evidence and every absorbed frame box.
    ``current`` and ``words`` are updated in place.

    Returns:
        Each joined block's id mapped to the id of the region now holding it.
    """
    holder = {join.block: join.block for join in joins}
    absorbed = {join.frame.bbox for join in joins}
    free = [anchor for anchor in anchors if anchor not in absorbed]
    for join in sorted(joins, key=lambda j: (j.frame.bbox[1], j.frame.id)):
        lower = current[holder[join.block]]
        upper = _region_above(join.frame, list(current.values()))
        if upper is None or upper.id == lower.id or upper.kind != "aligned_block":
            continue
        typing = _can_merge_aligned_blocks(page, words[upper.id], words[lower.id], free)
        box = bbox_union((upper.bbox, lower.bbox))
        if typing is None or not _clear(
            box, list(current.values()), (upper.id, lower.id), figures
        ):
            continue
        current[upper.id] = Region(
            upper.id,
            "aligned_block",
            box,
            typing.evidence,
            (*upper.frames, *lower.frames),
        )
        words[upper.id] = [*words[upper.id], *words.pop(lower.id)]
        del current[lower.id]
        holder = {
            block: upper.id if held == lower.id else held
            for block, held in holder.items()
        }
    return holder


def _absorb_header_frames(
    page: Page,
    geometry: PageGeometry,
    drawn: Sequence[tuple[Region, list[Word]]],
    text: Sequence[tuple[Region, list[Word]]],
    anchors: Sequence[BBox],
    figures: Sequence[Region],
) -> tuple[list[Region], list[Region]]:
    """Fold one-band drawn header frames into the borderless table below them.

    liteparse has no frame typing: a drawn frame with fewer than two ruled
    text bands is no ruled grid (LP L4468-L4518), so its lines reach the
    borderless pass, whose header walk (``absorb_header_lines``) takes them
    into the table run below. Here such a ``ruled_frame`` (not a rule band)
    joins the region directly below it (``_region_below``) when that region
    is an ``aligned_block`` of at least ``_TABLE_MIN_COLUMNS`` columns, the
    walk from the block's first row absorbs every frame row against the
    block's column extents (``track_runs.header_absorbed``), the block takes
    no other frame, and the joined box overlaps no other non-figure region.
    The joined region keeps the block's id and kind and stores the frame's
    box in ``Region.frames``; the frame region is dropped. A frame joins
    only when the walk absorbs all its rows: a region holds all its words
    or none, so no frame line is left to the prose around the table.

    Then a joined block merges with the aligned block directly above its
    frame (``_join_across_frames``). Last, the walk continues past each
    frame: the text region directly above it (``_region_above``), when not
    an ``aligned_block`` (a run, which bounds the peer's walk), joins too
    if the walk from the same body row reaches its top row and the grown
    box overlaps no other region. Both steps also keep clear of ``figures``,
    which the first join (S4a) does not check.

    Then unframed prose directly above a divider-free rule band joins that
    body (``ruled_frame`` kind with ``rule_band`` evidence). liteparse has
    no rule-band typing for three or more columns: its borderless detector
    ignores rules, so the labels and the body are one run and the same
    header walk absorbs them. Here the band claims only the words inside
    its rules, leaving the labels in a separate prose region. The prose
    joins when the body cuts to at least ``_TABLE_MIN_COLUMNS`` columns
    and the walk from the body's first row absorbs every prose row
    against the body's column extents. Only ``prose`` joins: a caption,
    list, equation, chart, figure or framed region above is never a
    header, and an ``aligned_block`` above bounds the walk at the previous
    run's end, as in the peer. A body takes at most one header, the grown
    box overlaps no other region or figure, and a region joins whole or
    not at all (the interstitial single-line skip stays unported: a region
    holds all its words or none). The joined region keeps the body's id,
    kind and evidence; the prose region is dropped.

    Returns:
        The kept drawn regions and the text regions, joined ones replaced.
    """
    rules = [
        rule.bbox
        for rule in page_drawn_rules(geometry)
        if rule.visible and rule.orientation == "h"
    ]
    regions = [region for region, _words in (*drawn, *text)]
    block_words = {region.id: words for region, words in text}
    joins: list[_Join] = []
    joined: dict[int, Region] = {}
    dropped: set[int] = set()
    for frame, words in drawn:
        if (
            frame.kind != "ruled_frame"
            or "rule_band" in frame.evidence
            or not words
            or _text_bands(frame.bbox, words, rules) >= 2
        ):
            continue
        block = _region_below(frame, regions)
        if block is None or block.kind != "aligned_block" or block.id in joined:
            continue
        body = block_words[block.id]
        cut = _columns(page, [_Item(word.bbox, word, (1, word.id)) for word in body])
        header = _rows(page, words)
        first, *after = _rows(page, body)
        tracks = _extents(cut)
        if len(cut) < _TABLE_MIN_COLUMNS or not header_absorbed(
            header, first, tracks, after
        ):
            continue
        box = bbox_union((frame.bbox, block.bbox))
        if not _clear(box, regions, (frame.id, block.id)):
            continue
        joined[block.id] = Region(
            block.id, block.kind, box, block.evidence, (frame.bbox,)
        )
        dropped.add(frame.id)
        joins.append(_Join(frame, block.id, header, first, after, tracks))
    current = {
        region.id: joined.get(region.id, region)
        for region in regions
        if region.id not in dropped
    }
    frame_words = {region.id: found for region, found in drawn}
    members = {region.id: list(found) for region, found in text}
    for join in joins:
        members[join.block] = [*frame_words[join.frame.id], *members[join.block]]
    holder = _join_across_frames(page, current, members, joins, anchors, figures)
    for join in joins:
        above = _region_above(join.frame, regions)
        if (
            above is None
            or above.id not in block_words
            or above.id not in current
            or above.kind == "aligned_block"
            or not header_absorbed(
                [*_rows(page, block_words[above.id]), *join.header],
                join.body,
                join.tracks,
                join.after,
            )
        ):
            continue
        table = current[holder[join.block]]
        box = bbox_union((above.bbox, table.bbox))
        if not _clear(box, list(current.values()), (above.id, table.id), figures):
            continue
        current[table.id] = table.with_bbox(box)
        del current[above.id]
    for body in sorted(
        (
            region
            for region in current.values()
            if region.kind == "ruled_frame" and "rule_band" in region.evidence
        ),
        key=lambda region: (region.bbox[1], region.id),
    ):
        above = _region_above(body, list(current.values()))
        if above is None or above.kind != "prose" or above.id not in members:
            continue
        found = frame_words.get(body.id, [])
        header_words = members[above.id]
        if not found or not header_words:
            continue
        cut = _columns(page, [_Item(word.bbox, word, (1, word.id)) for word in found])
        header = _rows(page, header_words)
        first, *after = _rows(page, found)
        tracks = _extents(cut)
        if len(cut) < _TABLE_MIN_COLUMNS or not header_absorbed(
            header, first, tracks, after
        ):
            continue
        box = bbox_union((above.bbox, body.bbox))
        if not _clear(box, list(current.values()), (above.id, body.id), figures):
            continue
        current[body.id] = body.with_bbox(box)
        del current[above.id]
    return (
        [current[region.id] for region, _words in drawn if region.id in current],
        [current[region.id] for region, _words in text if region.id in current],
    )


def type_regions(text: PageText, geometry: PageGeometry) -> tuple[Region, ...]:
    """Type a page's regions from its words, images and drawn paths.

    Steps, each region getting the next id:

    - figures: one ``figure`` region per image block (evidence ``image``); a
      figure owns no words and takes no part in the text layout;
    - drawn regions, skipped when drawing inspection failed: components of
      visible rules and chart marks with words inside are ``chart`` when
      ``vector_grid.chart_signals`` finds chart strokes or a bar series, else
      ``ruled_frame`` when connected horizontal and vertical rules include a
      divider inside the component; anything else stays text. Two or more
      lone horizontal rules (collinear segments joined), none crossed by a
      vertical rule, each bounding rule spanning at least
      ``_BAND_RULE_SPAN`` of the widest and shorter rules only inside,
      whose sub-bands are consistent with one table on two or more
      baselines, are a ``ruled_frame`` with evidence ``rule_band``,
      which also takes the rows below that its text table run continues
      into; otherwise those rules are ignored. A caption at a frame's top or
      bottom member line leaves the frame as ``caption``;
    - text layout: an XY cut over the words no drawn region claims, with
      drawn regions as atomic items. Bands of two or more columns may be
      ``list_like``, ``equation`` or ``aligned_block``; a leaf's lines are
      ``caption`` (evidence ``caption_line``) beside a non-prose region,
      ``equation`` (its math evidence) or ``prose``;
    - header frames: a ruled frame with fewer than two ruled text bands
      whose rows liteparse's header walk absorbs into the aligned block
      directly below joins that block (``_absorb_header_frames``), which
      keeps its id and records the frame's box in ``Region.frames``; the
      block then merges with an aligned block directly above the frame, and
      the walk continues to the text region directly above it. Unframed
      prose directly above a divider-free rule band joins that body when
      the same walk absorbs every prose row.

    Every word lies inside at least one returned region's box.
    """
    regions = [
        Region(index, "figure", image.bbox, ("image",))
        for index, image in enumerate(geometry.images)
    ]
    vector_offset = len(regions)
    regions.extend(
        Region(
            vector_offset + position,
            "figure",
            figure.bbox,
            ("vector_figure",),
        )
        for position, figure in enumerate(geometry.vector_figures)
    )
    page = build_page(text, geometry)
    drawn, claimed = _drawn_regions(page, geometry, len(regions))
    first_text = len(regions) + len(drawn)
    anchors = [
        region.bbox
        for region in [*regions, *(found for found, _words in drawn)]
        if region.kind != "caption"
    ]
    items = [_Item(region.bbox, None, (0, region.id)) for region, _words in drawn] + [
        _Item(word.bbox, word, (1, word.id))
        for word in text.words
        if word.id not in claimed
    ]
    typed = _text_regions(page, items, anchors, first_text)
    kept, texts = _absorb_header_frames(page, geometry, drawn, typed, anchors, regions)
    return tuple([*regions, *kept, *texts])


__all__ = ["type_regions"]
