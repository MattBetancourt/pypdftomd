"""Join a column-label row printed above a ruled table's top rule to its header.

Region typing claims only the words inside a drawn frame, so a column-label
row set just above the top rule reaches interpretation as prose. This module
reconstructs open-edge ruled bands from axis-aligned drawn rules (outer x from
horizontal rules, 1-24 interior vertical dividers spanning 80% of the band,
and at least two occupied body bands) and attaches matching header baselines
0-32 pt above the top rule to the full accepted table body.

Caption-owned text, items spanning a column divider, and baselines confined to
a single column stay outside the header so titles and captions are never
absorbed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.links import join_inline, word_inline
from pypdftomd.table_hypotheses import baseline_rows
from pypdftomd.vector_grid import page_drawn_rules

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from pypdftomd.page_model import (
        InlineText,
        PageGeometry,
        PageText,
        RegionResult,
        TableGrid,
        TextLine,
        Word,
    )

# Geometry tolerances and thresholds for open-edge rule band detection.
_RULE_Y_TOLERANCE: Final = 2.0
_RULE_JOIN_GAP: Final = 6.0
_RULE_SPAN_TOLERANCE: Final = 8.0
_TEXT_ROW_TOLERANCE: Final = 2.5
_EDGE_SNAP: Final = 3.0
_HEADER_REACH: Final = 30.0
_MIN_RULE_LENGTH: Final = 20.0
_MIN_BAND_WIDTH: Final = 100.0
_MIN_BAND_HEIGHT: Final = 20.0
_MAX_DIVIDERS: Final = 24
_DIVIDER_COVERAGE: Final = 0.8
_SEPARATOR_GAP: Final = 36.0
_SEPARATOR_SHARE: Final = 0.45
# MuPDF's superscript span flag.
_SUPERSCRIPT_FLAG: Final = 1

type _HRule = tuple[float, float, float]
type _VRule = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class _Item:
    """One nonblank text span with its geometry and member word ids."""

    text: str
    x0: float
    x1: float
    y: float
    body_y: float
    height: float
    horizontal: bool
    words: frozenset[int]

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass(frozen=True, slots=True)
class _Band:
    """One open-edge band: column edges, row edges (top down) and its rules."""

    columns: tuple[float, ...]
    edges: tuple[float, ...]
    top: float
    bottom: float
    foreign_rules: bool


def _items(geometry: PageGeometry, text: PageText) -> list[_Item]:
    """Build text items from spans; a vertical item's y is its foot."""
    span_chars: dict[int, list[str]] = {}
    for char in geometry.chars:
        span_chars.setdefault(char.span_id, []).append(char.text)
    span_words: dict[int, set[int]] = {}
    span_scripts: dict[int, set[str]] = {}
    for word in text.words:
        for (span_id, _, _), script in zip(
            word.span_runs, word.run_scripts or ("base",) * len(word.span_runs)
        ):
            span_words.setdefault(span_id, set()).add(word.id)
            span_scripts.setdefault(span_id, set()).add(script)
    directions = {line.id: line.direction for line in geometry.lines}
    baselines = {line.id: line.baseline for line in text.lines}
    items: list[_Item] = []
    for span in geometry.spans:
        content = "".join(span_chars.get(span.id, ())).strip()
        if not content or not all(map(math.isfinite, (*span.bbox, *span.origin))):
            continue
        x0, y0, x1, y1 = span.bbox
        dx, dy = directions.get(span.line_id, (1.0, 0.0))
        horizontal = abs(dx) >= abs(dy)
        y = span.origin[1] if horizontal else y1
        scripts = span_scripts.get(span.id, set())
        script = bool(span.flags & _SUPERSCRIPT_FLAG) or (
            bool(scripts) and scripts <= {"sub", "super"}
        )
        # Place superscript/subscript runs at their parent line's body baseline.
        body_y = baselines.get(span.line_id, y) if script else y
        words = frozenset(span_words.get(span.id, ()))
        items.append(_Item(content, x0, x1, y, body_y, y1 - y0, horizontal, words))
    return items


def _page_rules(geometry: PageGeometry) -> tuple[list[_HRule], list[_VRule]]:
    """Painted axis-aligned drawn rules of at least 20 pt along their axis."""
    horizontal: list[_HRule] = []
    vertical: list[_VRule] = []
    for rule in page_drawn_rules(geometry):
        if not rule.visible or rule.fill_edge:
            continue
        x0, y0, x1, y1 = rule.bbox
        width, height = x1 - x0, y1 - y0
        along = width if rule.orientation == "h" else height
        # Axis alignment comes from `drawn_rules`; length is the extent along
        # the rule's orientation, never its thickness.
        if along < _MIN_RULE_LENGTH:
            continue
        if rule.orientation == "h":
            horizontal.append(((y0 + y1) / 2, x0, x1))
        else:
            vertical.append(((x0 + x1) / 2, y0, y1))
    return horizontal, vertical


def _merge_rules(rules: Iterable[_HRule]) -> list[_HRule]:
    """Join touching same-y segments into logical horizontal rules."""
    groups: list[list[_HRule]] = []
    for rule in sorted(rules):
        if groups and rule[0] - groups[-1][0][0] <= _RULE_Y_TOLERANCE:
            groups[-1].append(rule)
        else:
            groups.append([rule])
    merged: list[_HRule] = []
    for group in groups:
        y = sum(rule[0] for rule in group) / len(group)
        spans = sorted((left, right) for _, left, right in group)
        start, end = spans[0]
        for left, right in spans[1:]:
            if left <= end + _RULE_JOIN_GAP:
                end = max(end, right)
            else:
                merged.append((y, start, end))
                start, end = left, right
        merged.append((y, start, end))
    return merged


def _snap(values: Iterable[float], tolerance: float) -> tuple[float, ...]:
    """Deduplicate sorted coordinates by keeping the first value of each close run."""
    kept: list[float] = []
    for value in sorted(values):
        if not kept or value - kept[-1] > tolerance:
            kept.append(value)
    return tuple(kept)


def _numbered_caption(text: str) -> bool:
    """Return whether ``text`` starts with a numbered table caption."""
    lower = text.strip().lower()
    if not lower.startswith("table "):
        return False
    tokens = lower[len("table ") :].split()
    if not tokens:
        return False
    number = re.sub(r"^[^0-9]+|[^0-9]+$", "", tokens[0])
    return number.isascii() and number.isdigit() and int(number) <= 2**32 - 1


def _rule_runs(
    rules: Sequence[_HRule], items: Sequence[_Item]
) -> Iterator[list[_HRule]]:
    """Group horizontal rules by x-span and split independent vertical runs."""
    groups: list[list[_HRule]] = []
    for rule in rules:
        _, left, right = rule
        matches = []
        for index, group in enumerate(groups):
            _, first_left, first_right = group[0]
            errors = abs(left - first_left), abs(right - first_right)
            if max(errors) <= _RULE_SPAN_TOLERANCE:
                matches.append((sum(errors), index))
        if matches:
            groups[min(matches)[1]].append(rule)
        else:
            groups.append([rule])
    captions = [item.y for item in items if _numbered_caption(item.text)]
    for group in groups:
        current = [group[0]]
        for index, (before, after) in enumerate(_pairs(group), start=1):
            top, bottom = before[0], after[0]
            gap = bottom - top
            separate = any(top < y < bottom for y in captions)
            if (
                not separate
                and gap >= _SEPARATOR_GAP
                and index >= 2
                and len(group) - index >= 2
            ):
                left = min(before[1], after[1]) - _RULE_JOIN_GAP
                right = max(before[2], after[2]) + _RULE_JOIN_GAP
                inner = [
                    item.y
                    for item in items
                    if top < item.y < bottom and item.x1 >= left and item.x0 <= right
                ]
                # Deduplicate in bottom-up y order so the lower rule edge anchors each band.
                levels = _snap((-y for y in (*inner, top, bottom)), _TEXT_ROW_TOLERANCE)
                largest = max((b - a for a, b in _pairs(levels)), default=0.0)
                separate = largest >= max(_SEPARATOR_GAP, _SEPARATOR_SHARE * gap)
            if separate:
                yield current
                current = []
            current.append(after)
        yield current


def _pairs[T](values: Sequence[T]) -> Iterator[tuple[T, T]]:
    """Consecutive pairs of ``values``."""
    return zip(values, values[1:], strict=False)


def _bands(geometry: PageGeometry, items: Sequence[_Item]) -> Iterator[_Band]:
    """Open-edge bands: outer x from rules, interior dividers from strokes."""
    horizontal, vertical = _page_rules(geometry)
    if len(horizontal) < 2 or not vertical:
        return
    merged = _merge_rules(horizontal)
    for run in _rule_runs(merged, items):
        if len(run) < 3:
            continue
        left = min(rule[1] for rule in run)
        right = max(rule[2] for rule in run)
        top, bottom = run[0][0], run[-1][0]
        if right - left < _MIN_BAND_WIDTH or bottom - top < _MIN_BAND_HEIGHT:
            continue
        dividers = _snap(
            (
                x
                for x, y0, y1 in vertical
                if left + _RULE_JOIN_GAP < x < right - _RULE_JOIN_GAP
                and y0 <= top + _RULE_Y_TOLERANCE
                and y1 >= bottom - _RULE_Y_TOLERANCE
                and y1 - y0 >= _DIVIDER_COVERAGE * (bottom - top)
            ),
            _EDGE_SNAP,
        )
        if not 1 <= len(dividers) <= _MAX_DIVIDERS:
            continue
        edges = tuple(
            -y for y in reversed(_snap((-rule[0] for rule in run), _EDGE_SNAP))
        )
        if len(edges) < 3:
            continue
        # Detect whether a rule from another horizontal span crosses this band.
        foreign = any(
            top - _RULE_Y_TOLERANCE <= rule[0] <= bottom + _RULE_Y_TOLERANCE
            and rule[2] >= left - _RULE_JOIN_GAP
            and rule[1] <= right + _RULE_JOIN_GAP
            and rule not in run
            for rule in merged
        )
        yield _Band((left, *dividers, right), edges, top, bottom, foreign)


def _locate(edges: Sequence[float], point: float, slack: float = 0.0) -> int | None:
    return next(
        (
            index
            for index, (a, b) in enumerate(_pairs(edges))
            if a - slack <= point <= b + slack
        ),
        None,
    )


def _body_grid(band: _Band, items: Sequence[_Item]) -> list[list[set[int]]]:
    """Assign body items to cells and return each body cell's word ids."""
    grid: list[list[set[int]]] = [
        [set() for _ in band.columns[1:]] for _ in band.edges[1:]
    ]
    centers = [(a + b) / 2 for a, b in _pairs(band.edges)]
    for item in items:
        row = _locate(band.edges, item.body_y, _RULE_Y_TOLERANCE)
        column = _locate(band.columns, item.center, _RULE_Y_TOLERANCE)
        crosses = not item.horizontal and (
            sum(
                index != row
                and item.y - item.height + _RULE_Y_TOLERANCE
                < center
                < item.y - _RULE_Y_TOLERANCE
                for index, center in enumerate(centers)
            )
            >= 2
        )
        if row is None or column is None or crosses:
            continue
        # A wordless span still marks its cell occupied for band coverage checks.
        grid[row][column].update(item.words or {-1})
    return grid


def _header_rows(band: _Band, items: Sequence[_Item]) -> list[list[tuple[int, _Item]]]:
    """Baselines 0-32 pt above the top rule, by column; empty if any is homeless."""
    left, right = band.columns[0], band.columns[-1]
    selected = sorted(
        (
            item
            for item in items
            if band.top - _HEADER_REACH - _RULE_Y_TOLERANCE <= item.y <= band.top
            and item.x1 >= left - _RULE_JOIN_GAP
            and item.x0 <= right + _RULE_JOIN_GAP
        ),
        key=lambda item: (item.y, item.x0),
    )
    rows: list[list[tuple[int, _Item]]] = []
    for item in selected:
        column = _locate(band.columns, item.center)
        if column is None:
            return []
        if not rows or item.y - rows[-1][0][1].y > _TEXT_ROW_TOLERANCE:
            rows.append([])
        rows[-1].append((column, item))
    return rows


def _filled(band: _Band, rows: Sequence[Sequence[tuple[int, _Item]]]) -> bool:
    """Every non-stub column filled; a filled stub needs no foreign rule."""
    filled = {column for row in rows for column, _ in row}
    stub = 0 in filled
    return set(range(1, len(band.columns) - 1)) <= filled and not (
        stub and band.foreign_rules
    )


def _decided_rows(
    band: _Band,
    rows: Sequence[Sequence[tuple[int, _Item]]],
    excluded: set[int],
) -> list[list[tuple[int, _Item]]]:
    """Drop caption-owned and divider-spanning items, then one-column baselines."""
    kept: list[list[tuple[int, _Item]]] = []
    for row in rows:
        eligible = [
            (column, item)
            for column, item in row
            if not item.words & excluded
            and not any(item.x0 < edge < item.x1 for edge in band.columns[1:-1])
        ]
        if len({column for column, _ in eligible}) >= 2:
            kept.append(eligible)
    return kept


@dataclass(frozen=True, slots=True)
class _Leaf:
    """A terminal result and its path of indices through results and parts."""

    path: tuple[int, ...]
    result: RegionResult


def _leaves(
    results: Sequence[RegionResult], prefix: tuple[int, ...] = ()
) -> Iterator[_Leaf]:
    for index, result in enumerate(results):
        path = (*prefix, index)
        if result.interpretation == "split":
            yield from _leaves(result.parts, path)
        else:
            yield _Leaf(path, result)


def _table_words(table: TableGrid) -> set[int]:
    return {i for row in table.cell_word_ids for cell in row for i in cell}


def _matches(band: _Band, table: TableGrid, grid: Sequence[Sequence[set[int]]]) -> bool:
    """The band's columns, vertical extent and first body row are the table's."""
    if not table.cell_bboxes or not table.cell_word_ids:
        return False
    first = table.cell_bboxes[0]
    if not first or len(first) != len(band.columns) - 1:
        return False
    columns = (first[0][0], *(box[2] for box in first))
    outer = {0, len(columns) - 1}
    if any(
        abs(a - b) > (_RULE_SPAN_TOLERANCE if index in outer else _EDGE_SNAP)
        for index, (a, b) in enumerate(zip(columns, band.columns, strict=True))
    ):
        return False
    if not (band.top < table.bbox[3] and band.bottom > table.bbox[1]):
        return False
    occupied = [row for row in grid if any(row)]
    if len(occupied) < 2 or not all(any(column) for column in zip(*grid, strict=True)):
        return False
    first_row = set().union(*occupied[0])
    return bool(first_row & {i for cell in table.cell_word_ids[0] for i in cell})


def _header_words(
    band: _Band, items: Sequence[_Item], excluded: set[int]
) -> list[set[int]] | None:
    """Return each column's header word ids, or None if header guards reject."""
    rows = _header_rows(band, items)
    if not rows or not _filled(band, rows):
        return None
    decided = _decided_rows(band, rows, excluded)
    if not decided or not _filled(band, decided):
        return None
    if any(not item.words for row in decided for _, item in row):
        return None
    cells: list[set[int]] = [set() for _ in band.columns[1:]]
    for row in decided:
        for column, item in row:
            cells[column].update(item.words)
    # Reject words whose spans cross a column divider and would enter two cells.
    if sum(map(len, cells)) != len(set().union(*cells)):
        return None
    return cells


def _cell(
    words: Sequence[Word], lines: Mapping[int, TextLine]
) -> tuple[str | None, InlineText, tuple[int, ...]]:
    rows = baseline_rows(words, lines)
    plain = "\n".join(" ".join(word.text for word in row) for row in rows) or None
    inline = join_inline(
        (join_inline((word_inline(word) for word in row), " ") for row in rows), "\n"
    )
    return plain, inline, tuple(word.id for row in rows for word in row)


def _line_rows(
    ids: Iterable[int], words: Mapping[int, Word], lines: Mapping[int, TextLine]
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Line ids and per-line word rows, in baseline then x order."""
    by_line: dict[int, list[Word]] = {}
    for word_id in ids:
        word = words[word_id]
        by_line.setdefault(word.line_id, []).append(word)
    line_ids = tuple(
        sorted(by_line, key=lambda line_id: (lines[line_id].baseline, line_id))
    )
    rows = tuple(
        tuple(w.id for w in sorted(by_line[line_id], key=lambda w: (w.bbox[0], w.id)))
        for line_id in line_ids
    )
    return line_ids, rows


def _with_header(
    leaf: RegionResult,
    cells: Sequence[set[int]],
    words: Mapping[int, Word],
    lines: Mapping[int, TextLine],
) -> RegionResult:
    """``leaf``'s table with a header row of ``cells`` above its accepted body.

    The header covers the whole accepted body, an open-bottom band row
    included, even when the body extends past the last drawn rule.
    """
    table = leaf.table
    if table is None:
        return leaf
    built = [_cell([words[i] for i in cell], lines) for cell in cells]
    header_ids = [i for cell in cells for i in cell]
    box = bbox_union(words[i].bbox for i in header_ids)
    header_boxes = tuple(
        (cell[0], box[1], cell[2], box[3]) for cell in table.cell_bboxes[0]
    )
    grid = replace(
        table,
        rows=(tuple(plain for plain, _, _ in built), *table.rows),
        bbox=bbox_union((table.bbox, box)),
        cell_word_ids=(tuple(ids for _, _, ids in built), *table.cell_word_ids),
        cell_bboxes=(header_boxes, *table.cell_bboxes),
        cell_inlines=(
            (tuple(inline for _, inline, _ in built), *table.cell_inlines)
            if table.cell_inlines
            else ()
        ),
    )
    return _prepend(replace(leaf, table=grid), header_ids, words, lines)


def _prepend(
    result: RegionResult,
    ids: Sequence[int],
    words: Mapping[int, Word],
    lines: Mapping[int, TextLine],
) -> RegionResult:
    """``result`` owning ``ids`` as its first rows, its box grown to hold them."""
    line_ids, rows = _line_rows(ids, words, lines)
    box = bbox_union((result.region.bbox, *(words[i].bbox for i in ids)))
    return replace(
        result,
        region=result.region.with_bbox(box),
        line_ids=(*line_ids, *(i for i in result.line_ids if i not in line_ids)),
        text_rows=(*rows, *result.text_rows),
    )


def _rewrite(
    results: Sequence[RegionResult],
    headers: Mapping[tuple[int, ...], Sequence[set[int]]],
    words: Mapping[int, Word],
    lines: Mapping[int, TextLine],
    prefix: tuple[int, ...] = (),
) -> tuple[RegionResult, ...]:
    """Move each header's words from their top-level text owners into its table.

    A text owner left without words is dropped. A split parent holding a
    rewritten table gains the header words too, so its parts still partition
    its words.
    """
    moved = {i for cells in headers.values() for cell in cells for i in cell}
    rewritten: list[RegionResult] = []
    for index, result in enumerate(results):
        path = (*prefix, index)
        inner = [key for key in headers if key[: len(path)] == path]
        if result.interpretation == "split" and inner:
            parts = _rewrite(result.parts, headers, words, lines, path)
            added = [i for key in inner for cell in headers[key] for i in cell]
            rewritten.append(
                _prepend(replace(result, parts=parts), added, words, lines)
            )
        elif path in headers:
            rewritten.append(_with_header(result, headers[path], words, lines))
        elif not prefix and any(i in moved for row in result.text_rows for i in row):
            rows = tuple(
                kept
                for row in result.text_rows
                if (kept := tuple(i for i in row if i not in moved))
            )
            if not rows:
                continue
            remaining = [i for row in rows for i in row]
            kept_lines = {words[i].line_id for i in remaining}
            rewritten.append(
                replace(
                    result,
                    region=result.region.with_bbox(
                        bbox_union(words[i].bbox for i in remaining)
                    ),
                    line_ids=tuple(i for i in result.line_ids if i in kept_lines),
                    text_rows=rows,
                )
            )
        else:
            rewritten.append(result)
    return tuple(rewritten)


def join_open_edge_headers(
    results: Sequence[RegionResult], text: PageText, geometry: PageGeometry
) -> tuple[RegionResult, ...]:
    """Join each ruled table's open-edge column-label row to its header.

    A ruled table (a vector grid, or a table from a ruled frame) takes the
    header when an open-edge band matches its columns and first body row
    and the band's header guards pass. The header's words must all belong to
    top-level prose or row-text results; they move from there into the
    table's first row. Every other result is returned unchanged.
    """
    leaves = list(_leaves(results))
    tables = [
        leaf
        for leaf in leaves
        if leaf.result.interpretation == "table"
        and leaf.result.table is not None
        and (
            leaf.result.table.provenance == "vector-grid"
            or leaf.result.region.kind == "ruled_frame"
        )
    ]
    if not tables or not geometry.drawings_ok:
        return tuple(results)
    items = _items(geometry, text)
    bands = [(band, _body_grid(band, items)) for band in _bands(geometry, items)]
    if not bands:
        return tuple(results)
    excluded = {
        i
        for leaf in leaves
        if leaf.result.region.kind == "caption"
        for row in leaf.result.text_rows
        for i in row
    }
    owned_by_tables = {
        i
        for leaf in leaves
        if leaf.result.table is not None
        for i in _table_words(leaf.result.table)
    }
    movable = {
        i
        for result in results
        if result.interpretation in ("prose", "row_text")
        for row in result.text_rows
        for i in row
    }
    headers: dict[tuple[int, ...], list[set[int]]] = {}
    claimed: set[int] = set()
    for leaf in tables:
        table = leaf.result.table
        if table is None:
            continue
        matched = [(band, grid) for band, grid in bands if _matches(band, table, grid)]
        if not matched:
            continue
        top = table.bbox[1]
        band, _ = min(
            matched,
            key=lambda pair: (
                abs(pair[0].top - top),
                -sum(any(row) for row in pair[1]),
            ),
        )
        cells = _header_words(band, items, excluded)
        if cells is None:
            continue
        ids = set().union(*cells)
        if ids & (owned_by_tables | claimed) or not ids <= movable:
            continue
        claimed |= ids
        headers[leaf.path] = cells
    if not headers:
        return tuple(results)
    words = {word.id: word for word in text.words}
    lines = {line.id: line for line in text.lines}
    return _rewrite(results, headers, words, lines)


__all__ = ["join_open_edge_headers"]
