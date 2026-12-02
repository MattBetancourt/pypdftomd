# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Borderless table runs in a prose leaf, by liteparse's column-track scan.

A port of liteparse's borderless detection loop (``detect_tables_with_pieces``,
pinned commit ``9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e``,
``crates/liteparse/src/markdown_layout/tables.rs`` L1779-L1806): every row
seeds, first through the inferred-track path (``try_detect_table_inferred``,
L988-L1195), then through the first-row path (``try_detect_table``,
L1245-L1455), and a found run consumes its rows. Both paths share header
absorption (``absorb_header_lines``, L1456-L1612). The caller supplies one
leaf's baseline rows; the result names which rows form tables. A row is
liteparse's projected line; its pieces and cells are both its words split at
gaps wider than its dominant font size, the mapping ``table_tracks``
already records for the same port (liteparse's PDFium text runs have no
counterpart in our model). The plan
``docs/plans/2026-10-30_table-typed-as-prose.md`` records every departure.
Pure: no PyMuPDF.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import Word

# liteparse ``TABLE_MIN_COLUMNS`` (L8) and ``TABLE_MIN_ROWS`` (L11).
_MIN_COLUMNS: Final = 3
_MIN_ROWS: Final = 2
# ``TABLE_CELL_GAP_FONT_MULTIPLIER`` (L15): a span gap above this many font
# sizes starts a new cell.
_CELL_GAP_EM: Final = 1.0
# ``TABLE_TRACK_TOLERANCE_PT`` (L19).
_TRACK_TOLERANCE_PT: Final = 6.0
# ``TABLE_MIN_TRACK_GAP_FONT_MULT`` and ``TABLE_MIN_TRACK_GAP_FLOOR_PT``
# (L25-L28): inferred tracks closer than this are inter-word positions.
_MIN_TRACK_GAP_EM: Final = 1.5
_MIN_TRACK_GAP_PT: Final = 12.0
# ``TABLE_SPARSE_ROW_MIN_BOTTOM_GAP_FRAC`` (L46).
_SPARSE_ROW_GAP: Final = 0.5
# ``TABLE_ROW_GAP_MULTIPLIER`` (L51): the row adjacency window.
_ROW_GAP: Final = 2.5
# ``TABLE_ROW_SPACING_MAX_CV`` (L55).
_MAX_ROW_SPACING_CV: Final = 0.5
# ``TABLE_TRACK_INFERENCE_MAX_ROWS`` (L571).
_INFERENCE_ROWS: Final = 12
# The wrap path's tight stack against the row above (L1328), in line heights.
_WRAP_STACK: Final = 1.5
# ``HEADER_MAX_CELL_CHARS`` (L1500): recovered header labels are terse.
_HEADER_CELL_CHARS: Final = 30
# Slack past the last track for lines of another page column (L1063, L1261).
_RIGHT_EDGE_SLACK_PT: Final = max(_TRACK_TOLERANCE_PT, 8.0)
# pdf-inspector (pinned ``ef52f77``) ``find_column_index``
# (``crates/pdf-inspector/src/tables/grid.rs`` L312-L336): the nearest column
# within half the narrowest column gap, clamped to these bounds.
_NEAREST_COLUMN_MIN_PT: Final = 25.0
_NEAREST_COLUMN_MAX_PT: Final = 50.0
# ``find_first_table_row`` (``detect_heuristic.rs`` L2362-L2512): a row
# filling this share of the columns starts the table; below the sparse share
# it is skipped; a row looks ahead this many rows for a better header.
_HEADER_FILL: Final = 0.4
_SPARSE_FILL: Final = 0.3
_HEADER_LOOKAHEAD: Final = 3


@dataclass(frozen=True, slots=True)
class _Cell:
    """A cell: its x-extent, text and word boxes (none once recovered)."""

    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


@dataclass(frozen=True, slots=True)
class _Line:
    """One baseline row as a liteparse ``ProjectedLine``: box, font, cells."""

    bbox: BBox
    font: float
    cells: tuple[_Cell, ...]


@dataclass(frozen=True, slots=True)
class TableRun:
    """Rows ``[start, end)`` that liteparse's scan consumes as one run.

    ``table`` is False for a run liteparse fences as a grid fallback
    (irregular row spacing): its rows are consumed but form no table.
    ``body`` is the run's first body row; the rows above it are header
    lines its walk absorbed.
    """

    start: int
    end: int
    table: bool
    body: int


def _text(words: Sequence[Word]) -> str:
    return " ".join(word.text for word in words)


def _line(words: Sequence[Word]) -> _Line:
    """A row's box, dominant font size and cells (``split_cells``, L319-L382).

    The dominant size is the word size carrying the most characters, ties
    to the larger, else the row height (at least 1 pt). A cell breaks where
    a word starts more than ``_CELL_GAP_EM`` dominant sizes right of the
    previous word.
    """
    ordered = sorted(words, key=lambda w: (w.bbox[0], w.bbox[2], w.id))
    box = bbox_union(word.bbox for word in ordered)
    weight: dict[float, int] = {}
    for word in ordered:
        weight[word.size] = weight.get(word.size, 0) + len(word.text)
    font = max(weight, key=lambda size: (weight[size], size))
    if font <= 0.0:
        font = max(box[3] - box[1], 1.0)
    groups: list[list[Word]] = [[ordered[0]]]
    for before, word in zip(ordered, ordered[1:], strict=False):
        if word.bbox[0] - before.bbox[2] > font * _CELL_GAP_EM:
            groups.append([])
        groups[-1].append(word)
    cells = tuple(
        _Cell(
            group[0].bbox[0], max(w.bbox[2] for w in group), _text(group), tuple(group)
        )
        for group in groups
    )
    return _Line(box, font, cells)


def _adjacent(prev: _Line, cur: _Line) -> bool:
    """``table_rows_adjacent`` (L466-L476): the row gap is within the window."""
    gap = cur.bbox[1] - prev.bbox[3]
    height = max(prev.bbox[3] - prev.bbox[1], cur.bbox[3] - cur.bbox[1], 1.0)
    return -height <= gap <= height * _ROW_GAP


def _spacing_cv(rows: Sequence[_Line]) -> float:
    """``row_spacing_cv`` (L482-L495) over the rows' top edges."""
    if len(rows) < 3:
        return 0.0
    gaps = [abs(b.bbox[1] - a.bbox[1]) for a, b in zip(rows, rows[1:], strict=False)]
    mean = statistics.fmean(gaps)
    if mean <= 0.0:
        return float("inf")
    return statistics.pstdev(gaps) / mean


def _aligns(cell: _Cell, track: tuple[float, float]) -> bool:
    """``cell_aligns_track`` (L510-L527): centre inside, or an edge matches."""
    start, end = track
    centre = (cell.start + cell.end) / 2.0
    return (
        start - _TRACK_TOLERANCE_PT <= centre <= end + _TRACK_TOLERANCE_PT
        or abs(cell.start - start) <= _TRACK_TOLERANCE_PT
        or abs(cell.end - end) <= _TRACK_TOLERANCE_PT
    )


def _match(cell: _Cell, tracks: Sequence[tuple[float, float]]) -> int | None:
    """``match_track_idx`` (L529-L565): centre, then start, then end."""
    tol = _TRACK_TOLERANCE_PT
    centre = (cell.start + cell.end) / 2.0
    found = [i for i, (s, e) in enumerate(tracks) if s - tol <= centre <= e + tol]
    if found:
        return min(found, key=lambda i: abs(centre - sum(tracks[i]) / 2.0))
    found = [i for i, (s, _e) in enumerate(tracks) if abs(cell.start - s) <= tol]
    if found:
        return min(found, key=lambda i: abs(cell.start - tracks[i][0]))
    found = [i for i, (_s, e) in enumerate(tracks) if abs(cell.end - e) <= tol]
    if found:
        return min(found, key=lambda i: abs(cell.end - tracks[i][1]))
    return None


def _infer_tracks(lines: Sequence[_Line], start: int) -> list[float]:
    """``infer_tracks_from_raw_items`` (L583-L640).

    Piece starts of rows with two or more pieces, over up to
    ``_INFERENCE_ROWS`` adjacent rows from ``start``, single-link clustered
    at ``_TRACK_TOLERANCE_PT`` around a running mean. When some cluster has
    three or more starts, clusters of one start are dropped.
    """
    xs: list[float] = []
    for index in range(start, min(len(lines), start + _INFERENCE_ROWS)):
        if index > start and not _adjacent(lines[index - 1], lines[index]):
            break
        if len(lines[index].cells) >= 2:
            xs.extend(piece.start for piece in lines[index].cells)
    clusters: list[tuple[float, int]] = []
    total, count, anchor = 0.0, 0, 0.0
    for x in sorted(xs):
        if count == 0 or abs(x - anchor) <= _TRACK_TOLERANCE_PT:
            total += x
            count += 1
            anchor = total / count
        else:
            clusters.append((total / count, count))
            total, count, anchor = x, 1, x
    if count:
        clusters.append((total / count, count))
    if clusters and max(support for _x, support in clusters) >= 3:
        clusters = [cluster for cluster in clusters if cluster[1] >= 2]
    return [x for x, _support in clusters]


def _covered(cell: _Cell, tracks: Sequence[float]) -> list[int]:
    tol = _TRACK_TOLERANCE_PT
    return [i for i, t in enumerate(tracks) if cell.start - tol <= t <= cell.end + tol]


def _split_text(
    text: str, x0: float, width: float, anchors: Sequence[float]
) -> list[str] | None:
    """``split_text_at_x_anchors`` (L840-L879): whitespace nearest each anchor.

    Character positions are interpolated linearly over the text's width.
    """
    count = len(text)
    if not count or not anchors:
        return None
    width = max(width, 1.0)
    splits: list[int] = []
    for target in anchors:
        best: tuple[int, float] | None = None
        for index, char in enumerate(text):
            if not char.isspace() or index in splits:
                continue
            distance = abs(x0 + index / count * width - target)
            if best is None or distance < best[1]:
                best = (index, distance)
        if best is None:
            return None
        splits.append(best[0])
    splits.sort()
    bounds = [0, *splits, count]
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:], strict=False)]


def _split_words(words: Sequence[Word], anchors: Sequence[float]) -> list[str] | None:
    """``split_words_at_x_anchors`` (L806-L838): cut at word starts.

    Each anchor takes the unused word start nearest it, within
    ``_TRACK_TOLERANCE_PT``.
    """
    if not anchors or len(words) < len(anchors) + 1:
        return None
    cuts: list[int] = []
    for target in anchors:
        free = [k for k in range(1, len(words)) if k not in cuts]
        if not free:
            return None
        best = min(free, key=lambda k: abs(words[k].bbox[0] - target))
        if abs(words[best].bbox[0] - target) > _TRACK_TOLERANCE_PT:
            return None
        cuts.append(best)
    cuts.sort()
    bounds = [0, *cuts, len(words)]
    return [_text(words[a:b]) for a, b in zip(bounds, bounds[1:], strict=False)]


def _assigned(pieces: Sequence[_Cell], tracks: Sequence[float]) -> list[bool] | None:
    """Which tracks a row's pieces fill (``cells_from_pieces``, L670-L755).

    None when the row has fewer than two pieces, a piece covers no track, a
    multi-track piece does not start at its first covered track, or a
    multi-track piece cannot be split into a non-empty part per track (at
    word starts, else at interpolated whitespace).
    """
    if len(pieces) < 2:
        return None
    filled = [False] * len(tracks)
    for piece in pieces:
        covered = _covered(piece, tracks)
        if not covered:
            return None
        if len(covered) > 1:
            if abs(piece.start - tracks[covered[0]]) > _TRACK_TOLERANCE_PT:
                return None
            anchors = [tracks[i] for i in covered[1:]]
            parts = _split_words(piece.words, anchors) or _split_text(
                piece.text, piece.start, piece.end - piece.start, anchors
            )
            if parts is None or any(not part for part in parts):
                return None
        for index in covered:
            filled[index] = True
    return filled


def _strong(line: _Line, tracks: Sequence[float]) -> bool:
    """A strong row (L1079-L1095): a piece per track, each covering one."""
    return len(line.cells) >= len(tracks) and all(
        len(_covered(piece, tracks)) == 1 for piece in line.cells
    )


def _recover(cells: Sequence[_Cell], tracks: Sequence[float]) -> list[_Cell] | None:
    """``recover_merged_cell`` (L392-L463): split cells straddling tracks.

    Repeatedly splits the cell covering the most tracks (two or more) at
    interpolated whitespace until there is a cell per track; None when no
    cell straddles before then or a part is empty.
    """
    found = list(cells)
    while len(found) < len(tracks):
        best: tuple[int, list[float]] | None = None
        for index, cell in enumerate(found):
            contained = [tracks[i] for i in _covered(cell, tracks)]
            if len(contained) > (1 if best is None else len(best[1])):
                best = (index, contained)
        if best is None:
            return None
        index, contained = best
        cell = found[index]
        parts = _split_text(cell.text, cell.start, cell.end - cell.start, contained[1:])
        if parts is None or any(not part for part in parts):
            return None
        split: list[_Cell] = []
        for position, part in enumerate(parts):
            start = cell.start if position == 0 else contained[position]
            end = (
                max(contained[position + 1] - 1.0, start)
                if position + 1 < len(contained)
                else cell.end
            )
            split.append(_Cell(start, end, part))
        found[index : index + 1] = split
    return found if len(found) == len(tracks) else None


def nearest_column(x: float, columns: Sequence[float]) -> int | None:
    """pdf-inspector ``find_column_index`` (grid.rs L312-L336).

    The column whose x is nearest ``x``, when it is closer than half the
    narrowest gap between adjacent columns, clamped to
    ``[_NEAREST_COLUMN_MIN_PT, _NEAREST_COLUMN_MAX_PT]`` (the maximum for a
    single column); else None.
    """
    if not columns:
        return None
    limit = _NEAREST_COLUMN_MAX_PT
    if len(columns) >= 2:
        gap = min(abs(b - a) for a, b in zip(columns, columns[1:], strict=False))
        limit = min(max(gap / 2.0, _NEAREST_COLUMN_MIN_PT), _NEAREST_COLUMN_MAX_PT)
    best = min(range(len(columns)), key=lambda i: abs(x - columns[i]))
    return best if abs(x - columns[best]) < limit else None


def _number(text: str) -> bool:
    """pdf-inspector ``looks_like_number`` (detect_heuristic.rs L1799-L1809)."""
    return (
        bool(text)
        and all(c.isascii() and (c.isdigit() or c in ".,-+") for c in text)
        and any(c.isdigit() for c in text)
    )


def _form(text: str) -> bool:
    """A form label cell (detect_heuristic.rs L2401-L2408, L2474-L2478)."""
    return (text.endswith(":") and len(text) > 1) or (
        ": " in text and not _number(text)
    )


def _column_texts(cells: Sequence[_Cell], columns: Sequence[float]) -> list[str]:
    """Each column's joined cell text, cells placed by ``nearest_column``.

    A cell is pdf-inspector's text item, placed by its left x; one with no
    column is left out, as pdf-inspector's grid does (L1402-L1413).
    """
    texts = [""] * len(columns)
    for cell in cells:
        index = nearest_column(cell.start, columns)
        if index is not None:
            texts[index] = f"{texts[index]} {cell.text}".strip()
    return texts


def _starts_table(row: Sequence[str], below: Sequence[Sequence[str]]) -> bool:
    """Whether ``find_first_table_row`` starts the table at ``row``.

    detect_heuristic.rs L2393-L2495: a row with form labels is skipped; a
    duplicated-label row without data is skipped when one of the next
    ``_HEADER_LOOKAHEAD`` rows is dense or numeric; a row with two numeric
    cells, or filling ``_HEADER_FILL`` of the columns, starts the table; one
    filling less than ``_SPARSE_FILL`` is skipped; otherwise it starts the
    table when the next row is dense or numeric and has no form label.
    """
    count = max(len(row), 1)
    filled = [text for text in row if text]
    fill = len(filled) / count
    forms = sum(_form(text) for text in filled)
    if forms and (forms * 2 >= len(filled) or fill < _SPARSE_FILL):
        return False

    def dense(texts: Sequence[str]) -> bool:
        return (
            sum(bool(t) for t in texts) / count >= _HEADER_FILL
            or sum(_number(t) for t in texts) >= 2
        )

    data = sum(_number(text) for text in filled) >= 2
    if (
        len(filled) >= 2
        and not data
        and len(set(filled)) < len(filled)
        and any(dense(texts) for texts in below[:_HEADER_LOOKAHEAD])
    ):
        return False
    if data or fill >= _HEADER_FILL:
        return True
    if fill < _SPARSE_FILL or not below:
        return False
    return dense(below[0]) and not any(_form(t) for t in below[0])


def _peer_header(
    cells: Sequence[_Cell],
    below: Sequence[_Line],
    tracks: Sequence[tuple[float, float]],
) -> bool:
    """pdf-inspector's heuristic grid keeps ``cells`` as a header row.

    The columns are the tracks' left x. Every cell must take a column
    (``nearest_column``): a region holds all its words or none, where
    pdf-inspector drops an unplaced item. The row must then start the table
    by ``_starts_table``, looking ahead over the lines ``below`` it.
    """
    columns = [track[0] for track in tracks]
    if any(nearest_column(cell.start, columns) is None for cell in cells):
        return False
    return _starts_table(
        _column_texts(cells, columns),
        [_column_texts(line.cells, columns) for line in below],
    )


def _absorb_header(
    lines: Sequence[_Line],
    start: int,
    tracks: Sequence[tuple[float, float]],
    floor: int,
) -> int:
    """The run's first row after header absorption (``absorb_header_lines``).

    Walks up from ``start`` to ``floor``, absorbing adjacent lines of two or
    more cells, no more than the tracks, each aligned with some track, or
    kept as a header row by pdf-inspector's heuristic grid (``_peer_header``,
    which places cells by nearest column, so a header centred over
    left-aligned columns joins). The line directly above the body may first
    recover straddling cells, kept when every recovered label has at most
    ``_HEADER_CELL_CHARS`` characters. liteparse's single-line interstitial
    skip is not ported (plan, divergence ledger): a one-cell line ends
    absorption.
    """
    row = start
    absorbed = False
    while row > floor:
        candidate = row - 1
        cells = list(lines[candidate].cells)
        if not absorbed and len(cells) < len(tracks):
            recovered = _recover(cells, [track[0] for track in tracks])
            if recovered is not None and all(
                len(cell.text) <= _HEADER_CELL_CHARS for cell in recovered
            ):
                cells = recovered
        if (
            len(cells) < 2
            or not _adjacent(lines[candidate], lines[row])
            or len(cells) > len(tracks)
            or not (
                all(any(_aligns(cell, track) for track in tracks) for cell in cells)
                or _peer_header(cells, lines[row : row + _HEADER_LOOKAHEAD], tracks)
            )
        ):
            break
        absorbed = True
        row = candidate
    return row


def _inferred(lines: Sequence[_Line], start: int, floor: int) -> TableRun | None:
    """``try_detect_table_inferred`` (L988-L1195) without its relaxations.

    Guards, in order: three or more inferred tracks, more than the seed
    row's own cells, adjacent tracks at least ``max(1.5 font, 12 pt)``
    apart, a strong row within the adjacent window, at least three filled
    tracks on it, body rows that stay adjacent and assignable to the tracks
    (rows starting right of the last track are stepped over, and the run ends
    at its last body row), two or more body rows (three when the strong row
    is below the seed), and row-spacing CV at most ``_MAX_ROW_SPACING_CV``.
    """
    tracks = _infer_tracks(lines, start)
    seed = lines[start]
    if len(tracks) < _MIN_COLUMNS or len(tracks) <= len(seed.cells):
        return None
    least = max(seed.font * _MIN_TRACK_GAP_EM, _MIN_TRACK_GAP_PT)
    if min(b - a for a, b in zip(tracks, tracks[1:], strict=False)) < least:
        return None
    right_edge = tracks[-1] + _RIGHT_EDGE_SLACK_PT
    body: int | None = None
    for index in range(start, min(len(lines), start + _INFERENCE_ROWS)):
        if index > start and not _adjacent(lines[index - 1], lines[index]):
            break
        if _strong(lines[index], tracks):
            body = index
            break
    if body is None:
        return None
    first = _assigned(lines[body].cells, tracks)
    if first is None or sum(first) < _MIN_COLUMNS:
        return None
    rows = [lines[body]]
    end = body + 1
    index = end
    while index < len(lines):
        if lines[index].bbox[0] > right_edge:
            index += 1
            continue
        if not _adjacent(rows[-1], lines[index]):
            break
        filled = _assigned(lines[index].cells, tracks)
        if filled is None or not any(filled):
            break
        rows.append(lines[index])
        index += 1
        end = index
    if len(rows) < _MIN_ROWS or (body > start and len(rows) < 3):
        return None
    if _spacing_cv(rows) > _MAX_ROW_SPACING_CV:
        return None
    ranges = [(track, track) for track in tracks]
    return TableRun(_absorb_header(lines, body, ranges, floor), end, True, body)


def _first_row(lines: Sequence[_Line], start: int, floor: int) -> TableRun | None:
    """``try_detect_table`` (L1245-L1455): tracks from the seed row's cells.

    The seed needs three or more cells. Each following adjacent line joins
    as a full row, a sparse row (cells on distinct tracks a clear gap
    below), a wrap of the row above (stacked tight, cells aligned), or a row
    with extra cells wholly outside the tracks dropped; at most one cell of
    a full row may miss its track. Rows starting right of the tracks are
    stepped over, and the run ends at its last table row. Two or more rows
    make a run; irregular row spacing makes it a grid fallback that is no
    table.
    """
    seed = lines[start].cells
    if len(seed) < _MIN_COLUMNS:
        return None
    count = len(seed)
    starts = [cell.start for cell in seed]
    tracks = [(cell.start, cell.end) for cell in seed]
    right_edge = max(c.end for c in seed) + _RIGHT_EDGE_SLACK_PT
    rows = [lines[start]]
    end = start + 1
    last = end
    while end < len(lines):
        line = lines[end]
        if line.bbox[0] > right_edge:
            end += 1
            continue
        if not _adjacent(rows[-1], line):
            break
        cells = list(line.cells)
        if _MIN_COLUMNS <= len(cells) < count:
            cells = _recover(cells, starts) or cells
        if 0 < len(cells) < count:
            prev = rows[-1]
            height = max(prev.bbox[3] - prev.bbox[1], line.bbox[3] - line.bbox[1], 1.0)
            mapping = [found for c in cells if (found := _match(c, tracks)) is not None]
            aligned = len(mapping) == len(cells)
            if (
                aligned
                and len(cells) >= 2
                and line.bbox[1] - prev.bbox[3] >= height * _SPARSE_ROW_GAP
                and len(set(mapping)) == len(mapping)
            ):
                rows.append(line)
                end += 1
                last = end
                continue
            if line.bbox[1] - prev.bbox[1] <= height * _WRAP_STACK and aligned:
                end += 1
                last = end
                continue
        if len(cells) > count:
            kept = [c for c in cells if _match(c, tracks) is not None]
            outside = all(
                c.end < tracks[0][0] or c.start > right_edge
                for c in cells
                if _match(c, tracks) is None
            )
            if len(kept) != count or not outside:
                break
            cells = kept
        if len(cells) != count:
            break
        if sum(not _aligns(c, t) for c, t in zip(cells, tracks, strict=True)) > 1:
            break
        rows.append(line)
        end += 1
        last = end
    if len(rows) < _MIN_ROWS:
        return None
    if _spacing_cv(rows) > _MAX_ROW_SPACING_CV:
        return TableRun(start, last, False, start)
    return TableRun(_absorb_header(lines, start, tracks, floor), last, True, start)


def header_absorbed(
    header: Sequence[Sequence[Word]],
    body: Sequence[Word],
    tracks: Sequence[tuple[float, float]],
    after: Sequence[Sequence[Word]] = (),
) -> bool:
    """Whether liteparse's header walk absorbs every ``header`` row.

    ``header`` holds the baseline rows directly above a table body, top to
    bottom, ``body`` the body's first row, ``tracks`` the body's column
    ranges and ``after`` the rows below the body, of which the walk's
    lookahead reads the first ``_HEADER_LOOKAHEAD - 1`` as `table_runs` does.
    The walk (``_absorb_header``, no interstitial skip: a region holds all
    its words or none) starts at the body with the top header row as its
    floor and must reach it.
    """
    if not header or not body or not tracks:
        return False
    lines = [_line(row) for row in (*header, body, *after[: _HEADER_LOOKAHEAD - 1])]
    return _absorb_header(lines, len(header), tracks, 0) == 0


def header_start(
    rows: Sequence[Sequence[Word]],
    body: int,
    tracks: Sequence[tuple[float, float]],
) -> int:
    """The first row kept by liteparse's header walk above row ``body``.

    ``rows`` are a region's baseline rows, top to bottom, ``body`` the
    index of the strong body row and ``tracks`` its column ranges. The walk
    is ``_absorb_header`` (no interstitial skip) with the first row as its
    floor; the rows above the returned index stay outside the table. Zero
    means every row above the body is absorbed. The lines include the
    ``_HEADER_LOOKAHEAD`` rows from the body, as `table_runs` sees them.
    """
    lines = [_line(row) for row in rows[: body + _HEADER_LOOKAHEAD]]
    return _absorb_header(lines, body, tracks, 0)


def table_runs(rows: Sequence[Sequence[Word]]) -> list[TableRun]:
    """The table runs liteparse's borderless scan finds in a leaf's rows.

    ``rows`` are the leaf's baseline rows, top to bottom. Each row seeds
    the inferred-track path, else the first-row path; a run consumes its
    rows and sets the floor header absorption may not cross. Only runs that
    form a table are returned, in row order.
    """
    projected = [_line(row) for row in rows]
    found: list[TableRun] = []
    index = floor = 0
    while index < len(projected):
        run = _inferred(projected, index, floor) or _first_row(projected, index, floor)
        if run is None:
            index += 1
            continue
        index = floor = run.end
        if run.table:
            found.append(run)
    return found


__all__ = [
    "TableRun",
    "header_absorbed",
    "header_start",
    "nearest_column",
    "table_runs",
]
