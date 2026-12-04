# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Borderless table runs in a prose leaf via column-track scanning.

Each baseline row attempts to seed a borderless table run first through
inferred column tracks, then through first-row tracks; a found run consumes
its rows and absorbs adjacent header lines above it. Words within a row are
split into cells at horizontal gaps wider than the row's dominant font size.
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

# Minimum column and row counts for a borderless table run.
_MIN_COLUMNS: Final = 3
_MIN_ROWS: Final = 2
# A gap wider than this multiple of the dominant font size starts a new cell.
_CELL_GAP_EM: Final = 1.0
# Horizontal alignment tolerance for clustering and matching column tracks.
_TRACK_TOLERANCE_PT: Final = 6.0
# Inferred tracks closer than this threshold are inter-word spaces, not columns.
_MIN_TRACK_GAP_EM: Final = 1.5
_MIN_TRACK_GAP_PT: Final = 12.0
# Minimum bottom-gap fraction required to admit a sparse row.
_SPARSE_ROW_GAP: Final = 0.5
# Maximum vertical row gap, as a multiple of row height, for adjacent rows.
_ROW_GAP: Final = 2.5
# Maximum coefficient of variation for vertical row spacing.
_MAX_ROW_SPACING_CV: Final = 0.5
# Maximum number of adjacent rows scanned when inferring column tracks.
_INFERENCE_ROWS: Final = 12
# Maximum vertical gap for a wrapped continuation line, in line heights.
_WRAP_STACK: Final = 1.5
# Maximum character length per cell when recovering split header labels.
_HEADER_CELL_CHARS: Final = 30
# Horizontal slack past the last track before treating a line as another column.
_RIGHT_EDGE_SLACK_PT: Final = max(_TRACK_TOLERANCE_PT, 8.0)
# Distance bounds for snapping a header cell to its nearest column.
_NEAREST_COLUMN_MIN_PT: Final = 25.0
_NEAREST_COLUMN_MAX_PT: Final = 50.0
# Header-row fill thresholds and lookahead depth for starting a table.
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
    """One baseline row with its bounding box, dominant font size, and cells."""

    bbox: BBox
    font: float
    cells: tuple[_Cell, ...]


@dataclass(frozen=True, slots=True)
class TableRun:
    """Contiguous rows ``[start, end)`` consumed as one candidate table run.

    ``table`` is False when irregular row spacing rejects the run as a table:
    its rows are still consumed so later seeds do not re-scan them.
    ``body`` is the run's first body row; the rows above it are header
    lines absorbed above the body.
    """

    start: int
    end: int
    table: bool
    body: int


def _text(words: Sequence[Word]) -> str:
    return " ".join(word.text for word in words)


def _line(words: Sequence[Word]) -> _Line:
    """Build a row's box, dominant font size, and gap-split cells.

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
    """Return whether the vertical gap between two rows is within the window."""
    gap = cur.bbox[1] - prev.bbox[3]
    height = max(prev.bbox[3] - prev.bbox[1], cur.bbox[3] - cur.bbox[1], 1.0)
    return -height <= gap <= height * _ROW_GAP


def _spacing_cv(rows: Sequence[_Line]) -> float:
    """Return the coefficient of variation of top-edge spacing across ``rows``."""
    if len(rows) < 3:
        return 0.0
    gaps = [abs(b.bbox[1] - a.bbox[1]) for a, b in zip(rows, rows[1:], strict=False)]
    mean = statistics.fmean(gaps)
    if mean <= 0.0:
        return float("inf")
    return statistics.pstdev(gaps) / mean


def _aligns(cell: _Cell, track: tuple[float, float]) -> bool:
    """Return whether ``cell``'s centre lies in ``track`` or an edge matches."""
    start, end = track
    centre = (cell.start + cell.end) / 2.0
    return (
        start - _TRACK_TOLERANCE_PT <= centre <= end + _TRACK_TOLERANCE_PT
        or abs(cell.start - start) <= _TRACK_TOLERANCE_PT
        or abs(cell.end - end) <= _TRACK_TOLERANCE_PT
    )


def _match(cell: _Cell, tracks: Sequence[tuple[float, float]]) -> int | None:
    """Match ``cell`` to a track index, checking centre, then start, then end."""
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
    """Infer column tracks by clustering piece starts over nearby rows.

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
    """Split a cell at the whitespace nearest each x anchor.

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
    """Split a cell at word starts nearest each x anchor.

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
    """Return the track indices filled by ``line``'s pieces, or None on mismatch.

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
    """Return whether ``line`` has one piece per track, each covering one."""
    return len(line.cells) >= len(tracks) and all(
        len(_covered(piece, tracks)) == 1 for piece in line.cells
    )


def _recover(cells: Sequence[_Cell], tracks: Sequence[float]) -> list[_Cell] | None:
    """Split cells straddling multiple tracks until there is one per track.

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
    """Return the nearest column index to ``x`` within the clamped gap tolerance.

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
    """Return whether ``text`` looks like a numeric cell value."""
    return (
        bool(text)
        and all(c.isascii() and (c.isdigit() or c in ".,-+") for c in text)
        and any(c.isdigit() for c in text)
    )


def _form(text: str) -> bool:
    """Return whether ``text`` looks like a form-style label cell."""
    return (text.endswith(":") and len(text) > 1) or (
        ": " in text and not _number(text)
    )


def _column_texts(cells: Sequence[_Cell], columns: Sequence[float]) -> list[str]:
    """Each column's joined cell text, cells placed by ``nearest_column``.

    Each cell is placed by its left x coordinate; cells outside every column's
    tolerance are omitted.
    """
    texts = [""] * len(columns)
    for cell in cells:
        index = nearest_column(cell.start, columns)
        if index is not None:
            texts[index] = f"{texts[index]} {cell.text}".strip()
    return texts


def _starts_table(row: Sequence[str], below: Sequence[Sequence[str]]) -> bool:
    """Return whether ``row`` qualifies as the first row of a table.

    Skips form-label rows, sparse rows below ``_SPARSE_FILL``, and duplicated
    label rows when a dense or numeric row follows within ``_HEADER_LOOKAHEAD``.
    Admits rows with at least two numeric cells, fill at least ``_HEADER_FILL``,
    or a dense/numeric non-form successor.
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
    """Return whether ``cells`` qualifies as a nearest-column header row.

    Every cell must map to a track's left x via ``nearest_column`` (so centred
    headers over left-aligned columns still join without dropping words), and
    the resulting row must pass ``_starts_table`` against ``below``.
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
    """Return the first row index after absorbing header lines above ``start``.

    Walks up from ``start`` to ``floor``, absorbing adjacent lines of two or
    more cells aligned to ``tracks`` (or admitted by ``_peer_header``). The
    line immediately above the body may split straddling cells if every
    recovered label is at most ``_HEADER_CELL_CHARS`` characters. A single-cell
    line stops absorption so unaligned titles stay outside the table.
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
    """Attempt to detect a table run starting at ``start`` from inferred tracks.

    Requires at least three separated tracks (more than the seed row's own
    cells), a strong anchor row within the adjacency window, at least two
    assignable adjacent body rows (three when the anchor is below the seed),
    and row-spacing CV at most ``_MAX_ROW_SPACING_CV``.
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
    """Attempt to detect a table run using the seed row's cells as tracks.

    Requires at least three seed cells and two or more matching adjacent rows
    (full, sparse, tightly stacked wrap, or trimmed of out-of-track cells).
    Irregular row spacing consumes the run with ``table=False``.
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
    """Return whether the header walk absorbs every row in ``header``.

    ``header`` holds the baseline rows directly above a table body, top to
    bottom, ``body`` the body's first row, ``tracks`` the body's column
    ranges, and ``after`` the rows below the body used for lookahead.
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
    """Return the first row index absorbed as a header above row ``body``.

    ``rows`` are a region's baseline rows, top to bottom, ``body`` the
    index of the strong body row and ``tracks`` its column ranges. The walk
    runs from ``body`` upward to index 0; rows above the returned index stay
    outside the table.
    """
    lines = [_line(row) for row in rows[: body + _HEADER_LOOKAHEAD]]
    return _absorb_header(lines, body, tracks, 0)


def table_runs(rows: Sequence[Sequence[Word]]) -> list[TableRun]:
    """Return the borderless table runs detected in a leaf's baseline rows.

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
