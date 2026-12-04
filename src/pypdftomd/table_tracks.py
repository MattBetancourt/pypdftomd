# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Borderless column tracks: cell splitting, track seeding and per-row assignment.

Handles first-row and inferred-track seeding, per-row track assignment,
column extents (``column_spans``, ``track_column``), and the row-adjacency
window (``adjacent``, ``extents_adjacent``) shared with grid construction.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.banded_tables import (
    BandedSpan,
    BandedWord,
    split_span_at_gutters,
)
from pypdftomd.track_runs import header_start, nearest_column, table_runs

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.page_model import AbstentionReason, Word

# Track match tolerance: a cell's centre, start-x, or end-x within this
# distance of a track matches it.
TABLE_TRACK_TOLERANCE_PT: Final = 6.0
# Cell gap: a gap wider than this multiple of the dominant font size starts a cell.
TABLE_CELL_GAP_FONT_MULT: Final = 1.0
# Borderless regions require at least three columns; ruled grids allow two.
TABLE_MIN_COLUMNS: Final = 3
# Minimum spacing between inferred tracks so inter-word gaps are not columns.
TABLE_MIN_TRACK_GAP_FONT_MULT: Final = 1.5
TABLE_MIN_TRACK_GAP_FLOOR_PT: Final = 12.0
# Maximum adjacent rows scanned when clustering piece starts for inferred tracks.
TABLE_RAW_TRACK_MAX_ROWS: Final = 12
# Support count defining a body column; once present, single-start clusters drop.
_RAW_TRACK_BODY_SUPPORT: Final = 3
# Minimum adjacent rows required when the strong body row lies below row 0.
_ADVANCED_BODY_MIN_ROWS: Final = 3
# Reject one-piece rows in the inferred pass so prose lines end the run.
ALLOW_SINGLE_PIECE: Final = False
# Slack past the last track's right edge before treating a line as another column.
_TRACKS_RIGHT_SLACK_PT: Final = max(TABLE_TRACK_TOLERANCE_PT, 8.0)
# Maximum label length when splitting a straddling header line above the body.
_HEADER_MAX_CELL_CHARS: Final = 30


@dataclass(frozen=True, slots=True)
class HeaderMisaligned:
    """A header row above the strong row has a cell on no track (``row``)."""

    row: int


@dataclass(frozen=True, slots=True)
class _Tracks:
    """Borderless column tracks from the first-row seed or the raw fallback.

    ``ranges`` are the seed cells' extents on the normal pass and the track
    points on the inferred pass. ``body`` is the strong row's visual-row index
    (0 on the normal pass), and ``right_edge`` is the x past which a line lies
    wholly right of the tracks.
    """

    tracks: tuple[float, ...]
    ranges: tuple[tuple[float, float], ...]
    inferred: bool
    body: int
    right_edge: float


# A cell: its words in x order, start-x, and end-x (recovered cells use track extents).
_Cell = tuple[tuple["Word", ...], float, float]


def _dominant_size(row: Sequence[Word]) -> float:
    """The row's font size carried by the most characters.

    Weights font sizes by character count (ties favour the larger size) and
    falls back to the row height (at least 1 pt) when no positive font size
    is present.
    """
    weights: dict[float, int] = {}
    for word in row:
        weights[word.size] = weights.get(word.size, 0) + len(word.text)
    size = max(weights, key=lambda s: (weights[s], s))
    if size > 0:
        return size
    return max(max(w.bbox[3] for w in row) - min(w.bbox[1] for w in row), 1.0)


def split_row_cells(row: Sequence[Word]) -> tuple[tuple[Word, ...], ...]:
    """Split a visual row into cells at gaps wider than its dominant font size.

    Starts a new cell wherever the gap from the previous word's right edge
    exceeds ``TABLE_CELL_GAP_FONT_MULT`` times ``_dominant_size``. Splits fall
    strictly between words.
    """
    ordered = sorted(row, key=lambda w: (w.bbox[0], w.bbox[2], w.id))
    threshold = TABLE_CELL_GAP_FONT_MULT * _dominant_size(ordered)
    cells: list[list[Word]] = [[ordered[0]]]
    for before, word in itertools.pairwise(ordered):
        if word.bbox[0] - before.bbox[2] > threshold:
            cells.append([])
        cells[-1].append(word)
    return tuple(tuple(cell) for cell in cells)


def _gutter_starts(row: Sequence[Word]) -> set[int]:
    """Ids of the words that open a gutter piece inside their MuPDF span.

    A single MuPDF span may hold multiple cells of one font separated by narrow
    internal gutters. Splits each span whose words all lie wholly inside it at
    those internal gutters, leaving spans with cross-span words whole.
    """
    touching: dict[int, list[tuple[Word, str]]] = {}
    for word in row:
        for span_id, text, _char_ids in word.span_runs:
            touching.setdefault(span_id, []).append((word, text))
    starts: set[int] = set()
    for span_id, runs in touching.items():
        runs.sort(key=lambda run: (run[0].bbox[0], run[0].id))
        words = [word for word, _text in runs]
        x0 = min(word.bbox[0] for word in words)
        span = BandedSpan(
            text=" ".join(text for _word, text in runs),
            x=x0,
            width=max(word.bbox[2] for word in words) - x0,
            height=max(w.bbox[3] for w in words) - min(w.bbox[1] for w in words),
            font=words[0].size,
            words=tuple(
                BandedWord(
                    text=text,
                    x=word.bbox[0],
                    width=word.bbox[2] - word.bbox[0],
                    ids=(word.id,),
                )
                for word, text in runs
                if all(run[0] == span_id for run in word.span_runs)
            ),
        )
        pieces = split_span_at_gutters(span)
        if len(pieces) >= 2:
            starts.update(piece.words[0].ids[0] for piece in pieces[1:])
    return starts


def _row_pieces(row: Sequence[Word]) -> tuple[tuple[Word, ...], ...]:
    """A borderless row's pieces: its cells, split again at in-span gutters.

    Further splits ``split_row_cells`` cells before words opening an in-span
    gutter (``_gutter_starts``) so tightly spaced same-font cells still map
    individually during track assignment. Track seeding continues to use
    ``split_row_cells`` so internal gutters never invent extra columns.
    """
    starts = _gutter_starts(row)
    pieces: list[list[Word]] = []
    for cell in split_row_cells(row):
        pieces.append([cell[0]])
        for word in cell[1:]:
            if word.id in starts:
                pieces.append([])
            pieces[-1].append(word)
    return tuple(tuple(piece) for piece in pieces)


def cell_span(cell: Sequence[Word]) -> tuple[float, float]:
    return (min(w.bbox[0] for w in cell), max(w.bbox[2] for w in cell))


def _raw_item_tracks(visual_rows: Sequence[Sequence[Word]]) -> tuple[float, ...]:
    """Track centroids from piece start-x positions across adjacent rows.

    Collects cell start-x positions from rows with at least two cells over up
    to ``TABLE_RAW_TRACK_MAX_ROWS`` adjacent rows, clusters them within
    ``TABLE_TRACK_TOLERANCE_PT`` of a running mean, and prunes single-start
    clusters once any cluster reaches ``_RAW_TRACK_BODY_SUPPORT``.
    """
    starts: list[float] = []
    previous: Sequence[Word] | None = None
    for count, row in enumerate(visual_rows):
        if count >= TABLE_RAW_TRACK_MAX_ROWS or (
            previous is not None and not adjacent(previous, row)
        ):
            break
        pieces = split_row_cells(row)
        if len(pieces) >= 2:
            starts.extend(cell_span(piece)[0] for piece in pieces)
        previous = row
    clusters: list[tuple[float, int]] = []
    total = 0.0
    support = 0
    for value in sorted(starts):
        if support and abs(value - total / support) > TABLE_TRACK_TOLERANCE_PT:
            clusters.append((total / support, support))
            total, support = 0.0, 0
        total += value
        support += 1
    if support:
        clusters.append((total / support, support))
    if max((n for _, n in clusters), default=0) >= _RAW_TRACK_BODY_SUPPORT:
        clusters = [cluster for cluster in clusters if cluster[1] >= 2]
    return tuple(centroid for centroid, _ in clusters)


def _is_strong_seed(
    spans: Sequence[tuple[float, float]], tracks: Sequence[float]
) -> bool:
    """Return whether the seed row single-covers every track exactly once."""
    if len(spans) < len(tracks):
        return False
    tol = TABLE_TRACK_TOLERANCE_PT
    return all(
        sum(1 for t in tracks if x0 - tol <= t <= x1 + tol) == 1 for x0, x1 in spans
    )


def _strong_body(
    visual_rows: Sequence[Sequence[Word]], tracks: Sequence[float], two_row: bool
) -> int | None:
    """Index of the inferred tracks' body row, or None when the guards fail.

    Scans up to ``TABLE_RAW_TRACK_MAX_ROWS`` adjacent rows for the first strong
    row populating at least ``TABLE_MIN_COLUMNS`` tracks. When seeded below row
    0, requires ``_ADVANCED_BODY_MIN_ROWS`` adjacent rows unless ``two_row`` is
    enabled, preventing a header band from anchoring a two-row pseudo-table.
    """
    tol = TABLE_TRACK_TOLERANCE_PT
    for index, row in enumerate(visual_rows[:TABLE_RAW_TRACK_MAX_ROWS]):
        if index and not adjacent(visual_rows[index - 1], row):
            return None
        spans = tuple(cell_span(piece) for piece in split_row_cells(row))
        if not _is_strong_seed(spans, tracks):
            continue
        populated = {
            i
            for x0, x1 in spans
            for i, t in enumerate(tracks)
            if x0 - tol <= t <= x1 + tol
        }
        if len(populated) < TABLE_MIN_COLUMNS:
            return None
        if index and not two_row:
            body = 1
            for above, below in itertools.pairwise(visual_rows[index:]):
                if not adjacent(above, below):
                    break
                body += 1
            if body < _ADVANCED_BODY_MIN_ROWS:
                return None
        return index
    return None


def _inferred_seed(
    visual_rows: Sequence[Sequence[Word]], two_row: bool
) -> _Tracks | None:
    """The inferred pass's tracks seeded at the first row (see `seed_tracks`)."""
    seed = split_row_cells(visual_rows[0])
    tracks = _raw_item_tracks(visual_rows)
    font = _dominant_size(visual_rows[0])
    floor = max(font * TABLE_MIN_TRACK_GAP_FONT_MULT, TABLE_MIN_TRACK_GAP_FLOOR_PT)
    body = (
        _strong_body(visual_rows, tracks, two_row)
        if len(tracks) >= TABLE_MIN_COLUMNS
        and len(tracks) > len(seed)
        and min(b - a for a, b in itertools.pairwise(tracks)) >= floor
        else None
    )
    if body is None:
        return None
    ranges = tuple((t, t) for t in tracks)
    edge = tracks[-1] + _TRACKS_RIGHT_SLACK_PT
    return _Tracks(tracks, ranges, True, body, edge)


def _absorbed_lead(visual_rows: Sequence[Sequence[Word]], two_row: bool) -> int:
    """Return the body-row index when leading rows are absorbed as a header.

    When ``track_runs.table_runs`` seeds below row 0 and absorbs every row
    above it, the run's body row becomes the seed so an absorbed multi-cell
    header does not hijack track seeding. Returns 0 otherwise or when
    ``two_row`` is enabled.
    """
    if (
        two_row
        or len(visual_rows) < 2
        or len(split_row_cells(visual_rows[0])) < TABLE_MIN_COLUMNS
    ):
        return 0
    runs = table_runs(visual_rows)
    if not runs or runs[0].start != 0:
        return 0
    return runs[0].body


def seed_tracks(
    visual_rows: Sequence[Sequence[Word]], inferred: bool, two_row: bool
) -> _Tracks | None:
    """Borderless tracks and ranges, inferred pass first, then the normal pass.

    With ``inferred`` enabled, clusters piece start-x positions across adjacent
    rows (requiring at least ``TABLE_MIN_COLUMNS`` separated tracks, more than
    the seed row's own cells, and a strong body row). If that fails and
    ``two_row`` is false, falls back to the normal pass, seeding tracks from
    the first row's cells when it has at least ``TABLE_MIN_COLUMNS`` cells.
    """
    seed = split_row_cells(visual_rows[0])
    if inferred:
        found = _inferred_seed(visual_rows, two_row)
        if found is not None:
            return found
        lead = _absorbed_lead(visual_rows, two_row)
        found = seed_tracks(visual_rows[lead:], True, False) if lead else None
        if found is not None:
            return dataclasses.replace(found, body=found.body + lead)
    if two_row or len(seed) < TABLE_MIN_COLUMNS:
        return None
    spans = tuple(cell_span(cell) for cell in seed)
    edge = max(max(x0, x1) for x0, x1 in spans) + _TRACKS_RIGHT_SLACK_PT
    return _Tracks(tuple(start for start, _ in spans), spans, False, 0, edge)


def match_track(
    x0: float, x1: float, ranges: Sequence[tuple[float, float]]
) -> int | None:
    """Match a cell span to a track: centre, then start-x, then end-x.

    Ties resolve to the nearest range midpoint or edge.
    """
    tol = TABLE_TRACK_TOLERANCE_PT
    centre = (x0 + x1) / 2
    best: int | None = None
    best_key = math.inf
    for i, (start, end) in enumerate(ranges):
        if start - tol <= centre <= end + tol:
            key = abs(centre - (start + end) / 2)
            if key < best_key:
                best, best_key = i, key
    if best is not None:
        return best
    for i, (start, _end) in enumerate(ranges):
        key = abs(x0 - start)
        if key <= tol and key < best_key:
            best, best_key = i, key
    if best is not None:
        return best
    for i, (_start, end) in enumerate(ranges):
        key = abs(x1 - end)
        if key <= tol and key < best_key:
            best, best_key = i, key
    return best


def _aligns(cell: _Cell, track_range: tuple[float, float]) -> bool:
    """Return whether a cell's centre lies in ``track`` or an edge matches."""
    start, end = track_range
    tol = TABLE_TRACK_TOLERANCE_PT
    centre = (cell[1] + cell[2]) / 2
    return (
        start - tol <= centre <= end + tol
        or abs(cell[1] - start) <= tol
        or abs(cell[2] - end) <= tol
    )


def _split_words_at_anchors(
    words: Sequence[Word], anchors: Sequence[float]
) -> list[tuple[Word, ...]] | None:
    """Split ``words`` at inter-word boundaries nearest each x anchor.

    Each anchor takes the unused inter-word boundary whose following word
    starts nearest it; a miss past `TABLE_TRACK_TOLERANCE_PT` fails.
    """
    if not anchors or len(words) < len(anchors) + 1:
        return None
    cuts: list[int] = []
    for target in anchors:
        free = [(abs(words[k].bbox[0] - target), k) for k in range(1, len(words))]
        candidates = [item for item in free if item[1] not in cuts]
        if not candidates:
            return None
        distance, cut = min(candidates)
        if distance > TABLE_TRACK_TOLERANCE_PT:
            return None
        cuts.append(cut)
    bounds = [0, *sorted(cuts), len(words)]
    return [tuple(words[a:b]) for a, b in itertools.pairwise(bounds)]


def _split_text_at_anchors(
    words: Sequence[Word], x0: float, width: float, anchors: Sequence[float]
) -> list[tuple[Word, ...]] | None:
    """Split ``words`` at interpolated whitespace nearest each x anchor.

    Interpolates character x positions across the single-space-joined text so
    every cut lands on a word boundary and keeps words whole.
    """
    if not words or not anchors:
        return None
    n = sum(len(word.text) for word in words) + len(words) - 1
    spaces: list[tuple[int, int]] = []
    position = -1
    for k, word in enumerate(words[:-1], start=1):
        position += len(word.text) + 1
        spaces.append((position, k))
    w = max(width, 1.0)
    cuts: list[int] = []
    for target in anchors:
        best: tuple[int, float] | None = None
        for char, k in spaces:
            if k in cuts:
                continue
            d = abs(x0 + char / n * w - target)
            if best is None or d < best[1]:
                best = (k, d)
        if best is None:
            return None
        cuts.append(best[0])
    bounds = [0, *sorted(cuts), len(words)]
    return [tuple(words[a:b]) for a, b in itertools.pairwise(bounds)]


def _recover_merged(
    cells: Sequence[_Cell], tracks: Sequence[float]
) -> list[_Cell] | None:
    """Split cells straddling multiple tracks until there is one per track.

    While the row has fewer cells than tracks, the cell containing the most
    tracks (at least two, within `TABLE_TRACK_TOLERANCE_PT`) splits at each
    contained track after its first. The pieces take synthesized extents at
    their tracks. Recovery fails unless the row ends with one cell per track.
    """
    tol = TABLE_TRACK_TOLERANCE_PT
    target = len(tracks)
    if len(cells) >= target:
        return None
    patched = list(cells)
    while len(patched) < target:
        best: int | None = None
        contained: list[float] = []
        for i, (_words, x0, x1) in enumerate(patched):
            inside = [t for t in tracks if x0 - tol <= t <= x1 + tol]
            if len(inside) > max(1, len(contained)):
                best, contained = i, inside
        if best is None:
            return None
        words, x0, x1 = patched[best]
        pieces = _split_text_at_anchors(words, x0, x1 - x0, contained[1:])
        if pieces is None:
            return None
        recovered: list[_Cell] = []
        for p, piece in enumerate(pieces):
            start = x0 if p == 0 else contained[p]
            end = max(contained[p + 1] - 1.0, start) if p + 1 < len(contained) else x1
            recovered.append((piece, start, end))
        patched[best : best + 1] = recovered
    return patched if len(patched) == target else None


def _pieces_to_tracks(
    cells: Sequence[_Cell], tracks: Sequence[float]
) -> list[tuple[int, tuple[Word, ...]]] | None:
    """Assign an inferred-pass row's pieces to column tracks, or return None.

    Requires at least two pieces unless ``ALLOW_SINGLE_PIECE`` is set. Each
    piece covers the tracks within ``TABLE_TRACK_TOLERANCE_PT``; multi-track
    pieces must start at their first covered track and split at word starts or
    interpolated whitespace.
    """
    if len(cells) < 2 and not (ALLOW_SINGLE_PIECE and len(cells) == 1):
        return None
    tol = TABLE_TRACK_TOLERANCE_PT
    placed: list[tuple[int, tuple[Word, ...]]] = []
    for words, x0, x1 in cells:
        covered = [i for i, t in enumerate(tracks) if x0 - tol <= t <= x1 + tol]
        if not covered or (len(covered) > 1 and abs(x0 - tracks[covered[0]]) > tol):
            return None
        if len(covered) == 1:
            placed.append((covered[0], words))
            continue
        anchors = [tracks[i] for i in covered[1:]]
        pieces = _split_words_at_anchors(words, anchors) or _split_text_at_anchors(
            words, x0, x1 - x0, anchors
        )
        if pieces is None:
            return None
        placed.extend(zip(covered, pieces, strict=True))
    return placed


def _normal_row(
    cells: Sequence[_Cell], seed: _Tracks
) -> list[tuple[int, tuple[Word, ...]]] | AbstentionReason:
    """Assign one normal-pass row's cells to the seed's tracks.

    Attempts merged-cell recovery when a row has at least ``TABLE_MIN_COLUMNS``
    cells but fewer than the tracks. Partial rows match by track; wider rows
    with out-of-track bleed abstain as ``split_word`` (since owned words cannot
    be dropped); unaligned rows end the run as ``row_overlap``.
    """
    count = len(seed.tracks)
    if TABLE_MIN_COLUMNS <= len(cells) < count:
        cells = _recover_merged(cells, seed.tracks) or cells
    mapping = [match_track(x0, x1, seed.ranges) for _, x0, x1 in cells]
    if len(cells) > count:
        first = seed.ranges[0][0]
        outside = all(
            x1 < first or x0 > seed.right_edge
            for (_, x0, x1), track in zip(cells, mapping, strict=True)
            if track is None
        )
        kept = sum(track is not None for track in mapping)
        return "split_word" if kept == count and outside else "row_overlap"
    if len(cells) < count:
        placed = [
            (track, cell[0])
            for track, cell in zip(mapping, cells, strict=True)
            if track is not None
        ]
        return placed if len(placed) == len(cells) else "row_overlap"
    misaligned = sum(
        not _aligns(cell, track_range)
        for cell, track_range in zip(cells, seed.ranges, strict=True)
    )
    if misaligned > 1:
        return "row_overlap"
    return [(i, cell[0]) for i, cell in enumerate(cells)]


def _recovered_header(cells: list[_Cell], tracks: Sequence[float]) -> list[_Cell]:
    """The row directly above the strong row with straddling cells split.

    Splits straddling cells at the tracks via ``_recover_merged`` and keeps the
    result only when every recovered label is at most ``_HEADER_MAX_CELL_CHARS``
    characters.
    """
    if len(cells) >= len(tracks):
        return cells
    recovered = _recover_merged(cells, tracks)
    if recovered is not None and all(
        sum(len(w.text) for w in words) + len(words) - 1 <= _HEADER_MAX_CELL_CHARS
        for words, _x0, _x1 in recovered
    ):
        return recovered
    return cells


def _place_row(
    index: int,
    cells: list[_Cell],
    visual_rows: Sequence[Sequence[Word]],
    seed: _Tracks,
) -> list[tuple[int, tuple[Word, ...]]] | AbstentionReason | HeaderMisaligned:
    """One row's cells on the seed's tracks, by the row's place in the run.

    A header row (above the body row) maps each cell to its matched track,
    or to its nearest column when the header walk keeps it
    (`track_runs.header_start`, `track_runs.nearest_column`); an unmatched
    cell leaves the row unconsumed (`HeaderMisaligned`). A body row takes
    `_pieces_to_tracks` on the inferred pass (`row_overlap` when it cannot be
    assigned) and `_normal_row` on the normal pass.
    """
    if index < seed.body:
        if index == seed.body - 1:
            cells = _recovered_header(cells, seed.tracks)
        mapping = [match_track(x0, x1, seed.ranges) for _, x0, x1 in cells]
        if (
            None in mapping
            and header_start(visual_rows, seed.body, seed.ranges) <= index
        ):
            # Place cells via nearest column when the header walk admitted this row.
            mapping = [nearest_column(x0, seed.tracks) for _, x0, _x1 in cells]
        if None in mapping:
            return HeaderMisaligned(index)
        return [
            (track, cell[0])
            for track, cell in zip(mapping, cells, strict=True)
            if track is not None
        ]
    if seed.inferred:
        placed = _pieces_to_tracks(cells, seed.tracks)
        return "row_overlap" if placed is None else placed
    return _normal_row(cells, seed)


def assign_tracks(
    visual_rows: Sequence[Sequence[Word]], seed: _Tracks
) -> tuple[dict[int, int], set[int]] | AbstentionReason | HeaderMisaligned:
    """Each word's track, and the words of rows that must wrap or end the run.

    Maps each row's words to column tracks using in-span gutter pieces first
    (falling back to ``split_row_cells`` if pieces cannot be placed). Header
    rows above the body match tracks or use nearest-column placement when
    admitted by ``track_runs.header_start``, raising ``HeaderMisaligned`` on
    unmatched cells. Body rows use ``_pieces_to_tracks`` (inferred pass) or
    ``_normal_row`` (normal pass); lines wholly right of the tracks abstain as
    ``split_word``, and single-cell multi-track rows in the normal pass are
    only admitted as wrapped continuations.
    """
    tol = TABLE_TRACK_TOLERANCE_PT
    col_of: dict[int, int] = {}
    wrap_only: set[int] = set()
    for index, row in enumerate(visual_rows):
        if index > seed.body and min(w.bbox[0] for w in row) > seed.right_edge:
            return "split_word"
        pieces = _row_pieces(row)
        plain = split_row_cells(row)
        attempts = [pieces] if pieces == plain else [pieces, plain]
        for attempt, row_cells in enumerate(attempts):
            cells = [(cell, *cell_span(cell)) for cell in row_cells]
            placed = _place_row(index, cells, visual_rows, seed)
            if attempt + 1 == len(attempts):
                break
            if not (
                isinstance(placed, (str, HeaderMisaligned))
                or len(cells) > len(seed.tracks)
            ):
                break
        if isinstance(placed, (str, HeaderMisaligned)):
            return placed
        for track, words in placed:
            for word in words:
                col_of[word.id] = track
        if (
            not seed.inferred
            and len(cells) == 1
            and sum(cells[0][1] - tol <= t <= cells[0][2] + tol for t in seed.tracks)
            >= 2
        ):
            wrap_only.update(word.id for word in row)
    return col_of, wrap_only


def track_column(word: Word, col_of: Mapping[int, int]) -> int | None:
    """The word's assigned track (`assign_tracks`)."""
    return col_of[word.id]


def column_spans(
    words: Sequence[Word],
    col_of: Mapping[int, int],
    ranges: Sequence[tuple[float, float]],
    left: float,
    right: float,
) -> list[tuple[float, float]]:
    """Horizontal cell extents for borderless track columns.

    Tiles ``left`` to ``right`` midway between adjacent columns' word extents,
    widening each column to hold its own words and falling back to its track
    range when empty.
    """
    lefts = [
        min((w.bbox[0] for w in words if col_of[w.id] == k), default=start)
        for k, (start, _end) in enumerate(ranges)
    ]
    rights = [
        max((w.bbox[2] for w in words if col_of[w.id] == k), default=end)
        for k, (_start, end) in enumerate(ranges)
    ]
    edges = [
        left,
        *((rights[k] + lefts[k + 1]) / 2 for k in range(len(ranges) - 1)),
        right,
    ]
    return [
        (min(edges[k], lefts[k]), max(edges[k + 1], rights[k]))
        for k in range(len(ranges))
    ]


def adjacent(above: Sequence[Word], row: Sequence[Word]) -> bool:
    """Whether two visual rows are close enough to belong to one table run.

    Allows vertical gaps in ``[-1.0, +2.5]`` line heights (up to one line
    height of overlap); vertical distance, not overlap, ends the run.
    """
    return extents_adjacent(
        (min(word.bbox[1] for word in above), max(word.bbox[3] for word in above)),
        (min(word.bbox[1] for word in row), max(word.bbox[3] for word in row)),
    )


def extents_adjacent(above: tuple[float, float], below: tuple[float, float]) -> bool:
    """Return whether two ``(top, bottom)`` row extents are adjacent."""
    line_height = max(above[1] - above[0], below[1] - below[0], 1.0)
    gap = below[0] - above[1]
    return -1.0 * line_height <= gap <= 2.5 * line_height
