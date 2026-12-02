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

Track seeding from the first rows and per-row track assignment are ported
from liteparse's normal and inferred passes. The module also holds the column
extents the assigned tracks give a grid (`column_spans`, `track_column`) and the
row-adjacency window (`adjacent`, `extents_adjacent`) that grid construction
shares.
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

# Track match tolerance: a cell's centre, else its start-x, else its end-x
# within this distance of a track matches it (table-structure.md S2.1;
# liteparse 9f17a9d tables.rs L510-L565, alignment L510-L527).
TABLE_TRACK_TOLERANCE_PT: Final = 6.0
# Cell gap: a gap wider than this multiple of the line's dominant font size
# is a cell boundary (table-structure.md S2.1; LP L13-L15, L346-L347).
TABLE_CELL_GAP_FONT_MULT: Final = 1.0
# Normal-pass column floor (prose-rejection.md S3.1; LP L7-L11, L1245-L1248).
# Borderless regions need three columns; the ruled path keeps two.
TABLE_MIN_COLUMNS: Final = 3
# Track-gap floor: visible gutters, not inter-word positions
# (prose-rejection.md S3.1; LP L25-L28, L1049-L1057).
TABLE_MIN_TRACK_GAP_FONT_MULT: Final = 1.5
TABLE_MIN_TRACK_GAP_FLOOR_PT: Final = 12.0
# Raw-item fallback: piece start-x clustering across at most this many
# adjacent rows (table-structure.md S2.1; LP L573-L640).
TABLE_RAW_TRACK_MAX_ROWS: Final = 12
# A cluster with this many starts is a body column; once one exists, the
# single-start phantom clusters are pruned (LP L634-L644).
_RAW_TRACK_BODY_SUPPORT: Final = 3
# A body seeded below the first row by the strong-row scan needs this many
# rows (table-structure.md S2.1; LP L1182-L1191).
_ADVANCED_BODY_MIN_ROWS: Final = 3
# A one-piece row is not an inferred-pass table row; it ends the run
# (`allow_single_piece` off; table-structure.md S2.1; LP L664-L677).
ALLOW_SINGLE_PIECE: Final = False
# A line starting this far right of the tracks' right edge belongs to another
# page column (LP L1060, L1257-L1277: `TABLE_TRACK_TOLERANCE_PT.max(8.0)`).
_TRACKS_RIGHT_SLACK_PT: Final = max(TABLE_TRACK_TOLERANCE_PT, 8.0)
# A header line directly above an inferred body may split at the tracks it
# straddles only into labels of at most this many characters: header labels
# are terse, shredded prose is not (LP `HEADER_MAX_CELL_CHARS`, L1488-L1508).
_HEADER_MAX_CELL_CHARS: Final = 30


@dataclass(frozen=True, slots=True)
class HeaderMisaligned:
    """A header row above the strong row has a cell on no track (``row``)."""

    row: int


@dataclass(frozen=True, slots=True)
class _Tracks:
    """Borderless column tracks from the first-row seed or the raw fallback.

    ``ranges`` are the seed cells' extents on the normal pass and the track
    points on the inferred pass (LP L1253-L1255, L1058-L1059). ``body`` is
    the strong row's visual-row index (0 on the normal pass), and
    ``right_edge`` the x past which a line lies wholly right of the tracks
    (LP L1060, L1262-L1266).
    """

    tracks: tuple[float, ...]
    ranges: tuple[tuple[float, float], ...]
    inferred: bool
    body: int
    right_edge: float


# A cell: its words in x order, then its start-x and end-x. Recovered cells
# take synthesized extents at their tracks (LP L432-L451).
_Cell = tuple[tuple["Word", ...], float, float]


def _dominant_size(row: Sequence[Word]) -> float:
    """The row's font size carried by the most characters.

    Liteparse reads its projected line's ``dominant_font_size``, falling back
    to the line height (at least 1 pt) when that is not positive (LP L331-L335,
    L1043-L1048). Its projection is not in the pinned file, so the character
    weighting is [INFERENCE]; ties take the larger size.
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

    Ports liteparse's `split_cells` (table-structure.md S2.1; LP L13-L15,
    L316-L382): a cell breaks where the gap from the previous item's right
    edge exceeds `TABLE_CELL_GAP_FONT_MULT` times the line's dominant font
    size (`_dominant_size`). LP's items are PDFium text runs; ours are words,
    so a split falls between words, never mid-word.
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

    Liteparse splits each PDFium run at its internal gutters before it reads
    the run's column evidence (`banded_tables.split_span_at_gutters`, ported
    whole with its guards; LP L100-L207). The nearest run in our model is the
    MuPDF span (`Word.span_runs`), which can hold several text operators, and
    so several cells, of one font. A span's words are those wholly inside it;
    its text is the run text of every word touching it, so a word that
    crosses into another span fails the verified-words guard and the span
    stays whole. A word without recorded runs is in no span.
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

    Each `split_row_cells` cell breaks once more before every word that opens
    a gutter piece of its MuPDF span (`_gutter_starts`), so a span holding
    several cells behind gutters narrower than the cell gap still gives one
    piece per cell. Pieces only split cells; they never join them. Only track
    assignment (`assign_tracks`) reads them: track seeding keeps
    `split_row_cells`, so the pieces place cells on tracks the rows already
    witness and never add a column (a departure from liteparse, whose raw
    track pass also reads gutter pieces; the source-built control is a
    numbered contents list whose number-to-title gutter would otherwise seed
    a third column). Ruled grids keep `split_row_cells`: a drawn cell is its
    own boundary.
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

    Ports liteparse's `infer_tracks_from_raw_items` whole (table-structure.md
    S2.1; LP L573-L640). It collects the start-x of every piece, not every
    word, from up to `TABLE_RAW_TRACK_MAX_ROWS` adjacent rows. Rows with fewer
    than two pieces carry no column evidence and are skipped. Sorted starts
    join a cluster within `TABLE_TRACK_TOLERANCE_PT` of its running mean.
    When some cluster has the body support `_RAW_TRACK_BODY_SUPPORT`, the
    single-item phantom clusters are pruned. LP's pieces are PDFium text
    runs split at their internal gutters (L137-L247). Our model has no
    text-object boundaries: MuPDF spans (`Word.span_runs`) break only where
    the font changes, so a same-font run of tight-kerned values stays one
    span. A piece is therefore a `split_row_cells` cell. The centroids ascend.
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
    """Whether the seed row single-covers every track exactly once.

    (prose-rejection.md S3.1; LP L1079-L1095.)
    """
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

    Ports liteparse's strong-row scan in the inferred-track pass whole, with
    its guards (table-structure.md S2.1; LP L1065-L1116, L1182-L1191). The
    scan walks forward up to `TABLE_RAW_TRACK_MAX_ROWS` adjacent rows for the
    first strong row (`_is_strong_seed`), since a stacked or partial header
    may lead the table. With none in the window the pass bails. The strong
    row must populate at least `TABLE_MIN_COLUMNS` tracks. A body seeded
    below the first row needs `_ADVANCED_BODY_MIN_ROWS` adjacent rows, so a
    strong row inside a header band cannot anchor a two-row pseudo-table;
    the two-row last-resort pass lifts that floor (``two_row``, L1162).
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
    """Rows above the seed that liteparse's scan absorbs as a header.

    Liteparse's scan tries each line as a seed, inferred pass then normal
    pass, and only a run of two or more rows stands (LP L1786-L1806,
    L1452-L1455); a run seeded below the first line absorbs the lines above
    it by its header walk. When the scan (`track_runs.table_runs`) seeds the
    region's first run below the first row and absorbs every row above it,
    those rows lead the table and the run's body row is the seed. This
    applies only where the normal pass would otherwise seed its tracks from
    that absorbed first row (one of `TABLE_MIN_COLUMNS` or more cells); a
    region whose first row cannot seed keeps its result. Zero otherwise, and
    on the two-row pass, which runs the inferred pass alone.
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

    Liteparse tries its inferred pass before its normal pass at each line
    (LP L1786-L1795). With ``inferred`` set, the raw fallback clusters piece
    start-x positions across adjacent rows (`_raw_item_tracks`; LP
    L583-L646), so a header row with a blank corner cell still witnesses the
    body's tracks; its ranges are the track points (L1058-L1059). It needs at
    least `TABLE_MIN_COLUMNS` tracks, more tracks than the seed row has cells
    (L1028-L1038), adjacent tracks at least the track-gap floor apart
    (L1039-L1057; the floor reads the seed line's dominant font size,
    `_dominant_size` of the first row) and a strong body row
    (`_strong_body`). The two-row last-resort pass (``two_row``, LP
    L1831-L1895) runs the inferred pass alone, so it returns None when one
    of these fails. When any of these fails, or ``inferred`` is
    off, the normal pass seeds tracks from the first row's cell start-x
    positions, with the seed cells' spans as ranges (table-structure.md S2.1;
    LP L1245-L1259). Its only gate is the seed's `TABLE_MIN_COLUMNS` cells
    (L1246-L1249): the strong-row test and the track-gap floor belong to the
    inferred pass alone.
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

    (table-structure.md S2.1; LP L529-L565; alignment L510-L527.) Ties take
    the nearest range midpoint / edge.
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
    """LP `cell_aligns_track` (L510-L524): centre in range, or an edge matches."""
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
    """LP `split_words_at_x_anchors` (L806-L838) on real word boxes.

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
    """LP `split_text_at_x_anchors` (L840-L877) on the words' joined text.

    LP interpolates each whitespace character's x from its index in the
    run's text. The text here is the words joined by single spaces, so each
    whitespace character is a boundary between two words, and the split
    keeps words whole.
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
    """LP `recover_merged_cell` (L392-L462): split cells straddling tracks.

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
    """LP `cells_from_pieces` (L670-L753): an inferred-pass row's cells.

    A row needs two pieces (`ALLOW_SINGLE_PIECE` off). Each piece covers the
    tracks within `TABLE_TRACK_TOLERANCE_PT` of its extent. A piece covering
    none is unassignable. A piece covering several must start at the first
    of them, and splits at the others: at word starts first, else at
    interpolated whitespace. None means the row is unassignable.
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
    """One normal-pass row's cells on the seed's tracks (LP L1281-L1407).

    A row with at least `TABLE_MIN_COLUMNS` cells but fewer than the tracks
    first tries merged-run recovery (L1282-L1291). A partial row's cells go
    to their matched tracks (`match_track`); one with an unmatched cell
    ends the run (L1312-L1316, L1391-L1393). A wider row whose extra cells
    all lie outside the tracks would drop them as foreign page-column bleed
    (L1366-L1390); a region-local table cannot drop owned words, so those
    are unconsumed (`split_word`). Any other wider row ends the run. A full
    row's cells go to the tracks by position, with at most one cell out of
    alignment (L1394-L1406). A run end abstains as `row_overlap`, like an
    adjacency break.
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

    As in liteparse's absorption (L1486-L1509), a row with fewer cells than
    tracks first splits its straddling cells at the tracks (`_recover_merged`),
    kept when every label has at most `_HEADER_MAX_CELL_CHARS` characters.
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
            # The header walk kept this row by pdf-inspector's nearest
            # column (`track_runs.nearest_column`); its cells go there.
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

    A line wholly right of the tracks after the body row is another page
    column, which liteparse steps over (LP L1123-L1127, L1270-L1277); a
    region-local table cannot leave it out, so it is unconsumed
    (`split_word`). Rows above the body row (the inferred pass's strong row,
    or a seed below absorbed header rows) stay grid rows; each of their
    cells goes to its matched track, as liteparse's absorption maps them
    (L1554-L1588). When a cell is unmatched but the header walk keeps the
    row by pdf-inspector's nearest column (`track_runs.header_start`), every
    cell goes to its `nearest_column`; otherwise the row is unconsumed
    (`HeaderMisaligned`, which the caller may resolve by a header stop). As in
    that absorption (L1488-L1508), the row directly above the strong row, with
    fewer cells than tracks, first splits its straddling cells at the tracks
    (`_recover_merged`), kept when every label has at most
    `_HEADER_MAX_CELL_CHARS` characters. Body rows take `_pieces_to_tracks` on
    the inferred pass, where an unassignable row ends the run (L1131-L1143;
    `row_overlap`), and `_normal_row` on the normal pass. On the normal
    pass a one-cell row covering two or more tracks (LP L701-L706) can only
    wrap: liteparse ends the run at any one-cell line past wrap pitch
    (L1349-L1393), and the frozen control
    `test_sparse_borderless_table_of_single_span_rows_yields_a_grid` keeps
    only a one-column cell as its own row. Every row's cells are its gutter
    pieces (`_row_pieces`), so a span holding several cells places one piece
    per track. A row whose pieces cannot be placed, or outnumber the tracks,
    is placed again with plain `split_row_cells` cells, as before the pieces
    existed: pieces only re-place cells onto tracks the rows witness.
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

    Output geometry only: liteparse locates a cell by its own extent. The
    columns tile from ``left`` to ``right``, cut midway between one column's
    rightmost word and the next column's leftmost, and each still widens to
    hold its own words. A column with no words uses its track range.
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

    Gap in [-1.0, +2.5] line heights; overlap to one line height is allowed
    (table-rows.md S1; LP L466-L477). Distance, not overlap, ends the run.
    """
    return extents_adjacent(
        (min(word.bbox[1] for word in above), max(word.bbox[3] for word in above)),
        (min(word.bbox[1] for word in row), max(word.bbox[3] for word in row)),
    )


def extents_adjacent(above: tuple[float, float], below: tuple[float, float]) -> bool:
    """LP `table_rows_adjacent` (L466-L477) on two (top, bottom) extents."""
    line_height = max(above[1] - above[0], below[1] - below[0], 1.0)
    gap = below[0] - above[1]
    return -1.0 * line_height <= gap <= 2.5 * line_height
