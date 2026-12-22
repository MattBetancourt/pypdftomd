"""Pure two-column banded table detection engine.

Implements gutter splitting, track inference, and cell assignment for
worksheets and banded tables inside a band the caller bounds with horizontal
rules.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BandedLine",
    "BandedPiece",
    "BandedSpan",
    "BandedTableCandidate",
    "BandedWord",
    "cells_from_pieces",
    "detect_banded_table",
    "infer_tracks",
    "line_pieces",
    "spacing_cv",
    "split_cells",
    "split_span_at_gutters",
]


def f(value: float) -> float:
    """Round scalar arithmetic back to Rust f32 precision."""
    return struct.unpack("f", struct.pack("f", value))[0]


def collapse(value: str) -> str:
    """Collapse consecutive whitespace characters to a single space."""
    return " ".join(value.split())


@dataclass(frozen=True, slots=True)
class BandedWord:
    """One word positioned on a line for banded table detection."""

    text: str
    x: float
    width: float
    ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class BandedSpan:
    """One structured text span with associated words."""

    text: str
    x: float
    width: float
    height: float
    font: float
    bold: bool = False
    words: tuple[BandedWord, ...] = ()
    source_id: int = 0


@dataclass(frozen=True, slots=True)
class BandedPiece:
    """One contiguous piece of text formed by gutter splitting."""

    x: float
    end_x: float
    text: str
    bold: bool = False
    words: tuple[BandedWord, ...] = ()


@dataclass(frozen=True, slots=True)
class BandedLine:
    """One text line considered for banded table detection."""

    x: float
    y: float
    height: float
    font: float
    spans: tuple[BandedSpan, ...]
    source_id: int = 0


@dataclass(frozen=True, slots=True)
class BandedTableCandidate:
    """A detected two-column banded table candidate."""

    header: list[str] | None
    rows: list[list[str]]
    bbox: tuple[float, float, float, float]
    tracks: list[float]
    spacing_cv: float
    start_line_idx: int
    end_line_idx: int
    consumed_line_ids: list[int]


def verified_words(span: BandedSpan) -> list[BandedWord]:
    """Extract and verify normalized words within span horizontal bounds."""
    x1 = f(span.x + max(span.width, 0.0))
    words = [
        w
        for w in span.words
        if w.text.strip() and w.x >= f(span.x - 1.0) and w.x <= f(x1 + 1.0)
    ]
    if not words or collapse(" ".join(w.text.strip() for w in words)) != collapse(
        span.text.strip()
    ):
        return []
    return words


def split_span_at_gutters(span: BandedSpan) -> list[BandedPiece]:
    """Split a span into pieces at internal whitespace gutters."""
    words = verified_words(span)
    whole = [
        BandedPiece(
            span.x,
            f(span.x + max(span.width, 0.0)),
            collapse(span.text.strip()),
            span.bold,
            tuple(words),
        )
    ]
    if len(words) < 3:
        return whole
    gaps = [f(b.x - f(a.x + max(a.width, 0.0))) for a, b in zip(words, words[1:])]
    ordered = sorted(gaps)
    lo_floor = f(max(span.font, 1.0) * f(0.2))
    best = f(2.5)
    threshold: float | None = None
    for lo, hi in zip(ordered, ordered[1:]):
        if hi < 3.0:
            continue
        ratio = f(hi / max(lo, lo_floor))
        if ratio >= best:
            best, threshold = ratio, hi
    if threshold is None:
        return whole
    groups: list[list[BandedWord]] = [[words[0]]]
    for gap, word in zip(gaps, words[1:]):
        if gap >= threshold:
            groups.append([])
        groups[-1].append(word)
    pieces = [
        BandedPiece(
            group[0].x,
            f(group[-1].x + max(group[-1].width, 0.0)),
            collapse(" ".join(w.text.strip() for w in group)),
            span.bold,
            tuple(group),
        )
        for group in groups
    ]
    pieces = [piece for piece in pieces if piece.text]
    return pieces if len(pieces) >= 2 else whole


def line_pieces(line: BandedLine) -> list[BandedPiece]:
    """Split all non-empty spans in a line into sorted pieces."""
    return sorted(
        [p for s in line.spans if s.text.strip() for p in split_span_at_gutters(s)],
        key=lambda piece: piece.x,
    )


def split_cells(line: BandedLine) -> list[BandedPiece]:
    """Bucket non-empty spans into pieces based on font-relative span gaps."""
    spans = sorted([s for s in line.spans if s.text.strip()], key=lambda s: s.x)
    if not spans:
        return []
    threshold = line.font if line.font > 0.0 else max(line.height, 1.0)
    groups: list[list[BandedSpan]] = [[spans[0]]]
    previous = f(spans[0].x + max(spans[0].width, 0.0))
    for span in spans[1:]:
        if f(span.x - previous) > threshold:
            groups.append([])
        groups[-1].append(span)
        previous = f(span.x + max(span.width, 0.0))
    return [
        BandedPiece(
            group[0].x,
            f(group[-1].x + max(group[-1].width, 0.0)),
            collapse(" ".join(s.text for s in group)),
            sum(len(s.text) for s in group if s.bold) * 2
            > sum(len(s.text) for s in group),
            (),
        )
        for group in groups
    ]


def adjacent(previous: BandedLine, current: BandedLine) -> bool:
    """Check if two consecutive lines are vertically adjacent."""
    gap = f(current.y - f(previous.y + previous.height))
    height = max(previous.height, current.height, 1.0)
    return gap >= -height and gap <= f(height * f(2.5))


def infer_tracks(
    lines: list[BandedLine], pieces: list[list[BandedPiece]], start: int = 0
) -> list[float]:
    """Infer column x coordinates using centroid clustering across adjacent lines."""
    xs = [p.x for p in pieces[start]] if len(pieces[start]) >= 2 else []
    j, used = start + 1, 1
    while j < len(lines) and used < 12:
        if not adjacent(lines[j - 1], lines[j]):
            break
        if len(pieces[j]) >= 2:
            xs.extend(p.x for p in pieces[j])
        j, used = j + 1, used + 1
    clusters: list[tuple[float, int]] = []
    total, count, anchor = 0.0, 0, -math.inf
    for x in sorted(xs):
        if count == 0 or abs(f(x - anchor)) <= 6.0:
            total, count = f(total + x), count + 1
            anchor = f(total / f(float(count)))
        else:
            clusters.append((f(total / f(float(count))), count))
            total, count, anchor = x, 1, x
    if count:
        clusters.append((f(total / f(float(count))), count))
    if max((count for _, count in clusters), default=0) >= 3:
        clusters = [cluster for cluster in clusters if cluster[1] >= 2]
    return [x for x, _ in clusters]


def split_words(
    words: tuple[BandedWord, ...] | list[BandedWord], anchors: list[float]
) -> list[str] | None:
    """Split words across anchors within a 6-point tolerance."""
    if not anchors or len(words) < len(anchors) + 1:
        return None
    cuts: list[int] = []
    for target in anchors:
        choices = [
            (abs(f(words[k].x - target)), k)
            for k in range(1, len(words))
            if k not in cuts
        ]
        if not choices:
            return None
        distance, k = min(choices)
        if distance > 6.0:
            return None
        cuts.append(k)
    boundaries = [0, *sorted(cuts), len(words)]
    return [
        collapse(" ".join(w.text.strip() for w in words[a:b]))
        for a, b in zip(boundaries, boundaries[1:])
    ]


def split_text(
    text: str, x0: float, width: float, anchors: list[float]
) -> list[str] | None:
    """Fallback text splitting using character-index interpolation."""
    if not text or not anchors:
        return None
    cuts: list[int] = []
    for target in anchors:
        choices = [
            (
                abs(
                    f(
                        f(x0 + f(f(float(k)) / f(float(len(text)))) * max(width, 1.0))
                        - target
                    )
                ),
                k,
            )
            for k, ch in enumerate(text)
            if ch.isspace() and k not in cuts
        ]
        if not choices:
            return None
        cuts.append(min(choices)[1])
    boundaries = [0, *sorted(cuts), len(text)]
    return [text[a:b].strip() for a, b in zip(boundaries, boundaries[1:])]


def cells_from_pieces(
    pieces: list[BandedPiece], tracks: list[float], allow_single: bool = True
) -> list[dict[str, Any]] | None:
    """Assign pieces to column tracks, handling straddles and whitespace splits."""
    if len(pieces) < 2 and not (allow_single and len(pieces) == 1):
        return None
    cells: list[dict[str, Any]] = [
        {"text": "", "bold": False, "start_x": t, "end_x": t} for t in tracks
    ]
    for piece in pieces:
        covered = [
            i
            for i, track in enumerate(tracks)
            if track >= f(piece.x - 6.0) and track <= f(piece.end_x + 6.0)
        ]
        if len(covered) > 1 and abs(f(piece.x - tracks[covered[0]])) > 6.0:
            return None
        if not covered:
            return None
        if len(covered) == 1:
            idx = covered[0]
            cells[idx]["text"] = collapse(cells[idx]["text"] + " " + piece.text.strip())
            cells[idx]["end_x"] = max(cells[idx]["end_x"], piece.end_x)
            cells[idx]["bold"] |= piece.bold
        else:
            anchors = [tracks[i] for i in covered[1:]]
            parts = split_words(piece.words, anchors)
            if parts is None:
                parts = split_text(
                    piece.text, piece.x, f(piece.end_x - piece.x), anchors
                )
            if parts is None or any(not part for part in parts):
                return None
            for idx, part in zip(covered, parts):
                cells[idx]["text"] = collapse(cells[idx]["text"] + " " + part)
                cells[idx]["bold"] |= piece.bold
    return cells


def spacing_cv(
    rows: list[tuple[int, list[dict[str, Any]]]], lines: list[BandedLine]
) -> float:
    """Calculate the coefficient of variation of vertical row pitch."""
    if len(rows) < 3:
        return 0.0
    gaps = [abs(f(lines[b[0]].y - lines[a[0]].y)) for a, b in zip(rows, rows[1:])]
    total = 0.0
    for gap in gaps:
        total = f(total + gap)
    mean = f(total / f(float(len(gaps))))
    if mean <= 0.0:
        return math.inf
    total = 0.0
    for gap in gaps:
        deviation = f(gap - mean)
        total = f(total + f(deviation * deviation))
    variance = f(total / f(float(len(gaps))))
    return f(f(math.sqrt(variance)) / mean)


def detect_banded_table(
    lines: list[BandedLine],
    band: tuple[float, float],
    height: float | None = None,
    claimed: list[tuple[int, int]] | None = None,
) -> BandedTableCandidate | None:
    """Detect and extract a two-column banded table candidate.

    The caller supplies the band between a pair of drawn horizontal rules and
    owns the rule-pair checks (overlap, extent, vertical rules crossing it).

    Args:
        lines: Sorted lines on the page or region.
        band: The (top_y, bottom_y) band to evaluate.
        height: Optional page height; when given, the band must be at least 10
            points and under half of it.
        claimed: Optional intervals of already claimed line indices.

    Returns:
        BandedTableCandidate if an admitted candidate passes all guards, else None.
    """
    if height is not None and not (10.0 <= (band[1] - band[0]) < 0.5 * height):
        return None

    pieces = [line_pieces(line) for line in lines]

    y0, y1 = band
    inside = [
        i
        for i, line in enumerate(lines)
        if y0 < f(line.y + f(line.height * f(0.5))) < y1
    ]
    if len(inside) < 3 or inside[-1] - inside[0] + 1 != len(inside):
        return None
    bs, be = inside[0], inside[-1] + 1
    if any(a < be and bs < b for a, b in claimed or []):
        return None
    if len(pieces[bs]) != 2:
        return None

    band_lines = lines[bs:be]
    band_pieces = pieces[bs:be]

    tracks = infer_tracks(band_lines, band_pieces, 0)
    minimum = 2
    if len(tracks) < minimum:
        return None
    baseline_cells = len(split_cells(band_lines[0]))
    if len(tracks) <= baseline_cells:
        return None

    font = (
        band_lines[0].font if band_lines[0].font > 0 else max(band_lines[0].height, 1.0)
    )
    min_track_gap = max(f(font * f(1.5)), 12.0)
    if min(f(b - a) for a, b in zip(tracks, tracks[1:])) < min_track_gap:
        return None

    body_start: int | None = None
    k = used = 0
    while k < len(band_lines) and used < 12:
        if k > 0 and not adjacent(band_lines[k - 1], band_lines[k]):
            break
        if len(band_pieces[k]) >= len(tracks) and all(
            sum(t >= f(p.x - 6.0) and t <= f(p.end_x + 6.0) for t in tracks) == 1
            for p in band_pieces[k]
        ):
            body_start = k
            break
        k, used = k + 1, used + 1

    if body_start is None:
        return None

    first = cells_from_pieces(band_pieces[body_start], tracks, allow_single=True)
    if first is None or sum(bool(c["text"]) for c in first) < minimum:
        return None

    rows: list[tuple[int, list[dict[str, Any]]]] = [(body_start, first)]
    skipped: list[int] = []
    j = body_start + 1
    right = f(tracks[-1] + 8.0)
    while j < len(band_lines):
        if band_lines[j].x > right:
            skipped.append(j)
            j += 1
            continue
        if not adjacent(band_lines[rows[-1][0]], band_lines[j]):
            break
        cells = cells_from_pieces(band_pieces[j], tracks, allow_single=True)
        if cells is None or all(not c["text"] for c in cells):
            break
        rows.append((j, cells))
        j += 1

    if len(rows) < 2:
        return None

    cv = spacing_cv(rows, band_lines)
    if cv > f(0.5):
        return None

    if body_start != 0:
        return None

    bold_header = all(c["bold"] and c["text"] for c in rows[0][1])
    rendered_rows = [[c["text"] for c in cells] for _, cells in rows]
    header = rendered_rows[0] if bold_header else None
    body = rendered_rows[1:] if bold_header else rendered_rows
    if (header is None and len(body) < 2) or not body:
        return None

    start = 0 + bs
    end = j + bs
    skipped_indices = {idx + bs for idx in skipped}
    consumed = [lines[i] for i in range(start, end) if i not in skipped_indices]

    x0 = min(line.x for line in consumed)
    x1 = max(
        (s.x + max(s.width, 0.0) for line in consumed for s in line.spans),
        default=x0,
    )
    bbox = (x0, y0, x1, y1)

    # Conservation check: strict conservation veto formulation across bbox
    in_bbox = [
        line
        for line in band_lines
        if any(s.x < x1 and f(s.x + max(s.width, 0.0)) > x0 for s in line.spans)
    ]
    source_text = collapse(" ".join(s.text for line in in_bbox for s in line.spans))
    output_text = collapse(
        " ".join(
            [
                *(header or []),
                *(cell for row in body for cell in row),
            ]
        )
    )
    if len(in_bbox) != len(consumed) or source_text != output_text:
        return None

    return BandedTableCandidate(
        header=header,
        rows=body,
        bbox=bbox,
        tracks=tracks,
        spacing_cv=cv,
        start_line_idx=start,
        end_line_idx=end,
        consumed_line_ids=[line.source_id for line in consumed],
    )
