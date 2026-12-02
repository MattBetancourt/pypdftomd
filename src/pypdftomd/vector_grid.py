"""Conservative vector drawing inspection for PDF table routing.

Chart marks are tested over the typed drawn paths that
``page_geometry.read_drawn_paths`` reads; region typing reads the same paths
as rules and marks.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Final

from pypdftomd.page_model import (
    SEGMENT_KIND_CURVE,
    SEGMENT_KIND_LINE,
    SEGMENT_KIND_RECT,
    Mark,
    PackedSegments,
    Rule,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        ChartSignal,
        DrawnPath,
        PageGeometry,
        PathSegment,
        RuleOrientation,
    )


# Chart-mark thresholds for the chart-grid table warning, set from the
# 200-document OpenDataLoader corpus (2026-10-16): every table whose region
# the ground truth labels Chart trips at least one signal, and no ruled or
# shaded table the ground truth labels Table trips one; only grids rebuilt
# from invisible shapes are flagged regardless of their label.
# Non-axis-aligned segments shorter than this are bevels and outlined
# glyphs (ground-truth tables carry 1.1pt ones).
_MIN_CHART_SEGMENT_PT: Final = 5.0
# A line segment is non-axis-aligned only when both sides reach this length.
_MIN_DIAGONAL_SIDE_PT: Final = 0.5
# Curves narrower than this are rounded corners, legend dots, and glyph
# outlines (corpus chart frames reach 14pt); pie, donut, and smoothed-line
# arcs are wider.
_MIN_CHART_CURVE_PT: Final = 20.0
_MIN_CHART_STROKES: Final = 2
# A filled rectangle thinner than this is a rule, not a bar or cell shading.
_MIN_BAR_SIDE_PT: Final = 2.0
# A fill whose every colour channel exceeds this is white (page background).
_WHITE_CHANNEL: Final = 0.95
# A bar series: >= 3 equally thick, separated fills on one baseline with
# >= 3 distinct lengths. Table cell shading shares a baseline only within a
# row (one length) or across distant rows (gap > 3x thickness).
_MIN_BARS: Final = 3
_BAR_TOLERANCE_PT: Final = 1.0
_MAX_BAR_GAP_RATIO: Final = 3.0
# Drawn edges shorter than this are not rules: pdfplumber's default
# ``edge_min_length``.
_MIN_RULE_LENGTH_PT: Final = 3.0


def _touches(a: BBox, b: BBox) -> bool:
    """Return True when two boxes overlap or share an edge."""
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _covers(box: BBox, region: BBox) -> bool:
    """Return True when ``box`` covers ``region`` to within the bar tolerance."""
    return (
        box[0] <= region[0] + _BAR_TOLERANCE_PT
        and box[1] <= region[1] + _BAR_TOLERANCE_PT
        and box[2] >= region[2] - _BAR_TOLERANCE_PT
        and box[3] >= region[3] - _BAR_TOLERANCE_PT
    )


def _fill_visible(path: DrawnPath) -> bool:
    opacity = path.fill_opacity
    return (
        path.paint in ("fill", "fill_stroke")
        and path.fill is not None
        and (opacity is None or opacity > 0)
    )


def _stroke_visible(path: DrawnPath) -> bool:
    opacity = path.stroke_opacity
    return (
        path.paint in ("stroke", "fill_stroke")
        and path.stroke is not None
        and (opacity is None or opacity > 0)
    )


def _white_fill(path: DrawnPath) -> bool:
    fill = path.fill or ()
    return bool(fill) and all(channel > _WHITE_CHANNEL for channel in fill)


def _painted_fill_only(path: DrawnPath) -> bool:
    """Return True for a path painted by a non-white fill and no stroke."""
    return _fill_visible(path) and not _stroke_visible(path) and not _white_fill(path)


def _thin_outline(path: DrawnPath) -> bool:
    """Return True when every axis-aligned line of ``path`` has a close partner.

    A thin outline is a frame whose ink is under ``_MIN_BAR_SIDE_PT`` wide:
    each horizontal line has another within that distance, and so does each
    vertical line. At least one of each orientation is required.
    """
    segments = path.segments
    if isinstance(segments, PackedSegments):
        kinds, coords = segments.raw_buffers()
        h_vals: list[float] = []
        v_vals: list[float] = []
        offset = 0
        for code in kinds:
            if code == SEGMENT_KIND_LINE:
                x0 = coords[offset]
                y0 = coords[offset + 1]
                x1 = coords[offset + 2]
                y1 = coords[offset + 3]
                if y1 - y0 < _MIN_DIAGONAL_SIDE_PT:
                    h_vals.append(y0)
                if x1 - x0 < _MIN_DIAGONAL_SIDE_PT:
                    v_vals.append(x0)
            offset += 4
        horizontal = sorted(h_vals)
        vertical = sorted(v_vals)
    else:
        boxes = [s.bbox for s in segments if s.kind == "line"]
        horizontal = sorted(b[1] for b in boxes if b[3] - b[1] < _MIN_DIAGONAL_SIDE_PT)
        vertical = sorted(b[0] for b in boxes if b[2] - b[0] < _MIN_DIAGONAL_SIDE_PT)

    def paired(values: list[float]) -> bool:
        # ``values`` arrives sorted, so a value's nearest distinct neighbour
        # is the closest different value beside its run of equals: one pass
        # over the run boundaries decides what the all-pairs scan decided.
        if not values:
            return False
        distinct: list[float] = []
        for value in values:
            if not distinct or value != distinct[-1]:
                distinct.append(value)
        neighbours = [
            distinct[index + 1] - distinct[index] < _MIN_BAR_SIDE_PT
            for index in range(len(distinct) - 1)
        ]
        return all(
            (index > 0 and neighbours[index - 1])
            or (index < len(neighbours) and neighbours[index])
            for index in range(len(distinct))
        )

    return paired(horizontal) and paired(vertical)


def _painted_line_rules(path: DrawnPath) -> list[Rule] | None:
    """Return the visible rules of a painted fill-only path built from lines.

    A fill-only polygon (``m l l l h f``) thinner than a bar is one rule along
    its long side, as a thin filled rectangle is. A thin outline gives its
    axis-aligned edges as visible rules. Returns None for a path without
    lines or any other shape, which keeps the ordinary handling: a filled
    shape that is not a drawn line, such as a glyph outline or a callout,
    gives no visible rule. When rules are returned they replace the path's
    line segments; its other segments keep the ordinary handling.
    """
    segments = path.segments
    if isinstance(segments, PackedSegments):
        kinds, coords = segments.raw_buffers()
        if SEGMENT_KIND_LINE not in kinds:
            return None
        x0, y0, x1, y1 = path.bbox
        width, height = x1 - x0, y1 - y0
        if min(width, height) < _MIN_BAR_SIDE_PT:
            return [Rule(path.bbox, "h" if width >= height else "v", True)]
        if not _thin_outline(path):
            return None
        rules: list[Rule] = []
        offset = 0
        for code in kinds:
            if code == SEGMENT_KIND_LINE:
                sx0 = coords[offset]
                sy0 = coords[offset + 1]
                sx1 = coords[offset + 2]
                sy1 = coords[offset + 3]
                sw = sx1 - sx0
                sh = sy1 - sy0
                min_wh = sh if sh < sw else sw
                if min_wh < _MIN_DIAGONAL_SIDE_PT:
                    rules.append(
                        Rule((sx0, sy0, sx1, sy1), "h" if sw >= sh else "v", True)
                    )
            offset += 4
        return rules
    if not any(segment.kind == "line" for segment in segments):
        return None
    x0, y0, x1, y1 = path.bbox
    width, height = x1 - x0, y1 - y0
    if min(width, height) < _MIN_BAR_SIDE_PT:
        return [Rule(path.bbox, "h" if width >= height else "v", True)]
    if not _thin_outline(path):
        return None
    rules = []
    for segment in segments:
        sx0, sy0, sx1, sy1 = segment.bbox
        sw, sh = sx1 - sx0, sy1 - sy0
        if segment.kind == "line" and min(sw, sh) < _MIN_DIAGONAL_SIDE_PT:
            rules.append(Rule(segment.bbox, "h" if sw >= sh else "v", True))
    return rules


def _segment_mark(path: DrawnPath, segment: PathSegment) -> Mark | None:
    """Classify one segment of a visible path as a chart-relevant mark.

    A ``stroke`` is a long non-axis-aligned line, a ``curve`` a wide curve, a
    ``bar`` a rectangle with a visible non-white fill and a ``fill`` the same
    rectangle with a white fill. Anything else, including quads, is not a mark.
    """
    box = segment.bbox
    width, height = box[2] - box[0], box[3] - box[1]
    if segment.kind == "line":
        diagonal = width >= _MIN_DIAGONAL_SIDE_PT and height >= _MIN_DIAGONAL_SIDE_PT
        if diagonal and (width**2 + height**2) ** 0.5 >= _MIN_CHART_SEGMENT_PT:
            return Mark(box, "stroke")
    elif segment.kind == "curve":
        if max(width, height) >= _MIN_CHART_CURVE_PT:
            return Mark(box, "curve")
    elif (
        segment.kind == "rect"
        and _fill_visible(path)
        and min(width, height) >= _MIN_BAR_SIDE_PT
    ):
        return Mark(box, "fill" if _white_fill(path) else "bar")
    return None


def _distinct_count(values: list[float]) -> int:
    distinct: list[float] = []
    for value in sorted(values):
        if not distinct or value - distinct[-1] > _BAR_TOLERANCE_PT:
            distinct.append(value)
    return len(distinct)


def _series_runs(bars: Sequence[BBox], *, vertical: bool) -> Iterator[list[int]]:
    """Yield, anchor by anchor, the indices of each bar series in ``bars``.

    Vertical bars share a bottom edge and vary in height; horizontal bars
    share a left edge and vary in width. An anchor's candidates are the bars
    on its baseline with its thickness, in order along the baseline (ties in
    input order); its run keeps each candidate whose gap from the last kept
    bar is one tolerance to three thicknesses.
    """
    base, far, lo, hi = (3, 1, 0, 2) if vertical else (0, 2, 1, 3)
    by_base = sorted(range(len(bars)), key=lambda index: bars[index][base])
    bases = [bars[index][base] for index in by_base]
    for anchor in bars:
        thickness = anchor[hi] - anchor[lo]
        # A window twice the tolerance wide, so the exact test below decides.
        start = bisect_left(bases, anchor[base] - 2 * _BAR_TOLERANCE_PT)
        stop = bisect_right(bases, anchor[base] + 2 * _BAR_TOLERANCE_PT)
        series = sorted(
            (
                index
                for index in by_base[start:stop]
                if abs(bars[index][base] - anchor[base]) <= _BAR_TOLERANCE_PT
                and abs((bars[index][hi] - bars[index][lo]) - thickness)
                <= _BAR_TOLERANCE_PT
            ),
            key=lambda index: (bars[index][lo], index),
        )
        run = series[:1]
        for index in series[1:]:
            gap = bars[index][lo] - bars[run[-1]][hi]
            if _BAR_TOLERANCE_PT <= gap <= _MAX_BAR_GAP_RATIO * thickness:
                run.append(index)
        lengths = [abs(bars[index][far] - bars[index][base]) for index in run]
        if len(run) >= _MIN_BARS and _distinct_count(lengths) >= _MIN_BARS:
            yield run


def _has_bar_series(bars: list[BBox], *, vertical: bool) -> bool:
    """Return True if ``bars`` holds a chart bar series."""
    return next(_series_runs(bars, vertical=vertical), None) is not None


def bar_series(bars: Sequence[BBox]) -> tuple[tuple[int, ...], ...]:
    """Return every bar series among ``bars``, as sorted index tuples.

    Uses the chart check's bar-series test in both orientations; a series
    found from several anchors is listed once.
    """
    runs = {
        tuple(sorted(run))
        for vertical in (True, False)
        for run in _series_runs(bars, vertical=vertical)
    }
    return tuple(sorted(runs))


def drawn_marks(paths: Sequence[DrawnPath]) -> tuple[Mark, ...]:
    """Return the chart-relevant marks of every visible path on the page."""
    marks: list[Mark] = []
    append_mark = marks.append
    mark_cls = Mark
    packed_cls = PackedSegments
    line_code = SEGMENT_KIND_LINE
    curve_code = SEGMENT_KIND_CURVE
    rect_code = SEGMENT_KIND_RECT
    min_diag = _MIN_DIAGONAL_SIDE_PT
    min_seg = _MIN_CHART_SEGMENT_PT
    min_curve = _MIN_CHART_CURVE_PT
    min_bar = _MIN_BAR_SIDE_PT
    for path in paths:
        fill_vis = _fill_visible(path)
        if not (fill_vis or _stroke_visible(path)):
            continue
        segments = path.segments
        if isinstance(segments, packed_cls):
            kinds, coords = segments.raw_buffers()
            white: bool | None = None
            offset = 0
            for code in kinds:
                x0 = coords[offset]
                y0 = coords[offset + 1]
                x1 = coords[offset + 2]
                y1 = coords[offset + 3]
                offset += 4
                width = x1 - x0
                height = y1 - y0
                if code == line_code:
                    if (
                        width >= min_diag
                        and height >= min_diag
                        and (width**2 + height**2) ** 0.5 >= min_seg
                    ):
                        append_mark(mark_cls((x0, y0, x1, y1), "stroke"))
                elif code == curve_code:
                    max_wh = height if height > width else width
                    if max_wh >= min_curve:
                        append_mark(mark_cls((x0, y0, x1, y1), "curve"))
                elif code == rect_code and fill_vis:
                    min_wh = height if height < width else width
                    if min_wh >= min_bar:
                        if white is None:
                            white = _white_fill(path)
                        append_mark(
                            mark_cls((x0, y0, x1, y1), "fill" if white else "bar")
                        )
        else:
            for segment in segments:
                mark = _segment_mark(path, segment)
                if mark is not None:
                    append_mark(mark)
    return tuple(marks)


def drawn_rules(paths: Sequence[DrawnPath]) -> tuple[Rule, ...]:
    """Return the page's axis-aligned rules, painted or not.

    An axis-aligned line (its thin side under the diagonal threshold) is a
    rule, visible when its path is stroked. A painted fill-only path built
    from lines gives visible rules when it is a thin bar or a thin outline
    (see ``_painted_line_rules``), as a filled rectangle does; its other
    shapes, such as glyph outlines and callouts, give none. A rectangle
    thinner than a bar is one rule along its long side, visible when filled
    or stroked. A wider rectangle gives its four edges, visible when stroked
    or filled with a non-white colour; those painted only by the fill are
    ``fill_edge`` rules, the edges of shading rather than drawn lines. Rules
    shorter than ``_MIN_RULE_LENGTH_PT`` are dropped; curves and quads give
    none.
    """
    rules: list[Rule] = []
    append_rule = rules.append
    extend_rules = rules.extend
    rule_cls = Rule
    packed_cls = PackedSegments
    line_code = SEGMENT_KIND_LINE
    rect_code = SEGMENT_KIND_RECT
    min_diag = _MIN_DIAGONAL_SIDE_PT
    min_bar = _MIN_BAR_SIDE_PT
    for path in paths:
        stroked = _stroke_visible(path)
        filled = _fill_visible(path)
        painted = _painted_line_rules(path) if _painted_fill_only(path) else None
        if painted is not None:
            extend_rules(painted)
        segments = path.segments
        if isinstance(segments, packed_cls):
            kinds, coords = segments.raw_buffers()
            rect_visible: bool | None = None
            rect_shading = False
            offset = 0
            for code in kinds:
                if code == line_code:
                    if painted is None:
                        x0 = coords[offset]
                        y0 = coords[offset + 1]
                        x1 = coords[offset + 2]
                        y1 = coords[offset + 3]
                        width = x1 - x0
                        height = y1 - y0
                        min_wh = height if height < width else width
                        if min_wh < min_diag:
                            append_rule(
                                rule_cls(
                                    (x0, y0, x1, y1),
                                    "h" if width >= height else "v",
                                    stroked,
                                )
                            )
                elif code == rect_code:
                    x0 = coords[offset]
                    y0 = coords[offset + 1]
                    x1 = coords[offset + 2]
                    y1 = coords[offset + 3]
                    width = x1 - x0
                    height = y1 - y0
                    min_wh = height if height < width else width
                    if min_wh < min_bar:
                        append_rule(
                            rule_cls(
                                (x0, y0, x1, y1),
                                "h" if width >= height else "v",
                                filled or stroked,
                            )
                        )
                    else:
                        if rect_visible is None:
                            rect_visible = stroked or (filled and not _white_fill(path))
                            rect_shading = rect_visible and not stroked
                        extend_rules(
                            (
                                rule_cls(
                                    (x0, y0, x1, y0), "h", rect_visible, rect_shading
                                ),
                                rule_cls(
                                    (x0, y1, x1, y1), "h", rect_visible, rect_shading
                                ),
                                rule_cls(
                                    (x0, y0, x0, y1), "v", rect_visible, rect_shading
                                ),
                                rule_cls(
                                    (x1, y0, x1, y1), "v", rect_visible, rect_shading
                                ),
                            )
                        )
                offset += 4
        else:
            for segment in segments:
                x0, y0, x1, y1 = segment.bbox
                width, height = x1 - x0, y1 - y0
                orientation: RuleOrientation = "h" if width >= height else "v"
                if segment.kind == "line":
                    if painted is not None:
                        continue
                    if min(width, height) < min_diag:
                        append_rule(rule_cls(segment.bbox, orientation, stroked))
                elif segment.kind == "rect":
                    if min(width, height) < min_bar:
                        append_rule(
                            rule_cls(segment.bbox, orientation, filled or stroked)
                        )
                        continue
                    visible = stroked or (filled and not _white_fill(path))
                    shading = visible and not stroked
                    extend_rules(
                        (
                            rule_cls((x0, y0, x1, y0), "h", visible, shading),
                            rule_cls((x0, y1, x1, y1), "h", visible, shading),
                            rule_cls((x0, y0, x0, y1), "v", visible, shading),
                            rule_cls((x1, y0, x1, y1), "v", visible, shading),
                        )
                    )
    return tuple(
        rule
        for rule in rules
        if max(rule.bbox[2] - rule.bbox[0], rule.bbox[3] - rule.bbox[1])
        >= _MIN_RULE_LENGTH_PT
    )


def page_drawn_rules(geometry: PageGeometry) -> tuple[Rule, ...]:
    """Return the page's drawn rules, computed once per geometry.

    ``drawn_rules`` reads the geometry's ``paths`` alone, and one page's
    analysis — regions, header frames, every table hypothesis, open-edge
    headers — shares one ``PageGeometry``, so the result is memoized on it
    (``drawn_rules_cache``). The cache lives on the per-page object and
    dies with it: it cannot cross a page or a document, and
    ``dataclasses.replace`` resets it through ``__post_init__``.
    """
    rules = geometry.drawn_rules_cache
    if rules is None:
        rules = drawn_rules(geometry.paths)
        object.__setattr__(geometry, "drawn_rules_cache", rules)
    return rules


def chart_signals(paths: Sequence[DrawnPath], bbox: BBox) -> frozenset[ChartSignal]:
    """Return the chart signals of the vector content touching ``bbox``.

    Decides the chart-grid table warning. A table finder rebuilds tables
    from any ruling, so to it a ruled data table and a chart's gridlines
    look alike; what separates them is the other marks in the region:

    - ``invisible_shapes``: invisible paths outnumber visible ones, so the
      grid came from transparent frames (for example slide text boxes over a
      chart image), not from anything drawn;
    - ``chart_strokes``: at least two long non-axis-aligned segments or wide
      curves, as in line, pie, and donut charts;
    - ``bar_series``: three or more equally thick filled bars on a shared
      baseline with three or more distinct lengths.

    Ordinary rulings, cell shading, and drawings elsewhere on the page
    (logos, header rules) trip none of these. Only paths whose bounding box
    touches ``bbox`` count, and a fill that covers ``bbox`` is not a bar.

    Args:
        paths: The page's drawn paths.
        bbox: Table bounding box in page coordinates.

    Returns:
        The signals that fired; the table carries ``CHART_GRID_TABLE_WARNING``
        when the set is not empty.
    """
    visible = invisible = strokes = 0
    bars: list[BBox] = []
    bx0, by0, bx1, by1 = bbox
    packed_cls = PackedSegments
    line_code = SEGMENT_KIND_LINE
    curve_code = SEGMENT_KIND_CURVE
    rect_code = SEGMENT_KIND_RECT
    min_diag = _MIN_DIAGONAL_SIDE_PT
    min_seg = _MIN_CHART_SEGMENT_PT
    min_curve = _MIN_CHART_CURVE_PT
    min_bar = _MIN_BAR_SIDE_PT
    bar_tol = _BAR_TOLERANCE_PT
    for path in paths:
        if not _touches(path.bbox, bbox):
            continue
        fill_vis = _fill_visible(path)
        if not (fill_vis or _stroke_visible(path)):
            invisible += 1
            continue
        visible += 1
        segments = path.segments
        if isinstance(segments, packed_cls):
            kinds, coords = segments.raw_buffers()
            white: bool | None = None
            offset = 0
            for code in kinds:
                x0 = coords[offset]
                y0 = coords[offset + 1]
                x1 = coords[offset + 2]
                y1 = coords[offset + 3]
                offset += 4
                if x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1:
                    continue
                width = x1 - x0
                height = y1 - y0
                if code == line_code:
                    if (
                        width >= min_diag
                        and height >= min_diag
                        and (width**2 + height**2) ** 0.5 >= min_seg
                    ):
                        strokes += 1
                elif code == curve_code:
                    max_wh = height if height > width else width
                    if max_wh >= min_curve:
                        strokes += 1
                elif code == rect_code and fill_vis:
                    min_wh = height if height < width else width
                    if min_wh >= min_bar:
                        if white is None:
                            white = _white_fill(path)
                        if not white and not (
                            x0 <= bx0 + bar_tol
                            and y0 <= by0 + bar_tol
                            and x1 >= bx1 - bar_tol
                            and y1 >= by1 - bar_tol
                        ):
                            bars.append((x0, y0, x1, y1))
        else:
            for segment in segments:
                if not _touches(segment.bbox, bbox):
                    continue
                mark = _segment_mark(path, segment)
                if mark is None:
                    continue
                if mark.kind in ("stroke", "curve"):
                    strokes += 1
                elif mark.kind == "bar" and not _covers(mark.bbox, bbox):
                    bars.append(mark.bbox)
    signals: set[ChartSignal] = set()
    if invisible > visible:
        signals.add("invisible_shapes")
    if strokes >= _MIN_CHART_STROKES:
        signals.add("chart_strokes")
    if _has_bar_series(bars, vertical=True) or _has_bar_series(bars, vertical=False):
        signals.add("bar_series")
    return frozenset(signals)


__all__ = [
    "bar_series",
    "chart_signals",
    "drawn_marks",
    "drawn_rules",
    "page_drawn_rules",
]
