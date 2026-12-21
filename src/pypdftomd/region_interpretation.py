"""Choose a final table, ordered text or image interpretation per region."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from pypdftomd.page_model import RegionResult
from pypdftomd.table_hypotheses import (
    aligned_columns,
    baseline_rows,
    build_table_hypothesis,
)

# One partition, then final interpretation of both parts; no strategy can
# re-propose tables inside an abstained leaf.
MAX_SPLIT_DEPTH: Final = 1

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.page_model import (
        AbstentionReason,
        PageGeometry,
        Region,
        TextLine,
        Word,
    )


def interpret_region(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
) -> RegionResult:
    """Interpret only this region's owned words; abstention is final.

    ``lines`` must include the original source lines, with their full word
    ids, so partial-line ownership can veto a table. ``text_rows`` always
    uses owned ids only, even when a source line has several owners. A
    figure is wordless by the ownership stage's contract.
    """
    line_map = {line.id: line for line in lines}
    return _interpret(region, words, lines, geometry, depth=0, line_map=line_map)


def _interpret(
    region: Region,
    words: Sequence[Word],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    *,
    depth: int,
    leftover: bool = False,
    line_map: Mapping[int, TextLine] | None = None,
) -> RegionResult:
    by_line: dict[int, list[Word]] = {}
    for word in words:
        by_line.setdefault(word.line_id, []).append(word)
    if line_map is None:
        line_map = {line.id: line for line in lines}

    def line_order(line_id: int) -> tuple[float, int]:
        line = line_map.get(line_id)
        baseline = line.baseline if line is not None else float(line_id)
        return (baseline if math.isfinite(baseline) else float(line_id), line_id)

    line_ids = tuple(sorted(by_line, key=line_order))
    text_rows = tuple(
        tuple(w.id for w in sorted(by_line[line_id], key=lambda w: (w.bbox[0], w.id)))
        for line_id in line_ids
    )
    if region.kind == "figure":
        return RegionResult(region, "image", None, (), (), None, split_depth=depth)
    reason: AbstentionReason | None = None
    cut: float | None = None
    if not geometry.drawings_ok:
        reason = "drawings_failed"
    elif region.kind not in ("ruled_frame", "aligned_block"):
        reason = "typed_region"
    elif leftover:
        # Rows left above a header stop (`track_runs.header_start`) are not
        # part of the table below: the stop ended at a line with fewer than
        # two cells, a gap, too many cells or a cell on no track. They stay
        # text rather than being proposed again as a table.
        reason = "split_word"
    else:
        hypothesis = build_table_hypothesis(
            region, words, lines, geometry, by_line=line_map
        )
        if hypothesis.table is not None:
            return RegionResult(
                region,
                "table",
                hypothesis.table,
                line_ids,
                text_rows,
                None,
                split_depth=depth,
            )
        reason = hypothesis.abstention
        cut = hypothesis.split_after
    # A failed drawing inspection cannot enable an aligned table, but it
    # does not prevent text from retaining its visual row associations.
    if (
        region.kind in ("ruled_frame", "aligned_block")
        and reason != "invalid_geometry"
        and words
        and all(word.line_id in line_map for word in words)
    ):
        visual = baseline_rows(words, line_map)
        if geometry.drawings_ok and depth < MAX_SPLIT_DEPTH:
            parts = (
                _split_at(region, words, cut, lines, geometry, depth, line_map)
                if cut is not None
                else ()
            ) or _split(region, visual, lines, geometry, depth, line_map)
            if parts:
                return RegionResult(
                    region, "split", None, line_ids, text_rows, reason, parts, depth
                )
        gaps = aligned_columns(visual)
        aligned = (
            sum(
                any(
                    any(w.bbox[2] <= x for w in row)
                    and any(w.bbox[0] >= x for w in row)
                    for x in gaps
                )
                for row in visual
            )
            >= 2
        )
        if aligned:
            return RegionResult(
                region,
                "row_text",
                None,
                line_ids,
                tuple(tuple(w.id for w in row) for row in visual),
                reason,
                split_depth=depth,
            )
    return RegionResult(
        region, "prose", None, line_ids, text_rows, reason, split_depth=depth
    )


def _split_at(
    region: Region,
    words: Sequence[Word],
    cut: float,
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    depth: int,
    line_map: Mapping[int, TextLine],
) -> tuple[RegionResult, ...]:
    """Cut at a header stop's gap; retain the cut only with a table below it.

    The rows above the cut are text (`leftover`); the rows below are
    interpreted afresh, so they seed their own tracks. Parts partition the
    words, as in `_split`.
    """
    above = tuple(w for w in words if (w.bbox[1] + w.bbox[3]) / 2 < cut)
    below = tuple(w for w in words if (w.bbox[1] + w.bbox[3]) / 2 >= cut)
    if not above or not below:
        return ()
    x0, y0, x1, y1 = region.bbox
    parts = (
        _interpret(
            region.with_bbox((x0, y0, x1, cut)),
            above,
            lines,
            geometry,
            depth=depth + 1,
            leftover=True,
            line_map=line_map,
        ),
        _interpret(
            region.with_bbox((x0, cut, x1, y1)),
            below,
            lines,
            geometry,
            depth=depth + 1,
            line_map=line_map,
        ),
    )
    return parts if parts[1].table is not None else ()


def _split(
    region: Region,
    rows: Sequence[Sequence[Word]],
    lines: Sequence[TextLine],
    geometry: PageGeometry,
    depth: int,
    line_map: Mapping[int, TextLine],
) -> tuple[RegionResult, ...]:
    """Try only the widest positive horizontal gap; retain it only with a table.

    Parts refine the parent's geometry and retain its ownership id. They
    partition its words; consumers render parts instead of the parent.
    """
    tops = [min(w.bbox[1] for w in row) for row in rows]
    bottoms = [max(w.bbox[3] for w in row) for row in rows]
    for index in range(1, len(rows)):
        bottoms[index] = max(bottoms[index], bottoms[index - 1])
    for index in range(len(rows) - 2, -1, -1):
        tops[index] = min(tops[index], tops[index + 1])
    gaps = [(tops[index] - bottoms[index - 1], index) for index in range(1, len(rows))]
    if not gaps:
        return ()
    gap, index = max(gaps, key=lambda item: (item[0], -item[1]))
    if gap <= 0:
        return ()
    above = tuple(w for row in rows[:index] for w in row)
    below = tuple(w for row in rows[index:] for w in row)
    cut = (max(w.bbox[3] for w in above) + min(w.bbox[1] for w in below)) / 2
    x0, y0, x1, y1 = region.bbox
    parts = (
        _interpret(
            region.with_bbox((x0, y0, x1, cut)),
            above,
            lines,
            geometry,
            depth=depth + 1,
            line_map=line_map,
        ),
        _interpret(
            region.with_bbox((x0, cut, x1, y1)),
            below,
            lines,
            geometry,
            depth=depth + 1,
            line_map=line_map,
        ),
    )
    return parts if any(part.table is not None for part in parts) else ()
