"""Shared XY cuts over atomic boxes, with caller-supplied column evidence.

Geometry and tie ordering are shared by typing and reading order. The caller
decides whether each side of a gap supplies enough evidence for a column.
``bands`` merges prose slices by pdf-inspector's matching-column-set rule
(``columns_match`` in ``try_banded_layout``, pinned commit
``ef52f77850b29189048797a48b24862251f54fe7``, ``src/extractor/layout.rs``
L2730-L2740, L2856-L2857); the plan records which peer guards are ported and
which are departures.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pypdftomd.geometry import BBox

#: Column gutter, in median word heights: the accepted clipped-grid gutter
#: (0.6 of the line height). MuPDF word boxes span ascender to descender
#: (about 1.2 em), so on them it is about 0.72 em.
GUTTER_EM: Final = 0.6

# pdf-inspector ``GUTTER_TOLERANCE`` (layout.rs L2731), in PDF points.
GUTTER_TOLERANCE_PT: Final = 25.0


def horizontal_slices[T](
    items: Sequence[T],
    *,
    bbox: Callable[[T], BBox],
    order: Callable[[T], tuple[int, ...]],
) -> list[list[T]]:
    """Split items at every empty horizontal strip of positive height."""
    slices: list[list[T]] = []
    bottom = 0.0
    for item in sorted(items, key=lambda it: (bbox(it)[1], bbox(it)[3], order(it))):
        if slices and bbox(item)[1] <= bottom:
            slices[-1].append(item)
            bottom = max(bottom, bbox(item)[3])
            continue
        slices.append([item])
        bottom = bbox(item)[3]
    return slices


def columns[T](
    items: Sequence[T],
    *,
    gutter: float,
    bbox: Callable[[T], BBox],
    order: Callable[[T], tuple[int, ...]],
    holds_column: Callable[[Sequence[T]], bool],
) -> list[list[T]]:
    """Cut at uncovered gaps at least ``gutter`` wide with supported sides."""
    if not items:
        return []
    ordered = sorted(items, key=lambda it: (bbox(it)[0], bbox(it)[2], order(it)))
    cuts: list[int] = []
    reach = bbox(ordered[0])[2]
    for position in range(1, len(ordered)):
        left = bbox(ordered[position])[0]
        if left > reach and left - reach >= gutter:
            cuts.append(position)
        reach = max(reach, bbox(ordered[position])[2])
    cuts = [
        position
        for position in cuts
        if holds_column(ordered[:position]) and holds_column(ordered[position:])
    ]
    bounds = [0, *cuts, len(ordered)]
    return [ordered[start:stop] for start, stop in itertools.pairwise(bounds)]


def _gutter_midpoints[T](
    cuts: Sequence[Sequence[T]], bbox: Callable[[T], BBox]
) -> list[float]:
    """Centre of each uncovered gap: a column's reach to the next column's left."""
    return [
        (max(bbox(item)[2] for item in left) + min(bbox(item)[0] for item in right)) / 2
        for left, right in itertools.pairwise(cuts)
    ]


def bands[T](
    items: Sequence[T],
    *,
    gutter: float,
    bbox: Callable[[T], BBox],
    order: Callable[[T], tuple[int, ...]],
    holds_column: Callable[[Sequence[T]], bool],
    holds_prose: Callable[[Sequence[Sequence[T]]], bool],
) -> list[list[T]]:
    """Merge consecutive horizontal slices that share a column set.

    Gutterless slices merge. A gutter-bearing slice never merges with a
    gutterless one. When ``holds_prose`` accepts either slice's columns, two
    gutter-bearing slices merge only when they have the founding slice's column
    count, every gutter midpoint lies within ``GUTTER_TOLERANCE_PT`` of the
    founder's (not of the widened union), and the merged band cuts into at least
    the founder's column count. Without prose, they merge while the union keeps
    a gutter.
    """
    slices = horizontal_slices(items, bbox=bbox, order=order)
    if len(slices) <= 1:
        return slices

    def cut(group: Sequence[T]) -> list[list[T]]:
        return columns(
            group, gutter=gutter, bbox=bbox, order=order, holds_column=holds_column
        )

    merged = [list(slices[0])]
    anchor = cut(slices[0])
    anchor_midpoints = _gutter_midpoints(anchor, bbox)
    for current in slices[1:]:
        current_cut = cut(current)
        if len(current_cut) == 1 or len(anchor) == 1:
            joins = len(current_cut) == len(anchor)
        elif not (holds_prose(anchor) or holds_prose(current_cut)):
            joins = len(cut(merged[-1] + current)) > 1
        else:
            current_midpoints = _gutter_midpoints(current_cut, bbox)
            joins = (
                len(current_cut) == len(anchor)
                and all(
                    abs(here - there) <= GUTTER_TOLERANCE_PT
                    for here, there in zip(
                        current_midpoints, anchor_midpoints, strict=True
                    )
                )
                and len(cut(merged[-1] + current)) >= len(anchor)
            )
        if joins:
            merged[-1].extend(current)
            continue
        merged.append(list(current))
        anchor = current_cut
        anchor_midpoints = _gutter_midpoints(anchor, bbox)
    return merged


__all__ = ["GUTTER_EM", "bands", "columns", "horizontal_slices"]
