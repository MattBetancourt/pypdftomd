"""Reading order over terminal region occurrences, keeping their boxes atomic."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pypdftomd.layout import sort_items_row_major
from pypdftomd.layout_cuts import bands, columns
from pypdftomd.page_model import SplitAncestor, TerminalOccurrence

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import RegionResult


def _box(item: TerminalOccurrence) -> BBox:
    return item.result.region.bbox


def _order(item: TerminalOccurrence) -> tuple[int, ...]:
    return (item.source_index,)


def _holds_column(items: Sequence[TerminalOccurrence]) -> bool:
    """Every nonempty side holds an atomic region, even a single region."""
    return bool(items)


def terminal_results(results: Sequence[RegionResult]) -> list[RegionResult]:
    """Visit occurrences, replacing each split by its parts in source order."""
    return [item.result for item in terminal_occurrences(results)]


def terminal_occurrences(
    results: Sequence[RegionResult],
) -> tuple[TerminalOccurrence, ...]:
    """Expand terminals while retaining original ordinal and split ancestry."""
    leaves: list[TerminalOccurrence] = []
    stack: list[tuple[RegionResult, tuple[int, ...], tuple[SplitAncestor, ...]]] = [
        (result, (index,), ()) for index, result in reversed(list(enumerate(results)))
    ]
    while stack:
        result, path, ancestors = stack.pop()
        if result.interpretation == "split":
            ancestor = SplitAncestor(
                path,
                result.region.id,
                result.region.kind,
                tuple(word_id for row in result.text_rows for word_id in row),
            )
            stack.extend(
                (part, (*path, index), (*ancestors, ancestor))
                for index, part in reversed(list(enumerate(result.parts)))
            )
        else:
            leaves.append(TerminalOccurrence(result, len(leaves), path, ancestors))
    return tuple(leaves)


def order_regions(
    results: Sequence[RegionResult], width: float, height: float, *, gutter: float
) -> tuple[RegionResult, ...]:
    """Order terminal leaves exactly once per occurrence, including shared IDs.

    Portrait pages use shared XY bands and columns; consecutive slices share a
    band only when their column sets match (see ``layout_cuts.bands``; boxes carry
    no line data, so the match is required without a prose test), so
    differing or drifting column sets order band by band. Landscape pages retain
    the existing overlap/centroid row grouping. Invalid geometry falls back
    to traversal order, preserving content without claiming a spatial order.
    ``gutter`` is the word-scale gutter already used for region typing.
    """
    return tuple(
        item.result for item in order_occurrences(results, width, height, gutter=gutter)
    )


def order_occurrences(
    results: Sequence[RegionResult], width: float, height: float, *, gutter: float
) -> tuple[TerminalOccurrence, ...]:
    """Apply existing region order to decorated original terminal occurrences.

    Returned tuple positions are the staged flow occurrence IDs. Original
    traversal identity and split ancestry survive geometric sorting unchanged.
    """
    leaves = terminal_occurrences(results)
    if not leaves:
        return ()
    if not all(math.isfinite(value) for value in (width, height, gutter)) or any(
        not all(math.isfinite(value) for value in item.result.region.bbox)
        or item.result.region.bbox[2] < item.result.region.bbox[0]
        or item.result.region.bbox[3] < item.result.region.bbox[1]
        for item in leaves
    ):
        return tuple(leaves)
    if width > 1.15 * height:
        positioned = [
            {"bbox": item.result.region.bbox, "index": index}
            for index, item in enumerate(leaves)
        ]
        return tuple(leaves[item["index"]] for item in sort_items_row_major(positioned))

    ordered: list[TerminalOccurrence] = []
    stack = [list(leaves)]
    while stack:
        node = stack.pop()
        pieces = bands(
            node,
            gutter=gutter,
            bbox=_box,
            order=_order,
            holds_column=_holds_column,
            holds_prose=lambda _columns: True,
        )
        if len(pieces) == 1:
            pieces = columns(
                node, gutter=gutter, bbox=_box, order=_order, holds_column=_holds_column
            )
        # Both cuts partition occurrences into nonempty, strictly smaller
        # nodes. Keep a bounded leaf fallback for coincident/degenerate boxes.
        if len(pieces) > 1 and all(0 < len(piece) < len(node) for piece in pieces):
            stack.extend(reversed(pieces))
        else:
            ordered.extend(
                item
                for item in sorted(
                    node,
                    key=lambda item: (_box(item)[1], _box(item)[0], item.source_index),
                )
            )
    return tuple(ordered)


__all__ = [
    "order_occurrences",
    "order_regions",
    "terminal_occurrences",
    "terminal_results",
]
