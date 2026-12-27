# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/paragraphs.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Paragraph joining: wrapped-line join and the paragraph-continuation evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.glyphs import (
    replace_last_visible,
    strip_script_markup,
    visible_length,
    wrapped_line_break,
    wrapped_line_space,
)
from pypdftomd.line_breaks import (
    NO_LINE_BREAK_EVIDENCE,
    SOFT_HYPHEN,
    LineBreakEvidence,
    LineJoin,
    line_join,
)
from pypdftomd.visual_lines import VisualLine, build_visual_layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import FlowLayout, PageAnalysis, Word
    from pypdftomd.visual_lines import VisualLayout

# Local guard: vertically overlapping fragments never join.
_FLOW_OVERLAP_FACTOR: Final = 0.25
SIZE_MISMATCH_PT: Final = 0.5
# Indentation and horizontal-centre tolerances (pt) for paragraph continuation.
_INDENT_TOLERANCE_PT: Final = 6.0
_CENTRE_TOLERANCE_PT: Final = 2.0
_BREAK_GAP_FACTOR: Final = 1.5


@dataclass(frozen=True, slots=True)
class ParagraphLine:
    """Paragraph-continuation evidence for one visual fragment.

    ``size`` is the character-weighted dominant word size (ties go to the
    larger size); ``all_bold`` is True when every non-blank span is bold and
    not monospace; ``uniform_bold`` is the shared bold flag when all non-blank
    spans share one ``(bold, italic, monospace)`` style, else None; ``centred``
    marks lines horizontally centred within their extent.
    """

    bbox: BBox
    size: float
    all_bold: bool
    uniform_bold: bool | None
    centred: bool
    size_is_estimated: bool = False


def _dominant_size(words: Sequence[Word]) -> float:
    weights: dict[float, int] = {}
    for word in words:
        key = round(word.size, 2)
        weights[key] = weights.get(key, 0) + max(1, visible_length(word.text))
    return max(weights.items(), key=lambda item: (item[1], item[0]))[0]


def flow_centred(box: BBox, extent: BBox | None) -> bool:
    """Return whether a line is horizontally centred within one extent.

    A line counts as centred when both edges sit inside the extent by more than
    the indent tolerance and its midpoint is within the centre tolerance of the
    extent midpoint.
    """
    if extent is None:
        return False
    if (
        box[0] - extent[0] <= _INDENT_TOLERANCE_PT
        or extent[2] - box[2] <= _INDENT_TOLERANCE_PT
    ):
        return False
    centre = (box[0] + box[2]) / 2.0
    return abs(centre - (extent[0] + extent[2]) / 2.0) <= _CENTRE_TOLERANCE_PT


def word_paragraph_line(words: Sequence[Word], extent: BBox | None) -> ParagraphLine:
    """Word-only paragraph evidence for non-empty ``words``.

    Without span styles there is no uniform style, so ``uniform_bold`` is
    None and only the all-bold switch applies.
    """
    bbox = bbox_union([word.bbox for word in words])
    return ParagraphLine(
        bbox,
        _dominant_size(words),
        all(word.bold for word in words),
        None,
        flow_centred(bbox, extent),
    )


def _same_style_and_pitch(previous: ParagraphLine, current: ParagraphLine) -> bool:
    """Return whether ``current`` matches ``previous`` in size, bold and gap."""
    tolerance = (
        1.5
        if previous.size_is_estimated or current.size_is_estimated
        else SIZE_MISMATCH_PT
    )
    if abs(previous.size - current.size) > tolerance:
        return False
    if (
        previous.uniform_bold is not None
        and current.uniform_bold is not None
        and previous.uniform_bold != current.uniform_bold
    ):
        return False
    if previous.all_bold != current.all_bold:
        return False
    gap = current.bbox[1] - previous.bbox[3]
    height = max(
        previous.bbox[3] - previous.bbox[1], current.bbox[3] - current.bbox[1], 1.0
    )
    return gap <= _BREAK_GAP_FACTOR * height


def continues_list_item(previous: ParagraphLine, current: ParagraphLine) -> bool:
    """Return whether ``current`` continues an open list item after ``previous``.

    Applies the same centred, size, bold and vertical-gap checks as
    :func:`continues_paragraph`, omitting only the rightward indent break so
    hanging-indent continuations stay attached to their item.
    """
    if previous.centred != current.centred:
        return False
    return _same_style_and_pitch(previous, current)


def continues_paragraph(previous: ParagraphLine, current: ParagraphLine) -> bool:
    """Return whether ``current`` continues the paragraph of ``previous``.

    Breaks on a centred mismatch, a dominant-size difference over 0.5 pt,
    a uniform-style bold switch, an all-bold switch, a rightward indent
    over 6 pt on a non-centred line, or a gap over 1.5x the taller line.
    """
    if not continues_list_item(previous, current):
        return False
    return not (
        not current.centred
        and current.bbox[0] > previous.bbox[0] + _INDENT_TOLERANCE_PT
    )


def leaf_extents(visual: VisualLayout) -> list[BBox | None]:
    extents: list[BBox | None] = []
    for leaf in visual.leaves:
        boxes = [entry.bbox for entry in leaf.entries if isinstance(entry, VisualLine)]
        extents.append(bbox_union(boxes) if boxes else None)
    return extents


def _not_overlapping(previous: ParagraphLine, current: ParagraphLine) -> bool:
    prev_height = previous.bbox[3] - previous.bbox[1]
    cur_height = current.bbox[3] - current.bbox[1]
    gap = current.bbox[1] - previous.bbox[3]
    return gap >= -_FLOW_OVERLAP_FACTOR * max(1.0, min(prev_height, cur_height))


def vote_block_centred(lines: Sequence[ParagraphLine]) -> list[ParagraphLine]:
    """Assign block-voted centring per contiguous same-style/same-pitch block.

    Splits ``lines`` wherever consecutive fragments vertically overlap or fail
    :func:`_same_style_and_pitch`. In any multi-line block where at most half
    of the lines sit centred, clears ``centred`` on every line so an isolated
    short hanging line inside a left-aligned list or paragraph does not flip
    to centred; never promotes a non-centred line to centred.
    """
    voted_lines: list[ParagraphLine] = []
    block: list[ParagraphLine] = []

    def _commit() -> None:
        if len(block) > 1:
            centred_count = sum(1 for line in block if line.centred)
            if centred_count * 2 > len(block):
                voted_lines.extend(block)
            else:
                voted_lines.extend(replace(line, centred=False) for line in block)
        else:
            voted_lines.extend(block)
        block.clear()

    for current in lines:
        if block and not (
            _not_overlapping(block[-1], current)
            and _same_style_and_pitch(block[-1], current)
        ):
            _commit()
        block.append(current)
    _commit()
    return voted_lines


def paragraph_lines(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    *,
    visual: VisualLayout | None = None,
) -> dict[tuple[int, int], ParagraphLine]:
    """Paragraph evidence for every prose fragment, keyed by flow position."""
    visual = visual if visual is not None else build_visual_layout(analysis, flow)
    lines: dict[tuple[int, int], ParagraphLine] = {}
    for leaf_no, (leaf, extent) in enumerate(
        zip(visual.leaves, leaf_extents(visual), strict=True)
    ):
        positions: list[int] = []
        run: list[ParagraphLine] = []

        def _commit_run(
            current_leaf: int = leaf_no,
            current_positions: list[int] = positions,
            current_run: list[ParagraphLine] = run,
        ) -> None:
            for pos, line in zip(
                current_positions, vote_block_centred(current_run), strict=True
            ):
                lines[(current_leaf, pos)] = line
            current_positions.clear()
            current_run.clear()

        for position, entry in enumerate(leaf.entries):
            if not isinstance(entry, VisualLine):
                _commit_run()
                continue
            positions.append(position)
            run.append(visual_paragraph_line(entry, extent))
        _commit_run()
    return lines


def visual_paragraph_line(line: VisualLine, extent: BBox | None) -> ParagraphLine:
    return ParagraphLine(
        line.bbox,
        line.size,
        line.all_bold,
        line.uniform_bold,
        flow_centred(line.bbox, extent),
        line.size_is_estimated,
    )


def join_wrapped_lines(
    first: str,
    second: str,
    evidence: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE,
) -> str:
    """Join two lines of one paragraph, closing up a hyphenated word break.

    :func:`line_join` decides the hyphen: ``exam-`` / ``ple`` becomes
    ``example``, ``2019-`` / ``2020`` becomes ``2019-2020`` and ``pre-`` /
    ``and`` stays ``pre- and``. A hyphen that follows whitespace or punctuation
    is a literal character and the lines are joined by a space.

    Args:
        first: The earlier line of the paragraph.
        second: The following line of the same paragraph.
        evidence: The document's word evidence for its line-end breaks.

    Returns:
        The joined text.
    """
    head = first.rstrip()
    tail = second.strip()
    join = line_join(head, tail, evidence)
    if join is LineJoin.DROP_HYPHEN:
        return f"{replace_last_visible(head, '')}{tail}"
    if join is LineJoin.KEEP_HYPHEN:
        if strip_script_markup(head).endswith(SOFT_HYPHEN):
            head = replace_last_visible(head, "-")
        return head + tail
    if join is LineJoin.JOIN:
        return f"{head}{wrapped_line_break(head, tail)}{tail}"
    return f"{head}{wrapped_line_space(head, tail)}{tail}"


def flow_joinable(
    previous: ParagraphLine,
    current: ParagraphLine,
    *,
    list_item: bool = False,
) -> bool:
    """Return whether two flow fragments join into one paragraph.

    Applies :func:`continues_list_item` when ``list_item`` is True and
    :func:`continues_paragraph` otherwise, rejecting vertically overlapping
    fragments in both cases.
    """
    if not _not_overlapping(previous, current):
        return False
    if list_item:
        return continues_list_item(previous, current)
    return continues_paragraph(previous, current)


__all__ = [
    "SIZE_MISMATCH_PT",
    "ParagraphLine",
    "continues_list_item",
    "continues_paragraph",
    "flow_centred",
    "flow_joinable",
    "join_wrapped_lines",
    "leaf_extents",
    "paragraph_lines",
    "visual_paragraph_line",
    "vote_block_centred",
    "word_paragraph_line",
]
