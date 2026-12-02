# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/paragraphs.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Paragraph joining: wrapped-line join and the paragraph-continuation evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.visual_lines import VisualLine, build_visual_layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import FlowLayout, PageAnalysis, Word
    from pypdftomd.visual_lines import VisualLayout

_WORD = re.compile(r"\b\w+\b")
# Local guard: vertically overlapping fragments never join.
_FLOW_OVERLAP_FACTOR: Final = 0.25
SIZE_MISMATCH_PT: Final = 0.5
# liteparse ``paragraphs.rs`` INDENT_TOLERANCE; the centre tolerance is
# ``projection.rs`` MERGE_TOLERANCE (8 quarter-points).
_INDENT_TOLERANCE_PT: Final = 6.0
_CENTRE_TOLERANCE_PT: Final = 2.0
_BREAK_GAP_FACTOR: Final = 1.5


@dataclass(frozen=True, slots=True)
class ParagraphLine:
    """One fragment's liteparse ``continues_paragraph`` evidence.

    ``size`` is the character-weighted dominant word size (ties go to the
    larger size); ``all_bold`` is liteparse ``line_all_bold`` (every
    non-blank span bold and not monospace); ``uniform_bold`` is the bold
    flag of the single (bold, italic, monospace) style every non-blank span
    shares, else None (``line_uniform_style``); ``centred`` approximates
    ``Anchor::Center`` within the fragment's extent.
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
        weights[key] = weights.get(key, 0) + max(1, len(word.text))
    return max(weights.items(), key=lambda item: (item[1], item[0]))[0]


def flow_centred(box: BBox, extent: BBox | None) -> bool:
    """Approximate liteparse's ``Anchor::Center`` within one extent.

    liteparse votes left/right/centre anchors across a block; lacking that
    projection, a line counts as centred when both edges sit inside the
    extent by more than the indent tolerance and its centre is within the
    anchor tolerance of the extent centre.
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


def continues_paragraph(previous: ParagraphLine, current: ParagraphLine) -> bool:
    """Port liteparse ``continues_paragraph`` (paragraphs.rs L178-L248).

    Breaks on a centred mismatch, a dominant-size difference over 0.5 pt,
    a uniform-style bold switch, an all-bold switch, a rightward indent
    over 6 pt on a non-centred line, or a gap over 1.5x the taller line.
    Flow leaves are regions, so the cross-region rule never applies.
    """
    if previous.centred != current.centred:
        return False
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
    if (
        not current.centred
        and current.bbox[0] > previous.bbox[0] + _INDENT_TOLERANCE_PT
    ):
        return False
    gap = current.bbox[1] - previous.bbox[3]
    height = max(
        previous.bbox[3] - previous.bbox[1], current.bbox[3] - current.bbox[1], 1.0
    )
    return gap <= _BREAK_GAP_FACTOR * height


def leaf_extents(visual: VisualLayout) -> list[BBox | None]:
    extents: list[BBox | None] = []
    for leaf in visual.leaves:
        boxes = [entry.bbox for entry in leaf.entries if isinstance(entry, VisualLine)]
        extents.append(bbox_union(boxes) if boxes else None)
    return extents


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
        for position, entry in enumerate(leaf.entries):
            if not isinstance(entry, VisualLine):
                continue
            lines[(leaf_no, position)] = visual_paragraph_line(entry, extent)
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


def join_wrapped_lines(first: str, second: str) -> str:
    """Join two lines of one paragraph, closing up a hyphenated word break.

    Follows Docling's ``sanitize_text`` (``page_assemble_model.py``): a trailing
    hyphen directly after a letter or digit is dropped when the last word of
    ``first`` and the first word of ``second`` are both alphanumeric, so
    ``exam-`` / ``ple`` becomes ``example``. A hyphen that follows whitespace
    or punctuation is a literal character and the lines are joined by a space.

    Args:
        first: The earlier line of the paragraph.
        second: The following line of the same paragraph.

    Returns:
        The joined text.
    """
    head = first.rstrip()
    tail = second.strip()
    if head.endswith("-") and len(head) > 1 and head[-2].isalnum():
        head_words = _WORD.findall(head)
        tail_words = _WORD.findall(tail)
        if (
            head_words
            and tail_words
            and head_words[-1].isalnum()
            and tail_words[0].isalnum()
        ):
            return f"{head[:-1]}{tail}"
    return f"{head} {tail}"


def flow_joinable(previous: ParagraphLine, current: ParagraphLine) -> bool:
    """Join with liteparse ``continues_paragraph`` plus a local overlap guard.

    Leaves are regions, so paragraphs never cross them; vertically
    overlapping fragments are never joined (local guard).
    """
    prev_height = previous.bbox[3] - previous.bbox[1]
    cur_height = current.bbox[3] - current.bbox[1]
    gap = current.bbox[1] - previous.bbox[3]
    if gap < -_FLOW_OVERLAP_FACTOR * max(1.0, min(prev_height, cur_height)):
        return False
    return continues_paragraph(previous, current)


__all__ = [
    "SIZE_MISMATCH_PT",
    "ParagraphLine",
    "continues_paragraph",
    "flow_centred",
    "flow_joinable",
    "join_wrapped_lines",
    "leaf_extents",
    "paragraph_lines",
    "visual_paragraph_line",
    "word_paragraph_line",
]
