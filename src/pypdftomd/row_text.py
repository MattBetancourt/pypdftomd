"""Row-text eligibility checks shared by heading nomination and flow routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.reading_order import terminal_results
from pypdftomd.visual_lines import direction_vote, valid_bbox

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.page_model import (
        Char,
        PageAnalysis,
        RegionResult,
        Span,
        Word,
    )

_RUN_GAP_PT: Final = 15.0


@dataclass(frozen=True, slots=True)
class FlowIndex:
    words: dict[int, Word]
    spans: dict[int, Span]
    chars: tuple[Char, ...]
    char_runs: dict[int, str]
    leaves: list[RegionResult]
    directions: dict[int, tuple[float, float]]
    source_words: dict[int, tuple[int, ...]]


def build_flow_index(analysis: PageAnalysis) -> FlowIndex:
    spans = {span.id: span for span in analysis.geometry.spans}
    runs: dict[int, list[Char]] = {}
    for char in analysis.geometry.chars:
        runs.setdefault(char.span_id, []).append(char)
    char_runs = {
        span_id: "".join(char.text for char in owned) for span_id, owned in runs.items()
    }
    return FlowIndex(
        {word.id: word for word in analysis.text.words},
        spans,
        analysis.geometry.chars,
        char_runs,
        terminal_results(analysis.results),
        {line.id: line.direction for line in analysis.geometry.lines},
        {line.id: line.word_ids for line in analysis.text.lines},
    )


def gap_cells(words: Sequence[Word]) -> int:
    ordered = sorted(words, key=lambda word: (word.bbox[0], word.id))
    cells = 1 if ordered else 0
    for previous, current in zip(ordered, ordered[1:], strict=False):
        if current.bbox[0] - previous.bbox[2] > _RUN_GAP_PT:
            cells += 1
    return cells


def space_cells(index: FlowIndex, words: Sequence[Word]) -> int | None:
    ordered = sorted(words, key=lambda word: (word.bbox[0], word.id))
    if len(ordered) < 2:
        return 1 if ordered else 0
    cells = 1
    for previous, current in zip(ordered, ordered[1:], strict=False):
        evidence = _raw_gap(index, previous, current)
        if evidence is None:
            return None
        if evidence:
            cells += 1
    return cells


def _raw_gap(index: FlowIndex, previous: Word, current: Word) -> bool | None:
    if previous.line_id != current.line_id:
        # The visual assembler inserts one display separator between distinct
        # source pieces; source boundaries alone are not multiple-space cells.
        return False
    if not previous.char_ids or not current.char_ids:
        return None
    first, last = max(previous.char_ids), min(current.char_ids)
    if not (0 <= first < last < len(index.chars)):
        return None
    between = "".join(char.text for char in index.chars[first + 1 : last])
    if any(not character.isspace() for character in between):
        return None
    return len(between) >= 2


def row_text_eligible(
    index: FlowIndex, words: Sequence[Word], positions: dict[int, int]
) -> bool:
    if not words:
        return False
    if len({word.line_id for word in words}) != 1:
        return False
    ordered = sorted(words, key=lambda word: positions.get(word.id, word.id))
    starts = [positions.get(word.id, word.id) for word in ordered]
    if any(
        following - first != 1
        for first, following in zip(starts, starts[1:], strict=False)
    ):
        return False
    if gap_cells(ordered) != 1:
        return False
    return space_cells(index, ordered) == 1


def row_bypass_reason(index: FlowIndex, words: Sequence[Word]) -> str | None:
    """Rows use the same angle and whole-piece direction eligibility as prose."""
    if any(not valid_bbox(word.bbox) for word in words):
        return "invalid_geometry"
    if any(index.directions.get(word.line_id) != (1.0, 0.0) for word in words):
        return "unsupported_orientation"
    if any(not word.char_ids for word in words):
        return "missing_glyph_provenance"
    if direction_vote([word.text for word in words]).is_rtl:
        return "rtl_majority"
    return None


__all__ = [
    "FlowIndex",
    "build_flow_index",
    "gap_cells",
    "row_bypass_reason",
    "row_text_eligible",
    "space_cells",
]
