"""Monospace code-block grouping and indentation-preserving Markdown formatting."""

from __future__ import annotations

import re
from statistics import median
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union
from pypdftomd.glyphs import strip_script_markup
from pypdftomd.visual_lines import VisualLine, is_monospace_font

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import Char, Span, Word

    CodeEntry = VisualLine | Sequence[Word]

# Vertical gaps above 1.5x line height insert a blank line inside a code block;
# gaps above 3.5x line height split into separate code blocks.
_BLANK_LINE_GAP_FACTOR: Final = 1.5
_MAX_BLOCK_GAP_FACTOR: Final = 3.5
_MAX_INDENT_STEP_HEIGHT: Final = 8.0
_FALLBACK_CHAR_WIDTH_RATIO: Final = 0.6
_MIN_CHAR_WIDTH_PT: Final = 1.0
_BACKTICK_RUN_RE: Final = re.compile(r"`+")


def _box_height(bbox: BBox, size: float) -> float:
    return max(bbox[3] - bbox[1], size, 1.0)


def _round_half_up(value: float) -> int:
    return max(0, int(value + 0.5))


def _group_consecutive(
    eligible: Mapping[int, tuple[BBox, float]],
) -> dict[int, int]:
    groups: list[list[int]] = []
    current: list[int] = []
    prev_pos: int | None = None
    prev_box: BBox | None = None
    prev_size = 0.0
    block_x0 = 0.0
    block_x1 = 0.0
    for pos in sorted(eligible):
        box, size = eligible[pos]
        if prev_pos is not None and prev_box is not None:
            gap = box[1] - prev_box[3]
            height = max(_box_height(prev_box, prev_size), _box_height(box, size))
            overlaps_block = box[0] < block_x1 and box[2] > block_x0
            indent_jump = abs(box[0] - prev_box[0])
            if (
                pos != prev_pos + 1
                or box[1] < prev_box[1]
                or gap > _MAX_BLOCK_GAP_FACTOR * height
                or (
                    not overlaps_block
                    and indent_jump > _MAX_INDENT_STEP_HEIGHT * height
                )
            ):
                if len(current) >= 2:
                    groups.append(current)
                current = [pos]
                block_x0 = box[0]
                block_x1 = box[2]
            else:
                current.append(pos)
                block_x0 = min(block_x0, box[0])
                block_x1 = max(block_x1, box[2])
        else:
            current = [pos]
            block_x0 = box[0]
            block_x1 = box[2]
        prev_pos = pos
        prev_box = box
        prev_size = size
    if len(current) >= 2:
        groups.append(current)
    return {pos: group_id for group_id, group in enumerate(groups) for pos in group}


def _entry_box_and_size(entry: CodeEntry) -> tuple[BBox, float]:
    if isinstance(entry, VisualLine):
        return entry.bbox, entry.size
    return bbox_union([word.bbox for word in entry]), max(word.size for word in entry)


def code_block_groups(
    eligible_lines: Mapping[int, CodeEntry],
) -> dict[int, int]:
    """Group consecutive eligible monospace line/row indices into multi-line code blocks.

    Returns a mapping from sequence index to 0-based group ID for every group
    containing at least two lines. Single isolated monospace lines are omitted.
    """
    boxes: dict[int, tuple[BBox, float]] = {}
    for pos, entry in eligible_lines.items():
        if not isinstance(entry, VisualLine) and not entry:
            continue
        boxes[pos] = _entry_box_and_size(entry)
    return _group_consecutive(boxes)


def code_row_groups(
    eligible_rows: Mapping[int, Sequence[Word]],
) -> dict[int, int]:
    """Group consecutive eligible monospace ``row_text`` row indices into code blocks."""
    boxes: dict[int, tuple[BBox, float]] = {}
    for idx, words in eligible_rows.items():
        if not words:
            continue
        bbox = bbox_union([word.bbox for word in words])
        size = max(word.size for word in words)
        boxes[idx] = (bbox, size)
    return _group_consecutive(boxes)


def words_all_monospace(
    words: Sequence[Word], chars: Sequence[Char], spans: Sequence[Span]
) -> bool:
    """Return whether every non-whitespace character in ``words`` uses a monospace font."""
    seen = False
    for word in words:
        for char_id in word.char_ids:
            char = chars[char_id]
            if not char.text.strip():
                continue
            seen = True
            span = spans[char.span_id]
            if not is_monospace_font(span.font, span.flags):
                return False
    return seen


def _char_width_from_ids(
    char_ids: Sequence[int], sizes: Sequence[float], chars: Sequence[Char]
) -> float:
    widths: list[float] = []
    for char_id in char_ids:
        char = chars[char_id]
        if char.text.strip():
            width = char.bbox[2] - char.bbox[0]
            if width > 0.0:
                widths.append(width)
    if widths:
        return max(float(median(widths)), _MIN_CHAR_WIDTH_PT)
    positive_sizes = [size for size in sizes if size > 0.0]
    if positive_sizes:
        return max(
            float(median(positive_sizes)) * _FALLBACK_CHAR_WIDTH_RATIO,
            _MIN_CHAR_WIDTH_PT,
        )
    return 6.0


def _wrap_fence(rendered: Sequence[str]) -> str:
    body = "\n".join(rendered)
    longest = max(
        (len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(body)), default=0
    )
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{body}\n{fence}"


def _format_code_line(entry: VisualLine, base_x: float, char_width: float) -> str:
    indent = _round_half_up((entry.bbox[0] - base_x) / char_width)
    parts: list[str] = []
    prev_piece = None
    for piece in entry.pieces:
        text = strip_script_markup(piece.text)
        if prev_piece is None:
            parts.append(text)
        elif piece.display_separator == " ":
            gap = piece.bbox[0] - prev_piece.bbox[2]
            spaces = max(1, _round_half_up(gap / char_width)) if gap > 0.0 else 1
            parts.append((" " * spaces) + text)
        else:
            parts.append(piece.display_separator + text)
        prev_piece = piece
    return (" " * indent) + "".join(parts)


def _format_code_row(
    words: Sequence[Word], box: BBox, base_x: float, char_width: float
) -> str:
    indent = _round_half_up((box[0] - base_x) / char_width)
    parts: list[str] = []
    prev_word: Word | None = None
    for word in words:
        text = strip_script_markup(word.text)
        if prev_word is None:
            parts.append(text)
        else:
            gap = word.bbox[0] - prev_word.bbox[2]
            spaces = max(1, _round_half_up(gap / char_width)) if gap > 0.0 else 1
            parts.append((" " * spaces) + text)
        prev_word = word
    return (" " * indent) + "".join(parts)


def format_code_block(entries: Sequence[CodeEntry], chars: Sequence[Char]) -> str:
    """Render consecutive monospace ``VisualLine`` or word-row entries as a fenced code block."""
    geometry = [_entry_box_and_size(entry) for entry in entries]
    base_x = min(box[0] for box, _ in geometry)
    char_ids = [
        char_id
        for entry in entries
        for char_id in (
            entry.char_ids
            if isinstance(entry, VisualLine)
            else [cid for word in entry for cid in word.char_ids]
        )
    ]
    char_width = _char_width_from_ids(
        char_ids,
        [size for _, size in geometry],
        chars,
    )
    rendered: list[str] = []
    for idx, entry in enumerate(entries):
        box, size = geometry[idx]
        if idx > 0:
            prev_box, prev_size = geometry[idx - 1]
            gap = box[1] - prev_box[3]
            height = max(
                _box_height(prev_box, prev_size),
                _box_height(box, size),
            )
            if gap > _BLANK_LINE_GAP_FACTOR * height:
                rendered.append("")
        if isinstance(entry, VisualLine):
            rendered.append(_format_code_line(entry, base_x, char_width))
        else:
            rendered.append(_format_code_row(entry, box, base_x, char_width))
    return _wrap_fence(rendered)


def format_code_rows(row_words: Sequence[Sequence[Word]], chars: Sequence[Char]) -> str:
    """Render consecutive monospace ``row_text`` word rows as a fenced code block."""
    return format_code_block(row_words, chars)
