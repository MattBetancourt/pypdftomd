# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/headings.rs and markdown_layout/classify.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Contents-page detection over visual rows.

A page is classified as a contents page when it carries page-number tails that
form a mostly non-decreasing sequence, or opens with a contents title and has
no body paragraphs.

Callers group the page's decoded
:class:`~pypdftomd.page_model.TextLine` objects into rows by vertical
overlap, join each row left to right, and drop rotated lines through
:func:`is_rotated_direction`. A right-aligned page number is usually its own
source line, so whole visual rows are required to pair entries with numbers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from pypdftomd.glyphs import visible_length

if TYPE_CHECKING:
    from collections.abc import Sequence

_DIGITS: Final = frozenset("0123456789")
_ROMAN: Final = frozenset("ivxlcdmIVXLCDM")
# Canonical contents-page title headings.
_TOC_TITLES: Final = frozenset(
    {
        "contents",
        "table of contents",
        "table of content",
        "index",
        "list of figures",
        "list of tables",
        "table of figures",
        "toc",
    }
)
_ASCII_LOWER: Final = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"
)
# Minimum letter count for the body of an arabic-numbered contents entry.
_MIN_ARABIC_ALPHA: Final = 8
# Minimum letter count for the body of a roman-numbered contents entry.
_MIN_ROMAN_ALPHA: Final = 5
_MAX_ARABIC_DIGITS: Final = 4
_ROMAN_LENGTHS: Final = range(2, 7)
_MIN_LEADER_DOTS: Final = 2
# Minimum entry count, arabic-numbered entry count, and monotonic pair ratio.
_MIN_ENTRY_LINES: Final = 4
_MIN_NUMBERED_LINES: Final = 3
_MIN_NONDECREASING_FRACTION: Final = 0.7
# Scan limits for the leading contents-title fallback.
_TITLE_SCAN_MAX_CHARS: Final = 40
_BODY_LINE_MIN_CHARS: Final = 80
_BODY_LINE_MIN_ALPHA_RATIO: Final = 0.3
_BODY_LINES_BEFORE_REJECT: Final = 3
# Angle tolerance (degrees) off the horizontal axes before a line counts as rotated.
_ROTATION_TOLERANCE_DEG: Final = 5.0


def is_rotated_direction(direction: tuple[float, float]) -> bool:
    """Return whether a writing direction is rotated off the horizontal axes.

    ``direction`` is the line's MuPDF writing direction. Both ``0`` and ``180``
    degrees count as horizontal.
    """
    degrees = abs(math.degrees(math.atan2(direction[1], direction[0]))) % 360.0
    return not (
        degrees < _ROTATION_TOLERANCE_DEG
        or 180.0 - _ROTATION_TOLERANCE_DEG <= degrees <= 180.0 + _ROTATION_TOLERANCE_DEG
        or degrees >= 360.0 - _ROTATION_TOLERANCE_DEG
    )


def _separator_start(chars: str, end: int) -> tuple[int, bool]:
    """Walk back over whitespace and ``.`` leaders; report whether a space was seen."""
    start = end
    saw_whitespace = False
    while start > 0:
        char = chars[start - 1]
        if char.isspace():
            saw_whitespace = True
        elif char != ".":
            break
        start -= 1
    return start, saw_whitespace


def toc_entry_arabic_number(text: str, *, require_leader: bool = False) -> int | None:
    """Return the trailing arabic page number of a contents-shaped line, or None.

    Requires an alphabetic body, a separator containing whitespace (so decimals
    such as ``94.2`` fail), and a trailing 1 to 4 digit arabic number. When
    ``require_leader`` is true, the separator must also contain at least two
    leader dots (``..`` or ``. .``).
    """
    stripped = text.strip()
    tail_start = len(stripped)
    while tail_start > 0 and stripped[tail_start - 1] in _DIGITS:
        tail_start -= 1
    tail_length = len(stripped) - tail_start
    if tail_length == 0 or tail_length > _MAX_ARABIC_DIGITS:
        return None
    body_end, saw_whitespace = _separator_start(stripped, tail_start)
    if not saw_whitespace:
        return None
    if require_leader and stripped[body_end:tail_start].count(".") < _MIN_LEADER_DOTS:
        return None
    body = stripped[:body_end]
    if sum(char.isalpha() for char in body) < _MIN_ARABIC_ALPHA:
        return None
    last = next((char for char in reversed(body) if not char.isspace()), "")
    if last in _DIGITS:
        return None
    return int(stripped[tail_start:])


def looks_like_toc_entry(text: str, *, require_leader: bool = False) -> bool:
    """Return whether a line looks like a contents entry with an arabic or roman tail."""
    if toc_entry_arabic_number(text, require_leader=require_leader) is not None:
        return True
    stripped = text.strip()
    tail_start = len(stripped)
    while tail_start > 0 and stripped[tail_start - 1] in _ROMAN:
        tail_start -= 1
    if len(stripped) - tail_start not in _ROMAN_LENGTHS:
        return False
    body_end, saw_whitespace = _separator_start(stripped, tail_start)
    if not saw_whitespace:
        return False
    if require_leader and stripped[body_end:tail_start].count(".") < _MIN_LEADER_DOTS:
        return False
    return sum(char.isalpha() for char in stripped[:body_end]) >= _MIN_ROMAN_ALPHA


def is_toc_title(text: str) -> bool:
    """Return whether a line matches a canonical contents-page title."""
    return text.strip().rstrip(":").translate(_ASCII_LOWER) in _TOC_TITLES


def page_is_toc(lines: Sequence[str]) -> bool:
    """Return whether visual rows form a numbered table of contents.

    Requires at least four contents-shaped lines, at least three with an arabic
    page number, and at least 70 percent of adjacent page-number pairs
    non-decreasing.
    """
    numbers: list[int] = []
    entry_lines = 0
    for text in lines:
        number = toc_entry_arabic_number(text)
        if number is not None:
            numbers.append(number)
            entry_lines += 1
        elif looks_like_toc_entry(text):
            entry_lines += 1
    if entry_lines < _MIN_ENTRY_LINES or len(numbers) < _MIN_NUMBERED_LINES:
        return False
    nondecreasing = sum(
        following >= previous
        for previous, following in zip(numbers, numbers[1:], strict=False)
    )
    return nondecreasing / (len(numbers) - 1) >= _MIN_NONDECREASING_FRACTION


def _has_contents_title(lines: Sequence[str]) -> bool:
    """Return whether the page opens with a contents title and has no body prose."""
    saw_title = False
    body_lines = 0
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if not saw_title:
            if is_toc_title(text):
                saw_title = True
                continue
            if visible_length(text) > _TITLE_SCAN_MAX_CHARS:
                break
        elif visible_length(text) >= _BODY_LINE_MIN_CHARS:
            # Dot-leader fragments are layout, not body paragraphs.
            if (
                sum(char.isalpha() for char in text) / visible_length(text)
                < _BODY_LINE_MIN_ALPHA_RATIO
            ):
                continue
            body_lines += 1
            if body_lines >= _BODY_LINES_BEFORE_REJECT:
                saw_title = False
                break
    return saw_title


def page_is_contents(lines: Sequence[str]) -> bool:
    """Return whether a page is a contents page, by tails or by its title.

    ``lines`` are the page's visual-row texts in reading order, each row joined
    left to right, rotated lines removed.
    """
    return page_is_toc(lines) or _has_contents_title(lines)
