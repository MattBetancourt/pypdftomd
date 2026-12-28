"""List items: marker grammar, confirmed runs and the lines that start an item."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pypdftomd.glyphs import strip_script_markup

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from pypdftomd.geometry import BBox

# Glyphs that open a list item when whitespace follows. Dashes are absent: a
# dash also opens a line of dialogue, which looks the same. The middle dot is
# also a product sign and a separator between names, so it needs a second
# line of its own to start an item.
_ITEM_BULLETS: Final = "•◦▪▸▶●○■□\uf0b7"
_MIDDLE_DOT: Final = "·"
_BULLET_ITEM_RE: Final = re.compile(rf"^[{_ITEM_BULLETS}]\s+\S")
_MIDDLE_DOT_ITEM_RE: Final = re.compile(rf"^{_MIDDLE_DOT}\s+\S")
_DECIMAL_MARKER_RE: Final = re.compile(r"^(?:\(([0-9]{1,3})\)|([0-9]{1,3})([.)]))\s+\S")
_ORDERED_MARKER_RE: Final = re.compile(
    r"^(?:\(([A-Za-z]+)\)|([A-Za-z]{1,7})[.)])\s+(\S.*)$", re.DOTALL
)
# ``A. Smith, J. Jones``: a line that opens with an initial, a surname and a
# separator, then another initial with a name, is a list of names, not item A.
# The surname follows the marker directly, so a later ``U.S.`` or ``D.C.`` in
# the item's text does not match.
_UPPER: Final = "A-Z\u00c0-\u00d6\u00d8-\u00de"
_NAME_LIST_RE: Final = re.compile(
    rf"^[A-Z]\.\s+(?:[A-Z]\.[\s-]*)*"
    rf"(?:(?:van|von|de|der|den|di|da|del|la|le|du|bin|al|el)\s+)*"
    rf"[{_UPPER}][\w'\u2019-]*\s*(?:,|;|\band\b|&)\s*"
    rf"(?:[{_UPPER}]\.[\s-]*)+[{_UPPER}]"
)
# Members of one run: line distance and indent difference (pt).
_RUN_MAX_LINE_GAP: Final = 12
_RUN_INDENT_TOLERANCE_PT: Final = 8.0
_NESTING_STEP_PT: Final = 12.0
_DECIMAL_KIND: Final = "decimal"


def _roman_value(text: str) -> int | None:
    """Parse a roman numeral (including permissive subtractive forms) to an integer."""
    total = previous = 0
    for char in reversed(text.lower()):
        value = {
            "i": 1,
            "v": 5,
            "x": 10,
            "l": 50,
            "c": 100,
            "d": 500,
            "m": 1000,
        }.get(char)
        if value is None:
            return None
        if value < previous:
            total -= value
        else:
            total += value
            previous = value
    return total if total > 0 else None


def ordered_marker(text: str) -> list[tuple[str, int]]:
    """Split a leading ordered-list marker into its candidate ``(kind, value)`` pairs."""
    match = _ORDERED_MARKER_RE.match(text.lstrip())
    if match is None:
        return []
    body = match[1] or match[2]
    case = "lower" if body.islower() else "upper" if body.isupper() else "mixed"
    interpretations: list[tuple[str, int]] = []
    if len(body) == 1:
        interpretations.append(("alpha-" + case, ord(body.lower()) - ord("a") + 1))
    number = _roman_value(body) if case != "mixed" else None
    if number is not None:
        interpretations.append(("roman-" + case, number))
    return interpretations


def _decimal_marker(text: str) -> list[tuple[str, int]]:
    """Return a leading number marker's ``(kind, value)``; the kind keeps its style."""
    match = _DECIMAL_MARKER_RE.match(text.lstrip())
    if match is None:
        return []
    style = "()" if match[1] else match[3]
    return [(_DECIMAL_KIND + style, int(match[1] or match[2]))]


def _item_marker(text: str) -> list[tuple[str, int]]:
    """Return the ordered marker of a prose line, or none for a list of names.

    A raised affiliation letter after a name (``Smith`` + raised ``a``) is not
    read as text: it does not end the name.
    """
    if _NAME_LIST_RE.match(strip_script_markup(text).lstrip()):
        return []
    return _decimal_marker(text) or ordered_marker(text)


@dataclass(slots=True)
class _OrderedRun:
    kind: str
    next_value: int
    indent: float
    first: int
    last: int


def confirmed_runs(
    markers: Iterable[tuple[int, float, list[tuple[str, int]]]],
) -> set[int]:
    """Return the positions whose ordered markers belong to a run of two or more.

    Members of a run share a kind, count up by one, start within 8 pt of the
    run's first indent and lie at most 12 lines after the previous member. The
    newest matching run is extended first, so an inner run leaves the outer one
    open. Letters and roman numerals start at one, which keeps initials
    (``J. Smith``) out; a number may start anywhere, because a list goes on
    across pages and columns.

    Args:
        markers: ``(position, indent, interpretations)`` in line order.

    Returns:
        The positions of every confirmed member.
    """
    confirmed: set[int] = set()
    runs: list[_OrderedRun] = []
    for position, indent, interpretations in markers:
        runs = [run for run in runs if position - run.last <= _RUN_MAX_LINE_GAP]
        for run in reversed(runs):
            if (
                abs(run.indent - indent) <= _RUN_INDENT_TOLERANCE_PT
                and (run.kind, run.next_value) in interpretations
            ):
                confirmed |= {run.first, position}
                run.next_value += 1
                run.last = position
                break
        else:
            for kind, value in interpretations:
                if value == 1 or kind.startswith(_DECIMAL_KIND):
                    runs.append(
                        _OrderedRun(kind, value + 1, indent, position, position)
                    )
                    break
    return confirmed


def _repeated_middle_dots(dots: Iterable[tuple[int, float]]) -> set[int]:
    """Return the middle-dot lines that have another one within the run limits.

    Args:
        dots: ``(position, indent)`` of each line that starts with ``·``, in
            line order.

    Returns:
        The positions of every line that has a neighbour at most 12 lines away
        and within 8 pt of its indent.
    """
    ordered = list(dots)
    repeated: set[int] = set()
    for index, (position, indent) in enumerate(ordered):
        # Positions are distinct, so no earlier entry can lie within reach.
        for other, other_indent in ordered[max(0, index - _RUN_MAX_LINE_GAP) : index]:
            if (
                position - other <= _RUN_MAX_LINE_GAP
                and abs(other_indent - indent) <= _RUN_INDENT_TOLERANCE_PT
            ):
                repeated |= {position, other}
    return repeated


def list_item_starts(lines: Mapping[int, tuple[str, BBox]]) -> set[int]:
    """Return the positions of the lines that start a list item.

    A bullet glyph followed by whitespace starts an item on its own. The middle
    dot is the exception: it needs a second ``·`` line at one indent within the
    run limits, because it is also a product sign and a name separator. A
    number, letter or roman numeral needs a confirmed run
    (:func:`confirmed_runs`). A dash never starts one, nor does an initial in a
    list of names.

    Args:
        lines: Text and box of each line of one reading-order leaf, keyed by
            position and in line order.

    Returns:
        The positions that open a new paragraph.
    """
    starts = {
        position
        for position, (text, _) in lines.items()
        if _BULLET_ITEM_RE.match(text.lstrip())
    }
    starts |= _repeated_middle_dots(
        (position, box[0])
        for position, (text, box) in lines.items()
        if _MIDDLE_DOT_ITEM_RE.match(text.lstrip())
    )
    starts |= confirmed_runs(
        (position, box[0], _item_marker(text))
        for position, (text, box) in lines.items()
    )
    return starts


def list_nesting_level(indent: float, first_indent: float) -> int:
    """Return the zero-based nesting level for an item at ``indent``.

    Measures the indent past the list's opening item in 12 pt steps, rounding
    halves upward and flooring at zero.
    """
    delta = indent - first_indent
    if delta <= 0.0:
        return 0
    return int(math.floor(delta / _NESTING_STEP_PT + 0.5))


__all__ = [
    "confirmed_runs",
    "list_item_starts",
    "list_nesting_level",
    "ordered_marker",
]
