"""Numbered heading sequences across the selected document.

Ports the numbering-hierarchy branch of pdf-inspector
``classify_heading_sequences`` (``src/markdown/heading.rs`` L329-L504 at
``ef52f77``): numbered lines of one visual style whose numbers are parent
and child (``2.2`` and ``2.2.1``), set apart from each other, are section
headings even when no line-local rule sees them. The evidence spans pages,
so it is collected before page dispatch from the font-statistics read.

Departures from the peer, each recorded in ``docs/decisions.md``:

- The number parser also accepts a bare decimal number of two or more
  components (``2.2.1 Title``). This extends ``parse_numbering`` (heading.rs
  L156-L181) as pdf-inspector's own ``starts_with_numbering_prefix``
  (``analysis.rs`` L220-L245, which states it mirrors that parser) does.
- The peer's ``excluded_lines`` input (wrapped bold paragraphs, chart labels
  and tagged non-heading roles) does not exist before page analysis; the
  page classifier applies its paragraph-break, veto and list-member guards
  instead, and never promotes a row of a ``chart`` region (the candidate
  side of the peer's chart-label exclusion). The peer's wrapped-bold merge pre-step
  (``merge_wrapped_bold_heading_groups``, ``convert.rs`` L331 and
  L787-L795) is skipped for the same reason.
- The heading level is the bold-path level, not the peer's numbering depth
  (``sequence_level``, heading.rs L310-L321). Levels here derive from the
  document's size tiers, and a depth level equals or outranks a sized
  parent (a title tier pushes ``2.2 Methods`` to the level ``2.2.1`` has by
  depth); the source-built control is
  ``test_numbered_subheading_ranks_below_its_sized_parents``.
- The displaced-sidebar branch (heading.rs L394-L504) is ported by
  :func:`find_sidebar_headings` with every guard. The peer groups the
  document's lines by baseline across columns and premerges wrapped bold
  lines there; that cross-column row grouping is not an input here, so the
  same premerge runs over MuPDF's native line order (see
  :func:`find_sidebar_headings` and the decision "Promote displaced sidebar
  labels from a document-wide sidebar style").
"""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from pypdftomd.page_model import SequenceHeading, SidebarHeading
from pypdftomd.text_lines import is_bold_font

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# pdf-inspector heading.rs L18-L21.
_X_BUCKET_POINTS: Final = 24.0
_MIN_FONT_RATIO: Final = 0.72
_MAX_SEQUENCE_DENSITY_PERCENT: Final = 20
_MIN_SEQUENCE_GROUP_CAP: Final = 4
# pdf-inspector heading.rs L427: a numbered line supports a hierarchy at this
# ratio to the body size, or in a bold non-body font.
_SUPPORT_SIZE_RATIO: Final = 1.05
# pdf-inspector heading.rs L204-L211: parent and child are sections, not a
# nested list, on different pages or this many lines apart.
_MIN_SECTION_LINE_DISTANCE: Final = 3
# pdf-inspector heading.rs L19, L449-L477: the displaced-sidebar guards.
_BASELINE_PEER_TOLERANCE: Final = 2.0
# Widens the baseline window one index lookup reads, so float rounding at its
# edge cannot drop a line the exact tolerance test would keep.
_BASELINE_WINDOW_SLACK: Final = 1e-6
_SIDEBAR_BODY_BUCKET_GAP: Final = 4
_SIDEBAR_MIN_POSITION_GAP: Final = 4
_SIDEBAR_SIZE_FLOOR_RATIO: Final = 0.95
_SIDEBAR_MIN_SIZE_SPREAD_TENTHS: Final = 4
# pdf-inspector preprocess.rs L102-L126 (the narrow wrapped-bold premerge) and
# convert.rs L518-L543 (the 40 pt left-edge tolerance of the paragraph exclusion).
_WRAP_PITCH_FACTOR: Final = 1.6
# pdf-inspector preprocess.rs L77-L93 (the first branch, same-tier heading lines).
_TIER_PITCH_FACTOR: Final = 2.0
_WRAP_MAX_WORDS: Final = 20
_WRAP_MAX_X_DIFFERENCE: Final = 40.0
_WRAP_TERMINAL_PUNCTUATION: Final = (".", ":", ";", "!", "?")
# pdf-inspector convert.rs L408-L454, L518-L543 and analysis.rs L494-L523: a
# wrapped bold paragraph of body-size lines is excluded from the sidebar rule.
_PARAGRAPH_BOLD_MIN_RATIO: Final = 0.95
_PARAGRAPH_BOLD_MAX_RATIO: Final = 1.2
_PARAGRAPH_BOLD_MIN_LINES: Final = 3
_PARAGRAPH_BOLD_MIN_WORDS: Final = 20
_PARAGRAPH_GAP_SAMPLES: Final = 5
# pdf-inspector heading.rs L255-L258 (``complete_sidebar_label``).
_SIDEBAR_CONTINUATION_WORDS: Final = frozenset(
    "a an and as at by for from in of on or the to with".split()
)
# Bits of a SidebarHeadingAccumulator record. The first three describe a single
# line (the tiers and the premerge tail test read them); the rest describe a
# unit, a single line or a joined range of lines.
_LINE_FIRST_LOWER: Final = 1 << 0
_LINE_HAS_ALPHA: Final = 1 << 1
_LINE_FIRST_BOLD: Final = 1 << 2
_UNIT_ALL_BOLD: Final = 1 << 3
_UNIT_MOSTLY_BOLD: Final = 1 << 4
_UNIT_UNIFORM_BOLD: Final = 1 << 5
_UNIT_ENDS_TERMINAL: Final = 1 << 6
_UNIT_LAST_CONTINUATION: Final = 1 << 7
# Set only for a bold title-like unit, the only kind whose gap is read.
_UNIT_INTERNAL_GAP: Final = 1 << 8
_UNIT_DOMINANT_NONFINITE: Final = 1 << 9
# Set with the bit above when the size was infinite (OverflowError), not NaN.
_UNIT_DOMINANT_INFINITE: Final = 1 << 10
# Every word-count test is a threshold at 20, so a count clamped here is exact.
_MAX_RECORDED_WORDS: Final = 255
_NUMBER_DELIMITERS: Final = ".):"
_NUMBER_CHARS: Final = "0123456789."
_ROMAN_VALUES: Final = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
# pdf-inspector classify.rs L8-L27.
_CAPTION_PREFIXES: Final = (
    "Figura ",
    "Fig. ",
    "Fig ",
    "Tabela ",
    "Source:",
    "Fonte:",
    "Source ",
    "Fonte ",
    "Note:",
    "Nota:",
    "Chart ",
    "Gráfico ",
    "Graph ",
    "Diagram ",
    "Image ",
    "Imagem ",
    "Photo ",
    "Foto ",
)
_BULLET_MARKERS: Final = ("• ", "● ", "○ ", "◦ ", "- ", "* ")
_MATH_OPERATORS: Final = "=<>≤≥≪≫≈≠±∑∫√∝"
# pdf-inspector analysis.rs L263-L266 and L384-L385.
_MINOR_WORDS: Final = frozenset(
    (
        "a",
        "an",
        "the",
        "of",
        "and",
        "or",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "as",
        "is",
        "are",
        "that",
        "than",
        "into",
    )
)
_DANGLING_TAILS: Final = frozenset(
    ("equals", "denotes", "implies", "satisfies", "signifies")
)


@dataclass(frozen=True, slots=True)
class SequenceItem:
    """One non-blank span of a line: text, font, size, boldness and left edge.

    ``axis_size`` is the span's larger text-matrix axis size and ``width`` its
    horizontal extent; 0.0 means unset.
    """

    text: str
    font: str
    size: float
    bold: bool
    x: float
    axis_size: float = 0.0
    width: float = 0.0


@dataclass(frozen=True, slots=True)
class SequenceLine:
    """One text line of the selected document, in reading order.

    ``y`` is the line's baseline; 0.0 means unset.
    """

    page_number: int
    items: tuple[SequenceItem, ...]
    y: float = 0.0

    @property
    def text(self) -> str:
        """The line's text as its spans spell it."""
        return "".join(item.text for item in self.items).strip()


def _is_digits(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _weight(item: SequenceItem) -> int:
    return max(len(item.text.strip()), 1)


def dominant_font(items: Sequence[SequenceItem]) -> str:
    """Character-weighted font of a line; ties go to the smaller name.

    pdf-inspector heading.rs L44-L56.
    """
    if len(items) == 1:
        return items[0].font
    weights: dict[str, int] = {}
    for item in items:
        weights[item.font] = weights.get(item.font, 0) + _weight(item)
    return min(weights, key=lambda font: (-weights[font], font)) if weights else ""


def _x_bucket_of(x: float) -> int:
    return math.floor(x / _X_BUCKET_POINTS + 0.5)


def x_bucket(items: Sequence[SequenceItem]) -> int:
    """The line's left edge in 24 pt buckets (pdf-inspector heading.rs L18)."""
    return _x_bucket_of(items[0].x)


def _dominant_size(items: Sequence[SequenceItem], *, axis: bool = False) -> float:
    """Character-weighted size in tenths of a point; ties go to the larger.

    pdf-inspector heading.rs L65-L78. With ``axis``, each item's larger-axis
    size is read (the ``dict`` size where unset).
    """
    if len(items) == 1:
        item = items[0]
        size = (item.axis_size or item.size) if axis else item.size
        return math.floor(size * 10.0 + 0.5) / 10.0
    weights: dict[int, int] = {}
    for item in items:
        size = (item.axis_size or item.size) if axis else item.size
        bucket = math.floor(size * 10.0 + 0.5)
        weights[bucket] = weights.get(bucket, 0) + _weight(item)
    return max(weights, key=lambda bucket: (weights[bucket], bucket)) / 10.0


def mostly_bold(items: Sequence[SequenceItem]) -> bool:
    """Whether bold characters are at least half the line's characters.

    pdf-inspector analysis.rs L755-L761 (``line_is_mostly_bold``).
    """
    total = bold = 0
    for item in items:
        length = len(item.text.strip())
        total += length
        if item.bold:
            bold += length
    return total > 0 and bold * 2 >= total


class _BodyFontWeights:
    """Non-bold character counts per font, one line at a time (heading.rs L80-L97)."""

    __slots__ = ("_weights",)

    def __init__(self) -> None:
        self._weights: dict[str, int] = {}

    def add(self, line: SequenceLine) -> None:
        weights = self._weights
        for item in line.items:
            if not item.bold:
                weights[item.font] = weights.get(item.font, 0) + len(item.text.strip())

    def font(self) -> str | None:
        """The most common font of non-bold characters; ties go to the smaller name."""
        weights = self._weights
        return (
            min(weights, key=lambda font: (-weights[font], font)) if weights else None
        )


class _BodyBucketWeights:
    """Character counts per indent bucket of non-bold lines (heading.rs L99-L119)."""

    __slots__ = ("_weights",)

    def __init__(self) -> None:
        self._weights: dict[int, int] = {}

    def add_non_bold(self, line: SequenceLine) -> None:
        bucket = x_bucket(line.items)
        self._weights[bucket] = self._weights.get(bucket, 0) + len(line.text)

    def add_edge(self, x: float, characters: int) -> None:
        """Count ``characters`` of a non-bold line whose first span starts at ``x``.

        Raises:
            ValueError: ``x`` is NaN.
            OverflowError: ``x`` is infinite.
        """
        bucket = _x_bucket_of(x)
        self._weights[bucket] = self._weights.get(bucket, 0) + characters

    def bucket(self) -> int | None:
        """The indent bucket holding most non-bold characters; ties go to the smaller."""
        weights = self._weights
        return min(weights, key=lambda key: (-weights[key], key)) if weights else None


def _roman_value(token: str) -> int | None:
    """Value of an uppercase I/V/X/L/C numeral (heading.rs L132-L154)."""
    if not token or len(token) > 8 or any(char not in _ROMAN_VALUES for char in token):
        return None
    values = [_ROMAN_VALUES[char] for char in token]
    total = 0
    for position, value in enumerate(values):
        following = values[position + 1] if position + 1 < len(values) else 0
        total += -value if value < following else value
    return total if total > 0 else None


def _decimal_parts(token: str) -> tuple[int, ...] | None:
    parts = token.split(".")
    if all(_is_digits(part) and len(part) <= 3 for part in parts):
        return tuple(int(part) for part in parts)
    return None


def _parse_numbering(text: str) -> tuple[str, tuple[int, ...]] | None:
    """Parse a leading section number into its kind and components.

    pdf-inspector ``parse_numbering`` (heading.rs L156-L181) requires a
    trailing ``.``, ``)`` or ``:`` on the first word. Departure: a bare
    decimal number of two or more components (``2.2.1 Title``) is accepted
    too, extending the parser as ``starts_with_numbering_prefix`` does
    (analysis.rs L220-L245, which mirrors ``parse_numbering``); a bare
    single number stays prose.
    """
    words = text.split()
    if not words:
        return None
    first = words[0]
    token = first.rstrip(_NUMBER_DELIMITERS)
    if not token:
        return None
    delimited = first[-1] in _NUMBER_DELIMITERS
    decimal = _decimal_parts(token)
    if decimal is not None:
        return ("decimal", decimal) if delimited or len(decimal) >= 2 else None
    if not delimited:
        return None
    roman = _roman_value(token)
    return ("roman", (roman,)) if roman is not None else None


def _has_additional_decimal_numbering(text: str) -> bool:
    """Whether a later word is another dotted number (heading.rs L183-L194)."""
    for word in text.split()[1:]:
        start, end = 0, len(word)
        while start < end and word[start] not in _NUMBER_CHARS:
            start += 1
        while end > start and word[end - 1] not in _NUMBER_CHARS:
            end -= 1
        parts = [part for part in word[start:end].split(".") if part]
        if len(parts) >= 2 and all(_is_digits(part) for part in parts):
            return True
    return False


def _is_caption_line(text: str) -> bool:
    """Port pdf-inspector ``is_caption_line`` (classify.rs L4-L65)."""
    if text.startswith(_CAPTION_PREFIXES):
        return True
    lowered = text.lower()
    for prefix in ("figure ", "table "):
        if lowered.startswith(prefix):
            rest = lowered[len(prefix) :].lstrip()
            if rest[:1] in ("(", "#") or _is_digits(rest[:1]):
                return True
    return lowered.startswith("source:")


def _is_list_item(text: str) -> bool:
    """Port pdf-inspector ``is_list_item`` (classify.rs L84-L122)."""
    if text.startswith(_BULLET_MARKERS):
        return True
    lead = text[:5]
    if any(_is_digits(char) for char in lead):
        cuts = [cut for cut in (lead.find("."), lead.find(")")) if cut >= 0]
        if cuts and all(_is_digits(char) for char in lead[: min(cuts)]):
            return True
    if len(text) >= 2 and text[0].isascii() and text[0].isalpha() and text[1] in ".)":
        return True
    return len(text) >= 3 and text[0] == "(" and text[2] == ")"


def _is_toc_entry_line(text: str) -> bool:
    """Port pdf-inspector ``is_toc_entry_line`` (analysis.rs L181-L198)."""
    trimmed = text.rstrip()
    digits = len(trimmed) - len(trimmed.rstrip("0123456789"))
    if digits == 0 or digits > 4:
        return False
    before = trimmed[: len(trimmed) - digits].rstrip()
    return len(before) - len(before.rstrip(".")) >= 3


def _is_equation_number(word: str) -> bool:
    inner = word[1:-1]
    return (
        word[:1] == "(" and word[-1:] == ")" and len(inner) <= 3 and _is_digits(inner)
    )


def _looks_title_case(text: str) -> bool:
    """Port pdf-inspector ``looks_title_case`` (analysis.rs L262-L284)."""
    content = capitalized = 0
    for word in text.split():
        cleaned = "".join(char for char in word if char.isalpha())
        if not cleaned or cleaned.lower() in _MINOR_WORDS:
            continue
        content += 1
        capitalized += cleaned[0].isupper()
    return content == 0 or capitalized == content


def _is_heading_fragment(text: str) -> bool:
    """Port pdf-inspector ``is_heading_fragment`` (analysis.rs L286-L392)."""
    trimmed = text.rstrip()
    words = trimmed.split()
    first_alpha = next((char for char in trimmed if char.isalpha()), "")
    if len(words) <= 2 and first_alpha.islower():
        return True
    pieces = trimmed.split(" ")
    last = pieces[-1]
    if _is_equation_number(last):
        before = pieces[-2] if len(pieces) >= 2 else None
        if before is not None and _is_digits(before) and int(before) <= int(last[1:-1]):
            return True
        if (before is not None and before.endswith((",", ":"))) or any(
            char in _MATH_OPERATORS for char in trimmed
        ):
            return True
    if trimmed.endswith(":") and any(_is_equation_number(word) for word in words):
        return True
    if (
        words
        and not trimmed.endswith((".", "!", "?", ":", ";", ")", "]"))
        and not _looks_title_case(trimmed)
        and _parse_numbering(trimmed) is None
    ):
        tail = words[-1]
        start, end = 0, len(tail)
        while start < end and not tail[start].isalnum():
            start += 1
        while end > start and not tail[end - 1].isalnum():
            end -= 1
        return tail[start:end].lower() in _DANGLING_TAILS
    return False


def _title_like(text: str, *, numbered: bool, bold: bool) -> bool:
    """Port pdf-inspector ``title_like`` (heading.rs L271-L308).

    Every test is a pure predicate that cannot raise and the result is their
    conjunction, so the cheap capitalization test of a plain line runs before
    the text-shape tests that most body lines would otherwise reach.
    """
    words = text.split()
    if (
        not 1 <= len(words) <= 12
        or not 4 <= len(text) <= 140
        or not any(map(str.isalpha, text))
        or text.endswith((".", ",", ";"))
    ):
        return False
    if not numbered and not bold:
        alpha_words = capitalized = 0
        for word in words:
            first = next(filter(str.isalpha, word), "")
            if first:
                alpha_words += 1
                capitalized += first.isupper()
        if capitalized * 2 < max(alpha_words, 1):
            return False
    if (
        text.startswith(_BULLET_MARKERS)
        or _is_caption_line(text)
        or _is_toc_entry_line(text)
        or _is_heading_fragment(text)
    ):
        return False
    return numbered or not _is_list_item(text)


def sequence_numbering(text: str, *, bold: bool) -> tuple[str, tuple[int, ...]] | None:
    """Return a title-like numbered line's number kind and components.

    The peer's text gates on a numbered candidate (heading.rs L359-L368):
    no second dotted number later in the line (a table row) and
    ``title_like``.

    Args:
        text: The line's text.
        bold: Whether most of the line's characters are bold.

    Returns:
        ``("decimal" | "roman", components)``, or None when the line is not
        a numbered heading candidate.
    """
    stripped = text.strip()
    numbering = _parse_numbering(stripped)
    if numbering is None or _has_additional_decimal_numbering(stripped):
        return None
    return numbering if _title_like(stripped, numbered=True, bold=bold) else None


@dataclass(slots=True)
class _Spread:
    """Where a set of numbered lines sit: page counts and line-index extremes."""

    pages: dict[int, int]
    total: int
    first: int
    last: int

    def partners(self, page_number: int, index: int) -> bool:
        """Whether one of these lines is set apart from the given line.

        True when any sits on another page, else when any is at least
        ``_MIN_SECTION_LINE_DISTANCE`` lines away on this page.
        """
        if self.total > self.pages.get(page_number, 0):
            return True
        return (
            index - self.first >= _MIN_SECTION_LINE_DISTANCE
            or self.last - index >= _MIN_SECTION_LINE_DISTANCE
        )


def _spread(entries: Sequence[tuple[int, int]]) -> _Spread:
    pages: dict[int, int] = {}
    for page_number, _ in entries:
        pages[page_number] = pages.get(page_number, 0) + 1
    indexes = [index for _, index in entries]
    return _Spread(pages, len(indexes), min(indexes), max(indexes))


def _supported_numbers(
    supported: Sequence[tuple[int, int, str, tuple[int, ...]]],
) -> set[tuple[int, str, tuple[int, ...]]]:
    """Return the ``(page, kind, parts)`` of lines with a hierarchy partner.

    ``supported`` holds ``(page, line index, kind, parts)`` of one style
    group. Two lines partner when their numbers are of one kind, one a
    proper prefix of the other, and they are set apart (different pages or
    three lines apart). Lines are bucketed by number and each bucket is
    compared with the merged lines of its ancestor and descendant numbers,
    so the work is linear in the lines and their number depth rather than
    quadratic in the lines.
    """
    buckets: dict[tuple[str, tuple[int, ...]], list[tuple[int, int]]] = {}
    for page_number, index, kind, parts in supported:
        buckets.setdefault((kind, parts), []).append((page_number, index))
    ancestors: dict[tuple[str, tuple[int, ...]], list[tuple[int, int]]] = {}
    descendants: dict[tuple[str, tuple[int, ...]], list[tuple[int, int]]] = {}
    for (kind, parts), entries in buckets.items():
        for length in range(1, len(parts)):
            parent = (kind, parts[:length])
            if parent in buckets:
                ancestors.setdefault((kind, parts), []).extend(buckets[parent])
                descendants.setdefault(parent, []).extend(entries)
    supported_numbers: set[tuple[int, str, tuple[int, ...]]] = set()
    for relatives in (ancestors, descendants):
        for bucket, others in relatives.items():
            spread = _spread(others)
            kind, parts = bucket
            for page_number, index in buckets[bucket]:
                if spread.partners(page_number, index):
                    supported_numbers.add((page_number, kind, parts))
    return supported_numbers


_Style = tuple[str, int | None, bool]
_Numbering = tuple[str, tuple[int, ...]]


class HeadingSequenceAccumulator:
    """Collect the evidence of :func:`find_heading_sequences` one line at a time.

    Retains the numbered candidates in full (page, line index, size, style and
    number), the unnumbered ones as counts per style and size, the non-bold
    characters per font and the line total, but no line, text or span. Equal
    styles share one tuple, so each candidate holds a reference to it rather
    than a copy. The body size is needed only at :meth:`finish`, which applies
    the size floor that :func:`find_heading_sequences` applies per candidate.
    The caller sets ``failed`` when :meth:`add` raises; the result is then
    unusable.
    """

    __slots__ = ("_fonts", "_lines", "_numbered", "_plain", "_styles", "failed")

    def __init__(self) -> None:
        self.failed = False
        self._fonts = _BodyFontWeights()
        self._lines = 0
        self._numbered: list[tuple[int, int, float, _Style, _Numbering]] = []
        self._plain: Counter[tuple[_Style, float]] = Counter()
        self._styles: dict[_Style, _Style] = {}

    def add(self, line: SequenceLine) -> None:
        """Take the next line of the selected pages, in reading order."""
        items = line.items
        if not items:
            return
        index = self._lines
        self._lines += 1
        self._fonts.add(line)
        size = _dominant_size(items)
        text = line.text
        bold = mostly_bold(items)
        parsed = _parse_numbering(text)
        numbering = None
        if parsed is None:
            if not _title_like(text, numbered=False, bold=bold):
                return
        elif not _has_additional_decimal_numbering(text) and _title_like(
            text, numbered=True, bold=bold
        ):
            numbering = parsed
        else:
            return
        bucket: int | None
        try:
            bucket = _x_bucket_of(items[0].x)
        except (ValueError, OverflowError):
            # A non-finite left edge fails at finish, and only for a line that
            # the size floor keeps, as it did per candidate.
            bucket = None
        style = (dominant_font(items), bucket, bold)
        style = self._styles.setdefault(style, style)
        if numbering is None:
            self._plain[(style, size)] += 1
        else:
            self._numbered.append((line.page_number, index, size, style, numbering))

    def finish(self, base_size: float) -> frozenset[SequenceHeading]:
        """Return the supported numbered lines for the document's body size."""
        if base_size <= 0 or not self._lines:
            return frozenset()
        floor = base_size * _MIN_FONT_RATIO
        cap = max(
            self._lines * _MAX_SEQUENCE_DENSITY_PERCENT // 100,
            _MIN_SEQUENCE_GROUP_CAP,
        )
        body_font = self._fonts.font()
        members: dict[_Style, int] = {}
        for (style, size), count in self._plain.items():
            if size >= floor:
                _require_bucket(style)
                members[style] = members.get(style, 0) + count
        groups: dict[_Style, list[tuple[int, int, float, _Numbering]]] = {}
        for page_number, index, size, style, numbering in self._numbered:
            if size >= floor:
                _require_bucket(style)
                groups.setdefault(style, []).append(
                    (page_number, index, size, numbering)
                )
        found: set[SequenceHeading] = set()
        for style, group in groups.items():
            font, bucket, bold = style
            if bucket is None or not 2 <= len(group) + members.get(style, 0) <= cap:
                continue
            supported = [
                (page_number, index, *numbering)
                for page_number, index, size, numbering in group
                if size >= base_size * _SUPPORT_SIZE_RATIO
                or (bold and font != body_font)
            ]
            for page_number, kind, parts in _supported_numbers(supported):
                found.add(SequenceHeading(page_number, kind, parts, font, bold, bucket))
        return frozenset(found)


def _require_bucket(style: _Style) -> None:
    if style[1] is None:
        raise ValueError("a candidate line's left edge is not a finite number")


def find_heading_sequences(
    lines: Sequence[SequenceLine], base_size: float
) -> frozenset[SequenceHeading]:
    """Return the numbered lines a numbering hierarchy supports as headings.

    Candidates are title-like lines of at least 0.72x the body size, grouped
    by visual style (dominant font, 24 pt indent bucket, majority boldness).
    A group larger than a fifth of the document's lines (at least four) is
    skipped. Within a group, two numbered lines of one kind support each
    other when each is at least 1.05x the body size or bold in a non-body
    font, one number is a proper prefix of the other, and they sit on
    different pages or at least three lines apart. This is
    :class:`HeadingSequenceAccumulator` over ``lines``.

    Args:
        lines: Text lines of the selected pages, in reading order.
        base_size: Document body font size in points.

    Returns:
        The supported lines, identified by page, number and style.
    """
    accumulator = HeadingSequenceAccumulator()
    for line in lines:
        accumulator.add(line)
    return accumulator.finish(base_size)


class _TextLine(Protocol):
    """A line with its spans and text, as :class:`SequenceLine` has them."""

    @property
    def items(self) -> Sequence[SequenceItem]: ...

    @property
    def text(self) -> str: ...


class HeadingTiers:
    """The first-item sizes that fix the peer's heading tiers, one line at a time.

    Ports pdf-inspector ``compute_heading_tiers`` and ``detect_header_level``
    (analysis.rs L692-L751 and L763-L818 at ``ef52f77``): distinct first-item
    sizes at 1.2x the body size or more form up to four tiers (bold lines at
    1.05x when none do), and a line's level is its tier, a level past the last
    tier at 1.5x, or none. Only the distinct sizes of lines with a letter (and
    of those whose first item is bold) are kept, since the tiers are built
    from the set of sizes.
    """

    __slots__ = ("_alpha_sizes", "_bold_sizes", "_seen")

    def __init__(self) -> None:
        self._alpha_sizes: set[float] = set()
        self._bold_sizes: set[float] = set()
        self._seen = False

    def add(self, size: float, *, bold: bool, alpha: bool) -> None:
        """Take one line: its first item's size and boldness, and whether it has a letter."""
        self._seen = True
        if alpha:
            self._alpha_sizes.add(size)
            if bold:
                self._bold_sizes.add(size)

    def level_function(self, base_size: float) -> Callable[[float, bool], int | None]:
        """Return the level of a line from its first item's size and whether it is mostly bold.

        A line is tier-less when its level is ``None``.

        Raises:
            ZeroDivisionError: ``base_size`` is zero and a line was added.
        """
        if self._seen and base_size == 0:
            raise ZeroDivisionError("float division by zero")
        sizes = sorted(
            (size for size in self._alpha_sizes if size / base_size >= 1.2),
            reverse=True,
        )
        if not sizes:
            sizes = sorted(
                (size for size in self._bold_sizes if size / base_size >= 1.05),
                reverse=True,
            )
        tiers: list[float] = []
        for size in sizes:
            if not any(abs(size - tier) < 0.5 for tier in tiers):
                tiers.append(size)
        tiers = tiers[:4]

        def level(size: float, bold_line: bool) -> int | None:
            ratio = size / base_size
            if ratio < 1.2 and not (ratio >= 1.05 and bold_line and tiers):
                return None
            for number, tier in enumerate(tiers):
                if abs(size - tier) < 0.5:
                    return number + 1
            if ratio < 1.2:
                return None
            if tiers:
                return min(len(tiers) + 1, 4) if ratio >= 1.5 else None
            if ratio >= 2:
                return 1
            if ratio >= 1.5:
                return 2
            return 3 if ratio >= 1.25 else 4

        return level


def heading_level_function(
    lines: Sequence[_TextLine],
    base_size: float,
    size_of: Callable[[SequenceItem], float],
) -> Callable[[_TextLine], int | None]:
    """Return the peer's heading level of a line from the document's size tiers.

    The tiers are those of :class:`HeadingTiers` over ``lines``. ``size_of``
    reads an item's size (its ``dict`` size or its larger-axis size); a line is
    tier-less when its level is ``None``.
    """
    tiers = HeadingTiers()
    for line in lines:
        first = line.items[0]
        tiers.add(
            size_of(first),
            bold=first.bold,
            alpha=any(char.isalpha() for char in line.text),
        )
    level_of = tiers.level_function(base_size)

    def level(line: _TextLine) -> int | None:
        size = size_of(line.items[0])
        # Boldness decides only between 1.05x and 1.2x the body size.
        bold = 1.05 <= size / base_size < 1.2 and mostly_bold(line.items)
        return level_of(size, bold)

    return level


def _continues_sidebar_label(head: SequenceLine, tail: SequenceLine) -> bool:
    """Whether ``tail`` reads as the next line of the all-bold label ``head``.

    The size-free part of the premerge: both lines are bold on one page,
    ``tail`` sits below ``head``, ``head`` has no terminal punctuation and the
    label stays within 20 words (preprocess.rs L102-L126, which has no face or
    left-edge test). The peer joins only a lowercase tail because its baseline
    rows keep the next label's first line apart; without them, a tail also
    joins when ``head`` ends in a peer ``complete_sidebar_label`` continuation
    word (``and``, ``of``).
    """
    if head.page_number != tail.page_number or not tail.y > head.y:
        return False
    if not all(item.bold for item in (*head.items, *tail.items)):
        return False
    head_words = head.text.split()
    tail_words = tail.text.split()
    if (
        not head_words
        or not tail_words
        or head.text.endswith(_WRAP_TERMINAL_PUNCTUATION)
        or len(head_words) + len(tail_words) > _WRAP_MAX_WORDS
    ):
        return False
    return (
        tail.text[:1].islower() or head_words[-1].lower() in _SIDEBAR_CONTINUATION_WORDS
    )


def _join_wrap(head: SequenceLine, tail: SequenceLine) -> SequenceLine:
    """Return ``head`` with ``tail``'s spans appended after a joining space."""
    return SequenceLine(
        head.page_number, (*head.items, *_wrap_tail_items(tail)), head.y
    )


def _wrap_tail_items(tail: SequenceLine) -> tuple[SequenceItem, ...]:
    """``tail``'s items as a wrap join appends them: the first after a joining space."""
    first, *rest = tail.items
    spaced = SequenceItem(
        f" {first.text.lstrip()}",
        first.font,
        first.size,
        first.bold,
        first.x,
        first.axis_size,
        first.width,
    )
    return (spaced, *rest)


def _axis_size_of(item: SequenceItem) -> float:
    return item.axis_size or item.size


def _complete_sidebar_label(text: str) -> bool:
    """Port pdf-inspector ``complete_sidebar_label`` (heading.rs L244-L269)."""
    trimmed = text.strip()
    words = trimmed.split()
    if trimmed.endswith("-") or (
        words and words[-1].lower() in _SIDEBAR_CONTINUATION_WORDS
    ):
        return False
    # A margin reference such as ``G 02`` is a navigation code.
    return not (
        len(words) == 2
        and len(words[0]) == 1
        and words[0].isalpha()
        and words[1].isascii()
        and words[1].isdigit()
    )


def _sidebar_face(
    line: SequenceLine, bold: bool | None = None
) -> tuple[str, bool] | None:
    """The (dominant font, boldness) of a title-like line; None for other lines.

    Reads no size, no left edge and no document statistic: the line's text
    and spans decide (heading.rs L359-L368, L271-L308), so it never raises.
    ``bold`` is the line's mostly-bold flag when the caller already has it.
    """
    if bold is None:
        bold = mostly_bold(line.items)
    if not _sidebar_title_like(line.text, bold):
        return None
    return (dominant_font(line.items), bold)


def _sidebar_title_like(text: str, bold: bool) -> bool:
    """Whether a line of ``text`` and boldness ``bold`` is title-like (heading.rs L359-L368)."""
    numbered = _parse_numbering(text) is not None
    if numbered and _has_additional_decimal_numbering(text):
        return False
    return _title_like(text, numbered=numbered, bold=bold)


def _sidebar_style(line: SequenceLine) -> tuple[str, int, bool] | None:
    """The (face, x bucket, boldness) of a title-like line; None for other lines.

    The face of :func:`_sidebar_face` plus the line's left-edge bucket, which
    raises on a non-finite left edge.
    """
    face = _sidebar_face(line)
    if face is None:
        return None
    font, bold = face
    return (font, x_bucket(line.items), bold)


def _internal_span_gap(items: Sequence[SequenceItem]) -> bool:
    """Whether a line's own spans leave a gap of a bucket or more (heading.rs L218-L242)."""
    ordered = sorted(items, key=lambda item: item.x)
    return any(
        right.x - (left.x + max(left.width, 0.0)) >= _X_BUCKET_POINTS
        for left, right in zip(ordered, ordered[1:], strict=False)
    )


class SidebarPreCheck:
    """Run :func:`may_have_sidebar_headings` one line at a time.

    A continuation chain runs over consecutive lines of one page number, so
    each line extends only the chains that end at the previous line (at most
    twenty, one per head, since every line adds a word); the units counted are
    the same as for a list of lines, including a page read twice in a row. Per bold (face, indent) pair the count of units on each page is
    kept until it reaches two, then the pair alone. The body face and anchor
    are known only at the end, so :meth:`finish` applies them. ``add`` may
    raise (a non-finite left edge of a non-bold line); the caller sets
    ``failed`` then, and a failed check reads as passing. A bold title-like
    line with such an edge does not raise: it is remembered, and :meth:`finish`
    passes the check for it once there is a body anchor.
    """

    __slots__ = (
        "_buckets",
        "_fonts",
        "_open",
        "_repeated",
        "_seen",
        "_unreadable",
        "failed",
    )

    def __init__(self) -> None:
        self.failed = False
        self._fonts = _BodyFontWeights()
        self._buckets = _BodyBucketWeights()
        self._open: list[SequenceLine] = []
        self._seen: dict[tuple[str, int, int], int] = {}
        self._repeated: set[tuple[str, int]] = set()
        self._unreadable = False

    def add(self, line: SequenceLine) -> None:
        """Take the next line of the selected pages, in reading order."""
        if not line.items:
            return
        self._fonts.add(line)
        bold = mostly_bold(line.items)
        if not bold:
            self._buckets.add_non_bold(line)
        extended: list[SequenceLine] = []
        for unit in self._open:
            if _continues_sidebar_label(unit, line):
                joined = _join_wrap(unit, line)
                self._count(joined)
                extended.append(joined)
        if bold:
            self._count(line)
            extended.append(line)
        self._open = extended

    def _count(self, unit: SequenceLine) -> None:
        try:
            style = _sidebar_style(unit)
        except (ValueError, OverflowError):
            self._unreadable = True
            return
        if style is None:
            return
        font, bucket, bold = style
        if not bold or (font, bucket) in self._repeated:
            return
        key = (font, bucket, unit.page_number)
        count = self._seen.get(key, 0) + 1
        if count >= 2:
            self._repeated.add((font, bucket))
            self._seen.pop(key, None)
        else:
            self._seen[key] = count

    def finish(self) -> bool:
        """Whether a sidebar label could be selected from the lines added."""
        body_bucket = self._buckets.bucket()
        if body_bucket is None:
            return False
        if self._unreadable:
            return True
        body_font = self._fonts.font()
        return any(
            font != body_font and abs(bucket - body_bucket) >= _SIDEBAR_BODY_BUCKET_GAP
            for font, bucket in self._repeated
        )


def may_have_sidebar_headings(lines: Sequence[SequenceLine]) -> bool:
    """Cheap superset test: whether :func:`find_sidebar_headings` could select a label.

    Runs on the trace-free stream (``dict`` sizes), so the caller reads the
    larger-axis sizes only for a document that passes. Every document for which
    :func:`find_sidebar_headings` selects a label, at any sizes and any base
    size, passes here, bar the two corners of the first premerge branch
    below. A group the full rule selects is bold, of two or more
    members, one page and a face other than the body face, at least four
    buckets from the body anchor. This test keeps exactly those guards and
    drops every other one (size filters, spread and fixed-size test, density
    and group caps, spacing, the paragraph exclusion), and removing a guard can
    only add groups. The kept inputs read no size. The body face reads
    non-bold items and the body anchor non-mostly-bold lines, and the peer's
    second premerge branch joins all-bold lines only, so neither depends on
    that branch, sizes or the base size. A member's style (face, bucket,
    boldness, title-likeness) reads spans and text, so it does not depend on
    sizes either. The premerge does depend on sizes (the tier-less condition,
    the same-tier test and the pitch bounds), so every line is tried alone and
    as the head of each prefix of its size-free continuation chain
    (:func:`_continues_sidebar_label`); the full rule's members from that
    branch are among those units, and a unit counted twice only adds.

    The first branch (same-tier heading lines) only joins lines at a heading
    tier, whose first span is 1.05x the body size or more, while every member
    of a selected group is below 0.95x. A join removes lines from the stream
    and never a unit this test counts, since each line is also tried alone.
    Two corners are not covered: a joined line whose style differs from both
    its parts (a regular first line and a mostly bold second one) and whose
    characters are mostly below 0.95x the body size, and a join that moves the
    body anchor, which this test reads from the unmerged stream. Both need a
    multi-line heading at a tier and are accepted as the cost of the cheap
    test; the corpus pre-check count in the sidebar decision measures it.

    Args:
        lines: Text lines of the selected pages in reading order, as for
            :func:`find_sidebar_headings`.

    Returns:
        False only when no sidebar label can be selected at any size.
    """
    pre_check = SidebarPreCheck()
    for line in lines:
        pre_check.add(line)
    return pre_check.finish()


def find_sidebar_headings(
    lines: Sequence[SequenceLine], base_size: float
) -> frozenset[SidebarHeading]:
    """Return the displaced-sidebar labels a repeated sidebar style supports.

    Ports the displaced-sidebar branch of pdf-inspector
    ``classify_heading_sequences`` (heading.rs L394-L504). Candidates are
    title-like lines of at least 0.72x the body size, grouped by visual style
    (dominant face, majority boldness, 24 pt indent bucket); consecutive
    same-tier heading lines and a wrapped bold label are first joined into
    one line (the peer's premerge, preprocess.rs L77-L126).
    A group is a sidebar when all of these hold:

    - it has two to ``max(4, 20% of the lines)`` members, and all candidates
      together are at most 20% of the lines (the lines of a wrapped bold
      paragraph, convert.rs L408-L454, are not lines here);
    - it is bold in a face other than the body face;
    - its members share one page and sit at least four lines apart;
    - its indent is at least four buckets from the body indent;
    - every member is below 0.95x the body size;
    - the sizes spread by at least 0.4 pt, or the labels are fixed-size,
      at least two are distinct and each is complete with no companion on
      its baseline.

    The lines go through a :class:`SidebarHeadingAccumulator`, which the
    pre-pass feeds one line at a time instead.

    Args:
        lines: Text lines of the selected pages, in reading order, with
            larger-axis sizes and baselines.
        base_size: Document body font size in points (the heading-only base
            where available).

    Returns:
        The supported labels, identified by page, text, face and indent.

    Raises:
        ValueError: a unit (a line or its merged wrapped lines) outside a
            wrapped bold paragraph has a NaN dominant size, whatever its size
            or face; a candidate has a NaN left edge; or a unit that is not
            mostly bold has a NaN left edge.
        OverflowError: the same with an infinite value.
    """
    accumulator = SidebarHeadingAccumulator()
    for line in lines:
        accumulator.add(line)
    return accumulator.finish(base_size)


# A unit's record: word count (clamped), unit and line bits, text length,
# dominant larger-axis size, face id (-1 when not title-like) and text slot
# (-1 when the face is not bold).
_UnitRecord = tuple[int, int, int, float, int, int]


def _unit_bold_flags(all_bold: bool, uniform: bool, total: int, bold: int) -> int:
    """A unit's boldness bits from its items' boldness and stripped character counts.

    Mostly bold is :func:`mostly_bold`'s test on the counts; for an all-bold
    unit that is whether its text is non-empty, as blank items strip to
    nothing. ``uniform`` is read only for an all-bold unit.
    """
    flags = 0
    if all_bold:
        flags |= _UNIT_ALL_BOLD | (_UNIT_UNIFORM_BOLD if uniform else 0)
    if total > 0 and bold * 2 >= total:
        flags |= _UNIT_MOSTLY_BOLD
    return flags


class _LineParts:
    """The features of a line that a joined range sums or concatenates.

    A wrap join (:func:`_join_wrap`) keeps every item's stripped text, size,
    larger-axis size and boldness, and puts one space between the head's span
    text and the tail's left-stripped first span text, so a joined range's
    character counts and size weights are the sums of its lines' and its word
    count is the sum of theirs. ``size_error`` is the error type the first
    non-finite size raises; the size weights stop there, as
    :func:`_dominant_size` does.
    """

    __slots__ = ("all_bold", "bold", "raw", "size_error", "sizes", "total")

    def __init__(self, items: tuple[SequenceItem, ...]) -> None:
        self.raw = "".join([item.text for item in items])
        self.total = self.bold = 0
        self.all_bold = True
        self.sizes: dict[int, int] = {}
        self.size_error: type[ValueError] | type[OverflowError] | None = None
        sizes = self.sizes
        for item in items:
            length = len(item.text.strip())
            self.total += length
            if item.bold:
                self.bold += length
            else:
                self.all_bold = False
            if self.size_error is None:
                try:
                    bucket = math.floor((item.axis_size or item.size) * 10.0 + 0.5)
                except (ValueError, OverflowError) as error:
                    self.size_error = type(error)
                    continue
                sizes[bucket] = sizes.get(bucket, 0) + max(length, 1)


class _OpenRange:
    """A feasible range of lines that ends at the latest line and may still grow.

    It keeps the joined range's items and span text and the summed features
    of :class:`_LineParts`; ``uniform`` is whether every item so far is within
    half a point of the head's first larger-axis size, kept while the range
    is all bold (the only case that reads it).
    """

    __slots__ = (
        "all_bold",
        "bold",
        "first_axis",
        "head",
        "items",
        "page_number",
        "raw",
        "records",
        "size_error",
        "sizes",
        "total",
        "uniform",
        "words",
        "y",
    )

    def __init__(
        self,
        head: int,
        line: SequenceLine,
        parts: _LineParts,
        words: int,
        uniform: bool,
    ) -> None:
        self.head = head
        self.page_number = line.page_number
        self.y = line.y
        self.items = line.items
        self.first_axis = _axis_size_of(line.items[0])
        self.words = words
        self.raw = parts.raw
        self.total = parts.total
        self.bold = parts.bold
        self.all_bold = parts.all_bold
        self.uniform = uniform
        self.sizes = parts.sizes
        self.size_error = parts.size_error
        self.records: list[_UnitRecord] = []

    def extend(
        self,
        tail: SequenceLine,
        tail_items: tuple[SequenceItem, ...],
        tail_raw: str,
        parts: _LineParts,
        words: int,
    ) -> None:
        """Join ``tail`` as :func:`_join_wrap` does; ``tail_items`` are its joined items."""
        self.items = (*self.items, *tail_items)
        self.raw += tail_raw
        self.words += words
        self.total += parts.total
        self.bold += parts.bold
        self.all_bold = self.all_bold and parts.all_bold
        if self.all_bold and self.uniform:
            first_axis = self.first_axis
            self.uniform = all(
                abs(_axis_size_of(item) - first_axis) < 0.5 for item in tail.items
            )
        if self.size_error is None:
            self.size_error = parts.size_error
            sizes = self.sizes
            for bucket, weight in parts.sizes.items():
                sizes[bucket] = sizes.get(bucket, 0) + weight


class _SidebarUnits:
    """The merged units of one base size, with their body anchor and exclusions.

    ``heads[u]`` is unit ``u``'s first line and ``records[u]`` its range-table
    index (-1 for a single line); ``excluded[u]`` is 1 for a line of a
    wrapped bold paragraph. ``anchor_error`` is the error the body anchor
    raised (a unit that is not mostly bold with a non-finite left edge), kept
    so :meth:`SidebarHeadingAccumulator.finish` raises it after the
    candidates, in the rule's order.
    """

    __slots__ = (
        "anchor_error",
        "body_buckets",
        "excluded",
        "heads",
        "records",
    )

    def __init__(
        self,
        heads: array[int],
        records: array[int],
        body_buckets: _BodyBucketWeights,
        excluded: bytearray,
        anchor_error: ValueError | OverflowError | None,
    ) -> None:
        self.heads = heads
        self.records = records
        self.body_buckets = body_buckets
        self.excluded = excluded
        self.anchor_error = anchor_error


# The candidate units of one (face id, left-edge bucket) style: unit ordinals
# and dominant sizes, in unit order.
_SidebarGroups = dict[tuple[int, int], tuple["array[int]", "array[float]"]]


class _UnitBaselines:
    """The units of some pages ordered by baseline, for same-baseline lookups.

    Built at finalization for the pages of the fixed-size groups only, from
    the units' head lines: a unit's baseline and left edge are its head's.
    A companion check then visits only the units within the baseline
    tolerance of its own instead of every unit of the page.
    """

    __slots__ = ("_baselines", "_edges", "_first_xs", "_pages", "_ys")

    def __init__(
        self,
        wanted: set[int],
        heads: array[int],
        pages: array[int],
        ys: array[float],
        first_xs: array[float],
    ) -> None:
        """Index the units of the ``wanted`` pages; a non-finite baseline is left out."""
        self._pages, self._ys, self._first_xs = pages, ys, first_xs
        collected: dict[int, tuple[array[float], array[float]]] = {
            page: (array("d"), array("d")) for page in wanted
        }
        for head in heads:
            entry = collected.get(pages[head])
            if entry is not None and math.isfinite(ys[head]):
                entry[0].append(ys[head])
                entry[1].append(first_xs[head])
        self._baselines: dict[int, array[float]] = {}
        self._edges: dict[int, array[float]] = {}
        for page, (baselines, edges) in collected.items():
            # A stable sort by baseline, for bisection.
            order = sorted(range(len(baselines)), key=baselines.__getitem__)
            self._baselines[page] = array("d", [baselines[at] for at in order])
            self._edges[page] = array("d", [edges[at] for at in order])

    def has_side_peer(self, head: int) -> bool:
        """Whether another unit of the page sits on unit ``head``'s baseline to the side.

        True when some unit of the page has a baseline within
        ``_BASELINE_PEER_TOLERANCE`` of the unit's and a left edge at least one
        bucket from its own (heading.rs L218-L242). The unit itself never
        qualifies: its left edge is zero from its own. A non-finite baseline
        never has a peer.
        """
        y = self._ys[head]
        if not math.isfinite(y):
            return False
        page = self._pages[head]
        baselines, edges = self._baselines[page], self._edges[page]
        reach = _BASELINE_PEER_TOLERANCE + _BASELINE_WINDOW_SLACK
        start = bisect_left(baselines, y - reach)
        stop = bisect_right(baselines, y + reach)
        first = self._first_xs[head]
        return any(
            abs(baselines[position] - y) <= _BASELINE_PEER_TOLERANCE
            and abs(edges[position] - first) >= _X_BUCKET_POINTS
            for position in range(start, stop)
        )


class SidebarHeadingAccumulator:
    """Collect :func:`find_sidebar_headings`' evidence one line at a time, compactly.

    The premerge needs the base size, which is known only after the read, so
    the lines cannot be merged as they arrive. A tail joins its unit only on
    the same page, below the unit's head by less than twice the tail's first
    span size, with at most 20 words together, and none of these reads the
    base size or the tiers. Every range of lines that passes them line by line
    is therefore kept as a candidate unit: its features are those of the real
    joined line (:func:`_join_wrap`) when it forms, its text, character counts
    and size weights extended from the range one line shorter (see
    :class:`_LineParts`), and only the ranges that end at the latest line keep
    their joined items. Lines and ranges are kept as typed-array records, with
    the texts of bold title-like units in one byte blob; no item is retained
    beyond the open wrap window (up to about 20 ranges, in
    ``_OpenRange.items``).

    ``add`` must not be called after :meth:`finish`, which closes the open
    wrap ranges.

    ``add`` records a non-finite dominant size as a bit and takes no
    left-edge bucket, so the errors of a non-finite size or left edge surface
    only in :meth:`finish`, in the order the rule meets them. :meth:`finish`
    merges the records at the base size and applies the rule's candidate,
    density and group tests (see :func:`find_sidebar_headings`) to the units.
    """

    __slots__ = (
        "_blob",
        "_dominant_sizes",
        "_face_ids",
        "_face_keys",
        "_faces",
        "_first_axes",
        "_first_xs",
        "_flags",
        "_fonts",
        "_open",
        "_pages",
        "_range_counts",
        "_range_dominant_sizes",
        "_range_faces",
        "_range_flags",
        "_range_starts",
        "_range_text_lengths",
        "_range_text_slots",
        "_range_words",
        "_text_lengths",
        "_text_offsets",
        "_text_slots",
        "_words",
        "_ys",
        "failed",
    )

    def __init__(self) -> None:
        self.failed = False
        self._fonts = _BodyFontWeights()
        self._face_ids: dict[tuple[str, bool], int] = {}
        self._face_keys: list[tuple[str, bool]] = []
        self._blob = bytearray()
        self._text_offsets = array("I", [0])
        self._open: list[_OpenRange] = []
        self._pages = array("q")
        self._ys = array("d")
        self._first_xs = array("d")
        self._first_axes = array("d")
        self._dominant_sizes = array("d")
        self._faces = array("i")
        self._text_lengths = array("I")
        self._words = array("B")
        self._flags = array("H")
        self._range_starts = array("I")
        self._range_counts = array("I")
        self._text_slots = array("i")
        self._range_words = array("B")
        self._range_flags = array("H")
        self._range_text_lengths = array("I")
        self._range_dominant_sizes = array("d")
        self._range_faces = array("i")
        self._range_text_slots = array("i")

    def add(self, line: SequenceLine) -> None:
        """Take the next line of the selected pages, in reading order.

        A line with no items is skipped, as :func:`find_sidebar_headings`
        drops it.
        """
        items = line.items
        if not items:
            return
        self._fonts.add(line)
        index = len(self._pages)
        parts = _LineParts(items)
        text = parts.raw.strip()
        word_count = len(text.split())
        first = items[0]
        size = _axis_size_of(first)
        still_open: list[_OpenRange] = []
        tail_items: tuple[SequenceItem, ...] | None = None
        tail_raw = ""
        for unit in self._open:
            pitch = line.y - unit.y
            if (
                unit.page_number == line.page_number
                and 0 < pitch < _TIER_PITCH_FACTOR * size
                and unit.words + word_count <= _WRAP_MAX_WORDS
            ):
                if tail_items is None:
                    tail_items = _wrap_tail_items(line)
                    tail_raw = "".join([item.text for item in tail_items])
                unit.extend(line, tail_items, tail_raw, parts, word_count)
                unit.records.append(self._range_record(unit))
                still_open.append(unit)
            else:
                self._close(unit)
        uniform = parts.all_bold and all(
            abs(_axis_size_of(item) - size) < 0.5 for item in items
        )
        words, flags, text_length, dominant, face, slot = self._record(
            items,
            text,
            word_count,
            _unit_bold_flags(parts.all_bold, uniform, parts.total, parts.bold),
            parts,
        )
        if text[:1].islower():
            flags |= _LINE_FIRST_LOWER
        if any(char.isalpha() for char in text):
            flags |= _LINE_HAS_ALPHA
        if first.bold:
            flags |= _LINE_FIRST_BOLD
        self._pages.append(line.page_number)
        self._ys.append(line.y)
        self._first_xs.append(first.x)
        self._first_axes.append(size)
        self._dominant_sizes.append(dominant)
        self._faces.append(face)
        self._text_lengths.append(text_length)
        self._words.append(words)
        self._flags.append(flags)
        self._range_starts.append(0)
        self._range_counts.append(0)
        self._text_slots.append(slot)
        still_open.append(_OpenRange(index, line, parts, word_count, uniform))
        self._open = still_open

    def finish(self, base_size: float) -> frozenset[SidebarHeading]:
        """Return :func:`find_sidebar_headings`' labels for the lines added.

        Ends the stream: ``add`` must not be called afterwards. A failed
        accumulator, a base size that is not positive or no line gives none.

        Args:
            base_size: Document body font size in points (the heading-only
                base where available).

        Returns:
            The supported labels, identified by page, text, face and indent.

        Raises:
            ValueError: a unit outside a wrapped bold paragraph has a NaN
                dominant size, whatever its size or face; a candidate has a
                NaN left edge; or a unit that is not mostly bold has a NaN
                left edge.
            OverflowError: the same with an infinite value.
        """
        units = self._units(base_size)
        if units is None:
            return frozenset()
        groups, total = self._candidates(units, base_size)
        if units.anchor_error is not None:
            raise units.anchor_error
        body_bucket = units.body_buckets.bucket()
        eligible = len(units.heads) - units.excluded.count(1)
        cap = max(
            eligible * _MAX_SEQUENCE_DENSITY_PERCENT // 100, _MIN_SEQUENCE_GROUP_CAP
        )
        if (
            body_bucket is None
            or total * 100 > eligible * _MAX_SEQUENCE_DENSITY_PERCENT
        ):
            return frozenset()
        return self._labels(units, groups, base_size, body_bucket, cap)

    def _range_record(self, unit: _OpenRange) -> _UnitRecord:
        """The record of ``unit``'s range as just extended, from its summed features."""
        return self._record(
            unit.items,
            unit.raw.strip(),
            unit.words,
            _unit_bold_flags(unit.all_bold, unit.uniform, unit.total, unit.bold),
            unit,
        )

    def _record(
        self,
        items: tuple[SequenceItem, ...],
        text: str,
        word_count: int,
        flags: int,
        sizes: _LineParts | _OpenRange,
    ) -> _UnitRecord:
        """The record of a unit of ``items`` (one line or a joined range).

        ``text`` is the unit's text, ``word_count`` its word count, ``flags``
        its boldness bits (:func:`_unit_bold_flags`) and ``sizes`` holds its
        larger-axis size weights or the error type of its first non-finite
        size, which :func:`_dominant_size` would raise.
        """
        if text.endswith(_WRAP_TERMINAL_PUNCTUATION):
            flags |= _UNIT_ENDS_TERMINAL
        if text and text.rsplit(None, 1)[-1].lower() in _SIDEBAR_CONTINUATION_WORDS:
            flags |= _UNIT_LAST_CONTINUATION
        dominant = 0.0
        if sizes.size_error is not None:
            flags |= _UNIT_DOMINANT_NONFINITE
            if sizes.size_error is OverflowError:
                flags |= _UNIT_DOMINANT_INFINITE
        else:
            weights = sizes.sizes
            dominant = max(weights, key=lambda bucket: (weights[bucket], bucket)) / 10.0
        bold = bool(flags & _UNIT_MOSTLY_BOLD)
        face: tuple[str, bool] | None = None
        # _title_like rejects any text outside 1-12 words or 4-140 characters.
        if (
            1 <= word_count <= 12
            and 4 <= len(text) <= 140
            and _sidebar_title_like(text, bold)
        ):
            face = (dominant_font(items), bold)
        face_id = slot = -1
        if face is not None:
            if face[1] and _internal_span_gap(items):
                flags |= _UNIT_INTERNAL_GAP
            face_id = self._face_ids.get(face, -1)
            if face_id < 0:
                face_id = len(self._face_keys)
                self._face_ids[face] = face_id
                self._face_keys.append(face)
            if face[1]:
                slot = len(self._text_offsets) - 1
                self._blob += text.encode("utf-8", "surrogatepass")
                self._text_offsets.append(len(self._blob))
        return (
            min(word_count, _MAX_RECORDED_WORDS),
            flags,
            len(text),
            dominant,
            face_id,
            slot,
        )

    def _close(self, unit: _OpenRange) -> None:
        """Write a head's ranges contiguously, so ``(h, t)`` is at ``start[h] + t - h - 1``."""
        self._range_starts[unit.head] = len(self._range_words)
        self._range_counts[unit.head] = len(unit.records)
        for words, flags, text_length, dominant, face, slot in unit.records:
            self._range_words.append(words)
            self._range_flags.append(flags)
            self._range_text_lengths.append(text_length)
            self._range_dominant_sizes.append(dominant)
            self._range_faces.append(face)
            self._range_text_slots.append(slot)

    def _flush(self) -> None:
        for unit in self._open:
            self._close(unit)
        self._open = []

    def _unit_record(self, head: int, record: int) -> _UnitRecord:
        """The record of the unit at line ``head``; ``record`` is -1 for a single line."""
        if record < 0:
            return (
                self._words[head],
                self._flags[head],
                self._text_lengths[head],
                self._dominant_sizes[head],
                self._faces[head],
                self._text_slots[head],
            )
        return (
            self._range_words[record],
            self._range_flags[record],
            self._range_text_lengths[record],
            self._range_dominant_sizes[record],
            self._range_faces[record],
            self._range_text_slots[record],
        )

    def _text(self, slot: int) -> str:
        """The stored text of a bold title-like unit."""
        offsets = self._text_offsets
        data = self._blob[offsets[slot] : offsets[slot + 1]]
        return data.decode("utf-8", "surrogatepass")

    def _units(self, base_size: float) -> _SidebarUnits | None:
        """Merge the lines at ``base_size`` and find the wrapped bold paragraphs.

        None when no label can be found: the accumulator failed, the base size
        is not positive or no line was added. Ends the stream: ``add`` must not
        be called afterwards. Never raises: a body-anchor error is returned in
        ``anchor_error``.
        """
        self._flush()
        if self.failed or base_size <= 0 or not self._pages:
            return None
        tiers = HeadingTiers()
        for size, flags in zip(self._first_axes, self._flags, strict=True):
            tiers.add(
                size,
                bold=bool(flags & _LINE_FIRST_BOLD),
                alpha=bool(flags & _LINE_HAS_ALPHA),
            )
        heads, records, body_buckets, anchor_error = self._merge(
            tiers.level_function(base_size), base_size
        )
        excluded = self._wrapped_bold_paragraphs(heads, records, base_size)
        return _SidebarUnits(heads, records, body_buckets, excluded, anchor_error)

    def _merge(
        self, level_of: Callable[[float, bool], int | None], base_size: float
    ) -> tuple[
        array[int], array[int], _BodyBucketWeights, ValueError | OverflowError | None
    ]:
        """Run the peer's premerge over the records: join each wrapped label's lines.

        Returns each unit's head line and range-table index, the body anchor's
        indent weights over the units that are not mostly bold, and the first
        error the body anchor raised, or None.
        """
        pages, words, flags = self._pages, self._words, self._flags
        range_starts = self._range_starts
        range_counts, range_words = self._range_counts, self._range_words
        range_flags = self._range_flags

        def level(size: float, bold: bool) -> int | None:
            # Boldness decides only between 1.05x and 1.2x the body size.
            return level_of(size, 1.05 <= size / base_size < 1.2 and bold)

        heads = array("I")
        records = array("i")
        body_buckets = _BodyBucketWeights()
        anchor_error: ValueError | OverflowError | None = None

        def anchor(head: int, record: int) -> None:
            nonlocal anchor_error
            if anchor_error is not None:
                return
            try:
                body_buckets.add_edge(
                    self._first_xs[head], self._unit_record(head, record)[2]
                )
            except (ValueError, OverflowError) as error:
                anchor_error = error

        head = 0
        record = -1
        unit_words, unit_flags = words[0], flags[0]
        for index in range(1, len(pages)):
            # Only a recorded range can be a unit: every join keeps the range
            # feasible, so a range past the head's recorded ones never joins.
            if index - head <= range_counts[head] and self._joins(
                head, unit_words, unit_flags, index, level
            ):
                record = range_starts[head] + index - head - 1
                unit_words, unit_flags = range_words[record], range_flags[record]
                continue
            heads.append(head)
            records.append(record)
            if not unit_flags & _UNIT_MOSTLY_BOLD:
                anchor(head, record)
            head, record = index, -1
            unit_words, unit_flags = words[index], flags[index]
        heads.append(head)
        records.append(record)
        if not unit_flags & _UNIT_MOSTLY_BOLD:
            anchor(head, record)
        return heads, records, body_buckets, anchor_error

    def _joins(
        self,
        head: int,
        unit_words: int,
        unit_flags: int,
        tail: int,
        level: Callable[[float, bool], int | None],
    ) -> bool:
        """Whether line ``tail`` joins the unit at line ``head`` in the peer's premerge.

        The peer's first branch (preprocess.rs L77-L93) joins consecutive lines
        of one page at the same tier when ``tail`` sits below the head by less
        than twice ``tail``'s first span size and the label stays within 20
        words. The second branch (L102-L126) is :func:`_continues_sidebar_label`
        over the records plus a baseline pitch below 1.6x ``tail``'s first span
        size and the tier-less condition: both are tier-less, so a tiered bold
        heading never absorbs the bold body text that follows it.
        """
        pages, ys, first_axes = self._pages, self._ys, self._first_axes
        tail_words, tail_flags = self._words[tail], self._flags[tail]
        size = first_axes[tail]
        pitch = ys[tail] - ys[head]
        tail_level = level(size, bool(tail_flags & _UNIT_MOSTLY_BOLD))
        head_level = level(first_axes[head], bool(unit_flags & _UNIT_MOSTLY_BOLD))
        if (
            tail_level is not None
            and pages[head] == pages[tail]
            and head_level == tail_level
            and 0 < pitch < _TIER_PITCH_FACTOR * size
            and unit_words + tail_words <= _WRAP_MAX_WORDS
        ):
            return True
        # _continues_sidebar_label over the records.
        if pages[head] != pages[tail] or not ys[tail] > ys[head]:
            return False
        if not (unit_flags & tail_flags & _UNIT_ALL_BOLD):
            return False
        if (
            not unit_words
            or not tail_words
            or unit_flags & _UNIT_ENDS_TERMINAL
            or unit_words + tail_words > _WRAP_MAX_WORDS
        ):
            return False
        if not (tail_flags & _LINE_FIRST_LOWER or unit_flags & _UNIT_LAST_CONTINUATION):
            return False
        if not pitch < _WRAP_PITCH_FACTOR * size:
            return False
        return tail_level is None and head_level is None

    def _wrapped_bold_paragraphs(
        self, heads: array[int], records: array[int], base_size: float
    ) -> bytearray:
        """Flag the units of wrapped bold paragraphs (convert.rs L408-L454).

        A run of body-size (0.95-1.2x, convert.rs L519-L528) uniformly bold
        units on one page, each within the paragraph threshold below the last
        and within 40 pt of its left edge, of at least three units and more
        than 20 words is a paragraph, not labels. Its units support no sidebar
        and do not count toward the density guard. The peer's other exclusions
        (a long enclosed quotation, a chart region, a tagged non-heading role)
        have no input before page analysis.
        """
        pages, ys, first_xs = self._pages, self._ys, self._first_xs
        first_axes = self._first_axes
        count = len(heads)
        threshold: float | None = None

        def paragraph_threshold() -> float:
            # pdf-inspector compute_paragraph_threshold (analysis.rs L494-L523)
            # over the units, computed at the first pair that needs it.
            gaps = array("d")
            for previous, unit in zip(heads, heads[1:], strict=False):
                if (
                    pages[unit] == pages[previous]
                    and 0 < (gap := ys[unit] - ys[previous]) < base_size * 10
                ):
                    gaps.append(gap)
            ordered = sorted(gaps)
            if len(ordered) < _PARAGRAPH_GAP_SAMPLES:
                return base_size * 1.8
            return max(ordered[len(ordered) // 2] * 1.3, base_size * 1.5)

        def body_size_bold(unit: int) -> bool:
            size = first_axes[heads[unit]]
            return (
                base_size * _PARAGRAPH_BOLD_MIN_RATIO
                <= size
                < base_size * _PARAGRAPH_BOLD_MAX_RATIO
                and bool(
                    self._unit_record(heads[unit], records[unit])[1]
                    & _UNIT_UNIFORM_BOLD
                )
            )

        excluded = bytearray(count)
        cursor = 0
        while cursor < count:
            if not body_size_bold(cursor):
                cursor += 1
                continue
            end = cursor
            words = self._unit_record(heads[cursor], records[cursor])[0]
            while end + 1 < count and body_size_bold(end + 1):
                left, right = heads[end], heads[end + 1]
                if pages[left] != pages[right]:
                    break
                gap = ys[right] - ys[left]
                if not 0 < gap:
                    break
                if threshold is None:
                    threshold = paragraph_threshold()
                if not (
                    gap <= threshold
                    and abs(first_xs[left] - first_xs[right]) <= _WRAP_MAX_X_DIFFERENCE
                ):
                    break
                end += 1
                words += self._unit_record(heads[end], records[end])[0]
            if (
                end - cursor + 1 >= _PARAGRAPH_BOLD_MIN_LINES
                and words > _PARAGRAPH_BOLD_MIN_WORDS
            ):
                excluded[cursor : end + 1] = b"\x01" * (end - cursor + 1)
            cursor = end + 1
        return excluded

    def _candidates(
        self, units: _SidebarUnits, base_size: float
    ) -> tuple[_SidebarGroups, int]:
        """Group the title-like units of 0.72x the base size or more by style and count them.

        Raises:
            ValueError: a unit that is not excluded has a NaN dominant size, or
                a candidate has a NaN left edge.
            OverflowError: the same with an infinite value.
        """
        groups: _SidebarGroups = {}
        total = 0
        excluded, first_xs = units.excluded, self._first_xs
        for unit, (head, record) in enumerate(
            zip(units.heads, units.records, strict=True)
        ):
            if excluded[unit]:
                continue
            _, flags, _, size, face, _ = self._unit_record(head, record)
            if flags & _UNIT_DOMINANT_NONFINITE:
                # _dominant_size raises here, with the error of the value it read.
                if flags & _UNIT_DOMINANT_INFINITE:
                    raise OverflowError("cannot convert float infinity to integer")
                raise ValueError("cannot convert float NaN to integer")
            if size < base_size * _MIN_FONT_RATIO or face < 0:
                continue
            key = (face, _x_bucket_of(first_xs[head]))
            group = groups.get(key)
            if group is None:
                group = groups[key] = (array("I"), array("d"))
            group[0].append(unit)
            group[1].append(size)
            total += 1
        return groups, total

    def _labels(
        self,
        units: _SidebarUnits,
        groups: _SidebarGroups,
        base_size: float,
        body_bucket: int,
        cap: int,
    ) -> frozenset[SidebarHeading]:
        """Apply :func:`find_sidebar_headings`' group filter and build the labels.

        The baseline index is built once, for the pages of the fixed-size
        groups that reach the companion test.
        """
        heads, records, pages = units.heads, units.records, self._pages
        body_font = self._fonts.font()
        selected: list[tuple[int, int, array[int], list[str]]] = []
        fixed: list[tuple[int, int, array[int], list[str]]] = []
        for (face, bucket), (members, sizes) in groups.items():
            font, bold = self._face_keys[face]
            if (
                not 2 <= len(members) <= cap
                or not bold
                or font == body_font
                or len({pages[heads[unit]] for unit in members}) != 1
                or any(
                    right - left < _SIDEBAR_MIN_POSITION_GAP
                    for left, right in zip(members, members[1:], strict=False)
                )
                or abs(bucket - body_bucket) < _SIDEBAR_BODY_BUCKET_GAP
                or any(size >= base_size * _SIDEBAR_SIZE_FLOOR_RATIO for size in sizes)
            ):
                continue
            # A bold face always has its texts stored.
            texts = [
                self._text(self._unit_record(heads[unit], records[unit])[5])
                for unit in members
            ]
            spread = round((max(sizes) - min(sizes)) * 10)
            if spread >= _SIDEBAR_MIN_SIZE_SPREAD_TENTHS:
                selected.append((face, bucket, members, texts))
            elif len({text.lower() for text in texts}) >= 2 and all(
                _complete_sidebar_label(text) for text in texts
            ):
                fixed.append((face, bucket, members, texts))
        if fixed:
            peers = _UnitBaselines(
                {pages[heads[members[0]]] for _, _, members, _ in fixed},
                heads,
                pages,
                self._ys,
                self._first_xs,
            )
            selected.extend(
                group
                for group in fixed
                if not any(
                    self._has_companion(heads[unit], records[unit], peers)
                    for unit in group[2]
                )
            )
        found: set[SidebarHeading] = set()
        for face, bucket, members, texts in selected:
            font = self._face_keys[face][0]
            for unit, text in zip(members, texts, strict=True):
                label = " ".join(text.split())
                found.add(SidebarHeading(pages[heads[unit]], label, font, bucket))
        return frozenset(found)

    def _has_companion(self, head: int, record: int, peers: _UnitBaselines) -> bool:
        """Port pdf-inspector ``has_displaced_baseline_peer`` (heading.rs L218-L242).

        A unit has one when its own spans leave a gap of a bucket or more, or
        another unit of the page sits on its baseline a bucket or more to the
        side.
        """
        flags = self._unit_record(head, record)[1]
        return bool(flags & _UNIT_INTERNAL_GAP) or peers.has_side_peer(head)


def _span_width(span: dict[str, Any]) -> float:
    box = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
    return float(box[2]) - float(box[0]) if len(box) >= 3 else 0.0


def sequence_items(spans: Sequence[dict[str, Any]]) -> tuple[SequenceItem, ...]:
    """Return a structured-text line's non-blank spans as sequence items.

    Args:
        spans: The line's PyMuPDF ``dict`` spans; an ``axis_size`` key, when
            present, gives each item's larger-axis size (else ``size``).

    Returns:
        One item per span with non-blank text, in span order.
    """
    return tuple(
        SequenceItem(
            span.get("text", ""),
            span.get("font", ""),
            float(span.get("size", 0.0)),
            is_bold_font(span.get("font", ""), span.get("flags", 0)),
            float(span.get("bbox", (0.0,))[0]),
            float(span.get("axis_size", span.get("size", 0.0))),
            _span_width(span),
        )
        for span in spans
        if span.get("text", "").strip()
    )


__all__ = [
    "HeadingSequenceAccumulator",
    "HeadingTiers",
    "SequenceItem",
    "SequenceLine",
    "SidebarHeadingAccumulator",
    "SidebarPreCheck",
    "dominant_font",
    "find_heading_sequences",
    "find_sidebar_headings",
    "heading_level_function",
    "may_have_sidebar_headings",
    "mostly_bold",
    "sequence_items",
    "sequence_numbering",
    "x_bucket",
]
