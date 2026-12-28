"""Line typing: the text-line evidence region typing reads.

Used by ``regions`` to determine which words carry math evidence or are prose
words, which lines start a caption, how a leaf's lines split into caption
candidates, equations, and prose, when a caption candidate is a caption, and
how a caption leaves a ruled frame. Pure: no PyMuPDF.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, Protocol

from pypdftomd.geometry import bbox_union

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        EvidenceKind,
        PageGeometry,
        PageText,
        RegionKind,
        TextLine,
        Word,
    )

# Unambiguous math font subfamilies (Computer Modern, Latin Modern, NewTX/TX,
# PX, AMS, Euler, Ralph Smith Formal Script, esint, and TeX CM maths symbols),
# plus fonts explicitly named for math or symbols. STIX math (STIXTwoMath,
# STIXMathJax, STIX-Math), MnSymbol, and txexs are covered via "math",
# "symbol", and "txex". Bare family prefixes such as "cm", "lm", or "stix" are
# intentionally excluded so prose text fonts (e.g. CMR10, LMRoman10,
# STIXTwoText) never match.
_MATH_FONT_PARTS: Final = (
    "cmmi",
    "cmsy",
    "cmex",
    "lmmi",
    "lmsy",
    "lmex",
    "txmi",
    "txsy",
    "txex",
    "pxmi",
    "pxsy",
    "pxex",
    "msam",
    "msbm",
    "eufm",
    "eusm",
    "rsfs",
    "esint",
    "texcm",
    "math",
    "symbol",
    "standardsyml",
)
# Leading PDF 6-uppercase-letter subset tag (e.g. ``ABCDEF+``) stripped before
# font-name matching so random tags cannot collide with math subfamily tokens.
_SUBSET_TAG: Final = re.compile(r"^[A-Z]{6}\+")
# Relations and big operators (definitional).
_MATH_OPERATORS: Final = frozenset("=<>≤≥≠≈≡∼∝∈∉⊂⊆→⇒⇔∑∏∫√∂∇")
# Exponent letters belong to a number only between its mantissa and exponent.
# Standalone e/E remain symbolic variables.
_NUMBER: Final = re.compile(r"\d+(?:[.,]\d*)?(?:[eE][+−\-]?\d+)?")
# Operator names, which are not prose words (definitional).
_OPERATOR_NAMES: Final = frozenset(
    ("sin", "cos", "tan", "log", "ln", "exp", "lim", "max", "min", "sup", "inf", "det")
)
# Caption vocabulary: a line starting ``Table N``, ``Figure N``, or ``Fig. N``.
_CAPTION_START: Final = re.compile(r"(?:Table|Figure|Fig\.)\s+\d+")
# A ``Table N`` title: the one caption a drawn frame can enclose.
_TABLE_START: Final = re.compile(r"Table\s+\d+")

#: A typed run of lines: its kind, the evidence admitting it, its words.
type LineSegment = tuple[RegionKind, tuple[EvidenceKind, ...], list[Word]]


class LinePage(Protocol):
    """The page lookups line typing reads."""

    @property
    def words(self) -> tuple[Word, ...]:
        """The page's words, indexed by id."""
        ...

    @property
    def lines(self) -> Mapping[int, TextLine]:
        """The page's lines by id."""
        ...

    @property
    def math_font_words(self) -> frozenset[int]:
        """Ids of words holding a math-font character."""
        ...


def math_font_words(text: PageText, geometry: PageGeometry) -> frozenset[int]:
    """Ids of words holding a character from a math-font span."""
    math_spans = {
        span.id
        for span in geometry.spans
        if (font := _SUBSET_TAG.sub("", span.font).lower())
        and any(part in font for part in _MATH_FONT_PARTS)
    }
    if not math_spans:
        return frozenset()
    span_lines = {span.id: span.line_id for span in geometry.spans}
    keys = {
        (span_lines[char.span_id], char.bbox)
        for char in geometry.chars
        if char.span_id in math_spans
    }
    return frozenset(
        word.id
        for word in text.words
        if any((word.line_id, box) in keys for box in word.char_bboxes)
    )


def is_prose_word(page: LinePage, word: Word) -> bool:
    """At least two letters, none from a math font, and not an operator name."""
    letters = "".join(character for character in word.text if character.isalpha())
    return (
        len(letters) >= 2
        and word.id not in page.math_font_words
        and letters.lower() not in _OPERATOR_NAMES
    )


def math_evidence(page: LinePage, words: Sequence[Word]) -> set[EvidenceKind]:
    """The math evidence carried by a group of words."""
    evidence: set[EvidenceKind] = set()
    for word in words:
        if word.script != "base":
            evidence.add("script_geometry")
        if word.id in page.math_font_words:
            evidence.add("math_font")
        if any(character in _MATH_OPERATORS for character in word.text):
            evidence.add("math_operator")
    return evidence


def equation_like(page: LinePage, words: Sequence[Word]) -> bool:
    """Whether one line's words carry math evidence and no prose word."""
    # Numeric measurements and limits (including scientific notation) do not
    # establish an equation. A variable or another mathematical construct is
    # needed; a '<' in a numeric cell must not veto a whole aligned table.
    value = " ".join(word.text for word in words)
    if any(char.isdigit() or char in "<>≤≥" for char in value) and re.fullmatch(
        r"[\s.,+−–\-()%<>≤≥]*", _NUMBER.sub("", value)
    ):
        return False
    return bool(math_evidence(page, words)) and not any(
        is_prose_word(page, word) for word in words
    )


def _line_groups(page: LinePage, words: Sequence[Word]) -> list[list[Word]]:
    """Group words by source line, in baseline order, each left to right."""
    by_line: dict[int, list[Word]] = {}
    for word in words:
        by_line.setdefault(word.line_id, []).append(word)
    groups = [
        sorted(found, key=lambda w: (w.bbox[0], w.id)) for found in by_line.values()
    ]
    groups.sort(
        key=lambda g: (page.lines[g[0].line_id].baseline, g[0].bbox[0], g[0].line_id)
    )
    return groups


def _starts_caption(line: Sequence[Word]) -> bool:
    """Whether a line's words start with the caption vocabulary."""
    return _CAPTION_START.match(" ".join(word.text for word in line)) is not None


def _same_block(page: LinePage, a: Sequence[Word], b: Sequence[Word]) -> bool:
    """Whether two lines come from one MuPDF block."""
    return (
        page.lines[a[0].line_id].source_block == page.lines[b[0].line_id].source_block
    )


def carve_captions(
    page: LinePage, words: Sequence[Word], box: BBox, enclosing: BBox | None = None
) -> tuple[BBox, list[list[Word]]]:
    """Move captions at a ruled frame's top or bottom member line out of it.

    A topmost member line starting with the caption vocabulary, with the
    following member lines of its block, or a bottommost such line, leaves
    the frame when a positive gap separates it from the remaining member
    words; the frame edge moves to the middle of that gap. Nothing moves
    when no member word would remain. A top block starting ``Table N``
    whose words all lie inside ``enclosing`` (the frame's own top ruled
    row, closed by its full-width top rule, its full-width closing rule
    and side rules) stays in the frame, with the row's closing rule
    separating it from every remaining member line: the drawn frame
    encloses its title.

    Returns:
        The frame box and the carved captions' words.
    """
    lines = _line_groups(page, words)
    top: list[list[Word]] = []
    if _starts_caption(lines[0]):
        stop = 1
        while (
            stop < len(lines)
            and not _starts_caption(lines[stop])
            and _same_block(page, lines[stop], lines[0])
        ):
            stop += 1
        top = lines[:stop]
        if (
            enclosing is not None
            and _TABLE_START.match(" ".join(word.text for word in lines[0]))
            and all(
                enclosing[0] <= word.bbox[0]
                and word.bbox[2] <= enclosing[2]
                and enclosing[1] < (word.bbox[1] + word.bbox[3]) / 2.0 < enclosing[3]
                for line in top
                for word in line
            )
            and all(
                (word.bbox[1] + word.bbox[3]) / 2.0 > enclosing[3]
                for line in lines[stop:]
                for word in line
            )
        ):
            top = []
    rest = lines[len(top) :]
    bottom = rest[-1:] if len(rest) >= 2 and _starts_caption(rest[-1]) else []
    kept = [word for line in rest[: len(rest) - len(bottom)] for word in line]
    x0, y0, x1, y1 = box
    captions: list[list[Word]] = []
    if kept and top:
        caption = [word for line in top for word in line]
        upper, lower = max(w.bbox[3] for w in caption), min(w.bbox[1] for w in kept)
        if upper < lower:
            y0 = (upper + lower) / 2.0
            captions.append(caption)
        else:
            kept = caption + kept
    if kept and bottom:
        caption = bottom[0]
        upper, lower = max(w.bbox[3] for w in kept), min(w.bbox[1] for w in caption)
        if upper < lower:
            y1 = (upper + lower) / 2.0
            captions.append(caption)
        else:
            kept = kept + caption
    return (x0, y0, x1, y1), captions


def line_segments(page: LinePage, run: Sequence[Word]) -> list[LineSegment]:
    """Split a leaf run's lines into caption candidates, equations and prose.

    A caption candidate is a line starting with the caption vocabulary plus
    the following lines of its block (up to the next such line). An equation
    is a maximal run of equation-like lines plus the lines without a prose
    word next to it, kept only when displayed: a positive vertical gap
    separates it from the prose lines next to it above and below (inline
    math inside a paragraph stays prose). Consecutive other lines are one
    prose segment.
    """
    lines = _line_groups(page, run)
    starts = [_starts_caption(line) for line in lines]
    captions = list(starts)
    for index in range(1, len(lines)):
        captions[index] = starts[index] or (
            captions[index - 1] and _same_block(page, lines[index - 1], lines[index])
        )
    equation = [
        not caption and equation_like(page, line)
        for caption, line in zip(captions, lines, strict=True)
    ]
    free = [
        not caption and not any(is_prose_word(page, word) for word in line)
        for caption, line in zip(captions, lines, strict=True)
    ]
    for index in range(1, len(lines)):
        equation[index] = equation[index] or (free[index] and equation[index - 1])
    for index in range(len(lines) - 2, -1, -1):
        equation[index] = equation[index] or (free[index] and equation[index + 1])
    keep_displayed(lines, captions, equation)
    segments: list[tuple[RegionKind, list[Word]]] = []
    for index, line in enumerate(lines):
        kind: RegionKind = (
            "equation" if equation[index] else "caption" if captions[index] else "prose"
        )
        if segments and segments[-1][0] == kind and not starts[index]:
            segments[-1][1].extend(line)
        else:
            segments.append((kind, list(line)))
    return [(kind, _evidence(page, kind, words), words) for kind, words in segments]


def keep_displayed(
    lines: Sequence[Sequence[Word]], captions: Sequence[bool], equation: list[bool]
) -> None:
    """Clear ``equation`` on runs that touch or overlap the prose beside them.

    A maximal run of equation lines stays an equation only when the prose
    lines next to it (the consecutive non-caption, non-equation lines above
    it, and those below it) lie wholly above, respectively below, it with a
    positive gap; a side without prose lines needs no gap. A cleared run's
    lines are prose, which can widen another run's prose side, so this
    repeats until nothing changes.
    """
    tops = [min(word.bbox[1] for word in line) for line in lines]
    bottoms = [max(word.bbox[3] for word in line) for line in lines]

    def prose(index: int) -> bool:
        return not captions[index] and not equation[index]

    changed = True
    while changed:
        changed = False
        start = 0
        while start < len(lines):
            if not equation[start]:
                start += 1
                continue
            stop = start
            while stop < len(lines) and equation[stop]:
                stop += 1
            top, bottom = min(tops[start:stop]), max(bottoms[start:stop])
            above = start - 1
            while above >= 0 and prose(above):
                if bottoms[above] >= top:
                    break
                above -= 1
            below = stop
            while below < len(lines) and prose(below):
                if tops[below] <= bottom:
                    break
                below += 1
            touching = (above >= 0 and prose(above)) or (
                below < len(lines) and prose(below)
            )
            if touching:
                equation[start:stop] = [False] * (stop - start)
                changed = True
            start = stop


def _evidence(
    page: LinePage, kind: RegionKind, words: Sequence[Word]
) -> tuple[EvidenceKind, ...]:
    if kind == "equation":
        return tuple(sorted(math_evidence(page, words)))
    return ("caption_line",) if kind == "caption" else ()


def is_caption(page: LinePage, words: Sequence[Word], anchors: Sequence[BBox]) -> bool:
    """Whether a caption candidate sits at the edge of a non-prose region.

    True when the nearest anchor (a non-prose, non-caption region) wholly
    above or below the candidate that overlaps it horizontally has no other
    word overlapping the candidate horizontally whose middle lies between
    the anchor's edge and the candidate's middle.
    """
    box = bbox_union(word.bbox for word in words)
    middle = (box[1] + box[3]) / 2.0
    own = {word.id for word in words}

    def across(other: BBox) -> bool:
        return other[0] < box[2] and box[0] < other[2]

    others = [
        (word.bbox[1] + word.bbox[3]) / 2.0
        for word in page.words
        if word.id not in own and across(word.bbox)
    ]
    above = [anchor[3] for anchor in anchors if across(anchor) and anchor[3] <= box[1]]
    if above and not any(max(above) < other < middle for other in others):
        return True
    below = [anchor[1] for anchor in anchors if across(anchor) and anchor[1] >= box[3]]
    return bool(below) and not any(middle < other < min(below) for other in others)


__all__ = [
    "LinePage",
    "LineSegment",
    "carve_captions",
    "equation_like",
    "is_caption",
    "is_prose_word",
    "keep_displayed",
    "line_segments",
    "math_evidence",
    "math_font_words",
]
