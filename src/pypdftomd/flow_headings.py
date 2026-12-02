# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/{headings,lists,paragraphs,classify}.rs and projection.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Staged fragment-scoped heading classification over the text flow.

Classifies original visual fragments before source-block paragraph collapse.
Neighbours are preceding/following visual fragments in the same flow leaf,
stopping at any atomic barrier; they never cross an accepted column cut.
Document font statistics, tier matching and the shared local veto battery
stay as the live path defines them. Kept separate from the shared live
heading functions so public 0.2.8 output stays identical.

The staged renderer consumes tiers plus merged plain text and emits Markdown
itself, so the fast path can skip classification while keeping every word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from pypdftomd.fontstats import is_purely_numeric
from pypdftomd.geometry import bbox_union
from pypdftomd.heading_sequences import (
    SequenceItem,
    dominant_font,
    mostly_bold,
    sequence_numbering,
    x_bucket,
)
from pypdftomd.heading_veto import (
    is_diagram_caption,
    is_structural_line,
    is_vetoed_heading,
)
from pypdftomd.links import (
    join_inline,
    joined_inline,
    strip_inline,
    word_inline,
)
from pypdftomd.page_model import (
    FlowAtomic,
    InlineText,
    SequenceHeading,
    SidebarHeading,
)
from pypdftomd.paragraphs import (
    SIZE_MISMATCH_PT,
    ParagraphLine,
    continues_paragraph,
    leaf_extents,
    visual_paragraph_line,
    word_paragraph_line,
)
from pypdftomd.row_text import (
    FlowIndex,
    build_flow_index,
    gap_cells,
    row_bypass_reason,
    row_text_eligible,
    space_cells,
)
from pypdftomd.text_lines import is_bold_font, is_italic_font
from pypdftomd.visual_lines import (
    VisualLine,
    build_visual_layout,
    pieces_inline,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        DocumentFontStats,
        FlowLayout,
        PageAnalysis,
        RegionResult,
        Span,
        Word,
    )
    from pypdftomd.visual_lines import VisualLayout

_BOLD_MAX_CHARS: Final = 80
_ALPHA_SHARE: Final = 0.5
_MAX_CELLS: Final = 3
_LEAD_IN_TAB_STOP_FACTOR: Final = 4.0
_TIER_TOLERANCE_PT: Final = 0.5
_BODY_TIER_RATIO: Final = 0.2
_MAX_HEADING_LEVEL: Final = 6
_MERGE_MAX_WORDS: Final = 20
# pdf-inspector analysis.rs L774-L783: the bold-band lower bound (1.05 x body).
_BOLD_BAND_RATIO: Final = 1.05
# pdf-inspector preprocess.rs L97-L128: a heading line joins its continuation
# only while the baseline pitch stays under 1.6x the font size.
_HEADING_JOIN_GAP_FACTOR: Final = 1.6
# pdf-inspector analysis.rs L797-L801: four tiers at most, and an unmatched
# line at 1.5 x body or more takes the level after the last tier.
_PEER_MAX_TIERS: Final = 4
_PEER_UNMATCHED_LEVEL_RATIO: Final = 1.5
_SEQUENCE_DENSITY_CAP: Final = 0.20
# pdf-inspector layout.rs L2962-L3080 (``group_single_column``) and L2922-L2958
# (``should_use_y_sorting``): the line baseline window, split rules and sort test.
_PEER_LINE_TOLERANCE_PT: Final = 3.0
_PEER_Y_CHANGE_PT: Final = 0.5
_PEER_SAME_X_PT: Final = 5.0
_PEER_LEFTWARD_PT: Final = 10.0
_PEER_VOID_FACTOR: Final = 3.0
_PEER_VOID_MIN_PT: Final = 30.0
_PEER_JUMP_PT: Final = 50.0
_PEER_CHAOS_RATIO: Final = 0.4
_PEER_SORT_MIN_ITEMS: Final = 5
_PEER_SORT_MIN_JUMPS: Final = 3
# pdf-inspector convert.rs L1150-L1160: the scored fallback skips lines below
# this share of the body size.
_PEER_BODY_FLOOR: Final = 0.95
_STRUCT_OVERUSE_CAP: Final = 0.15
_MIN_LINES_FOR_DENSITY: Final = 20
_RUN_IN_MIN_WORDS: Final = 3
_RUN_IN_MIN_HYPHEN_WORDS: Final = 2
_RUN_IN_MIN_CHARS: Final = 50
_HEADING_MAX_TEXT_CHARS: Final = 140

# liteparse ``is_caption_line`` prefixes (headings.rs L153-L171), in order.
_CAPTION_PREFIXES: Final = (
    "Figure",
    "Figures",
    "Fig.",
    "Fig ",
    "Table",
    "Tables",
    "Tab.",
    "Tab ",
    "Equation",
    "Eq.",
    "Eq ",
    "Scheme",
    "Chart",
    "Plate",
    "Photo",
    "Algorithm",
    "Listing",
)
_CAPTION_ROMAN_STARTS: Final = "IVXLC"
# liteparse ``is_attribution_line`` prefixes (headings.rs L121-L135).
_ATTRIBUTION_PREFIXES: Final = (
    "Source:",
    "Sources:",
    "Note:",
    "Notes:",
    "Adapted from",
    "Reproduced from",
    "Reprinted from",
    "Image:",
    "Image source:",
    "Photo:",
    "Photo credit:",
    "Credit:",
    "Caption:",
)
_BARE_MARKER_RE: Final = re.compile(r"^([•\-\*+]|(?:\d+|[A-Z]|[IVXLCDM]+)[.)]\s*$)")
# liteparse ``is_section_number_prefix`` lead-ins, in its match order.
_SECTION_LEAD_INS: Final = (
    "Sec.",
    "Sec",
    "Ch.",
    "Ch",
    "Chapter",
    "Chap.",
    "Chap",
    "Part",
)
# Live body-tier enumeration start (``headings._SECTION_START_RE``).
_ENUMERATION_START_RE: Final = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?|[A-Z](?:\.\d+)*[.)]?|[IVXLCDM]+[.)]?)"
    r"\s+(?=[A-Z][a-zA-Z])"
)
_SENTENCE_CLOSERS: Final = "\"')]»”’"
# liteparse ``MONO_NAME_HINTS`` (projection.rs L3024-L3033), case-sensitive.
_MONOSPACE_NAME_PARTS: Final = (
    "Courier",
    "Mono",
    "Consolas",
    "Menlo",
    "Source Code",
    "Inconsolata",
    "Hack",
    "Fira Code",
)
_LIST_BULLETS: Final = "•·◦▪▸▶●○■□\uf0b7-–—"
_DECIMAL_LIST_RE: Final = re.compile(r"^[0-9]{1,3}[.)]\s+")
_ORDERED_MARKER_RE: Final = re.compile(
    r"^(?:\(([A-Za-z]+)\)|([A-Za-z]{1,7})[.)])\s+(\S.*)$", re.DOTALL
)
_BARE_CAPTION_ANCHOR_RE: Final = re.compile(
    r"^(?:figure|figures|fig\.?|diagram|table|tables|tab\.?|chart|plate|photo|scheme|listing|algorithm)"
    r"\s+(?:\d+[a-z]?|(?-i:[IVXLC]+))\.?$",
    re.IGNORECASE,
)
_CAPTION_CELL_MIN_EXTENT_PT: Final = 8.0
_CAPTION_CELL_TOLERANCE_PT: Final = 2.0


@dataclass(frozen=True, slots=True)
class HeadingNomination:
    """One actual pre-cap nomination and its original source-ID population."""

    key: tuple[int, ...]
    tier: int
    source_line_ids: frozenset[int]
    size: float
    size_exempt: bool
    kept: bool


@dataclass(frozen=True, slots=True)
class HeadingPopulations:
    """Actual cap inputs before wrapped merging, recorded by the classifier."""

    denominator: frozenset[int]
    overall: frozenset[int]
    per_tier: tuple[tuple[int, frozenset[int]], ...]
    activated: bool
    tripped: bool
    nominations: tuple[HeadingNomination, ...]


@dataclass(frozen=True, slots=True)
class FlowHeadings:
    """Staged heading decisions keyed by flow position.

    ``tiers`` and ``texts`` cover prose fragments by ``(leaf, position)``
    with merged plain text; ``row_tiers`` covers eligible row-text rows by
    ``(leaf, position, row)``, whose text the renderer reads from the row's
    own words; chart-region rows are keyed the same way. Tiers are 0-based
    Markdown levels: size tiers keep their cluster index while the bold
    path sits one level below them, capped at H6. ``word_ids`` holds, per heading in ``tiers``, every word ID its
    merged text covers (number lead-in, anchor and wrapped followers), so
    the renderer skips absorbed fragments by identity. ``lines`` holds the
    paragraph-continuation evidence of every prose fragment, for the
    renderer's paragraph joins.
    """

    tiers: dict[tuple[int, int], int]
    texts: dict[tuple[int, int], str]
    row_tiers: dict[tuple[int, int, int], int]
    word_ids: dict[tuple[int, int], frozenset[int]]
    lines: dict[tuple[int, int], ParagraphLine]
    populations: HeadingPopulations | None = None
    row_bypasses: tuple[tuple[tuple[int, int, int], str], ...] = ()
    members: dict[tuple[int, int], frozenset[tuple[int, int]]] = field(
        default_factory=dict
    )
    captions: tuple[CaptionUnit, ...] = ()
    inlines: dict[tuple[int, int], InlineText] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CaptionUnit:
    """One prose caption, shared by nomination state and paragraph rendering.

    Two-part keys address visual fragments, three-part keys atomic rows. The
    first key owns the entire unit's text and original occurrence/word members.
    """

    keys: tuple[tuple[int, ...], ...]
    text: str
    members: frozenset[tuple[int, int]]
    inline: InlineText = InlineText()


@dataclass(frozen=True, slots=True)
class _Candidate:
    """One visual fragment with its staged heading evidence."""

    leaf: int
    position: int
    source_line_ids: frozenset[int]
    text: str
    bbox: BBox
    size: float
    all_bold: bool
    all_italic: bool
    is_row_text: bool
    word_ids: tuple[int, ...]
    tier: int | None
    line: ParagraphLine
    row: int = -1
    eligible: bool = True
    bypass_reason: str | None = None
    members: tuple[tuple[int, int], ...] = ()
    assembled_row: bool = False
    in_chart: bool = False
    inline: InlineText = InlineText()
    axis_size: float = 0.0


def _fragment_spans(index: FlowIndex, words: Sequence[Word]) -> list[Span]:
    span_ids = {
        index.chars[char_id].span_id
        for word in words
        for char_id in word.char_ids
        if 0 <= char_id < len(index.chars)
    }
    return [index.spans[i] for i in sorted(span_ids) if i in index.spans]


@dataclass(frozen=True, slots=True)
class _CaptionGeometry:
    baseline: float
    first_x: float
    x0: float
    x1: float
    body_bold: bool


def _caption_geometry(
    index: FlowIndex, candidate: _Candidate, base_size: float
) -> _CaptionGeometry | None:
    spans = [
        span
        for span in _fragment_spans(index, [index.words[i] for i in candidate.word_ids])
        if index.char_runs.get(span.id, "").strip()
    ]
    if not spans:
        return None
    first = spans[0]
    return _CaptionGeometry(
        first.origin[1],
        first.origin[0],
        min(span.bbox[0] for span in spans),
        max(span.bbox[2] for span in spans),
        first.size >= base_size * 0.95
        and first.size < base_size * 1.2
        and all(
            is_bold_font(span.font, span.flags) and abs(span.size - first.size) < 0.5
            for span in spans
        ),
    )


def _caption_isolation_lines(
    index: FlowIndex,
) -> tuple[tuple[float, float, float], ...]:
    """All text-bearing source lines, including text in atomic/bypass regions."""
    by_line: dict[int, list[Span]] = {}
    for span in index.spans.values():
        if index.char_runs.get(span.id, "").strip():
            by_line.setdefault(span.line_id, []).append(span)
    return tuple(
        (
            spans[0].origin[1],
            min(span.bbox[0] for span in spans),
            max(span.bbox[2] for span in spans),
        )
        for spans in by_line.values()
    )


def _caption_unit(
    start: tuple[int, ...],
    order: Sequence[tuple[int, ...]],
    candidates: Mapping[tuple[int, ...], _Candidate],
    geometry: Mapping[tuple[int, ...], _CaptionGeometry],
    isolation: Sequence[tuple[float, float, float]],
    threshold: float | None,
    *,
    allow_wrap: bool,
) -> tuple[CaptionUnit, tuple[tuple[int, ...], ...]]:
    """Select the complete peer body-bold group, restricted to Diagram leads.

    pdf-inspector ef52f77 convert.rs331-405,518-545: maximal 2-3 line run,
    <=15 words, positive pitch <= prepared-document paragraph threshold,
    first-item displacement <=40pt and x-local isolation on both sides.
    The numbered-lead exception cannot match this exact prefix. Native flow
    boundaries and row eligibility restrict ``order`` before selection; no
    backward capture or general heading premerge occurs here.
    """
    run = [start]
    first = geometry.get(start)
    if allow_wrap and threshold is not None and first is not None and first.body_bold:
        slot = order.index(start)
        for key in order[slot + 1 :]:
            previous = run[-1]
            # A missing candidate is a rule/atomic/bypass/ineligible row boundary.
            current = geometry.get(key)
            before = geometry[previous]
            if (
                key not in candidates
                or current is None
                or not current.body_bold
                or not (0 < current.baseline - before.baseline <= threshold)
                or abs(current.first_x - before.first_x) > 40
            ):
                break
            run.append(key)
    accepted = False
    if threshold is not None and 2 <= len(run) <= 3:
        left = min(geometry[key].x0 for key in run)
        right = max(geometry[key].x1 for key in run)
        start_y = geometry[run[0]].baseline
        end_y = geometry[run[-1]].baseline
        isolated = not any(
            x0 < right
            and x1 > left
            and (
                0 < start_y - baseline <= threshold or 0 < baseline - end_y <= threshold
            )
            for baseline, x0, x1 in isolation
        )
        accepted = (
            sum(len(candidates[key].text.split()) for key in run) <= 15 and isolated
        )
    chosen = tuple(run) if accepted else (start,)
    text = candidates[chosen[0]].text.strip()
    inline = strip_inline(candidates[chosen[0]].inline)
    for key in chosen[1:]:
        text = _join_texts(text, candidates[key].text.strip())
        inline = joined_inline(inline, candidates[key].inline, text)
    return (
        CaptionUnit(
            chosen,
            text,
            frozenset(member for key in chosen for member in candidates[key].members),
            inline,
        ),
        tuple(run),
    )


def _is_monospace(font: str, flags: int) -> bool:
    """Port liteparse ``is_mono_item``: fixed-pitch flag or a mono name hint.

    PyMuPDF's monospaced span flag (8) stands in for the PDF fixed-pitch
    descriptor flag liteparse reads.
    """
    if flags & 8:
        return True
    return any(part in font for part in _MONOSPACE_NAME_PARTS)


def _paragraph_line(
    index: FlowIndex, words: Sequence[Word], extent: BBox | None
) -> ParagraphLine:
    spans = [
        span
        for span in _fragment_spans(index, words)
        if index.char_runs.get(span.id, "").strip()
    ]
    if not spans:
        return word_paragraph_line(words, extent)
    styles = {
        (
            is_bold_font(span.font, span.flags),
            is_italic_font(span.font, span.flags),
            _is_monospace(span.font, span.flags),
        )
        for span in spans
    }
    fallback = word_paragraph_line(words, extent)
    sizes: dict[float, int] = {}
    for word in words:
        for char_id in word.char_ids:
            char = index.chars[char_id]
            if char.text.strip():
                size = round(index.spans[char.span_id].size, 2)
                sizes[size] = sizes.get(size, 0) + len(char.text)
    return ParagraphLine(
        fallback.bbox,
        max(sizes, key=lambda size: (sizes[size], size)) if sizes else fallback.size,
        all(bold and not mono for bold, _, mono in styles),
        next(iter(styles))[0] if len(styles) == 1 else None,
        fallback.centred,
    )


def _fragment_axis_size(index: FlowIndex, words: Sequence[Word], size: float) -> float:
    """The fragment's character-weighted larger-axis size, or ``size`` without ink."""
    sizes: dict[float, int] = {}
    for word in words:
        for char_id in word.char_ids:
            char = index.chars[char_id]
            if char.text.strip():
                axis = round(index.spans[char.span_id].axis_size, 2)
                sizes[axis] = sizes.get(axis, 0) + len(char.text)
    return max(sizes, key=lambda axis: (sizes[axis], axis)) if sizes else size


def _ascii_prefix(text: str, prefix: str) -> bool:
    head = text[: len(prefix)]
    return head.isascii() and head.lower() == prefix.lower()


def _is_caption(text: str) -> bool:
    """Port liteparse ``is_caption_line`` (headings.rs L149-L193).

    The first word (letters and dots) must equal a caption prefix, ASCII
    case-insensitively, and be followed by a digit, ``(`` plus a digit, or
    one of the roman letters ``I V X L C``.
    """
    stripped = text.lstrip()
    length = 0
    while length < len(stripped) and (
        stripped[length].isalpha() or stripped[length] == "."
    ):
        length += 1
    first = stripped[:length]
    rest = stripped[length:].lstrip()
    for prefix in _CAPTION_PREFIXES:
        if not (first.isascii() and first.lower() == prefix.rstrip().lower()):
            continue
        lead = rest[:1]
        if lead and (
            (lead.isascii() and lead.isdigit())
            or (lead == "(" and rest[1:2].isascii() and rest[1:2].isdigit())
            or lead in _CAPTION_ROMAN_STARTS
        ):
            return True
    return False


def _is_attribution(text: str) -> bool:
    """Port liteparse ``is_attribution_line`` (headings.rs L119-L143)."""
    stripped = text.lstrip()
    return any(_ascii_prefix(stripped, prefix) for prefix in _ATTRIBUTION_PREFIXES)


def _row_text(index: FlowIndex, row: Sequence[int]) -> str:
    return " ".join(
        index.words[word_id].staged_text or index.words[word_id].text
        for word_id in row
        if word_id in index.words
    )


def _is_bare_caption_anchor_row(index: FlowIndex, row: Sequence[int]) -> bool:
    raw = _row_text(index, row)
    if not (is_diagram_caption(raw) or _is_caption(raw)):
        return False
    return _BARE_CAPTION_ANCHOR_RE.fullmatch(raw.strip()) is not None


def _row_bbox(index: FlowIndex, row: Sequence[int]) -> BBox:
    words = [index.words[word_id] for word_id in row if word_id in index.words]
    return (
        min(word.bbox[0] for word in words),
        min(word.bbox[1] for word in words),
        max(word.bbox[2] for word in words),
        max(word.bbox[3] for word in words),
    )


def _owner_filled_frame(index: FlowIndex, candidate: _Candidate) -> RegionResult | None:
    occurrences = {occurrence for occurrence, _ in candidate.members}
    if len(occurrences) != 1:
        return None
    occurrence = next(iter(occurrences))
    if not 0 <= occurrence < len(index.leaves):
        return None
    owner = index.leaves[occurrence]
    if (owner.region.kind, owner.interpretation) != ("ruled_frame", "prose"):
        return None
    if "filled_cells" not in owner.region.evidence:
        return None
    return owner


def _filled_rects_for_box(analysis: PageAnalysis, box: BBox) -> list[BBox]:
    rects: list[BBox] = []
    for path in analysis.geometry.paths:
        if path.fill is None:
            continue
        x0, y0, x1, y1 = path.bbox
        if (x1 - x0) < _CAPTION_CELL_MIN_EXTENT_PT or (
            y1 - y0
        ) < _CAPTION_CELL_MIN_EXTENT_PT:
            continue
        if (
            x1 <= box[0] - _CAPTION_CELL_TOLERANCE_PT
            or x0 >= box[2] + _CAPTION_CELL_TOLERANCE_PT
        ):
            continue
        if (
            y1 <= box[1] - _CAPTION_CELL_TOLERANCE_PT
            or y0 >= box[3] + _CAPTION_CELL_TOLERANCE_PT
        ):
            continue
        rects.append((x0, y0, x1, y1))
    return rects


def _row_inside_rect(
    row_box: BBox, rect: BBox, tol: float = _CAPTION_CELL_TOLERANCE_PT
) -> bool:
    return (
        row_box[0] >= rect[0] - tol
        and row_box[1] >= rect[1] - tol
        and row_box[2] <= rect[2] + tol
        and row_box[3] <= rect[3] + tol
    )


def _frame_has_body_prose_row(
    index: FlowIndex, owner: RegionResult, base_size: float
) -> bool:
    for row in owner.text_rows:
        if not row:
            continue
        words = [index.words[word_id] for word_id in row if word_id in index.words]
        spans = _fragment_spans(index, words)
        if not spans:
            continue
        non_bold = all(not is_bold_font(span.font, span.flags) for span in spans)
        avg_size = sum(span.size for span in spans) / len(spans)
        if (
            non_bold
            and avg_size >= _PEER_BODY_FLOOR * base_size
            and any(char.isalpha() for char in _row_text(index, row))
        ):
            return True
    return False


def _is_framed_caption_companion(
    analysis: PageAnalysis,
    index: FlowIndex,
    candidate: _Candidate,
    base_size: float,
) -> bool:
    """Whether ``candidate`` is a bold caption companion in a multi-cell filled frame.

    Matches a visual fragment owned by a single ``ruled_frame/prose`` leaf with
    ``filled_cells`` that contains zero regular-weight body-sized
    (``>= 0.95 * base_size``) prose rows with at least one alphabetic word and
    has a bare caption anchor row (roman-numeral anchors are uppercase-only)
    enclosed in a distinct filled cell to the left overlapping the candidate's
    vertical band.
    """
    owner = _owner_filled_frame(index, candidate)
    if owner is None or _frame_has_body_prose_row(index, owner, base_size):
        return False
    fills = _filled_rects_for_box(analysis, owner.region.bbox)
    cand_y0, cand_y1 = candidate.bbox[1], candidate.bbox[3]
    for row in owner.text_rows:
        if not row or not _is_bare_caption_anchor_row(index, row):
            continue
        rbox = _row_bbox(index, row)
        if rbox[2] > candidate.bbox[0]:
            continue
        for rect in fills:
            if (
                _row_inside_rect(rbox, rect)
                and rect[2] <= candidate.bbox[0] + _CAPTION_CELL_TOLERANCE_PT
                and rect[1] <= cand_y1 + _CAPTION_CELL_TOLERANCE_PT
                and rect[3] >= cand_y0 - _CAPTION_CELL_TOLERANCE_PT
            ):
                return True
    return False


def _is_section_number_prefix(text: str) -> bool:
    """Port liteparse ``is_section_number_prefix`` (headings.rs L67-L113).

    Accepts ``1``, ``1.5``, ``A.2``, ``Sec. 2``, ``§4``; a digit is
    required, so bare letters such as ``A`` or ``II`` are not prefixes.
    """
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("§"):
        stripped = stripped[1:]
    else:
        for lead in _SECTION_LEAD_INS:
            if stripped.startswith(lead):
                stripped = stripped[len(lead) :].lstrip()
                break
    if not stripped:
        return True
    saw_digit = False
    previous_dot = True
    for char in stripped:
        if "0" <= char <= "9":
            saw_digit = True
            previous_dot = False
        elif "A" <= char <= "Z":
            if not previous_dot:
                return False
            previous_dot = False
        elif char == ".":
            if previous_dot:
                return False
            previous_dot = True
        else:
            return False
    return saw_digit


def _starts_with_section_number(text: str) -> bool:
    words = text.split()
    return bool(words) and _is_section_number_prefix(words[0])


def _starts_with_dotted_section_number(text: str) -> bool:
    words = text.split()
    return bool(words) and "." in words[0] and _is_section_number_prefix(words[0])


_CANONICAL_ROMAN_RE: Final = re.compile(
    r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
)
_ROMAN_DIGIT_VALUES: Final = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}


def _canonical_roman_value(label: str) -> int | None:
    """Return the value of a canonical roman numeral of two or more letters.

    A single letter (``I``, ``C``) is as likely to be an initial or an
    appendix letter, and a non-canonical string (``LCD``) is a word, so both
    return ``None``.
    """
    if len(label) < 2 or _CANONICAL_ROMAN_RE.fullmatch(label) is None:
        return None
    values = [_ROMAN_DIGIT_VALUES[char] for char in label]
    return sum(
        -value if index + 1 < len(values) and value < values[index + 1] else value
        for index, value in enumerate(values)
    )


def _continues_enumeration_label(head: str, tail: str) -> bool:
    """Return whether ``tail`` opens a subsection of the label that opens ``head``.

    ``tail`` continues the label when its first word is ``<label>.<n>``, is
    ``<label><digits>`` (``C1.`` under ``C``), or, for a canonical roman label
    of two or more letters, starts with the integer the numeral stands for
    (``4.1`` under ``IV``). A single capital or a non-roman word opens an
    ordinary title instead, so a decimal tail after it joins.
    """
    head_words = head.split()
    tail_words = tail.split()
    if not head_words or not tail_words:
        return False
    label = head_words[0].rstrip(".)")
    if not label:
        return False
    first = tail_words[0]
    if first.startswith(f"{label}.") or (
        label.isalpha()
        and first.startswith(label)
        and first[len(label) :][:1].isdigit()
    ):
        return True
    value = _canonical_roman_value(label)
    if value is None:
        return False
    digits = re.match(r"\d+", first)
    return digits is not None and int(digits.group()) == value


def _is_run_in(text: str) -> bool:
    """Port liteparse's bold-heading run-in rejection (headings.rs L408-L440).

    Only the segment before the first ``". "`` (else ``": "``) may exempt the
    line as a section number; word counts are taken after the break.
    """
    stripped = text.strip()
    cut = stripped.find(". ")
    if cut < 0:
        cut = stripped.find(": ")
    if cut < 0:
        return False
    if _is_section_number_prefix(stripped[:cut]):
        return False
    after = stripped[cut + 2 :].strip()
    if not (after[:1].isascii() and after[:1].isupper()):
        return False
    words = len(after.split())
    return (words >= _RUN_IN_MIN_HYPHEN_WORDS and stripped.endswith("-")) or (
        words >= _RUN_IN_MIN_WORDS and len(stripped) > _RUN_IN_MIN_CHARS
    )


def _ends_hyphenated(text: str) -> bool:
    tail = text.rstrip()
    return tail.endswith("-") and len(tail) >= 2 and tail[-2].isalpha()


def _ends_sentence_final(text: str) -> bool:
    tail = text.rstrip().rstrip(_SENTENCE_CLOSERS)
    return tail.endswith((".", "!", "?"))


def _alpha_share(text: str) -> float:
    body = re.sub(r"\s+", "", text)
    if not body:
        return 0.0
    return sum(1 for char in body if char.isalpha()) / len(body)


def _match_tier(size: float, tiers: Sequence[Sequence[float]]) -> int | None:
    for position, cluster in enumerate(tiers):
        if any(abs(size - member) <= _TIER_TOLERANCE_PT for member in cluster):
            return position
    return None


def _breaks(current: _Candidate, neighbour: _Candidate | None) -> bool:
    """Whether ``current`` starts a new paragraph below ``neighbour``.

    liteparse ``!continues_paragraph(prev, line)`` (headings.rs L476-L492);
    a missing neighbour or another flow leaf always breaks.
    """
    if neighbour is None or neighbour.leaf != current.leaf:
        return True
    return not continues_paragraph(neighbour.line, current.line)


def _bold_candidate(
    index: FlowIndex,
    candidate: _Candidate,
    previous: _Candidate | None,
    following: _Candidate | None,
    *,
    open_line: _Candidate | None,
    base_size: float,
    has_sized_tier: bool,
    list_member: bool = False,
) -> bool:
    """Port liteparse ``looks_like_bold_heading`` (headings.rs L365-L493).

    ``open_line`` is liteparse's ``prev_for_gap`` (classify.rs L979-L984):
    the open paragraph line above, absent after a heading or barrier.
    The enumeration guard checks ``open_line`` rather than raw ``previous`` so
    an already-nominated parent heading or caption end does not veto a
    following subsection heading as a body-size list enumeration.
    """
    text = candidate.text.strip()
    if candidate.assembled_row and list_member:
        return False
    if not text or len(text) > _BOLD_MAX_CHARS:
        return False
    if _is_caption(text) or _is_attribution(text):
        return False
    words = [index.words[word_id] for word_id in candidate.word_ids]
    if not candidate.line.all_bold:
        return False
    if text.endswith("."):
        return False
    if _is_run_in(text):
        return False
    if text[:1].islower():
        return False
    if _alpha_share(text) < _ALPHA_SHARE:
        return False
    if _BARE_MARKER_RE.match(text):
        return False
    if is_vetoed_heading(text, typography_gated=True):
        return False
    if (
        not candidate.assembled_row
        and not _is_sub_gate_tier_heading(candidate, base_size, has_sized_tier)
        and _has_close_enumeration_neighbour(candidate, open_line, following)
    ):
        return False
    if gap_cells(words) >= _MAX_CELLS:
        return False
    spaced = space_cells(index, words)
    if spaced is None or spaced >= _MAX_CELLS:
        return False
    if _continues_open_line(candidate, following, base_size, has_sized_tier):
        return False
    above = None if _is_section_number_lead_in(open_line) else open_line
    if not _breaks(candidate, above):
        return False
    if following is None or following.line.all_bold:
        return True
    return _breaks(following, candidate)


def _is_sub_gate_tier_heading(
    candidate: _Candidate, base_size: float, has_sized_tier: bool
) -> bool:
    """Port pdf-inspector's sub-gate tier admission for a bold line.

    ``detect_header_level`` (analysis.rs L774-L783 at ``ef52f77``) trusts a
    tier match below the 1.2 x gate, down to 1.05 x body, only for a bold
    line ("honoring them for non-bold text at the same size would promote
    captions"). Such tiers exist only through the bold fallback, which runs
    only when no tier reaches the gate (``if tiers.is_empty()``, analysis.rs
    L724-L746), so the admission applies only in a document without a sized
    tier (``has_sized_tier`` false). Such a line is a heading by size
    evidence, so the enumeration guard, which keeps body-size lists as
    lists, does not apply. The caller has already established that the line
    is all bold.
    """
    return (
        not has_sized_tier
        and candidate.tier is not None
        and base_size > 0
        and candidate.size >= _BOLD_BAND_RATIO * base_size
    )


def _has_close_enumeration_neighbour(
    candidate: _Candidate,
    previous: _Candidate | None,
    following: _Candidate | None,
) -> bool:
    """Keep consecutive body-size enumerations as lists.

    No peer offers a portable equivalent without its list state machine.
    """
    if not _ENUMERATION_START_RE.match(candidate.text.strip()):
        return False
    for neighbour in (previous, following):
        if neighbour is None or neighbour.leaf != candidate.leaf:
            continue
        if not _ENUMERATION_START_RE.match(neighbour.text.strip()):
            continue
        gap = min(
            abs(neighbour.bbox[1] - candidate.bbox[3]),
            abs(candidate.bbox[1] - neighbour.bbox[3]),
        )
        if gap < candidate.size:
            return True
    return False


def _is_section_number_lead_in(previous: _Candidate | None) -> bool:
    return (
        previous is not None
        and previous.all_bold
        and is_purely_numeric(previous.text.strip())
    )


def _continues_open_line(
    previous: _Candidate,
    current: _Candidate | None,
    base_size: float,
    has_sized_tier: bool,
) -> bool:
    if current is None or current.leaf != previous.leaf:
        return False
    if _joins_heading_run(
        previous,
        current,
        base_size,
        has_sized_tier,
        run=previous.text.strip(),
        sized=_has_sub_gate_level(previous, base_size, has_sized_tier),
    ):
        return False
    if not previous.all_bold or not current.all_bold:
        return False
    head = previous.text.strip()
    tail = current.text.strip()
    first = next((char for char in tail if char.isalpha()), "")
    if not first.islower():
        return False
    return not head.endswith((".", ":", ";", "!", "?"))


def _has_sub_gate_level(
    candidate: _Candidate, base_size: float, has_sized_tier: bool
) -> bool:
    """Whether the sub-gate rule gives this line its tier's level.

    ``effective_heading_level`` passes ``line_is_mostly_bold`` to
    ``detect_header_level``, whose sub-gate branch (analysis.rs L774-L783 at
    ``ef52f77``) returns the matched tier's level for a bold line at
    1.05-1.2 x body; the admission conditions are those of
    ``_is_sub_gate_tier_heading`` on a bold line.
    """
    return candidate.all_bold and _is_sub_gate_tier_heading(
        candidate, base_size, has_sized_tier
    )


def _peer_level(
    candidate: _Candidate, base_size: float, has_sized_tier: bool
) -> int | None:
    """The 0-based heading level pdf-inspector's size path gives a line, if any.

    ``detect_header_level`` (analysis.rs L774-L802 at ``ef52f77``): a tier
    match from 1.2 x body gives the tier's level, as does a bold tier match
    in the sub-gate band (``_has_sub_gate_level``), and an unmatched line at
    1.5 x body or more gets ``(heading_tiers.len() + 1).min(4)``, the last
    of the four tiers. That branch is reached by a line no tier matches:
    once more than four sizes exist, or earlier when a digit-only line, which
    never defines a tier (analysis.rs L704), is the line at that size. Any
    other line has no level.
    """
    if base_size <= 0:
        return None
    if candidate.tier is not None:
        if _sized_tier(candidate, base_size) or _has_sub_gate_level(
            candidate, base_size, has_sized_tier
        ):
            return candidate.tier
        return None
    if candidate.size >= _PEER_UNMATCHED_LEVEL_RATIO * base_size:
        return _PEER_MAX_TIERS - 1
    return None


def _in_bold_band(
    candidate: _Candidate, base_size: float, has_sized_tier: bool
) -> bool:
    """Whether a level-less bold line is at least the bold band above body.

    A line with a size-path level is outside the band.
    """
    return (
        base_size > 0
        and candidate.all_bold
        and candidate.size >= _BOLD_BAND_RATIO * base_size
        and _peer_level(candidate, base_size, has_sized_tier) is None
    )


def _joins_sized_heading(
    head: _Candidate,
    tail: _Candidate,
    base_size: float,
    has_sized_tier: bool,
    run: str,
) -> bool:
    """Whether ``tail`` continues the size-promoted heading ``head``.

    Ports the same-level branch of pdf-inspector ``merge_heading_lines``
    (preprocess.rs L78-L90 at ``ef52f77``): ``same_level = prev_level ==
    Some(curr_level)``, ``y_gap = prev.y - line.y``, ``close_enough = y_gap >
    0.0 && y_gap < line_font * 2.0`` and ``not_too_long = prev_words +
    curr_words <= 20``. Its bold-continuation branch needs both lines
    level-less, so a sized heading never absorbs a line of another level.
    """
    level = _peer_level(head, base_size, has_sized_tier)
    if level is None or _peer_level(tail, base_size, has_sized_tier) != level:
        return False
    pitch = tail.bbox[3] - head.bbox[3]
    if not 0 < pitch < 2.0 * tail.size:
        return False
    return len(run.split()) + len(tail.text.split()) <= _MERGE_MAX_WORDS


def _joins_heading_run(
    head: _Candidate,
    tail: _Candidate,
    base_size: float,
    has_sized_tier: bool,
    *,
    run: str,
    sized: bool = False,
) -> bool:
    """Whether ``tail`` continues the heading run ``head``.

    A size-promoted head (one with a size-path level) joins only through
    the peer's same-level branch of ``merge_heading_lines``
    (``_joins_sized_heading``) and only when ``sized`` is set: the peer
    merges wrapped lines before its fragment guard runs, but the size path
    here rejects a lowercase one- or two-word tail before this merge.

    Otherwise this ports the bold-continuation branch (preprocess.rs
    L97-L128): both lines bold and level-less, the tail lowercase-initial,
    the head without terminal punctuation, a baseline pitch above zero and
    below 1.6x the font size, and at most 20 words once joined (``run`` is
    the joined text of the heading run ending at ``head``, which is ``head``
    alone when only the pair is known). Departures from the peer: both lines
    must also sit in the bold band, as the peer's whole form promotes the
    frozen wrapped-bold control and a body-size bold sentence; row-text lines
    never join, as the row-text model has no peer counterpart and
    ``_merge_wrapped`` never merges rows; a sub-gate head keeps the lowercase
    tail condition above, as the frozen wrapped-bold control holds a
    marker-led tail ``(a) ...`` out of the heading; a sized head never
    absorbs a tail that the size path rejects for a structural reason
    (caption, attribution or ``is_structural_line``), nor any line after a
    contents marker, as those local vetoes and ``toc_suppress_page`` apply
    before this merge while the peer merges first; and ``_merge_wrapped``
    must accept the pair, so a joined head never renders without its tail.
    """
    if head.is_row_text or tail.is_row_text:
        return False
    if tail.leaf != head.leaf:
        return False
    if _peer_level(head, base_size, has_sized_tier) is not None:
        tail_text = tail.text.strip()
        return (
            sized
            and not _is_contents_marker(head.text)
            and not (
                _is_caption(tail_text)
                or _is_attribution(tail_text)
                or is_structural_line(tail_text)
            )
            and _joins_sized_heading(head, tail, base_size, has_sized_tier, run)
            and (
                tail.text.lstrip()[:1].islower()
                or not _has_sub_gate_level(head, base_size, has_sized_tier)
            )
            and (_mergeable(head, tail, base_size, has_sized_tier, run))
        )
    if not (
        _in_bold_band(head, base_size, has_sized_tier)
        and _in_bold_band(tail, base_size, has_sized_tier)
    ):
        return False
    if head.all_italic != tail.all_italic:
        return False
    if not tail.text.lstrip()[:1].islower():
        return False
    if head.text.rstrip().endswith((".", ":", ";", "!", "?")):
        return False
    # Baseline pitch (peer ``prev.y - line.y``); the line model keeps no
    # baseline, so equal-size bottoms stand in for it.
    pitch = tail.bbox[3] - head.bbox[3]
    if not 0 < pitch < _HEADING_JOIN_GAP_FACTOR * head.size:
        return False
    if len(run.split()) + len(tail.text.split()) > _MERGE_MAX_WORDS:
        return False
    return _mergeable(head, tail, base_size, has_sized_tier, run)


def _absorb_continuations(
    candidates: dict[tuple[int, int], _Candidate],
    nominated: dict[tuple[int, int], int],
    base_size: float,
    has_sized_tier: bool,
) -> dict[tuple[int, int], int]:
    """Nominate lowercase bold continuations at their heading's tier.

    ``_bold_candidate`` rejects lowercase lines, so a wrapped bold-band
    heading's tail is never nominated; ``_merge_wrapped`` then joins it
    because it carries the head's tier. The size path likewise rejects a
    lowercase tail of two words or fewer (``is_heading_fragment``), so size-promoted
    heads and tails join here too. The run is tracked as
    ``_merge_wrapped`` tracks it: it restarts wherever that merge would not
    join two adjacent same-tier entries.
    """
    absorbed = dict(nominated)
    run = ""
    for key in sorted(candidates):
        candidate = candidates[key]
        above = (key[0], key[1] - 1)
        if key in nominated:
            continues = (
                above in absorbed
                and absorbed[above] == nominated[key]
                and len(run.split()) + len(candidate.text.split()) <= _MERGE_MAX_WORDS
                and _mergeable(
                    candidates[above], candidate, base_size, has_sized_tier, run
                )
            )
            run = (
                _join_texts(run, candidate.text.strip())
                if continues
                else candidate.text.strip()
            )
        elif above in absorbed and _joins_heading_run(
            candidates[above],
            candidate,
            base_size,
            has_sized_tier,
            run=run,
            sized=True,
        ):
            absorbed[key] = absorbed[above]
            run = _join_texts(run, candidate.text.strip())
    return absorbed


def _assembled_row_eligible(
    index: FlowIndex,
    words: Sequence[Word],
    positions: dict[int, int],
    invalid_char_ids: frozenset[int],
) -> bool:
    """Admit complete source runs forming one owned visual row.

    Translate projection.rs L4828-L4905 without changing the single-source
    predicate also used by text_flow to select structural routing. The
    existing one-cell and provenance barriers remain stricter local guards.
    """
    if len({word.line_id for word in words}) <= 1:
        return False
    if len({word.id for word in words}) != len(words):
        return False
    if list(words) != sorted(words, key=lambda word: (word.bbox[0], word.id)):
        return False
    glyphs = [char_id for word in words for char_id in word.char_ids]
    if (
        len(set(glyphs)) != len(glyphs)
        or any(not 0 <= char_id < len(index.chars) for char_id in glyphs)
        or (
            bool(invalid_char_ids)
            and any(char_id in invalid_char_ids for char_id in glyphs)
        )
    ):
        return False
    runs: dict[int, list[Word]] = {}
    for word in words:
        runs.setdefault(word.line_id, []).append(word)
    boxes: list[BBox] = []
    for line_id, run in runs.items():
        if {word.id for word in run} != set(index.source_words.get(line_id, ())):
            return False
        if any(word.id not in positions for word in run):
            return False
        if sorted(positions[word.id] for word in run) != list(range(len(run))):
            return False
        boxes.append(bbox_union([word.bbox for word in run]))
    # Use the same running-top/height and abutting-piece predicate as the
    # owned visual assembler; raw source boundaries do not create new rows.
    from pypdftomd.visual_lines import row_continuation

    top = height = 0.0
    box: BBox | None = None
    for incoming in sorted(boxes, key=lambda item: (item[1], item[0])):
        raw = incoming[3] - incoming[1]
        incoming_height = min(24.0, max(1.0, raw))
        factor = 0.3 if raw > 24.0 and raw > height * 2.0 else 0.5
        if box is not None and (
            abs(incoming[1] - top) >= min(height, incoming_height) * factor
            and not row_continuation(incoming, box)
        ):
            return False
        top = min(top, incoming[1]) if box is not None else incoming[1]
        height = max(height, incoming_height)
        box = bbox_union([box, incoming]) if box is not None else incoming
    return gap_cells(words) == 1 and space_cells(index, words) == 1


def _has_list_marker(text: str) -> bool:
    """Port liteparse lists.rs L24-L74: bullets and strict decimal markers."""
    text = text.lstrip()
    return bool(_DECIMAL_LIST_RE.match(text)) or (
        len(text) > 1 and text[0] in _LIST_BULLETS and text[1].isspace()
    )


def _roman_value(text: str) -> int | None:
    """Port lists.rs L105-L132, including its permissive subtractive parse."""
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


def _ordered_marker(text: str) -> list[tuple[str, int]]:
    """Port lists.rs L134-L229 marker splitting and kind interpretations."""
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


@dataclass(slots=True)
class _OrderedRun:
    kind: str
    next_value: int
    indent: float
    last: int
    members: list[int]


def _ordered_list_rows(rows: Sequence[_Candidate]) -> set[int]:
    """Port lists.rs L238-L294 over one atomic row-text occurrence.

    Region-relative indent subtraction cancels within this occurrence, so
    differences of absolute x positions retain the exact 8pt tolerance.
    Bypasses retain the existing local barrier semantics.
    """
    runs: list[_OrderedRun] = []
    confirmed: set[int] = set()
    for position, row in enumerate(rows):
        if row.bypass_reason is not None:
            confirmed.update(
                i for run in runs if len(run.members) >= 2 for i in run.members
            )
            runs = []
            continue
        interpretations = _ordered_marker(row.text)
        for run in reversed(runs):
            if (
                position - run.last <= 12
                and abs(run.indent - row.bbox[0]) <= 8.0
                and (run.kind, run.next_value) in interpretations
            ):
                run.members.append(row.row)
                run.next_value += 1
                run.last = position
                break
        else:
            start = next((kind for kind, value in interpretations if value == 1), None)
            if start is not None:
                runs.append(_OrderedRun(start, 2, row.bbox[0], position, [row.row]))
    confirmed.update(i for run in runs if len(run.members) >= 2 for i in run.members)
    return confirmed


def _continues_list(previous: _Candidate, current: _Candidate) -> bool:
    """LP paragraph_flow with hanging-indent tolerance in one occurrence."""
    from dataclasses import replace

    adjusted = replace(
        current.line,
        bbox=(min(current.bbox[0], previous.bbox[0]), *current.bbox[1:]),
    )
    return continues_paragraph(previous.line, adjusted)


def _fragment_candidate(
    index: FlowIndex,
    *,
    leaf: int,
    position: int,
    word_ids: Sequence[int],
    is_row_text: bool,
    tiers: Sequence[Sequence[float]],
    extent: BBox | None,
    row: int = -1,
    eligible: bool = True,
    bypass_reason: str | None = None,
    occurrence: int = -1,
    assembled_row: bool = False,
    in_chart: bool = False,
) -> _Candidate | None:
    words = [index.words[word_id] for word_id in word_ids if word_id in index.words]
    if not words:
        return None
    text = " ".join(word.text for word in words).strip()
    if not text:
        return None
    spans = _fragment_spans(index, words)
    paragraph = _paragraph_line(index, words, extent)
    size = paragraph.size
    if spans:
        all_bold = all(is_bold_font(span.font, span.flags) for span in spans)
        all_italic = all(is_italic_font(span.font, span.flags) for span in spans)
    else:
        all_bold = all(word.bold for word in words)
        all_italic = all(word.italic for word in words)
    return _Candidate(
        leaf=leaf,
        position=position,
        source_line_ids=frozenset(word.line_id for word in words),
        text=text,
        bbox=bbox_union([word.bbox for word in words]),
        size=size,
        all_bold=all_bold,
        all_italic=all_italic,
        is_row_text=is_row_text,
        word_ids=tuple(word.id for word in words),
        tier=_match_tier(size, tiers),
        line=paragraph,
        row=row,
        eligible=eligible,
        bypass_reason=bypass_reason,
        members=tuple((occurrence, word.id) for word in words),
        assembled_row=assembled_row,
        in_chart=in_chart,
        inline=strip_inline(join_inline((word_inline(word) for word in words), " ")),
        axis_size=_fragment_axis_size(index, words, size),
    )


@dataclass(frozen=True, slots=True)
class _PeerItem:
    """One text run as pdf-inspector's line grouping reads it.

    ``y`` is the run's baseline, growing upward as in the peer's frame.
    """

    span_id: int
    x: float
    width: float
    y: float
    size: float
    bold: bool
    text: str


@dataclass(frozen=True, slots=True)
class _PeerLines:
    """pdf-inspector's page lines: each span's line mates and its words.

    ``mates`` maps a span ID to the span IDs of its line, itself included;
    ``owners`` maps it to the word IDs drawn from it.
    """

    mates: dict[int, frozenset[int]]
    owners: dict[int, frozenset[int]]


def _peer_items(index: FlowIndex) -> list[_PeerItem]:
    """The page's non-blank spans in source order, as the peer's text items.

    A MuPDF span stands in for a pdf-inspector text run; its origin is the
    run's baseline. The peer's super/subscript baseline snap (``line_y``) is
    not applied: no span carries a baseline shift.
    """
    return [
        _PeerItem(
            span.id,
            span.bbox[0],
            span.bbox[2] - span.bbox[0],
            -span.origin[1],
            span.size,
            is_bold_font(span.font, span.flags),
            index.char_runs.get(span.id, "").strip(),
        )
        for span in sorted(index.spans.values(), key=lambda span: span.id)
        if index.char_runs.get(span.id, "").strip()
    ]


def _peer_uses_y_sorting(items: Sequence[_PeerItem]) -> bool:
    """pdf-inspector ``should_use_y_sorting`` (``layout.rs`` L2922-L2958)."""
    if len(items) < _PEER_SORT_MIN_ITEMS:
        return False
    up = down = 0
    for previous, current in zip(items, items[1:], strict=False):
        delta = current.y - previous.y
        if delta > _PEER_JUMP_PT:
            up += 1
        elif delta < -_PEER_JUMP_PT:
            down += 1
    if up + down < _PEER_SORT_MIN_JUMPS:
        return False
    return up / (up + down) > _PEER_CHAOS_RATIO


def _peer_wordy(text: str, words: int, letters: int) -> bool:
    return (
        len(text.split()) >= words and sum(char.isalpha() for char in text) >= letters
    )


def _peer_joins(line: Sequence[_PeerItem], item: _PeerItem) -> bool:
    """Whether ``item`` joins the most recent ``line``: ``layout.rs`` L3000-L3076."""
    y_diff = abs(line[0].y - item.y)
    if y_diff >= _PEER_LINE_TOLERANCE_PT:
        return False
    first, last = line[0], line[-1]
    if y_diff > _PEER_Y_CHANGE_PT and (
        abs(item.x - first.x) < _PEER_SAME_X_PT or item.x < last.x - _PEER_LEFTWARD_PT
    ):
        return False
    gap = item.x - (last.x + last.width)
    if (
        gap > max(max(item.size, last.size) * _PEER_VOID_FACTOR, _PEER_VOID_MIN_PT)
        and item.text[:1].isalpha()
        and _peer_wordy(item.text, 3, 10)
        and _peer_wordy(" ".join(member.text for member in line), 2, 8)
        and (
            item.text[:1].islower()
            or (all(member.bold for member in line) and not item.bold)
        )
    ):
        return False
    return True


def _peer_lines(index: FlowIndex) -> _PeerLines:
    """Group the page's runs into lines as pdf-inspector's ``group_single_column``.

    ``layout.rs`` L2962-L3080 at ``ef52f77``: in stream order (source order
    here), or sorted by baseline then x when the stream jumps up the page,
    an item joins the most recent line when its baseline is within 3 pt of
    the line's first item's, unless the split rules (same x with a baseline
    change, a leftward step, a wide void before prose) start a new line.
    The peer groups per detected column (``order_multi_column_region``); this
    groups the whole page, as it does on a single-column page. A line's
    mates are every run that shares it.
    """
    items = _peer_items(index)
    if _peer_uses_y_sorting(items):
        items = sorted(items, key=lambda item: (-item.y, item.x))
    lines: list[list[_PeerItem]] = []
    for item in items:
        if lines and _peer_joins(lines[-1], item):
            lines[-1].append(item)
        else:
            lines.append([item])
    mates: dict[int, frozenset[int]] = {}
    for line in lines:
        members = frozenset(item.span_id for item in line)
        mates.update(dict.fromkeys(members, members))
    owners: dict[int, set[int]] = {}
    for word in index.words.values():
        for span in _fragment_spans(index, [word]):
            owners.setdefault(span.id, set()).add(word.id)
    return _PeerLines(mates, {span: frozenset(ids) for span, ids in owners.items()})


def _rows_joined_with_outside_words(
    index: FlowIndex, rows: Sequence[Sequence[int]], peer: _PeerLines
) -> frozenset[int]:
    """Row numbers whose words share a peer line with words outside the row.

    pdf-inspector's heading path reads whole lines: a row that joins another
    row's words, or prose outside its region, is one mixed line there, never
    a stand-alone heading line.
    """
    joined: set[int] = set()
    for row_no, row in enumerate(rows):
        row_words = frozenset(row)
        row_spans = {
            span.id
            for span in _fragment_spans(
                index,
                [index.words[word_id] for word_id in row if word_id in index.words],
            )
        }
        for span_id in row_spans:
            if peer.owners.get(span_id, row_words) - row_words or (
                peer.mates.get(span_id, frozenset()) - row_spans
            ):
                joined.add(row_no)
                break
    return frozenset(joined)


def _row_text_candidates(
    analysis: PageAnalysis,
    index: FlowIndex,
    visual: VisualLayout,
    tiers: Sequence[Sequence[float]],
) -> dict[tuple[int, int, int], _Candidate]:
    """Every non-empty row-text or chart row; ``eligible`` marks nominable ones.

    Ineligible rows stay as neighbour evidence, as every adjacent line is
    in liteparse. A ``chart`` region's printed rows are candidates too:
    pdf-inspector's line-local heading path (``convert.rs`` L1155-L1200 at
    ``ef52f77``) never consults chart regions, so decorative art typed as a
    chart does not take the title drawn over it out of the headings. A chart
    row whose words join words outside the row in pdf-inspector's line
    grouping (``_peer_lines``) is one mixed line there: not nominable.
    """
    positions = {
        word_id: position
        for line in analysis.text.lines
        for position, word_id in enumerate(line.word_ids)
    }
    found: dict[tuple[int, int, int], _Candidate] = {}
    peer: _PeerLines | None = None
    for leaf_no, leaf in enumerate(visual.leaves):
        for position, entry in enumerate(leaf.entries):
            if not isinstance(entry, FlowAtomic):
                continue
            if entry.occurrence < 0 or entry.occurrence >= len(index.leaves):
                continue
            result = index.leaves[entry.occurrence]
            in_chart = (result.region.kind, result.interpretation) == (
                "chart",
                "prose",
            )
            if result.interpretation != "row_text" and not in_chart:
                continue
            if in_chart and peer is None:
                peer = _peer_lines(index)
            shared = (
                _rows_joined_with_outside_words(index, result.text_rows, peer)
                if in_chart and peer is not None
                else frozenset[int]()
            )
            boxes = [
                index.words[word_id].bbox
                for row in result.text_rows
                for word_id in row
                if word_id in index.words
            ]
            extent = bbox_union(boxes) if boxes else None
            for row_no, row in enumerate(result.text_rows):
                words = [
                    index.words[word_id] for word_id in row if word_id in index.words
                ]
                if not words:
                    continue
                bypass = row_bypass_reason(index, words)
                eligible = (
                    bypass is None
                    and row_no not in shared
                    and row_text_eligible(index, words, positions)
                )
                assembled = (
                    bypass is None
                    and row_no not in shared
                    and not eligible
                    and _assembled_row_eligible(
                        index,
                        words,
                        positions,
                        analysis.geometry.invalid_char_ids,
                    )
                )
                candidate = _fragment_candidate(
                    index,
                    leaf=leaf_no,
                    position=position,
                    word_ids=[word.id for word in words],
                    is_row_text=True,
                    tiers=tiers,
                    extent=extent,
                    row=row_no,
                    eligible=eligible or assembled,
                    bypass_reason=bypass,
                    occurrence=entry.occurrence,
                    assembled_row=assembled,
                    in_chart=in_chart,
                )
                if candidate is not None:
                    found[(leaf_no, position, row_no)] = candidate
    return found


def _sequence_items(index: FlowIndex, candidate: _Candidate) -> list[SequenceItem]:
    """Return the fragment's non-blank spans as the sequence rules read them."""
    words = [index.words[word_id] for word_id in candidate.word_ids]
    return [
        SequenceItem(
            index.char_runs.get(span.id, ""),
            span.font,
            span.size,
            is_bold_font(span.font, span.flags),
            span.bbox[0],
            span.axis_size,
        )
        for span in _fragment_spans(index, words)
        if index.char_runs.get(span.id, "").strip()
    ]


def _in_heading_sequence(
    index: FlowIndex,
    candidate: _Candidate,
    previous: _Candidate | None,
    following: _Candidate | None,
    *,
    open_line: _Candidate | None,
    sequences: frozenset[SequenceHeading],
    page_number: int,
    list_member: bool,
) -> bool:
    """Whether a document numbering hierarchy supports this line as a heading.

    pdf-inspector heading.rs L329-L504 promotes the lines
    :func:`~pypdftomd.heading_sequences.find_heading_sequences`
    returns; the peer's ``excluded_lines`` and paragraph state are applied
    here as the vetoes and paragraph breaks above and below the line. A list
    member never is one: source-built list controls falsify the numbered
    exception for assembled rows, as on the bold path. A chart-region row
    never is one: pdf-inspector adds lines in a chart region to
    ``sequence_excluded_lines`` (``convert.rs`` L805-L816).
    """
    if not sequences or list_member or candidate.in_chart:
        return False
    text = candidate.text.strip()
    items = _sequence_items(index, candidate)
    if not items:
        return False
    bold = mostly_bold(items)
    numbering = sequence_numbering(text, bold=bold)
    if numbering is None:
        return False
    kind, parts = numbering
    heading = SequenceHeading(
        page_number, kind, parts, dominant_font(items), bold, x_bucket(items)
    )
    if heading not in sequences:
        return False
    if (
        is_vetoed_heading(text, typography_gated=True)
        or _is_caption(text)
        or _is_attribution(text)
        or _has_close_enumeration_neighbour(candidate, open_line, following)
    ):
        return False
    if not _breaks(candidate, open_line):
        return False
    return following is None or _breaks(following, candidate)


def _sidebar_style(
    index: FlowIndex, candidate: _Candidate
) -> tuple[str, bool, int] | None:
    """The fragment's dominant face, boldness and 24 pt indent bucket."""
    items = _sequence_items(index, candidate)
    if not items or candidate.is_row_text:
        return None
    return dominant_font(items), mostly_bold(items), x_bucket(items)


def _in_sidebar_label(
    index: FlowIndex,
    candidate: _Candidate,
    previous: _Candidate | None,
    following: _Candidate | None,
    beyond: _Candidate | None,
    *,
    open_line: _Candidate | None,
    sidebar: frozenset[SidebarHeading],
    page_number: int,
    list_member: bool,
) -> bool:
    """Whether the document's sidebar style supports this line as a heading.

    pdf-inspector heading.rs L394-L504 promotes the labels
    :func:`~pypdftomd.heading_sequences.find_sidebar_headings`
    returns. A label is supported by its page, collapsed text, face and
    indent, so body or caption text beside it never joins it. A wrapped
    label sits on two adjacent fragments of one flow leaf: the head or the
    tail nominates its continuation only when the two fragments' joined text
    equals the supported label, and ``_merge_wrapped`` then joins them. The
    paragraph breaks around the whole label apply as they do for a numbered
    line: above the head (``open_line``) and below the tail (``beyond`` after
    a head, ``following`` after a tail). A tail is nominated only once its
    head is, as ``open_line`` is then absent.
    """
    if not sidebar or list_member or candidate.in_chart or candidate.is_row_text:
        return False
    style = _sidebar_style(index, candidate)
    if style is None or not style[1]:
        return False
    font, _, bucket = style

    def supported(first: _Candidate, second: _Candidate | None, at: int) -> str | None:
        text = first.text if second is None else f"{first.text} {second.text}"
        label = SidebarHeading(page_number, " ".join(text.split()), font, at)
        return label.text if label in sidebar else None

    def neighbour_bucket(neighbour: _Candidate | None) -> int | None:
        found = None if neighbour is None else _sidebar_style(index, neighbour)
        return found[2] if found is not None and found[1] and found[0] == font else None

    following_bucket = neighbour_bucket(following)
    previous_bucket = neighbour_bucket(previous)
    if (label := supported(candidate, None, bucket)) is not None:
        breaks = _breaks(candidate, open_line) and (
            following is None or _breaks(following, candidate)
        )
    elif (
        following is not None
        and following_bucket is not None
        and (label := supported(candidate, following, bucket)) is not None
    ):
        breaks = _breaks(candidate, open_line) and (
            beyond is None or _breaks(beyond, following)
        )
    elif (
        previous is not None
        and previous_bucket is not None
        and (label := supported(previous, candidate, previous_bucket)) is not None
    ):
        breaks = open_line is None and (
            following is None or _breaks(following, candidate)
        )
    else:
        return False
    return breaks and not (
        is_vetoed_heading(label, typography_gated=True)
        or _is_caption(label)
        or _is_attribution(label)
    )


def _nominate(
    index: FlowIndex,
    candidate: _Candidate,
    previous: _Candidate | None,
    following: _Candidate | None,
    tiers: Sequence[Sequence[float]],
    base_size: float,
    *,
    open_line: _Candidate | None,
    list_member: bool = False,
    sequences: frozenset[SequenceHeading] = frozenset(),
    sidebar: frozenset[SidebarHeading] = frozenset(),
    beyond: _Candidate | None = None,
    page_number: int = 0,
) -> tuple[int, bool] | None:
    """Nominate a size level, else fall through to the bold path.

    liteparse filters a failed size level to None and continues to the
    list and bold-heading rules (classify.rs L681-L743, L979-L991); the
    bold level sits one below the size-promoted tiers. A line neither
    path admits is a heading at the bold level when a document numbering
    hierarchy supports it (pdf-inspector heading.rs L329-L504). The flag
    marks a bold-path admission. A displaced-sidebar label (the same
    function's sidebar branch) is the last resort and takes the flag too:
    its own document-wide density guard replaces the page density cap, and
    the framed-caption companion guard still applies to it. ``beyond`` is
    the fragment after ``following``. Chart rows retain their existing early
    0.95 x body floor (convert.rs L1150-L1160 at
    ``ef52f77``).
    """
    text = candidate.text.strip()
    if candidate.in_chart and candidate.size < _PEER_BODY_FLOOR * base_size:
        return None
    if (
        candidate.tier is not None
        and _sized_tier(candidate, base_size)
        and _keeps_size_level(candidate, open_line)
        and not is_purely_numeric(text)
        and not is_vetoed_heading(text, typography_gated=True, size_promoted=True)
    ):
        return candidate.tier, False
    level = min(_size_tier_count(tiers, base_size), _MAX_HEADING_LEVEL - 1)
    if _bold_candidate(
        index,
        candidate,
        previous,
        following,
        open_line=open_line,
        base_size=base_size,
        has_sized_tier=_size_tier_count(tiers, base_size) > 0,
        list_member=list_member,
    ):
        return level, True
    if _in_heading_sequence(
        index,
        candidate,
        previous,
        following,
        open_line=open_line,
        sequences=sequences,
        page_number=page_number,
        list_member=list_member,
    ):
        return level, False
    if _in_sidebar_label(
        index,
        candidate,
        previous,
        following,
        beyond,
        open_line=open_line,
        sidebar=sidebar,
        page_number=page_number,
        list_member=list_member,
    ):
        return level, True
    return None


def _is_contents_marker(text: str) -> bool:
    """Port pdf-inspector ``is_toc_marker_heading`` (analysis.rs L203-L206)."""
    return text.strip().rstrip(":").strip().lower() in {"contents", "table of contents"}


def _suppress_after_contents_marker(
    candidates: dict[tuple[int, ...], _Candidate],
    kept: dict[tuple[int, ...], int],
) -> dict[tuple[int, ...], int]:
    """Port pdf-inspector's ``toc_suppress_page`` (convert.rs L1136, L1214-L1216).

    A kept heading reading ``Contents`` or ``Table of Contents`` turns off
    every later heading on its page, in flow order; it stays a heading.
    """
    ordered = sorted(kept)
    for slot, key in enumerate(ordered):
        if _is_contents_marker(candidates[key].text):
            later = set(ordered[slot + 1 :])
            return {key: tier for key, tier in kept.items() if key not in later}
    return kept


def _size_tier_count(tiers: Sequence[Sequence[float]], base_size: float) -> int:
    """Count liteparse ``heading_map`` entries: size-promoted tiers only.

    Body-size bold tiers (the fontstats bold fallback) are not size
    levels, so they do not push the bold path deeper.
    """
    return sum(
        1
        for cluster in tiers
        if cluster
        and (
            base_size <= 0
            or abs(max(cluster) - base_size) / base_size >= _BODY_TIER_RATIO
        )
    )


def _keeps_size_level(candidate: _Candidate, open_line: _Candidate | None) -> bool:
    """Apply liteparse's size-promotion guards (classify.rs L681-L743) in order.

    ``open_line`` is the open paragraph line directly above, absent after a
    heading or barrier, as liteparse's ``state.paragraph`` is.
    """
    text = candidate.text.strip()
    if _is_caption(text):
        return False
    if _continues_open_paragraph(candidate, open_line):
        return False
    if len(text) > _HEADING_MAX_TEXT_CHARS:
        return False
    if _is_attribution(text):
        return False
    return not ((". " in text or ": " in text) and text.endswith("-"))


def _continues_open_paragraph(
    candidate: _Candidate, open_line: _Candidate | None
) -> bool:
    if open_line is None:
        return False
    text = candidate.text.strip()
    starts_lower = text[:1].islower()
    hyphen_wrap = _ends_hyphenated(open_line.text)
    sentence_tail = (
        starts_lower
        and _ends_sentence_final(text)
        and not _ends_sentence_final(open_line.text)
    )
    continuation = not _breaks(candidate, open_line) or sentence_tail
    return (starts_lower or hyphen_wrap) and continuation


def _sized_tier(candidate: _Candidate, base_size: float) -> bool:
    return base_size <= 0 or abs(candidate.size - base_size) / base_size >= (
        _BODY_TIER_RATIO
    )


def classify_flow_headings(
    analysis: PageAnalysis,
    flow: FlowLayout | None,
    font_stats: DocumentFontStats,
    *,
    visual: VisualLayout | None = None,
) -> FlowHeadings:
    """Classify staged flow fragments, returning tiers and merged texts.

    Tiers are 0-based Markdown levels; the bold path sits one level below
    the size-promoted tiers and an empty tier map still yields H1.
    """
    tiers = [list(tier) for tier in font_stats.heading_tiers]
    index = build_flow_index(analysis)
    visual = visual if visual is not None else build_visual_layout(analysis, flow)
    candidates: dict[tuple[int, int], _Candidate] = {}
    for leaf_no, (leaf, extent) in enumerate(
        zip(visual.leaves, leaf_extents(visual), strict=True)
    ):
        for position, entry in enumerate(leaf.entries):
            if not isinstance(entry, VisualLine):
                continue
            candidate = _Candidate(
                leaf=leaf_no,
                position=position,
                source_line_ids=entry.source_line_ids,
                text=entry.text,
                inline=pieces_inline(entry.pieces, index.words),
                bbox=entry.bbox,
                size=entry.heading_size,
                all_bold=entry.all_bold,
                all_italic=entry.all_italic,
                is_row_text=False,
                word_ids=tuple(piece.word_id for piece in entry.pieces),
                tier=_match_tier(entry.heading_size, tiers),
                line=visual_paragraph_line(entry, extent),
                members=tuple(
                    (piece.occurrence, piece.word_id) for piece in entry.pieces
                ),
                axis_size=entry.axis_size or entry.heading_size,
            )
            candidates[(leaf_no, position)] = candidate
    lines = {key: candidate.line for key, candidate in candidates.items()}
    rows = _row_text_candidates(analysis, index, visual, tiers)
    by_entry: dict[tuple[int, int], list[int]] = {}
    for _, position_row in rows.items():
        by_entry.setdefault((position_row.leaf, position_row.position), []).append(
            position_row.row
        )
    row_order = {key: sorted(row_nos) for key, row_nos in by_entry.items()}
    ordered_rows = {
        key: _ordered_list_rows([rows[(*key, row)] for row in order])
        for key, order in row_order.items()
    }
    caption_candidates: dict[tuple[int, ...], _Candidate] = {
        **candidates,
        **{
            key: candidate
            for key, candidate in rows.items()
            if candidate.eligible
            and candidate.bypass_reason is None
            and not _has_list_marker(candidate.text)
            and candidate.row not in ordered_rows[(candidate.leaf, candidate.position)]
        },
    }
    caption_geometry = {
        key: geometry
        for key, candidate in caption_candidates.items()
        if (geometry := _caption_geometry(index, candidate, font_stats.base_size))
        is not None
    }
    isolation = _caption_isolation_lines(index)
    caption_units: list[CaptionUnit] = []
    caption_keys: set[tuple[int, ...]] = set()
    caption_ends: set[tuple[int, ...]] = set()
    attempted: set[tuple[int, ...]] = set()
    for key, candidate in candidates.items():
        if key in caption_keys or not is_diagram_caption(candidate.text):
            continue
        # Include missing visual positions so a barrier cannot be skipped.
        order = [
            (key[0], position) for position in range(len(visual.leaves[key[0]].entries))
        ]
        unit, run = _caption_unit(
            key,
            order,
            caption_candidates,
            caption_geometry,
            isolation,
            font_stats.caption_paragraph_threshold,
            allow_wrap=key not in attempted,
        )
        caption_units.append(unit)
        caption_keys.update(unit.keys)
        caption_ends.add(unit.keys[-1])
        attempted.update(run)
    list_lines: dict[tuple[int, int], _Candidate] = {}
    nominated: dict[tuple[int, ...], int] = {}
    cap_exempt: set[tuple[int, ...]] = set()
    every: dict[tuple[int, ...], _Candidate] = {}
    for key, candidate in candidates.items():
        every[key] = candidate
        if key in caption_keys:
            continue
        above = (key[0], key[1] - 1)
        previous = candidates.get(above)
        following = candidates.get((key[0], key[1] + 1))
        nomination = _nominate(
            index,
            candidate,
            previous,
            following,
            tiers,
            font_stats.base_size,
            open_line=None if above in nominated or above in caption_ends else previous,
            sequences=font_stats.heading_sequences,
            sidebar=font_stats.sidebar_headings,
            beyond=candidates.get((key[0], key[1] + 2)),
            page_number=analysis.geometry.page_number,
        )
        if nomination is not None:
            if nomination[1] and _is_framed_caption_companion(
                analysis, index, candidate, font_stats.base_size
            ):
                caption_units.append(
                    CaptionUnit(
                        (key,),
                        candidate.text,
                        frozenset(candidate.members),
                        candidate.inline,
                    )
                )
                caption_ends.add(key)
                continue
            nominated[key] = nomination[0]
            if nomination[1]:
                cap_exempt.add(key)
    for key, candidate in rows.items():
        group = candidate.leaf, candidate.position
        if candidate.bypass_reason is not None:
            list_lines.pop(group, None)
            continue
        list_line = list_lines.get(group)
        list_member = (
            _has_list_marker(candidate.text)
            or candidate.row in ordered_rows[group]
            or (list_line is not None and _continues_list(list_line, candidate))
        )
        if not candidate.eligible:
            if list_member:
                list_lines[group] = candidate
            else:
                list_lines.pop(group, None)
            continue
        every[key] = candidate
        order = row_order[(candidate.leaf, candidate.position)]
        if key in caption_keys:
            continue
        if (
            key in caption_candidates
            and not list_member
            and is_diagram_caption(candidate.text)
        ):
            unit, run = _caption_unit(
                key,
                [(*group, row) for row in order],
                caption_candidates,
                caption_geometry,
                isolation,
                font_stats.caption_paragraph_threshold,
                allow_wrap=key not in attempted,
            )
            caption_units.append(unit)
            caption_keys.update(unit.keys)
            caption_ends.add(unit.keys[-1])
            attempted.update(run)
            # The peer caption branch clears paragraph state, not list state.
            continue
        slot = order.index(candidate.row)
        before = rows.get((key[0], key[1], order[slot - 1])) if slot > 0 else None
        after = (
            rows.get((key[0], key[1], order[slot + 1]))
            if slot + 1 < len(order)
            else None
        )
        if before is not None and before.bypass_reason is not None:
            before = None
        if after is not None and after.bypass_reason is not None:
            after = None
        nomination = _nominate(
            index,
            candidate,
            before,
            after,
            tiers,
            font_stats.base_size,
            open_line=(
                None
                if before is None
                or (key[0], key[1], before.row) in nominated
                or (key[0], key[1], before.row) in caption_ends
                else before
            ),
            list_member=list_member,
            sequences=font_stats.heading_sequences,
            page_number=analysis.geometry.page_number,
        )
        if nomination is not None:
            nominated[key] = nomination[0]
            if nomination[1]:
                cap_exempt.add(key)
        # A heading flushes the peer paragraph/list state. The numbered-bold
        # exception stays excluded for assembled rows: the source-built
        # fragmented decimal and lettered instruction controls falsify it.
        if nomination is not None or not list_member:
            list_lines.pop(group, None)
        else:
            list_lines[group] = candidate
    kept, populations = _apply_density_caps(
        every, nominated, frozenset(cap_exempt), font_stats.base_size
    )
    kept = _suppress_after_contents_marker(every, kept)
    fragment_kept = {
        (key[0], key[1]): tier for key, tier in kept.items() if len(key) == 2
    }
    row_kept = {
        (key[0], key[1], key[2]): tier for key, tier in kept.items() if len(key) == 3
    }
    candidates = {
        key: candidate
        for key, candidate in candidates.items()
        if key not in caption_keys
    }
    fragment_kept = _absorb_continuations(
        candidates,
        fragment_kept,
        font_stats.base_size,
        _size_tier_count(tiers, font_stats.base_size) > 0,
    )
    merged = _merge_wrapped(
        candidates,
        fragment_kept,
        font_stats.base_size,
        _size_tier_count(tiers, font_stats.base_size) > 0,
    )
    texts, word_ids, members, inlines = _merged_text(candidates, fragment_kept, merged)
    return FlowHeadings(
        merged,
        texts,
        row_kept,
        word_ids,
        lines,
        populations,
        tuple(
            (key, candidate.bypass_reason)
            for key, candidate in rows.items()
            if candidate.bypass_reason is not None
        ),
        members,
        tuple(caption_units),
        inlines,
    )


def _apply_density_caps(
    candidates: dict[tuple[int, ...], _Candidate],
    nominated: dict[tuple[int, ...], int],
    exempt: frozenset[tuple[int, ...]],
    base_size: float,
) -> tuple[dict[tuple[int, ...], int], HeadingPopulations]:
    """Demote body-size nominations on a page whose heading share is too high.

    ``exempt`` holds every bold-path nomination: neither pdf-inspector's
    scored bold path nor liteparse caps bold headings, so only size-level
    and sequence nominations stay capped.
    """
    denominator = frozenset(
        line_id
        for candidate in candidates.values()
        for line_id in candidate.source_line_ids
    )
    total = len(denominator)
    headed: set[int] = set()
    per_tier: dict[int, set[int]] = {}
    for key, tier in nominated.items():
        ids = candidates[key].source_line_ids
        headed.update(ids)
        per_tier.setdefault(tier, set()).update(ids)
    activated = total >= _MIN_LINES_FOR_DENSITY
    tripped = activated and (
        len(headed) / total > _SEQUENCE_DENSITY_CAP
        or any(len(lines) / total > _STRUCT_OVERUSE_CAP for lines in per_tier.values())
    )
    kept = {
        key: tier
        for key, tier in nominated.items()
        if not tripped
        or key in exempt
        or base_size <= 0
        or candidates[key].size >= 1.2 * base_size
    }
    evidence = HeadingPopulations(
        denominator,
        frozenset(headed),
        tuple((tier, frozenset(ids)) for tier, ids in sorted(per_tier.items())),
        activated,
        tripped,
        tuple(
            HeadingNomination(
                key,
                tier,
                candidates[key].source_line_ids,
                candidates[key].size,
                base_size > 0 and candidates[key].size >= 1.2 * base_size,
                key in kept,
            )
            for key, tier in nominated.items()
        ),
    )
    return kept, evidence


def _merge_wrapped(
    candidates: dict[tuple[int, int], _Candidate],
    nominated: dict[tuple[int, int], int],
    base_size: float,
    has_sized_tier: bool,
) -> dict[tuple[int, int], int]:
    by_leaf: dict[int, list[int]] = {}
    for leaf_no, position in nominated:
        by_leaf.setdefault(leaf_no, []).append(position)
    merged = dict(nominated)
    for leaf_no, positions in by_leaf.items():
        ordered = sorted(positions)
        cursor = 0
        while cursor < len(ordered):
            anchor = (leaf_no, ordered[cursor])
            if anchor not in merged:
                cursor += 1
                continue
            tier = merged[anchor]
            accumulated = candidates[anchor].text.strip()
            words = len(accumulated.split())
            previous = candidates[anchor]
            expected = ordered[cursor] + 1
            follower = cursor + 1
            while follower < len(ordered) and ordered[follower] == expected:
                key = (leaf_no, ordered[follower])
                if merged.get(key) != tier:
                    break
                current = candidates[key]
                if words + len(current.text.split()) > _MERGE_MAX_WORDS:
                    break
                if not _mergeable(
                    previous, current, base_size, has_sized_tier, accumulated
                ):
                    break
                accumulated = _join_texts(accumulated, current.text.strip())
                words += len(current.text.split())
                previous = current
                expected += 1
                merged.pop(key)
                follower += 1
            cursor = follower
    return merged


def _mergeable(
    previous: _Candidate,
    current: _Candidate,
    base_size: float,
    has_sized_tier: bool,
    accumulated: str,
) -> bool:
    gap = current.bbox[1] - previous.bbox[3]
    if not (-previous.size * 0.5 <= gap < 2.0 * previous.size):
        return False
    head = accumulated.rstrip()
    tail = current.text.strip()
    if (_starts_with_section_number(head) and _starts_with_section_number(tail)) or (
        _ENUMERATION_START_RE.match(head) is not None
        and _starts_with_dotted_section_number(tail)
        and _continues_enumeration_label(head, tail)
    ):
        return False
    if not base_size or abs(previous.size - base_size) / base_size >= _BODY_TIER_RATIO:
        return True
    if (previous.all_bold, previous.all_italic) != (
        current.all_bold,
        current.all_italic,
    ):
        return False
    if head.endswith((".", ":", ";", "!", "?")) and not (
        _has_sub_gate_level(previous, base_size, has_sized_tier)
        and _peer_level(current, base_size, has_sized_tier)
        == _peer_level(previous, base_size, has_sized_tier)
    ):
        # Two lines with the same tier level join by the peer's same-level rule
        # (preprocess.rs L78-L90), which has no terminal-punctuation condition.
        return False
    first = next((char for char in tail if char.isalpha()), "")
    if first.islower():
        return True
    # liteparse classify.rs L758-L805: an active heading run absorbs a
    # same-style line without a list marker or mid-sentence ". ".
    return not _has_list_marker(tail) and ". " not in tail


def _merges_number_lead_in(leader: _Candidate, anchor: _Candidate) -> bool:
    if not _is_section_number_lead_in(leader):
        return False
    if not anchor.all_bold or leader.size <= 0 or anchor.size <= 0:
        return False
    if abs(leader.size - anchor.size) > SIZE_MISMATCH_PT:
        return False
    head = anchor.text.strip()
    first = next((char for char in head if char.isalpha()), "")
    if not first.isupper():
        return False
    overlap = min(leader.bbox[3], anchor.bbox[3]) - max(leader.bbox[1], anchor.bbox[1])
    height = min(leader.bbox[3] - leader.bbox[1], anchor.bbox[3] - anchor.bbox[1])
    if height <= 0 or overlap < 0.5 * height:
        return False
    gap = anchor.bbox[0] - leader.bbox[2]
    return 0 <= gap <= _LEAD_IN_TAB_STOP_FACTOR * leader.size


def _join_texts(first: str, second: str) -> str:
    head = first.rstrip()
    tail = second.strip()
    lead = next((char for char in tail if char.isalpha()), "")
    # liteparse paragraphs.rs L85-L128: dehyphenate only before a lowercase tail.
    if head.endswith("-") and len(head) >= 2 and head[-2].isalnum() and lead.islower():
        return f"{head[:-1]}{tail}"
    return f"{head} {tail}"


def _merged_text(
    candidates: dict[tuple[int, int], _Candidate],
    nominated: dict[tuple[int, int], int],
    merged: dict[tuple[int, int], int],
) -> tuple[
    dict[tuple[int, int], str],
    dict[tuple[int, int], frozenset[int]],
    dict[tuple[int, int], frozenset[tuple[int, int]]],
    dict[tuple[int, int], InlineText],
]:
    """Return each heading's merged text and the word IDs that text covers."""
    texts: dict[tuple[int, int], str] = {}
    covered: dict[tuple[int, int], frozenset[int]] = {}
    members: dict[tuple[int, int], frozenset[tuple[int, int]]] = {}
    inlines: dict[tuple[int, int], InlineText] = {}
    for anchor, tier in merged.items():
        text = candidates[anchor].text.strip()
        inline = strip_inline(candidates[anchor].inline)
        ids = set(candidates[anchor].word_ids)
        member_ids = set(candidates[anchor].members)
        leader = candidates.get((anchor[0], anchor[1] - 1))
        if (
            leader is not None
            and (anchor[0], anchor[1] - 1) not in nominated
            and _merges_number_lead_in(leader, candidates[anchor])
        ):
            text = f"{leader.text.strip()} {text}"
            inline = join_inline((strip_inline(leader.inline), inline), " ")
            ids.update(leader.word_ids)
            member_ids.update(leader.members)
        position = anchor[1] + 1
        while True:
            key = (anchor[0], position)
            if key in merged or nominated.get(key) != tier:
                break
            if key not in candidates:
                break
            text = _join_texts(text, candidates[key].text.strip())
            inline = joined_inline(inline, candidates[key].inline, text)
            ids.update(candidates[key].word_ids)
            member_ids.update(candidates[key].members)
            position += 1
        texts[anchor] = text
        inlines[anchor] = inline
        covered[anchor] = frozenset(ids)
        members[anchor] = frozenset(member_ids)
    return texts, covered, members, inlines


__all__ = ["FlowHeadings", "classify_flow_headings"]
