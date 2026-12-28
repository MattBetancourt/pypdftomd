# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# bidi.rs and projection.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Immutable owned visual lines inside the staged cutter's leaf boundaries.

Original glyphs supply typography; source runs supply the y bands. This
module neither transfers ownership nor reconstructs Unicode bidirectional text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from pypdftomd.geometry import bbox_union, valid_bbox
from pypdftomd.links import join_inline, word_inline
from pypdftomd.page_model import FlowAtomic, FlowFragment, InlineText
from pypdftomd.reading_order import terminal_results
from pypdftomd.text_lines import WORD_GAP_EM, is_bold_font, is_italic_font

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import (
        FlowLayout,
        PageAnalysis,
        RegionResult,
        Script,
        Span,
        Word,
    )


@dataclass(frozen=True, slots=True)
class DirectionVote:
    """The pinned whole-piece vote, separate from geometric direction."""

    rtl: int
    ltr: int
    ascii_only: bool

    @property
    def is_rtl(self) -> bool:
        return not self.ascii_only and self.rtl > self.ltr


@dataclass(frozen=True, slots=True)
class VisualPiece:
    """One original word; its characters always retain source order."""

    occurrence: int
    owner: int
    word_id: int
    line_id: int
    char_ids: tuple[int, ...]
    span_ids: tuple[int, ...]
    text: str
    bbox: BBox
    direction: tuple[float, float]
    source_whitespace_before: str
    display_separator: str
    script: Script = "base"


def pieces_inline(
    pieces: Sequence[VisualPiece], words: Mapping[int, Word]
) -> InlineText:
    """Retain original glyph targets and the established display separators."""
    return join_inline(
        join_inline(
            (
                InlineText(((piece.display_separator, None),)),
                word_inline(words[piece.word_id], staged=True, char_ids=piece.char_ids),
            )
        )
        for piece in pieces
    )


@dataclass(frozen=True, slots=True)
class SpanContribution:
    """Only original glyphs actually belonging to this member contribute."""

    occurrence: int
    owner: int
    word_id: int
    span_id: int
    char_ids: tuple[int, ...]
    count: int
    size: float
    font: str
    bold: bool
    italic: bool
    monospace: bool
    axis_size: float = 0.0


@dataclass(frozen=True, slots=True)
class VisualLine:
    leaf_index: int
    segment_index: int
    position: int
    members: tuple[FlowFragment, ...]
    pieces: tuple[VisualPiece, ...]
    text: str
    bbox: BBox
    char_ids: tuple[int, ...]
    source_line_ids: frozenset[int]
    size: float
    heading_size: float
    font: str
    all_bold: bool
    all_italic: bool
    uniform_bold: bool | None
    uniform_style: tuple[bool, bool, bool] | None
    rtl_votes: DirectionVote
    contributions: tuple[SpanContribution, ...]
    size_is_estimated: bool = False
    axis_size: float = 0.0
    all_monospace: bool = False


@dataclass(frozen=True, slots=True)
class VisualBypass:
    leaf_index: int
    segment_index: int
    position: int
    members: tuple[FlowFragment, ...]
    pieces: tuple[VisualPiece, ...]
    text: str
    reason: str
    rtl_votes: DirectionVote


@dataclass(frozen=True, slots=True)
class VisualRule:
    """A retained horizontal rule that interrupts prose without emitting text."""

    bbox: BBox
    text: str = ""
    members: tuple[FlowFragment, ...] = ()
    pieces: tuple[VisualPiece, ...] = ()


VisualEntry = VisualLine | VisualBypass | VisualRule | FlowAtomic


@dataclass(frozen=True, slots=True)
class VisualLeaf:
    entries: tuple[VisualEntry, ...]
    under_cut: bool = False


@dataclass(frozen=True, slots=True)
class VisualLayout:
    leaves: tuple[VisualLeaf, ...] = ()


@dataclass(frozen=True, slots=True)
class _Item:
    member: FlowFragment
    pieces: tuple[VisualPiece, ...]
    bbox: BBox
    ordinal: int


@dataclass(frozen=True, slots=True)
class _Index:
    analysis: PageAnalysis
    words: dict[int, Word]
    results: list[RegionResult]
    spans: dict[int, Span]
    directions: dict[int, tuple[float, float]]
    previous: dict[int, Word]


def _index(analysis: PageAnalysis) -> _Index:
    words = {word.id: word for word in analysis.text.words}
    previous: dict[int, Word] = {}
    for line in analysis.text.lines:
        prior: Word | None = None
        for word_id in line.word_ids:
            word = words.get(word_id)
            if word is not None:
                if prior is not None:
                    previous[word_id] = prior
                prior = word
    return _Index(
        analysis,
        words,
        terminal_results(analysis.results),
        {span.id: span for span in analysis.geometry.spans},
        {line.id: line.direction for line in analysis.geometry.lines},
        previous,
    )


def eligible_prose(result: RegionResult) -> bool:
    """The complete adopted ordinary-prose eligibility matrix."""
    return result.interpretation == "prose" and result.region.kind in {
        "prose",
        "aligned_block",
        "ruled_frame",
    }


def direction_vote(pieces: Sequence[str]) -> DirectionVote:
    """Classify whole-piece text direction by inclusive Unicode ranges, ASCII shortcut, and strict majority."""
    ascii_only = all(piece.isascii() for piece in pieces)
    if ascii_only:
        return DirectionVote(
            0, sum(char.isalpha() for piece in pieces for char in piece), True
        )
    rtl = 0
    ltr = 0
    for piece in pieces:
        for char in piece:
            value = ord(char)
            if (
                0x0590 <= value <= 0x05FF
                or 0x0600 <= value <= 0x07BF
                or 0x0800 <= value <= 0x085F
                or 0x08A0 <= value <= 0x08FF
                or 0xFB1D <= value <= 0xFDFF
                or 0xFE70 <= value <= 0xFEFF
                or 0x10800 <= value <= 0x10FFF
                or 0x1E800 <= value <= 0x1EFFF
            ):
                rtl += 1
            elif char.isalpha():
                ltr += 1
    return DirectionVote(rtl, ltr, ascii_only)


def _pieces(
    index: _Index,
    word: Word,
    occurrence: int,
    owner: int,
) -> list[VisualPiece]:
    """Split one word into one piece per contiguous same-span run.

    Separate source pieces keep their own identity so the staged display can
    separate them; a single-span word yields exactly one piece as before.
    """
    chars = index.analysis.geometry.chars
    previous = index.previous.get(word.id)
    whitespace = ""
    if (
        previous is not None
        and previous.line_id == word.line_id
        and previous.char_ids
        and word.char_ids
    ):
        first, last = max(previous.char_ids) + 1, min(word.char_ids)
        whitespace = "".join(
            char.text for char in chars[first:last] if char.text.isspace()
        )
    direction = index.directions.get(word.line_id, (1.0, 0.0))
    runs = word.span_runs or (
        (
            chars[word.char_ids[0]].span_id if word.char_ids else -1,
            word.staged_text if word.staged_text is not None else word.text,
            word.char_ids,
        ),
    )
    pieces: list[VisualPiece] = []
    for position, (_, staged, ids) in enumerate(runs):
        if not ids:
            continue
        boxes = tuple(chars[i].bbox for i in ids if 0 <= i < len(chars))
        pieces.append(
            VisualPiece(
                occurrence,
                owner,
                word.id,
                word.line_id,
                tuple(ids),
                tuple(
                    dict.fromkeys(chars[i].span_id for i in ids if 0 <= i < len(chars))
                ),
                staged,
                bbox_union(boxes) if boxes else word.bbox,
                direction,
                whitespace if position == 0 else "",
                " " if previous is not None or position > 0 else "",
                word.run_scripts[position]
                if position < len(word.run_scripts)
                else "base",
            )
        )
    return pieces


def _items(
    index: _Index,
    member: FlowFragment,
    ordinal: int,
) -> list[_Item]:
    owner = index.results[member.occurrence].region.id
    items: list[_Item] = []
    for ids in member.run_word_ids or (member.word_ids,):
        pieces: list[VisualPiece] = []
        for word_id in ids:
            word = index.words.get(word_id)
            if word is None:
                continue
            pieces.extend(_pieces(index, word, member.occurrence, owner))
        if pieces:
            fragment = FlowFragment(
                member.occurrence,
                member.line_id,
                ids,
                member.bypass_reason,
                (ids,),
            )
            items.append(
                _Item(
                    fragment,
                    tuple(pieces),
                    bbox_union([p.bbox for p in pieces]),
                    ordinal + len(items),
                )
            )
    return items


_MONOSPACE_NAME_PARTS: Final = (
    "mono",
    "courier",
    "consolas",
    "menlo",
    "source code",
    "sourcecode",
    "inconsolata",
    "fira code",
    "firacode",
)
_HACK_FONT_RE: Final = re.compile(
    r"(?:^|[^a-z])hack(?:$|[^a-z]|nerd|nf[mp]?(?:$|[^a-z])|(?:regular|bold|italic|oblique)+(?:$|[^a-z]))"
)


def is_monospace_font(font: str, flags: int) -> bool:
    """Return whether a span uses a monospace font by fixed-pitch flag or name hint."""
    if flags & 8:
        return True
    lowered = font.lower()
    return (
        any(name in lowered for name in _MONOSPACE_NAME_PARTS)
        or _HACK_FONT_RE.search(lowered) is not None
    )


def _contributions(
    index: _Index,
    pieces: Sequence[VisualPiece],
) -> tuple[SpanContribution, ...]:
    analysis = index.analysis
    out: list[SpanContribution] = []
    for piece in pieces:
        by_span: dict[int, list[int]] = {}
        for char_id in piece.char_ids:
            char = analysis.geometry.chars[char_id]
            if char.text:
                by_span.setdefault(char.span_id, []).append(char_id)
        for span_id, ids in by_span.items():
            span = index.spans[span_id]
            mono = is_monospace_font(span.font, span.flags)
            out.append(
                SpanContribution(
                    piece.occurrence,
                    piece.owner,
                    piece.word_id,
                    span_id,
                    tuple(ids),
                    sum(len(analysis.geometry.chars[i].text) for i in ids),
                    span.size,
                    span.font,
                    is_bold_font(span.font, span.flags),
                    is_italic_font(span.font, span.flags),
                    mono,
                    span.axis_size,
                )
            )
    return tuple(out)


def _display(pieces: Sequence[VisualPiece]) -> str:
    return "".join(piece.display_separator + piece.text for piece in pieces)


# Gaps at or below this threshold with vertical overlap join one token: the
# pieces are glyph-adjacent with no real separation (reverse paint order can
# split one token across source lines). Anything wider keeps a separator.
_ABUT_PT: Final = 0.05


def _abuts(first: VisualPiece, second: VisualPiece) -> bool:
    """Whether two pieces continue one token without separation."""
    if not (valid_bbox(first.bbox) and valid_bbox(second.bbox)):
        return False
    gap = max(0.0, second.bbox[0] - first.bbox[2], first.bbox[0] - second.bbox[2])
    if gap > _ABUT_PT:
        return False
    overlap_x = min(first.bbox[2], second.bbox[2]) - max(first.bbox[0], second.bbox[0])
    if overlap_x > 0.5 * min(
        first.bbox[2] - first.bbox[0], second.bbox[2] - second.bbox[0]
    ):
        return False
    return min(first.bbox[3], second.bbox[3]) - max(first.bbox[1], second.bbox[1]) > 0


def _separated(pieces: Sequence[VisualPiece]) -> tuple[VisualPiece, ...]:
    out: list[VisualPiece] = []
    for piece in pieces:
        if not out:
            out.append(replace(piece, display_separator=""))
        elif piece.word_id == out[-1].word_id:
            # Separate source spans merged into one intake word stay joined
            # across normal kerning overlap and sub-word sidebearings; heavy
            # overdraw (>50% overlap), vertical separation, or a word-sized
            # gap keep the display separator.
            out.append(replace(piece, display_separator=_run_separator(out[-1], piece)))
        elif piece.source_whitespace_before == "" and _abuts(out[-1], piece):
            out.append(replace(piece, display_separator=""))
        else:
            out.append(replace(piece, display_separator=" "))
    return tuple(out)


def _run_separator(first: VisualPiece, second: VisualPiece) -> str:
    """Separator between span runs merged into one intake word.

    Runs of different staged script (a raised or lowered run) are set against
    the base text and join it whatever their advances overlap. Same-script runs
    of one intake word stay joined across normal kerning overlap and sub-word
    sidebearings, keeping a space only when vertically disjoint, heavily
    overdrawn (>50% horizontal overlap, matching ``_abuts``), or separated by a
    real word-sized gap (>= ``WORD_GAP_EM`` times the shorter run height).
    """
    if first.script != second.script:
        return ""
    if not (valid_bbox(first.bbox) and valid_bbox(second.bbox)):
        return " "
    if min(first.bbox[3], second.bbox[3]) - max(first.bbox[1], second.bbox[1]) <= 0:
        return " "
    overlap_x = min(first.bbox[2], second.bbox[2]) - max(first.bbox[0], second.bbox[0])
    min_width = min(first.bbox[2] - first.bbox[0], second.bbox[2] - second.bbox[0])
    if overlap_x > 0.5 * min_width:
        return " "
    gap = max(0.0, second.bbox[0] - first.bbox[2], first.bbox[0] - second.bbox[2])
    min_height = min(first.bbox[3] - first.bbox[1], second.bbox[3] - second.bbox[1])
    if gap >= WORD_GAP_EM * min_height:
        return " "
    return ""


def _bypass(
    items: Sequence[_Item],
    leaf: int,
    segment: int,
    position: int,
    reason: str,
    vote: DirectionVote | None = None,
) -> VisualBypass:
    pieces = _separated(
        sorted(
            (piece for item in items for piece in item.pieces),
            key=lambda p: (p.occurrence, p.word_id),
        )
    )
    return VisualBypass(
        leaf,
        segment,
        position,
        tuple(item.member for item in items),
        pieces,
        _display(pieces),
        reason,
        vote if vote is not None else direction_vote([p.text for p in pieces]),
    )


def _line(
    index: _Index,
    items: Sequence[_Item],
    leaf: int,
    segment: int,
    position: int,
) -> VisualLine | VisualBypass:
    ordered = sorted(items, key=lambda item: (item.bbox[0], item.ordinal))
    pieces = _separated(
        tuple(
            piece
            for item in ordered
            for piece in sorted(item.pieces, key=lambda p: (p.bbox[0], p.word_id))
        )
    )
    vote = direction_vote([piece.text for piece in pieces])
    if vote.is_rtl:
        return _bypass(items, leaf, segment, position, "rtl_majority", vote)
    if any(not piece.char_ids for piece in pieces):
        return _bypass(items, leaf, segment, position, "missing_glyph_provenance", vote)
    analysis = index.analysis
    contributions = _contributions(index, pieces)
    sizes: dict[int, tuple[float, int]] = {}
    axis_sizes: dict[int, tuple[float, int]] = {}
    fonts: dict[str, int] = {}
    for part in contributions:
        if math.isfinite(part.size) and part.size > 0:
            key = math.floor(part.size * 100.0 + 0.5)
            value, count = sizes.get(key, (part.size, 0))
            sizes[key] = (value, count + part.count)
            axis = part.axis_size if math.isfinite(part.axis_size) else part.size
            axis_key = math.floor(axis * 100.0 + 0.5)
            axis_value, axis_count = axis_sizes.get(axis_key, (axis, 0))
            axis_sizes[axis_key] = (axis_value, axis_count + part.count)
        fonts[part.font] = fonts.get(part.font, 0) + part.count
    size = sizes[max(sizes, key=lambda k: (sizes[k][1], k))][0] if sizes else 0.0
    axis_size = (
        axis_sizes[max(axis_sizes, key=lambda k: (axis_sizes[k][1], k))][0]
        if axis_sizes
        else 0.0
    )
    estimated = size <= 1.5
    if estimated:
        heights: dict[int, tuple[float, int]] = {}
        for item in ordered:
            height = item.bbox[3] - item.bbox[1]
            key = math.floor(height * 100.0 + 0.5)
            value, count = heights.get(key, (height, 0))
            heights[key] = (
                value,
                count
                + sum(
                    len(analysis.geometry.chars[i].text)
                    for p in item.pieces
                    for i in p.char_ids
                ),
            )
        size = heights[max(heights, key=lambda k: (heights[k][1], k))][0]
        axis_size = size
    styles = {(part.bold, part.italic, part.monospace) for part in contributions}
    style = next(iter(styles)) if len(styles) == 1 else None
    non_ws_contributions = [
        p
        for p in contributions
        if any(analysis.geometry.chars[i].text.strip() for i in p.char_ids)
    ]
    return VisualLine(
        leaf,
        segment,
        position,
        tuple(item.member for item in ordered),
        pieces,
        _display(pieces),
        bbox_union([item.bbox for item in ordered]),
        tuple(i for p in pieces for i in p.char_ids),
        frozenset(p.line_id for p in pieces),
        size,
        size,
        max(fonts, key=lambda f: (fonts[f], f)) if fonts else "",
        bool(contributions) and all(p.bold and not p.monospace for p in contributions),
        bool(contributions) and all(p.italic for p in contributions),
        style[0] if style is not None else None,
        style,
        vote,
        contributions,
        estimated,
        axis_size,
        bool(non_ws_contributions) and all(p.monospace for p in non_ws_contributions),
    )


def row_continuation(item: BBox, box: BBox) -> bool:
    """Whether an item continues the current visual row despite its height.

    A decorative glyph (large, extending above its row) x-abuts its neighbours
    with substantial vertical overlap instead of stacking below them. Stacked
    rows x-overlap substantially and stay split; only touching neighbours with
    no real x-overlap and at least half-height y-entanglement join.
    """
    if not (valid_bbox(item) and valid_bbox(box)):
        return False
    gap = max(0.0, item[0] - box[2], box[0] - item[2])
    if gap > _ABUT_PT:
        return False
    overlap_x = min(item[2], box[2]) - max(item[0], box[0])
    if overlap_x > 0.5 * min(item[2] - item[0], box[2] - box[0]):
        return False
    overlap_y = min(item[3], box[3]) - max(item[1], box[1])
    return overlap_y >= 0.5 * min(item[3] - item[1], box[3] - box[1])


def _group(
    index: _Index,
    items: Sequence[_Item],
    leaf: int,
    segment: int,
    start: int,
) -> list[VisualEntry]:
    """Group items into visual lines by running top edge and height overlap."""
    out: list[VisualEntry] = []
    current: list[_Item] = []
    box: BBox = (0.0, 0.0, 0.0, 0.0)
    top = height = 0.0
    for item in sorted(items, key=lambda it: (it.bbox[1], it.bbox[0], it.ordinal)):
        raw = item.bbox[3] - item.bbox[1]
        incoming = min(24.0, max(1.0, raw))
        factor = 0.3 if raw > 24.0 and raw > height * 2.0 else 0.5
        if (
            current
            and abs(item.bbox[1] - top) >= min(height, incoming) * factor
            and not row_continuation(item.bbox, box)
        ):
            out.append(_line(index, current, leaf, segment, start + len(out)))
            current = []
        if not current:
            top, height, box = item.bbox[1], incoming, item.bbox
        else:
            top, height = min(top, item.bbox[1]), max(height, incoming)
            box = bbox_union([box, item.bbox])
        current.append(item)
    if current:
        out.append(_line(index, current, leaf, segment, start + len(out)))
    return out


def build_visual_layout(
    analysis: PageAnalysis, flow: FlowLayout | None = None
) -> VisualLayout:
    """Build visual entries without changing the structural cutter layout.

    Missing structural flow is explicit plain bypass, never fresh classification.
    """
    structural = flow if flow is not None else analysis.flow
    index = _index(analysis)
    results = index.results
    if structural is None:
        entries: list[VisualEntry] = []
        for occurrence, result in enumerate(results):
            if not eligible_prose(result):
                entries.append(FlowAtomic(occurrence))
                continue
            for row in result.text_rows:
                if not row:
                    continue
                ids = tuple(sorted(row))
                member = FlowFragment(occurrence, index.words[ids[0]].line_id, ids)
                entries.append(
                    _bypass(
                        _items(index, member, len(entries)),
                        0,
                        len(entries),
                        len(entries),
                        "missing_flow",
                    )
                )
        return (
            VisualLayout((VisualLeaf(tuple(entries)),)) if entries else VisualLayout()
        )
    leaves: list[VisualLeaf] = []
    invalid_char_ids = analysis.geometry.invalid_char_ids
    for leaf_index, leaf in enumerate(structural.leaves):
        out: list[VisualEntry] = []
        pending: list[_Item] = []
        segment = ordinal = 0
        for entry in leaf.entries:
            if isinstance(entry, FlowAtomic):
                out.extend(_group(index, pending, leaf_index, segment, len(out)))
                pending = []
                result = results[entry.occurrence]
                if _known_atomic(result):
                    out.append(entry)
                else:
                    items: list[_Item] = []
                    for row in result.text_rows:
                        if row:
                            member = FlowFragment(
                                entry.occurrence, index.words[row[0]].line_id, row
                            )
                            items.extend(_items(index, member, len(items)))
                    out.append(
                        _bypass(
                            items,
                            leaf_index,
                            segment,
                            len(out),
                            "uncovered_terminal_pair",
                        )
                    )
                segment += 1
                continue
            items = _items(index, entry, ordinal)
            ordinal += len(items)
            reason = entry.bypass_reason
            if not eligible_prose(results[entry.occurrence]):
                projected = (
                    structural.projected_row_text if structural is not None else ()
                )
                if entry.occurrence not in projected:
                    reason = "uncovered_terminal_pair"
            if any(not valid_bbox(item.bbox) for item in items):
                reason = "invalid_geometry"
            if invalid_char_ids and any(
                i in invalid_char_ids
                for item in items
                for p in item.pieces
                for i in p.char_ids
            ):
                reason = "invalid_geometry"
            if any(p.direction != (1.0, 0.0) for item in items for p in item.pieces):
                reason = "unsupported_orientation"
            if reason is not None:
                out.extend(_group(index, pending, leaf_index, segment, len(out)))
                pending = []
                out.append(_bypass(items, leaf_index, segment + 1, len(out), reason))
                segment += 2
            else:
                pending.extend(items)
        out.extend(_group(index, pending, leaf_index, segment, len(out)))
        leaves.append(VisualLeaf(_segments(out), leaf.under_cut))
    from pypdftomd.prose_rules import with_rule_barriers

    return with_rule_barriers(analysis, VisualLayout(tuple(leaves)))


def _known_atomic(result: RegionResult) -> bool:
    pair = result.region.kind, result.interpretation
    return pair in {
        ("aligned_block", "row_text"),
        ("ruled_frame", "row_text"),
        ("aligned_block", "table"),
        ("ruled_frame", "table"),
        ("chart", "prose"),
        ("caption", "prose"),
        ("equation", "prose"),
        ("list_like", "prose"),
        ("figure", "image"),
    }


def _segments(entries: Sequence[VisualEntry]) -> tuple[VisualEntry, ...]:
    """Direction bypass is a barrier even when discovered after y grouping."""
    out: list[VisualEntry] = []
    segment = 0
    for position, entry in enumerate(entries):
        if isinstance(entry, (FlowAtomic, VisualRule)):
            out.append(entry)
            segment += 1
        elif isinstance(entry, VisualBypass):
            out.append(replace(entry, segment_index=segment + 1, position=position))
            segment += 2
        else:
            out.append(replace(entry, segment_index=segment, position=position))
    return tuple(out)


__all__ = [
    "DirectionVote",
    "SpanContribution",
    "VisualBypass",
    "VisualEntry",
    "VisualLayout",
    "VisualLeaf",
    "VisualLine",
    "VisualPiece",
    "VisualRule",
    "build_visual_layout",
    "direction_vote",
    "eligible_prose",
    "valid_bbox",
]
