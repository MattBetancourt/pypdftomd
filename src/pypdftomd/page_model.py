"""Typed page values for the region-first stages: geometry, words, lines and regions.

IDs are page-local integers in source order. They are never output and are not
stable across versions. ``Span.id`` and ``SourceLine.id`` index
``PageGeometry.spans`` and ``PageGeometry.lines`` (text blocks only, in block
then line order); a span's characters, and a line's spans, are contiguous.
Empty and whitespace-only spans are kept, because line metrics use them.
"""

from __future__ import annotations

import operator
from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal, overload

from pypdftomd.geometry import intersection_area, valid_bbox
from pypdftomd.line_breaks import NO_LINE_BREAK_EVIDENCE, LineBreakEvidence

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pypdftomd.geometry import BBox

# A span run's vertical position on its line; a word whose characters come
# from runs in different positions (``x²``) is ``mixed``.
Script = Literal["base", "sub", "super", "mixed"]
PathPaint = Literal["fill", "stroke", "fill_stroke"]
SegmentKind = Literal["line", "curve", "rect", "quad"]
# A drawn mark's role in chart evidence: a filled bar, a wide curve, a long
# diagonal stroke, or a white fill.
MarkKind = Literal["bar", "curve", "stroke", "fill"]
# Why a region looks like a chart rather than a table.
ChartSignal = Literal["invisible_shapes", "chart_strokes", "bar_series"]
RuleOrientation = Literal["h", "v"]
RegionKind = Literal[
    "prose",
    "ruled_frame",
    "aligned_block",
    "chart",
    "figure",
    "equation",
    "caption",
    "list_like",
]
# What a region's kind rests on; ``ChartSignal`` values are a subset.
EvidenceKind = Literal[
    "image",
    "vector_figure",
    "rule_frame",
    "rule_band",
    "filled_cells",
    "chart_strokes",
    "bar_series",
    "invisible_shapes",
    "script_geometry",
    "math_font",
    "math_operator",
    "caption_line",
    "list_marker",
    "column_gap",
    "row_alignment",
    "merged",
]


@dataclass(frozen=True, slots=True)
class Char:
    """One structured-text character, after glyph replacement."""

    text: str
    bbox: BBox
    origin: tuple[float, float]
    span_id: int
    struck_out: bool = False


@dataclass(frozen=True, slots=True)
class Span:
    """One structured-text span: a run of characters in one font and size.

    ``size`` is MuPDF's ``sqrt|det|`` scalar. ``axis_size`` is the larger
    text-matrix axis (see :func:`~pypdftomd.fonts.axis_size`); 0.0
    means unset and reads as ``size``.
    """

    id: int
    line_id: int
    block_no: int
    font: str
    size: float
    flags: int
    bbox: BBox
    origin: tuple[float, float]
    axis_size: float = 0.0
    form_widget_id: int | None = None

    def __post_init__(self) -> None:
        if self.axis_size <= 0.0:
            object.__setattr__(self, "axis_size", self.size)


@dataclass(frozen=True, slots=True)
class SourceLine:
    """One MuPDF structured-text line; ``direction`` is its writing direction."""

    id: int
    block_no: int
    bbox: BBox
    direction: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ImageBlock:
    """One image block, keeping MuPDF's block number for image file names."""

    block_no: int
    bbox: BBox
    ext: str
    data: bytes | None


@dataclass(frozen=True, slots=True)
class VectorFigureBlock:
    """One dense vector-art figure region in unrotated page coordinates."""

    bbox: BBox


SEGMENT_KIND_LINE: Final[int] = 0
SEGMENT_KIND_CURVE: Final[int] = 1
SEGMENT_KIND_RECT: Final[int] = 2
SEGMENT_KIND_QUAD: Final[int] = 3
_SEGMENT_KIND_BY_CODE: Final[tuple[SegmentKind, ...]] = (
    "line",
    "curve",
    "rect",
    "quad",
)


@dataclass(frozen=True, slots=True)
class PathSegment:
    """One drawing command of a path, by its bounding box."""

    kind: SegmentKind
    bbox: BBox


class PackedSegments(Sequence[PathSegment]):
    """Compact immutable sequence of :class:`PathSegment` values.

    Stores segment kind codes in ``bytes`` (one byte per segment) and segment
    bounding boxes in a flat ``array('d')`` (four IEEE-754 doubles per
    segment), avoiding millions of per-segment ``PathSegment`` and ``BBox``
    heap objects on dense vector pages while presenting the full read-only
    :class:`~collections.abc.Sequence` interface.

    Raises:
        ValueError: If ``coords.typecode != 'd'``, ``len(coords) != 4 * len(kinds)``,
            or any kind byte is outside the defined segment kind codes.
    """

    __slots__ = ("_kinds", "_coords")

    def __init__(self, kinds: bytes, coords: array[float]) -> None:
        if coords.typecode != "d":
            raise ValueError(f"coords must have typecode 'd', got {coords.typecode!r}")
        if len(coords) != 4 * len(kinds):
            raise ValueError(
                f"coords length {len(coords)} does not match 4 * {len(kinds)}"
            )
        if kinds and max(kinds) >= len(_SEGMENT_KIND_BY_CODE):
            raise ValueError(f"invalid segment kind code: {max(kinds)}")
        object.__setattr__(self, "_kinds", bytes(kinds))
        object.__setattr__(self, "_coords", array("d", coords))

    @classmethod
    def _from_trusted_buffers(
        cls, kinds: bytes, coords: array[float]
    ) -> PackedSegments:
        """Construct directly from already-validated, unaliased buffers."""
        instance = cls.__new__(cls)
        object.__setattr__(instance, "_kinds", kinds)
        object.__setattr__(instance, "_coords", coords)
        return instance

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PackedSegments is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PackedSegments is immutable")

    def raw_buffers(self) -> tuple[bytes, array[float]]:
        """Return the backing ``(kinds, coords)`` buffers for read-only scans."""
        return (self._kinds, self._coords)

    def __len__(self) -> int:
        return len(self._kinds)

    @overload
    def __getitem__(self, index: int) -> PathSegment: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[PathSegment, ...]: ...

    def __getitem__(self, index: int | slice) -> PathSegment | tuple[PathSegment, ...]:
        count = len(self._kinds)
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(count)))
        index = operator.index(index)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError("PackedSegments index out of range")
        coords = self._coords
        offset = index * 4
        return PathSegment(
            _SEGMENT_KIND_BY_CODE[self._kinds[index]],
            (
                coords[offset],
                coords[offset + 1],
                coords[offset + 2],
                coords[offset + 3],
            ),
        )

    def __iter__(self) -> Iterator[PathSegment]:
        kinds = self._kinds
        coords = self._coords
        kind_by_code = _SEGMENT_KIND_BY_CODE
        offset = 0
        for code in kinds:
            yield PathSegment(
                kind_by_code[code],
                (
                    coords[offset],
                    coords[offset + 1],
                    coords[offset + 2],
                    coords[offset + 3],
                ),
            )
            offset += 4

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedSegments):
            return self._kinds == other._kinds and self._coords == other._coords
        if isinstance(other, tuple):
            return len(self._kinds) == len(other) and all(
                left == right for left, right in zip(self, other, strict=True)
            )
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __repr__(self) -> str:
        if len(self._kinds) <= 8:
            return repr(tuple(self))
        return f"PackedSegments({len(self._kinds)} segments)"


@dataclass(frozen=True, slots=True)
class DrawnPath:
    """One vector path; ``id`` is its index in the page's drawings.

    Colours are device colour components; ``None`` means that paint is absent.
    """

    id: int
    bbox: BBox
    paint: PathPaint
    fill: tuple[float, ...] | None
    fill_opacity: float | None
    stroke: tuple[float, ...] | None
    stroke_opacity: float | None
    width: float | None
    segments: Sequence[PathSegment]


@dataclass(frozen=True, slots=True)
class Mark:
    """One drawn segment that counts as chart evidence, by its bounding box."""

    bbox: BBox
    kind: MarkKind


@dataclass(frozen=True, slots=True)
class Rule:
    """One axis-aligned drawn rule; ``visible`` is False for an unpainted one.

    ``fill_edge`` is True for an edge of a filled rectangle that is painted
    only by its fill: a shading edge, not a drawn line.
    """

    bbox: BBox
    orientation: RuleOrientation
    visible: bool
    fill_edge: bool = False


@dataclass(frozen=True, slots=True)
class LinkAnnotation:
    """One supported URI action and its rectangles in unrotated text space."""

    xref: int
    uri: str
    rectangles: tuple[BBox, ...]


@dataclass(frozen=True, slots=True)
class PageAnnotation:
    """One visible non-link, non-widget PDF annotation in unrotated page space."""

    kind: Literal["comment", "strikeout", "freetext"]
    bbox: BBox
    text: str = ""
    quads: tuple[BBox, ...] = ()


@dataclass(frozen=True, slots=True)
class InlineText:
    """Decoded visible runs and optional destinations, in actual display order."""

    runs: tuple[tuple[str, str | None], ...] = ()

    @property
    def text(self) -> str:
        if not self.runs:
            return ""
        if len(self.runs) == 1:
            return self.runs[0][0]
        return "".join(text for text, _ in self.runs)

    @property
    def linked(self) -> bool:
        return any(target is not None for _, target in self.runs)


@dataclass(frozen=True, slots=True)
class PageGeometry:
    """Everything the later stages read from one PDF page.

    ``drawings_ok`` is False when drawing inspection failed; ``paths`` is then
    empty. ``unresolved_glyph_blocks`` counts structured-text blocks holding a
    glyph that decoded to no text. ``has_shading`` records a painted gradient,
    which is in neither ``paths`` nor ``images``.

    ``drawn_rules_cache`` memoizes the page's drawn rules
    (``vector_grid.page_drawn_rules``); ``None`` until first requested.
    """

    page_number: int
    width: float
    height: float
    chars: tuple[Char, ...]
    spans: tuple[Span, ...]
    lines: tuple[SourceLine, ...]
    images: tuple[ImageBlock, ...]
    paths: tuple[DrawnPath, ...]
    drawings_ok: bool
    type3_unsafe: bool
    unresolved_glyph_blocks: int
    links: tuple[LinkAnnotation, ...] = ()
    annotations: tuple[PageAnnotation, ...] = ()
    vector_figures: tuple[VectorFigureBlock, ...] = ()
    dense_vector_bypassed: bool = field(default=False, compare=False)
    dense_images_bypassed: bool = field(default=False, compare=False)
    has_shading: bool = field(default=False, compare=False)
    hidden_text_reasons: tuple[str, ...] = field(default=(), compare=False)
    invalid_char_ids: frozenset[int] = field(init=False, repr=False, compare=False)
    drawn_rules_cache: tuple[Rule, ...] | None = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "invalid_char_ids",
            frozenset(
                index
                for index, char in enumerate(self.chars)
                if not valid_bbox(char.bbox)
            ),
        )
        object.__setattr__(self, "drawn_rules_cache", None)


@dataclass(frozen=True, slots=True)
class Word:
    """Visible characters of one line between whitespace or word gaps.

    ``bold`` and ``italic`` hold only when every span of the word has them.
    ``char_ids`` indexes original ``PageGeometry.chars`` occurrences, including
    repeated characters at equal boxes. ``staged_text`` is a separate decoding
    from original character-weighted evidence; the legacy fields remain intact.
    ``span_runs`` partitions the word's glyphs into contiguous same-span runs
    as ``(span_id, staged_text, char_ids)`` triples in glyph order; it is empty
    when the partition was not recorded. ``run_scripts`` holds each run's
    staged script in the same order.
    """

    id: int
    line_id: int
    text: str
    bbox: BBox
    char_bboxes: tuple[BBox, ...]
    size: float
    bold: bool
    italic: bool
    script: Script
    char_ids: tuple[int, ...] = ()
    staged_text: str | None = None
    span_runs: tuple[tuple[int, str, tuple[int, ...]], ...] = ()
    run_scripts: tuple[Script, ...] = ()
    glyph_texts: tuple[str, ...] = ()
    staged_glyph_texts: tuple[str, ...] = ()
    glyph_targets: tuple[str | None, ...] = ()


@dataclass(frozen=True, slots=True)
class TextLine:
    """One decoded source line; ``id`` is its ``SourceLine.id``."""

    id: int
    source_block: int
    bbox: BBox
    baseline: float
    size: float
    text: str
    font: str
    any_bold: bool
    all_bold: bool
    all_italic: bool
    word_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PageText:
    """A page's words and decoded lines, in source order."""

    words: tuple[Word, ...]
    lines: tuple[TextLine, ...]


@dataclass(frozen=True, slots=True)
class Region:
    """One typed page region; ``evidence`` is sorted and unique.

    Region ids are page-local and unique, in typing order: figures, drawn
    regions, then text regions in layout order. ``frames`` are the boxes of
    the one-band drawn frames an aligned block absorbed
    (``regions._absorb_header_frames``), top to bottom, else empty; table
    hypotheses ignore the rules inside them.
    """

    id: int
    kind: RegionKind
    bbox: BBox
    evidence: tuple[EvidenceKind, ...]
    frames: tuple[BBox, ...] = ()

    def with_bbox(self, bbox: BBox, **changes: int) -> Region:
        """A copy re-boxed to ``bbox``, keeping only the ``frames`` it overlaps.

        Split parts drop the absorbed frames they no longer touch, so their
        rules are never mistaken for a frame's. ``changes`` overrides other
        fields, such as ``id``.
        """
        frames = tuple(
            frame for frame in self.frames if intersection_area(bbox, frame) > 0.0
        )
        return replace(self, bbox=bbox, frames=frames, **changes)


@dataclass(frozen=True, slots=True)
class Ownership:
    """Each word's owning region: ``owners[word.id]`` is that region's ``Region.id``."""

    owners: tuple[int, ...]


AbstentionReason = Literal[
    "typed_region",
    "drawings_failed",
    "invalid_geometry",
    "mixed_line",
    "split_word",
    "row_overlap",
    "no_gutter",
    "too_few_rows",
    "too_few_columns",
]


@dataclass(frozen=True, slots=True)
class TableGrid:
    """An accepted grid, with word ids and boxes for conservation checks.

    Empty cells are None. Cell words retain visual row order, including
    wrapped continuations; formatting and escaping happen at rendering.
    """

    rows: tuple[tuple[str | None, ...], ...]
    bbox: BBox
    provenance: Literal["vector-grid", "borderless"]
    chart_marks: bool
    cell_word_ids: tuple[tuple[tuple[int, ...], ...], ...]
    cell_bboxes: tuple[tuple[BBox, ...], ...]
    cell_inlines: tuple[tuple[InlineText, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class RegionResult:
    """One final interpretation; text_rows contains only owned word ids.

    Fallback retains source lines (prose) or visual baselines (row_text),
    rather than rendering whole source lines that may have other owners.
    For ``split``, render only ``parts``. They partition the parent's words
    and refine its box while retaining its ownership id. No new ownership
    ids are created. ``split_depth`` never exceeds the interpretation bound.
    """

    region: Region
    interpretation: Literal["prose", "table", "row_text", "image", "split"]
    table: TableGrid | None
    line_ids: tuple[int, ...]
    text_rows: tuple[tuple[int, ...], ...]
    abstention: AbstentionReason | None
    parts: tuple[RegionResult, ...] = ()
    split_depth: int = 0


@dataclass(frozen=True, slots=True)
class SplitAncestor:
    """An original split parent's source path and owned-word partition."""

    path: tuple[int, ...]
    owner: int
    kind: RegionKind
    word_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TerminalOccurrence:
    """One terminal placement with its identity before reading-order sorting.

    ``source_index`` counts terminals in original traversal order. ``path``
    indexes original result/part tuples, so even repeated result objects retain
    distinct identities. Flow occurrence IDs index the ordered records instead.
    """

    result: RegionResult
    source_index: int
    path: tuple[int, ...]
    ancestors: tuple[SplitAncestor, ...] = ()


@dataclass(frozen=True, slots=True)
class FlowFragment:
    """One contiguous source-line fragment owned by a flow leaf.

    ``occurrence`` indexes the terminal expansion of ``PageAnalysis.results``
    in traversal order, with each split replaced by its parts in order.
    """

    occurrence: int
    line_id: int
    word_ids: tuple[int, ...]
    bypass_reason: str | None = None
    run_word_ids: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class FlowAtomic:
    """One atomic terminal occurrence placed whole inside a flow leaf."""

    occurrence: int


FlowEntry = FlowFragment | FlowAtomic


@dataclass(frozen=True, slots=True)
class FlowLeaf:
    """One explicitly ordered flow sequence.

    ``under_cut`` is True when the leaf holds several text fragments, so its
    row-wise geometric order may interleave columns instead of recording
    verified single-column order.
    """

    entries: tuple[FlowEntry, ...]
    under_cut: bool = False


@dataclass(frozen=True, slots=True)
class FlowLayout:
    """A page's staged flow leaves and explicit row-text projection policy."""

    leaves: tuple[FlowLeaf, ...] = ()
    projected_row_text: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class PageAnalysis:
    """A page's reading-ordered terminal leaves; split parents are absent.

    ``failed`` marks degraded table analysis, never failed text intake.
    ``flow`` is the staged layout, None until the flow stage runs.
    """

    geometry: PageGeometry
    text: PageText
    results: tuple[RegionResult, ...]
    failed: bool
    flow: FlowLayout | None = None
    occurrences: tuple[TerminalOccurrence, ...] = ()


@dataclass(frozen=True, slots=True)
class SequenceHeading:
    """One numbered line a document-wide numbering hierarchy supports.

    ``kind`` is ``"decimal"`` or ``"roman"``; ``parts`` are the number's
    components (``2.2.1`` is ``(2, 2, 1)``). ``font`` is the line's dominant
    font, ``bold`` whether most of its characters are bold and ``x_bucket``
    its 24 pt left-edge bucket, so a same-numbered line of another style or
    indent on the page does not borrow the evidence.
    """

    page_number: int
    kind: str
    parts: tuple[int, ...]
    font: str
    bold: bool
    x_bucket: int


@dataclass(frozen=True, slots=True)
class SidebarHeading:
    """One displaced-sidebar label the document's sidebar style supports.

    ``text`` is the label with whitespace collapsed (a wrapped label is one
    label); ``font`` is its dominant bold face and ``x_bucket`` the 24 pt
    left-edge bucket of its first line, so same-worded text of another face
    or indent on the page does not borrow the evidence.
    """

    page_number: int
    text: str
    font: str
    x_bucket: int


@dataclass(frozen=True, slots=True)
class DocumentFontStats:
    """Selected-document font statistics, computed before page dispatch.

    ``heading_sequences`` are the numbered lines a document-wide numbering
    hierarchy supports as headings (empty in fast mode or on failure).
    ``caption_paragraph_threshold`` samples a statistics-only heading-prepared
    view of the selected document. None means unavailable: captions then stay
    singletons rather than borrowing a page-local spacing estimate.
    ``heading_base_size`` is the body size by the line-count mode over
    larger-axis sizes, for heading rules only; 0.0 means unset and reads as
    ``base_size``. ``sidebar_headings`` are the displaced-sidebar labels the
    document's sidebar style supports as headings. ``line_breaks`` is the word
    evidence for line-end hyphens, read from every page of the document even
    when fewer are selected; empty in fast mode, which joins no words.
    """

    base_size: float
    heading_tiers: tuple[tuple[float, ...], ...]
    heading_sequences: frozenset[SequenceHeading] = frozenset()
    caption_paragraph_threshold: float | None = None
    heading_base_size: float = 0.0
    sidebar_headings: frozenset[SidebarHeading] = frozenset()
    line_breaks: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE

    def __post_init__(self) -> None:
        if self.heading_base_size <= 0.0:
            object.__setattr__(self, "heading_base_size", self.base_size)
