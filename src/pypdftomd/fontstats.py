"""Document-wide typographical statistics: base font discovery and heading tier clustering."""

from __future__ import annotations

import logging
import math
import re
import struct
from array import array
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from pypdftomd.fonts import (
    read_texttrace_sizes,
    span_axis_size,
)
from pypdftomd.form_fields import match_form_widget, read_form_widgets
from pypdftomd.heading_sequences import (
    HeadingSequenceAccumulator,
    HeadingTiers,
    SequenceLine,
    SidebarHeadingAccumulator,
    SidebarPreCheck,
    sequence_items,
)
from pypdftomd.page_model import (
    DocumentFontStats,
    SequenceHeading,
    SidebarHeading,
)
from pypdftomd.running_furniture import (
    FurnitureAccumulator,
    FurnitureLine,
    native_page_height,
    observe_dict_line,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.structured_text import read_dict_blocks
from pypdftomd.text_lines import is_bold_font
from pypdftomd.types import BlockType, ProgressCallback

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from pypdftomd.line_breaks import LineBreakAccumulator

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _StatisticsLine:
    """One native source line as the font statistics read it.

    ``size`` is the largest ``dict`` size of the line's spans, ``is_bold``
    whether a non-blank span is bold and ``axis_spans`` the ``(larger-axis
    size, trimmed text length)`` of each non-blank span (None without the
    trace read).
    """

    text: str
    size: float
    is_bold: bool
    axis_spans: tuple[tuple[float, int], ...] | None = None


class _LineConsumer[LineT](Protocol):
    """A per-line statistic of the pre-pass.

    The page feed calls :meth:`add` once per line, in reading order, and sets
    ``failed`` when it raises, after which the feed no longer calls it: the
    other consumers and the rest of the document are unaffected, and a failed
    consumer's result is the caller's to discard or default.
    """

    failed: bool

    def add(self, line: LineT, /) -> None: ...


_FLAG_ALL_BOLD = 1
_FLAG_FIRST_LOWERCASE = 2
_FLAG_ENDS_TERMINAL = 4
_SHORT_WORDS = 20
_WORD_CLAMP = 255


class _CaptionSpacing:
    """Estimate paragraph-gap spacing over premerged heading-prepared lines.

    Builds a derived view of heading tiers and premerged lines solely to
    compute the paragraph-gap threshold without altering native heading tiers,
    numbered sequences, or wrap guards.

    The tiers need the document's body size, so the premerge runs in
    :meth:`threshold`. Until then a line is a compact record: its page,
    baseline, first item's size, word count, bold and total characters
    (a merged line's boldness is the sum) and three flags.
    """

    __slots__ = (
        "_baselines",
        "_bold_chars",
        "_chars",
        "_flags",
        "_pages",
        "_sizes",
        "_tiers",
        "_words",
        "failed",
    )

    def __init__(self) -> None:
        self.failed = False
        self._tiers = HeadingTiers()
        self._pages = array("i")
        self._baselines = array("d")
        self._sizes = array("d")
        self._words = array("B")
        self._bold_chars = array("I")
        self._chars = array("I")
        self._flags = array("B")

    def add(self, line: SequenceLine) -> None:
        items = line.items
        if not items:
            return
        first = items[0]
        text = line.text
        chars = bold_chars = 0
        all_bold = True
        for item in items:
            length = len(item.text.strip())
            chars += length
            if item.bold:
                bold_chars += length
            else:
                all_bold = False
        flags = _FLAG_ALL_BOLD if all_bold else 0
        if text[:1].islower():
            flags |= _FLAG_FIRST_LOWERCASE
        if text.endswith((".", ":", ";", "!", "?")):
            flags |= _FLAG_ENDS_TERMINAL
        self._tiers.add(
            first.size, bold=first.bold, alpha=any(char.isalpha() for char in text)
        )
        self._pages.append(line.page_number)
        self._baselines.append(line.y)
        self._sizes.append(first.size)
        self._words.append(min(len(text.split()), _WORD_CLAMP))
        self._bold_chars.append(bold_chars)
        self._chars.append(chars)
        self._flags.append(flags)

    def threshold(self, base: float) -> float:
        """Return the paragraph-gap threshold of the prepared (premerged) lines."""
        level = self._tiers.level_function(base)
        gaps: array[float] = array("d")
        pages, baselines, sizes = self._pages, self._baselines, self._sizes
        words, bold_chars, chars, flags = (
            self._words,
            self._bold_chars,
            self._chars,
            self._flags,
        )
        started = False
        head_page = 0
        head_baseline = head_size = 0.0
        head_words = head_bold = head_chars = 0
        head_all_bold = head_terminal = False
        head_level: int | None = None
        for index in range(len(pages)):
            page, baseline, size = pages[index], baselines[index], sizes[index]
            line_flags = flags[index]
            line_level = level(
                size, chars[index] > 0 and bold_chars[index] * 2 >= chars[index]
            )
            if started:
                gap = baseline - head_baseline
                if (
                    head_page == page
                    and head_words + words[index] <= _SHORT_WORDS
                    and self._joins(
                        head_level,
                        line_level,
                        gap,
                        size,
                        head_all_bold,
                        head_terminal,
                        line_flags,
                    )
                ):
                    head_words += words[index]
                    head_bold += bold_chars[index]
                    head_chars += chars[index]
                    head_all_bold = head_all_bold and bool(line_flags & _FLAG_ALL_BOLD)
                    head_terminal = bool(line_flags & _FLAG_ENDS_TERMINAL)
                    head_level = level(
                        head_size, head_chars > 0 and head_bold * 2 >= head_chars
                    )
                    continue
                if head_page == page and 0 < gap < base * 10:
                    gaps.append(gap)
            started = True
            head_page, head_baseline, head_size = page, baseline, size
            head_words, head_bold, head_chars = (
                words[index],
                bold_chars[index],
                chars[index],
            )
            head_all_bold = bool(line_flags & _FLAG_ALL_BOLD)
            head_terminal = bool(line_flags & _FLAG_ENDS_TERMINAL)
            head_level = line_level
        if len(gaps) < 5:
            return base * 1.8
        return max(sorted(gaps)[len(gaps) // 2] * 1.3, base * 1.5)

    @staticmethod
    def _joins(
        head_level: int | None,
        line_level: int | None,
        gap: float,
        size: float,
        head_all_bold: bool,
        head_terminal: bool,
        line_flags: int,
    ) -> bool:
        """Whether a line of the same page joins the prepared line before it."""
        tiered = (
            line_level is not None and line_level == head_level and 0 < gap < size * 2
        )
        lowercase = (
            head_level is None
            and line_level is None
            and head_all_bold
            and bool(line_flags & _FLAG_ALL_BOLD)
            and 0 < gap < size * 1.6
            and bool(line_flags & _FLAG_FIRST_LOWERCASE)
            and not head_terminal
        )
        return tiered or lowercase


def is_purely_numeric(text: str) -> bool:
    """Return True if text contains only digits, whitespace, and punctuation without letters."""
    stripped = text.strip()
    if not stripped:
        return True
    return not any(c.isalpha() for c in stripped)


_PROSE_WORD = re.compile(r"\b[a-z]{3,}\b")
_WHITESPACE = re.compile(r"\s+")


def _cluster_sizes(
    sizes_to_cluster: Iterable[float], tolerance: float, max_tiers: int
) -> list[list[float]]:
    """Cluster distinct sizes within ``tolerance``, largest first, into ``max_tiers`` tiers."""
    clusters: list[list[float]] = []
    for s in sorted(set(sizes_to_cluster), reverse=True):
        placed = False
        for cluster in clusters:
            if abs(cluster[0] - s) <= tolerance or abs(cluster[-1] - s) <= tolerance:
                cluster.append(s)
                placed = True
                break
        if not placed and len(clusters) < max_tiers:
            clusters.append([s])
    return clusters


class _FontSizeAccumulator:
    """Body size and heading tiers from lines, one line at a time.

    Keeps character counts per size (rounded to a tenth), the line and
    character counts of prose candidate lines per size, and the distinct raw
    sizes of non-numeric lines (and of those that are bold); no line. The
    three counters stay separate because ties between sizes go to the size met
    first, and that order differs between them.
    """

    __slots__ = (
        "_bold_sizes",
        "_candidate_chars",
        "_candidate_lines",
        "_size_chars",
        "_sizes",
        "failed",
    )

    def __init__(self) -> None:
        self.failed = False
        self._size_chars: Counter[float] = Counter()
        self._candidate_lines: Counter[float] = Counter()
        self._candidate_chars: Counter[float] = Counter()
        self._sizes: set[float] = set()
        self._bold_sizes: set[float] = set()

    def add(self, line: _StatisticsLine) -> None:
        text = line.text
        size = round(line.size, 1)
        chars = len(_WHITESPACE.sub("", text))
        if chars:
            self._size_chars[size] += chars
        stripped = text.strip()
        if len(stripped) >= 30 and len(_PROSE_WORD.findall(stripped)) >= 3:
            self._candidate_lines[size] += 1
            self._candidate_chars[size] += chars
        if not is_purely_numeric(text):
            self._sizes.add(line.size)
            if line.is_bold:
                self._bold_sizes.add(line.size)

    def base_size(self) -> float:
        """Estimate the body size, recalibrating to larger prose lines (Stage 1)."""
        size_chars = self._size_chars
        if not size_chars:
            return 10.0
        base_size = max(size_chars, key=lambda s: size_chars[s])
        candidates = sum(self._candidate_lines.values())
        if candidates:
            above = [s for s in self._candidate_lines if s > base_size + 0.25]
            lines_above = sum(self._candidate_lines[s] for s in above)
            if lines_above / candidates >= 0.3:
                prose = {s: self._candidate_chars[s] for s in above}
                if prose:
                    recalibrated = max(prose, key=lambda s: prose[s])
                    if recalibrated > base_size:
                        base_size = recalibrated
        return base_size

    def heading_tiers(
        self,
        base_size: float,
        *,
        tolerance: float = 0.5,
        max_tiers: int = 4,
        heading_ratio: float = 1.2,
    ) -> list[list[float]]:
        """Cluster the heading sizes into ordered tiers (Stage 2)."""
        if base_size <= 0:
            return []
        limit = heading_ratio - 1e-4
        candidates = [s for s in self._sizes if s / base_size >= limit]
        bold = [s for s in self._bold_sizes if s / base_size >= 0.99]
        if candidates:
            return _cluster_sizes(
                candidates + [s for s in bold if s / base_size < limit],
                tolerance,
                max_tiers,
            )
        if bold:
            return _cluster_sizes(bold, tolerance, max_tiers)
        return []


def _statistics_lines(items: Iterable[Any]) -> Iterator[_StatisticsLine]:
    """Read item dicts (``text``, ``size``, ``is_bold``) as lines, skipping unreadable ones."""
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_size = item.get("size")
        if raw_size is None:
            continue
        try:
            size = float(raw_size)
        except (ValueError, TypeError):
            continue
        yield _StatisticsLine(item.get("text") or "", size, bool(item.get("is_bold")))


def discover_base_font_size(items: list[dict[str, Any]]) -> float:
    """Discover document-wide base body font size with footnote skew correction (Stage 1).

    Accumulates character-weighted font size frequencies across all items.
    If a high fraction of candidate prose lines (>= 30 characters containing
    standard lowercase prose words) exceed the modal size, recalibrates to
    the dominant font size of those prose lines.

    Args:
        items: List of dictionaries containing 'text' and 'size'.

    Returns:
        float: Estimated base font size in points (e.g. 10.0).
    """
    accumulator = _FontSizeAccumulator()
    for line in _statistics_lines(items):
        accumulator.add(line)
    return accumulator.base_size()


_SINGLE = struct.Struct("f")
_MIN_FIRST_ITEM_SIZE = 9.0


def _tenths(size: float) -> float:
    """Return ``size * 10`` rounded to single precision (float32)."""
    (value,) = _SINGLE.unpack(_SINGLE.pack(size))
    (scaled,) = _SINGLE.unpack(_SINGLE.pack(value * 10.0))
    return float(scaled)


def _starts_not_upper(word: str) -> bool:
    """Whether a word's first letter is not uppercase (uncased scripts count)."""
    first = next((char for char in word if char.isalpha()), None)
    return first is not None and not first.isupper()


def _dominant_axis_size(spans: Iterable[tuple[float, int]]) -> float | None:
    """Return the character-weighted dominant axis size, breaking ties upward.

    Spans are ``(axis size, trimmed text length)``; weights are character
    counts (at least 1) per size bucket of a tenth of a point, and ties go
    to the larger size.
    """
    weights: dict[int, int] = {}
    for size, length in spans:
        bucket = math.floor(_tenths(size) + 0.5)
        weights[bucket] = weights.get(bucket, 0) + max(length, 1)
    if not weights:
        return None
    return max(weights.items(), key=lambda item: (item[1], item[0]))[0] / 10.0


def _has_letters(text: str, count: int) -> bool:
    """Whether ``text`` has at least ``count`` alphabetic characters."""
    found = 0
    for char in text:
        if char.isalpha():
            found += 1
            if found >= count:
                return True
    return False


class _HeadingBaseAccumulator:
    """Accumulate heading-only body size votes one line at a time.

    Keeps votes per raw first-item size and, per dominant larger-axis size (a
    multiple of a tenth of a point), the text lines and the wordy ones; the
    tenths keys and the promotion test against the mode are applied by
    :meth:`heading_base_size`, once the mode is known. ``wordy_floor`` is the
    smallest dominant size whose wordiness is read: the mode never falls under
    9 pt, so a line under that cannot be promoted to 1.2x it.
    """

    __slots__ = (
        "_dominant",
        "_first",
        "_text_lines",
        "_wordy",
        "_wordy_floor",
        "failed",
    )

    def __init__(self, wordy_floor: float = _MIN_FIRST_ITEM_SIZE) -> None:
        self.failed = False
        self._wordy_floor = wordy_floor
        self._first: Counter[float] = Counter()
        self._dominant: Counter[float] = Counter()
        self._wordy: Counter[float] = Counter()
        self._text_lines = 0

    def add(self, line: _StatisticsLine) -> None:
        spans = line.axis_spans or ()
        if spans and spans[0][0] >= _MIN_FIRST_ITEM_SIZE:
            self._first[spans[0][0]] += 1
        text = line.text.strip()
        if not _has_letters(text, 3):
            return
        size = _dominant_axis_size(spans)
        if size is None:
            return
        self._text_lines += 1
        self._dominant[size] += 1
        if size >= self._wordy_floor:
            words = text.split()
            prose_words = sum(1 for word in words if _starts_not_upper(word))
            if len(words) >= 6 or (len(text) >= 30 and prose_words * 2 >= len(words)):
                self._wordy[size] += 1

    def first_item_mode(self) -> float:
        """Return the modal first-item line size (>= 9.0 pt), defaulting to 12.0.

        Sizes are truncated to tenths and sizes under 9.0 are ignored; ties
        go to the smaller size and no vote gives 12.0.
        """
        counts: Counter[int] = Counter()
        for first, votes in self._first.items():
            counts[int(_tenths(first))] += votes
        if not counts:
            return 12.0
        return max(counts.items(), key=lambda entry: (entry[1], -entry[0]))[0] / 10.0

    def correct(self, base_size: float) -> float:
        """Recalibrate body size to a dominant promoted prose size when warranted.

        Adopts the dominant promoted size as the body size when a third of the
        text lines clear 1.2x and at least half of the lines at that size read
        as running prose.
        """
        promoted: Counter[int] = Counter()
        wordy: Counter[int] = Counter()
        for size, lines in self._dominant.items():
            if size / base_size < 1.2:
                continue
            key = math.floor(_tenths(size) + 0.5)
            promoted[key] += lines
            wordy[key] += self._wordy[size]
        if self._text_lines < 8 or sum(promoted.values()) * 3 < self._text_lines:
            return base_size
        corrected_key = max(promoted.items(), key=lambda entry: (entry[1], -entry[0]))[
            0
        ]
        if wordy[corrected_key] * 2 < promoted[corrected_key]:
            return base_size
        return corrected_key / 10.0

    def heading_base_size(self) -> float:
        """The body size heading rules compare against; 0.0 when it cannot be computed."""
        if self.failed:
            return 0.0
        try:
            return self.correct(self.first_item_mode())
        except Exception:  # noqa: BLE001 - advisory statistic; never fail the read
            return 0.0


def _heading_base_accumulator(
    items: list[dict[str, Any]], wordy_floor: float
) -> _HeadingBaseAccumulator:
    accumulator = _HeadingBaseAccumulator(wordy_floor)
    for item in items:
        # The heading base reads only the text and the larger-axis spans.
        accumulator.add(
            _StatisticsLine(str(item["text"]), 0.0, False, tuple(item["axis_spans"]))
        )
    return accumulator


def correct_base_size(items: list[dict[str, Any]], base_size: float) -> float:
    """Recalibrate body size to a dominant promoted prose size when warranted.

    Adopts the dominant promoted size as the body size when a third of the
    text lines clear 1.2x and at least half of the lines at that size read
    as running prose.
    """
    return _heading_base_accumulator(items, -math.inf).correct(base_size)


def discover_heading_base_size(items: list[dict[str, Any]]) -> float:
    """Return the body size heading rules compare against (heading statistics only).

    Uses the line-count first-item mode over larger-axis sizes, then
    :func:`correct_base_size`. Unlike :func:`discover_base_font_size` this is
    not character-weighted, so a few larger long lines (dot-leader contents
    entries) do not outvote the body. Returns 0.0 (read as ``base_size``)
    when it cannot be computed.
    """
    try:
        return _heading_base_accumulator(
            items, _MIN_FIRST_ITEM_SIZE
        ).heading_base_size()
    except Exception:  # noqa: BLE001 - advisory statistic; never fail the read
        return 0.0


def cluster_heading_tiers(
    items_or_sizes: list[dict[str, Any]] | list[float],
    base_size: float,
    *,
    tolerance: float = 0.5,
    max_tiers: int = 4,
    heading_ratio: float = 1.2,
    bold_ratio: float = 1.05,
) -> list[list[float]]:
    """Cluster distinct heading font sizes into ordered tiers (H1-H4) (Stage 2).

    Gathers candidate lines satisfying font_size / base_size >= 1.2, explicitly
    filtering out purely numeric lines (page numbers, folios, solitary dates).
    Bold lines at body size (>= 1.05x) join as their own tier so TeX-style
    section titles (CMBX at 1.0x) emit even when sized tiers exist.
    Clusters distinct sizes within tolerance (0.5pt) in descending order up to
    max_tiers (4 tiers: H1..H4). If no font sizes reach heading_ratio (1.2x),
    applies bold fallback clustering bold lines having ratio >= bold_ratio (1.05x).

    Args:
        items_or_sizes: List of item dicts or numeric font sizes.
        base_size: Base body font size in points.
        tolerance: Distance threshold in points for grouping sizes (default 0.5).
        max_tiers: Maximum heading levels (default 4 -> H1..H4).
        heading_ratio: Threshold multiplier over base_size (default 1.2).
        bold_ratio: Threshold multiplier for bold lines (default 1.05).

    Returns:
        list[list[float]]: Clustered tiers ordered from highest font size (Tier 0) downwards.
    """
    if not items_or_sizes or base_size <= 0:
        return []

    if isinstance(items_or_sizes[0], dict):
        accumulator = _FontSizeAccumulator()
        for line in _statistics_lines(items_or_sizes):
            accumulator.add(line)
        return accumulator.heading_tiers(
            base_size,
            tolerance=tolerance,
            max_tiers=max_tiers,
            heading_ratio=heading_ratio,
        )

    raw_sizes = [float(s) for s in items_or_sizes if isinstance(s, (int, float))]
    cand = [s for s in raw_sizes if s / base_size >= heading_ratio - 1e-4]
    if cand:
        return _cluster_sizes(cand, tolerance, max_tiers)
    bold_cand = [s for s in raw_sizes if s / base_size >= bold_ratio - 1e-4]
    return _cluster_sizes(bold_cand, tolerance, max_tiers) if bold_cand else []


_STORE_SHRINK_PAGES = 50


def _shrink_mupdf_store() -> None:
    """Release MuPDF's cached page resources (an advisory memory bound, never an error)."""
    try:
        import pymupdf

        pymupdf.TOOLS.store_shrink(100)
    except Exception:  # noqa: BLE001 - memory hygiene only; contain any backend failure
        return


def _warn_degraded(reason: str) -> None:
    """Report why font statistics fell back to the default body size."""
    emit_warning(
        logger,
        f"Document font statistics calculation failed ({reason}); "
        "degrading to default body font size",
    )


def _dispatch[LineT](consumers: Sequence[_LineConsumer[LineT]], line: LineT) -> None:
    """Give a line to each consumer that has not failed; a raise fails only its consumer."""
    for consumer in consumers:
        if consumer.failed:
            continue
        try:
            consumer.add(line)
        except Exception:  # noqa: BLE001 - one statistic failing must not end the read
            consumer.failed = True
            logger.debug(
                "A per-line statistic failed: %s",
                type(consumer).__name__,
                exc_info=True,
            )


def _read_document_lines(
    doc: Any,
    page_numbers: list[int] | None,
    statistics: Sequence[_LineConsumer[_StatisticsLine]],
    sequences: Sequence[_LineConsumer[SequenceLine]],
    *,
    axis_sizes: bool = False,
    on_page: Callable[[int, int], None] | None = None,
    furniture: _LineConsumer[FurnitureLine] | None = None,
    line_breaks: _LineConsumer[tuple[int, str]] | None = None,
) -> None:
    """Feed each selected page's structured-text lines to the consumers.

    Each line goes first to the ``statistics`` consumers (text, size, boldness
    and, with ``axis_sizes``, larger-axis spans) and then, when there are
    ``sequences`` consumers, as a numbered-sequence line (its spans and
    baseline) to those. No line is kept here, so a document's resident cost is
    what its consumers keep. A page that fails to read or convert is skipped
    from the failing line on, and the lines before it stay fed. With
    ``axis_sizes``, one ``get_texttrace`` read per page gives every span a
    larger-axis size (``axis_size`` key, joined by the span's origin) and each
    line its ``axis_spans``; that read is guarded on its own, so a failure
    keeps the page with ``dict`` sizes. Pages with clipped spans also read
    ``rawdict`` to distinguish duplicate characters from clip-only text.
    MuPDF's resource store is shrunk every
    ``_STORE_SHRINK_PAGES`` pages so a long document's native cache does not
    accumulate during the read. When ``furniture`` is given, each non-blank
    line is also observed as a furniture line (page, Y, text) feeding the
    running-furniture repetition map; a page that fails to read marks that
    consumer ``failed``, so its partial evidence is never used. ``line_breaks``
    receives each non-blank line's page and text under the same rule.
    """
    selected_pages = page_numbers or list(range(1, len(doc) + 1))
    total_pages = len(selected_pages)
    try:
        import pymupdf

        dict_flags: int | None = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    except Exception:
        dict_flags = None

    for processed, page_number in enumerate(selected_pages):
        if processed and processed % _STORE_SHRINK_PAGES == 0:
            _shrink_mupdf_store()
        try:
            page = doc[page_number - 1]
            blocks = read_dict_blocks(page, dict_flags)
            trace_sizes = read_texttrace_sizes(page) if axis_sizes else {}
            form_widgets = read_form_widgets(page, doc)
            furniture_height: float | None = None
            if furniture is not None:
                try:
                    furniture_height = native_page_height(page)
                except Exception:
                    furniture_height = None
                    furniture.failed = True
            for b in blocks:
                if b.get("type", BlockType.TEXT) != BlockType.TEXT:
                    continue
                for line in b.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    filtered_line = line
                    if form_widgets:
                        filtered_spans = [
                            s
                            for s in spans
                            if not (
                                isinstance(s.get("bbox"), (list, tuple))
                                and len(s["bbox"]) == 4
                                and match_form_widget(
                                    (
                                        float(s["bbox"][0]),
                                        float(s["bbox"][1]),
                                        float(s["bbox"][2]),
                                        float(s["bbox"][3]),
                                    ),
                                    form_widgets,
                                )
                                is not None
                            )
                        ]
                        if not filtered_spans:
                            continue
                        if len(filtered_spans) != len(spans):
                            spans = filtered_spans
                            span_boxes = [
                                s["bbox"]
                                for s in spans
                                if isinstance(s.get("bbox"), (list, tuple))
                                and len(s["bbox"]) == 4
                            ]
                            filtered_bbox = (
                                (
                                    min(float(b[0]) for b in span_boxes),
                                    min(float(b[1]) for b in span_boxes),
                                    max(float(b[2]) for b in span_boxes),
                                    max(float(b[3]) for b in span_boxes),
                                )
                                if span_boxes
                                else line.get("bbox")
                            )
                            filtered_line = {
                                **line,
                                "spans": spans,
                                "bbox": filtered_bbox,
                            }
                    text = "".join(s.get("text", "") for s in spans).strip()
                    if not text:
                        continue
                    if line_breaks is not None:
                        _dispatch((line_breaks,), (page_number, text))
                    if furniture is not None and furniture_height is not None:
                        observed = observe_dict_line(
                            page_number, furniture_height, filtered_line
                        )
                        if observed is not None:
                            _dispatch((furniture,), observed)
                    if axis_sizes:
                        for s in spans:
                            size = s.get("size", 10.0)
                            origin = s.get("origin")
                            s["axis_size"] = (
                                size
                                if origin is None
                                else span_axis_size(trace_sizes, origin, size)
                            )
                    dominant_size = max(
                        (s.get("size", 10.0) for s in spans), default=10.0
                    )

                    is_bold = any(
                        is_bold_font(s.get("font", ""), s.get("flags", 0))
                        for s in spans
                        if s.get("text", "").strip()
                    )
                    axis_spans = (
                        tuple(
                            (s["axis_size"], len(s.get("text", "").strip()))
                            for s in spans
                            if s.get("text", "").strip()
                        )
                        if axis_sizes
                        else None
                    )
                    _dispatch(
                        statistics,
                        _StatisticsLine(text, dominant_size, is_bold, axis_spans),
                    )
                    if sequences:
                        items = sequence_items(spans)
                        if items:
                            first = next(s for s in spans if s.get("text", "").strip())
                            baseline = float(first["origin"][1])
                            _dispatch(
                                sequences, SequenceLine(page_number, items, baseline)
                            )
                        else:
                            _dispatch(sequences, SequenceLine(page_number, items))
        except Exception:
            for whole_document in (furniture, line_breaks):
                if whole_document is not None:
                    whole_document.failed = True
            logger.debug(
                "Skipping remaining font statistics for page %d",
                page_number,
                exc_info=True,
            )
        if on_page is not None:
            on_page(processed + 1, total_pages)


@dataclass(frozen=True, slots=True)
class _FirstReading:
    """What the first read of the document fixes."""

    base_size: float
    heading_tiers: list[list[float]]
    sequences: frozenset[SequenceHeading]
    caption_threshold: float
    sidebar_possible: bool
    heading_base_size: float
    sidebars: SidebarHeadingAccumulator | None


def _first_reading(
    doc: Any,
    page_numbers: list[int] | None,
    *,
    axis_sizes: bool,
    gated: bool,
    on_page: Callable[[int, int], None] | None = None,
    furniture: FurnitureAccumulator | None = None,
    line_breaks: LineBreakAccumulator | None = None,
) -> _FirstReading | None:
    """Read the document once and return its statistics (None when the read fails).

    Gated, the read is trace-free and feeds the sidebar pre-check; ungated, it
    feeds the sidebar labels' accumulator (:class:`SidebarHeadingAccumulator`)
    and, with ``axis_sizes``, reads the heading base size in the same pass.
    The other accumulators are released when this returns. A ``furniture``
    accumulator, when given, receives each line's running-furniture
    observation during the same read, and ``line_breaks`` each line's text.
    """
    sizes = _FontSizeAccumulator()
    sequence_evidence = HeadingSequenceAccumulator()
    caption = _CaptionSpacing()
    heading_base = _HeadingBaseAccumulator() if axis_sizes and not gated else None
    pre_check = SidebarPreCheck() if gated else None
    sidebars = None if gated else SidebarHeadingAccumulator()
    statistics: list[_LineConsumer[_StatisticsLine]] = [sizes]
    if heading_base is not None:
        statistics.append(heading_base)
    sequences: list[_LineConsumer[SequenceLine]] = [sequence_evidence, caption]
    if pre_check is not None:
        sequences.append(pre_check)
    if sidebars is not None:
        sequences.append(sidebars)
    try:
        _read_document_lines(
            doc,
            page_numbers,
            statistics,
            sequences,
            axis_sizes=axis_sizes and not gated,
            on_page=on_page,
            furniture=furniture,
            line_breaks=line_breaks,
        )
    except Exception as exc:
        _warn_degraded(str(exc).strip() or type(exc).__name__)
        for whole_document in (furniture, line_breaks):
            if whole_document is not None:
                whole_document.failed = True
        return None
    failed = [
        name
        for name, consumer in (
            ("body size and heading tiers", sizes),
            ("caption spacing", caption),
        )
        if consumer.failed
    ]
    if failed:
        _warn_degraded(", ".join(failed))
        for whole_document in (furniture, line_breaks):
            if whole_document is not None:
                whole_document.failed = True
        return None
    sidebar_possible = True
    if pre_check is not None and not pre_check.failed:
        try:
            sidebar_possible = pre_check.finish()
        except Exception:
            sidebar_possible = True
    base_size = sizes.base_size()
    found: frozenset[SequenceHeading] = frozenset()
    if not sequence_evidence.failed:
        try:
            found = sequence_evidence.finish(base_size)
        except Exception:
            found = frozenset()
    return _FirstReading(
        base_size,
        sizes.heading_tiers(base_size),
        found,
        caption.threshold(base_size),
        sidebar_possible,
        heading_base.heading_base_size() if heading_base is not None else 0.0,
        sidebars,
    )


def _second_reading(
    doc: Any,
    page_numbers: list[int] | None,
    *,
    on_page: Callable[[int, int], None] | None = None,
) -> tuple[float, SidebarHeadingAccumulator] | None:
    """Read the larger-axis sizes: the heading base size and the sidebar labels' evidence."""
    heading_base = _HeadingBaseAccumulator()
    sidebars = SidebarHeadingAccumulator()
    try:
        _read_document_lines(
            doc,
            page_numbers,
            [heading_base],
            [sidebars],
            axis_sizes=True,
            on_page=on_page,
        )
    except Exception as exc:
        _warn_degraded(str(exc).strip() or type(exc).__name__)
        return None
    return heading_base.heading_base_size(), sidebars


def extract_document_statistics(
    doc: Any,
    page_numbers: list[int] | None = None,
    *,
    axis_sizes: bool = False,
    gate_axis_sizes: bool = False,
    on_progress: ProgressCallback | None = None,
    furniture: FurnitureAccumulator | None = None,
    line_breaks: LineBreakAccumulator | None = None,
) -> DocumentFontStats:
    """Return the selected pages' font statistics and heading sequences.

    One structured-text read per page feeds the body size, the heading tiers,
    the heading sequences and the sidebar labels through per-line accumulators
    (see :class:`HeadingSequenceAccumulator` and :func:`find_sidebar_headings`), so no
    line object is held for any statistic beyond the sidebar rule's open wrap
    window (up to about 20 joined ranges' items in ``_OpenRange.items``): it
    keeps compact per-line records (:class:`SidebarHeadingAccumulator`) and applies its
    premerge and tests once the base size is known. A failed sequence or
    sidebar pass degrades to none; a failed read degrades as
    :func:`extract_document_font_stats`.

    ``axis_sizes`` adds one ``get_texttrace`` read per page for the heading
    base size (see :func:`discover_heading_base_size`) and the sidebar rule's
    larger-axis sizes. It is off by default because the extra read slows every
    extraction. Without it ``heading_base_size`` reads as ``base_size`` and
    sidebar sizes are ``dict`` sizes. With ``gate_axis_sizes`` the document is
    first read without the trace and the trace read happens only when
    :class:`SidebarPreCheck` passes (a second read of the pages);
    otherwise the result is the trace-free one, with no sidebar labels, which
    is the rule's result for that document at any sizes. Only the sidebar rule
    and the heading base size read larger-axis sizes, so the trace-free read
    already fixes the body size, tiers, sequences and caption spacing; its
    accumulators are released before the trace read so two document reads are
    never resident at once.

    A ``furniture`` accumulator, when given, receives the running-furniture
    observations of the selected pages during the first read, with no extra
    read; it is marked ``failed`` when that read degrades. ``line_breaks``
    receives the same pages' text on the same terms.
    """
    if doc is None:
        return DocumentFontStats(10.0, ())
    gated = axis_sizes and gate_axis_sizes
    first_on_page: Callable[[int, int], None] | None = (
        (lambda done, total: on_progress("fonts", done, total))
        if on_progress is not None
        else None
    )
    first = _first_reading(
        doc,
        page_numbers,
        axis_sizes=axis_sizes,
        gated=gated,
        on_page=first_on_page,
        furniture=furniture,
        line_breaks=line_breaks,
    )
    if first is None:
        return DocumentFontStats(10.0, ())
    heading_base_size = first.heading_base_size
    evidence = first.sidebars
    if gated and first.sidebar_possible:
        second_on_page: Callable[[int, int], None] | None = (
            (lambda done, total: on_progress("fonts_pass2", done, total))
            if on_progress is not None
            else None
        )
        second = _second_reading(doc, page_numbers, on_page=second_on_page)
        if second is None:
            return DocumentFontStats(10.0, ())
        heading_base_size, evidence = second
    sidebars: frozenset[SidebarHeading] = frozenset()
    if evidence is not None:
        try:
            sidebars = evidence.finish(heading_base_size or first.base_size)
        except Exception:
            sidebars = frozenset()
    return DocumentFontStats(
        first.base_size,
        tuple(tuple(tier) for tier in first.heading_tiers),
        first.sequences,
        first.caption_threshold,
        heading_base_size,
        sidebars,
    )


def extract_document_font_stats(
    doc: Any,
    page_numbers: list[int] | None = None,
    *,
    on_progress: ProgressCallback | None = None,
) -> tuple[float, list[list[float]]]:
    """Discover document-wide base font size and cluster heading tiers from a PyMuPDF document."""
    if doc is None:
        return 10.0, []
    sizes = _FontSizeAccumulator()
    on_page: Callable[[int, int], None] | None = (
        (lambda done, total: on_progress("fonts", done, total))
        if on_progress is not None
        else None
    )
    try:
        _read_document_lines(doc, page_numbers, [sizes], [], on_page=on_page)
    except Exception as exc:
        _warn_degraded(str(exc).strip() or type(exc).__name__)
        return 10.0, []
    if sizes.failed:
        _warn_degraded("body size and heading tiers")
        return 10.0, []
    base_size = sizes.base_size()
    return base_size, sizes.heading_tiers(base_size)


__all__ = [
    "cluster_heading_tiers",
    "correct_base_size",
    "discover_base_font_size",
    "discover_heading_base_size",
    "extract_document_font_stats",
    "extract_document_statistics",
    "is_purely_numeric",
]
