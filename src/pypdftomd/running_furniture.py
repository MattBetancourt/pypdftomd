"""Running header/footer suppression from 3+-page repetition evidence.

A margin-band line whose normalized text repeats on ``max(3, 30% of pages)``
distinct pages at a consistent Y is running furniture: later occurrences are
removed before region typing while the first occurrence stays, so document
titles still appear once.

Guard chain:

- G1 3+-page gate: fewer than 3 pages keeps everything.
- G2 repetition threshold ``max(3, floor(30% of pages))`` distinct pages.
- G3 comparison normalization: whitespace collapse, ligature expansion and
  removal of an explicit ``Page N`` folio label
  (:func:`normalize_for_comparison`); other numbers are content.
- G4 minimum 10 characters on the normalized text.
- G5 structural protection on the original text (``#``, ``- ``, ``* ``,
  bullet, numbered, paren markers) at candidacy and removal
  (:func:`is_structural_line`).
- G6 decorative-separator skip (:func:`is_decorative_separator`).
- G7 Y-bands at 0.1 pt buckets: margin lines sharing a bucket form one band
  whose spatial (left-to-right) text can repeat as a unit, so a header split
  into fragments matches however it was drawn. A band is removed only when
  its whole text repeats; a line is removed on its own only when its own
  text repeats, so a unique label beside a repeated footer survives.
- G8 adjacent-bucket protection (bucket +- 1) around structural lines.
- G9 Y consistency (stddev below 5% of the mean page text span).
- G10 first occurrence preserved: the minimum page number of each key.

Design choices:

- The margin is the 72 pt page margins, measured in the frame of the text
  boxes (native, unrotated coordinates), so a rotated page is judged by its
  native height. The edge rule keeps repeated body prose on short pages.
- The first page is the minimum page number, deterministic for reordered
  ``--pages`` selections.
- Suppression runs after the font pre-pass and before region typing, so body
  size and heading tiers never see furniture removal.
- Fewer than 3 pages keep repetition by contract.

The repetition map is a pure function of one open document's pages, built once
per extraction and passed explicitly to every page and worker. A
selection run (``--pages``) still scores against all pages, so a selected page
keeps or drops exactly the words its full-document section does; a
cold selection therefore needs one read of every page's margin lines.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from pypdftomd.page_model import PageText
from pypdftomd.structured_text import read_dict_blocks
from pypdftomd.text_lines import SpanRun, decode_runs
from pypdftomd.types import BlockType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pypdftomd.line_breaks import LineBreakAccumulator
    from pypdftomd.page_model import TextLine, Word

logger = logging.getLogger(__name__)

#: Minimum pages for repetition evidence (G1): fewer pages keep everything.
_MIN_PAGES: Final = 3
#: Minimum normalized characters for a furniture candidate (G4).
_MIN_TEXT_CHARS: Final = 10
#: Percent of pages setting the repetition threshold alongside G1 (G2).
_FREQUENCY_PERCENT: Final = 30
#: Maximum Y stddev as a fraction of the mean page text span (G9).
_Y_STDDEV_FRACTION: Final = 0.05
#: Top/bottom page margin holding running furniture: one inch.
_EDGE_MARGIN_PT: Final = 72.0
#: Y buckets per point for Y-band grouping (G7): 0.1 pt buckets.
_Y_BUCKETS_PER_PT: Final = 10.0
#: Pages between releases of the PDF backend's cached page resources.
_STORE_SHRINK_PAGES: Final = 50


#: Latin ligature scalars (U+FB00-U+FB06) and the letters MuPDF expands them to.
_LIGATURES: Final = str.maketrans(
    {
        0xFB00: "ff",
        0xFB01: "fi",
        0xFB02: "fl",
        0xFB03: "ffi",
        0xFB04: "ffl",
        0xFB05: "st",
        0xFB06: "st",
    }
)
#: Separators that set a folio label apart from the running text around it.
_FOLIO_SEPARATOR: Final = "[-\u2013\u2014|\u00b7\u2022]"
#: An explicit ``Page N`` / ``Page N of M`` label.
_FOLIO: Final = r"page\s+[0-9]+(?:\s+of\s+[0-9]+)?"
_LEADING_FOLIO: Final = re.compile(
    rf"^{_FOLIO}(?:\s*{_FOLIO_SEPARATOR}\s*|$)", re.IGNORECASE
)
_TRAILING_FOLIO: Final = re.compile(
    rf"(?:^|\s*{_FOLIO_SEPARATOR}\s*){_FOLIO}$", re.IGNORECASE
)
#: Joins the fragments of one band; it also sets a folio fragment apart.
_FRAGMENT_SEPARATOR: Final = " | "
#: Leading list or section enumerator, with short components to exclude years.
_LEADING_NUMBERED_MARKER: Final = re.compile(r"^\d{1,3}(?:\.\d{1,3})*[.)]\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs for comparison (G3)."""
    return " ".join(text.split())


def normalize_for_comparison(text: str) -> str:
    """Collapse whitespace and drop an explicit page-folio label.

    ``Quarterly Report - Page 5`` and ``Quarterly Report - Page 6`` compare
    as the same text. Only a number labelled ``Page N`` (optionally
    ``Page N of M``) that opens or closes the text, set apart from the rest
    by a dash, bar or bullet, is a folio; any other number, such as the day
    in ``Reporting Period Ended December 31``, a value, or the reference in
    ``See the transaction on Page 12``, is content and stays. Ligature scalars expand to their letters, so text read with and
    without ligature preservation compares equal.
    """
    collapsed = normalize_whitespace(text).translate(_LIGATURES)
    collapsed = _LEADING_FOLIO.sub("", collapsed, count=1)
    return _TRAILING_FOLIO.sub("", collapsed, count=1).strip()


def starts_with_paren_marker(text: str) -> bool:
    """Whether ``text`` opens with a short ``(1)``/``(a)`` marker (G5)."""
    if not text.startswith("("):
        return False
    rest = text[1:]
    length = 0
    for char in rest:
        if not char.isalnum():
            break
        length += 1
    marker = rest[:length]
    if not marker or len(marker) > 3:
        return False
    if not all(char.isnumeric() or char.islower() for char in marker):
        return False
    return rest[len(marker) :].startswith(")")


def is_structural_line(text: str) -> bool:
    """Whether ``text`` is a heading, list item or marker-led line (G5)."""
    stripped = text.strip()
    return (
        stripped.startswith(("#", "- ", "* ", "\u2022 "))
        or bool(_LEADING_NUMBERED_MARKER.match(stripped))
        or starts_with_paren_marker(stripped)
    )


def is_decorative_separator(text: str) -> bool:
    """Whether ``text`` is one repeated character (G6)."""
    if not text:
        return False
    return all(char == text[0] for char in text[1:])


def coalesced_text(fragments: Sequence[tuple[float, int, str]]) -> str:
    """Join one band's ``(x_left, source index, text)`` fragments left to right.

    Spatial order, not drawing order, defines a band's text, so a header
    drawn right-to-left on one page matches the same header on the next.
    Ties on ``x_left`` keep source order. Fragments are separated by a bar so
    a folio fragment such as ``Page 5`` stays set apart from its neighbour.
    """
    return _FRAGMENT_SEPARATOR.join(text for _, _, text in sorted(fragments))


def _bucket(top: float) -> int:
    """Quantize a Y into a 0.1 pt band bucket, halves away from zero (G7)."""
    scaled = top * _Y_BUCKETS_PER_PT
    if scaled >= 0:
        return int(math.floor(scaled + 0.5))
    return -int(math.floor(-scaled + 0.5))


@dataclass(frozen=True, slots=True)
class FurnitureLine:
    """One dict line as the furniture scan reads it.

    ``text`` is decoded through :func:`decode_runs`, the same decoder behind
    ``TextLine.text``, so keys and removal compare in one text model. A line
    outside the page margins carries no ``text``: only its vertical extent is
    evidence, so the scan never decodes or retains body text.
    """

    page_number: int
    y_top: float
    y_bottom: float
    page_height: float
    text: str
    x_left: float = 0.0


@dataclass(frozen=True, slots=True)
class FurnitureKeys:
    """Normalized furniture texts with the page each first appears on (G10)."""

    individual: dict[str, int]
    bands: dict[str, int]

    def __bool__(self) -> bool:
        return bool(self.individual or self.bands)


_EMPTY_KEYS = FurnitureKeys({}, {})


class FurnitureAccumulator:
    """Collect furniture evidence line by line during one document read.

    Keeps each page's vertical text extent and the margin lines only, so the
    resident cost is the margins' text, not the document's.
    """

    def __init__(self) -> None:
        self.failed = False
        self._extents: dict[int, tuple[float, float]] = {}
        self._margin_lines: list[FurnitureLine] = []

    def add(self, line: FurnitureLine, /) -> None:
        """Record one observed line."""
        top, bottom = self._extents.get(line.page_number, (line.y_top, line.y_bottom))
        self._extents[line.page_number] = (
            min(top, line.y_top),
            max(bottom, line.y_bottom),
        )
        if line.text:
            self._margin_lines.append(line)

    def finish(self, page_numbers: Sequence[int]) -> FurnitureKeys:
        """Build the repetition map over the scanned pages."""
        return build_furniture_keys(self._margin_lines, self._extents, page_numbers)


def _in_margin(y_top: float, y_bottom: float, page_height: float) -> bool:
    """Whether a line sits in the top/bottom page margins."""
    return y_top < _EDGE_MARGIN_PT or y_bottom > page_height - _EDGE_MARGIN_PT


def _consistent(positions: Sequence[float], avg_span: float) -> bool:
    """Whether Y positions share one placement within 5% of the span (G9)."""
    if len(positions) < 2:
        return True
    mean = math.fsum(positions) / len(positions)
    variance = math.fsum((y - mean) ** 2 for y in positions) / len(positions)
    return math.sqrt(variance) / avg_span < _Y_STDDEV_FRACTION


def build_furniture_keys(
    lines: Sequence[FurnitureLine],
    extents: Mapping[int, tuple[float, float]],
    page_numbers: Sequence[int],
) -> FurnitureKeys:
    """Build the document's furniture map (G1-G10).

    ``lines`` are the margin lines with text; ``extents`` maps each page to
    the ``(top, bottom)`` of its text, for the Y consistency scale.
    """
    page_count = len(set(page_numbers))
    if page_count < _MIN_PAGES:
        return _EMPTY_KEYS
    avg_span = (
        max(math.fsum(hi - lo for lo, hi in extents.values()) / len(extents), 1.0)
        if extents
        else 1.0
    )

    bands: dict[tuple[int, int], list[int]] = {}
    for index, line in enumerate(lines):
        bands.setdefault((line.page_number, _bucket(line.y_top)), []).append(index)

    freq: dict[str, set[int]] = {}
    positions: dict[str, list[float]] = {}
    for line in lines:
        if not _in_margin(line.y_top, line.y_bottom, line.page_height):
            continue
        if is_structural_line(line.text.strip()):
            continue
        normalized = normalize_for_comparison(line.text)
        if len(normalized) < _MIN_TEXT_CHARS or is_decorative_separator(normalized):
            continue
        freq.setdefault(normalized, set()).add(line.page_number)
        positions.setdefault(normalized, []).append(line.y_top)

    band_freq: dict[str, set[int]] = {}
    band_positions: dict[str, list[float]] = {}
    for (page, _), indices in bands.items():
        if len(indices) < 2:
            continue
        coalesced = coalesced_text(
            [(lines[i].x_left, i, lines[i].text) for i in indices]
        )
        if is_structural_line(coalesced.strip()):
            continue
        normalized = normalize_for_comparison(coalesced)
        if len(normalized) < _MIN_TEXT_CHARS or is_decorative_separator(normalized):
            continue
        band_freq.setdefault(normalized, set()).add(page)
        band_positions.setdefault(normalized, []).append(lines[indices[0]].y_top)

    threshold = max(_MIN_PAGES, page_count * _FREQUENCY_PERCENT // 100)
    individual = {
        text: min(pages)
        for text, pages in freq.items()
        if len(pages) >= threshold
        and not is_structural_line(text)
        and _consistent(positions[text], avg_span)
    }
    coalesced_bands = {
        text: min(pages)
        for text, pages in band_freq.items()
        if len(pages) >= threshold
        and not is_structural_line(text)
        and _consistent(band_positions[text], avg_span)
    }
    if not individual and not coalesced_bands:
        return _EMPTY_KEYS
    return FurnitureKeys(individual, coalesced_bands)


def _decoded_span_text(line: Mapping[str, Any]) -> str | None:
    """Decode one dict line's spans through the TextLine decoder.

    ``TextLine.text`` is post-decoding (TeX glyph remap, sub/superscript
    mapping, whitespace collapse): keys built from raw span text would never
    match it, silently disabling suppression. Decoding here with the
    identical :func:`decode_runs` keeps keys and removal in the same text
    model. None when the spans decode to nothing (no ``TextLine``
    counterpart) or are unreadable.
    """
    runs: list[SpanRun] = []
    for span in line.get("spans", []):
        try:
            origin = span.get("origin", (0.0, 0.0))
            bbox = span.get("bbox", (0.0, 0.0, 0.0, 0.0))
            runs.append(
                SpanRun(
                    text=span.get("text", ""),
                    font=span.get("font", ""),
                    size=float(span.get("size", 10.0)),
                    flags=int(span.get("flags", 0)),
                    origin_y=float(origin[1]),
                    bbox=(
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    ),
                )
            )
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
    if not runs:
        return None
    try:
        decoding = decode_runs(runs)
    except Exception:
        return None
    return decoding.text if decoding is not None else None


def observe_dict_line(
    page_number: int, page_height: float, line: Mapping[str, Any]
) -> FurnitureLine | None:
    """Read one dict line's furniture observation; None when unreadable.

    ``page_height`` is the native page height (:func:`native_page_height`).
    A line inside the page margins carries its spans decoded through
    :func:`decode_runs`, the same decoder behind ``TextLine.text``, so keys
    and removal compare in one text model. A line outside the margins is not
    decoded: it carries only its extent. None when a margin line has no
    decoded counterpart.
    """
    try:
        bbox = line.get("bbox", ())
        x_left = float(bbox[0])
        y_top = float(bbox[1])
        y_bottom = float(bbox[3])
    except (IndexError, TypeError, ValueError):
        return None
    if not _in_margin(y_top, y_bottom, page_height):
        return FurnitureLine(page_number, y_top, y_bottom, page_height, "", x_left)
    decoded = _decoded_span_text(line)
    if decoded is None:
        return None
    return FurnitureLine(page_number, y_top, y_bottom, page_height, decoded, x_left)


def native_page_height(page: Any) -> float:
    """Return the page height in the frame of its text boxes.

    ``dict`` and ``rawdict`` boxes use native (unrotated) coordinates, so the
    top and bottom margins of a rotated page are measured against its native
    height, not the displayed ``page.rect`` height.
    """
    return float((page.rect * page.derotation_matrix).height)


def observe_dict_page(
    page: Any,
    page_number: int,
    *,
    flags: int | None,
    line_breaks: LineBreakAccumulator | None = None,
) -> list[FurnitureLine]:
    """Read one page's non-blank dict lines as furniture observations.

    ``line_breaks``, when given, also receives each line's text.
    """
    height = native_page_height(page)
    observations: list[FurnitureLine] = []
    for block in read_dict_blocks(page, flags):
        if block.get("type", BlockType.TEXT) != BlockType.TEXT:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            if line_breaks is not None:
                line_breaks.add((page_number, text))
            observed = observe_dict_line(page_number, height, line)
            if observed is not None:
                observations.append(observed)
    return observations


def _shrink_backend_store() -> None:
    """Release cached page resources (an advisory memory bound, never an error)."""
    try:
        import pymupdf

        pymupdf.TOOLS.store_shrink(100)
    except Exception:  # noqa: BLE001 - memory hygiene only; contain any backend failure
        return


def scan_document_furniture(
    doc: Any, line_breaks: LineBreakAccumulator | None = None
) -> FurnitureKeys:
    """Return the all-pages furniture map from one read of ``doc``.

    Each page keeps only its extent and margin lines; a page
    that fails to read is skipped, and any other failure keeps every line.
    ``line_breaks``, when given, receives every line's text from the same read,
    also for a document too short to have furniture. A page or a scan that
    fails marks it ``failed``: its words are then partial.
    """
    try:
        page_count = len(doc)
        if page_count < _MIN_PAGES and line_breaks is None:
            return _EMPTY_KEYS
        try:
            import pymupdf

            flags: int | None = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
        except Exception:
            flags = None
        accumulator = FurnitureAccumulator()
        for page_number in range(1, page_count + 1):
            if page_number > 1 and (page_number - 1) % _STORE_SHRINK_PAGES == 0:
                _shrink_backend_store()
            try:
                for observed in observe_dict_page(
                    doc[page_number - 1],
                    page_number,
                    flags=flags,
                    line_breaks=line_breaks,
                ):
                    accumulator.add(observed)
            except Exception:
                if line_breaks is not None:
                    line_breaks.failed = True
                logger.debug(
                    "Skipping running-furniture scan for page %d",
                    page_number,
                    exc_info=True,
                )
        return accumulator.finish(range(1, page_count + 1))
    except Exception:
        if line_breaks is not None:
            line_breaks.failed = True
        logger.debug("Running-furniture scan failed; keeping all lines", exc_info=True)
        return _EMPTY_KEYS


def suppressed_line_ids(
    lines: Sequence[TextLine],
    page_number: int,
    page_height: float,
    keys: FurnitureKeys,
) -> frozenset[int]:
    """Return the ids of lines to remove on one page (G5, G7, G8, G10).

    ``page_height`` is the native page height. Only margin lines are removed:
    a line on its own when its own text repeats, a band when the whole band's
    text repeats. A non-margin line sharing a band's Y is never part of it.
    """
    if not keys:
        return frozenset()
    protected: set[int] = set()
    margin_bands: dict[int, list[int]] = {}
    for position, line in enumerate(lines):
        bucket = _bucket(line.bbox[1])
        if is_structural_line(line.text.strip()):
            protected.update((bucket - 1, bucket, bucket + 1))
        if _in_margin(line.bbox[1], line.bbox[3], page_height):
            margin_bands.setdefault(bucket, []).append(position)

    removal: set[int] = set()
    for bucket, positions in margin_bands.items():
        if bucket in protected:
            continue
        for position in positions:
            first = keys.individual.get(normalize_for_comparison(lines[position].text))
            if first is not None and page_number > first:
                removal.add(position)
        if len(positions) < 2:
            continue
        coalesced = coalesced_text(
            [(lines[p].bbox[0], p, lines[p].text) for p in positions]
        )
        if is_structural_line(coalesced.strip()):
            continue
        first = keys.bands.get(normalize_for_comparison(coalesced))
        if first is not None and page_number > first:
            removal.update(positions)
    return frozenset(lines[position].id for position in removal)


def suppress_furniture_lines(
    text: PageText, page_number: int, page_height: float, keys: FurnitureKeys
) -> PageText:
    """Return ``text`` without later occurrences of the repeated edge lines.

    Line ids and word line ids keep their source values: downstream stages
    join them against ``PageGeometry`` source ids, which tolerate gaps.
    Kept words are renumbered densely in order, since ``Page.words`` is
    indexed positionally by word id.
    """
    removed = suppressed_line_ids(text.lines, page_number, page_height, keys)
    if not removed:
        return text
    kept_lines = [line for line in text.lines if line.id not in removed]
    word_ids: dict[int, int] = {}
    new_words: list[Word] = []
    for word in text.words:
        if word.line_id not in removed:
            word_ids[word.id] = len(new_words)
            new_words.append(replace(word, id=len(new_words)))
    return PageText(
        words=tuple(new_words),
        lines=tuple(
            replace(
                line,
                word_ids=tuple(word_ids[word_id] for word_id in line.word_ids),
            )
            for line in kept_lines
        ),
    )


def suppress_running_furniture(
    text: PageText, page_number: int, page: Any, keys: FurnitureKeys | None
) -> PageText:
    """Remove 3+-page repeated margin lines; keep everything on any failure.

    ``keys`` is the extraction's repetition map; ``None`` or an empty map
    keeps every line. The page's native height is read here, inside the
    fail-open guard.
    """
    if not keys:
        return text
    try:
        return suppress_furniture_lines(
            text, page_number, native_page_height(page), keys
        )
    except Exception:
        logger.debug(
            "Running-furniture suppression failed on page %d; keeping all lines",
            page_number,
            exc_info=True,
        )
        return text


__all__ = [
    "FurnitureAccumulator",
    "FurnitureKeys",
    "FurnitureLine",
    "build_furniture_keys",
    "coalesced_text",
    "is_decorative_separator",
    "is_structural_line",
    "native_page_height",
    "normalize_for_comparison",
    "normalize_whitespace",
    "observe_dict_line",
    "observe_dict_page",
    "scan_document_furniture",
    "starts_with_paren_marker",
    "suppress_furniture_lines",
    "suppress_running_furniture",
    "suppressed_line_ids",
]
