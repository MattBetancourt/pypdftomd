"""Page quality, corruption detection, tabular layout classification, and readable-word heuristics."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

TABULAR_HEADER_PATTERN = re.compile(
    r"\b("
    r"TEST|TESTS|RESULT|RESULTS|REFERENCE|REF\s+VALUE|REF\s+RANGE|"
    r"UNITS?|FLAGS?|METHOD|COLLECTION|SPECIMEN|ANALYSIS|LAB|LABORATORY|"
    r"DESCRIPTION|QTY|QUANTITY|PRICE|AMOUNT|TOTAL|BALANCE|INVOICE|ITEM|"
    r"PATIENT|ACCOUNT|DUE\s+DATE|"
    r"REVENUE|REVENUES|ASSETS|LIABILITIES|EQUITY|INCOME|EXPENSES?|"
    r"CASH\s+FLOWS?|OPERATING|BALANCE\s+SHEET|SUBTOTAL|EARNINGS|DIVIDENDS?|DEPRECIATION|"
    r"ACCURACY|SCORE|BENCHMARK|MODEL|PARAMETERS|BASELINE|DATASET|METRIC|"
    r"F1|BLEU|MMLU|EVALUATION"
    r")\b",
    re.IGNORECASE,
)

NUMERIC_RANGE_ROW_PATTERN = re.compile(
    r"(\d+(\.\d+)?\s*[\-\–\—]\s*\d+(\.\d+)?|\b\d+(\.\d+)?\s*(pg|g/dL|/HPF|/uL|mmol/L|mg/dL|U/L|%)\b)",
    re.IGNORECASE,
)

FINANCIAL_NUMERIC_ROW_PATTERN = re.compile(
    r"(?:"
    r"(?:\$|€|£|¥)\s*\(?\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\)?"
    r"|\(\s*(?:\$|€|£|¥)?\s*\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?\s*\)"
    r"|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?[ \t]+\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?"
    r")"
)

_MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_CID_RE = re.compile(r"\(cid:\d+\)")
_IMAGE_TAG_RE = re.compile(r"!\[.*?\]\(.*?\)")
_LEADER_RE = re.compile(r"[\.·•_–—\-]{2,}")
_BORDER_RUN_RE = re.compile(
    r"[\-+=\|#*_~│├┼┤┌┐└┘┬┴─═║╔╗╚╝╠╣╦╩╬\u2500-\u257f\u2580-\u259f]{2,}"
)
_BORDER_CHAR_RE = re.compile(r"[\-+=\|│├┼┤┌┐└┘┬┴─═║╔╗╚╝╠╣╦╩╬\u2500-\u257f]")
_NUMERIC_COL_TOKEN_RE = re.compile(
    r"^(?:[$€£¥+\-−–—(]?\d[\d,]*(?:\.\d+)?%?[)]?|[-–—]+)$"
)


def _is_numeric_column_line(text: str) -> bool:
    """Whether a line consists almost entirely of numeric/currency table values."""
    tokens = text.split()
    if not tokens:
        return False
    numeric_tokens = 0
    has_digit = False
    for token in tokens:
        if _NUMERIC_COL_TOKEN_RE.match(token):
            numeric_tokens += 1
            if any(ch.isdigit() for ch in token):
                has_digit = True
    return has_digit and (numeric_tokens / len(tokens)) >= 0.75


def _has_numeric_dominated_side(
    line_bboxes: list[tuple[float, float, float, float]],
    line_texts: list[str],
    min_x: float,
    max_x: float,
) -> bool:
    """Return True if either half of a two-column split is numeric/currency data."""
    if len(line_bboxes) != len(line_texts):
        return False
    mid_x = (min_x + max_x) / 2.0
    left_texts: list[str] = []
    right_texts: list[str] = []
    for bbox, text in zip(line_bboxes, line_texts, strict=True):
        if not text.strip():
            continue
        cx = (bbox[0] + bbox[2]) / 2.0
        if cx < mid_x:
            left_texts.append(text)
        else:
            right_texts.append(text)
    for side in (left_texts, right_texts):
        if len(side) < 3:
            continue
        numeric_lines = sum(1 for line in side if _is_numeric_column_line(line))
        if numeric_lines >= 3 and (numeric_lines / len(side)) >= 0.5:
            return True
    return False


def is_tabular_page(
    page_text: str,
    line_bboxes: list[tuple[float, float, float, float]] | None = None,
    line_texts: list[str] | None = None,
) -> bool:
    """Evaluate whether page text and layout heuristics indicate a tabular columnar layout.

    Combines header keyword heuristics (e.g. lab report or invoice headers),
    repeated numeric-range patterns, and multi-column horizontal bounding box
    alignment analysis to classify whether a page contains structured tabular data.

    Args:
        page_text: Extracted plain text string or page text source to analyze.
        line_bboxes: Optional list of bounding box tuples (x0, y0, x1, y1)
            representing line positions on the page for geometric alignment checks.
        line_texts: Optional parallel list of line text strings corresponding to
            ``line_bboxes``, used to distinguish numeric/currency columns from
            two-column academic prose.

    Returns:
        bool: True if the page satisfies header keyword, numeric pattern, or 3+ column
        geometric alignment thresholds indicating tabular columnar layout; False otherwise.
    """
    if not page_text or not page_text.strip():
        return False

    # 1. Header keyword detection: require at least 3 distinct matching keywords
    matches = {m.upper() for m in TABULAR_HEADER_PATTERN.findall(page_text)}
    has_header_keywords = len(matches) >= 3

    # 2. Repeated numeric range or lab unit patterns (e.g. lab report rows)
    has_numeric_ranges = len(NUMERIC_RANGE_ROW_PATTERN.findall(page_text)) >= 2

    # 2b. Repeated formatted currency or multi-column numeric rows (e.g. financial statements)
    has_financial_numeric_rows = (
        sum(
            1
            for line in page_text.splitlines()
            if FINANCIAL_NUMERIC_ROW_PATTERN.search(line)
        )
        >= 3
    )

    # 3. Layout structural detection: 3+ columns aligned on the same horizontal rows
    has_three_col_layout = False
    is_two_col_prose = False

    if line_bboxes and len(line_bboxes) >= 6:
        # Check for rows with 3 or more distinct horizontal columns
        sorted_boxes = sorted(line_bboxes, key=lambda b: b[1])
        three_col_row_count = 0
        visited: set[int] = set()
        for i, b1 in enumerate(sorted_boxes):
            if i in visited:
                continue
            cy1 = (b1[1] + b1[3]) / 2.0
            h1 = max(1.0, b1[3] - b1[1])
            row_items = [b1]
            row_indices = [i]
            for j, b2 in enumerate(sorted_boxes[i + 1 :], start=i + 1):
                if j in visited:
                    continue
                if b2[1] > b1[3] + 15:
                    break
                cy2 = (b2[1] + b2[3]) / 2.0
                h2 = max(1.0, b2[3] - b2[1])
                if abs(cy1 - cy2) <= max(3.0, 0.45 * min(h1, h2)):
                    row_items.append(b2)
                    row_indices.append(j)
            if len(row_items) >= 3:
                # Ensure they are horizontally separated columns
                sorted_row = sorted(row_items, key=lambda b: b[0])
                distinct_cols = 1
                last_x1 = sorted_row[0][2]
                for box in sorted_row[1:]:
                    if box[0] >= last_x1 + 5:
                        distinct_cols += 1
                        last_x1 = box[2]
                if distinct_cols >= 3:
                    visited.update(row_indices)
                    three_col_row_count += 1

        if three_col_row_count >= 2:
            has_three_col_layout = True

        # Check for 2-column prose layout: two vertically overlapping columns
        # with prose-width lines and no 3+ column table rows
        if not has_three_col_layout:
            min_x = min(b[0] for b in line_bboxes)
            max_x = max(b[2] for b in line_bboxes)
            span_w = max_x - min_x
            if span_w > 200:
                from pypdftomd.layout import is_two_column_prose

                shifted = [
                    (b[0] - min_x, b[1], b[2] - min_x, b[3]) for b in line_bboxes
                ]
                is_two_col_prose = is_two_column_prose(shifted, span_w, min_per_side=3)
                if is_two_col_prose and (
                    (
                        line_texts is not None
                        and _has_numeric_dominated_side(
                            line_bboxes, line_texts, min_x, max_x
                        )
                    )
                    or (
                        line_texts is None
                        and has_financial_numeric_rows
                        and has_header_keywords
                    )
                ):
                    is_two_col_prose = False

    if is_two_col_prose:
        return False

    if has_three_col_layout:
        return True

    return bool(has_header_keywords or has_numeric_ranges or has_financial_numeric_rows)


def is_text_corrupted(text: str) -> bool:
    """Detect whether extracted text contains corrupted glyph soup, CID codes, or replacement chars.

    Heuristically inspects extracted text strings for indicators of faulty PDF text encoding,
    including excessive unmapped CID references (e.g. '(cid:123)'), high Unicode replacement
    character density ('\\ufffd'), excessive Private Use Area (PUA) or control codes,
    and abnormally low alphanumeric/math density in non-whitespace content.

    Args:
        text: Extracted text string to inspect for corruption.

    Returns:
        bool: True if text has corrupted glyph soup, high replacement character density,
        or excessive unprintable control codes; False otherwise.
    """
    if not text or not text.strip():
        return False

    # 1. Detect CID sequences (e.g. '(cid:123)' count >= 3)
    if len(_CID_RE.findall(text)) >= 3:
        return True

    total_len = len(text)

    # 2. High replacement character density (\ufffd > 5%)
    if text.count("\ufffd") / total_len > 0.05:
        return True

    # 3. Non-standard Unicode (PUA, surrogate, unassigned, control chars > 15 or > 3%)
    # Each distinct character is classified once and weighted by its count.
    non_std_count = 0
    for c, count in Counter(text).items():
        if c in ("\n", "\r", "\t"):
            continue
        cp = ord(c)
        cat = unicodedata.category(c)
        if (
            (0xE000 <= cp <= 0xF8FF)
            or (0xF0000 <= cp <= 0x10FFFD)
            or cat in ("Co", "Cs", "Cn", "Cc")
        ):
            non_std_count += count

    if non_std_count > 15 or (non_std_count / total_len > 0.03):
        return True

    # 4. Low alphanumeric/math symbol ratio on collapsed text (< 35% when length >= 40)
    # Strip markdown image tags first (the pattern needs a literal "![")
    collapsed = _IMAGE_TAG_RE.sub("", text) if "![" in text else text
    # Strip repeated dot leaders, middle dots, bullets, and dashes
    collapsed = _LEADER_RE.sub(" ", collapsed)
    # Strip common ASCII / Unicode table border & box drawing characters before checking ratio
    collapsed = _BORDER_RUN_RE.sub("", collapsed)
    collapsed = _BORDER_CHAR_RE.sub(" ", collapsed)
    non_ws_count = 0
    valid_count = 0
    for c, count in Counter(collapsed).items():
        if c.isspace():
            continue
        non_ws_count += count
        if _is_valid_char(c):
            valid_count += count
    if non_ws_count >= 40 and (valid_count / non_ws_count) < 0.35:
        return True

    return False


def _is_math_or_greek(c: str) -> bool:
    cp = ord(c)
    return bool(
        (0x0370 <= cp <= 0x03FF)  # Greek and Coptic
        or (0x2190 <= cp <= 0x22FF)  # Arrows & Math Operators
        or (0x2A00 <= cp <= 0x2AFF)  # Supplemental Math Operators
        or (0x2070 <= cp <= 0x209F)  # Superscripts and Subscripts
        or (0x2100 <= cp <= 0x214F)  # Letterlike Symbols
        or (0x1D400 <= cp <= 0x1D7FF)  # Mathematical Alphanumeric Symbols
        or cp in (0x00B2, 0x00B3, 0x00B9, 0x00D7, 0x00F7, 0x00B1)
    )


def _is_valid_char(c: str) -> bool:
    if c.isalnum() or _is_math_or_greek(c):
        return True
    return c in ".,-\"'"


def has_meaningful_text(text: str) -> bool:
    """Return whether page content contains text beyond Markdown image links.

    Embedded image extraction emits Markdown references for image-only pages.
    Those references are useful output, but they must not prevent OCR fallback
    from recovering the page's readable content.
    """
    return bool(_MARKDOWN_IMAGE_RE.sub("", text).strip())


def has_readable_words(text: str, min_run: int = 4) -> bool:
    """Return whether page text contains a readable word run of length >= min_run.

    Sparse superscript/glyph soup from scanned pages (e.g. ``tsi ᴸᵒ--L-``)
    passes ``has_meaningful_text`` and fools the alphanumeric-ratio check
    (phonetic extensions count as alphanumeric), yet contains no real
    word. A single run of 4+ Unicode letters distinguishes genuine
    short pages (titles, abstracts, invoices) from soup. Mirrors the
    assessment ``low_text_pages`` signal so both routers agree.
    """
    return bool(re.search(rf"[^\W\d_]{{{min_run},}}", text))


UNMAPPED_GLYPH_OCR_RATIO: float = 0.05


def _is_suspect_unmapped_char(c: str) -> bool:
    """Return True if ``c`` is U+FFFD, a non-whitespace control, or a surrogate."""
    cp = ord(c)
    if cp == 0xFFFD:
        return True
    if 8 <= cp <= 13:
        return False
    return cp < 0x20 or 0x7F <= cp <= 0x9F or 0xD800 <= cp <= 0xDFFF


def routing_text(lines: Iterable[str]) -> str:
    """Join text-layer lines into the one text view every OCR routing signal scores.

    Each line is stripped and empty lines are dropped, so trailing blanks,
    wrapping and blank separators cannot move a routing density. Preflight
    assessment and runtime extraction both build their lines from the page's
    text-layer spans and pass them here, never rendered Markdown, so the
    readable-word, corruption and broadly-unmapped checks see the same text.
    """
    return "\n".join(stripped for line in lines if (stripped := line.strip()))


def is_broadly_unmapped(text: str) -> bool:
    """Return True when page text has no readable words or excessive unmapped glyphs.

    Strips Markdown image links before checking for readable words and
    comparing the density of suspect unmapped characters (``U+FFFD``,
    non-whitespace control characters outside ``8..13``, C1 controls
    ``0x7F..0x9F``, and surrogates ``0xD800..0xDFFF``) against
    :data:`UNMAPPED_GLYPH_OCR_RATIO`. The density counts over the
    non-whitespace characters (suspect controls included), so spacing and
    line wrapping cannot move it.
    """
    clean = _MARKDOWN_IMAGE_RE.sub("", text).strip()
    if not clean or not has_readable_words(clean):
        return True
    suspect_count = 0
    visible_count = 0
    for char, count in Counter(clean).items():
        if _is_suspect_unmapped_char(char):
            suspect_count += count
            visible_count += count
        elif not char.isspace():
            visible_count += count
    return (suspect_count / visible_count) > UNMAPPED_GLYPH_OCR_RATIO


def should_route_page_to_ocr(
    *,
    has_meaningful_text: bool,
    has_readable_words: bool,
    is_corrupted: bool,
    has_unsafe_type3: bool,
    has_unmapped_glyphs: bool,
    is_broadly_unmapped: bool,
    has_images: bool = True,
    exclude_blank: bool = False,
    no_heuristics: bool = False,
) -> bool:
    """Return whether a single page should be routed to local OCR.

    Shared routing predicate for both preflight assessment and runtime OCR
    fallback. Deterministic font triggers (unsafe Type3 fonts and broadly
    unmapped pages) stay active even when ``no_heuristics=True``. Pages with
    isolated unmapped glyphs on readable text abstain from full-page OCR.
    When ``exclude_blank=True``, textless pages without images are treated as
    blank rather than needing OCR.
    """
    if not has_meaningful_text:
        return has_images if exclude_blank else True
    if has_unsafe_type3:
        return True
    if has_unmapped_glyphs and is_broadly_unmapped:
        return True
    if not no_heuristics and (not has_readable_words or is_corrupted):
        return True
    return False


__all__ = [
    "FINANCIAL_NUMERIC_ROW_PATTERN",
    "NUMERIC_RANGE_ROW_PATTERN",
    "TABULAR_HEADER_PATTERN",
    "UNMAPPED_GLYPH_OCR_RATIO",
    "has_meaningful_text",
    "has_readable_words",
    "is_broadly_unmapped",
    "is_tabular_page",
    "is_text_corrupted",
    "routing_text",
    "should_route_page_to_ocr",
]
