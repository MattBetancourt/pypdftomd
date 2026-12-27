"""Extraction markers, warning templates, and verdict formatters.

This module is a zero-dependency leaf holding stable warning comment literals,
format templates, and string-matching predicates for extraction reliability.
No other `pypdftomd` modules may be imported here.
"""

from __future__ import annotations

import re
import unicodedata

# Static warning and reliability marker constants
TYPE3_FONT_WARNING = "<!-- extraction-warning: Type3 font lacks ToUnicode mapping; local OCR required -->"

UNMAPPED_GLYPH_WARNING = (
    "<!-- extraction-warning: page contains {count} block(s) with unmapped glyphs "
    "(font lacks ToUnicode mapping; renderer shows \ufffd); equations/tables on this "
    "page may be corrupt — visually verify against the rendered page image -->"
)

OCR_REPLACED_UNMAPPED_GLYPH_WARNING = (
    "<!-- extraction-warning: page contains {count} block(s) with unmapped glyphs "
    "(font lacks ToUnicode mapping; page replaced by local OCR); equations/tables on "
    "this page may be corrupt — visually verify against the rendered page image -->"
)

OCR_TIMEOUT_WARNING = (
    "<!-- extraction-warning: OCR timed out or failed on page {page_number}; "
    "embedded text retained (none if the page has no text layer) — retry with "
    "--workers 1 or re-run when the machine is idle -->"
)

OCR_PAGE_RENDER_FAILED_WARNING = (
    "<!-- extraction-warning: OCR could not load or render page {page_number}; "
    "page content is incomplete; check the PDF and file access before retrying -->"
)

OCR_BACKEND_UNAVAILABLE_WARNING = (
    "<!-- extraction-warning: OCR backend '{engine}' unavailable; "
    "page {page_number} not OCRed, embedded text retained; "
    "install the OCR backend to recover scanned/image content -->"
)

EMBEDDED_EXTRACTION_FAILED_WARNING = (
    "<!-- extraction-warning: embedded text extraction failed on page {page_number}; "
    "page content is incomplete; retry extraction or enable OCR fallback -->"
)

TABLE_DETECTION_FAILED_WARNING = (
    "<!-- extraction-warning: table detection failed on page {page_number}; "
    "prose-only output may omit table structure; retry extraction -->"
)

NO_TEXT_LAYER_WARNING = (
    "<!-- extraction-warning: page {page_number} draws graphics or images but has "
    "no extractable text; its content is missing from this output — visually verify "
    "against the rendered page image or enable OCR fallback -->"
)

DAMAGED_PAGE_WARNING = (
    "<!-- extraction-warning: damaged content on page {page_number}; its data is "
    "incomplete or unreadable in the file, so text, tables or images may be missing — "
    "visually verify against the rendered page image -->"
)

LAYOUT_FALLBACK_WARNING = (
    "<!-- extraction-warning: layout analysis fell back on page {page_number}; "
    "text is kept in plainer form and reading order or structure may be degraded -->"
)

EMPTY_OCR_MARKER = (
    "<!-- extraction: local-ocr — empty OCR result; page image-only or unreadable; "
    "visually verify render -->"
)

CHART_GRID_TABLE_WARNING = (
    "<!-- extraction-warning: table reconstructed from chart-grid region; "
    "cell associations unreliable -->"
)

UNALIGNED_TABLE_WARNING = (
    "<!-- extraction-warning: unaligned numeric table or split label/value columns "
    "detected; row associations may be de-synced — visually verify against the "
    "rendered page image -->"
)

HIDDEN_TEXT_WARNING = (
    "<!-- extraction-warning: page {page_number} contains hidden, invisible, "
    "same-color, or covered text ({reasons}); text is retained — visually "
    "verify against the rendered page image -->"
)

LOW_CONFIDENCE_MARKER_PREFIX = "<!-- extraction-confidence: low"

LOW_CONFIDENCE_MARKER_WITH_IMAGE_TEMPLATE = (
    "<!-- extraction-confidence: low ({conf_val}%) — scanned/low-quality page; "
    "visually verify against {fallback_filename} -->"
)

LOW_CONFIDENCE_MARKER_WITHOUT_IMAGE_TEMPLATE = (
    "<!-- extraction-confidence: low ({conf_val}%) — scanned/low-quality page; "
    "visually verify render -->"
)


# Generated markers are whole lines that start in column 0. Page text that
# looks like them is neutralised at its source, so a marker is only ever read
# from the start of a line, never from the middle of prose.
_LINE_START = r"(?:\A|(?<=[\r\n]))"
_LINE_RE = re.compile(r"[^\r\n]+(?:\r\n|\r|\n)?|\r\n|\r|\n")
_MARKER_COMMENT_RE = re.compile(_LINE_START + r"<!--[^\r\n]*?-->")
_COMMENT_LOOKALIKE_RE = re.compile(r"<!--[ \t]*(?:Page\b|extraction)")


def _thematic_break_bounds(body: str) -> tuple[str, int, int]:
    """Return ``(marker_char, run_start, third_last)`` for a trailing thematic break.

    Scans backward from the end of ``body`` once so any suffix starting at
    ``pos`` is a GFM thematic break (at least three ``-``, ``*``, or ``_``
    characters separated by spaces or tabs) if and only if
    ``third_last >= 0``, ``run_start <= pos <= third_last``, and
    ``body[pos] == marker_char``.
    """
    index = len(body) - 1
    while index >= 0 and body[index] in " \t":
        index -= 1
    if index < 0 or body[index] not in "-*_":
        return "", -1, -1

    marker = body[index]
    count = 0
    third_last = -1
    while index >= 0:
        char = body[index]
        if char == marker:
            count += 1
            if count == 3:
                third_last = index
        elif char not in " \t":
            break
        index -= 1
    return marker, index + 1, third_last


def _neutralize_line(line: str) -> str:
    """Neutralize a single line in linear time, preserving its line ending."""
    body = line.rstrip("\r\n")
    length = len(body)
    if length == 0:
        return line

    tb_char, tb_start, third_last = _thematic_break_bounds(body)
    pos = 0
    while pos < length:
        while pos < length and body[pos] in " \t":
            pos += 1
        if pos >= length:
            return line

        char = body[pos]
        if (third_last >= 0 and tb_start <= pos <= third_last and char == tb_char) or (
            char == "<" and _COMMENT_LOOKALIKE_RE.match(body, pos) is not None
        ):
            return line[:pos] + "\\" + line[pos:]

        # GFM container prefixes that can hold a thematic break or HTML comment:
        # block quote ``>``, bullet ``-``/``+``/``*`` and ordered ``1.``/``1)``
        # markers followed by space or tab, in any nesting.
        if char == ">":
            pos += 1
            continue
        if char in "-+*" and pos + 1 < length and body[pos + 1] in " \t":
            pos += 1
            continue
        if char.isdecimal():
            end = pos + 1
            limit = min(length, pos + 9)
            while end < limit and body[end].isdecimal():
                end += 1
            if end + 1 < length and body[end] in ".)" and body[end + 1] in " \t":
                pos = end + 1
                continue
        break

    return line


def neutralize_marker_lookalikes(text: str) -> str:
    """Escape page-text lines that would read as generated page markup.

    A line that is a thematic break (``---``, ``***``, ``___``, spaced or not)
    or starts a ``<!-- Page``/``<!-- extraction`` comment gets a backslash
    before its first character, which renders as the same visible text. The
    same text after block quote, bullet or ordered-list prefixes gets the
    backslash after the prefix. Marker-shaped text inside a line is left alone.

    Args:
        text: Page text assembled from source characters, before any generated
            marker is added.

    Returns:
        str: ``text`` with a leading backslash on each lookalike line.
    """
    return "".join(
        _neutralize_line(match.group(0)) for match in _LINE_RE.finditer(text)
    )


neutralise_marker_lookalikes = neutralize_marker_lookalikes


def sanitize_marker_text(text: str) -> str:
    """Percent-encode characters that could end a marker comment or its line.

    Encodes ``%``, ``<``, ``>``, every character ``str.splitlines()`` splits on,
    and every Unicode ``Cc``, ``Zl`` or ``Zp`` character as UTF-8 percent
    escapes, so text such as a source filename stays inside one single-line
    comment and the encoding decodes unambiguously.

    Args:
        text: Free text to place inside a generated marker comment.

    Returns:
        str: ``text`` with those characters percent-encoded.
    """
    return "".join(
        "".join(f"%{byte:02X}" for byte in char.encode("utf-8"))
        if char in "%<>"
        or len(f"a{char}b".splitlines()) > 1
        or unicodedata.category(char) in {"Cc", "Zl", "Zp"}
        else char
        for char in text
    )


def has_marker_line(text: str, prefix: str) -> bool:
    """Return whether a generated marker line starts with ``prefix``.

    Args:
        text: Extracted page text or Markdown content to inspect.
        prefix: Leading characters of the marker comment.

    Returns:
        bool: True if some line starts, in column 0, with ``prefix``.
    """
    return re.search(_LINE_START + re.escape(prefix), text) is not None


def has_type3_font_warning(text: str) -> bool:
    """Return whether embedded text was marked unsafe for a missing Type3 map.

    Args:
        text: Extracted page text or Markdown content to inspect.

    Returns:
        bool: True if the Type 3 font warning marker is present, False otherwise.
    """
    return has_marker_line(text, TYPE3_FONT_WARNING)


def has_unmapped_glyph_warning(text: str) -> bool:
    """Return whether page text carries the unmapped-glyph warning marker.

    Matches a generated extraction-warning comment line rather than loose
    substrings to avoid false positives on body text discussing unmapped glyphs.

    Args:
        text: Extracted page text or Markdown content to inspect.

    Returns:
        bool: True if the unmapped-glyph warning marker is present, False otherwise.
    """
    return any(
        comment.startswith("<!-- extraction-warning: ")
        and "block(s) with unmapped glyphs" in comment
        for comment in _MARKER_COMMENT_RE.findall(text)
    )


_NO_TEXT_LAYER_RE = re.compile(
    r"<!-- extraction-warning: page [0-9]+ draws graphics or images but has no extractable text\b"
)


def is_no_text_layer_marker(line: str) -> bool:
    """Return whether ``line`` is a generated ``no_text_layer`` warning comment.

    Args:
        line: One line of page text.

    Returns:
        bool: True if the line starts with that marker's fixed prefix.
    """
    return _NO_TEXT_LAYER_RE.match(line) is not None


# Match the stable start of each generated comment. A marker's free text
# can contain another marker's words, for example in a rendered filename.
_WARNING_TYPE_MARKERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "type3",
        re.compile(r"<!-- extraction-warning: Type3 font lacks ToUnicode mapping\b"),
    ),
    (
        "unmapped_glyphs",
        re.compile(
            r"<!-- extraction-warning: page contains [0-9]+ block\(s\) with unmapped glyphs\b"
        ),
    ),
    (
        "ocr_timeout",
        re.compile(
            r"<!-- extraction-warning: OCR timed out or failed on page [0-9]+\b"
        ),
    ),
    (
        "ocr_page_render_failed",
        re.compile(
            r"<!-- extraction-warning: OCR could not load or render page [0-9]+\b"
        ),
    ),
    (
        "ocr_backend_unavailable",
        re.compile(r"<!-- extraction-warning: OCR backend '[^']+' unavailable\b"),
    ),
    (
        "low_confidence",
        re.compile(re.escape(LOW_CONFIDENCE_MARKER_PREFIX) + r" \(-?[0-9]+%\)"),
    ),
    ("empty_ocr", re.compile(r"<!-- extraction: local-ocr — empty OCR result\b")),
    (
        "chart_grid_table",
        re.compile(
            r"<!-- extraction-warning: table reconstructed from chart-grid region\b"
        ),
    ),
    (
        "unaligned_table",
        re.compile(
            r"<!-- extraction-warning: unaligned numeric table or split label/value columns detected\b"
        ),
    ),
    (
        "embedded_extraction_failed",
        re.compile(
            r"<!-- extraction-warning: embedded text extraction failed on page [0-9]+\b"
        ),
    ),
    (
        "table_detection_failed",
        re.compile(r"<!-- extraction-warning: table detection failed on page [0-9]+\b"),
    ),
    ("no_text_layer", _NO_TEXT_LAYER_RE),
    (
        "damaged_page",
        re.compile(r"<!-- extraction-warning: damaged content on page [0-9]+\b"),
    ),
    (
        "layout_fallback",
        re.compile(
            r"<!-- extraction-warning: layout analysis fell back on page [0-9]+\b"
        ),
    ),
    (
        "hidden_text",
        re.compile(
            r"<!-- extraction-warning: page [0-9]+ contains hidden, invisible, same-color, or covered text\b"
        ),
    ),
)


def summarize_page_warnings(
    pages: list[tuple[int, str]],
) -> tuple[list[int], dict[str, int]]:
    """Map per-page extraction markers to warned pages and per-type counts.

    A marker counts only when its prefix starts a complete
    ``<!-- ... -->`` comment that starts its own line. Page assembly escapes
    source text that spells such a line so quotes do not inflate the summary.

    Args:
        pages: List of (page_number, page_text) tuples for the extraction.

    Returns:
        Tuple of (pages_with_warnings, warning_counts): the sorted
        1-indexed pages whose text carries at least one marker from
            ``_WARNING_TYPE_MARKERS`` at the start of a complete comment, and a mapping
        of warning-type key to the number of pages carrying it.
    """
    warned: list[int] = []
    counts: dict[str, int] = {}
    for page_number, text in pages:
        comments = _MARKER_COMMENT_RE.findall(text)
        hits = sorted(
            {
                key
                for key, marker in _WARNING_TYPE_MARKERS
                if any(marker.match(comment) for comment in comments)
            }
        )
        if hits:
            warned.append(page_number)
            for key in hits:
                counts[key] = counts.get(key, 0) + 1
    return warned, counts


def failed_page_numbers(text: str) -> list[int]:
    """Return sorted hard-failure pages, including Markdown without page breaks."""
    failures: set[int] = set()
    for comment in _MARKER_COMMENT_RE.findall(text):
        match = re.match(
            r"<!-- extraction-warning: (?:embedded text extraction failed on page "
            r"|OCR could not load or render page |OCR timed out or failed on page )"
            r"([0-9]+);",
            comment,
        )
        if match is not None:
            failures.add(int(match[1]))
    return sorted(failures)


def _extraction_summary_body(
    pages_with_warnings: list[int], warning_counts: dict[str, int]
) -> str:
    """Return the machine-readable verdict body shared by both emissions.

    Args:
        pages_with_warnings: Sorted 1-indexed pages carrying warnings.
        warning_counts: Mapping of warning-type key to warned-page count.

    Returns:
        str: The ``pages_with_warnings=[...] warning_counts={...}`` body.
    """
    pages_part = "[" + ", ".join(str(p) for p in pages_with_warnings) + "]"
    counts_part = (
        "{"
        + ", ".join(f"{k}:{warning_counts[k]}" for k in sorted(warning_counts))
        + "}"
    )
    return f"pages_with_warnings={pages_part} warning_counts={counts_part}"


def format_extraction_summary(
    pages_with_warnings: list[int], warning_counts: dict[str, int]
) -> str:
    """Format the machine-readable extraction verdict as an HTML comment.

    Always formats the line; the caller decides whether to emit it (the
    extractor places it as line 1 of the Markdown only when ``include_summary``
    is set). The empty case is
    ``<!-- extraction-summary: pages_with_warnings=[] warning_counts={} -->``
    so opted-in callers branch on presence, not absence.

    Args:
        pages_with_warnings: Sorted 1-indexed pages carrying warnings.
        warning_counts: Mapping of warning-type key to warned-page count.

    Returns:
        str: The ``<!-- extraction-summary: ... -->`` comment line.
    """
    return f"<!-- extraction-summary: {_extraction_summary_body(pages_with_warnings, warning_counts)} -->"


_SUMMARY_LINE_PREFIX = "<!-- extraction-summary: "
_SUMMARY_MIRROR_PREFIX = "extraction-summary: "
_SUMMARY_BODY_RE = re.compile(
    r"pages_with_warnings=\[(?P<pages>[0-9]+(?:, [0-9]+)*)?\] "
    r"warning_counts=\{(?P<counts>[^\s:,\[\]{}]+:[0-9]+"
    r"(?:, [^\s:,\[\]{}]+:[0-9]+)*)?\}"
)


def parse_extraction_summary(line: str) -> tuple[list[int], dict[str, int]]:
    """Parse the machine-readable verdict written by ``format_extraction_summary``.

    Accepts the full ``<!-- extraction-summary: ... -->`` comment line, or the
    same line without its comment delimiters (the stderr mirror,
    ``extraction-summary: ...``). A trailing newline is ignored.

    Args:
        line: The summary line to parse.

    Returns:
        Tuple of (pages_with_warnings, warning_counts), equal to the arguments
        the line was formatted from.

    Raises:
        ValueError: If ``line`` is not exactly one well-formed summary line.
    """
    text = line.rstrip("\r\n")
    if text.startswith(_SUMMARY_LINE_PREFIX):
        if not text.endswith(" -->"):
            raise ValueError(f"Malformed extraction summary: {line!r}")
        body = text[len(_SUMMARY_LINE_PREFIX) : -len(" -->")]
    elif text.startswith(_SUMMARY_MIRROR_PREFIX):
        body = text[len(_SUMMARY_MIRROR_PREFIX) :]
    else:
        raise ValueError(f"Not an extraction summary line: {line!r}")
    match = _SUMMARY_BODY_RE.fullmatch(body)
    if match is None:
        raise ValueError(f"Malformed extraction summary: {line!r}")
    pages = [int(part) for part in (match["pages"] or "").split(", ") if part]
    counts: dict[str, int] = {}
    for part in (match["counts"] or "").split(", "):
        if part:
            key, _, value = part.partition(":")
            counts[key] = int(value)
    return pages, counts


def strip_extraction_summary(text: str) -> str:
    """Remove the leading summary comment line and its blank separator.

    Args:
        text: Markdown whose first line may be the summary comment.

    Returns:
        str: ``text`` without that line and the blank line after it; unchanged
        when it does not start with the summary comment.
    """
    if not text.startswith(_SUMMARY_LINE_PREFIX):
        return text
    return text.partition("\n\n")[2]


__all__ = [
    "CHART_GRID_TABLE_WARNING",
    "DAMAGED_PAGE_WARNING",
    "EMPTY_OCR_MARKER",
    "EMBEDDED_EXTRACTION_FAILED_WARNING",
    "HIDDEN_TEXT_WARNING",
    "LAYOUT_FALLBACK_WARNING",
    "LOW_CONFIDENCE_MARKER_PREFIX",
    "LOW_CONFIDENCE_MARKER_WITH_IMAGE_TEMPLATE",
    "LOW_CONFIDENCE_MARKER_WITHOUT_IMAGE_TEMPLATE",
    "NO_TEXT_LAYER_WARNING",
    "OCR_BACKEND_UNAVAILABLE_WARNING",
    "OCR_REPLACED_UNMAPPED_GLYPH_WARNING",
    "OCR_TIMEOUT_WARNING",
    "OCR_PAGE_RENDER_FAILED_WARNING",
    "TYPE3_FONT_WARNING",
    "TABLE_DETECTION_FAILED_WARNING",
    "UNALIGNED_TABLE_WARNING",
    "UNMAPPED_GLYPH_WARNING",
    "strip_extraction_summary",
    "format_extraction_summary",
    "failed_page_numbers",
    "is_no_text_layer_marker",
    "has_marker_line",
    "has_type3_font_warning",
    "has_unmapped_glyph_warning",
    "neutralize_marker_lookalikes",
    "neutralise_marker_lookalikes",
    "parse_extraction_summary",
    "sanitize_marker_text",
    "summarize_page_warnings",
]
