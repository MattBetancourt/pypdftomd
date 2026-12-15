"""Read-only PDF location probes: text search (``--find``) and outline (``--toc``)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pypdftomd.metadata import (
    format_page_ranges,
    get_pdf_metadata,
    require_unlocked_pdf,
    selected_page_numbers,
)
from pypdftomd.types import require_positive_int

if TYPE_CHECKING:
    from pathlib import Path

_WHITESPACE_RE = re.compile(r"\s+")
_MAX_SNIPPETS_PER_PAGE = 3
_STORE_SHRINK_INTERVAL = 50


def _normalize_text(text: str) -> str:
    """Collapse internal whitespace runs to single spaces and strip ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _extract_snippet(text: str, start: int, end: int, context_chars: int) -> str:
    """Return a bounded snippet around ``text[start:end]`` with ellipses if trimmed."""
    left = max(0, start - context_chars)
    if (
        left > 0
        and left < start
        and not text[left - 1].isspace()
        and not text[left].isspace()
    ):
        space_idx = left
        while space_idx < start and not text[space_idx].isspace():
            space_idx += 1
        if space_idx < start:
            left = space_idx

    right = min(len(text), end + context_chars)
    if (
        right < len(text)
        and right > end
        and not text[right - 1].isspace()
        and not text[right].isspace()
    ):
        space_idx = right
        while space_idx > end and not text[space_idx - 1].isspace():
            space_idx -= 1
        if space_idx > end:
            right = space_idx

    snippet = text[left:right].strip()
    if left > 0:
        snippet = f"…{snippet}"
    if right < len(text):
        snippet = f"{snippet}…"
    return snippet


def find_in_pdf(
    pdf_path: Path,
    query: str,
    *,
    pages: str | None = None,
    max_matches: int = 50,
    context_chars: int = 80,
) -> dict[str, Any]:
    """Search the PDF text layer case-insensitively and return page hits with snippets.

    Reports which searched pages have a text layer (``searchable_pages``) versus
    none (``non_searchable_pages``) in compressed range notation, so callers know
    whether a miss is conclusive or whether unsearchable pages need OCR.

    Args:
        pdf_path: Path to the PDF file to search.
        query: Non-empty search text (Unicode case-folded, whitespace-normalized).
        pages: Optional 1-indexed page selection (e.g. ``"1-5,10"``).
        max_matches: Positive cap on total snippets returned across the document.
        context_chars: Non-negative character context on each side of a match.

    Returns:
        JSON-serializable dictionary with ``query``, ``page_count``,
        ``searched_pages``, ``searchable_pages``, ``non_searchable_pages``,
        ``matched_pages``, ``total_matches``, ``truncated``, and ``matches``.

    Raises:
        ValueError: If ``query`` is empty/whitespace, ``max_matches`` is not
            positive, ``context_chars`` is negative, or ``pages`` is invalid.
        RuntimeError: If the PDF is password-protected or PyMuPDF is unavailable.
    """
    normalized_query = _normalize_text(query)
    if not normalized_query:
        msg = "--find query must not be empty."
        raise ValueError(msg)
    require_positive_int(max_matches, "max_matches")
    if (
        isinstance(context_chars, bool)
        or not isinstance(context_chars, int)
        or context_chars < 0
    ):
        msg = f"context_chars must be a non-negative integer, got {context_chars!r}."
        raise ValueError(msg)

    meta = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, meta)
    page_count = int(meta["page_count"])
    target_pages = (
        selected_page_numbers(page_count, pages)
        if pages is not None
        else list(range(1, page_count + 1))
    )

    try:
        import pymupdf as fitz
    except ImportError as exc:
        msg = "PyMuPDF (pymupdf) is required for --find text search."
        raise RuntimeError(msg) from exc

    needle = normalized_query.casefold()
    needle_len = len(needle)
    searchable: list[int] = []
    non_searchable: list[int] = []
    matches: list[dict[str, Any]] = []
    total_matches = 0
    emitted_snippets = 0
    truncated = False

    text_flags = fitz.TEXTFLAGS_SEARCH
    with fitz.open(str(pdf_path)) as doc:
        for idx_in_run, page_number in enumerate(target_pages, start=1):
            if idx_in_run % _STORE_SHRINK_INTERVAL == 0:
                fitz.TOOLS.store_shrink(100)
            page = doc[page_number - 1]
            raw_text = str(page.get_text("text", flags=text_flags))
            normalized = _normalize_text(raw_text)
            if not normalized:
                non_searchable.append(page_number)
                continue
            searchable.append(page_number)

            # Build a mapping from casefolded positions back to original indices
            # only when casefolding changes string length (e.g. "ß" -> "ss").
            folded = normalized.casefold()
            page_count_hits = 0
            page_snippets: list[str] = []
            pos = 0
            same_len = len(folded) == len(normalized)
            index_map: list[int] | None = None
            while True:
                idx = folded.find(needle, pos)
                if idx == -1:
                    break
                page_count_hits += 1
                total_matches += 1
                pos = idx + needle_len
                if (
                    len(page_snippets) < _MAX_SNIPPETS_PER_PAGE
                    and emitted_snippets < max_matches
                ):
                    if same_len:
                        orig_start = idx
                        orig_end = idx + needle_len
                    else:
                        if index_map is None:
                            index_map = []
                            for orig_idx, ch in enumerate(normalized):
                                index_map.extend([orig_idx] * len(ch.casefold()))
                        orig_start = index_map[idx]
                        orig_end = (
                            index_map[min(idx + needle_len - 1, len(index_map) - 1)] + 1
                        )
                    page_snippets.append(
                        _extract_snippet(
                            normalized, orig_start, orig_end, context_chars
                        )
                    )
                    emitted_snippets += 1
                else:
                    truncated = True

            if page_count_hits > 0:
                matches.append(
                    {
                        "page": page_number,
                        "count": page_count_hits,
                        "snippets": page_snippets,
                    }
                )

    return {
        "query": query,
        "page_count": page_count,
        "searched_pages": format_page_ranges(target_pages),
        "searchable_pages": format_page_ranges(searchable),
        "non_searchable_pages": format_page_ranges(non_searchable),
        "matched_pages": format_page_ranges(m["page"] for m in matches),
        "total_matches": total_matches,
        "truncated": truncated,
        "matches": matches,
    }


def get_pdf_toc(
    pdf_path: Path,
    *,
    pages: str | None = None,
) -> dict[str, Any]:
    """Return the PDF's embedded outline (bookmarks) with 1-indexed physical pages.

    Args:
        pdf_path: Path to the PDF file to inspect.
        pages: Optional 1-indexed page selection (e.g. ``"1-20"``) to filter
            outline entries to those targeting the selected pages.

    Returns:
        JSON-serializable dictionary with ``page_count``, ``has_outline``,
        ``entry_count``, and ``entries`` (each ``{"level", "title", "page"}``).
        Includes ``note`` when the PDF carries no embedded outline, and
        ``selected_pages`` when ``pages`` is supplied.

    Raises:
        ValueError: If ``pages`` is invalid or out of range.
        RuntimeError: If the PDF is password-protected or PyMuPDF is unavailable.
    """
    meta = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, meta)
    page_count = int(meta["page_count"])
    selected_set: set[int] | None = None
    target_pages: list[int] | None = None
    if pages is not None:
        target_pages = selected_page_numbers(page_count, pages)
        selected_set = set(target_pages)

    try:
        import pymupdf as fitz
    except ImportError as exc:
        msg = "PyMuPDF (pymupdf) is required for --toc outline extraction."
        raise RuntimeError(msg) from exc

    with fitz.open(str(pdf_path)) as doc:
        raw_toc = doc.get_toc(simple=True)

    entries: list[dict[str, Any]] = []
    for item in raw_toc:
        if len(item) < 3:
            continue
        level = int(item[0])
        title = _normalize_text(str(item[1]))
        raw_page = item[2]
        page_num: int | None = (
            int(raw_page)
            if isinstance(raw_page, int) and 1 <= raw_page <= page_count
            else None
        )
        if selected_set is not None and page_num not in selected_set:
            continue
        entries.append({"level": level, "title": title, "page": page_num})

    result: dict[str, Any] = {
        "page_count": page_count,
        "has_outline": bool(raw_toc),
        "entry_count": len(entries),
        "entries": entries,
    }
    if target_pages is not None:
        result["selected_pages"] = format_page_ranges(target_pages)
    if not raw_toc:
        result["note"] = "No embedded outline (bookmarks) found in PDF."
    return result
