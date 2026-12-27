"""Heading veto: reject candidate heading text that reads as prose or structure."""

from __future__ import annotations

import re

from pypdftomd.glyphs import visible_length

_CAPTION_PATTERN = re.compile(
    r"^(?i:Figure|Fig\.|Table)\s+(?:\d+|(?:[IVXLCDM]+|[A-Z]\.\d+)(?=$|[\s:.\-–—]))"
)
# A section marker must carry a title; bare enumerations and bullets are
# vetoed here, while neighboring entries distinguish titles from lists.
_LIST_ITEM_PATTERN = re.compile(
    r"^(?:[•\-\*+](?:\s+|$)|(?:\d+|[A-Z]|[IVXLCDM]+)[.)]\s*$)"
)
_SECTION_START_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?|[A-Z](?:\.\d+)*[.)]?|[IVXLCDM]+[.)]?)"
    r"\s+(?=[A-Z][a-zA-Z])"
)
_MATH_FRAGMENT_PATTERN = re.compile(r"[=<>≤≥∑∏∫±×]|\$|\\[a-zA-Z]+")
# Short capitalised headings may end in '.' (title-cased display headings
# such as "Humanity's Home Base.") or ':' (labels such as "Changing objectives:")
# once typography has made them heading candidates. Longer runs are
# sentences or run-in lead-ins; ';' always marks a clause.
_PERIOD_HEADING_MAX_WORDS = 8
_COLON_HEADING_MAX_WORDS = 6


def _is_all_caps_title(text: str) -> bool:
    """Return True when text is an ALL-CAPS title (e.g. 'CHAPTER 1.').

    Requires at least one cased character and no lowercase cased
    characters. Used as a text-shape proxy for gate-passing lines in
    the terminal-punctuation veto exemption.
    """
    cased = [c for c in text if c.isupper() or c.islower()]
    return bool(cased) and text == text.upper()


def _is_title_cased(words: list[str]) -> bool:
    """Return True when most words of four or more letters are capitalised.

    Short function words ('and', 'to', 'of') are ignored; style guides
    disagree on longer prepositions ('from', 'with'), so a majority rather
    than every word is required.
    """
    content = [w for w in words if sum(c.isalpha() for c in w) >= 4]
    capitalised = sum(
        next((c for c in w if c.isalpha()), "").isupper() for w in content
    )
    return 2 * capitalised > len(content) if content else True


def _is_lowercase_fragment(stripped: str, words: list[str]) -> bool:
    """Return True for a lowercase-initial fragment of two words or fewer.

    A lowercase-initial line of two words or fewer is a mid-sentence
    fragment regardless of punctuation, and is rejected even on the
    size-promoted heading path.
    """
    if len(words) > 2:
        return False
    return next((c for c in stripped if c.isalpha()), "A").islower()


def _is_punctuated_label(stripped: str, words: list[str]) -> bool:
    """Return True for a short capitalised heading ending in '.' or ':'.

    Display headings end in a period but are title-cased ("Humanity's Home
    Base."); a sentence-case line ending in a period is a sentence. Labels
    end in a colon ("Changing objectives:"). Lowercase fragments, longer
    sentences, run-in lead-ins and ';' clauses do not qualify.
    """
    first_alpha = next((c for c in stripped if c.isalpha()), "")
    if not first_alpha.isupper():
        return False
    if stripped.endswith("."):
        return len(words) <= _PERIOD_HEADING_MAX_WORDS and _is_title_cased(words)
    if stripped.endswith(":"):
        return len(words) <= _COLON_HEADING_MAX_WORDS
    return False


def is_diagram_caption(text: str) -> bool:
    """Return True when trimmed text starts with the exact ``Diagram `` prefix."""
    return text.strip().startswith("Diagram ")


def _is_toc_entry(stripped: str) -> bool:
    """Check the end of a stripped line for a contents leader and optional folio."""
    # Work backwards so each run of decimal digits or whitespace is read once.
    folio_start = len(stripped)
    while folio_start and stripped[folio_start - 1].isdecimal():
        folio_start -= 1
    has_folio = folio_start < len(stripped)

    leader_end = folio_start
    while leader_end and stripped[leader_end - 1].isspace():
        leader_end -= 1
    if has_folio and (
        folio_start - leader_end >= 3 or stripped.endswith("..", 0, leader_end)
    ):
        return True

    # Three dots suffice with a folio. Without one, both gaps need whitespace
    # so an ordinary ellipsis stays eligible as a heading.
    if not stripped.endswith(".", 0, leader_end):
        return False
    for _ in range(2):
        gap_end = leader_end - 1
        leader_end = gap_end
        while leader_end and stripped[leader_end - 1].isspace():
            leader_end -= 1
        if not has_folio and leader_end == gap_end:
            return False
        if not stripped.endswith(".", 0, leader_end):
            return False
    return True


def is_vetoed_heading(
    text: str,
    *,
    typography_gated: bool = False,
    size_promoted: bool = False,
) -> bool:
    """Apply the veto and exclusion battery to candidate headings (Stage 4).

    Strictly vetoes a candidate heading line and forces it to prose if:
    - List items or bullet points ('•', '-', '*', '1.').
    - Table of Contents entries (dot leaders or trailing page number folios).
    - Figure / Table captions (regex: ^(Figure|Fig\\.|Table)\\s+\\d+).
    - Exact case-sensitive ``Diagram `` captions, with or without a reference.
    - Table rows or code blocks.
    - Lines ending with terminal punctuation ('.', ':', ';').
    - Lines with length > 15 words or > 120 characters.

    Text alone cannot tell a short punctuated heading from a sentence, so
    the punctuation veto always applies to bare text. Callers set
    ``typography_gated`` only where a heading still requires a tier match
    and the body-tier gate; short capitalised '.'/':' headings are then
    exempt (see ``_is_punctuated_label``). Callers set ``size_promoted``
    when the line already holds a heading size tier (at least 1.2 x body):
    a terminal '.' or ':' no longer vetoes it, while the lowercase-fragment
    guard still rejects a
    lowercase-initial line of two words or fewer, whatever its punctuation.
    Every other veto (math, length, caption, list, table, TOC) and the ';'
    veto still apply.

    Args:
        text: Candidate heading text string.
        typography_gated: True when the caller emits a heading only after
            typographic evidence (heading tier and body-tier gate) passes.
        size_promoted: True when the line holds a size-promoted heading
            tier; skips the terminal '.' / ':' veto and enforces
            lowercase-fragment rejection.

    Returns:
        bool: True if line is vetoed (forced to prose); False otherwise.
    """
    stripped = text.strip()
    if not stripped:
        return True

    if is_structural_line(stripped):
        return True

    # 1. Length veto: > 15 words or > 120 characters
    words = stripped.split()
    if len(words) > 15 or visible_length(stripped) > 120:
        return True

    # 2. Terminal punctuation veto: ends with '.', ':', ';'
    # Exempt gate-passing shapes: numbered section titles ('1. Intro.')
    # and ALL-CAPS titles ('CHAPTER 1.'). Other vetoes (length,
    # caption, list, TOC) still apply — e.g. bare '1.' stays vetoed
    # via the list pattern below. Typography-gated callers also exempt
    # short capitalised '.'/':' headings.
    if size_promoted and _is_lowercase_fragment(stripped, words):
        return True
    if stripped.endswith((".", ":", ";")):
        if not (
            (size_promoted and stripped.endswith((".", ":")))
            or _SECTION_START_RE.match(stripped)
            or _is_all_caps_title(stripped)
            or (typography_gated and _is_punctuated_label(stripped, words))
        ):
            return True

    return False


def is_structural_line(text: str) -> bool:
    """Whether text reads as structure rather than a heading, whatever its typography.

    These are the structural vetoes of ``is_vetoed_heading``: math, a
    Figure/Table/Diagram caption, a list item or bullet, a table row or code
    fence, and a Table of Contents entry. Unlike the length, terminal
    punctuation and lowercase-fragment vetoes, none depends on whether the
    line stands alone, so they also hold for a line that would continue a
    heading.

    Args:
        text: Candidate line text.

    Returns:
        bool: True if the line is structural; False otherwise.
    """
    stripped = text.strip()
    if _MATH_FRAGMENT_PATTERN.search(stripped):
        return True

    # Figure / Table captions veto: regex ^(Figure|Fig\.|Table)\s+\d+
    # ``Diagram `` is an unconditional case-sensitive caption prefix.
    if _CAPTION_PATTERN.match(stripped) or is_diagram_caption(stripped):
        return True

    # List items or bullet points ('•', '-', '*', '1.')
    if _LIST_ITEM_PATTERN.match(stripped):
        return True

    # Table rows or code blocks
    if stripped.startswith("|") or stripped.count("|") >= 2:
        return True
    if stripped.startswith("```") or stripped.endswith("```"):
        return True

    return _is_toc_entry(stripped)


__all__ = ["is_diagram_caption", "is_structural_line", "is_vetoed_heading"]
