# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# markdown_layout/tables.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Row continuation: the text-continuation predicates and the continuation merge."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.page_model import Word

_DASHES: Final = frozenset("-—–")
ASCII_DIGITS: Final = frozenset("0123456789")


def is_value_like(text: str) -> bool:
    """Whether a cell reads as a measurement value, which never soft-wraps.

    Matches a dash placeholder, a cell holding ``$``, ``%``, or ``±``, or
    a digit-separator-digit sequence (``.`` or ``,``). A bare integer such as
    a year is not treated as a measurement value.
    """
    t = text.strip()
    if not t:
        return False
    if all(ch in _DASHES for ch in t):
        return True
    if any(ch in t for ch in "$%±"):
        return True
    return any(
        a in ASCII_DIGITS and b in ".," and c in ASCII_DIGITS
        for a, b, c in zip(t, t[1:], t[2:], strict=False)
    )


_COMPLETERS: Final = (".", "!", "?")


def soft_wrap(above_text: str, text: str) -> bool:
    """Whether an extended cell reads as the tail of the cell above it.

    The only rejected shape is a capitalised fresh sentence after a cell
    that already closed with terminal punctuation. A cell with no letter
    never starts a sentence.
    """
    first = next((ch for ch in text.lstrip() if ch.isalpha()), "")
    starts_sentence = first.isupper()
    closed = above_text.rstrip().endswith(_COMPLETERS)
    return not (starts_sentence and closed)


def _starts_upper_alpha(text: str) -> bool:
    return next((ch for ch in text if ch.isalpha()), "").isupper()


def _starts_numbered_label(text: str) -> bool:
    """Return whether ``text`` starts with 1-3 digits then ``.``, ``)``, ``-``, or ``:``."""
    trimmed = text.lstrip()
    digits = len(trimmed) - len(trimmed.lstrip("0123456789"))
    return 0 < digits <= 3 and trimmed[digits : digits + 1] in (".", ")", "-", ":")


def _starts_hierarchical_number(text: str) -> bool:
    """Return whether ``text`` starts with a 2-4 level dotted number like ``2.1``."""
    tokens = text.split()
    levels = (tokens[0] if tokens else "").rstrip(".):-").split(".")
    return 2 <= len(levels) <= 4 and all(
        0 < len(level) <= 3 and all(ch in "0123456789" for ch in level)
        for level in levels
    )


def _compact_entry_label(text: str) -> bool:
    """Return whether ``text`` is a short title-like label.

    Requires 3 to 80 UTF-8 bytes, a leading capital or numbered label, no
    trailing ``.``, ``,``, ``;``, or ``:``, and one to six lettered words.
    """
    trimmed = text.strip()
    if not 3 <= len(trimmed.encode()) <= 80:
        return False
    if not (_starts_upper_alpha(trimmed) or _starts_numbered_label(trimmed)):
        return False
    if trimmed.endswith((".", ",", ";", ":")):
        return False
    words = sum(1 for word in trimmed.split() if any(ch.isalpha() for ch in word))
    return 1 <= words <= 6


def _hierarchical_subrow(texts: Sequence[str]) -> bool:
    """Whether a blank-label row starts a sub-entry under a row-spanned label.

    Column 0 is blank and column 1 holds a compact title-like label. Either a
    two-column row's label is hierarchically numbered, or a wider row fills at
    least two later columns and a cell after the label starts with a capital.
    """
    if texts[0] or len(texts) < 2 or not texts[1]:
        return False
    if not _compact_entry_label(texts[1]):
        return False
    if len(texts) == 2:
        return _starts_hierarchical_number(texts[1])
    later = [text for text in texts[1:] if text]
    return len(later) >= 2 and any(
        _starts_upper_alpha(text) for text in texts[2:] if text
    )


def bare_integer_under_no_letters(text: str, above_text: str) -> bool:
    """Whether a bare integer sits under a cell with no letters.

    Such a cell is a sparse numeric column, not a soft wrap. A bare integer may
    still continue a lettered cell, such as a year following a month and day.
    """
    return set(text.strip()) <= ASCII_DIGITS and not any(
        ch.isalpha() for ch in above_text
    )


def _continues(above: Sequence[Sequence[Word]], row: Sequence[Sequence[Word]]) -> bool:
    """Text-level continuation test between finished grid rows.

    True when the row is at least two cells wide, its first cell is blank
    while its predecessor's is filled, its filled columns are a subset of the
    predecessor's, it has no value-like cell, at least one extended cell
    soft-wraps, and it is not a hierarchical sub-entry under a row-spanned
    label.
    """
    if len(row) < 2 or row[0] or not above[0]:
        return False
    above_filled = {i for i, cell in enumerate(above) if cell}
    row_filled = {i for i, cell in enumerate(row) if cell}
    if not row_filled or not row_filled <= above_filled:
        return False
    texts = [" ".join(w.text for w in cell) for cell in row]
    # Preserve sparse numeric rows while allowing a bare integer to continue
    # a lettered cell, such as a year following a month and day.
    if any(
        is_value_like(texts[i])
        or bare_integer_under_no_letters(texts[i], " ".join(w.text for w in above[i]))
        for i in row_filled
    ):
        return False
    if _hierarchical_subrow(texts):
        return False
    return any(
        soft_wrap(" ".join(w.text for w in above[i]), texts[i]) for i in row_filled
    )


def merge_continuations(
    rows: list[list[tuple[Word, ...]]],
    *,
    header_rule_below: bool = False,
) -> tuple[list[list[tuple[Word, ...]]], list[list[int]]]:
    """Fold continuation rows into their predecessor, after the grid exists.

    Turns itself off when the first column is filled in fewer than half the
    rows. Runs in a single forward pass and returns the merged rows plus, per
    merged row, its source row indices.

    When ``header_rule_below`` is true, row 1 starts its own drawn band below
    row 0 and never folds into the header; rows 2 and later fold as usual.
    """
    groups = [[i] for i in range(len(rows))]
    if len(rows) < 2:
        return rows, groups
    if sum(1 for row in rows if row[0]) * 2 < len(rows):
        return rows, groups
    merged = [rows[0]]
    kept: list[list[int]] = [[0]]
    for index, row in enumerate(rows[1:], start=1):
        if not (header_rule_below and index == 1) and _continues(merged[-1], row):
            merged[-1] = [
                above_cell + cell
                for above_cell, cell in zip(merged[-1], row, strict=True)
            ]
            kept[-1].append(index)
        else:
            merged.append(row)
            kept.append([index])
    return merged, kept
