"""Text-line glyph tables: the TeX CM font remaps and sub/superscript maps."""

from __future__ import annotations

import re
import unicodedata
from typing import Final

# Some TeX producers create a malformed ``TeXCMMathsSymbols`` subset of
# Computer Modern math symbols. Readers expose its glyphs as these Latin-1
# characters rather than their intended ASCII operators. The ``½`` slot draws a
# left bracket on pages from two independent producers, so it maps to ``[``.
# The same subset also names glyphs after their TeX slot, so ``!`` draws the
# right arrow (slot 0x21), ``2`` the element sign (0x32) and ``j`` the vertical
# bar (0x6A) of the TeX math symbol layout; applied by
# ``text_lines.decode_glyph_text``.
TEX_CM_MATH_SYMBOLS_BUG_MAP: dict[str, str] = {
    "¼": "=",
    "½": "[",
    "þ": "+",
    "ð": "(",
    "Þ": ")",
    "!": "→",
    "2": "∈",
    "j": "|",
}

# The ``TeXCMMathsItalic`` subset names its punctuation after the TeX math
# italic slots, so ``:`` draws a period (slot 0x3A), ``;`` a comma (0x3B) and
# ``=`` a slash (0x3D). Its Latin-1 characters are not remapped.
TEX_CM_MATH_ITALIC_BUG_MAP: dict[str, str] = {
    ":": ".",
    ";": ",",
    "=": "/",
}

# Remap tables by normalized BaseFont (subset prefix removed, underscores
# removed, lowercase). Only these two spellings are repaired.
TEX_CM_BUG_MAPS: dict[str, dict[str, str]] = {
    "texcmmathssymbols": TEX_CM_MATH_SYMBOLS_BUG_MAP,
    "texcmmathsitalic": TEX_CM_MATH_ITALIC_BUG_MAP,
}

# Unmapped slot glyph names emitted as U+FFFD or C1 controls by the malformed
# ``TeXCMMathsSymbols`` subset (TeX OMS slots 0x00 minus, 0x06 plusminus,
# 0x11 equivalence, 0x14 lessequal, 0x15 greaterequal, plus slot C138 right
# bracket). Keyed by normalized BaseFont so correctly named TeX fonts stay
# untouched.
TEX_CM_MATH_SYMBOLS_SLOT_GLYPHS: dict[str, str] = {
    "C0": "−",
    "C6": "±",
    "C17": "≡",
    "C20": "≤",
    "C21": "≥",
    "C138": "]",
}

TEX_CM_SLOT_GLYPH_MAPS: dict[str, dict[str, str]] = {
    "texcmmathssymbols": TEX_CM_MATH_SYMBOLS_SLOT_GLYPHS,
}


def normalize_tex_cm_font_name(font: str) -> str:
    """Normalize a PDF BaseFont for exact TeX CM subset table lookup."""
    return font.rsplit("+", 1)[-1].replace("_", "").lower()


SUBSCRIPT_MAP: dict[str, str] = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "x": "ₓ",
    "β": "ᵦ",
    "γ": "ᵧ",
    "ρ": "ᵨ",
    "ϕ": "ᵩ",
    "χ": "ᵪ",
}

SUPERSCRIPT_MAP: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "a": "ᵃ",
    "b": "ᵇ",
    "c": "ᶜ",
    "d": "ᵈ",
    "e": "ᵉ",
    "f": "ᶠ",
    "g": "ᵍ",
    "h": "ʰ",
    "i": "ⁱ",
    "j": "ʲ",
    "k": "ᵏ",
    "l": "ˡ",
    "m": "ᵐ",
    "n": "ⁿ",
    "o": "ᵒ",
    "p": "ᵖ",
    "r": "ʳ",
    "s": "ˢ",
    "t": "ᵗ",
    "u": "ᵘ",
    "v": "ᵛ",
    "w": "ʷ",
    "x": "ˣ",
    "y": "ʸ",
    "z": "ᶻ",
    "A": "ᴬ",
    "B": "ᴮ",
    "D": "ᴰ",
    "E": "ᴱ",
    "G": "ᴳ",
    "H": "ᴴ",
    "I": "ᴵ",
    "J": "ᴶ",
    "K": "ᴷ",
    "L": "ᴸ",
    "M": "ᴹ",
    "N": "ᴺ",
    "O": "ᴼ",
    "P": "ᴾ",
    "R": "ᴿ",
    "T": "ᵀ",
    "U": "ᵁ",
    "V": "ⱽ",
    "W": "ᵂ",
    "α": "ᵅ",
    "β": "ᵝ",
    "γ": "ᵞ",
    "δ": "ᵟ",
    "ϵ": "ᵋ",
    "θ": "ᶿ",
    "ι": "ᶥ",
    "ϕ": "ᶲ",
    "χ": "ᵡ",
    "⊥": "⊥",
}


def to_subscript(text: str) -> str:
    """Convert characters in a string to their Unicode subscript equivalents.

    Args:
        text: String containing alphanumeric characters, signs, or Greek letters to convert.

    Returns:
        String containing Unicode subscript equivalents (e.g. 'x₁', 'H₂O')
        with unmapped characters preserved as-is.
    """
    return "".join(SUBSCRIPT_MAP.get(c, c) for c in text)


def to_superscript(text: str) -> str:
    """Convert characters in a string to their Unicode superscript equivalents.

    Args:
        text: String containing alphanumeric characters, signs, or Greek letters to convert.

    Returns:
        String containing Unicode superscript equivalents (e.g. 'x²', 'e⁻ˣ')
        with unmapped characters preserved as-is.
    """
    return "".join(SUPERSCRIPT_MAP.get(c, c) for c in text)


# A raised or lowered run that holds a letter prints as ``<sup>`` or ``<sub>``
# markup; a run of digits and signs prints in Unicode. Between page reading and
# the final text the markup is carried by four noncharacters, which no escaping,
# classification or length rule reads as page content: a drawn ``<sub>`` stays
# page text that table and link escaping can still neutralize. Only the page
# renderer turns them into tags, and table values strip them. A fifth
# noncharacter, ``RUN_BREAK``, only keeps two runs apart (see
# :func:`wrapped_line_space`) and prints as nothing.
SUB_OPEN: Final = "\U0001fffe"
SUB_CLOSE: Final = "\U0001ffff"
SUP_OPEN: Final = "\U0002fffe"
SUP_CLOSE: Final = "\U0002ffff"
RUN_BREAK: Final = "\U0003fffe"
_MARKERS_SET: Final = frozenset({SUB_OPEN, SUB_CLOSE, SUP_OPEN, SUP_CLOSE, RUN_BREAK})
_MARKER_RE: Final = re.compile("[\U0001fffe\U0001ffff\U0002fffe\U0002ffff\U0003fffe]")
_TAGS: Final[dict[str, str]] = {
    SUB_OPEN: "<sub>",
    SUB_CLOSE: "</sub>",
    SUP_OPEN: "<sup>",
    SUP_CLOSE: "</sup>",
}
_MARKS: Final = frozenset({"Mn", "Mc", "Me"})
_ADJACENT_RUNS_RE: Final = re.compile(
    f"{SUB_CLOSE}( +){SUB_OPEN}|{SUP_CLOSE}( +){SUP_OPEN}"
)


def has_script_letter(text: str) -> bool:
    """Whether a raised or lowered run holds a letter, so it prints as a tag.

    A run of digits, signs and other marks keeps its Unicode superscript or
    subscript form. A modifier letter (category ``Lm``, such as a caron or a
    spacing accent) is a mark, not a letter of the run.
    """
    return any(char.isalpha() and unicodedata.category(char) != "Lm" for char in text)


#: Punctuation that ends a script run without being part of it.
TRAILING_PUNCTUATION: Final = ".,;:"


def mark_script(text: str, script: str) -> str:
    """Wrap a ``"super"`` or ``"sub"`` run in script markers.

    Whitespace and sentence punctuation that end the run stay outside the
    markers, so ``n,`` raised beside a word reads ``<sup>n</sup>,``.
    """
    body = text.rstrip().rstrip(TRAILING_PUNCTUATION).rstrip()
    if not body:
        return text
    opener, closer = (
        (SUP_OPEN, SUP_CLOSE) if script == "super" else (SUB_OPEN, SUB_CLOSE)
    )
    return f"{opener}{body}{closer}{text[len(body) :]}"


def strip_script_markup(text: str) -> str:
    """Remove the script markers, leaving the run's letters as plain text."""
    return text if text.isascii() else _MARKER_RE.sub("", text)


def visible_length(text: str) -> int:
    """The length of ``text`` without the script markers."""
    return len(text) if text.isascii() else len(_MARKER_RE.sub("", text))


def last_visible_index(text: str) -> int:
    """The index of the last character that is not a script marker, or -1.

    A hyphen that ends a line can be followed by the marker that closes its
    run; the hyphen is the character before it.
    """
    index = len(text) - 1
    if text.isascii():
        return index
    while index >= 0 and text[index] in _MARKERS_SET:
        index -= 1
    return index


def replace_last_visible(text: str, replacement: str) -> str:
    """Replace the last character that is not a script marker, keeping the markers."""
    index = last_visible_index(text)
    if index < 0:
        return text
    return f"{text[:index]}{replacement}{text[index + 1 :]}"


def wrapped_line_break(head: str, tail: str) -> str:
    """Return the run-break marker when same-kind script runs meet across lines."""
    if head.endswith(SUB_CLOSE) and tail.startswith(SUB_OPEN):
        return RUN_BREAK
    if head.endswith(SUP_CLOSE) and tail.startswith(SUP_OPEN):
        return RUN_BREAK
    return ""


def wrapped_line_space(head: str, tail: str) -> str:
    """The space that joins two wrapped lines of one paragraph.

    A run that ends one line and a run of the same kind that opens the next are
    two runs, so a break marker keeps the renderer from sharing one tag pair
    between them as it does for runs on one line.
    """
    return wrapped_line_break(head, tail) + " "


def reopen_script_run(text: str, open_marker: str) -> tuple[str, str]:
    """Close and reopen a script run at the edges of ``text``.

    ``open_marker`` is the opening marker of a run still open when ``text``
    starts, or empty. The result keeps every tag of ``text`` inside it: a run
    open at its start is reopened there and a run still open at its end is
    closed there. Also returned is the marker of the run still open after
    ``text``, to carry into the next piece (a link label and the text between
    two labels are such pieces).
    """
    if not open_marker and text.isascii():
        return text, ""
    if not text.strip():
        return text, open_marker
    prefix = ""
    if open_marker and not text.startswith(_closer(open_marker)):
        prefix = open_marker
    for match in _MARKER_RE.finditer(text):
        marker = match.group()
        if marker in (SUB_OPEN, SUP_OPEN):
            open_marker = marker
        elif open_marker and _closer(open_marker) == marker:
            open_marker = ""
    suffix = _closer(open_marker) if open_marker else ""
    return f"{prefix}{text}{suffix}", open_marker


def render_script_markup(text: str) -> str:
    """Write the script markers as ``<sub>`` and ``<sup>`` tags.

    Two runs of one kind that only spaces separate (a lowered ``i + 1``) share
    one tag pair. A tag never crosses a line end, an unmatched closing marker
    is dropped, a run still open at a line end is closed there and a run that
    holds nothing prints no tag.
    """
    if text.isascii():
        return text
    text = _ADJACENT_RUNS_RE.sub(lambda match: match.group(1) or match.group(2), text)
    lines: list[str] = []
    for line in text.split("\n"):
        pieces: list[str] = []
        open_marker = ""
        opened_at = 0
        last = 0
        for match in _MARKER_RE.finditer(line):
            pieces.append(line[last : match.start()])
            last = match.end()
            marker = match.group()
            if marker in (SUB_OPEN, SUP_OPEN):
                if open_marker == marker:
                    continue
                if open_marker:
                    _close_run(pieces, opened_at, open_marker)
                pieces.append(_TAGS[marker])
                open_marker = marker
                opened_at = len(pieces)
            elif open_marker and _closer(open_marker) == marker:
                # A combining mark belongs to the character it follows, not to
                # the tag's closing bracket.
                end = last
                while end < len(line) and unicodedata.category(line[end]) in _MARKS:
                    end += 1
                pieces.append(line[last:end])
                last = end
                _close_run(pieces, opened_at, open_marker)
                open_marker = ""
        pieces.append(line[last:])
        if open_marker:
            _close_run(pieces, opened_at, open_marker)
        lines.append("".join(pieces))
    return "\n".join(lines)


def _close_run(pieces: list[str], opened_at: int, opener: str) -> None:
    """Write the closing tag of the run opened before ``pieces[opened_at]``.

    A run that holds nothing prints no tag, so its opening tag is removed.
    """
    if any(pieces[opened_at:]):
        pieces.append(_TAGS[_closer(opener)])
    else:
        del pieces[opened_at - 1 :]


def _closer(opener: str) -> str:
    """The marker that closes ``opener``."""
    return SUB_CLOSE if opener == SUB_OPEN else SUP_CLOSE


# Adobe Corporate Use Subarea scalars for the extensible math pieces of CMEX-style
# fonts (Adobe Glyph List names ``radicalex`` ... ``bracerightbt``), and their
# Unicode 3.2 / 4.0 math-piece equivalents. TeX producers write them into
# ``/ToUnicode`` and readers fall back to them from the glyph names, so the page
# otherwise carries raw private-use scalars. ``U+F8E8..U+F8EA`` (sans legal marks)
# and ``U+F8FF`` (the Apple logo) sit inside or beside this block and are not math
# pieces, so they are left out. The targets are not a constant offset from the
# sources: the Adobe block orders each fence by family while Unicode orders it by
# piece.
_ADOBE_MATH_PIECES: Final[dict[int, int]] = {
    0xF8E5: 0x203E,  # radicalex -> OVERLINE
    0xF8E6: 0x23D0,  # arrowvertex -> VERTICAL LINE EXTENSION
    0xF8E7: 0x23AF,  # arrowhorizex -> HORIZONTAL LINE EXTENSION
    0xF8EB: 0x239B,  # parenlefttp
    0xF8EC: 0x239C,  # parenleftex
    0xF8ED: 0x239D,  # parenleftbt
    0xF8EE: 0x23A1,  # bracketlefttp
    0xF8EF: 0x23A2,  # bracketleftex
    0xF8F0: 0x23A3,  # bracketleftbt
    0xF8F1: 0x23A7,  # bracelefttp
    0xF8F2: 0x23A8,  # braceleftmid
    0xF8F3: 0x23A9,  # braceleftbt
    0xF8F4: 0x23AA,  # braceex
    0xF8F5: 0x23AE,  # integralex
    0xF8F6: 0x239E,  # parenrighttp
    0xF8F7: 0x239F,  # parenrightex
    0xF8F8: 0x23A0,  # parenrightbt
    0xF8F9: 0x23A4,  # bracketrighttp
    0xF8FA: 0x23A5,  # bracketrightex
    0xF8FB: 0x23A6,  # bracketrightbt
    0xF8FC: 0x23AB,  # bracerighttp
    0xF8FD: 0x23AC,  # bracerightmid
    0xF8FE: 0x23AD,  # bracerightbt
}
_ADOBE_MATH_PIECES_TABLE: Final = str.maketrans(_ADOBE_MATH_PIECES)
_ADOBE_MATH_PIECES_FIRST: Final = chr(min(_ADOBE_MATH_PIECES))


def normalize_adobe_math_pieces(text: str) -> str:
    """Replace Adobe private-use extensible math pieces with Unicode math pieces.

    Each of the 23 scalars ``U+F8E5..U+F8E7`` and ``U+F8EB..U+F8FE`` maps to one
    scalar, so ``len(text)`` and every per-character index are unchanged. All other
    scalars, including ``U+F8E8..U+F8EA`` and ``U+F8FF``, are returned unchanged.

    Args:
        text: Text read from a PDF page.

    Returns:
        The text with the 23 Adobe math-piece scalars replaced; the same object
        when no scalar can be one of them.
    """
    if text.isascii() or max(text) < _ADOBE_MATH_PIECES_FIRST:
        return text
    return text.translate(_ADOBE_MATH_PIECES_TABLE)


__all__ = [
    "SUB_CLOSE",
    "SUB_OPEN",
    "SUP_CLOSE",
    "SUP_OPEN",
    "RUN_BREAK",
    "TEX_CM_BUG_MAPS",
    "TRAILING_PUNCTUATION",
    "TEX_CM_MATH_ITALIC_BUG_MAP",
    "TEX_CM_MATH_SYMBOLS_BUG_MAP",
    "TEX_CM_MATH_SYMBOLS_SLOT_GLYPHS",
    "TEX_CM_SLOT_GLYPH_MAPS",
    "SUBSCRIPT_MAP",
    "SUPERSCRIPT_MAP",
    "has_script_letter",
    "last_visible_index",
    "mark_script",
    "normalize_adobe_math_pieces",
    "normalize_tex_cm_font_name",
    "render_script_markup",
    "reopen_script_run",
    "replace_last_visible",
    "strip_script_markup",
    "to_subscript",
    "to_superscript",
    "visible_length",
    "wrapped_line_break",
    "wrapped_line_space",
]
