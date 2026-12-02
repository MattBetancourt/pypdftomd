"""Text-line glyph tables: the TeXCMMathsSymbols remap and sub/superscript maps."""

from __future__ import annotations

# Some TeX producers create a malformed ``TeXCMMathsSymbols`` subset of
# Computer Modern math symbols. Readers expose its glyphs as these Latin-1
# characters rather than their intended ASCII operators. Copied whole from
# pdf-inspector's ``remap_texcm_math_symbols``; applied by
# ``text_lines.decode_glyph_text``.
TEX_CM_MATH_SYMBOLS_BUG_MAP: dict[str, str] = {
    "¼": "=",
    "½": "-",
    "þ": "+",
    "ð": "(",
    "Þ": ")",
}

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


__all__ = [
    "TEX_CM_MATH_SYMBOLS_BUG_MAP",
    "SUBSCRIPT_MAP",
    "SUPERSCRIPT_MAP",
    "to_subscript",
    "to_superscript",
]
