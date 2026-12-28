"""Rendered-glyph evidence: corroborated math letter styles and unresolved glyphs.

MuPDF's text device reports, for each glyph it draws, the actual font, input
code, glyph ID and decoded Unicode; structured text keeps only the Unicode.
This adapter copies that evidence into Python values for page decisions:

- CMSY/MSBM letters keep their script/double-struck style only when the
  embedded program's name, the glyph name and a null ToUnicode corroborate it.
- CMMI oldstyle figures (AGL U+F730..U+F739) read as ASCII digits only when
  both the PDF font name and the embedded program's own name are CMMI, the
  drawn glyph's name is an oldstyle figure, the font's ToUnicode has no entry
  for the code, and no ActualText or ToUnicode continuation on the page emits
  the same value (their characters can share the glyph's origin).
- Windows symbol-font producers write the private-use value U+F000 + code into
  /ToUnicode. Such a value reads as the Adobe Glyph List text of the Symbol
  glyph at that code (PDF 32000-1 Annex D.5) only when the resource is a Symbol
  family font (the unembedded standard 14 Type1 /Symbol, unembedded SymbolMT,
  StandardSymL or AdobeSymbol, or an embedded SymbolMT TrueType program whose
  own name and platform 3 / encoding 0 cmap corroborate it) under its built-in
  encoding, its ToUnicode entry for the code is exactly U+F000 + code, the AGL
  text is not itself private use, and the same ActualText and continuation
  value guard as the oldstyle figures passes.
- A glyph is unresolved when its decoded value is not text: a control, a
  surrogate, or a U+FFFD that its font does not author. Authoring takes both
  a ToUnicode entry of exactly U+FFFD and a glyph name that resolves to U+FFFD
  under the Adobe Glyph List rules. Other U+FFFD values remain unresolved
  unless their glyph identity supports recovery.
- Unresolved single glyphs can recover their actual glyph name's AGL text,
  when every associated resource agrees that no usable mapping contradicts it.

Glyphs inside /ActualText marked content take no part in these decisions: the
author's replacement text (MuPDF drops the glyphs when it is empty) stands for
them. Their full replacement extent is unavailable, as are shifted character
origins in ToUnicode continuations. Any ActualText glyph or suspect continuation
therefore disables glyph-name fallback for its page. Duplicate reports of one
glyph (fill plus clip) share a key.

The per-character functions ``find_glyph_evidence``, ``restyle_characters`` and
``unresolved_block_count`` have two callers. ``page_geometry`` reads the evidence
with styling on and applies the replacements to its characters.
``inspect_unresolved_glyphs`` (used by ``metadata``) reads it with styling off,
repeats the same join without changing its input, and returns the recovered line
text, so both count the same unresolved glyphs and score the same text.
"""

from __future__ import annotations

import logging
import re
from array import array
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from pypdftomd.glyph_list import glyphname2unicode
from pypdftomd.glyphs import (
    TEX_CM_SLOT_GLYPH_MAPS,
    normalize_tex_cm_font_name,
)
from pypdftomd.structured_text import without_clipped_rawdict_copies

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

logger = logging.getLogger(__name__)

_LATIN_CAPITALS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SCRIPT_CAPITALS = "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵"
_BLACKBOARD_CAPITALS = "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ"
_LETTER_STYLES = {
    "cmsy": dict(zip(_LATIN_CAPITALS, _SCRIPT_CAPITALS, strict=True)),
    "msbm": dict(zip(_LATIN_CAPITALS, _BLACKBOARD_CAPITALS, strict=True)),
}
# An optional six-capital subset tag, then a styled family and design size.
_LETTER_FAMILY = re.compile(r"(?:[A-Z]{6}\+)?((?i:cmsy|msbm|cmmi))[0-9]+")
_OLDSTYLE_DIGITS = {
    f"{name}oldstyle": str(digit)
    for digit, name in enumerate(
        ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    )
}
# MuPDF decodes the oldstyle names to these values; only they need CMMI evidence.
_OLDSTYLE_VALUES = re.compile("[\uf730-\uf739]")
_OLDSTYLE_FIGURES = "".join(chr(value) for value in range(0xF730, 0xF73A))
# Windows symbol fonts (cmap platform 3, encoding 0) place code c at U+F000 + c.
_SYMBOL_PRIVATE_USE_BASE = 0xF000
_SYMBOL_PRIVATE_USE_VALUES = re.compile("[\uf000-\uf0ff]")
_SYMBOL_PRIVATE_USE = "".join(chr(value) for value in range(0xF000, 0xF100))
# Adobe Symbol built-in encoding (PDF 32000-1:2008 Annex D.5): glyph name at
# each code from 0x20 to 0xFF, or "-" where none is encoded.
_SYMBOL_ENCODING = (
    "space exclam universal numbersign existential percent ampersand suchthat "
    "parenleft parenright asteriskmath plus comma minus period slash zero one "
    "two three four five six seven eight nine colon semicolon less equal "
    "greater question congruent Alpha Beta Chi Delta Epsilon Phi Gamma Eta Iota "
    "theta1 Kappa Lambda Mu Nu Omicron Pi Theta Rho Sigma Tau Upsilon sigma1 "
    "Omega Xi Psi Zeta bracketleft therefore bracketright perpendicular "
    "underscore radicalex alpha beta chi delta epsilon phi gamma eta iota phi1 "
    "kappa lambda mu nu omicron pi theta rho sigma tau upsilon omega1 omega xi "
    "psi zeta braceleft bar braceright similar - - - - - - - - - - - - - - - - "
    "- - - - - - - - - - - - - - - - - Euro Upsilon1 minute lessequal fraction "
    "infinity florin club diamond heart spade arrowboth arrowleft arrowup "
    "arrowright arrowdown degree plusminus second greaterequal multiply "
    "proportional partialdiff bullet divide notequal equivalence approxequal "
    "ellipsis arrowvertex arrowhorizex carriagereturn aleph Ifraktur Rfraktur "
    "weierstrass circlemultiply circleplus emptyset intersection union "
    "propersuperset reflexsuperset notsubset propersubset reflexsubset element "
    "notelement angle gradient registerserif copyrightserif trademarkserif "
    "product radical dotmath logicalnot logicaland logicalor arrowdblboth "
    "arrowdblleft arrowdblup arrowdblright arrowdbldown lozenge angleleft "
    "registersans copyrightsans trademarksans summation parenlefttp parenleftex "
    "parenleftbt bracketlefttp bracketleftex bracketleftbt bracelefttp "
    "braceleftmid braceleftbt braceex - angleright integral integraltp "
    "integralex integralbt parenrighttp parenrightex parenrightbt "
    "bracketrighttp bracketrightex bracketrightbt bracerighttp bracerightmid "
    "bracerightbt -"
)
_SYMBOL_GLYPH_NAMES = {
    code: name
    for code, name in zip(range(0x20, 0x100), _SYMBOL_ENCODING.split(), strict=True)
    if name != "-"
}
# Symbol clones whose built-in encoding is the Symbol encoding, by exact name.
_SYMBOL_ALIASES = frozenset({"SymbolMT", "StandardSymL", "AdobeSymbol"})
_SYMBOL_FONT_NAMES = _SYMBOL_ALIASES | {"Symbol"}
_SUBSET_TAG = re.compile(r"[A-Z]{6}\+")
# How a Symbol family resource's glyphs relate to the Symbol encoding: "face" is
# drawn from MuPDF's built-in Symbol face, "program" from an embedded Windows
# symbol program, and "encoding" from a substitute face (a Latin fallback) whose
# drawn glyph says nothing about the Symbol glyph.
_SymbolSource = Literal["face", "program", "encoding"]
# Unreadable ActualText may emit any value these normalizations replace.
_NORMALIZED_VALUES = _OLDSTYLE_FIGURES + _SYMBOL_PRIVATE_USE
_REPLACEMENT_CHARACTER = 0xFFFD
_AGL_BMP_NAME = re.compile(r"uni(?:[0-9A-F]{4})+")
_AGL_SCALAR_NAME = re.compile(r"u[0-9A-F]{4,6}")
# CMMI10 hook-arrow glyph names (codes 2C and 2D) not covered by the Adobe
# Glyph List.
_PEER_GLYPH_NAMES = {"arrowhookleft": "↪", "arrowhookright": "↩"}
# Bounded TeX math glyph-name fallback tables (used only when AGL lookup yields
# no text in _fallback_text). N-ary operators with display/text suffixes map to
# n-ary Unicode operators rather than generic binary AGL names.
_TEX_NARY_OPERATORS = {
    "summation": "\u2211",
    "product": "\u220f",
    "coproduct": "\u2210",
    "integral": "\u222b",
    "contintegral": "\u222e",
    "union": "\u22c3",
    "intersection": "\u22c2",
    "circleplus": "\u2a01",
    "circlemultiply": "\u2a02",
    "circledot": "\u2a00",
    "unionmulti": "\u2a04",
    "unionsq": "\u2a06",
    "logicaland": "\u22c0",
    "logicalor": "\u22c1",
}
_TEX_DELIMITER_SUFFIXES = ("Bigg", "bigg", "Big", "big")
_TEX_DELIMITER_BASES = {
    "angbracketleft": "\u27e8",
    "angbracketright": "\u27e9",
    "bardbl": "\u2016",
}
_TEX_WHOLE_SYMBOLS = {
    "triangleright": "\u25b7",
    "triangleleft": "\u25c1",
    "greaterorequalslant": "\u2a7e",
    "lessorequalslant": "\u2a7d",
    "unionmulti": "\u228e",
    "intersectionsq": "\u2293",
    "unionsq": "\u2294",
    "coproduct": "\u2210",
    "simequal": "\u2245",
    "nequal": "\u2260",
}

# A character origin rounded to 0.001pt; a glyph key adds its code point.
OriginKey = tuple[float, float]
GlyphKey = tuple[float, float, int]
# One candidate font for a glyph: its ToUnicode CMap and the glyph's name.
_Candidate = tuple[Any, str | None]


@dataclass(frozen=True, slots=True)
class _Glyph:
    unicode: int
    cid: int
    font_pointer: int
    type3: bool
    font_name: str
    glyph_name: str
    origin: tuple[float, float]
    actual_text: bool
    # Further code points of the same ToUnicode mapping (MuPDF continuations).
    sequence: tuple[int, ...] = ()


@dataclass(frozen=True)
class _FontResource:
    descriptor: Any
    letter_family: str | None
    # A Symbol family font under its built-in encoding, and where its glyphs come from.
    symbol: _SymbolSource | None = None


@dataclass(slots=True)
class DocumentFontCache:
    """Per-document cache of immutable font identity checks keyed by PDF xref.

    Only indirect font objects (``xref > 0``) are cached; inline font
    dictionaries share ``xref == 0`` and are always inspected fresh. Live
    MuPDF C font descriptors are never cached across pages.
    """

    type1_letter_families: dict[int, str | None] = field(default_factory=dict)
    symbol_sources: dict[int, _SymbolSource | None] = field(default_factory=dict)


@dataclass(frozen=True)
class _GlyphEvidence:
    replacements: dict[GlyphKey, str]
    unresolved: frozenset[OriginKey]
    recoveries: frozenset[GlyphKey] = frozenset()


@dataclass(frozen=True, slots=True)
class GlyphFindings:
    """A page's rendered-glyph evidence, before structured text joins it.

    ``suspect_blocks`` counts source blocks showing a non-text character.
    ``complete`` is False when the device pass failed; the unresolved count then
    fails closed to ``suspect_blocks``. ``recoveries`` are the replacement keys
    that recover an unresolved glyph's name; one that no character joins stays
    unresolved.
    """

    suspect_blocks: int
    complete: bool
    replacements: Mapping[GlyphKey, str]
    unresolved: frozenset[OriginKey]
    recoveries: frozenset[GlyphKey]

    @property
    def found(self) -> bool:
        """Whether a complete pass found a replacement or an unresolved glyph."""
        return self.complete and bool(self.replacements or self.unresolved)


def _is_text_scalar(value: int) -> bool:
    """Apply MuPDF's ToUnicode validity rule: 8-13 are whitespace, other controls are bad."""
    if 8 <= value <= 13:
        return True
    return (
        0x20 <= value <= 0x10FFFF
        and not 0x7F <= value <= 0x9F
        and not 0xD800 <= value <= 0xDFFF
    )


def _is_private_use(value: int) -> bool:
    """Whether a code point lies in a Unicode private-use area."""
    return (
        0xE000 <= value <= 0xF8FF
        or 0xF0000 <= value <= 0xFFFFD
        or 0x100000 <= value <= 0x10FFFD
    )


def _is_suspect_character(character: str) -> bool:
    """Whether structured text may hold an unresolved glyph here."""
    value = ord(character)
    return value == _REPLACEMENT_CHARACTER or not _is_text_scalar(value)


def _agl_component_text(component: str) -> str:
    """Map one AGL component; unknown or invalid names contribute no text."""
    if component in glyphname2unicode:
        return glyphname2unicode[component]
    if component in _PEER_GLYPH_NAMES:
        return _PEER_GLYPH_NAMES[component]
    if _AGL_BMP_NAME.fullmatch(component):
        values = [int(component[i : i + 4], 16) for i in range(3, len(component), 4)]
    elif _AGL_SCALAR_NAME.fullmatch(component):
        values = [int(component[1:], 16)]
    else:
        return ""
    if any(value > 0x10FFFF or 0xD800 <= value <= 0xDFFF for value in values):
        return ""
    return "".join(chr(value) for value in values)


def _glyph_name_text(glyph_name: str | None) -> str:
    """Resolve the full AGL name: suffix removal, components, then concatenation."""
    if not glyph_name:
        return ""
    components = glyph_name.split(".", 1)[0].split("_")
    return "".join(_agl_component_text(part) for part in components)


def _names_replacement_character(glyph_name: str | None) -> bool:
    """Compare the complete AGL result to exactly U+FFFD, including components."""
    return _glyph_name_text(glyph_name) == "\ufffd"


def _origin_key(x: float, y: float) -> OriginKey:
    return (round(x, 3), round(y, 3))


def _letter_family(name: str | None) -> str | None:
    match = _LETTER_FAMILY.fullmatch(name) if name else None
    return match[1].lower() if match else None


def _cff_font_name(data: bytes) -> str | None:
    """Read a single-font CFF program's Name INDEX; malformed data yields None."""
    # Header: major version, minor version, header size, absolute offset size.
    if len(data) < 4 or data[0] != 1 or data[2] < 4:
        return None
    start = data[2]
    if len(data) < start + 3:
        return None
    count = int.from_bytes(data[start : start + 2], "big")
    size = data[start + 2]
    # A PDF FontFile3 Type1C program holds exactly one font.
    if count != 1 or not 1 <= size <= 4:
        return None
    offsets = start + 3
    if len(data) < offsets + 2 * size:
        return None
    first = int.from_bytes(data[offsets : offsets + size], "big")
    last = int.from_bytes(data[offsets + size : offsets + 2 * size], "big")
    # INDEX offsets count from 1, relative to the byte before the entry data.
    base = offsets + 2 * size - 1
    if first != 1 or last <= first or len(data) < base + last:
        return None
    return data[base + first : base + last].decode("ascii", "replace")


def _opentype_cff_table(data: bytes) -> bytes | None:
    if len(data) < 12 or data[:4] != b"OTTO":
        return None
    table_count = int.from_bytes(data[4:6], "big")
    if len(data) < 12 + 16 * table_count:
        return None
    for index in range(table_count):
        record = data[12 + 16 * index : 28 + 16 * index]
        if record[:4] == b"CFF ":
            offset = int.from_bytes(record[8:12], "big")
            length = int.from_bytes(record[12:16], "big")
            return (
                data[offset : offset + length] if offset + length <= len(data) else None
            )
    return None


def _program_font_name(extension: str, program: bytes) -> str | None:
    """Return the embedded font program's own PostScript name, if readable."""
    if extension in ("pfa", "pfb"):
        # Only the unencrypted header before eexec is read.
        header = program.split(b"eexec", 1)[0]
        name = re.search(rb"/FontName\s+/([^\s]+)\s+def", header)
        return name[1].decode("ascii", "replace") if name else None
    if extension == "cff":
        return _cff_font_name(program)
    if extension == "otf":
        table = _opentype_cff_table(program)
        return _cff_font_name(table) if table is not None else None
    return None


def _rendered_glyphs(
    page: Any,
    mupdf: Any,
    *,
    target_pointers: Collection[int] = (),
    op_cap: int | None = None,
) -> tuple[list[_Glyph], str] | None:
    """Copy rendered glyphs and page ActualText, or None when evidence is incomplete.

    ``op_cap`` aborts the run past that many vector fill/stroke ops, like
    ``vector_art.is_dense_vector_page``; an aborted pass returns None so the
    caller fails closed. ``None`` runs the whole page.
    """

    class GlyphDevice(mupdf.FzDevice2):
        def __init__(self, cookie: Any = None, op_cap: int | None = None) -> None:
            super().__init__()
            self.use_virtual_fill_text()
            self.use_virtual_stroke_text()
            self.use_virtual_clip_text()
            self.use_virtual_clip_stroke_text()
            self.use_virtual_ignore_text()
            self.use_virtual_begin_metatext()
            self.use_virtual_end_metatext()
            self.glyphs: list[_Glyph] = []
            self.metatext: list[int] = []
            self.actual_text: list[str] = []
            self.failure: Exception | None = None
            self._cookie = cookie
            self._cap = op_cap
            self.ops = 0
            self.tripped = False
            if op_cap is not None:
                self.use_virtual_fill_path()
                self.use_virtual_stroke_path()

        def fill_path(self, *_args: Any) -> None:
            self.ops += 1
            if self._cap is not None and self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

        def stroke_path(self, *_args: Any) -> None:
            self.ops += 1
            if self._cap is not None and self.ops > self._cap:
                self.tripped = True
                self._cookie.m_internal.abort = 1

        def collect(self, text: Any, ctm: Any) -> None:
            # SWIG prints and swallows director-callback exceptions, which
            # would leave partial evidence; record the failure instead.
            if self.failure is not None:
                return
            try:
                actual_text = mupdf.FZ_METATEXT_ACTUALTEXT in self.metatext
                first = len(self.glyphs)
                # Hoist the CTM components (already IEEE-754 float32 from MuPDF)
                # and replicate fz_transform_point op-by-op in float32 so
                # _origin_key joins stay bit-exact with structured-text origins.
                a = ctm.a
                b = ctm.b
                c = ctm.c
                d = ctm.d
                e = ctm.e
                f = ctm.f
                f32 = array("f", (0.0, 0.0))
                raw_span = text.head
                while raw_span:
                    span = mupdf.FzTextSpan(raw_span)
                    font = span.font()
                    font_pointer = font.m_internal_value()
                    type3 = font.fz_font_t3_procs() is not None
                    font_name = font.fz_font_name()
                    need_font_names = not type3 and font_pointer in target_pointers
                    for index in range(raw_span.len):
                        item = span.items(index)
                        if item.cid < 0 and item.gid < 0:
                            # A one-to-many mapping continues the previous glyph.
                            if len(self.glyphs) > first:
                                glyph = self.glyphs[-1]
                                self.glyphs[-1] = replace(
                                    glyph, sequence=(*glyph.sequence, item.ucs)
                                )
                            continue
                        x = item.x
                        y = item.y
                        f32[0] = x * a
                        f32[1] = y * c
                        f32[0] = f32[0] + f32[1]
                        f32[0] = f32[0] + e
                        tx = f32[0]
                        f32[0] = x * b
                        f32[1] = y * d
                        f32[0] = f32[0] + f32[1]
                        f32[0] = f32[0] + f
                        ty = f32[0]
                        ucs = item.ucs
                        self.glyphs.append(
                            _Glyph(
                                unicode=ucs,
                                cid=item.cid,
                                font_pointer=font_pointer,
                                type3=type3,
                                font_name=font_name,
                                # Fetch glyph names lazily: only style/symbol
                                # target fonts and suspect/U+FFFD scalars need
                                # them. Type3 glyph IDs have no name in the font.
                                glyph_name=(
                                    font.fz_get_glyph_name2(item.gid)
                                    if item.gid >= 0
                                    and not type3
                                    and (
                                        need_font_names
                                        or ucs == _REPLACEMENT_CHARACTER
                                        or not _is_text_scalar(ucs)
                                    )
                                    else ""
                                ),
                                origin=(tx, ty),
                                actual_text=actual_text,
                            )
                        )
                    raw_span = raw_span.next
            except Exception as error:
                self.failure = error

        def fill_text(
            self,
            ctx: Any,
            text: Any,
            ctm: Any,
            colorspace: Any,
            color: Any,
            alpha: Any,
            colorparams: Any,
        ) -> None:
            self.collect(text, ctm)

        def stroke_text(
            self,
            ctx: Any,
            text: Any,
            stroke: Any,
            ctm: Any,
            colorspace: Any,
            color: Any,
            alpha: Any,
            colorparams: Any,
        ) -> None:
            self.collect(text, ctm)

        # Render mode 7 reaches only the clip callbacks; modes 4-6 also fill
        # or stroke the same glyphs, which then share an evidence key.
        def clip_text(self, ctx: Any, text: Any, ctm: Any, scissor: Any) -> None:
            self.collect(text, ctm)

        def clip_stroke_text(
            self, ctx: Any, text: Any, stroke: Any, ctm: Any, scissor: Any
        ) -> None:
            self.collect(text, ctm)

        def ignore_text(self, ctx: Any, text: Any, ctm: Any) -> None:
            self.collect(text, ctm)

        def begin_metatext(self, ctx: Any, meta: int, text: Any) -> None:
            try:
                self.metatext.append(int(meta))
                if int(meta) == mupdf.FZ_METATEXT_ACTUALTEXT:
                    # Unreadable text may hold any value; assume it holds them all.
                    self.actual_text.append(
                        text if isinstance(text, str) else _NORMALIZED_VALUES
                    )
            except Exception as error:
                self.failure = self.failure or error

        def end_metatext(self, ctx: Any) -> None:
            # MuPDF tolerates a mismatched pop; so does this observer.
            if self.metatext:
                self.metatext.pop()

    # Structured-text origins are unrotated page coordinates, so derotate the
    # device pass for /Rotate pages to share their keys.
    derotation = mupdf.FzMatrix(*page.derotation_matrix)
    cookie = mupdf.FzCookie()
    device = GlyphDevice(cookie, op_cap)
    try:
        mupdf.fz_run_page(page.this, device, derotation, cookie)
    except Exception:
        if not device.tripped:
            raise
    finally:
        mupdf.fz_close_device(device)
    if device.tripped:
        logger.debug("glyph-evidence replay exceeded its op cap; failing closed")
        return None
    if device.failure is not None:
        logger.warning(
            "Unable to inspect rendered glyphs: text device failed",
            exc_info=device.failure,
        )
        return None
    return device.glyphs, "".join(device.actual_text)


def _type3_unicode_map(pdf: Any, document: Any, xref: int, mupdf: Any) -> Any:
    """Load a Type3 font's own ToUnicode CMap, or None; the caller drops it.

    The font itself is never loaded here: its glyph procedures need the
    resource stack of the content that uses it.
    """
    kind, value = document.xref_get_key(xref, "ToUnicode")
    if kind != "xref":
        return None
    reference = pdf.pdf_new_indirect(int(value.split()[0]), 0)
    if not reference.pdf_is_stream():
        return None
    return mupdf.ll_pdf_load_embedded_cmap(pdf.m_internal, reference.m_internal)


def _type3_glyph_names(pdf: Any, xref: int, mupdf: Any) -> dict[int, str]:
    """Read a Type3 font's code-to-name /Differences without loading the font."""
    font = mupdf.pdf_load_object(pdf, xref)
    differences = font.pdf_dict_gets("Encoding").pdf_dict_gets("Differences")
    names: dict[int, str] = {}
    code = 0
    for index in range(differences.pdf_array_len()):
        item = differences.pdf_array_get(index)
        if item.pdf_is_int():
            code = item.pdf_to_int()
        elif item.pdf_is_name():
            names[code] = item.pdf_to_name()
            code += 1
    return names


def _authors_replacement_character(
    glyph: _Glyph, candidates: list[_Candidate], mupdf: Any
) -> bool:
    """Whether every candidate font authors this glyph as exactly U+FFFD.

    Its ToUnicode must map the code to U+FFFD and the glyph's own name must
    resolve to U+FFFD; an unavailable name does not. The scalar lookup returns
    -1 for both an absent entry and a multi-code-point one, so it never proves
    absence; the native continuation items do that.
    """
    return (
        bool(candidates)
        and glyph.cid >= 0
        and all(
            unicode_map is not None
            and mupdf.ll_pdf_lookup_cmap(unicode_map, glyph.cid)
            == _REPLACEMENT_CHARACTER
            and _names_replacement_character(glyph_name)
            for unicode_map, glyph_name in candidates
        )
    )


def _is_unresolved(glyph: _Glyph, candidates: list[_Candidate], mupdf: Any) -> bool:
    if glyph.actual_text:
        return False
    if not all(_is_text_scalar(value) for value in glyph.sequence):
        return True
    if glyph.unicode != _REPLACEMENT_CHARACTER:
        return not _is_text_scalar(glyph.unicode)
    if glyph.sequence:
        # One authored mapping whose first code point is U+FFFD.
        return False
    return not _authors_replacement_character(glyph, candidates, mupdf)


def _tex_math_glyph_name_text(glyph_name: str | None) -> str:
    """Resolve bounded TeX math glyph names outside the Adobe Glyph List.

    Normalizes a dot suffix first, maps n-ary operators carrying display/text
    suffixes before delimiter size-suffix stripping (one suffix only), and
    falls back to whole single-glyph TeX/AMS symbols. Multi-row extensible
    pieces and composed stems remain unmapped.
    """
    if not glyph_name:
        return ""
    base = glyph_name.split(".", 1)[0]
    if not base:
        return ""
    for suffix in ("display", "text"):
        if base.endswith(suffix):
            return _TEX_NARY_OPERATORS.get(base.removesuffix(suffix), "")
    for suffix in _TEX_DELIMITER_SUFFIXES:
        if base.endswith(suffix):
            stem = base.removesuffix(suffix)
            return glyphname2unicode.get(stem) or _TEX_DELIMITER_BASES.get(stem, "")
    return _TEX_WHOLE_SYMBOLS.get(base) or _TEX_DELIMITER_BASES.get(base, "")


def _tex_cm_slot_glyph_name_text(font_name: str, glyph_name: str | None) -> str:
    if not glyph_name or not font_name:
        return ""
    table = TEX_CM_SLOT_GLYPH_MAPS.get(normalize_tex_cm_font_name(font_name))
    if table is None:
        return ""
    base = glyph_name.split(".", 1)[0]
    return table.get(base, "")


def _fallback_text(
    glyph: _Glyph, candidates: list[_Candidate], mupdf: Any
) -> str | None:
    """Recover an unresolved single glyph only with resource/name agreement.

    Scalar -1 can mean an authored sequence, so native continuations remain
    authoritative. Type3 names cannot be associated with the actual resource
    through these descriptors; their existing warning policy stands.
    """
    if glyph.type3 or glyph.sequence or glyph.cid < 0 or not candidates:
        return None
    values: set[str] = set()
    for unicode_map, glyph_name in candidates:
        mapped = (
            mupdf.ll_pdf_lookup_cmap(unicode_map, glyph.cid)
            if unicode_map is not None
            else -1
        )
        if _is_text_scalar(mapped) and mapped != _REPLACEMENT_CHARACTER:
            return None
        text = (
            _glyph_name_text(glyph_name)
            or _tex_math_glyph_name_text(glyph_name)
            or _tex_cm_slot_glyph_name_text(glyph.font_name, glyph_name)
        )
        if not text or any(
            _is_suspect_character(char) or _is_private_use(ord(char)) for char in text
        ):
            return None
        values.add(text)
    return next(iter(values)) if len(values) == 1 else None


def _oldstyle_digit(glyph: _Glyph, unicode_map: Any, mupdf: Any) -> str | None:
    """Return the ASCII digit a CMMI oldstyle figure draws, absent an explicit entry.

    The drawn glyph's own name must be an oldstyle figure whose AGL value
    MuPDF decoded. Scalar -1 without a continuation means the ToUnicode map
    has no entry for the code; any present entry, even the same PUA value, wins.
    """
    digit = _OLDSTYLE_DIGITS.get(glyph.glyph_name)
    if (
        digit is None
        or glyph.sequence
        or glyph.cid < 0
        or chr(glyph.unicode) != _glyph_name_text(glyph.glyph_name)
    ):
        return None
    if (
        unicode_map is not None
        and mupdf.ll_pdf_lookup_cmap(unicode_map, glyph.cid) != -1
    ):
        return None
    return digit


def _symbol_text(
    glyph: _Glyph, unicode_map: Any, mupdf: Any, source: _SymbolSource
) -> str | None:
    """Return the AGL text of the Symbol glyph at a code reported as U+F000 + code.

    The font's ToUnicode entry for the code must be exactly that private-use
    value, so any other present entry, including a usable explicit mapping or
    other private-use text, wins. The Annex D.5 glyph name at the code supplies
    the text; names whose AGL value is itself private use, or that are unknown,
    keep the reported value. Where the drawn glyph is Symbol's own, its name
    must give the same text: a "face" glyph must name it, a "program" glyph may
    be unnamed but must not name another glyph. A substitute face ("encoding")
    draws something else, so its glyph name is not consulted.
    """
    private_use = _SYMBOL_PRIVATE_USE_BASE + glyph.cid
    if (
        glyph.sequence
        or not 0 <= glyph.cid <= 0xFF
        or glyph.unicode != private_use
        or unicode_map is None
        or mupdf.ll_pdf_lookup_cmap(unicode_map, glyph.cid) != private_use
    ):
        return None
    text = _glyph_name_text(_SYMBOL_GLYPH_NAMES.get(glyph.cid))
    if not text or any(
        _is_suspect_character(character) or _is_private_use(ord(character))
        for character in text
    ):
        return None
    drawn = _glyph_name_text(glyph.glyph_name)
    if drawn != text and (source == "face" or (source == "program" and drawn)):
        return None
    return text


def _sfnt_tables(program: bytes) -> dict[bytes, bytes]:
    """Return a TrueType program's tables by tag; malformed data yields none."""
    if len(program) < 12 or program[:4] not in (b"\x00\x01\x00\x00", b"true"):
        return {}
    tables: dict[bytes, bytes] = {}
    for index in range(int.from_bytes(program[4:6], "big")):
        record = program[12 + 16 * index : 28 + 16 * index]
        if len(record) < 16:
            break
        offset = int.from_bytes(record[8:12], "big")
        length = int.from_bytes(record[12:16], "big")
        if offset + length <= len(program):
            tables[record[:4]] = program[offset : offset + length]
    return tables


def _is_windows_symbol_program(program: bytes) -> bool:
    """Whether a TrueType program names itself SymbolMT and has a (3,0) cmap.

    Windows symbol fonts carry a cmap subtable for platform 3, encoding 0, which
    places each Symbol code at U+F000 + code, and name the face SymbolMT (PostScript
    name, name ID 6). The PDF's own /BaseFont can rename an unrelated face, so the
    program's name corroborates it.
    """
    tables = _sfnt_tables(program)
    cmap = tables.get(b"cmap", b"")
    naming = tables.get(b"name", b"")
    if len(cmap) < 4 or len(naming) < 6:
        return False
    symbolic = any(
        cmap[4 + 8 * index : 8 + 8 * index].startswith(b"\x00\x03\x00\x00")
        for index in range(int.from_bytes(cmap[2:4], "big"))
    )
    storage = int.from_bytes(naming[4:6], "big")
    names: set[str] = set()
    for index in range(int.from_bytes(naming[2:4], "big")):
        record = naming[6 + 12 * index : 18 + 12 * index]
        if len(record) < 12 or int.from_bytes(record[6:8], "big") != 6:
            continue
        start = storage + int.from_bytes(record[10:12], "big")
        raw = naming[start : start + int.from_bytes(record[8:10], "big")]
        encoding = (
            "utf-16-be" if int.from_bytes(record[0:2], "big") in (0, 3) else "latin-1"
        )
        names.add(_SUBSET_TAG.sub("", raw.decode(encoding, "replace"), count=1))
    return symbolic and "SymbolMT" in names


def _symbol_source(
    document: Any, xref: int, descriptor: Any, mupdf: Any
) -> _SymbolSource | None:
    """Return how a font resource draws the Symbol encoding, or None if it is not Symbol.

    PDF 32000-1 defines /BaseFont /Symbol, unembedded, as the standard font
    whose built-in encoding (Annex D.5) applies when the dictionary has no
    /Encoding. These also qualify, by exact name and with no /Encoding:

    - unembedded SymbolMT (TrueType or Type1), which MuPDF draws with its Symbol
      face ("face");
    - unembedded StandardSymL and AdobeSymbol, which MuPDF does not know and
      draws with a substitute face ("encoding");
    - an embedded simple TrueType SymbolMT, its subset tag allowed, whose
      program names itself SymbolMT and has a platform 3 / encoding 0 cmap
      ("program").

    Style suffixes, other prefixes and an unembedded subset tag are other fonts.

    Only direct name values qualify: an indirect /Subtype or /BaseFont object
    is not read, and an indirect /Encoding object counts as present, so those
    resources keep their reported values. A direct /Encoding null counts as
    absent. A font dictionary written directly in /Resources has no xref of
    its own (PyMuPDF reports 0) and is likewise never treated as Symbol.

    Embedding is judged from keys alone: any non-null /FontFile, /FontFile2 or
    /FontFile3 entry, even one that is not a stream and that MuPDF ignores,
    disqualifies an unembedded name. Only an embedded SymbolMT reads its
    /FontFile2 program, and an unreadable program is not Symbol.
    """
    if xref <= 0 or document.xref_get_key(xref, "Encoding")[0] != "null":
        return None
    kinds = [
        document.xref_get_key(xref, "Subtype"),
        document.xref_get_key(xref, "BaseFont"),
    ]
    if any(kind != "name" for kind, _ in kinds):
        return None
    subtype, name = (value.removeprefix("/") for _, value in kinds)
    files = {
        key: document.xref_get_key(xref, f"FontDescriptor/{key}")[0]
        for key in ("FontFile", "FontFile2", "FontFile3")
    }
    if not descriptor.is_embedded and all(kind == "null" for kind in files.values()):
        if name == "Symbol" and subtype == "Type1":
            return "face"
        if name == "SymbolMT" and subtype in ("Type1", "TrueType"):
            return "face"
        if name in ("StandardSymL", "AdobeSymbol") and subtype in ("Type1", "TrueType"):
            return "encoding"
        return None
    if (
        subtype == "TrueType"
        and _SUBSET_TAG.sub("", name, count=1) == "SymbolMT"
        and files["FontFile2"] == "xref"
        and files["FontFile"] == files["FontFile3"] == "null"
    ):
        try:
            extracted = document.extract_font(xref)
        except _inspection_errors(mupdf):
            return None
        if extracted[1] == "ttf" and _is_windows_symbol_program(extracted[3]):
            return "program"
    return None


def _letter_replacements(
    glyphs: list[_Glyph],
    resource_pointers: dict[int, list[_FontResource]],
    mupdf: Any,
    *,
    shifted_values: frozenset[int],
) -> dict[tuple[float, float, int], str]:
    candidates: dict[tuple[float, float, int], set[str]] = {}
    for glyph in glyphs:
        if not 0 <= glyph.unicode <= 0x10FFFF:
            continue
        original = chr(glyph.unicode)
        replacement = original
        family = _letter_family(glyph.font_name)
        resources = resource_pointers.get(glyph.font_pointer, [])
        if (
            family
            and not glyph.actual_text
            and len(resources) == 1
            and resources[0].letter_family == family
        ):
            cmap = resources[0].descriptor.to_unicode
            if family == "cmmi":
                # An authored character with this value may share the key.
                if glyph.unicode not in shifted_values:
                    replacement = _oldstyle_digit(glyph, cmap, mupdf) or original
            # A present map may contain multi-codepoint sequences; preserve
            # every entry rather than interpreting a scalar lookup.
            elif glyph.glyph_name == original and not cmap:
                replacement = _LETTER_STYLES[family].get(glyph.glyph_name, original)
        elif (
            not glyph.actual_text
            and len(resources) == 1
            and resources[0].symbol
            # An authored character with this value may share the key.
            and glyph.unicode not in shifted_values
        ):
            cmap = resources[0].descriptor.to_unicode
            replacement = (
                _symbol_text(glyph, cmap, mupdf, resources[0].symbol) or original
            )
        key = (*_origin_key(*glyph.origin), glyph.unicode)
        candidates.setdefault(key, set()).add(replacement)
    return {
        key: next(iter(values))
        for key, values in candidates.items()
        if len(values) == 1 and next(iter(values)) != chr(key[2])
    }


def _glyph_evidence(
    page: Any,
    document: Any,
    records: list[Any],
    mupdf: Any,
    *,
    style_families: frozenset[str],
    symbol_private_use: bool,
    suspect: bool,
    op_cap: int | None = None,
    font_cache: DocumentFontCache | None = None,
) -> _GlyphEvidence | None:
    """Return letter replacements and unresolved glyph origins, or None on failure."""
    pdf = mupdf.PdfDocument(document.this)
    descriptors: dict[int, Any] = {}
    font_types: dict[int, str] = {}
    font_names: dict[int, str] = {}
    type3_maps: dict[int, Any] = {}
    type3_names: dict[int, dict[int, str]] = {}
    try:
        for record in records:
            xref = record[0]
            if record[2] == "Type3":
                if suspect and xref not in type3_maps:
                    # An unreadable resource remains an unknown candidate:
                    # excluding it could falsely prove another resource authors
                    # U+FFFD. Retain an acquired map even if the name read fails.
                    type3_maps[xref] = None
                    type3_names[xref] = {}
                    try:
                        type3_maps[xref] = _type3_unicode_map(
                            pdf, document, xref, mupdf
                        )
                    except _inspection_errors(mupdf):
                        logger.warning(
                            "Unable to inspect Type3 font Unicode map %s",
                            xref,
                            exc_info=True,
                        )
                    try:
                        type3_names[xref] = _type3_glyph_names(pdf, xref, mupdf)
                    except _inspection_errors(mupdf):
                        logger.warning(
                            "Unable to inspect Type3 font glyph names %s",
                            xref,
                            exc_info=True,
                        )
                continue
            if xref in descriptors:
                continue
            try:
                reference = pdf.pdf_new_indirect(xref, 0)
                descriptor = mupdf.ll_pdf_load_font(
                    pdf.m_internal, mupdf.PdfObj().m_internal, reference.m_internal
                )
            except _inspection_errors(mupdf):
                logger.warning(
                    "Unable to inspect font resource %s", xref, exc_info=True
                )
                continue
            descriptors[xref] = descriptor
            font_types[xref] = record[2]
            font_names[xref] = record[3]

        resource_pointers: dict[int, list[_FontResource]] = {}
        for xref, descriptor in descriptors.items():
            family = None
            if style_families and font_types.get(xref) == "Type1":
                candidate_family = _letter_family(font_names.get(xref))
                # Pre-filter by candidate /BaseFont family and (for cmsy/msbm
                # only, never cmmi) absent ToUnicode. Skipping extract_font
                # when /BaseFont does not match a known family avoids
                # unnecessary extraction overhead and false positives on
                # unrelated faces, at the cost of not inspecting genuine Type1
                # math fonts renamed to generic /BaseFont names (e.g., /F1).
                # Never cache None for a skipped xref so later pages with wider
                # style_families still inspect it.
                if candidate_family in style_families and (
                    candidate_family == "cmmi" or not descriptor.to_unicode
                ):
                    if (
                        font_cache is not None
                        and xref > 0
                        and xref in font_cache.type1_letter_families
                    ):
                        family = font_cache.type1_letter_families[xref]
                    else:
                        try:
                            _, extension, subtype, program = document.extract_font(xref)
                        except _inspection_errors(mupdf):
                            logger.warning(
                                "Unable to inspect font letter identity %s",
                                xref,
                                exc_info=True,
                            )
                        else:
                            if subtype == "Type1" and program:
                                # PDF /BaseFont names can rename an unrelated embedded face.
                                # Corroborate with the embedded program's own font name.
                                family = _letter_family(
                                    _program_font_name(extension, program)
                                )
                            if font_cache is not None and xref > 0:
                                font_cache.type1_letter_families[xref] = family
            symbol = None
            if symbol_private_use:
                if (
                    font_cache is not None
                    and xref > 0
                    and xref in font_cache.symbol_sources
                ):
                    symbol = font_cache.symbol_sources[xref]
                else:
                    try:
                        symbol = _symbol_source(document, xref, descriptor, mupdf)
                    except _inspection_errors(mupdf):
                        logger.warning(
                            "Unable to inspect font Symbol identity %s",
                            xref,
                            exc_info=True,
                        )
                    else:
                        if font_cache is not None and xref > 0:
                            font_cache.symbol_sources[xref] = symbol
            resource_pointers.setdefault(int(descriptor.font.this), []).append(
                _FontResource(
                    descriptor=descriptor,
                    letter_family=family if family in style_families else None,
                    symbol=symbol,
                )
            )
        # CMMI digits check each code's own ToUnicode entry, so any map may need it.
        # Symbol private-use values come from a present ToUnicode map.
        target_pointers = frozenset(
            pointer
            for pointer, resources in resource_pointers.items()
            if any(
                resource.letter_family == "cmmi"
                or resource.symbol
                or (resource.letter_family and not resource.descriptor.to_unicode)
                for resource in resources
            )
        )
        style = bool(target_pointers)
        if not style and not suspect:
            return _GlyphEvidence(replacements={}, unresolved=frozenset())

        rendering = _rendered_glyphs(
            page, mupdf, target_pointers=target_pointers, op_cap=op_cap
        )
        if rendering is None:
            return None
        glyphs, actual_text = rendering
        # Values emitted at untracked origins: ActualText and continuations.
        shifted_values = frozenset(map(ord, actual_text)) | frozenset(
            value for glyph in glyphs for value in glyph.sequence
        )
        has_untracked_extent = any(
            glyph.actual_text
            or any(
                value == _REPLACEMENT_CHARACTER or not _is_text_scalar(value)
                for value in glyph.sequence
            )
            for glyph in glyphs
        )
        unresolved: set[GlyphKey] = set()
        fallback_candidates: dict[GlyphKey, set[str | None]] = {}
        if suspect:
            for glyph in glyphs:
                # Type3 descriptors are not loaded, so a Type3 glyph's
                # candidates are all of the page's Type3 resources, each
                # naming the code through its own /Differences.
                candidates: list[_Candidate] = (
                    [
                        (unicode_map, type3_names[xref].get(glyph.cid))
                        for xref, unicode_map in type3_maps.items()
                    ]
                    if glyph.type3
                    else [
                        (resource.descriptor.to_unicode, glyph.glyph_name or None)
                        for resource in resource_pointers.get(glyph.font_pointer, [])
                    ]
                )
                key = (*_origin_key(*glyph.origin), glyph.unicode)
                fallback = None
                if _is_unresolved(glyph, candidates, mupdf):
                    unresolved.add(key)
                    fallback = _fallback_text(glyph, candidates, mupdf)
                # Every report at this join key must agree, including usable
                # text and ActualText reports which veto a fallback.
                fallback_candidates.setdefault(key, set()).add(fallback)
        recoveries = {
            key: value
            for key, values in fallback_candidates.items()
            # ActualText and suspect ToUnicode continuations can emit values
            # at shifted character origins. Native glyphs do not identify
            # their full extent, so fallback cannot safely join on this page.
            if not has_untracked_extent
            and len(values) == 1
            and (value := next(iter(values))) is not None
        }
        return _GlyphEvidence(
            replacements=(
                (
                    _letter_replacements(
                        glyphs,
                        resource_pointers,
                        mupdf,
                        shifted_values=shifted_values,
                    )
                    if style
                    else {}
                )
                | recoveries
            ),
            unresolved=frozenset(
                key[:2] for key in unresolved if key not in recoveries
            ),
            recoveries=frozenset(recoveries),
        )
    finally:
        for descriptor in descriptors.values():
            mupdf.ll_pdf_drop_font(descriptor)
        for unicode_map in type3_maps.values():
            if unicode_map is not None:
                mupdf.ll_pdf_drop_cmap(unicode_map)


def _spans(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        span
        for block in blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
    ]


def _inspection_errors(mupdf: Any) -> tuple[type[Exception], ...]:
    """Failures that glyph inspection logs and survives."""
    return (AttributeError, RuntimeError, TypeError, ValueError, mupdf.FzErrorBase)


def find_glyph_evidence(
    page: Any,
    document: Any,
    block_span_texts: Sequence[Sequence[str]],
    *,
    style: bool,
    op_cap: int | None = None,
    font_records: Sequence[Any] | None = None,
    font_cache: DocumentFontCache | None = None,
) -> GlyphFindings:
    """Run the device pass over a page's drawn glyphs when its text calls for it.

    ``block_span_texts`` holds each structured-text block's span texts in
    order. The pass runs only when a block shows a non-text character, or,
    with ``style``, when a CMSY/MSBM resource could need styling, a CMMI
    resource could have drawn a shown oldstyle-figure value, or a Symbol
    family resource could have drawn a shown U+F000..U+F0FF value. Inspection
    failure is logged and returns an incomplete result. ``op_cap`` aborts the
    pass past that many vector fill/stroke ops (``None`` runs the whole
    page); an aborted pass is incomplete and fails closed.
    """
    import pymupdf.mupdf as mupdf

    suspect_blocks = sum(
        1
        for span_texts in block_span_texts
        if any(
            _is_suspect_character(character)
            for text in span_texts
            for character in text
        )
    )
    nothing = GlyphFindings(
        suspect_blocks=suspect_blocks,
        complete=True,
        replacements={},
        unresolved=frozenset(),
        recoveries=frozenset(),
    )
    if not style and not suspect_blocks:
        return nothing
    texts = [text for span_texts in block_span_texts for text in span_texts]
    try:
        records = (
            page.get_fonts(full=True) if font_records is None else list(font_records)
        )
        families = {"cmsy", "msbm"}
        if any(_OLDSTYLE_VALUES.search(text) for text in texts):
            families.add("cmmi")
        may_style = style and any(
            _letter_family(record[3]) in families for record in records
        )
        # Records give each resource's /Subtype and /BaseFont; the resource
        # dictionary itself decides.
        may_symbol = (
            style
            and any(
                record[2] in ("Type1", "TrueType")
                and _SUBSET_TAG.sub("", record[3], count=1) in _SYMBOL_FONT_NAMES
                for record in records
            )
            and any(_SYMBOL_PRIVATE_USE_VALUES.search(text) for text in texts)
        )
        if not may_style and not may_symbol and not suspect_blocks:
            return nothing
        evidence = _glyph_evidence(
            page,
            document,
            records,
            mupdf,
            style_families=frozenset(families) if may_style else frozenset(),
            symbol_private_use=may_symbol,
            suspect=bool(suspect_blocks),
            op_cap=op_cap,
            font_cache=font_cache,
        )
    except _inspection_errors(mupdf):
        logger.warning("Unable to inspect rendered glyphs", exc_info=True)
        evidence = None
    if evidence is None:
        return replace(nothing, complete=False)
    return replace(
        nothing,
        replacements=evidence.replacements,
        unresolved=evidence.unresolved,
        recoveries=evidence.recoveries,
    )


def restyle_characters(
    characters: Sequence[tuple[str, tuple[float, float]]],
    replacements: Mapping[GlyphKey, str],
) -> tuple[tuple[str | None, ...], frozenset[GlyphKey]] | None:
    """Look up each ``(text, origin)`` character's replacement by its glyph key.

    Returns each character's replacement (None when it has none) and the keys
    used, or None when a character is not a single code point: the span then
    cannot be joined to the drawn glyphs.
    """
    corrected: list[str | None] = []
    keys: set[GlyphKey] = set()
    for original, origin in characters:
        if not isinstance(original, str) or len(original) != 1:
            return None
        key = (*_origin_key(*origin), ord(original))
        corrected.append(replacements.get(key))
        if key in replacements:
            keys.add(key)
    return tuple(corrected), frozenset(keys)


def _restyle(
    source_blocks: list[dict[str, Any]],
    target_blocks: list[dict[str, Any]],
    replacements: Mapping[GlyphKey, str],
) -> set[GlyphKey]:
    source_spans = _spans(source_blocks)
    target_spans = _spans(target_blocks)
    if len(source_spans) != len(target_spans):
        return set()
    applied: set[GlyphKey] = set()
    for source, target in zip(source_spans, target_spans, strict=True):
        characters = source.get("chars", [])
        source_text = "".join(char["c"] for char in characters)
        # MuPDF's dict JSON conversion substitutes U+FFFD for lone surrogates;
        # rawdict retains the original scalar and its character origin.
        dict_text = "".join(
            "\ufffd" if 0xD800 <= ord(char) <= 0xDFFF else char for char in source_text
        )
        target_text = target.get("text", "")
        if target_text not in (source_text, dict_text):
            continue
        restyled = restyle_characters(
            [(char["c"], char["origin"]) for char in characters], replacements
        )
        if restyled is None:
            continue
        applied.update(restyled[1])
    return applied


def _unresolved_block_count(
    source_blocks: list[dict[str, Any]], unresolved: frozenset[OriginKey]
) -> int:
    """Count blocks containing the origin of an unresolved glyph.

    A valid first code point can precede an invalid continuation at a shifted
    origin. The glyph's origin still belongs to that first, valid character.
    """
    return sum(
        1
        for block in source_blocks
        if any(
            isinstance(char["c"], str)
            and len(char["c"]) == 1
            and _origin_key(*char["origin"]) in unresolved
            for span in _spans([block])
            for char in span.get("chars", [])
        )
    )


def unresolved_block_count(
    findings: GlyphFindings,
    source_blocks: list[dict[str, Any]],
    applied: Collection[GlyphKey],
) -> int:
    """Count ``rawdict`` blocks holding an unresolved glyph.

    ``applied`` holds the replacement keys that structured-text characters
    joined: a proven glyph name alone is not recovery. An incomplete pass
    counts every suspect block, so the warning fails closed while letter
    styles fail open.
    """
    if not findings.complete:
        return findings.suspect_blocks
    if not findings.found:
        return 0
    return _unresolved_block_count(
        source_blocks,
        findings.unresolved
        | frozenset(key[:2] for key in findings.recoveries if key not in applied),
    )


def _recovered_lines(
    source_blocks: list[dict[str, Any]], replacements: Mapping[GlyphKey, str]
) -> list[str]:
    """Return each ``rawdict`` line's text with recovered glyphs substituted.

    Spans that ``restyle_characters`` cannot join keep their own characters,
    and lone surrogates read as U+FFFD, so the text matches what extraction
    assembles from the same page.
    """
    lines: list[str] = []
    for block in source_blocks:
        for line in block.get("lines", []):
            parts: list[str] = []
            for span in line.get("spans", []):
                characters = span.get("chars", [])
                restyled = restyle_characters(
                    [(char["c"], char["origin"]) for char in characters],
                    replacements,
                )
                substitutes = restyled[0] if restyled else (None,) * len(characters)
                for char, substitute in zip(characters, substitutes, strict=True):
                    text = char["c"] if substitute is None else substitute
                    parts.append(
                        "�"
                        if any(0xD800 <= ord(piece) <= 0xDFFF for piece in text)
                        else text
                    )
            lines.append("".join(parts))
    return lines


def _inspect(
    page: Any,
    document: Any,
    raw_blocks: list[dict[str, Any]],
    *,
    op_cap: int | None = None,
    font_records: Sequence[Any] | None = None,
    font_cache: DocumentFontCache | None = None,
) -> tuple[int, list[str] | None]:
    import pymupdf.mupdf as mupdf

    findings = find_glyph_evidence(
        page,
        document,
        [[span.get("text", "") for span in _spans([block])] for block in raw_blocks],
        style=False,
        op_cap=op_cap,
        font_records=font_records,
        font_cache=font_cache,
    )
    if not findings.found:
        # Nothing to join: the count is zero, or fails closed.
        return unresolved_block_count(findings, [], frozenset()), None
    try:
        raw = page.get_text("rawdict", flags=0)
        original_blocks = raw.get("blocks", [])
        source_blocks = without_clipped_rawdict_copies(original_blocks)
        applied: set[GlyphKey] = set()
        if findings.replacements:
            applied = _restyle(source_blocks, raw_blocks, findings.replacements)
            if source_blocks is not original_blocks:
                # A caller may supply the original dict view before filtering.
                # Its duplicate characters share replacement keys with their twins.
                applied.update(
                    _restyle(original_blocks, raw_blocks, findings.replacements)
                )
        # Metadata performs the same join without changing its input.
        return (
            unresolved_block_count(findings, source_blocks, applied),
            _recovered_lines(source_blocks, findings.replacements) if applied else None,
        )
    except _inspection_errors(mupdf):
        logger.warning("Unable to inspect rendered glyphs", exc_info=True)
        return findings.suspect_blocks, None


def count_unresolved_glyph_blocks(
    page: Any,
    document: Any,
    raw_blocks: list[dict[str, Any]],
    *,
    op_cap: int | None = None,
    font_records: Sequence[Any] | None = None,
    font_cache: DocumentFontCache | None = None,
) -> int:
    """Count unresolved-glyph blocks without styling any text.

    ``raw_blocks`` is the page's ``get_text("dict")`` block list and is left
    unchanged. The device pass runs only when a block shows a non-text
    character, so the count is positive exactly when the extraction warning's
    would be. If glyph inspection fails, every block with a non-text character
    counts: the reliability warning fails closed. ``op_cap`` aborts the
    device pass past that many vector fill/stroke ops (``None`` runs the
    whole page); an aborted pass fails closed the same way.
    """
    return _inspect(
        page,
        document,
        raw_blocks,
        op_cap=op_cap,
        font_records=font_records,
        font_cache=font_cache,
    )[0]


def inspect_unresolved_glyphs(
    page: Any,
    document: Any,
    raw_blocks: list[dict[str, Any]],
    *,
    op_cap: int | None = None,
    font_records: Sequence[Any] | None = None,
    font_cache: DocumentFontCache | None = None,
) -> tuple[int, list[str] | None]:
    """Count unresolved-glyph blocks and return the text with recoveries applied.

    The count is ``count_unresolved_glyph_blocks``'s. The second item holds
    each line's text with every recovered glyph substituted, or None when no
    recovery applied, so the page's own line text then stands. It comes from
    the read the count already makes: a page without a suspect character
    costs no extra read.
    """
    return _inspect(
        page,
        document,
        raw_blocks,
        op_cap=op_cap,
        font_records=font_records,
        font_cache=font_cache,
    )
