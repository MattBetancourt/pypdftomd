"""Font inspection, ToUnicode CMap detection, Type 3 font diagnostics, and name normalization."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

# TeX bold fonts (cmbx, cmb, cmssbx, msbm, eufb, wncyb, ...): PyMuPDF
# reports flags=0/20 without TEXT_FONT_BOLD and names carry no 'bold'
# substring, but weight is encoded as 'b' after the foundry prefix
# (cmr vs cmb/cmbx, msam vs msbm, eufm vs eufb) with a trailing design
# size. Scoped to known TeX prefixes so names like Cambria never match.
_TEX_BOLD_FONT_RE = re.compile(
    r"^(cm|ms|euf|eus|wncy|lasy|stmary|rsfs)([a-z]*?b[a-z]*?)\d*$",
    re.IGNORECASE,
)


def axis_size(trace_size: float | None, dict_size: float) -> float:
    """Return a span's larger text-matrix axis size.

    pdf-inspector sizes text as ``|Tf|`` times the longer text-matrix row.
    MuPDF's ``dict`` size is ``sqrt|det|`` and ``get_texttrace`` reports
    ``|Tf|`` times the first row, so ``max(trace, dict**2 / trace)`` equals
    the peer size when the matrix basis is orthogonal. Shear and ``Tz`` above
    100 are bounded departures. A missing or unusable trace size, or a
    non-positive dict size, returns ``dict_size``.
    """
    if trace_size is None or not (trace_size > 0.0 and dict_size > 0.0):
        return dict_size
    return max(trace_size, dict_size * dict_size / trace_size)


def _origin_key(origin: Any) -> tuple[int, int]:
    return (round(float(origin[0]) * 10.0), round(float(origin[1]) * 10.0))


def read_texttrace_sizes(page: Any) -> dict[tuple[int, int], float]:
    """Read ``get_texttrace`` sizes keyed by each character's origin to 0.1.

    One read per page. Any failure, or an unavailable ``get_texttrace``,
    yields an empty mapping so callers fall back to the ``dict`` size. An
    origin shared by trace spans of different sizes (overprinted text) is
    ambiguous and is left out, so its spans fall back to the ``dict`` size.
    """
    sizes: dict[tuple[int, int], float] = {}
    ambiguous: set[tuple[int, int]] = set()
    try:
        for trace_span in page.get_texttrace():
            size = float(trace_span["size"])
            for char in trace_span["chars"]:
                key = _origin_key(char[2])
                if key in ambiguous:
                    continue
                if sizes.setdefault(key, size) != size:
                    del sizes[key]
                    ambiguous.add(key)
    except Exception:  # noqa: BLE001 - texttrace is advisory; contain any backend failure
        return {}
    return sizes


def span_axis_size(
    trace_sizes: dict[tuple[int, int], float],
    origin: Any,
    dict_size: float,
) -> float:
    """Return :func:`axis_size` for a span whose first character sits at ``origin``."""
    return axis_size(trace_sizes.get(_origin_key(origin)), dict_size)


def normalize_font_name(font: str) -> str:
    """Return canonical normalized font name (lowercase, no leading slash or subset prefix).

    Args:
        font: Raw font name string from a PDF span or font descriptor.

    Returns:
        str: Lowercased font stem stripped of leading '/' and 'XXXXXX+' subset prefixes.
    """
    if not font:
        return ""
    clean = font.lstrip("/")
    if "+" in clean:
        clean = clean.split("+")[-1]
    return clean.lower()


def is_tex_bold_font(font_name: str) -> bool:
    """Return True if a font name marks TeX bold (cmbx10, msbm10, eufb10, ...)."""
    stem = normalize_font_name(font_name)
    return bool(_TEX_BOLD_FONT_RE.match(stem))


def font_has_to_unicode(document: Any, xref: int) -> bool:
    """Return whether a PDF font dictionary has a usable ToUnicode entry.

    Args:
        document: PyMuPDF Document or fitz-compatible object providing
            `xref_get_key`.
        xref: PDF object xref ID for the font dictionary.

    Returns:
        bool: True if the font contains a non-null, usable /ToUnicode mapping,
            False otherwise.
    """
    try:
        key_type, key_value = document.xref_get_key(xref, "ToUnicode")
        return key_type != "null" and key_value not in ("", "null")
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False


def page_type3_font_diagnostics(
    page: Any,
    document: Any,
    *,
    font_records: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Return local diagnostics for Type3 fonts used by one PyMuPDF page.

    Args:
        page: PyMuPDF Page object to inspect for embedded fonts.
        document: PyMuPDF Document object containing the page and font xrefs.
        font_records: Optional pre-fetched result of ``page.get_fonts(full=True)``.
            When ``None`` (the default), queries ``page.get_fonts(full=True)``;
            passing an empty sequence suppresses that fallback call.

    Returns:
        list[dict[str, Any]]: List of diagnostic dictionaries for each Type 3
            font found, containing 'xref', 'name', 'encoding', and
            'has_to_unicode' status. Empty when the font scan is unavailable,
            so already-extracted text is kept rather than dropped.
    """
    try:
        diagnostics = []
        records = page.get_fonts(full=True) if font_records is None else font_records
        for font in records:
            if len(font) <= 2 or "type3" not in str(font[2]).lower():
                continue
            xref = int(font[0])
            diagnostics.append(
                {
                    "xref": xref,
                    "name": str(font[3]) if len(font) > 3 and font[3] else "unnamed",
                    "encoding": str(font[5]) if len(font) > 5 and font[5] else "",
                    "has_to_unicode": font_has_to_unicode(document, xref),
                }
            )
        return diagnostics
    except Exception:  # noqa: BLE001 - font scan is advisory; contain any backend failure
        return []


def page_uses_unsafe_type3_fonts(page: Any, document: Any) -> bool:
    """Return whether a page contains unmapped Type 3 fonts requiring local OCR fallback.

    Args:
        page: PyMuPDF Page object to inspect for fonts.
        document: PyMuPDF Document object containing the page and font xrefs.

    Returns:
        bool: True if the page contains unmapped Type 3 fonts lacking a usable
            ToUnicode mapping, False otherwise.
    """
    return any(
        not font["has_to_unicode"]
        for font in page_type3_font_diagnostics(page, document)
    )


__all__ = [
    "axis_size",
    "read_texttrace_sizes",
    "span_axis_size",
    "is_tex_bold_font",
    "font_has_to_unicode",
    "normalize_font_name",
    "page_type3_font_diagnostics",
    "page_uses_unsafe_type3_fonts",
]
