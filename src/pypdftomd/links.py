# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# extract.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# This public port also renames the Python package to pypdftomd.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Annotation geometry, original-glyph ownership and late inline serialization."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pypdftomd.page_model import InlineText, LinkAnnotation

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import Word

_NUMBERS = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_BLOCK_PREFIX = re.compile(r"(?: {0,3}(?:>[ \t]?|(?:[-+*]|\d{1,9}[.)]|#{1,6})[ \t]+))+")


def _numbers(value: tuple[str, str]) -> tuple[float, ...]:
    kind, raw = value
    if kind != "array":
        return ()
    content = raw[1:-1]
    # Reject objects/names/partial numeric matches rather than invent geometry.
    if _NUMBERS.sub("", content).strip():
        return ()
    numbers = tuple(float(item) for item in _NUMBERS.findall(content))
    return numbers if all(math.isfinite(item) for item in numbers) else ()


def _supported_uri(value: tuple[str, str]) -> str | None:
    kind, uri = value
    if (
        kind != "string"
        or not uri.lower().startswith(("http://", "https://"))
        or any(ord(char) < 32 or ord(char) == 127 for char in uri)
    ):
        return None
    try:
        parts = urlsplit(uri)
        if (
            parts.scheme.lower() not in {"http", "https"}
            or not parts.hostname
            or any(char.isspace() or char in '<>\\"{}|^`' for char in parts.netloc)
        ):
            return None
        # A syntactically invalid port is not an absolute usable target.
        _ = parts.port
    except ValueError:
        return None
    return uri


def read_link_annotations(page: Any, document: Any) -> tuple[LinkAnnotation, ...]:
    """Read actual URI actions by annotation xref, failing to readable text.

    ``get_links`` may filter annotations and omit xrefs; its positions are not
    an identity map. The pinned backend's native page transform includes crop,
    UserUnit and rotation; scaled-page derotation puts raw PDF points in text
    coordinates.
    """
    import pymupdf
    import pymupdf.mupdf as mupdf

    try:
        annotations = page.annot_xrefs()
        matrix = mupdf.FzMatrix()
        box = mupdf.FzRect(mupdf.FzRect.Fixed_UNIT)
        mupdf.pdf_page_transform(page._pdf_page(), box, matrix)
        # Public derotation uses unscaled crop dimensions, whereas both the
        # native transform and extracted glyphs include UserUnit. Normalize the
        # inverse rotation against the actual scaled page bounds instead.
        derotation = pymupdf.Matrix(-page.rotation)
        unrotated = page.rect * derotation
        derotation.e, derotation.f = -unrotated.x0, -unrotated.y0
        transform = pymupdf.Matrix(pymupdf.JM_py_from_matrix(matrix)) * derotation
    except Exception:
        return ()
    links: list[LinkAnnotation] = []
    for xref, _, _ in annotations:
        try:
            if document.xref_get_key(xref, "Subtype") != ("name", "/Link"):
                continue
            if document.xref_get_key(xref, "A/S") != ("name", "/URI"):
                continue
            uri = _supported_uri(document.xref_get_key(xref, "A/URI"))
            if uri is None:
                continue
            quads = _numbers(document.xref_get_key(xref, "QuadPoints"))
            groups = [quads[index : index + 8] for index in range(0, len(quads) - 7, 8)]
            rectangles: list[BBox] = []
            for group in groups:
                points = [
                    pymupdf.Point(group[index], group[index + 1]) * transform
                    for index in range(0, 8, 2)
                ]
                xs, ys = [point.x for point in points], [point.y for point in points]
                rect = (min(xs), min(ys), max(xs), max(ys))
                if rect[2] > rect[0] and rect[3] > rect[1]:
                    rectangles.append(rect)
            if not rectangles:
                raw = _numbers(document.xref_get_key(xref, "Rect"))
                if len(raw) == 4:
                    rect = pymupdf.Rect(raw) * transform
                    if rect.is_valid and not rect.is_empty:
                        rectangles.append((rect.x0, rect.y0, rect.x1, rect.y1))
            if rectangles:
                links.append(LinkAnnotation(xref, uri, tuple(rectangles)))
        except Exception:
            # One malformed annotation must not discard a native page or stop
            # inspection of later valid annotations.
            continue
    return tuple(links)


def glyph_targets(
    annotations: Sequence[LinkAnnotation], words: Sequence[Word]
) -> dict[int, str]:
    """Port peer gather/height/first-target guards with glyph-center admission."""
    targets: dict[int, str] = {}
    for annotation in annotations:
        for x0, y0, x1, y1 in annotation.rectangles:
            covered: list[int] = []
            heights: list[float] = []
            for word in words:
                ids = [
                    char_id
                    for char_id, box in zip(
                        word.char_ids, word.char_bboxes, strict=True
                    )
                    if x0 <= (box[0] + box[2]) / 2 <= x1
                    and y0 <= (box[1] + box[3]) / 2 <= y1
                ]
                if ids:
                    covered.extend(ids)
                    heights.append(word.bbox[3] - word.bbox[1])
            if not covered:
                continue
            heights.sort()
            median = heights[len(heights) // 2]
            if median > 0 and y1 - y0 > 1.8 * median:
                continue
            for char_id in covered:
                targets.setdefault(char_id, annotation.uri)
    return targets


def join_inline(values: Iterable[InlineText], separator: str = "") -> InlineText:
    runs: list[tuple[str, str | None]] = []
    for value in values:
        if runs and separator:
            runs.append((separator, None))
        runs.extend(value.runs)
    return InlineText(tuple(runs))


def word_inline(
    word: Word, *, staged: bool = False, char_ids: tuple[int, ...] | None = None
) -> InlineText:
    """Use retained decoded glyph strings, never split an expansion by width."""
    texts = word.staged_glyph_texts if staged else word.glyph_texts
    if not texts or len(texts) != len(word.char_ids):
        return InlineText(
            (
                (
                    word.staged_text
                    if staged and word.staged_text is not None
                    else word.text,
                    None,
                ),
            )
        )
    allowed = None if char_ids is None else frozenset(char_ids)
    targets = word.glyph_targets or (None,) * len(texts)
    return InlineText(
        tuple(
            (text, target)
            for char_id, text, target in zip(word.char_ids, texts, targets, strict=True)
            if allowed is None or char_id in allowed
        )
    )


def slice_inline(
    value: InlineText, start: int = 0, stop: int | None = None
) -> InlineText:
    limit = len(value.text) if stop is None else stop
    offset = 0
    runs: list[tuple[str, str | None]] = []
    for text, target in value.runs:
        left, right = max(0, start - offset), min(len(text), limit - offset)
        if left < right:
            runs.append((text[left:right], target))
        offset += len(text)
    return InlineText(tuple(runs))


def strip_inline(value: InlineText) -> InlineText:
    return slice_inline(
        value, len(value.text) - len(value.text.lstrip()), len(value.text.rstrip())
    )


def joined_inline(first: InlineText, second: InlineText, plain: str) -> InlineText:
    """Apply an existing plain join's exact trim and hyphen deletion."""
    head = slice_inline(first, 0, len(first.text.rstrip()))
    tail = strip_inline(second)
    if head.text.endswith("-") and plain == head.text[:-1] + tail.text:
        return join_inline((slice_inline(head, 0, len(head.text) - 1), tail))
    return join_inline((head, tail), " ")


def normalize_cell(value: InlineText) -> InlineText:
    """Collapse whitespace globally, retaining spaces across target boundaries."""
    chars: list[tuple[str, str | None]] = []
    pending = False
    for text, target in value.runs:
        for char in text:
            if char.isspace():
                pending = bool(chars)
            else:
                if pending:
                    chars.append((" ", None))
                chars.append((char, target))
                pending = False
    return InlineText(tuple(chars))


_INLINE_ESCAPES = frozenset("\\|`*_~[]<>&")


def _escape(text: str) -> str:
    """Escape inline-significant punctuation and bare URL autolink openers."""
    output: list[str] = []
    for index, char in enumerate(text):
        # Bare URL autolinks otherwise consume later backslash escapes as text.
        autolink_start = (
            char == ":"
            and text[max(0, index - 5) : index]
            .lower()
            .endswith(("http", "https", "ftp"))
        ) or (char == "." and text[max(0, index - 3) : index].lower() == "www")
        if (
            char in _INLINE_ESCAPES
            or autolink_start
            or (char == "!" and text[index + 1 : index + 2] == "[")
        ):
            output.append("\\")
        output.append(char)
    return "".join(output)


def render_inline(value: InlineText, *, literal: bool = False) -> str:
    """Escape source inline text before inserting generated link markup.

    Prose block prefixes remain outside generated anchors, including when a PDF
    annotation covers the marker. All other source runs stay literal so their
    punctuation cannot capture generated markup. Table cells have no prefixes.
    The link-free path retains the existing output bytes.
    """
    if not value.linked:
        return value.text
    prefix = ""
    if not literal and (match := _BLOCK_PREFIX.match(value.text)) is not None:
        prefix = match.group()
        value = slice_inline(value, match.end())
    groups: list[tuple[str, str | None]] = []
    runs = list(value.runs)
    # Display separators between equal targets belong to the same label.
    for index, (text, target) in enumerate(runs):
        if target is None and text.isspace() and groups and groups[-1][1] is not None:
            following = next((uri for raw, uri in runs[index + 1 :] if raw), None)
            if following == groups[-1][1]:
                target = following
        if groups and groups[-1][1] == target:
            prior, _ = groups[-1]
            groups[-1] = (prior + text, target)
        else:
            groups.append((text, target))
    output: list[str] = [prefix]
    for index, (text, target) in enumerate(groups):
        if target is None:
            piece = _escape(text)
            following = groups[index + 1][1] if index + 1 < len(groups) else None
            if piece.endswith("!") and following is not None:
                piece = f"{piece[:-1]}\\!"
            output.append(piece)
        else:
            label = _escape(text)
            # Preserve existing percent escapes and URI case. These characters
            # cannot appear literally in an angle-form GFM destination/table.
            # GFM decodes character references in destinations once: quote each
            # raw ampersand at the Markdown layer without changing the URI.
            encoded = "".join(
                f"%{ord(char):02X}"
                if char in ' <>|\\"'
                else "&amp;"
                if char == "&"
                else char
                for char in target
            )
            output.append(f"[{label}](<{encoded}>)")
    return "".join(output)
