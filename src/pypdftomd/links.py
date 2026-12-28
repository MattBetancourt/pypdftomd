# MODIFIED / ADAPTED SOURCE NOTICE
# Selected mechanisms translated and modified from liteparse 2.16.0
# (Apache-2.0), commit 9f17a9d979a82eaeae5ab9e8f23fb160ed5d1b8e.
# Upstream source under crates/liteparse/src/:
# extract.rs
# Changes: Rust-to-Python translation; adaptation to pypdftomd's local
# PyMuPDF geometry, region and text models, with local guards.
# See THIRD_PARTY_NOTICES.md for provenance and the complete license.

"""Annotation geometry, original-glyph ownership and late inline serialization."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pypdftomd.glyphs import (
    last_visible_index,
    reopen_script_run,
    replace_last_visible,
    strip_script_markup,
    wrapped_line_break,
    wrapped_line_space,
)
from pypdftomd.line_breaks import SOFT_HYPHEN, ends_with_hyphen
from pypdftomd.page_model import InlineText, LinkAnnotation

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import Word

logger = logging.getLogger(__name__)

_NUMBERS = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")
_BLOCK_PREFIX = re.compile(r"(?: {0,3}(?:>[ \t]?|(?:[-+*]|\d{1,9}[.)]|#{1,6})[ \t]+))+")
_MAX_WORD_CENTER_Y_SPAN = 20.0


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
        or any(unicodedata.category(char) in {"Cc", "Zl", "Zp"} for char in uri)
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
        logger.debug(
            "Link annotation transform setup failed; skipping links",
            exc_info=True,
        )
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
    if not annotations or not words:
        return {}
    # Precompute glyph midpoints and center envelopes once per page.
    normal: list[
        tuple[float, float, float, float, float, tuple[tuple[int, float, float], ...]]
    ] = []
    overflow: list[
        tuple[float, float, float, float, float, tuple[tuple[int, float, float], ...]]
    ] = []
    max_normal_span = 0.0
    for word in words:
        glyphs = tuple(
            (char_id, (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
            for char_id, box in zip(word.char_ids, word.char_bboxes, strict=True)
        )
        if not glyphs:
            continue
        min_cx = min(cx for _, cx, _ in glyphs)
        max_cx = max(cx for _, cx, _ in glyphs)
        min_cy = min(cy for _, _, cy in glyphs)
        max_cy = max(cy for _, _, cy in glyphs)
        height = word.bbox[3] - word.bbox[1]
        entry = (min_cy, max_cy, min_cx, max_cx, height, glyphs)
        if (
            math.isfinite(min_cy)
            and math.isfinite(max_cy)
            and max_cy - min_cy <= _MAX_WORD_CENTER_Y_SPAN
        ):
            span = max_cy - min_cy
            if span > max_normal_span:
                max_normal_span = span
            normal.append(entry)
        else:
            overflow.append(entry)

    normal.sort(key=lambda item: item[0])
    starts = [item[0] for item in normal]

    targets: dict[int, str] = {}
    for annotation in annotations:
        for x0, y0, x1, y1 in annotation.rectangles:
            covered: list[int] = []
            heights: list[float] = []
            if math.isfinite(y0) and math.isfinite(y1):
                eps = max(1.0, abs(y0), max_normal_span) * 1e-12
                lo = bisect_left(starts, y0 - max_normal_span - eps)
                hi = bisect_right(starts, y1)
                candidates = normal[lo:hi]
            else:
                candidates = normal
            for group in (candidates, overflow):
                for min_cy, max_cy, min_cx, max_cx, height, glyphs in group:
                    if max_cx < x0 or min_cx > x1 or max_cy < y0 or min_cy > y1:
                        continue
                    ids = [
                        char_id
                        for char_id, cx, cy in glyphs
                        if x0 <= cx <= x1 and y0 <= cy <= y1
                    ]
                    if ids:
                        covered.extend(ids)
                        heights.append(height)
            if not covered:
                continue
            heights.sort()
            median = heights[len(heights) // 2]
            if median > 0 and y1 - y0 > 1.8 * median:
                continue
            for char_id in covered:
                targets.setdefault(char_id, annotation.uri)
    return targets


def _coalesce_runs(
    runs: Iterable[tuple[str, str | None]],
) -> tuple[tuple[str, str | None], ...]:
    """Coalesce adjacent runs that share the same link target in linear time."""
    merged: list[tuple[str, str | None]] = []
    buf: list[str] = []
    current_target: str | None = None
    has_current = False
    for text, target in runs:
        if not text:
            continue
        if has_current and target == current_target:
            buf.append(text)
        else:
            if has_current:
                merged.append(("".join(buf), current_target))
            buf = [text]
            current_target = target
            has_current = True
    if has_current:
        merged.append(("".join(buf), current_target))
    return tuple(merged)


def join_inline(values: Iterable[InlineText], separator: str = "") -> InlineText:
    runs: list[tuple[str, str | None]] = []
    for value in values:
        if runs and separator:
            runs.append((separator, None))
        runs.extend(value.runs)
    return InlineText(_coalesce_runs(runs))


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
        _coalesce_runs(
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


def _with_hyphen(value: InlineText) -> InlineText:
    """Return ``value`` with its final soft hyphen written as a hyphen."""
    runs = list(value.runs)
    for idx in range(len(runs) - 1, -1, -1):
        text, target = runs[idx]
        if last_visible_index(text) >= 0:
            runs[idx] = (replace_last_visible(text, "-"), target)
            return InlineText(tuple(runs))
    return value


def joined_inline(first: InlineText, second: InlineText, plain: str) -> InlineText:
    """Apply an existing plain join's exact trim and hyphen decision."""
    head = slice_inline(first, 0, len(first.text.rstrip()))
    tail = strip_inline(second)
    if ends_with_hyphen(head.text):
        hyphen = last_visible_index(head.text)
        if plain == replace_last_visible(head.text, "") + tail.text:
            return join_inline(
                (slice_inline(head, 0, hyphen), slice_inline(head, hyphen + 1), tail)
            )
        if plain == head.text + tail.text:
            return join_inline((head, tail))
        if (
            strip_script_markup(head.text).endswith(SOFT_HYPHEN)
            and plain == replace_last_visible(head.text, "-") + tail.text
        ):
            return join_inline((_with_hyphen(head), tail))
    sep = wrapped_line_break(head.text, tail.text)
    if plain == head.text + sep + tail.text:
        if (
            sep
            and head.runs
            and tail.runs
            and head.runs[-1][1] is not None
            and head.runs[-1][1] == tail.runs[0][1]
        ):
            return InlineText(
                _coalesce_runs((*head.runs, (sep, head.runs[-1][1]), *tail.runs))
            )
        return join_inline((head, tail), sep)
    return join_inline((head, tail), wrapped_line_space(head.text, tail.text))


def _trailing_run_token(runs: list[tuple[str, str | None]]) -> str:
    """Return the trailing non-whitespace suffix across accumulated runs."""
    chunks: list[str] = []
    for text, _ in reversed(runs):
        idx = len(text) - 1
        while idx >= 0 and not text[idx].isspace():
            idx -= 1
        if idx >= 0:
            chunks.append(text[idx + 1 :])
            break
        chunks.append(text)
    chunks.reverse()
    return "".join(chunks)


def _trailing_visible_run(runs: list[tuple[str, str | None]]) -> str:
    """Return the trailing run, including preceding text if it holds only script markers."""
    if strip_script_markup(runs[-1][0]):
        return runs[-1][0]
    chunks: list[str] = []
    for text, _ in reversed(runs):
        chunks.append(text)
        if strip_script_markup(text):
            break
    chunks.reverse()
    return "".join(chunks)


def _trailing_visible_index(runs: list[tuple[str, str | None]]) -> int:
    """Return the index of the last run containing non-marker text, or -1."""
    for idx in range(len(runs) - 1, -1, -1):
        if last_visible_index(runs[idx][0]) >= 0:
            return idx
    return -1


def join_wrapped_inlines(
    values: Sequence[InlineText], join_fn: Callable[[str, str], str]
) -> InlineText:
    """Join wrapped paragraph lines in linear time, matching plain dehyphenation."""
    if not values:
        return InlineText()
    runs: list[tuple[str, str | None]] = [
        (text, target) for text, target in values[0].runs if text
    ]
    for following in values[1:]:
        while runs:
            text, target = runs[-1]
            stripped = text.rstrip()
            if stripped:
                if stripped != text:
                    runs[-1] = (stripped, target)
                break
            runs.pop()
        tail_runs: list[tuple[str, str | None]] = [
            (text, target) for text, target in following.runs if text
        ]
        while tail_runs:
            text, target = tail_runs[0]
            stripped = text.lstrip()
            if stripped:
                if stripped != text:
                    tail_runs[0] = (stripped, target)
                break
            tail_runs.pop(0)
        while tail_runs:
            text, target = tail_runs[-1]
            stripped = text.rstrip()
            if stripped:
                if stripped != text:
                    tail_runs[-1] = (stripped, target)
                break
            tail_runs.pop()
        tail_text = "".join(text for text, _ in tail_runs)
        vis_idx = _trailing_visible_index(runs) if runs else -1
        vis_text = runs[vis_idx][0] if vis_idx >= 0 else ""
        has_hyphen = vis_idx >= 0 and ends_with_hyphen(vis_text)
        if (
            runs
            and tail_runs
            and (has_hyphen or not (runs[-1][0].isascii() or tail_runs[0][0].isascii()))
        ):
            suffix = (
                _trailing_run_token(runs) if has_hyphen else _trailing_visible_run(runs)
            )
            joined = join_fn(suffix, tail_text)
            sep = wrapped_line_break(runs[-1][0], tail_runs[0][0])
            if joined == suffix + sep + tail_text:
                if sep:
                    sep_target = runs[-1][1] if runs[-1][1] == tail_runs[0][1] else None
                    runs.append((sep, sep_target))
                runs.extend(tail_runs)
                continue
            if joined == suffix + tail_text:
                runs.extend(tail_runs)
                continue
            if joined == replace_last_visible(suffix, "-") + tail_text and (
                strip_script_markup(suffix).endswith(SOFT_HYPHEN)
            ):
                if vis_idx >= 0:
                    vis_target = runs[vis_idx][1]
                    runs[vis_idx] = (replace_last_visible(vis_text, "-"), vis_target)
                runs.extend(tail_runs)
                continue
            if joined == replace_last_visible(suffix, "") + tail_text:
                if vis_idx >= 0:
                    vis_target = runs[vis_idx][1]
                    if remaining := replace_last_visible(vis_text, ""):
                        runs[vis_idx] = (remaining, vis_target)
                    else:
                        runs.pop(vis_idx)
                runs.extend(tail_runs)
                continue
        if runs and tail_runs:
            runs.append((wrapped_line_space(runs[-1][0], tail_runs[0][0]), None))
        runs.extend(tail_runs)
    return InlineText(_coalesce_runs(runs))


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
    return InlineText(_coalesce_runs(chars))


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
    # A raised or lowered run that crosses a label edge is closed and reopened
    # there, so its tags nest inside the label or outside it.
    carried = ""
    for index, (text, target) in enumerate(groups):
        text, carried = reopen_script_run(text, carried)
        groups[index] = (text, target)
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
