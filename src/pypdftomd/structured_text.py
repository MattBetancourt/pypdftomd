"""Read MuPDF structured text while preserving each authored drawing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pypdftomd.geometry import bbox_union
from pypdftomd.types import BlockType

if TYPE_CHECKING:
    from collections.abc import Callable


def _has_clipped_spans(blocks: list[dict[str, Any]]) -> bool:
    from pymupdf.mupdf import FZ_STEXT_CLIPPED

    return any(
        span.get("char_flags", 0) & FZ_STEXT_CLIPPED
        for block in blocks
        if isinstance(block, dict)
        and block.get("type", BlockType.TEXT) == BlockType.TEXT
        for line in block.get("lines") or ()
        if isinstance(line, dict)
        for span in line.get("spans") or ()
        if isinstance(span, dict)
    )


def without_clipped_dict_copies(
    blocks: list[dict[str, Any]],
    read_raw_blocks: Callable[[], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Filter a dict view using the same text page's character origins when needed."""
    if not _has_clipped_spans(blocks):
        return blocks

    original = read_raw_blocks()
    raw_blocks = without_clipped_rawdict_copies(original)
    if raw_blocks is original:
        return blocks
    for block in raw_blocks:
        for line in block.get("lines", ()):
            for span in line.get("spans", ()):
                # The raw view is private to this read. Match extractDICT's
                # replacement of lone surrogates as we convert it to text.
                chars = span.pop("chars")
                span["text"] = "".join(
                    "\ufffd" if 0xD800 <= ord(char["c"]) <= 0xDFFF else char["c"]
                    for char in chars
                )
    return raw_blocks


def read_dict_blocks(page: Any, flags: int | None) -> list[dict[str, Any]]:
    """Read the dict view, opening the character view only on clipped pages."""
    if flags is None:
        data = page.get_text("dict")
    else:
        try:
            data = page.get_text("dict", flags=flags)
        except TypeError:
            data = page.get_text("dict")
            flags = None
    return without_clipped_dict_copies(
        data.get("blocks", []),
        lambda: (
            page.get_text("rawdict")
            if flags is None
            else page.get_text("rawdict", flags=flags)
        ).get("blocks", []),
    )


def _character_keys(span: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Return one (character, font, size, origin) key per character of a span."""
    font = span.get("font", "")
    size = span["size"]
    return [
        (char["c"], font, size, tuple(char["origin"])) for char in span.get("chars", [])
    ]


def without_clipped_rawdict_copies(
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop the extra copy MuPDF reports for text drawn in a clip render mode.

    Text drawn with render mode 4, 5 or 6 (fill, stroke or invisible, plus
    clip) comes back as the visible text plus a second copy whose span carries
    ``FZ_STEXT_CLIPPED`` in ``char_flags`` (and ``alpha`` 0); mode 7 text is
    only the flagged copy. A flagged character is dropped only when an
    unflagged twin on the page has the same character, font, size and origin,
    so mode 7 text, which has no unclipped twin, stays. The twins come from one
    set built per page, so the filter is linear and does not depend on line
    order. Unflagged text is never touched: a same-origin redraw or a
    fake-bold overprint keeps both drawings in every mode. A span is wholly
    flagged or wholly unflagged, as PyMuPDF starts a new span whenever
    ``char_flags`` changes, but one flagged span can mix a clip-mode copy with
    mode 7 text on the same baseline (both report the same flags and alpha), so
    the filter works per character. A flagged span left with some characters is
    rebuilt from them (characters, box and origin); one left with none is dropped. A
    line left with no span is dropped, and so is a block left with no line. A
    page with no flagged span is returned as is, before anything is built.
    """
    from pymupdf.mupdf import FZ_STEXT_CLIPPED

    if not _has_clipped_spans(blocks):
        return blocks
    unclipped: set[tuple[Any, ...]] = {
        key
        for block in blocks
        if block.get("type", BlockType.TEXT) != BlockType.IMAGE
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if not span.get("char_flags", 0) & FZ_STEXT_CLIPPED
        for key in _character_keys(span)
    }

    def without_copies(span: dict[str, Any]) -> dict[str, Any] | None:
        """Return the span minus its copied characters, or None if none remain."""
        if not span.get("char_flags", 0) & FZ_STEXT_CLIPPED:
            return span
        chars = span.get("chars", [])
        keys = _character_keys(span)
        kept = [
            char for char, key in zip(chars, keys, strict=True) if key not in unclipped
        ]
        if len(kept) == len(chars):
            return span
        if not kept:
            return None
        return {
            **span,
            "chars": kept,
            "origin": kept[0]["origin"],
            "bbox": bbox_union(char["bbox"] for char in kept),
        }

    result: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("type", BlockType.TEXT) == BlockType.IMAGE:
            result.append(block)
            continue
        block_changed = False
        lines: list[dict[str, Any]] = []
        for line in block.get("lines", []):
            original = line.get("spans", [])
            spans = [
                kept
                for kept in (without_copies(span) for span in original)
                if kept is not None
            ]
            unchanged = len(spans) == len(original) and all(
                kept is span for kept, span in zip(spans, original, strict=True)
            )
            if unchanged:
                lines.append(line)
            else:
                block_changed = True
                if spans:
                    lines.append(
                        {
                            **line,
                            "spans": spans,
                            "bbox": bbox_union(span["bbox"] for span in spans),
                        }
                    )
        if not block_changed:
            result.append(block)
        elif lines:
            result.append(
                {
                    **block,
                    "lines": lines,
                    "bbox": bbox_union(line["bbox"] for line in lines),
                }
            )
    if len(result) == len(blocks) and all(
        kept is block for kept, block in zip(result, blocks, strict=True)
    ):
        return blocks
    return result


_OVERPRINT_MIN_OFFSET_PT: float = 1e-3
_OVERPRINT_MAX_OFFSET_PT: float = 1.5
_OVERPRINT_SIZE_RATIO: float = 0.12


def without_overprint_rawdict_copies(
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop fake-bold overprint spans repeating identical text at a small offset.

    A span is dropped only when an earlier kept span on the page has the same
    font, rounded size, and non-empty stripped text, with a strictly non-zero
    Euclidean origin offset no larger than ``min(1.5, 0.12 * size)`` pt.
    Exact same-origin redraws, different sizes, different fonts, and distant
    repetitions are preserved.
    """
    import math

    seen: dict[
        tuple[str, float, str], dict[tuple[int, int], list[tuple[float, float]]]
    ] = {}

    def _is_overprint(span: dict[str, Any]) -> bool:
        chars = span.get("chars")
        if not chars:
            return False
        text = "".join(char.get("c", "") for char in chars).strip()
        if not text:
            return False
        origin = span.get("origin")
        if not origin or len(origin) < 2:
            return False
        ox, oy = float(origin[0]), float(origin[1])
        if not (math.isfinite(ox) and math.isfinite(oy)):
            return False
        font = str(span.get("font", ""))
        size = float(span.get("size", 0.0))
        key = (font, round(size, 2), text)
        max_offset = min(
            _OVERPRINT_MAX_OFFSET_PT, max(0.0, size * _OVERPRINT_SIZE_RATIO)
        )
        cx = math.floor(ox / _OVERPRINT_MAX_OFFSET_PT)
        cy = math.floor(oy / _OVERPRINT_MAX_OFFSET_PT)
        grid = seen.get(key)
        if grid is not None:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bucket = grid.get((cx + dx, cy + dy))
                    if bucket is None:
                        continue
                    for px, py in bucket:
                        dist = math.hypot(ox - px, oy - py)
                        if _OVERPRINT_MIN_OFFSET_PT < dist <= max_offset:
                            return True
            grid.setdefault((cx, cy), []).append((ox, oy))
        else:
            seen[key] = {(cx, cy): [(ox, oy)]}
        return False

    result: list[dict[str, Any]] = []
    any_changed = False
    for block in blocks:
        if block.get("type", BlockType.TEXT) == BlockType.IMAGE:
            result.append(block)
            continue
        block_changed = False
        lines: list[dict[str, Any]] = []
        for line in block.get("lines", []):
            original = line.get("spans", [])
            kept_spans = [span for span in original if not _is_overprint(span)]
            if len(kept_spans) == len(original):
                lines.append(line)
            else:
                block_changed = True
                any_changed = True
                if kept_spans:
                    lines.append(
                        {
                            **line,
                            "spans": kept_spans,
                            "bbox": bbox_union(span["bbox"] for span in kept_spans),
                        }
                    )
        if not block_changed:
            result.append(block)
        elif lines:
            result.append(
                {
                    **block,
                    "lines": lines,
                    "bbox": bbox_union(line["bbox"] for line in lines),
                }
            )
    return result if any_changed else blocks
