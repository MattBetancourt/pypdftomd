"""Line and word formation: decoded line text, typography and words from characters."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from pypdftomd.fonts import is_tex_bold_font
from pypdftomd.glyphs import (
    TEX_CM_MATH_SYMBOLS_BUG_MAP,
    to_subscript,
    to_superscript,
)
from pypdftomd.links import glyph_targets
from pypdftomd.page_model import PageText, TextLine, Word

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox
    from pypdftomd.page_model import Char, PageGeometry, Script, Span

#: Gap, in the line's median glyph height, below which two adjacent glyphs
#: belong to one word. Matches pdfminer's default ``word_margin`` (0.1 of the
#: character size), well under a word space (about 0.25em). MuPDF character
#: boxes span ascender to descender (about 1.2em), so on them it is about 0.12em.
WORD_GAP_EM: Final = 0.1
_TEXCM_FONT: Final = "texcmmathssymbols"
_BOLD_NAME_PARTS: Final = ("bold", "black", "heavy", "semibold", "bld")
_PROSE_WORD_RE: Final = re.compile(r"[^\W\d_]{2,}")
_MAX_SCRIPT_NON_WS_CHARS: Final = 24
_MAX_SPACED_SCRIPT_NON_WS_CHARS: Final = 16


@dataclass(frozen=True, slots=True)
class SpanRun:
    """One source span's text and the geometry its line decoding reads."""

    text: str
    font: str
    size: float
    flags: int
    origin_y: float
    bbox: BBox
    visible_char_count: int | None = None


@dataclass(frozen=True, slots=True)
class LineDecoding:
    """A decoded line's text and typography; ``scripts`` has one entry per run."""

    text: str
    size: float
    baseline: float
    font: str
    any_bold: bool
    all_bold: bool
    all_italic: bool
    scripts: tuple[Script, ...]


def decode_glyph_text(text: str, font: str) -> str:
    """Remap the misnamed glyphs of a ``TeXCMMathsSymbols`` subset font.

    After the ``ABCDEF+`` subset prefix, a BaseFont equal to
    ``TeXCMMathsSymbols`` (case-insensitive, plural only) has its decoded text
    remapped one character to one through ``TEX_CM_MATH_SYMBOLS_BUG_MAP``,
    whether or not the font carries a ToUnicode. Other fonts pass unchanged.
    """
    if not _is_texcm_font(font):
        return text
    return _remap_texcm_text(text)


def _is_texcm_font(font: str) -> bool:
    """Whether a BaseFont is ``TeXCMMathsSymbols`` after its subset prefix."""
    return font.rsplit("+", 1)[-1].lower() == _TEXCM_FONT


def _remap_texcm_text(text: str) -> str:
    """Remap ``TeXCMMathsSymbols`` glyph text one character to one."""
    return "".join(TEX_CM_MATH_SYMBOLS_BUG_MAP.get(char, char) for char in text)


def script_text(text: str, script: Script) -> str:
    """Map text to Unicode superscript or subscript forms where they exist."""
    if script == "super":
        return to_superscript(text)
    if script == "sub":
        return to_subscript(text)
    return text


def is_bold_font(font: str, flags: int) -> bool:
    """Whether a span's font flags or name mark it bold."""
    if flags & 16:  # pymupdf.TEXT_FONT_BOLD
        return True
    return _is_bold_name(font)


@lru_cache(maxsize=1024)
def _is_bold_name(font: str) -> bool:
    name = font.lower()
    return any(part in name for part in _BOLD_NAME_PARTS) or is_tex_bold_font(font)


def is_italic_font(font: str, flags: int) -> bool:
    """Whether a span's font flags or name mark it italic."""
    if flags & 2:  # pymupdf.TEXT_FONT_ITALIC
        return True
    return _is_italic_name(font)


@lru_cache(maxsize=1024)
def _is_italic_name(font: str) -> bool:
    name = font.lower()
    return "italic" in name or "oblique" in name


def _is_script_eligible(text: str) -> bool:
    """Whether a run's text is a short script token rather than prose.

    Empty/whitespace runs, multi-word alphabetic prose (two or more
    whitespace-separated tokens containing multi-letter words), and long runs
    stay base text so mixed-size headers, footers, or clauses beside tall
    delimiters are not converted into Unicode sub/superscripts. Short math
    (including punctuation-delimited formulas), chemical, citation, and
    ordinal tokens remain eligible.
    """
    stripped = text.strip()
    if not stripped:
        return False
    prose_tokens = sum(bool(_PROSE_WORD_RE.search(token)) for token in stripped.split())
    if prose_tokens >= 2:
        return False
    non_ws = sum(not char.isspace() for char in stripped)
    if non_ws > _MAX_SCRIPT_NON_WS_CHARS:
        return False
    return not (
        non_ws > _MAX_SPACED_SCRIPT_NON_WS_CHARS
        and any(char.isspace() for char in stripped)
    )


def _run_script(
    run: SpanRun,
    dominant_size: float,
    baseline: float,
    dominant_center_y: float,
    dominant_y1: float,
    threshold: float,
) -> Script:
    if not _is_script_eligible(run.text):
        return "base"
    center_y = (run.bbox[1] + run.bbox[3]) / 2.0
    smaller = run.size < dominant_size * 0.95
    if bool(run.flags & 1) or (
        smaller
        and (
            run.origin_y < baseline - threshold
            or center_y < dominant_center_y - threshold
        )
    ):
        return "super"
    if smaller and (
        run.origin_y > baseline + threshold or run.bbox[3] > dominant_y1 + threshold
    ):
        return "sub"
    return "base"


def decode_runs(runs: Sequence[SpanRun]) -> LineDecoding | None:
    """Decode one source line's span runs; None when no text remains.

    The dominant size is the largest run size. A smaller script-eligible run
    sits as a superscript when its baseline or vertical centre is raised above
    the dominant runs' by more than a tenth of that size (at least 0.5pt), or
    as a subscript when its baseline or bottom edge descends below theirs by
    more than that threshold; MuPDF's superscript flag also marks an eligible
    run. Empty/whitespace runs and multi-word or long prose runs stay base
    text. Scripted runs lose leading whitespace. The line text is stripped and
    its space and tab runs collapsed.
    """
    if not runs:
        return None
    dominant_size = max((run.size for run in runs), default=10.0)
    dominant_runs = [run for run in runs if run.size >= dominant_size * 0.9]
    return _decode_runs(runs, dominant_size, dominant_runs)


def decode_owned_runs(runs: Sequence[SpanRun]) -> LineDecoding | None:
    """Decode staged text using original-character-weighted dominant evidence.

    Size keys are rounded to 0.01pt and ties favor the larger key. Only runs
    at that key supply baseline/centre evidence; a decorative larger run
    cannot replace that evidence. Font repairs and real script inference use
    the same decoder as the legacy path. ``visible_char_count`` retains original
    character multiplicity when a glyph decodes to several code points. A run
    whose baseline is shifted from the largest runs' by more than the legacy
    threshold stays a script however many characters it holds, so a long
    raised or lowered run beside one larger base glyph is not mistaken for the
    base; centre-only offsets (shared baseline) defer to the weighted evidence.
    """
    if not runs:
        return None
    weights: dict[float, int] = {}
    for run in runs:
        count = (
            run.visible_char_count
            if run.visible_char_count is not None
            else sum(not char.isspace() for char in run.text)
        )
        if count:
            key = round(run.size, 2)
            weights[key] = weights.get(key, 0) + count
    if not weights:
        return None
    dominant_size = max(weights, key=lambda size: (weights[size], size))
    dominant_runs = [run for run in runs if round(run.size, 2) == dominant_size]
    # Only runs holding visible text can be the larger base the legacy decoder
    # measures a shift against; a lone larger space run is not base evidence.
    visible = [(index, run) for index, run in enumerate(runs) if run.text.strip()]
    shifted: dict[int, Script] = {}
    if visible and max(run.size for _, run in visible) >= dominant_size * 1.05:
        legacy = decode_runs([run for _, run in visible])
        if legacy is not None:
            limit = max(0.5, legacy.size * 0.1)
            shifted = {
                index: script
                for (index, run), script in zip(visible, legacy.scripts, strict=True)
                if script != "base" and abs(run.origin_y - legacy.baseline) > limit
            }
    return _decode_runs(runs, dominant_size, dominant_runs, shifted)


def _decode_runs(
    runs: Sequence[SpanRun],
    dominant_size: float,
    dominant_runs: Sequence[SpanRun],
    forced: dict[int, Script] | None = None,
) -> LineDecoding | None:
    """Apply shared glyph repair/script rules to a chosen size population.

    ``forced`` maps run indexes to scripts that replace a ``"base"`` inference.
    """
    baseline = dominant_runs[0].origin_y if dominant_runs else runs[0].origin_y
    dominant_y0 = min(run.bbox[1] for run in dominant_runs) if dominant_runs else 0.0
    dominant_y1 = max(run.bbox[3] for run in dominant_runs) if dominant_runs else 0.0
    dominant_center_y = (dominant_y0 + dominant_y1) / 2.0
    threshold = max(0.5, dominant_size * 0.1)

    scripts: list[Script] = []
    parts: list[str] = []
    for index, run in enumerate(runs):
        script = _run_script(
            run, dominant_size, baseline, dominant_center_y, dominant_y1, threshold
        )
        if script == "base" and forced and _is_script_eligible(run.text):
            script = forced.get(index, script)
        scripts.append(script)
        if not run.text:
            continue
        decoded = decode_glyph_text(run.text, run.font)
        if script != "base":
            decoded = script_text(decoded.lstrip(), script)
        parts.append(decoded)

    text = re.sub(r"[ \t]+", " ", "".join(parts).strip())
    if not text:
        return None
    text_runs = [run for run in runs if run.text.strip()]
    any_bold = any(is_bold_font(run.font, run.flags) for run in text_runs)
    # Dominant-span font and baseline let same-row fragments (a section
    # number set at a tab stop before its title) be matched by typography.
    font = next(
        (run for run in dominant_runs if run.text.strip()),
        (dominant_runs or runs)[0],
    ).font
    return LineDecoding(
        text=text,
        size=dominant_size,
        baseline=baseline,
        font=font,
        any_bold=any_bold,
        all_bold=any_bold
        and all(is_bold_font(run.font, run.flags) for run in text_runs),
        all_italic=bool(text_runs)
        and all(is_italic_font(run.font, run.flags) for run in text_runs),
        scripts=tuple(scripts),
    )


@dataclass(frozen=True, slots=True)
class _Glyph:
    """A character with its decoded text, span and run script."""

    text: str
    bbox: BBox
    span: Span
    script: Script
    char_id: int
    staged_text: str
    staged_script: Script = "base"


def _script_chars(
    chars: list[tuple[int, Char]], script: Script
) -> list[tuple[int, Char]]:
    """A scripted run's characters without its leading whitespace.

    Mirrors :func:`decode_runs`, which strips that whitespace so the run joins
    the base text it is set against.
    """
    if script == "base":
        return chars
    start = 0
    while start < len(chars) and chars[start][1].text.isspace():
        start += 1
    return chars[start:]


def _word_groups(glyphs: list[_Glyph], *, horizontal: bool) -> list[list[_Glyph]]:
    """Split one line's glyphs at whitespace and, on horizontal lines, at word gaps.

    A change of staged script (a raised or lowered run beside base text) never
    splits on a gap: the run belongs to the word it is set against.
    """
    visible = [glyph for glyph in glyphs if not glyph.text.isspace()]
    gap_limit = (
        WORD_GAP_EM
        * statistics.median(glyph.bbox[3] - glyph.bbox[1] for glyph in visible)
        if horizontal and visible
        else 0.0
    )
    groups: list[list[_Glyph]] = []
    current: list[_Glyph] = []
    for glyph in glyphs:
        if glyph.text.isspace():
            if current:
                groups.append(current)
                current = []
            continue
        if (
            current
            and horizontal
            and glyph.bbox[0] - current[-1].bbox[2] >= gap_limit
            and glyph.staged_script == current[-1].staged_script
        ):
            groups.append(current)
            current = []
        current.append(glyph)
    if current:
        groups.append(current)
    return groups


def _word(word_id: int, line_id: int, glyphs: list[_Glyph]) -> Word:
    scripts: set[Script] = {glyph.script for glyph in glyphs}
    run_span_ids: list[int] = []
    run_staged: list[list[str]] = []
    run_char_ids: list[list[int]] = []
    run_scripts: list[Script] = []
    # Typography depends on the span only, so it is read once per distinct span.
    word_spans: dict[int, Span] = {}
    x0, y0, x1, y1 = glyphs[0].bbox
    for glyph in glyphs:
        span = glyph.span
        if run_span_ids and run_span_ids[-1] == span.id:
            run_staged[-1].append(glyph.staged_text)
            run_char_ids[-1].append(glyph.char_id)
        else:
            run_span_ids.append(span.id)
            run_staged.append([glyph.staged_text])
            run_char_ids.append([glyph.char_id])
            run_scripts.append(glyph.staged_script)
            if span.id not in word_spans:
                word_spans[span.id] = span
        # Strict comparisons keep the first extremum, as min() and max() do.
        gx0, gy0, gx1, gy1 = glyph.bbox
        if gx0 < x0:
            x0 = gx0
        if gy0 < y0:
            y0 = gy0
        if gx1 > x1:
            x1 = gx1
        if gy1 > y1:
            y1 = gy1
    distinct_spans = word_spans.values()
    return Word(
        id=word_id,
        line_id=line_id,
        text="".join(glyph.text for glyph in glyphs),
        bbox=(x0, y0, x1, y1),
        char_bboxes=tuple(glyph.bbox for glyph in glyphs),
        size=max(span.size for span in distinct_spans),
        bold=all(is_bold_font(span.font, span.flags) for span in distinct_spans),
        italic=all(is_italic_font(span.font, span.flags) for span in distinct_spans),
        script=scripts.pop() if len(scripts) == 1 else "mixed",
        char_ids=tuple(glyph.char_id for glyph in glyphs),
        staged_text="".join(glyph.staged_text for glyph in glyphs),
        span_runs=tuple(
            (span_id, "".join(staged), tuple(char_ids))
            for span_id, staged, char_ids in zip(
                run_span_ids, run_staged, run_char_ids, strict=True
            )
        ),
        run_scripts=tuple(run_scripts),
        glyph_texts=tuple(glyph.text for glyph in glyphs),
        staged_glyph_texts=tuple(glyph.staged_text for glyph in glyphs),
    )


def build_text(geometry: PageGeometry) -> PageText:
    """Form a page's words and decoded lines from its characters.

    Lines follow MuPDF's source lines; a line that decodes to no text yields no
    line and no words. Line text and typography come from :func:`decode_runs`.
    Each character is decoded like its run, then words form over the line's
    characters in source order: whitespace characters separate words, and on
    horizontal lines so does a gap of at least ``WORD_GAP_EM`` times the median
    height of the line's visible characters. Other directions split at
    whitespace only. A word never crosses a source line and keeps every
    character box.
    """
    spans_by_line: dict[int, list[Span]] = {}
    for span in geometry.spans:
        spans_by_line.setdefault(span.line_id, []).append(span)
    chars_by_span: dict[int, list[tuple[int, Char]]] = {}
    for char_id, char in enumerate(geometry.chars):
        chars_by_span.setdefault(char.span_id, []).append((char_id, char))

    words: list[Word] = []
    lines: list[TextLine] = []
    for source in geometry.lines:
        spans = spans_by_line.get(source.id, [])
        runs = [
            SpanRun(
                text="".join(char.text for _, char in chars_by_span.get(span.id, [])),
                font=span.font,
                size=span.size,
                flags=span.flags,
                origin_y=span.origin[1],
                bbox=span.bbox,
                visible_char_count=sum(
                    bool(char.text.strip())
                    for _, char in chars_by_span.get(span.id, [])
                ),
            )
            for span in spans
        ]
        # Compute the parallel owned view from original runs before the legacy
        # maximum-run script choice can rewrite their text.
        owned_decoding = decode_owned_runs(runs)
        decoding = decode_runs(runs)
        if decoding is None:
            continue
        owned_scripts = (
            owned_decoding.scripts if owned_decoding is not None else decoding.scripts
        )
        glyphs: list[_Glyph] = []
        for span, script, owned_script in zip(
            spans, decoding.scripts, owned_scripts, strict=True
        ):
            texcm = _is_texcm_font(span.font)
            for char_id, char in _script_chars(
                chars_by_span.get(span.id, []), owned_script
            ):
                decoded = _remap_texcm_text(char.text) if texcm else char.text
                if text := script_text(decoded, script):
                    glyphs.append(
                        _Glyph(
                            text,
                            char.bbox,
                            span,
                            script,
                            char_id,
                            script_text(decoded, owned_script),
                            owned_script,
                        )
                    )
        first_word_id = len(words)
        dir_x, dir_y = source.direction
        horizontal = abs(dir_x - 1.0) < 1e-3 and abs(dir_y) < 1e-3
        for group in _word_groups(glyphs, horizontal=horizontal):
            words.append(_word(len(words), source.id, group))
        lines.append(
            TextLine(
                id=source.id,
                source_block=source.block_no,
                bbox=source.bbox,
                baseline=decoding.baseline,
                size=decoding.size,
                text=decoding.text,
                font=decoding.font,
                any_bold=decoding.any_bold,
                all_bold=decoding.all_bold,
                all_italic=decoding.all_italic,
                word_ids=tuple(range(first_word_id, len(words))),
            )
        )
    if geometry.links:
        targets = glyph_targets(geometry.links, words)
        words = [
            replace(
                word,
                glyph_targets=tuple(targets.get(char_id) for char_id in word.char_ids),
            )
            for word in words
        ]
    return PageText(words=tuple(words), lines=tuple(lines))


__all__ = [
    "WORD_GAP_EM",
    "LineDecoding",
    "SpanRun",
    "build_text",
    "decode_glyph_text",
    "decode_owned_runs",
    "decode_runs",
    "is_bold_font",
    "is_italic_font",
    "script_text",
]
