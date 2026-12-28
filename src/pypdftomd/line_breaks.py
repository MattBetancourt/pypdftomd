"""Line-end hyphens: whether a hyphen that ends a line belongs to the word."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final

from pypdftomd.glyphs import strip_script_markup

SOFT_HYPHEN: Final = "\N{SOFT HYPHEN}"
_HYPHENS: Final = ("-", SOFT_HYPHEN)
_WORD = re.compile(r"\w+")
_LETTERS = re.compile(r"[^\W\d_]+")
_LETTERS_BEFORE_HYPHEN = re.compile(r"[^\W\d_]+(?=-\Z)")
_COMPOUND = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
# ``and``, ``or`` or ``to``, alone or before punctuation that ends a clause
# (``and,`` ``to.`` ``or)``); a hyphen or a longer token (``to-day``,
# ``and/or``) is another word.
_SUSPENDING_WORD = re.compile(r"(?:and|or|to)[^\w\-\u00ad\u2010\u2011]*", re.IGNORECASE)
# Shapes that make the unbroken token an address, a path or an option flag.
_ADDRESS = re.compile(
    r"""
    [a-z][a-z0-9+.-]*://            # URL with a scheme
    | \bwww\.
    | \w@\w                         # email address
    | (?<![\w.-])(?:[\w-]++\.)++[a-z]{2,}/  # host name with a path
    | \b10\.\d{4,9}/                # DOI
    | ^\W*?(?:~|\.{1,2}|\b[a-z]:)?[/\\]+\w  # rooted or relative path
    | /.*\.[a-z][a-z0-9]{0,4}\W*$   # path to a file with an extension
    | ^\W*?--[a-z]                  # option flag
    """,
    re.VERBOSE | re.IGNORECASE,
)
# A shorter first part is usually a prefix (``in-``, ``re-``) and a shorter
# second part usually an ending (``-ed``), so neither shows a compound.
_MIN_FIRST_PART: Final = 3
_MIN_SECOND_PART: Final = 4
# Longer letter runs are fused text, not words.
_MAX_FORM_CHARS: Final = 40
# The letters before a line-end hyphen are read from the last characters of
# its token only, which keeps a very long token linear to search.
_KEY_TAIL_CHARS: Final = 64
# Bounds on what one document's scan keeps, far above an ordinary document's
# distinct words.
_MAX_FORMS: Final = 1 << 17
_MAX_BREAKS: Final = 1 << 16
# An address longer than this is recognized by its end only, which bounds the
# pattern's backtracking on fused text.
_MAX_ADDRESS_CHARS: Final = 1024


class LineJoin(Enum):
    """How two wrapped lines meet."""

    SPACE = auto()
    JOIN = auto()
    DROP_HYPHEN = auto()
    KEEP_HYPHEN = auto()


@dataclass(frozen=True, slots=True)
class LineBreakEvidence:
    """What the whole document's words say about its line-end word breaks.

    Each entry is a break's ``(first, second)`` letters in comparison form.
    ``joined`` breaks are spelled without a hyphen elsewhere, ``hyphenated``
    ones with it (or have two known words as parts). Breaks without evidence
    are in neither.
    """

    joined: frozenset[tuple[str, str]] = frozenset()
    hyphenated: frozenset[tuple[str, str]] = frozenset()


NO_LINE_BREAK_EVIDENCE: Final = LineBreakEvidence()


def ends_with_hyphen(text: str) -> bool:
    """Return whether ``text`` ends with a hyphen or a soft hyphen.

    The script markers that wrap a raised or lowered run are not text: a hyphen
    followed by the marker that closes its run still ends the line.
    """
    return strip_script_markup(text).rstrip().endswith(_HYPHENS)


def ends_with_word_break(text: str) -> bool:
    """Return whether ``text`` ends with a hyphen directly after a letter or digit."""
    head = strip_script_markup(text).rstrip()
    return head.endswith(_HYPHENS) and head[-2:-1].isalnum()


def _is_cjk_no_space_char(char: str) -> bool:
    """Return whether ``char`` is a Chinese or Japanese character joined with no space.

    Covers Han ideographs (BMP, Extensions A-I, and CJK Compatibility Ideographs
    Supplement), Hiragana, Katakana, CJK symbols and punctuation (excluding
    ideographic space U+3000), fullwidth punctuation (excluding fullwidth Latin
    letters and digits), and halfwidth Katakana/punctuation. Excludes Latin,
    digits, and all Korean Hangul blocks.
    """
    code = ord(char)
    if code < 0x2E80:
        return False
    return (
        0x2E80 <= code <= 0x2FFF
        or 0x3001 <= code <= 0x303F
        or 0x3040 <= code <= 0x309F
        or 0x30A0 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFE30 <= code <= 0xFE4F
        or 0xFF01 <= code <= 0xFF0F
        or 0xFF1A <= code <= 0xFF20
        or 0xFF3B <= code <= 0xFF40
        or 0xFF5B <= code <= 0xFF60
        or 0xFF61 <= code <= 0xFF9F
        or 0x20000 <= code <= 0x2FA1F
        or 0x30000 <= code <= 0x323AF
    )


class _NoteMarks(dict[int, int]):
    """Map characters that end a letter run to a space, by code point.

    A superscript or subscript (a note mark such as ``²`` or ``ª``) and any
    other alphanumeric that is not a letter are not part of the word they
    follow. Replacing each by a space keeps the text's length.
    """

    def __missing__(self, code: int) -> int:
        char = chr(code)
        ends_run = char.isalnum() and (
            not char.isalpha()
            or unicodedata.decomposition(char).startswith(("<super>", "<sub>"))
        )
        self[code] = 32 if ends_run else code
        return self[code]


_NOTE_MARKS: Final = _NoteMarks()


def _letters_only(text: str) -> str:
    """Return ``text`` with every non-letter alphanumeric replaced by a space."""
    return text if text.isascii() else text.translate(_NOTE_MARKS)


def _composed(text: str) -> str:
    """Return ``text`` with accents composed, so a letter has one spelling."""
    return text if text.isascii() else unicodedata.normalize("NFC", text)


def _comparison_form(text: str) -> str:
    if text.isascii():
        return text.lower()
    plain = text.replace("\N{SOFT HYPHEN}", "")
    return unicodedata.normalize("NFKC", plain).casefold()


def line_join(
    first: str, second: str, evidence: LineBreakEvidence = NO_LINE_BREAK_EVIDENCE
) -> LineJoin:
    """Decide how two lines of one paragraph meet.

    A soft hyphen marks a word break, so it is dropped, unless the broken
    token is an address, path or option or a digit is beside it: then it
    prints as an ordinary hyphen (``KEEP_HYPHEN``, which the caller writes as
    ``-``). A hyphen stays when the broken token is an address, path or
    option, when it stands before ``and``, ``or`` or ``to``, also when
    punctuation follows the word (a suspended compound, which also keeps the
    space), beside a digit, or before a capital that follows a lowercase
    letter. The document's own joined spelling outranks the suspension words
    and the capital rule, and its hyphenated spelling keeps the hyphen. Any
    other broken word is joined. Script markers around a raised or lowered run
    are not read: the lines decide as if the run were plain text.
    """
    if not ends_with_word_break(first):
        if first.isascii() or second.isascii():
            return LineJoin.SPACE
        head = strip_script_markup(first).rstrip()
        tail = strip_script_markup(second).lstrip()
        if (
            head
            and tail
            and _is_cjk_no_space_char(head[-1])
            and _is_cjk_no_space_char(tail[0])
        ):
            return LineJoin.JOIN
        return LineJoin.SPACE
    head = strip_script_markup(first).rstrip()
    tail = strip_script_markup(second).lstrip()
    if not tail[:1].isalnum():
        return LineJoin.SPACE
    token = head.rsplit(None, 1)[-1]
    following = tail.split(None, 1)[0]
    before = _WORD.findall(token)[-1]
    if _ADDRESS.search(f"{token}{following}"[-_MAX_ADDRESS_CHARS:]):
        return LineJoin.KEEP_HYPHEN
    if head[-1] != "-":
        if head[-2].isnumeric() or tail[0].isnumeric():
            return LineJoin.KEEP_HYPHEN
        return LineJoin.DROP_HYPHEN
    if not (before.isalnum() and _WORD.findall(following)[0].isalnum()):
        return LineJoin.SPACE
    pair = _break_letters(token, following)
    if pair in evidence.joined:
        return LineJoin.DROP_HYPHEN
    if _SUSPENDING_WORD.fullmatch(following):
        return LineJoin.SPACE
    if head[-2].isnumeric() or tail[0].isnumeric():
        return LineJoin.KEEP_HYPHEN
    if pair in evidence.hyphenated or (head[-2].islower() and tail[0].isupper()):
        return LineJoin.KEEP_HYPHEN
    return LineJoin.DROP_HYPHEN


def _break_letters(token: str, following: str) -> tuple[str, str] | None:
    """Return the letters on both sides of a break, in comparison form.

    A soft hyphen inside a part is not a letter and does not end the part.
    """
    before = _LETTERS_BEFORE_HYPHEN.search(
        _letters_only(_composed(token).replace(SOFT_HYPHEN, ""))[-_KEY_TAIL_CHARS:]
    )
    after = _LETTERS.match(_letters_only(_composed(following).replace(SOFT_HYPHEN, "")))
    if before is None or after is None:
        return None
    return _comparison_form(before[0]), _comparison_form(after[0])


class LineBreakAccumulator:
    """Collect a document's words and line-end breaks during one read.

    Lines arrive in reading order as ``(page_number, text)``. The two parts of
    a broken word that sit on consecutive lines are not counted as words, so
    breaks never vouch for themselves. The letters that end a line at a hyphen
    and the letters that start a line are also kept apart from the order of
    lines, so a word that wraps in a column drawn row by row still finds the
    document's spelling. A line end whose partner is not on the next line
    sets aside one line start of that word, which is its own fragment. Once a
    bound is reached, further distinct words, breaks or line parts are
    ignored: such a break is decided without evidence.
    """

    def __init__(self) -> None:
        self.failed = False
        self._page = 0
        self._continues = False
        self._before: str | None = None
        self._forms: Counter[str] = Counter()
        self._breaks: Counter[tuple[str, str]] = Counter()
        self._ends: Counter[str] = Counter()
        self._starts: set[str] = set()
        self._line_starts: Counter[str] = Counter()

    def _unpaired(self, word: str) -> None:
        """Count a word that starts a line after a line without a word break."""
        if word in self._line_starts or len(self._line_starts) < _MAX_BREAKS:
            self._line_starts[word] += 1

    def add(self, line: tuple[int, str], /) -> None:
        """Record one structured-text line."""
        page, raw = line
        plain = strip_script_markup(raw).strip()
        composed = _composed(plain).replace(SOFT_HYPHEN, "").strip()
        text = _letters_only(composed)
        if page != self._page:
            self._page = page
            self._continues = False
            self._before = None
        start, end = 0, len(text)
        first = _COMPOUND.match(text)
        if first is not None:
            after = _comparison_form(first[0].split("-", 1)[0])
            if len(self._starts) < _MAX_BREAKS:
                self._starts.add(after)
            if not self._continues and len(after) >= _MIN_FIRST_PART:
                self._unpaired(after)
            if self._continues:
                start = first.end()
                if self._before is not None:
                    pair = (self._before, after)
                    if pair in self._breaks or len(self._breaks) < _MAX_BREAKS:
                        self._breaks[pair] += 1
        self._before = None
        self._continues = ends_with_word_break(plain)
        if self._continues:
            end -= len(composed.rsplit(None, 1)[-1])
            tail = text[end:][-_KEY_TAIL_CHARS:]
            if plain.endswith(SOFT_HYPHEN):
                tail = f"{tail}-"
            letters = _LETTERS_BEFORE_HYPHEN.search(tail)
            if letters is not None:
                self._before = _comparison_form(letters[0])
                if self._before in self._ends or len(self._ends) < _MAX_BREAKS:
                    self._ends[self._before] += 1
        self._count(_comparison_form(text[start : max(start, end)]))

    def _count(self, text: str) -> None:
        for compound in _COMPOUND.findall(text):
            parts = compound.split("-")
            forms = [part for part in parts if len(part) >= _MIN_FIRST_PART]
            forms.extend(
                f"{before}-{after}"
                for before, after in zip(parts, parts[1:], strict=False)
            )
            for form in forms:
                if len(form) <= _MAX_FORM_CHARS and (
                    form in self._forms or len(self._forms) < _MAX_FORMS
                ):
                    self._forms[form] += 1

    def finish(self) -> LineBreakEvidence:
        """Judge the document's breaks by its words.

        The commoner of the joined and the hyphenated form wins and a tie
        joins. With neither form, two parts that are both words of the
        document make a compound, for breaks on consecutive lines. A form
        that splits into a collected line end and a collected line start
        also gives evidence, wherever those lines stand.
        """
        joined: set[tuple[str, str]] = set()
        hyphenated: set[tuple[str, str]] = set()
        for pair in self._breaks:
            self._judge(pair, joined, hyphenated)
        ends, starts = self._ends, self._starts
        for form in self._forms:
            if len(joined) + len(hyphenated) >= _MAX_BREAKS:
                break
            if "-" in form:
                before, _, after = form.partition("-")
                splits = [(before, after)]
            else:
                splits = [(form[:cut], form[cut:]) for cut in range(1, len(form))]
            for pair in splits:
                if pair[0] in ends and pair[1] in starts and pair not in self._breaks:
                    self._judge(pair, joined, hyphenated)
        return LineBreakEvidence(frozenset(joined), frozenset(hyphenated))

    def _could_be_second_half(self, pair: tuple[str, str]) -> int:
        """Count the line starts of a break's second part that may be its own.

        A line end at ``before-`` that no consecutive line completes (a break
        across a page or a column) leaves its second part at a line start
        somewhere else. Those starts are the break's own fragments, not uses
        of the word.
        """
        before, after = pair
        unmatched = self._ends.get(before, 0) - self._breaks.get(pair, 0)
        return min(self._line_starts.get(after, 0), max(unmatched, 0))

    def _judge(
        self,
        pair: tuple[str, str],
        joined: set[tuple[str, str]],
        hyphenated: set[tuple[str, str]],
    ) -> None:
        before, after = pair
        forms = self._forms
        plain = forms.get(before + after, 0)
        compound = forms.get(f"{before}-{after}", 0)
        if plain and plain >= compound:
            joined.add(pair)
        elif compound or (
            len(before) >= _MIN_FIRST_PART
            and len(after) >= _MIN_SECOND_PART
            and before in forms
            and forms.get(after, 0) > self._could_be_second_half(pair)
        ):
            hyphenated.add(pair)


__all__ = [
    "NO_LINE_BREAK_EVIDENCE",
    "SOFT_HYPHEN",
    "LineBreakAccumulator",
    "LineBreakEvidence",
    "LineJoin",
    "ends_with_hyphen",
    "ends_with_word_break",
    "line_join",
]
