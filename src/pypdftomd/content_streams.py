"""Check whether the streams that draw a page are missing or damaged in the file.

A PDF reader draws whatever a damaged stream still yields and carries on, so a
page can lose its text without an error. :class:`ContentStreamCheck` looks at the
stored data itself: a page's own content streams and the Form XObjects they
draw. Every verdict depends on the file alone, never on which pages were read
before, so it is the same for any split of the pages between workers.

A small file can hold data that expands without end, so the work for one page is
bounded by a fixed budget (:class:`_Budget`). A page that needs more gets no
verdict: reaching the budget is never evidence of damage.
"""

from __future__ import annotations

import logging
import re
import zlib
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

# What the check may read and decode for one page, in bytes. The stored data and the
# output of every filter count byte for byte.
_PAGE_BUDGET = 8 << 20
# What each content stream, filter and distinct drawn name costs besides its
# bytes, so that many tiny ones are bounded as well.
_STEP = 2 << 10
# What each drawing operator costs, however often it repeats a name.
_DRAW = 64
# Findings about streams that several pages share are kept up to this size.
_KEPT_BYTES = 4 << 20
_PIECE = 1 << 20
# How much MuPDF decodes before its messages are read.
_DECODED_PIECE = 1 << 15
_HEADER = 1 << 16

_SPACE = rb"[\x00\t\n\x0c\r ]"
_NAME = rb"[^\x00\t\n\x0c\r ()<>\[\]{}/%]"
_DRAWING = rb"Do(?!" + _NAME + rb")"
_DRAWN_XOBJECT = re.compile(rb"/(" + _NAME + rb"++)" + _SPACE + rb"++" + _DRAWING)
_LEADING_DRAWING = re.compile(_SPACE + rb"*" + _DRAWING)
_LAST_NAME = re.compile(rb"/(" + _NAME + rb"+)" + _SPACE + rb"*\Z")
_CONTENT = re.compile(rb"[^\x00\t\n\x0c\r ]")
# One row of an impossible type may be a stray line end behind the last row.
_READ_FAILURE = re.compile(
    r"read error|premature end|unknown filter|failed to decode"
    r"|unknown png predictor.*\n(?:unknown png predictor|\.\.\. repeated)"
)
# MuPDF also reports a failed allocation while decoding as a read error.
_NO_MEMORY = re.compile(
    r"^system error|malloc \(\d+ bytes\) failed|^library error: .*insufficient memory",
    re.MULTILINE,
)
_OBJECT_START = re.compile(rb"[0-9]\s+obj\b")
_DIRECT_LENGTH = re.compile(rb"/Length\s+([0-9]{1,12})(?![0-9]|\s+[0-9]{1,10}\s+R)")

_FLATE = frozenset({"FlateDecode", "Fl"})
# Filters whose data ends with a marker: MuPDF's decoder and that marker.
_MARKED = {
    "ASCII85Decode": ("fz_open_a85d", b"~>"),
    "A85": ("fz_open_a85d", b"~>"),
    "ASCIIHexDecode": ("fz_open_ahxd", b">"),
    "AHx": ("fz_open_ahxd", b">"),
    "RunLengthDecode": ("fz_open_rld", b"\x80"),
    "RL": ("fz_open_rld", b"\x80"),
}
_BLANKS = b"\x00\t\n\x0c\r "
_ASCII85_END = re.compile(rb"~" + _SPACE + rb"*+>")
# These decode a whole picture at once, in memory that no budget can bound.
_IMAGE_FILTERS = frozenset(
    {"DCTDecode", "DCT", "JPXDecode", "JBIG2Decode", "CCITTFaxDecode", "CCF"}
)


class _NoVerdict(Exception):
    """The page cannot be judged within its budget."""


class MessageMark:
    """A place in PyMuPDF's list of MuPDF messages.

    The public reader joins the whole list, which grows with every page, so the
    list itself is read from the mark on. It is never cleared: a caller of the
    library may still read it.
    """

    def __init__(self) -> None:
        self._store = _stored_messages()
        self._start = len(self._store)

    def new(self) -> list[str]:
        """Return the messages raised since the mark was set."""
        store = _stored_messages()
        # Clearing the messages replaces the list.
        return store[self._start :] if store is self._store else store[:]


class _Budget:
    """The bytes that may still be read and decoded.

    Every read goes through :meth:`read` or :meth:`spend`, so no filter, form or
    name can use more memory or time than the budget allows.
    """

    def __init__(self) -> None:
        self.left = _PAGE_BUDGET

    def spend(self, amount: int) -> None:
        self.left -= amount
        if self.left < 0:
            raise _NoVerdict

    def read(self, stream: Any, size: int = _PAGE_BUDGET + 1) -> bytes:
        """Return the next ``size`` bytes of a MuPDF stream, or all that are left.

        At most one byte is read past the budget.
        """
        mupdf = _mupdf()
        size = min(size, self.left + 1)
        capped = mupdf.fz_open_null_filter(stream, size, stream.fz_tell())
        data: bytes = mupdf.fz_buffer_extract_copy(mupdf.fz_read_all(capped, 1024))
        self.spend(len(data))
        return data


class _Stream(NamedTuple):
    """What the check keeps of one content stream."""

    cost: int
    damaged: bool = False
    names: tuple[bytes, ...] = ()
    blank: bool = True
    # A name and its operator may lie in two streams of a page.
    starts_drawing: bool = False
    last_name: bytes | None = None


def _mupdf() -> Any:
    from pymupdf import mupdf

    return mupdf


def _stored_messages() -> list[str]:
    """Return PyMuPDF's list of messages, complete up to this moment.

    MuPDF holds back a message that repeats the last one, to count it. The flush
    ends that count, so an equal message raised later is listed again.
    """
    import pymupdf

    _mupdf().fz_flush_warnings()
    return pymupdf.JM_mupdf_warnings_store


def _inflate(data: bytes, budget: _Budget) -> bytes | None:
    """Inflate zlib data up to its final block, whatever its checksum.

    More data behind a checksum that does not match means that a damaged block
    was taken for the final one.
    """
    if (
        len(data) < 2
        or int.from_bytes(data[:2]) % 31
        or data[0] & 0x0F != 8
        or data[0] >> 4 > 7
        or data[1] & 0x20
    ):
        return None
    body = zlib.decompressobj(-zlib.MAX_WBITS)
    try:
        decoded = body.decompress(memoryview(data)[2:], budget.left + 1)
    except zlib.error:
        return None
    budget.spend(len(decoded))
    if not body.eof:
        return None
    checksum, behind = body.unused_data[:4], body.unused_data[4:].strip(_BLANKS)
    if behind and int.from_bytes(checksum) != zlib.adler32(decoded):
        return None
    return decoded


def _decode_marked(name: str, data: bytes, budget: _Budget) -> bytes | None:
    """Decode data that ends with a marker, which must be in the data.

    One more marker is added behind the data. A decoder that reads into it did
    not find the data's own. A decoder that stops at a marker although the data
    goes on to another one took a damaged byte for the end.
    """
    mupdf = _mupdf()
    opener, marker = _MARKED[name]
    if marker == b"~>":
        # MuPDF ends the data at any "~", which has no other use.
        end = data.find(b"~")
        if end >= 0 and not _ASCII85_END.match(data, end):
            return None
    source = mupdf.fz_open_buffer(mupdf.fz_new_buffer_from_copied_data(data + marker))
    stream = getattr(mupdf, opener)(source)
    decoded = budget.read(stream)
    read = source.fz_tell()
    if stream.m_internal.error or read > len(data):
        return None
    behind = data[read:].translate(None, _BLANKS)
    if behind.endswith(marker) and behind.replace(marker, b""):
        return None
    return decoded


def _last_stream_end(pdf_path: Path) -> int:
    """Return the offset of the last ``endstream`` in the file, or -1."""
    with pdf_path.open("rb") as file:
        end = file.seek(0, 2)
        while end > 0:
            start = max(end - _PIECE, 0)
            file.seek(start)
            found = file.read(end - start + len(b"endstream") - 1).rfind(b"endstream")
            if found >= 0:
                return start + found
            end = start
    return -1


class ContentStreamCheck:
    """Damage checks for the pages of one open document."""

    def __init__(self, document: Any, pdf_path: Path) -> None:
        self._document = document
        self._pdf_path = pdf_path
        self._streams: dict[int, _Stream] = {}
        self._kept = 0
        self._last_end: int | None = None
        self._optional_content: bool | None = None

    @property
    def _pdf(self) -> Any:
        # Not kept: a second handle would hold the file open after its close.
        return _mupdf().pdf_document_from_fz_document(self._document.this)

    def is_damaged(self, page: Any, *, parse: bool) -> bool:
        """Return whether ``page`` or a stream that draws it is missing or damaged.

        Args:
            page: A page of the document.
            parse: Also parse the streams for syntax errors. A caller that has
                already drawn the page may skip this when MuPDF reported nothing.
                A file with optional content is always parsed, because MuPDF
                skips the forms of a hidden layer without a word.

        Returns:
            bool: False as well when the page needs more than its budget or the
                check itself fails, because neither shows that data is damaged.
        """
        try:
            return self._is_damaged(page, parse=parse or self._has_optional_content())
        except _NoVerdict:
            logger.debug("Page content is too large to check")
        except Exception as error:
            logger.debug("Unable to check page content", exc_info=error)
        return False

    def _is_damaged(self, page: Any, *, parse: bool) -> bool:
        if self._is_lost(page.xref):
            return True
        mupdf = _mupdf()
        budget = _Budget()
        pdf_page = mupdf.pdf_page_from_fz_page(page.this)
        contents = pdf_page.pdf_page_contents()
        parts = [contents]
        if mupdf.pdf_is_array(contents):
            count = mupdf.pdf_array_len(contents)
            budget.spend(count * _STEP)
            parts = [mupdf.pdf_array_get(contents, at) for at in range(count)]
        names: list[bytes] = []
        waiting: bytes | None = None
        for part in parts:
            if not part.m_internal:
                continue
            xref = mupdf.pdf_to_num(part)
            # Object 0 is never in use, and only a numbered object is a stream.
            stream = self._read_stream(xref, budget) if xref else None
            if stream is None or stream.damaged:
                return True
            names += stream.names
            if stream.starts_drawing and waiting is not None:
                names.append(waiting)
            if not stream.blank:
                waiting = stream.last_name
        resources = pdf_page.pdf_page_resources()
        sources = [(resources, contents)]
        forms = self._drawn_forms(names, resources, budget)
        if forms is None:
            return True
        return parse and self._has_syntax_errors(sources + forms)

    def _has_optional_content(self) -> bool:
        if self._optional_content is None:
            mupdf = _mupdf()
            layers = mupdf.pdf_dict_getp(
                mupdf.pdf_trailer(self._pdf), "Root/OCProperties"
            )
            self._optional_content = bool(layers.m_internal)
        return self._optional_content

    def _drawn_forms(
        self, names: list[bytes], resources: Any, budget: _Budget
    ) -> list[tuple[Any, Any]] | None:
        """Return the forms drawn by ``names``, or None when one is damaged.

        Each form comes with the resources it uses: its own, or those of the
        stream that draws it when it has none.
        """
        mupdf = _mupdf()
        forms: list[tuple[Any, Any]] = []
        visited: set[tuple[int, int]] = set()
        # The page's resources belong to object 0, which no form can be.
        pending: list[tuple[Any, int, Any]] = [(names, 0, resources)]
        while pending:
            names, owner, resources = pending.pop()
            table = mupdf.pdf_dict_gets(resources, "XObject")
            for name in names:
                form = mupdf.pdf_dict_get(table, self._name(name))
                xref = mupdf.pdf_to_num(form)
                if not xref:
                    continue
                if self._is_lost(xref):
                    return None
                kind = mupdf.pdf_dict_gets(form, "Subtype")
                if mupdf.pdf_to_name(kind) != "Form":
                    continue
                own = mupdf.pdf_dict_gets(form, "Resources")
                uses = (xref, own) if own.m_internal else (owner, resources)
                if (xref, uses[0]) in visited:
                    continue
                visited.add((xref, uses[0]))
                stream = self._read_stream(xref, budget)
                if stream.damaged:
                    return None
                forms.append((uses[1], form))
                pending.append((stream.names, uses[0], uses[1]))
        return forms

    def _name(self, name: bytes) -> Any:
        """Return the name object that ``name`` spells in a content stream."""
        mupdf = _mupdf()
        spelled = mupdf.fz_new_buffer_from_copied_data(b"/" + name + b" ")
        scratch = mupdf.PdfLexbuf(mupdf.PDF_LEXBUF_SMALL)
        return mupdf.pdf_parse_stm_obj(
            self._pdf, mupdf.fz_open_buffer(spelled), scratch
        )

    def _is_lost(self, xref: int) -> bool:
        """Return whether the file refers to an object it does not hold."""
        mupdf = _mupdf()
        return not mupdf.pdf_dict_len(mupdf.pdf_new_indirect(self._pdf, xref, 0))

    def _read_stream(self, xref: int, budget: _Budget) -> _Stream:
        """Return the findings about a stream and charge their cost to ``budget``.

        A stream is always read within a budget of its own, so that its findings
        and its cost do not depend on the page that asks first.
        """
        found = self._streams.get(xref)
        if found is None:
            own = _Budget()
            try:
                found = self._scan_stream(xref, own)
            except _NoVerdict:
                found = _Stream(0)
            found = found._replace(cost=_PAGE_BUDGET - own.left)
            self._kept += 256 + sum(64 + len(name) for name in found.names)
            self._kept += len(found.last_name or b"")
            if self._kept > _KEPT_BYTES:
                self._streams.clear()
                self._kept = 0
            self._streams[xref] = found
        budget.spend(found.cost)
        return found

    def _scan_stream(self, xref: int, budget: _Budget) -> _Stream:
        mupdf = _mupdf()
        stream = mupdf.pdf_new_indirect(self._pdf, xref, 0)
        budget.spend(_STEP)
        if not mupdf.pdf_is_stream(stream) or self._is_cut(xref):
            return _Stream(0, damaged=True)
        data = self._decoded(xref, stream, budget)
        if data is None:
            return _Stream(0, damaged=True)
        names: dict[bytes, None] = {}
        for match in _DRAWN_XOBJECT.finditer(data):
            budget.spend(_DRAW if match[1] in names else _STEP)
            names[match[1]] = None
        last = _LAST_NAME.match(data, max(data.rfind(b"/"), 0))
        return _Stream(
            0,
            names=tuple(names),
            blank=_CONTENT.search(data) is None,
            starts_drawing=_LEADING_DRAWING.match(data) is not None,
            last_name=last[1] if last else None,
        )

    def _decoded(self, xref: int, stream: Any, budget: _Budget) -> bytes | None:
        """Return the decoded data of a stream, or None when it is damaged."""
        mupdf = _mupdf()
        entry = mupdf.pdf_dict_getsa(stream, "Filter", "F")
        entries = [entry] if entry.m_internal else []
        if mupdf.pdf_is_array(entry):
            count = mupdf.pdf_array_len(entry)
            budget.spend(count * _STEP)
            entries = [mupdf.pdf_array_get(entry, at) for at in range(count)]
        filters = [mupdf.pdf_to_name(entry) for entry in entries]
        if not _IMAGE_FILTERS.isdisjoint(filters):
            budget.spend(_PAGE_BUDGET + 1)
        data, failed = self._read(mupdf.pdf_open_raw_stream_number, xref, budget)
        # Encrypted data that stops inside a block. A filter that got less than
        # all of its data finds that out itself.
        if failed and not (data and filters):
            return None
        # No bytes are no loss: the file states that the stream is empty.
        if not data:
            return data
        if not all(name in _FLATE or name in _MARKED for name in filters):
            return self._decoded_by_mupdf(xref, budget)
        for name in filters:
            decoded = (
                _inflate(data, budget)
                if name in _FLATE
                else _decode_marked(name, data, budget)
            )
            if decoded is None:
                return None
            data = decoded
        if filters and mupdf.pdf_dict_getsa(stream, "DecodeParms", "DP").m_internal:
            return self._decoded_by_mupdf(xref, budget)
        return data

    def _decoded_by_mupdf(self, xref: int, budget: _Budget) -> bytes | None:
        """Decode a stream with MuPDF, or return None when MuPDF cannot."""
        data, failed = self._read(_mupdf().pdf_open_stream_number, xref, budget)
        return None if failed else data

    def _read(self, opener: Any, xref: int, budget: _Budget) -> tuple[bytes, bool]:
        """Read a stream with MuPDF; return its data and whether MuPDF failed on it.

        MuPDF refuses to open a stream whose parameters make no sense, and ends a
        stream at the first data it cannot decode, with no more than a message.
        A lack of memory or a file that cannot be read says nothing about the
        data, so it gives no verdict.
        """
        mupdf = _mupdf()
        mark = MessageMark()
        try:
            stream = opener(self._pdf, xref)
        except (
            mupdf.FzErrorArgument,
            mupdf.FzErrorFormat,
            mupdf.FzErrorGeneric,
            mupdf.FzErrorLimit,
            mupdf.FzErrorSyntax,
            mupdf.FzErrorUnsupported,
        ):
            return b"", True
        data = bytearray()
        while True:
            piece = budget.read(stream, _DECODED_PIECE)
            data += piece
            messages = "\n".join(mark.new())
            if _NO_MEMORY.search(messages):
                raise _NoVerdict
            # Damaged rows can raise a message each, so the first ones are enough.
            if stream.m_internal.error or _READ_FAILURE.search(messages):
                return bytes(data), True
            if len(piece) < _DECODED_PIECE:
                return bytes(data), False

    def _is_cut(self, xref: int) -> bool:
        """Return whether the end of the file cuts this stream."""
        if not self._document.is_repaired:
            return False
        if self._last_end is None:
            self._last_end = _last_stream_end(self._pdf_path)
        start = _mupdf().ll_pdf_cache_object(self._pdf.m_internal, xref).stm_ofs
        if start <= self._last_end:
            return False
        with self._pdf_path.open("rb") as file:
            size = file.seek(0, 2)
            file.seek(max(start - _HEADER, 0))
            header = file.read(min(start, _HEADER))
        owner = 0
        for match in _OBJECT_START.finditer(header):
            owner = match.end()
        length = _DIRECT_LENGTH.search(header, owner)
        return length is None or start + int(length[1]) > size

    def _has_syntax_errors(self, sources: list[tuple[Any, Any]]) -> bool:
        """Parse the page's own streams alone, without fonts' glyph procedures.

        MuPDF parses a Type 3 glyph once per process and reports its errors on
        whichever page draws it first, so messages from drawing the page cannot
        say whose data is bad. What the parse writes is dropped.
        """
        mupdf = _mupdf()
        for resources, contents in sources:
            cookie = mupdf.FzCookie()
            # MuPDF reads this path as "drop the output" on every system. The
            # processor owns the output, so only the processor gets a wrapper.
            nowhere = mupdf.ll_fz_new_output_with_path("/dev/null", 0)
            processor = mupdf.PdfProcessor(
                mupdf.ll_pdf_new_output_processor(nowhere, 0, 0)
            )
            try:
                mupdf.pdf_process_contents(
                    processor, self._pdf, resources, contents, cookie
                )
            finally:
                mupdf.pdf_close_processor(processor)
            if cookie.m_internal.errors:
                return True
        return False


__all__ = ["ContentStreamCheck", "MessageMark"]
