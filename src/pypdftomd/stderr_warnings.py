"""Stderr diagnostics and CLI stream handling.

Routes warnings once — either to configured logging handlers or directly to
stderr when no logging is configured — so diagnostics are never duplicated.
"""

from __future__ import annotations

import errno
import io
import os
import sys
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging
    from collections.abc import Generator
    from typing import Literal, TextIO


CLI_DIAGNOSTICS = ContextVar("cli_diagnostics", default=False)

_WINDOWS_BROKEN_PIPE_WINERRORS = (109, 232)  # ERROR_BROKEN_PIPE, ERROR_NO_DATA


def is_broken_pipe_error(exc: BaseException) -> bool:
    """Return whether ``exc`` indicates a closed pipe on POSIX or Windows.

    On POSIX, writing to or flushing a pipe whose read end is closed raises
    ``BrokenPipeError`` (``errno.EPIPE``). On Windows, UCRT maps Win32
    ``ERROR_NO_DATA`` (232) from ``WriteFile`` on a closed anonymous pipe to
    ``errno.EINVAL``, raising ``OSError(errno.EINVAL, ...)`` instead of
    ``BrokenPipeError``.
    """
    if isinstance(exc, BrokenPipeError):
        return True
    if os.name == "nt" and isinstance(exc, OSError):
        if exc.errno in (errno.EPIPE, errno.EINVAL):
            return True
        if getattr(exc, "winerror", None) in _WINDOWS_BROKEN_PIPE_WINERRORS:
            return True
    return False


def _redirect_buffer_to_devnull(buffer: object) -> None:
    """Point a broken stream buffer's fd at ``os.devnull`` so flushes drain cleanly."""
    fileno = getattr(buffer, "fileno", None)
    if not callable(fileno):
        return
    with suppress(OSError, ValueError):
        fd = fileno()
        if not isinstance(fd, int):
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)


class _BorrowedTextIOWrapper(io.TextIOWrapper):
    """TextIOWrapper that never closes its borrowed underlying buffer on GC.

    If ``detach()`` fails on a broken pipe whose buffer has no ``fileno()``
    (so fd redirection to ``os.devnull`` is a no-op), CPython's ``IOBase.__del__``
    would otherwise call ``close()`` and close ``original``'s underlying buffer.
    """

    def close(self) -> None:
        """Leave the borrowed buffer open for its owner."""


@contextmanager
def utf8_lf_stream(name: Literal["stdout", "stderr"]) -> Generator[None, None, None]:
    """Wrap a byte-backed CLI stream as UTF-8 with LF without closing its buffer."""
    original: TextIO = getattr(sys, name)
    buffer = getattr(original, "buffer", None)
    if buffer is None:
        yield
        return
    try:
        original.flush()
    except OSError as exc:
        if not is_broken_pipe_error(exc):
            raise
        _redirect_buffer_to_devnull(buffer)
    replacement = _BorrowedTextIOWrapper(
        buffer,
        encoding="utf-8",
        errors="backslashreplace",
        newline="\n",
        line_buffering=getattr(original, "line_buffering", False),
        write_through=True,
    )
    setattr(sys, name, replacement)
    try:
        yield
    finally:
        try:
            try:
                replacement.flush()
            except OSError as exc:
                if not is_broken_pipe_error(exc):
                    raise
                _redirect_buffer_to_devnull(buffer)
                try:
                    replacement.flush()
                except OSError as retry_exc:
                    if not is_broken_pipe_error(retry_exc):
                        raise
        finally:
            try:
                try:
                    replacement.detach()
                except OSError as detach_exc:
                    if not is_broken_pipe_error(detach_exc):
                        raise
            finally:
                setattr(sys, name, original)


class _DiscardMessages:
    """Discard MuPDF messages when the CLI has no stderr stream.

    ``pymupdf.set_messages`` falls back to its current destination when given
    ``None`` — the import-time default is ``sys.stdout`` — so an absent stderr
    needs an explicit sink that drops writes instead.
    """

    def write(self, text: str) -> int:
        """Discard ``text`` and report the full length as written."""
        return len(text)

    def flush(self) -> None:
        """Accept flush requests without doing anything."""


class _ClosedConsumerTolerantMessages:
    """Forward MuPDF messages to ``stream`` and drop them once its reader is gone.

    MuPDF reports messages from inside native callbacks, where an exception
    raised by a closed stderr is not propagated cleanly and can corrupt the
    page work in progress. After the first closed-pipe error every later write
    is discarded silently.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._closed = False

    def write(self, text: str) -> int:
        """Forward ``text``; discard it after the consumer closed the stream."""
        if not self._closed:
            try:
                self._stream.write(text)
            except OSError as exc:
                if not is_broken_pipe_error(exc):
                    raise
                self._closed = True
        return len(text)

    def flush(self) -> None:
        """Flush the stream unless its consumer already closed it."""
        if not self._closed:
            try:
                self._stream.flush()
            except OSError as exc:
                if not is_broken_pipe_error(exc):
                    raise
                self._closed = True


@contextmanager
def cli_diagnostics_to_stderr(enabled: bool = True) -> Generator[None, None, None]:
    """Route enabled MuPDF messages to the CLI's UTF-8 stderr for this call."""
    if not enabled:
        yield
        return
    with utf8_lf_stream("stderr"):
        try:
            import pymupdf
        except ImportError:
            yield
            return
        # PyMuPDF exposes a setter without a getter or reset; save the exact
        # prior destination, including caller-supplied streams or None.
        previous = pymupdf._g_out_message
        # The CLI overrides even a destination set by PYMUPDF_MESSAGE for this run.
        # With an absent stderr, None would keep the import-time destination
        # (sys.stdout), so MuPDF library errors are dropped via a discard sink.
        destination: _ClosedConsumerTolerantMessages | _DiscardMessages = (
            _ClosedConsumerTolerantMessages(sys.stderr)
            if sys.stderr is not None
            else _DiscardMessages()
        )
        pymupdf.set_messages(stream=destination)
        token = CLI_DIAGNOSTICS.set(True)
        try:
            yield
        finally:
            CLI_DIAGNOSTICS.reset(token)
            pymupdf._g_out_message = previous


def emit_warning(logger: logging.Logger, msg: str) -> None:
    """Deliver ``msg`` once to configured logging or available stderr.

    A host that configured logging (any handler reachable from ``logger``)
    receives the record through its handlers and nothing is printed. With no
    handlers, as in the CLI and spawned worker processes, the plain message
    is printed to stderr when that stream is available.

    Args:
        logger: Module logger the warning belongs to.
        msg: Warning text, emitted verbatim.
    """
    if logger.hasHandlers():
        logger.warning("%s", msg)
    elif (stderr := sys.stderr) is not None:
        try:
            print(msg, file=stderr)
        except OSError as exc:
            if not is_broken_pipe_error(exc):
                raise


__all__ = [
    "CLI_DIAGNOSTICS",
    "cli_diagnostics_to_stderr",
    "emit_warning",
    "is_broken_pipe_error",
    "utf8_lf_stream",
]
