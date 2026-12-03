"""Stderr diagnostics and CLI stream handling.

A warning used to be both logged and printed. With no logging configured,
Python's last-resort handler also writes WARNING records to stderr, so every
warning reached stderr twice (and twice again for hosts that log to stderr).
"""

from __future__ import annotations

import io
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import logging
    from collections.abc import Iterator
    from typing import Literal, TextIO


CLI_DIAGNOSTICS = ContextVar("cli_diagnostics", default=False)


@contextmanager
def utf8_lf_stream(name: Literal["stdout", "stderr"]) -> Iterator[None]:
    """Wrap a byte-backed CLI stream as UTF-8 with LF without closing its buffer."""
    original: TextIO = getattr(sys, name)
    buffer = getattr(original, "buffer", None)
    if buffer is None:
        yield
        return
    original.flush()
    replacement = io.TextIOWrapper(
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
            replacement.flush()
        finally:
            replacement.detach()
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


@contextmanager
def cli_diagnostics_to_stderr(enabled: bool = True) -> Iterator[None]:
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
        # PyMuPDF 1.27.2.3 has a public setter but no getter or reset. Save
        # the exact destination, including caller-supplied streams or None.
        previous = pymupdf._g_out_message
        # The CLI overrides even a destination set by PYMUPDF_MESSAGE for this run.
        # With an absent stderr, None would keep the import-time destination
        # (sys.stdout), so MuPDF library errors are dropped via a discard sink.
        destination: TextIO | _DiscardMessages = (
            sys.stderr if sys.stderr is not None else _DiscardMessages()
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
        print(msg, file=stderr)


__all__ = [
    "CLI_DIAGNOSTICS",
    "cli_diagnostics_to_stderr",
    "emit_warning",
    "utf8_lf_stream",
]
