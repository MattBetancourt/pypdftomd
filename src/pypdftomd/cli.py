"""Command-line interface for pypdftomd."""

from __future__ import annotations

import argparse
import importlib.resources
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pypdftomd._version import __version__
from pypdftomd.artifacts import (
    discard_new_artifacts_on_error,
    publish_output,
    published_files,
    use_artifact_journal,
)
from pypdftomd.core import extract_with_tables
from pypdftomd.markers import (
    EMPTY_OCR_MARKER,
    LOW_CONFIDENCE_MARKER_PREFIX,
    failed_page_numbers,
    has_marker_line,
    parse_extraction_summary,
    strip_extraction_summary,
)
from pypdftomd.metadata import (
    format_page_ranges,
    get_pdf_metadata,
    selected_page_numbers,
    validate_page_range_syntax,
)
from pypdftomd.ocr import DEFAULT_OCR_TIMEOUT, OCR_DPI
from pypdftomd.probes import find_in_pdf, get_pdf_toc
from pypdftomd.rendering import (
    _validate_contact_sheet_destination,
    list_page_images,
    render_page_images,
    write_contact_sheets,
)
from pypdftomd.stderr_warnings import (
    cli_diagnostics_to_stderr,
    is_broken_pipe_error,
    utf8_lf_stream,
)
from pypdftomd.table_format import (
    source_qualified_stem,
    write_extracted_tables,
)
from pypdftomd.tables import extract_tables_from_pdf, extract_text_and_tables
from pypdftomd.tesseract import (
    probe_ocr_backend,
    resolve_tesseract_command,
    tesseract_binary_version,
)
from pypdftomd.types import (
    DEFAULT_CACHE_SENTINEL,
    ExtractionOptions,
    ProgressCallback,
    ProgressPhase,
    require_positive_int,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TextIO


def _print_stderr(message: object) -> None:
    """Write a diagnostic only when stderr is available."""
    if sys.stderr is not None:
        try:
            print(message, file=sys.stderr)
        except OSError as exc:
            if not is_broken_pipe_error(exc):
                raise


def _write_stream(
    text: str,
    *,
    end: str = "\n",
    stream: TextIO | None = None,
) -> bool:
    """Write ``text`` to ``stream`` (default ``sys.stdout``); return False on broken pipe."""
    target = sys.stdout if stream is None else stream
    if target is None:
        return False
    try:
        print(text, end=end, file=target, flush=True)
    except OSError as exc:
        if is_broken_pipe_error(exc):
            return False
        raise
    return True


def _validate_output_path(target: Path, pdf_path: Path) -> None:
    """Reject an output path that aliases ``pdf_path`` or is an existing directory.

    Raises:
        ValueError: If ``target`` refers to ``pdf_path`` or is an existing directory.
    """
    same_source = target.resolve() == pdf_path.resolve()
    if not same_source:
        try:
            same_source = target.samefile(pdf_path)
        except FileNotFoundError:
            pass
    if same_source:
        msg = "Output path must not refer to the source PDF."
        raise ValueError(msg)
    if target.exists() and target.is_dir():
        msg = f"Output path is a directory: {target}"
        raise ValueError(msg)


class _PrintSkillAction(argparse.Action):
    """Print the bundled agent skill and exit, like ``--version``."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str,
        help: str | None = None,
    ) -> None:
        """Register a flag that takes no value and has no stored default."""
        super().__init__(
            option_strings, dest, nargs=0, default=argparse.SUPPRESS, help=help
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        """Write the packaged ``SKILL.md`` to stdout, or exit 1 when it is absent."""
        resource = (
            importlib.resources.files("pypdftomd") / "skill" / "SKILL.md"
        )
        try:
            text = resource.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as error:
            parser.exit(
                1,
                f"Error: --skill could not read the bundled skill/SKILL.md ({error}); "
                "reinstall pypdftomd.\n",
            )
        _write_stream(text, end="")
        parser.exit(0)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse and return command-line arguments for the PDF extraction CLI.

    Args:
        argv: List of command-line argument strings to parse.

    Returns:
        Parsed command-line arguments as an argparse.Namespace object.
    """
    normalized_argv = ["--help" if arg == "-help" else arg for arg in argv]

    parser = argparse.ArgumentParser(
        prog="pypdftomd",
        usage="%(prog)s [options] [pdf ...]",
        description="Convert PDFs to Markdown locally: text, headings, tables, and inline warnings.",
        epilog="""\
Examples:
  pypdftomd doc.pdf -o output.md --plain       # write Markdown to file
  pypdftomd doc.pdf --pages 1-3 -o -           # page slice to stdout
  pypdftomd doc.pdf --force-ocr --json         # OCR all pages as JSON
  pypdftomd ./docs -r --output-dir ./reports   # batch folder export

Exit codes: 0 ok | 1 error | 2 CLI usage error | 3 warnings (--fail-on-warning)""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "pdf",
        type=Path,
        nargs="*",
        help="PDF files or dirs (direct PDF children unless -r; omit only with --check-ocr or --skill)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--skill",
        action=_PrintSkillAction,
        help="Print the bundled agent skill (SKILL.md for this version) and exit",
    )

    output_group = parser.add_argument_group("Output & Formatting")
    output_destination = output_group.add_mutually_exclusive_group()
    output_destination.add_argument(
        "--output",
        "-o",
        type=Path,
        metavar="PATH",
        help="Output file path; '-' writes stdout (default: stdout)",
    )
    output_destination.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="Write one .md/.json per PDF; required for batch MD",
    )
    output_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress/status lines; keep payload/warnings",
    )
    output_group.add_argument(
        "--plain",
        action="store_true",
        help="Omit <!-- Page N --> markers and --- separators",
    )
    output_group.add_argument(
        "--fast",
        action="store_true",
        help="Skip heading clustering & reflow (faster raw text)",
    )
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON (schema_version 1) to stdout/-o/--output-dir; allows --tables-output, --images-output, --contact-sheet",
    )
    output_group.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Publish outputs normally; exit 3 if warnings occur",
    )
    output_group.add_argument(
        "--include-summary",
        action="store_true",
        help="Prepend <!-- extraction-summary: ... --> to Markdown (stderr unchanged)",
    )

    selection_group = parser.add_argument_group("Page Selection & Caching")
    selection_group.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories for directory inputs",
    )
    selection_group.add_argument(
        "--pages",
        help="1-indexed page selection, e.g. '1-3,7' (default: all)",
    )
    selection_group.add_argument(
        "--workers",
        "-w",
        type=int,
        default=None,
        metavar="N",
        help="Worker processes (default: auto <=8 by RAM; try 1 if OCR times out)",
    )
    cache_group = selection_group.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Cache dir (overrides PYPDFTOMD_CACHE_DIR)",
    )
    cache_group.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable result caching even if cache env var is set",
    )

    ocr_options = parser.add_argument_group("OCR Options")
    ocr_group = ocr_options.add_mutually_exclusive_group()
    ocr_group.add_argument(
        "--force-ocr",
        "--ocr",
        action="store_true",
        help="OCR all selected pages; skips embedded-font warnings (conflicts: --ocr-fallback)",
    )
    ocr_group.add_argument(
        "--ocr-fallback",
        action="store_true",
        help="Run OCR only on pages with missing/corrupted embedded text (default: off)",
    )
    ocr_group.add_argument(
        "--no-ocr-fallback",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ocr_options.add_argument(
        "--no-heuristics",
        action="store_true",
        help="Disable heuristic corruption/wordless routing; keep font warnings",
    )
    ocr_options.add_argument(
        "--ocr-engine",
        choices=("tesseract", "rapid"),
        default="tesseract",
        help="OCR backend: tesseract (default, requires tesseract binary) or rapid (requires [ocr-rapid])",
    )
    ocr_options.add_argument(
        "--ocr-dpi",
        type=int,
        default=OCR_DPI,
        metavar="N",
        help="OCR rasterization DPI, positive int (default: 300)",
    )
    ocr_options.add_argument(
        "--check-ocr",
        action="store_true",
        help="Print OCR backend readiness JSON and exit 0 if usable else 1 (no PDF)",
    )
    ocr_options.add_argument(
        "--ocr-timeout",
        type=int,
        default=DEFAULT_OCR_TIMEOUT,
        metavar="SEC",
        help="Tesseract timeout in seconds, positive int (default: 60)",
    )

    export_group = parser.add_argument_group("Asset & Table Export")
    export_group.add_argument(
        "--images-output",
        type=Path,
        metavar="DIR",
        help="Export images (>=30u) & fallback renders to DIR; artifact-only unless -o/--output-dir/--json",
    )
    export_group.add_argument(
        "--tables-output",
        type=Path,
        metavar="DIR",
        help="Export detected tables to DIR as CSV; artifact-only unless -o/--output-dir/--json; honors --workers",
    )
    export_group.add_argument(
        "--contact-sheet",
        type=Path,
        metavar="PATH",
        help="Write image contact sheet PNG to PATH (requires --images-output)",
    )
    export_group.add_argument(
        "--contact-sheet-cols",
        type=int,
        default=6,
        metavar="N",
        help="Columns per contact sheet (default: 6)",
    )
    export_group.add_argument(
        "--contact-sheet-max",
        type=int,
        default=48,
        metavar="N",
        help="Max images per contact sheet (default: 48)",
    )

    inspection_group = parser.add_argument_group("Inspection & Rendering Modes")
    inspection_group.add_argument(
        "--metadata",
        action="store_true",
        help="Print PDF metadata and font-risk assessment as JSON and exit; honors --no-heuristics, --workers",
    )
    inspection_group.add_argument(
        "--analyze",
        action="store_true",
        help="Print routing verdict JSON (text_based/needs_ocr/mixed) and exit; honors --pages, --no-heuristics, --workers",
    )
    inspection_group.add_argument(
        "--list-images",
        action="store_true",
        help="Preview image blocks as JSON and exit; honors --pages",
    )
    inspection_group.add_argument(
        "--find",
        type=str,
        default=None,
        metavar="QUERY",
        help="Search text layer for QUERY as JSON (pages + snippets); honors --pages",
    )
    inspection_group.add_argument(
        "--toc",
        action="store_true",
        help="Print embedded PDF outline (1-indexed physical pages) as JSON and exit; honors --pages",
    )
    inspection_group.add_argument(
        "--render-pages",
        "--render-page-images",
        type=Path,
        metavar="DIR",
        help="Render PDF pages as PNGs to DIR (1-indexed); honors --pages, --workers",
    )
    inspection_group.add_argument(
        "--dpi",
        type=int,
        default=150,
        metavar="N",
        help="Render DPI for --render-pages, >0 int (default: 150)",
    )
    args = parser.parse_intermixed_args(normalized_argv)
    if not args.pdf and not args.check_ocr:
        parser.error(
            "the following arguments are required: pdf "
            "(or use an input-free mode: --check-ocr, --skill)"
        )
    return args


def _report_tables(
    table_paths: list[Path],
    *,
    quiet: bool = False,
    status_stream: TextIO | None = None,
) -> None:
    """Report written table CSV paths to ``status_stream`` (default ``sys.stdout``)."""
    if quiet:
        return
    stream = sys.stdout if status_stream is None else status_stream
    if table_paths:
        for table_path in table_paths:
            if not _write_stream(f"Wrote {table_path}", stream=stream):
                return
    else:
        _write_stream("No tables found.", stream=stream)


_PAGE_MARKER_RE = re.compile(r"^<!-- Page (\d+) -->$", re.MULTILINE)
_PAGE_SEPARATOR = "---"


def _split_pages(markdown: str) -> list[dict[str, int | str]]:
    """Split page-broken Markdown on its generated ``<!-- Page N -->`` marker lines.

    Page text that spells a marker is escaped when the page is assembled, so a
    marker is only ever matched at the start of a line it generated. Each entry
    holds the page number and that page's Markdown without its marker line and
    without the ``---`` separator that follows every page but the last.
    """
    markers = list(_PAGE_MARKER_RE.finditer(markdown))
    pages: list[dict[str, int | str]] = []
    for index, marker in enumerate(markers):
        is_last = index + 1 == len(markers)
        end = len(markdown) if is_last else markers[index + 1].start()
        body = markdown[marker.end() : end].strip()
        if not is_last:
            body = body.removesuffix(_PAGE_SEPARATOR).rstrip()
        pages.append({"page_number": int(marker.group(1)), "markdown": body})
    return pages


def _check_ocr_report(selected_engine: str) -> tuple[dict[str, object], bool]:
    """Probe both OCR backends; return the JSON report and the selected engine's state."""
    backends: dict[str, dict[str, object]] = {}
    for engine in ("tesseract", "rapid"):
        available, message = probe_ocr_backend(engine)
        backends[engine] = {"available": available, "message": message}
    tesseract = backends["tesseract"]
    if tesseract["available"]:
        tesseract["command"] = resolve_tesseract_command()
        tesseract["version"] = tesseract_binary_version()
    else:
        tesseract["command"] = None
        tesseract["version"] = None
    available = bool(backends[selected_engine]["available"])
    return (
        {
            "selected_engine": selected_engine,
            "available": available,
            "backends": backends,
        },
        available,
    )


def _run_check_ocr(args: argparse.Namespace) -> int:
    """Run the standalone ``--check-ocr`` preflight; see :func:`main`."""
    conflicts = [
        name
        for name, active in (
            ("input paths", bool(args.pdf)),
            ("--metadata", args.metadata),
            ("--analyze", args.analyze),
            ("--list-images", args.list_images),
            ("--find", args.find is not None),
            ("--toc", args.toc),
            ("--render-pages", args.render_pages is not None),
            ("--tables-output", args.tables_output is not None),
            ("--json", args.json),
            ("--output-dir", args.output_dir is not None),
            ("-o/--output", args.output is not None),
            ("--images-output", args.images_output is not None),
            ("--contact-sheet", args.contact_sheet is not None),
        )
        if active
    ]
    if conflicts:
        _print_stderr(
            f"Error: --check-ocr cannot be combined with: {', '.join(conflicts)}",
        )
        return 2
    try:
        report, available = _check_ocr_report(args.ocr_engine)
    except Exception as exc:
        _print_stderr(f"Error checking OCR backends: {exc}")
        return 1
    _write_stream(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if available else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse arguments and dispatch to the appropriate extraction workflow.

    Standard output, standard error and ``-o`` files are UTF-8 with LF line
    endings on every platform. Argument rejections (and ``--help``) are
    returned as the status ``argparse`` would exit with, never raised.

    Args:
        argv: Command-line arguments to parse. If None, defaults to sys.argv[1:].

    Returns:
        Exit status code (0 for success, non-zero integer on failure).
    """
    # PyMuPDF can bind its default message stream at import time.
    with (
        cli_diagnostics_to_stderr(),
        utf8_lf_stream("stdout"),
        use_artifact_journal(None),
    ):
        return _run(argv if argv is not None else sys.argv[1:])


def _run(argv: list[str]) -> int:
    """Parse ``argv`` and run the requested workflow; see :func:`main`."""
    try:
        args = parse_args(argv)
    except SystemExit as exit_request:
        code = exit_request.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        _print_stderr(code)
        return 1
    if args.check_ocr:
        return _run_check_ocr(args)

    try:
        for option, value in (
            ("--dpi", args.dpi),
            ("--ocr-dpi", args.ocr_dpi),
            ("--ocr-timeout", args.ocr_timeout),
            ("--contact-sheet-cols", args.contact_sheet_cols),
            ("--contact-sheet-max", args.contact_sheet_max),
        ):
            require_positive_int(value, option)
        if args.workers is not None:
            require_positive_int(args.workers, "--workers")
        if args.pages is not None:
            validate_page_range_syntax(args.pages)
    except ValueError as exc:
        _print_stderr(f"Error: {exc}")
        return 2

    active_mode_families: list[str] = []
    if args.metadata and args.analyze:
        active_mode_families.append("--metadata/--analyze")
    elif args.metadata:
        active_mode_families.append("--metadata")
    elif args.analyze:
        active_mode_families.append("--analyze")
    if args.list_images:
        active_mode_families.append("--list-images")
    if args.find is not None:
        active_mode_families.append("--find")
    if args.toc:
        active_mode_families.append("--toc")
    if args.render_pages is not None:
        active_mode_families.append("--render-pages")
    if args.tables_output is not None and not args.json:
        active_mode_families.append("--tables-output")
    if args.json:
        active_mode_families.append("--json")
    if len(active_mode_families) > 1:
        joined = ", ".join(active_mode_families)
        _print_stderr(
            f"Error: conflicting modes cannot be combined: {joined}",
        )
        return 2

    inspection = (
        args.metadata
        or args.analyze
        or args.list_images
        or args.find is not None
        or args.toc
    )
    if inspection or args.render_pages is not None:
        unused_output_flags: list[str] = []
        if args.output is not None:
            unused_output_flags.append("-o/--output")
        if args.output_dir is not None:
            unused_output_flags.append("--output-dir")
        if args.images_output is not None:
            unused_output_flags.append("--images-output")
        if args.contact_sheet is not None:
            unused_output_flags.append("--contact-sheet")
        if unused_output_flags:
            active_mode = active_mode_families[0]
            joined_flags = ", ".join(unused_output_flags)
            _print_stderr(
                f"Error: {active_mode} cannot be combined with unused output flags: {joined_flags}",
            )
            return 2
    if args.contact_sheet is not None and args.images_output is None:
        _print_stderr("Error: --contact-sheet requires --images-output.")
        return 2
    try:
        sources = _discover_pdfs(args.pdf, recursive=args.recursive)
        multiple = len(sources) > 1
    except (OSError, RuntimeError, ValueError) as exc:
        _print_stderr(f"Error: {exc}")
        return 1

    if multiple:
        if args.output is not None or args.contact_sheet is not None:
            _print_stderr("Error: -o and --contact-sheet each require a single PDF.")
            return 2
        if not (
            args.output_dir
            or args.json
            or inspection
            or args.render_pages
            or args.tables_output
            or args.images_output
        ):
            _print_stderr(
                "Error: Use --output-dir to write Markdown for multiple PDFs."
            )
            return 2

    try:
        if args.output_dir is not None:
            outputs = _report_paths(sources, args.output_dir.expanduser(), args.json)
        else:
            explicit_output = (
                args.output.expanduser()
                if args.output is not None and args.output != Path("-")
                else None
            )
            outputs = [explicit_output] * len(sources)
    except (OSError, RuntimeError, ValueError) as exc:
        _print_stderr(f"Error: {exc}")
        return 1

    if not multiple:
        return _run_document(args, sources[0], outputs[0])
    return _run_batch(args, sources, outputs, inspection=inspection)


def _discover_pdfs(inputs: list[Path], *, recursive: bool) -> list[Path]:
    """Expand directories in sorted order and keep each resolved path once.

    Raises:
        ValueError: If an input is missing, is not a file or directory, or
            selects no PDFs.
        OSError: If a directory cannot be read.
    """
    sources: dict[Path, Path] = {}
    for raw_path in inputs:
        path = raw_path.expanduser()
        if path.is_dir():
            children = path.rglob("*") if recursive else path.iterdir()
            pdfs = sorted(
                (
                    child
                    for child in children
                    if child.suffix.lower() == ".pdf" and child.is_file()
                ),
                key=lambda child: (child.as_posix().casefold(), child.as_posix()),
            )
            if not pdfs:
                msg = f"No PDFs found in directory: {path}"
                raise ValueError(msg)
        elif path.is_file():
            pdfs = [path]
        else:
            msg = (
                f"PDF path is not a file: {path}"
                if path.exists()
                else f"PDF not found: {path}"
            )
            raise ValueError(msg)
        for pdf in pdfs:
            sources.setdefault(pdf.resolve(), pdf)
    return list(sources.values())


def _report_paths(
    sources: list[Path], directory: Path, structured: bool
) -> list[Path | None]:
    """Plan qualified reports without writing or allowing aliases of input PDFs.

    Raises:
        ValueError: If the destination is not a directory or a report aliases a PDF.
        OSError: If a path cannot be inspected.
    """
    if directory.exists() and not directory.is_dir():
        msg = f"Output directory is not a directory: {directory}"
        raise ValueError(msg)
    source_paths = {source.resolve() for source in sources}
    identities = set()
    for source in sources:
        stat = source.stat()
        identities.add((stat.st_dev, stat.st_ino))
    extension = "json" if structured else "md"
    outputs: list[Path | None] = []
    for source in sources:
        target = directory / source_qualified_stem(source, extension)
        if target.resolve() in source_paths or (
            target.exists()
            and (stat := target.stat())
            and (stat.st_dev, stat.st_ino) in identities
        ):
            msg = f"Output path must not refer to a source PDF: {target}"
            raise ValueError(msg)
        outputs.append(target)
    return outputs


def _run_batch(
    args: argparse.Namespace,
    sources: list[Path],
    outputs: list[Path | None],
    *,
    inspection: bool,
) -> int:
    """Run every document, then emit any aggregate payload and exit status."""
    documents: list[dict[str, object]] | None = (
        [] if inspection or (args.json and args.output_dir is None) else None
    )
    failed = warned = 0
    for source, output_file in zip(sources, outputs, strict=True):
        status = _run_document(args, source, output_file, documents, batch=True)
        failed += status == 1
        warned += status == 3
    if documents is not None:
        payload: object = (
            documents
            if inspection
            else {"schema_version": 1, "version": __version__, "documents": documents}
        )
        _write_stream(json.dumps(payload, indent=2, ensure_ascii=False))
    if not args.quiet:
        _print_stderr(
            f"Batch: {len(sources) - failed} succeeded, {failed} failed"
            f" ({warned} with warning exit status).",
        )
    return 1 if failed else 3 if warned else 0


def _report_inspection(
    pdf_path: Path,
    result: object,
    documents: list[dict[str, object]] | None,
    *,
    sort_keys: bool = False,
) -> None:
    """Print the single-document format or collect a source-tagged result."""
    if documents is None:
        _write_stream(
            json.dumps(result, indent=2, sort_keys=sort_keys, ensure_ascii=False)
        )
    else:
        documents.append({"source": str(pdf_path), "result": result})


_FONT_PROGRESS_MIN_STRIDE = 4


class _BoundedProgressGate:
    """Gate stderr progress lines to at most ~10 updates per phase."""

    def __init__(self, *, min_stride: int = 1) -> None:
        self._min_stride: int = max(1, min_stride)
        self._stride: int = 0
        self._next_mark: int = 0
        self._last_emitted: int = -1

    def reset(self, *, min_stride: int | None = None) -> None:
        """Reset cadence state when entering a new phase."""
        if min_stride is not None:
            self._min_stride = max(1, min_stride)
        self._stride = 0
        self._next_mark = 0
        self._last_emitted = -1

    def should_emit(self, done: int, total: int) -> bool:
        """Return whether a progress update at ``done/total`` should be printed."""
        if total <= 0:
            return False
        if done == 0:
            self._stride = max(self._min_stride, (total + 9) // 10)
            self._next_mark = self._stride
            self._last_emitted = 0
            return True
        if self._stride == 0:
            self._stride = max(self._min_stride, (total + 9) // 10)
            self._next_mark = self._stride
        if done <= self._last_emitted:
            return False
        if done >= self._next_mark or done == total:
            self._last_emitted = done
            self._next_mark = ((done // self._stride) + 1) * self._stride
            return True
        return False


def _emit_progress_line(line: str) -> bool:
    """Write one incidental progress line to stderr; return False if stderr is unusable.

    Never falls back to stdout when ``sys.stderr`` is ``None``, and treats
    stderr write failures (such as ``BrokenPipeError`` or a closed stream) as
    non-fatal so progress output never corrupts payloads or aborts extraction.
    """
    stream = sys.stderr
    if stream is None:
        return False
    try:
        print(line, file=stream, flush=True)
    except (OSError, ValueError):
        return False
    return True


def _analyze_progress_printer() -> Callable[[int, int, int], None]:
    """Return an ``on_page`` callback printing bounded-cadence stderr progress.

    Prints at most ten ``Analyzing PDF`` lines per document; stdout keeps
    only the JSON payload.
    """
    gate = _BoundedProgressGate()
    disabled = False

    def _on_page(page_number: int, pages_done: int, pages_total: int) -> None:
        nonlocal disabled
        if disabled or not gate.should_emit(pages_done, pages_total):
            return
        line = (
            f"Analyzing PDF: page {page_number} ({pages_done}/{pages_total} assessed)"
        )
        if not _emit_progress_line(line):
            disabled = True

    return _on_page


def _extraction_progress_printer() -> ProgressCallback:
    """Return an ``on_progress`` callback printing bounded-cadence stderr progress.

    Prints at most ten updates per phase (plus one ``0/N`` start line for
    chunked extraction and OCR phases); stdout stays pure.
    """
    gate = _BoundedProgressGate()
    active_phase: ProgressPhase | None = None
    disabled = False

    def _on_progress(phase: ProgressPhase, done: int, total: int) -> None:
        nonlocal active_phase, disabled
        if disabled:
            return
        if phase != active_phase:
            min_stride = (
                _FONT_PROGRESS_MIN_STRIDE if phase in ("fonts", "fonts_pass2") else 1
            )
            gate.reset(min_stride=min_stride)
            active_phase = phase
        if not gate.should_emit(done, total):
            return
        if phase == "fonts":
            line = f"Scanning document fonts: ({done}/{total} pages)"
        elif phase == "fonts_pass2":
            line = f"Scanning document fonts (pass 2): ({done}/{total} pages)"
        elif phase == "extract":
            line = f"Extracting PDF: {done}/{total} pages"
        else:
            line = f"Running OCR: {done}/{total} pages"
        if not _emit_progress_line(line):
            disabled = True

    return _on_progress


def _run_document(
    args: argparse.Namespace,
    pdf_path: Path,
    output_file: Path | None,
    documents: list[dict[str, object]] | None = None,
    *,
    batch: bool = False,
) -> int:
    """Dispatch one PDF and diagnose failures without stopping a batch."""
    error_prefix = "Error extracting PDF text"
    try:
        if output_file is not None:
            _validate_output_path(output_file, pdf_path)
        if args.contact_sheet is not None:
            contact_sheet = args.contact_sheet.expanduser()
            _validate_contact_sheet_destination(contact_sheet, pdf_path)
            if not contact_sheet.suffix:
                _validate_contact_sheet_destination(
                    contact_sheet.with_suffix(".png"), pdf_path
                )
        if args.metadata and not args.analyze:
            error_prefix = "Error reading PDF metadata"
            _report_inspection(
                pdf_path,
                get_pdf_metadata(
                    pdf_path,
                    no_heuristics=args.no_heuristics,
                    workers=args.workers,
                ),
                documents,
                sort_keys=True,
            )
            return 0
        if args.analyze:
            error_prefix = "Error analyzing PDF"
            selected: list[int] | None = None
            if args.pages is not None:
                header = get_pdf_metadata(pdf_path, assess=False)
                if header["page_count"] is not None and not header["needs_password"]:
                    selected = selected_page_numbers(header["page_count"], args.pages)
            on_page = (
                None
                if args.quiet or sys.stderr is None
                else _analyze_progress_printer()
            )
            result = get_pdf_metadata(
                pdf_path,
                pages=selected,
                on_page=on_page,
                no_heuristics=args.no_heuristics,
                workers=args.workers,
            )
            assessment = result["extraction_assessment"]
            if assessment is None:
                _print_stderr(
                    f"{error_prefix}: PDF is password-protected: {pdf_path}. Routing needs the "
                    "decrypted file; decrypt it first (--metadata reports "
                    "is_encrypted and needs_password).",
                )
                return 1
            assessed_pages = (
                selected
                if selected is not None
                else list(range(1, result["page_count"] + 1))
            )
            payload = {
                **assessment["routing"],
                "page_count": result["page_count"],
                "assessed_pages": format_page_ranges(assessed_pages),
                "dense_vector_pages": assessment["dense_vector_pages"],
                "dense_image_pages": assessment["dense_image_pages"],
                "large_image_pages": assessment.get("large_image_pages", []),
                "tabular_pages_needing_visual_verification": assessment[
                    "tabular_pages_needing_visual_verification"
                ],
                "unmapped_glyph_pages": assessment["unmapped_glyph_pages"],
            }
            _report_inspection(pdf_path, payload, documents, sort_keys=True)
            return 0
        if args.list_images:
            error_prefix = "Error listing PDF images"
            _report_inspection(
                pdf_path, list_page_images(pdf_path, pages=args.pages), documents
            )
            return 0
        if args.find is not None:
            error_prefix = "Error searching PDF"
            _report_inspection(
                pdf_path,
                find_in_pdf(pdf_path, args.find, pages=args.pages),
                documents,
            )
            return 0
        if args.toc:
            error_prefix = "Error reading PDF outline"
            _report_inspection(
                pdf_path,
                get_pdf_toc(pdf_path, pages=args.pages),
                documents,
            )
            return 0

        if args.render_pages:
            error_prefix = "Error rendering PDF pages"
            render_dir = args.render_pages.expanduser()
            with discard_new_artifacts_on_error(
                independent=True,
                images_output=render_dir,
            ):
                rendered_paths = render_page_images(
                    pdf_path,
                    render_dir,
                    pages=args.pages,
                    dpi=args.dpi,
                    workers=args.workers,
                )
                if not args.quiet:
                    if rendered_paths:
                        for img_path in rendered_paths:
                            if not _write_stream(f"Wrote {img_path}"):
                                break
                    else:
                        _write_stream("No pages rendered.")
            return 0

        if _tables_only(args, output_file):
            error_prefix = "Error extracting PDF tables"
        return _extract_and_write(args, pdf_path, output_file, documents)
    except Exception as exc:
        source = f" ({pdf_path})" if batch else ""
        message = str(exc)
        if not message.strip():
            message = type(exc).__name__
        _print_stderr(f"{error_prefix}{source}: {message}")
        return 1


def _tables_only(args: argparse.Namespace, output_file: Path | None) -> bool:
    """Return whether the CSV export is the only requested payload."""
    return (
        args.tables_output is not None
        and args.images_output is None
        and args.output is None
        and output_file is None
        and not args.json
    )


def _images_only(args: argparse.Namespace, output_file: Path | None) -> bool:
    """Return whether --images-output was requested without a Markdown or JSON report destination."""
    return (
        args.images_output is not None
        and args.output is None
        and output_file is None
        and not args.json
    )


def _collected_image_paths(
    images_output: Path | None,
    output_file: Path | None,
) -> list[Path]:
    """Return extraction image paths sorted deterministically with caller spelling."""
    images_dir = images_output.resolve() if images_output is not None else None
    output_dir = output_file.parent.resolve() if output_file is not None else None
    collected: list[Path] = []
    for path in published_files():
        parent = path.resolve().parent
        if (
            images_output is not None
            and images_dir is not None
            and parent == images_dir
        ):
            collected.append(images_output / path.name)
        elif (
            output_file is not None and output_dir is not None and parent == output_dir
        ):
            collected.append(output_file.parent / path.name)
        else:
            collected.append(path)
    collected.sort(key=lambda path: (str(path.parent), path.name))
    return collected


def _extract_and_write(
    args: argparse.Namespace,
    pdf_path: Path,
    output_file: Path | None,
    documents: list[dict[str, object]] | None,
) -> int:
    """Extract Markdown and tables, write the requested outputs and return the status.

    If this raises, nothing the run created is left behind: not the images, OCR
    page images, tables directory or ``-o`` file it wrote. The Markdown is built
    in full before ``output_file`` is touched, so a failing run never truncates
    an existing one.
    """
    images_output = args.images_output.expanduser() if args.images_output else None
    tables_output = args.tables_output.expanduser() if args.tables_output else None
    contact_sheet = args.contact_sheet.expanduser() if args.contact_sheet else None
    tables_only = tables_output is not None and _tables_only(args, output_file)
    if tables_output is not None and tables_only and not args.fail_on_warning:
        with discard_new_artifacts_on_error(
            independent=True,
            tables_output=tables_output,
        ):
            # Tables only: no Markdown is produced, so analyze the pages once here.
            table_paths = write_extracted_tables(
                extract_tables_from_pdf(
                    pdf_path, pages=args.pages, workers=args.workers
                ),
                tables_output,
                pdf_path=pdf_path,
            )
            _report_tables(table_paths, quiet=args.quiet)
        return 0

    images_only = _images_only(args, output_file)
    stdout_has_payload = output_file is None and not tables_only and not images_only
    # Artifact-only runs print no Markdown or JSON payload, so status lines own stdout.
    status_stream = sys.stderr if stdout_has_payload else sys.stdout

    with discard_new_artifacts_on_error(
        independent=True,
        images_output=images_output,
        output_file=output_file,
        tables_output=tables_output,
        contact_sheet=contact_sheet,
    ):
        workers = getattr(args, "workers", None)
        cache_dir: Path | str | None = DEFAULT_CACHE_SENTINEL
        if args.no_cache:
            cache_dir = None
        elif args.cache_dir is not None:
            cache_dir = args.cache_dir.expanduser()

        options = ExtractionOptions(
            page_breaks=not args.plain,
            ocr_fallback=bool(args.ocr_fallback and not args.no_ocr_fallback),
            force_ocr=args.force_ocr,
            no_heuristics=args.no_heuristics,
            pages=args.pages,
            images_output=images_output,
            output_file=output_file,
            workers=workers,
            ocr_dpi=args.ocr_dpi,
            ocr_timeout=args.ocr_timeout,
            ocr_engine=args.ocr_engine,
            fast=args.fast,
            # The stderr mirror reads line 1, so always request it here and
            # drop it from the written Markdown unless --include-summary.
            include_summary=True,
            cache_dir=cache_dir,
        )
        on_progress = (
            None if args.quiet or sys.stderr is None else _extraction_progress_printer()
        )
        table_paths: list[Path] = []
        if tables_output is not None:
            # Markdown and tables together: one page analysis feeds both.
            text, tables = extract_text_and_tables(
                pdf_path, options, on_progress=on_progress
            )
            image_paths = _collected_image_paths(images_output, output_file)
            table_paths = write_extracted_tables(
                tables,
                tables_output,
                pdf_path=pdf_path,
            )
        else:
            text = extract_with_tables(
                pdf_path, options, collect_tables=False, on_progress=on_progress
            )[0]
            image_paths = _collected_image_paths(images_output, output_file)

        run_images_in_dir: list[Path] = []
        if images_output is not None:
            images_dir = images_output.resolve()
            run_images_in_dir = [
                path for path in image_paths if path.resolve().parent == images_dir
            ]

        summary_line = text.partition("\n")[0]
        pages_with_warnings, warning_counts = parse_extraction_summary(summary_line)
        failed_pages = failed_page_numbers(text)
        has_low_confidence_or_empty_ocr = has_marker_line(
            text, LOW_CONFIDENCE_MARKER_PREFIX
        ) or has_marker_line(text, EMPTY_OCR_MARKER)
        has_extraction_warning = has_marker_line(text, "<!-- extraction-warning:")

        if not args.include_summary:
            text = strip_extraction_summary(text)

        sheet_paths: list[Path] = []
        if contact_sheet and images_output:
            sheet_paths = write_contact_sheets(
                images_output,
                contact_sheet,
                cols=args.contact_sheet_cols,
                max_per_sheet=args.contact_sheet_max,
                pdf_path=pdf_path,
                image_paths=run_images_in_dir,
            )

        batch_document: dict[str, object] | None = None
        if args.json:
            document: dict[str, object] = {
                "schema_version": 1,
                "version": __version__,
                "source": str(pdf_path),
                "markdown": text,
                "has_warnings": bool(pages_with_warnings),
                "pages_with_warnings": pages_with_warnings,
                "warning_counts": warning_counts,
                "failed_pages": failed_pages,
                "pages": None if args.plain else _split_pages(text),
                "artifacts": {
                    "tables": [str(path) for path in table_paths],
                    "contact_sheets": [str(path) for path in sheet_paths],
                    "images": [str(path) for path in image_paths],
                },
            }
            if documents is not None:
                batch_document = document
            else:
                text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"

        if output_file is not None:
            with publish_output(
                output_file, follow_symlinks=args.output_dir is None, preserve_mode=True
            ) as temporary:
                temporary.write_text(text, encoding="utf-8", newline="\n")

        # Every disk write above is committed; reporting runs inside rollback so
        # a failed stdout write that is not a closed pipe still discards them.
        if pages_with_warnings:
            _print_stderr(
                summary_line.removeprefix("<!-- ").removesuffix(" -->"),
            )
        if failed_pages:
            _print_stderr(f"failed_pages={failed_pages}")

        if has_low_confidence_or_empty_ocr:
            _print_stderr(
                "Warning: Low confidence or empty OCR result detected on one or more pages. "
                "Visually verify rendered fallback images before relying on numeric/tabular data.",
            )

        if has_extraction_warning:
            _print_stderr(
                "Warning: Extraction warnings detected on one or more pages. "
                "Visually verify rendered page images (--render-pages) before relying on extracted text or equations.",
            )

        if tables_output is not None:
            _report_tables(
                table_paths,
                quiet=args.quiet or status_stream is None,
                status_stream=status_stream,
            )

        if images_output is not None and not args.quiet and status_stream is not None:
            if run_images_in_dir:
                for img_path in run_images_in_dir:
                    if not _write_stream(f"Wrote {img_path}", stream=status_stream):
                        break
            else:
                _write_stream("No images found.", stream=status_stream)

        if batch_document is not None and documents is not None:
            documents.append(batch_document)
            return 3 if args.fail_on_warning and pages_with_warnings else 0

        if output_file is not None:
            if not args.quiet:
                _write_stream(f"Wrote {output_file}")
        # Artifact-only runs with --images-output already wrote their export; skip Markdown on stdout.
        elif not tables_only and not images_only:
            _write_stream(text, end="")

        if (
            contact_sheet
            and images_output
            and not args.quiet
            and status_stream is not None
        ):
            if sheet_paths:
                for sheet_path in sheet_paths:
                    if not _write_stream(f"Wrote {sheet_path}", stream=status_stream):
                        break
            else:
                _write_stream(
                    "No images found for contact sheet.", stream=status_stream
                )

        # Every output above is already published; only the exit status changes.
        return 3 if args.fail_on_warning and pages_with_warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
