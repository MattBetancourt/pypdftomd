"""Command-line interface for pypdftomd."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from pypdftomd._version import __version__
from pypdftomd.artefacts import (
    discard_new_artefacts_on_error,
    publish_output,
    use_artefact_journal,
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
from pypdftomd.metadata import get_pdf_metadata, selected_page_numbers
from pypdftomd.ocr import DEFAULT_OCR_TIMEOUT, OCR_DPI
from pypdftomd.rendering import (
    list_page_images,
    render_page_images,
    write_contact_sheets,
)
from pypdftomd.stderr_warnings import cli_diagnostics_to_stderr, utf8_lf_stream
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
        description="Convert PDFs to Markdown locally: text, headings, and tables, with "
        "inline warnings that mark unreliable content.",
        epilog="""\
Examples:
  # Extract text to stdout:
  pypdftomd document.pdf

  # Save text to file without page markers:
  pypdftomd document.pdf -o output.md --plain

  # Extract a directory tree into one Markdown file per PDF:
  pypdftomd ./documents --recursive --output-dir ./reports

  # Process specific page range (embedded text only by default):
  pypdftomd document.pdf --pages 1-3,5

  # Enable automatic OCR fallback for missing or corrupted text:
  pypdftomd document.pdf --ocr-fallback

  # Force OCR on selected pages:
  pypdftomd document.pdf --pages 1-3 --force-ocr

  # Render full PDF pages as PNG images directly (first-class visual verification mode):
  pypdftomd document.pdf --render-pages ./rendered_pages --pages 1-2

  # Extract interleaved Markdown text and images to a directory:
  pypdftomd document.pdf --images-output ./images -o output.md

  # Generate image contact sheets from extracted images:
  pypdftomd document.pdf --images-output ./images --contact-sheet sheet.png

  # Inspect PDF metadata as JSON:
  pypdftomd document.pdf --metadata

  # Extract detected tables to CSV files in a directory:
  pypdftomd document.pdf --tables-output ./tables

  # Extract detected tables to CSV files and stream Markdown to stdout:
  pypdftomd document.pdf --tables-output ./tables -o -

  # Emit one structured JSON document (Markdown, warning summary, per-page text):
  pypdftomd document.pdf --json

  # Fail the run (exit status 3) after publishing outputs when pages carry warnings:
  pypdftomd document.pdf -o output.md --fail-on-warning

  # Check OCR backend readiness without a PDF (exit 0 when --ocr-engine is usable):
  pypdftomd --check-ocr
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "pdf",
        type=Path,
        nargs="*",
        help="PDF files or directories. A directory selects its direct PDF children "
        "(omit inputs only with --check-ocr).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    output_group = parser.add_argument_group("Output & Formatting")
    output_destination = output_group.add_mutually_exclusive_group()
    output_destination.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Optional output path. Use '-' to write explicitly to stdout "
        "(useful with --tables-output). Writes to stdout when omitted.",
    )
    output_destination.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIRECTORY",
        help="Write one source-qualified .md or .json report per PDF. Required for "
        "multi-PDF Markdown output. Mutually exclusive with -o.",
    )
    output_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress incidental status and progress lines (such as 'Wrote ...', "
        "'No tables found.', and extraction/--analyze stderr progress). Primary "
        "stdout output and stderr diagnostics/warnings are preserved.",
    )
    output_group.add_argument(
        "--plain",
        action="store_true",
        help="Do not add page markers and separators.",
    )
    output_group.add_argument(
        "--fast",
        action="store_true",
        help="Bypass heading-tier clustering and paragraph reflow for faster embedded "
        "extraction. Produces reading-order text without heading Markdown tokens or "
        "paragraph merging. Warnings, tables, image assets, and "
        "page order are preserved. OCR fallback routing is computed on the "
        "fast-formatted text and may differ from default-mode routing. "
        "Default off: use when formatting fidelity is not needed.",
    )
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Emit one UTF-8 JSON document (schema_version 1: version, source, markdown, "
        "has_warnings, pages_with_warnings, warning_counts, failed_pages, pages, artifacts) instead of "
        "Markdown. For multiple PDFs, stdout contains one JSON object with a documents "
        "list, or --output-dir writes individual reports. Combines with --tables-output (lists the CSV "
        "paths under artifacts.tables); incompatible with --render-pages, --metadata, "
        "--analyze, --list-images and --check-ocr.",
    )
    output_group.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Publish every requested output and the stderr extraction-summary normally, "
        "then exit with status 3 when any selected page carries an extraction warning. "
        "Off by default: warned runs exit 0. Hard errors still exit 1.",
    )
    output_group.add_argument(
        "--include-summary",
        action="store_true",
        help="Add the <!-- extraction-summary: ... --> comment as line 1 of the "
        "Markdown. Off by default. The stderr 'extraction-summary: ...' line "
        "when pages carry warnings is emitted either way.",
    )

    selection_group = parser.add_argument_group("Page Selection & Caching")
    selection_group.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Include PDFs in nested directories.",
    )
    selection_group.add_argument(
        "--pages",
        help="1-indexed pages to process, for example '1-3,7'. Defaults to all pages.",
    )
    selection_group.add_argument(
        "--workers",
        "-w",
        type=int,
        default=None,
        metavar="N",
        help="Worker processes (default: auto min(cpu_count, pages, 8) capped by available RAM "
        "at ~500 MiB/worker. Explicit values are honored as-is. Pass --workers 1 if OCR times out under load.",
    )
    cache_group = selection_group.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIRECTORY",
        help="Directory for cached extraction results (overrides PYPDFTOMD_CACHE_DIR). "
        "Mutually exclusive with --no-cache.",
    )
    cache_group.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable result caching even when PYPDFTOMD_CACHE_DIR is set. "
        "Mutually exclusive with --cache-dir.",
    )

    ocr_options = parser.add_argument_group("OCR Options")
    ocr_group = ocr_options.add_mutually_exclusive_group()
    ocr_group.add_argument(
        "--force-ocr",
        "--ocr",
        action="store_true",
        help="Force OCR on all selected pages, ignoring embedded text. Mutually exclusive with --ocr-fallback. "
        "Note: bypasses embedded-path warnings (Type3/unmapped-glyph never fire) -- prefer default extraction when font trust is in question.",
    )
    ocr_group.add_argument(
        "--ocr-fallback",
        action="store_true",
        help="Enable automatic OCR fallback for missing or corrupted text. Opt-in by default. "
        "Mutually exclusive with --force-ocr.",
    )
    ocr_group.add_argument(
        "--no-ocr-fallback",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    ocr_options.add_argument(
        "--no-heuristics",
        action="store_true",
        help="Disable heuristic routing only (corruption ratio, wordless-page OCR). "
        "Deterministic warnings (Type3, unmapped-glyph) still fire. Use when valid "
        "symbol-dense text is falsely flagged as corrupted (e.g. math-heavy PDFs).",
    )
    ocr_options.add_argument(
        "--ocr-engine",
        choices=("tesseract", "rapid"),
        default="tesseract",
        help="OCR backend: tesseract (default; requires the [ocr-tesseract] extra and "
        "system tesseract binary) or rapid (detection-first PP-OCRv6 via RapidOCR+OpenCV; "
        "requires the [ocr-rapid] extra; better on photo pages/sparse captions, "
        "worse on dense equations).",
    )
    ocr_options.add_argument(
        "--ocr-dpi",
        type=int,
        default=OCR_DPI,
        metavar="N",
        help="Resolution in dots per inch for OCR page rasterization (default: 300). Must be a positive integer.",
    )
    ocr_options.add_argument(
        "--check-ocr",
        action="store_true",
        help="Preflight: print a JSON report of the tesseract and rapid OCR backends "
        "(selected_engine, available, backends) and exit 0 when --ocr-engine is usable, "
        "else 1. Takes no PDF and no other mode.",
    )
    ocr_options.add_argument(
        "--ocr-timeout",
        type=int,
        default=DEFAULT_OCR_TIMEOUT,
        metavar="SECONDS",
        help="Per-invocation timeout in seconds for Tesseract OCR recognition and orientation detection "
        "(default: 60). Must be a positive integer.",
    )

    export_group = parser.add_argument_group("Asset & Table Export")
    export_group.add_argument(
        "--images-output",
        type=Path,
        metavar="DIRECTORY",
        help="Extract embedded images to DIRECTORY and link as block-level or inline Markdown references "
        "(images smaller than 30 units are discarded); combine with -o (or -o -), --output-dir, or --json to also write extracted text. "
        "Files are named <pdf-stem>_<source-id>_img_p<page>_b<block>.<ext>, "
        "so different PDFs can share DIRECTORY. REQUIRED for unmapped-glyph fallback renders "
        "(*_unmapped_fallback.png); OCR fallback renders (*_ocr_fallback.png) are written "
        "here when set, else beside the -o output file. With neither destination, no fallback image is written.",
    )
    export_group.add_argument(
        "--tables-output",
        type=Path,
        metavar="DIRECTORY",
        help="Extract detected tables to DIRECTORY as collision-safe CSV files; combine with -o to also write extracted text.",
    )
    export_group.add_argument(
        "--contact-sheet",
        type=Path,
        metavar="PATH",
        help="Path to output image contact sheet PNG. Requires --images-output; skipped with a stderr warning without it.",
    )
    export_group.add_argument(
        "--contact-sheet-cols",
        type=int,
        default=6,
        metavar="N",
        help="Columns per contact sheet (default 6).",
    )
    export_group.add_argument(
        "--contact-sheet-max",
        type=int,
        default=48,
        metavar="N",
        help="Max images per contact sheet (default 48).",
    )

    inspection_group = parser.add_argument_group("Inspection & Rendering Modes")
    inspection_group.add_argument(
        "--metadata",
        action="store_true",
        help="Print local file, PDF metadata, and font-risk assessment as JSON and exit. "
        "The assessment already includes the routing verdict under extraction_assessment.routing.",
    )
    inspection_group.add_argument(
        "--analyze",
        action="store_true",
        help="Print only the routing verdict (text_based / needs_ocr / mixed) "
        "with pages_needing_ocr, confidence, reasons, page_count, assessed_pages, "
        "and dense artwork page lists "
        "as JSON and exit. Honors --pages to assess only the requested pages and "
        "prints bounded progress to stderr unless --quiet is set. "
        "Combining --metadata --analyze still prints only the verdict.",
    )
    inspection_group.add_argument(
        "--list-images",
        action="store_true",
        help="Preview embedded image blocks as JSON (page_number, block_no, bbox, width, height, "
        "kept, predicted_stem) and exit; honors --pages. kept:false blocks are <30-unit icons "
        "discarded at extraction -- nothing to fetch. Use before --images-output to pick pages.",
    )
    inspection_group.add_argument(
        "--render-pages",
        "--render-page-images",
        type=Path,
        metavar="DIRECTORY",
        help="Render PDF pages as PNG images to DIRECTORY (files named <pdf-stem>_<source-id>_page_NNN.png, page 1-indexed).",
    )
    inspection_group.add_argument(
        "--dpi",
        type=int,
        default=150,
        metavar="N",
        help="Render resolution in dots per inch for --render-pages output (default: 150). Raise to 300 for dense tables or small text. Must be a positive integer.",
    )
    args = parser.parse_intermixed_args(normalized_argv)
    if not args.pdf and not args.check_ocr:
        parser.error("the following arguments are required: pdf")
    return args


def _write_tables(
    tables: list[tuple[int, int, list[list[str | None]]]],
    directory: Path,
    pdf_path: Path,
    *,
    quiet: bool = False,
    status_stream: TextIO | None = None,
) -> list[Path]:
    """Write the tables as CSV files into ``directory``, list the paths, return them."""
    table_paths = write_extracted_tables(tables, directory, pdf_path=pdf_path)
    if quiet:
        return table_paths
    stream = sys.stdout if status_stream is None else status_stream
    if table_paths:
        for table_path in table_paths:
            print(f"Wrote {table_path}", file=stream)
    else:
        print("No tables found.", file=stream)
    return table_paths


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
            ("--render-pages", args.render_pages is not None),
            ("--tables-output", args.tables_output is not None),
            ("--json", args.json),
            ("--output-dir", args.output_dir is not None),
        )
        if active
    ]
    if conflicts:
        print(
            f"Error: --check-ocr cannot be combined with: {', '.join(conflicts)}",
            file=sys.stderr,
        )
        return 1
    try:
        report, available = _check_ocr_report(args.ocr_engine)
    except Exception as exc:
        print(f"Error checking OCR backends: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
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
        use_artefact_journal(None),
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
        print(code, file=sys.stderr)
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
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    active_mode_families: list[str] = []
    if args.metadata and args.analyze:
        active_mode_families.append("--metadata/--analyze")
    elif args.metadata:
        active_mode_families.append("--metadata")
    elif args.analyze:
        active_mode_families.append("--analyze")
    if args.list_images:
        active_mode_families.append("--list-images")
    if args.render_pages is not None:
        active_mode_families.append("--render-pages")
    if args.tables_output is not None and not args.json:
        active_mode_families.append("--tables-output")
    if args.json:
        active_mode_families.append("--json")
    if len(active_mode_families) > 1:
        joined = ", ".join(active_mode_families)
        print(
            f"Error: conflicting modes cannot be combined: {joined}",
            file=sys.stderr,
        )
        return 1

    inspection = args.metadata or args.analyze or args.list_images
    try:
        sources = _discover_pdfs(args.pdf, recursive=args.recursive)
        multiple = len(sources) > 1
        if multiple:
            if args.output is not None or args.contact_sheet is not None:
                msg = "-o and --contact-sheet each require a single PDF."
                raise ValueError(msg)
            if not (
                args.output_dir
                or args.json
                or inspection
                or args.render_pages
                or args.tables_output
                or args.images_output
            ):
                msg = "Use --output-dir to write Markdown for multiple PDFs."
                raise ValueError(msg)
        if args.output_dir is not None and not (inspection or args.render_pages):
            outputs = _report_paths(sources, args.output_dir.expanduser(), args.json)
        else:
            explicit_output = (
                args.output.expanduser()
                if args.output is not None and args.output != Path("-")
                else None
            )
            outputs = [explicit_output] * len(sources)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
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
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not args.quiet:
        print(
            f"Batch: {len(sources) - failed} succeeded, {failed} failed"
            f" ({warned} with warning exit status).",
            file=sys.stderr,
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
        print(json.dumps(result, indent=2, sort_keys=sort_keys))
    else:
        documents.append({"source": str(pdf_path), "result": result})


class _BoundedProgressGate:
    """Gate stderr progress lines to at most ~10 updates per phase."""

    def __init__(self) -> None:
        self._stride: int = 0
        self._next_mark: int = 0
        self._last_emitted: int = -1

    def reset(self) -> None:
        """Reset cadence state when entering a new phase."""
        self._stride = 0
        self._next_mark = 0
        self._last_emitted = -1

    def should_emit(self, done: int, total: int) -> bool:
        """Return whether a progress update at ``done/total`` should be printed."""
        if total <= 0:
            return False
        if done == 0:
            self._stride = max(1, (total + 9) // 10)
            self._next_mark = self._stride
            self._last_emitted = 0
            return True
        if self._stride == 0:
            self._stride = max(1, (total + 9) // 10)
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
            gate.reset()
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
            same_source = output_file.resolve() == pdf_path.resolve()
            if not same_source:
                try:
                    same_source = output_file.samefile(pdf_path)
                except FileNotFoundError:
                    pass
            if same_source:
                msg = "Output path must not refer to the source PDF."
                raise ValueError(msg)
            if output_file.exists() and output_file.is_dir():
                msg = f"Output path is a directory: {output_file}"
                raise ValueError(msg)
        if args.metadata and not args.analyze:
            error_prefix = "Error reading PDF metadata"
            _report_inspection(
                pdf_path, get_pdf_metadata(pdf_path), documents, sort_keys=True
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
            result = get_pdf_metadata(pdf_path, pages=selected, on_page=on_page)
            assessment = result["extraction_assessment"]
            if assessment is None:
                print(
                    f"{error_prefix}: PDF is password-protected: {pdf_path}. Routing needs the "
                    "decrypted file; decrypt it first (--metadata reports "
                    "is_encrypted and needs_password).",
                    file=sys.stderr,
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
                "assessed_pages": assessed_pages,
                "dense_vector_pages": assessment["dense_vector_pages"],
                "dense_image_pages": assessment["dense_image_pages"],
            }
            _report_inspection(pdf_path, payload, documents, sort_keys=True)
            return 0
        if args.list_images:
            error_prefix = "Error listing PDF images"
            _report_inspection(
                pdf_path, list_page_images(pdf_path, pages=args.pages), documents
            )
            return 0

        if args.render_pages:
            error_prefix = "Error rendering PDF pages"
            rendered_paths = render_page_images(
                pdf_path,
                args.render_pages.expanduser(),
                pages=args.pages,
                dpi=args.dpi,
            )
            if not args.quiet:
                if rendered_paths:
                    for img_path in rendered_paths:
                        print(f"Wrote {img_path}")
                else:
                    print("No pages rendered.")
            return 0

        if _tables_only(args, output_file):
            error_prefix = "Error extracting PDF tables"
        return _extract_and_write(args, pdf_path, output_file, documents)
    except Exception as exc:
        source = f" ({pdf_path})" if batch else ""
        message = str(exc)
        if not message.strip():
            message = type(exc).__name__
        print(f"{error_prefix}{source}: {message}", file=sys.stderr)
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
    with discard_new_artefacts_on_error(
        independent=True,
        images_output=images_output,
        output_file=output_file,
        tables_output=tables_output,
        contact_sheet=(args.contact_sheet.expanduser() if args.contact_sheet else None),
    ):
        if tables_output is not None and _tables_only(args, output_file):
            # Tables only: no Markdown is produced, so analyze the pages once here.
            _write_tables(
                extract_tables_from_pdf(pdf_path, pages=args.pages),
                tables_output,
                pdf_path,
                quiet=args.quiet,
            )
            return 0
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
        status_stream = sys.stderr if output_file is None else sys.stdout
        on_progress = (
            None if args.quiet or sys.stderr is None else _extraction_progress_printer()
        )
        table_paths: list[Path] = []
        if tables_output is not None:
            # Markdown and tables together: one page analysis feeds both (INV-23).
            text, tables = extract_text_and_tables(
                pdf_path, options, on_progress=on_progress
            )
            table_paths = _write_tables(
                tables,
                tables_output,
                pdf_path,
                quiet=args.quiet,
                status_stream=status_stream,
            )
        else:
            text = extract_with_tables(
                pdf_path, options, collect_tables=False, on_progress=on_progress
            )[0]

        summary_line = text.partition("\n")[0]
        pages_with_warnings, warning_counts = parse_extraction_summary(summary_line)
        failed_pages = failed_page_numbers(text)
        if pages_with_warnings:
            print(
                summary_line.removeprefix("<!-- ").removesuffix(" -->"),
                file=sys.stderr,
            )
        if failed_pages:
            print(f"failed_pages={failed_pages}", file=sys.stderr)

        if has_marker_line(text, LOW_CONFIDENCE_MARKER_PREFIX) or has_marker_line(
            text, EMPTY_OCR_MARKER
        ):
            print(
                "Warning: Low confidence or empty OCR result detected on one or more pages. "
                "Visually verify rendered fallback images before relying on numeric/tabular data.",
                file=sys.stderr,
            )

        if has_marker_line(text, "<!-- extraction-warning:"):
            print(
                "Warning: Extraction warnings detected on one or more pages. "
                "Visually verify rendered page images (--render-pages) before relying on extracted text or equations. "
                "Rendering requires a vision-capable reader: text-only agents should treat this content as unverified and escalate.",
                file=sys.stderr,
            )

        if not args.include_summary:
            text = strip_extraction_summary(text)

        sheet_paths: list[Path] = []
        if args.contact_sheet and not images_output:
            print(
                "Warning: --contact-sheet requires --images-output; skipping contact sheet.",
                file=sys.stderr,
            )
        if args.contact_sheet and images_output:
            sheet_paths = write_contact_sheets(
                images_output,
                args.contact_sheet.expanduser(),
                cols=args.contact_sheet_cols,
                max_per_sheet=args.contact_sheet_max,
                pdf_path=pdf_path,
            )

        if args.json:
            document = {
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
                },
            }
            if documents is not None:
                documents.append(document)
                return 3 if args.fail_on_warning and pages_with_warnings else 0
            text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"

        if output_file is not None:
            with publish_output(
                output_file, follow_symlinks=args.output_dir is None, preserve_mode=True
            ) as temporary:
                temporary.write_text(text, encoding="utf-8", newline="\n")
            if not args.quiet:
                print(f"Wrote {output_file}")
        # Artifact-only runs with --images-output already wrote their export: no Markdown to stdout.
        elif not _images_only(args, output_file):
            print(text, end="")

        if args.contact_sheet and images_output and not args.quiet:
            if sheet_paths:
                for sheet_path in sheet_paths:
                    print(f"Wrote {sheet_path}", file=status_stream)
            else:
                print("No images found for contact sheet.", file=status_stream)

        # Option A: every output above is already published; only the status changes.
        return 3 if args.fail_on_warning and pages_with_warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
