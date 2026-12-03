"""Request-level pipeline orchestration for PDF text extraction.

Coordinates embedded extraction, OCR fallback, table extraction, and
result assembly.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from pypdftomd.page_model import TableGrid

from pypdftomd.artefacts import (
    discard_new_artefacts_on_error,
    make_output_directory,
)
from pypdftomd.cache import ResultCache, compute_cache_key, get_result_cache
from pypdftomd.concurrency import parallel_process_pages
from pypdftomd.embedded import collected_tables, read_embedded_pages
from pypdftomd.markers import (
    EMPTY_OCR_MARKER,
    LOW_CONFIDENCE_MARKER_PREFIX,
    OCR_PAGE_RENDER_FAILED_WARNING,
    OCR_TIMEOUT_WARNING,
    _extraction_summary_body,
    format_extraction_summary,
    has_marker_line,
    has_type3_font_warning,
    has_unmapped_glyph_warning,
    strip_extraction_summary,
    summarize_page_warnings,
)
from pypdftomd.metadata import (
    format_pages,
    get_pdf_metadata,
    has_extracted_content,
    require_unlocked_pdf,
    selected_page_numbers,
)
from pypdftomd.ocr import (
    DEFAULT_OCR_TIMEOUT,
    OCR_DPI,
    append_backend_warning,
    emit_backend_stderr,
    probe_ocr_backend,
    read_ocr_pages,
)
from pypdftomd.quality import (
    has_meaningful_text,
    has_readable_words,
    is_text_corrupted,
)
from pypdftomd.types import (
    DEFAULT_CACHE_SENTINEL,
    ExtractionOptions,
    PageResult,
    ProgressCallback,
    WarningKind,
    require_positive_int,
    require_positive_int_dpi,
)


def _as_page_result(
    item: PageResult | tuple[int, str], *, check_corruption: bool
) -> PageResult:
    """Convert a PageResult or legacy 2-tuple into a PageResult.

    ``check_corruption`` gates the page-text corruption check. Only OCR
    fallback routing reads ``is_corrupted``, so callers pass
    ``options.ocr_fallback`` and skip the check when nothing would read it.
    """
    res = (
        item
        if isinstance(item, PageResult)
        else PageResult(page_number=item[0], text=item[1])
    )
    res_warnings: set[WarningKind] = set(res.warnings)
    if "type3" not in res_warnings and has_type3_font_warning(res.text):
        res_warnings.add("type3")
    if "unmapped_glyphs" not in res_warnings and has_unmapped_glyph_warning(res.text):
        res_warnings.add("unmapped_glyphs")
    res.warnings = frozenset(res_warnings)
    if check_corruption and not res.is_corrupted and is_text_corrupted(res.text):
        res.is_corrupted = True
    if res.has_meaningful_text and not has_meaningful_text(res.text):
        res.has_meaningful_text = False
    if res.has_readable_words and not has_readable_words(res.text):
        res.has_readable_words = False
    return res


def _add_warning(
    warnings: frozenset[WarningKind], extra: WarningKind
) -> frozenset[WarningKind]:
    """Return a new frozenset containing the extra warning added to warnings."""
    s: set[WarningKind] = set(warnings)
    s.add(extra)
    return frozenset(s)


def _is_cacheable(options: ExtractionOptions, cache: ResultCache | None = None) -> bool:
    """Return True if request has no asset side effects and cache is enabled."""
    eligible = options.images_output is None and options.output_file is None
    return eligible and (cache.is_enabled() if cache is not None else True)


def _route_ocr_pages(pages: list[PageResult], options: ExtractionOptions) -> list[int]:
    """Return 1-indexed page numbers requiring OCR fallback."""
    if not options.ocr_fallback:
        return []
    return [
        page.page_number
        for page in pages
        if (not page.has_meaningful_text)
        or ("type3" in page.warnings)
        or ("unmapped_glyphs" in page.warnings)
        or (not options.no_heuristics and page.is_corrupted)
        or (
            not options.no_heuristics
            and page.has_meaningful_text
            and not page.has_readable_words
        )
    ]


def _append_unavailable_warnings(
    pages: list[PageResult], routed: set[int], ocr_engine: str
) -> list[PageResult]:
    return [
        replace(
            p,
            text=append_backend_warning(p.text, p.page_number, ocr_engine)
            if p.page_number in routed
            else p.text,
            warnings=_add_warning(p.warnings, "ocr_backend_unavailable")
            if p.page_number in routed
            else p.warnings,
        )
        for p in pages
    ]


_OCR_FAILURE_PREFIXES = tuple(
    warning[: warning.index("{")]
    for warning in (OCR_TIMEOUT_WARNING, OCR_PAGE_RENDER_FAILED_WARNING)
)


def _is_failed_ocr_page(ocr_text: str) -> bool:
    """Return True if an OCR page result carries a recognition or render failure."""
    return any(has_marker_line(ocr_text, prefix) for prefix in _OCR_FAILURE_PREFIXES)


def _keep_embedded_text(embedded_text: str, failed_ocr_text: str) -> str:
    """Return the embedded text followed by a failed OCR page's markers.

    The failed result's image references are dropped because the embedded text
    already carries them; its failure marker and visual fallback link stay.
    """
    notes = [
        part
        for part in failed_ocr_text.split("\n\n")
        if part.strip() and not part.startswith("![Image")
    ]
    return "\n\n".join(part for part in (embedded_text.rstrip(), *notes) if part)


def _restore_native_headings(native_text: str, ocr_text: str) -> str:
    """Restore heading markup only at unique, exact OCR line matches."""
    headings: dict[str, str] = {}
    native_counts: Counter[str] = Counter()
    for line in native_text.splitlines():
        match = re.fullmatch(r"#{1,6}\s+(.+)", line)
        if match is None:
            continue
        title = " ".join(match.group(1).split())
        headings[title] = line
        native_counts[title] += 1
    if not headings:
        return ocr_text
    lines = ocr_text.splitlines(keepends=True)
    ocr_counts = Counter(" ".join(line.split()) for line in lines)
    restored: list[str] = []
    for line in lines:
        title = " ".join(line.split())
        if title in headings and native_counts[title] == ocr_counts[title] == 1:
            ending = line[len(line.rstrip("\r\n")) :]
            restored.append(headings[title] + ending)
        else:
            restored.append(line)
    return "".join(restored)


def _page_has_recoverable_text(page: PageResult) -> bool:
    """Ignore emitted image links while retaining matching text from the PDF."""
    if not page._image_references:
        return has_extracted_content(page.text.strip())
    generated = Counter(page._image_references)
    lines: list[str] = []
    for line in page.text.strip().splitlines():
        if generated[line]:
            generated[line] -= 1
        else:
            lines.append(line)
    return has_extracted_content("\n".join(lines))


def _preserve_ocr_fallback_line(line: str) -> bool:
    """Keep embedded warnings and glyph fallback references through OCR replacement."""
    return line.startswith("<!-- extraction-warning") or "unmapped_fallback" in line


def _merge_ocr(
    pages: list[PageResult], ocr_results: dict[int, PageResult]
) -> list[PageResult]:
    """Merge OCR text, retaining warnings and uniquely matched native headings."""
    merged: list[PageResult] = []
    for page in pages:
        ocr = ocr_results.get(page.page_number)
        if ocr is None:
            merged.append(page)
            continue
        if _is_failed_ocr_page(ocr.text):
            merged.append(replace(page, text=_keep_embedded_text(page.text, ocr.text)))
            continue
        preserved = "\n\n".join(
            line for line in page.text.splitlines() if _preserve_ocr_fallback_line(line)
        )
        if has_extracted_content(ocr.text):
            ocr = replace(ocr, text=_restore_native_headings(page.text, ocr.text))
        elif not (
            page.warnings & {"type3", "unmapped_glyphs"}
            or page.is_corrupted
            or not has_extracted_content(page.text)
        ):
            merged.append(replace(page, provenance="ocr"))
            continue
        preserved_references = tuple(
            link for link in page._image_references if _preserve_ocr_fallback_line(link)
        )
        merged.append(
            replace(
                page,
                text=f"{preserved}\n\n{ocr.text}" if preserved else ocr.text,
                provenance="ocr",
                _image_references=preserved_references + ocr._image_references,
            )
        )
    return merged


def extract_text_from_pdf(
    pdf_path: Path,
    *,
    options: ExtractionOptions | None = None,
    page_breaks: bool = True,
    ocr_fallback: bool = False,
    force_ocr: bool = False,
    no_heuristics: bool = False,
    pages: str | None = None,
    images_output: Path | None = None,
    output_file: Path | None = None,
    workers: int | None = None,
    ocr_dpi: int = OCR_DPI,
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
    ocr_engine: str = "tesseract",
    fast: bool = False,
    include_summary: bool = False,
    cache_dir: Path | str | None = DEFAULT_CACHE_SENTINEL,
) -> str:
    """Extract readable text from a PDF with optional OCR fallback and parallelization.

    Partial output retains page failure markers under
    ``embedded_extraction_failed``, ``table_detection_failed``, or
    ``ocr_page_render_failed`` and is never cached. With ``include_summary``,
    line 1 is the ``<!-- extraction-summary: ... -->`` comment; it is absent by
    default and the setting does not affect caching.

    When ``options`` is supplied, all other keyword arguments are ignored
    (API-12 in ``docs/contract.md``).

    Raises:
        RuntimeError: If extraction fails, the PDF is encrypted/unhandled, or no text is recoverable.
        ValueError: If ``ocr_dpi`` or ``ocr_timeout`` is not a positive ``int``.
    """
    if options is None:
        options = ExtractionOptions(
            page_breaks=page_breaks,
            ocr_fallback=ocr_fallback,
            force_ocr=force_ocr,
            no_heuristics=no_heuristics,
            pages=pages,
            images_output=images_output,
            output_file=output_file,
            workers=workers,
            ocr_dpi=ocr_dpi,
            ocr_timeout=ocr_timeout,
            ocr_engine=ocr_engine,
            fast=fast,
            include_summary=include_summary,
            cache_dir=DEFAULT_CACHE_SENTINEL if cache_dir is ... else cache_dir,
        )
    return extract_with_tables(pdf_path, options, collect_tables=False)[0]


def _apply_summary_option(text: str, options: ExtractionOptions) -> str:
    """Return the result text, with the summary line only when opted in.

    Args:
        text: Full result text, whose first line is the summary comment.
        options: Request options; ``include_summary`` selects the form.

    Returns:
        str: ``text`` unchanged when ``options.include_summary`` is set, else
        ``text`` without the summary line and its blank separator.
    """
    return text if options.include_summary else strip_extraction_summary(text)


def extract_with_tables(
    pdf_path: Path,
    options: ExtractionOptions,
    *,
    collect_tables: bool,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, list[tuple[int, TableGrid]] | None]:
    """Run the extraction pipeline, optionally collecting the inline tables.

    With ``collect_tables``, the tables come from the same embedded page
    analysis that renders the Markdown, so no page is analyzed twice. They are
    ``(page_number, table)`` in page and output order, for every page that
    rendered; OCR replacement of a page's text does not remove them. The second
    value is ``None`` when no embedded analysis ran in this call (the text came
    from the result cache, or ``force_ocr`` bypassed the embedded path), and the
    caller must analyze the pages for tables itself.

    A run that raises leaves behind nothing it created: the images directory
    if the run made it, and any file the run newly wrote there or the OCR page
    images it wrote beside ``output_file``.

    Raises:
        RuntimeError: If extraction fails, the PDF is encrypted/unhandled, or no text is recoverable.
        ValueError: If ``ocr_dpi`` or ``ocr_timeout`` is not a positive ``int``.
    """
    with discard_new_artefacts_on_error(
        images_output=options.images_output, output_file=options.output_file
    ):
        return _extract_with_tables(
            pdf_path,
            options,
            collect_tables=collect_tables,
            on_progress=on_progress,
        )


def _extract_with_tables(
    pdf_path: Path,
    options: ExtractionOptions,
    *,
    collect_tables: bool,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, list[tuple[int, TableGrid]] | None]:
    """Run the pipeline of :func:`extract_with_tables`, leaving cleanup to it."""
    page_breaks, force_ocr = options.page_breaks, options.force_ocr
    pages, images_output = options.pages, options.images_output
    output_file, workers = options.output_file, options.workers
    ocr_dpi, ocr_engine = options.ocr_dpi, options.ocr_engine
    ocr_timeout = options.ocr_timeout
    fast, cache_dir = options.fast, options.cache_dir
    tables: list[tuple[int, TableGrid]] | None = None
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    require_positive_int(ocr_timeout, "ocr_timeout")

    metadata = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, metadata)
    page_numbers = selected_page_numbers(metadata["page_count"], pages)

    cache = (
        get_result_cache()
        if cache_dir in (..., DEFAULT_CACHE_SENTINEL)
        else ResultCache(cache_dir)
    )
    cache_key: str | None = None
    if _is_cacheable(options, cache):
        try:
            cache_key = compute_cache_key(pdf_path, page_numbers, options)
        except Exception:
            cache_key = None
        if cache_key is not None:
            try:
                cached = cache.get(cache_key)
            except Exception:
                cached = None
            if cached is not None:
                return _apply_summary_option(cached, options), None

    if images_output:
        make_output_directory(images_output)

    ocr_fallback_triggered = False
    backend_degraded = False
    if force_ocr:
        backend_available, backend_message = probe_ocr_backend(ocr_engine)
        if not backend_available:
            emit_backend_stderr(backend_message)
            backend_degraded = True
            raw_pages = read_embedded_pages(
                pdf_path,
                page_numbers,
                images_output=images_output,
                output_file=output_file,
                workers=workers,
                fast=fast,
                collect_tables=collect_tables,
                on_progress=on_progress,
            )
            if collect_tables:
                tables = collected_tables(raw_pages)
            page_results = [
                _as_page_result(p, check_corruption=options.ocr_fallback)
                for p in raw_pages
            ]
            extracted_pages = _append_unavailable_warnings(
                page_results, {p.page_number for p in page_results}, ocr_engine
            )
        else:
            ocr_progress = (
                (lambda done, total: on_progress("ocr", done, total))
                if on_progress is not None
                else None
            )
            raw_pages = parallel_process_pages(
                read_ocr_pages,
                pdf_path,
                page_numbers,
                workers=workers,
                on_progress=ocr_progress,
                worker_failure_kind="ocr_page_render_failed",
                images_output=images_output,
                output_file=output_file,
                ocr_dpi=ocr_dpi,
                ocr_engine=ocr_engine,
                ocr_timeout=ocr_timeout,
            )
            extracted_pages = [
                _as_page_result(p, check_corruption=options.ocr_fallback)
                for p in raw_pages
            ]
            failed_page_ids = [
                p.page_number for p in extracted_pages if _is_failed_ocr_page(p.text)
            ]
            if failed_page_ids:
                # Recovery re-extracts only the failed pages; the OCR output
                # and order of the remaining pages stand. A recovered page
                # keeps its embedded text and carries both warning sides.
                embedded_pages = {
                    p.page_number: p
                    for p in map(
                        partial(_as_page_result, check_corruption=options.ocr_fallback),
                        read_embedded_pages(
                            pdf_path,
                            failed_page_ids,
                            images_output=images_output,
                            output_file=output_file,
                            workers=workers,
                            fast=fast,
                            on_progress=on_progress,
                        ),
                    )
                }
                extracted_pages = [
                    PageResult(
                        page_number=p.page_number,
                        text=_keep_embedded_text(
                            embedded_pages[p.page_number].text, p.text
                        ),
                        warnings=p.warnings | embedded_pages[p.page_number].warnings,
                        provenance="embedded",
                        _image_references=embedded_pages[
                            p.page_number
                        ]._image_references,
                    )
                    if _is_failed_ocr_page(p.text)
                    else p
                    for p in extracted_pages
                ]
    else:
        raw_pages = read_embedded_pages(
            pdf_path,
            page_numbers,
            images_output=images_output,
            output_file=output_file,
            workers=workers,
            fast=fast,
            collect_tables=collect_tables,
            on_progress=on_progress,
        )
        if collect_tables:
            tables = collected_tables(raw_pages)
        page_results = [
            _as_page_result(p, check_corruption=options.ocr_fallback) for p in raw_pages
        ]
        pages_needing_ocr = _route_ocr_pages(page_results, options)
        if pages_needing_ocr:
            backend_available, backend_message = probe_ocr_backend(ocr_engine)
            if not backend_available:
                emit_backend_stderr(backend_message)
                backend_degraded = True
                extracted_pages = _append_unavailable_warnings(
                    page_results, set(pages_needing_ocr), ocr_engine
                )
            else:
                ocr_fallback_triggered = True
                ocr_progress = (
                    (lambda done, total: on_progress("ocr", done, total))
                    if on_progress is not None
                    else None
                )
                raw_ocr_pages = parallel_process_pages(
                    read_ocr_pages,
                    pdf_path,
                    pages_needing_ocr,
                    workers=workers,
                    on_progress=ocr_progress,
                    worker_failure_kind="ocr_page_render_failed",
                    images_output=images_output,
                    output_file=output_file,
                    ocr_dpi=ocr_dpi,
                    ocr_engine=ocr_engine,
                    ocr_timeout=ocr_timeout,
                )
                ocr_results_list = [
                    _as_page_result(p, check_corruption=options.ocr_fallback)
                    for p in raw_ocr_pages
                ]
                ocr_results = {p.page_number: p for p in ocr_results_list}
                extracted_pages = _merge_ocr(page_results, ocr_results)
        else:
            extracted_pages = page_results
    text = format_pages(extracted_pages, page_breaks=page_breaks)
    pages_with_warnings, warning_counts = summarize_page_warnings(
        [(p.page_number, p.text) for p in extracted_pages]
    )
    summary_comment = format_extraction_summary(pages_with_warnings, warning_counts)
    text = f"{summary_comment}\n\n{text}"
    has_text = (
        has_extracted_content(text)
        if images_output is None
        else any(_page_has_recoverable_text(page) for page in extracted_pages)
    )
    if has_text or backend_degraded:
        _timeout_prefix = OCR_TIMEOUT_WARNING[: OCR_TIMEOUT_WARNING.index("{")]
        timeout_or_failure = (
            has_marker_line(text, _timeout_prefix)
            or has_marker_line(text, EMPTY_OCR_MARKER)
            or has_marker_line(text, LOW_CONFIDENCE_MARKER_PREFIX)
            or "ocr_page_render_failed" in warning_counts
            or "embedded_extraction_failed" in warning_counts
            or "table_detection_failed" in warning_counts
            or any(
                p.warnings & {"embedded_extraction_failed", "table_detection_failed"}
                for p in extracted_pages
            )
        )
        if cache_key is not None and not (
            ocr_fallback_triggered or backend_degraded or timeout_or_failure
        ):
            try:
                cache.put(cache_key, text)
            except Exception:
                pass
        return _apply_summary_option(text, options), tables

    if pages_with_warnings:
        details = _extraction_summary_body(pages_with_warnings, warning_counts)
        raise RuntimeError(f"No extractable text found. Extraction warnings: {details}")

    raise RuntimeError(
        "No extractable text found. The PDF may be image-only, encrypted, or low quality."
    )


__all__ = ["ExtractionOptions", "PageResult", "extract_text_from_pdf"]
