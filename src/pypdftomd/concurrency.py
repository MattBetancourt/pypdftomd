"""Multiprocessing and concurrency helpers for parallel PDF page extraction."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast

from pypdftomd.artifacts import (
    current_artifact_journal,
    use_artifact_journal,
    use_worker_output_staging,
    worker_output_staging,
)
from pypdftomd.markers import (
    EMBEDDED_EXTRACTION_FAILED_WARNING,
    OCR_PAGE_RENDER_FAILED_WARNING,
)
from pypdftomd.stderr_warnings import (
    CLI_DIAGNOSTICS,
    cli_diagnostics_to_stderr,
)
from pypdftomd.types import PageResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# Conservative per-worker memory budget (MiB) for the memory-aware auto cap.
# Combined with RESERVED_MB headroom, keeps multi-worker extraction and OCR
# pixmaps within typical host RAM limits.
PER_WORKER_MB = 500
# RAM headroom (MiB) reserved for the OS, parent process, and page cache
# before dividing the remainder among workers.
RESERVED_MB = 1024
# Conservative auto-worker ceiling when available RAM cannot be measured on the
# current platform (e.g. psutil absent and native OS probes unavailable).
UNKNOWN_MEMORY_WORKER_CAP = 2
# Max pages per worker chunk. A 24-page academic PDF at ~220-400 MiB per
# single-page run fits comfortably, but handing a worker 12+ dense pages
# (OCR pixmaps + page geometry + decoded line dicts) stacks peak RSS
# per process instead of spreading it. Bound chunks so extra parallelism
# comes from more workers (each RAM-budgeted above), not fatter chunks.
MAX_PAGES_PER_CHUNK = 4

# Errors that mean "a process pool is not usable in this environment", as opposed
# to "a worker raised while processing a page". Only the former justifies silently
# re-running the whole page set sequentially.
#   OSError          - fork/spawn failure, missing /dev/shm, EMFILE, PermissionError
#   NotImplementedError / ImportError - platform lacks working multiprocessing
#                      semaphores (e.g. some sandboxes, minimal containers)
#   BrokenProcessPool - pool died before/while accepting work
#   RuntimeError     - "cannot schedule new futures after shutdown", bad/unset
#                      multiprocessing start method
POOL_UNAVAILABLE_ERRORS = (
    OSError,
    NotImplementedError,
    ImportError,
    BrokenProcessPool,
    RuntimeError,
)


def chunk_list[T](items: list[T], num_chunks: int) -> list[list[T]]:
    """Partition a list of items into approximately equal-sized chunks.

    Args:
        items: Sequence of elements to divide.
        num_chunks: Number of chunk buckets to partition items into.

    Returns:
        List of chunk lists partitioned as evenly as possible.
    """
    if not items or num_chunks <= 0:
        return []
    num_chunks = min(num_chunks, len(items))
    k, m = divmod(len(items), num_chunks)
    chunks = []
    for i in range(num_chunks):
        start = i * k + min(i, m)
        end = (i + 1) * k + min(i + 1, m)
        chunks.append(items[start:end])
    return chunks


def _windows_available_memory_mb() -> float | None:
    """Return available physical RAM (MiB) on Windows via GlobalMemoryStatusEx."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        if status.ullAvailPhys <= 0:
            return None
        return float(status.ullAvailPhys) / (1024 * 1024)
    except Exception:
        return None


def _proc_meminfo_available_mb() -> float | None:
    """Return MemAvailable (MiB) from /proc/meminfo on Linux, or None."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        if kb > 0:
                            return kb / 1024.0
                    break
    except Exception:
        return None
    return None


def _available_memory_mb() -> float | None:
    """Return usable RAM (MiB) or None when it cannot be determined."""
    try:
        import psutil

        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:
        pass
    win_avail = _windows_available_memory_mb()
    if win_avail is not None:
        return win_avail
    proc_avail = _proc_meminfo_available_mb()
    if proc_avail is not None:
        return proc_avail
    try:
        sysconf = getattr(os, "sysconf", None)
        if sysconf is None:
            return None
        pagesize = sysconf("SC_PAGE_SIZE")
        avail_pages = sysconf("SC_AVPHYS_PAGES")
        if pagesize <= 0 or avail_pages <= 0:
            return None
        return (pagesize * avail_pages) / (1024 * 1024)
    except Exception:
        return None


def memory_worker_cap(per_worker_mb: float = PER_WORKER_MB) -> int | None:
    """Return a worker ceiling from available RAM, or None when unknown.

    Budget: (available - RESERVED_MB) // PER_WORKER_MB, floored at 1 when
    any positive headroom remains; None when RAM cannot be read.
    """
    available = _available_memory_mb()
    if available is None:
        return None
    headroom = available - RESERVED_MB
    if headroom <= 0:
        return 1
    return max(1, int(headroom // per_worker_mb))


def resolve_worker_count(requested_workers: int | None, num_items: int) -> int:
    """Determine the optimal number of worker processes to use.

    Args:
        requested_workers: Explicit worker count or None for automatic calculation.
        num_items: Total number of work items (e.g., pages) to process.

    Returns:
        Effective worker count resolved within bounds [1, min(cpu_count, num_items, 8)],
        further capped by available RAM for the auto (None) path (or by
        UNKNOWN_MEMORY_WORKER_CAP when available RAM cannot be measured). Explicit
        --workers requests are honored as-is so callers retain deterministic control.
    """
    if requested_workers is not None:
        return max(1, min(requested_workers, num_items))
    if num_items <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    # Cap auto-workers at min(cpu_count, num_items, 8) to avoid fork thrashing
    auto = max(1, min(cpu_count, num_items, 8))
    mem_cap = memory_worker_cap()
    if mem_cap is not None:
        auto = min(auto, max(1, mem_cap))
    else:
        auto = min(auto, UNKNOWN_MEMORY_WORKER_CAP)
    return auto


def _dispatch_worker[PageT: PageResult | tuple[int, str]](
    worker_fn: Callable[..., list[PageT]],
    pdf_path: Path,
    chunk: list[int],
    kwargs: dict[str, Any],
    journal: Path | None,
    cli_diagnostics: bool,
    stage: tuple[Path, Path] | None,
) -> list[PageT]:
    """Top-level helper executed inside child worker processes."""
    with (
        use_artifact_journal(journal),
        use_worker_output_staging(stage),
        cli_diagnostics_to_stderr(cli_diagnostics),
    ):
        return worker_fn(pdf_path, chunk, **kwargs)


def parallel_process_pages[PageT: PageResult | tuple[int, str]](
    worker_fn: Callable[..., list[PageT]],
    pdf_path: Path,
    page_numbers: list[int],
    *,
    workers: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_chunk_complete: Callable[[list[int]], None] | None = None,
    worker_failure_kind: Literal[
        "embedded_extraction_failed", "ocr_page_render_failed"
    ] = "embedded_extraction_failed",
    **kwargs: Any,
) -> list[PageT]:
    """Process PDF pages in parallel across multiple worker processes.

    Cleanly degrades to sequential in-process execution when workers=1 or
    for single-page tasks.

    Args:
        worker_fn: Top-level callable taking (pdf_path, page_chunk, **kwargs)
                   and returning list[tuple[page_number, text]].
        pdf_path: Path to the PDF file.
        page_numbers: List of 1-indexed page numbers.
        workers: Optional explicit worker process count.
        on_progress: Optional parent-process-only callback invoked as
            ``on_progress(pages_done, pages_total)`` once at phase start
            (``0, total``) and again as each chunk completes. Never pickled
            or passed to worker processes.
        on_chunk_complete: Optional parent-process-only callback invoked with
            the list of 1-based page numbers in each chunk as it completes
            (in completion order, including sequential fallback and isolated
            single-page retries). Never pickled or passed to worker processes.
        worker_failure_kind: Page failure used only if an isolated retry worker
            also terminates. OCR callers select their render-failure marker.
        **kwargs: Extra keyword arguments passed to worker_fn.

    Returns:
        Sorted list of (page_number, text) tuples.

    Raises:
        RuntimeError: If a fresh subprocess cannot be started for crash recovery.
        Exception: Unexpected Python exceptions from workers propagate unchanged.
    """
    if not page_numbers:
        return []

    total_pages = len(page_numbers)
    actual_workers = resolve_worker_count(workers, total_pages)

    def _bounded_chunks() -> list[list[int]]:
        """Split the page set into MAX_PAGES_PER_CHUNK slices in order."""
        base = (
            chunk_list(page_numbers, actual_workers)
            if actual_workers > 1
            else [list(page_numbers)]
        )
        if not any(len(chunk) > MAX_PAGES_PER_CHUNK for chunk in base):
            return base
        bounded: list[list[int]] = []
        for chunk in base:
            bounded.extend(
                chunk[i : i + MAX_PAGES_PER_CHUNK]
                for i in range(0, len(chunk), MAX_PAGES_PER_CHUNK)
            )
        return bounded

    chunks = _bounded_chunks()

    def _run_sequential() -> list[PageT]:
        # Sequential: stream bounded slices so a 1-worker run never holds
        # a whole document (page_records, raw_blocks, line dicts) at once.
        seq_results: list[PageT] = []
        done = 0
        for chunk in chunks:
            seq_results.extend(worker_fn(pdf_path, chunk, **kwargs))
            done += len(chunk)
            if on_progress is not None:
                on_progress(done, total_pages)
            if on_chunk_complete is not None:
                on_chunk_complete(list(chunk))
        seq_results.sort(key=lambda item: item[0])
        return seq_results

    if on_progress is not None:
        on_progress(0, total_pages)

    if actual_workers <= 1 or total_pages == 1 or len(chunks) <= 1:
        return _run_sequential()

    # A process death can break unrelated queued futures. Drain every accepted
    # future, then isolate only unconfirmed pages after the old pool is stopped.
    try:
        executor: ProcessPoolExecutor | None = ProcessPoolExecutor(
            max_workers=actual_workers
        )
    except BrokenProcessPool:
        executor = None
    except POOL_UNAVAILABLE_ERRORS:
        return _run_sequential()

    image_dir = kwargs.get("images_output")
    output_file = kwargs.get("output_file")
    if (
        image_dir is None
        and worker_failure_kind == "ocr_page_render_failed"
        and output_file is not None
    ):
        image_dir = output_file.parent

    fallback_sequential = False
    with ExitStack() as staging_stack:
        try:
            stage = staging_stack.enter_context(worker_output_staging(image_dir))
        except BaseException:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            raise
        task_fn = partial(
            _dispatch_worker,
            worker_fn,
            pdf_path,
            kwargs=kwargs,
            journal=current_artifact_journal(),
            cli_diagnostics=CLI_DIAGNOSTICS.get(),
            stage=stage,
        )
        results: list[PageT] = []
        confirmed: set[int] = set()
        done = 0

        def accept(chunk: list[int], pages: list[PageT]) -> None:
            nonlocal done
            results.extend(pages)
            confirmed.update(chunk)
            done += len(chunk)
            if on_progress is not None:
                on_progress(done, total_pages)
            if on_chunk_complete is not None:
                on_chunk_complete(list(chunk))

        def failed_page(number: int) -> list[PageT]:
            template = (
                OCR_PAGE_RENDER_FAILED_WARNING
                if worker_failure_kind == "ocr_page_render_failed"
                else EMBEDDED_EXTRACTION_FAILED_WARNING
            )
            # PageResult implements the legacy tuple protocol used by workers.
            return cast(
                "list[PageT]",
                [
                    PageResult(
                        page_number=number,
                        text=template.format(page_number=number),
                        warnings=frozenset({worker_failure_kind}),
                        has_meaningful_text=False,
                        has_readable_words=False,
                        provenance="embedded"
                        if worker_failure_kind == "embedded_extraction_failed"
                        else "ocr",
                    )
                ],
            )

        if executor is not None:
            with executor:
                pending = {}
                for chunk in chunks:
                    try:
                        pending[executor.submit(task_fn, chunk)] = chunk
                    except BrokenProcessPool:
                        break
                    except POOL_UNAVAILABLE_ERRORS:
                        if pending:
                            # Accepted work may have side effects; never replay it
                            # in the parent after a submission failure.
                            raise
                        executor.shutdown(wait=True, cancel_futures=True)
                        fallback_sequential = True
                        break
                if not fallback_sequential:
                    for future in as_completed(pending):
                        try:
                            pages = future.result()
                        except BrokenProcessPool:
                            continue
                        accept(pending[future], pages)

        if not fallback_sequential:
            for number in page_numbers:
                if number in confirmed:
                    continue
                with ExitStack() as stack:
                    try:
                        retry = stack.enter_context(ProcessPoolExecutor(max_workers=1))
                        future = retry.submit(task_fn, [number])
                    except BrokenProcessPool:
                        pages = failed_page(number)
                    except POOL_UNAVAILABLE_ERRORS as exc:
                        raise RuntimeError(
                            f"Could not isolate worker page {number} in a fresh subprocess. "
                            "Retry with --workers 1 or isolate pages with --pages."
                        ) from exc
                    else:
                        try:
                            pages = future.result()
                        except BrokenProcessPool:
                            pages = failed_page(number)
                accept([number], pages)

            results.sort(key=lambda item: item[0])
            return results

    return _run_sequential()


__all__ = [
    "chunk_list",
    "resolve_worker_count",
    "memory_worker_cap",
    "parallel_process_pages",
    "MAX_PAGES_PER_CHUNK",
    "PER_WORKER_MB",
    "RESERVED_MB",
    "UNKNOWN_MEMORY_WORKER_CAP",
]
