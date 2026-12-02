"""Tesseract OCR binary resolution, version probing, TSV parsing, and recognition."""

from __future__ import annotations

import importlib
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class TesseractBinaryNotFound(RuntimeError):
    """Raised when no tesseract executable can be resolved for recognition."""


def _strip_surrounding_quotes(candidate: str) -> str:
    """Strip whitespace and one pair of matching surrounding quotes."""
    text = candidate.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    return text


def resolve_tesseract_command() -> str:
    """Resolve the tesseract executable used for direct recognition runs.

    Raises:
        TesseractBinaryNotFound: If no candidate resolves to an executable.
    """
    env_cmd = os.environ.get("TESSERACT_CMD")
    candidates: list[tuple[str, bool]] = []
    if env_cmd:
        candidates.append((env_cmd, True))
    try:
        import pytesseract  # pyright: ignore[reportMissingImports] — optional extra

        inner = getattr(pytesseract, "pytesseract", None)
        configured_cmd = getattr(inner, "tesseract_cmd", None)
        if isinstance(configured_cmd, str) and configured_cmd:
            has_path_sep = os.sep in configured_cmd or (
                os.altsep is not None and os.altsep in configured_cmd
            )
            candidates.append((configured_cmd, has_path_sep))
    except Exception:
        pass
    candidates.extend((("tesseract", False), ("tesseract.exe", False)))
    for raw_candidate, allow_direct_file in candidates:
        candidate = _strip_surrounding_quotes(raw_candidate)
        if not candidate:
            continue
        if allow_direct_file and os.path.isfile(candidate):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise TesseractBinaryNotFound(
        "No tesseract executable found (set TESSERACT_CMD or install tesseract-ocr)."
    )


def tesseract_binary_version() -> str:
    """Return the first line of ``tesseract --version`` output, ``"missing"``, or ``"unknown"``."""
    try:
        cmd = resolve_tesseract_command()
    except TesseractBinaryNotFound:
        return "missing"
    except Exception:
        return "unknown"
    try:
        proc = subprocess.run(
            [cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        lines = output.strip().splitlines()
        if not lines:
            return "unknown"
        return lines[0].strip()[:120]
    except Exception:
        return "unknown"


_TESSERACT_WRAPPER_MISSING_MESSAGE = (
    "Tesseract OCR backend unavailable: the pytesseract Python wrapper is not installed.\n"
    "Install the [ocr-tesseract] extra, e.g.:\n"
    '  pip install "pypdftomd[ocr-tesseract]"'
)
_PYTESSERACT_IMPORT_ERROR_MESSAGE = _TESSERACT_WRAPPER_MISSING_MESSAGE
_TESSERACT_BINARY_MISSING_MESSAGE = (
    "Tesseract OCR backend unavailable: the tesseract executable was not found.\n"
    "Install the tesseract binary:\n"
    "  macOS:         brew install tesseract\n"
    "  Debian/Ubuntu: sudo apt-get install tesseract-ocr\n"
    "  Windows:       winget install UB-Mannheim.TesseractOCR\n"
    "If tesseract is installed but not on PATH, set TESSERACT_CMD to the full "
    "path of the tesseract executable."
)
_TESSERACT_NOT_FOUND_MESSAGE = _TESSERACT_BINARY_MISSING_MESSAGE
_RAPID_BACKEND_MISSING_MESSAGE = (
    "Rapid OCR backend unavailable: rapidocr, onnxruntime, or opencv-python-headless is "
    "not installed.\n"
    "Install the [ocr-rapid] extra, e.g.:\n"
    '  pip install "pypdftomd[ocr-rapid]"'
)


def probe_ocr_backend(ocr_engine: str) -> tuple[bool, str | None]:
    """Probe whether the selected OCR backend is ready before OCR work.

    Returns:
        tuple[bool, str | None]: ``(available, message)`` where ``message`` is
        stderr guidance when ``available`` is ``False``, else ``None``.

    Raises:
        ValueError: If ``ocr_engine`` is not ``"tesseract"`` or ``"rapid"``.
    """
    if ocr_engine == "rapid":
        for module_name in ("cv2", "numpy", "rapidocr", "onnxruntime"):
            try:
                importlib.import_module(module_name)
            except (ImportError, OSError):
                return False, _RAPID_BACKEND_MISSING_MESSAGE
        return True, None
    if ocr_engine != "tesseract":
        raise ValueError('ocr_engine must be "tesseract" or "rapid"')
    try:
        importlib.import_module("pytesseract")
    except (ImportError, OSError):
        return False, _TESSERACT_WRAPPER_MISSING_MESSAGE
    try:
        resolve_tesseract_command()
    except TesseractBinaryNotFound:
        return False, _TESSERACT_BINARY_MISSING_MESSAGE
    return True, None


def _parse_tsv_word_data(tsv_text: str) -> dict[str, list[Any]]:
    """Parse a tesseract TSV dump into per-column lists."""
    result: dict[str, list[Any]] = {}
    rows = [row.split("\t") for row in tsv_text.strip().split("\n")]
    if len(rows) < 2:
        return result
    header = rows.pop(0)
    length = len(header)
    if len(rows[-1]) < length:
        rows[-1].append("")
    str_col_idx = length - 1
    for i, head in enumerate(header):
        column: list[Any] = []
        for row in rows:
            if len(row) <= i:
                continue
            if i != str_col_idx:
                try:
                    column.append(int(float(row[i])))
                except ValueError:
                    column.append(row[i])
            else:
                column.append(row[i])
        result[head] = column
    return result


DEFAULT_OMP_THREAD_LIMIT = "1"


def _tesseract_subprocess_env() -> dict[str, str]:
    """Build the subprocess environment for Tesseract, defaulting ``OMP_THREAD_LIMIT=1``.

    Tesseract's OpenMP threads oversubscribe CPU cores under multi-worker OCR
    and cause per-page timeouts. Respect an explicit non-empty
    ``OMP_THREAD_LIMIT`` set by the caller without mutating ``os.environ``.
    """
    env = os.environ.copy()
    if not env.get("OMP_THREAD_LIMIT", "").strip():
        env["OMP_THREAD_LIMIT"] = DEFAULT_OMP_THREAD_LIMIT
    return env


def _run_tesseract(cmd: list[str], timeout: int, purpose: str) -> None:
    """Run one tesseract process with the resolved command as ``cmd[0]``.

    Raises:
        OSError: If the command cannot be started.
        TimeoutError: If the process exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero.
    """
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=_tesseract_subprocess_env(),
            timeout=timeout or None,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Tesseract {purpose} timed out after {timeout} seconds"
        ) from exc
    if completed.returncode != 0:
        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        if len(stderr_text) > 1000:
            omitted = len(stderr_text) - 1000
            stderr_snippet = (
                f"{stderr_text[:500]}...[omitted {omitted} chars]..."
                f"{stderr_text[-500:]}"
            )
        else:
            stderr_snippet = stderr_text
        raise RuntimeError(
            f"Tesseract {purpose} failed (exit {completed.returncode}): {stderr_snippet}"
        )


def tesseract_recognition(
    image: Any,
    config: str | None = None,
    timeout: int = 60,
) -> tuple[str, dict[str, list[Any]] | None]:
    """Run one tesseract invocation producing both TXT text and TSV word data.

    Raises:
        TesseractBinaryNotFound: If no tesseract executable can be resolved.
        TimeoutError: If recognition exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero or writes no TXT output.
    """
    command = resolve_tesseract_command()
    config_tokens = shlex.split(config or "", posix=(os.name != "nt"))
    with tempfile.TemporaryDirectory(prefix="tess_") as workdir:
        input_path = os.path.join(workdir, "input.png")
        output_base = os.path.join(workdir, "output")
        image.save(input_path, format="PNG")
        cmd = [
            command,
            input_path,
            output_base,
            *config_tokens,
            "-c",
            "tessedit_create_tsv=1",
            "txt",
        ]
        _run_tesseract(cmd, timeout, "recognition")
        txt_path = f"{output_base}.txt"
        tsv_path = f"{output_base}.tsv"
        if not os.path.exists(txt_path):
            raise RuntimeError("Tesseract recognition produced no TXT output")
        txt = Path(txt_path).read_text(encoding="utf-8", errors="replace")
        if not os.path.exists(tsv_path):
            return txt, None
        tsv = Path(tsv_path).read_text(encoding="utf-8", errors="replace")
        return txt, _parse_tsv_word_data(tsv)


def tesseract_orientation(image: Any, timeout: int = 60) -> str:
    """Return tesseract's orientation and script detection (``--psm 0``) text.

    Runs the command resolved for recognition, per call, with the arguments
    pytesseract's ``image_to_osd`` uses; pytesseract's module-global command is
    never changed.

    Raises:
        TesseractBinaryNotFound: If no tesseract executable can be resolved.
        OSError: If the command cannot be started.
        TimeoutError: If detection exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero or writes no OSD output.
    """
    command = resolve_tesseract_command()
    with tempfile.TemporaryDirectory(prefix="tess_") as workdir:
        input_path = os.path.join(workdir, "input.png")
        output_base = os.path.join(workdir, "output")
        image.save(input_path, format="PNG")
        cmd = [command, input_path, output_base, "-l", "osd", "--psm", "0"]
        _run_tesseract(cmd, timeout, "orientation detection")
        osd_path = f"{output_base}.osd"
        if not os.path.exists(osd_path):
            raise RuntimeError("Tesseract orientation detection produced no OSD output")
        return Path(osd_path).read_text(encoding="utf-8", errors="replace")


def tesseract_exception_types(
    pytesseract_mod: Any,
) -> tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """Build exception tuples for missing binary and runtime OCR failures."""
    not_found_raw = getattr(pytesseract_mod, "TesseractNotFoundError", None)
    binary_not_found: tuple[type[BaseException], ...] = (TesseractBinaryNotFound,)
    if isinstance(not_found_raw, type) and issubclass(not_found_raw, BaseException):
        binary_not_found += (not_found_raw,)

    ocr_errors: list[type[BaseException]] = [TimeoutError, RuntimeError]
    err_raw = getattr(pytesseract_mod, "TesseractError", None)
    if isinstance(err_raw, type) and issubclass(err_raw, BaseException):
        ocr_errors.append(err_raw)
    inner = getattr(pytesseract_mod, "pytesseract", None)
    timeout_raw = getattr(inner, "TimeoutError", None) if inner is not None else None
    if isinstance(timeout_raw, type) and issubclass(timeout_raw, BaseException):
        ocr_errors.append(timeout_raw)
    return binary_not_found, tuple(ocr_errors)


__all__ = [
    "_PYTESSERACT_IMPORT_ERROR_MESSAGE",
    "_RAPID_BACKEND_MISSING_MESSAGE",
    "_TESSERACT_BINARY_MISSING_MESSAGE",
    "_TESSERACT_NOT_FOUND_MESSAGE",
    "_TESSERACT_WRAPPER_MISSING_MESSAGE",
    "TesseractBinaryNotFound",
    "_parse_tsv_word_data",
    "resolve_tesseract_command",
    "_strip_surrounding_quotes",
    "tesseract_binary_version",
    "tesseract_exception_types",
    "tesseract_orientation",
    "tesseract_recognition",
    "probe_ocr_backend",
]
