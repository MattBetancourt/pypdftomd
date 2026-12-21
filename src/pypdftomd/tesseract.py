"""Tesseract OCR binary resolution, version probing, TSV parsing, and recognition."""

from __future__ import annotations

import importlib
import os
import shlex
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


def _windows_executable_suffixes() -> list[str]:
    """Return the upper-case ``PATHEXT`` suffixes that mark a Windows executable."""
    raw = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
    return [item.upper() for item in raw.split(os.pathsep) if item]


def _is_executable_file(path: str) -> bool:
    """Return whether ``path`` names an existing file the OS may execute.

    POSIX requires the execute permission bit; Windows additionally requires a
    ``PATHEXT`` suffix, since every file there reports itself executable.
    """
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        return False
    if os.name == "nt":
        return os.path.splitext(path)[1].upper() in _windows_executable_suffixes()
    return True


def _direct_executable(candidate: str) -> str | None:
    """Return the executable file a path with a directory part names, or ``None``.

    On Windows a path without a ``PATHEXT`` suffix also tries each suffix, as
    ``shutil.which`` does. Bare names are never accepted here: they would be
    resolved against the current directory.
    """
    if _is_executable_file(candidate):
        return candidate
    if os.name == "nt" and os.path.splitext(candidate)[1].upper() not in (
        _windows_executable_suffixes()
    ):
        for suffix in _windows_executable_suffixes():
            if _is_executable_file(candidate + suffix):
                return candidate + suffix
    return None


def _find_on_path(name: str) -> str | None:
    """Find an executable ``name`` in the ``PATH`` entries, never the current directory.

    Empty entries, ``.`` and any entry naming the current directory are skipped,
    so a file planted in the working directory is never resolved. The process
    environment is read, not changed.
    """
    names = [name]
    if os.name == "nt":
        suffixes = _windows_executable_suffixes()
        if os.path.splitext(name)[1].upper() not in suffixes:
            names = [name + suffix for suffix in suffixes]
    current = os.path.normcase(os.path.realpath(os.curdir))
    for entry in os.environ.get("PATH", os.defpath).split(os.pathsep):
        entry = entry.strip('"')
        if not entry or os.path.normcase(os.path.realpath(entry)) == current:
            continue
        for candidate_name in names:
            candidate = os.path.join(entry, candidate_name)
            if _is_executable_file(candidate):
                return candidate
    return None


def resolve_tesseract_command() -> str:
    """Resolve the tesseract executable used for direct recognition runs.

    ``TESSERACT_CMD`` is used when it names an existing executable file;
    otherwise (and for the default ``tesseract`` names) the ``PATH`` entries
    are searched, excluding the current directory.

    Raises:
        TesseractBinaryNotFound: If no candidate resolves to an executable.
    """
    env_cmd = os.environ.get("TESSERACT_CMD")
    candidates: list[tuple[str, bool]] = []
    if env_cmd:
        candidates.append((env_cmd, True))
    candidates.extend((("tesseract", False), ("tesseract.exe", False)))
    for raw_candidate, allow_direct_file in candidates:
        candidate = _strip_surrounding_quotes(raw_candidate)
        if not candidate:
            continue
        if os.path.dirname(candidate):
            if allow_direct_file:
                direct = _direct_executable(candidate)
                if direct:
                    return direct
            continue
        resolved = _find_on_path(candidate)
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
            check=False,
        )
        if proc.returncode != 0:
            return "unknown"
        output = (proc.stdout or "") + (proc.stderr or "")
        lines = output.strip().splitlines()
        if not lines:
            return "unknown"
        return lines[0].strip()[:120]
    except Exception:
        return "unknown"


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
        resolve_tesseract_command()
    except TesseractBinaryNotFound:
        return False, _TESSERACT_BINARY_MISSING_MESSAGE
    return True, None


def _parse_tsv_word_data(tsv_text: str) -> dict[str, list[Any]]:
    """Parse a tesseract TSV dump into per-column lists."""
    heading, *rows = tsv_text.replace("\r\n", "\n").strip("\r\n").split("\n")
    if not rows:
        return {}
    header = heading.split("\t")
    width = len(header)
    complete_rows = [
        cells for row in rows if len(cells := row.split("\t", width - 1)) >= width
    ]
    result: dict[str, list[Any]] = {}
    for index, name in enumerate(header):
        column: list[Any] = []
        for cells in complete_rows:
            value: str | int = cells[index]
            if index != width - 1:
                try:
                    value = int(float(value))
                except ValueError:
                    pass
            column.append(value)
        result[name] = column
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
        FileNotFoundError: If the command no longer exists when started.
        TimeoutError: If the process exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero or the process cannot be
            started for any reason other than a missing command (for example a
            file that is not a runnable program).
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
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise RuntimeError(f"Tesseract {purpose} could not be started: {exc}") from exc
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


_BMP_SUPPORTED_MODES: frozenset[str] = frozenset({"1", "L", "P", "RGB", "RGBA"})


def _save_tesseract_input(image: Any, workdir: str) -> str:
    """Serialize *image* into *workdir* as uncompressed BMP when Pillow supports its mode, else PNG."""
    mode = getattr(image, "mode", None)
    if mode is None or mode in _BMP_SUPPORTED_MODES:
        input_path = os.path.join(workdir, "input.bmp")
        image.save(input_path, format="BMP")
        return input_path
    input_path = os.path.join(workdir, "input.png")
    image.save(input_path, format="PNG")
    return input_path


def tesseract_recognition(
    image: Any,
    config: str | None = None,
    timeout: int = 60,
) -> tuple[str, dict[str, list[Any]] | None]:
    """Run one tesseract invocation producing both TXT text and TSV word data.

    Raises:
        TesseractBinaryNotFound: If no tesseract executable can be resolved.
        FileNotFoundError: If the command no longer exists when started.
        TimeoutError: If recognition exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero, cannot be started, or writes no
            TXT output.
    """
    command = resolve_tesseract_command()
    config_tokens = shlex.split(config or "", posix=(os.name != "nt"))
    with tempfile.TemporaryDirectory(prefix="tess_") as workdir:
        input_path = _save_tesseract_input(image, workdir)
        output_base = os.path.join(workdir, "output")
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

    Runs the command resolved for recognition, per call, with ``-l osd --psm 0``.

    Raises:
        TesseractBinaryNotFound: If no tesseract executable can be resolved.
        FileNotFoundError: If the command no longer exists when started.
        TimeoutError: If detection exceeds ``timeout`` seconds.
        RuntimeError: If tesseract exits nonzero, cannot be started, or writes no OSD output.
    """
    command = resolve_tesseract_command()
    with tempfile.TemporaryDirectory(prefix="tess_") as workdir:
        input_path = _save_tesseract_input(image, workdir)
        output_base = os.path.join(workdir, "output")
        cmd = [command, input_path, output_base, "-l", "osd", "--psm", "0"]
        _run_tesseract(cmd, timeout, "orientation detection")
        osd_path = f"{output_base}.osd"
        if not os.path.exists(osd_path):
            raise RuntimeError("Tesseract orientation detection produced no OSD output")
        return Path(osd_path).read_text(encoding="utf-8", errors="replace")


__all__ = [
    "TesseractBinaryNotFound",
    "resolve_tesseract_command",
    "tesseract_binary_version",
    "tesseract_orientation",
    "tesseract_recognition",
    "probe_ocr_backend",
]
