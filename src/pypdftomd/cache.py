"""Bounded file-based cache for extraction result markdown and fingerprints."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import stat
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from pypdftomd.tesseract import tesseract_binary_version
from pypdftomd.types import DEFAULT_CACHE_SENTINEL, ExtractionOptions

# Result cache for successful artifact-free whole-request extractions.
#
# Cache design constraints:
# - Stream/hash the PDF once per request; key canonical selected pages,
#   formatting/routing/OCR options, worker/fallback context, and
#   implementation/backend/model fingerprints.
# - Bounded writable cache with bounded pruning; unique same-directory
#   temporary files, closed handles before atomic replacement.
# - Corruption-as-miss: any read/parse failure is a miss, never an error.
# - Cache errors must not change extraction success.
# - Bypass asset-producing requests (images_output set, OCR fallback
#   images written beside output_file) and timeout/failure requests.


# Default on-disk cache directory. Caching is opt-in (default ``None``);
# pass ``cache_dir`` to ``extract_text_from_pdf`` or set
# ``PYPDFTOMD_CACHE_DIR`` for a process-wide default.
def get_default_cache_dir() -> Path | None:
    """Return the default cache directory, read lazily from environment."""
    env_dir = os.environ.get("PYPDFTOMD_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return None


# Maximum number of cache entries; the oldest are pruned on write.
_CACHE_MAX_ENTRIES: int = 128

# Largest entry file a lookup will read; a bigger file is a miss. Written
# entries are far smaller, so this only bounds a planted or corrupted file.
_CACHE_MAX_ENTRY_BYTES: int = 256 * 1024 * 1024

# Largest metadata sidecar that is read; real sidecars are a few dozen bytes.
_CACHE_META_MAX_BYTES: int = 4096

# Maximum age of orphaned temporary files before the prune sweep removes
# them. ``put`` writes via ``mkstemp`` + ``os.replace``; a crash between
# the two leaves ``<key>_*.tmp`` files that ``_prune`` (which tracks
# ``*.md`` only) would otherwise never clean up.
_CACHE_TMP_MAX_AGE_SECONDS: int = 24 * 3600

# Maximum age of legacy ``<key>.md`` files before the
# prune sweep removes them. Only hex-digest names are swept so unrelated
# user ``.md`` files sharing the directory are never deleted.
_CACHE_LEGACY_MAX_AGE_SECONDS: int = 7 * 24 * 3600

# Orphaned ``put`` temp files are named ``<key>_<random>.tmp`` (mkstemp
# ``prefix=f"{key}_"``, ``suffix=".tmp"``). Keys are blake2b
# ``digest_size=32`` hex digests, i.e. exactly 64 hex chars.
_KEY_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")
_TMP_ENTRY_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}_.*\.tmp$")
_LEGACY_ENTRY_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}\.md$")
# Namespaced entries are ``pypdftomd-<key>.md``; only that exact shape is pruned.
_ENTRY_RE: re.Pattern[str] = re.compile(r"^pypdftomd-[0-9a-f]{64}\.md$")


# Options that do not change the cached text. ``include_summary`` is applied
# when the cached text is returned, so one entry serves both settings;
# ``ocr_timeout`` only limits subprocess duration and does not alter valid output.
_UNKEYED_OPTIONS: frozenset[str] = frozenset(
    {"cache_dir", "include_summary", "ocr_timeout"}
)

# Modules imported only by the named OCR engine's stack. A cache lookup for
# one engine never imports the other engine's modules or spawns its binaries.
_OCR_ENGINE_MODULES: dict[str, tuple[str, ...]] = {
    "tesseract": (),
    "rapid": ("rapidocr", "onnxruntime", "cv2"),
}

# Shared image-preprocessing dependencies feeding either engine's rendering
# path (NumPy sample arrays, Pillow images); fingerprinted for every OCR
# request so upgrading one still invalidates cached OCR results.
_OCR_SHARED_MODULES: tuple[str, ...] = ("numpy", "PIL")

# Only the embedded (OCR-free) digest is memoized: OCR backend versions are
# mutable and must refresh on every cache lookup.
_EMBEDDED_FINGERPRINT_MEMO: str | None = None

# Package source digest is computed once per process, on the first cache key,
# and shared by both embedded and OCR implementation fingerprints. It is never
# computed when caching is off.
_SOURCE_DIGEST_MEMO: str | None = None

# One entry per package ``.py`` file: (POSIX path relative to the package,
# ``st_mtime_ns``, ``st_size``). The interpreter uses the same two fields to
# decide whether a compiled module is stale.
type _SourceSnapshot = tuple[tuple[str, int, int], ...]


def _atomic_write(path: Path, key: str, data: bytes) -> None:
    """Publish complete bytes using a same-directory temporary file."""
    fd, tmp_name = tempfile.mkstemp(suffix=".tmp", prefix=f"{key}_", dir=path.parent)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(data)
        finally:
            os.close(fd)
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _package_source_paths() -> list[str]:
    """Return the POSIX paths, relative to the package, of its ``.py`` files, sorted."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    relative: list[str] = []
    for directory, subdirectories, filenames in os.walk(package_dir):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        base = os.path.relpath(directory, package_dir)
        prefix = "" if base == "." else base.replace(os.sep, "/") + "/"
        relative.extend(f"{prefix}{name}" for name in filenames if name.endswith(".py"))
    return sorted(relative)


def _snapshot_package_sources() -> _SourceSnapshot | None:
    """Return the path, modification time and size of every package ``.py`` file.

    Only metadata is read (no file content), so this is cheap enough to run at
    import and at every cache lookup. Entries are sorted by relative path.
    Returns None when any file cannot be examined.
    """
    package_dir = os.path.dirname(os.path.abspath(__file__))
    entries: list[tuple[str, int, int]] = []
    try:
        for relative in _package_source_paths():
            info = os.stat(os.path.join(package_dir, relative))
            entries.append((relative, info.st_mtime_ns, info.st_size))
    except OSError:
        return None
    return tuple(entries)


# Taken when this module is first imported, i.e. when the package's code is
# loaded. Compared with a fresh snapshot to detect source files that changed
# after the code this process runs was read.
_IMPORT_SOURCE_SNAPSHOT: _SourceSnapshot | None = _snapshot_package_sources()


def _sources_match_loaded_code() -> bool:
    """Return whether the package's ``.py`` files are as they were at import.

    False when a file was added, removed, edited (modification time or size
    differs) or cannot be examined. Timestamps are only compared with their own
    earlier values, never with the clock, so files dated in the future are fine.

    Remaining window: an edit that keeps both a file's size and its
    modification time (a same-size rewrite followed by restoring the timestamp,
    or two writes inside one timestamp tick of a coarse-resolution file
    system), an edit undone with its original timestamp between two checks
    (workers may have run it), and an edit landing between the loading of an
    earlier module in this package's import chain and the first import of this
    module. Code that another process imported from an earlier state is not
    visible here.
    """
    return (
        _IMPORT_SOURCE_SNAPSHOT is not None
        and _snapshot_package_sources() == _IMPORT_SOURCE_SNAPSHOT
    )


def _package_source_digest() -> str:
    """Return a process-cached hash of the package's ``.py`` source files.

    Files are sorted by POSIX relative path and hashed with line endings
    normalized to LF so identical checkouts across platforms produce the
    same cache key while any local source edit invalidates cached output
    without requiring a version bump.

    Raises:
        OSError: If a source file cannot be read, or the files differ from
            when the package was imported. Nothing is memoized then.
    """
    global _SOURCE_DIGEST_MEMO
    if _SOURCE_DIGEST_MEMO is not None:
        return _SOURCE_DIGEST_MEMO

    package_dir = Path(os.path.abspath(__file__)).parent
    hasher = hashlib.blake2b(digest_size=16)
    for relative in _package_source_paths():
        normalized = (
            (package_dir / relative)
            .read_bytes()
            .replace(b"\r\n", b"\n")
            .replace(b"\r", b"\n")
        )
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(normalized)
        hasher.update(b"\0")
    if not _sources_match_loaded_code():
        raise OSError("package sources changed since import")
    _SOURCE_DIGEST_MEMO = hasher.hexdigest()
    return _SOURCE_DIGEST_MEMO


def _implementation_fingerprint(ocr_engine: str | None = None) -> str:
    """Return a stable fingerprint of the extractor implementation and backends.

    Combines the package version, a normalized hash of the package's own
    ``.py`` files, the embedded backend (PyMuPDF) and, for a selected OCR
    engine, that engine's own stack (the tesseract binary for ``tesseract``;
    RapidOCR/ONNX Runtime/OpenCV for ``rapid``) plus the shared
    image-preprocessing dependencies (NumPy, Pillow) that feed its rendering
    path. The unselected engine's modules are never imported and its binaries
    are never spawned, so a cache lookup for one engine has no
    inactive-backend import or subprocess side effects. Missing optional
    dependencies contribute a ``missing`` marker so the fingerprint degrades
    gracefully.

    Raises:
        ValueError: If ``ocr_engine`` is not ``"tesseract"`` or ``"rapid"``.
        OSError: If a package source file cannot be read.
    """
    global _EMBEDDED_FINGERPRINT_MEMO
    if ocr_engine is None:
        if _EMBEDDED_FINGERPRINT_MEMO is not None:
            return _EMBEDDED_FINGERPRINT_MEMO
    elif ocr_engine not in _OCR_ENGINE_MODULES:
        raise ValueError('ocr_engine must be "tesseract" or "rapid"')

    import pypdftomd

    parts: list[str] = [
        f"pypdftomd=={getattr(pypdftomd, '__version__', '0')}",
        f"src=={_package_source_digest()}",
    ]
    try:
        import pymupdf

        parts.append(f"pymupdf=={getattr(pymupdf, '__version__', '?')}")
    except (ImportError, ModuleNotFoundError):
        parts.append("pymupdf=missing")

    if ocr_engine is not None:
        if ocr_engine == "tesseract":
            # OCR output depends on the tesseract binary (``tesseract --version``,
            # best-effort so a slow/hung binary can never break extraction).
            parts.append(f"tesseract-bin=={tesseract_binary_version()}")
        # Both engines also read rendered pages through directly used image
        # preprocessing (OpenCV, NumPy, Pillow) and their own runtime stack.
        for name in (*_OCR_ENGINE_MODULES[ocr_engine], *_OCR_SHARED_MODULES):
            try:
                module = importlib.import_module(name)
                parts.append(f"{name}=={getattr(module, '__version__', '?')}")
            except (ImportError, OSError):
                parts.append(f"{name}=missing")

    digest = hashlib.blake2b("|".join(parts).encode(), digest_size=16).hexdigest()
    if ocr_engine is None:
        _EMBEDDED_FINGERPRINT_MEMO = digest
    return digest


def compute_cache_key(
    pdf_path: Path,
    page_numbers: list[int],
    options: ExtractionOptions | None = None,
    *,
    page_breaks: bool = True,
    ocr_fallback: bool = False,
    force_ocr: bool = False,
    no_heuristics: bool = False,
    pages: str | None = None,
    workers: int | None = None,
    ocr_dpi: int = 300,
    ocr_engine: str = "tesseract",
    fast: bool = False,
    images_output: Path | None = None,
    output_file: Path | None = None,
    cache_dir: Path | str | None = DEFAULT_CACHE_SENTINEL,
) -> str | None:
    """Compute a deterministic cache key for one extraction request.

    Streams the PDF content through a blake2b hasher, then combines the
    content digest with canonical selected pages, sorted dataclass option
    fields, and the implementation/backend/model fingerprint.

    Returns:
        str | None: The hex cache key, or None when the request cannot be
        given a trustworthy identity: the PDF content cannot be hashed because
        opening or reading it raises ``OSError`` (for example a byte-range
        lock, sharing violation, denied permission, failed cloud-placeholder
        hydration, or a vanished file); a package source file cannot be read;
        or the package's ``.py`` files differ from when this process imported
        the package, so the code it runs may not be the code on disk. PDF
        parsers may still extract such a file, so a None key means the request
        must neither read nor write the cache; no substitute identity is used.

    Raises:
        ValueError: If an OCR request (``ocr_fallback`` or ``force_ocr``)
            names an unsupported ``ocr_engine``.
    """
    if options is None:
        options = ExtractionOptions(
            page_breaks=page_breaks,
            ocr_fallback=ocr_fallback,
            force_ocr=force_ocr,
            no_heuristics=no_heuristics,
            pages=pages,
            workers=workers,
            ocr_dpi=ocr_dpi,
            ocr_engine=ocr_engine,
            fast=fast,
            images_output=images_output,
            output_file=output_file,
            cache_dir=cache_dir,
        )

    content_hasher = hashlib.blake2b(digest_size=32)
    try:
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                content_hasher.update(chunk)
        content_digest = content_hasher.hexdigest()
    except OSError:
        # Unknown content has no identity: a shared placeholder digest would
        # let one unreadable PDF be served another's cached result.
        return None

    raw_options_dict = asdict(options)
    serialized_options = [
        f"{k}={str(v) if isinstance(v, Path) else v!r}"
        for k, v in sorted(raw_options_dict.items())
        if k not in _UNKEYED_OPTIONS
    ]
    try:
        impl_fingerprint = _implementation_fingerprint(
            options.ocr_engine if (options.ocr_fallback or options.force_ocr) else None
        )
    except OSError:
        return None
    # After the digest is read, so the digest describes the code this process runs.
    if not _sources_match_loaded_code():
        return None
    option_parts = [
        content_digest,
        f"page_numbers={page_numbers}",
        *serialized_options,
        f"impl={impl_fingerprint}",
    ]
    return hashlib.blake2b("\n".join(option_parts).encode(), digest_size=32).hexdigest()


class ResultCache:
    """Bounded file-based cache for extraction result markdown.

    Stores successful artifact-free whole-request results keyed by a
    deterministic cache key. Entries are plain ``.md`` files named
    ``pypdftomd-<key>.md`` inside ``cache_dir`` (namespaced so pruning never
    touches unrelated user ``.md`` files). A sidecar ``pypdftomd-<key>.meta``
    JSON file records the creation timestamp for LRU-style pruning.

    Attributes:
        cache_dir: Directory holding cache files, or None when disabled.
        max_entries: Maximum number of entries before pruning.
    """

    def __init__(
        self,
        cache_dir: Path | str | None,
        max_entries: int = _CACHE_MAX_ENTRIES,
    ) -> None:
        """Initialize the result cache.

        Args:
            cache_dir: Directory holding cache files, or None when
                disabled. Plain strings are coerced to :class:`Path` so
                ``str`` paths work for get/put/prune.
            max_entries: Maximum number of entries before pruning.

        Raises:
            TypeError: If ``cache_dir`` is neither a path, a string, nor None.
        """
        if cache_dir is not None and not isinstance(cache_dir, (Path, str)):
            raise TypeError(f"cache_dir must be Path, str, or None: {cache_dir!r}")
        self.cache_dir = Path(cache_dir) if isinstance(cache_dir, str) else cache_dir
        self.max_entries = max_entries

    def is_enabled(self) -> bool:
        """Return whether the cache is active with a usable directory."""
        return self.cache_dir is not None

    def _enabled(self) -> bool:
        """Deprecated internal alias for is_enabled."""
        return self.is_enabled()

    def _ensure_dir(self) -> bool:
        """Create the cache directory if needed; return whether writes are possible."""
        if self.cache_dir is None:
            return False
        try:
            self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            return os.access(self.cache_dir, os.W_OK)
        except OSError:
            return False

    def _entry_path(self, key: str) -> Path:
        """Return the ``pypdftomd-<key>.md`` cache file path for ``key``."""
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"pypdftomd-{key}.md"

    def _legacy_entry_path(self, key: str) -> Path:
        """Return the legacy ``<key>.md`` cache file path for read-fallback lookups."""
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"{key}.md"

    def _meta_path(self, key: str) -> Path:
        """Return the ``pypdftomd-<key>.meta`` metadata sidecar path for ``key``."""
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"pypdftomd-{key}.meta"

    @staticmethod
    def _is_trusted_entry(
        info: os.stat_result, limit: int = _CACHE_MAX_ENTRY_BYTES
    ) -> bool:
        """Return whether file metadata is a regular, own, size-bounded file.

        Symlinks and other non-regular files, files larger than ``limit``
        and, on POSIX, files owned by another user are not trusted.
        """
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return False
        geteuid = getattr(os, "geteuid", None)
        return geteuid is None or info.st_uid == geteuid()

    def _read_trusted_entry(
        self,
        entry_path: Path,
        info: os.stat_result,
        limit: int = _CACHE_MAX_ENTRY_BYTES,
    ) -> bytes | None:
        """Read an entry that passed the no-follow metadata check, else None.

        The open refuses a symlink where the platform supports it and the
        opened file's own metadata is checked again, so replacing the entry
        after the first check does not bypass it.
        """
        if not self._is_trusted_entry(info, limit):
            return None
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(entry_path, flags)
        with os.fdopen(fd, "rb") as stream:
            if not self._is_trusted_entry(os.fstat(stream.fileno()), limit):
                return None
            data = stream.read(limit + 1)
        return None if len(data) > limit else data

    def get(self, key: str) -> str | None:
        """Look up a cached result by key.

        Any read/parse error is treated as a cache miss and never raised:
        corruption-as-miss. The payload includes a digest so truncated or
        modified UTF-8 content is rejected too. Unverifiable old payloads are
        cache misses. The metadata sidecar is only used for pruning. Namespaced
        entries (``pypdftomd-<key>.md``) are checked first, with a fallback to
        legacy ``<key>.md`` files.

        Args:
            key: The cache key hex string.

        Returns:
            The cached markdown string, or None on miss or corruption.
        """
        if not self._enabled():
            return None
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            return None
        try:
            data: bytes | None = None
            # Namespaced entries first, then legacy un-namespaced entries.
            for entry_path in (self._entry_path(key), self._legacy_entry_path(key)):
                try:
                    info = entry_path.lstat()
                except OSError:
                    continue
                data = self._read_trusted_entry(entry_path, info)
                break
            if data is None:
                return None
            header, separator, payload = data.partition(b"\n")
            expected_header = b"pypdftomd-cache-v1:" + hashlib.sha256(
                payload
            ).hexdigest().encode("ascii")
            if not separator or header != expected_header:
                return None
            content = payload.decode("utf-8")
            if not content:
                return None
            return content
        except (OSError, ValueError, UnicodeDecodeError):
            return None

    def put(self, key: str, markdown: str) -> None:
        """Write a result to the cache atomically.

        Writes to a unique temporary file in the same directory, closes the
        handle, then atomically replaces the target. Prunes the cache to
        ``max_entries`` after writing. An entry larger than the read cap is not
        written, since it could never be read back. Nothing is written when the
        package's source files changed since this process imported them (the
        result may come from newer code than the key names). Any error is
        swallowed so cache failures never change extraction success.

        Args:
            key: The cache key hex string.
            markdown: The extraction result markdown to cache.
        """
        if not self._enabled():
            return
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            return
        # Extraction may have started workers after the key was computed.
        if not _sources_match_loaded_code():
            return
        if not self._ensure_dir():
            return
        try:
            entry_path = self._entry_path(key)
            meta_path = self._meta_path(key)
            payload = markdown.encode("utf-8")
            header = b"pypdftomd-cache-v1:" + hashlib.sha256(payload).hexdigest().encode(
                "ascii"
            )
            entry = header + b"\n" + payload
            if len(entry) > _CACHE_MAX_ENTRY_BYTES:
                return
            _atomic_write(entry_path, key, entry)
            # Write metadata sidecar for pruning timestamps.
            try:
                _atomic_write(
                    meta_path,
                    key,
                    json.dumps({"ts": os.path.getmtime(entry_path)}).encode("utf-8"),
                )
            except OSError:
                pass
            self._prune()
        except Exception:
            return

    def _sweep_stale_tmp_files(self) -> None:
        """Remove crash-orphaned ``put`` temp files older than 24 hours.

        Only files matching the exact ``mkstemp`` shape used by ``put``
        (``<64-hex-key>_<random>.tmp``) are removed; every other ``.tmp``
        file in the directory is left untouched. Best-effort: per-file
        errors are swallowed. This function never raises.
        """
        if self.cache_dir is None:
            return
        now = time.time()
        try:
            candidates = list(self.cache_dir.glob("*_*.tmp"))
        except OSError:
            return
        for tmp_path in candidates:
            if not _TMP_ENTRY_RE.match(tmp_path.name):
                continue
            try:
                info = tmp_path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                if now - info.st_mtime > _CACHE_TMP_MAX_AGE_SECONDS:
                    tmp_path.unlink()
            except OSError:
                pass

    def _sweep_legacy_entries(self) -> None:
        """Remove pre-namespacing legacy cache files older than 7 days.

        Only ``<64-hex-key>.md`` files are removed (the key shape produced
        by ``compute_cache_key``: blake2b ``digest_size=32`` hex digest),
        so unrelated user ``.md`` files sharing the directory are never
        deleted. Legacy entries have no metadata sidecar, so only the
        ``.md`` file is unlinked. Best-effort: per-file errors are
        swallowed. This function never raises.
        """
        if self.cache_dir is None:
            return
        now = time.time()
        try:
            candidates = list(self.cache_dir.glob("*.md"))
        except OSError:
            return
        for legacy_path in candidates:
            name = legacy_path.name
            if name.startswith("pypdftomd-"):
                continue
            if not _LEGACY_ENTRY_RE.match(name):
                continue
            try:
                info = legacy_path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                if now - info.st_mtime > _CACHE_LEGACY_MAX_AGE_SECONDS:
                    legacy_path.unlink()
            except OSError:
                pass

    def _prune(self) -> None:
        """Remove oldest cache entries until at most ``max_entries`` remain.

        Sorts by the metadata timestamp (a JSON object with a finite numeric
        ``ts``; any other sidecar falls back to the file mtime) and
        removes the oldest ``pypdftomd-<key>.md`` and ``pypdftomd-<key>.meta`` pairs.
        Only ``pypdftomd-<64-hex-key>.md`` files are considered, so unrelated
        user files sharing the directory, including other ``pypdftomd-`` names,
        are never deleted.

        Also sweeps crash-orphaned ``put`` temp files (``<key>_*.tmp``
        older than 24h) and legacy hex-digest ``<key>.md``
        files (older than 7 days). Both sweeps are name-pattern gated and
        best-effort. Errors during pruning are swallowed.
        """
        if self.cache_dir is None:
            return
        try:
            self._sweep_stale_tmp_files()
            self._sweep_legacy_entries()
            entries: list[tuple[float, str]] = []
            for md_path in self.cache_dir.glob("pypdftomd-*.md"):
                if not _ENTRY_RE.match(md_path.name):
                    continue
                key = md_path.stem.removeprefix("pypdftomd-")
                meta_path = self._meta_path(key)
                try:
                    info = md_path.lstat()
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    ts = info.st_mtime
                except OSError:
                    continue
                try:
                    raw_meta = self._read_trusted_entry(
                        meta_path, meta_path.lstat(), _CACHE_META_MAX_BYTES
                    )
                except OSError:
                    raw_meta = None
                if raw_meta is not None:
                    try:
                        meta = json.loads(raw_meta.decode("utf-8"))
                        recorded = meta.get("ts") if isinstance(meta, dict) else None
                        if (
                            isinstance(recorded, (int, float))
                            and not isinstance(recorded, bool)
                            and math.isfinite(recorded)
                        ):
                            ts = float(recorded)
                    except (OSError, ValueError, TypeError, OverflowError):
                        pass
                entries.append((ts, key))
            if len(entries) <= self.max_entries:
                return
            entries.sort(key=lambda item: item[0])
            to_remove = entries[: len(entries) - self.max_entries]
            for _, key in to_remove:
                for path in (self._entry_path(key), self._meta_path(key)):
                    try:
                        path.unlink()
                    except OSError:
                        pass
        except Exception:
            return


_lazy_result_cache: ResultCache | None = None


def get_result_cache() -> ResultCache:
    """Return the module-level result cache instance, lazily initialized."""
    global _lazy_result_cache
    if _lazy_result_cache is None:
        _lazy_result_cache = ResultCache(get_default_cache_dir())
    return _lazy_result_cache


__all__ = [
    "ResultCache",
    "compute_cache_key",
    "tesseract_binary_version",
    "get_default_cache_dir",
    "get_result_cache",
]
