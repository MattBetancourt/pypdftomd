"""Bounded file-based cache for extraction result markdown and fingerprints."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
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


# Default on-disk cache directory. The cache is **opt-in**: the default
# is ``None`` (disabled) so existing callers and tests see no behavior
# change. Pass an explicit ``cache_dir`` to ``extract_text_from_pdf``
# to enable on-disk caching, or set the ``PYPDFTOMD_CACHE_DIR``
# environment variable for a process-wide default.
def get_default_cache_dir() -> Path | None:
    """Return the default cache directory, read lazily from environment."""
    env_dir = os.environ.get("PYPDFTOMD_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return None


# Maximum number of cache entries; the oldest are pruned on write.
_CACHE_MAX_ENTRIES: int = 128

# Maximum age of orphaned temporary files before the prune sweep removes
# them. ``put`` writes via ``mkstemp`` + ``os.replace``; a crash between
# the two leaves ``<key>_*.tmp`` files that ``_prune`` (which tracks
# ``*.md`` only) would otherwise never clean up.
_CACHE_TMP_MAX_AGE_SECONDS: int = 24 * 3600

# Maximum age of pre-namespacing legacy ``<key>.md`` files before the
# prune sweep removes them. Only hex-digest names are swept so unrelated
# user ``.md`` files sharing the directory are never deleted.
_CACHE_LEGACY_MAX_AGE_SECONDS: int = 7 * 24 * 3600

# Orphaned ``put`` temp files are named ``<key>_<random>.tmp`` (mkstemp
# ``prefix=f"{key}_"``, ``suffix=".tmp"``). Keys are blake2b
# ``digest_size=32`` hex digests, i.e. exactly 64 hex chars.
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
    "tesseract": ("pytesseract",),
    "rapid": ("rapidocr", "onnxruntime", "cv2"),
}

# Shared image-preprocessing dependencies feeding either engine's rendering
# path (NumPy sample arrays, Pillow images); fingerprinted for every OCR
# request so upgrading one still invalidates cached OCR results.
_OCR_SHARED_MODULES: tuple[str, ...] = ("numpy", "PIL")

# Only the embedded (OCR-free) digest is memoized: OCR backend versions are
# mutable and must refresh on every cache lookup.
_EMBEDDED_FINGERPRINT_MEMO: str | None = None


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


def _implementation_fingerprint(ocr_engine: str | None = None) -> str:
    """Return a stable fingerprint of the extractor implementation and backends.

    Combines the package version with the shared embedded backends (PyMuPDF,
    pypdf) and, for a selected OCR engine, that engine's own stack plus the
    shared image-preprocessing dependencies (NumPy, Pillow) that feed its
    rendering path. The unselected engine's modules are never imported and
    its binaries are never spawned, so a cache lookup for one engine has no
    inactive-backend import or subprocess side effects. Missing optional
    dependencies contribute a ``missing`` marker so the fingerprint degrades
    gracefully.

    Args:
        ocr_engine: The selected OCR engine (``"tesseract"`` or ``"rapid"``),
            or ``None`` to fingerprint only the embedded extraction backends.

    Returns:
        str: A short hex digest summarizing the implementation/backend/model
        state.

    Raises:
        ValueError: If ``ocr_engine`` is neither ``None``, ``"tesseract"``,
            nor ``"rapid"``.
    """
    global _EMBEDDED_FINGERPRINT_MEMO
    if ocr_engine is None:
        if _EMBEDDED_FINGERPRINT_MEMO is not None:
            return _EMBEDDED_FINGERPRINT_MEMO
    elif ocr_engine not in _OCR_ENGINE_MODULES:
        raise ValueError('ocr_engine must be "tesseract" or "rapid"')

    import pypdftomd

    parts: list[str] = [
        f"pypdftomd=={getattr(pypdftomd, '__version__', '0')}"
    ]
    try:
        import pymupdf

        parts.append(f"pymupdf=={getattr(pymupdf, '__version__', '?')}")
    except (ImportError, ModuleNotFoundError):
        parts.append("pymupdf=missing")
    try:
        import pypdf

        parts.append(f"pypdf=={getattr(pypdf, '__version__', '?')}")
    except (ImportError, ModuleNotFoundError):
        parts.append("pypdf=missing")

    if ocr_engine is not None:
        if ocr_engine == "tesseract":
            # The wrapper version pins the Python API, but OCR output also
            # depends on the tesseract binary (``tesseract --version``,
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
        str | None: The hex cache key, or None when the PDF content cannot
        be hashed because opening or reading it raises ``OSError`` (for
        example a byte-range lock, sharing violation, denied permission,
        failed cloud-placeholder hydration, or a vanished file). PDF parsers
        may still extract such a file, so a None key means the request must
        neither read nor write the cache; no substitute identity is used.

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
    impl_fingerprint = _implementation_fingerprint(
        options.ocr_engine if (options.ocr_fallback or options.force_ocr) else None
    )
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
        """Create the cache directory if needed; return whether writes are possible.

        Returns:
            bool: True if the cache directory exists and is writable, False
            if it cannot be created or is not writable.
        """
        if self.cache_dir is None:
            return False
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return os.access(self.cache_dir, os.W_OK)
        except OSError:
            return False

    def _entry_path(self, key: str) -> Path:
        """Return the cache file path for a key.

        Args:
            key: The cache key hex string.

        Returns:
            Path: Path to the ``pypdftomd-<key>.md`` cache file.
        """
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"pypdftomd-{key}.md"

    def _legacy_entry_path(self, key: str) -> Path:
        """Return the pre-namespacing cache file path for a key.

        Args:
            key: The cache key hex string.

        Returns:
            Path: Path to the legacy ``<key>.md`` cache file, checked as
            a read fallback for one release after namespacing.
        """
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"{key}.md"

    def _meta_path(self, key: str) -> Path:
        """Return the cache metadata sidecar path for a key.

        Args:
            key: The cache key hex string.

        Returns:
            Path: Path to the ``pypdftomd-<key>.meta`` metadata file.
        """
        assert self.cache_dir is not None  # noqa: S101 unreachable when callers guard with _enabled()
        return self.cache_dir / f"pypdftomd-{key}.meta"

    def get(self, key: str) -> str | None:
        """Look up a cached result by key.

        Any read/parse error is treated as a cache miss and never raised:
        corruption-as-miss. The payload includes a digest so truncated or
        modified UTF-8 content is rejected too. Unverifiable old payloads are
        cache misses. The metadata sidecar is only used for pruning. Namespaced
        entries (``pypdftomd-<key>.md``) are checked first, with a fallback to
        legacy ``<key>.md`` files for one release after namespacing.

        Args:
            key: The cache key hex string.

        Returns:
            The cached markdown string, or None on miss or corruption.
        """
        if not self._enabled():
            return None
        try:
            entry_path = self._entry_path(key)
            if not entry_path.is_file():
                # One-release tolerant read of pre-namespacing entries.
                entry_path = self._legacy_entry_path(key)
                if not entry_path.is_file():
                    return None
            header, separator, payload = entry_path.read_bytes().partition(b"\n")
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
        ``max_entries`` after writing. Any error is swallowed so cache
        failures never change extraction success.

        Args:
            key: The cache key hex string.
            markdown: The extraction result markdown to cache.
        """
        if not self._enabled() or not self._ensure_dir():
            return
        try:
            entry_path = self._entry_path(key)
            meta_path = self._meta_path(key)
            payload = markdown.encode("utf-8")
            header = b"pypdftomd-cache-v1:" + hashlib.sha256(payload).hexdigest().encode(
                "ascii"
            )
            _atomic_write(entry_path, key, header + b"\n" + payload)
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
                if now - tmp_path.stat().st_mtime > _CACHE_TMP_MAX_AGE_SECONDS:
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
                if now - legacy_path.stat().st_mtime > _CACHE_LEGACY_MAX_AGE_SECONDS:
                    legacy_path.unlink()
            except OSError:
                pass

    def _prune(self) -> None:
        """Remove oldest cache entries until at most ``max_entries`` remain.

        Sorts by the metadata timestamp (falling back to file mtime) and
        removes the oldest ``pypdftomd-<key>.md`` and ``pypdftomd-<key>.meta`` pairs.
        Only ``pypdftomd-<64-hex-key>.md`` files are considered, so unrelated
        user files sharing the directory, including other ``pypdftomd-`` names,
        are never deleted.

        Also sweeps crash-orphaned ``put`` temp files (``<key>_*.tmp``
        older than 24h) and pre-namespacing legacy hex-digest ``<key>.md``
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
                ts = md_path.stat().st_mtime
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        ts = float(meta.get("ts", ts))
                    except (OSError, ValueError, TypeError):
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
    "_CACHE_LEGACY_MAX_AGE_SECONDS",
    "_CACHE_MAX_ENTRIES",
    "_CACHE_TMP_MAX_AGE_SECONDS",
    "_LEGACY_ENTRY_RE",
    "_TMP_ENTRY_RE",
    "ResultCache",
    "compute_cache_key",
    "_implementation_fingerprint",
    "tesseract_binary_version",
    "get_default_cache_dir",
    "get_result_cache",
]
