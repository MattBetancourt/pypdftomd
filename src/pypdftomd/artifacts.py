"""Run-owned output publication and cleanup, including process workers.

This module is a leaf: it imports only the standard library.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import stat
import sys
import tempfile
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Generator

_JOURNAL: ContextVar[Path | None] = ContextVar("output_journal", default=None)
_WORKER_STAGE: ContextVar[tuple[Path, Path] | None] = ContextVar(
    "worker_output_stage", default=None
)


@contextlib.contextmanager
def _windows_directory_mutex(
    identity: tuple[int, int],
) -> Generator[None, None, None]:
    r"""Hold a Windows directory mutex, falling back to session-local scope.

    Attempts a ``Global\`` cross-session mutex first and falls back to a
    ``Local\`` session-scoped mutex when creation fails with
    ``ERROR_ACCESS_DENIED``.

    Raises:
        OSError: If the security descriptor, mutex or wait fails.
    """
    import ctypes
    from ctypes import wintypes

    win_dll = getattr(ctypes, "WinDLL")
    get_last_error = getattr(ctypes, "get_last_error")
    win_error = getattr(ctypes, "WinError")

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.DWORD),
            ("descriptor", wintypes.LPVOID),
            ("inherit", wintypes.BOOL),
        ]

    kernel = win_dll("kernel32", use_last_error=True)
    security_api = win_dll("advapi32", use_last_error=True)
    convert = security_api.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.LPVOID),
        ctypes.POINTER(wintypes.DWORD),
    )
    convert.restype = wintypes.BOOL
    create = kernel.CreateMutexExW
    create.argtypes = (
        wintypes.LPVOID,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
    )
    create.restype = wintypes.HANDLE
    wait = kernel.WaitForSingleObject
    wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    wait.restype = wintypes.DWORD
    for close in (kernel.ReleaseMutex, kernel.CloseHandle, kernel.LocalFree):
        close.argtypes = (wintypes.HANDLE,)
    kernel.LocalFree.restype = wintypes.HANDLE

    # SYNCHRONIZE | MUTEX_MODIFY_STATE for authenticated users and SYSTEM.
    access = 0x00100001
    descriptor = wintypes.LPVOID()
    if not convert(
        "D:P(A;;0x00100001;;;AU)(A;;0x00100001;;;SY)",
        1,
        ctypes.byref(descriptor),
        None,
    ):
        raise win_error(get_last_error())
    try:
        security = SecurityAttributes(
            ctypes.sizeof(SecurityAttributes), descriptor, False
        )
        volume, file_index = identity
        suffix = f"pypdftomd-output-{volume:x}-{file_index:x}"
        mutex = create(ctypes.byref(security), f"Global\\{suffix}", 0, access)
        if not mutex:
            last_error = get_last_error()
            if last_error == 5:  # ERROR_ACCESS_DENIED (non-elevated account)
                mutex = create(ctypes.byref(security), f"Local\\{suffix}", 0, access)
                if not mutex:
                    raise win_error(get_last_error())
            else:
                raise win_error(last_error)
    finally:
        kernel.LocalFree(descriptor)

    try:
        result = wait(mutex, 30_000)
        if result == 0x102:  # WAIT_TIMEOUT
            raise TimeoutError(errno.ETIMEDOUT, "Timed out locking output directory")
        if result not in (0, 0x80):  # WAIT_OBJECT_0, WAIT_ABANDONED
            raise win_error(get_last_error())
        try:
            yield
        finally:
            # Wait, use and release are synchronous on the same thread.
            kernel.ReleaseMutex(mutex)
    finally:
        kernel.CloseHandle(mutex)


def _directory_identity(directory: Path) -> tuple[int, int]:
    """Return the identity of a live directory.

    Raises:
        OSError: If the directory cannot be identified.
    """
    info = directory.stat()
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        raise OSError(errno.ENOTSUP, "Cannot identify output directory", directory)
    return info.st_dev, info.st_ino


@contextlib.contextmanager
def _directory_lock(directory: Path) -> Generator[bool, None, None]:
    """Lock a live directory across cooperating processes on the same host."""
    while True:
        with contextlib.ExitStack() as stack:
            try:
                if sys.platform == "win32":
                    identity = _directory_identity(directory)
                    stack.enter_context(_windows_directory_mutex(identity))
                else:
                    import fcntl

                    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                    stack.callback(os.close, fd)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    # Release explicitly in case a forked worker inherited the fd.
                    stack.callback(fcntl.flock, fd, fcntl.LOCK_UN)
                    info = os.fstat(fd)
                    identity = (info.st_dev, info.st_ino)
                # A waiter may have opened a directory since removed by rollback.
                if identity != _directory_identity(directory):
                    continue
            except (OSError, ImportError, AttributeError, NotImplementedError):
                stack.close()
                locked = False
            else:
                locked = True
            yield locked
            return


class _Event(TypedDict):
    path: str
    before: list[int] | None
    after: list[int]
    kind: str


def _identity(path: Path) -> list[int] | None:
    """Identify a publication without following a replacement symlink."""
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    return [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size]


def _record(path: Path, before: list[int] | None, after: list[int], kind: str) -> None:
    """Persist one ownership event before publishing, using a unique worker name."""
    journal = _JOURNAL.get()
    if journal is None:
        return
    entry = {
        "path": str(path.absolute()),
        "before": before,
        "after": after,
        "kind": kind,
    }
    record = journal / uuid.uuid4().hex
    pending = record.with_suffix(".pending")
    try:
        with pending.open("w", encoding="utf-8") as output:
            json.dump(entry, output)
        pending.replace(record)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def make_output_directory(directory: Path) -> None:
    """Create and record only the directories this invocation actually makes.

    Raises:
        OSError: If a directory cannot be created.
    """
    directory = directory.absolute()
    if directory.parent == directory:
        directory.mkdir(exist_ok=True)
        return

    while True:
        needed = [directory]
        parent = directory.parent
        while not parent.exists() and parent.parent != parent:
            needed.append(parent)
            parent = parent.parent
        for current in reversed(needed):
            parent = current.parent
            with _directory_lock(parent) as locked:
                try:
                    current.mkdir()
                except FileExistsError:
                    if not current.is_dir():
                        raise
                except FileNotFoundError:
                    if locked or parent.exists() or parent == parent.parent:
                        raise
                    break  # Retry if rollback removed a parent before we opened it.
                else:
                    identity = _identity(current)
                    if identity is None:
                        raise FileNotFoundError(current)
                    try:
                        _record(current, None, identity, "directory")
                    except BaseException:
                        if locked:
                            _remove_owned_directory(current, identity)
                        raise
        else:
            return


def _remove_owned_directory(directory: Path, owned: list[int]) -> None:
    """Remove an owned empty directory while its parent's lock is held."""
    with _directory_lock(directory) as locked, contextlib.suppress(OSError):
        if locked:
            identity = _identity(directory)
            if identity is not None and identity[:2] == owned[:2]:
                directory.rmdir()


def _publish_new_output(stage: Path, target: Path) -> None:
    """Publish into an absent name using a no-clobber filesystem operation.

    Raises:
        OSError: If safe publication cannot create the target.
    """
    try:
        if sys.platform == "win32":
            os.rename(stage, target)
        else:
            os.link(stage, target)
    except (OSError, NotImplementedError) as exc:
        code = errno.ENOTSUP
        if isinstance(exc, OSError):
            code = exc.errno
            if code not in (
                errno.EEXIST,
                errno.ENOSYS,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
            ):
                # ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED, ERROR_CALL_NOT_IMPLEMENTED
                if getattr(exc, "winerror", None) not in (1, 50, 120):
                    raise
        raise OSError(
            code, "Output destination is in use or could not be locked", target
        ) from exc


@contextlib.contextmanager
def publish_output(
    path: Path, *, follow_symlinks: bool = False, preserve_mode: bool = False
) -> Generator[Path, None, None]:
    """Write a sibling and atomically publish it, cleaning up partial writes.

    Existing files are replaced under the directory lock after the write succeeds.
    If locking fails, publication can only create a new target. When requested,
    publication follows the destination symlink, preserving the link.

    Raises:
        OSError: If directory creation, writing or publication fails.
    """
    target = path.resolve() if follow_symlinks else path.absolute()
    worker_stage = _WORKER_STAGE.get()
    stage_dir = (
        worker_stage[1]
        if worker_stage is not None and target.parent == worker_stage[0]
        else target.parent
    )
    temporary = stage_dir / f".pdf-output-{uuid.uuid4().hex}{target.suffix}"
    # Once staged, the directory is nonempty until publication or stage cleanup.
    while True:
        make_output_directory(target.parent)
        with _directory_lock(target.parent) as locked:
            try:
                descriptor = os.open(
                    temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666
                )
            except FileNotFoundError:
                if locked or target.parent.exists():
                    raise
                continue
            os.close(descriptor)
            identity = _identity(temporary)
            if identity is None:
                raise FileNotFoundError(temporary)
            try:
                # Record the inode before native encoders can terminate a worker.
                _record(temporary, None, identity, "stage")
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        break
    try:
        yield temporary
        with _directory_lock(target.parent) as locked:
            if locked and preserve_mode:
                try:
                    info = target.stat(follow_symlinks=follow_symlinks)
                except FileNotFoundError:
                    info = None
                if info is not None and stat.S_ISREG(info.st_mode):
                    temporary.chmod(stat.S_IMODE(info.st_mode))
            identity = _identity(temporary)
            if identity is None:
                raise FileNotFoundError(temporary)
            _record(target, _identity(target) if locked else None, identity, "file")
            if locked:
                temporary.replace(target)
            else:
                _publish_new_output(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@contextlib.contextmanager
def worker_output_staging(
    directory: Path | None,
) -> Generator[tuple[Path, Path] | None, None, None]:
    """Hold a private same-volume staging directory until all workers have stopped."""
    if directory is None:
        yield None
        return
    directory = directory.absolute()
    stage: Path | None = None
    identity: list[int] | None = None
    while True:
        make_output_directory(directory)
        with _directory_lock(directory) as locked:
            if not locked:
                if not directory.exists():
                    continue
                break
            try:
                stage = Path(tempfile.mkdtemp(prefix=".pdf-worker-", dir=directory))
            except FileNotFoundError:
                if directory.exists():
                    raise
                continue
            identity = _identity(stage)
            if identity is None:
                raise FileNotFoundError(stage)
        break
    if stage is None or identity is None:
        yield None
        return
    try:
        yield directory, stage
    finally:
        with _directory_lock(directory) as locked, contextlib.suppress(OSError):
            current = _identity(stage)
            if locked and current is not None and current[:2] == identity[:2]:
                shutil.rmtree(stage)


@contextlib.contextmanager
def use_worker_output_staging(
    stage: tuple[Path, Path] | None,
) -> Generator[None, None, None]:
    """Attach a worker to its parent's private staging directory."""
    token = _WORKER_STAGE.set(stage)
    try:
        yield
    finally:
        _WORKER_STAGE.reset(token)


def current_artifact_journal() -> Path | None:
    """Return the current scope's journal for explicit worker propagation."""
    return _JOURNAL.get()


def published_files(directory: Path | None = None) -> list[Path]:
    """Return existing files published in the active artifact scope.

    Reads completed file events from the current scope's journal (including
    nested and worker journals), deduplicates by resolved path, and optionally
    filters to direct children of ``directory``.
    """
    journal = _JOURNAL.get()
    if journal is None or not journal.is_dir():
        return []
    target_dir = directory.resolve() if directory is not None else None
    seen: set[Path] = set()
    paths: list[Path] = []
    for entry in journal.rglob("*"):
        if not entry.is_file() or entry.suffix == ".pending":
            continue
        with entry.open(encoding="utf-8") as source:
            event: _Event = json.load(source)
        if event["kind"] != "file":
            continue
        path = Path(event["path"])
        if not path.is_file():
            continue
        resolved = path.resolve()
        if target_dir is not None and resolved.parent != target_dir:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        paths.append(path)
    paths.sort(key=lambda item: (str(item.parent), item.name))
    return paths


@contextlib.contextmanager
def use_artifact_journal(journal: Path | None) -> Generator[None, None, None]:
    """Attach a process worker to its caller's ownership journal."""
    token = _JOURNAL.set(journal)
    try:
        yield
    finally:
        _JOURNAL.reset(token)


def _discard(journal: Path) -> None:
    """Remove only current file identities descended from this run's creations."""
    files: dict[Path, list[_Event]] = {}
    directories: dict[Path, list[int]] = {}
    for entry in journal.rglob("*"):
        if not entry.is_file() or entry.suffix == ".pending":
            continue
        with entry.open(encoding="utf-8") as source:
            event: _Event = json.load(source)
        path = Path(event["path"])
        if event["kind"] == "directory":
            directories[path] = event["after"]
        elif event["kind"] == "stage":
            _discard_stage(path, event["after"])
        else:
            files.setdefault(path, []).append(event)
    for path, events in files.items():
        owned = {tuple(event["after"]) for event in events if event["before"] is None}
        # Rewrites of a file created by this scope remain owned, even across
        # nested calls and worker journals. An unrelated run breaks the chain.
        for _ in events:
            for event in events:
                before = event["before"]
                if before is not None and tuple(before) in owned:
                    owned.add(tuple(event["after"]))
        if not owned:
            continue
        with _directory_lock(path.parent) as locked, contextlib.suppress(OSError):
            if locked:
                identity = _identity(path)
                if identity is not None and tuple(identity) in owned:
                    path.unlink(missing_ok=True)
    for directory in sorted(
        directories, key=lambda path: len(path.parts), reverse=True
    ):
        with _directory_lock(directory.parent) as locked:
            if locked:
                _remove_owned_directory(directory, directories[directory])


def _discard_stage(path: Path, owned: list[int]) -> None:
    """Remove a stranded stage even when a partial native write changed its size."""
    with _directory_lock(path.parent) as locked, contextlib.suppress(OSError):
        if locked:
            identity = _identity(path)
            if identity is not None and identity[:2] == owned[:2]:
                path.unlink(missing_ok=True)


def _discard_stages(journal: Path) -> None:
    for entry in journal.rglob("*"):
        if not entry.is_file() or entry.suffix == ".pending":
            continue
        with entry.open(encoding="utf-8") as source:
            event: _Event = json.load(source)
        if event["kind"] == "stage":
            _discard_stage(Path(event["path"]), event["after"])


@contextlib.contextmanager
def discard_new_artifacts_on_error(
    *,
    images_output: Path | None = None,
    output_file: Path | None = None,
    tables_output: Path | None = None,
    contact_sheet: Path | None = None,
    independent: bool = False,
) -> Generator[None, None, None]:
    """Discard this call's actual creations on failure, preserving other runs.

    Write sites record ownership through ``publish_output`` and
    ``make_output_directory``. Successful nested scopes transfer their journals
    to the caller; CLI invocations start independent scopes. Workers receive the
    journal explicitly, so both completed and failed chunks are accounted for.
    Destination arguments remain accepted for the existing internal callers;
    ownership is never inferred from directory contents.
    """
    parent = None if independent else _JOURNAL.get()
    if all(
        path is None
        for path in (images_output, output_file, tables_output, contact_sheet)
    ):
        with use_artifact_journal(parent):
            yield
        return
    # A dead worker cannot transfer its nested journal. Keep it discoverable
    # inside the parent scope for final stage cleanup or complete rollback.
    with tempfile.TemporaryDirectory(prefix="pdf-output-", dir=parent) as temporary:
        journal = Path(temporary)
        with use_artifact_journal(journal):
            try:
                yield
            except BaseException:
                _discard(journal)
                raise
            else:
                _discard_stages(journal)
                if parent is not None:
                    for entry in journal.iterdir():
                        if entry.suffix != ".pending":
                            entry.replace(parent / entry.name)
