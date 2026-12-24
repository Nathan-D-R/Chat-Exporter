"""Shared, non-locking file readers for live chat logs.

Active chat clients continuously append to JSONL event logs. On Windows,
standard `open()` can still collide with a writer's sharing mode when the
reader does not request delete-sharing (`FILE_SHARE_DELETE`); opening with
full read/write/delete sharing avoids OS error 32 sharing violations while
reading live transcripts.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Iterator

_GENERIC_READ = 0x80000000
_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004  # READ | WRITE | DELETE
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080


@lru_cache(maxsize=1)
def _win32_kernel32() -> Any | None:
    """Return a private kernel32 WinDLL with configured prototypes, or None."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _win32_open_shared(path: Path) -> int | None:
    """Return a Win32 file handle opened with full sharing, or None if unavailable."""
    kernel32 = _win32_kernel32()
    if kernel32 is None:
        return None
    import ctypes

    invalid_handle = ctypes.c_void_p(-1).value
    handle = kernel32.CreateFileW(
        str(path),
        _GENERIC_READ,
        _FILE_SHARE_ALL,
        None,
        _OPEN_EXISTING,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if not handle or handle == invalid_handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(handle)


def _win32_close_handle(handle: int) -> None:
    kernel32 = _win32_kernel32()
    if kernel32 is not None:
        kernel32.CloseHandle(handle)


def open_shared_read(path: Path, *, binary: bool = False) -> IO[Any]:
    """Open `path` for reading without blocking concurrent writers or renames.

    On Windows, opens via a private `WinDLL("kernel32", use_last_error=True)`
    with `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE` and wraps the
    handle in binary CRT mode (`O_RDONLY | O_BINARY`) so text mode never
    truncates at byte 0x1A while Python handles universal newlines. On POSIX
    systems, standard read-only `open()` is already non-locking.
    """
    if os.name == "nt":
        handle = _win32_open_shared(path)
        if handle is not None:
            import msvcrt

            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            try:
                fd = msvcrt.open_osfhandle(handle, flags)
            except BaseException:
                _win32_close_handle(handle)
                raise
            try:
                if binary:
                    return os.fdopen(fd, "rb")
                return os.fdopen(fd, "r", encoding="utf-8", errors="replace")
            except BaseException:
                os.close(fd)
                raise

    if binary:
        return path.open("rb")
    return path.open("r", encoding="utf-8", errors="replace")


def list_tree(root: Path) -> tuple[dict[str, os.stat_result], dict[str, str]]:
    """Size and times of every regular file under `root` by relative POSIX path, and the
    folders that could not be listed, with the reason ("." is `root`). Symlinks are left out.

    On Windows a folder listing already holds these figures, so nothing is opened. They can
    lag for a file another program has open: use this for the archive, not for live files."""
    files: dict[str, os.stat_result] = {}
    blocked: dict[str, str] = {}
    folders = [("", os.fspath(root))]
    while folders:
        prefix, folder = folders.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        folders.append((f"{prefix}{entry.name}/", entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        try:
                            files[prefix + entry.name] = entry.stat(follow_symlinks=False)
                        except OSError:  # gone since it was listed
                            continue
        except OSError as exc:
            blocked[prefix.rstrip("/") or "."] = exc.strerror or str(exc)
    return files, blocked


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON object records from a JSONL file, skipping blank or partial lines."""
    with open_shared_read(path) as stream:
        for line in stream:
            if not line or not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record
