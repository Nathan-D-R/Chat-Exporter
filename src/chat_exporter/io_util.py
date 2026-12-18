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
from pathlib import Path
from typing import IO, Any, Iterator

_GENERIC_READ = 0x80000000
_FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004  # READ | WRITE | DELETE
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080


def open_shared_read(path: Path, *, binary: bool = False) -> IO[Any]:
    """Open `path` for reading without blocking concurrent writers or renames.

    On Windows, opens via `CreateFileW` with `FILE_SHARE_READ | FILE_SHARE_WRITE
    | FILE_SHARE_DELETE` and wraps the handle in a Python file object. On POSIX
    systems, standard read-only `open()` is already non-locking.
    """
    if os.name == "nt":
        handle = _win32_open_shared(path)
        if handle is not None:
            import ctypes
            import msvcrt

            flags = os.O_RDONLY | (getattr(os, "O_BINARY", 0) if binary else 0)
            try:
                fd = msvcrt.open_osfhandle(handle, flags)
            except OSError:
                ctypes.windll.kernel32.CloseHandle(handle)
                raise
            if binary:
                return os.fdopen(fd, "rb")
            return os.fdopen(fd, "r", encoding="utf-8", errors="replace")

    if binary:
        return path.open("rb")
    return path.open("r", encoding="utf-8", errors="replace")


def _win32_open_shared(path: Path) -> int | None:
    """Return a Win32 file handle opened with full sharing, or None if unavailable."""
    try:
        import ctypes
        from ctypes import wintypes
    except ImportError:
        return None

    kernel32 = ctypes.windll.kernel32
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE

    invalid_handle = ctypes.c_void_p(-1).value
    handle = create_file(
        str(path),
        _GENERIC_READ,
        _FILE_SHARE_ALL,
        None,
        _OPEN_EXISTING,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == invalid_handle:
        raise ctypes.WinError()
    return int(handle)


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
