"""A long-term archive of raw chat stores, and retention that moves old chats into it.

Layout of an archive root:

    archive.json                      format marker
    raw/<host>/<source>/...           raw copies, laid out like the provider's own store
    manifest/<host>/<source>.json     sha256, size and mtime of every file copied in
    index-v<N>.sqlite                 derived search index, one per index version (see archive_index)

`<source>` is a provider name. Its directory mirrors the provider's store root
(`~/.claude/projects` for claude, `~/.codex/sessions` for codex, ...), so it can
also be passed to `--root NAME=PATH`. A source directory that holds a whole home
folder instead (`<source>/.claude/projects/...`) is understood too.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .discovery import _vscode_config_roots, find_workspace_storage_dirs, get_workspace_folder, get_workspace_name, list_chat_session_files
from .io_util import list_tree, open_shared_read
from .parser import ChatSession, parse_session
from .providers import (
    PROVIDERS,
    _claude_agent_files,
    _copilot_cli_usage,
    _copilot_desktop_index,
    discover_agy,
    discover_opencode,
    parse_claude,
    parse_codex,
    parse_copilot_cli,
)

ARCHIVE_ENV = "CHAT_EXPORTER_ARCHIVE"
HOST_ENV = "CHAT_EXPORTER_HOST"
FORMAT_VERSION = 1
MARKER = "archive.json"
LOCK_NAME = "sync.lock"
# CHAT_EXPORTER_ARCHIVE set to one of these (or --no-archive) turns the archive off.
OFF_VALUES = frozenset({"off", "none", "no", "false", "0", "disabled", "disable"})

# Stores made of one file (or one folder) per session, which ingest can copy.
INGEST_PROVIDERS = ("copilot", "copilot-cli", "copilot-desktop", "claude", "codex")
# Stores whose live files retention may remove after they are archived.
RETAIN_PROVIDERS = ("copilot", "claude", "codex")
# Stores kept in shared databases: indexed from staged copies, never ingested here.
BULK_PROVIDERS = ("agy", "opencode")

DEFAULT_RETAIN_DAYS = 14
# Nothing modified within this window is ever moved, whatever the cutoff says.
ACTIVE_GUARD_SECONDS = 3600
_CHUNK = 1 << 20
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------------------
# Names, roots and availability
# ---------------------------------------------------------------------------

def default_host() -> str:
    """This machine's name for archive purposes: CHAT_EXPORTER_HOST or its hostname."""
    return (os.environ.get(HOST_ENV) or socket.gethostname().split(".")[0] or "local").strip()


def check_segment(value: str, what: str) -> str:
    """A host or source name must be a plain folder name."""
    if not _SEGMENT_RE.match(value):
        raise ValueError(f"{what} {value!r} must be letters, digits, '.', '_' or '-'")
    return value


def default_archive_root() -> Path:
    """Where the archive lives when nothing is configured: the platform's per-user
    data folder (`$XDG_DATA_HOME` or `~/.local/share` on Linux, Application Support
    on macOS, `%LOCALAPPDATA%` on Windows) plus `chat-exporter/archive`."""
    system = platform.system()
    home = Path.home()
    if system == "Darwin":
        base = home / "Library" / "Application Support"
    elif system == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    else:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        base = Path(xdg) if xdg and Path(xdg).is_absolute() else home / ".local" / "share"
    return base / "chat-exporter" / "archive"


@dataclass(frozen=True)
class ArchiveConfig:
    """Which archive to use. `root` is None when the archive is switched off.
    `explicit` is False only for the default location, the one place an archive
    may be created without being asked."""
    root: Path | None
    explicit: bool = False


def resolve_archive(explicit: str | Path | None = None, *, disabled: bool = False) -> ArchiveConfig:
    """The archive in force: `explicit` (a path, or an off word), else CHAT_EXPORTER_ARCHIVE
    (a path, or an off word), else the default location."""
    if disabled:
        return ArchiveConfig(None)
    raw = str(explicit).strip() if explicit else os.environ.get(ARCHIVE_ENV, "").strip()
    if raw.lower() in OFF_VALUES:
        return ArchiveConfig(None)
    if raw:
        return ArchiveConfig(Path(raw).expanduser(), explicit=True)
    return ArchiveConfig(default_archive_root(), explicit=False)


def _is_missing(path: Path) -> bool:
    """True only when `path` is known not to exist, not when that cannot be told."""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def unavailable_reason(root: Path) -> str:
    """Why `root` cannot be used as an archive, for a message."""
    try:
        with os.scandir(root) as entries:
            empty = next(entries, None) is None
    except FileNotFoundError:
        return "the folder does not exist, so its drive may not be connected or mounted"
    except PermissionError:
        return "permission to read the folder was denied"
    except OSError as exc:
        return f"the folder cannot be read ({exc.strerror or exc})"
    return "the folder is empty, so its volume may not be mounted" if empty else "the folder holds no archive"


def archive_path(explicit: str | Path | None = None) -> Path | None:
    """The archive root in force, or None when the archive is off."""
    return resolve_archive(explicit).root


@dataclass(frozen=True)
class ArchiveStatus:
    state: str  # "disabled", "unavailable", "no_index" or "ok"
    root: Path | None = None
    message: str = ""
    explicit: bool = False

    @property
    def ok(self) -> bool:
        return self.state == "ok"

    def as_dict(self) -> dict[str, object]:
        data: dict[str, object] = {"status": self.state, "configured": self.root is not None}
        if self.root is not None:
            data["root"] = str(self.root)
            data["location"] = "configured" if self.explicit else "default"
        if self.message:
            data["message"] = self.message
        return data


def is_archive(root: Path) -> bool:
    """True when `root` holds an archive. An empty folder is not one: a volume
    that is not mounted leaves just its mount point behind."""
    try:
        return (root / MARKER).is_file() or (root / "raw").is_dir() or any(root.glob("index*.sqlite"))
    except OSError:
        return False


def archive_status(explicit: str | Path | None = None, *, disabled: bool = False) -> ArchiveStatus:
    config = resolve_archive(explicit, disabled=disabled)
    root = config.root
    if root is None:
        return ArchiveStatus("disabled", message="The archive is switched off; results cover the live stores only.")
    if not is_archive(root):
        if config.explicit:
            message = (f"The archive at {root} is not available: {unavailable_reason(root)}. "
                       "Results cover the live stores only; older chats may exist in the archive.")
        elif not _is_missing(root):
            message = (f"The default archive at {root} is not available: {unavailable_reason(root)}. "
                       "Results cover the live stores only.")
        else:
            message = ("The default archive has not been created yet. Results cover the live stores only; "
                       "run `chat-exporter archive sync` to build it.")
        return ArchiveStatus("unavailable", root, message, config.explicit)
    from .archive_index import readable_index  # it imports this module

    if readable_index(root) is None:
        return ArchiveStatus(
            "no_index", root,
            "The archive has no search index yet; run `chat-exporter archive sync`. "
            "Results cover the live stores only.", config.explicit,
        )
    return ArchiveStatus("ok", root, explicit=config.explicit)


def init_archive(root: Path) -> None:
    """Create the marker file (and the folder) for a new archive."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MARKER
    if not marker.exists():
        _write_json(marker, {"format": FORMAT_VERSION, "created": _now_iso()})


def require_archive(root: Path, *, init: bool = False, write: bool = True) -> None:
    """Refuse to use a folder that is not an archive, unless asked to start one.

    An unmounted volume leaves an empty mount point behind; writing into it would
    put raw chats on the unencrypted disk underneath. With `write`, a missing
    marker file is created (staged archives have raw/ but no marker).
    """
    if is_archive(root):
        if write and not (root / MARKER).exists():
            init_archive(root)
        return
    if not init:
        raise ValueError(
            f"{root} cannot be used as an archive: {unavailable_reason(root)}. "
            "To start a new archive there, pass --init."
        )
    if write:
        init_archive(root)


def source_dir(root: Path, host: str, source: str) -> Path:
    return root / "raw" / check_segment(host, "host") / check_segment(source, "source")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open_shared_read(path, binary=True) as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Writer lock and sync state
# ---------------------------------------------------------------------------

class ArchiveBusy(RuntimeError):
    """Another process is writing to the archive."""


def _try_lock(handle) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def archive_lock(root: Path, *, wait: float = 0.0) -> Iterator[None]:
    """Hold the archive's writer lock. Everything that rewrites manifests or the
    index (sync, ingest, index, retention) takes it, so two processes never
    interleave. The operating system drops it if the holder dies. Waits up to
    `wait` seconds, then raises ArchiveBusy. The folder must already be an
    archive: this creates the lock file."""
    handle = (root / LOCK_NAME).open("a+b")
    try:
        deadline = time.monotonic() + wait
        while not _try_lock(handle):
            if time.monotonic() >= deadline:
                raise ArchiveBusy(f"another chat-exporter process is updating the archive at {root}; try again shortly")
            time.sleep(0.1)
        try:
            yield
        finally:
            _unlock(handle)
    finally:
        handle.close()


@contextmanager
def writer_lock(root: Path, *, wait: float = 60.0) -> Iterator[None]:
    """`archive_lock` for a folder that may not be an archive yet (it is about to be
    created): no lock is taken then, and nothing is written to a bare folder."""
    if is_archive(root):
        with archive_lock(root, wait=wait):
            yield
    else:
        yield


def _state_path(root: Path, host: str) -> Path:
    from .archive_index import INDEX_VERSION  # it imports this module

    return root / f"sync-v{INDEX_VERSION}-{check_segment(host, 'host')}.json"


def read_sync_state(root: Path, host: str) -> dict:
    """What this host's last sync left behind (one file per host, so machines
    sharing an archive do not overwrite each other's)."""
    try:
        data = json.loads(_state_path(root, host).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def manifest_signatures(root: Path) -> dict[str, list[int]]:
    """Size and modification time of every manifest, keyed "<host>/<source>". A change
    means something was copied in, by this version of the tool or another one."""
    found = {}
    for path in sorted((root / "manifest").glob("*/*.json")):
        st = path.stat()
        found[f"{path.parent.name}/{path.stem}"] = [st.st_size, st.st_mtime_ns]
    return found


def nudge_older_version(root: Path, host: str) -> None:
    """Have a version from before indexes were kept per version look for new files. It
    only does so after copying some itself, and would miss what this one copied."""
    path = root / f"sync-{host}.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(state, dict) and not state.get("index_pending"):
            _write_json(path, {**state, "status": "partial", "complete": False, "index_pending": True})
    except (OSError, ValueError):
        pass


def write_sync_state(root: Path, host: str, state: dict) -> None:
    _require_present(root)
    _write_json(_state_path(root, host), state)


# ---------------------------------------------------------------------------
# Stores: where a provider keeps its files, and what makes up one session
# ---------------------------------------------------------------------------

def live_roots(provider: str) -> list[Path]:
    """The default store roots for a provider on this machine (as the providers read them)."""
    home = Path.home()
    if provider == "claude":
        return [home / ".claude" / "projects"]
    if provider == "codex":
        return [Path(os.environ.get("CODEX_HOME", home / ".codex")) / "sessions"]
    if provider == "copilot":
        return _vscode_config_roots()
    if provider in ("copilot-cli", "copilot-desktop"):
        return [home / ".copilot"]
    return []


# Folders to look in, in order, when a source directory holds more than the
# provider's own root (a staged copy of a whole home folder).
_NESTED_ROOTS = {
    "claude": ("projects", ".claude/projects"),
    "codex": ("sessions", ".codex/sessions"),
    "copilot": ("User", "Code/User", ".config/Code/User"),
    "copilot-cli": (".copilot",),
    "copilot-desktop": (".copilot",),
    "agy": (".gemini/antigravity-cli", "antigravity-cli"),
    "opencode": (".local/share/opencode", "opencode"),
}


def resolve_root(provider: str, directory: Path) -> Path:
    """The provider store root inside an archive source directory."""
    if provider == "copilot" and (directory / "workspaceStorage").is_dir():
        return directory
    for sub in _NESTED_ROOTS.get(provider, ()):
        candidate = directory / sub
        if candidate.is_dir():
            return candidate
    return directory


@dataclass(frozen=True)
class Unit:
    """One session as it sits in a store: the files that go together, relative
    to the store root. `files` move with the session (the first is the
    transcript); `shared` files are copied alongside but never removed."""
    provider: str
    files: tuple[tuple[Path, str], ...]
    shared: tuple[tuple[Path, str], ...] = ()

    @property
    def primary(self) -> tuple[Path, str]:
        return self.files[0]

    @cached_property
    def stats(self) -> dict[Path, os.stat_result]:
        """Its files as they were when first asked, without any that could not be read."""
        found = {}
        for path, _ in self.files:
            try:
                found[path] = path.stat()
            except OSError:
                continue
        return found

    @property
    def newest_mtime(self) -> float:
        return max((st.st_mtime for st in self.stats.values()), default=0.0)

    @property
    def size(self) -> int:
        total = 0
        for path, _ in self.files:
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total


def _tree_files(directory: Path) -> list[Path]:
    """Regular files under `directory`, without following any symlink."""
    return sorted(directory / rel for rel in _tree_names(directory))


def _tree_names(directory: Path, prefix: str = "") -> Iterator[str]:
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    yield from _tree_names(Path(entry.path), f"{prefix}{entry.name}/")
                elif not entry.is_symlink():
                    yield prefix + entry.name
    except OSError:
        return


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _claude_units(root: Path) -> Iterator[Unit]:
    files = sorted(p for p in root.rglob("*.jsonl") if not p.is_symlink())
    # A session's own folder (<id>/) holds its subagent transcripts and saved tool results.
    session_dirs = {p.with_suffix("") for p in files
                    if p.with_suffix("").is_dir() and not p.with_suffix("").is_symlink()}
    for path in files:
        if any(parent in session_dirs for parent in path.parents):
            continue
        members = [path]
        companion = path.with_suffix("")
        if companion in session_dirs:
            members += _tree_files(companion)
        yield Unit("claude", tuple((p, _rel(p, root)) for p in members))


def _codex_units(root: Path) -> Iterator[Unit]:
    for path in sorted(root.rglob("*.jsonl")):
        if not path.is_symlink():
            yield Unit("codex", ((path, _rel(path, root)),))


def _copilot_units(root: Path) -> Iterator[Unit]:
    for ws_dir in find_workspace_storage_dirs(root):
        shared = ((ws_dir / "workspace.json", _rel(ws_dir / "workspace.json", root)),)
        for path in list_chat_session_files(ws_dir):
            yield Unit("copilot", ((path, _rel(path, root)),), shared)


def _copilot_cli_units(root: Path, provider: str) -> Iterator[Unit]:
    state = root / "session-state"
    if not state.is_dir():
        return
    desktop = _copilot_desktop_index(root)
    shared = tuple(
        (root / name, name) for name in ("data.db", "session-store.db") if (root / name).is_file()
    )
    for directory in sorted(state.iterdir()):
        events = directory / "events.jsonl"
        if not events.is_file():
            continue
        if ("copilot-desktop" if directory.name in desktop else "copilot-cli") != provider:
            continue
        members = [events] + [p for p in _tree_files(directory) if p != events]
        yield Unit(provider, tuple((p, _rel(p, root)) for p in members), shared)


def iter_units(provider: str, root: Path) -> Iterator[Unit]:
    """The sessions in a file-based store rooted at `root`."""
    if not root.is_dir():
        return
    if provider == "claude":
        yield from _claude_units(root)
    elif provider == "codex":
        yield from _codex_units(root)
    elif provider == "copilot":
        yield from _copilot_units(root)
    elif provider in ("copilot-cli", "copilot-desktop"):
        yield from _copilot_cli_units(root, provider)
    else:
        raise ValueError(f"{provider} has no per-session files to enumerate")


# ---------------------------------------------------------------------------
# Parsing a stored session back into a ChatSession
# ---------------------------------------------------------------------------

class StoreParser:
    """Parses single session files from one store root, caching what is shared."""

    def __init__(self, provider: str, root: Path):
        self.provider, self.root = provider, root
        self._agents: dict[Path, dict[str, Path]] = {}
        self._usage: dict | None = None
        self._desktop: dict[str, str | None] | None = None

    def parse(self, path: Path) -> ChatSession | None:
        provider = self.provider
        if provider == "claude":
            if path.parent not in self._agents:
                self._agents[path.parent] = _claude_agent_files(path.parent)
            return parse_claude(path, self._agents[path.parent])
        if provider == "codex":
            return parse_codex(path)
        if provider == "copilot":
            session = parse_session(path)
            if session:
                session.workspace = get_workspace_name(path.parent.parent)
                session.cwd = session.cwd or get_workspace_folder(path.parent.parent)
                session.source_path = str(path)
            return session
        if provider in ("copilot-cli", "copilot-desktop"):
            if self._usage is None:
                self._usage = _copilot_cli_usage(self.root)
                self._desktop = _copilot_desktop_index(self.root)
            title = (self._desktop or {}).get(path.parent.name) if provider == "copilot-desktop" else None
            return parse_copilot_cli(path, self._usage, provider=provider, title=title)
        raise ValueError(f"{provider} sessions are read in bulk, not one file at a time")

    def bulk(self) -> Iterable[tuple[Path, ChatSession | None]]:
        """Every session in a database-backed store (agy, opencode)."""
        found = discover_agy(self.root) if self.provider == "agy" else discover_opencode(self.root)
        for item in found:
            yield item.path, item.session


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def manifest_path(root: Path, host: str, source: str) -> Path:
    return root / "manifest" / check_segment(host, "host") / f"{check_segment(source, 'source')}.json"


def load_manifest(root: Path, host: str, source: str) -> dict[str, dict]:
    path = manifest_path(root, host, source)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):  # one that cannot be read must not be replaced
        return {}
    files = data.get("files") if isinstance(data, dict) else None
    return files if isinstance(files, dict) else {}


def _require_present(root: Path) -> None:
    """Refuse to write into a folder that has stopped being an archive. A volume
    that is unmounted mid-run leaves an empty mount point; creating folders in it
    would put raw chats on the disk underneath and make it look like an archive."""
    if not is_archive(root):
        raise OSError(f"{root} is no longer available as an archive (unmounted?); nothing more was written")


def save_manifest(root: Path, host: str, source: str, files: dict[str, dict]) -> None:
    _require_present(root)
    _write_json(manifest_path(root, host, source),
                {"format": FORMAT_VERSION, "host": host, "source": source, "files": files})


# ---------------------------------------------------------------------------
# Ingest: copy live files into the archive and verify each by checksum
# ---------------------------------------------------------------------------

@dataclass
class FileResult:
    rel: str                 # path relative to the store root (and to raw/<host>/<source>)
    status: str              # copied, updated, unchanged, conflict, error, or would-copy/would-update
    size: int = 0            # source size and mtime when read
    mtime_ns: int = 0
    sha256: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("copied", "updated", "unchanged")

    @property
    def transient(self) -> bool:
        """A failure that a later attempt is expected to fix (the live file was being written)."""
        return self.status == "error" and self.detail.startswith(_CHANGED_WHILE_COPYING)


@dataclass
class UnitResult:
    provider: str
    files: list[FileResult] = field(default_factory=list)
    shared: list[FileResult] = field(default_factory=list)
    unit: Unit | None = None

    @property
    def ok(self) -> bool:
        return all(f.ok for f in self.files)

    @property
    def key(self) -> str:
        return self.files[0].rel if self.files else ""


_CHANGED_WHILE_COPYING = "source changed while it was being copied"
_CONFLICT = "archived copy is not a prefix of the live file; not overwritten"


def _copy_verified(src: Path, dest: Path) -> tuple[str, int, int]:
    """Copy src to dest through a temporary file, hashing as it goes, then read
    dest back and compare. Returns (sha256, size, mtime_ns) of the source as
    copied; raises OSError if the source changed during the copy or the copy
    does not match."""
    before = src.stat()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    try:
        with open_shared_read(src, binary=True) as reader, tmp.open("wb") as writer:
            while chunk := reader.read(_CHUNK):
                digest.update(chunk)
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        after = src.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise OSError(_CHANGED_WHILE_COPYING)
        os.chmod(tmp, 0o600)
        os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
        if sha256_file(tmp) != digest.hexdigest():
            raise OSError("copy does not match the source")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return digest.hexdigest(), before.st_size, before.st_mtime_ns


def _prefix_sha(path: Path, length: int) -> str:
    digest = hashlib.sha256()
    with open_shared_read(path, binary=True) as stream:
        while length > 0 and (chunk := stream.read(min(_CHUNK, length))):
            digest.update(chunk)
            length -= len(chunk)
    return digest.hexdigest()


def _backup_sqlite(src: Path, dest: Path) -> tuple[str, int, int]:
    """Consistent copy of a live SQLite file (it may be open elsewhere)."""
    before = src.stat()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with closing(sqlite3.connect(f"{src.as_uri()}?mode=ro", uri=True)) as source_db, \
                closing(sqlite3.connect(tmp)) as target_db:
            source_db.backup(target_db)
        digest = sha256_file(tmp)
        if dest.is_file() and sha256_file(dest) == digest:
            return digest, dest.stat().st_size, before.st_mtime_ns
        if dest.is_file() and tmp.stat().st_size < dest.stat().st_size:
            raise OSError("live database is smaller than the archived copy; not replaced")
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return digest, dest.stat().st_size, before.st_mtime_ns


def _sqlite_sig(src: Path) -> str:
    """Size and mtime of a database and its write-ahead log: changes land in the log first."""
    parts = []
    for path in (src, src.with_name(src.name + "-wal")):
        try:
            st = path.stat()
            parts.append(f"{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            parts.append("-")
    return "/".join(parts)


def _copy_retrying(src: Path, dest: Path) -> tuple[str, int, int]:
    """`_copy_verified`, tried again when the live file was appended to mid-copy."""
    for attempt in range(3):
        try:
            return _copy_verified(src, dest)
        except OSError as exc:
            if attempt == 2 or not str(exc).startswith(_CHANGED_WHILE_COPYING):
                raise
    raise AssertionError("unreachable")


def _settled(rel: str, live: os.stat_result | None, copy: os.stat_result | None, entry: dict | None) -> FileResult | None:
    """The result for a file nothing has happened to since it was last looked at, going by
    size and time; None when `_ingest_file` has to look closer."""
    if live is None or copy is None or not entry:
        return None
    result = FileResult(rel, "", live.st_size, live.st_mtime_ns)
    if entry.get("conflict") == [live.st_size, live.st_mtime_ns]:
        result.status, result.detail = "conflict", _CONFLICT
    elif entry.get("size") == live.st_size == copy.st_size and entry.get("mtime_ns") == live.st_mtime_ns:
        result.status, result.sha256 = "unchanged", str(entry.get("sha256", ""))
    else:
        return None
    return result


def _ingest_file(
    src: Path, rel: str, dest_dir: Path, manifest: dict[str, dict], *,
    dry_run: bool, sqlite_file: bool = False,
) -> FileResult:
    dest = dest_dir / rel
    try:
        st = src.stat()
    except OSError as exc:
        return FileResult(rel, "error", detail=str(exc))
    result = FileResult(rel, "", st.st_size, st.st_mtime_ns)
    entry = manifest.get(rel)
    sig = _sqlite_sig(src) if sqlite_file else ""
    try:
        if dest.is_file():
            dest_size = dest.stat().st_size
            if sqlite_file and entry and entry.get("src_sig") == sig:
                result.status, result.sha256 = "unchanged", str(entry.get("sha256", ""))
                return result
            if entry and entry.get("conflict") == [st.st_size, st.st_mtime_ns]:
                result.status, result.detail = "conflict", _CONFLICT  # settled by stat: not hashed again
                return result
            if not sqlite_file and entry and entry.get("size") == st.st_size == dest_size \
                    and entry.get("mtime_ns") == st.st_mtime_ns:
                result.status, result.sha256 = "unchanged", str(entry.get("sha256", ""))
                return result
            if not sqlite_file and dest_size == st.st_size:
                live_sha = sha256_file(src)
                if live_sha == sha256_file(dest):
                    result.status, result.sha256 = "unchanged", live_sha
                    # Remember it, so the next run settles this file by stat alone.
                    manifest[rel] = {"sha256": live_sha, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                     "ingested_at": (entry or {}).get("ingested_at") or _now_iso()}
                    return result
            # The archived copy differs. Logs only grow, so the live file may replace
            # it only when it still starts with every archived byte; anything else
            # (shorter, or rewritten) would lose archived text.
            if not sqlite_file and (st.st_size < dest_size or _prefix_sha(src, dest_size) != sha256_file(dest)):
                result.status, result.detail = "conflict", _CONFLICT
                if entry is not None and not dry_run:
                    entry["conflict"] = [st.st_size, st.st_mtime_ns]  # until the live file changes again
                return result
            action = "update"
        else:
            action = "copy"
        if dry_run:
            result.status = f"would-{action}"
            return result
        if sqlite_file:
            old = sha256_file(dest) if dest.is_file() else ""
            sha, size, mtime = _backup_sqlite(src, dest)
            if sha == old:
                result.status, result.sha256 = "unchanged", sha
                if entry is not None:
                    entry["src_sig"] = sig
                return result
        else:
            sha, size, mtime = _copy_retrying(src, dest)
    except (OSError, sqlite3.Error) as exc:
        result.status, result.detail = "error", str(exc)
        return result
    result.status = "updated" if action == "update" else "copied"
    result.sha256, result.size, result.mtime_ns = sha, size, mtime
    manifest[rel] = {"sha256": sha, "size": size, "mtime_ns": mtime, "ingested_at": _now_iso()}
    if sqlite_file:
        manifest[rel]["src_sig"] = sig
    return result


def ingest_units(
    root: Path, host: str, source: str, units: Iterable[Unit], *, dry_run: bool = False,
    stop: Callable[[], bool] | None = None,
) -> list[UnitResult]:
    """Copy units into raw/<host>/<source>, verified, and record them in the manifest.
    `stop`, checked before each unit once some unit has been copied, ends the run
    early (so a run always makes progress); the caller sees how many units were
    done from the length of the result."""
    dest_dir = source_dir(root, host, source)
    manifest = load_manifest(root, host, source)
    before = json.dumps(manifest, sort_keys=True)
    copies, _ = list_tree(dest_dir)
    results: list[UnitResult] = []
    done_shared: set[str] = set()
    worked = False
    try:
        for unit in units:
            if stop is not None and worked and stop():
                break
            result = UnitResult(unit.provider, unit=unit)
            checked = dry_run
            for path, rel in unit.files:
                known = _settled(rel, unit.stats.get(path), copies.get(rel), manifest.get(rel))
                if known is None and not checked:
                    _require_present(root)  # before anything is written
                    checked = True
                result.files.append(known or _ingest_file(path, rel, dest_dir, manifest, dry_run=dry_run))
            for path, rel in unit.shared:
                if rel in done_shared:
                    continue
                done_shared.add(rel)
                if not checked:
                    _require_present(root)
                    checked = True
                result.shared.append(_ingest_file(
                    path, rel, dest_dir, manifest, dry_run=dry_run, sqlite_file=path.suffix == ".db"))
            worked = worked or any(f.status in ("copied", "updated") for f in result.files + result.shared)
            results.append(result)
    finally:
        # Left alone when nothing changed: a new time on it means there is something to index.
        if not dry_run and results and json.dumps(manifest, sort_keys=True) != before:
            save_manifest(root, host, source, manifest)
    return results


def ingest(
    root: Path, host: str, providers: Iterable[str] | None = None,
    roots: dict[str, Path] | None = None, *, dry_run: bool = False, init: bool = False,
) -> dict[str, list[UnitResult]]:
    """Copy every session in the live file-based stores into the archive."""
    chosen = list(providers or INGEST_PROVIDERS)
    unsupported = [p for p in chosen if p not in INGEST_PROVIDERS]
    if unsupported:
        raise ValueError(
            f"cannot ingest {', '.join(unsupported)}: only {', '.join(INGEST_PROVIDERS)} are "
            "copied from live stores (stage database-backed stores by hand, then run `archive index`)")
    check_segment(host, "host")
    require_archive(root, init=init, write=not dry_run)
    roots = roots or {}
    out: dict[str, list[UnitResult]] = {}
    for provider in chosen:
        store_roots = [roots[provider]] if provider in roots else live_roots(provider)
        results: list[UnitResult] = []
        for store in store_roots:
            results += ingest_units(root, host, provider, iter_units(provider, store), dry_run=dry_run)
        out[provider] = results
    return out


# ---------------------------------------------------------------------------
# Retention: archive old sessions, verify, then remove them from the live store
# ---------------------------------------------------------------------------

@dataclass
class RetainReport:
    cutoff_days: float
    delete: bool
    eligible: list[UnitResult] = field(default_factory=list)
    skipped_recent: int = 0
    removed: list[UnitResult] = field(default_factory=list)
    kept: list[tuple[UnitResult, str]] = field(default_factory=list)  # archived but left in place, with why


def _prune_empty(directory: Path, stop: Path) -> None:
    while directory != stop and directory.is_dir():
        try:
            directory.rmdir()
        except OSError:
            return
        directory = directory.parent


def _verified_for_removal(result: UnitResult, dest_dir: Path, cutoff: float) -> str:
    """Empty string when every live file still matches its archived copy; else the reason not to remove."""
    unit = result.unit
    assert unit is not None
    if not result.ok:
        return "not every file was archived"
    boundary = unit.primary[0].parent.resolve()
    for (path, rel), file_result in zip(unit.files, result.files):
        copy = dest_dir / rel
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(boundary):
                return f"{rel} is not a plain file inside the session's folder"
            st = path.stat()
            if (st.st_size, st.st_mtime_ns) != (file_result.size, file_result.mtime_ns):
                return f"{rel} changed after it was read"
            if st.st_mtime > cutoff:
                return f"{rel} was modified recently"
            live_sha = sha256_file(path)
            if live_sha != sha256_file(copy):
                return f"{rel} does not match its archived copy"
            after = path.stat()
            if (after.st_size, after.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
                return f"{rel} changed while it was being checked"
        except OSError as exc:
            return f"{rel}: {exc}"
    return ""


def _changed_since_read(result: UnitResult) -> str:
    """Last look just before removal: every live file is still as it was read."""
    assert result.unit is not None
    for (path, rel), file_result in zip(result.unit.files, result.files):
        try:
            st = path.stat()
        except OSError as exc:
            return f"{rel}: {exc}"
        if (st.st_size, st.st_mtime_ns) != (file_result.size, file_result.mtime_ns):
            return f"{rel} changed just before removal"
    return ""


def retain(
    root: Path, host: str, providers: Iterable[str] | None = None,
    roots: dict[str, Path] | None = None, *, older_than_days: float = DEFAULT_RETAIN_DAYS,
    delete: bool = False, init: bool = False, now: float | None = None,
    reindex: Callable[[str, list[str]], None] | None = None,
) -> RetainReport:
    """Move sessions idle for more than `older_than_days` into the archive.

    Without `delete` nothing is written or removed; the report lists what would
    move. With it, each eligible session is copied and checksum-verified, the
    index is updated through `reindex(host, providers)` (an error there stops
    before anything is removed), and only then are live files that still match
    their archived copy removed. A session modified inside the cutoff, or
    within ACTIVE_GUARD_SECONDS of now, is never touched.
    """
    chosen = list(providers or RETAIN_PROVIDERS)
    unsupported = [p for p in chosen if p not in RETAIN_PROVIDERS]
    if unsupported:
        raise ValueError(f"retention does not cover {', '.join(unsupported)}; "
                         f"supported: {', '.join(RETAIN_PROVIDERS)}")
    if older_than_days < 0:
        raise ValueError("older_than_days must be zero or greater")
    check_segment(host, "host")
    require_archive(root, init=init, write=delete)
    roots = roots or {}
    current = time.time() if now is None else now
    cutoff = current - max(older_than_days * 86400, ACTIVE_GUARD_SECONDS)
    report = RetainReport(older_than_days, delete)
    by_provider: dict[str, list[UnitResult]] = {}
    for provider in chosen:
        store_roots = [roots[provider]] if provider in roots else live_roots(provider)
        eligible: list[Unit] = []
        for store in store_roots:
            for unit in iter_units(provider, store):
                if unit.newest_mtime > cutoff:
                    report.skipped_recent += 1
                else:
                    eligible.append(unit)
        results = ingest_units(root, host, provider, eligible, dry_run=not delete)
        by_provider[provider] = results
        report.eligible += results
    if not delete:
        return report
    if reindex is not None:
        reindex(host, [p for p, results in by_provider.items() if results])
    if hasattr(os, "sync"):
        os.sync()  # archived copies reach the disk before any live file is removed
    for provider, results in by_provider.items():
        dest_dir = source_dir(root, host, provider)
        for result in results:
            reason = _verified_for_removal(result, dest_dir, cutoff)
            if reason:
                report.kept.append((result, reason))
                continue
            assert result.unit is not None
            stop = result.unit.primary[0].parent
            if (why := _changed_since_read(result)):
                report.kept.append((result, why))
                continue
            try:
                for path, _ in result.unit.files:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                report.kept.append((result, f"could not remove every file: {exc}"))
                continue
            for path, _ in result.unit.files:
                _prune_empty(path.parent, stop)
            report.removed.append(result)
    return report


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------

def verify(root: Path, hosts: Iterable[str] | None = None) -> dict[str, object]:
    """Re-hash every manifested file, and count raw files no manifest lists."""
    checked = unmanifested = 0
    problems: list[dict[str, str]] = []
    wanted = set(hosts or [])
    listed: dict[tuple[str, str], dict[str, dict]] = {}
    manifests = root / "manifest"
    for path in sorted(manifests.glob("*/*.json")) if manifests.is_dir() else []:
        host, source = path.parent.name, path.stem
        if wanted and host not in wanted:
            continue
        files = listed[(host, source)] = load_manifest(root, host, source)
        for rel, entry in sorted(files.items()):
            checked += 1
            copy = root / "raw" / host / source / rel
            if not copy.is_file():
                problems.append({"file": f"{host}/{source}/{rel}", "problem": "missing"})
            elif sha256_file(copy) != entry.get("sha256"):
                problems.append({"file": f"{host}/{source}/{rel}", "problem": "checksum mismatch"})
    raw = root / "raw"
    for src_dir in sorted(raw.glob("*/*")) if raw.is_dir() else []:
        host = src_dir.parent.name
        if not src_dir.is_dir() or (wanted and host not in wanted):
            continue
        files = listed.get((host, src_dir.name), {})
        for path in src_dir.rglob("*"):
            if path.is_file() and not path.name.endswith(".part") \
                    and not path.name.upper().startswith("MANIFEST") \
                    and path.relative_to(src_dir).as_posix() not in files:
                unmanifested += 1
    return {"checked": checked, "problems": problems, "unmanifested": unmanifested}
