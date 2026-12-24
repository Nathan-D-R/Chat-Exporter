"""Keep the archive current: copy new and changed live sessions in and update the index.

`sync_archive` is what the search and read paths call before they look at the
index, so it is built to be cheap when nothing changed and bounded when a lot did:

* change detection is by stat (size and modification time against the manifest);
  only files that look changed are hashed or copied, and only their sessions are
  parsed again for the index;
* a cooldown (default 60 seconds, `CHAT_EXPORTER_SYNC_COOLDOWN`) means a burst of
  calls syncs once;
* a lock file lets one process sync at a time; a caller that finds it held reads
  the archive as it stands instead of waiting;
* a time budget (default 5 seconds, `CHAT_EXPORTER_SYNC_BUDGET`) bounds how long
  a read can be held up. Newest sessions go first, a run that hits the budget
  reports itself incomplete, and the next call carries on. While the archive is
  incomplete, readers also scan the live stores, so nothing is missing from results.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .archive import (
    INGEST_PROVIDERS,
    ArchiveBusy,
    Unit,
    archive_lock,
    check_segment,
    default_host,
    ingest_units,
    init_archive,
    is_archive,
    iter_units,
    manifest_signatures,
    nudge_older_version,
    read_sync_state,
    resolve_archive,
    unavailable_reason,
    write_sync_state,
)
from . import archive as _archive
from .archive_index import build_index, index_outdated, unread_sources

COOLDOWN_ENV = "CHAT_EXPORTER_SYNC_COOLDOWN"
BUDGET_ENV = "CHAT_EXPORTER_SYNC_BUDGET"
DEFAULT_COOLDOWN = 60.0
DEFAULT_BUDGET = 5.0
# Share of the budget the copy phase may use before indexing gets the rest.
_COPY_SHARE = 0.5


def _env_seconds(name: str, default: float) -> float:
    try:
        return max(float(os.environ[name]), 0.0)
    except (KeyError, ValueError):
        return default


@dataclass
class SyncResult:
    """What a sync did. `status` is one of: synced, partial (budget reached), cooldown
    (recent enough, nothing done), busy (another process is syncing), disabled,
    unavailable (explicit root that is not an archive), error. `complete` says
    whether the archive is believed to cover every live session."""
    status: str
    complete: bool = False
    message: str = ""
    copied: int = 0            # session files newly copied or grown
    indexed: int = 0           # session files parsed into the index
    unchanged: int = 0         # session files already current
    remaining: int = 0         # sessions not yet copied or indexed when the budget ran out
    unarchived: int = 0        # files that could not be copied (unreadable, or rewritten rather than appended to)
    # Complete apart from the sessions in `live_only` ("<provider>/<path in its store>"),
    # which the archive could not take in and readers read from the live store instead.
    covered: bool = False
    live_only: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def as_dict(self) -> dict[str, object]:
        data: dict[str, object] = {"status": self.status, "complete": self.complete}
        if self.message:
            data["message"] = self.message
        if self.status in ("synced", "partial"):
            data.update(copied=self.copied, indexed=self.indexed, unchanged=self.unchanged,
                        seconds=round(self.seconds, 2))
            if self.remaining:
                data["remaining"] = self.remaining
            if self.unarchived:
                data["unarchived"] = self.unarchived
        if self.problems:
            data["problems"] = self.problems[:10]
            data["problem_count"] = len(self.problems)
        return data


def _skip(root: Path, state: dict, now: float, cooldown: float, host: str) -> bool:
    """True when the last sync is recent enough to rely on. A partial run is never
    skipped (it has more to do), nor is one after which another version
    copied this host's files in; an error is, so a broken archive is not retried on every call."""
    if cooldown <= 0 or state.get("status") not in ("synced", "error") or state.get("host") != host:
        return False
    age = now - float(state.get("last_sync", 0) or 0)
    if not 0 <= age < cooldown:
        return False
    if state["status"] == "error":
        return True

    def own(signatures: dict) -> dict:
        return {key: value for key, value in signatures.items() if key.startswith(f"{host}/")}

    return own(state.get("manifests") or {}) == own(manifest_signatures(root))


def _coverage(state: dict) -> dict:
    """What a saved state says of `covered` and `live_only`; one from before these were
    recorded, or of a run that failed or was cut off, goes by `complete` alone."""
    if state.get("status") != "synced":
        return {}
    return {"covered": bool(state.get("covered", state.get("complete"))),
            "live_only": [str(name) for name in state.get("live_only") or ()]}


def _skipped(state: dict) -> SyncResult:
    failed = state.get("status") == "error"
    return SyncResult("cooldown", complete=bool(state.get("complete")) and not failed, **_coverage(state),
                      message=str(state.get("message", "")) if failed else "")


def _units_newest_first(provider: str, roots: Iterable[Path]) -> list[Unit]:
    found: list[tuple[float, Unit]] = []
    for store in roots:
        found += [(unit.newest_mtime, unit) for unit in iter_units(provider, store)]
    found.sort(key=lambda pair: pair[0], reverse=True)
    return [unit for _, unit in found]


def sync_archive(
    explicit: str | Path | None = None,
    *,
    host: str | None = None,
    roots: dict[str, Path] | None = None,
    providers: Iterable[str] | None = None,
    budget: float | None = None,
    cooldown: float | None = None,
    force: bool = False,
    wait: float = 0.0,
    init: bool = False,
    progress: Callable[[str], None] | None = None,
    now: float | None = None,
) -> SyncResult:
    """Bring the archive up to date with this machine's live stores.

    The archive is the configured one (see `resolve_archive`). A configured root
    that is not an archive is never written to, unless `init` says to start one;
    only the default location is created on demand. `force` ignores the cooldown
    (a manual sync); `budget` of None reads CHAT_EXPORTER_SYNC_BUDGET and 0 means
    no limit. Never raises for an archive that cannot be written: the result
    says why, and readers fall back to the live stores.
    """
    config = resolve_archive(explicit)
    if config.root is None:
        return SyncResult("disabled", message="The archive is switched off.")
    root = config.root
    host = host or default_host()
    chosen = list(providers or INGEST_PROVIDERS)
    unsupported = [p for p in chosen if p not in INGEST_PROVIDERS]
    if unsupported:
        raise ValueError(f"cannot sync {', '.join(unsupported)}: only {', '.join(INGEST_PROVIDERS)} are copied")
    if cooldown is None:
        cooldown = _env_seconds(COOLDOWN_ENV, DEFAULT_COOLDOWN)
    if budget is None:
        budget = _env_seconds(BUDGET_ENV, DEFAULT_BUDGET)
    stamp = time.time() if now is None else now
    started = time.monotonic()

    try:
        check_segment(host, "host")
        if not is_archive(root):
            if config.explicit and not init:
                return SyncResult("unavailable", message=(
                    f"{root} cannot be used as an archive: {unavailable_reason(root)}. Nothing was written there."))
            init_archive(root)
        if not force and _skip(root, read_sync_state(root, host), stamp, cooldown, host):
            return _skipped(read_sync_state(root, host))
        try:
            with archive_lock(root, wait=wait):
                state = read_sync_state(root, host)
                if not force and _skip(root, state, stamp, cooldown, host):  # another process just finished
                    return _skipped(state)
                result = _sync_locked(root, host, roots or {}, chosen, state, budget, started, stamp, progress)
        except ArchiveBusy:
            state = read_sync_state(root, host)
            return SyncResult("busy", complete=bool(state.get("complete")), **_coverage(state),
                              message="Another process is updating the archive; reading it as it stands.")
    except Exception as exc:  # whatever went wrong, readers must still get an answer
        message = f"The archive could not be updated: {exc}"
        try:  # remember the failure so the next calls inside the cooldown do not all retry it
            if is_archive(root):
                with archive_lock(root, wait=0):
                    write_sync_state(root, host, {
                        "format": 1, "host": host, "status": "error", "complete": False,
                        "index_pending": True, "last_sync": stamp, "message": message})
        except (OSError, ArchiveBusy, ValueError):
            pass
        return SyncResult("error", message=message, seconds=time.monotonic() - started)
    result.seconds = time.monotonic() - started
    return result


def _sync_locked(
    root: Path, host: str, roots: dict[str, Path], chosen: list[str], state: dict,
    budget: float, started: float, stamp: float, progress: Callable[[str], None] | None,
) -> SyncResult:
    say = progress or (lambda _msg: None)
    copy_deadline = started + budget * _COPY_SHARE if budget else None
    deadline = started + budget if budget else None
    # Set before any work, cleared only by a run that finishes: a crash between
    # copying and indexing leaves it set, and the next run indexes everything.
    write_sync_state(root, host, {**state, "status": "running", "complete": False, "covered": False,
                                  "index_pending": True})

    result = SyncResult("synced")
    copied = unlisted = False
    for provider in chosen:
        store_roots = [roots[provider]] if provider in roots else _archive.live_roots(provider)
        say(f"copying {provider}")
        try:
            units = _units_newest_first(provider, store_roots)
        except OSError as exc:
            result.problems.append(f"{provider}: {exc}")
            result.unarchived += 1
            unlisted = True
            continue
        stop = (lambda: time.monotonic() > copy_deadline) if copy_deadline else None
        done = ingest_units(root, host, provider, units, stop=stop)
        result.remaining += len(units) - len(done)
        for unit in done:
            for item in unit.files + unit.shared:
                if item.status in ("copied", "updated"):
                    result.copied += 1
                    copied = True
                elif item.status == "unchanged":
                    result.unchanged += 1
                elif item.transient:
                    result.remaining += 1  # being written right now; the next run takes it
                else:
                    result.problems.append(f"{provider}/{item.rel}: {item.status} {item.detail}".strip())
                    if item is unit.files[0]:  # an old companion file does not affect what is searchable
                        result.unarchived += 1
                        result.live_only.append(f"{provider}/{item.rel}")
    if copied:
        nudge_older_version(root, host)

    # A new index covers every host's sessions. After that only what was copied in since
    # the last run is looked at, whoever copied it.
    everything = index_outdated(root)
    pending = bool(state.get("index_pending", True))
    manifests = manifest_signatures(root)
    known = state.get("manifests") or {}
    changed = [key.split("/", 1) for key, signature in manifests.items() if known.get(key) != signature]
    changed += [key.split("/", 1) for key in unread_sources(root)]
    if everything or pending or changed:
        hosts = {name for name, _ in changed} | ({host} if pending else set())
        sources = None if everything or pending else {source for _, source in changed}
        say("indexing")
        report = build_index(
            root, hosts=None if everything else hosts, sources=sources, deadline=deadline, progress=progress)
        result.indexed = int(report["indexed"]) + int(report["empty"])
        result.problems += [str(e) for e in report["errors"]]
        index_stopped = bool(report["stopped"])
        blocked = int(report["unreadable_folders"])
    else:
        index_stopped = False
        blocked = 0

    unfinished = bool(result.remaining) or index_stopped
    # Files the archive cannot hold leave it incomplete too, but readers need only those
    # from the live stores; unlike an unfinished build that is not retried before the
    # cooldown is over.
    result.complete = not (unfinished or result.unarchived or blocked)
    result.covered = not (unfinished or blocked or unlisted)
    result.status = "partial" if unfinished else "synced"
    if unfinished:
        result.message = ("The archive is still being built; results also scan the live stores until "
                          "it is complete. Run `chat-exporter archive sync` to finish it now.")
    elif blocked:
        result.message = (f"{blocked} folder(s) in the archive could not be read, so older chats may be "
                          "missing; the live stores are scanned too. `chat-exporter archive sync` lists them.")
    elif result.unarchived:
        result.message = (f"{result.unarchived} session file(s) could not be archived (unreadable, or "
                          "rewritten instead of appended to), so what the live stores hold is read instead. "
                          "`chat-exporter archive sync` lists them.")
    write_sync_state(root, host, {
        "format": 1, "host": host, "status": result.status, "complete": result.complete,
        "index_pending": unfinished, "last_sync": stamp, "message": result.message,
        "covered": result.covered, "live_only": result.live_only,
        "manifests": known if unfinished else manifests,
        "copied": result.copied, "indexed": result.indexed, "problems": len(result.problems),
    })
    return result
