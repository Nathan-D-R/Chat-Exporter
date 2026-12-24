"""Search and retrieve parsed chat sessions for local integrations."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, zip_longest
from pathlib import Path
from typing import Collection, Iterable, Literal

from . import archive as _archive_module
from .actions import ActionFilter, describe, session_actions
from .archive import (
    BULK_PROVIDERS,
    INGEST_PROVIDERS,
    ArchiveStatus,
    StoreParser,
    archive_status,
    default_host,
    iter_units,
    read_sync_state,
    resolve_archive,
)
from .archive_index import find_sessions, index_info, load_session, search_index
from .archive_sync import SyncResult, sync_archive
from .parser import ChatRequest, ChatSession
from .prompts import display_prompt
from .query import FolderFilter, count, find, parse_query
from .providers import PROVIDERS, DiscoveredSession, iter_discover
from .renderer import (
    DEFAULT_MAX_ASSISTANT_CHARS,
    _collapse_blank_lines,
    _is_subagent,
    _note_field,
    group_turns,
    render_session_parts,
    resolve_detail,
)

DEFAULT_LIMIT = 10
MAX_LIMIT = 50
DEFAULT_MAX_CHARS = 20_000
MAX_CHARS = 50_000
MAX_ASSISTANT_CHARS = 12_000


@dataclass(frozen=True)
class SearchHit:
    provider: str
    workspace: str
    session_id: str
    title: str
    created_at: str
    matched_in: str
    snippet: str
    score: int
    last_activity_at: str | None = None
    folder: str = ""
    turns: int = 0
    host: str = ""
    origin: str = "live"
    is_subagent: bool = False
    matched_actions: list[dict[str, object]] | None = None


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _sections(session: ChatSession, include_tool_output: bool) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = [
        ("title", session.title),
        ("workspace", session.workspace),
    ]
    for index, request in enumerate(session.requests, start=1):
        if request.user_text:
            sections.append((f"turn {index} user", request.user_text))
        if request.assistant_text:
            sections.append((f"turn {index} assistant", request.assistant_text))
        if include_tool_output:
            for tool in request.tool_calls:
                detail = " ".join(
                    value for value in (tool.label, tool.summary, tool.output) if value
                )
                if detail:
                    sections.append((f"turn {index} tool", detail))
    return sections


def _snippet(text: str, terms: list[str], limit: int = 360) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    lowered = compact.casefold()
    positions = [at for term in terms if (at := find(term, lowered)) >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - limit // 3)
    end = min(len(compact), start + limit)
    if end - start < limit:
        start = max(0, end - limit)
    prefix = "... " if start else ""
    suffix = " ..." if end < len(compact) else ""
    return prefix + compact[start:end].strip() + suffix


def _score(session: ChatSession, sections: list[tuple[str, str]], terms: list[str]) -> tuple[int, int]:
    title = session.title.casefold()
    score = 0
    best_index = 0
    best_matches = -1
    for index, (_, text) in enumerate(sections):
        lowered = text.casefold()
        matches = sum(count(term, lowered) for term in terms)
        if matches:
            score += matches
            if index < 2:
                score += matches * 4
            if matches > best_matches:
                best_index, best_matches = index, matches
    score += sum(count(term, title) * 8 for term in terms)
    return score, best_index


def _matching_context(
    sections: list[tuple[str, str]], terms: list[str]
) -> tuple[str, str]:
    matches = [
        (
            sum(count(term, text.casefold()) for term in terms),
            {term for term in terms if find(term, text.casefold()) >= 0},
            label,
            text,
        )
        for label, text in sections
        if any(find(term, text.casefold()) >= 0 for term in terms)
    ]
    remaining = set(terms)
    selected: list[tuple[int, set[str], str, str]] = []
    while matches and len(selected) < 2:
        matches.sort(key=lambda row: (len(row[1] & remaining), row[0]), reverse=True)
        chosen = matches.pop(0)
        selected.append(chosen)
        remaining -= chosen[1]
    return ", ".join(row[2] for row in selected), " | ".join(row[3] for row in selected)


def _validate_providers(providers: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(providers or PROVIDERS)
    unknown = sorted(set(selected) - set(PROVIDERS))
    if unknown:
        raise ValueError(f"Unknown provider(s): {', '.join(unknown)}")
    return selected


def _bounded(value: int, default: int, maximum: int) -> int:
    if value <= 0:
        return default
    return min(value, maximum)


def _recent_cutoff(recent_days: int | None) -> int | None:
    if recent_days is None:
        return None
    if recent_days <= 0:
        raise ValueError("recent_days must be greater than zero")
    cutoff = datetime.now(timezone.utc) - timedelta(days=recent_days)
    return int(cutoff.timestamp() * 1000)


def _hit_dict(hit: SearchHit) -> dict[str, object]:
    data = asdict(hit)
    if hit.matched_actions is None:  # no file or command was asked for
        del data["matched_actions"]
    return data


def search_discovered(
    items: Iterable[DiscoveredSession],
    query: str = "",
    *,
    workspace: str | None = None,
    limit: int = DEFAULT_LIMIT,
    include_tool_output: bool = False,
    recent_days: int | None = None,
    sort_by: Literal["relevance", "recent"] = "relevance",
    since_ms: int | None = None,
    until_ms: int | None = None,
    include_subagents: bool = True,
    actions: ActionFilter = ActionFilter(),
    matched: set[tuple[str, str]] | None = None,
    folder: FolderFilter = FolderFilter(),
) -> dict[str, object]:
    """Search already discovered sessions without touching the source stores. The
    (provider, session id) of every match, hidden ones too, is added to `matched`."""
    terms = parse_query(query)
    if not terms and query.strip():
        raise ValueError("query must contain at least one searchable word")
    if sort_by not in ("relevance", "recent"):
        raise ValueError("sort_by must be 'relevance' or 'recent'")

    bounded_limit = _bounded(limit, DEFAULT_LIMIT, MAX_LIMIT)
    cutoff_ms = _recent_cutoff(recent_days)
    browse_recent = not terms
    results: list[tuple[int, int, SearchHit]] = []
    scanned = errors = matching = hidden = 0

    def result_key(row: tuple[int, int, SearchHit]) -> tuple:
        if browse_recent or sort_by == "recent":
            return (-row[1], row[2].title.casefold())
        return (-row[0], -row[1], row[2].title.casefold())

    def keep_result(score: int, session: ChatSession, hit: SearchHit) -> None:
        # Stable sorting preserves discovery order for exact ties.
        results.append((score, session.created_ms, hit))
        results.sort(key=result_key)
        del results[bounded_limit:]

    for item in items:
        if item.error:
            errors += 1
            continue
        session = item.session
        if session is None:
            continue
        if workspace and workspace.casefold() not in session.workspace.casefold():
            continue
        if not folder.matches(session.cwd):
            continue
        if cutoff_ms is not None and session.created_ms < cutoff_ms:
            continue
        if since_ms is not None and session.created_ms < since_ms:
            continue
        if until_ms is not None and session.created_ms > until_ms:
            continue
        skipped = session.is_subagent and not include_subagents
        scanned += not skipped
        did = None
        if actions.wanted:
            did = describe(actions.pick(session_actions(session)))
            if not did:
                continue
        key = (session.provider, session.session_id or item.path.stem)
        if browse_recent:
            if matched is not None:
                matched.add(key)
            if skipped:
                hidden += 1
                continue
            hit = SearchHit(
                provider=session.provider,
                workspace=session.workspace,
                session_id=session.session_id or item.path.stem,
                title=session.title,
                created_at=session.created_at.isoformat(),
                matched_in="",
                snippet="",
                score=0,
                last_activity_at=_iso(session.last_activity_at),
                folder=session.cwd,
                turns=session.turn_count,
                is_subagent=session.is_subagent,
                matched_actions=did,
            )
            matching += 1
            keep_result(0, session, hit)
            continue
        sections = _sections(session, include_tool_output)
        remaining = set(terms)
        for _, section in sections:
            lowered = section.casefold()
            remaining.difference_update(term for term in terms if find(term, lowered) >= 0)
            if not remaining:
                break
        if remaining:
            continue
        if matched is not None:
            matched.add(key)
        if skipped:
            hidden += 1
            continue
        score, _ = _score(session, sections, terms)
        label, text = _matching_context(sections, terms)
        hit = SearchHit(
            provider=session.provider,
            workspace=session.workspace,
            session_id=session.session_id or item.path.stem,
            title=session.title,
            created_at=session.created_at.isoformat(),
            matched_in=label,
            snippet=_snippet(text, terms),
            score=score,
            last_activity_at=_iso(session.last_activity_at),
                folder=session.cwd,
            turns=session.turn_count,
            is_subagent=session.is_subagent,
            matched_actions=did,
        )
        matching += 1
        keep_result(score, session, hit)
    return {
        "results": [_hit_dict(row[2]) for row in results[:bounded_limit]],
        "searched_sessions": scanned,
        "matching_sessions": matching,
        "hidden_subagents": hidden,
        "source_errors": errors,
        "search_mode": "recent" if browse_recent else sort_by,
        "recent_days": recent_days,
    }


def _created_key(hit: dict[str, object]) -> float:
    try:
        return datetime.fromisoformat(str(hit["created_at"])).timestamp()
    except (KeyError, ValueError):
        return 0.0


def _merge_hits(
    live: list[dict[str, object]], archived: list[dict[str, object]], limit: int, by_recency: bool,
) -> list[dict[str, object]]:
    """Live and archived hits in one list. Their scores are not comparable, so a
    relevance search alternates between the two lists, each in its own order."""
    if by_recency:
        merged = sorted(live + archived, key=_created_key, reverse=True)
    else:
        merged = []
        for pair in zip_longest(live, archived):
            merged += [hit for hit in pair if hit is not None]
    return merged[:limit]


def _prepare_archive(
    archive: str | Path | None, include_archive: bool, sync: bool,
) -> tuple[ArchiveStatus, SyncResult | None, bool]:
    """Bring the archive up to date (unless `sync` is off) and report on it: its
    status, what the sync did, and whether it can be trusted to hold every live
    session, apart from those `_fresh_sessions` reads. A sync that fails or is cut short leaves it incomplete, and readers
    then scan the live stores as well."""
    disabled = not include_archive
    result = None
    if not disabled and resolve_archive(archive).root is not None and sync:
        result = sync_archive(archive)
    status = archive_status(archive, disabled=disabled)
    if not status.ok:
        return status, result, False
    if result is not None:
        return status, result, result.complete or result.covered
    # Not syncing: read the archive as it is, trusting it unless its last sync said it was unfinished.
    state = read_sync_state(status.root, default_host())
    return status, None, bool(state.get("complete", True) or state.get("covered"))


def _live_providers(selected: Iterable[str], status: ArchiveStatus, complete: bool,
                    include_live: bool | None) -> set[str]:
    """Which live stores to scan. By default the archive stands in for the stores it
    copies; the database-backed ones it cannot copy are always scanned."""
    chosen = set(selected)
    if include_live is False:
        return set()
    if include_live is True or not (status.ok and complete):
        return chosen
    return chosen & set(BULK_PROVIDERS)


# Slack for file systems that store modification times coarsely.
_MTIME_SLACK_SECONDS = 2.0


def _parse_live(parser: StoreParser, path: Path) -> list[DiscoveredSession]:
    try:
        session = parser.parse(path)
    except Exception as exc:  # unreadable or half-written: the archived copy will do
        return [DiscoveredSession(parser.provider, "Unknown", path, None, str(exc))]
    return [DiscoveredSession(parser.provider, session.workspace, path, session)] if session is not None else []


def _not_archived(names: Iterable[str], providers: Iterable[str]) -> list[DiscoveredSession]:
    """The live sessions the last sync could not take in ("<provider>/<path>"), parsed."""
    wanted: dict[str, list[str]] = {}
    for name in names:
        provider, _, relpath = name.partition("/")
        wanted.setdefault(provider, []).append(relpath)
    found: list[DiscoveredSession] = []
    for provider in wanted.keys() & set(providers):
        for store in _archive_module.live_roots(provider):
            parser = StoreParser(provider, store)
            for relpath in wanted[provider]:
                if (store / relpath).is_file():
                    found += _parse_live(parser, store / relpath)
    return found


def _changed_since_sync(root: Path, local: str, providers: Iterable[str],
                        skip: Collection[str] = ()) -> list[DiscoveredSession]:
    """Live sessions of this machine that are new or have changed since the last sync,
    parsed. Files are chosen by modification time, then compared with their archived
    copy the way `_fresher_live_copy` does, so an idle store costs only a directory walk."""
    last_sync = float(read_sync_state(root, local).get("last_sync", 0) or 0)
    if not last_sync:
        return []
    found: list[DiscoveredSession] = []
    for provider in providers:
        for store in _archive_module.live_roots(provider):
            parser = StoreParser(provider, store)
            try:
                units = list(iter_units(provider, store))
            except OSError as exc:
                found.append(DiscoveredSession(provider, "Unknown", store, None, str(exc)))
                continue
            for unit in units:
                path, relpath = unit.primary
                if f"{provider}/{relpath}" in skip:
                    continue
                try:
                    current = path.stat()
                    if current.st_mtime < last_sync - _MTIME_SLACK_SECONDS:
                        continue
                    if _same_file(current, root / "raw" / local / provider / relpath):
                        continue
                except OSError as exc:
                    found.append(DiscoveredSession(provider, "Unknown", path, None, str(exc)))
                    continue
                found += _parse_live(parser, path)
    return found


def _fresh_sessions(status: ArchiveStatus, synced: SyncResult | None, local: str, host: str | None,
                    selected: Iterable[str], live_set: set[str],
                    include_live: bool | None) -> tuple[list[DiscoveredSession], list[DiscoveredSession]]:
    """Live sessions to read besides the archive: those it could not take in, and what
    this machine wrote since a sync that was skipped as recent, so that a chat from the
    last minute counts too. Two lists, because the second replace their archived copies
    while the first may lack text only the archive still has. Stores that are scanned
    live anyway are left out."""
    if not status.ok or include_live is False or host not in (None, local):
        return [], []
    providers = [p for p in INGEST_PROVIDERS if p in selected and p not in live_set]
    if synced is not None:
        names = synced.live_only
    else:
        names = [str(name) for name in read_sync_state(status.root, local).get("live_only") or ()]
    changed: list[DiscoveredSession] = []
    if synced is not None and synced.status in ("cooldown", "busy"):
        changed = _changed_since_sync(status.root, local, providers, set(names))
    return _not_archived(names, providers), changed


def _same_file(live: os.stat_result, archived: Path) -> bool:
    try:
        copy = archived.stat()
    except OSError:
        return False
    return (live.st_size, live.st_mtime_ns) == (copy.st_size, copy.st_mtime_ns)


def search_history(
    query: str = "",
    *,
    providers: Iterable[str] | None = None,
    workspace: str | None = None,
    limit: int = DEFAULT_LIMIT,
    include_tool_output: bool = False,
    recent_days: int | None = None,
    sort_by: Literal["relevance", "recent"] = "relevance",
    host: str | None = None,
    archive: str | Path | None = None,
    include_archive: bool = True,
    include_live: bool | None = None,
    sync: bool = True,
    since_ms: int | None = None,
    until_ms: int | None = None,
    include_subagents: bool = False,
    actions: ActionFilter = ActionFilter(),
    folder: FolderFilter = FolderFilter(),
) -> dict[str, object]:
    """Search the archive, falling back to the live stores.

    Unless the archive is switched off (`include_archive=False`, `--no-archive`
    or CHAT_EXPORTER_ARCHIVE=off), it is first brought up to date (`sync`; see
    archive_sync) and its index is searched. The live stores are scanned only
    when the archive is off, unavailable or failed, or still being built, plus
    the database-backed stores (agy, opencode) it cannot hold. `include_live`
    True or False overrides that. When the sync was skipped because the last one is
    recent, live sessions written since then are read and take the place of their
    archived copies. Sessions spawned by another agent are left out unless
    `include_subagents`; `hidden_subagents` counts the matches that were. `actions`
    keeps only sessions that changed a file or ran a command, and each hit then lists
    them as `matched_actions`. `folder` keeps only sessions that started there. Every hit carries `host` and `origin` ("live"
    or "archive"); `archive` in the response says what happened to the archive."""
    selected = _validate_providers(providers)
    local = default_host()
    terms = parse_query(query)
    if not terms and query.strip():
        raise ValueError("query must contain at least one searchable word")
    if sort_by not in ("relevance", "recent"):
        raise ValueError("sort_by must be 'relevance' or 'recent'")
    status, synced, complete = _prepare_archive(archive, include_archive, sync)
    live_set = _live_providers(selected, status, complete, include_live) if (host is None or host == local) else set()
    unheld, fresh = _fresh_sessions(status, synced, local, host, selected, live_set, include_live)
    fresh_keys = {(local, item.provider, item.session.session_id or item.path.stem)
                  for item in fresh if item.session is not None}
    scanned: set[tuple[str, str, str]] = set()  # read live, so not counted as searched again
    matched: set[tuple[str, str]] = set()  # matched live, so their archived copies are not hits too

    def noted(items: Iterable[DiscoveredSession]) -> Iterable[DiscoveredSession]:
        for item in items:
            if item.session is not None:
                scanned.add((local, item.provider, item.session.session_id or item.path.stem))
            yield item

    if live_set or fresh or unheld:
        response = search_discovered(
            noted(chain(unheld, fresh, iter_discover(live_set) if live_set else ())), query, workspace=workspace, limit=limit,
            include_tool_output=include_tool_output, recent_days=recent_days, sort_by=sort_by,
            since_ms=since_ms, until_ms=until_ms, include_subagents=include_subagents, actions=actions,
            folder=folder,
            matched=matched,
        )
    else:
        response = {"results": [], "searched_sessions": 0, "matching_sessions": 0,
                    "hidden_subagents": 0, "source_errors": 0,
                    "search_mode": sort_by if terms else "recent", "recent_days": recent_days}
    live_hits = [{**hit, "host": local, "origin": "live"} for hit in response["results"]]
    archived: list[dict[str, object]] = []
    archive_info: dict[str, object] = status.as_dict()
    if synced is not None:
        archive_info["sync"] = synced.as_dict()
    if fresh_keys:
        archive_info["newer_live_sessions"] = len(fresh_keys)
    try:
        archived = _archive_hits(status, terms, providers, selected, workspace, host, limit,
                                 include_tool_output, recent_days, since_ms, until_ms, sort_by,
                                 local, live_hits, archive_info, response, include_subagents, scanned,
                                 fresh_keys | {(local, *key) for key in matched}, actions, folder)
    except sqlite3.Error as exc:  # a locked or damaged index must not hide the live results
        archived = []
        archive_info.update(status="error", note=f"The archive index could not be read ({exc}); "
                            "results cover the live stores only.")
        if include_live is not False and (host is None or host == local) and live_set != set(selected):
            response = search_discovered(
                iter_discover(set(selected)), query, workspace=workspace, limit=limit,
                include_tool_output=include_tool_output, recent_days=recent_days, sort_by=sort_by,
                since_ms=since_ms, until_ms=until_ms, include_subagents=include_subagents, actions=actions,
            folder=folder,
            )
            live_hits = [{**hit, "host": local, "origin": "live"} for hit in response["results"]]
    _explain(archive_info, synced, complete, status)
    _tidy_archive_info(archive_info, status)
    current = os.environ.get("CLAUDE_CODE_SESSION_ID")  # which chat started this process
    response["results"] = _merge_hits(
        live_hits, archived, _bounded(limit, DEFAULT_LIMIT, MAX_LIMIT),
        by_recency=not terms or sort_by == "recent",
    )
    for hit in response["results"]:
        if current and (hit["provider"], hit["session_id"], hit["host"]) == ("claude", current, local):
            hit["is_current_session"] = True
    response["providers"] = list(selected)
    response["host"] = local
    response["archive"] = archive_info
    return response


def _explain(info: dict[str, object], synced: SyncResult | None, complete: bool, status: ArchiveStatus) -> None:
    """Say in the result why the live stores were scanned too, when the archive is not at fault."""
    if not status.ok or info.get("note"):
        return
    if not complete:
        info["note"] = (synced.message if synced is not None else "") or (
            "The archive may be missing recent sessions; the live stores were scanned too. "
            "Run `chat-exporter archive sync` to bring it up to date.")


def _tidy_archive_info(info: dict[str, object], status: ArchiveStatus) -> None:
    """Say each thing once: `note` explains, and what only repeats it goes."""
    info.pop("message", None)
    sync = info.get("sync")
    if isinstance(sync, dict):
        if sync["status"] == status.state:  # disabled or unavailable, for the same reason
            del info["sync"]
        elif sync.get("message") == info.get("note"):
            sync.pop("message", None)


def _archive_hits(
    status, terms, providers, selected, workspace, host, limit, include_tool_output, recent_days,
    since_ms, until_ms, sort_by, local, live_hits, archive_info, response,
    include_subagents, scanned, superseded, actions, folder,
) -> list[dict[str, object]]:
    archived: list[dict[str, object]] = []
    if status.ok:
        bounded = _bounded(limit, DEFAULT_LIMIT, MAX_LIMIT)
        recent_ms = _recent_cutoff(recent_days)
        floor = max((v for v in (since_ms, recent_ms) if v is not None), default=None)
        found = search_index(
            status.root, terms, providers=selected if providers else None, workspace=workspace,
            host=host, limit=bounded * 2, include_tool_output=include_tool_output,
            since_ms=floor, until_ms=until_ms, sort_by="recent" if not terms else sort_by,
            include_subagents=include_subagents, exclude=superseded, counted=scanned, actions=actions,
            folder=folder,
        )
        live_ids = {(h["provider"], h["session_id"]) for h in live_hits}
        for hit in found["results"]:
            hit.pop("created_ms", None)
            if hit["host"] == local and (hit["provider"], hit["session_id"]) in live_ids:
                continue  # archived but not yet removed from the live store
            archived.append(hit)
        info = index_info(status.root)
        archive_info.update(searched_sessions=found["searched_sessions"],
                            matching_sessions=found["matching_sessions"], index_built_at=info["built_at"])
        if include_tool_output and not info["tool_output_indexed"]:
            archive_info["note"] = ("The archive index was built without tool output, so tool output "
                                    "was not searched there; rebuild with `archive index --with-tools`.")
        if (actions.wanted or folder.active) and not info["actions_indexed"]:
            archive_info["note"] = ("The archive index does not hold the folder, files and commands of every session yet, "
                                    "so archived matches may be missing; `archive sync` finishes it.")
        response["searched_sessions"] += found["searched_sessions"]
        response["matching_sessions"] += found["matching_sessions"]
        response["hidden_subagents"] += found["hidden_subagents"]
    elif status.state != "disabled":
        archive_info["note"] = status.message
    return archived


def _session_metadata(session: ChatSession) -> dict[str, object]:
    return {
        "provider": session.provider,
        "workspace": session.workspace,
        "session_id": session.session_id,
        "title": session.title,
        "created_at": session.created_at.isoformat(),
        "turns": session.turn_count,
        "last_activity_at": _iso(session.last_activity_at),
        "models": dict(session.models_used),
        "edited_files": session.edited_files,
        "is_subagent": session.is_subagent,
    }


@dataclass(frozen=True)
class TurnSelection:
    """Which turns of a session to read: a range (1-indexed, inclusive) or the last
    N, and within those only the turns that match `query`."""
    last_turns: int | None = None
    start_turn: int | None = None
    end_turn: int | None = None
    query: str = ""

    def __post_init__(self) -> None:
        for name in ("last_turns", "start_turn", "end_turn"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be 1 or greater")
        if self.last_turns is not None and (self.start_turn is not None or self.end_turn is not None):
            raise ValueError("use either last_turns or start_turn/end_turn, not both")
        if self.start_turn is not None and self.end_turn is not None and self.start_turn > self.end_turn:
            raise ValueError("start_turn must not be after end_turn")
        if self.query.strip() and not parse_query(self.query):
            raise ValueError("query must contain at least one searchable word")

    @property
    def active(self) -> bool:
        return bool(self.last_turns or self.start_turn or self.end_turn or self.query.strip())


def _turn_text(group: list[ChatRequest], level: str) -> str:
    """The text of one turn a query is matched against: the prompt without injected
    wrappers, replies and subagent reports, plus the tool calls when `level` shows them."""
    pieces: list[str] = []
    for request in group:
        if request.is_notification:  # its fields in full; the one-line form cuts a long result
            prompt = "\n".join(_note_field(request.user_text, tag) for tag in ("status", "summary", "result"))
        else:
            prompt = display_prompt(request.user_text)
        pieces += [prompt, request.assistant_text]
        for tool in request.tool_calls:
            if tool.subagent:
                pieces += [tool.subagent.description, tool.subagent.prompt, tool.subagent.result]
            if _is_subagent(tool):
                pieces += [tool.summary, tool.arguments, tool.output]
            if level in ("standard", "full"):
                pieces += [tool.label, tool.command, tool.summary, tool.arguments]
            if level == "full":
                pieces.append(tool.output)
    return "\n".join(piece for piece in pieces if piece).casefold()


def _select_turns(session: ChatSession, selection: TurnSelection, level: str) -> tuple[list[int], int, str]:
    """The chosen turn numbers, how many turns the session has, and a line that says
    what was chosen."""
    groups = group_turns(session.user_requests)
    total = len(groups)
    if selection.start_turn is not None and selection.start_turn > total:
        raise ValueError(f"start_turn {selection.start_turn} is out of range; this session has {total} turn(s)")
    first, last = selection.start_turn or 1, min(selection.end_turn or total, total)
    if selection.last_turns is not None:
        first = max(1, total - selection.last_turns + 1)
    chosen = list(range(first, last + 1))
    scope = f"turns {first}-{last} of {total}"
    terms = parse_query(selection.query)
    if not terms:
        return chosen, total, f"Showing {scope}."
    texts = {number: _turn_text(groups[number - 1], level) for number in chosen}
    matches = [n for n in chosen if all(find(term, texts[n]) >= 0 for term in terms)]
    how = "matching"
    if not matches and len(terms) > 1:
        matches = [n for n in chosen if any(find(term, texts[n]) >= 0 for term in terms)]
        how = "matching some words of (no turn has them all)"
    asked = " ".join(selection.query.split())
    quoted = asked if '"' in asked else f'"{asked}"'
    if not matches:
        return [], total, f"No turn matches {quoted} in {scope}."
    return matches, total, f"Showing {len(matches)} turn(s) {how} {quoted} in {scope}."


_NOTICE_RESERVE = 240


def _page_blocks(blocks: list[str], budget: int, from_end: bool) -> list[tuple[int, int]]:
    """Split block indexes into pages of at most `budget` characters, whole
    blocks only (a block longer than the budget gets a page to itself). Pages
    are returned in reading order: from the end when `from_end`, else from
    the start. Each page is a (first, stop) index range."""
    order = range(len(blocks) - 1, -1, -1) if from_end else range(len(blocks))
    pages: list[tuple[int, int]] = []
    used = 0
    first = None
    last = None
    for i in order:
        size = len(blocks[i]) + 1
        if first is not None and used + size > budget:
            pages.append((min(first, last), max(first, last) + 1))
            first, used = None, 0
        if first is None:
            first = i
        last = i
        used += size
    if first is not None:
        pages.append((min(first, last), max(first, last) + 1))
    return pages


def _split_block(text: str, size: int) -> list[str]:
    """Cut one oversized turn into chunks of at most `size` characters at line
    boundaries (a longer line is cut), with a marker on each side that continues."""
    pieces: list[str] = []
    current: list[str] = []
    used = 0
    for line in text.split("\n"):
        while len(line) > size:
            if current:
                pieces.append("\n".join(current))
                current, used = [], 0
            pieces.append(line[:size])
            line = line[size:]
        if current and used + len(line) + 1 > size:
            pieces.append("\n".join(current))
            current, used = [], 0
        current.append(line)
        used += len(line) + 1
    if current:
        pieces.append("\n".join(current))
    last = len(pieces) - 1
    return [
        ("[start of turn truncated; see the previous part]\n\n" if i else "")
        + piece
        + ("\n\n[turn continues in the next part]" if i < last else "")
        for i, piece in enumerate(pieces)
    ]


def _page_notice(before: int, after: int, page: int, from_end: bool) -> tuple[str, str]:
    """Markers for the turns left out before and after a page."""
    previous = page + 1 if from_end else page - 1
    following = page - 1 if from_end else page + 1
    top = bottom = ""
    if before:
        top = f"[{before} earlier turns omitted; page={previous} for the previous part]"
    if after:
        bottom = f"[{after} later turns omitted; page={following} for the next part]"
    return top, bottom


def _render_whole(session: ChatSession, max_chars: int, page: int, selection: TurnSelection) -> dict[str, object]:
    """The one-page account, which has no turns to pick or pages to turn."""
    if selection.active or page:
        raise ValueError("detail='summary' covers the whole session on one page; "
                         "use another detail level to pick turns or pages")
    content = _collapse_blank_lines(render_session_parts(session, detail="summary")[0]).rstrip() + "\n"
    cut = len(content) > max_chars
    if cut:
        notice = "\n[summary cut here; raise max_chars for the rest]\n"
        content = content[:max(0, max_chars - len(notice))].rstrip() + notice
    return {"session": _session_metadata(session), "content": content, "truncated": cut,
            "page": 0, "pages": 1, "detail": "summary", "from_end": False}


def _render_read(
    session: ChatSession, *, include_tools: bool, max_tool_output: int, max_chars: int,
    max_assistant_chars: int, level: str, from_end: bool, page: int,
    selection: TurnSelection = TurnSelection(),
) -> dict[str, object]:
    bounded_chars = _bounded(max_chars, DEFAULT_MAX_CHARS, MAX_CHARS)
    if level == "summary":
        return _render_whole(session, bounded_chars, page, selection)
    turns: Collection[int] | None = None
    extra: dict[str, object] = {}
    if selection.active:
        chosen, total_turns, summary = _select_turns(session, selection, level)
        turns = set(chosen)
        extra = {"selected_turns": chosen, "total_turns": total_turns}
    shortened: set[int] = set()
    header, blocks, footer = render_session_parts(
        session,
        include_tools=include_tools,
        include_thinking=False,
        include_metrics=True,
        include_files=True,
        max_tool_output=max(0, max_tool_output),
        max_assistant_chars=min(max(0, max_assistant_chars), MAX_ASSISTANT_CHARS),
        detail=level,
        group_notifications=True,
        turns=turns,
        shortened=shortened,
    )
    numbers = sorted(turns) if turns is not None else range(1, len(blocks) + 1)
    if selection.active:
        header += f"\n_{summary}_\n"
    if footer and blocks:
        blocks[-1] = blocks[-1] + "\n" + footer
    elif footer:
        header = header + "\n" + footer
    budget = max(bounded_chars - len(header) - _NOTICE_RESERVE, 200)
    # A turn longer than a page is split so every part is reachable.
    owner: list[int] = []
    pieces: list[str] = []
    for turn, block in enumerate(blocks):
        chunks = _split_block(block, max(budget - 100, 100)) if len(block) + 1 > budget else [block]
        pieces += chunks
        owner += [turn] * len(chunks)
    blocks = pieces
    pages = _page_blocks(blocks, budget, from_end)
    total = max(len(pages), 1)
    if page >= total:
        raise ValueError(f"page {page} is out of range; this transcript has {total} page(s)")
    if pages:
        first, stop = pages[page]
        chosen = blocks[first:stop]
        shown = set(owner[first:stop])
        before = len(set(owner[:first]) - shown)
        after = len(set(owner[stop:]) - shown)
        top, bottom = _page_notice(before, after, page, from_end)
        parts = [header] + ([top] if top else []) + chosen + ([bottom] if bottom else [])
    else:
        shown = set()
        parts = [header]
    if level in ("condensed", "standard"):
        extra["shortened_turns"] = [numbers[i] for i in sorted(shown) if numbers[i] in shortened]
    content = _collapse_blank_lines("\n".join(parts)).rstrip() + "\n"
    return {
        "session": _session_metadata(session),
        "content": content,
        "truncated": total > 1,
        "page": page,
        "pages": total,
        "detail": level,
        "from_end": from_end,
        **extra,
    }


def _fresher_live_copy(row: sqlite3.Row, root: Path, local: str) -> ChatSession | None:
    """The live file behind an archived session of this machine, parsed, when it no
    longer matches its archived copy (the session moved on since the last sync)."""
    source = row["source"]
    if row["host"] != local or source not in INGEST_PROVIDERS:
        return None
    try:
        copy = root / "raw" / row["host"] / source / row["relpath"]
        copy.stat()
    except OSError:
        return None
    for store in _archive_module.live_roots(source):
        live = store / row["relpath"]
        try:
            if _same_file(live.stat(), copy):
                return None
            session = StoreParser(source, store).parse(live)
        except Exception:  # unreadable or half-written: the archived copy will do
            continue
        if session is not None and (session.session_id or live.stem) == row["session_id"]:
            return session
    return None


def read_session(
    provider: str,
    session_id: str,
    *,
    workspace: str | None = None,
    include_tools: bool = True,
    max_tool_output: int = 2_000,
    max_chars: int = DEFAULT_MAX_CHARS,
    condensed: bool | None = None,
    max_assistant_chars: int = DEFAULT_MAX_ASSISTANT_CHARS,
    detail: str | None = None,
    from_end: bool = True,
    page: int = 0,
    host: str | None = None,
    archive: str | Path | None = None,
    include_archive: bool = True,
    include_live: bool | None = None,
    sync: bool = True,
    last_turns: int | None = None,
    start_turn: int | None = None,
    end_turn: int | None = None,
    query: str = "",
) -> dict[str, object]:
    """Find one session and render a bounded, readable transcript.

    detail is "summary" (a one-page account of the whole session), "outline" (one line per turn), "condensed" (default), "standard" or "full". The legacy
    `condensed` flag applies only when detail is not given: True means
    "condensed", False means "full". When the transcript is longer than
    max_chars it is cut between turns: from_end=True keeps the last turns
    (page 0), and page=1, 2, ... read the parts before it; from_end=False
    keeps the first turns and pages forward. A single turn longer than a page
    is split at line boundaries across pages, each part marked, so page= reaches
    all of it (from_end=True shows the end of that turn on page 0). The result
    reports truncated, page and pages. Turn numbers mean the same at every
    detail level.

    last_turns, or start_turn and end_turn (1-indexed, inclusive), limit the
    transcript to those turns, and query to the turns within them that contain
    all its words (or, when none does, any of them). Paging then applies to the
    chosen turns, and the result adds selected_turns and total_turns.

    The archive is read first (after the sync described in `search_history`),
    then the live stores when the session is not there, the archive is off or
    unavailable, or the session lives in a database-backed store the archive
    cannot hold. The result's `origin` says which, and `host` which machine it
    came from. `host` naming another machine reads only that machine's archived copy.
    """
    _validate_providers([provider])
    if not session_id.strip():
        raise ValueError("session_id must not be empty")
    if page < 0:
        raise ValueError("page must be zero or greater")
    level = resolve_detail(detail, condensed)
    selection = TurnSelection(last_turns, start_turn, end_turn, query or "")
    options = dict(
        selection=selection,
        include_tools=include_tools, max_tool_output=max_tool_output, max_chars=max_chars,
        max_assistant_chars=max_assistant_chars, level=level, from_end=from_end, page=page,
    )
    local = default_host()
    status, _, _ = _prepare_archive(archive, include_archive, sync)
    index_error = ""
    if status.ok and include_archive:
        try:
            rows = find_sessions(status.root, provider, session_id, host=host, workspace=workspace)
        except sqlite3.Error as exc:
            rows, index_error = [], f"The archive index could not be read ({exc})."
        rows = sorted(rows, key=lambda row: row["host"] != local)  # this machine's copy first
        for row in rows:
            origin = "live"
            session = None if include_live is False else _fresher_live_copy(row, status.root, local)
            if session is None:
                origin = "archive"
                try:
                    session = load_session(status.root, row)
                except OSError:
                    continue  # the index names a file that is gone; try the next match
            if session is not None:
                result = {**_render_read(session, **options), "origin": origin, "host": row["host"]}
                if len(rows) > 1:
                    result["archive_matches"] = len(rows)
                return result
    if include_live is not False and (host is None or host == local):
        for item in iter_discover({provider}):
            session = item.session
            if session is None:
                continue
            actual_id = session.session_id or item.path.stem
            if actual_id != session_id:
                continue
            if workspace and workspace.casefold() not in session.workspace.casefold():
                continue
            return {**_render_read(session, **options), "origin": "live", "host": local}
    detail_note = index_error or (status.message if status.state != "disabled" and not status.ok else "")
    raise ValueError(f"Session not found: {provider}/{session_id}." + (f" {detail_note}" if detail_note else ""))
