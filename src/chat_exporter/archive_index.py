"""SQLite full-text index over an archive's raw stores.

The index is derived data: `build_index(..., rebuild=True)` recreates it from
raw/ alone. It holds one row per session and an FTS5 table of the session's
user and assistant prose (and, if asked, tool output).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from .actions import ActionFilter, describe, match_key, session_actions
from .archive import (
    BULK_PROVIDERS,
    FORMAT_VERSION,
    StoreParser,
    iter_units,
    require_archive,
    resolve_root,
)
from .parser import Action, ChatSession
from .providers import PROVIDERS
from .query import FolderFilter, Phrase

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
    host TEXT, source TEXT, relpath TEXT, sig TEXT,
    PRIMARY KEY (host, source, relpath)
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    host TEXT NOT NULL, source TEXT NOT NULL, provider TEXT NOT NULL,
    workspace TEXT, session_id TEXT NOT NULL, title TEXT,
    created_ms INTEGER, last_activity_ms INTEGER, turns INTEGER,
    relpath TEXT NOT NULL,
    cwd TEXT,
    model_id TEXT,
    api_calls INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    reasoning_tokens INTEGER,
    ai_credits REAL,
    cost_usd REAL,
    usage_json TEXT,
    is_subagent INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS sessions_key ON sessions (host, source, relpath, session_id);
CREATE INDEX IF NOT EXISTS sessions_lookup ON sessions (provider, session_id);
CREATE TABLE IF NOT EXISTS actions (
    session INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL, match TEXT NOT NULL,
    state TEXT, turn INTEGER, exit_code INTEGER, helper TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS actions_session ON actions (session, kind);
CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5(
    title, workspace, body, tools, tokenize = 'unicode61 remove_diacritics 2'
);
"""
_ADDED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cwd", "TEXT"),
    ("model_id", "TEXT"),
    ("api_calls", "INTEGER"),
    ("input_tokens", "INTEGER"),
    ("output_tokens", "INTEGER"),
    ("cache_read_tokens", "INTEGER"),
    ("cache_write_tokens", "INTEGER"),
    ("reasoning_tokens", "INTEGER"),
    ("ai_credits", "REAL"),
    ("cost_usd", "REAL"),
    ("usage_json", "TEXT"),
    ("is_subagent", "INTEGER"),
)
# Raise this when parsing changes what the index stores (titles, session ids,
# columns). Each version keeps an index file of its own: the new one is built from raw/
# next to the old one, which answers searches until the new one is complete, and two
# versions that share an archive do not undo each other's work. An interrupted
# build resumes where it stopped.
INDEX_VERSION = "4"
_TOOL_TEXT_LIMIT = 2_000
# A private-use character counts as a word, so a phrase cannot run from one message into the next.
_MESSAGE_BREAK = "\n\ue000\n"
_PROSE_COLUMNS = "{title workspace body}"


def _migrate_sessions(db: sqlite3.Connection) -> None:
    """Add the columns an index created by an older version does not have."""
    existing = {row[1] for row in db.execute("PRAGMA table_info(sessions)")}
    for name, col_type in _ADDED_COLUMNS:
        if name not in existing:
            db.execute(f"ALTER TABLE sessions ADD COLUMN {name} {col_type}")


def index_path(root: Path) -> Path:
    return root / f"index-v{INDEX_VERSION}.sqlite"


def _older_index(root: Path) -> Path | None:
    """The newest index an earlier version left. Version 2 and before used one name."""
    def number(path: Path) -> int:
        digits = path.stem.removeprefix("index-v")
        return int(digits) if digits.isdigit() else 0

    current = number(index_path(root))
    older = [p for p in root.glob("index-v*.sqlite") if 0 < number(p) < current]
    if older:
        return max(older, key=number)
    legacy = root / "index.sqlite"
    return legacy if legacy.is_file() else None


def readable_index(root: Path) -> Path | None:
    """The index to search: this version's, or an older one while that is being built."""
    current = index_path(root)
    if current.is_file() and not index_outdated(root):
        return current
    return _older_index(root) or (current if current.is_file() else None)


def _connect(root: Path, *, create: bool) -> sqlite3.Connection:
    path = index_path(root) if create else readable_index(root)
    if path is None:
        raise FileNotFoundError(f"no search index in {root}; run `chat-exporter archive index`")
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    if create:
        db.executescript(_SCHEMA)
        _migrate_sessions(db)
    return db


def _meta(db: sqlite3.Connection, key: str) -> str | None:
    row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def _set_meta(db: sqlite3.Connection, key: str, value: str) -> None:
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def index_outdated(root: Path) -> bool:
    """Whether this version's index is missing or was never completed."""
    path = index_path(root)
    if not path.is_file():
        return True
    try:
        with closing(sqlite3.connect(path, timeout=10)) as db:
            return _meta(db, "index_version") != INDEX_VERSION
    except sqlite3.Error:  # damaged: the search itself reports that and reads live
        return False


def _texts(session: ChatSession, with_tools: bool) -> tuple[str, str]:
    # Imported here because search imports this module.
    from .search import _sections

    prose: list[str] = []
    tools: list[str] = []
    for label, text in _sections(session, with_tools):
        if label.endswith(("user", "assistant")):
            prose.append(text)
        elif label.endswith("tool"):
            tools.append(text[:_TOOL_TEXT_LIMIT])
    return _MESSAGE_BREAK.join(prose), _MESSAGE_BREAK.join(tools)


def _drop_file(db: sqlite3.Connection, host: str, source: str, relpath: str) -> None:
    ids = [r[0] for r in db.execute(
        "SELECT id FROM sessions WHERE host = ? AND source = ? AND relpath = ?", (host, source, relpath))]
    db.executemany("DELETE FROM chat_fts WHERE rowid = ?", [(i,) for i in ids])
    db.executemany("DELETE FROM actions WHERE session = ?", [(i,) for i in ids])
    db.execute("DELETE FROM sessions WHERE host = ? AND source = ? AND relpath = ?", (host, source, relpath))
    db.execute("DELETE FROM files WHERE host = ? AND source = ? AND relpath = ?", (host, source, relpath))


def _drop_source(db: sqlite3.Connection, host: str, source: str) -> None:
    ids = [r[0] for r in db.execute("SELECT id FROM sessions WHERE host = ? AND source = ?", (host, source))]
    db.executemany("DELETE FROM chat_fts WHERE rowid = ?", [(i,) for i in ids])
    db.executemany("DELETE FROM actions WHERE session = ?", [(i,) for i in ids])
    db.execute("DELETE FROM sessions WHERE host = ? AND source = ?", (host, source))
    db.execute("DELETE FROM files WHERE host = ? AND source = ?", (host, source))


def _session_usage_fields(session: ChatSession) -> tuple:
    """Extract lightweight usage columns + JSON breakdown for index storage."""
    usage = session.usage
    if usage is not None:
        payload = {
            "has_unknown_model_cost": usage.has_unknown_model_cost,
            "api_duration_ms": usage.api_duration_ms,
            "tool_duration_ms": usage.tool_duration_ms,
            "total_duration_ms": usage.total_duration_ms,
            "by_model": [asdict(m) for m in usage.by_model],
            "subagents": [asdict(s) for s in usage.subagents],
        }
        return (
            session.model_id,
            usage.calls,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_tokens,
            usage.cache_write_tokens,
            usage.reasoning_tokens,
            session.ai_credits,
            session.cost_usd,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )
    return (
        session.model_id,
        0,
        0,
        0,
        0,
        0,
        0,
        session.ai_credits,
        session.cost_usd,
        "{}",
    )


def _add_session(
    db: sqlite3.Connection, host: str, source: str, relpath: str,
    session: ChatSession, fallback_id: str, with_tools: bool,
) -> None:
    session_id = session.session_id or fallback_id
    body, tools = _texts(session, with_tools)
    usage_vals = _session_usage_fields(session)
    cursor = db.execute(
        "INSERT OR IGNORE INTO sessions (host, source, provider, workspace, session_id, title,"
        " created_ms, last_activity_ms, turns, relpath, model_id, api_calls, input_tokens,"
        " output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, ai_credits,"
        " cost_usd, usage_json, is_subagent, cwd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (host, source, source, session.workspace, session_id, session.title, session.created_ms,
         session.last_activity_ms, session.turn_count, relpath, *usage_vals, int(session.is_subagent), session.cwd),
    )
    if cursor.rowcount == 0:  # the same session twice in one file
        return
    db.execute(
        "INSERT INTO chat_fts (rowid, title, workspace, body, tools) VALUES (?,?,?,?,?)",
        (cursor.lastrowid, session.title, session.workspace, body, tools if with_tools else ""),
    )
    db.executemany(
        "INSERT INTO actions (session, kind, text, match, state, turn, exit_code, helper, detail)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        [(cursor.lastrowid, a.kind, a.text, match_key(a.text), a.state, a.turn, a.exit_code, a.helper, a.detail)
         for a in session_actions(session)])


# Raised when reading agy or opencode changes, so that their copies are read again.
_BULK_PARSER = 2


def _bulk_signature(directory: Path) -> str:
    count = size = newest = 0
    for path in directory.rglob("*"):
        if path.is_file():
            st = path.stat()
            count, size, newest = count + 1, size + st.st_size, max(newest, st.st_mtime_ns)
    return f"v{INDEX_VERSION}.{_BULK_PARSER}:{count}:{size}:{newest}"


def build_index(
    root: Path,
    *,
    hosts: Iterable[str] | None = None,
    sources: Iterable[str] | None = None,
    rebuild: bool = False,
    with_tools: bool | None = None,
    deadline: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Index every session under raw/. Unchanged files are skipped; files that
    left raw/ are removed from the index. `rebuild` starts the index over, and
    so does changing `with_tools` (whether tool output is indexed).

    With a `deadline` (a time.monotonic() value) the newest sessions of each
    source are indexed first and the run ends early once it passes, reporting
    `stopped`; what was left is picked up by the next call. At least one
    session per source is always indexed (one that cannot be read does not count)."""
    require_archive(root, write=False)  # never create an index in a bare or unmounted folder
    path = index_path(root)
    wanted_hosts, wanted_sources = set(hosts or ()), set(sources or ())
    stored = False
    if not path.exists() and (older := _older_index(root)):
        try:  # carry over whether tool output is indexed
            with closing(sqlite3.connect(older, timeout=10)) as db:
                stored = _meta(db, "with_tools") == "1"
        except sqlite3.Error:
            pass
    if path.exists():
        with closing(_connect(root, create=True)) as db:
            stored = _meta(db, "with_tools") == "1"
        if rebuild or (with_tools is not None and with_tools != stored):
            if wanted_hosts or wanted_sources:
                raise ValueError("a rebuild covers the whole archive; drop the host/source filters")
            path.unlink()
    report: dict[str, object] = {"indexed": 0, "unchanged": 0, "removed": 0, "empty": 0, "errors": [],
                                 "unknown_sources": [], "stopped": False, "unreadable_folders": 0}
    with closing(_connect(root, create=True)) as db:
        if with_tools is None:
            with_tools = stored  # a rebuild keeps the previous choice
        _set_meta(db, "format", str(FORMAT_VERSION))
        _set_meta(db, "with_tools", "1" if with_tools else "0")
        unread = set(json.loads(_meta(db, "unread") or "[]"))
        raw = root / "raw"
        host_dirs = sorted(p for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []
        for host_dir in host_dirs:
            if wanted_hosts and host_dir.name not in wanted_hosts:
                continue
            for src_dir in sorted(p for p in host_dir.iterdir() if p.is_dir()):
                if wanted_sources and src_dir.name not in wanted_sources:
                    continue
                if src_dir.name not in PROVIDERS:
                    report["unknown_sources"].append(f"{host_dir.name}/{src_dir.name}")
                    continue
                if progress:
                    progress(f"indexing {host_dir.name}/{src_dir.name}")
                errors = len(report["errors"])
                _index_source(db, host_dir.name, src_dir, with_tools, report, deadline)
                if not report["stopped"]:
                    unread.discard(f"{host_dir.name}/{src_dir.name}")
                if len(report["errors"]) > errors:  # the next sync tries this store again
                    unread.add(f"{host_dir.name}/{src_dir.name}")
                db.commit()
                if report["stopped"]:
                    break
            if report["stopped"]:
                break
        if not (report["stopped"] or wanted_hosts or wanted_sources):
            _set_meta(db, "index_version", INDEX_VERSION)
        _set_meta(db, "unread", json.dumps(sorted(unread)))
        _set_meta(db, "built_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        db.commit()
    return report


def unread_sources(root: Path) -> list[str]:
    """The "<host>/<source>" stores to look at again: something could not be read last
    time, or it was read by an older parser."""
    if not index_path(root).is_file():  # connecting would create it
        return []
    try:
        with closing(sqlite3.connect(index_path(root), timeout=10)) as db:
            outdated = db.execute("SELECT host || '/' || source FROM files WHERE relpath = '*' AND sig NOT LIKE ?",
                                  (f"v{INDEX_VERSION}.{_BULK_PARSER}:%",))
            return sorted({*json.loads(_meta(db, "unread") or "[]"), *(key for key, in outdated)})
    except (sqlite3.Error, ValueError):
        return []


def _unreadable_folders(src_dir: Path) -> dict[str, str]:
    """Folders under a store that cannot be listed, relative to it, with the reason."""
    found: dict[str, str] = {}

    def note(exc: OSError) -> None:
        found[Path(exc.filename).relative_to(src_dir).as_posix()] = exc.strerror or str(exc)

    for _ in os.walk(src_dir, onerror=note):
        pass
    return found


def _index_source(
    db: sqlite3.Connection, host: str, src_dir: Path, with_tools: bool, report: dict,
    deadline: float | None = None,
) -> None:
    source = src_dir.name
    known = {r[0]: r[1] for r in db.execute(
        "SELECT relpath, sig FROM files WHERE host = ? AND source = ?", (host, source))}
    # Rows an older version wrote lack the newer columns; read those files again.
    stale = {r[0] for r in db.execute(
        "SELECT DISTINCT relpath FROM sessions WHERE host = ? AND source = ?"
        " AND (usage_json IS NULL OR is_subagent IS NULL)",
        (host, source),
    )}
    seen: set[str] = set()
    store = resolve_root(source, src_dir)
    parser = StoreParser(source, store)

    def refresh(relpath: str, sig: str, sessions: list[tuple[ChatSession | None, str]]) -> None:
        _drop_file(db, host, source, relpath)
        for session, fallback in sessions:
            if session is not None:
                _add_session(db, host, source, relpath, session, fallback, with_tools)
        db.execute("INSERT OR REPLACE INTO files (host, source, relpath, sig) VALUES (?,?,?,?)",
                   (host, source, relpath, sig))
        report["indexed" if any(s for s, _ in sessions) else "empty"] += 1

    if source in BULK_PROVIDERS:
        seen.add("*")
        sig = _bulk_signature(src_dir)
        if known.get("*") == sig and not stale:
            report["unchanged"] += 1
        else:
            try:
                found = [(p, s) for p, s in parser.bulk()]
            except Exception as exc:  # a damaged database should not stop the rest
                report["errors"].append(f"{host}/{source}: {exc}")
            else:
                _drop_source(db, host, source)
                for path, session in found:
                    if session is not None:
                        _add_session(db, host, source, path.relative_to(src_dir).as_posix(),
                                     session, path.stem, with_tools)
                db.execute("INSERT OR REPLACE INTO files (host, source, relpath, sig) VALUES (?,?,?,?)",
                           (host, source, "*", sig))
                report["indexed"] += 1
    else:
        pending: list[tuple[int, str, str, Path]] = []
        for unit in iter_units(source, store):
            path = unit.primary[0]
            relpath = path.relative_to(src_dir).as_posix()
            seen.add(relpath)
            try:
                members = [m for m, _ in unit.files]
                stats_ = [m.stat() for m in members]
                newest = max(x.st_mtime_ns for x in stats_)
                sig = f"v{INDEX_VERSION}:{len(members)}:{sum(x.st_size for x in stats_)}:{newest}"
            except Exception as exc:
                report["errors"].append(f"{host}/{source}/{relpath}: {exc}")
                continue
            if known.get(relpath) == sig and relpath not in stale:
                report["unchanged"] += 1
            else:
                pending.append((newest, relpath, sig, path))
        pending.sort(reverse=True)
        succeeded = 0
        for _, relpath, sig, path in pending:
            if deadline is not None and succeeded and time.monotonic() > deadline:
                report["stopped"] = True
                return  # the rest waits for the next run; nothing is dropped from the index
            try:
                refresh(relpath, sig, [(parser.parse(path), path.stem)])
                succeeded += 1
            except Exception as exc:
                report["errors"].append(f"{host}/{source}/{relpath}: {exc}")
    # What sits in a folder that cannot be listed is not gone: keep its rows and say so.
    blocked = _unreadable_folders(src_dir)
    report["unreadable_folders"] += len(blocked)
    report["errors"] += [f"{host}/{source}/{folder}: {why}" for folder, why in blocked.items()]
    for relpath in set(known) - seen:
        if any(folder == "." or relpath.startswith(f"{folder}/") for folder in blocked):
            continue
        _drop_file(db, host, source, relpath)
        report["removed"] += 1


# ---------------------------------------------------------------------------
# Search and lookup
# ---------------------------------------------------------------------------

def _iso(ms: int | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat() if ms else None


def _match_expression(terms: list[str], include_tool_output: bool) -> str:
    # Every term must appear (any column); a trailing * lets a word match as a prefix.
    # A quoted phrase has none: its words match whole, side by side.
    phrase = " ".join('"' + term.replace('"', '""') + ('"' if isinstance(term, Phrase) else '"*')
                      for term in terms)
    return phrase if include_tool_output else f"{_PROSE_COLUMNS} : ({phrase})"


def index_info(root: Path) -> dict[str, object]:
    with closing(_connect(root, create=False)) as db:
        return {
            "built_at": _meta(db, "built_at"),
            "tool_output_indexed": _meta(db, "with_tools") == "1",
            "actions_indexed": not index_outdated(root),
            "sessions": db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
        }


def search_index(
    root: Path,
    terms: list[str],
    *,
    providers: Iterable[str] | None = None,
    workspace: str | None = None,
    host: str | None = None,
    limit: int = 10,
    include_tool_output: bool = False,
    since_ms: int | None = None,
    until_ms: int | None = None,
    sort_by: str = "relevance",
    include_subagents: bool = True,
    exclude: Iterable[tuple[str, str, str]] = (),
    counted: Iterable[tuple[str, str, str]] = (),
    actions: ActionFilter = ActionFilter(),
    folder: FolderFilter = FolderFilter(),
) -> dict[str, object]:
    """Search the index. Returns hit dicts plus how many sessions were searched and
    matched, and how many matches `include_subagents=False` left out. `exclude` names
    (host, provider, session_id) rows to skip because a newer copy is at hand; `counted`
    ones can still match but are left out of the number searched."""
    where, args = ["1=1"], []
    chosen = list(providers or ())
    if chosen:
        where.append(f"s.provider IN ({','.join('?' * len(chosen))})")
        args += chosen
    if workspace:
        where.append("instr(lower(s.workspace), lower(?)) > 0")
        args.append(workspace)
    if host:
        where.append("s.host = ?")
        args.append(host)
    if since_ms is not None:
        where.append("s.created_ms >= ?")
        args.append(since_ms)
    if until_ms is not None:
        where.append("s.created_ms <= ?")
        args.append(until_ms)
    skip = {key: 0 for key in counted} | {key: 1 for key in exclude}
    listed = ("NOT EXISTS (SELECT 1 FROM temp.skipped k WHERE k.host = s.host"
              " AND k.provider = s.provider AND k.session_id = s.session_id")
    if skip:
        where.append(f"{listed} AND k.hide)")
    with closing(_connect(root, create=False)) as db:
        if skip:  # a table, because one condition per session would hit SQLite's expression limit
            db.execute("CREATE TEMP TABLE skipped (host TEXT, provider TEXT, session_id TEXT, hide INTEGER,"
                       " PRIMARY KEY (host, provider, session_id))")
            db.executemany("INSERT OR IGNORE INTO skipped VALUES (?,?,?,?)", [(*key, hide) for key, hide in skip.items()])
        if folder.active:
            if not any(row[1] == "cwd" for row in db.execute("PRAGMA table_info(sessions)")):
                return {"results": [], "searched_sessions": 0, "matching_sessions": 0, "hidden_subagents": 0}
            db.create_function("in_folder", 1, folder.matches, deterministic=True)
            where.append("in_folder(s.cwd)")
        flagged = any(row[1] == "is_subagent" for row in db.execute("PRAGMA table_info(sessions)"))
        everything = " AND ".join(where)
        if flagged and not include_subagents:
            where.append("COALESCE(s.is_subagent, 0) = 0")
        clause = " AND ".join(where)
        uncounted = f" AND {listed})" if skip else ""
        searched = db.execute(f"SELECT COUNT(*) FROM sessions s WHERE {clause}{uncounted}", args).fetchone()[0]
        if actions.wanted:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'actions'").fetchone():
                return {"results": [], "searched_sessions": 0, "matching_sessions": 0, "hidden_subagents": 0}
            for kinds, text, state in actions.wanted:
                condition = (" AND EXISTS (SELECT 1 FROM actions a WHERE a.session = s.id"
                             f" AND a.kind IN ({','.join('?' * len(kinds))}) AND instr(a.match, ?) > 0"
                             + (" AND a.state = ?" if state else "") + ")")
                clause += condition
                everything += condition
                args += [*kinds, text] + ([state] if state else [])
        if terms:
            match = _match_expression(terms, include_tool_output)
            order = "s.created_ms DESC" if sort_by == "recent" else "score ASC, s.created_ms DESC"
            sql = (
                "SELECT s.*, bm25(chat_fts, 8.0, 2.0, 1.0, 1.0) AS score,"
                " snippet(chat_fts, -1, '', '', ' ... ', 40) AS snip"
                " FROM chat_fts JOIN sessions s ON s.id = chat_fts.rowid"
                f" WHERE chat_fts MATCH ? AND {clause} ORDER BY {order} LIMIT ?"
            )
            try:
                rows = db.execute(sql, [match, *args, limit]).fetchall()
                count = ("SELECT COUNT(*) FROM chat_fts JOIN sessions s ON s.id = chat_fts.rowid"
                         " WHERE chat_fts MATCH ? AND ")
                matching = db.execute(count + clause, [match, *args]).fetchone()[0]
                total = db.execute(count + everything, [match, *args]).fetchone()[0]
            except sqlite3.OperationalError as exc:
                raise ValueError(f"could not run that query against the archive index: {exc}") from exc
        else:
            rows = db.execute(
                f"SELECT s.*, 0 AS score, '' AS snip FROM sessions s WHERE {clause}"
                " ORDER BY s.created_ms DESC LIMIT ?", [*args, limit]).fetchall()
            matching = db.execute(f"SELECT COUNT(*) FROM sessions s WHERE {clause}", args).fetchone()[0]
            total = db.execute(f"SELECT COUNT(*) FROM sessions s WHERE {everything}", args).fetchone()[0]
        did = {r["id"]: describe(actions.pick(_session_actions(db, r["id"]))) for r in rows} if actions.wanted else {}
    hits = [{
        "provider": r["provider"], "workspace": r["workspace"], "session_id": r["session_id"],
        "title": r["title"], "created_at": _iso(r["created_ms"]),
        "matched_in": "archive" if terms else "",
        "snippet": " ".join((r["snip"] or "").replace("\ue000", " ").split()),
        "score": round(-r["score"], 3) if terms else 0,
        "last_activity_at": _iso(r["last_activity_ms"]), "turns": r["turns"],
        "folder": (r["cwd"] if "cwd" in r.keys() else "") or "",
        "host": r["host"], "origin": "archive",
        "raw_path": f"{r['host']}/{r['source']}/{r['relpath']}",
        "created_ms": r["created_ms"],
        "is_subagent": bool(flagged and r["is_subagent"]),
        **({"matched_actions": did[r["id"]]} if did else {}),
    } for r in rows]
    return {"results": hits, "searched_sessions": searched, "matching_sessions": matching,
            "hidden_subagents": total - matching}


def _session_actions(db: sqlite3.Connection, session: int) -> list[Action]:
    return [Action(r["kind"], r["text"], r["state"], r["turn"], r["exit_code"], r["helper"], r["detail"])
            for r in db.execute("SELECT * FROM actions WHERE session = ? ORDER BY rowid", (session,))]


def find_sessions(
    root: Path, provider: str, session_id: str, *, host: str | None = None, workspace: str | None = None,
) -> list[sqlite3.Row]:
    """Archived rows for one session, most recently active first."""
    sql = "SELECT * FROM sessions WHERE provider = ? AND session_id = ?"
    args: list[object] = [provider, session_id]
    if host:
        sql += " AND host = ?"
        args.append(host)
    if workspace:
        sql += " AND instr(lower(workspace), lower(?)) > 0"
        args.append(workspace)
    with closing(_connect(root, create=False)) as db:
        return db.execute(sql + " ORDER BY last_activity_ms DESC, created_ms DESC", args).fetchall()


def load_session(root: Path, row: sqlite3.Row) -> ChatSession | None:
    """Parse the archived file behind an index row."""
    src_dir = root / "raw" / row["host"] / row["source"]
    parser = StoreParser(row["source"], resolve_root(row["source"], src_dir))
    path = src_dir / row["relpath"]
    if row["source"] in BULK_PROVIDERS:
        for found, session in parser.bulk():
            if found == path and session is not None and (session.session_id or found.stem) == row["session_id"]:
                return session
        return None
    return parser.parse(path)


def query_usage_rows(
    root: Path,
    *,
    providers: Iterable[str] | None = None,
    workspace: str | None = None,
    host: str | None = None,
    session_id: str | None = None,
    since_ms: int | None = None,
    until_ms: int | None = None,
) -> list[dict[str, object]]:
    """Filtered session rows from the archive index for spend/usage aggregation.

    Works on both current and pre-usage index schemas (returning None for any
    usage columns not yet present on disk).
    """
    where, args = ["1=1"], []
    chosen = list(providers or ())
    if chosen:
        where.append(f"provider IN ({','.join('?' * len(chosen))})")
        args += chosen
    if workspace:
        where.append("instr(lower(workspace), lower(?)) > 0")
        args.append(workspace)
    if host:
        where.append("host = ?")
        args.append(host)
    if session_id:
        where.append("session_id = ?")
        args.append(session_id)
    if since_ms is not None:
        where.append("created_ms >= ?")
        args.append(since_ms)
    if until_ms is not None:
        where.append("created_ms <= ?")
        args.append(until_ms)
    clause = " AND ".join(where)
    with closing(_connect(root, create=False)) as db:
        rows = db.execute(
            f"SELECT * FROM sessions WHERE {clause} ORDER BY created_ms DESC", args
        ).fetchall()
        return [dict(r) for r in rows]


def stats(root: Path) -> dict[str, object]:
    with closing(_connect(root, create=False)) as db:
        rows = db.execute(
            "SELECT host, source, COUNT(*) AS sessions, MIN(created_ms) AS first, MAX(created_ms) AS last,"
            " SUM(turns) AS turns FROM sessions GROUP BY host, source ORDER BY host, source").fetchall()
        return {
            **index_info(root),
            "by_source": [{"host": r["host"], "source": r["source"], "sessions": r["sessions"],
                           "turns": r["turns"], "first_created": _iso(r["first"]),
                           "last_created": _iso(r["last"])} for r in rows],
        }
