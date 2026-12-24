"""`chat-exporter archive ...`: keep, index, search and read an archive of raw chat stores."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

from .actions import ActionFilter
from .archive import (
    ARCHIVE_ENV,
    DEFAULT_RETAIN_DAYS,
    INGEST_PROVIDERS,
    RETAIN_PROVIDERS,
    ArchiveConfig,
    UnitResult,
    default_host,
    ingest,
    is_archive,
    resolve_archive,
    retain,
    verify,
    writer_lock,
)
from .archive_index import build_index, stats
from .archive_sync import sync_archive
from .providers import PROVIDERS
from .query import FolderFilter, date_range
from .renderer import DETAIL_LEVELS
from .search import DEFAULT_LIMIT, DEFAULT_MAX_CHARS, read_session, search_history


def add_turn_options(parser: argparse.ArgumentParser) -> None:
    """Options that pick turns, shared by `read` and `archive read`."""
    parser.add_argument("--last-turns", type=int, metavar="N", help="Read only the last N turns")
    parser.add_argument("--start-turn", type=int, metavar="N", help="First turn to read (1-indexed)")
    parser.add_argument("--end-turn", type=int, metavar="N", help="Last turn to read (inclusive)")
    parser.add_argument("--query", default="", metavar="WORDS",
                        help="Read only the turns that contain these words")


def add_action_options(parser: argparse.ArgumentParser) -> None:
    """Options that search by what a session did, shared by `search` and `archive search`."""
    parser.add_argument("--edited-file", default="", metavar="TEXT",
                        help="Only sessions that edited a file whose path contains this")
    parser.add_argument("--command", dest="ran", default="", metavar="TEXT",
                        help="Only sessions that ran a shell command containing this")
    parser.add_argument("--command-failed", action="store_true",
                        help="Count only commands that failed (alone: any failed command)")
    parser.add_argument("--permission-refused", action="store_true",
                        help="Count only commands and tool calls that were refused permission")


def add_folder_options(parser: argparse.ArgumentParser) -> None:
    """Options that limit a search to a folder, shared by `search` and `archive search`."""
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--here", action="store_true",
                       help="Only sessions that started in the current folder or below it")
    where.add_argument("--folder", default="", metavar="PATH",
                       help="Only sessions that started in this folder or below it")
    parser.add_argument("--no-subfolders", action="store_true",
                        help="With --here or --folder, leave out the folders below")


def folder_filter(args: argparse.Namespace) -> FolderFilter:
    path = os.getcwd() if args.here else args.folder
    if path and not re.match(r"[A-Za-z]:[\\/]|\\\\", path):  # a Windows path may name another machine's folder
        path = os.path.abspath(os.path.expanduser(path))
    return FolderFilter(path, not args.no_subfolders)


def action_filter(args: argparse.Namespace) -> ActionFilter:
    return ActionFilter(args.edited_file, args.ran, args.command_failed, args.permission_refused)


def action_lines(hit: dict) -> list[str]:
    lines = []
    for action in hit.get("matched_actions") or ():
        where = f"helper {action['helper']}" if "helper" in action else f"turn {action['turn'] or '?'}"
        failed = {"error": " [failed]", "refused": " [refused]"}.get(str(action.get("state")), "")
        lines.append(f"    {where}: {action['kind']} {' '.join(str(action['text']).split())}{failed}")
    return lines


def _read_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-archive", action="store_true",
                   help="Do not use the archive; scan the live stores only")
    p.add_argument("--no-sync", action="store_true",
                   help="Read the archive as it is, without bringing it up to date first")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat-exporter archive",
        description="Keep an archive of raw chat stores per host and source, with a search index.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--archive", metavar="PATH",
                        help=f"Archive root (default: ${ARCHIVE_ENV}, else the per-user data folder; "
                             "'off' switches the archive off)")
    common.add_argument("--json", action="store_true", help="Print the result as JSON")
    host = argparse.ArgumentParser(add_help=False)
    host.add_argument("--host", help="Host name (default: $CHAT_EXPORTER_HOST or this machine's name)")
    roots = argparse.ArgumentParser(add_help=False)
    roots.add_argument("--root", action="append", default=[], metavar="NAME=PATH", dest="roots",
                       help="Read a provider's live store from PATH instead of its default; repeatable")
    roots.add_argument("--init", action="store_true",
                       help="Start a new archive if the folder is not one yet")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sync", parents=[common, host, roots],
                       help="Bring the archive up to date now: copy new and changed sessions, update the index")
    p.add_argument("--provider", action="append", choices=INGEST_PROVIDERS, default=[],
                   help="Provider to sync (repeatable; default: all file-based stores)")
    p.add_argument("--budget", type=float, default=0, metavar="SECONDS",
                   help="Stop after about this long and say what is left (default: no limit)")

    p = sub.add_parser("ingest", parents=[common, host, roots],
                       help="Copy live session files into the archive, verified, with a manifest")
    p.add_argument("--provider", action="append", choices=INGEST_PROVIDERS, default=[],
                   help="Provider to copy (repeatable; default: all file-based stores)")
    p.add_argument("--dry-run", action="store_true", help="Show what would be copied; write nothing")

    p = sub.add_parser("index", parents=[common],
                       help="Build or update the search index from the archive's raw files")
    p.add_argument("--host", action="append", default=[], help="Only this host (repeatable)")
    p.add_argument("--source", action="append", default=[], choices=PROVIDERS,
                   help="Only this source (repeatable)")
    p.add_argument("--rebuild", action="store_true", help="Discard the index and start over")
    p.add_argument("--with-tools", dest="with_tools", action="store_const", const=True, default=None,
                   help="Also index tool output (larger index; changing this rebuilds it)")
    p.add_argument("--without-tools", dest="with_tools", action="store_const", const=False)

    p = sub.add_parser("search", parents=[common], help="Search the archive (and optionally live stores)")
    p.add_argument("query", nargs="*", help="Words that must all appear; omit to list the newest sessions")
    p.add_argument("--provider", action="append", choices=PROVIDERS, default=[])
    p.add_argument("-w", "--workspace")
    p.add_argument("--host", help="Only sessions from this host")
    p.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    p.add_argument("--recent-days", type=int, metavar="N")
    p.add_argument("--since", metavar="DATE", help="Sessions created on or after this ISO date or datetime (UTC)")
    p.add_argument("--until", metavar="DATE", help="Sessions created on or before this ISO date or datetime (UTC)")
    p.add_argument("--sort", choices=("relevance", "recent"), default="relevance")
    p.add_argument("--include-tool-output", action="store_true")
    p.add_argument("--include-subagents", action="store_true",
                   help="Include sessions spawned by another agent")
    add_folder_options(p)
    add_action_options(p)
    p.add_argument("--with-live", action="store_true", help="Also scan this machine's live stores")
    _read_options(p)

    p = sub.add_parser("read", parents=[common], help="Read one archived session")
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("session_id")
    p.add_argument("--host")
    p.add_argument("-w", "--workspace")
    p.add_argument("--detail", choices=DETAIL_LEVELS, default="condensed")
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("--max-tool-output", type=int, default=2_000)
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--from-start", action="store_true", help="Keep the first turns instead of the last")
    add_turn_options(p)
    _read_options(p)

    p = sub.add_parser("retain", parents=[common, host, roots],
                       help="Move live sessions older than a cutoff into the archive (dry run unless --delete)")
    p.add_argument("--older-than-days", type=float, default=DEFAULT_RETAIN_DAYS, metavar="N",
                   help=f"Only sessions untouched for this long (default: {DEFAULT_RETAIN_DAYS})")
    p.add_argument("--provider", action="append", choices=RETAIN_PROVIDERS, default=[],
                   help="Provider to cover (repeatable; default: " + ", ".join(RETAIN_PROVIDERS) + ")")
    p.add_argument("--delete", action="store_true",
                   help="Copy, verify and index the sessions, then remove the verified live files")
    p.add_argument("--list", action="store_true", help="List every session that is or would be moved")

    sub.add_parser("stats", parents=[common], help="Show what the index holds")
    p = sub.add_parser("verify", parents=[common], help="Re-hash archived files against the manifest")
    p.add_argument("--host", action="append", default=[], help="Only this host (repeatable)")
    return parser


def _config(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ArchiveConfig:
    config = resolve_archive(args.archive)
    if config.root is None:
        parser.error(f"the archive is switched off ({ARCHIVE_ENV}=off); pass --archive PATH to use one")
    return config


def _root(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Path:
    """The archive root for a command that reads an existing archive."""
    config = _config(parser, args)
    if not config.explicit and not is_archive(config.root):
        raise ValueError(f"no archive at {config.root} yet; run `chat-exporter archive sync` to build it")
    return config.root


def _writable_root(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[Path, bool]:
    """The archive root for a command that writes, and whether it may start the archive:
    asked for with --init, or the default location."""
    config = _config(parser, args)
    return config.root, bool(args.init or not config.explicit)


def _emit(args: argparse.Namespace, data: object, text: str) -> None:
    print(json.dumps(data, indent=2, default=str) if args.json else text)


def _tally(results: list[UnitResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for file in result.files + result.shared:
            counts[file.status] = counts.get(file.status, 0) + 1
    return counts


def _problems(results: list[UnitResult]) -> list[dict[str, str]]:
    return [{"file": f.rel, "status": f.status, "detail": f.detail}
            for r in results for f in r.files + r.shared if not f.ok and not f.status.startswith("would")]


def _unit_json(result: UnitResult) -> dict[str, object]:
    unit = result.unit
    return {
        "provider": result.provider,
        "session_file": result.key,
        "ok": result.ok,
        "files": [{"live": str(path), "archived": f.status, "sha256": f.sha256, "size": f.size}
                  for (path, _), f in zip(unit.files if unit else (), result.files)],
    }


def _run_sync(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    root, init = _writable_root(parser, args)
    host = args.host or default_host()
    from .main import _parse_roots

    def say(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    result = sync_archive(
        root, host=host, roots=_parse_roots(parser, args.roots), providers=args.provider or None,
        budget=args.budget, force=True, wait=60, init=init, progress=None if args.json else say)
    if result.status in ("error", "unavailable", "busy"):
        print(f"ERROR: {result.message or result.status}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"host": host, "archive": str(root), **result.as_dict()}, indent=2))
    else:
        print(f"Archive {root}, host {host}: {result.copied} file(s) copied or updated, {result.indexed} "
              f"session file(s) indexed, {result.unchanged} unchanged, in {result.seconds:.1f}s.")
        if not result.complete:
            if result.remaining or not result.unarchived:
                print(f"  Not finished (time limit, or files in use); {result.remaining} session(s) "
                      "still to copy. Run it again to continue.")
            else:
                print(f"  {result.unarchived} session file(s) could not be archived; see below.")
        for problem in result.problems[:20]:
            print(f"  problem: {problem}")
    return 1 if result.problems else 0


def _run_ingest(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    root, init = _writable_root(parser, args)
    host = args.host or default_host()
    from .main import _parse_roots

    with writer_lock(root) if not args.dry_run else contextlib.nullcontext():
        out = ingest(root, host, args.provider or None, _parse_roots(parser, args.roots),
                     dry_run=args.dry_run, init=init)
    summary = {p: {"sessions": len(r), "files": _tally(r), "problems": _problems(r)} for p, r in out.items()}
    failed = any(v["problems"] for v in summary.values())
    if args.json:
        data = {"host": host, "dry_run": args.dry_run, "providers": summary,
                "archived": [_unit_json(u) for r in out.values() for u in r if u.ok]}
        print(json.dumps(data, indent=2))
        return 1 if failed else 0
    print(f"{'Dry run: ' if args.dry_run else ''}host {host}, archive {root}")
    for provider, info in summary.items():
        counts = ", ".join(f"{n} {status}" for status, n in sorted(info["files"].items())) or "nothing found"
        print(f"  {provider}: {info['sessions']} session(s); files: {counts}")
        for problem in info["problems"]:
            print(f"    {problem['status']}: {problem['file']} {problem['detail']}")
    return 1 if failed else 0


def _run_index(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    root = _root(parser, args)
    with writer_lock(root):
        report = build_index(root, hosts=args.host, sources=args.source, rebuild=args.rebuild,
                             with_tools=args.with_tools)
    text = (f"Indexed {report['indexed']} file(s), {report['unchanged']} unchanged, "
            f"{report['empty']} empty, {report['removed']} removed.")
    for item in report["unknown_sources"]:
        text += f"\n  skipped {item}: not a provider name"
    for item in report["errors"]:
        text += f"\n  error: {item}"
    _emit(args, report, text)
    return 1 if report["errors"] else 0


def _run_search(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    since_ms, until_ms = date_range(args.since, args.until)
    result = search_history(
        " ".join(args.query), providers=args.provider or None, workspace=args.workspace, limit=args.limit,
        include_tool_output=args.include_tool_output, recent_days=args.recent_days, sort_by=args.sort,
        host=args.host, archive=args.archive, include_archive=not args.no_archive,
        include_live=True if args.with_live else None, sync=not args.no_sync,
        since_ms=since_ms, until_ms=until_ms,
        include_subagents=args.include_subagents, actions=action_filter(args),
        folder=folder_filter(args),
    )
    lines = []
    for hit in result["results"]:
        when = (hit["created_at"] or "")[:10]
        lines.append(f"[{hit['origin']} {hit['host']} {hit['provider']}] {when}  {hit['title']}")
        lines.append(f"    {hit['session_id']}  ({hit['workspace']}, {hit['turns']} turns)")
        if hit["snippet"]:
            lines.append(f"    {hit['snippet']}")
        lines += action_lines(hit)
    lines.append(f"{result['matching_sessions']} matching of {result['searched_sessions']} session(s) searched.")
    if result["hidden_subagents"]:
        lines.append(f"{result['hidden_subagents']} subagent session(s) also match; --include-subagents lists them.")
    note = result["archive"].get("note")
    if note:
        lines.append(note)
    _emit(args, result, "\n".join(lines))
    return 0


def _run_read(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    result = read_session(
        args.provider, args.session_id, workspace=args.workspace, max_chars=args.max_chars,
        max_tool_output=args.max_tool_output, detail=args.detail, from_end=not args.from_start,
        page=args.page, host=args.host, archive=args.archive, include_archive=not args.no_archive,
        sync=not args.no_sync, last_turns=args.last_turns, start_turn=args.start_turn,
        end_turn=args.end_turn, query=args.query,
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result["content"], end="")
        if result["truncated"]:
            print(f"[page {result['page']} of {result['pages']}]", file=sys.stderr)
    return 0


def _run_retain(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    root, init = _writable_root(parser, args)
    host = args.host or default_host()
    from .main import _parse_roots

    def reindex(index_host: str, providers: list[str]) -> None:
        report = build_index(root, hosts=[index_host], sources=providers)
        if report["errors"]:
            raise RuntimeError("indexing failed, nothing was removed: " + "; ".join(report["errors"]))

    with writer_lock(root) if args.delete else contextlib.nullcontext():
        report = retain(root, host, args.provider or None, _parse_roots(parser, args.roots),
                        older_than_days=args.older_than_days, delete=args.delete, init=init,
                        reindex=reindex)
    moved = sum(1 for r in report.eligible)
    size = sum(f.size for r in report.eligible for f in r.files)
    problems = _problems(report.eligible)
    if args.json:
        print(json.dumps({
            "host": host, "older_than_days": report.cutoff_days, "delete": report.delete,
            "eligible": [_unit_json(r) for r in report.eligible], "skipped_recent": report.skipped_recent,
            "removed": [_unit_json(r) for r in report.removed],
            "kept": [{**_unit_json(r), "reason": why} for r, why in report.kept],
            "problems": problems,
        }, indent=2))
        return 1 if problems or report.kept else 0
    mode = "Retention" if report.delete else "Dry run (nothing copied or removed)"
    print(f"{mode}: sessions untouched for {report.cutoff_days:g}+ days, host {host}")
    print(f"  {moved} session(s), {size / 1_048_576:.1f} MiB eligible; "
          f"{report.skipped_recent} skipped as recent or active")
    if args.list or not report.delete:
        for result in report.eligible[:200 if not args.list else None]:
            print(f"    {result.provider}: {result.key}")
        if not args.list and moved > 200:
            print(f"    ... and {moved - 200} more (use --list)")
    if report.delete:
        print(f"  {len(report.removed)} removed from the live stores after verification; "
              f"{len(report.kept)} kept in place")
        for result, why in report.kept:
            print(f"    kept {result.provider}: {result.key} ({why})")
    else:
        print("  Re-run with --delete to copy, verify, index and then remove them.")
    return 1 if problems or report.kept else 0


def _run_stats(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    info = stats(_root(parser, args))
    lines = [f"{info['sessions']} session(s), index built {info['built_at']}, "
             f"tool output {'indexed' if info['tool_output_indexed'] else 'not indexed'}"]
    for row in info["by_source"]:
        lines.append(f"  {row['host']}/{row['source']}: {row['sessions']} sessions, {row['turns']} turns, "
                     f"{(row['first_created'] or '')[:10]} to {(row['last_created'] or '')[:10]}")
    _emit(args, info, "\n".join(lines))
    return 0


def _run_verify(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    result = verify(_root(parser, args), args.host)
    lines = [f"Checked {result['checked']} file(s): {len(result['problems'])} problem(s); "
             f"{result['unmanifested']} file(s) not in a manifest"]
    lines += [f"  {p['problem']}: {p['file']}" for p in result["problems"]]
    _emit(args, result, "\n".join(lines))
    return 1 if result["problems"] else 0


_COMMANDS = {
    "sync": _run_sync, "ingest": _run_ingest, "index": _run_index, "search": _run_search, "read": _run_read,
    "retain": _run_retain, "stats": _run_stats, "verify": _run_verify,
}


def main(argv: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _COMMANDS[args.command](parser, args)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        sys.stdout.close()
        return 0
