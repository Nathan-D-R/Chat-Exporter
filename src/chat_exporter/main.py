"""CLI entry point for multi-provider chat export."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from .archive import ARCHIVE_ENV
from .archive_cli import action_filter, action_lines, add_action_options, add_folder_options, add_turn_options, folder_filter
from .providers import PROVIDERS, DiscoveredSession, discover
from .query import date_range
from .renderer import (
    DEFAULT_MAX_TOOL_OUTPUT,
    DETAIL_LEVELS,
    render_session,
    render_session_json,
    safe_filename,
)
from .search import DEFAULT_LIMIT, DEFAULT_MAX_CHARS, read_session, search_history
from .tables import TableRows, write_parquet
from .usage import DEFAULT_USAGE_LIMIT, GROUP_BY_VALUES, analyze_usage


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat-exporter",
        description="Export local AI coding chat sessions to Markdown, JSON, or Parquet.",
        epilog="Subcommands: search, read, usage, archive (run `chat-exporter <subcommand> --help`).",
    )
    parser.add_argument("--output-dir", "-o", default="./export", metavar="PATH")
    parser.add_argument("--provider", action="append", choices=PROVIDERS, default=[],
                        help="Provider to export (repeatable; default: all)")
    parser.add_argument("--workspace", "-w", action="append", default=[], dest="workspaces")
    parser.add_argument("--session-id", metavar="ID")
    parser.add_argument("--no-tools", action="store_true",
                        help="Omit tool call details from output")
    parser.add_argument("--max-tool-output", type=int, default=DEFAULT_MAX_TOOL_OUTPUT, metavar="N",
                        help=f"Truncate each tool output to N characters, 0 for unlimited "
                             f"(default: {DEFAULT_MAX_TOOL_OUTPUT})")
    parser.add_argument("--tool-args", action="store_true",
                        help="Include the JSON arguments each tool was called with")
    parser.add_argument("--no-metrics", action="store_true",
                        help="Omit per-turn model attribution, timing and token counts")
    parser.add_argument("--no-file-edits", action="store_true",
                        help="Omit the per-turn and per-session files-changed summaries")
    parser.add_argument("--include-context", action="store_true",
                        help="List the context files attached to each turn")
    parser.add_argument("--format", choices=("md", "json", "parquet"), default="md",
                        help="Output format (default: md). json emits the full structured record;"
                             " parquet writes sessions, turns, tool_calls, events and permissions tables.")
    parser.add_argument("--include-thinking", action="store_true",
                        help="Include model thinking/reasoning blocks in output")
    parser.add_argument("--min-messages", type=int, default=1, metavar="N")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--config-root", metavar="PATH",
                        help="Override the VS Code User config directory for Copilot"
                             " (alias for --root copilot=PATH)")
    parser.add_argument("--root", action="append", default=[], metavar="NAME=PATH",
                        dest="roots",
                        help="Read a provider's sessions from PATH instead of its default"
                             f" location; repeatable. NAME is one of: {', '.join(PROVIDERS)}")
    return parser


@dataclass
class RenderOptions:
    """Everything that controls what ends up in an exported file."""
    fmt: str = "md"
    include_tools: bool = True
    include_thinking: bool = False
    include_metrics: bool = True
    include_files: bool = True
    include_context: bool = False
    include_tool_args: bool = False
    max_tool_output: int = DEFAULT_MAX_TOOL_OUTPUT

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "RenderOptions":
        return cls(
            fmt=args.format,
            include_tools=not args.no_tools,
            include_thinking=args.include_thinking,
            include_metrics=not args.no_metrics,
            include_files=not args.no_file_edits,
            include_context=args.include_context,
            include_tool_args=args.tool_args,
            max_tool_output=max(0, args.max_tool_output),
        )

    @property
    def suffix(self) -> str:
        return ".json" if self.fmt == "json" else ".md"

    def render(self, session) -> str:
        if self.fmt == "json":
            return render_session_json(
                session,
                include_thinking=self.include_thinking,
                max_tool_output=self.max_tool_output,
            )
        return render_session(
            session,
            include_tools=self.include_tools,
            include_thinking=self.include_thinking,
            include_metrics=self.include_metrics,
            include_files=self.include_files,
            include_context=self.include_context,
            include_tool_args=self.include_tool_args,
            max_tool_output=self.max_tool_output,
        )


def _parse_roots(parser: argparse.ArgumentParser, values: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for value in values:
        name, sep, raw = value.partition("=")
        name, raw = name.strip(), raw.strip()
        if not sep or not name or not raw:
            parser.error(f"--root expects NAME=PATH, got {value!r}")
        if name not in PROVIDERS:
            parser.error(f"--root: unknown provider {name!r}; choose from {', '.join(PROVIDERS)}")
        path = Path(raw).expanduser()
        if not path.is_dir():
            parser.error(f"--root: {path} is not a directory")
        roots[name] = path
    return roots


def _workspace_matches(name: str, filters: list[str]) -> bool:
    return not filters or any(value.lower() in name.lower() for value in filters)


def _filtered(items: list[DiscoveredSession], args: argparse.Namespace) -> list[DiscoveredSession]:
    result = []
    for item in items:
        if not _workspace_matches(item.workspace, args.workspaces):
            continue
        if args.session_id and item.path.stem != args.session_id and (
            not item.session or item.session.session_id != args.session_id
        ):
            continue
        result.append(item)
    return result


def _run_list(items: list[DiscoveredSession]) -> None:
    if not items:
        print("No chat sessions found for the selected providers.")
        return
    previous: tuple[str, str] | None = None
    for item in items:
        group = item.provider, item.workspace
        if group != previous:
            print(f"\n{item.provider} / {item.workspace}")
            previous = group
        if item.session:
            detail = [f"{len(item.session.user_requests)} messages"]
            models = item.session.models_used
            if models:
                detail.append("/".join(name for name, _ in models[:2]))
            if item.session.total_tool_calls:
                detail.append(f"{item.session.total_tool_calls} tool calls")
            print(f"  [{item.session.session_id}] {item.session.title!r} "
                  f"({', '.join(detail)})")
        else:
            detail = f": {item.error}" if item.error else ""
            print(f"  [{item.path.stem}] (empty/unreadable{detail})")


def _run_export(items: list[DiscoveredSession], args: argparse.Namespace) -> None:
    output_root = Path(args.output_dir)
    options = RenderOptions.from_args(args)
    if options.fmt == "parquet":
        _run_export_parquet(items, args, options, output_root)
        return
    exported = skipped = 0
    for item in items:
        session = item.session
        if session is None or len(session.user_requests) < args.min_messages:
            skipped += 1
            continue
        directory = output_root / safe_filename(session.provider) / safe_filename(session.workspace)
        stem = safe_filename(session.title)
        out_path = directory / (stem + options.suffix)
        if out_path.exists():
            out_path = directory / f"{stem}_{session.session_id[:8]}{options.suffix}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(options.render(session), encoding="utf-8")
        print(f"  Exported: {out_path.relative_to(output_root)}")
        exported += 1
    print(f"\nDone. {exported} session(s) exported, {skipped} skipped.")


def _run_export_parquet(
    items: list[DiscoveredSession],
    args: argparse.Namespace,
    options: RenderOptions,
    output_root: Path,
) -> None:
    rows = TableRows(
        include_thinking=options.include_thinking,
        include_tools=options.include_tools,
        max_tool_output=options.max_tool_output,
    )
    exported = skipped = 0
    for item in items:
        session = item.session
        if session is None or len(session.user_requests) < args.min_messages:
            skipped += 1
            continue
        rows.add_session(session)
        exported += 1
    write_parquet(rows, output_root)
    print("Wrote sessions, turns, tool_calls, events and permissions Parquet files "
          f"to {output_root}")
    print(f"  sessions: {len(rows.sessions)}, turns: {len(rows.turns)}, "
          f"tool_calls: {len(rows.tool_calls)}, events: {len(rows.events)}, "
          f"permissions: {len(rows.permissions)}")
    print(f"\nDone. {exported} session(s) exported, {skipped} skipped.")


def _fmt_usd(value: float | None) -> str:
    return "-" if value is None else f"${value:.4f}" if value < 1 else f"${value:.2f}"


def _fmt_credits(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _run_search_cmd(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="chat-exporter search",
        description="Search past local coding chats or browse recent sessions.",
    )
    parser.add_argument("query", nargs="*", help="Words that must all appear; omit to browse recent sessions")
    parser.add_argument("--provider", action="append", choices=PROVIDERS, default=[])
    parser.add_argument("-w", "--workspace")
    parser.add_argument("--host", help="Only sessions from this host")
    parser.add_argument("--recent-days", type=int, metavar="N")
    parser.add_argument("--since", metavar="DATE",
                        help="Sessions created on or after this ISO date or datetime (UTC)")
    parser.add_argument("--until", metavar="DATE",
                        help="Sessions created on or before this ISO date or datetime (UTC)")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--sort-by", "--sort", dest="sort_by",
                        choices=("relevance", "recent"), default="relevance")
    parser.add_argument("--include-tool-output", action="store_true")
    parser.add_argument("--include-subagents", action="store_true",
                        help="Include sessions spawned by another agent")
    add_folder_options(parser)
    add_action_options(parser)
    parser.add_argument("--archive", metavar="PATH",
                        help=f"Archive root (default: ${ARCHIVE_ENV}, else the per-user data folder)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Do not use the archive; scan live stores only")
    parser.add_argument("--no-sync", action="store_true",
                        help="Read the archive as it is without syncing first")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)
    since_ms, until_ms = date_range(args.since, args.until)
    result = search_history(
        " ".join(args.query),
        providers=args.provider or None,
        workspace=args.workspace,
        limit=args.limit,
        include_tool_output=args.include_tool_output,
        recent_days=args.recent_days,
        sort_by=args.sort_by,
        host=args.host,
        archive=args.archive,
        include_archive=not args.no_archive,
        sync=not args.no_sync,
        include_subagents=args.include_subagents,
        since_ms=since_ms,
        until_ms=until_ms,
        actions=action_filter(args),
        folder=folder_filter(args),
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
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
        lines.append(str(note))
    print("\n".join(lines))
    return 0


def _run_read_cmd(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="chat-exporter read",
        description="Read a bounded transcript for one chat session.",
    )
    parser.add_argument("provider", choices=PROVIDERS)
    parser.add_argument("session_id")
    parser.add_argument("-w", "--workspace")
    parser.add_argument("--detail", choices=DETAIL_LEVELS, default="condensed")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--max-tool-output", type=int, default=DEFAULT_MAX_TOOL_OUTPUT)
    parser.add_argument("--page", type=int, default=0)
    parser.add_argument("--from-start", action="store_true",
                        help="Keep the first turns instead of the last")
    add_turn_options(parser)
    parser.add_argument("--host", help="Read this host's archived copy")
    parser.add_argument("--archive", metavar="PATH",
                        help=f"Archive root (default: ${ARCHIVE_ENV}, else the per-user data folder)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Do not use the archive; scan live stores only")
    parser.add_argument("--no-sync", action="store_true",
                        help="Read the archive as it is without syncing first")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)
    result = read_session(
        args.provider,
        args.session_id,
        workspace=args.workspace,
        max_chars=args.max_chars,
        max_tool_output=args.max_tool_output,
        detail=args.detail,
        from_end=not args.from_start,
        page=args.page,
        host=args.host,
        archive=args.archive,
        include_archive=not args.no_archive,
        sync=not args.no_sync,
        last_turns=args.last_turns,
        start_turn=args.start_turn,
        end_turn=args.end_turn,
        query=args.query,
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result["content"], end="")
        if result["truncated"]:
            print(f"[page {result['page']} of {result['pages']}]", file=sys.stderr)
    return 0


def _group_label(group_by: str, row: dict) -> str:
    if group_by == "provider":
        return str(row.get("provider") or "")
    if group_by == "model":
        return str(row.get("model") or "")
    if group_by == "day":
        return str(row.get("day") or "")
    if group_by == "session":
        title = str(row.get("title") or "")[:40]
        return f"{row.get('provider')}/{row.get('session_id')} ({title})"
    if group_by == "subagent":
        if "agent_id" in row:
            name = row.get("agent_name") or row.get("agent_type") or row.get("agent_id")
            return f"{name} [{row.get('model') or 'unknown'}] ({row.get('agent_id')})"
        return f"{row.get('provider')}:{row.get('subagent')} [{row.get('model') or 'unknown'}]"
    return ""


def _run_usage_cmd(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="chat-exporter usage",
        description="Analyze API calls, token counts, AI credits, USD spend, and subagent usage.",
    )
    parser.add_argument("--provider", action="append", choices=PROVIDERS, default=[])
    parser.add_argument("-w", "--workspace")
    parser.add_argument("--host")
    parser.add_argument("--recent-days", type=int, metavar="N")
    parser.add_argument("--since", metavar="DATE", help="ISO date (YYYY-MM-DD) or datetime (UTC)")
    parser.add_argument("--until", metavar="DATE", help="ISO date (YYYY-MM-DD) or datetime (UTC)")
    parser.add_argument("--session-id", metavar="ID")
    parser.add_argument("--group-by", choices=GROUP_BY_VALUES, default="provider")
    parser.add_argument("--limit", type=int, default=DEFAULT_USAGE_LIMIT)
    parser.add_argument("--archive", metavar="PATH",
                        help=f"Archive root (default: ${ARCHIVE_ENV}, else the per-user data folder)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Do not use the archive; scan live stores only")
    parser.add_argument("--no-sync", action="store_true",
                        help="Read the archive as it is without syncing first")
    parser.add_argument("--root", action="append", default=[], metavar="NAME=PATH", dest="roots",
                        help="Read a provider's store from PATH instead of its default; repeatable")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args(argv)
    roots = _parse_roots(parser, args.roots) if args.roots else None
    result = analyze_usage(
        providers=args.provider or None,
        workspace=args.workspace,
        host=args.host,
        recent_days=args.recent_days,
        since=args.since,
        until=args.until,
        session_id=args.session_id,
        group_by=args.group_by,
        limit=args.limit,
        archive=args.archive,
        include_archive=not args.no_archive,
        sync=not args.no_sync,
        roots=roots,
    )
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    totals = result["totals"]
    lines = [
        f"Totals: {totals['sessions']} session(s), {totals['calls']:,} call(s), "
        f"{totals['total_tokens']:,} tokens "
        f"(in={totals['input_tokens']:,}, out={totals['output_tokens']:,}, "
        f"cache_r={totals['cache_read_tokens']:,}, cache_w={totals['cache_write_tokens']:,}, "
        f"reas={totals['reasoning_tokens']:,}), "
        f"credits={_fmt_credits(totals['ai_credits'])}, cost={_fmt_usd(totals['cost_usd'])}",
    ]
    groups = result["groups"]
    if groups:
        lines.append(f"\nBy {result['group_by']} ({len(groups)} of {result['total_groups']}):")
        for row in groups:
            label = _group_label(result["group_by"], row)
            extra = f"runs={row['runs']} " if "runs" in row else ""
            lines.append(
                f"  {label}: {extra}calls={row['calls']:,} tokens={row['total_tokens']:,} "
                f"credits={_fmt_credits(row.get('ai_credits'))} cost={_fmt_usd(row.get('cost_usd'))}"
            )
    if result["group_by"] != "session" and result["top_sessions"]:
        lines.append("\nTop sessions:")
        for row in result["top_sessions"][:5]:
            lines.append(
                f"  [{row['provider']}] {row['session_id']} ({row['workspace']}) "
                f"cost={_fmt_usd(row.get('cost_usd'))} credits={_fmt_credits(row.get('ai_credits'))} "
                f"tokens={row['total_tokens']:,}  {row['title'][:50]}"
            )
    for note in result["notes"]:
        lines.append(f"\nNote: {note}")
    print("\n".join(lines))
    return 0


def main() -> None:
    if len(sys.argv) > 1:
        sub = sys.argv[1]
        if sub == "archive":
            from .archive_cli import main as archive_main

            sys.exit(archive_main(sys.argv[2:]))
        if sub in ("search", "read", "usage"):
            runners = {
                "search": _run_search_cmd,
                "read": _run_read_cmd,
                "usage": _run_usage_cmd,
            }
            try:
                sys.exit(runners[sub](sys.argv[2:]))
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                sys.exit(1)
            except BrokenPipeError:
                sys.stdout.close()
                sys.exit(0)
    parser = _build_parser()
    args = parser.parse_args()
    if args.min_messages < 0:
        parser.error("--min-messages must be zero or greater")
    providers = set(args.provider or PROVIDERS)
    roots = _parse_roots(parser, args.roots)
    config_root = Path(args.config_root) if args.config_root else None
    items = _filtered(discover(providers, config_root, roots), args)
    try:
        if args.list:
            _run_list(items)
        elif not items:
            print("ERROR: No chat sessions found for the selected providers.", file=sys.stderr)
            sys.exit(1)
        else:
            _run_export(items, args)
    except BrokenPipeError:
        sys.stdout.close()


if __name__ == "__main__":
    main()
