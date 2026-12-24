from __future__ import annotations

from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from chat_exporter.actions import ActionFilter
from chat_exporter.query import FolderFilter, date_range
from chat_exporter.search import (
    DEFAULT_LIMIT,
    DEFAULT_MAX_CHARS,
    MAX_CHARS,
    read_session,
    search_history,
)
from chat_exporter.usage import DEFAULT_USAGE_LIMIT, analyze_usage

mcp = FastMCP(
    "chat-history",
    instructions=(
        "Search the local history of AI coding chats captured by Copilot Chat, "
        "Copilot CLI, Claude Code, Codex, AGY, and OpenCode. Use search_chat_history "
        "first with distinctive words from the user's question (or edited_file and "
        "command to find sessions by what they did), then use "
        "read_chat_session to inspect a matching transcript, or use "
        "analyze_chat_usage to summarize token counts, AI credits, USD spend, "
        "and subagent usage across sessions. The tools never change the chat stores. "
        "They run against a local archive of the chat stores, which is kept up to date "
        "automatically, and sessions written since its last update are read from the "
        "live stores, so results are current with the default arguments. Every result says its "
        "host and origin (\"live\" or \"archive\"), and the response's \"archive\" "
        "entry says what happened to the archive: status ok, disabled, unavailable, "
        "no_index or error, with a note when the live stores were scanned instead. If "
        "it reports a problem, say so rather than treating a miss as proof that nothing was "
        "ever discussed. "
        "Results are bounded. Sessions that another agent spawned are left out of "
        "searches (hidden_subagents counts the matches among them); pass "
        "include_subagents=True to see them. "
        "read_chat_session returns a condensed view by default (user prompts, "
        "assistant prose, one line per subagent or background-task result); "
        "detail=\"standard\" adds one line per tool call and detail=\"full\" "
        "adds tool output and metrics. To learn what a session did and how it ended, "
        "use detail=\"summary\". For a long session, start with "
        "detail=\"outline\" (one line per turn) or pass query to get only the turns "
        "that mention something, then read those turns with start_turn and end_turn; "
        "last_turns=N reads the last N. Long transcripts keep the LAST turns "
        "(from_end=True); read earlier parts with page=1, 2, ... To pick up an "
        "old session, search, then read it with the defaults. "
        "Filter by providers or workspace when the query is broad. To browse "
        "recent chats, omit the query and set limit; use recent_days, or since and "
        "until, to bound the age. Do not treat an empty result as proof that no older conversation "
        "exists because a client may store history in an unavailable or custom "
        "location."
    ),
)


@mcp.tool()
def search_chat_history(
    query: str = "",
    providers: list[str] | None = None,
    workspace: str | None = None,
    limit: int = DEFAULT_LIMIT,
    include_tool_output: bool = False,
    recent_days: int | None = None,
    sort_by: Literal["relevance", "recent"] = "relevance",
    host: str | None = None,
    include_archive: bool = True,
    include_subagents: bool = False,
    since: str | None = None,
    until: str | None = None,
    edited_file: str | None = None,
    command: str | None = None,
    command_failed: bool = False,
    permission_refused: bool = False,
    folder: str | None = None,
    include_subfolders: bool = True,
) -> dict[str, Any]:
    """Search past local coding chats or browse recent sessions.

    Every word of the query must appear. Put double quotes around words that must
    appear together, whole and in that order: "release notes" draft.
    Provider names are copilot, copilot-cli, copilot-desktop, agy, claude,
    codex, and opencode.
    Omit providers to search all supported stores. Set include_tool_output=True
    when command results are part of the question; it is false by default so a
    search does not match its own MCP request or other tool-call noise.
    Set recent_days to search only sessions created in the last N days, or since
    and/or until (ISO date or datetime, UTC, inclusive) for a range of creation
    dates. Omit
    query to browse the most recent sessions; limit controls how many are
    returned. Set sort_by="recent" to order matching results by recency instead
    of relevance.

    All folders are searched by default. To search only one project, set folder to
    its absolute path (your own working folder for "here"); this server cannot see
    which folder you are in. It keeps sessions that started in that folder or below
    it, or in that folder alone with include_subfolders=False. A session started
    higher up, at a workspace root say, does not match even if it worked there, so
    search without folder when that finds nothing. agy records no folder.
    workspace is looser: part of the name of the folder a session started in.

    To search by what a session did, set edited_file (part of the path of a file it
    edited) and/or command (part of a shell command it ran). command_failed=True
    counts only commands that failed; permission_refused=True counts only commands
    and tool calls that were refused permission; both work without command. These
    combine with a query and the other filters. Each result then lists
    matched_actions with the turn to read. Work by Claude Code helper agents is
    included, with a helper name in place of the turn. edited_file knows edits made
    with edit tools only: a file changed by a shell command is found by searching
    for its name as command. Refusals are known for Claude Code, Codex, Copilot
    CLI and Copilot Desktop. Recognizable passwords and keys show as [masked].

    Sessions spawned by another agent (is_subagent in a result) are left out by
    default so they do not crowd out the ones a person started;
    hidden_subagents says how many matches that dropped. Set
    include_subagents=True to include them.

    The archive (on by default, synced automatically at most once a minute) is
    searched, and the live stores only when the archive is off, unavailable,
    failed or still being built, or for stores it cannot hold (agy, opencode).
    Live sessions that are new or have changed since the last sync are read as
    well and replace their archived copies, so recent chats need no special
    arguments.
    is_current_session marks the Claude Code chat this server was started from,
    which is usually the one asking. Other apps do not say which chat that is.
    Every result carries host and origin ("live" or "archive"); the response's
    "archive" entry reports status (ok, disabled, unavailable, no_index or
    error) and a note when it fell back. Set host to one machine's name to
    restrict results to it, or include_archive=False to leave the archive out
    altogether. Relevance results
    alternate between live and archive hits when both are searched.
    """
    since_ms, until_ms = date_range(since, until)
    return search_history(
        query,
        providers=providers,
        workspace=workspace,
        limit=limit,
        include_tool_output=include_tool_output,
        recent_days=recent_days,
        sort_by=sort_by,
        host=host,
        include_archive=include_archive,
        include_subagents=include_subagents,
        since_ms=since_ms,
        until_ms=until_ms,
        actions=ActionFilter(edited_file or "", command or "", command_failed, permission_refused),
        folder=FolderFilter(folder or "", include_subfolders),
    )


@mcp.tool()
def read_chat_session(
    provider: str,
    session_id: str,
    workspace: str | None = None,
    include_tools: bool = True,
    max_tool_output: int = 2_000,
    max_chars: int = DEFAULT_MAX_CHARS,
    condensed: bool | None = None,
    max_assistant_chars: int = 2_000,
    detail: Literal["summary", "outline", "condensed", "standard", "full"] | None = None,
    from_end: bool = True,
    page: int = 0,
    host: str | None = None,
    include_archive: bool = True,
    last_turns: int | None = None,
    start_turn: int | None = None,
    end_turn: int | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Read one matching chat transcript after search_chat_history identifies it.

    Looks in the archive first, then in the live stores (pass the host from the
    search result to go straight to that machine's archived copy). The result's
    origin and host say where it came from. Set include_archive=False to read
    the live stores only.

    detail picks how much to show. "summary": a one-page account of the whole
    session: what was asked, how it ended, files edited, failed commands,
    helper agents with their models, and cost. It says so where the app did not
    record something, and it takes no turn range, query or page. "outline": one line per turn with its number,
    time, the start of the prompt and of the final reply, and counts of assistant
    updates, tools and subagents; use it to find the turn you want. "condensed" (default): user prompts and
    assistant prose plus one line per subagent or background-task result.
    "standard": adds one line per tool call (name, short argument preview,
    ok or error). "full": tool calls with output (bounded by max_tool_output),
    metrics, file lists, and long background-task results, which the other levels
    cut to one line (same bound). Assistant paragraphs repeated from earlier in the
    session show as "[repeated from turn N]" in condensed and standard. Each
    assistant update there starts with its time, where the app recorded one. A
    subagent marked started was launched in the background; its result comes as a
    background task line.

    Condensed and standard fit each turn's replies into max_assistant_chars, and
    say how many characters were left out where. shortened_turns lists the turns
    on this page where that happened: read those with start_turn/end_turn and a
    larger max_assistant_chars (0 for no limit).

    The older condensed flag still works when detail is not given:
    condensed=True means "condensed", condensed=False means "full".
    include_tools applies to "full" only.

    To read part of a session, pass last_turns=N, or start_turn and/or end_turn
    (1-indexed, inclusive). query keeps only the turns that contain all its
    words (any of them, if no turn has them all) and can be combined with a
    range. It looks at prompts, replies and subagent results, plus tool calls
    with detail="standard" and tool output with detail="full". Turns keep their
    original numbers; selected_turns lists them and total_turns counts the
    whole session.

    When the transcript is longer than max_chars it is cut between turns.
    from_end=True (default) keeps the session header and the last turns, which
    is what picking up a session needs; page=1 returns the part before that,
    page=2 the part before it, and so on. from_end=False keeps the first turns
    and pages forward. A single turn longer than a page is split across pages
    at line boundaries, so page= reaches all of it. The result includes
    truncated, page and pages.
    """
    if max_chars > MAX_CHARS:
        max_chars = MAX_CHARS
    if max_chars <= 0:
        max_chars = DEFAULT_MAX_CHARS
    return read_session(
        provider,
        session_id,
        workspace=workspace,
        include_tools=include_tools,
        max_tool_output=max_tool_output,
        max_chars=max_chars,
        condensed=condensed,
        max_assistant_chars=max_assistant_chars,
        detail=detail,
        from_end=from_end,
        page=page,
        host=host,
        include_archive=include_archive,
        last_turns=last_turns,
        start_turn=start_turn,
        end_turn=end_turn,
        query=query or "",
    )


@mcp.tool()
def analyze_chat_usage(
    providers: list[str] | None = None,
    workspace: str | None = None,
    host: str | None = None,
    recent_days: int | None = None,
    since: str | None = None,
    until: str | None = None,
    session_id: str | None = None,
    group_by: Literal["session", "model", "provider", "subagent", "day"] = "provider",
    limit: int = DEFAULT_USAGE_LIMIT,
    include_archive: bool = True,
) -> dict[str, Any]:
    """Summarize API calls, token counts, AI credits, USD spend, and subagent usage.

    Provider names are copilot, copilot-cli, copilot-desktop, agy, claude,
    codex, and opencode. Omit providers to cover all supported stores.
    Filter by workspace substring, host name, recent_days, ISO date/datetime
    bounds (since/until), or an exact session_id.

    group_by controls the breakdown: "provider" (default), "model", "session",
    "subagent", or "day". Returns overall totals, bounded per-group rows,
    top_sessions by spend/tokens, archive status, and notes when a provider
    reports tokens only (no dollar cost) or when the archive is unavailable.
    """
    return analyze_usage(
        providers=providers,
        workspace=workspace,
        host=host,
        recent_days=recent_days,
        since=since,
        until=until,
        session_id=session_id,
        group_by=group_by,
        limit=limit,
        include_archive=include_archive,
    )


def main() -> None:
    """Run the chat-history MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
