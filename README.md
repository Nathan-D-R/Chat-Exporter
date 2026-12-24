# Chat Exporter

Export local AI coding chat sessions to structured Markdown files, organized by
provider and workspace, to Parquet tables for analysis, and to an MCP
server that searches past chats. By default it also keeps an archive: raw copies
of your chat stores plus one search index, updated automatically, so searches
read a single index instead of rescanning every store and old chats can leave
the live stores and stay findable.

The Python distribution and command are named `chat-exporter`.

## Supported providers

| Provider | Name | Local store |
|---|---|---|
| GitHub Copilot, VS Code extension | `copilot` | VS Code `User/workspaceStorage/*/chatSessions` |
| GitHub Copilot CLI | `copilot-cli` | `~/.copilot/session-state` |
| GitHub Copilot Desktop | `copilot-desktop` | `~/.copilot/session-state`, titles from `~/.copilot/data.db` |
| AGY / Antigravity CLI | `agy` | `~/.gemini/antigravity-cli` |
| Claude Code | `claude` | `~/.claude/projects` |
| Codex | `codex` | `$CODEX_HOME/sessions` or `~/.codex/sessions` |
| OpenCode | `opencode` | `$XDG_DATA_HOME/opencode` or `~/.local/share/opencode` |

The three Copilot entries are separate products with separate stores: the VS Code
extension, the standalone CLI and the desktop app. Exporting one does not cover
the others, and all are included by default.

For the CLI and desktop app, the event log carries the conversation, tool calls,
per-call `session.usage_record` credits (`1 AI credit = 1e9 nano AIU = $0.01`, with
`model.model_call_success` fallback), and `subagent.started` attribution, while the
sqlite index alongside it carries per-turn timing and token fallback for older builds.
Claude Code parses `cost-state` snapshots and rolls up subagent transcripts (with
optional `.meta.json` metadata). AGY is decoded from its read-only SQLite/protobuf
store and enriched with per-step tokens and models from `transcript.jsonl` when
present. OpenCode support handles its legacy JSON layout, legacy SQLite tables, and
current `session_v2` / `session_message` / `session_part` tables including USD cost
and token totals. Live JSONL reads open files with shared read/write/delete access
and skip incomplete trailing lines so active clients are never blocked. Provider
formats are not stable public interchange formats, so test an export after upgrading
a client.

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
uv tool install .
```

Or run without installing:

```bash
uv run chat-exporter [OPTIONS]
```

Plain Python 3.11 or newer also works:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Parquet output needs polars, an optional extra: `uv sync --extra parquet`
(or `pip install -e ".[parquet]"`). Markdown and JSON export and the MCP
server do not need it.

## Usage

```text
chat-exporter [OPTIONS]

Options:
  -o, --output-dir PATH    Output directory (default: ./export)
  --provider NAME          Export one provider; repeatable (default: all)
  -w, --workspace NAME     Filter workspace name; repeatable
  --session-id ID          Export one exact session ID
  --format {md,json,parquet}
                           Output format (default: md); json emits the full
                           structured record; parquet writes five tables
  --no-tools               Omit tool calls and results
  --max-tool-output N      Truncate each tool output to N characters
                           (default: 2000; 0 = unlimited)
  --tool-args              Include the JSON arguments each tool was called with
  --include-thinking       Include stored reasoning blocks
  --no-metrics             Omit per-turn model attribution, timing and tokens
  --no-file-edits          Omit the files-changed summaries
  --include-context        List the context files attached to each turn
  --min-messages N         Minimum user messages (default: 1)
  --list                   List discovered sessions without exporting
  --root NAME=PATH         Read a provider's sessions from PATH instead of its
                           default location; repeatable
  --config-root PATH       Override VS Code User config root for Copilot
                           (alias for --root copilot=PATH)
```

Provider names are `copilot`, `copilot-cli`, `copilot-desktop`, `agy`, `claude`, `codex`, and `opencode`.

## Examples

```bash
# List every locally discoverable session
chat-exporter --list

# Export Claude Code and Codex only
chat-exporter --provider claude --provider codex

# Export one workspace without tool output
chat-exporter -w MyProject --no-tools -o ~/Documents/chat-export

# Full detail: reasoning, tool arguments, untruncated output
chat-exporter --include-thinking --tool-args --max-tool-output 0

# Structured JSON for further processing
chat-exporter --format json -o ~/chat-json

# Tables for analysis: sessions, turns, tool_calls, events and permissions (.parquet)
chat-exporter --format parquet --provider copilot-cli -o ~/chat-tables

# Reading copy: prose only, no tool noise or metrics
chat-exporter --no-tools --no-metrics --no-file-edits

# Export a store from somewhere other than the current home: one copied out
# of a container, restored from a backup, or belonging to another user
chat-exporter --root copilot-cli=<BACKUP_ROOT>/.copilot

# One-shot CLI subcommands (same archive-first behavior as the MCP server,
# without running a long-lived MCP process)
chat-exporter search ledger rounding --provider claude --recent-days 14
chat-exporter search '"release notes" draft' --since 2026-01-01 --until 2026-01-31
chat-exporter search --here rounding
chat-exporter search --edited-file src/parser.py
chat-exporter search --command "git push" --command-failed
chat-exporter read claude <SESSION_ID> --detail summary
chat-exporter read claude <SESSION_ID> --detail standard --max-chars 12000
chat-exporter usage --recent-days 30 --group-by provider
chat-exporter usage --provider copilot-cli --group-by subagent --json
```

### One-shot CLI subcommands

In addition to exporting files and managing the archive, `chat-exporter` provides
three read-only CLI subcommands that wrap the same search, read, and usage
analysis logic as the MCP server:

- `chat-exporter search [QUERY]`: search past chats or browse recent sessions (`--provider`, `-w/--workspace`, `--here`, `--folder`, `--no-subfolders`, `--host`, `--recent-days`, `--since`, `--until`, `--limit`, `--sort-by relevance|recent`, `--edited-file`, `--command`, `--command-failed`, `--permission-refused`, `--include-tool-output`, `--include-subagents`, `--no-archive`, `--json`).
- `chat-exporter read <PROVIDER> <SESSION_ID>`: print a bounded transcript (`--detail summary|outline|condensed|standard|full`, `--last-turns`, `--start-turn`, `--end-turn`, `--query`, `--max-chars`, `--page`, `--from-start`, `--host`, `--no-archive`, `--json`).
- `chat-exporter usage`: summarize API calls, tokens, AI credits, USD spend, and subagent usage (`--provider`, `-w/--workspace`, `--host`, `--recent-days`, `--since`, `--until`, `--session-id`, `--group-by session|model|provider|subagent|day`, `--limit`, `--root NAME=PATH`, `--no-archive`, `--json`).

## Output

```text
export/
  claude/
    MyProject/
      Session title.md
  codex/
    MyProject/
      Another session.md
```

Each Markdown file opens with a session header: provider, workspace, session
ID, creation date, turn count, wall-clock span, every model used with a
per-model turn count, a tool-call histogram, total generation time, token
totals, the git branch, and the client version.

Every turn is a User/Assistant pair whose assistant line carries its own
attribution: the model that answered that turn, how long it took, time to
first token, and its token counts - output, and where the provider records
them, input, cached, and reasoning tokens. Models are recorded per request, so
a session where you switched models mid-conversation reports each turn
accurately instead of assuming one model throughout. A turn that ended for an
unusual reason, such as hitting a length limit, says so.

Tool invocations render as collapsed `<details>` blocks unless `--no-tools`,
carrying the command, working directory, exit code and duration for terminal
calls, captured output truncated at `--max-tool-output`, and argument JSON
with `--tool-args`. Todo lists render as checklists, and subagent calls show
their own model, prompt and result.

Turn outcomes such as cancellations, rate limits, network errors, and
length-limit truncations are called out rather than silently producing a
short answer. Files changed are summarized per turn and per session unless
`--no-file-edits`; `--include-context` additionally lists the files attached
to each turn.

Depth varies by provider, since each stores a different amount. Copilot,
Claude Code, Codex, and OpenCode all record tool output, per-turn timing, and
token usage; shell exit codes come from Copilot, Codex, OpenCode, and failed
commands in Claude Code. Claude Code contributes its subagent transcripts, joined back onto the call
that launched them. AGY stores the least, since its transcripts are decoded
from an undocumented protobuf. Fields a format does not preserve are simply
omitted.

`--format json` writes the complete parsed record for feeding into other
tooling: every field above, plus tool call IDs, canonical tool names,
per-call error flags, and raw timing values.

Exporting opens source stores read-only and writes only beneath the selected
output directory, and it reads the live stores directly, not the archive. The
archive is written by searches and reads (automatic sync) and by the `archive`
commands (`sync`, `ingest`, `index`, and `retain --delete`, which also copies into
it), and only `retain --delete` removes anything from a live store.

## Parquet output

`--format parquet` writes five files directly into the output directory,
covering every exported session; there are no provider folders or per-session
files:

| File | One row is |
|---|---|
| `sessions.parquet` | a session: identity, workspace, models used, turn and tool-call counts, first and last turn times, cumulative token totals (`input_tokens`, `completion_tokens`, `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`), `api_calls`, `ai_credits`, `cost_usd`, `n_subagents`, and `usage_json` (per-model and per-subagent breakdown) |
| `turns.parquet` | a user request and its response: text, model, mode, timing, token counts, `ai_credits`, `cost_usd`, errors, context and edited files |
| `tool_calls.parquet` | a tool call within a turn, ordered by `turn_index` and `call_index`; `part_index` places it among the turn's response parts. For GitHub Copilot CLI and desktop sessions, a failed call also fills `error_code`, `error_message`, `failure_category` and `failure_stage`, and every completed call records `context_tokens` and `context_limit` (the context size when it ran) |
| `events.parquet` | a line of a session's `events.jsonl` (GitHub Copilot CLI and desktop only): event type and time, ids, the sorted keys of `data`, and `data` as JSON cut to 4,000 characters (`data_chars` keeps the full length). `scalars_json` is never cut: the top-level `data` entries that are a bool, a number or a string of at most 300 characters. `nested_json` holds the scalar leaves of `data.result`, `data.error` and `data.assistedApprovalAssessment` |
| `permissions.parquet` | a `permission.requested` event joined to its `permission.completed` event by `requestId`: kind, command, path or URL, tool, the decision (`result_kind`, `decision_source`) and `wait_ms`, plus the request's `agent_mode`, `permission_mode`, `recovery_episode_id` and `assisted_assessment_json` (cut to 1,000 characters), `approved` and `outcome` (`approved`, `approved_saved`, `denied_by_user`, `denied_unattended`, `cancelled`, `pending` or `other`); the completion columns are empty and `outcome` is `pending` for a request that was never decided |

Tables join on `session_id` and, for tool calls, `turn_index`; events and
permissions also carry `tool_call_id`, which matches `tool_calls.call_id`. Timestamps are
UTC. Token and timing columns are null where the provider does not record them.
`--provider`, `-w`, `--session-id`, `--min-messages` and `--root` filter as
usual. `--max-tool-output` truncates `tool_calls.output` (`output_chars` keeps
the original length). `--include-thinking` fills `turns.thinking_text`.
`arguments` is always written, regardless of `--tool-args`. `--no-tools` leaves
`tool_calls.parquet` empty but keeps the tool counts in the other tables. A blank
or unparsable `events.jsonl` line is skipped and counted in a log warning.
`--no-metrics`, `--no-file-edits` and `--include-context` do not apply. Read the
files with any Parquet reader, for example `polars.read_parquet`.

## Chat-history MCP server

`chat-exporter-mcp` runs a `chat-history` MCP server over stdio. It never changes your
chat stores; the only thing it writes is the archive. Register it with any MCP client,
for example:

```bash
uv run --directory <CHECKOUT> --frozen chat-exporter-mcp
# or, equivalently, from the checkout root:
uv run python mcp_server.py
```

Searches read the [archive](#archive) (on by default, brought up to date before
each search or read), so an export is not required before searching. The `search_chat_history` tool returns ranked snippets and
session IDs; pass a result to `read_chat_session` for a bounded transcript.
`read_chat_session` takes a `detail` level:

- `summary`: a one-page account of the whole session: the first request, how it
  ended, files edited with edit tools, failed commands with their exit code and last
  line of output, refused permissions, helper agents with their models and tokens, and cost. It covers what
  Claude Code's helper agents did in their own transcripts too. Where an app does not
  record something it says so. A file changed by a shell command is not in the list.
- `outline`: one line per turn with its number, time, the start of the prompt
  and of the final reply, and how many assistant updates, tool calls and
  subagents it had. A
  50-turn session fits in one call, so use it to find the turn you want.
- `condensed` (default): user prompts, assistant prose, and one line per
  subagent or background-task result (status plus the first 200 characters of
  the result; `started` means launched in the background). Each assistant update
  begins with its time where the app records one. No tool calls, tool output, or metrics.
- `standard`: condensed plus one line per tool call with its name, a short
  argument preview, and ok or error.
- `full`: tool calls with output and long background-task results (both bounded by
  `max_tool_output`), metrics, and file lists.

The older `condensed` flag still works when `detail` is not given: true means
`condensed`, false means `full`. In condensed and standard output, an assistant
paragraph (40 characters or more) that already appeared earlier in the session
shows as `[repeated from turn N]`. Each turn's assistant prose is bounded by
`max_assistant_chars` (2,000 by default). The turn's final reply gets that space
first; earlier messages share what is left, and a line says how many were omitted.
A reply that does not fit is cut at a paragraph, line or sentence, with the number of
characters left out, and `shortened_turns` lists the turns on the page where that
happened. Read those with a larger `max_assistant_chars`, or 0 for no limit.

Text a client injects into prompts is not shown as if someone had typed it: below
`full`, an instructions or environment block becomes `[instructions preamble
omitted]`. `full` keeps the raw text. Derived session titles skip these blocks,
pasted-text markers and client commands such as `/clear`.

To read part of a session, pass `last_turns`, or `start_turn` and `end_turn`
(1-indexed, inclusive). `query` keeps only the turns that contain all its words
(or any of them, when no turn has them all) and can be combined with a range. It
looks at prompts, replies and subagent results, plus tool calls at `standard` and
tool output at `full`. Turns keep their original numbers, `selected_turns` lists
them, and paging applies to the chosen turns.

A transcript longer than `max_chars` (20,000 by default, 50,000 at most) is
cut between turns. By default (`from_end=true`) the session header and the
last turns are kept, which is the part needed to pick up where a session
stopped; `page=1` returns the part before that, `page=2` the part before it,
and so on. With `from_end=false` the first turns are kept and `page` moves
forward. A single turn longer than a page is split at line boundaries across
pages, each part marked, so `page` reaches all of it. Turn numbers are the same
at every detail level (a background-task notification joins the turn before it). The result reports `truncated`, `page` and `pages`. Each
`search_chat_history` result carries `last_activity_at`, `turns` and `is_subagent`, and
`is_current_session` on the Claude Code chat the server was started from.

All folders are searched by default. `folder` (an absolute path) keeps only sessions that
started in that folder or below it, and `include_subfolders=false` leaves out the ones
below. On the command line, `--here` means the current folder and `--folder PATH` any
other. What counts is the folder a session started in: one started at a workspace root
does not match a project below it, even if it worked there. `agy` records no folder, so
its sessions never match. Each result has the `folder` it started in.

To find sessions by what they did, pass `edited_file` (part of the path of a file
the session edited) or `command` (part of a shell command it ran), alone or with a query.
`command_failed` counts only commands that failed, and `permission_refused` only
commands and tool calls that were refused permission (known for Claude Code, Codex,
Copilot CLI and Copilot Desktop). Case, slash direction and spacing
are ignored. Each result then has `matched_actions`: up to five matches with the turn
to read, and for a failure the exit code and last line of output. Work that Claude Code
helper agents did is included under the helper's name. `edited_file` knows only edits
made with edit tools, and none for `agy`. For a file changed by a shell command, search
for its name with `command`.

Passwords and keys in commands are masked as `[masked]` before they are indexed or
shown here. That covers common option and variable names and well-known key formats, and it
is best effort. The raw chats, their archived copies and what `read_chat_session` shows
of a transcript are not masked.

Sessions that another agent spawned (marked as such by Codex or OpenCode, or
recognized by their opening prompt) are left out of searches, so that they do not
crowd out the ones a person started. `hidden_subagents` counts the matches that
were left out, and `include_subagents=true` includes them.

Both tools read the archive first; see [Archive](#archive) for how it is kept
current. Each search result carries `host` and `origin` (`live` or `archive`),
and the response has an `archive` entry with its `status`:

| `status` | Meaning |
|---|---|
| `ok` | The archive was searched. |
| `disabled` | It is switched off; only the live stores were scanned. |
| `unavailable` | The configured folder is missing, empty, not readable, or not an archive; the response says which. It was not written to, and the live stores were scanned. |
| `no_index` | Raw files but no index yet. Live stores were scanned. |
| `error` | The index could not be read. Live stores were scanned. |

The `archive` entry also has a `sync` entry (what the pre-search sync did) and,
whenever results are not from the archive alone, a `note` saying why. Live
stores are scanned in addition to the archive while it is incomplete (a first
build that has not finished, a failed sync), and always for `agy` and `opencode`,
which the archive cannot copy. A chat its app rewrote instead of appending to is read
from the live store on its own, without scanning the rest. Optional `host` restricts a search or a read to
one machine (its live stores count as the local host), and `include_archive=false`
leaves the archive out and scans the live stores only.
A relevance search that covers both alternates between live and archive hits,
because their scores are not comparable; `sort_by="recent"` merges them by date.
`read_chat_session` reads the archive first, then the live stores (the result's
`origin` and `host` say which); an archived copy of a session that is also
still live is not listed twice.

The server searches all supported providers by default. Restrict a search with
provider names (`copilot`, `copilot-cli`, `copilot-desktop`, `claude`, `codex`,
`agy`, or `opencode`) or a workspace substring. Every word of a query must appear, in
any order. Words in double quotes must appear whole, side by side and in that order;
punctuation and spacing between them are ignored, so `"release notes"` also finds
`release_notes`. Use `recent_days` to restrict results to sessions created in the last N
days, or `since` / `until` (ISO date or datetime, UTC, inclusive) for a range of creation dates. Omit the query to browse the most recent
sessions, with `limit` controlling how many are returned; use `sort_by="recent"`
to order a matching query by recency instead of relevance.

`analyze_chat_usage` summarizes API calls, token counts (input, output, cache read,
cache write, reasoning), AI credits, USD spend, and subagent usage across live and
archived sessions. It supports `providers`, `workspace`, `host`, `recent_days`,
`since` / `until` (ISO date or datetime, UTC), `session_id`, `include_archive`,
`limit`, and `group_by` (`provider`, `model`, `session`, `subagent`, or `day`).
It returns overall `totals`, bounded `groups`, `top_sessions`, archive status, and
explicit `notes` when a provider reports tokens only (leaving `cost_usd` null
rather than fabricating dollar amounts) or when the archive is unavailable. The
archive index caches lightweight usage summaries per session and migrates older
indexes automatically on rebuild or update. The tools do not modify the chat stores.

## Archive

The archive is on by default. It is a folder holding raw copies of your chat
stores, a manifest of checksums, and a search index:

```text
<archive>/
  archive.json                    format marker
  raw/<host>/<source>/...         raw files, laid out like the provider's own store
  manifest/<host>/<source>.json   sha256, size and mtime of every file copied in
  index-v<N>.sqlite               derived search index; rebuildable from raw/
  sync-v<N>-<host>.json, sync.lock  per-host sync state and the writer lock
```

`<source>` is a provider name, and its folder mirrors that provider's store root
(`claude/<project>/<id>.jsonl`, `codex/2026/01/02/rollout-....jsonl`, ...), so it
can also be given to `--root NAME=PATH`. A source folder holding a whole copied
home folder (`claude/.claude/projects/...`) is read too. Stores staged by hand
are indexed like ingested ones.

### Where it lives, and how to move or switch it off

| Setting | Effect |
|---|---|
| (nothing) | `$XDG_DATA_HOME/chat-exporter/archive`, else `~/.local/share/chat-exporter/archive`. On macOS `~/Library/Application Support/chat-exporter/archive`; on Windows `%LOCALAPPDATA%\chat-exporter\archive`. Created on first use. |
| `CHAT_EXPORTER_ARCHIVE=<path>` or `--archive <path>` | Use that folder instead (the flag wins). The MCP server reads the variable from its environment. |
| `CHAT_EXPORTER_ARCHIVE=off` or `--no-archive` | No archive: searches and reads scan the live stores, as before. (`off`, `none`, `no`, `false`, `0` and `disabled` all work; `--no-archive` is on `archive search` and `archive read`.) |
| `CHAT_EXPORTER_HOST` | This machine's host name inside the archive (default: the machine's hostname). |
| `CHAT_EXPORTER_SYNC_COOLDOWN` | Seconds between automatic syncs (default 60; 0 syncs on every call). |
| `CHAT_EXPORTER_SYNC_BUDGET` | Seconds an automatic sync may take before it stops and carries on next time (default 5; 0 for no limit). |

To move the archive, move the folder and point `CHAT_EXPORTER_ARCHIVE` at its
new place. Only the default location is ever created on demand. A folder you
configure that is not an archive (no `archive.json`, `raw/` or index),
such as the empty mount point of a volume that is not mounted, is never written
to: searches fall back to the live stores with status `unavailable`, and the
write commands refuse it unless you pass `--init` to start a new archive there.

**Privacy.** The archive holds a second copy of everything in your chat stores,
including pasted secrets, file contents and tool output, and it keeps sessions
after a client deletes them. If that matters, put it on an encrypted volume
(set `CHAT_EXPORTER_ARCHIVE`) or switch it off. Keep the folder private to your account.

### Automatic sync

Before a search or read (the MCP tools and `archive search` / `archive read`),
the archive is brought up to date:

- New and grown sessions are copied in and indexed; unchanged ones are found by
  size and modification time and are neither hashed, copied nor parsed again.
- A sync that finished less than the cooldown ago (60 seconds) is not repeated, so
  a burst of calls syncs once. Inside that window a search reads the live sessions
  whose files changed since the last sync and uses them in place of their archived
  copies (`newer_live_sessions` in the `archive` entry counts them), so recent
  sessions are found without any extra option.
- One process syncs at a time (a lock file in the archive). A call that finds it
  taken reads the archive as it stands, and the manual write commands wait for it.
- A sync stops after the time budget (5 seconds), newest sessions first, so the
  first run on a large history does not hold a search up. Until the archive is
  complete, results also scan the live stores and say so; each call carries on from
  where the last stopped. Run `chat-exporter archive sync` once to build it in one go,
  with progress on stderr.
- A session transcript the archive cannot hold (unreadable, or rewritten by its
  client instead of appended to, so replacing the archived copy would lose text) is
  reported, and while one exists the live stores are scanned too; `archive sync`
  lists them. A rewritten companion file (a saved tool result, say) is reported but
  does not make the archive incomplete, and is not hashed again until it changes.
- The archive keeps what it has copied. A session deleted from a client stays
  archived. If a sync fails (disk full, permissions), reads fall back to the live
  stores, the response says why, and the failure is not retried until the cooldown
  has passed.

For scale: on a synthetic set of 2,000 sessions of 60 turns (350 MB), the first sync
took about 5.5 seconds, a sync with nothing changed 0.1 seconds, and one with ten
changed sessions 0.2 seconds. A search inside the cooldown lists the live stores to
look for newer files, and parses only those. Real histories differ in size, which is what the budget is for.

### Commands

```bash
# Build or update the archive now (also what an automatic sync does). --budget SECONDS
# limits the run; --root NAME=PATH reads a store from elsewhere; --init starts a
# new archive at a configured folder.
chat-exporter archive sync

# Search; all words must appear, a word matches as a prefix, a quoted phrase exactly. --with-live also
# scans the live stores; --no-sync reads the archive as it is; --no-archive
# scans the live stores only.
chat-exporter archive search ledger rounding --provider codex --since 2026-01-01
chat-exporter archive search --json "release notes"

# Read one session (same detail and paging options as the MCP tool)
chat-exporter archive read claude <SESSION_ID> --detail standard

chat-exporter archive stats
chat-exporter archive verify          # re-hash raw files against the manifest

# The steps sync runs, one at a time: copy live files in (verified by checksum,
# never deletes; --dry-run lists what would copy), then build or update the index
# (--rebuild starts over; --with-tools also indexes tool output, which makes the
# index much larger)
chat-exporter archive ingest [--dry-run] [--init]
chat-exporter archive index [--rebuild] [--with-tools]
```

When an update changes what the index stores, the next syncs build a new index from
`raw/` beside the old one, and searches use the old one until the new one is complete. So
an interrupted build loses nothing, and two versions of the tool can share an archive.
Old index files (`index.sqlite`, or `index-v<N>.sqlite` with a lower number) are not
removed. Delete them once nothing uses the older version.

Every `archive` command takes `--archive PATH` to use another folder.

`sync` and `ingest` copy the file-based stores (`claude`, `codex`, `copilot`,
`copilot-cli`, `copilot-desktop`) from their default locations or `--root`. A
session's companion files travel with it (a Claude session's folder of subagent
transcripts and saved tool results; a Copilot CLI session's folder). If an
archived copy differs from the live file, the live file replaces it only when it
still begins with every archived byte (the log grew); otherwise it is reported as
a conflict and the archive is left alone. `--json` lists every live file now safely archived. The
database-backed stores (`agy`, `opencode`) are not copied; place a copy under
`raw/<host>/<source>/` and `archive index` reads it. Until then, searches scan them
live.

### Retention

`retain` moves old sessions out of the live stores. It is manual (nothing runs it
on a timer), and a dry run unless `--delete` is given. It works on the default
archive like any other:

```bash
chat-exporter archive retain                    # what would move
chat-exporter archive retain --older-than-days 30 --list
chat-exporter archive retain --delete           # do it
```

It covers `claude`, `codex` and `copilot` (the VS Code extension), and only
sessions whose newest file is older than `--older-than-days` (default 14) and
more than an hour old, so a recently modified or active session is skipped. With
`--delete`, each eligible session is copied and checksum-verified, the index is
updated (a failure stops before anything is removed), and then a live file is
removed only if it still has the size, modification time and sha256 it had when
it was copied and matches the archived copy. Anything that fails a check is kept
and reported; the exit status is non-zero if any session was kept or any error
occurred. Resuming a removed session in its client no longer works.

## Copilot editor support

Copilot workspace discovery supports VS Code, VS Code Insiders, Cursor, and
VSCodium on Linux, macOS, and Windows. Use `--config-root` for a non-standard
VS Code installation.

## Development

```bash
uv sync
uv run pytest
```
