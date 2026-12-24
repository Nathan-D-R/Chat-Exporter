"""Discovery and parsing adapters for supported chat providers."""

from __future__ import annotations

import json
import re
import math
import operator
import os
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .actions import request_actions
from .discovery import find_workspace_storage_dirs, get_workspace_folder, get_workspace_name, list_chat_session_files
from .io_util import iter_jsonl
from .prompts import title_from_prompts
from .parser import (
    NANO_AIU_PER_CREDIT,
    USD_PER_AI_CREDIT,
    Action,
    ChatRequest,
    ChatSession,
    ModelUsage,
    ResponsePart,
    SubagentCall,
    SubagentUsage,
    ToolCall,
    UsageSummary,
    parse_session,
)

PROVIDERS = ("copilot", "copilot-cli", "copilot-desktop", "agy", "claude", "codex", "opencode")


@dataclass
class DiscoveredSession:
    provider: str
    workspace: str
    path: Path
    session: ChatSession | None
    error: str = ""


def _jsonl_records(path: Path) -> Iterable[dict[str, Any]]:
    """Read one JSON object at a time without retaining the raw transcript."""
    return iter_jsonl(path)


def _ms(value: Any) -> int:
    """Epoch milliseconds from a number of seconds or milliseconds, or an ISO
    timestamp. Zero for anything missing, unparseable, or before the epoch -
    agy writes an `0001-01-01` sentinel where it has no time to record."""
    if isinstance(value, (int, float)):
        return max(int(value if value > 10_000_000_000 else value * 1000), 0)
    if isinstance(value, str) and value:
        try:
            return max(int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000), 0)
        except ValueError:
            pass
    return 0


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n\n".join(filter(None, (_text(x) for x in content)))
    if isinstance(content, dict):
        if content.get("type") in ("text", "input_text", "output_text"):
            return str(content.get("text") or content.get("value") or "")
        return str(content.get("text") or content.get("value") or "")
    return ""


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: Any) -> int | None:
    """Ints only - bools are ints in Python and never a useful count here."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float(value: Any) -> float | None:
    """Finite float from an int or float (never bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _add_opt_float(current: float | None, delta: float | None) -> float | None:
    if delta is None:
        return current
    return delta if current is None else current + delta


def _duration(value: Any) -> int | None:
    """Milliseconds from a count that may be fractional.

    The CLI's sqlite index stores latencies as floats (1676.474934), which
    _int deliberately refuses.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(value)
    return None


def _title(requests: list[ChatRequest], fallback: str) -> str:
    """First real human prompt; else the first slash command; else the fallback."""
    return title_from_prompts([r.user_text for r in requests if not r.is_notification]) or fallback


def discover_copilot(config_root: Path | None = None) -> Iterable[DiscoveredSession]:
    for ws_dir in find_workspace_storage_dirs(config_root):
        workspace = get_workspace_name(ws_dir)
        for path in list_chat_session_files(ws_dir):
            session = parse_session(path)
            if session:
                session.workspace = workspace
                session.cwd = session.cwd or get_workspace_folder(ws_dir)
                session.source_path = str(path)
            yield DiscoveredSession("copilot", workspace, path, session)


# ---------------------------------------------------------------------------
# claude  (~/.claude/projects/**/*.jsonl)
# ---------------------------------------------------------------------------

# toolUseResult.type values that mean the call wrote to the named file.
_CLAUDE_EDIT_RESULTS = {"create", "update"}


_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$", re.MULTILINE)
# How Claude Code answers a call that was refused permission.
_CLAUDE_REFUSED = (
    "The user doesn't want to proceed with this tool use", "Permission for this ", "Permission to use ",
    "Claude requested permissions ",
)
# How a failed Bash result starts; the code is recorded nowhere else.
_CLAUDE_EXIT_RE = re.compile(r"\s*(?:Error: )?Exit code (\d+)\b")


def _claude_result_text(content: Any) -> str:
    """Text of a tool_result block: a bare string, or a list of content items."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return _text(content)
    chunks: list[str] = []
    for item in content:
        item = _dict(item)
        if item.get("type") == "image":
            chunks.append("[image]")
        else:
            chunks.append(_text(item))
    return "\n\n".join(filter(None, chunks))


def _claude_agent_result(agent_files: dict[str, Path], agent_id: str) -> str:
    """Final assistant message of a subagent's own transcript, if it is on disk."""
    path = agent_files.get(agent_id)
    if path is None:
        return ""
    result = ""
    try:
        for item in _jsonl_records(path):
            if item.get("type") != "assistant":
                continue
            text = "\n\n".join(
                _dict(part).get("text", "")
                for part in _dict(item.get("message")).get("content") or []
                if _dict(part).get("type") == "text"
            ).strip()
            if text:
                result = text
    except OSError:
        return ""
    return result


def _claude_thinking_tokens(usage: dict[str, Any]) -> int | None:
    details = _dict(usage.get("output_tokens_details"))
    val = _int(details.get("thinking_tokens"))
    if val is not None:
        return val
    return _int(usage.get("thinking_tokens"))


def _claude_subagent_usage(
    agent_path: Path,
    agent_id: str,
    fallback: dict[str, str] | None = None,
    actions: list[Action] | None = None,
) -> SubagentUsage | None:
    """Summarize API calls and tokens for one Claude Code subagent transcript.
    The files it changed and commands it ran are added to `actions`."""
    fallback = fallback or {}
    meta: dict[str, Any] = {}
    meta_path = agent_path.with_name(agent_path.stem + ".meta.json")
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(parsed, dict):
                meta = parsed
        except (OSError, ValueError):
            meta = {}

    # Deduplicate multi-block assistant responses by message.id (keep final record).
    calls_by_id: dict[str, dict[str, Any]] = {}
    anon_calls: list[dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    work = ChatRequest()  # collects the tool calls; nothing else of it is used
    tools: dict[str, ToolCall] = {}
    try:
        for item in _jsonl_records(agent_path):
            message = _dict(item.get("message"))
            if item.get("type") == "user":
                content = message.get("content")
                for block in content if isinstance(content, list) else []:
                    if _dict(block).get("type") == "tool_result":
                        _claude_tool_result(block, _dict(item.get("toolUseResult")), tools, work, {}, {})
            if item.get("type") != "assistant":
                continue
            _claude_assistant(item, work, tools, {}, {}, {}, [])
            usage = _dict(message.get("usage"))
            if not usage:
                continue
            model_name = str(message.get("model") or "")
            entry = {
                "model": model_name,
                "input_tokens": _int(usage.get("input_tokens")) or 0,
                "output_tokens": _int(usage.get("output_tokens")) or 0,
                "cache_read_tokens": _int(usage.get("cache_read_input_tokens")) or 0,
                "cache_write_tokens": _int(usage.get("cache_creation_input_tokens")) or 0,
                "reasoning_tokens": _claude_thinking_tokens(usage) or 0,
            }
            msg_id = message.get("id")
            if isinstance(msg_id, str) and msg_id:
                calls_by_id[msg_id] = entry
            else:
                anon_calls.append(entry)
    except OSError:
        return None

    all_calls = list(calls_by_id.values()) + anon_calls
    if not all_calls and not meta:
        return None
    for call in all_calls:
        if call["model"]:
            model_counts[call["model"]] += 1

    agent_type = str(meta.get("agentType") or "")
    description = str(meta.get("description") or fallback.get("description") or "")
    if actions is not None:
        actions += request_actions(work, helper=description or agent_type or agent_id)
    model = (
        model_counts.most_common(1)[0][0]
        if model_counts
        else str(meta.get("pickedEffortModel") or fallback.get("resolvedModel") or "")
    )
    return SubagentUsage(
        agent_id=agent_id,
        agent_name=agent_type or agent_id,
        agent_type=agent_type,
        description=description,
        model=model,
        calls=len(all_calls),
        input_tokens=sum(c["input_tokens"] for c in all_calls),
        output_tokens=sum(c["output_tokens"] for c in all_calls),
        cache_read_tokens=sum(c["cache_read_tokens"] for c in all_calls),
        cache_write_tokens=sum(c["cache_write_tokens"] for c in all_calls),
        reasoning_tokens=sum(c["reasoning_tokens"] for c in all_calls),
    )


def _claude_tool_result(
    block: dict[str, Any],
    extra: dict[str, Any],
    tools: dict[str, ToolCall],
    request: ChatRequest,
    agent_files: dict[str, Path],
    launched_agents: dict[str, dict[str, str]],
) -> None:
    """Fold a tool_result block, and the structured toolUseResult that rides
    along with it on the same record, back into the ToolCall it answers."""
    tool = tools.get(block.get("tool_use_id") or "")
    if tool is None:
        return
    tool.output = _claude_result_text(block.get("content"))
    tool.is_error = bool(block.get("is_error"))

    tool.is_refused = tool.is_error and tool.output.startswith(_CLAUDE_REFUSED)
    if tool.name == "NotebookEdit" and not tool.is_error and isinstance(extra.get("notebook_path"), str):
        request.edited_files.append(extra["notebook_path"])
    if tool.is_error and tool.command and (code := _CLAUDE_EXIT_RE.match(tool.output)):
        tool.exit_code = int(code.group(1))

    if extra.get("interrupted"):
        tool.is_complete = False
    if not tool.output:
        # Bash keeps its output here rather than in the result block.
        tool.output = "\n".join(
            part for part in (extra.get("stdout"), extra.get("stderr")) if isinstance(part, str)
        ).strip()
    tool.duration_ms = _int(extra.get("durationMs")) or tool.duration_ms

    file_path = extra.get("filePath")
    if isinstance(file_path, str) and (
        extra.get("type") in _CLAUDE_EDIT_RESULTS or extra.get("structuredPatch")
    ):
        request.edited_files.append(file_path)
    elif not extra and not tool.is_error and tool.name in ("Edit", "MultiEdit", "Write"):
        try:  # no structured result on this record; the call itself names the file
            named = _dict(json.loads(tool.arguments)).get("file_path")
        except ValueError:
            named = None
        if isinstance(named, str):
            request.edited_files.append(named)

    tool.is_launch = extra.get("status") == "async_launched"
    agent_id = extra.get("agentId")
    if isinstance(agent_id, str) and agent_id:
        desc = str(extra.get("description") or "") or tool.message
        resolved_model = str(extra.get("resolvedModel") or "")
        launched_agents[agent_id] = {"description": desc, "resolvedModel": resolved_model}
        tool.subagent = SubagentCall(
            # Synchronous launches record the description only on the call.
            description=desc,
            prompt=str(extra.get("prompt") or ""),
            model_name=resolved_model,
            result=_claude_agent_result(agent_files, agent_id),
        )


def _claude_assistant(
    item: dict[str, Any],
    request: ChatRequest,
    tools: dict[str, ToolCall],
    usage_seen: dict[str, int],
    thinking_seen: dict[str, int],
    main_calls: dict[str, dict[str, Any]],
    anon_calls: list[dict[str, Any]],
) -> None:
    message = _dict(item.get("message"))
    model_name = str(message.get("model") or "")
    request.model_id = model_name or request.model_id
    stop = message.get("stop_reason")
    if stop:
        request.stop_reason = str(stop)

    # A turn is many API calls, and each call is written as one record per
    # content block, every record repeating that call's usage. Counting per
    # record therefore charges a response once per block: across this corpus
    # 1,641 of 2,090 message ids repeat, inflating output tokens ~2.3x.
    #
    # So accumulate per message id, not per record. A repeated id usually
    # carries an identical count, but streaming can revise it upward, and the
    # final record holds the larger value in nearly every observed case; take
    # the last value seen for an id and correct the running total by the
    # difference. Input and cache figures are the context size of a single
    # call, so the last call of the turn is the meaningful one either way.
    usage = _dict(message.get("usage"))
    output_tokens = _int(usage.get("output_tokens"))
    thinking_tokens = _claude_thinking_tokens(usage)
    message_id = message.get("id")
    if output_tokens is not None:
        if isinstance(message_id, str):
            previous = usage_seen.get(message_id)
            usage_seen[message_id] = output_tokens
            delta = output_tokens - previous if previous is not None else output_tokens
        else:
            delta = output_tokens
        request.completion_tokens = (request.completion_tokens or 0) + delta
    if thinking_tokens is not None:
        if isinstance(message_id, str):
            prev_t = thinking_seen.get(message_id)
            thinking_seen[message_id] = thinking_tokens
            delta_t = thinking_tokens - prev_t if prev_t is not None else thinking_tokens
        else:
            delta_t = thinking_tokens
        request.reasoning_tokens = (request.reasoning_tokens or 0) + delta_t
    for attr, key in (
        ("input_tokens", "input_tokens"),
        ("cache_read_tokens", "cache_read_input_tokens"),
        ("cache_write_tokens", "cache_creation_input_tokens"),
    ):
        value = _int(usage.get(key))
        if value is not None:
            setattr(request, attr, value)

    if usage:
        call_entry = {
            "model": model_name or request.model_id,
            "input_tokens": _int(usage.get("input_tokens")) or 0,
            "output_tokens": output_tokens or 0,
            "cache_read_tokens": _int(usage.get("cache_read_input_tokens")) or 0,
            "cache_write_tokens": _int(usage.get("cache_creation_input_tokens")) or 0,
            "reasoning_tokens": thinking_tokens or 0,
        }
        if isinstance(message_id, str) and message_id:
            main_calls[message_id] = call_entry
        else:
            anon_calls.append(call_entry)

    content = message.get("content", "")
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            request.response_parts.append(ResponsePart("text", text=part))
            continue
        part = _dict(part)
        kind = part.get("type")
        if kind == "text":
            request.response_parts.append(ResponsePart("text", text=part.get("text", "")))
        elif kind == "thinking":
            request.response_parts.append(ResponsePart("thinking", text=part.get("thinking", "")))
        elif kind == "tool_use":
            arguments = _dict(part.get("input"))
            tool = ToolCall(
                call_id=part.get("id", ""),
                name=part.get("name", ""),
                arguments=json.dumps(arguments, ensure_ascii=False, indent=2),
                message=str(arguments.get("description") or ""),
                command=arguments.get("command") if isinstance(arguments.get("command"), str) else "",
            )
            tools[tool.call_id] = tool
            request.response_parts.append(ResponsePart("tool_call", tool=tool))


def _claude_build_usage(
    path: Path,
    last_cost_state: dict[str, Any] | None,
    main_calls: list[dict[str, Any]],
    agent_files: dict[str, Path],
    launched_agents: dict[str, dict[str, str]],
    actions: list[Action],
) -> UsageSummary | None:
    """Assemble Claude Code UsageSummary from cost-state, main calls, and subagents."""
    subagent_paths: dict[str, Path] = {}
    subagents_dir = path.with_suffix("") / "subagents"
    if subagents_dir.is_dir():
        for sub_path in sorted(subagents_dir.glob("agent-*.jsonl")):
            subagent_paths[sub_path.stem.removeprefix("agent-")] = sub_path
    for agent_id in launched_agents:
        if agent_id not in subagent_paths and agent_id in agent_files:
            subagent_paths[agent_id] = agent_files[agent_id]

    subagents: list[SubagentUsage] = []
    for agent_id, sub_path in subagent_paths.items():
        sub = _claude_subagent_usage(sub_path, agent_id, launched_agents.get(agent_id), actions)
        if sub is not None:
            subagents.append(sub)

    observed_calls_by_model: Counter[str] = Counter()
    for call in main_calls:
        if call["model"]:
            observed_calls_by_model[call["model"]] += 1
    for sub in subagents:
        if sub.model:
            observed_calls_by_model[sub.model] += sub.calls
    total_observed_calls = len(main_calls) + sum(sub.calls for sub in subagents)

    if last_cost_state is not None:
        raw_models = _dict(last_cost_state.get("modelUsage"))
        by_model: list[ModelUsage] = []
        for model_name, raw_entry in raw_models.items():
            entry = _dict(raw_entry)
            by_model.append(ModelUsage(
                model=str(model_name),
                calls=observed_calls_by_model.get(str(model_name), 0),
                input_tokens=_int(entry.get("inputTokens")) or 0,
                output_tokens=_int(entry.get("outputTokens")) or 0,
                cache_read_tokens=_int(entry.get("cacheReadInputTokens")) or 0,
                cache_write_tokens=_int(entry.get("cacheCreationInputTokens")) or 0,
                reasoning_tokens=_int(entry.get("thinkingTokens")) or 0,
                cost_usd=_float(entry.get("costUSD")),
            ))
        cost_usd = _float(last_cost_state.get("totalCostUSD"))
        if cost_usd is None and any(m.cost_usd is not None for m in by_model):
            cost_usd = sum(m.cost_usd or 0.0 for m in by_model)
        if by_model:
            in_tok = sum(m.input_tokens for m in by_model)
            out_tok = sum(m.output_tokens for m in by_model)
            cr_tok = sum(m.cache_read_tokens for m in by_model)
            cw_tok = sum(m.cache_write_tokens for m in by_model)
            reas_tok = sum(m.reasoning_tokens for m in by_model)
        else:
            in_tok = sum(c["input_tokens"] for c in main_calls) + sum(s.input_tokens for s in subagents)
            out_tok = sum(c["output_tokens"] for c in main_calls) + sum(s.output_tokens for s in subagents)
            cr_tok = sum(c["cache_read_tokens"] for c in main_calls) + sum(s.cache_read_tokens for s in subagents)
            cw_tok = sum(c["cache_write_tokens"] for c in main_calls) + sum(s.cache_write_tokens for s in subagents)
            reas_tok = sum(c["reasoning_tokens"] for c in main_calls) + sum(s.reasoning_tokens for s in subagents)
        return UsageSummary(
            calls=total_observed_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cr_tok,
            cache_write_tokens=cw_tok,
            reasoning_tokens=reas_tok,
            cost_usd=cost_usd,
            api_duration_ms=_int(last_cost_state.get("totalAPIDuration")),
            tool_duration_ms=_int(last_cost_state.get("totalToolDuration")),
            total_duration_ms=_int(last_cost_state.get("totalDuration")),
            has_unknown_model_cost=bool(last_cost_state.get("hasUnknownModelCost", False)),
            by_model=by_model,
            subagents=subagents,
        )

    if not main_calls and not subagents:
        return None

    models: dict[str, ModelUsage] = {}
    for call in main_calls:
        name = call["model"] or "unknown"
        entry = models.setdefault(name, ModelUsage(model=name))
        entry.calls += 1
        entry.input_tokens += call["input_tokens"]
        entry.output_tokens += call["output_tokens"]
        entry.cache_read_tokens += call["cache_read_tokens"]
        entry.cache_write_tokens += call["cache_write_tokens"]
        entry.reasoning_tokens += call["reasoning_tokens"]
    for sub in subagents:
        name = sub.model or "unknown"
        entry = models.setdefault(name, ModelUsage(model=name))
        entry.calls += sub.calls
        entry.input_tokens += sub.input_tokens
        entry.output_tokens += sub.output_tokens
        entry.cache_read_tokens += sub.cache_read_tokens
        entry.cache_write_tokens += sub.cache_write_tokens
        entry.reasoning_tokens += sub.reasoning_tokens
    by_model_list = list(models.values())
    return UsageSummary(
        calls=total_observed_calls,
        input_tokens=sum(m.input_tokens for m in by_model_list),
        output_tokens=sum(m.output_tokens for m in by_model_list),
        cache_read_tokens=sum(m.cache_read_tokens for m in by_model_list),
        cache_write_tokens=sum(m.cache_write_tokens for m in by_model_list),
        reasoning_tokens=sum(m.reasoning_tokens for m in by_model_list),
        by_model=by_model_list,
        subagents=subagents,
    )


def parse_claude(path: Path, agent_files: dict[str, Path] | None = None) -> ChatSession | None:
    """Parse one Claude Code transcript.

    `agent_files` maps an agentId to the `agent-<id>.jsonl` transcript that
    subagent wrote, so a Task/Agent call can carry its subagent's final report.
    Those files live under the project directory of the subagent's own cwd, not
    next to the transcript that launched it, so the caller builds the map.
    """
    if agent_files is None:
        agent_files = _claude_agent_files(path.parent)

    requests: list[ChatRequest] = []
    current: ChatRequest | None = None
    tools: dict[str, ToolCall] = {}
    # message id -> last output_tokens / thinking_tokens seen, so repeated records are not double counted
    usage_seen: dict[str, int] = {}
    thinking_seen: dict[str, int] = {}
    main_calls: dict[str, dict[str, Any]] = {}
    anon_calls: list[dict[str, Any]] = []
    launched_agents: dict[str, dict[str, str]] = {}
    last_cost_state: dict[str, Any] | None = None
    latest_ms = 0
    model = ""
    first: dict[str, Any] | None = None
    for item in _jsonl_records(path):
        if item.get("type") == "cost-state":
            last_cost_state = item
            continue
        if (item.get("type") not in ("user", "assistant") or item.get("isSidechain")
                or item.get("isMeta")):
            continue
        if first is None:
            first = {key: item.get(key) for key in ("cwd", "gitBranch", "version")}
        message = _dict(item.get("message"))
        role = message.get("role") or item.get("type")
        content = message.get("content", "")
        if role == "user":
            results = [
                block for block in (content if isinstance(content, list) else [])
                if _dict(block).get("type") == "tool_result"
            ]
            if results:
                # Tool results arrive as user messages but belong to the turn
                # already in flight, not to a new one.
                for block in results:
                    if current is not None:
                        _claude_tool_result(
                            block, _dict(item.get("toolUseResult")), tools, current,
                            agent_files, launched_agents,
                        )
                continue
            text = _text(content)
            if text:
                sent_ms = _ms(item.get("timestamp"))
                if item.get("isCompactSummary"):  # can carry a time from before the turn it follows
                    sent_ms = max(sent_ms, latest_ms)
                latest_ms = max(sent_ms, latest_ms)
                current = ChatRequest(
                    request_id=item.get("uuid", ""), timestamp_ms=sent_ms,
                    user_text=text,
                    is_notification=text.lstrip().startswith("<task-notification>"),
                )
                requests.append(current)
        elif role == "assistant" and current:
            model = message.get("model") or model
            known = len(current.response_parts)
            _claude_assistant(item, current, tools, usage_seen, thinking_seen, main_calls, anon_calls)
            end_ms = _ms(item.get("timestamp"))
            latest_ms = max(end_ms, latest_ms)
            for part in current.response_parts[known:]:
                part.timestamp_ms = end_ms
            if end_ms and current.timestamp_ms:
                current.total_elapsed_ms = max(end_ms - current.timestamp_ms, 0)
    if not requests:
        return None
    assert first is not None
    workspace = Path(first.get("cwd") or path.parent.name).name
    helper_actions: list[Action] = []
    usage_summary = _claude_build_usage(
        path, last_cost_state, list(main_calls.values()) + anon_calls, agent_files, launched_agents,
        helper_actions,
    )
    session = ChatSession(path.stem, _title(requests, path.stem), requests[0].timestamp_ms,
                          model, requests, "claude", workspace, str(path), usage=usage_summary,
                          helper_actions=helper_actions)
    session.cwd = str(first.get("cwd") or "")
    session.git_branch = str(first.get("gitBranch") or "")
    session.agent_version = str(first.get("version") or "")
    return session


def _claude_agent_files(root: Path) -> dict[str, Path]:
    return {path.stem.removeprefix("agent-"): path for path in root.rglob("agent-*.jsonl")}


def discover_claude(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path.home() / ".claude" / "projects"
    if not root.is_dir():
        return
    agent_files = _claude_agent_files(root)
    for path in sorted(root.rglob("*.jsonl")):
        if path.parent.name == "subagents":
            continue
        try:
            session = parse_claude(path, agent_files)
            workspace = session.workspace if session else path.parent.name
            yield DiscoveredSession("claude", workspace, path, session)
        except OSError as exc:
            yield DiscoveredSession("claude", path.parent.name, path, None, str(exc))


def _codex_usage(
    request: ChatRequest,
    info: dict[str, Any],
    by_model: dict[str, ModelUsage],
    model: str,
) -> None:
    """Apply one token_count event to the turn it was emitted during.

    `last_token_usage` covers the single model call that just finished, so the
    counts accumulate across the several calls that make up one turn.
    """
    usage = _dict(info.get("last_token_usage"))
    in_tok = _int(usage.get("input_tokens"))
    out_tok = _int(usage.get("output_tokens"))
    cr_tok = _int(usage.get("cached_input_tokens"))
    cw_tok = _int(usage.get("cache_write_input_tokens"))
    reas_tok = _int(usage.get("reasoning_output_tokens"))
    cost_val = _float(info.get("cost_usd"))
    if cost_val is None:
        cost_val = _float(usage.get("cost_usd"))

    for attr, value in (
        ("completion_tokens", out_tok),
        ("input_tokens", in_tok),
        ("cache_read_tokens", cr_tok),
        ("cache_write_tokens", cw_tok),
        ("reasoning_tokens", reas_tok),
    ):
        if value is not None:
            setattr(request, attr, (getattr(request, attr) or 0) + value)
    if cost_val is not None:
        request.cost_usd = _add_opt_float(request.cost_usd, cost_val)

    if any(v is not None for v in (in_tok, out_tok, cr_tok, cw_tok, reas_tok, cost_val)):
        model_name = model or request.model_id or "unknown"
        entry = by_model.setdefault(model_name, ModelUsage(model=model_name))
        entry.calls += 1
        entry.input_tokens += in_tok or 0
        entry.output_tokens += out_tok or 0
        entry.cache_read_tokens += cr_tok or 0
        entry.cache_write_tokens += cw_tok or 0
        entry.reasoning_tokens += reas_tok or 0
        entry.cost_usd = _add_opt_float(entry.cost_usd, cost_val)


def _codex_changed_paths(changes: Any) -> list[str]:
    """Paths from a FileChange item, which may key them or list them.

    The thread-item schema carries `changes` either as a path-keyed object or
    as a list of {path, kind} entries; reading only the first shape made the
    feature a silent no-op against the second.
    """
    if isinstance(changes, dict):
        return [str(name) for name in changes]
    if isinstance(changes, list):
        paths = []
        for entry in changes:
            path = _dict(entry).get("path") if isinstance(entry, dict) else entry
            if path:
                paths.append(str(path))
        return paths
    return []


def _codex_command(tool: ToolCall, item: dict[str, Any], event: dict[str, Any]) -> None:
    """Fill in a shell call from the CommandExecution event that follows it.

    The event carries its own `exec-<uuid>` id rather than the call_id, so the
    join is positional: the event is emitted immediately after the call that
    ran it, and calls that shell out to something else (a web search, say) get
    an event of a different type that matches nothing here.
    """
    command = item.get("command")
    tool.command = " ".join(command) if isinstance(command, list) else str(command or "")
    tool.cwd = str(item.get("cwd") or "")
    tool.exit_code = _int(item.get("exit_code"))
    tool.is_complete = item.get("status") != "in_progress"
    if item.get("status") == "failed":
        tool.is_error = True
    tool.is_refused = item.get("status") == "declined"
    output = item.get("aggregated_output") or item.get("stdout") or ""
    if isinstance(output, str) and output.strip():
        tool.output = output
    started, completed = _int(event.get("started_at_ms")), _int(event.get("completed_at_ms"))
    if started is not None and completed is not None and completed >= started:
        tool.duration_ms = completed - started


def _codex_launched(output: str) -> bool:
    """True when what spawn_agent returned names the new agent; a failure is plain text."""
    try:
        data = _dict(json.loads(output))
    except ValueError:
        return False
    return bool(data.get("agent_id") or data.get("task_name"))


def parse_codex(path: Path) -> ChatSession | None:
    requests: list[ChatRequest] = []
    current: ChatRequest | None = None
    meta: dict[str, Any] = {}
    model = ""
    tool_calls: dict[str, ResponsePart] = {}
    last_tool: ToolCall | None = None
    by_model: dict[str, ModelUsage] = {}
    for row in _jsonl_records(path):
        payload = _dict(row.get("payload"))
        row_type = row.get("type")
        if row_type == "session_meta":
            # A forked session copies its parent's records after its own, header
            # included, so only the first header describes this file.
            meta = meta or payload
            continue
        if row_type == "turn_context":
            # Emitted once per turn, and the only per-turn record of the model.
            model = str(payload.get("model") or "") or model
            if current is not None and not current.model_id:
                current.model_id = model
            continue
        if row_type == "event_msg":
            kind = payload.get("type")
            if current is None:
                continue
            if kind == "token_count":
                _codex_usage(current, _dict(payload.get("info")), by_model, model)
            elif kind == "task_complete":
                current.total_elapsed_ms = _int(payload.get("duration_ms"))
                current.first_progress_ms = _int(payload.get("time_to_first_token_ms"))
            elif kind == "item_completed":
                item = _dict(payload.get("item"))
                if item.get("type") == "CommandExecution":
                    # The event carries its own exec-<uuid> id rather than the
                    # call_id, so the join is positional: it follows the call
                    # that ran it. Match on call_id when the event does carry
                    # one, and otherwise only consume a call still awaiting its
                    # command, so an event from a shell invocation recorded
                    # some other way cannot overwrite an unrelated call.
                    target = None
                    event_call_id = item.get("call_id") or payload.get("call_id")
                    if event_call_id:
                        part = tool_calls.get(event_call_id)
                        target = part.tool if part and part.tool else None
                    if target is None and last_tool is not None and not last_tool.command:
                        target = last_tool
                    if target is None or target.command:  # one call can run several commands
                        target = ToolCall(name="exec")
                        current.extra_commands.append(target)
                    _codex_command(target, item, payload)
                    last_tool = None
                elif item.get("type") == "FileChange" and item.get("status") not in ("failed", "declined"):
                    current.edited_files.extend(_codex_changed_paths(item.get("changes")))
            continue
        if row_type != "response_item":
            continue
        kind = payload.get("type")
        if kind == "message":
            role = payload.get("role")
            text = _text(payload.get("content"))
            if role == "user" and text:
                current = ChatRequest(timestamp_ms=_ms(row.get("timestamp")), user_text=text,
                                      model_id=model)
                requests.append(current)
                last_tool = None
            elif role == "assistant" and current and text:
                current.response_parts.append(
                    ResponsePart("text", text=text, timestamp_ms=_ms(row.get("timestamp"))))
        elif kind in ("function_call", "custom_tool_call") and current:
            tool = ToolCall(
                call_id=payload.get("call_id", ""),
                name=payload.get("name", ""),
                arguments=str(payload.get("arguments") or payload.get("input") or ""),
            )
            part = ResponsePart("tool_call", tool=tool)
            current.response_parts.append(part)
            tool_calls[tool.call_id] = part
            last_tool = tool
        elif kind in ("function_call_output", "custom_tool_call_output"):
            part = tool_calls.get(payload.get("call_id", ""))
            if part and part.tool and not part.tool.output:
                part.tool.output = _text(payload.get("output"))
                part.tool.is_launch = part.tool.name == "spawn_agent" and _codex_launched(part.tool.output)
        elif kind == "reasoning" and current:
            thinking = _text(payload.get("summary"))
            if thinking:
                current.response_parts.append(ResponsePart("thinking", text=thinking))
    if not requests:
        return None
    sid = meta.get("id") or meta.get("session_id") or path.stem.rsplit("-", 1)[-1]
    workspace = Path(meta.get("cwd") or "Unknown").name
    usage_summary: UsageSummary | None = None
    if by_model:
        entries = list(by_model.values())
        costs = [m.cost_usd for m in entries if m.cost_usd is not None]
        usage_summary = UsageSummary(
            calls=sum(m.calls for m in entries),
            input_tokens=sum(m.input_tokens for m in entries),
            output_tokens=sum(m.output_tokens for m in entries),
            cache_read_tokens=sum(m.cache_read_tokens for m in entries),
            cache_write_tokens=sum(m.cache_write_tokens for m in entries),
            reasoning_tokens=sum(m.reasoning_tokens for m in entries),
            cost_usd=sum(costs) if costs else None,
            by_model=entries,
        )
    session = ChatSession(sid, _title(requests, sid), _ms(meta.get("timestamp")), model,
                          requests, "codex", workspace, str(path), usage=usage_summary)
    session.cwd = str(meta.get("cwd") or "")
    session.git_branch = str(_dict(meta.get("git")).get("branch") or "")
    session.agent_version = str(meta.get("cli_version") or "")
    # `source` is a plain name for a person's session, {"subagent": ...} for a spawned one.
    if "subagent" in _dict(meta.get("source")) or meta.get("thread_source") == "subagent":
        session.is_subagent = True
    return session


def discover_codex(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "sessions"
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*.jsonl")):
        session = parse_codex(path)
        yield DiscoveredSession("codex", session.workspace if session else "Unknown", path, session)


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
    raise ValueError("truncated varint")


def _protobuf_text(data: bytes, *path: int) -> str:
    """The string at one field path of a protobuf message, or ''. Reads nothing else."""
    for number in path:
        found = b""
        pos = 0
        try:
            while pos < len(data):
                tag, pos = _varint(data, pos)
                wire = tag & 7
                if wire == 0:
                    _, pos = _varint(data, pos)
                elif wire in (1, 5):
                    pos += 8 if wire == 1 else 4
                elif wire == 2:
                    size, pos = _varint(data, pos)
                    if tag >> 3 == number:
                        found = data[pos:pos + size]
                    pos += size
                else:
                    return ""
        except (ValueError, IndexError):
            return ""
        data = found
    return data.decode("utf-8", "replace")


def _agy_transcript_usage(
    transcript_path: Path,
    requests: list[ChatRequest],
    parts: dict[int, ResponsePart],
) -> tuple[UsageSummary | None, str]:
    """Attach per-step tokens, models, and timestamps from AGY's transcript.jsonl. `parts`
    holds the replies by step number."""
    if not transcript_path.is_file():
        return None, ""
    turn_starts: list[tuple[int, ChatRequest]] = []
    for req in requests:
        try:
            turn_starts.append((int(req.request_id), req))
        except ValueError:
            pass
    turn_starts.sort(key=lambda pair: pair[0])

    def _turn_for(step_index: int | None) -> ChatRequest | None:
        if not turn_starts:
            return requests[-1] if requests else None
        if step_index is None:
            return turn_starts[-1][1]
        chosen = turn_starts[0][1]
        for idx, req in turn_starts:
            if idx <= step_index:
                chosen = req
            else:
                break
        return chosen

    starts = dict(turn_starts)
    by_model: dict[str, ModelUsage] = {}
    calls = in_total = out_total = cr_total = 0
    model_counts: Counter[str] = Counter()
    try:
        for rec in _jsonl_records(transcript_path):
            kind = rec.get("type")
            step_idx = _int(rec.get("step_index"))
            ts = _ms(rec.get("created_at"))
            if ts and step_idx is not None:
                if step_idx in starts:
                    starts[step_idx].timestamp_ms = ts
                elif step_idx in parts:
                    parts[step_idx].timestamp_ms = ts
                    turn = _turn_for(step_idx)
                    if turn is not None and turn.timestamp_ms:
                        turn.total_elapsed_ms = max(turn.total_elapsed_ms or 0, ts - turn.timestamp_ms)
            if kind == "PLANNER_RESPONSE":
                in_tok = _int(rec.get("input_tokens"))
                out_tok = _int(rec.get("output_tokens"))
                cr_tok = _int(rec.get("cache_read_tokens"))
                model_name = str(rec.get("model") or "")
                if not model_name and in_tok is None and out_tok is None and cr_tok is None:
                    continue
                target = _turn_for(step_idx)
                if target is not None:
                    if model_name:
                        target.model_id = model_name
                    if out_tok is not None:
                        target.completion_tokens = (target.completion_tokens or 0) + out_tok
                    if in_tok is not None:
                        target.input_tokens = max(target.input_tokens or 0, in_tok)
                    if cr_tok is not None:
                        target.cache_read_tokens = max(target.cache_read_tokens or 0, cr_tok)
                calls += 1
                in_total += in_tok or 0
                out_total += out_tok or 0
                cr_total += cr_tok or 0
                key = model_name or "unknown"
                if model_name:
                    model_counts[model_name] += 1
                entry = by_model.setdefault(key, ModelUsage(model=key))
                entry.calls += 1
                entry.input_tokens += in_tok or 0
                entry.output_tokens += out_tok or 0
                entry.cache_read_tokens += cr_tok or 0
    except OSError:
        return None, ""

    if not calls:
        return None, ""
    primary_model = model_counts.most_common(1)[0][0] if model_counts else ""
    summary = UsageSummary(
        calls=calls,
        input_tokens=in_total,
        output_tokens=out_total,
        cache_read_tokens=cr_total,
        by_model=list(by_model.values()),
    )
    return summary, primary_model


def parse_agy(
    path: Path,
    summary: dict[str, Any],
    transcript_path: Path | None = None,
) -> ChatSession | None:
    requests: list[ChatRequest] = []
    current: ChatRequest | None = None
    parts: dict[int, ResponsePart] = {}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        # 14 is a prompt, 15 a model reply, 101 a system message. The rest is tool output.
        rows = db.execute(
            "SELECT idx, step_type, step_payload FROM steps WHERE step_type IN (14, 15, 101) ORDER BY idx")
        for idx, step_type, payload in rows:
            payload = payload or b""
            if step_type == 14:
                text = _protobuf_text(payload, 19, 2) or _protobuf_text(payload, 19, 3, 1)
                if text:
                    current = ChatRequest(request_id=str(idx), user_text=text)
                    requests.append(current)
            elif current and step_type == 15:
                thinking = _protobuf_text(payload, 20, 3)
                if thinking:
                    current.response_parts.append(ResponsePart("thinking", text=thinking))
                text = _protobuf_text(payload, 20, 1)
                if text.strip():
                    parts[idx] = ResponsePart("text", text=text)
                    current.response_parts.append(parts[idx])
            elif current and step_type == 101:
                # Messages from other agents and finished tasks are kept as notifications;
                # what a hook injects is neither side of the conversation.
                kind = _protobuf_text(payload, 114, 3)
                text = _protobuf_text(payload, 114, 1)
                if text and not kind.startswith("hook"):
                    status = "message" if kind == "agent_message" else "finished"
                    title = _protobuf_text(payload, 114, 2, 1) or "System message"
                    current = ChatRequest(request_id=str(idx), is_notification=True, user_text=(
                        f"<task-notification>\n<status>{status}</status>\n<summary>{title}</summary>\n"
                        f"<result>{text}</result>\n</task-notification>"))
                    requests.append(current)
    if not requests:
        return None
    if transcript_path is None:
        transcript_path = (
            path.parent.parent / "brain" / path.stem / ".system_generated" / "logs" / "transcript.jsonl"
        )
    usage_summary, transcript_model = _agy_transcript_usage(transcript_path, requests, parts)
    workspace_uris = summary.get("workspace_uris", "")
    try:
        uris = json.loads(workspace_uris)
        workspace_uri = uris[0] if isinstance(uris, list) and uris else workspace_uris
    except json.JSONDecodeError:
        workspace_uri = workspace_uris
    workspace = Path(str(workspace_uri).removeprefix("file://")).name or "Unknown"
    # The summary only has times of later activity.
    created = next((r.timestamp_ms for r in requests if r.timestamp_ms), 0) or _ms(
        summary.get("last_user_input_time") or summary.get("last_modified_time"))
    title = summary.get("title") or _title(requests, path.stem)
    model_id = str(summary.get("agent_name") or "") or transcript_model
    return ChatSession(path.stem, title, created, model_id, requests,
                       "agy", workspace, str(path), usage=usage_summary, edited_files_recorded=False)


def discover_agy(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path.home() / ".gemini" / "antigravity-cli"
    summaries = root / "conversation_summaries.db"
    conversations = root / "conversations"
    if not summaries.is_file() or not conversations.is_dir():
        return
    with closing(sqlite3.connect(f"file:{summaries}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        summary_by_id = {r["conversation_id"]: dict(r) for r in db.execute("SELECT * FROM conversation_summaries")}
    for path in sorted(conversations.glob("*.db")):
        summary = summary_by_id.get(path.stem, {})
        session = parse_agy(path, summary)
        yield DiscoveredSession("agy", session.workspace if session else "Unknown", path, session)


def _opencode_tool(part: dict[str, Any]) -> ToolCall:
    state = _dict(part.get("state"))
    arguments = _dict(state.get("input"))
    metadata = _dict(state.get("metadata"))
    timing = _dict(state.get("time")) or _dict(part.get("time"))
    output = _text(state.get("output")) or _text(state.get("content"))
    tool = ToolCall(
        call_id=str(part.get("callID") or part.get("id") or ""),
        name=str(part.get("tool") or part.get("name") or ""),
        title=str(state.get("title") or ""),
        arguments=json.dumps(arguments, ensure_ascii=False, indent=2),
        output=output,
        command=arguments.get("command") if isinstance(arguments.get("command"), str) else "",
        exit_code=_int(metadata.get("exit")),
        is_complete=state.get("status") != "running",
    )
    if state.get("status") == "error":
        tool.is_error = True
        tool.output = tool.output or _text(state.get("error")) or str(state.get("error") or "")
    start = _int(timing.get("start"))
    if start is None:
        start = _int(timing.get("ran"))
    if start is None:
        start = _int(timing.get("created"))
    end = _int(timing.get("end"))
    if end is None:
        end = _int(timing.get("completed"))
    if start is not None and end is not None and end >= start:
        tool.duration_ms = end - start
    return tool


def _opencode_usage(request: ChatRequest, info: dict[str, Any]) -> None:
    """Fold one call's usage into the turn it belongs to.

    A turn makes a call per tool round. Tokens generated accumulate across
    them, but input and cache reads are the context size of a single call and
    peak instead: summing them reported 2,428,247 context tokens for one turn
    here, several times any context that existed.
    """
    cache = _dict(info.get("cache"))
    for attr, source, key, combine in (
        # Generated, so they accumulate across the turn's calls.
        ("completion_tokens", info, "output", operator.add),
        ("reasoning_tokens", info, "reasoning", operator.add),
        ("cache_write_tokens", cache, "write", operator.add),
        # One call's context, so they peak.
        ("input_tokens", info, "input", max),
        ("cache_read_tokens", cache, "read", max),
    ):
        value = _int(source.get(key))
        if value is not None:
            current = getattr(request, attr)
            setattr(request, attr, value if current is None else combine(current, value))


def _opencode_model_id(info: dict[str, Any]) -> str:
    direct = info.get("modelID")
    if isinstance(direct, str) and direct:
        return direct
    model = info.get("model")
    if isinstance(model, dict):
        return str(model.get("id") or model.get("modelID") or "")
    if isinstance(model, str) and model:
        try:
            parsed = json.loads(model)
            if isinstance(parsed, dict):
                return str(parsed.get("id") or parsed.get("modelID") or "")
        except ValueError:
            return model
    return ""


def _opencode_message(
    info: dict[str, Any],
    parts: list[dict[str, Any]],
    current: ChatRequest | None,
    by_model: dict[str, ModelUsage] | None = None,
) -> ChatRequest | None:
    role = info.get("role")
    timing = _dict(info.get("time"))
    text_parts = [p.get("text", "") for p in parts if p.get("type") == "text" and p.get("text")]
    if role == "user":
        user_text = "\n\n".join(text_parts) or str(info.get("text") or "")
        if not user_text:
            return current
        return ChatRequest(
            request_id=str(info.get("id") or ""),
            timestamp_ms=_ms(timing.get("created")),
            model_id=_opencode_model_id(info),
            user_text=user_text,
        )
    if role == "assistant" and current:
        model_id = _opencode_model_id(info)
        current.model_id = model_id or current.model_id
        current.stop_reason = str(info.get("finish") or "") or current.stop_reason
        current.mode_name = str(info.get("mode") or info.get("agent") or "") or current.mode_name
        tokens = _dict(info.get("tokens"))
        _opencode_usage(current, tokens)
        msg_cost = _float(info.get("cost"))
        if msg_cost is not None:
            current.cost_usd = _add_opt_float(current.cost_usd, msg_cost)
        if by_model is not None and (tokens or msg_cost is not None):
            cache = _dict(tokens.get("cache"))
            in_tok = _int(tokens.get("input")) or 0
            out_tok = _int(tokens.get("output")) or 0
            reas_tok = _int(tokens.get("reasoning")) or 0
            cr_tok = _int(cache.get("read")) or 0
            cw_tok = _int(cache.get("write")) or 0
            if any((in_tok, out_tok, reas_tok, cr_tok, cw_tok)) or msg_cost is not None:
                key = model_id or current.model_id or "unknown"
                entry = by_model.setdefault(key, ModelUsage(model=key))
                entry.calls += 1
                entry.input_tokens += in_tok
                entry.output_tokens += out_tok
                entry.cache_read_tokens += cr_tok
                entry.cache_write_tokens += cw_tok
                entry.reasoning_tokens += reas_tok
                entry.cost_usd = _add_opt_float(entry.cost_usd, msg_cost)
        created, completed = _int(timing.get("created")), _int(timing.get("completed"))
        if created is not None and completed is not None and completed >= created:
            current.total_elapsed_ms = (current.total_elapsed_ms or 0) + (completed - created)
        for part in parts:
            kind = part.get("type")
            if kind == "text" and part.get("text"):
                current.response_parts.append(ResponsePart("text", text=part["text"], timestamp_ms=created or 0))
            elif kind == "reasoning" and part.get("text"):
                current.response_parts.append(ResponsePart("thinking", text=part["text"]))
            elif kind == "tool":
                tool = _opencode_tool(part)
                current.response_parts.append(ResponsePart("tool_call", tool=tool))
                tool_input = _dict(_dict(part.get("state")).get("input"))
                path = tool_input.get("filePath") or tool_input.get("path")
                if isinstance(path, str) and tool.name in ("write", "edit", "patch"):
                    current.edited_files.append(path)
    return current


def _opencode_build_usage(
    by_model: dict[str, ModelUsage],
    row_info: dict[str, Any],
    fallback_model: str,
) -> UsageSummary | None:
    """Build UsageSummary from accumulated OpenCode messages and session row totals."""
    row_cost = _float(row_info.get("cost"))
    row_in = _int(row_info.get("tokens_input"))
    row_out = _int(row_info.get("tokens_output"))
    row_reas = _int(row_info.get("tokens_reasoning"))
    row_cr = _int(row_info.get("tokens_cache_read"))
    row_cw = _int(row_info.get("tokens_cache_write"))
    has_row_tokens = any(v for v in (row_in, row_out, row_reas, row_cr, row_cw) if v is not None)

    if by_model:
        entries = list(by_model.values())
        costs = [m.cost_usd for m in entries if m.cost_usd is not None]
        msg_cost = sum(costs) if costs else None
        cost_usd = msg_cost if msg_cost is not None else row_cost
        in_tok = sum(m.input_tokens for m in entries)
        out_tok = sum(m.output_tokens for m in entries)
        cr_tok = sum(m.cache_read_tokens for m in entries)
        cw_tok = sum(m.cache_write_tokens for m in entries)
        reas_tok = sum(m.reasoning_tokens for m in entries)
        if not any((in_tok, out_tok, cr_tok, cw_tok, reas_tok)) and has_row_tokens:
            in_tok = row_in or 0
            out_tok = row_out or 0
            cr_tok = row_cr or 0
            cw_tok = row_cw or 0
            reas_tok = row_reas or 0
        return UsageSummary(
            calls=sum(m.calls for m in entries),
            input_tokens=in_tok,
            output_tokens=out_tok,
            cache_read_tokens=cr_tok,
            cache_write_tokens=cw_tok,
            reasoning_tokens=reas_tok,
            cost_usd=cost_usd,
            by_model=entries,
        )

    if has_row_tokens or row_cost is not None:
        model_name = fallback_model or "unknown"
        entry = ModelUsage(
            model=model_name,
            calls=0,
            input_tokens=row_in or 0,
            output_tokens=row_out or 0,
            cache_read_tokens=row_cr or 0,
            cache_write_tokens=row_cw or 0,
            reasoning_tokens=row_reas or 0,
            cost_usd=row_cost,
        )
        return UsageSummary(
            calls=0,
            input_tokens=entry.input_tokens,
            output_tokens=entry.output_tokens,
            cache_read_tokens=entry.cache_read_tokens,
            cache_write_tokens=entry.cache_write_tokens,
            reasoning_tokens=entry.reasoning_tokens,
            cost_usd=row_cost,
            by_model=[entry],
        )
    return None


def _opencode_session_meta(session: ChatSession, info: dict[str, Any], directory: str) -> None:
    session.cwd = str(directory or "")
    session.agent_version = str(info.get("version") or "")
    if info.get("parentID") or info.get("parent_id"):
        session.is_subagent = True
    if not session.model_id:
        session.model_id = next((r.model_id for r in reversed(session.requests) if r.model_id), "")


def _opencode_v2_sessions(
    db: sqlite3.Connection,
    path: Path,
    tables: set[str],
    seen: set[str],
) -> Iterable[DiscoveredSession]:
    """Read OpenCode `session_v2` / `session_message` / `session_part` tables."""
    has_parts = "session_part" in tables
    for row in db.execute("SELECT * FROM session_v2 ORDER BY time_created"):
        info = dict(row)
        sid = info["id"]
        if sid in seen:
            continue
        requests: list[ChatRequest] = []
        by_model: dict[str, ModelUsage] = {}
        messages = db.execute(
            "SELECT * FROM session_message WHERE session_id=? ORDER BY seq, time_created, id",
            (sid,),
        ).fetchall()
        for message_row in messages:
            msg_type = message_row["type"]
            if msg_type not in ("user", "assistant"):
                continue
            raw_data = message_row["data"]
            if not isinstance(raw_data, str):
                continue
            try:
                message = json.loads(raw_data)
            except (ValueError, TypeError):
                continue
            if not isinstance(message, dict):
                continue
            timing = _dict(message.get("time"))
            timing.setdefault("created", message_row["time_created"])
            message.update(id=message_row["id"], role=msg_type, time=timing)
            parts: list[dict[str, Any]] = []
            if has_parts:
                part_rows = db.execute(
                    "SELECT data, call_id FROM session_part WHERE message_id=? ORDER BY ordinal",
                    (message_row["id"],),
                ).fetchall()
                for part_row in part_rows:
                    raw_part = part_row["data"]
                    if not isinstance(raw_part, str):
                        continue
                    try:
                        parsed_part = json.loads(raw_part)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(parsed_part, dict):
                        if part_row["call_id"] and not parsed_part.get("callID"):
                            parsed_part["callID"] = part_row["call_id"]
                        parts.append(parsed_part)
            if not parts and isinstance(message.get("content"), list):
                parts = [p for p in message["content"] if isinstance(p, dict)]
            current = requests[-1] if requests else None
            result = _opencode_message(message, parts, current, by_model)
            if result is not current and result:
                requests.append(result)
        if not requests:
            continue
        workspace = Path(info.get("directory") or "Unknown").name
        model_id = _opencode_model_id(info)
        usage_summary = _opencode_build_usage(by_model, info, model_id)
        session = ChatSession(
            sid, info.get("title") or _title(requests, sid),
            _ms(info.get("time_created")), model_id, requests,
            "opencode", workspace, str(path), usage=usage_summary,
        )
        _opencode_session_meta(session, info, info.get("directory") or "")
        seen.add(sid)
        yield DiscoveredSession("opencode", workspace, path, session)


def discover_opencode(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "opencode"
    storage = root / "storage"
    seen: set[str] = set()
    for path in sorted((storage / "session").glob("*/*.json")) if storage.is_dir() else []:
        try:
            info = json.loads(path.read_text())
            sid = info.get("id") or path.stem
            requests: list[ChatRequest] = []
            by_model: dict[str, ModelUsage] = {}
            message_dir = storage / "message" / sid
            for message_path in sorted(message_dir.glob("*.json")):
                message = json.loads(message_path.read_text())
                parts = [json.loads(p.read_text()) for p in sorted((storage / "part" / message_path.stem).glob("*.json"))]
                current = requests[-1] if requests else None
                result = _opencode_message(message, parts, current, by_model)
                if result is not current and result:
                    requests.append(result)
            if not requests:
                continue
            directory = info.get("directory") or info.get("path") or path.parent.name
            usage_summary = _opencode_build_usage(by_model, info, "")
            session = ChatSession(sid, info.get("title") or _title(requests, sid),
                _ms((info.get("time") or {}).get("created")), "", requests,
                "opencode", Path(directory).name, str(path), usage=usage_summary)
            _opencode_session_meta(session, info, directory)
            yield DiscoveredSession("opencode", session.workspace, path, session)
            seen.add(sid)
        except (OSError, json.JSONDecodeError) as exc:
            yield DiscoveredSession("opencode", path.parent.name, path, None, str(exc))
    for path in sorted(root.glob("opencode*.db")):
        try:
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if {"session_v2", "session_message"}.issubset(tables):
                    yield from _opencode_v2_sessions(db, path, tables, seen)
                if not {"session", "message", "part"}.issubset(tables):
                    continue
                for row in db.execute("SELECT * FROM session ORDER BY time_created"):
                    info = dict(row)
                    sid = info["id"]
                    if sid in seen:
                        continue
                    requests: list[ChatRequest] = []
                    by_model: dict[str, ModelUsage] = {}
                    messages = db.execute(
                        "SELECT * FROM message WHERE session_id=? ORDER BY time_created, id", (sid,)
                    ).fetchall()
                    for message_row in messages:
                        raw_data = message_row["data"]
                        if not isinstance(raw_data, str):
                            continue
                        try:
                            message = json.loads(raw_data)
                        except (ValueError, TypeError):
                            continue
                        if not isinstance(message, dict):
                            continue
                        # The row's own timestamps are the fallback; the blob
                        # carries `time.completed`, which a blanket overwrite
                        # would drop along with per-turn duration.
                        timing = _dict(message.get("time"))
                        timing.setdefault("created", message_row["time_created"])
                        message.update(id=message_row["id"], time=timing)
                        part_rows = db.execute(
                            "SELECT data FROM part WHERE message_id=? ORDER BY id", (message_row["id"],)
                        ).fetchall()
                        parts = []
                        for part_row in part_rows:
                            raw_part = part_row["data"]
                            if not isinstance(raw_part, str):
                                continue
                            try:
                                parsed_part = json.loads(raw_part)
                            except (ValueError, TypeError):
                                continue
                            if isinstance(parsed_part, dict):
                                parts.append(parsed_part)
                        current = requests[-1] if requests else None
                        result = _opencode_message(message, parts, current, by_model)
                        if result is not current and result:
                            requests.append(result)
                    if not requests:
                        continue
                    workspace = Path(info.get("directory") or "Unknown").name
                    model_id = _opencode_model_id(info)
                    usage_summary = _opencode_build_usage(by_model, info, model_id)
                    session = ChatSession(sid, info.get("title") or _title(requests, sid),
                        _ms(info.get("time_created")), model_id, requests,
                        "opencode", workspace, str(path), usage=usage_summary)
                    _opencode_session_meta(session, info, info.get("directory") or "")
                    seen.add(sid)
                    yield DiscoveredSession("opencode", workspace, path, session)
        except (OSError, sqlite3.Error, json.JSONDecodeError) as exc:
            yield DiscoveredSession("opencode", "Unknown", path, None, str(exc))


# ---------------------------------------------------------------------------
# GitHub Copilot CLI
#
# Distinct from the `copilot` provider above, which reads the VS Code
# extension's workspaceStorage. The CLI keeps its own store under ~/.copilot:
# one event log per session in session-state/<id>/events.jsonl, plus a sqlite
# index whose assistant_usage_events table holds the per-turn token and timing
# figures the event log does not carry.
#
# Copilot Desktop writes its chats to the same session-state/<id>/events.jsonl
# layout. Its registry is ~/.copilot/data.db, whose sessions table holds the
# IDs and titles of the desktop chats. Those folders are reported as
# `copilot-desktop`, not `copilot-cli`.
# ---------------------------------------------------------------------------

def _copilot_desktop_index(root: Path) -> dict[str, str | None]:
    """Desktop session IDs mapped to their titles, read from data.db."""
    store = root / "data.db"
    if not store.is_file():
        return {}
    try:
        with closing(sqlite3.connect(f"file:{store}?mode=ro", uri=True)) as db:
            return {str(row[0]): row[1] for row in db.execute("SELECT id, title FROM sessions")}
    except sqlite3.Error:
        return {}


def _copilot_cli_usage(root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Per-turn usage from the CLI's sqlite index, keyed by session and turn."""
    store = root / "session-store.db"
    if not store.is_file():
        return {}
    usage: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        with closing(sqlite3.connect(f"file:{store}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT session_id, turn_index, model, input_tokens, output_tokens,"
                " cache_read_tokens, cache_write_tokens, reasoning_tokens, duration_ms,"
                " time_to_first_token_ms, finish_reason FROM assistant_usage_events"
                " ORDER BY id"
            )
            for row in rows:
                key = (str(row["session_id"]), _int(row["turn_index"]) or 0)
                entry = usage.setdefault(key, {})
                # A turn makes several calls. Tokens generated and time spent
                # accumulate across them, but input and cache reads are the
                # context size of one call, so they peak rather than add.
                # Summing them reported 1,455,592 context tokens for a 20-call
                # turn whose largest context was 79,704.
                for field in ("output_tokens", "cache_write_tokens",
                              "reasoning_tokens", "duration_ms"):
                    value = _duration(row[field])
                    if value is not None:
                        entry[field] = entry.get(field, 0) + value
                for field in ("input_tokens", "cache_read_tokens"):
                    value = _duration(row[field])
                    if value is not None:
                        entry[field] = max(entry.get(field, 0), value)
                # Time to first token belongs to the turn's first call, while
                # the reason it stopped belongs to its last.
                for field in ("time_to_first_token_ms", "model"):
                    if row[field] is not None and field not in entry:
                        entry[field] = row[field]
                if row["finish_reason"] is not None:
                    entry["finish_reason"] = row["finish_reason"]
    except sqlite3.Error:
        return {}
    return usage


def _copilot_cli_tool(data: dict[str, Any]) -> ToolCall:
    tool = ToolCall(
        call_id=str(data.get("toolCallId") or ""),
        name=str(data.get("toolName") or ""),
    )
    arguments = data.get("arguments")
    if isinstance(arguments, dict):
        # The shell tool's command reads better as a command than as JSON.
        command = arguments.get("command")
        if tool.name in ("bash", "powershell") and isinstance(command, str):
            tool.command = command
            tool.message = str(arguments.get("description") or "")
        else:
            tool.arguments = json.dumps(arguments, ensure_ascii=False, indent=2)
    elif arguments is not None:
        tool.arguments = str(arguments)
    return tool


def _patch_paths(patch: str) -> list[str]:
    """The files an apply_patch text adds, updates, moves to or deletes."""
    return [path.strip() for path in _PATCH_FILE_RE.findall(patch)]


def _copilot_cli_edited(tool: ToolCall) -> list[str]:
    """The files a completed edit call names."""
    if tool.name == "apply_patch":
        try:
            patch = json.loads(tool.arguments)
        except ValueError:
            patch = tool.arguments
        if isinstance(patch, dict):
            patch = next((v for v in patch.values() if isinstance(v, str) and "*** " in v), "")
        return _patch_paths(patch) if isinstance(patch, str) else []
    if tool.name not in ("create", "edit", "str_replace_editor"):
        return []
    try:
        arguments = _dict(json.loads(tool.arguments or "{}"))
    except ValueError:
        return []
    path = arguments.get("path")
    return [path] if isinstance(path, str) and path and arguments.get("command") != "view" else []


def _whole(value: Any) -> int | None:
    """A count that the log may write as an int or a float (52102.0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return int(value)
    except (ValueError, OverflowError):
        return None


def _copilot_cli_apply_failure(tool: ToolCall, data: dict[str, Any]) -> None:
    """Copy the error, failure telemetry and context size of a completed call."""
    error = data.get("error")
    if isinstance(error, dict):
        tool.error_message = str(error.get("message") or "")
        tool.error_code = str(error.get("code") or "")
    elif isinstance(error, str):
        tool.error_message = error
    telemetry = _dict(data.get("toolTelemetry"))
    props = _dict(telemetry.get("properties"))
    metrics = _dict(telemetry.get("metrics"))
    tool.failure_category = str(props.get("failure_category") or "")
    tool.failure_stage = str(props.get("failure_stage") or "")
    tool.context_tokens = _whole(metrics.get("context_current_tokens"))
    tool.context_limit = _whole(metrics.get("context_token_limit"))


_TOKEN_DETAIL_BUCKETS = {
    "input": "input",
    "prompt": "input",
    "cache_read": "cache_read",
    "cached_input": "cache_read",
    "cache_read_input": "cache_read",
    "cache_write": "cache_write",
    "cache_creation": "cache_write",
    "cache_creation_input": "cache_write",
    "output": "output",
    "completion": "output",
    "reasoning": "reasoning",
    "thinking": "reasoning",
}


def _copilot_token_details(usage_dict: dict[str, Any]) -> list[dict[str, Any]]:
    cu = _dict(usage_dict.get("copilotUsage")) or _dict(usage_dict.get("copilot_usage"))
    for source in (cu, usage_dict):
        for key in ("tokenDetails", "token_details"):
            details = source.get(key)
            if isinstance(details, list) and details:
                return [item for item in details if isinstance(item, dict)]
    return []


def _copilot_nano_aiu(usage_dict: dict[str, Any]) -> float | None:
    """Nano AIU from `copilotUsage.totalNanoAiu` / `copilot_usage.total_nano_aiu`,
    falling back to `tokenDetails` / `token_details`."""
    cu = _dict(usage_dict.get("copilotUsage")) or _dict(usage_dict.get("copilot_usage"))
    for source in (cu, usage_dict):
        for key in ("totalNanoAiu", "total_nano_aiu"):
            nano = _float(source.get(key))
            if nano is not None:
                return nano
    details = _copilot_token_details(usage_dict)
    if not details:
        return None
    total = 0.0
    found = False
    for item in details:
        batch = _float(item.get("batchSize"))
        if batch is None:
            batch = _float(item.get("batch_size"))
        cost_per_batch = _float(item.get("costPerBatch"))
        if cost_per_batch is None:
            cost_per_batch = _float(item.get("cost_per_batch"))
        count = _float(item.get("tokenCount"))
        if count is None:
            count = _float(item.get("token_count"))
        if batch and batch > 0 and cost_per_batch is not None and count is not None:
            total += (count / batch) * cost_per_batch
            found = True
    return total if found else None


def _copilot_detail_tokens(details: list[dict[str, Any]]) -> tuple[dict[str, int], str]:
    """Derive per-bucket token counts and fallback model from tokenDetails rows."""
    buckets: dict[str, int] = {}
    fallback_model = ""
    for item in details:
        if not fallback_model and isinstance(item.get("model"), str) and item["model"]:
            fallback_model = item["model"]
        raw_type = str(item.get("tokenType") or item.get("token_type") or "").strip().lower()
        bucket = _TOKEN_DETAIL_BUCKETS.get(raw_type)
        if not bucket:
            continue
        count = _whole(item.get("tokenCount"))
        if count is None:
            count = _whole(item.get("token_count"))
        if count is not None:
            buckets[bucket] = buckets.get(bucket, 0) + count
    return buckets, fallback_model


def _first_whole(source: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = _whole(source.get(key))
        if val is not None:
            return val
    return None


def _copilot_cli_build_usage(
    records: list[tuple[dict[str, Any], dict[str, Any], ChatRequest | None, int]],
    subagent_meta: dict[str, dict[str, str]],
    requests: list[ChatRequest],
    sqlite_turns: set[int],
    default_model: str,
) -> UsageSummary | None:
    """Aggregate deduplicated Copilot CLI/Desktop usage events and subagent attribution."""
    if records:
        seen_ids: set[str] = set()
        by_model: dict[str, ModelUsage] = {}
        subagents: dict[tuple[str, str], SubagentUsage] = {}
        calls = in_tok = out_tok = cr_tok = cw_tok = reas_tok = 0
        total_credits: float | None = None
        total_cost: float | None = None
        api_dur_ms: int | None = None
        turn_had_event: set[int] = set()

        for event, data, req, t_idx in records:
            u = _dict(data.get("usage")) or data
            accounting = _dict(u.get("accounting")) or _dict(data.get("accounting"))
            dedup_id = str(
                accounting.get("usageId") or accounting.get("usage_id") or event.get("id") or ""
            )
            if dedup_id:
                if dedup_id in seen_ids:
                    continue
                seen_ids.add(dedup_id)

            details = _copilot_token_details(u)
            detail_tokens, detail_model = _copilot_detail_tokens(details)
            i_val = _first_whole(u, "inputTokens", "input_tokens")
            if i_val is None and "input" in detail_tokens:
                i_val = detail_tokens["input"]
            o_val = _first_whole(u, "outputTokens", "output_tokens")
            if o_val is None and "output" in detail_tokens:
                o_val = detail_tokens["output"]
            cr_val = _first_whole(u, "cacheReadTokens", "cache_read_tokens")
            if cr_val is None and "cache_read" in detail_tokens:
                cr_val = detail_tokens["cache_read"]
            cw_val = _first_whole(u, "cacheWriteTokens", "cache_write_tokens")
            if cw_val is None and "cache_write" in detail_tokens:
                cw_val = detail_tokens["cache_write"]
            rs_val = _first_whole(u, "reasoningTokens", "reasoning_tokens")
            if rs_val is None and "reasoning" in detail_tokens:
                rs_val = detail_tokens["reasoning"]

            nano = _copilot_nano_aiu(u)
            credits = (nano / NANO_AIU_PER_CREDIT) if nano is not None else None
            cost_usd = (credits * USD_PER_AI_CREDIT) if credits is not None else None
            dur = _duration(u.get("duration") if u.get("duration") is not None else u.get("duration_ms"))
            if dur is None:
                dur = _duration(
                    data.get("duration") if data.get("duration") is not None else data.get("duration_ms")
                )

            rec_model = str(
                u.get("model")
                or u.get("responseModel")
                or u.get("response_model")
                or data.get("model")
                or detail_model
                or default_model
                or ""
            )
            initiator = str(u.get("initiator") or data.get("initiator") or "")
            agent_id = str(
                event.get("agentId")
                or event.get("agent_id")
                or data.get("agentId")
                or data.get("agent_id")
                or u.get("agentId")
                or u.get("agent_id")
                or event.get("parentToolCallId")
                or data.get("parentToolCallId")
                or data.get("parent_tool_call_id")
                or u.get("parentToolCallId")
                or u.get("parent_tool_call_id")
                or ""
            )
            is_subagent = bool(agent_id) or initiator == "sub-agent"

            calls += 1
            in_tok += i_val or 0
            out_tok += o_val or 0
            cr_tok += cr_val or 0
            cw_tok += cw_val or 0
            reas_tok += rs_val or 0
            total_credits = _add_opt_float(total_credits, credits)
            total_cost = _add_opt_float(total_cost, cost_usd)
            if dur is not None:
                api_dur_ms = (api_dur_ms or 0) + dur

            mkey = rec_model or "unknown"
            mentry = by_model.setdefault(mkey, ModelUsage(model=mkey))
            mentry.calls += 1
            mentry.input_tokens += i_val or 0
            mentry.output_tokens += o_val or 0
            mentry.cache_read_tokens += cr_val or 0
            mentry.cache_write_tokens += cw_val or 0
            mentry.reasoning_tokens += rs_val or 0
            mentry.ai_credits = _add_opt_float(mentry.ai_credits, credits)
            mentry.cost_usd = _add_opt_float(mentry.cost_usd, cost_usd)

            if is_subagent:
                meta = subagent_meta.get(agent_id, {}) if agent_id else {}
                if agent_id:
                    skey = ("id", agent_id)
                    display_id = agent_id
                else:
                    skey = ("anon", rec_model or "unknown")
                    display_id = f"sub-agent:{rec_model}" if rec_model else "sub-agent"
                sentry = subagents.get(skey)
                if sentry is None:
                    name = (
                        meta.get("agentDisplayName")
                        or meta.get("agentName")
                        or meta.get("agentType")
                        or (agent_id or "sub-agent")
                    )
                    sentry = SubagentUsage(
                        agent_id=display_id,
                        agent_name=name,
                        agent_type=meta.get("agentType") or "",
                        description=meta.get("agentDescription") or "",
                        model=rec_model or meta.get("model") or "",
                    )
                    subagents[skey] = sentry
                elif not sentry.model and rec_model:
                    sentry.model = rec_model
                sentry.calls += 1
                sentry.input_tokens += i_val or 0
                sentry.output_tokens += o_val or 0
                sentry.cache_read_tokens += cr_val or 0
                sentry.cache_write_tokens += cw_val or 0
                sentry.reasoning_tokens += rs_val or 0
                sentry.ai_credits = _add_opt_float(sentry.ai_credits, credits)
                sentry.cost_usd = _add_opt_float(sentry.cost_usd, cost_usd)

            if req is not None:
                req.ai_credits = _add_opt_float(req.ai_credits, credits)
                req.cost_usd = _add_opt_float(req.cost_usd, cost_usd)
                # Backfill turn token counts from main calls when session-store.db had none.
                if not is_subagent and t_idx not in sqlite_turns:
                    if t_idx not in turn_had_event:
                        turn_had_event.add(t_idx)
                        req.completion_tokens = None
                    if o_val is not None:
                        req.completion_tokens = (req.completion_tokens or 0) + o_val
                    if rs_val is not None:
                        req.reasoning_tokens = (req.reasoning_tokens or 0) + rs_val
                    if cw_val is not None:
                        req.cache_write_tokens = (req.cache_write_tokens or 0) + cw_val
                    if i_val is not None:
                        req.input_tokens = max(req.input_tokens or 0, i_val)
                    if cr_val is not None:
                        req.cache_read_tokens = max(req.cache_read_tokens or 0, cr_val)
                    if rec_model and not req.model_id:
                        req.model_id = rec_model

        if calls:
            return UsageSummary(
                calls=calls,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=cr_tok,
                cache_write_tokens=cw_tok,
                reasoning_tokens=reas_tok,
                ai_credits=total_credits,
                cost_usd=total_cost,
                api_duration_ms=api_dur_ms,
                by_model=list(by_model.values()),
                subagents=list(subagents.values()),
            )

    # Fallback: session had no usage_record/model_call_success events, only sqlite/turn tokens.
    fallback_models: dict[str, ModelUsage] = {}
    calls = in_tok = out_tok = cr_tok = cw_tok = reas_tok = 0
    for req in requests:
        if all(
            v is None
            for v in (
                req.input_tokens,
                req.completion_tokens,
                req.cache_read_tokens,
                req.cache_write_tokens,
                req.reasoning_tokens,
            )
        ):
            continue
        calls += 1
        mkey = req.resolved_model or req.model_id or default_model or "unknown"
        mentry = fallback_models.setdefault(mkey, ModelUsage(model=mkey))
        mentry.calls += 1
        i_v = req.input_tokens or 0
        o_v = req.completion_tokens or 0
        cr_v = req.cache_read_tokens or 0
        cw_v = req.cache_write_tokens or 0
        rs_v = req.reasoning_tokens or 0
        mentry.input_tokens += i_v
        mentry.output_tokens += o_v
        mentry.cache_read_tokens += cr_v
        mentry.cache_write_tokens += cw_v
        mentry.reasoning_tokens += rs_v
        in_tok += i_v
        out_tok += o_v
        cr_tok += cr_v
        cw_tok += cw_v
        reas_tok += rs_v
    if not calls:
        return None
    return UsageSummary(
        calls=calls,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
        reasoning_tokens=reas_tok,
        by_model=list(fallback_models.values()),
    )


def parse_copilot_cli(
    path: Path,
    usage: dict[tuple[str, int], dict[str, Any]],
    provider: str = "copilot-cli",
    title: str | None = None,
) -> ChatSession | None:
    """Parse one session-state/<id>/events.jsonl event log.

    `title` is the registry title when the caller has one; otherwise the title
    is derived from the first user message.
    """
    requests: list[ChatRequest] = []
    current: ChatRequest | None = None
    tools: dict[str, ToolCall] = {}
    session_id = path.parent.name
    cwd = ""
    version = ""
    created_ms = 0
    model = ""
    resolved = ""
    turn_index = -1
    subagent_meta: dict[str, dict[str, str]] = {}
    usage_records: list[tuple[dict[str, Any], dict[str, Any], ChatRequest | None, int]] = []
    fallback_records: list[tuple[dict[str, Any], dict[str, Any], ChatRequest | None, int]] = []
    sqlite_turns: set[int] = set()
    # Changed files are listed when the client closes, once per time the session was open.
    changed_files: list[str] = []
    refused: set[str] = set()
    owners: dict[str, ChatRequest] = {}  # call id -> the turn that made the call

    for event in _jsonl_records(path):
        kind = event.get("type")
        data = _dict(event.get("data"))
        stamp = _ms(event.get("timestamp"))

        if kind == "session.start":
            session_id = str(data.get("sessionId") or session_id)
            version = str(data.get("copilotVersion") or "")
            cwd = str(_dict(data.get("context")).get("cwd") or "")
            created_ms = _ms(data.get("startTime")) or stamp
        elif kind == "session.model_change":
            model = str(data.get("newModel") or model)
        elif kind == "session.auto_mode_resolved":
            # `auto` names a router; this is what it picked.
            resolved = str(data.get("chosenModel") or "")
        elif kind == "subagent.started":
            meta_entry = {
                "agentName": str(data.get("agentName") or ""),
                "agentDisplayName": str(data.get("agentDisplayName") or ""),
                "agentType": str(data.get("agentType") or ""),
                "agentDescription": str(data.get("agentDescription") or ""),
                "model": str(data.get("model") or ""),
            }
            for key in (event.get("agentId"), data.get("agentId"), data.get("toolCallId")):
                if isinstance(key, str) and key:
                    subagent_meta[key] = meta_entry
        elif kind == "subagent.completed":
            meta_entry = {
                "agentName": str(data.get("agentName") or ""),
                "agentDisplayName": str(data.get("agentDisplayName") or ""),
                "agentType": "",
                "agentDescription": "",
                "model": str(data.get("model") or ""),
            }
            for key in (event.get("agentId"), data.get("agentId"), data.get("toolCallId")):
                if isinstance(key, str) and key and key not in subagent_meta:
                    subagent_meta[key] = meta_entry
        elif kind == "session.shutdown":
            listed = _dict(data.get("codeChanges")).get("filesModified")
            if isinstance(listed, list):
                changed_files += [p for p in listed if isinstance(p, str)]
        elif kind == "permission.completed":
            if str(_dict(data.get("result")).get("kind") or "").startswith("denied"):
                refused.add(str(data.get("toolCallId") or ""))
        elif kind == "session.usage_record":
            usage_records.append((event, data, current, turn_index))
        elif kind == "model.model_call_success":
            fallback_records.append((event, data, current, turn_index))
        elif kind == "user.message":
            text = str(data.get("content") or "")
            if not text:
                continue
            turn_index += 1
            current = ChatRequest(
                request_id=str(data.get("interactionId") or ""),
                timestamp_ms=stamp,
                user_text=text,
                model_id=model,
            )
            requests.append(current)
            turn_usage = usage.get((session_id, turn_index))
            if turn_usage:
                sqlite_turns.add(turn_index)
            _copilot_cli_apply_usage(current, turn_usage, resolved)
        elif current is None:
            continue
        elif kind == "assistant.message":
            current.model_id = str(data.get("model") or current.model_id)
            # Older CLI builds record no model but do keep reasoning text.
            reasoning = str(data.get("reasoningText") or "")
            if reasoning:
                current.response_parts.append(ResponsePart("thinking", text=reasoning))
            text = str(data.get("content") or "")
            if text:
                current.response_parts.append(ResponsePart("text", text=text, timestamp_ms=stamp or 0))
            # Only when the sqlite index carried nothing for this turn.
            if (session_id, turn_index) not in usage:
                tokens = _int(data.get("outputTokens"))
                if tokens is not None:
                    current.completion_tokens = (current.completion_tokens or 0) + tokens
        elif kind == "tool.execution_start":
            tool = _copilot_cli_tool(data)
            current.response_parts.append(ResponsePart("tool_call", tool=tool))
            if tool.call_id:
                tools[tool.call_id] = tool
                owners[tool.call_id] = current
        elif kind == "tool.execution_complete":
            tool = tools.get(str(data.get("toolCallId") or ""))
            if tool is not None:
                tool.is_error = data.get("success") is False
                result = data.get("result")
                tool.output = _text(_dict(result).get("content") if isinstance(result, dict) else result)
                _copilot_cli_apply_failure(tool, data)
                if not tool.is_error:
                    owners[tool.call_id].edited_files += _copilot_cli_edited(tool)
        elif kind == "abort":
            current.error_code = "aborted"
            current.error_message = str(data.get("reason") or "aborted")
            current.is_incomplete = True
        elif kind == "session.error":
            current.error_code = str(data.get("errorType") or "error")
            current.error_message = str(data.get("message") or "")

    if not requests:
        return None
    for call_id in refused & tools.keys():
        tools[call_id].is_refused = True
    usage_summary = _copilot_cli_build_usage(
        usage_records or fallback_records,
        subagent_meta,
        requests,
        sqlite_turns,
        resolved or model,
    )
    workspace = Path(cwd).name if cwd else path.parent.name
    session = ChatSession(
        session_id, title or _title(requests, session_id), created_ms or requests[0].timestamp_ms,
        requests[0].model_id, requests, provider, workspace, str(path),
        agent_version=version, cwd=cwd, usage=usage_summary,
        session_edited_files=changed_files,
    )
    return session


def _copilot_cli_apply_usage(
    request: ChatRequest, entry: dict[str, Any] | None, resolved: str
) -> None:
    if resolved:
        request.resolved_model = resolved
    if not entry:
        return
    request.completion_tokens = _int(entry.get("output_tokens"))
    request.input_tokens = _int(entry.get("input_tokens"))
    request.cache_read_tokens = _int(entry.get("cache_read_tokens"))
    request.cache_write_tokens = _int(entry.get("cache_write_tokens"))
    request.reasoning_tokens = _int(entry.get("reasoning_tokens"))
    request.total_elapsed_ms = _duration(entry.get("duration_ms"))
    request.first_progress_ms = _duration(entry.get("time_to_first_token_ms"))
    finish = entry.get("finish_reason")
    if finish:
        request.stop_reason = str(finish)
    if not request.model_id:
        request.model_id = str(entry.get("model") or "")


def discover_copilot_cli(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path.home() / ".copilot"
    state = root / "session-state"
    if not state.is_dir():
        return
    desktop = _copilot_desktop_index(root)
    usage = _copilot_cli_usage(root)
    for directory in sorted(state.iterdir()):
        path = directory / "events.jsonl"
        if not path.is_file() or directory.name in desktop:
            continue  # rewind-only directories, and desktop chats (see discover_copilot_desktop)
        try:
            session = parse_copilot_cli(path, usage)
            workspace = session.workspace if session else directory.name
            yield DiscoveredSession("copilot-cli", workspace, path, session)
        except OSError as exc:
            yield DiscoveredSession("copilot-cli", directory.name, path, None, str(exc))


def discover_copilot_desktop(root: Path | None = None) -> Iterable[DiscoveredSession]:
    root = root or Path.home() / ".copilot"
    state = root / "session-state"
    if not state.is_dir():
        return
    usage = _copilot_cli_usage(root)
    for session_id, title in sorted(_copilot_desktop_index(root).items()):
        directory = state / session_id
        path = directory / "events.jsonl"
        if not path.is_file():
            continue
        try:
            session = parse_copilot_cli(path, usage, provider="copilot-desktop", title=title)
            workspace = session.workspace if session else directory.name
            yield DiscoveredSession("copilot-desktop", workspace, path, session)
        except OSError as exc:
            yield DiscoveredSession("copilot-desktop", directory.name, path, None, str(exc))


def iter_discover(
    providers: set[str],
    config_root: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> Iterable[DiscoveredSession]:
    """Lazily discover sessions for the named providers, parsing one at a time.

    `roots` overrides where a provider's store is read from, which is what
    makes a store outside the current home reachable: one copied out of a
    container, restored from a backup, or belonging to another user.
    """
    roots = roots or {}
    adapters = {
        "copilot": discover_copilot, "agy": discover_agy,
        "copilot-cli": discover_copilot_cli, "copilot-desktop": discover_copilot_desktop,
        "claude": discover_claude, "codex": discover_codex, "opencode": discover_opencode,
    }
    # --config-root predates --root and stays an alias for the extension's store.
    default = {"copilot": config_root} if config_root else {}
    for name in PROVIDERS:
        if name in providers:
            yield from adapters[name](roots.get(name, default.get(name)))


def discover(
    providers: set[str],
    config_root: Path | None = None,
    roots: dict[str, Path] | None = None,
) -> list[DiscoveredSession]:
    """Collect sessions for callers that need a reusable list, such as exports."""
    return list(iter_discover(providers, config_root, roots))
