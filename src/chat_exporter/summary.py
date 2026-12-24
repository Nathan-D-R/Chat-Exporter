"""A one-page account of a session: what was asked, what it did, how it ended."""

from __future__ import annotations

from .actions import session_actions, tool_state
from .parser import Action, ChatSession
from .prompts import prompt_snippet, short_title
from .renderer import (
    _NORMAL_STOPS,
    _arg_value,
    _clip,
    _error_line,
    _fmt_duration,
    _is_subagent,
)

_MAX_ROWS = 25
_PROMPT_CHARS = 400
_REPLY_CHARS = 1_000
_ROW_CHARS = 160


def _section(title: str, rows: list[str], empty: str) -> list[str]:
    lines = [f"## {title}" + (f" ({len(rows)})" if rows else ""), ""]
    lines += rows[:_MAX_ROWS] or [empty]
    if len(rows) > _MAX_ROWS:
        lines.append(f"- ... and {len(rows) - _MAX_ROWS} more")
    return lines + [""]


def _ending(session: ChatSession) -> list[str]:
    requests = session.user_requests
    if not requests:
        return ["No messages in this session."]
    last = requests[-1]
    lines: list[str] = []
    if last.error_code or last.is_incomplete:
        lines.append(_error_line(last))
    elif last.stop_reason and last.stop_reason not in _NORMAL_STOPS:
        lines.append(f"Stopped early: {last.stop_reason}")
    reply = next((part.text for part in reversed(last.response_parts)
                  if part.kind == "text" and part.text.strip()), "")
    if reply:
        lines.append(f"Last reply: {_clip(reply, _REPLY_CHARS)}")
    else:
        lines.append("The last turn has no reply.")
    return lines


def _usage(session: ChatSession) -> list[str]:
    usage = session.usage
    fields: list[str] = []
    if usage is not None:
        fields.append(f"{usage.calls:,} model calls")
        cached = usage.cache_read_tokens + usage.cache_write_tokens
        fields.append(f"{usage.input_tokens:,} input, {cached:,} cached and {usage.output_tokens:,} output tokens")
    elif session.total_completion_tokens:
        fields.append(f"{session.total_completion_tokens:,} output tokens")
    cost = []
    if session.cost_usd is not None:
        cost.append(f"${session.cost_usd:.2f}")
    if session.ai_credits is not None:
        cost.append(f"{session.ai_credits:.2f} AI credits")
    lines = [f"**Usage:** {'; '.join(fields)}  "] if fields else []
    return lines + [f"**Cost:** {', '.join(cost) or 'not recorded by this app'}  "]


def _files(actions: list[Action]) -> list[str]:
    who: dict[str, str] = {}
    for action in actions:
        if action.kind == "file":
            who.setdefault(action.text, action.helper)
    return [f"- `{path}`" + (f" (by helper: {_clip(helper, 60)})" if helper else "")
            for path, helper in who.items()]


def _failures(actions: list[Action]) -> list[str]:
    rows = []
    for action in actions:
        if action.kind != "command" or action.state != "error":
            continue
        code = f" (exit {action.exit_code})" if action.exit_code else ""
        why = f": {_clip(action.detail, 120)}" if action.detail and not action.detail.startswith("Exit code") else ""
        rows.append(f"- {_where(action)}: `{_clip(action.text, _ROW_CHARS)}`{code}{why}")
    return rows


def _refusals(actions: list[Action]) -> list[str]:
    return [f"- {_where(action)}: `{_clip(action.text, _ROW_CHARS)}`"
            for action in actions if action.state == "refused"]


def _where(action: Action) -> str:
    return f"helper {_clip(action.helper, 60)}" if action.helper else f"turn {action.turn}"


def _helpers(session: ChatSession) -> list[str]:
    rows = []
    for sub in session.usage.subagents if session.usage else []:
        name = sub.description or sub.agent_name or sub.agent_id
        tokens = sub.input_tokens + sub.output_tokens + sub.cache_read_tokens + sub.cache_write_tokens
        fields = [sub.model or "model not recorded", f"{sub.calls:,} calls", f"{tokens:,} tokens"]
        if sub.cost_usd is not None:
            fields.append(f"${sub.cost_usd:.2f}")
        if sub.ai_credits is not None:
            fields.append(f"{sub.ai_credits:.2f} AI credits")
        rows.append(f"- {_clip(name, _ROW_CHARS)}: {', '.join(fields)}")
    if rows:
        return rows
    for request in session.requests:
        for tool in filter(_is_subagent, request.tool_calls):
            sub = tool.subagent
            name = ((sub.description if sub else "")
                    or _arg_value(tool, "description", "task_name", "name", "agent_type", "subagent_type")
                    or tool.summary or tool.label)
            model = (sub.model_name if sub else "") or "model not recorded"
            rows.append(f"- {_clip(name, _ROW_CHARS)}: {model}, {tool_state(tool)}")
    return rows


def render_summary(session: ChatSession) -> str:
    """Everything below the session header. Long lists are cut and say so."""
    actions = session_actions(session)
    models = ", ".join(f"`{name}`" for name, _ in session.models_used) or "not recorded"
    active = _fmt_duration(session.total_elapsed_ms)
    lines = [f"**Models:** {models}  "]
    if active:
        lines.append(f"**Time generating:** {active}  ")
    lines += _usage(session) + [""]

    prompts = [r.user_text for r in session.user_requests if not r.is_notification]
    first = next(filter(short_title, prompts), prompts[0] if prompts else "")  # past /clear and the like
    asked = _clip(prompt_snippet(first), _PROMPT_CHARS)
    lines += ["## First request", "", asked or "None recorded.", ""]
    lines += ["## How it ended", "", *_ending(session), ""]

    commands = sum(action.kind == "command" and action.state != "refused" for action in actions)
    other = sum(tool_state(tool) == "error" and not tool.command
                for request in session.requests for tool in request.tool_calls)
    files = _files(actions)
    lines += _section("Files edited with edit tools", files, "None recorded." if session.edited_files_recorded
                      else "This app does not record edited files.")
    if commands:
        lines += ["Shell commands can change files too, and those changes are not listed here.", ""]
    lines += _section("Failed commands", _failures(actions), f"None of {commands} recorded." if commands
                      else "No commands recorded.")
    if refused := _refusals(actions):
        lines += _section("Refused permissions", refused, "")
    if other:
        lines += [f"Other failed tool calls: {other}", ""]
    lines += _section("Helper agents", _helpers(session), "None recorded.")
    return "\n".join(lines)
