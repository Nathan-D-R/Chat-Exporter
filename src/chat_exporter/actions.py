"""What a session did: files it edited, shell commands it ran, permissions it was refused."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .masking import mask_secrets
from .parser import Action, ChatRequest, ChatSession, ToolCall

# A longer command (usually a file written inline) is kept up to here.
MAX_COMMAND_CHARS = 2_000
MAX_DETAIL_CHARS = 200
# Read this much before masking, so that a cut never leaves half a secret unrecognized.
_MASK_CHARS = 5 * MAX_COMMAND_CHARS


def tool_state(tool: ToolCall) -> str:
    if tool.is_refused:
        return "refused"
    if tool.is_error or tool.exit_code not in (None, 0):
        return "error"
    if tool.is_launch:
        return "started"
    return "ok" if tool.is_complete else "incomplete"


def group_turns(requests: list[ChatRequest]) -> list[list[ChatRequest]]:
    """Group requests into turns; a notification joins the turn before it."""
    groups: list[list[ChatRequest]] = []
    for req in requests:
        if req.is_notification and groups:
            groups[-1].append(req)
        else:
            groups.append([req])
    return groups


def request_actions(request: ChatRequest, turn: int | None = None, helper: str = "") -> list[Action]:
    found = [Action("file", path, turn=turn, helper=helper) for path in request.all_edited_files]
    for tool in request.tool_calls + request.extra_commands:
        command = tool.command.strip()
        if command:
            found.append(Action("command", _masked(command, MAX_COMMAND_CHARS), tool_state(tool), turn,
                                tool.exit_code, helper, _failure_detail(tool)))
        elif tool.is_refused:
            given = tool.summary or tool.arguments
            found.append(Action("tool", _masked(f"{tool.label} {given}".strip(), MAX_DETAIL_CHARS),
                                "refused", turn, helper=helper))
    return found


def _masked(text: str, limit: int) -> str:
    return mask_secrets(text[:_MASK_CHARS])[:limit]


def _failure_detail(tool: ToolCall) -> str:
    if tool_state(tool) != "error":
        return ""
    lines = [line.strip() for line in (tool.error_message or tool.output).splitlines() if line.strip()]
    return _masked(lines[-1], MAX_DETAIL_CHARS) if lines else ""


def session_actions(session: ChatSession) -> list[Action]:
    """Everything the session and its helper agents did, in order, helpers last.

    Turn numbers are the ones read_chat_session uses. Files are those edited with edit
    tools; one changed by a shell command is not known, only the command is. Passwords
    and keys that can be recognized are masked."""
    numbers = {id(req): number
               for number, group in enumerate(group_turns(session.user_requests), start=1) for req in group}
    found: list[Action] = []
    turn = 1
    for request in session.requests:
        turn = numbers.get(id(request), turn)  # a request the client made itself joins the turn before it
        found += request_actions(request, turn)
    known = {action.text for action in found if action.kind == "file"}
    found += [Action("file", path) for path in session.session_edited_files if path not in known]
    return found + session.helper_actions


def match_key(text: str) -> str:
    """How paths and commands are compared: case, slash direction and spacing are ignored."""
    return " ".join(text.casefold().replace("\\", "/").split())


@dataclass(frozen=True)
class ActionFilter:
    """Which sessions to keep by what they did. Everything given must hold: an edited
    file whose path contains `file`, and a command that contains `command`. With
    `failed` that command failed, and with `refused` it (or another tool call) was
    refused permission; either works without `command` too."""
    file: str = ""
    command: str = ""
    failed: bool = False
    refused: bool = False

    @property
    def wanted(self) -> list[tuple[tuple[str, ...], str, str]]:
        """(kinds, text to find, required state or '') for each condition."""
        conditions = [(("file",), match_key(self.file), "")] if self.file.strip() else []
        command = match_key(self.command)
        if self.failed:
            conditions.append((("command",), command, "error"))
        if self.refused:
            conditions.append((("command", "tool"), command, "refused"))
        if command and not (self.failed or self.refused):
            conditions.append((("command",), command, ""))
        return conditions

    def pick(self, actions: Iterable[Action]) -> list[Action]:
        """The actions that match, or none when a condition is not met."""
        actions, picked = list(actions), []
        for kinds, text, state in self.wanted:
            found = [a for a in actions if a.kind in kinds and text in match_key(a.text)
                     and state in ("", a.state)]
            if not found:
                return []
            picked += found
        return picked


MAX_MATCHED_ACTIONS = 5


def describe(actions: list[Action]) -> list[dict[str, object]]:
    """The first few matching actions as a search result lists them."""
    rows = []
    for action in actions[:MAX_MATCHED_ACTIONS]:
        text = action.text if len(action.text) <= 200 else action.text[:197] + "..."
        row: dict[str, object] = {"kind": action.kind, "text": text, "turn": action.turn}
        if action.kind != "file":
            row.update(state=action.state, exit_code=action.exit_code)
        if action.detail:
            row["detail"] = action.detail
        if action.helper:
            row["helper"] = action.helper
        rows.append(row)
    return rows
