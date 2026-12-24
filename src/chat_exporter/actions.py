"""What a session did: the files it changed and the shell commands it ran."""

from __future__ import annotations

from .parser import Action, ChatRequest, ChatSession, ToolCall

# A longer command (usually a file written inline) is kept up to here.
MAX_COMMAND_CHARS = 2_000
MAX_DETAIL_CHARS = 200


def tool_state(tool: ToolCall) -> str:
    if tool.is_error or tool.exit_code not in (None, 0):
        return "error"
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
    for tool in request.tool_calls:
        command = tool.command.strip()
        if command:
            found.append(Action("command", command[:MAX_COMMAND_CHARS], tool_state(tool), turn,
                                tool.exit_code, helper, _failure_detail(tool)))
    return found


def _failure_detail(tool: ToolCall) -> str:
    if tool_state(tool) != "error":
        return ""
    lines = [line.strip() for line in (tool.error_message or tool.output).splitlines() if line.strip()]
    return lines[-1][:MAX_DETAIL_CHARS] if lines else ""


def session_actions(session: ChatSession) -> list[Action]:
    """Everything the session and its helper agents did, in order, helpers last.

    Turn numbers are the ones read_chat_session uses. A file changed by a shell
    command is not known as a changed file; only the command is."""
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
