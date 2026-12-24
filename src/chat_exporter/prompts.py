"""Tell real human prompts from the wrapper text agents record as user turns.

Claude Code stores slash commands, local command output, injected reminders,
continuation summaries and task notifications as user messages; Codex stores
its injected instructions and environment block the same way. None of those
are what the person typed, so titles and condensed views clean them first.
"""

from __future__ import annotations

import re

TITLE_LIMIT = 60

# Wrapper blocks agents prepend to a turn. Only a block at the very start of
# the message is a wrapper; the same tag mentioned mid-sentence is the
# person's own text and is kept.
_TAGS = (
    "system-reminder", "local-command-caveat", "local-command-stdout",
    "local-command-stderr", "task-notification", "command-name",
    "command-message", "command-args", "environment_context",
    "user_instructions", "INSTRUCTIONS", "ide_opened_file", "ide_selection",
    "user-prompt-submit-hook", "turn_aborted", "subagent_notification",
)
# The wrappers that carry standing instructions or environment facts rather than
# something that happened; condensed views name these with one placeholder.
_PREAMBLE_TAGS = ("environment_context", "user_instructions", "INSTRUCTIONS")
PREAMBLE_PLACEHOLDER = "[instructions preamble omitted]"
_ALT = "|".join(re.escape(t) for t in _TAGS)
# Codex puts a heading over its instructions block; it goes with the block.
_HEADING = r"(?:#\s*AGENTS\.md instructions[^\n]*\s*(?=<INSTRUCTIONS>))?"
_LEAD_BLOCK_RE = re.compile(r"\A\s*" + _HEADING + r"<(" + _ALT + r")(?:\s[^>]*)?>.*?</\1>", re.DOTALL)
# A wrapper tag at the start with no close (truncated record): all wrapper.
_LEAD_OPEN_RE = re.compile(r"\A\s*" + _HEADING + r"<(" + _ALT + r")(?:\s[^>]*)?>", re.DOTALL)
# Reminders are also appended after the prompt, on a line of their own.
_TAIL_BLOCK_RE = re.compile(
    r"\n[ \t]*<system-reminder>(?:(?!<system-reminder>).)*</system-reminder>\s*\Z", re.DOTALL)
# Markers a client puts around pasted text. The text between them is the
# person's; only the markers are noise.
_PASTE_TAG_RE = re.compile(r"</?pasted_content\b[^>\n]*>")
_COMMAND_NAME_RE = re.compile(r"<command-name>\s*(.*?)\s*</command-name>", re.DOTALL)
_COMMAND_ARGS_RE = re.compile(r"<command-args>\s*(.*?)\s*</command-args>", re.DOTALL)
_STDOUT_RE = re.compile(r"<local-command-std(?:out|err)>(.*?)</local-command-std(?:out|err)>", re.DOTALL)
_LEAD_COMMAND_RE = re.compile(r"\s*<command-(?:name|message)>")
# Commands that manage the client and say nothing about the conversation.
_TRIVIAL_COMMAND_RE = re.compile(
    r"/(?:(?:compact|model|resume)(?:[ \t][^\n]*)?"
    r"|(?:clear|reset|new|exit|quit|login|logout|status|help)(?:[ \t]+\S+)?)")
# How a spawned agent's own session opens, for stores that do not mark it.
_SUBAGENT_OPENINGS = (
    "The following is the Codex agent history",
    "You are a subagent spawned by another session",
)
_CONTINUATION = "This session is being continued from a previous conversation"


def is_continuation(text: str) -> bool:
    return text.lstrip().startswith(_CONTINUATION)


def slash_command(text: str) -> str:
    """The slash command a wrapper turn ran, with its arguments, or ''."""
    if not _LEAD_COMMAND_RE.match(text):
        return ""
    match = _COMMAND_NAME_RE.search(text)
    if not match:
        return ""
    name = match.group(1).strip()
    args = _COMMAND_ARGS_RE.search(text)
    arg_text = " ".join(args.group(1).split()) if args else ""
    return f"{name} {arg_text}".strip()


def _split_wrappers(text: str) -> tuple[str, set[str]]:
    """The text without its wrapper blocks, and the tags of the blocks removed."""
    removed: set[str] = set()
    while match := _LEAD_BLOCK_RE.match(text):
        removed.add(match.group(1))
        text = text[match.end():]
    match = _LEAD_OPEN_RE.match(text)
    if match:
        removed.add(match.group(1))
        return "", removed
    while match := _TAIL_BLOCK_RE.search(text):
        removed.add("system-reminder")
        text = text[:match.start()]
    return text.strip(), removed


def human_text(text: str) -> str:
    """The prompt text left after removing wrapper blocks; '' if none."""
    return "" if is_continuation(text) else _split_wrappers(text)[0]


def is_trivial_command(text: str) -> bool:
    """Whether the whole prompt is a client command such as /clear or /model."""
    return bool(_TRIVIAL_COMMAND_RE.fullmatch(text.strip()))


def is_subagent_prompt(text: str) -> bool:
    """Whether a prompt is one an agent harness opens a spawned agent's session with."""
    return human_text(text).startswith(_SUBAGENT_OPENINGS)


def display_prompt(text: str) -> str:
    """A prompt as the condensed view shows it: wrappers become one short line."""
    stripped = text.strip()
    if is_continuation(stripped):
        return "[session continued from an earlier conversation]"
    command = slash_command(stripped)
    if command:
        return command
    human, removed = _split_wrappers(stripped)
    preamble = PREAMBLE_PLACEHOLDER if removed.intersection(_PREAMBLE_TAGS) else ""
    if human:
        return f"{preamble}\n\n{human}" if preamble else human
    if preamble:
        return preamble
    out = _STDOUT_RE.search(stripped) if stripped.startswith("<local-command-std") else None
    if out and out.group(1).strip():
        return "[local command output] " + " ".join(out.group(1).split())[:120]
    if removed:
        return "[injected context]"
    return stripped


def prompt_snippet(text: str) -> str:
    """A prompt for a one-line listing: just what the person wrote when there is
    any, else the short form `display_prompt` gives the wrapper."""
    human = "" if is_continuation(text) or slash_command(text.strip()) else human_text(text)
    return _PASTE_TAG_RE.sub(" ", human).strip() or display_prompt(text)


def short_title(text: str) -> str:
    """First line of the human prompt, trimmed; '' when there is no prompt or it
    is only a client command."""
    human = _PASTE_TAG_RE.sub("\n", human_text(text)).strip()
    if is_trivial_command(human):
        return ""
    lines = [line.strip().lstrip("#").strip() for line in human.splitlines()]
    lines = [line for line in lines if line]
    # A line with words in it beats a bare "7." or a rule of dashes above it.
    line = next((l for l in lines if any(c.isalpha() for c in l)), lines[0] if lines else "")
    return line[:TITLE_LIMIT] + ("..." if len(line) > TITLE_LIMIT else "")


def title_from_prompts(prompts: list[str]) -> str:
    """A session title: the first substantive prompt, else the first command that
    did something, else the first command; '' when there is neither."""
    for text in prompts:
        title = short_title(text)
        if title:
            return title
    commands = [c for text in prompts if (c := slash_command(text) or
                (text.strip() if is_trivial_command(text) else ""))]
    commands.sort(key=is_trivial_command)  # stable: keeps the order within each kind
    return commands[0][:TITLE_LIMIT] if commands else ""
