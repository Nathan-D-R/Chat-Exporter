"""The one-page session account and the actions it is built from. Synthetic stores only."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chat_exporter import search
from chat_exporter.actions import session_actions
from chat_exporter.parser import ChatRequest, ChatSession, ResponsePart
from chat_exporter.providers import discover_claude, discover_copilot_cli, parse_claude, parse_codex
from chat_exporter.renderer import render_session


def _call(call_id, name, **arguments):
    return {"type": "assistant", "timestamp": "2026-01-01T00:00:05Z", "message": {
        "role": "assistant", "model": "model-a", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": arguments}]}}


def _result(call_id, text, *, error=False, **extra):
    return {"type": "user", "timestamp": "2026-01-01T00:00:06Z", "toolUseResult": extra, "message": {
        "role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": error}]}}


def _user(text):
    return {"type": "user", "uuid": text, "timestamp": "2026-01-01T00:00:00Z", "cwd": "/work/demo",
            "message": {"role": "user", "content": text}}


def _says(text):
    return {"type": "assistant", "timestamp": "2026-01-01T00:00:09Z", "message": {
        "role": "assistant", "model": "model-a", "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}]}}


def write_session(root: Path, sid: str = "s1") -> Path:
    """A session that edits a file, fails a command, and has a helper that does both too."""
    path = root / "demo" / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in [
        _user("/clear"), _user("fix the parser"),
        _call("t1", "Edit", file_path="/work/demo/src/parser.py"),
        _result("t1", "ok", filePath="/work/demo/src/parser.py", structuredPatch=[{}]),
        _user("now test it"),
        _call("t2", "Bash", command="make test"),
        _result("t2", "Exit code 2\nrunning\nno rule to make target", error=True),
        _call("t3", "Bash", command="make check"), _result("t3", "fine"),
        _says("The check passes now."),
    ]))
    helper = path.with_suffix("") / "subagents" / "agent-h1.jsonl"
    helper.parent.mkdir(parents=True)
    helper.write_text("\n".join(json.dumps({**r, "isSidechain": True}) for r in [
        _user("update the docs"),
        _call("h1", "Write", file_path="/work/demo/docs/guide.md"),
        _result("h1", "ok", filePath="/work/demo/docs/guide.md", type="create"),
        _call("h3", "Edit", file_path="/work/demo/docs/plain.md"),
        {k: v for k, v in _result("h3", "ok").items() if k != "toolUseResult"},
        _call("h2", "Bash", command="make docs"), _result("h2", "Exit code 1\nmissing theme", error=True),
    ]))
    helper.with_name("agent-h1.meta.json").write_text(json.dumps({"description": "Docs helper"}))
    return path


class ActionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_actions_carry_turn_state_and_helper(self):
        found = session_actions(parse_claude(write_session(self.root)))
        self.assertEqual(
            [(a.kind, a.text, a.state, a.turn, a.exit_code, a.helper) for a in found], [
                ("file", "/work/demo/src/parser.py", "ok", 2, None, ""),
                ("command", "make test", "error", 3, 2, ""),
                ("command", "make check", "ok", 3, None, ""),
                ("file", "/work/demo/docs/guide.md", "ok", None, None, "Docs helper"),
                ("file", "/work/demo/docs/plain.md", "ok", None, None, "Docs helper"),
                ("command", "make docs", "error", None, 1, "Docs helper"),
            ])

    def test_copilot_cli_edits_and_refusals(self):
        def store(name, *events):
            path = self.root / "session-state" / name / "events.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(json.dumps(e) for e in [
                {"type": "session.start", "data": {"sessionId": name}},
                {"type": "user.message", "data": {"content": "hello"}}, *events]))

        store("closed", {"type": "session.shutdown", "data": {"codeChanges": {"filesModified": ["/work/a.py"]}}})
        def call(call_id, name, arguments, ok=True):
            return [{"type": "tool.execution_start", "data": {
                        "toolCallId": call_id, "toolName": name, "arguments": arguments}},
                    {"type": "tool.execution_complete", "data": {"toolCallId": call_id, "success": ok}}]

        store("open",
              *call("c1", "edit", {"path": "/work/b.py", "old_str": "a", "new_str": "b"}),
              *call("c2", "create", {"path": "/work/failed.py", "file_text": ""}, ok=False),
              *call("c3", "str_replace_editor", {"command": "view", "path": "/work/viewed.py"}),
              *call("c4", "apply_patch", "*** Begin Patch\n*** Update File: src/c.py\n@@\n-a\n+b\n*** End Patch"),
              {"type": "permission.completed", "data": {
                  "toolCallId": "c5", "result": {"kind": "denied-interactively-by-user"}}},
              *call("c5", "bash", {"command": "rm -r build"}, ok=False))
        found = {i.session.session_id: i.session for i in discover_copilot_cli(self.root)}
        self.assertEqual(found["closed"].edited_files, ["/work/a.py"])
        self.assertEqual([(a.kind, a.text, a.state) for a in session_actions(found["open"])], [
            ("file", "/work/b.py", "ok"), ("file", "src/c.py", "ok"), ("command", "rm -r build", "refused")])
        self.assertIn("## Refused permissions (1)\n\n- turn 1: `rm -r build`",
                      render_session(found["open"], detail="summary"))

    def test_a_codex_call_that_runs_several_commands_keeps_them_all(self):
        def ran(command, status="completed"):
            return {"type": "event_msg", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "command": command, "status": status}}}

        path = self.root / "rollout-x.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in [
            {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                  "content": [{"type": "input_text", "text": "go"}]}},
            {"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "c", "name": "exec",
                                                  "input": "run both"}},
            ran("make one"), ran("make two", "failed"), ran("make three", "declined")]))
        session = parse_codex(path)
        self.assertEqual([(a.text, a.state) for a in session_actions(session)],
                         [("make one", "ok"), ("make two", "error"), ("make three", "refused")])
        self.assertEqual(session.total_tool_calls, 1)

    def test_a_refused_claude_call_is_not_a_failure(self):
        path = self.root / "demo" / "r.jsonl"
        path.parent.mkdir()
        no = "The user doesn't want to proceed with this tool use. The tool use was rejected."
        path.write_text("\n".join(json.dumps(r) for r in [
            _user("go"), _call("a", "Bash", command="make clean"), _result("a", no, error=True),
            _call("b", "WebFetch", url="https://example.test"), _result("b", no, error=True)]))
        found = session_actions(parse_claude(path))
        self.assertEqual([(a.kind, a.state) for a in found], [("command", "refused"), ("tool", "refused")])
        self.assertIn("example.test", found[1].text)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        write_session(Path(tmp.name))
        items = list(discover_claude(Path(tmp.name)))
        patch = mock.patch.object(search, "iter_discover", return_value=items)
        patch.start()
        self.addCleanup(patch.stop)

    def read(self, **kwargs):
        return search.read_session("claude", "s1", detail="summary", **kwargs)

    def test_one_page_account(self):
        result = self.read()
        text = result["content"]
        for expected in (
            "fix the parser", "Last reply: The check passes now.", "`/work/demo/src/parser.py`",
            "`/work/demo/docs/guide.md` (by helper: Docs helper)",
            "- turn 3: `make test` (exit 2): no rule to make target",
            "- helper Docs helper: `make docs` (exit 1): missing theme",
            "- Docs helper: model not recorded", "not recorded by this app",
        ):
            self.assertIn(expected, text)
        self.assertIn("## First request\n\nfix the parser", text)
        self.assertNotIn("make check", text)
        self.assertFalse(result["truncated"])

    def test_max_chars_is_respected_and_turn_options_are_refused(self):
        cut = self.read(max_chars=400)
        self.assertTrue(cut["truncated"])
        self.assertLessEqual(len(cut["content"]), 400)
        for options in ({"last_turns": 1}, {"query": "parser"}, {"page": 1}):
            with self.assertRaises(ValueError):
                self.read(**options)

    def test_an_interrupted_session_says_so(self):
        session = ChatSession("x", "x", 0, "m", [ChatRequest(
            user_text="go", error_code="canceled", error_message="stopped by user", is_incomplete=True,
            response_parts=[ResponsePart("text", text="Halfway there")])])
        text = render_session(session, detail="summary")
        self.assertIn("**Interrupted:** stopped by user", text)
        self.assertIn("Halfway there", text)

    def test_long_lists_are_cut_and_say_so(self):
        session = ChatSession("x", "x", 0, "m", [ChatRequest(
            user_text="go", edited_files=[f"/work/{n}.py" for n in range(40)])])
        self.assertIn("... and 15 more", render_session(session, detail="summary"))


if __name__ == "__main__":
    unittest.main()
