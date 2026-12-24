"""How replies are shortened, dated and labelled in a transcript, and what a search says about itself."""

import json
import os
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from chat_exporter import archive, archive_index, archive_sync, search
from chat_exporter.parser import ChatRequest, ChatSession, ResponsePart
from chat_exporter.providers import discover_agy, parse_claude, parse_codex
from chat_exporter.renderer import _bound_middle, render_session
from test_archive import make_claude
from test_archive_sync import SyncWorkspace
from test_providers import _field
from test_read_session import _read


def _chat(*texts, times=()):
    parts = [ResponsePart("text", text=t, timestamp_ms=(times or [0] * len(texts))[i]) for i, t in enumerate(texts)]
    return ChatSession("s", "Shelves", 1, "m", [ChatRequest(user_text="go", response_parts=parts)], "claude", "demo")


class ShorteningTests(unittest.TestCase):
    def test_cuts_fall_at_natural_breaks_and_the_count_is_exact(self):
        sentences = " ".join(f"Shelf number {n} holds jars." for n in range(200))
        paragraphs = "\n\n".join(f"Paragraph {n} is about jars and lids." for n in range(200))
        for text in (sentences, paragraphs, "word " * 900, "x" * 4000, "| a | b |\n" * 400):
            for limit in (90, 200, 777, 2000):
                cut = _bound_middle(text, limit)
                self.assertLessEqual(len(cut), limit)
                head, count, tail = re.fullmatch(r"(.*)\n\n\[\.\.\. ([\d,]+) characters left out \.\.\.\]\n\n(.*)",
                                                 cut, re.S).groups()
                self.assertTrue(text.startswith(head) and text.rstrip().endswith(tail))
                self.assertEqual(int(count.replace(",", "")), len(text) - len(head) - len(tail))
                if " " in text:  # no word is cut in two
                    self.assertTrue(text[len(head)].isspace(), (limit, head[-20:]))
                    self.assertTrue(text.rstrip()[-len(tail) - 1].isspace(), (limit, tail[:20]))
        self.assertTrue(_bound_middle(sentences, 777).split("\n")[0].endswith("."))
        self.assertRegex(_bound_middle(paragraphs, 777).split("...]\n\n")[1], r"^Paragraph \d+ is")
        self.assertEqual(_bound_middle("short", 100), "short")
        for limit in (1, 20, 60):
            self.assertLessEqual(len(_bound_middle("x" * 500, limit)), limit)

    def test_the_result_lists_the_shortened_turns_it_shows(self):
        session = _chat("brief")
        session.requests += _chat("long words here. " * 400).requests + _chat("brief too").requests
        for request in session.requests:
            request.user_text = "go"
        self.assertEqual(_read(session)["shortened_turns"], [2])
        self.assertEqual(_read(session, detail="standard", start_turn=2)["shortened_turns"], [2])
        self.assertEqual(_read(session, last_turns=1)["shortened_turns"], [])
        self.assertEqual(_read(session, max_assistant_chars=0)["shortened_turns"], [])
        self.assertNotIn("shortened_turns", _read(session, detail="full"))

    def test_tables_and_lists_keep_their_lines(self):
        table = "| jar | lid |\n|---|---|\n| a   | b |"
        nested = "- one\n  - two\n- three"
        text = render_session(_chat(f"Here:\n\n{table}\n\n{nested}"), detail="condensed")
        self.assertIn("| jar | lid |\n|---|---|\n| a | b |", text)
        self.assertIn(nested, text)

    def test_each_update_has_its_time(self):
        day = 86_400_000
        session = _chat("First.", "Second.", times=[20_000 * day, 20_001 * day])
        text = render_session(session, detail="condensed")
        self.assertEqual(len(re.findall(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d\]\n(?:First|Second)\.$", text, re.M)), 2)
        self.assertIn("updates: 2,", render_session(session, detail="outline"))
        self.assertNotRegex(render_session(_chat("First."), detail="condensed"), r"(?m)^\[")


class ClaudeRecordTests(unittest.TestCase):
    def parse(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s1.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            return parse_claude(path)

    def test_a_launched_agent_is_started_not_ok(self):
        def call(sid, status, text):
            return [
                {"type": "assistant", "timestamp": "2026-01-01T00:01:00Z", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "id": sid, "name": "Agent", "input": {"description": f"count {sid}"}}]}},
                {"type": "user", "timestamp": "2026-01-01T00:01:01Z", "toolUseResult": {"agentId": sid, "status": status},
                 "message": {"role": "user", "content": [
                     {"type": "tool_result", "tool_use_id": sid, "content": text}]}}]
        session = self.parse([
            {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"role": "user", "content": "count"}},
            *call("jars", "async_launched", "Launched. Internal text."), *call("lids", "completed", "Nine lids.")])
        text = render_session(session, detail="condensed")
        self.assertIn("- [subagent started] count jars\n", text)
        self.assertNotIn("Internal text", text)
        self.assertIn("- [subagent ok] count lids -- Nine lids.", text)

    def test_a_continued_session_does_not_go_back_in_time(self):
        def said(role, when, text, **extra):
            return {"type": role, "timestamp": when, "message": {"role": role, "content": text}, **extra}
        session = self.parse([
            said("user", "2026-01-01T10:00:00Z", "one"), said("assistant", "2026-01-01T10:09:00Z", "ok"),
            said("user", "2026-01-01T09:50:00Z", "This session is being continued", isCompactSummary=True),
            said("assistant", "2026-01-01T10:12:00Z", "resumed")])
        first, second = session.requests
        self.assertEqual(second.timestamp_ms, first.timestamp_ms + 9 * 60_000)
        self.assertEqual(second.total_elapsed_ms, 3 * 60_000)

    def test_a_codex_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-1.jsonl"
            path.write_text("\n".join(json.dumps({"type": "response_item", "timestamp": "2026-01-01T00:00:00Z",
                                                  "payload": p}) for p in [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "count"}]},
                {"type": "function_call", "call_id": "c", "name": "spawn_agent", "arguments": '{"task_name": "jars"}'},
                {"type": "function_call_output", "call_id": "c", "output": '{"agent_id": "a1"}'},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Started."}]}]))
            text = render_session(parse_codex(path), detail="condensed")
            failed = path.read_text().replace(json.dumps('{"agent_id": "a1"}'), '"spawn failed: too many agents"')
            path.write_text(failed)
            refused = render_session(parse_codex(path), detail="condensed")
        self.assertIn("- [subagent started] jars\n", text)
        self.assertNotIn("started]", refused)
        self.assertIn("spawn failed: too many agents", refused)
        self.assertRegex(text, r"\[\d{4}-\d\d-\d\d \d\d:\d\d\]\nStarted\.")


class AgyRecordTests(unittest.TestCase):
    def test_replies_hooks_and_messages_are_told_apart(self):
        def system(kind, title, text):
            return _field(114, _field(1, text) + _field(2, _field(1, title)) + _field(3, kind))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "conversations").mkdir()
            logs = root / "brain" / "c1" / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            with closing(sqlite3.connect(root / "conversations" / "c1.db")) as db:
                db.execute("create table steps (idx integer, step_type integer, step_payload blob)")
                db.executemany("insert into steps values (?,?,?)", [
                    (0, 14, _field(19, _field(2, b"count the jars"))),
                    (1, 101, system(b"hook_json_PreInvocation", b"Hook", b"INJECTED RULES")),
                    (2, 15, _field(20, _field(3, b"thinking"))),
                    (3, 132, b"\xff\xff not a message"),
                    (4, 15, _field(20, _field(1, "Nine jars \u2713".encode()))),
                    (5, 101, system(b"agent_message", b"Message from Lid Counter", b"Four lids. " + b"Counted twice. " * 30 + b"END")),
                    (6, 15, _field(20, _field(1, b"And four lids."))),
                    (7, 15, b"\x08"),  # cut short
                ])
                db.commit()
            with closing(sqlite3.connect(root / "conversation_summaries.db")) as db:
                db.execute("create table conversation_summaries (conversation_id, title, last_user_input_time, workspace_uris)")
                db.execute("insert into conversation_summaries values ('c1','Jars','2026-01-01T05:00:00Z','[\"file:///work/demo\"]')")
                db.commit()
            (logs / "transcript.jsonl").write_text("\n".join(
                json.dumps({"type": kind, "step_index": step, "created_at": f"2026-01-01T04:{minute}:00Z"})
                for kind, step, minute in (("USER_INPUT", 0, 30), ("PLANNER_RESPONSE", 4, 31),
                                           ("SYSTEM_MESSAGE", 5, 40), ("PLANNER_RESPONSE", 6, 41))))
            session = next(iter(discover_agy(root))).session
        text = render_session(session, detail="condensed")
        self.assertNotIn("INJECTED RULES", text)
        self.assertIn("Nine jars \u2713", text)
        self.assertIn("- [background task message] Message from Lid Counter -- Four lids. Counted", text)
        full = _read(session, detail="full")["content"]
        self.assertIn("Counted twice. END", full)
        self.assertIn("more characters truncated]", _read(session, detail="full", max_tool_output=100)["content"])
        self.assertEqual((session.turn_count, session.title), (1, "Jars"))
        self.assertEqual(session.created_at.isoformat(), "2026-01-01T04:30:00+00:00")
        self.assertEqual(session.last_activity_at.isoformat(), "2026-01-01T04:41:00+00:00")
        self.assertRegex(render_session(session, detail="outline"), r"Assistant: And four lids\. \| updates: 2")


class SearchResponseTests(SyncWorkspace):
    def test_the_asking_session_is_marked(self):
        make_claude(self.claude, "p", "asking", "quartz", "ok", days=0)
        make_claude(self.claude, "p", "other", "quartz", "ok", days=0)
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_SESSION_ID": "asking"}):
            hits = self.search("quartz")[0]["results"]
        self.assertEqual({h["session_id"]: h.get("is_current_session") for h in hits}, {"asking": True, "other": None})

    def test_a_sync_rereads_a_store_copied_in_by_hand_when_its_parser_changed(self):
        make_claude(self.claude, "p", "s1", "quartz", "ok", days=0)
        root = self.default_root
        archive_sync.sync_archive(cooldown=0)
        store = root / "raw" / "laptop" / "agy"
        (store / "conversations").mkdir(parents=True)
        with closing(sqlite3.connect(store / "conversations" / "c1.db")) as db:
            db.execute("create table steps (idx integer, step_type integer, step_payload blob)")
            db.executemany("insert into steps values (?,?,?)", [
                (0, 14, _field(19, _field(2, b"count"))), (1, 15, _field(20, _field(1, b"nine jars")))])
            db.commit()
        with mock.patch.object(archive_index, "_BULK_PARSER", 1):
            archive_index.build_index(root)
        self.assertEqual(archive_index.unread_sources(root), ["laptop/agy"])
        archive_sync.sync_archive(cooldown=0)
        self.assertEqual(archive_index.unread_sources(root), [])

    def test_a_missing_archive_is_explained_once(self):
        gone = Path(self._tmp.name) / "gone"
        with mock.patch.dict(os.environ, {archive.ARCHIVE_ENV: str(gone)}):
            with mock.patch.object(search, "iter_discover", return_value=[]):
                info = search.search_history("quartz")["archive"]
        self.assertEqual(info["status"], "unavailable")
        self.assertEqual(json.dumps(info).count("does not exist"), 1)


if __name__ == "__main__":
    unittest.main()
