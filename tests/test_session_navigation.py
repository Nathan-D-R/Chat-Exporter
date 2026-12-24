"""Injected text, prose budgets, outline, turn selection, subagents and live updates.

Synthetic sessions only."""

import json
import os
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

from chat_exporter import archive_index, archive_sync, main, mcp_server, search
from chat_exporter.parser import (
    ChatRequest, ChatSession, ResponsePart, SubagentCall, ToolCall, parse_session,
)
from chat_exporter.prompts import display_prompt, prompt_snippet, short_title, title_from_prompts
from chat_exporter.providers import DiscoveredSession, discover_opencode, parse_claude, parse_codex
from chat_exporter.renderer import _MIN_PROSE_CHARS, _prose_limits, render_session
from test_archive import make_claude, make_codex
from test_archive_sync import WINDOW, SyncWorkspace
from test_read_session import _read, _synthetic

PREAMBLE = ("# AGENTS.md instructions for /work/demo\n\n<INSTRUCTIONS>\nPrefer basalt.\n</INSTRUCTIONS>"
            "<environment_context>\n<cwd>/work/demo</cwd>\n</environment_context>")
PLACEHOLDER = "[instructions preamble omitted]"
REVIEW = "The following is the Codex agent history whose request action you are assessing."


def _turn(number, prompt, *texts, tools=()):
    parts = [ResponsePart("text", text=t) for t in texts]
    parts += [ResponsePart("tool_call", tool=t) for t in tools]
    return ChatRequest(request_id=f"r{number}", timestamp_ms=1_775_178_266_000 + number * 1000,
                       user_text=prompt, response_parts=parts)


def _chat(*requests, sid="nav", **kwargs):
    return ChatSession(sid, "Navigation", 1_775_178_266_000, "m", list(requests), "claude", "demo", **kwargs)


def _codex_file(root, name, metas, *prompts):
    rows = [{"type": "session_meta", "payload": {"timestamp": "2026-02-01T00:00:00Z", **m}} for m in metas]
    for prompt in prompts:
        rows.append({"type": "response_item", "timestamp": "2026-02-01T00:00:01Z", "payload": {
            "type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}})
    path = Path(root) / f"rollout-{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path


class InjectedTextTests(unittest.TestCase):
    def test_preamble_is_a_placeholder_below_full(self):
        session = _chat(_turn(1, PREAMBLE, "Understood."), _turn(2, PREAMBLE + "\nPolish the lens", "Done."))
        for level in ("outline", "condensed", "standard"):
            text = render_session(session, detail=level)
            self.assertIn(PLACEHOLDER, text)
            self.assertNotIn("basalt", text)
            self.assertNotIn("environment_context", text)
            self.assertIn("Polish the lens", text)
        self.assertIn("Prefer basalt.", render_session(session, detail="full"))

    def test_text_that_only_mentions_a_wrapper_is_kept(self):
        for text in ("# AGENTS.md instructions are too long, trim them",
                     "Explain <environment_context> to me",
                     "Look at this:\n<system-reminder>x</system-reminder>\nwhy is it here?"):
            self.assertEqual(display_prompt(text), text)

    def test_unclosed_preamble_and_trailing_reminder(self):
        self.assertEqual(display_prompt(PREAMBLE.split("</INST")[0]), PLACEHOLDER)
        self.assertEqual(display_prompt("Fix it\n<system-reminder>note</system-reminder>\n"), "Fix it")

    def test_titles_skip_noise(self):
        paste = '<pasted_content id="ab12">\nRename the widget\nmore\n</pasted_content id="ab12">'
        self.assertEqual(short_title(paste), "Rename the widget")
        self.assertEqual(short_title("7.\n\n" + paste), "Rename the widget")
        self.assertEqual(short_title("42"), "42")
        self.assertEqual(title_from_prompts([PREAMBLE, "/clear", "/model fast", "Plan the trip"]), "Plan the trip")
        self.assertEqual(title_from_prompts(["/clear", "<command-name>/loop</command-name>"
                                             "<command-args>check it</command-args>"]), "/loop check it")
        self.assertEqual(title_from_prompts(["/clear"]), "/clear")
        self.assertEqual(title_from_prompts([PREAMBLE]), "")
        for real in ("/model/lens.py is broken", "/plan the garden", "/status of the build is red"):
            self.assertEqual(short_title(real), real)

    def test_copilot_titles_skip_noise_too(self):
        record = {"kind": 0, "v": {"sessionId": "x", "requests": [
            {"message": {"text": "/clear"}}, {"message": {"text": PREAMBLE + "\n# Sort the shelf"}}]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            path.write_text(json.dumps(record))
            self.assertEqual(parse_session(path).title, "Sort the shelf")

    def test_snippet_drops_paste_markers(self):
        self.assertEqual(prompt_snippet('<pasted_content id="1">\nhello\n</pasted_content id="1">'), "hello")


class SubagentDetectionTests(unittest.TestCase):
    def test_codex_markers_and_opening_prompt(self):
        cases = [
            ({"id": "a", "source": {"subagent": {"other": "guardian"}}}, "go", True),
            ({"id": "a", "thread_source": "subagent"}, "go", True),
            ({"id": "a", "source": "cli"}, REVIEW, True),
            ({"id": "a", "source": "vscode"}, "go", False),
            ({"id": "a", "source": "cli"}, f"What does '{REVIEW}' mean?", False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for meta, prompt, expected in cases:
                session = parse_codex(_codex_file(tmp, "a", [meta], PREAMBLE, prompt))
                self.assertIs(session.is_subagent, expected, (meta, prompt))

    def test_the_opening_prompt_is_recognized_for_any_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            for prompt, expected in (("You are a subagent spawned by another session.\nGo.", True), ("Go.", False)):
                path = make_claude(Path(tmp), "p", "s", prompt, "ok")
                self.assertIs(parse_claude(path, {}).is_subagent, expected)

    def test_a_forked_subagent_keeps_its_own_identity(self):
        child = {"id": "child", "cwd": "/work/one", "source": {"subagent": {"thread_spawn": {}}}}
        parent = {"id": "parent", "cwd": "/work/two", "source": "cli"}
        with tempfile.TemporaryDirectory() as tmp:
            session = parse_codex(_codex_file(tmp, "child", [child, parent], "go"))
        self.assertEqual((session.session_id, session.workspace, session.is_subagent), ("child", "one", True))

    def test_opencode_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            storage = Path(tmp) / "storage"
            for sid, extra in (("top", {}), ("kid", {"parentID": "top"})):
                for folder, name, body in (
                    (f"session/p", sid, {"id": sid, "title": sid, "directory": "/work/demo", **extra}),
                    (f"message/{sid}", f"m-{sid}", {"id": f"m-{sid}", "role": "user", "time": {"created": 1}}),
                    (f"part/m-{sid}", f"p-{sid}", {"type": "text", "text": "hello"}),
                ):
                    path = storage / folder / f"{name}.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(body))
            found = {i.session.session_id: i.session.is_subagent for i in discover_opencode(Path(tmp))}
        self.assertEqual(found, {"top": False, "kid": True})


class SubagentFilterTests(SyncWorkspace):
    def test_live_search_hides_and_counts_them(self):
        items = [DiscoveredSession("claude", "demo", Path(f"{sid}.jsonl"),
                                   _chat(_turn(1, "quartz"), sid=sid, is_subagent=sub))
                 for sid, sub in (("person", False), ("agent", True))]
        for query in ("", "quartz"):
            hidden = search.search_discovered(items, query, include_subagents=False)
            self.assertEqual(self.ids(hidden), {"person"})
            self.assertEqual((hidden["hidden_subagents"], hidden["matching_sessions"]), (1, 1))
            shown = search.search_discovered(items, query)
            self.assertEqual({h["session_id"]: h["is_subagent"] for h in shown["results"]},
                             {"person": False, "agent": True})

    def test_archive_search_is_not_crowded_out(self):
        make_codex(self.codex, "person", "quartz question", "answer")
        for n in range(5):
            _codex_file(self.codex, f"a{n}", [{"id": f"a{n}", "timestamp": "2026-03-01T00:00:00Z",
                                               "source": {"subagent": "review"}}], "quartz check")
        for query in ("", "quartz"):
            found, _ = self.search(query, limit=2)
            self.assertEqual(self.ids(found), {"person"})
            self.assertEqual((found["hidden_subagents"], found["matching_sessions"]), (5, 1))
            everything, _ = self.search(query, limit=20, include_subagents=True)
            self.assertEqual(sum(h["is_subagent"] for h in everything["results"]), 5)
            self.assertEqual(everything["hidden_subagents"], 0)

    def test_an_index_from_an_older_version_is_upgraded_by_the_next_sync(self):
        _codex_file(self.codex, "a", [{"id": "a", "source": {"subagent": "review"}}], "quartz check")
        archive_sync.sync_archive()
        index = archive_index.index_path(self.default_root)
        with closing(sqlite3.connect(index)) as db:
            db.execute("ALTER TABLE sessions DROP COLUMN is_subagent")
            db.execute("UPDATE sessions SET title = 'old title'")
            db.execute("DELETE FROM meta WHERE key = 'index_version'")
            db.commit()
        index.rename(self.default_root / "index.sqlite")  # what versions with a single index called it
        old, _ = self.search(sync=False)  # still readable before the upgrade
        self.assertEqual([h["title"] for h in old["results"]], ["old title"])
        self.assertTrue(archive_index.index_outdated(self.default_root))
        archive_sync.sync_archive(cooldown=0)
        self.assertFalse(archive_index.index_outdated(self.default_root))
        new, _ = self.search(include_subagents=True)
        self.assertEqual([(h["title"], h["is_subagent"]) for h in new["results"]], [("quartz check", True)])
        self.assertEqual(archive_sync.sync_archive(cooldown=0).indexed, 0)


    def test_a_version_change_alone_reindexes_and_resumes(self):
        for n in range(3):
            make_claude(self.claude, "p", f"s{n}", f"quartz {n}", "answer", days=n + 1)
        archive_sync.sync_archive()
        old_index = archive_index.index_path(self.default_root)
        with closing(sqlite3.connect(old_index)) as db:
            db.execute("UPDATE sessions SET title = 'old title'")
            db.commit()
        before = old_index.read_bytes()
        with mock.patch.object(archive_index, "INDEX_VERSION", "99"):
            self.assertEqual(archive_sync.sync_archive(cooldown=0, budget=1e-9).indexed, 1)
            self.assertTrue(archive_index.index_outdated(self.default_root))
            found = archive_index.search_index(self.default_root, [])  # the old index answers meanwhile
            self.assertEqual([h["title"] for h in found["results"]], ["old title"] * 3)
            self.assertEqual(archive_sync.sync_archive(cooldown=0).indexed, 2)
            self.assertFalse(archive_index.index_outdated(self.default_root))
            titles = {h["title"] for h in archive_index.search_index(self.default_root, [])["results"]}
        self.assertEqual(old_index.read_bytes(), before)  # and is left for the version that uses it
        self.assertEqual(titles, {"quartz 0", "quartz 1", "quartz 2"})

    def test_excluding_thousands_of_sessions(self):
        make_claude(self.claude, "p", "keep", "quartz", "answer")
        make_claude(self.claude, "p", "drop", "quartz", "answer")
        archive_sync.sync_archive()
        skip = [("desk", "claude", f"x{n}") for n in range(5000)] + [("desk", "claude", "drop")]
        for terms in ([], ["quartz"]):
            found = archive_index.search_index(self.default_root, terms, exclude=skip, include_subagents=False)
            self.assertEqual([h["session_id"] for h in found["results"]], ["keep"])
            self.assertEqual((found["matching_sessions"], found["hidden_subagents"]), (1, 0))


class ProseBudgetTests(unittest.TestCase):
    def test_final_reply_survives_narration(self):
        narration = [f"Now checking part {n}." for n in range(30)]
        final = "The verdict: " + "every shelf holds. " * 80 + "END"
        text = render_session(_chat(_turn(1, "go", *narration, final)), detail="condensed",
                              max_assistant_chars=2000)
        self.assertIn(final, text)
        self.assertNotIn("characters left out", text)
        self.assertIn("Now checking part 29.", text)  # the latest narration is kept
        self.assertNotIn("Now checking part 0.", text)
        self.assertRegex(text, r"\[\d+ other assistant messages omitted\]")

    def test_limits(self):
        self.assertEqual(_prose_limits([10, 20], 100), [10, 20])
        self.assertEqual(_prose_limits([50, 900], 1000), [50, 900])
        self.assertEqual(_prose_limits([40, 5000], 1000), [40, 960])  # short text takes its length only
        self.assertEqual(_prose_limits([3000, 800], 1000), [200, 800])  # the final reply is whole
        self.assertEqual(_prose_limits([3000, 800, 5], 1000), [195, 800, 5])  # not the sign-off
        self.assertEqual(_prose_limits([3000, 9000], 1000), [250, 750])
        self.assertEqual(_prose_limits([500], 40), [40])
        for lengths in ([7] * 400 + [90], [300] * 50, [1, 99, 100, 101, 5000, 3]):
            for budget in (1, 40, 333, 2000):
                limits = _prose_limits(lengths, budget)
                self.assertEqual(len(limits), len(lengths))
                self.assertLessEqual(sum(limits), max(budget, 0) if sum(lengths) > budget else sum(lengths))
                self.assertTrue(all(0 <= g <= size for g, size in zip(limits, lengths)))
                cut = [g for g, size in zip(limits, lengths) if 0 < g < size]
                self.assertLessEqual(sum(g < _MIN_PROSE_CHARS for g in cut), 1)  # the final reply at most


class OutlineTests(unittest.TestCase):
    def test_line_content(self):
        tools = [ToolCall(name="Bash", command="ls"), ToolCall(name="Read"),
                 ToolCall(name="Agent", subagent=SubagentCall(description="scan"))]
        final = "The lens is polished and " + "shiny " * 60
        session = _chat(_turn(1, "Polish\nthe lens", "Looking.", final, "Bye.", tools=tools), _turn(2, "thanks"))
        lines = [l for l in render_session(session, detail="outline").splitlines() if " | " in l]
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^1\. \d{4}-\d\d-\d\d \d\d:\d\d \| User: Polish the lens \| "
                                   r"Assistant: The lens is polished .*\.\.\. \| updates: 3, tools: 2, subagents: 1$")
        self.assertIn("(no reply) | updates: 0, tools: 0, subagents: 0", lines[1])

    def test_fifty_long_turns_fit_in_one_call(self):
        requests = [_turn(n, "question " * 200, "answer " * 500) for n in range(1, 51)]
        result = _read(_chat(*requests), detail="outline")
        self.assertEqual((result["pages"], result["truncated"]), (1, False))
        self.assertIn("\n50. ", result["content"])

    def test_numbers_match_condensed_with_notifications(self):
        note = _turn(2, "<task-notification><summary>job</summary></task-notification>", "noted")
        note.is_notification = True
        session = _chat(_turn(1, "a", "b"), note, _turn(3, "last one", "c"))
        self.assertIn("\n2. ", render_session(session, detail="outline"))
        self.assertRegex(render_session(session, detail="outline"), r"2\. [^|]+\| User: last one")


class TurnSelectionTests(unittest.TestCase):
    def numbers(self, result):
        import re
        return [int(n) for n in re.findall(r"### Turn (\d+)", result["content"])]

    def test_ranges(self):
        session = _synthetic(10, size=5)
        cases = [({"last_turns": 3}, [8, 9, 10]), ({"last_turns": 99}, list(range(1, 11))),
                 ({"start_turn": 4, "end_turn": 6}, [4, 5, 6]), ({"start_turn": 9}, [9, 10]),
                 ({"end_turn": 2}, [1, 2]), ({"start_turn": 9, "end_turn": 50}, [9, 10])]
        for level in ("condensed", "standard", "full"):
            for kwargs, expected in cases:
                result = _read(session, detail=level, **kwargs)
                self.assertEqual(self.numbers(result), expected, (level, kwargs))
                self.assertEqual((result["selected_turns"], result["total_turns"]), (expected, 10))
        self.assertNotIn("selected_turns", _read(session))

    def test_bad_ranges(self):
        session = _synthetic(3, size=5)
        for kwargs in ({"last_turns": 0}, {"start_turn": 0}, {"end_turn": -1}, {"start_turn": 3, "end_turn": 2},
                       {"start_turn": 4}, {"last_turns": 1, "start_turn": 1}, {"query": "?!"}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                _read(session, **kwargs)

    def test_paging_applies_to_the_selection(self):
        session = _synthetic(12)
        first = _read(session, max_chars=3_000, start_turn=3, end_turn=8)
        seen = []
        for page in range(first["pages"]):
            seen = self.numbers(_read(session, max_chars=3_000, start_turn=3, end_turn=8, page=page)) + seen
        self.assertGreater(first["pages"], 1)
        self.assertEqual(seen, list(range(3, 9)))

    def test_query(self):
        tool = ToolCall(name="Bash", command="grep feldspar", output="olivine")
        session = _chat(_turn(1, PREAMBLE, "ok"), _turn(2, "Quartz lens?", "Yes"),
                        _turn(3, "next", "the quartz is polished", tools=[tool]), _turn(4, "bye", "bye"))

        def chosen(query, **kwargs):
            return _read(session, query=query, **kwargs)["selected_turns"]

        self.assertEqual(chosen("quartz"), [2, 3])
        self.assertEqual(chosen("QUARTZ polished"), [3])
        self.assertEqual(chosen("quartz", last_turns=2), [3])
        self.assertEqual(chosen("basalt"), [])  # only in the injected preamble
        self.assertEqual((chosen("feldspar"), chosen("feldspar", detail="standard")), ([], [3]))
        self.assertEqual((chosen("olivine", detail="standard"), chosen("olivine", detail="full")), ([], [3]))
        spread = _read(session, query="lens polished")
        self.assertEqual(spread["selected_turns"], [2, 3])
        self.assertIn("matching some words", spread["content"])
        self.assertIn('No turn matches "basalt"', _read(session, query="basalt")["content"])
        self.assertEqual(self.numbers(_read(session, query="quartz")), [2, 3])

    def test_query_finds_background_task_results(self):
        note = _turn(2, "<task-notification><status>completed</status><summary>Agent done</summary>"
                        "<result>" + "filler " * 60 + "found zircon</result></task-notification>", "noted")
        note.is_notification = True
        session = _chat(_turn(1, "go", "started"), note, _turn(3, "bye", "bye"))
        self.assertEqual(_read(session, query="zircon")["selected_turns"], [1])
        self.assertEqual(_read(session, query="notification")["selected_turns"], [])  # only a tag name

    def test_repeat_pointers_only_name_shown_turns(self):
        same = "This paragraph is long enough to be replaced by a pointer when repeated."
        session = _chat(_turn(1, "a", same), _turn(2, "b", same), _turn(3, "c", same))
        content = _read(session, start_turn=2)["content"]
        self.assertIn(same, content)
        self.assertIn("[repeated from turn 2]", content)
        self.assertNotIn("turn 1]", content)

    def test_mcp_tool_and_cli_pass_the_options_on(self):
        with mock.patch.object(mcp_server, "read_session", return_value={}) as read:
            mcp_server.read_chat_session("claude", "s", detail="outline", start_turn=2, end_turn=3, query="q")
        sent = read.call_args.kwargs
        self.assertEqual((sent["detail"], sent["start_turn"], sent["end_turn"], sent["query"]),
                         ("outline", 2, 3, "q"))
        fake = {"content": "", "truncated": False}
        with mock.patch.object(main, "read_session", return_value=fake) as read:
            main._run_read_cmd(["claude", "s", "--detail", "outline", "--last-turns", "2"])
        self.assertEqual((read.call_args.kwargs["detail"], read.call_args.kwargs["last_turns"]), ("outline", 2))


class RecentLiveSessionTests(SyncWorkspace):
    """Searches inside the sync cooldown."""

    def setUp(self):
        super().setUp()
        os.environ[archive_sync.COOLDOWN_ENV] = str(WINDOW)
        make_claude(self.claude, "proj-a", "old", "quartz question", "granite answer")
        make_claude(self.claude, "proj-a", "idle", "quartz idle", "granite answer")
        self.search()  # the sync that starts the cooldown

    def grow(self, sid, text):
        with (self.claude / "proj-a" / f"{sid}.jsonl").open("a") as stream:
            stream.write("\n" + json.dumps({"type": "user", "timestamp": "2026-01-01T00:01:00Z",
                                            "message": {"role": "user", "content": text}}))

    def test_a_new_session_is_found(self):
        make_claude(self.claude, "proj-b", "new", "quartz newcomer", "answer", days=0)
        make_codex(self.codex, "newcodex", "quartz codex", "answer", days=0)
        for query in ("quartz", ""):
            result, discover = self.search(query)
            self.assertEqual(result["archive"]["sync"]["status"], "cooldown")
            self.assertEqual({h["session_id"]: h["origin"] for h in result["results"]},
                             {"new": "live", "newcodex": "live", "old": "archive", "idle": "archive"})
            self.assertEqual((result["searched_sessions"], result["matching_sessions"]), (4, 4))
            self.assertEqual(result["archive"]["newer_live_sessions"], 2)
            self.assertEqual(discover.call_args[0][0], {"agy", "opencode"})  # no full live scan

    def test_a_grown_session_replaces_its_archived_copy(self):
        self.grow("old", "a feldspar afterthought")
        result, _ = self.search("feldspar")
        self.assertEqual([(h["session_id"], h["origin"]) for h in result["results"]], [("old", "live")])
        both, _ = self.search("quartz")
        self.assertEqual(sorted((h["session_id"], h["origin"]) for h in both["results"]),
                         [("idle", "archive"), ("old", "live")])
        self.assertEqual((both["searched_sessions"], both["matching_sessions"]), (2, 2))

    def test_only_changed_files_are_parsed(self):
        with mock.patch.object(search.StoreParser, "parse", autospec=True,
                               side_effect=search.StoreParser.parse) as parsed:
            result, _ = self.search()
            self.assertEqual(parsed.call_count, 0)
            self.assertNotIn("newer_live_sessions", result["archive"])
            os.utime(self.claude / "proj-a" / "idle.jsonl", (time.time(),) * 2)
            self.search()
            self.assertEqual(parsed.call_count, 1)

    def test_filters_still_apply(self):
        make_claude(self.claude, "proj-b", "new", "quartz newcomer", "answer", days=0)
        self.assertEqual(self.ids(self.search(providers=["codex"])[0]), set())
        self.assertEqual(self.ids(self.search(workspace="proj-b")[0]), {"new"})
        self.assertEqual(self.ids(self.search(host="elsewhere")[0]), set())
        self.assertNotIn("new", self.ids(self.search(include_live=False)[0]))
        self.assertNotIn("new", self.ids(self.search(sync=False)[0]))

    def test_an_unreadable_new_file_does_not_break_the_search(self):
        make_claude(self.claude, "proj-b", "new", "quartz newcomer", "answer", days=0)
        with mock.patch.object(search.StoreParser, "parse", side_effect=ValueError("half-written")):
            result, _ = self.search()
        self.assertEqual(self.ids(result), {"old", "idle"})
        self.assertEqual(result["source_errors"], 1)

    def test_instructions_no_longer_mention_the_toggle(self):
        self.assertNotIn("include_archive=False", mcp_server.mcp.instructions)


if __name__ == "__main__":
    unittest.main()
