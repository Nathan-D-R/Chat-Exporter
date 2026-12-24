"""Finding sessions by the files they changed and the commands they ran."""

import contextlib
import io
import json
import sqlite3
import unittest
from contextlib import closing
from unittest import mock

from chat_exporter import archive, archive_index, archive_sync, main, mcp_server, search, usage
from chat_exporter.actions import ActionFilter, match_key
from test_archive import make_claude
from test_archive_sync import SyncWorkspace
from test_summary import write_session


class ActionSearchTests(SyncWorkspace):
    def setUp(self):
        super().setUp()
        write_session(self.claude)
        make_claude(self.claude, "other", "s2", "list things", "ok", days=0)  # runs `ls`, changes nothing

    def find(self, query="", **wanted):
        """Search the archive and a plain live scan; both must give the same answer."""
        actions = ActionFilter(**wanted)
        archived, _ = self.search(query, actions=actions)
        items = search.iter_discover({"claude"}, roots={"claude": self.claude})
        live = search.search_discovered(items, query, actions=actions)
        self.assertEqual({h["origin"] for h in archived["results"]} - {"archive"}, set())
        self.assertEqual([(h["session_id"], h["matched_actions"]) for h in archived["results"]],
                         [(h["session_id"], h["matched_actions"]) for h in live["results"]])
        self.assertEqual(archived["matching_sessions"], live["matching_sessions"])
        self.assertEqual(archived["searched_sessions"], live["searched_sessions"])
        return {h["session_id"]: h["matched_actions"] for h in archived["results"]}

    def test_by_changed_file(self):
        self.assertEqual(self.find(file="SRC\\parser.py"), {"s1": [
            {"kind": "file", "text": "/work/demo/src/parser.py", "turn": 2}]})
        self.assertEqual(self.find(file="guide.md")["s1"][0]["helper"], "Docs helper")
        self.assertEqual(self.find(file="missing.py"), {})

    def test_by_command_and_failure(self):
        self.assertEqual(set(self.find(command="ls")), {"s2"})
        self.assertEqual([a["text"] for a in self.find(command="make")["s1"]], ["make test", "make check", "make docs"])
        failed = self.find(command="make", failed=True)["s1"]
        self.assertEqual([(a["text"], a["exit_code"], a["detail"]) for a in failed],
                         [("make test", 2, "no rule to make target"), ("make docs", 1, "missing theme")])
        self.assertEqual(self.find(command="make check", failed=True), {})
        self.assertEqual(set(self.find(failed=True)), {"s1"})

    def test_conditions_combine_with_each_other_and_with_words(self):
        self.assertEqual(set(self.find(file="parser.py", command="make")), {"s1"})
        self.assertEqual(self.find(file="parser.py", command="ls"), {})
        self.assertEqual(set(self.find("fix parser", command="make")), {"s1"})
        self.assertEqual(self.find("picnic", command="make"), {})

    def test_results_have_no_actions_unless_asked(self):
        result, _ = self.search("parser")
        self.assertNotIn("matched_actions", result["results"][0])

    def test_matching_ignores_case_slashes_and_spacing(self):
        self.assertEqual(match_key("Git  Push\n C:\\Work"), "git push c:/work")

    def test_surfaces(self):
        with mock.patch.object(search, "iter_discover", return_value=[]):
            self.assertEqual(self.ids(mcp_server.search_chat_history(edited_file="parser.py")), {"s1"})
            self.assertEqual(self.ids(mcp_server.search_chat_history(command_failed=True)), {"s1"})
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main._run_search_cmd(["--command", "make test"])
        self.assertIn("turn 3: command make test [failed]", out.getvalue())

    def test_an_index_from_an_older_version_is_reported_then_upgraded(self):
        self.search("parser")
        index = archive_index.index_path(self.default_root)
        with closing(sqlite3.connect(index)) as db:
            db.execute("DROP TABLE actions")
            db.commit()
        index.rename(self.default_root / "index.sqlite")
        old, _ = self.search("", actions=ActionFilter(command="make"), sync=False)
        self.assertEqual(self.ids(old), set())
        self.assertIn("may be missing", old["archive"]["note"])
        done = archive_sync.sync_archive(force=True)
        self.assertEqual((done.status, done.problems), ("synced", []))
        new, _ = self.search("", actions=ActionFilter(command="make"))
        self.assertEqual(self.ids(new), {"s1"})
        self.assertNotIn("note", new["archive"])

    def test_a_chat_copied_in_by_another_version_is_indexed_even_inside_the_cooldown(self):
        self.search("parser")
        make_claude(self.claude, "p", "s3", "parser again", "ok", days=0)
        archive.ingest(self.default_root, "desk", ["claude"], {"claude": self.claude})  # copies, does not index
        found, _ = self.search("again")
        self.assertEqual(self.ids(found), {"s3"})

    def test_a_version_with_a_single_index_is_told_to_look_for_new_files(self):
        self.search("parser")
        legacy = self.default_root / "sync-desk.json"
        legacy.write_text(json.dumps({"status": "synced", "complete": True, "index_pending": False}))
        archive_sync.sync_archive(force=True)
        self.assertFalse(json.loads(legacy.read_text())["index_pending"])  # nothing was copied
        make_claude(self.claude, "p", "s3", "parser again", "ok", days=0)
        archive_sync.sync_archive(force=True)
        self.assertTrue(json.loads(legacy.read_text())["index_pending"])

    def test_counts_do_not_double_while_the_archive_is_incomplete(self):
        self.search("parser")
        live = list(search.iter_discover({"claude"}, roots={"claude": self.claude}))
        with mock.patch.object(search, "iter_discover", return_value=live):
            result = search.search_history("", include_live=True)
        self.assertEqual((result["matching_sessions"], result["searched_sessions"]), (2, 2))

    def test_text_only_the_archived_copy_still_has_is_found(self):
        path = make_claude(self.claude, "p", "s4", "quartz only here", "ok", days=0)
        self.search("parser")
        archive_sync.sync_archive(force=True)
        path.write_text(path.read_text().replace("quartz", "basalt"))  # rewritten, so the archive keeps its copy
        archive_sync.sync_archive(force=True)
        live = list(search.iter_discover({"claude"}, roots={"claude": self.claude}))
        with mock.patch.object(search, "iter_discover", side_effect=lambda wanted: [i for i in live if i.provider in wanted]):
            found = [search.search_history(word) for word in ("quartz", "basalt", "here")]
        self.assertEqual([[h["origin"] for h in f["results"]] for f in found], [["archive"], ["live"], ["live"]])
        self.assertEqual([f["searched_sessions"] for f in found], [3, 3, 3])

    def test_usage_counts_a_chat_from_the_last_minute(self):
        self.search("parser")
        make_claude(self.claude, "p", "s3", "just now", "ok", days=0)
        with mock.patch.object(usage, "iter_discover", return_value=[]):
            result = usage.analyze_usage()
        self.assertEqual(result["archive"]["sync"]["status"], "cooldown")
        self.assertEqual(result["totals"]["sessions"], 3)

    def test_the_index_records_the_working_folder(self):
        self.search("parser")
        with closing(sqlite3.connect(archive_index.index_path(self.default_root))) as db:
            self.assertEqual({r[0] for r in db.execute("SELECT cwd FROM sessions")}, {"/work/demo", "/work/other"})

    def test_reindexing_a_session_replaces_its_actions(self):
        self.search("parser")
        path = self.claude / "demo" / "s1.jsonl"
        path.write_text(path.read_text() + "\n")
        archive_sync.sync_archive(force=True)
        with closing(sqlite3.connect(archive_index.index_path(self.default_root))) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM actions WHERE text = 'make test'").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
