"""Searching one folder, and archives that are missing or that this user may not read."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from chat_exporter import archive, archive_index, archive_sync, main, mcp_server, search, usage
from chat_exporter.discovery import get_workspace_folder
from chat_exporter.query import FolderFilter
from test_archive import _live_item, make_claude, make_codex
from test_archive_sync import SyncWorkspace


class FolderMatchTests(unittest.TestCase):
    def test_paths(self):
        for path, cwd, below, alone in (
            ("/work/a", "/work/a", True, True), ("/work/a/", "/work/a", True, True),
            ("/work/a", "/work/a/b/c", True, False), ("/work/a", "/work/ab", False, False),
            ("/work/a/b", "/work/a", False, False), ("/work/a", "/work/A", False, False),
            ("/", "/work", True, False), ("C:\\Work", "c:/work/x", True, False), ("/work/a", "", False, False),
        ):
            self.assertEqual(FolderFilter(path).matches(cwd), below, (path, cwd))
            self.assertEqual(FolderFilter(path, subfolders=False).matches(cwd), alone, (path, cwd))
        self.assertTrue(FolderFilter().matches(""))
        with self.assertRaises(ValueError):
            FolderFilter("work/a")

    def test_a_vscode_workspace_names_its_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for uri, folder in (("file:///work/my%20app", "/work/my app"), ("file:///c%3A/work", "c:/work")):
                (ws / "workspace.json").write_text(json.dumps({"folder": uri}))
                self.assertEqual(get_workspace_folder(ws), folder)
            (ws / "workspace.json").write_text(json.dumps({"workspace": "file:///x.code-workspace"}))
            self.assertEqual(get_workspace_folder(ws), "")


class FolderSearchTests(SyncWorkspace):
    def setUp(self):
        super().setUp()
        for project in ("app", "app/web", "application"):  # make_claude starts sessions in /work/<project>
            make_claude(self.claude, project, project.replace("/", "-"), "quartz plan", "ok", days=0)
        make_codex(self.codex, "c1", "quartz elsewhere", "ok", days=0)

    def test_the_archive_and_the_live_scan_agree(self):
        for folder, expected in (
            (FolderFilter(), {"app", "app-web", "application", "c1"}),
            (FolderFilter("/work/app"), {"app", "app-web"}),
            (FolderFilter("/work/app", subfolders=False), {"app"}),
            (FolderFilter("/work"), {"app", "app-web", "application", "c1"}),
            (FolderFilter("/nowhere"), set()),
        ):
            for query in ("quartz", ""):
                archived, _ = self.search(query, folder=folder)
                live = search.search_discovered(search.iter_discover({"claude", "codex"}, roots=self.roots),
                                                query, folder=folder)
                self.assertEqual(self.ids(archived), expected)
                self.assertEqual(self.ids(live), expected)
                for key in ("matching_sessions", "searched_sessions"):
                    self.assertEqual(archived[key], live[key])
        self.assertEqual(self.search("elsewhere")[0]["results"][0]["folder"], "/work/codexdemo")

    def test_the_tool_and_the_command_line(self):
        with mock.patch.object(search, "iter_discover", return_value=[]):
            self.assertEqual(self.ids(mcp_server.search_chat_history("quartz", folder="/work/app")), {"app", "app-web"})
            self.assertEqual(self.ids(mcp_server.search_chat_history(folder="/work/app", include_subfolders=False)),
                             {"app"})

            def cli(*argv):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main._run_search_cmd([*argv, "--json"])
                return self.ids(json.loads(out.getvalue()))

            self.assertEqual(cli("quartz", "--folder", "/work/app", "--no-subfolders"), {"app"})
            with mock.patch("os.getcwd", return_value="/work/app/web"):
                self.assertEqual(cli("quartz", "--here"), {"app-web"})


class MissingOrForbiddenTests(SyncWorkspace):
    def setUp(self):
        super().setUp()
        self.base = Path(self._tmp.name)
        make_claude(self.claude, "p", "s1", "quartz one", "ok", days=0)

    def configured(self, value):
        os.environ[archive.ARCHIVE_ENV] = str(value)
        with mock.patch.object(search, "iter_discover", return_value=[_live_item("s1", "Live", "quartz")]):
            return search.search_history("quartz")

    def forbid(self, path, mode=0):
        old = path.stat().st_mode
        path.chmod(mode)
        self.addCleanup(path.chmod, old)

    def test_the_response_says_what_is_wrong(self):
        empty = self.base / "empty"
        empty.mkdir()
        other = self.base / "other"
        other.mkdir()
        (other / "notes.txt").write_text("x")
        for path, reason in ((self.base / "gone", "does not exist"), (empty, "is empty"), (other, "holds no archive")):
            result = self.configured(path)
            self.assertEqual(self.ids(result), {"s1"})
            self.assertEqual(result["archive"]["status"], "unavailable")
            self.assertIn(reason, result["archive"]["note"])

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "needs enforced permissions")
    def test_permission_problems_fall_back_to_the_live_chats(self):
        root = self.base / "arch"
        archive_sync.sync_archive(root, init=True)
        manifest = archive.manifest_path(root, "desk", "claude")
        for target, mode in ((root, 0), (root, 0o500), (archive_index.index_path(root), 0), (manifest, 0),
                             (root / "raw", 0), (root / "sync.lock", 0)):
            with self.subTest(target=target.name, mode=mode):
                old = target.stat().st_mode
                target.chmod(mode)
                try:
                    os.environ["CHAT_EXPORTER_SYNC_COOLDOWN"] = "0"
                    make_claude(self.claude, "p", f"n{mode}-{target.name}", "quartz new", "ok", days=0)
                    result = self.configured(root)
                    with mock.patch.object(usage, "iter_discover", return_value=[]):
                        usage.analyze_usage()
                finally:
                    target.chmod(old)
                self.assertIn("s1", self.ids(result))
                self.assertTrue(result["archive"].get("note"), result["archive"])
                self.assertIn("p/s1.jsonl", archive.load_manifest(root, "desk", "claude"))  # not replaced
        self.forbid(root)
        self.assertIn("permission to read the folder was denied", self.configured(root)["archive"]["note"])

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "needs enforced permissions")
    def test_a_location_that_cannot_even_be_checked_does_not_crash(self):
        locked = self.base / "locked"
        locked.mkdir()
        self.forbid(locked)
        self.assertEqual(self.ids(self.configured(locked / "chats")), {"s1"})
        del os.environ[archive.ARCHIVE_ENV]
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(locked)}):
            with mock.patch.object(search, "iter_discover", return_value=[_live_item("s1", "Live", "quartz")]):
                result = search.search_history("quartz")
        self.assertEqual(self.ids(result), {"s1"})
        self.assertIn("denied", result["archive"]["note"])

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "needs enforced permissions")
    def test_an_unreadable_folder_is_reported_and_picked_up_once_it_can_be_read(self):
        root = self.base / "arch"
        archive_sync.sync_archive(root, init=True)
        archive.ingest(root, "laptop", ["claude"], {"claude": self.claude})
        folder = root / "raw" / "laptop" / "claude" / "p"

        def hosts():
            return {h["host"] for h in archive_index.search_index(root, ["quartz"])["results"]}

        def sync():
            return archive_sync.sync_archive(root, cooldown=0)

        folder.chmod(0)  # while the index is first built for that host
        try:
            blocked = sync()
        finally:
            folder.chmod(0o755)
        self.assertEqual((blocked.complete, hosts()), (False, {"desk"}))
        self.assertIn("could not be read", blocked.message)
        self.assertTrue(any("laptop/claude/p" in problem for problem in blocked.problems))
        self.assertTrue(sync().complete)
        self.assertEqual(hosts(), {"desk", "laptop"})
        folder.chmod(0)  # and once it is indexed, its sessions stay
        try:
            archive_index.build_index(root)
            self.assertEqual(hosts(), {"desk", "laptop"})
        finally:
            folder.chmod(0o755)

    @unittest.skipIf(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0, "needs enforced permissions")
    def test_a_retry_that_runs_out_of_time_is_continued(self):
        root = self.base / "arch"
        archive_sync.sync_archive(root, init=True)
        for n in range(4):
            make_claude(self.claude, "p", f"m{n}", "quartz more", "ok", days=n + 1)
        archive.ingest(root, "laptop", ["claude"], {"claude": self.claude})
        folder = root / "raw" / "laptop" / "claude" / "p"
        folder.chmod(0)
        try:
            archive_sync.sync_archive(root, cooldown=0)
        finally:
            folder.chmod(0o755)
        self.assertFalse(archive_sync.sync_archive(root, cooldown=0, budget=1e-9).complete)
        self.assertTrue(archive_sync.sync_archive(root, cooldown=0).complete)
        self.assertEqual(len(archive_index.search_index(root, [], host="laptop")["results"]), 5)

    def test_an_upgrade_keeps_tool_output_indexed(self):
        root = self.base / "arch"
        archive_sync.sync_archive(root, init=True)
        archive_index.build_index(root, with_tools=True)
        archive_index.index_path(root).rename(root / "index.sqlite")
        self.assertEqual(archive_index.unread_sources(root), [])
        self.assertFalse(archive_index.index_path(root).exists())
        archive_sync.sync_archive(root, cooldown=0)
        self.assertTrue(archive_index.index_path(root).is_file())
        self.assertTrue(archive_index.index_info(root)["tool_output_indexed"])


if __name__ == "__main__":
    unittest.main()
