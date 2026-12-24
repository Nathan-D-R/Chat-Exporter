"""The archive on by default: where it lives, auto-sync, cooldown, lock and fallbacks.

Synthetic stores only. conftest points HOME and the data folders at an empty
temporary folder and turns the archive off; tests here turn it back on.
"""

import contextlib
import io
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from chat_exporter import archive, archive_cli, archive_index, archive_sync, mcp_server, search
from test_archive import _live_item, make_claude, make_codex

WINDOW = 3600.0  # a cooldown long enough that only `now` or force moves past it


class SyncWorkspace(unittest.TestCase):
    """Live stores in a temp folder, the per-user data folder in another, the archive on."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.claude, self.codex = base / "live-claude", base / "live-codex"
        self.claude.mkdir()
        self.codex.mkdir()
        self.data = base / "data"
        self.default_root = self.data / "chat-exporter" / "archive"
        env = mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.data), "CHAT_EXPORTER_HOST": "desk"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(archive.ARCHIVE_ENV, None)  # conftest turned it off; the default applies
        stores = {"claude": [self.claude], "codex": [self.codex]}
        roots = mock.patch.object(archive, "live_roots", side_effect=lambda p: list(stores.get(p, [])))
        roots.start()
        self.addCleanup(roots.stop)
        self.roots = {"claude": self.claude, "codex": self.codex}

    def search(self, query="quartz", **kwargs):
        kwargs.setdefault("sync", True)
        with mock.patch.object(search, "iter_discover", return_value=[]) as discover:
            result = search.search_history(query, **kwargs)
        return result, discover

    def ids(self, result):
        return {h["session_id"] for h in result["results"]}


class LocationTests(SyncWorkspace):
    def test_default_root_follows_xdg_data_home_then_home(self):
        with mock.patch("platform.system", return_value="Linux"):
            self.assertEqual(archive.default_archive_root(), self.default_root)
            del os.environ["XDG_DATA_HOME"]
            self.assertEqual(archive.default_archive_root(), Path.home() / ".local/share/chat-exporter/archive")
            os.environ["XDG_DATA_HOME"] = "relative/dir"  # the spec says to ignore a relative value
            self.assertEqual(archive.default_archive_root(), Path.home() / ".local/share/chat-exporter/archive")

    def test_default_root_on_other_platforms(self):
        with mock.patch("platform.system", return_value="Darwin"):
            self.assertEqual(archive.default_archive_root(),
                             Path.home() / "Library/Application Support/chat-exporter/archive")
        with mock.patch("platform.system", return_value="Windows"), \
                mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.data / "local")}):
            self.assertEqual(archive.default_archive_root(), self.data / "local/chat-exporter/archive")

    def test_resolution_order_and_off_switch(self):
        self.assertEqual(archive.resolve_archive(), archive.ArchiveConfig(self.default_root, explicit=False))
        os.environ[archive.ARCHIVE_ENV] = str(self.data / "env-root")
        self.assertEqual(archive.resolve_archive(), archive.ArchiveConfig(self.data / "env-root", explicit=True))
        self.assertEqual(archive.resolve_archive(self.data / "flag").root, self.data / "flag")
        for word in ("off", "OFF", "none", "false", "0", "disabled"):
            os.environ[archive.ARCHIVE_ENV] = word
            self.assertIsNone(archive.resolve_archive().root, word)
        self.assertEqual(archive.resolve_archive(self.data / "flag").root, self.data / "flag")  # the flag wins
        self.assertIsNone(archive.resolve_archive("off").root)
        self.assertIsNone(archive.resolve_archive(self.data / "flag", disabled=True).root)


class DefaultArchiveTests(SyncWorkspace):
    def test_first_search_creates_the_default_archive_and_reads_from_it(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        self.assertFalse(self.default_root.exists())
        result, discover = self.search()
        self.assertTrue((self.default_root / archive.MARKER).is_file())
        self.assertTrue((self.default_root / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").is_file())
        self.assertEqual(self.ids(result), {"s1"})
        self.assertEqual({h["origin"] for h in result["results"]}, {"archive"})
        self.assertEqual(result["archive"]["status"], "ok")
        self.assertEqual(result["archive"]["location"], "default")
        self.assertEqual(result["archive"]["sync"]["status"], "synced")
        # the archive stands in for the live stores it copies; only the database-backed ones are scanned
        discover.assert_called_once()
        self.assertEqual(discover.call_args[0][0], {"agy", "opencode"})

    def test_read_comes_from_the_archive(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        with mock.patch.object(search, "iter_discover", return_value=[]) as discover:
            read = search.read_session("claude", "s1")
        self.assertEqual((read["origin"], read["host"]), ("archive", "desk"))
        self.assertIn("quartz question", read["content"])
        discover.assert_not_called()

    def test_a_read_inside_the_cooldown_still_sees_a_session_that_grew(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        os.environ[archive_sync.COOLDOWN_ENV] = str(WINDOW)
        with mock.patch.object(search, "iter_discover", return_value=[]):
            first = search.read_session("claude", "s1")
            self.assertEqual(first["origin"], "archive")
            with path.open("a") as stream:
                stream.write("\n" + json.dumps({"type": "user", "timestamp": "2026-01-01T00:01:00Z",
                                                "message": {"role": "user", "content": "a newer message"}}))
            second = search.read_session("claude", "s1")
        self.assertEqual(second["origin"], "live")
        self.assertIn("a newer message", second["content"])
        self.assertNotIn("a newer message", first["content"])

    def test_include_live_false_also_means_no_live_file_for_a_read(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        os.environ[archive_sync.COOLDOWN_ENV] = str(WINDOW)
        with mock.patch.object(search, "iter_discover", return_value=[]):
            search.read_session("claude", "s1")
            with path.open("a") as stream:
                stream.write("\n" + json.dumps({"type": "user", "message": {"role": "user", "content": "newer"}}))
            read = search.read_session("claude", "s1", include_live=False)
        self.assertEqual(read["origin"], "archive")

    def test_a_damaged_index_falls_back_to_a_full_live_scan(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        self.search()
        archive_index.index_path(self.default_root).write_bytes(b"this is not a database" * 100)
        live = [_live_item("s1", "Live one", "quartz")]
        with mock.patch.object(search, "iter_discover", return_value=live) as discover:
            result = search.search_history("quartz", sync=False)
        self.assertEqual(result["archive"]["status"], "error")
        self.assertEqual({h["origin"] for h in result["results"]}, {"live"})
        self.assertEqual(discover.call_args_list[-1][0][0], set(search.PROVIDERS))

    def test_read_of_an_unknown_session_scans_live_before_giving_up(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        live = [_live_item("fresh", "Fresh", "just started")]
        with mock.patch.object(search, "iter_discover", return_value=live):
            read = search.read_session("claude", "fresh")
        self.assertEqual(read["origin"], "live")

    def test_database_backed_stores_still_appear(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        live = [_live_item("db-1", "Database store", "quartz in a database store")]
        with mock.patch.object(search, "iter_discover", return_value=live):
            result = search.search_history("quartz")
        self.assertEqual({(h["origin"], h["session_id"]) for h in result["results"]},
                         {("archive", "s1"), ("live", "db-1")})

    def test_include_live_false_beats_an_unfinished_archive(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        self.search()  # builds the archive
        broken = archive_sync.SyncResult("error", message="broken")
        with mock.patch.object(search, "iter_discover", return_value=[]) as discover, \
                mock.patch.object(search, "sync_archive", return_value=broken):
            result = search.search_history("quartz", include_live=False)
            discover.assert_not_called()
            search.search_history("quartz")
            discover.assert_called_once()  # by default a failed sync means a live scan
        self.assertEqual(result["archive"]["note"], "broken")

    def test_mcp_tools_use_the_default_archive(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "granite answer", days=0)
        with mock.patch.object(search, "iter_discover", return_value=[]):
            found = mcp_server.search_chat_history("quartz")
            self.assertEqual(found["archive"]["status"], "ok")
            self.assertEqual(mcp_server.read_chat_session("claude", "s1")["origin"], "archive")
            live_only = mcp_server.search_chat_history("quartz", include_archive=False)
            self.assertEqual(live_only["archive"]["status"], "disabled")
            self.assertEqual(live_only["results"], [])


class IncrementalSyncTests(SyncWorkspace):
    def sync(self, **kwargs):
        kwargs.setdefault("cooldown", 0)
        return archive_sync.sync_archive(**kwargs)

    def test_only_new_and_changed_files_are_copied_hashed_and_parsed(self):
        paths = [make_claude(self.claude, "proj-a", f"s{n}", f"quartz topic {n}", "answer") for n in range(4)]
        first = self.sync()
        self.assertEqual((first.status, first.copied, first.indexed, first.complete), ("synced", 4, 4, True))

        with mock.patch.object(archive, "sha256_file", wraps=archive.sha256_file) as hashed, \
                mock.patch.object(archive, "_copy_verified", wraps=archive._copy_verified) as copied, \
                mock.patch.object(archive_index.StoreParser, "parse", autospec=True,
                                  side_effect=archive_index.StoreParser.parse) as parsed:
            again = self.sync()
            self.assertEqual((again.copied, again.indexed, again.unchanged), (0, 0, 4))
            self.assertEqual((hashed.call_count, copied.call_count, parsed.call_count), (0, 0, 0))

            make_claude(self.claude, "proj-a", "s9", "quartz newcomer", "answer")
            with paths[1].open("a") as stream:  # a session that grew
                stream.write("\n" + json.dumps({"type": "user", "timestamp": "2026-01-01T00:01:00Z",
                                                "message": {"role": "user", "content": "quartz afterthought"}}))
            changed = self.sync()
            self.assertEqual((changed.copied, changed.indexed), (2, 2))
            self.assertEqual(copied.call_count, 2)
            self.assertEqual(parsed.call_count, 2)
        found = archive_index.search_index(self.default_root, ["afterthought"])
        self.assertEqual([h["session_id"] for h in found["results"]], ["s1"])
        self.assertEqual(archive.verify(self.default_root)["problems"], [])

    def test_a_changed_shared_database_is_copied_but_an_unchanged_one_is_not(self):
        home = Path(self._tmp.name) / "copilot-home"
        events = home / "session-state" / "cli-1" / "events.jsonl"
        events.parent.mkdir(parents=True)
        events.write_text(json.dumps({"type": "user.message", "data": {"content": "hi"}}))
        with contextlib.closing(sqlite3.connect(home / "session-store.db")) as db:
            db.execute("CREATE TABLE t (a)")
            db.commit()
        kwargs = {"roots": {"copilot-cli": home}, "providers": ["copilot-cli"]}
        self.assertEqual(self.sync(**kwargs).copied, 2)
        with mock.patch.object(archive, "_backup_sqlite", wraps=archive._backup_sqlite) as backup:
            self.sync(**kwargs)
            self.assertEqual(backup.call_count, 0)
            with contextlib.closing(sqlite3.connect(home / "session-store.db")) as db:
                db.execute("INSERT INTO t VALUES (1)")
                db.commit()
            self.assertEqual(self.sync(**kwargs).copied, 1)
            self.assertEqual(backup.call_count, 1)

    def test_a_removed_live_file_stays_in_the_archive(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        self.sync()
        path.unlink()
        self.sync()
        result, _ = self.search(sync=False)
        self.assertEqual(self.ids(result), {"s1"})

    def test_an_interrupted_sync_is_finished_by_the_next_one(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        with mock.patch.object(archive_sync, "build_index", side_effect=sqlite3.OperationalError("disk full")):
            broken = self.sync()
        self.assertEqual((broken.status, broken.complete), ("error", False))
        self.assertIn("disk full", broken.message)
        fixed = self.sync()
        self.assertEqual((fixed.status, fixed.complete), ("synced", True))
        result, _ = self.search(sync=False)
        self.assertEqual(self.ids(result), {"s1"})

    def test_a_time_budget_ends_a_big_first_sync_with_the_newest_sessions_done(self):
        for n in range(6):
            make_claude(self.claude, "proj-a", f"s{n}", f"quartz topic {n}", "answer", days=6 - n)
        first = self.sync(budget=1e-9)
        self.assertEqual((first.status, first.complete), ("partial", False))
        self.assertGreater(first.remaining, 0)
        self.assertEqual([h["session_id"] for h in archive_index.search_index(self.default_root, [])["results"]],
                         ["s5"])  # newest first
        # a reader sees everything meanwhile: the archive plus the live scan
        live = [_live_item(f"s{n}", f"topic {n}", "quartz") for n in range(6)]
        with mock.patch.object(search, "iter_discover", return_value=live) as discover:
            result = search.search_history("quartz", limit=50, sync=False)  # the archive says it is unfinished
        discover.assert_called_once()
        self.assertGreaterEqual(len(self.ids(result)), 6)
        self.assertIn("archive sync", result["archive"]["note"])
        # each further run makes progress, and the last one completes
        for _ in range(10):
            step = self.sync(budget=1e-9)
            if step.complete:
                break
        self.assertTrue(step.complete)
        self.assertEqual(archive_index.index_info(self.default_root)["sessions"], 6)

    def test_a_file_the_archive_cannot_hold_leaves_it_incomplete_but_is_not_retried_inside_the_cooldown(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        real = archive._ingest_file

        def fail(src, rel, *args, **kwargs):
            result = real(src, rel, *args, **kwargs)
            result.status, result.detail = "error", "permission denied"
            return result

        with mock.patch.object(archive, "_ingest_file", side_effect=fail):
            result = self.sync()
        self.assertEqual((result.status, result.complete, result.unarchived), ("synced", False, 1))
        self.assertEqual(len(result.problems), 1)
        self.assertIn("could not be archived", result.message)
        with mock.patch.object(archive_sync, "_sync_locked") as work:
            again = archive_sync.sync_archive(cooldown=WINDOW)
            work.assert_not_called()
        self.assertEqual((again.status, again.complete), ("cooldown", False))
        # Readers take that one session from the live store and scan nothing else.
        for sync in (False, True):
            with mock.patch.object(search, "iter_discover", return_value=[]) as discover:
                found = search.search_history("quartz", sync=sync)
            discover.assert_called_once_with(set(archive.BULK_PROVIDERS))
            self.assertEqual([h["origin"] for h in found["results"]], ["live"])

    def test_a_state_saved_before_live_only_was_recorded_still_scans_everything(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        self.sync()
        state = archive.read_sync_state(self.default_root, "desk")
        for key in ("covered", "live_only"):
            del state[key]
        archive.write_sync_state(self.default_root, "desk", {**state, "complete": False, "last_sync": time.time()})
        with mock.patch.object(search, "iter_discover", return_value=[]) as discover:
            search.search_history("quartz")
        discover.assert_called_once_with(set(search.PROVIDERS))

    def test_a_sync_killed_before_indexing_is_not_trusted(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        self.sync()
        make_claude(self.claude, "proj-a", "s2", "basalt question", "answer", days=0)
        with mock.patch.object(archive_sync, "build_index", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.sync()
        with mock.patch.object(search, "iter_discover", return_value=[]) as discover:
            search.search_history("basalt", sync=False)
        discover.assert_called_once_with(set(search.PROVIDERS))

    def test_an_idle_sync_looks_at_each_live_file_once_and_writes_no_manifest(self):
        for n in range(20):
            make_claude(self.claude, "proj-a", f"s{n}", "quartz question", "answer")
        self.sync()
        manifest = archive.manifest_path(self.default_root, "desk", "claude")
        before = manifest.stat().st_mtime_ns
        with mock.patch.object(archive, "_ingest_file") as closer, \
                mock.patch.object(archive_sync, "build_index") as index:
            result = self.sync()
        closer.assert_not_called()
        index.assert_not_called()
        self.assertEqual((result.complete, result.unchanged, manifest.stat().st_mtime_ns), (True, 20, before))
        (self.default_root / "raw" / "desk" / "claude" / "proj-a" / "s3.jsonl").unlink()  # a lost copy is made again
        self.assertEqual(self.sync().copied, 1)

    def test_a_session_rewritten_instead_of_appended_to_is_reported_and_read_live(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz original", "answer")
        self.sync()
        path.write_text(path.read_text().replace("original", "rewritten") + "\n" + json.dumps(
            {"type": "user", "timestamp": "2026-01-01T00:02:00Z", "message": {"role": "user", "content": "more"}}))
        result = self.sync()
        self.assertEqual((result.complete, result.unarchived), (False, 1))
        self.assertIn("not a prefix", result.problems[0])
        with mock.patch.object(search, "iter_discover", return_value=[]):
            read = search.read_session("claude", "s1")
        self.assertEqual(read["origin"], "live")
        self.assertIn("rewritten", read["content"])

    def test_a_rewritten_companion_file_does_not_make_the_archive_incomplete_or_get_rehashed(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz question", "answer", companion=True)
        self.assertTrue(self.sync().complete)
        saved = path.with_suffix("") / "tool-results" / "out.txt"
        saved.write_text("a different, rewritten tool result")
        result = self.sync()
        self.assertEqual((result.complete, result.unarchived, len(result.problems)), (True, 0, 1))
        with mock.patch.object(archive, "sha256_file", wraps=archive.sha256_file) as hashed:
            again = self.sync()
            self.assertEqual((again.complete, len(again.problems)), (True, 1))
            self.assertEqual(hashed.call_count, 0)  # the conflict is settled by stat until the file changes
        saved.write_text("changed once more, and longer than before")
        with mock.patch.object(archive, "sha256_file", wraps=archive.sha256_file) as hashed:
            self.sync()
            self.assertGreater(hashed.call_count, 0)

    def test_an_invalid_host_name_degrades_to_a_live_scan(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        archive.init_archive(self.default_root)
        os.environ["CHAT_EXPORTER_HOST"] = "bad host"
        result = archive_sync.sync_archive(cooldown=0)
        self.assertEqual(result.status, "error")
        self.assertIn("host", result.message)

    def test_a_failing_newest_session_does_not_stall_older_ones(self):
        newest = make_claude(self.claude, "proj-a", "new", "quartz newest", "answer", days=0.5)
        for n in range(3):
            make_claude(self.claude, "proj-a", f"old{n}", f"quartz old {n}", "answer", days=5 + n)
        self.sync(providers=["claude"])
        newest.write_text("something else entirely, longer than before " * 20)  # a conflict from now on
        make_claude(self.claude, "proj-a", "fresh", "quartz fresh", "answer", days=0.1)
        steps = [self.sync(budget=1e-9) for _ in range(3)]
        self.assertGreaterEqual(sum(step.copied for step in steps), 1)
        found = archive_index.search_index(self.default_root, ["fresh"])
        self.assertEqual([h["session_id"] for h in found["results"]], ["fresh"])

    def test_the_manifest_remembers_a_file_that_was_already_archived(self):
        path = make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        dest = self.default_root / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl"
        archive.init_archive(self.default_root)
        dest.parent.mkdir(parents=True)
        dest.write_bytes(path.read_bytes())  # copied by an earlier version or by hand: no manifest entry
        self.assertEqual(self.sync().copied, 0)
        with mock.patch.object(archive, "sha256_file", wraps=archive.sha256_file) as hashed:
            self.sync()
            self.assertEqual(hashed.call_count, 0)
        self.assertEqual(archive.verify(self.default_root)["unmanifested"], 0)

    def test_any_failure_inside_a_sync_degrades_to_a_live_scan(self):
        make_claude(self.claude, "proj-a", "s1", "quartz question", "answer")
        live = [_live_item("s1", "Live one", "quartz")]
        with mock.patch.object(archive_sync, "ingest_units", side_effect=AttributeError("odd manifest")), \
                mock.patch.object(search, "iter_discover", return_value=live):
            result = search.search_history("quartz")
        self.assertEqual({h["origin"] for h in result["results"]}, {"live"})
        self.assertIn("odd manifest", result["archive"]["sync"]["message"])

    def test_a_volume_that_disappears_mid_sync_is_not_written_to(self):
        import shutil

        for n in range(3):
            make_claude(self.claude, "proj-a", f"s{n}", f"quartz topic {n}", "answer")
        real = archive._ingest_file
        calls = []

        def unmount_after_first(*args, **kwargs):
            result = real(*args, **kwargs)
            if not calls:
                shutil.rmtree(self.default_root)
                self.default_root.mkdir()  # the empty mount point
            calls.append(1)
            return result

        with mock.patch.object(archive, "_ingest_file", side_effect=unmount_after_first):
            result = archive_sync.sync_archive(cooldown=0)
        self.assertEqual(result.status, "error")
        self.assertIn("no longer available", result.message)
        self.assertEqual(list(self.default_root.iterdir()), [])


class CooldownTests(SyncWorkspace):
    def test_calls_inside_the_window_do_not_sync_and_a_call_after_it_does(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        t0 = 1_000_000.0
        first = archive_sync.sync_archive(cooldown=60, now=t0)
        self.assertEqual(first.status, "synced")
        make_claude(self.claude, "proj-a", "s2", "quartz two", "answer")
        with mock.patch.object(archive_sync, "_sync_locked") as work:
            inside = archive_sync.sync_archive(cooldown=60, now=t0 + 59)
            self.assertEqual((inside.status, inside.complete), ("cooldown", True))
            work.assert_not_called()
        late = archive_sync.sync_archive(cooldown=60, now=t0 + 61)
        self.assertEqual((late.status, late.copied), ("synced", 1))
        result, _ = self.search(sync=False)
        self.assertEqual(self.ids(result), {"s1", "s2"})  # hidden for at most the window

    def test_searches_share_the_cooldown_across_calls(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        os.environ[archive_sync.COOLDOWN_ENV] = str(WINDOW)
        result, _ = self.search()
        self.assertEqual(result["archive"]["sync"]["status"], "synced")
        make_claude(self.claude, "proj-a", "s2", "quartz two", "answer")
        result, _ = self.search()
        self.assertEqual(result["archive"]["sync"]["status"], "cooldown")
        self.assertEqual(self.ids(result), {"s1"})
        os.environ[archive_sync.COOLDOWN_ENV] = "0"
        result, _ = self.search()
        self.assertEqual(self.ids(result), {"s1", "s2"})

    def test_each_host_has_its_own_cooldown_in_a_shared_archive(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        self.assertEqual(archive_sync.sync_archive(host="one", cooldown=WINDOW).status, "synced")
        self.assertEqual(archive_sync.sync_archive(host="two", cooldown=WINDOW).status, "synced")
        self.assertEqual(archive_sync.sync_archive(host="one", cooldown=WINDOW).status, "cooldown")
        self.assertEqual(archive_sync.sync_archive(host="two", cooldown=WINDOW).status, "cooldown")

    def test_force_ignores_the_cooldown_and_a_failure_is_not_retried_inside_it(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        archive_sync.sync_archive(cooldown=WINDOW)
        make_claude(self.claude, "proj-a", "s2", "quartz two", "answer")
        self.assertEqual(archive_sync.sync_archive(cooldown=WINDOW, force=True).copied, 1)
        with mock.patch.object(archive_sync, "ingest_units", side_effect=OSError("boom")):
            self.assertEqual(archive_sync.sync_archive(cooldown=WINDOW, force=True).status, "error")
        with mock.patch.object(archive_sync, "_sync_locked") as work:
            backoff = archive_sync.sync_archive(cooldown=WINDOW)
            work.assert_not_called()
        self.assertEqual((backoff.status, backoff.complete), ("cooldown", False))
        self.assertIn("boom", backoff.message)


class LockTests(SyncWorkspace):
    def test_a_sync_that_finds_the_lock_held_reads_the_archive_as_it_is(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        archive_sync.sync_archive(cooldown=0)
        make_claude(self.claude, "proj-a", "s2", "quartz two", "answer")
        os.environ[archive_sync.COOLDOWN_ENV] = "0"
        with archive.archive_lock(self.default_root):
            busy = archive_sync.sync_archive(cooldown=0)
            self.assertEqual((busy.status, busy.complete), ("busy", True))
            result, _ = self.search()
            self.assertEqual(self.ids(result), {"s1"})
            self.assertEqual(result["archive"]["sync"]["status"], "busy")
            with self.assertRaises(archive.ArchiveBusy):
                with archive.archive_lock(self.default_root, wait=0.2):
                    pass
        self.assertEqual(archive_sync.sync_archive(cooldown=0).copied, 1)

    def test_a_busy_first_build_reads_live_too(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        archive.init_archive(self.default_root)
        with archive.archive_lock(self.default_root):
            live = [_live_item("s1", "Live one", "quartz")]
            with mock.patch.object(search, "iter_discover", return_value=live) as discover:
                result = search.search_history("quartz")
        discover.assert_called_once()
        self.assertEqual(self.ids(result), {"s1"})
        self.assertEqual({h["origin"] for h in result["results"]}, {"live"})

    def test_concurrent_syncs_do_not_race(self):
        for n in range(8):
            make_claude(self.claude, "proj-a", f"s{n}", f"quartz topic {n}", "answer")
        entered, release = threading.Event(), threading.Event()
        real = archive_sync._sync_locked

        def slow(*args, **kwargs):
            entered.set()
            release.wait(5)
            return real(*args, **kwargs)

        outcomes: list[archive_sync.SyncResult] = []
        with mock.patch.object(archive_sync, "_sync_locked", side_effect=slow):
            worker = threading.Thread(target=lambda: outcomes.append(archive_sync.sync_archive(cooldown=0)))
            worker.start()
            self.assertTrue(entered.wait(5))
            outcomes.append(archive_sync.sync_archive(cooldown=0))  # while the first holds the lock
            release.set()
            worker.join(10)
        self.assertEqual(sorted(o.status for o in outcomes), ["busy", "synced"])
        self.assertEqual(archive_index.index_info(self.default_root)["sessions"], 8)
        self.assertEqual(archive.verify(self.default_root)["problems"], [])

    def test_manual_commands_wait_for_the_lock(self):
        archive.init_archive(self.default_root)
        with archive.archive_lock(self.default_root):
            started = time.monotonic()
            with self.assertRaises(archive.ArchiveBusy):
                with archive.writer_lock(self.default_root, wait=0.3):
                    pass
            self.assertGreaterEqual(time.monotonic() - started, 0.25)
        with archive.writer_lock(self.default_root, wait=0.3):
            pass


class UnavailableRootTests(SyncWorkspace):
    def configure(self, root: Path) -> None:
        os.environ[archive.ARCHIVE_ENV] = str(root)

    def test_an_unmounted_mount_point_is_never_written_to(self):
        mount_point = Path(self._tmp.name) / "mnt-vault"
        mount_point.mkdir()
        self.configure(mount_point)
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer", days=0)
        live = [_live_item("s1", "Live one", "quartz")]
        with mock.patch.object(search, "iter_discover", return_value=live) as discover:
            result = search.search_history("quartz")
            read = search.read_session("claude", "s1")
        self.assertEqual(list(mount_point.iterdir()), [])  # not even a lock or marker file
        self.assertEqual(result["archive"]["status"], "unavailable")
        self.assertIn("not available", result["archive"]["note"])
        self.assertEqual({h["origin"] for h in result["results"]}, {"live"})
        self.assertEqual(read["origin"], "live")
        self.assertEqual(discover.call_args_list[0][0][0], set(search.PROVIDERS))

    def test_a_missing_configured_root_is_not_created(self):
        missing = Path(self._tmp.name) / "not-there" / "deeper"
        self.configure(missing)
        result = archive_sync.sync_archive(cooldown=0)
        self.assertEqual((result.status, result.complete), ("unavailable", False))
        self.assertFalse(missing.parent.exists())
        self.assertFalse(self.default_root.exists())  # and the default is not used instead

    def test_sync_with_init_may_start_a_configured_archive(self):
        new = Path(self._tmp.name) / "new-archive"
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        self.assertEqual(archive_sync.sync_archive(new, init=True, cooldown=0).status, "synced")
        self.assertTrue((new / archive.MARKER).is_file())

    def test_a_default_root_that_cannot_be_created_falls_back(self):
        self.data.write_text("not a folder")  # a file where the data folder should be
        live = [_live_item("s1", "Live one", "quartz")]
        with mock.patch.object(search, "iter_discover", return_value=live):
            result = search.search_history("quartz")
        self.assertEqual(result["archive"]["status"], "unavailable")
        self.assertEqual({h["origin"] for h in result["results"]}, {"live"})
        self.assertIn("could not be updated", result["archive"]["sync"]["message"])


class DisableTests(SyncWorkspace):
    def test_the_off_switch_scans_live_and_touches_nothing(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer")
        for word in ("off", "none"):
            os.environ[archive.ARCHIVE_ENV] = word
            live = [_live_item("s1", "Live one", "quartz")]
            with mock.patch.object(search, "iter_discover", return_value=live) as discover:
                result = search.search_history("quartz")
                read = search.read_session("claude", "s1")
            self.assertEqual(result["archive"]["status"], "disabled")
            self.assertEqual({h["origin"] for h in result["results"]}, {"live"})
            self.assertEqual(read["origin"], "live")
            self.assertEqual(discover.call_args_list[0][0][0], set(search.PROVIDERS))
        self.assertFalse(self.data.exists())

    def test_the_cli_flag_disables_it_for_one_command(self):
        code, out, err = run_cli("search", "--no-archive", "--json", "quartz", live=[_live_item("s1", "L", "quartz")])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["archive"]["status"], "disabled")
        self.assertFalse(self.data.exists())

    def test_archive_commands_say_when_it_is_switched_off(self):
        os.environ[archive.ARCHIVE_ENV] = "off"
        for command in ("sync", "stats", "index"):
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    archive_cli.main([command])
            self.assertIn("switched off", err.getvalue())


def run_cli(*argv, live=()):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            mock.patch.object(search, "iter_discover", return_value=list(live)):
        code = archive_cli.main([*argv])
    return code, out.getvalue(), err.getvalue()


class CliTests(SyncWorkspace):
    def test_sync_search_and_read_on_the_default_archive(self):
        make_claude(self.claude, "proj-a", "s1", "quartz one", "answer", days=0)
        code, out, err = run_cli("sync")
        self.assertEqual(code, 0, err)
        self.assertIn("1 file(s) copied", out)
        self.assertIn("copying claude", err)  # progress goes to stderr
        code, out, _ = run_cli("sync", "--json")
        self.assertEqual(json.loads(out)["copied"], 0)
        code, out, _ = run_cli("search", "--no-sync", "quartz")
        self.assertIn("[archive desk claude]", out)
        code, out, _ = run_cli("read", "claude", "s1", "--no-sync")
        self.assertIn("quartz one", out)
        self.assertEqual(run_cli("stats")[0], 0)
        self.assertEqual(run_cli("verify")[0], 0)

    def test_a_permission_error_is_a_message_not_a_traceback(self):
        with mock.patch.object(archive_cli, "stats", side_effect=PermissionError("read-only volume")):
            archive.init_archive(self.default_root)
            code, _, err = run_cli("stats")
        self.assertEqual(code, 1)
        self.assertIn("read-only volume", err)

    def test_sync_into_a_missing_configured_folder_needs_init(self):
        target = Path(self._tmp.name) / "wanted"
        code, _, err = run_cli("sync", "--archive", str(target))
        self.assertEqual(code, 1)
        self.assertIn("cannot be used as an archive", err)
        self.assertFalse(target.exists())
        self.assertEqual(run_cli("sync", "--archive", str(target), "--init")[0], 0)
        self.assertTrue(target.is_dir())

    def test_index_and_stats_on_a_default_archive_that_does_not_exist_yet(self):
        code, _, err = run_cli("stats")
        self.assertEqual(code, 1)
        self.assertIn("archive sync", err)
        self.assertFalse(self.data.exists())

    def test_retain_works_on_the_default_archive(self):
        make_claude(self.claude, "proj-a", "old", "quartz old", "answer", days=40)
        make_claude(self.claude, "proj-a", "new", "quartz new", "answer", days=0)
        args = ["--root", f"claude={self.claude}", "--provider", "claude"]
        code, out, _ = run_cli("retain", *args)
        self.assertIn("Dry run", out)
        self.assertFalse(self.default_root.exists())  # a dry run creates nothing
        code, out, err = run_cli("retain", *args, "--delete")
        self.assertEqual(code, 0, err)
        self.assertFalse((self.claude / "proj-a" / "old.jsonl").exists())
        self.assertTrue((self.claude / "proj-a" / "new.jsonl").exists())
        self.assertTrue((self.default_root / "raw" / "desk" / "claude" / "proj-a" / "old.jsonl").is_file())
        found = archive_index.search_index(self.default_root, ["quartz"])
        self.assertEqual({h["session_id"] for h in found["results"]}, {"old"})

    def test_retain_never_creates_an_unmounted_configured_root(self):
        mount_point = Path(self._tmp.name) / "mnt"
        mount_point.mkdir()
        make_claude(self.claude, "proj-a", "old", "quartz old", "answer", days=40)
        code, _, err = run_cli("retain", "--archive", str(mount_point), "--root", f"claude={self.claude}",
                               "--provider", "claude", "--delete")
        self.assertEqual(code, 1)
        self.assertIn("cannot be used as an archive", err)
        self.assertEqual(list(mount_point.iterdir()), [])
        self.assertTrue((self.claude / "proj-a" / "old.jsonl").exists())


class OtherProviderTests(SyncWorkspace):
    def test_codex_sessions_sync_too(self):
        make_codex(self.codex, "c1", "quartz codex", "answer", days=0)
        self.assertEqual(archive_sync.sync_archive(cooldown=0).copied, 1)
        result, _ = self.search(sync=False)
        self.assertEqual([(h["provider"], h["session_id"]) for h in result["results"]], [("codex", "c1")])


if __name__ == "__main__":
    unittest.main()
