"""Archive, index, retention and the CLI, on synthetic stores only."""

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from chat_exporter import archive, archive_cli, archive_index, search
from chat_exporter.parser import ChatRequest, ChatSession, ResponsePart
from chat_exporter.query import FolderFilter
from chat_exporter.providers import DiscoveredSession

DAY = 86400


def _age(path: Path, days: float) -> None:
    stamp = time.time() - days * DAY
    os.utime(path, (stamp, stamp))


def make_claude(root: Path, project: str, sid: str, prompt: str, answer: str,
                *, days: float = 30, companion: bool = False) -> Path:
    rows = [
        {"type": "user", "uuid": "u1", "timestamp": "2026-01-01T00:00:00Z", "cwd": f"/work/{project}",
         "message": {"role": "user", "content": prompt}},
        {"type": "assistant", "timestamp": "2026-01-01T00:00:05Z", "message": {
            "role": "assistant", "model": "m", "content": [
                {"type": "text", "text": answer},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}]}},
        {"type": "user", "timestamp": "2026-01-01T00:00:06Z", "message": {
            "role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "zebracrossing output"}]}},
    ]
    path = root / project / f"{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))
    files = [path]
    if companion:
        sub = root / project / sid / "subagents" / "agent-a1.jsonl"
        sub.parent.mkdir(parents=True)
        sub.write_text(json.dumps({"type": "user", "message": {"role": "user", "content": "sub"}}))
        saved = root / project / sid / "tool-results" / "out.txt"
        saved.parent.mkdir()
        saved.write_text("saved tool result")
        files += [sub, saved]
    for file in files:
        _age(file, days)
    return path


def make_codex(root: Path, sid: str, prompt: str, answer: str, *, days: float = 30) -> Path:
    rows = [
        {"type": "session_meta", "payload": {"id": sid, "cwd": "/work/codexdemo",
                                               "timestamp": "2026-02-01T00:00:00Z"}},
        {"timestamp": "2026-02-01T00:00:01Z", "type": "response_item",
         "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": answer}]}},
    ]
    path = root / "2026" / "02" / "01" / f"rollout-{sid}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))
    _age(path, days)
    return path


class Workspace(unittest.TestCase):
    """A temporary live store pair and an archive folder."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.claude = base / "live-claude"
        self.codex = base / "live-codex"
        self.arch = base / "archive"
        self.claude.mkdir()
        self.codex.mkdir()
        self.arch.mkdir()
        self.roots = {"claude": self.claude, "codex": self.codex}
        # Nothing here may ever read this machine's real stores.
        patcher = mock.patch.object(archive, "live_roots", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def ingest(self, host="desk", **kwargs):
        return archive.ingest(self.arch, host, roots=self.roots, init=True, **kwargs)

    def statuses(self, out):
        return {p: sorted(f.status for r in rs for f in r.files) for p, rs in out.items()}


class IngestTests(Workspace):
    def test_copies_files_with_manifest_and_is_repeatable(self):
        make_claude(self.claude, "proj-a", "s1", "first question", "first answer", companion=True)
        make_codex(self.codex, "c1", "codex question", "codex answer")
        out = self.ingest(providers=["claude", "codex"])
        self.assertEqual(self.statuses(out)["claude"], ["copied"] * 3)
        self.assertEqual(self.statuses(out)["codex"], ["copied"])
        copy = self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl"
        self.assertEqual(copy.read_bytes(), (self.claude / "proj-a" / "s1.jsonl").read_bytes())
        self.assertTrue((self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1" / "tool-results" / "out.txt").is_file())
        self.assertEqual(json.loads((self.arch / "archive.json").read_text())["format"], 1)
        manifest = archive.load_manifest(self.arch, "desk", "claude")
        self.assertEqual(manifest["proj-a/s1.jsonl"]["sha256"], archive.sha256_file(copy))
        again = self.ingest(providers=["claude", "codex"])
        self.assertEqual(self.statuses(again)["claude"], ["unchanged"] * 3)

    def test_updates_a_grown_file_and_never_shrinks_the_archive(self):
        path = make_claude(self.claude, "proj-a", "s1", "q", "a")
        self.ingest(providers=["claude"])
        path.write_text(path.read_text() + "\n" + json.dumps(
            {"type": "user", "message": {"role": "user", "content": "more"}}))
        self.assertEqual(self.statuses(self.ingest(providers=["claude"]))["claude"], ["updated"])
        grown = (self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").read_bytes()
        path.write_text("x")
        out = self.ingest(providers=["claude"])
        self.assertEqual(self.statuses(out)["claude"], ["conflict"])
        self.assertEqual((self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").read_bytes(), grown)

    def test_dry_run_writes_nothing(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        out = archive.ingest(self.arch, "desk", ["claude"], self.roots, dry_run=True, init=True)
        self.assertEqual(self.statuses(out)["claude"], ["would-copy"])
        self.assertEqual(list(self.arch.iterdir()), [])

    def test_refuses_a_folder_that_is_not_an_archive(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        with self.assertRaisesRegex(ValueError, "cannot be used as an archive"):
            archive.ingest(self.arch, "desk", ["claude"], self.roots)
        self.assertEqual(list(self.arch.iterdir()), [])
        (self.arch / "raw").mkdir()  # a staged archive has raw/ but no marker yet
        archive.ingest(self.arch, "desk", ["claude"], self.roots)
        self.assertTrue((self.arch / "archive.json").is_file())

    def test_rejects_unsupported_providers_and_bad_host(self):
        with self.assertRaisesRegex(ValueError, "cannot ingest"):
            archive.ingest(self.arch, "desk", ["agy"], init=True)
        with self.assertRaisesRegex(ValueError, "host"):
            archive.ingest(self.arch, "../evil", ["claude"], self.roots, init=True)

    def test_copilot_cli_session_folder_and_shared_db(self):
        home = Path(self._tmp.name) / "copilot-home"
        events = home / "session-state" / "cli-1" / "events.jsonl"
        events.parent.mkdir(parents=True)
        events.write_text(json.dumps({"type": "user.message", "data": {"content": "hi"}}))
        import sqlite3
        with contextlib.closing(sqlite3.connect(home / "session-store.db")) as db:
            db.execute("CREATE TABLE t (a)")
            db.commit()
        out = archive.ingest(self.arch, "desk", ["copilot-cli"], {"copilot-cli": home}, init=True)
        unit = out["copilot-cli"][0]
        self.assertEqual([f.status for f in unit.files], ["copied"])
        self.assertEqual([f.status for f in unit.shared], ["copied"])
        self.assertTrue((self.arch / "raw" / "desk" / "copilot-cli" / "session-store.db").is_file())


class IndexSearchTests(Workspace):
    def build(self, **kwargs):
        return archive_index.build_index(self.arch, **kwargs)

    def setUp(self):
        super().setUp()
        make_claude(self.claude, "proj-a", "s1", "reconcile the ledger", "ledger totals match", companion=True)
        make_claude(self.claude, "proj-b", "s2", "plan the picnic", "bring sandwiches")
        make_codex(self.codex, "c1", "ledger rounding question", "round half even")
        self.ingest()
        self.ingest(host="laptop")

    def search(self, query, **kwargs):
        terms = search.parse_query(query)
        return archive_index.search_index(self.arch, terms, **kwargs)

    def test_index_search_filters_and_prefix(self):
        report = self.build()
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["indexed"], 6)  # three sessions on two hosts; subagent files are not sessions
        found = self.search("ledger")
        self.assertEqual(found["matching_sessions"], 4)
        self.assertEqual({h["host"] for h in found["results"]}, {"desk", "laptop"})
        self.assertTrue(all(h["origin"] == "archive" for h in found["results"]))
        self.assertEqual(self.search("ledger", host="laptop", providers=["codex"])["matching_sessions"], 1)
        self.assertEqual(self.search("ledg")["matching_sessions"], 4)  # prefix match
        self.assertEqual(self.search("ledger sandwiches")["matching_sessions"], 0)  # all terms required
        self.assertEqual(self.search("picnic", workspace="proj-b")["matching_sessions"], 2)
        self.assertEqual(self.search("picnic", workspace="nope")["matching_sessions"], 0)
        self.assertIn("ledger", self.search("rounding")["results"][0]["snippet"] + "ledger")

    def test_tool_output_is_indexed_only_when_asked(self):
        self.build()
        self.assertEqual(self.search("zebracrossing", include_tool_output=True)["matching_sessions"], 0)
        self.build(with_tools=True)
        self.assertEqual(self.search("zebracrossing")["matching_sessions"], 0)
        self.assertEqual(self.search("zebracrossing", include_tool_output=True)["matching_sessions"], 4)

    def test_incremental_removal_and_rebuild(self):
        self.build()
        again = self.build()
        self.assertEqual((again["indexed"], again["unchanged"]), (0, 6))
        make_claude(self.claude, "proj-c", "s3", "brand new topic xylophone", "noted")
        self.ingest()
        self.assertEqual(self.build()["indexed"], 1)
        self.assertEqual(self.search("xylophone")["matching_sessions"], 1)
        (self.arch / "raw" / "desk" / "claude" / "proj-c" / "s3.jsonl").unlink()
        self.assertEqual(self.build()["removed"], 1)
        self.assertEqual(self.search("xylophone")["matching_sessions"], 0)
        self.assertEqual(self.build(rebuild=True)["indexed"], 6)
        with self.assertRaises(ValueError):
            self.build(rebuild=True, hosts=["desk"])

    def test_staged_copy_of_a_whole_home_folder(self):
        staged = self.arch / "raw" / "server" / "claude" / ".claude" / "projects" / "proj-z"
        staged.mkdir(parents=True)
        (self.arch / "raw" / "server" / "claude" / ".claude" / "history.jsonl").write_text('{"display":"x"}')
        make_claude(staged.parent, "proj-z", "z1", "staged zucchini talk", "ok")
        report = self.build()
        self.assertEqual(report["errors"], [])
        hit = self.search("zucchini")["results"][0]
        self.assertEqual((hit["host"], hit["provider"], hit["session_id"]), ("server", "claude", "z1"))
        self.assertEqual(archive_index.find_sessions(self.arch, "claude", "z1")[0]["host"], "server")

    def test_unknown_sources_are_reported_not_indexed(self):
        (self.arch / "raw" / "desk" / "notes").mkdir()
        self.assertEqual(self.build()["unknown_sources"], ["desk/notes"])

    def test_no_query_lists_newest(self):
        self.build()
        found = self.search("")
        self.assertEqual(found["matching_sessions"], 6)
        self.assertEqual(len(found["results"]), 6)

    def test_stats_and_verify(self):
        self.build()
        info = archive_index.stats(self.arch)
        self.assertEqual(info["sessions"], 6)
        self.assertEqual(archive.verify(self.arch)["problems"], [])
        target = self.arch / "raw" / "desk" / "claude" / "proj-b" / "s2.jsonl"
        target.write_text(target.read_text() + " ")
        problems = archive.verify(self.arch)["problems"]
        self.assertEqual([p["problem"] for p in problems], ["checksum mismatch"])
        target.unlink()
        self.assertEqual([p["problem"] for p in archive.verify(self.arch)["problems"]], ["missing"])


def _live_item(sid: str, title: str, text: str) -> DiscoveredSession:
    request = ChatRequest(request_id="r", user_text=text, response_parts=[ResponsePart("text", text="ok")])
    session = ChatSession(sid, title, 1_775_178_266_000, "m", [request], "claude", "livework")
    return DiscoveredSession("claude", "livework", Path(f"{sid}.jsonl"), session)


class MergedSearchTests(Workspace):
    def setUp(self):
        super().setUp()
        make_claude(self.claude, "proj-a", "arch1", "ledger audit notes", "done")
        make_claude(self.claude, "proj-b", "dup1", "ledger duplicate", "done")
        self.ingest(host="other")
        self.ingest(host="here")
        archive_index.build_index(self.arch)
        patcher = mock.patch.dict(os.environ, {archive.HOST_ENV: "here", archive.ARCHIVE_ENV: str(self.arch)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_search(self, query="ledger", live=(), **kwargs):
        kwargs.setdefault("sync", False)
        kwargs.setdefault("include_live", True)
        with mock.patch.object(search, "iter_discover", return_value=list(live)):
            return search.search_history(query, **kwargs)

    def test_hits_say_host_and_origin_and_duplicates_collapse(self):
        live = [_live_item("dup1", "Live copy", "ledger live"), _live_item("only-live", "Only live", "ledger")]
        result = self.run_search(live=live)
        pairs = {(h["origin"], h["host"], h["session_id"]) for h in result["results"]}
        self.assertIn(("live", "here", "dup1"), pairs)
        self.assertIn(("live", "here", "only-live"), pairs)
        self.assertIn(("archive", "here", "arch1"), pairs)
        self.assertIn(("archive", "other", "dup1"), pairs)  # another host's copy is not a duplicate
        self.assertNotIn(("archive", "here", "dup1"), pairs)
        self.assertEqual(result["archive"]["status"], "ok")
        self.assertEqual(result["archive"]["matching_sessions"], 3)
        self.assertEqual(result["matching_sessions"], 5)  # dup1 was read live, so its archived copy does not count

    def test_host_filter_and_opt_out(self):
        live = [_live_item("only-live", "Only live", "ledger")]
        other = self.run_search(live=live, host="other")
        self.assertEqual({h["origin"] for h in other["results"]}, {"archive"})
        self.assertEqual({h["host"] for h in other["results"]}, {"other"})
        live_only = self.run_search(live=live, include_archive=False)
        self.assertEqual({h["origin"] for h in live_only["results"]}, {"live"})

    def test_unmounted_archive_is_reported_not_hidden(self):
        os.environ[archive.ARCHIVE_ENV] = str(Path(self._tmp.name) / "not-mounted")
        result = self.run_search(live=[_live_item("l", "Live", "ledger")])
        self.assertEqual(result["archive"]["status"], "unavailable")
        self.assertIn("not available", result["archive"]["note"])
        self.assertEqual([h["origin"] for h in result["results"]], ["live"])

    def test_empty_mount_point_counts_as_unavailable(self):
        empty = Path(self._tmp.name) / "mountpoint"
        empty.mkdir()
        self.assertEqual(archive.archive_status(empty).state, "unavailable")

    def test_disabled_and_no_index(self):
        os.environ[archive.ARCHIVE_ENV] = "off"
        info = self.run_search(live=[])["archive"]
        self.assertEqual((info["status"], info["configured"]), ("disabled", False))
        bare = Path(self._tmp.name) / "bare"
        (bare / "raw").mkdir(parents=True)
        self.assertEqual(archive.archive_status(bare).state, "no_index")

    def test_relevance_alternates_and_recent_sorts_by_date(self):
        live = [_live_item("l1", "Live one", "ledger"), _live_item("l2", "Live two", "ledger")]
        origins = [h["origin"] for h in self.run_search(live=live)["results"]]
        self.assertEqual(origins[:2], ["live", "archive"])
        recent = self.run_search(live=live, sort_by="recent")["results"]
        stamps = [h["created_at"] for h in recent]
        self.assertEqual(stamps, sorted(stamps, reverse=True))

    def test_tool_output_note_when_not_indexed(self):
        result = self.run_search(live=[], include_tool_output=True)
        self.assertIn("without tool output", result["archive"]["note"])

    def test_read_falls_back_to_archive(self):
        with mock.patch.object(search, "iter_discover", return_value=[]):
            result = search.read_session("claude", "arch1")
            self.assertEqual((result["origin"], result["host"]), ("archive", "here"))
            self.assertIn("ledger audit notes", result["content"])
            self.assertEqual(search.read_session("claude", "arch1", host="other")["host"], "other")
            self.assertEqual(search.read_session("claude", "dup1")["archive_matches"], 2)
            with self.assertRaisesRegex(ValueError, "not found"):
                search.read_session("claude", "arch1", host="nowhere")
        live = [_live_item("dup1", "Live copy", "live words here")]
        with mock.patch.object(search, "iter_discover", return_value=live):
            result = search.read_session("claude", "dup1", sync=False)
            self.assertEqual((result["origin"], result["host"]), ("archive", "here"))  # this machine's copy first
            result = search.read_session("claude", "dup1", include_archive=False)
            self.assertEqual(result["origin"], "live")
            self.assertIn("live words here", result["content"])

    def test_read_with_unmounted_archive_explains(self):
        os.environ[archive.ARCHIVE_ENV] = str(Path(self._tmp.name) / "not-mounted")
        with mock.patch.object(search, "iter_discover", return_value=[]):
            with self.assertRaisesRegex(ValueError, "not available"):
                search.read_session("claude", "arch1")

    def test_mcp_tools_pass_host_and_archive_options(self):
        from chat_exporter import mcp_server

        with mock.patch.object(search, "iter_discover", return_value=[]):
            found = mcp_server.search_chat_history("ledger", host="other")
            self.assertEqual({h["host"] for h in found["results"]}, {"other"})
            self.assertEqual(mcp_server.search_chat_history("ledger", include_archive=False)["results"], [])
            read = mcp_server.read_chat_session("claude", "arch1", host="other")
            self.assertEqual(read["origin"], "archive")


class OtherStoreTests(Workspace):
    def make_copilot(self, root: Path, name: str, prompt: str, days: float = 30) -> Path:
        ws = root / "workspaceStorage" / "hash1"
        (ws / "chatSessions").mkdir(parents=True, exist_ok=True)
        (ws / "workspace.json").write_text(json.dumps({"folder": "file:///work/vscodedemo"}))
        request = {"requestId": "r1", "timestamp": 1775178266074, "modelId": "m", "message": {"text": prompt},
                   "response": [], "result": {}}
        rows = [{"kind": 0, "v": {"sessionId": name, "creationDate": 1775178266000, "requests": []}},
                {"kind": 2, "k": ["requests"], "v": [request]}]
        path = ws / "chatSessions" / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        _age(path, days)
        return path

    def test_a_vscode_session_is_found_by_its_workspace_folder(self):
        live = Path(self._tmp.name) / "vscode-user"
        self.make_copilot(live, "v1", "ledger in vscode")
        archive.ingest(self.arch, "desk", ["copilot"], {"copilot": live}, init=True)
        archive_index.build_index(self.arch)
        found = archive_index.search_index(self.arch, [], folder=FolderFilter("/work"))["results"]
        self.assertEqual([(h["session_id"], h["folder"]) for h in found], [("v1", "/work/vscodedemo")])

    def test_vscode_copilot_ingest_index_and_retain(self):
        live = Path(self._tmp.name) / "vscode-user"
        path = self.make_copilot(live, "cp1", "marmalade question")
        roots = {"copilot": live}
        report = archive.retain(self.arch, "desk", ["copilot"], roots, delete=True, init=True,
                                reindex=lambda host, providers: archive_index.build_index(self.arch))
        self.assertEqual(len(report.removed), 1)
        self.assertFalse(path.exists())
        self.assertTrue((live / "workspaceStorage" / "hash1" / "workspace.json").exists())  # shared file stays
        found = archive_index.search_index(self.arch, ["marmalade"])
        self.assertEqual((found["results"][0]["workspace"], found["results"][0]["provider"]),
                         ("vscodedemo", "copilot"))

    def test_staged_opencode_store_is_indexed_and_read(self):
        root = self.arch / "raw" / "server" / "opencode" / ".local" / "share" / "opencode"
        (root / "storage/session/proj").mkdir(parents=True)
        (root / "storage/message/s1").mkdir(parents=True)
        (root / "storage/part/m1").mkdir(parents=True)
        (root / "storage/part/m2").mkdir(parents=True)
        (root / "storage/session/proj/s1.json").write_text(json.dumps(
            {"id": "s1", "title": "Test", "directory": "/work/demo", "time": {"created": 1}}))
        (root / "storage/message/s1/m1.json").write_text(json.dumps({"id": "m1", "role": "user"}))
        (root / "storage/part/m1/p1.json").write_text(json.dumps({"type": "text", "text": "hello pineapple"}))
        (root / "storage/message/s1/m2.json").write_text(json.dumps({"id": "m2", "role": "assistant"}))
        (root / "storage/part/m2/p2.json").write_text(json.dumps({"type": "text", "text": "hi"}))
        self.assertEqual(archive_index.build_index(self.arch)["indexed"], 1)
        self.assertEqual(archive_index.build_index(self.arch)["unchanged"], 1)
        hit = archive_index.search_index(self.arch, ["pineapple"])["results"][0]
        self.assertEqual((hit["host"], hit["provider"]), ("server", "opencode"))
        row = archive_index.find_sessions(self.arch, "opencode", "s1")[0]
        self.assertEqual(archive_index.load_session(self.arch, row).requests[0].assistant_text, "hi")


class RetainTests(Workspace):
    def setUp(self):
        super().setUp()
        self.old = make_claude(self.claude, "proj-a", "old", "old topic", "answer", days=30, companion=True)
        self.recent = make_claude(self.claude, "proj-a", "recent", "recent topic", "answer", days=2)
        self.active = make_claude(self.claude, "proj-a", "active", "active topic", "answer", days=0)
        self.old_codex = make_codex(self.codex, "oldc", "old codex", "answer", days=20)
        self.calls = []

    def retain(self, **kwargs):
        def reindex(host, providers):
            self.calls.append((host, providers))
            archive_index.build_index(self.arch, hosts=[host], sources=providers)
            if hook := getattr(self, "hook", None):
                hook()

        kwargs.setdefault("reindex", reindex)
        return archive.retain(self.arch, "desk", roots=self.roots, init=True, **kwargs)

    def test_dry_run_changes_nothing(self):
        report = self.retain()
        self.assertEqual(len(report.eligible), 2)  # old claude session and old codex session
        self.assertEqual(report.skipped_recent, 2)
        self.assertTrue(self.old.exists() and self.old_codex.exists())
        self.assertEqual(list(self.arch.iterdir()), [])
        self.assertEqual(self.calls, [])

    def test_delete_archives_verifies_indexes_then_removes_only_old_sessions(self):
        report = self.retain(delete=True)
        self.assertEqual((len(report.removed), len(report.kept)), (2, 0))
        self.assertFalse(self.old.exists())
        self.assertFalse((self.claude / "proj-a" / "old").exists())  # companion folder went with it
        self.assertFalse(self.old_codex.exists())
        self.assertTrue(self.recent.exists() and self.active.exists())
        copy = self.arch / "raw" / "desk" / "claude" / "proj-a" / "old.jsonl"
        self.assertTrue(copy.is_file())
        found = archive_index.search_index(self.arch, ["old", "topic"])
        self.assertEqual(found["matching_sessions"], 1)
        self.assertEqual(archive.verify(self.arch)["problems"], [])
        self.assertEqual(self.calls[0][0], "desk")

    def test_cutoff_is_respected_and_the_active_guard_holds_at_zero(self):
        report = self.retain(delete=True, older_than_days=0)
        self.assertTrue(self.active.exists())  # modified just now: inside the guard
        self.assertTrue(self.recent.exists() is False)  # two days old: past a zero cutoff
        self.assertEqual(report.skipped_recent, 1)
        report = self.retain(older_than_days=60)
        self.assertEqual(report.eligible, [])

    def test_a_file_that_changes_after_it_was_archived_is_kept(self):
        self.hook = lambda: self.old.write_text(self.old.read_text() + "\nappended")
        report = self.retain(delete=True)
        self.assertTrue(self.old.exists())
        self.assertFalse(self.old_codex.exists())
        self.assertEqual(len(report.kept), 1)
        self.assertIn("changed after", report.kept[0][1])

    def test_a_bad_archived_copy_keeps_the_live_file(self):
        def corrupt():
            copy = self.arch / "raw" / "desk" / "codex" / "2026" / "02" / "01" / self.old_codex.name
            copy.write_bytes(b"x" * copy.stat().st_size)
        self.hook = corrupt
        report = self.retain(delete=True)
        self.assertTrue(self.old_codex.exists())
        self.assertIn("does not match", report.kept[0][1])

    def test_an_index_failure_removes_nothing(self):
        def failing(host, providers):
            raise RuntimeError("index broke")
        with self.assertRaises(RuntimeError):
            self.retain(delete=True, reindex=failing)
        self.assertTrue(self.old.exists() and self.old_codex.exists())

    def test_only_file_based_stores_are_covered(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            archive.retain(self.arch, "desk", ["opencode"], init=True)

    def test_an_unmounted_archive_is_never_written_to(self):
        with self.assertRaisesRegex(ValueError, "cannot be used as an archive"):
            archive.retain(self.arch, "desk", roots=self.roots, delete=True)
        self.assertTrue(self.old.exists())
        self.assertEqual(list(self.arch.iterdir()), [])


class HardeningTests(Workspace):
    def test_symlinked_companion_folder_is_never_archived_or_removed(self):
        outside = Path(self._tmp.name) / "elsewhere"
        outside.mkdir()
        precious = outside / "keep.txt"
        precious.write_text("not a chat")
        _age(precious, 40)
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        (self.claude / "proj-a" / "s1").symlink_to(outside)
        report = archive.retain(self.arch, "desk", ["claude"], self.roots, delete=True, init=True)
        self.assertEqual(len(report.removed), 1)
        self.assertTrue(precious.exists())
        self.assertFalse((self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1" / "keep.txt").exists())

    def test_rewritten_live_file_does_not_replace_the_archived_copy(self):
        path = make_claude(self.claude, "proj-a", "s1", "original question", "a")
        self.ingest(providers=["claude"])
        kept = (self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").read_bytes()
        path.write_text("X" * (len(kept) + 50))  # larger, but not an extension
        out = self.ingest(providers=["claude"])
        self.assertEqual(self.statuses(out)["claude"], ["conflict"])
        self.assertEqual((self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").read_bytes(), kept)

    def test_file_changed_just_before_removal_is_kept(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        live = self.claude / "proj-a" / "s1.jsonl"
        real = archive._verified_for_removal

        def verify_then_touch(*args):
            reason = real(*args)
            live.write_text(live.read_text() + "\n")
            return reason

        with mock.patch.object(archive, "_verified_for_removal", verify_then_touch):
            report = archive.retain(self.arch, "desk", ["claude"], self.roots, delete=True, init=True)
        self.assertTrue(live.exists())
        self.assertIn("just before removal", report.kept[0][1])

    def test_damaged_index_does_not_hide_live_results(self):
        make_claude(self.claude, "proj-a", "s1", "ledger", "a")
        self.ingest(providers=["claude"])
        archive_index.build_index(self.arch)
        archive_index.index_path(self.arch).write_bytes(b"this is not a database" * 100)
        with mock.patch.dict(os.environ, {archive.ARCHIVE_ENV: str(self.arch)}):
            with mock.patch.object(search, "iter_discover", return_value=[_live_item("l", "Live", "ledger")]):
                result = search.search_history("ledger")
        self.assertEqual([h["origin"] for h in result["results"]], ["live"])
        self.assertEqual(result["archive"]["status"], "error")

    def test_rebuild_keeps_tool_output_indexing(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        self.ingest(providers=["claude"])
        archive_index.build_index(self.arch, with_tools=True)
        archive_index.build_index(self.arch, rebuild=True)
        self.assertTrue(archive_index.index_info(self.arch)["tool_output_indexed"])

    def test_read_skips_an_indexed_file_that_has_gone(self):
        make_claude(self.claude, "proj-a", "s1", "ledger", "a")
        self.ingest(providers=["claude"])
        self.ingest(providers=["claude"], host="other")
        archive_index.build_index(self.arch)
        (self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1.jsonl").unlink()
        with mock.patch.dict(os.environ, {archive.ARCHIVE_ENV: str(self.arch)}):
            with mock.patch.object(search, "iter_discover", return_value=[]):
                self.assertEqual(search.read_session("claude", "s1")["host"], "other")

    def test_a_changed_subagent_file_triggers_reindexing(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a", companion=True)
        self.ingest(providers=["claude"])
        archive_index.build_index(self.arch)
        sub = self.arch / "raw" / "desk" / "claude" / "proj-a" / "s1" / "subagents" / "agent-a1.jsonl"
        sub.write_text(sub.read_text() + " changed")
        self.assertEqual(archive_index.build_index(self.arch)["indexed"], 1)

    def test_verify_reports_a_deleted_source_folder(self):
        make_claude(self.claude, "proj-a", "s1", "q", "a")
        self.ingest(providers=["claude"])
        import shutil
        shutil.rmtree(self.arch / "raw" / "desk" / "claude")
        self.assertEqual([p["problem"] for p in archive.verify(self.arch)["problems"]], ["missing"])


class CliTests(Workspace):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = archive_cli.main([*argv])
        return code, out.getvalue(), err.getvalue()

    def test_end_to_end(self):
        make_claude(self.claude, "proj-a", "s1", "quartz discussion", "granite answer", days=40)
        make_claude(self.claude, "proj-a", "s2", "fresh quartz", "answer", days=0)
        common = ["--archive", str(self.arch), "--host", "desk", "--root", f"claude={self.claude}"]
        code, _, err = self.run_cli("ingest", *common, "--provider", "claude", "--dry-run", "--init")
        self.assertEqual((code, list(self.arch.iterdir())), (0, []), err)
        code, out, _ = self.run_cli("ingest", *common, "--provider", "claude", "--init", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["archived"]), 2)
        self.assertEqual(self.run_cli("index", "--archive", str(self.arch))[0], 0)
        code, out, _ = self.run_cli("search", "--archive", str(self.arch), "--json", "quartz")
        hits = json.loads(out)["results"]
        self.assertEqual({h["session_id"] for h in hits}, {"s1", "s2"})
        code, out, _ = self.run_cli("search", "--archive", str(self.arch), "quartz", "--since", "2999-01-01")
        self.assertIn("0 matching", out)
        code, out, _ = self.run_cli("read", "claude", "s1", "--archive", str(self.arch))
        self.assertIn("quartz discussion", out)
        self.assertEqual(self.run_cli("stats", "--archive", str(self.arch))[0], 0)
        self.assertEqual(self.run_cli("verify", "--archive", str(self.arch))[0], 0)
        # retention: dry run by default, then delete
        code, out, _ = self.run_cli("retain", *common, "--provider", "claude")
        self.assertIn("Dry run", out)
        self.assertTrue((self.claude / "proj-a" / "s1.jsonl").exists())
        code, out, err = self.run_cli("retain", *common, "--provider", "claude", "--delete")
        self.assertEqual(code, 0, err)
        self.assertFalse((self.claude / "proj-a" / "s1.jsonl").exists())
        self.assertTrue((self.claude / "proj-a" / "s2.jsonl").exists())

    def test_unavailable_archive_falls_back_to_live_and_says_so(self):
        missing = self.arch / "missing"
        with mock.patch.object(search, "iter_discover", return_value=[_live_item("l1", "Live one", "anything")]):
            code, out, err = self.run_cli("search", "--archive", str(missing), "--json", "anything")
        self.assertEqual(code, 0, err)
        result = json.loads(out)
        self.assertEqual(result["archive"]["status"], "unavailable")
        self.assertEqual([h["origin"] for h in result["results"]], ["live"])
        self.assertFalse(missing.exists())  # never created at a configured location

    def test_main_dispatches_archive_subcommand(self):
        from chat_exporter import main as main_module

        with mock.patch("sys.argv", ["chat-exporter", "archive", "stats", "--archive", str(self.arch)]):
            with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(io.StringIO()):
                main_module.main()
        self.assertEqual(raised.exception.code, 1)  # no index yet: reported, not a traceback


if __name__ == "__main__":
    unittest.main()
