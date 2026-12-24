"""Quoted phrases and date ranges, in the live scan and in the archive index."""

import contextlib
import io
import json
import unittest
from datetime import datetime, timezone
from unittest import mock

from chat_exporter import archive_index, main, mcp_server, search
from chat_exporter.query import Phrase, date_range, parse_query
from test_archive import Workspace, make_claude
from test_archive_sync import SyncWorkspace


def _ms(*parts: int) -> int:
    return int(datetime(*parts, tzinfo=timezone.utc).timestamp() * 1000)


class ParseTests(unittest.TestCase):
    def test_quoted_parts_are_phrases_and_the_rest_are_words(self):
        terms = parse_query('Draft "Release Notes" v2')
        self.assertEqual(terms, ["draft", "release notes", "v2"])
        self.assertEqual([isinstance(t, Phrase) for t in terms], [False, True, False])

    def test_an_unclosed_or_empty_quote_is_ignored(self):
        self.assertEqual(parse_query('release "notes'), ["release", "notes"])
        self.assertFalse(any(isinstance(t, Phrase) for t in parse_query('release "notes')))
        self.assertEqual(parse_query('"" " - "'), [])

    def test_date_range_covers_whole_days_and_checks_order(self):
        self.assertEqual(date_range("2026-01-02", "2026-01-02"), (_ms(2026, 1, 2), _ms(2026, 1, 3) - 1))
        self.assertEqual(date_range("2026-01-02T03:00:00+02:00", None), (_ms(2026, 1, 2, 1), None))
        with self.assertRaises(ValueError):
            date_range("2026-01-03", "2026-01-02")
        with self.assertRaises(ValueError):
            date_range("yesterday", None)


class PhraseSearchTests(Workspace):
    """The live scan and the index must agree on what a phrase matches."""

    def setUp(self):
        super().setUp()
        make_claude(self.claude, "p", "together", "write the release notes now", "done")
        make_claude(self.claude, "p", "apart", "release the build and take notes", "done")
        make_claude(self.claude, "p", "longer", "release notesheet template", "done")
        make_claude(self.claude, "p", "punctuated", "open release_notes.md", "done")
        self.ingest()
        archive_index.build_index(self.arch)

    def test_a_phrase_does_not_run_from_one_message_into_the_next(self):
        self.assertEqual(self.both('"now done"'), set())
        self.assertEqual(self.both("now done"), {"together"})

    def both(self, query):
        terms = parse_query(query)
        indexed = {h["session_id"] for h in archive_index.search_index(self.arch, terms)["results"]}
        items = search.iter_discover({"claude"}, roots={"claude": self.claude})
        live = {h["session_id"] for h in search.search_discovered(items, query)["results"]}
        self.assertEqual(indexed, live, query)
        return indexed

    def test_phrases(self):
        self.assertEqual(self.both("release notes"), {"together", "apart", "longer", "punctuated"})
        self.assertEqual(self.both('"release notes"'), {"together", "punctuated"})
        self.assertEqual(self.both('"Release Notes" write'), {"together"})
        self.assertEqual(self.both('"release_notes.md"'), {"punctuated"})
        self.assertEqual(self.both('"notes"'), {"together", "apart", "punctuated"})  # whole words only


class SurfaceTests(SyncWorkspace):
    def setUp(self):
        super().setUp()
        make_claude(self.claude, "p", "s1", "quartz plan", "ok", days=0)
        with mock.patch.object(search, "iter_discover", return_value=[]):
            hit = search.search_history("quartz")["results"][0]
        self.day = hit["created_at"][:10]

    def test_the_mcp_tool_and_the_cli_take_dates(self):
        with mock.patch.object(search, "iter_discover", return_value=[]):
            inside = mcp_server.search_chat_history("quartz", since=self.day, until=self.day)
            outside = mcp_server.search_chat_history("quartz", until="2001-01-01")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main._run_search_cmd(["quartz", "--since", self.day, "--json"])
        self.assertEqual(self.ids(inside), {"s1"})
        self.assertEqual(self.ids(outside), set())
        self.assertEqual(self.ids(json.loads(out.getvalue())), {"s1"})

    def test_a_phrase_also_selects_turns(self):
        with mock.patch.object(search, "iter_discover", return_value=[]):
            self.assertEqual(search.read_session("claude", "s1", query='"quartz plan"')["selected_turns"], [1])
            self.assertEqual(search.read_session("claude", "s1", query='"plan quartz"')["selected_turns"], [])


if __name__ == "__main__":
    unittest.main()
