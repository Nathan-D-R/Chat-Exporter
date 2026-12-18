"""Synthetic tests for spend/usage extraction, OpenCode v2, live-file safety, MCP tool, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from chat_exporter import archive, archive_index, io_util, main as cli, mcp_server
from chat_exporter.parser import NANO_AIU_PER_CREDIT, USD_PER_AI_CREDIT, parse_session
from chat_exporter.providers import (
    discover_claude,
    discover_copilot_cli,
    discover_copilot_desktop,
    discover_opencode,
    parse_agy,
    parse_claude,
    parse_codex,
    parse_copilot_cli,
)
from chat_exporter.tables import TableRows, read_events, write_parquet
from chat_exporter.usage import analyze_sessions, analyze_usage


def _pb_field(number: int, value: bytes) -> bytes:
    def varint(n: int) -> bytes:
        out = bytearray()
        while n > 127:
            out.append((n & 127) | 128)
            n >>= 7
        out.append(n)
        return bytes(out)

    return varint((number << 3) | 2) + varint(len(value)) + value


class OpenCodeV2Tests(unittest.TestCase):
    def test_opencode_session_v2_parts_content_fallback_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = sqlite3.connect(root / "opencode.db")
            db.execute(
                "CREATE TABLE session_v2 ("
                "id TEXT PRIMARY KEY, project_id TEXT, workspace_id TEXT, parent_id TEXT,"
                " directory TEXT, title TEXT, version TEXT, cost REAL,"
                " tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning INTEGER,"
                " tokens_cache_read INTEGER, tokens_cache_write INTEGER,"
                " model TEXT, time_created INTEGER, time_updated INTEGER)"
            )
            db.execute(
                "CREATE TABLE session_message ("
                "id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,"
                " time_created INTEGER, time_updated INTEGER, data TEXT)"
            )
            db.execute(
                "CREATE TABLE session_part ("
                "message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,"
                " call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT)"
            )
            # Legacy tables with one overlapping session and one legacy-only session.
            db.execute(
                "CREATE TABLE session (id TEXT, directory TEXT, title TEXT, model TEXT,"
                " version TEXT, time_created INTEGER)"
            )
            db.execute("CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT)")
            db.execute("CREATE TABLE part (id TEXT, message_id TEXT, data TEXT)")

            db.execute(
                "INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "v2-shared", "proj-1", None, None, "/work/alpha", "V2 Title", "2.0.0",
                    0.075, 1500, 320, 40, 2000, 100,
                    json.dumps({"id": "model-alpha", "providerID": "prov"}), 1_775_000_000_000, 1_775_000_010_000,
                ),
            )
            # User message (text directly in data)
            db.execute(
                "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
                ("m1", "v2-shared", "user", 1, 1_775_000_001_000, 1_775_000_001_000,
                 json.dumps({"text": "check status", "time": {"created": 1_775_000_001_000}})),
            )
            # Assistant message 1: parts stored in session_part table
            db.execute(
                "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
                ("m2", "v2-shared", "assistant", 2, 1_775_000_002_000, 1_775_000_004_000,
                 json.dumps({
                     "agent": "build",
                     "model": {"id": "model-alpha", "providerID": "prov"},
                     "finish": "tool-calls",
                     "cost": 0.025,
                     "tokens": {"input": 500, "output": 120, "reasoning": 10,
                                "cache": {"read": 800, "write": 100}},
                     "time": {"created": 1_775_000_002_000, "completed": 1_775_000_004_000},
                 })),
            )
            db.executemany(
                "INSERT INTO session_part VALUES (?,?,?,?,?,?,?,?)",
                [
                    ("m2", "v2-shared", 0, "reasoning", None, 1, 2,
                     json.dumps({"type": "reasoning", "text": "plan"})),
                    ("m2", "v2-shared", 1, "tool", "call-1", 2, 3,
                     json.dumps({
                         "type": "tool", "id": "call-1", "name": "edit",
                         "state": {
                             "status": "completed",
                             "input": {"path": "/work/alpha/app.py"},
                             "content": [{"type": "text", "text": "edited ok"}],
                             "metadata": {"exit": 0},
                         },
                         "time": {"created": 100, "ran": 120, "completed": 170},
                     })),
                ],
            )
            # Assistant message 2: parts embedded in data.content (no session_part rows)
            db.execute(
                "INSERT INTO session_message VALUES (?,?,?,?,?,?,?)",
                ("m3", "v2-shared", "assistant", 3, 1_775_000_005_000, 1_775_000_006_000,
                 json.dumps({
                     "agent": "build",
                     "model": {"id": "model-beta", "providerID": "prov"},
                     "finish": "stop",
                     "cost": 0.05,
                     "tokens": {"input": 1000, "output": 200, "reasoning": 30,
                                "cache": {"read": 1200, "write": 0}},
                     "content": [{"type": "text", "text": "all set"}],
                     "time": {"created": 1_775_000_005_000, "completed": 1_775_000_006_000},
                 })),
            )
            # Overlapping id in legacy `session` must be skipped because session_v2 won.
            db.execute(
                "INSERT INTO session VALUES (?,?,?,?,?,?)",
                ("v2-shared", "/work/alpha", "Old Duplicate", '{"id":"old"}', "1.0", 1_775_000_000_000),
            )
            db.executemany(
                "INSERT INTO message VALUES (?,?,?,?)",
                [("lm1", "v2-shared", 1, '{"role":"user"}'), ("lm2", "v2-shared", 2, '{"role":"assistant"}')],
            )
            db.executemany(
                "INSERT INTO part VALUES (?,?,?)",
                [("lp1", "lm1", '{"type":"text","text":"dup"}'), ("lp2", "lm2", '{"type":"text","text":"dup"}')],
            )
            # Legacy-only session with message-level cost
            db.execute(
                "INSERT INTO session VALUES (?,?,?,?,?,?)",
                ("v1-only", "/work/beta", "Legacy", '{"id":"model-v1"}', "1.1", 1_775_000_020_000),
            )
            db.executemany(
                "INSERT INTO message VALUES (?,?,?,?)",
                [
                    ("om1", "v1-only", 1, '{"role":"user"}'),
                    ("om2", "v1-only", 2, json.dumps({
                        "role": "assistant", "modelID": "model-v1", "cost": 0.012,
                        "tokens": {"input": 100, "output": 20, "cache": {"read": 50, "write": 0}},
                    })),
                ],
            )
            db.executemany(
                "INSERT INTO part VALUES (?,?,?)",
                [("op1", "om1", '{"type":"text","text":"hi"}'), ("op2", "om2", '{"type":"text","text":"ok"}')],
            )
            db.commit()
            db.close()

            discovered = [d.session for d in discover_opencode(root) if d.session]
            self.assertEqual([s.session_id for s in discovered], ["v2-shared", "v1-only"])

            v2 = discovered[0]
            self.assertEqual((v2.title, v2.workspace, v2.agent_version), ("V2 Title", "alpha", "2.0.0"))
            req = v2.requests[0]
            self.assertEqual(req.user_text, "check status")
            self.assertEqual(req.assistant_text, "all set")
            self.assertEqual(req.edited_files, ["/work/alpha/app.py"])
            self.assertEqual((req.tool_calls[0].name, req.tool_calls[0].output, req.tool_calls[0].duration_ms),
                             ("edit", "edited ok", 50))
            self.assertAlmostEqual(req.cost_usd, 0.075)
            self.assertIsNotNone(v2.usage)
            self.assertAlmostEqual(v2.usage.cost_usd, 0.075)
            self.assertEqual(
                (v2.usage.calls, v2.usage.input_tokens, v2.usage.output_tokens,
                 v2.usage.cache_read_tokens, v2.usage.cache_write_tokens, v2.usage.reasoning_tokens),
                (2, 1500, 320, 2000, 100, 40),
            )
            self.assertEqual({m.model: round(m.cost_usd, 4) for m in v2.usage.by_model},
                             {"model-alpha": 0.025, "model-beta": 0.05})

            v1 = discovered[1]
            self.assertAlmostEqual(v1.cost_usd, 0.012)
            self.assertEqual(v1.usage.calls, 1)

    def test_opencode_session_v2_null_data_rows_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = sqlite3.connect(root / "opencode.db")
            db.execute(
                "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, directory TEXT, title TEXT,"
                " version TEXT, cost REAL, model TEXT, time_created INTEGER)"
            )
            db.execute(
                "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT,"
                " seq INTEGER, time_created INTEGER, data TEXT)"
            )
            db.execute(
                "CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER,"
                " type TEXT, call_id TEXT, data TEXT)"
            )
            db.execute(
                "INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?)",
                ("v2-nulls", "/work/nulls", "Null Safe", "2.0", 0.01, '{"id":"m1"}', 1_775_000_000_000),
            )
            db.executemany(
                "INSERT INTO session_message VALUES (?,?,?,?,?,?)",
                [
                    ("m0", "v2-nulls", "user", 0, 1, None),
                    ("m1", "v2-nulls", "user", 1, 2, json.dumps({"text": "still works"})),
                    ("m2", "v2-nulls", "assistant", 2, 3, None),
                    ("m3", "v2-nulls", "assistant", 3, 4, json.dumps({"cost": 0.01})),
                ],
            )
            db.executemany(
                "INSERT INTO session_part VALUES (?,?,?,?,?,?)",
                [
                    ("m3", "v2-nulls", 0, "text", None, None),
                    ("m3", "v2-nulls", 1, "text", None, json.dumps({"type": "text", "text": "ok"})),
                ],
            )
            db.commit()
            db.close()

            discovered = list(discover_opencode(root))
            self.assertEqual(len(discovered), 1)
            self.assertEqual(discovered[0].error, "")
            self.assertEqual(discovered[0].session.requests[0].assistant_text, "ok")


class ClaudeUsageTests(unittest.TestCase):
    def test_claude_cost_state_and_subagents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj-a"
            sub_dir = proj / "sess-c1" / "subagents"
            sub_dir.mkdir(parents=True)

            # Subagent transcript with repeated message id (must deduplicate) + meta.json
            (sub_dir / "agent-sub1.meta.json").write_text(json.dumps({
                "agentType": "research",
                "description": "inspect modules",
                "pickedEffortModel": "claude-haiku-test",
            }))
            (sub_dir / "agent-sub1.jsonl").write_text("\n".join(json.dumps(r) for r in [
                {"type": "user", "isSidechain": True, "message": {"role": "user", "content": "look"}},
                {"type": "assistant", "isSidechain": True, "message": {
                    "role": "assistant", "id": "sub_m1", "model": "claude-haiku-test",
                    "usage": {"input_tokens": 100, "output_tokens": 30,
                              "cache_read_input_tokens": 400, "cache_creation_input_tokens": 50,
                              "output_tokens_details": {"thinking_tokens": 12}},
                    "content": [{"type": "thinking", "thinking": "hmm"}]}},
                {"type": "assistant", "isSidechain": True, "message": {
                    "role": "assistant", "id": "sub_m1", "model": "claude-haiku-test",
                    "usage": {"input_tokens": 100, "output_tokens": 45,
                              "cache_read_input_tokens": 400, "cache_creation_input_tokens": 50,
                              "output_tokens_details": {"thinking_tokens": 15}},
                    "content": [{"type": "text", "text": "found it"}]}},
                # Assistant records lacking `usage` must not overwrite sub_m1 or inflate calls.
                {"type": "assistant", "isSidechain": True, "message": {
                    "role": "assistant", "id": "sub_m1", "model": "claude-haiku-test",
                    "content": [{"type": "text", "text": "trailing"}]}},
                {"type": "assistant", "isSidechain": True, "message": {
                    "role": "assistant", "id": "sub_nousage", "model": "claude-haiku-test",
                    "content": [{"type": "text", "text": "no usage"}]}},
            ]))

            path = proj / "sess-c1.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in [
                {"type": "user", "uuid": "u1", "timestamp": "2026-06-01T10:00:00Z",
                 "cwd": "/work/proj-a", "message": {"role": "user", "content": "analyze"}},
                {"type": "assistant", "timestamp": "2026-06-01T10:00:05Z", "message": {
                    "role": "assistant", "id": "main_m1", "model": "claude-sonnet-test",
                    "usage": {"input_tokens": 200, "output_tokens": 80,
                              "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 120,
                              "output_tokens_details": {"thinking_tokens": 20}},
                    "content": [{"type": "text", "text": "done"}]}},
                # Earlier cost-state snapshot (superseded by final snapshot)
                {"type": "cost-state", "sessionId": "sess-c1", "totalCostUSD": 0.10,
                 "modelUsage": {"claude-sonnet-test": {"inputTokens": 100, "outputTokens": 40, "costUSD": 0.10}}},
                # Final cost-state snapshot
                {"type": "cost-state", "sessionId": "sess-c1", "totalCostUSD": 0.42,
                 "totalAPIDuration": 4500, "totalToolDuration": 900, "totalDuration": 5400,
                 "hasUnknownModelCost": False,
                 "modelUsage": {
                     "claude-sonnet-test": {
                         "inputTokens": 200, "outputTokens": 80, "thinkingTokens": 20,
                         "cacheReadInputTokens": 1000, "cacheCreationInputTokens": 120, "costUSD": 0.35,
                     },
                     "claude-haiku-test": {
                         "inputTokens": 100, "outputTokens": 45, "thinkingTokens": 15,
                         "cacheReadInputTokens": 400, "cacheCreationInputTokens": 50, "costUSD": 0.07,
                     },
                 }},
            ]))

            # discover_claude should skip subagents/agent-sub1.jsonl as a top-level session
            found = list(discover_claude(root))
            self.assertEqual(len(found), 1)
            session = found[0].session
            self.assertIsNotNone(session.usage)
            self.assertAlmostEqual(session.cost_usd, 0.42)
            self.assertEqual(session.requests[0].reasoning_tokens, 20)
            self.assertEqual(
                (session.usage.calls, session.usage.input_tokens, session.usage.output_tokens,
                 session.usage.cache_read_tokens, session.usage.cache_write_tokens,
                 session.usage.reasoning_tokens),
                (2, 300, 125, 1400, 170, 35),
            )
            self.assertEqual((session.usage.api_duration_ms, session.usage.tool_duration_ms), (4500, 900))
            self.assertEqual(len(session.usage.subagents), 1)
            sub = session.usage.subagents[0]
            self.assertEqual((sub.agent_id, sub.agent_type, sub.description, sub.model),
                             ("sub1", "research", "inspect modules", "claude-haiku-test"))
            self.assertEqual((sub.calls, sub.input_tokens, sub.output_tokens, sub.reasoning_tokens),
                             (1, 100, 45, 15))

    def test_claude_without_cost_state_keeps_cost_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sess-nocost.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in [
                {"type": "user", "uuid": "u1", "timestamp": "2026-06-01T10:00:00Z",
                 "cwd": "/work/proj", "message": {"role": "user", "content": "hi"}},
                {"type": "assistant", "message": {
                    "role": "assistant", "id": "m1", "model": "claude-test",
                    "usage": {"input_tokens": 50, "output_tokens": 25},
                    "content": [{"type": "text", "text": "hello"}]}},
            ]))
            session = parse_claude(path)
            self.assertIsNone(session.cost_usd)
            self.assertEqual((session.usage.calls, session.usage.input_tokens, session.usage.output_tokens),
                             (1, 50, 25))


class CopilotCliUsageTests(unittest.TestCase):
    def test_usage_records_dedup_token_details_and_subagent_attribution(self):
        events = [
            {"type": "session.start", "id": "e0", "timestamp": "2026-07-01T12:00:00Z", "data": {
                "sessionId": "cp-1", "copilotVersion": "2.0.0", "context": {"cwd": "/work/shop"}}},
            {"type": "user.message", "id": "e1", "timestamp": "2026-07-01T12:00:01Z",
             "data": {"content": "audit scripts"}},
            # Primary usage record with totalNanoAiu = 2.5 credits ($0.025)
            {"type": "session.usage_record", "id": "e2", "timestamp": "2026-07-01T12:00:02Z", "data": {
                "usage": {
                    "accounting": {"usageId": "u-main-1"},
                    "model": "gpt-main",
                    "initiator": "user",
                    "inputTokens": 1000, "outputTokens": 200,
                    "cacheReadTokens": 500, "cacheWriteTokens": 100, "reasoningTokens": 50,
                    "duration": 1200,
                    "copilotUsage": {"totalNanoAiu": int(2.5 * NANO_AIU_PER_CREDIT)},
                }}},
            # Duplicate accounting.usageId must be ignored
            {"type": "session.usage_record", "id": "e2-dup", "timestamp": "2026-07-01T12:00:02Z", "data": {
                "usage": {
                    "accounting": {"usageId": "u-main-1"},
                    "model": "gpt-main",
                    "initiator": "user",
                    "inputTokens": 1000, "outputTokens": 200,
                    "copilotUsage": {"totalNanoAiu": int(2.5 * NANO_AIU_PER_CREDIT)},
                }}},
            # Subagent started + usage record using tokenDetails fallback (no totalNanoAiu)
            {"type": "subagent.started", "id": "e3", "agentId": "ag-7", "timestamp": "2026-07-01T12:00:03Z",
             "data": {
                 "agentName": "explorer", "agentDisplayName": "Code Explorer",
                 "agentType": "explore", "agentDescription": "scan files", "model": "gpt-mini",
             }},
            {"type": "session.usage_record", "id": "e4", "agentId": "ag-7", "timestamp": "2026-07-01T12:00:04Z",
             "data": {
                 "usage": {
                     "accounting": {"usageId": "u-sub-1"},
                     "model": "gpt-mini",
                     "initiator": "sub-agent",
                     "inputTokens": 400, "outputTokens": 80,
                     "cacheReadTokens": 200, "cacheWriteTokens": 0, "reasoningTokens": 10,
                     "duration": 500,
                     "copilotUsage": {
                         "tokenDetails": [
                             {"batchSize": 1000, "costPerBatch": 1_000_000_000, "tokenCount": 500, "tokenType": "input"},
                             {"batchSize": 1000, "costPerBatch": 5_000_000_000, "tokenCount": 100, "tokenType": "output"},
                         ],
                     },
                 }}},
            # A model.model_call_success in the same session must NOT double-count when session.usage_record exists.
            {"type": "model.model_call_success", "id": "e5", "timestamp": "2026-07-01T12:00:05Z",
             "data": {"model": "gpt-main", "inputTokens": 9999, "outputTokens": 9999}},
            {"type": "assistant.message", "id": "e6", "timestamp": "2026-07-01T12:00:06Z",
             "data": {"model": "gpt-main", "content": "complete"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session-state" / "cp-1" / "events.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(json.dumps(e) for e in events))
            session = parse_copilot_cli(path, {})

        self.assertIsNotNone(session.usage)
        # Main = 2.5 credits, Subagent = 0.5 + 0.5 = 1.0 credit -> total 3.5 credits = $0.035
        self.assertAlmostEqual(session.ai_credits, 3.5, places=6)
        self.assertAlmostEqual(session.cost_usd, 3.5 * USD_PER_AI_CREDIT, places=6)
        self.assertEqual((session.usage.calls, session.usage.input_tokens, session.usage.output_tokens),
                         (2, 1400, 280))
        self.assertEqual((session.usage.cache_read_tokens, session.usage.cache_write_tokens,
                          session.usage.reasoning_tokens), (700, 100, 60))
        self.assertEqual(session.usage.api_duration_ms, 1700)
        self.assertEqual(len(session.usage.subagents), 1)
        sub = session.usage.subagents[0]
        self.assertEqual((sub.agent_id, sub.agent_name, sub.agent_type, sub.model),
                         ("ag-7", "Code Explorer", "explore", "gpt-mini"))
        self.assertAlmostEqual(sub.ai_credits, 1.0, places=6)
        self.assertAlmostEqual(sub.cost_usd, 0.01, places=6)

    def test_model_call_success_snake_case_and_token_details_derivation(self):
        events = [
            {"type": "session.start", "id": "e0", "timestamp": "2026-07-01T12:00:00Z", "data": {
                "sessionId": "cp-snake", "context": {"cwd": "/work/shop"}}},
            {"type": "user.message", "id": "e1", "timestamp": "2026-07-01T12:00:01Z",
             "data": {"content": "hello"}},
            # Real snake_case model.model_call_success shape with tokens only inside copilot_usage.token_details
            {"type": "model.model_call_success", "id": "call-s1", "timestamp": "2026-07-01T12:00:02Z",
             "data": {
                 "duration_ms": 840,
                 "copilot_usage": {
                     "total_nano_aiu": 1_500_000_000,
                     "token_details": [
                         {"token_type": "input", "token_count": 300, "batch_size": 1000,
                          "cost_per_batch": 1_000_000_000, "model": "gpt-snake"},
                         {"token_type": "cache_read", "token_count": 1200, "batch_size": 1000,
                          "cost_per_batch": 100_000_000, "model": "gpt-snake"},
                         {"token_type": "cache_write", "token_count": 150, "batch_size": 1000,
                          "cost_per_batch": 1_250_000_000, "model": "gpt-snake"},
                         {"token_type": "output", "token_count": 75, "batch_size": 1000,
                          "cost_per_batch": 5_000_000_000, "model": "gpt-snake"},
                         {"token_type": "reasoning", "token_count": 25, "batch_size": 1000,
                          "cost_per_batch": 5_000_000_000, "model": "gpt-snake"},
                     ],
                 },
             }},
            # Duplicate event id ignored
            {"type": "model.model_call_success", "id": "call-s1", "timestamp": "2026-07-01T12:00:02Z",
             "data": {"copilot_usage": {"total_nano_aiu": 1_500_000_000}}},
            # Second call with snake_case token_details and NO total_nano_aiu (derived from batch rates)
            {"type": "model.model_call_success", "id": "call-s2", "timestamp": "2026-07-01T12:00:03Z",
             "data": {
                 "copilot_usage": {
                     "token_details": [
                         {"token_type": "input", "token_count": 500, "batch_size": 1000,
                          "cost_per_batch": 1_000_000_000, "model": "gpt-snake"},
                     ],
                 },
             }},
            {"type": "assistant.message", "id": "e3", "data": {"content": "hi"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session-state" / "cp-snake" / "events.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(json.dumps(e) for e in events))
            session = parse_copilot_cli(path, {})

        self.assertEqual(
            (session.usage.calls, session.usage.input_tokens, session.usage.output_tokens,
             session.usage.cache_read_tokens, session.usage.cache_write_tokens,
             session.usage.reasoning_tokens),
            (2, 800, 75, 1200, 150, 25),
        )
        self.assertEqual(session.usage.api_duration_ms, 840)
        self.assertEqual([m.model for m in session.usage.by_model], ["gpt-snake"])
        # 1.5 credits + 0.5 credits = 2.0 credits = $0.02
        self.assertAlmostEqual(session.ai_credits, 2.0, places=6)
        self.assertAlmostEqual(session.cost_usd, 0.02, places=6)

    def test_copilot_parent_tool_call_id_and_multi_model_anonymous_subagents(self):
        events = [
            {"type": "session.start", "id": "e0", "timestamp": "2026-07-01T12:00:00Z",
             "data": {"sessionId": "cp-sub2", "context": {"cwd": "/work/shop"}}},
            {"type": "user.message", "id": "e1", "timestamp": "2026-07-01T12:00:01Z",
             "data": {"content": "delegate"}},
            {"type": "subagent.started", "id": "e2",
             "data": {"toolCallId": "tc-42", "agentDisplayName": "SQL Checker",
                      "agentType": "checker", "model": "m-check"}},
            {"type": "session.usage_record", "id": "e3", "data": {
                "parentToolCallId": "tc-42",
                "usage": {"accounting": {"usageId": "u1"}, "model": "m-check",
                          "initiator": "sub-agent", "inputTokens": 100, "outputTokens": 20,
                          "copilotUsage": {"totalNanoAiu": 1_000_000_000}},
            }},
            # Anonymous sub-agents on two different models must remain separate buckets.
            {"type": "session.usage_record", "id": "e4", "data": {
                "usage": {"accounting": {"usageId": "u2"}, "model": "m-fast",
                          "initiator": "sub-agent", "inputTokens": 50, "outputTokens": 10,
                          "copilotUsage": {"totalNanoAiu": 500_000_000}},
            }},
            {"type": "session.usage_record", "id": "e5", "data": {
                "usage": {"accounting": {"usageId": "u3"}, "model": "m-smart",
                          "initiator": "sub-agent", "inputTokens": 80, "outputTokens": 30,
                          "copilotUsage": {"totalNanoAiu": 2_000_000_000}},
            }},
            {"type": "assistant.message", "id": "e6", "data": {"content": "done"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session-state" / "cp-sub2" / "events.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(json.dumps(e) for e in events))
            session = parse_copilot_cli(path, {})

        by_model = {s.model: s for s in session.usage.subagents}
        self.assertEqual(set(by_model), {"m-check", "m-fast", "m-smart"})
        self.assertEqual((by_model["m-check"].agent_name, by_model["m-check"].agent_type),
                         ("SQL Checker", "checker"))
        self.assertAlmostEqual(by_model["m-fast"].ai_credits, 0.5)
        self.assertAlmostEqual(by_model["m-smart"].ai_credits, 2.0)


class AgyAndCodexUsageTests(unittest.TestCase):
    def test_agy_transcript_usage_aggregation_and_no_fake_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "conversations" / "conv-1.db"
            db_path.parent.mkdir(parents=True)
            db = sqlite3.connect(db_path)
            db.execute("CREATE TABLE steps (idx INTEGER, step_type INTEGER, step_payload BLOB)")
            db.executemany(
                "INSERT INTO steps VALUES (?, ?, ?)",
                [
                    (0, 14, _pb_field(19, _pb_field(2, b"first prompt"))),
                    (2, 101, _pb_field(114, _pb_field(1, b"first answer"))),
                    (3, 14, _pb_field(19, _pb_field(2, b"second prompt"))),
                    (5, 101, _pb_field(114, _pb_field(1, b"second answer"))),
                ],
            )
            db.commit()
            db.close()

            tx_path = root / "brain" / "conv-1" / ".system_generated" / "logs" / "transcript.jsonl"
            tx_path.parent.mkdir(parents=True)
            tx_path.write_text("\n".join(json.dumps(r) for r in [
                {"type": "USER_INPUT", "step_index": 0, "created_at": "2026-07-02T08:00:00Z",
                 "content": "first prompt"},
                {"type": "PLANNER_RESPONSE", "step_index": 1, "model": "gemini-test",
                 "input_tokens": 1000, "output_tokens": 120, "cache_read_tokens": 500},
                {"type": "PLANNER_RESPONSE", "step_index": 2, "model": "gemini-test",
                 "input_tokens": 1500, "output_tokens": 80, "cache_read_tokens": 900},
                {"type": "USER_INPUT", "step_index": 3, "created_at": "2026-07-02T08:01:00Z",
                 "content": "second prompt"},
                {"type": "PLANNER_RESPONSE", "step_index": 4, "model": "gemini-pro-test",
                 "input_tokens": 2000, "output_tokens": 250, "cache_read_tokens": 1200},
            ]))

            session = parse_agy(db_path, {"title": "AGY Demo", "workspace_uris": '["file:///work/agyproj"]'})
            self.assertIsNone(session.cost_usd)
            self.assertIsNone(session.ai_credits)
            self.assertEqual(session.model_id, "gemini-test")
            t1, t2 = session.requests
            self.assertEqual((t1.input_tokens, t1.completion_tokens, t1.cache_read_tokens, t1.model_id),
                             (1500, 200, 900, "gemini-test"))
            self.assertEqual((t2.input_tokens, t2.completion_tokens, t2.cache_read_tokens, t2.model_id),
                             (2000, 250, 1200, "gemini-pro-test"))
            self.assertEqual((session.usage.calls, session.usage.input_tokens, session.usage.output_tokens,
                              session.usage.cache_read_tokens), (3, 4500, 450, 2600))
            self.assertEqual({m.model: m.output_tokens for m in session.usage.by_model},
                             {"gemini-test": 200, "gemini-pro-test": 250})

    def test_codex_preserves_tokens_and_cost_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-cx1.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in [
                {"type": "session_meta", "payload": {"id": "cx1", "cwd": "/work/cx",
                                                     "timestamp": "2026-07-02T09:00:00Z"}},
                {"type": "turn_context", "payload": {"turn_id": "t1", "model": "codex-test"}},
                {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                      "content": [{"type": "input_text", "text": "fix bug"}]}},
                {"type": "event_msg", "payload": {"type": "token_count", "info": {
                    "last_token_usage": {"input_tokens": 500, "cached_input_tokens": 200,
                                         "output_tokens": 40, "reasoning_output_tokens": 10}}}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                                                      "content": [{"type": "output_text", "text": "fixed"}]}},
            ]))
            session = parse_codex(path)
            self.assertIsNone(session.cost_usd)
            self.assertEqual((session.usage.calls, session.usage.input_tokens, session.usage.output_tokens,
                              session.usage.cache_read_tokens, session.usage.reasoning_tokens),
                             (1, 500, 40, 200, 10))


class LiveFileSafetyTests(unittest.TestCase):
    def test_partial_trailing_json_and_concurrent_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events_path = root / "session-state" / "live-1" / "events.jsonl"
            events_path.parent.mkdir(parents=True)
            base_lines = [
                json.dumps({"type": "session.start", "id": "e0", "timestamp": "2026-07-03T10:00:00Z",
                            "data": {"sessionId": "live-1", "context": {"cwd": "/work/live"}}}),
                json.dumps({"type": "user.message", "id": "e1", "timestamp": "2026-07-03T10:00:01Z",
                            "data": {"content": "stream test"}}),
                json.dumps({"type": "session.usage_record", "id": "u0", "timestamp": "2026-07-03T10:00:02Z",
                            "data": {"usage": {"accounting": {"usageId": "u0"}, "model": "gpt-live",
                                               "inputTokens": 100, "outputTokens": 20,
                                               "copilotUsage": {"totalNanoAiu": 1_000_000_000}}}}),
            ]
            events_path.write_text("\n".join(base_lines) + "\n", encoding="utf-8")

            stop = threading.Event()
            errors: list[Exception] = []

            def writer() -> None:
                try:
                    for i in range(1, 25):
                        rec = json.dumps({
                            "type": "session.usage_record", "id": f"u{i}",
                            "timestamp": "2026-07-03T10:00:03Z",
                            "data": {"usage": {"accounting": {"usageId": f"u{i}"}, "model": "gpt-live",
                                               "inputTokens": 10, "outputTokens": 5,
                                               "copilotUsage": {"totalNanoAiu": 100_000_000}}},
                        })
                        with events_path.open("a", encoding="utf-8") as fh:
                            # Write first half, flush, then finish the line to simulate mid-write readers.
                            mid = len(rec) // 2
                            fh.write(rec[:mid])
                            fh.flush()
                            time.sleep(0.001)
                            fh.write(rec[mid:] + "\n")
                            fh.flush()
                except Exception as exc:
                    errors.append(exc)
                finally:
                    stop.set()

            thread = threading.Thread(target=writer)
            thread.start()
            reads = 0
            while not stop.is_set() or reads < 5:
                session = parse_copilot_cli(events_path, {})
                self.assertIsNotNone(session)
                self.assertGreaterEqual(session.usage.calls, 1)
                reads += 1
                if stop.is_set():
                    break
            thread.join()
            self.assertEqual(errors, [])

            # Append an intentionally incomplete trailing line and ensure parse + read_events tolerate it.
            with events_path.open("a", encoding="utf-8") as fh:
                fh.write('{"type":"session.usage_record","data":{"usage":{"inputTok')
            session = parse_copilot_cli(events_path, {})
            self.assertEqual(session.usage.calls, 25)
            pairs, skipped = read_events(events_path)
            self.assertEqual(skipped, 1)
            self.assertEqual(len(pairs), 27)

    def test_windows_shared_open_uses_binary_crt_and_cleans_up_on_error(self):
        fake_handle = 1234
        calls: list[tuple] = []

        def fake_win32_open(path: Path) -> int:
            calls.append(("win32", path))
            return fake_handle

        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.jsonl"
            sample.write_text('{"ok": true}\n', encoding="utf-8")
            fake_msvcrt = mock.MagicMock()
            fake_msvcrt.open_osfhandle.return_value = 99
            with (
                mock.patch.object(io_util.os, "name", "nt"),
                mock.patch.object(io_util.os, "O_BINARY", 0x8000, create=True),
                mock.patch.object(io_util, "_win32_open_shared", side_effect=fake_win32_open),
                mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
                mock.patch.object(io_util.os, "fdopen", return_value=io.StringIO('{"ok": true}\n')) as fdopen_mock,
            ):
                # Even binary=False must pass O_RDONLY | O_BINARY to avoid CRT 0x1A truncation.
                with io_util.open_shared_read(sample, binary=False) as fh:
                    self.assertEqual(json.loads(fh.readline()), {"ok": True})
            self.assertEqual(calls, [("win32", sample)])
            fake_msvcrt.open_osfhandle.assert_called_once_with(fake_handle, io_util.os.O_RDONLY | 0x8000)
            fdopen_mock.assert_called_once()
            self.assertEqual(io_util._FILE_SHARE_ALL, 0x07)

            # If open_osfhandle fails, the Win32 handle must be closed via _win32_close_handle.
            fake_msvcrt.open_osfhandle.reset_mock()
            fake_msvcrt.open_osfhandle.side_effect = OSError("bad handle")
            with (
                mock.patch.object(io_util.os, "name", "nt"),
                mock.patch.object(io_util, "_win32_open_shared", return_value=fake_handle),
                mock.patch.object(io_util, "_win32_close_handle") as close_handle_mock,
                mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
            ):
                with self.assertRaises(OSError):
                    io_util.open_shared_read(sample)
            close_handle_mock.assert_called_once_with(fake_handle)

            # If os.fdopen fails after open_osfhandle transfers ownership, os.close(fd) must run.
            fake_msvcrt.open_osfhandle.side_effect = None
            fake_msvcrt.open_osfhandle.return_value = 77
            with (
                mock.patch.object(io_util.os, "name", "nt"),
                mock.patch.object(io_util, "_win32_open_shared", return_value=fake_handle),
                mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
                mock.patch.object(io_util.os, "fdopen", side_effect=OSError("fdopen fail")),
                mock.patch.object(io_util.os, "close") as close_fd_mock,
            ):
                with self.assertRaises(OSError):
                    io_util.open_shared_read(sample)
            close_fd_mock.assert_called_once_with(77)


class ParquetUsageColumnsTests(unittest.TestCase):
    def test_parquet_includes_spend_and_usage_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "session-state" / "cp-pq" / "events.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(json.dumps(e) for e in [
                {"type": "session.start", "id": "e0", "timestamp": "2026-07-04T10:00:00Z",
                 "data": {"sessionId": "cp-pq", "context": {"cwd": "/work/pq"}}},
                {"type": "user.message", "id": "e1", "timestamp": "2026-07-04T10:00:01Z",
                 "data": {"content": "go"}},
                {"type": "subagent.started", "id": "e2", "agentId": "sa1",
                 "data": {"agentName": "worker", "agentType": "worker", "model": "m-sub"}},
                {"type": "session.usage_record", "id": "e3", "agentId": "sa1",
                 "data": {"usage": {"accounting": {"usageId": "u1"}, "model": "m-sub",
                                    "initiator": "sub-agent", "inputTokens": 200, "outputTokens": 50,
                                    "cacheReadTokens": 100, "cacheWriteTokens": 25, "reasoningTokens": 10,
                                    "copilotUsage": {"totalNanoAiu": 2_000_000_000}}}},
                {"type": "assistant.message", "id": "e4", "data": {"content": "done"}},
            ]))
            session = parse_copilot_cli(path, {})
            rows = TableRows()
            rows.add_session(session)
            written = write_parquet(rows, root / "out")
            sessions_df = pl.read_parquet(written["sessions"])
            turns_df = pl.read_parquet(written["turns"])

        self.assertEqual(sessions_df.schema["cost_usd"], pl.Float64)
        self.assertEqual(sessions_df.schema["ai_credits"], pl.Float64)
        self.assertEqual(sessions_df.schema["api_calls"], pl.Int64)
        self.assertEqual(turns_df.schema["cost_usd"], pl.Float64)
        srow = sessions_df.to_dicts()[0]
        self.assertEqual((srow["api_calls"], srow["n_subagents"], srow["cache_read_tokens"],
                          srow["cache_write_tokens"], srow["reasoning_tokens"]), (1, 1, 100, 25, 10))
        self.assertAlmostEqual(srow["ai_credits"], 2.0)
        self.assertAlmostEqual(srow["cost_usd"], 0.02)
        parsed_usage = json.loads(srow["usage_json"])
        self.assertEqual(len(parsed_usage["subagents"]), 1)
        self.assertAlmostEqual(turns_df.to_dicts()[0]["cost_usd"], 0.02)

    def test_vscode_copilot_subagent_count_preserved_with_usage_summary(self):
        """VS Code Copilot has UsageSummary (tokens) with empty usage.subagents;
        n_subagents must still count subagent tool calls from turns."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vc1.jsonl"
            req = {
                "requestId": "r1", "timestamp": 1_775_000_000_000, "modelId": "copilot/auto",
                "message": {"text": "delegate"},
                "response": [{
                    "kind": "toolInvocationSerialized", "toolId": "runSubagent", "toolCallId": "c1",
                    "toolSpecificData": {
                        "kind": "subagent", "description": "check", "prompt": "p",
                        "modelName": "m", "result": "ok",
                    },
                }],
                "result": {"metadata": {"resolvedModel": "m-1", "promptTokens": 500, "outputTokens": 50,
                                        "toolCallRounds": [{"id": "c1", "toolCalls": []}]}},
            }
            path.write_text("\n".join(json.dumps(x) for x in [
                {"kind": 0, "v": {"sessionId": "vc1", "creationDate": 1_775_000_000_000, "requests": []}},
                {"kind": 2, "k": ["requests"], "v": [req]},
            ]))
            session = parse_session(path)
            rows = TableRows()
            rows.add_session(session)
            self.assertEqual(rows.sessions[0]["n_subagents"], 1)


class UsageAnalysisArchiveAndCliTests(unittest.TestCase):
    def _build_stores(self, base: Path) -> dict[str, Path]:
        # Claude store with cost-state + subagent
        claude_root = base / "claude"
        sub_dir = claude_root / "proj-x" / "cl-1" / "subagents"
        sub_dir.mkdir(parents=True)
        (sub_dir / "agent-r1.meta.json").write_text(json.dumps({"agentType": "reviewer", "description": "check"}))
        (sub_dir / "agent-r1.jsonl").write_text(json.dumps({
            "type": "assistant", "isSidechain": True,
            "message": {"role": "assistant", "id": "sm1", "model": "claude-haiku-test",
                        "usage": {"input_tokens": 50, "output_tokens": 20}},
        }))
        (claude_root / "proj-x" / "cl-1.jsonl").write_text("\n".join(json.dumps(r) for r in [
            {"type": "user", "uuid": "u1", "timestamp": "2026-07-10T10:00:00Z", "cwd": "/work/proj-x",
             "message": {"role": "user", "content": "audit ledger"}},
            {"type": "assistant", "timestamp": "2026-07-10T10:00:05Z", "message": {
                "role": "assistant", "id": "cm1", "model": "claude-opus-test",
                "usage": {"input_tokens": 300, "output_tokens": 100},
                "content": [{"type": "text", "text": "ledger ok"}]}},
            {"type": "cost-state", "sessionId": "cl-1", "totalCostUSD": 1.25,
             "modelUsage": {
                 "claude-opus-test": {"inputTokens": 300, "outputTokens": 100, "costUSD": 1.20},
                 "claude-haiku-test": {"inputTokens": 50, "outputTokens": 20, "costUSD": 0.05},
             }},
        ]))

        # Copilot CLI store with credits + subagent
        copilot_root = base / "copilot"
        cp_path = copilot_root / "session-state" / "cp-1" / "events.jsonl"
        cp_path.parent.mkdir(parents=True)
        cp_path.write_text("\n".join(json.dumps(r) for r in [
            {"type": "session.start", "id": "e0", "timestamp": "2026-07-11T10:00:00Z",
             "data": {"sessionId": "cp-1", "context": {"cwd": "/work/proj-x"}}},
            {"type": "user.message", "id": "e1", "timestamp": "2026-07-11T10:00:01Z",
             "data": {"content": "check sql"}},
            {"type": "subagent.started", "id": "e2", "agentId": "sub-9",
             "data": {"agentName": "sql-helper", "agentType": "research", "model": "gpt-mini"}},
            {"type": "session.usage_record", "id": "e3", "agentId": "sub-9",
             "data": {"usage": {"accounting": {"usageId": "cu1"}, "model": "gpt-mini",
                                "initiator": "sub-agent", "inputTokens": 400, "outputTokens": 90,
                                "copilotUsage": {"totalNanoAiu": 5_000_000_000}}}},
            {"type": "assistant.message", "id": "e4", "data": {"content": "sql verified"}},
        ]))

        # Codex store (tokens only, no cost)
        codex_root = base / "codex"
        cx_path = codex_root / "2026" / "07" / "11" / "rollout-cx-1.jsonl"
        cx_path.parent.mkdir(parents=True)
        cx_path.write_text("\n".join(json.dumps(r) for r in [
            {"type": "session_meta", "payload": {"id": "cx-1", "cwd": "/work/proj-y",
                                                 "timestamp": "2026-07-11T14:00:00Z"}},
            {"type": "turn_context", "payload": {"turn_id": "t1", "model": "codex-test"}},
            {"type": "response_item", "payload": {"type": "message", "role": "user",
                                                  "content": [{"type": "input_text", "text": "refactor"}]}},
            {"type": "event_msg", "payload": {"type": "token_count", "info": {
                "last_token_usage": {"input_tokens": 600, "output_tokens": 150}}}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                                                  "content": [{"type": "output_text", "text": "refactored"}]}},
        ]))
        return {"claude": claude_root, "copilot-cli": copilot_root, "codex": codex_root}

    def test_analyze_usage_groupings_filters_and_tokens_only_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = self._build_stores(Path(tmp))

            by_provider = analyze_usage(
                providers=["claude", "copilot-cli", "codex"],
                roots=roots,
                group_by="provider",
            )
            self.assertEqual(by_provider["totals"]["sessions"], 3)
            self.assertEqual(by_provider["totals"]["sessions_with_cost"], 2)
            self.assertEqual(by_provider["totals"]["sessions_tokens_only"], 1)
            self.assertAlmostEqual(by_provider["totals"]["cost_usd"], 1.30, places=4)
            self.assertAlmostEqual(by_provider["totals"]["ai_credits"], 5.0, places=4)
            self.assertTrue(any("codex" in n and "without dollar cost" in n for n in by_provider["notes"]))
            self.assertEqual([g["provider"] for g in by_provider["groups"]], ["claude", "copilot-cli", "codex"])

            by_model = analyze_usage(providers=["claude", "copilot-cli", "codex"], roots=roots, group_by="model")
            models = {g["model"]: g for g in by_model["groups"]}
            self.assertAlmostEqual(models["claude-opus-test"]["cost_usd"], 1.20)
            self.assertAlmostEqual(models["gpt-mini"]["ai_credits"], 5.0)
            self.assertIsNone(models["codex-test"]["cost_usd"])

            by_day = analyze_usage(
                providers=["claude", "copilot-cli", "codex"], roots=roots,
                since="2026-07-11", until="2026-07-11", group_by="day",
            )
            self.assertEqual(by_day["totals"]["sessions"], 2)
            self.assertEqual([g["day"] for g in by_day["groups"]], ["2026-07-11"])

            by_sub = analyze_usage(
                providers=["claude", "copilot-cli"], roots=roots, group_by="subagent",
            )
            self.assertEqual(len(by_sub["groups"]), 2)

            single_sub = analyze_usage(
                providers=["copilot-cli"], roots=roots, session_id="cp-1", group_by="subagent",
            )
            self.assertEqual(len(single_sub["groups"]), 1)
            self.assertEqual(single_sub["groups"][0]["agent_id"], "sub-9")
            self.assertAlmostEqual(single_sub["groups"][0]["ai_credits"], 5.0)

            ws_filtered = analyze_usage(
                providers=["claude", "copilot-cli", "codex"], roots=roots, workspace="proj-y", group_by="session",
            )
            self.assertEqual([g["session_id"] for g in ws_filtered["groups"]], ["cx-1"])

            # Explicit roots without `providers` must scope to roots.keys() only (no default store scan).
            scoped = analyze_usage(roots={"claude": roots["claude"]}, group_by="provider")
            self.assertEqual(scoped["providers"], ["claude"])
            self.assertEqual(scoped["totals"]["sessions"], 1)

            with self.assertRaises(ValueError):
                analyze_usage(roots=roots, group_by="bogus")
            with self.assertRaises(ValueError):
                analyze_usage(roots=roots, since="2026-07-12", until="2026-07-10")

    def test_archive_index_caches_usage_and_handles_legacy_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            roots = self._build_stores(base)
            arch = base / "archive"
            with mock.patch.object(archive, "live_roots", return_value=[]):
                archive.ingest(arch, "box-a", providers=["claude", "copilot-cli", "codex"], roots=roots, init=True)
                archive_index.build_index(arch)

                # Serve usage directly from the archive index (without scanning live stores).
                res = analyze_usage(
                    providers=["claude", "copilot-cli", "codex"],
                    archive=arch, include_live=False, sync=False, group_by="provider",
                )
                self.assertEqual(res["totals"]["sessions"], 3)
                self.assertAlmostEqual(res["totals"]["cost_usd"], 1.30, places=4)
                self.assertEqual(res["archive"]["status"], "ok")

                # Simulate an older index.sqlite whose sessions table literally lacks usage columns.
                idx_path = archive_index.index_path(arch)
                db = sqlite3.connect(idx_path)
                db.executescript(
                    "CREATE TABLE sessions_old ("
                    "id INTEGER PRIMARY KEY, host TEXT NOT NULL, source TEXT NOT NULL,"
                    " provider TEXT NOT NULL, workspace TEXT, session_id TEXT NOT NULL,"
                    " title TEXT, created_ms INTEGER, last_activity_ms INTEGER,"
                    " turns INTEGER, relpath TEXT NOT NULL);"
                    "INSERT INTO sessions_old SELECT id, host, source, provider, workspace,"
                    " session_id, title, created_ms, last_activity_ms, turns, relpath FROM sessions;"
                    "DROP TABLE sessions;"
                    "ALTER TABLE sessions_old RENAME TO sessions;"
                )
                db.commit()
                db.close()

                # Read-only analyze_usage works on pre-migration schema via load_session fallback.
                res_legacy = analyze_usage(
                    providers=["claude", "copilot-cli", "codex"],
                    archive=arch, include_live=False, sync=False, group_by="provider",
                )
                self.assertAlmostEqual(res_legacy["totals"]["cost_usd"], 1.30, places=4)

                # Subsequent incremental build_index (rebuild=False) migrates the schema
                # AND re-indexes rows whose usage_json IS NULL even though file sigs match.
                rep = archive_index.build_index(arch, rebuild=False)
                self.assertEqual(rep["indexed"], 3)
                db = sqlite3.connect(idx_path)
                cols = {r[1] for r in db.execute("PRAGMA table_info(sessions)")}
                null_count = db.execute("SELECT COUNT(*) FROM sessions WHERE usage_json IS NULL").fetchone()[0]
                db.close()
                self.assertTrue({"cost_usd", "ai_credits", "usage_json"}.issubset(cols))
                self.assertEqual(null_count, 0)

                # A corrupt SQLite load_session failure during legacy fallback must not crash analyze_usage.
                db = sqlite3.connect(idx_path)
                db.execute("UPDATE sessions SET usage_json = NULL")
                db.commit()
                db.close()
                with mock.patch("chat_exporter.usage.load_session", side_effect=sqlite3.DatabaseError("corrupt")):
                    res_corrupt = analyze_usage(
                        providers=["claude"], archive=arch, include_live=False, sync=False,
                    )
                self.assertEqual(res_corrupt["totals"]["sessions"], 0)

                # Also verify MCP wrapper forwards cleanly.
                with mock.patch.object(mcp_server, "analyze_usage", return_value=res) as wrapped:
                    out = mcp_server.analyze_chat_usage(providers=["claude"], group_by="model", limit=5)
                self.assertEqual(out, res)
                wrapped.assert_called_once()

                # Unavailable configured archive falls back cleanly with a note.
                missing_arch = base / "unmounted-drive"
                missing_arch.mkdir()
                res_unavail = analyze_usage(
                    providers=["claude"], archive=missing_arch, sync=False,
                )
                self.assertEqual(res_unavail["archive"]["status"], "unavailable")
                self.assertTrue(any("not available" in n for n in res_unavail["notes"]))

    def test_cli_search_read_and_usage_subcommands(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            roots = self._build_stores(base)
            arch = base / "archive"
            with mock.patch.object(archive, "live_roots", return_value=[]):
                archive.ingest(arch, "box-a", providers=["claude", "copilot-cli", "codex"], roots=roots, init=True)
                archive_index.build_index(arch)

                def run_cli(*argv: str) -> str:
                    buf = io.StringIO()
                    with (
                        mock.patch.object(sys, "argv", ["chat-exporter", *argv]),
                        contextlib.redirect_stdout(buf),
                    ):
                        with self.assertRaises(SystemExit) as cm:
                            cli.main()
                        self.assertEqual(cm.exception.code, 0)
                    return buf.getvalue()

                # chat-exporter search
                search_json = json.loads(run_cli(
                    "search", "ledger", "--archive", str(arch), "--no-sync", "--json",
                ))
                self.assertEqual(search_json["matching_sessions"], 1)
                self.assertEqual(search_json["results"][0]["session_id"], "cl-1")

                search_text = run_cli("search", "ledger", "--archive", str(arch), "--no-sync")
                self.assertIn("cl-1", search_text)

                # chat-exporter read
                read_json = json.loads(run_cli(
                    "read", "claude", "cl-1", "--detail", "standard",
                    "--archive", str(arch), "--no-sync", "--json",
                ))
                self.assertEqual(read_json["session"]["session_id"], "cl-1")
                self.assertIn("ledger ok", read_json["content"])

                read_text = run_cli(
                    "read", "claude", "cl-1", "--from-start", "--archive", str(arch), "--no-sync",
                )
                self.assertIn("audit ledger", read_text)

                # chat-exporter usage (archive + explicit --root)
                usage_json = json.loads(run_cli(
                    "usage", "--provider", "claude", "--provider", "copilot-cli",
                    "--archive", str(arch), "--no-sync", "--group-by", "provider", "--json",
                ))
                self.assertAlmostEqual(usage_json["totals"]["cost_usd"], 1.30, places=4)

                usage_text = run_cli(
                    "usage", "--provider", "claude", "--root", f"claude={roots['claude']}",
                    "--group-by", "subagent",
                )
                self.assertIn("Totals:", usage_text)
                self.assertIn("reviewer", usage_text)


if __name__ == "__main__":
    unittest.main()
