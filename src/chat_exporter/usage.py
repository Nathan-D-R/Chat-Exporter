"""Spend, token, and subagent usage analysis across live and archived chat stores."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from .archive import default_host
from .archive_index import index_info, load_session, query_usage_rows
from .parser import ChatSession, ModelUsage, SubagentUsage, _epoch_ms
from .providers import iter_discover
from .search import (
    _bounded,
    _explain,
    _fresher_live_copy,
    _live_providers,
    _prepare_archive,
    _recent_cutoff,
    _validate_providers,
)

GROUP_BY_VALUES = ("session", "model", "provider", "subagent", "day")
DEFAULT_USAGE_LIMIT = 20
MAX_USAGE_LIMIT = 200


@dataclass
class _SessionUsageRecord:
    provider: str
    workspace: str
    session_id: str
    title: str
    created_ms: int
    host: str
    origin: str
    turns: int
    model_id: str
    calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    ai_credits: float | None
    cost_usd: float | None
    has_unknown_model_cost: bool = False
    by_model: list[ModelUsage] = field(default_factory=list)
    subagents: list[SubagentUsage] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Sum of all reported token buckets (input + output + cache_read +
        cache_write + reasoning). Note that some providers report inclusive
        sub-buckets (e.g. cached input inside input_tokens, or reasoning inside
        output_tokens), so inspect individual buckets for exact billing math."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.reasoning_tokens
        )

    @property
    def created_at(self) -> str | None:
        return _epoch_ms(self.created_ms).isoformat() if self.created_ms else None

    @property
    def day(self) -> str:
        if not self.created_ms:
            return "unknown"
        return _epoch_ms(self.created_ms).strftime("%Y-%m-%d")


def _parse_bound(value: str | None, *, end: bool) -> int | None:
    if value is None or not value.strip():
        return None
    raw = value.strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO date/datetime: {value!r}") from exc
        if end:
            dt = dt + timedelta(days=1) - timedelta(milliseconds=1)
        return int(dt.timestamp() * 1000)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date/datetime: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def _round_cost(value: float | None) -> float | None:
    return round(value, 6) if value is not None else None


def _round_credits(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None


def _add_opt(current: float | None, value: float | None) -> float | None:
    if value is None:
        return current
    return value if current is None else current + value


def _record_from_session(session: ChatSession, host: str, origin: str) -> _SessionUsageRecord:
    usage = session.usage
    if usage is not None:
        return _SessionUsageRecord(
            provider=session.provider,
            workspace=session.workspace,
            session_id=session.session_id,
            title=session.title,
            created_ms=session.created_ms,
            host=host,
            origin=origin,
            turns=session.turn_count,
            model_id=session.model_id,
            calls=usage.calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            ai_credits=session.ai_credits,
            cost_usd=session.cost_usd,
            has_unknown_model_cost=usage.has_unknown_model_cost,
            by_model=list(usage.by_model),
            subagents=list(usage.subagents),
        )
    # Fallback when a synthetic or legacy ChatSession has turn tokens without UsageSummary.
    in_tok = sum(r.input_tokens or 0 for r in session.requests)
    out_tok = sum(r.completion_tokens or 0 for r in session.requests)
    cr_tok = sum(r.cache_read_tokens or 0 for r in session.requests)
    cw_tok = sum(r.cache_write_tokens or 0 for r in session.requests)
    reas_tok = sum(r.reasoning_tokens or 0 for r in session.requests)
    by_model: dict[str, ModelUsage] = {}
    for req in session.requests:
        if any(
            v is not None
            for v in (
                req.input_tokens,
                req.completion_tokens,
                req.cache_read_tokens,
                req.cache_write_tokens,
                req.reasoning_tokens,
                req.cost_usd,
                req.ai_credits,
            )
        ):
            name = req.resolved_model or req.model_id or session.model_id or "unknown"
            entry = by_model.setdefault(name, ModelUsage(model=name))
            entry.calls += 1
            entry.input_tokens += req.input_tokens or 0
            entry.output_tokens += req.completion_tokens or 0
            entry.cache_read_tokens += req.cache_read_tokens or 0
            entry.cache_write_tokens += req.cache_write_tokens or 0
            entry.reasoning_tokens += req.reasoning_tokens or 0
            entry.ai_credits = _add_opt(entry.ai_credits, req.ai_credits)
            entry.cost_usd = _add_opt(entry.cost_usd, req.cost_usd)
    return _SessionUsageRecord(
        provider=session.provider,
        workspace=session.workspace,
        session_id=session.session_id,
        title=session.title,
        created_ms=session.created_ms,
        host=host,
        origin=origin,
        turns=session.turn_count,
        model_id=session.model_id,
        calls=sum(m.calls for m in by_model.values()),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
        reasoning_tokens=reas_tok,
        ai_credits=session.ai_credits,
        cost_usd=session.cost_usd,
        by_model=list(by_model.values()),
    )


def _record_from_index_row(row: dict[str, Any]) -> _SessionUsageRecord | None:
    raw_json = row.get("usage_json")
    if raw_json is None:
        return None
    try:
        parsed = json.loads(raw_json) if raw_json else {}
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        parsed = {}
    by_model = [
        ModelUsage(
            model=str(m.get("model") or "unknown"),
            calls=int(m.get("calls") or 0),
            input_tokens=int(m.get("input_tokens") or 0),
            output_tokens=int(m.get("output_tokens") or 0),
            cache_read_tokens=int(m.get("cache_read_tokens") or 0),
            cache_write_tokens=int(m.get("cache_write_tokens") or 0),
            reasoning_tokens=int(m.get("reasoning_tokens") or 0),
            ai_credits=m.get("ai_credits"),
            cost_usd=m.get("cost_usd"),
        )
        for m in parsed.get("by_model") or []
        if isinstance(m, dict)
    ]
    subagents = [
        SubagentUsage(
            agent_id=str(s.get("agent_id") or ""),
            agent_name=str(s.get("agent_name") or ""),
            agent_type=str(s.get("agent_type") or ""),
            description=str(s.get("description") or ""),
            model=str(s.get("model") or ""),
            calls=int(s.get("calls") or 0),
            input_tokens=int(s.get("input_tokens") or 0),
            output_tokens=int(s.get("output_tokens") or 0),
            cache_read_tokens=int(s.get("cache_read_tokens") or 0),
            cache_write_tokens=int(s.get("cache_write_tokens") or 0),
            reasoning_tokens=int(s.get("reasoning_tokens") or 0),
            ai_credits=s.get("ai_credits"),
            cost_usd=s.get("cost_usd"),
        )
        for s in parsed.get("subagents") or []
        if isinstance(s, dict)
    ]
    return _SessionUsageRecord(
        provider=str(row.get("provider") or ""),
        workspace=str(row.get("workspace") or "Unknown"),
        session_id=str(row.get("session_id") or ""),
        title=str(row.get("title") or ""),
        created_ms=int(row.get("created_ms") or 0),
        host=str(row.get("host") or ""),
        origin="archive",
        turns=int(row.get("turns") or 0),
        model_id=str(row.get("model_id") or ""),
        calls=int(row.get("api_calls") or 0),
        input_tokens=int(row.get("input_tokens") or 0),
        output_tokens=int(row.get("output_tokens") or 0),
        cache_read_tokens=int(row.get("cache_read_tokens") or 0),
        cache_write_tokens=int(row.get("cache_write_tokens") or 0),
        reasoning_tokens=int(row.get("reasoning_tokens") or 0),
        ai_credits=row.get("ai_credits"),
        cost_usd=row.get("cost_usd"),
        has_unknown_model_cost=bool(parsed.get("has_unknown_model_cost", False)),
        by_model=by_model,
        subagents=subagents,
    )


def _new_bucket() -> dict[str, Any]:
    return {
        "sessions": 0,
        "turns": 0,
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "ai_credits": None,
        "cost_usd": None,
        "sessions_with_cost": 0,
        "sessions_tokens_only": 0,
    }


def _add_to_bucket(
    bucket: dict[str, Any],
    *,
    calls: int,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    reasoning_tokens: int,
    ai_credits: float | None,
    cost_usd: float | None,
    sessions: int = 0,
    turns: int = 0,
    count_cost_status: bool = False,
) -> None:
    bucket["sessions"] += sessions
    bucket["turns"] += turns
    bucket["calls"] += calls
    bucket["input_tokens"] += input_tokens
    bucket["output_tokens"] += output_tokens
    bucket["cache_read_tokens"] += cache_read_tokens
    bucket["cache_write_tokens"] += cache_write_tokens
    bucket["reasoning_tokens"] += reasoning_tokens
    bucket["total_tokens"] += (
        input_tokens + output_tokens + cache_read_tokens + cache_write_tokens + reasoning_tokens
    )
    bucket["ai_credits"] = _add_opt(bucket["ai_credits"], ai_credits)
    bucket["cost_usd"] = _add_opt(bucket["cost_usd"], cost_usd)
    if count_cost_status:
        if cost_usd is not None:
            bucket["sessions_with_cost"] += 1
        elif (
            input_tokens + output_tokens + cache_read_tokens + cache_write_tokens + reasoning_tokens > 0
            or calls > 0
        ):
            bucket["sessions_tokens_only"] += 1


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    out = dict(bucket)
    out["ai_credits"] = _round_credits(out["ai_credits"])
    out["cost_usd"] = _round_cost(out["cost_usd"])
    return out


def _spend_sort_key(row: dict[str, Any]) -> tuple:
    cost = row.get("cost_usd")
    credits = row.get("ai_credits")
    return (
        cost is not None,
        cost if cost is not None else -1.0,
        credits is not None,
        credits if credits is not None else -1.0,
        row.get("total_tokens", 0),
        row.get("calls", 0),
        row.get("sessions", 0),
    )


def _session_dict(rec: _SessionUsageRecord) -> dict[str, Any]:
    models = [m.model for m in rec.by_model if m.model and m.model != "unknown"]
    if not models and rec.model_id:
        models = [rec.model_id]
    return {
        "session_id": rec.session_id,
        "provider": rec.provider,
        "workspace": rec.workspace,
        "title": rec.title,
        "host": rec.host,
        "origin": rec.origin,
        "created_at": rec.created_at,
        "models": models,
        "turns": rec.turns,
        "calls": rec.calls,
        "input_tokens": rec.input_tokens,
        "output_tokens": rec.output_tokens,
        "cache_read_tokens": rec.cache_read_tokens,
        "cache_write_tokens": rec.cache_write_tokens,
        "reasoning_tokens": rec.reasoning_tokens,
        "total_tokens": rec.total_tokens,
        "ai_credits": _round_credits(rec.ai_credits),
        "cost_usd": _round_cost(rec.cost_usd),
        "subagent_count": len(rec.subagents),
    }


def _aggregate_records(
    records: list[_SessionUsageRecord],
    *,
    group_by: str,
    limit: int,
    single_session: bool,
) -> dict[str, Any]:
    totals = _new_bucket()
    tokens_only_providers: set[str] = set()
    unknown_cost_sessions = 0

    for rec in records:
        _add_to_bucket(
            totals,
            calls=rec.calls,
            input_tokens=rec.input_tokens,
            output_tokens=rec.output_tokens,
            cache_read_tokens=rec.cache_read_tokens,
            cache_write_tokens=rec.cache_write_tokens,
            reasoning_tokens=rec.reasoning_tokens,
            ai_credits=rec.ai_credits,
            cost_usd=rec.cost_usd,
            sessions=1,
            turns=rec.turns,
            count_cost_status=True,
        )
        if rec.cost_usd is None and (rec.total_tokens > 0 or rec.calls > 0):
            tokens_only_providers.add(rec.provider)
        if rec.has_unknown_model_cost:
            unknown_cost_sessions += 1

    groups: list[dict[str, Any]] = []
    if group_by == "session":
        groups = [_session_dict(rec) for rec in records]
        groups.sort(key=_spend_sort_key, reverse=True)
    elif group_by == "provider":
        buckets: dict[str, dict[str, Any]] = {}
        for rec in records:
            bucket = buckets.setdefault(rec.provider, {"provider": rec.provider, **_new_bucket()})
            _add_to_bucket(
                bucket,
                calls=rec.calls,
                input_tokens=rec.input_tokens,
                output_tokens=rec.output_tokens,
                cache_read_tokens=rec.cache_read_tokens,
                cache_write_tokens=rec.cache_write_tokens,
                reasoning_tokens=rec.reasoning_tokens,
                ai_credits=rec.ai_credits,
                cost_usd=rec.cost_usd,
                sessions=1,
                turns=rec.turns,
                count_cost_status=True,
            )
        groups = [_finalize_bucket(b) for b in buckets.values()]
        groups.sort(key=_spend_sort_key, reverse=True)
    elif group_by == "day":
        buckets = {}
        for rec in records:
            bucket = buckets.setdefault(rec.day, {"day": rec.day, **_new_bucket()})
            _add_to_bucket(
                bucket,
                calls=rec.calls,
                input_tokens=rec.input_tokens,
                output_tokens=rec.output_tokens,
                cache_read_tokens=rec.cache_read_tokens,
                cache_write_tokens=rec.cache_write_tokens,
                reasoning_tokens=rec.reasoning_tokens,
                ai_credits=rec.ai_credits,
                cost_usd=rec.cost_usd,
                sessions=1,
                turns=rec.turns,
                count_cost_status=True,
            )
        groups = [_finalize_bucket(b) for b in buckets.values()]
        groups.sort(key=lambda r: r["day"], reverse=True)
    elif group_by == "model":
        buckets = {}
        seen_sessions: dict[str, set[tuple[str, str, str]]] = {}
        for rec in records:
            skey = (rec.host, rec.provider, rec.session_id)
            entries = rec.by_model or (
                [
                    ModelUsage(
                        model=rec.model_id or "unknown",
                        calls=rec.calls,
                        input_tokens=rec.input_tokens,
                        output_tokens=rec.output_tokens,
                        cache_read_tokens=rec.cache_read_tokens,
                        cache_write_tokens=rec.cache_write_tokens,
                        reasoning_tokens=rec.reasoning_tokens,
                        ai_credits=rec.ai_credits,
                        cost_usd=rec.cost_usd,
                    )
                ]
                if (rec.total_tokens > 0 or rec.calls > 0 or rec.cost_usd is not None)
                else []
            )
            for entry in entries:
                mname = entry.model or "unknown"
                bucket = buckets.setdefault(mname, {"model": mname, **_new_bucket()})
                sess_set = seen_sessions.setdefault(mname, set())
                inc = 0 if skey in sess_set else 1
                sess_set.add(skey)
                _add_to_bucket(
                    bucket,
                    calls=entry.calls,
                    input_tokens=entry.input_tokens,
                    output_tokens=entry.output_tokens,
                    cache_read_tokens=entry.cache_read_tokens,
                    cache_write_tokens=entry.cache_write_tokens,
                    reasoning_tokens=entry.reasoning_tokens,
                    ai_credits=entry.ai_credits,
                    cost_usd=entry.cost_usd,
                    sessions=inc,
                    count_cost_status=bool(inc),
                )
        groups = [_finalize_bucket(b) for b in buckets.values()]
        groups.sort(key=_spend_sort_key, reverse=True)
    elif group_by == "subagent":
        if single_session:
            for rec in records:
                for sub in rec.subagents:
                    groups.append({
                        "provider": rec.provider,
                        "session_id": rec.session_id,
                        "agent_id": sub.agent_id,
                        "agent_name": sub.agent_name,
                        "agent_type": sub.agent_type,
                        "description": sub.description,
                        "model": sub.model,
                        "runs": 1,
                        "sessions": 1,
                        "calls": sub.calls,
                        "input_tokens": sub.input_tokens,
                        "output_tokens": sub.output_tokens,
                        "cache_read_tokens": sub.cache_read_tokens,
                        "cache_write_tokens": sub.cache_write_tokens,
                        "reasoning_tokens": sub.reasoning_tokens,
                        "total_tokens": (
                            sub.input_tokens
                            + sub.output_tokens
                            + sub.cache_read_tokens
                            + sub.cache_write_tokens
                            + sub.reasoning_tokens
                        ),
                        "ai_credits": _round_credits(sub.ai_credits),
                        "cost_usd": _round_cost(sub.cost_usd),
                    })
            groups.sort(key=_spend_sort_key, reverse=True)
        else:
            sbuckets: dict[tuple[str, str, str], dict[str, Any]] = {}
            sub_sessions: dict[tuple[str, str, str], set[tuple[str, str, str]]] = {}
            for rec in records:
                skey = (rec.host, rec.provider, rec.session_id)
                for sub in rec.subagents:
                    role_label = sub.agent_type or sub.agent_name or "sub-agent"
                    gkey = (rec.provider, role_label, sub.model or "unknown")
                    bucket = sbuckets.setdefault(
                        gkey,
                        {
                            "provider": rec.provider,
                            "subagent": role_label,
                            "model": sub.model or "unknown",
                            "runs": 0,
                            **_new_bucket(),
                        },
                    )
                    bucket["runs"] += 1
                    sess_set = sub_sessions.setdefault(gkey, set())
                    inc = 0 if skey in sess_set else 1
                    sess_set.add(skey)
                    _add_to_bucket(
                        bucket,
                        calls=sub.calls,
                        input_tokens=sub.input_tokens,
                        output_tokens=sub.output_tokens,
                        cache_read_tokens=sub.cache_read_tokens,
                        cache_write_tokens=sub.cache_write_tokens,
                        reasoning_tokens=sub.reasoning_tokens,
                        ai_credits=sub.ai_credits,
                        cost_usd=sub.cost_usd,
                        sessions=inc,
                    )
            groups = [_finalize_bucket(b) for b in sbuckets.values()]
            groups.sort(key=_spend_sort_key, reverse=True)

    top_sessions = [_session_dict(rec) for rec in records]
    top_sessions.sort(key=_spend_sort_key, reverse=True)

    notes: list[str] = []
    if tokens_only_providers:
        names = ", ".join(sorted(tokens_only_providers))
        notes.append(
            f"Providers reporting tokens without dollar cost in this result: {names}. "
            "cost_usd totals include only sessions whose store reports cost."
        )
    if unknown_cost_sessions:
        notes.append(
            f"{unknown_cost_sessions} session(s) reported an unknown model cost flag; "
            "cost_usd may be partial for those sessions."
        )
    if totals["cache_read_tokens"] or totals["reasoning_tokens"]:
        notes.append(
            "total_tokens sums all reported token buckets; some providers report "
            "cached or reasoning tokens inclusively inside input_tokens/output_tokens."
        )

    return {
        "group_by": group_by,
        "totals": _finalize_bucket(totals),
        "groups": groups[:limit],
        "total_groups": len(groups),
        "top_sessions": top_sessions[: min(limit, 10)],
        "notes": notes,
    }


def analyze_sessions(
    items: Iterable[tuple[ChatSession, str, str]],
    *,
    workspace: str | None = None,
    host: str | None = None,
    recent_days: int | None = None,
    since: str | None = None,
    until: str | None = None,
    session_id: str | None = None,
    group_by: Literal["session", "model", "provider", "subagent", "day"] = "provider",
    limit: int = DEFAULT_USAGE_LIMIT,
) -> dict[str, Any]:
    """Aggregate usage across already parsed (session, host, origin) tuples."""
    if group_by not in GROUP_BY_VALUES:
        raise ValueError(f"group_by must be one of: {', '.join(GROUP_BY_VALUES)}")
    bounded_limit = _bounded(limit, DEFAULT_USAGE_LIMIT, MAX_USAGE_LIMIT)
    since_ms = _parse_bound(since, end=False)
    until_ms = _parse_bound(until, end=True)
    recent_ms = _recent_cutoff(recent_days)
    floor_ms = max((v for v in (since_ms, recent_ms) if v is not None), default=None)
    if floor_ms is not None and until_ms is not None and floor_ms > until_ms:
        raise ValueError("since must not be after until")

    records: list[_SessionUsageRecord] = []
    for session, item_host, origin in items:
        if host and item_host != host:
            continue
        if workspace and workspace.casefold() not in session.workspace.casefold():
            continue
        if session_id and session.session_id != session_id:
            continue
        if floor_ms is not None and session.created_ms < floor_ms:
            continue
        if until_ms is not None and session.created_ms > until_ms:
            continue
        records.append(_record_from_session(session, item_host, origin))

    return _aggregate_records(
        records,
        group_by=group_by,
        limit=bounded_limit,
        single_session=bool(session_id),
    )


def analyze_usage(
    *,
    providers: Iterable[str] | None = None,
    workspace: str | None = None,
    host: str | None = None,
    recent_days: int | None = None,
    since: str | None = None,
    until: str | None = None,
    session_id: str | None = None,
    group_by: Literal["session", "model", "provider", "subagent", "day"] = "provider",
    limit: int = DEFAULT_USAGE_LIMIT,
    include_archive: bool = True,
    include_live: bool | None = None,
    archive: str | Path | None = None,
    sync: bool = True,
    roots: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Analyze spend, AI credits, token counts, and subagent usage across chat stores.

    When `roots` is provided without explicit `providers`, scanning is scoped to
    `roots.keys()` so unrelated default stores on disk are not read.
    `total_tokens` is the sum of reported token buckets (`input + output +
    cache_read + cache_write + reasoning`); check individual buckets when
    comparing providers whose cached or reasoning counts overlap input/output.
    """
    selected = _validate_providers(providers if providers is not None else (list(roots.keys()) if roots else None))
    if group_by not in GROUP_BY_VALUES:
        raise ValueError(f"group_by must be one of: {', '.join(GROUP_BY_VALUES)}")
    bounded_limit = _bounded(limit, DEFAULT_USAGE_LIMIT, MAX_USAGE_LIMIT)
    since_ms = _parse_bound(since, end=False)
    until_ms = _parse_bound(until, end=True)
    recent_ms = _recent_cutoff(recent_days)
    floor_ms = max((v for v in (since_ms, recent_ms) if v is not None), default=None)
    if floor_ms is not None and until_ms is not None and floor_ms > until_ms:
        raise ValueError("since must not be after until")

    local = default_host()
    by_key: dict[tuple[str, str, str], _SessionUsageRecord] = {}
    source_errors = 0

    if roots:
        archive_info: dict[str, object] = {
            "status": "disabled",
            "configured": False,
            "note": "Scanned explicit provider root overrides directly.",
        }
        if host is None or host == local:
            for item in iter_discover(set(selected), roots=roots):
                if item.error:
                    source_errors += 1
                    continue
                session = item.session
                if session is None:
                    continue
                if workspace and workspace.casefold() not in session.workspace.casefold():
                    continue
                if session_id and session.session_id != session_id:
                    continue
                if floor_ms is not None and session.created_ms < floor_ms:
                    continue
                if until_ms is not None and session.created_ms > until_ms:
                    continue
                rec = _record_from_session(session, local, "live")
                by_key[(rec.host, rec.provider, rec.session_id)] = rec
    else:
        status, synced, complete = _prepare_archive(archive, include_archive, sync)
        live_set = (
            _live_providers(selected, status, complete, include_live)
            if (host is None or host == local)
            else set()
        )
        archive_info = status.as_dict()
        if synced is not None:
            archive_info["sync"] = synced.as_dict()

        if live_set:
            for item in iter_discover(live_set):
                if item.error:
                    source_errors += 1
                    continue
                session = item.session
                if session is None:
                    continue
                if workspace and workspace.casefold() not in session.workspace.casefold():
                    continue
                if session_id and session.session_id != session_id:
                    continue
                if floor_ms is not None and session.created_ms < floor_ms:
                    continue
                if until_ms is not None and session.created_ms > until_ms:
                    continue
                rec = _record_from_session(session, local, "live")
                by_key[(rec.host, rec.provider, rec.session_id)] = rec

        if status.ok:
            try:
                rows = query_usage_rows(
                    status.root,
                    providers=selected if providers else None,
                    workspace=workspace,
                    host=host,
                    session_id=session_id,
                    since_ms=floor_ms,
                    until_ms=until_ms,
                )
                info = index_info(status.root)
                archive_info["index_built_at"] = info["built_at"]
                for row in rows:
                    key = (str(row["host"]), str(row["provider"]), str(row["session_id"]))
                    if key in by_key:
                        continue  # fresher live scan already holds this session
                    rec: _SessionUsageRecord | None = None
                    if include_live is not False and row.get("host") == local:
                        fresher = _fresher_live_copy(row, status.root, local)
                        if fresher is not None:
                            rec = _record_from_session(fresher, local, "live")
                    if rec is None:
                        rec = _record_from_index_row(row)
                    if rec is None:
                        try:
                            loaded = load_session(status.root, row)
                        except (OSError, sqlite3.Error):
                            loaded = None
                        if loaded is not None:
                            rec = _record_from_session(loaded, str(row["host"]), "archive")
                    if rec is not None:
                        by_key[key] = rec
            except sqlite3.Error as exc:
                archive_info.update(
                    status="error",
                    note=f"The archive index could not be read ({exc}); results cover the live stores only.",
                )
                if include_live is not False and (host is None or host == local):
                    missing_live = set(selected) - live_set
                    for item in iter_discover(missing_live):
                        if item.error:
                            source_errors += 1
                            continue
                        session = item.session
                        if session is None:
                            continue
                        if workspace and workspace.casefold() not in session.workspace.casefold():
                            continue
                        if session_id and session.session_id != session_id:
                            continue
                        if floor_ms is not None and session.created_ms < floor_ms:
                            continue
                        if until_ms is not None and session.created_ms > until_ms:
                            continue
                        rec = _record_from_session(session, local, "live")
                        by_key[(rec.host, rec.provider, rec.session_id)] = rec
        elif status.state != "disabled":
            archive_info["note"] = status.message

        _explain(archive_info, synced, complete, status)

    result = _aggregate_records(
        list(by_key.values()),
        group_by=group_by,
        limit=bounded_limit,
        single_session=bool(session_id),
    )
    if archive_info.get("note"):
        result["notes"].append(str(archive_info["note"]))
    result["providers"] = list(selected)
    result["host"] = local
    result["source_errors"] = source_errors
    result["filters"] = {
        "workspace": workspace,
        "host": host,
        "recent_days": recent_days,
        "since": since,
        "until": until,
        "session_id": session_id,
    }
    result["archive"] = archive_info
    return result
