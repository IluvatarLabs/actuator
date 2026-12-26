"""Traces from SITREP, Langfuse, LangSmith, Braintrust, PostHog or a file, as training rows."""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from actuator.data.rows.types import DataRefusal
from actuator.data.traces import (
    CANONICAL_SHAPES as CANONICAL_SHAPES,
    TraceFilters,
    amount,
    as_map,
    coerce_messages,
    filled,
    iso,
    maybe_json,
    moment,
    named,
    number,
    trace_record,
)
from actuator.io.atomic import iter_jsonl_text_numbered
from actuator.net.http import PinnedHTTPClient, PinnedResponse, raise_http_refusal
from actuator.net.ssrf import is_loopback_host

_UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cost_usd")
SITREP_STREAM_NOTE = "Reconstructed conversations from raw SITREP NDJSON stream."


Row = dict[str, Any]
Page = tuple[list[Row], Any]
MaybePage = tuple[list[Row] | None, Any]


@dataclass
class Pull:
    """One pull from one service: signed-in client, filters, and notes for the user."""

    client: PinnedHTTPClient
    project: str | None
    filters: TraceFilters
    shape: str
    limit: int | None
    notes: list[str] = field(default_factory=list)
    truncated: bool = False

    def page_size(self, per_trace: int) -> int:
        return 1000 if self.limit is None else min(1000, max(100, self.limit * per_trace))

    def send(
        self, method: str, path: str, data: Mapping[str, Any], *, allow: Sequence[int] = ()
    ) -> PinnedResponse:
        key = "params" if method == "GET" else "json_body"
        answer = self.client.request(method, path, raise_for_status=False, **{key: data})
        if not 200 <= answer.status < 300 and answer.status not in allow:
            raise_http_refusal(answer)
        return answer

    def pages(
        self,
        fetch: Callable[[Any], MaybePage],
        label: str,
        *,
        start: Any = None,
        enough: int | None = None,
        cap: int = 200,
    ) -> list[Row] | None:
        rows: list[Row] = []
        cursor = start
        seen: set[Any] = set()
        for _ in range(cap):
            page, after = fetch(cursor)
            if page is None:
                return rows or None
            rows += page
            if not page or not after or after in seen or (enough and len(rows) >= enough):
                return rows
            seen.add(after)
            cursor = after
        self.truncated = True
        self.notes.append(f"{label} pagination reached the {cap}-page cap; results were truncated.")
        return rows


def _listed(body: Any, key: str, label: str) -> list[Row]:
    found = as_map(body).get(key)
    if not isinstance(found, list):
        raise DataRefusal(f"{label} response is missing {key!r} list.")
    return [dict(row) for row in found if isinstance(row, Mapping)]


def _sql_quote(value: str, quote_esc: str = "''") -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", quote_esc) + "'"


def _metrics(raw: Any, names: Mapping[str, str], *, whole_trace: bool) -> dict[str, float]:
    found = {name: amount(as_map(raw).get(source)) for name, source in names.items()}
    prefix = "trace_" if whole_trace else ""
    return {f"{prefix}{name}": value for name, value in found.items() if value is not None}


def _add_feedback(
    records: Sequence[Row],
    scores: Mapping[str, Mapping[str, float]],
    expected: Mapping[str, Any],
    ids: Callable[[Row], Sequence[str]] | None = None,
) -> None:
    for record in records:
        for rid in (record["id"],) if ids is None else ids(record):
            record["scores"].update(scores.get(rid, {}))
            if rid in expected:
                record["expected_output"] = expected[rid]


# --- Langfuse ------------------------------------------------------------------------------------

_LANGFUSE_FIELDS = "core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context"


def _seen_as(raw: Mapping[str, Any], name: str) -> Any:
    if name in raw:
        return raw[name]
    return raw.get(
        "provided_model_name" if name == "model" else re.sub(r"([A-Z])", r"_\1", name).lower()
    )


def _table(value: Any) -> Row:
    value = maybe_json(value)
    if isinstance(value, list):
        return {str(p[0]): p[1] for p in value if isinstance(p, list) and len(p) == 2}
    return dict(as_map(value))


def _langfuse_usage(raw: Mapping[str, Any]) -> dict[str, float]:
    usage = _table(_seen_as(raw, "usageDetails"))
    cost = _table(_seen_as(raw, "costDetails"))
    read = amount(raw.get("inputUsage"), usage.get("input"))
    wrote = amount(raw.get("outputUsage"), usage.get("output"))
    paid = amount(raw.get("inputCost"), cost.get("input"))
    earned = amount(raw.get("outputCost"), cost.get("output"))
    tokens = None if read is None or wrote is None else read + wrote
    spent = None if paid is None or earned is None else paid + earned
    found = {
        "input_tokens": read,
        "output_tokens": wrote,
        "total_tokens": amount(raw.get("totalUsage"), usage.get("total"), tokens),
        "cost_usd": amount(_seen_as(raw, "totalCost"), cost.get("total"), spent),
    }
    return {k: v for k, v in found.items() if v is not None}


def _langfuse_trace(spans: Sequence[Mapping[str, Any]], project: str | None) -> Row:
    def is_root(span: Mapping[str, Any]) -> bool:
        marked = _seen_as(span, "isRootObservation")
        return not _seen_as(span, "parentObservationId") if marked is None else bool(marked)

    def msgs(span: Mapping[str, Any]) -> list[Row]:
        return coerce_messages(_seen_as(span, "input")) + coerce_messages(
            _seen_as(span, "output"), "assistant"
        )

    root = next((s for s in spans if is_root(s)), spans[0])
    ordered = (root, *(s for s in spans if s is not root))
    calls = [
        s
        for s in ordered
        if str(s.get("type") or "").upper() == "GENERATION"
        or (not s.get("type") and bool(_seen_as(s, "model") and _langfuse_usage(s)))
    ]
    usages = [_langfuse_usage(c) for c in calls]
    metrics: dict[str, float] = (
        dict(usages[0] if usages else _langfuse_usage(root))
        if root in calls or len(calls) <= 1
        else {}
    )
    for key in _USAGE_KEYS:
        reported = [u[key] for u in usages if key in u]
        if reported:
            total = math.fsum(reported)
            metrics[f"trace_{key}"] = total
            metrics.setdefault(key, total)
    meta = _table(root.get("metadata"))
    models = (meta.get("model"), *(_seen_as(s, "model") for s in (root, *calls)))
    return trace_record(
        _seen_as(root, "traceId") or root.get("id"),
        _seen_as(root, "sessionId"),
        next((m for m in map(msgs, (root, *calls)) if m), []),
        {
            **meta,
            "provider": "langfuse",
            "model": next((m for m in models if m), None),
            "project": str(_seen_as(root, "projectId") or project or "") or None,
            **({"tags": root["tags"]} if root.get("tags") else {}),
            **filled(
                **{k: root.get(k) for k in ("environment", "version", "release")},
                user_id=_seen_as(root, "userId"),
                name=_seen_as(root, "traceName") or root.get("name"),
            ),
        },
        scores=root.get("scores"),
        metrics=metrics,
        at=_seen_as(root, "startTime") or root.get("timestamp"),
    )


def _langfuse(pull: Pull) -> list[Row]:
    asked = pull.filters
    since = iso(asked.start)
    until = iso(asked.end)
    raw_opts = [
        *([("arrayOptions", "tags", "all of", list(asked.tags))] if asked.tags else []),
        *(
            [("stringOptions", "sessionId", "any of", [asked.session_id])]
            if asked.session_id
            else []
        ),
    ]
    keys = ("type", "column", "operator", "value")
    query = {
        "fields": _LANGFUSE_FIELDS,
        "limit": pull.page_size(4),
        "fromStartTime": since,
        "toStartTime": until,
        "environment": asked.environment,
        "filter": json.dumps([dict(zip(keys, o, strict=True)) for o in raw_opts])
        if raw_opts
        else None,
    }
    traces: dict[str, list[Row]] = {}

    def spans(cursor: Any) -> Page:
        body = pull.send("GET", "/api/public/v2/observations", {**query, "cursor": cursor}).json()
        page = _listed(body, "data", "Langfuse observations")
        for span in page:
            trace = str(_seen_as(span, "traceId") or span.get("id") or "")
            if trace:
                traces.setdefault(trace, []).append(span)
        full = pull.limit is not None and len(traces) >= pull.limit * 3
        return page, None if full else as_map(body.get("meta")).get("cursor")

    def marks(cursor: Any) -> MaybePage:
        q = {
            "fields": "details,subject,annotation",
            "limit": 100,
            "fromTimestamp": since,
            "toTimestamp": until,
            "cursor": cursor,
        }
        ans = pull.send("GET", "/api/public/v3/scores", q, allow=(404,))
        if ans.status == 404:
            return None, None
        body = ans.json()
        return _listed(body, "data", "Langfuse v3 scores"), as_map(body.get("meta")).get("cursor")

    pull.pages(spans, "Langfuse observations")
    scores: dict[str, dict[str, float]] = {}
    expected: Row = {}
    for mark in pull.pages(marks, "Langfuse v3 scores") or ():
        subject = mark.get("subject")
        target = (
            subject.get({"trace": "id", "observation": "traceId"}.get(subject.get("kind"), ""))
            if isinstance(subject, Mapping)
            else _seen_as(mark, "traceId")
        )
        trace = str(target or "")
        kind = str(_seen_as(mark, "dataType") or "NUMERIC").upper()
        if not trace:
            continue
        if kind == "CORRECTION":
            fix = mark.get("string_value", mark.get("value"))
            if fix not in (None, ""):
                expected[trace] = fix
        elif kind in ("NUMERIC", "BOOLEAN") and mark.get("name"):
            parsed = number(mark.get("value"))
            if parsed is not None:
                scores.setdefault(trace, {})[str(mark["name"])] = parsed
    records = [_langfuse_trace(group, pull.project) for group in traces.values()]
    _add_feedback(records, scores, expected)
    return records


# --- LangSmith -----------------------------------------------------------------------------------

_LANGSMITH_FIELDS = (
    "ID TRACE_ID THREAD_ID NAME RUN_TYPE STATUS ERROR START_TIME END_TIME INPUTS OUTPUTS METADATA "
    "EXTRA TAGS FEEDBACK_STATS PROMPT_TOKENS COMPLETION_TOKENS TOTAL_TOKENS TOTAL_COST"
)
_LANGSMITH_METRICS = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "total_tokens",
    "cost_usd": "total_cost",
}


def _langsmith_reply(outputs: Any) -> list[Row]:
    groups = as_map(outputs).get("generations")
    if isinstance(groups, list) and groups:
        first = groups[0][0] if isinstance(groups[0], list) and groups[0] else groups[0]
        return coerce_messages(
            as_map(first).get("message") or as_map(first).get("text"), "assistant"
        )
    return coerce_messages(outputs, "assistant")


def _langsmith_run(raw: Mapping[str, Any], project: str) -> Row:
    inputs = raw.get("inputs") or {}
    meta = raw.get("metadata")
    meta = dict(as_map(as_map(raw.get("extra")).get("metadata") if meta is None else meta))
    threads = (meta.get(k) for k in ("thread_id", "session_id", "conversation_id"))
    return trace_record(
        raw.get("id"),
        raw.get("thread_id") or next((t for t in threads if t), None),
        coerce_messages(as_map(inputs).get("messages", inputs))
        + _langsmith_reply(raw.get("outputs") or {}),
        {
            **meta,
            "provider": str(meta.get("ls_provider") or "langsmith"),
            "project": project,
            "model": meta.get("model") or meta.get("ls_model_name"),
            **({"tags": raw["tags"]} if raw.get("tags") else {}),
            **filled(name=raw.get("name")),
        },
        scores=raw.get("feedback_stats"),
        metrics=_metrics(raw, _LANGSMITH_METRICS, whole_trace=raw.get("run_type") != "llm"),
        at=raw.get("start_time"),
    )


def _langsmith(pull: Pull) -> list[Row]:
    project = pull.project or "default"
    if not _UUID.fullmatch(project):
        found = pull.send("GET", "/api/v1/sessions", {"name": project, "limit": 1}).json()
        project = str(as_map(found[0]).get("id") or "") if isinstance(found, list) and found else ""
        if not project:
            raise DataRefusal(
                f"LangSmith has no tracing project named {pull.project or 'default'!r}."
            )
    asked = pull.filters
    now = datetime.now(UTC)
    until = min(asked.end or now, now)
    earliest = until - timedelta(days=400)
    if asked.start and asked.start < earliest:
        pull.notes.append(
            f"Clamped LangSmith query start to {iso(earliest)} (400-day API maximum)."
        )
    since = iso(max(asked.start or earliest, earliest))
    tags = [f"has(tags, {json.dumps(tag)})" for tag in asked.tags]
    query = {
        "project_ids": [project],
        "is_root": True,
        "min_start_time": since,
        "selects": _LANGSMITH_FIELDS.split(),
        "page_size": pull.page_size(3),
        **({"max_start_time": iso(until)} if asked.end else {}),
        **({"filter": tags[0] if len(tags) == 1 else f"and({', '.join(tags)})"} if tags else {}),
    }

    def runs(cursor: Any) -> Page:
        more = {"cursor": cursor} if cursor else {}
        body = pull.send("POST", "/api/v2/runs/query", {**query, **more}).json()
        return _listed(body, "items", "LangSmith runs"), body.get("next_cursor")

    def feedback(offset: int) -> MaybePage:
        window = {"min_created_at": since} if asked.start else {}
        ans = pull.send(
            "GET",
            "/api/v1/feedback",
            {"session": project, "limit": 100, **window, "offset": offset},
            allow=(404,),
        )
        page = ans.json() if ans.status != 404 else None
        if not isinstance(page, list):
            return None, None
        return [as_map(it) for it in page], offset + 100 if len(page) >= 100 else None

    raw_runs = pull.pages(runs, "LangSmith runs", enough=pull.limit and pull.limit * 3) or []
    scores: dict[str, dict[str, float]] = {}
    expected: Row = {}
    for item in pull.pages(feedback, "LangSmith feedback", start=0) or ():
        trace = str(item.get("trace_id") or item.get("run_id") or "")
        if not trace:
            continue
        score = number(item.get("score"))
        if item.get("key") and score is not None:
            scores.setdefault(trace, {})[str(item["key"])] = score
        if item.get("correction") is not None:
            corr = item["correction"]
            turns = _langsmith_reply(as_map(corr).get("outputs", corr))
            fix = (
                turns[0]["content"]
                if len(turns) == 1 and turns[0].keys() == {"role", "content"}
                else turns or None
            )
            if fix is not None:
                expected[trace] = fix
    records = [_langsmith_run(raw, pull.project or project) for raw in raw_runs]
    trace_of = {str(raw.get("id") or ""): str(raw.get("trace_id") or "") for raw in raw_runs}
    _add_feedback(records, scores, expected, lambda r: (r["id"], trace_of[r["id"]]))
    return records


# --- Braintrust ----------------------------------------------------------------------------------

_BRAINTRUST_COLUMNS = {"model": "metadata.model", "environment": "metadata.environment"}
_BRAINTRUST_METRICS = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "tokens",
    "cost_usd": "estimated_cost",
}


def _braintrust_span(raw: Mapping[str, Any], project: str) -> Row:
    meta = dict(as_map(raw.get("metadata")))
    span = as_map(raw.get("span_attributes"))
    sessions = (meta.get("session_id"), meta.get("thread_id"), raw.get("root_span_id"))
    return trace_record(
        raw.get("id"),
        next((s for s in sessions if s), None),
        coerce_messages(raw.get("input")) + coerce_messages(raw.get("output"), "assistant"),
        {
            **meta,
            "model": meta.get("model"),
            "provider": "braintrust",
            "project": project,
            **({"tags": raw["tags"]} if raw.get("tags") else {}),
            **filled(user_id=meta.get("user_id") or meta.get("user"), name=span.get("name")),
        },
        scores=raw.get("scores"),
        metrics=_metrics(
            raw.get("metrics"), _BRAINTRUST_METRICS, whole_trace=span.get("type") != "llm"
        ),
        at=raw.get("created"),
        expected=raw.get("expected"),
    )


def _braintrust(pull: Pull) -> list[Row]:
    if not pull.project:
        raise DataRefusal("Braintrust requires --project (or BRAINTRUST_PROJECT): a name or UUID.")
    project = pull.project
    if not _UUID.fullmatch(project):
        found = _listed(
            pull.send("GET", "/v1/project", {"project_name": project}).json(),
            "objects",
            "Braintrust /v1/project",
        )
        project = next(
            (str(p["id"]) for p in found if p.get("name") == project and p.get("id")), ""
        )
        if not project:
            raise DataRefusal(f"Braintrust has no project named {pull.project!r}.")
    asked = pull.filters
    where = [
        "is_root",
        *(f"tags IN ({_sql_quote(tag)})" for tag in asked.tags),
        *asked.sql(_BRAINTRUST_COLUMNS, _sql_quote),
        *([f"created >= {_sql_quote(iso(asked.start))}"] if asked.start else []),
        *([f"created < {_sql_quote(iso(asked.end))}"] if asked.end else []),
    ]
    query = (
        f"SELECT * FROM project_logs({_sql_quote(project)}, shape => 'spans') "
        f"WHERE {' AND '.join(where)} ORDER BY _xact_id ASC LIMIT {pull.page_size(3)}"
    )

    def spans(cursor: Any) -> Page:
        ans = pull.send(
            "POST",
            "/btql",
            {"query": query + (f" OFFSET {_sql_quote(cursor)}" if cursor else ""), "fmt": "json"},
        )
        return (
            _listed(ans.json(), "data", "Braintrust /btql"),
            ans.headers.get("x-bt-cursor") or ans.headers.get("x-amz-meta-bt_cursor"),
        )

    rows = pull.pages(spans, "Braintrust /btql", enough=pull.limit and pull.limit * 3) or ()
    return [_braintrust_span(raw, pull.project) for raw in rows]


# --- PostHog -------------------------------------------------------------------------------------

_POSTHOG_EVENT = "uuid, event, timestamp, created_at, distinct_id, properties"
_POSTHOG_AI = (
    "uuid, event, timestamp, distinct_id, properties, trace_id, session_id, span_name, model, "
    "provider, input_tokens, output_tokens, total_tokens, total_cost_usd, latency, is_error, "
    "error, input, output, output_choices, input_state, output_state, tools"
)
_POSTHOG_EVENT_COLUMNS = {
    "model": "properties.$ai_model",
    "session_id": "properties.$ai_session_id",
    "environment": "properties.environment",
}
_POSTHOG_AI_COLUMNS = {
    **_POSTHOG_EVENT_COLUMNS,
    "model": "coalesce(nullIf(model, ''), properties.$ai_model)",
    "session_id": "coalesce(nullIf(session_id, ''), properties.$ai_session_id)",
}
_POSTHOG_METRICS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "total_tokens": "total_tokens",
    "cost_usd": "total_cost_usd",
    "latency_s": "latency",
}


def _hogql(value: str) -> str:
    return _sql_quote(value, r"\'")


def _hogql_time(value: Any) -> str:
    at = value if isinstance(value, datetime) else moment(value)
    return f"'{(at or datetime.fromtimestamp(0, UTC)).strftime('%Y-%m-%d %H:%M:%S.%f')}'"


def _posthog_event(raw: Mapping[str, Any], project: str) -> Row:
    props = as_map(maybe_json(raw.get("properties")))
    asked = (coerce_messages(v) for v in (props.get("$ai_input"), raw.get("input")))
    replies = (
        props.get("$ai_output_choices"),
        raw.get("output_choices"),
        props.get("$ai_output"),
        raw.get("output"),
    )
    said = (coerce_messages(v, "assistant") for v in replies)
    metrics: dict[str, float] = {}
    for name, column in _POSTHOG_METRICS.items():
        val = number(raw.get(column)) or amount(
            props.get("$ai_latency" if name == "latency_s" else f"$ai_{column}")
        )
        if val is not None:
            metrics[name] = val
    if "input_tokens" in metrics and "output_tokens" in metrics and not metrics.get("total_tokens"):
        metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
    return trace_record(
        raw.get("trace_id") or props.get("$ai_trace_id") or raw.get("uuid"),
        raw.get("session_id") or props.get("$ai_session_id"),
        next(filter(None, asked), []) + next(filter(None, said), []),
        {
            **{k: v for k, v in props.items() if not str(k).startswith("$")},
            "provider": str(raw.get("provider") or props.get("$ai_provider") or "posthog"),
            "project": project,
            "model": raw.get("model") or props.get("$ai_model"),
            **filled(
                user_id=raw.get("distinct_id"),
                name=raw.get("span_name") or props.get("$ai_span_name"),
            ),
        },
        metrics=metrics,
        at=raw.get("timestamp"),
    )


def _posthog_survey(raw: Mapping[str, Any]) -> tuple[str, dict[str, float]]:
    props = as_map(maybe_json(raw.get("properties")))
    answers: dict[str, float] = {}
    for k, v in props.items():
        key_str = str(k)
        if not key_str.startswith("$survey_response"):
            continue
        parsed = number(v)
        if parsed is not None:
            answers[key_str.removeprefix("$survey_response").lstrip("_")] = parsed
    questions = maybe_json(props.get("$survey_questions"))
    first = (
        str(as_map(questions[0]).get("id") or "")
        if isinstance(questions, list) and questions
        else ""
    )
    if first in answers:
        thumbs: str | None = first
        if first:
            answers.pop("", None)
    else:
        thumbs = "" if "" in answers else next(iter(answers), "") if len(answers) == 1 else None
    scores = {}
    for q, v in answers.items():
        if q == thumbs and v in (1, 2):
            scores["thumbs"] = 2.0 - v
        else:
            scores[q or str(props.get("$survey_id") or "survey")] = v
    return str(props.get("$ai_trace_id") or ""), scores


def _posthog(pull: Pull) -> list[Row]:
    if not (pull.project or "").isdigit():
        raise DataRefusal(
            f"PostHog requires --project (or POSTHOG_PROJECT_ID): a number, not {pull.project!r}."
        )
    asked = pull.filters
    size = pull.page_size(3)
    enough = pull.limit and pull.limit * 4
    path = f"/api/projects/{pull.project}/query/"
    wait = {"refresh": "force_blocking"}

    def query(
        table: str,
        columns: str,
        where: Sequence[str],
        *,
        at: str = "timestamp",
        needed: bool = False,
    ) -> list[Row] | None:
        def page(cursor: Any) -> MaybePage:
            window = [f"{at} >= {_hogql_time(asked.start)}"] if asked.start and not cursor else []
            if cursor:
                last = _hogql_time(cursor[0])
                window = [
                    f"({at} > {last} OR ({at} = {last} AND toString(uuid) > {_hogql(cursor[1])}))"
                ]
            if asked.end:
                window.append(f"{at} < {_hogql_time(asked.end)}")
            sql = (
                f"SELECT {columns} FROM {table} WHERE {' AND '.join([*where, *window])} "
                f"ORDER BY {at} ASC, toString(uuid) ASC LIMIT {size}"
            )
            body = {"query": {"kind": "HogQLQuery", "query": sql}}
            ans = pull.send("POST", path, {**body, **wait}, allow=(400,))
            if ans.status == 400 and wait and "refresh" in ans.text().lower():
                wait.clear()
                ans = pull.send("POST", path, body, allow=(400,))
            if ans.status == 400:
                if needed:
                    raise_http_refusal(ans)
                return None, None
            found = as_map(ans.json())
            for key in ("results", "columns"):
                if not isinstance(found.get(key), list):
                    raise DataRefusal(f"PostHog HogQL query response is missing {key!r} list.")
            rows = [dict(zip(found["columns"], r, strict=False)) for r in found["results"]]
            last_row = rows[-1] if len(rows) >= size else {}
            more = last_row.get(at) and last_row.get("uuid")
            return rows, (str(last_row[at]), str(last_row["uuid"])) if more else None

        return pull.pages(page, "PostHog", enough=enough, cap=100)

    gen = "event = '$ai_generation'"
    plain = asked.sql(_POSTHOG_EVENT_COLUMNS, _hogql)
    events = query("posthog.ai_events", _POSTHOG_AI, [gen, *asked.sql(_POSTHOG_AI_COLUMNS, _hogql)])
    if events is None:
        pull.notes.append(
            "This PostHog has no posthog.ai_events; reading $ai_generation rows from events."
        )
        events = query("events", _POSTHOG_EVENT, [gen, *plain], needed=True) or []
    else:
        content = " OR ".join(
            f"properties.$ai_{n} IS NOT NULL" for n in ("input", "output_choices", "output")
        )
        events += query("events", _POSTHOG_EVENT, [gen, f"({content})", *plain]) or []
    best: dict[str, Row] = {}
    for record in (_posthog_event(raw, pull.project) for raw in events):
        held = best.get(record["id"])
        rank = (bool(record["messages"]), record.get("timestamp") or "")
        if record["id"] and (
            held is None or rank >= (bool(held["messages"]), held.get("timestamp") or "")
        ):
            best[record["id"]] = record
    scores: dict[str, dict[str, float]] = {}
    for raw in (
        query(
            "events",
            _POSTHOG_EVENT,
            ["event = 'survey sent'", "properties.$ai_trace_id IS NOT NULL"],
            at="created_at",
        )
        or ()
    ):
        trace, given = _posthog_survey(raw)
        scores.setdefault(trace, {}).update(given)
    records = list(best.values())
    _add_feedback(records, scores, {})
    return records


# --- SITREP --------------------------------------------------------------------------------------


def _sitrep(pull: Pull) -> list[Row]:
    from actuator.harness._traces_records import is_sitrep_stream, reconstruct_sitrep_sessions

    asked = pull.filters
    until = asked.sitrep.get("to", "")
    last_day = until if _DAY.fullmatch(until) else asked.end and f"{asked.end:%Y-%m-%d}"
    if last_day and not asked.start:
        raise DataRefusal("SITREP requires --from (YYYY-MM-DD) with --to.", code="refused")
    query = {
        **{k: v for k, v in asked.sitrep.items() if k != "to"},
        **filled(
            p=pull.project,
            day=asked.start and f"{asked.start:%Y-%m-%d}",
            to=last_day,
            limit=pull.limit,
        ),
    }
    path = "/api/fleet/admin/export"
    if pull.shape == "tasks":
        ans = pull.send("GET", path, query)
    else:
        form = f"actuator-{pull.shape}"
        ans = pull.send("GET", path, {**query, "format": form}, allow=(400,))
        if ans.status == 400:
            if "format" not in ans.text().lower():
                raise_http_refusal(ans)
            pull.notes.append(
                f"SITREP server rejected format={form}; fell back to raw NDJSON export."
            )
            ans = pull.send("GET", path, query)
    records: list[Row] = []
    for num, line in iter_jsonl_text_numbered(ans.text()):
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise DataRefusal(f"{ans.safe_url}:{num}: invalid NDJSON line: {exc}") from None
        if not isinstance(record, dict):
            raise DataRefusal(f"{ans.safe_url}:{num}: NDJSON line must be a JSON object")
        records.append(record)
    if is_sitrep_stream(records):
        pull.notes.append(SITREP_STREAM_NOTE)
        return reconstruct_sitrep_sessions(records)
    return [{**r, "metadata": {"provider": "sitrep", **as_map(r.get("metadata"))}} for r in records]


# --- Providers and pull --------------------------------------------------------------------------


@dataclass(frozen=True)
class Provider:
    title: str
    host: str
    env: Mapping[str, str]
    fetch: Callable[[Pull], list[Row]]
    header: str = "Authorization"
    scheme: str = "Bearer "

    def sign_in(self, keys: Mapping[str, str]) -> dict[str, str]:
        variables = list(self.env)
        names = [self.env[v] for v in variables]
        found = next((keys[k] for k in (names[0], "api_key", "token") if keys.get(k)), None)
        if self.scheme == "Basic ":
            pair = [keys.get(k, "") for k in names[:2]]
            both = ":".join(pair) if all(pair) else keys.get("secret") or keys.get("api_key") or ""
            found = both if all(both.partition(":")) else None
            found = found and base64.b64encode(found.encode()).decode("ascii")
        if found:
            return {self.header: self.scheme + found}
        if self.title == "SITREP":
            return {}
        needs = variables[:2] if self.scheme == "Basic " else variables[:1]
        given = " + ".join(self.env[v] for v in needs)
        raise DataRefusal(
            f"{self.title} requires {' and '.join(needs)} (or {given} in ACTUATOR_CREDENTIAL_FILE).",
            code="refused",
        )


PROVIDERS = {
    "sitrep": Provider(
        "SITREP",
        "http://127.0.0.1:7487",
        {"SITREP_TOKEN": "sitrep_token", "SITREP_URL": "host"},
        _sitrep,
        header="X-Sitrep-Token",
        scheme="",
    ),
    "langfuse": Provider(
        "Langfuse",
        "https://cloud.langfuse.com",
        {
            "LANGFUSE_PUBLIC_KEY": "public_key",
            "LANGFUSE_SECRET_KEY": "secret_key",
            "LANGFUSE_HOST": "host",
        },
        _langfuse,
        scheme="Basic ",
    ),
    "langsmith": Provider(
        "LangSmith",
        "https://api.smith.langchain.com",
        {
            "LANGSMITH_API_KEY": "api_key",
            "LANGCHAIN_API_KEY": "api_key",
            "LANGSMITH_ENDPOINT": "host",
            "LANGSMITH_PROJECT": "project",
        },
        _langsmith,
        header="x-api-key",
        scheme="",
    ),
    "braintrust": Provider(
        "Braintrust",
        "https://api.braintrust.dev",
        {
            "BRAINTRUST_API_KEY": "api_key",
            "BRAINTRUST_API_URL": "host",
            "BRAINTRUST_PROJECT": "project",
        },
        _braintrust,
    ),
    "posthog": Provider(
        "PostHog",
        "https://us.posthog.com",
        {
            "POSTHOG_PERSONAL_API_KEY": "personal_api_key",
            "POSTHOG_API_KEY": "api_key",
            "POSTHOG_HOST": "host",
            "POSTHOG_PROJECT_ID": "project",
        },
        _posthog,
    ),
}


def list_connectors() -> tuple[str, ...]:
    return tuple(sorted(PROVIDERS))


def _address(name: str, host: str) -> str:
    raw = host.strip().rstrip("/")
    for prefix in (f"{name}+", f"{name}://"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :]
    if raw.lower().startswith(("http://", "https://")):
        return raw
    local = name == "sitrep" and is_loopback_host(
        urllib.parse.urlsplit(f"//{raw}").hostname or "", strict=True
    )
    return f"{'http' if local else 'https'}://{raw}" if raw else PROVIDERS[name].host


def connector_named(source: str) -> tuple[str, str | None] | None:
    low = source.strip().lower()
    for name in PROVIDERS:
        if low == name:
            return name, None
        if low.startswith((f"{name}://", f"{name}+http://", f"{name}+https://")):
            return name, _address(name, source)
    return None


def _official(name: str, address: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(address)
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return False
    host = (parts.hostname or "").rstrip(".")
    if name == "sitrep":
        return parts.scheme == "http" and port == 7487 and is_loopback_host(host, strict=True)
    return f"{parts.scheme}://{host}" == PROVIDERS[name].host and port == 443


def _credentials(name: str, *, use_env: bool) -> dict[str, str]:
    keys: dict[str, str] = {}
    for variable, key in PROVIDERS[name].env.items() if use_env else ():
        value = os.environ.get(variable, "").strip()
        if value:
            keys.setdefault(key, value)
    named_file = os.environ.get("ACTUATOR_CREDENTIAL_FILE", "").strip()
    if not named_file:
        return keys
    file = Path(named_file).expanduser()
    try:
        held = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataRefusal(
            f"ACTUATOR_CREDENTIAL_FILE is not JSON ({type(exc).__name__})", code="refused"
        ) from None
    finally:
        if os.environ.get("ACTUATOR_CREDENTIAL_EPHEMERAL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            with contextlib.suppress(OSError):
                file.unlink(missing_ok=True)
    if not isinstance(held, Mapping):
        raise DataRefusal("ACTUATOR_CREDENTIAL_FILE must hold a JSON object.", code="refused")
    mine = as_map(held.get(name)) or held
    return {**keys, **{str(k): v.strip() for k, v in mine.items() if named(v)}}


def pull_records(
    name: str,
    *,
    host: str | None,
    project: str | None,
    filters: TraceFilters,
    shape: str,
    limit: int | None,
    allow_insecure_http: bool = False,
    allow_private_lan: bool = False,
    allow_env_credentials_on_custom_host: bool = False,
) -> tuple[str, list[Row], Pull]:
    provider = PROVIDERS[name]
    address = _address(name, host) if host else None
    own_host = address is None or _official(name, address)
    keys = _credentials(name, use_env=own_host or allow_env_credentials_on_custom_host)
    headers = provider.sign_in(keys)
    client = PinnedHTTPClient(
        address or _address(name, keys.get("host") or provider.host),
        headers=headers,
        timeout=30.0,
        allow_private_lan=allow_private_lan,
        allow_insecure_http=allow_insecure_http,
        has_credentials=bool(headers),
    )
    pull = Pull(client, named(project) or keys.get("project"), filters, shape, limit)
    return f"{name}:{client.safe_base_url}", provider.fetch(pull), pull
