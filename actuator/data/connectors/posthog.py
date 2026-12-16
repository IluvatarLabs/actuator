"""PostHog trace connector (HogQL POST /api/projects/{project}/query/).

Reads ``$ai_generation`` rows from ``posthog.ai_events`` (falling back cleanly to the
standard ``events`` table on older/self-hosted instances) plus content-bearing ``events`` rows,
deduplicates per ``$ai_trace_id`` keeping the latest usable generation, and merges
``survey sent`` feedback events (normalizing thumbs ``1 -> 1.0``, ``2 -> 0.0``).

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import UTC
from typing import Any

from actuator.data.connectors.base import (
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    maybe_json,
    score_number,
)
from actuator.data.connectors.filters import TraceFilters, iso_or_none, parse_time
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.rows import DataRefusal

__all__ = ["PostHogConnector"]

_EVENTS_COLUMNS = "uuid, event, timestamp, created_at, distinct_id, properties"
_AI_EVENTS_COLUMNS = (
    "uuid, event, timestamp, distinct_id, properties, "
    "trace_id, session_id, span_name, model, provider, "
    "input_tokens, output_tokens, total_tokens, total_cost_usd, latency, "
    "is_error, error, input, output, output_choices, input_state, output_state, tools"
)
_AI_EVENTS_RAW_KEYS = frozenset(
    {
        "properties",
        "event",
        "uuid",
        "timestamp",
        "created_at",
        "distinct_id",
        "trace_id",
        "session_id",
        "span_name",
        "model",
        "provider",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "total_cost_usd",
        "latency",
        "is_error",
        "error",
        "input",
        "output",
        "output_choices",
        "input_state",
        "output_state",
        "tools",
    }
)
_EVENTS_HAS_CONTENT = (
    "(properties.$ai_input IS NOT NULL"
    " OR properties.$ai_output_choices IS NOT NULL"
    " OR properties.$ai_output IS NOT NULL)"
)
_THUMBS = {1: 1.0, 2: 0.0}
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_EVENTS_FILTER_COLS = {
    "model": "properties.$ai_model",
    "name": "properties.$ai_span_name",
    "session_id": "properties.$ai_session_id",
    "user_id": "distinct_id",
    "environment": "properties.environment",
    "release": "properties.release",
}
_AI_EVENTS_FILTER_COLS = {
    **_EVENTS_FILTER_COLS,
    "model": "coalesce(nullIf(model, ''), properties.$ai_model)",
    "name": "coalesce(nullIf(span_name, ''), properties.$ai_span_name)",
    "session_id": "coalesce(nullIf(session_id, ''), properties.$ai_session_id)",
}


def _hogql_quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _hogql_dt(value: Any) -> str:
    when = parse_time(value)
    if when is None:
        return "1970-01-01 00:00:00.000000"
    return when.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")


def _extract_props(raw: Mapping[str, Any]) -> dict[str, Any]:
    props = maybe_json(raw.get("properties"))
    if isinstance(props, Mapping):
        return dict(props)
    return {k: v for k, v in raw.items() if k not in _AI_EVENTS_RAW_KEYS}


def _first_messages(candidates: tuple[Any, ...], default_role: str) -> list[dict[str, Any]]:
    for cand in candidates:
        if cand is None or cand == "":
            continue
        parsed = maybe_json(cand)
        if not parsed:
            continue
        msgs = coerce_messages(parsed, default_role=default_role)
        if msgs:
            return msgs
    return []


def _parse_num(val: Any) -> float | None:
    num = score_number(val)
    if num is None and isinstance(val, str):
        try:
            num = float(val)
        except ValueError:
            return None
    return num if num is not None and math.isfinite(num) else None


def _thumbs_question_id(props: Mapping[str, Any], responses: dict[str, float]) -> str | None:
    questions = maybe_json(props.get("$survey_questions"))
    if isinstance(questions, list) and questions and isinstance(questions[0], Mapping) and questions[0].get("id"):
        first = str(questions[0]["id"])
        if first in responses:
            responses.pop("", None)
            return first
    if "" in responses:
        return ""
    return next(iter(responses)) if len(responses) == 1 else None


class PostHogConnector(TraceConnector):
    """PostHog HogQL connector (``posthog.ai_events`` + standard ``events`` + survey feedback)."""

    name = "posthog"
    default_host = "https://us.posthog.com"

    def _client(self) -> PinnedHTTPClient:
        token = self.credentials.get("personal_api_key") or self.credentials.get("api_key") or self.credentials.get("token") or ""
        if not token:
            raise DataRefusal(
                "PostHog requires POSTHOG_PERSONAL_API_KEY (or personal_api_key in ACTUATOR_CREDENTIAL_FILE).",
                code="refused",
            )
        return PinnedHTTPClient(
            self.host or self.default_host or "https://us.posthog.com",
            headers={"Authorization": f"Bearer {token}"},
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=True,
        )

    def _require_project(self) -> str:
        if not self.project or not self.project.isdigit():
            raise DataRefusal(
                f"PostHog requires a numeric project ID (--project / POSTHOG_PROJECT_ID), got {self.project!r}."
            )
        return self.project

    def _where_clauses(self, filters: TraceFilters, table: str) -> list[str]:
        cols = _AI_EVENTS_FILTER_COLS if table == "posthog.ai_events" else _EVENTS_FILTER_COLS
        where: list[str] = []
        for key, col in cols.items():
            vals = filters.get(key)
            if vals:
                where.append(f"{col} IN ({', '.join(_hogql_quote(v) for v in vals)})")
        for k, v in filters.metadata.items():
            if _IDENTIFIER_RE.match(k):
                where.append(f"properties.{k} = {_hogql_quote(v)}")
        return where

    def _run_hogql(
        self,
        client: PinnedHTTPClient,
        project: str,
        sql: str,
        *,
        use_force_blocking: bool = True,
        raise_on_400: bool = True,
    ) -> tuple[list[dict[str, Any]] | None, bool]:
        payload: dict[str, Any] = {"query": {"kind": "HogQLQuery", "query": sql}}
        if use_force_blocking:
            payload["refresh"] = "force_blocking"
        resp = client.post(f"/api/projects/{project}/query/", json_body=payload, raise_for_status=False)
        if resp.status == 400 and use_force_blocking and "refresh" in resp.text().lower():
            payload.pop("refresh", None)
            use_force_blocking = False
            resp = client.post(f"/api/projects/{project}/query/", json_body=payload, raise_for_status=False)
        if resp.status == 400 and not raise_on_400:
            return None, use_force_blocking
        if not (200 <= resp.status < 300):
            from actuator.eval.providers import mask_pii_and_secrets

            snippet = resp.text()[:240].strip()
            if snippet:
                snippet, _ = mask_pii_and_secrets(snippet)
            snippet_note = f" ({snippet})" if snippet else ""
            raise DataRefusal(f"{resp.safe_url}: HTTP {resp.status} {resp.reason}{snippet_note}".strip())
        body = resp.json()
        if not isinstance(body, Mapping) or not isinstance(body.get("results"), list):
            raise DataRefusal("PostHog HogQL query response is missing 'results' list.")
        cols = body.get("columns")
        if not isinstance(cols, list) or not cols:
            raise DataRefusal("PostHog HogQL query response is missing 'columns' list.")
        rows = [dict(zip([str(c) for c in cols], row, strict=False)) for row in body["results"] if isinstance(row, list)]
        return rows, use_force_blocking

    def _query_table_paginated(
        self,
        client: PinnedHTTPClient,
        project: str,
        *,
        table: str,
        select_columns: str,
        where_parts: list[str],
        time_field: str,
        filters: TraceFilters,
        page_size: int,
        max_rows: int | None,
        allow_400_missing: bool = False,
    ) -> list[dict[str, Any]] | None:
        all_rows: list[dict[str, Any]] = []
        cursor: tuple[str, str] | None = None
        use_force_blocking = True

        for _ in range(100):
            where = list(where_parts)
            if cursor is not None:
                c_time, c_uuid = cursor
                t_lit = _hogql_dt(c_time)
                where.append(
                    f"({time_field} > '{t_lit}' OR ({time_field} = '{t_lit}' AND toString(uuid) > {_hogql_quote(c_uuid)}))"
                )
            elif filters.start is not None:
                where.append(f"{time_field} >= '{_hogql_dt(filters.start)}'")
            if filters.end is not None:
                where.append(f"{time_field} < '{_hogql_dt(filters.end)}'")

            sql = (
                f"SELECT {select_columns} FROM {table} WHERE {' AND '.join(where)} "
                f"ORDER BY {time_field} ASC, toString(uuid) ASC LIMIT {page_size}"
            )
            page, use_force_blocking = self._run_hogql(
                client,
                project,
                sql,
                use_force_blocking=use_force_blocking,
                raise_on_400=not allow_400_missing,
            )
            if page is None:
                return None
            all_rows.extend(page)
            if len(page) < page_size:
                break
            if max_rows is not None and len(all_rows) >= max_rows:
                break
            last = page[-1]
            last_t = last.get(time_field)
            last_u = last.get("uuid")
            if not (last_t and last_u):
                break
            cursor = (str(last_t), str(last_u))
        return all_rows

    def _to_record(self, raw: Mapping[str, Any], project: str) -> dict[str, Any]:
        props = _extract_props(raw)
        messages = _first_messages((props.get("$ai_input"), raw.get("input")), "user")
        messages += _first_messages(
            (props.get("$ai_output_choices"), raw.get("output_choices"), props.get("$ai_output"), raw.get("output")),
            "assistant",
        )
        trace_id = str(raw.get("trace_id") or props.get("$ai_trace_id") or raw.get("uuid") or raw.get("id") or "")
        session_id = str(raw.get("session_id") or props.get("$ai_session_id") or trace_id)
        model = raw.get("model") or props.get("$ai_model")

        own = {k: v for k, v in props.items() if not str(k).startswith("$")}
        provider_name = raw.get("provider") or props.get("$ai_provider") or "posthog"
        meta: dict[str, Any] = {
            **own,
            "session_id": session_id,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": str(provider_name),
            "project": project,
        }
        if raw.get("distinct_id"):
            meta["user_id"] = str(raw["distinct_id"])
        if raw.get("span_name") or props.get("$ai_span_name"):
            meta["name"] = str(raw.get("span_name") or props.get("$ai_span_name"))

        metric_sources = (
            ("input_tokens", "input_tokens", "$ai_input_tokens"),
            ("output_tokens", "output_tokens", "$ai_output_tokens"),
            ("total_tokens", "total_tokens", "$ai_total_tokens"),
            ("cost_usd", "total_cost_usd", "$ai_total_cost_usd"),
            ("latency_s", "latency", "$ai_latency"),
        )
        metrics: dict[str, Any] = {}
        for key, col, prop in metric_sources:
            col_val = _parse_num(raw.get(col))
            prop_val = _parse_num(props.get(prop))
            if col_val is not None and col_val > 0:
                metrics[key] = col_val
            elif prop_val is not None and prop_val >= 0:
                metrics[key] = prop_val
        if "input_tokens" in metrics and "output_tokens" in metrics:
            derived = metrics["input_tokens"] + metrics["output_tokens"]
            if "total_tokens" not in metrics or (derived > 0 and metrics["total_tokens"] <= 0):
                metrics["total_tokens"] = derived

        rec: dict[str, Any] = {
            "id": trace_id,
            "session_id": session_id,
            "messages": messages,
            "metadata": meta,
            "scores": {},
            "metrics": metrics,
        }
        ts = iso_or_none(raw.get("timestamp"))
        if ts:
            rec["timestamp"] = ts
        return rec

    def _survey_to_scores(self, raw: Mapping[str, Any]) -> tuple[str, dict[str, float]] | None:
        props = _extract_props(raw)
        tid = props.get("$ai_trace_id")
        if not tid:
            return None
        responses: dict[str, float] = {}
        for k, v in props.items():
            ks = str(k)
            if ks.startswith("$survey_response"):
                num = _parse_num(v)
                if num is not None:
                    responses[ks.removeprefix("$survey_response").lstrip("_")] = num
        if not responses:
            return None
        thumbs_q = _thumbs_question_id(props, responses)
        scores: dict[str, float] = {}
        for qid, num in responses.items():
            if qid == thumbs_q and num in _THUMBS:
                scores["thumbs"] = _THUMBS[int(num)]
            else:
                scores[qid or str(props.get("$survey_id") or "survey")] = num
        return str(tid), scores

    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        client = self._client()
        project = self._require_project()
        notes: list[str] = []
        page_size = min(1000, max(100, limit * 3)) if limit is not None else 1000
        max_rows = limit * 4 if limit is not None else None

        ai_rows = self._query_table_paginated(
            client,
            project,
            table="posthog.ai_events",
            select_columns=_AI_EVENTS_COLUMNS,
            where_parts=["event = '$ai_generation'", *self._where_clauses(filters, "posthog.ai_events")],
            time_field="timestamp",
            filters=filters,
            page_size=page_size,
            max_rows=max_rows,
            allow_400_missing=True,
        )

        combined: list[dict[str, Any]] = []
        if ai_rows is None:
            notes.append("PostHog host does not expose posthog.ai_events; reading $ai_generation rows from events.")
            fallback_rows = self._query_table_paginated(
                client,
                project,
                table="events",
                select_columns=_EVENTS_COLUMNS,
                where_parts=["event = '$ai_generation'", *self._where_clauses(filters, "events")],
                time_field="timestamp",
                filters=filters,
                page_size=page_size,
                max_rows=max_rows,
            )
            combined.extend(fallback_rows or [])
        else:
            combined.extend(ai_rows)
            events_extra = self._query_table_paginated(
                client,
                project,
                table="events",
                select_columns=_EVENTS_COLUMNS,
                where_parts=["event = '$ai_generation'", _EVENTS_HAS_CONTENT, *self._where_clauses(filters, "events")],
                time_field="timestamp",
                filters=filters,
                page_size=page_size,
                max_rows=max_rows,
                allow_400_missing=True,
            )
            if events_extra:
                combined.extend(events_extra)

        # Deduplicate per trace_id keeping latest generation with usable messages
        best_by_trace: dict[str, tuple[str, int, dict[str, Any]]] = {}
        trace_order: list[str] = []
        for idx, raw in enumerate(combined):
            rec = self._to_record(raw, project)
            tid = rec["id"]
            if not tid:
                continue
            if tid not in best_by_trace:
                trace_order.append(tid)
            ts = rec.get("timestamp") or ""
            has_msgs = 1 if rec.get("messages") else 0
            existing = best_by_trace.get(tid)
            if existing is None:
                best_by_trace[tid] = (ts, has_msgs, rec)
            else:
                prev_ts, prev_has, _ = existing
                if (has_msgs, ts, idx) > (prev_has, prev_ts, -1):
                    best_by_trace[tid] = (ts, has_msgs, rec)

        # Fetch survey sent feedback events
        surveys = self._query_table_paginated(
            client,
            project,
            table="events",
            select_columns=_EVENTS_COLUMNS,
            where_parts=["event = 'survey sent'", "properties.$ai_trace_id IS NOT NULL"],
            time_field="created_at",
            filters=filters,
            page_size=page_size,
            max_rows=max_rows,
            allow_400_missing=True,
        )
        scores_by_trace: dict[str, dict[str, float]] = {}
        for sraw in surveys or ():
            parsed = self._survey_to_scores(sraw)
            if parsed is not None:
                tid, sc = parsed
                scores_by_trace.setdefault(tid, {}).update(sc)

        records: list[dict[str, Any]] = []
        filtered_out = 0
        for tid in trace_order:
            _, _, rec = best_by_trace[tid]
            if tid in scores_by_trace:
                rec["scores"].update(scores_by_trace[tid])
            if not filters.matches_all(rec):
                filtered_out += 1
                continue
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break

        return ConnectorResult(
            source=f"posthog:{client.safe_base_url}",
            records=records,
            total_fetched=len(trace_order),
            filtered_out=filtered_out,
            notes=notes,
        )
