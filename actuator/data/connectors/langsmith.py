"""LangSmith trace connector (POST /api/v2/runs/query + GET /api/v1/feedback).

Uses ``x-api-key`` auth, ``thread_id`` as session key, and single-LLM (``run_type == "llm"``)
cost/token attribution (non-LLM root runs emit ``trace_*`` totals instead of unprefixed
``cost_usd``).

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from actuator.data.connectors.base import (
    UUID_RE,
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    coerce_scores,
    score_number,
)
from actuator.data.connectors.filters import TraceFilters, iso_or_none, iso_utc
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.rows import DataRefusal

__all__ = ["LangSmithConnector"]

_SELECTS = [
    "ID",
    "TRACE_ID",
    "THREAD_ID",
    "NAME",
    "RUN_TYPE",
    "STATUS",
    "ERROR",
    "START_TIME",
    "END_TIME",
    "INPUTS",
    "OUTPUTS",
    "METADATA",
    "EXTRA",
    "TAGS",
    "FEEDBACK_STATS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
    "TOTAL_TOKENS",
    "TOTAL_COST",
]
_MAX_LOOKBACK = timedelta(days=400)
_FEEDBACK_LIMIT = 100


def _nonneg_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) and f >= 0 else None


def _output_messages(outputs: Any) -> list[dict[str, Any]]:
    if isinstance(outputs, Mapping) and len(outputs) == 1:
        (key, value) = next(iter(outputs.items()))
        if isinstance(value, str) and key not in ("role", "content"):
            outputs = value
    return coerce_messages(outputs, default_role="assistant")


def _extract_correction(correction: Any) -> Any:
    if correction is None or correction == {}:
        return None
    if isinstance(correction, Mapping) and "outputs" in correction:
        correction = correction["outputs"]
    turns = _output_messages(correction)
    if len(turns) == 1 and isinstance(turns[0].get("content"), str) and set(turns[0]) == {"role", "content"}:
        return turns[0]["content"]
    return turns or None


def _build_filter_expr(filters: TraceFilters) -> str | None:
    terms = [f"has(tags, {json.dumps(tag)})" for tag in filters.get("tags")]
    if filters.get("name"):
        terms.append(f"in(name, {json.dumps(list(filters.get('name')))})")
    raw_expr = filters.raw.get("filter")
    if isinstance(raw_expr, str) and raw_expr.strip():
        terms.append(raw_expr.strip())
    if not terms:
        return None
    return terms[0] if len(terms) == 1 else f"and({', '.join(terms)})"


class LangSmithConnector(TraceConnector):
    """LangSmith v2 runs/query + v1 feedback connector."""

    name = "langsmith"
    default_host = "https://api.smith.langchain.com"
    _max_pages: int = 200

    def _client(self) -> PinnedHTTPClient:
        api_key = self.credentials.get("api_key") or self.credentials.get("token") or ""
        if not api_key:
            raise DataRefusal(
                "LangSmith requires LANGSMITH_API_KEY (or api_key in ACTUATOR_CREDENTIAL_FILE).",
                code="refused",
            )
        return PinnedHTTPClient(
            self.host or self.default_host or "https://api.smith.langchain.com",
            headers={"x-api-key": api_key},
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=True,
        )

    def _resolve_project_id(self, client: PinnedHTTPClient) -> str:
        project = self.project or "default"
        if UUID_RE.match(project):
            return project
        body = client.get("/api/v1/sessions", params={"name": project, "limit": 1}).json()
        if not isinstance(body, list) or not body or not isinstance(body[0], Mapping) or not body[0].get("id"):
            raise DataRefusal(f"LangSmith has no tracing project named {project!r}.")
        return str(body[0]["id"])

    def _to_record(self, raw: Mapping[str, Any], project_id: str) -> dict[str, Any]:
        inputs = raw.get("inputs") or {}
        outputs = raw.get("outputs") or {}
        in_payload = inputs.get("messages", inputs) if isinstance(inputs, Mapping) else inputs
        messages = coerce_messages(in_payload, default_role="user")
        gens = outputs.get("generations") if isinstance(outputs, Mapping) else None
        if isinstance(gens, list) and gens:
            first = gens[0][0] if isinstance(gens[0], list) and gens[0] else gens[0]
            if isinstance(first, Mapping):
                messages += coerce_messages(first.get("message") or first.get("text"), default_role="assistant")
        else:
            messages += _output_messages(outputs)

        extra = raw.get("extra") if isinstance(raw.get("extra"), Mapping) else {}
        meta_raw = (
            dict(raw["metadata"])
            if isinstance(raw.get("metadata"), Mapping)
            else dict(extra["metadata"])
            if isinstance(extra.get("metadata"), Mapping)
            else {}
        )
        run_id = str(raw.get("id") or "")
        # In LangSmith, session_id is the project; conversation session is thread_id.
        thread = (
            raw.get("thread_id")
            or meta_raw.get("thread_id")
            or meta_raw.get("session_id")
            or meta_raw.get("conversation_id")
            or run_id
        )
        model = meta_raw.get("model") or meta_raw.get("ls_model_name")
        meta: dict[str, Any] = {
            **meta_raw,
            "session_id": str(thread),
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": str(meta_raw.get("ls_provider") or "langsmith"),
            "project": self.project or project_id,
        }
        if raw.get("tags"):
            meta["tags"] = list(raw["tags"]) if isinstance(raw["tags"], list) else [str(raw["tags"])]
        if raw.get("name"):
            meta["name"] = str(raw["name"])

        # Only run_type == "llm" gets unprefixed cost_usd / tokens; chain/agent runs get trace_*
        prefix = "" if raw.get("run_type") == "llm" else "trace_"
        metric_fields = {
            "input_tokens": "prompt_tokens",
            "output_tokens": "completion_tokens",
            "total_tokens": "total_tokens",
            "cost_usd": "total_cost",
        }
        metrics: dict[str, Any] = {}
        for key, src_field in metric_fields.items():
            val = _nonneg_float(raw.get(src_field))
            if val is not None:
                metrics[f"{prefix}{key}"] = val

        rec: dict[str, Any] = {
            "id": run_id,
            "session_id": str(thread),
            "messages": messages,
            "metadata": meta,
            "scores": coerce_scores(raw.get("feedback_stats")),
            "metrics": metrics,
        }
        ts = iso_or_none(raw.get("start_time"))
        if ts:
            rec["timestamp"] = ts
        return rec

    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        client = self._client()
        project_id = self._resolve_project_id(client)
        notes: list[str] = []

        now = datetime.now(UTC)
        effective_end = min(filters.end, now) if filters.end is not None else now
        floor = effective_end - _MAX_LOOKBACK
        if filters.start is not None and filters.start < floor:
            notes.append(f"Clamped LangSmith query start to {iso_utc(floor)} (400-day API maximum).")
            min_start = iso_utc(floor)
        elif filters.start is not None:
            min_start = iso_utc(filters.start)
        else:
            min_start = iso_utc(floor)
        max_start = iso_utc(effective_end) if filters.end is not None else None
        filter_expr = _build_filter_expr(filters)

        raw_runs: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        truncated = False
        max_pages = self._max_pages
        page_size = min(1000, max(100, limit * 3)) if limit is not None else 1000

        for _ in range(max_pages):
            payload: dict[str, Any] = {
                "project_ids": [project_id],
                "is_root": True,
                "min_start_time": min_start,
                "selects": _SELECTS,
                "page_size": page_size,
            }
            if max_start:
                payload["max_start_time"] = max_start
            if filter_expr:
                payload["filter"] = filter_expr
            if cursor:
                payload["cursor"] = cursor

            body = client.post("/api/v2/runs/query", json_body=payload).json()
            if not isinstance(body, Mapping) or not isinstance(body.get("items"), list):
                raise DataRefusal("LangSmith /api/v2/runs/query response is missing 'items' list.")
            items = [dict(it) for it in body["items"] if isinstance(it, Mapping)]
            raw_runs.extend(items)
            next_cursor = body.get("next_cursor")
            if not next_cursor or not items or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
            if limit is not None and len(raw_runs) >= limit * 3:
                break
        else:
            truncated = True
            notes.append(
                f"LangSmith runs pagination reached the {max_pages}-page cap; "
                "results were truncated (narrow the date window or filters to pull all runs)."
            )

        # Fetch feedback via GET /api/v1/feedback
        scores_by_run: dict[str, dict[str, float]] = {}
        corrections_by_run: dict[str, Any] = {}
        offset = 0
        for _ in range(max_pages):
            fb_params: dict[str, Any] = {
                "session": project_id,
                "limit": _FEEDBACK_LIMIT,
                "offset": offset,
            }
            if filters.start is not None:
                fb_params["min_created_at"] = min_start
            fb_resp = client.get("/api/v1/feedback", params=fb_params, raise_for_status=False)
            if fb_resp.status == 404:
                break
            if not (200 <= fb_resp.status < 300):
                raise DataRefusal(f"{fb_resp.safe_url}: HTTP {fb_resp.status} {fb_resp.reason}")
            fb_list = fb_resp.json()
            if not isinstance(fb_list, list) or not fb_list:
                break
            for item in fb_list:
                if not isinstance(item, Mapping):
                    continue
                tid = str(item.get("trace_id") or item.get("run_id") or "")
                if not tid:
                    continue
                key = item.get("key")
                val = score_number(item.get("score"))
                if key and val is not None:
                    scores_by_run.setdefault(tid, {})[str(key)] = val
                corr = _extract_correction(item.get("correction"))
                if corr is not None:
                    corrections_by_run[tid] = corr
            if len(fb_list) < _FEEDBACK_LIMIT:
                break
            offset += len(fb_list)
        else:
            truncated = True
            notes.append(
                f"LangSmith feedback pagination reached the {max_pages}-page cap; "
                "some feedback entries may be truncated."
            )

        records: list[dict[str, Any]] = []
        filtered_out = 0
        for raw in raw_runs:
            rec = self._to_record(raw, project_id)
            run_id = rec["id"]
            trace_id = str(raw.get("trace_id") or run_id)
            for lookup_id in (run_id, trace_id):
                if lookup_id in scores_by_run:
                    rec["scores"].update(scores_by_run[lookup_id])
                if lookup_id in corrections_by_run:
                    rec["expected_output"] = corrections_by_run[lookup_id]
            if not filters.matches_all(rec):
                filtered_out += 1
                continue
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break

        return ConnectorResult(
            source=f"langsmith:{client.safe_base_url}",
            records=records,
            total_fetched=len(raw_runs),
            filtered_out=filtered_out,
            notes=notes,
            truncated=truncated,
        )
