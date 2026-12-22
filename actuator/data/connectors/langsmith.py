"""LangSmith trace connector (POST /api/v2/runs/query + GET /api/v1/feedback)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from actuator.data.connectors.base import (
    UUID_RE,
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    coerce_scores,
    nonneg_float,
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
_METRIC_FIELDS = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "total_tokens",
    "cost_usd": "total_cost",
}


def _output_messages(outputs: Any) -> list[dict[str, Any]]:
    if isinstance(outputs, Mapping) and len(outputs) == 1:
        key, value = next(iter(outputs.items()))
        if isinstance(value, str) and key not in ("role", "content"):
            outputs = value
    return coerce_messages(outputs, default_role="assistant")


def _extract_correction(correction: Any) -> Any:
    if correction is None or correction == {}:
        return None
    if isinstance(correction, Mapping) and "outputs" in correction:
        correction = correction["outputs"]
    turns = _output_messages(correction)
    if (
        len(turns) == 1
        and isinstance(turns[0].get("content"), str)
        and set(turns[0]) == {"role", "content"}
    ):
        return turns[0]["content"]
    return turns or None


def _build_filter_expr(filters: TraceFilters) -> str | None:
    terms = [f"has(tags, {json.dumps(tag)})" for tag in filters.get("tags")]
    if filters.get("name"):
        terms.append(f"in(name, {json.dumps(list(filters.get('name')))})")
    raw_expr = filters.raw.get("filter")
    if isinstance(raw_expr, str) and raw_expr.strip():
        terms.append(raw_expr.strip())
    return None if not terms else (terms[0] if len(terms) == 1 else f"and({', '.join(terms)})")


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
        return self._make_client(headers={"x-api-key": api_key})

    def _resolve_project_id(self, client: PinnedHTTPClient) -> str:
        project = self.project or "default"
        if UUID_RE.match(project):
            return project
        body = client.get("/api/v1/sessions", params={"name": project, "limit": 1}).json()
        if (
            not isinstance(body, list)
            or not body
            or not isinstance(body[0], Mapping)
            or not body[0].get("id")
        ):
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
                messages += coerce_messages(
                    first.get("message") or first.get("text"), default_role="assistant"
                )
        else:
            messages += _output_messages(outputs)

        extra = raw.get("extra") if isinstance(raw.get("extra"), Mapping) else {}
        meta_raw = (
            dict(raw["metadata"])
            if isinstance(raw.get("metadata"), Mapping)
            else (dict(extra["metadata"]) if isinstance(extra.get("metadata"), Mapping) else {})
        )
        run_id = str(raw.get("id") or "")
        thread = str(
            raw.get("thread_id")
            or meta_raw.get("thread_id")
            or meta_raw.get("session_id")
            or meta_raw.get("conversation_id")
            or run_id
        )
        model = meta_raw.get("model") or meta_raw.get("ls_model_name")
        meta: dict[str, Any] = {
            **meta_raw,
            "session_id": thread,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": str(meta_raw.get("ls_provider") or "langsmith"),
            "project": self.project or project_id,
        }
        if raw.get("tags"):
            meta["tags"] = (
                list(raw["tags"]) if isinstance(raw["tags"], list) else [str(raw["tags"])]
            )
        if raw.get("name"):
            meta["name"] = str(raw["name"])

        prefix = "" if raw.get("run_type") == "llm" else "trace_"
        metrics = {
            f"{prefix}{k}": val
            for k, src in _METRIC_FIELDS.items()
            if (val := nonneg_float(raw.get(src))) is not None
        }
        rec: dict[str, Any] = {
            "id": run_id,
            "session_id": thread,
            "messages": messages,
            "metadata": meta,
            "scores": coerce_scores(raw.get("feedback_stats")),
            "metrics": metrics,
        }
        ts = iso_or_none(raw.get("start_time"))
        if ts:
            rec["timestamp"] = ts
        return rec

    def _fetch_feedback(
        self, client: PinnedHTTPClient, project_id: str, min_start: str | None, notes: list[str]
    ) -> tuple[dict[str, dict[str, float]], dict[str, Any], bool]:
        scores_by_run: dict[str, dict[str, float]] = {}
        corrections_by_run: dict[str, Any] = {}
        offset = 0
        for _ in range(self._max_pages):
            params: dict[str, Any] = {
                "session": project_id,
                "limit": _FEEDBACK_LIMIT,
                "offset": offset,
            }
            if min_start:
                params["min_created_at"] = min_start
            resp = client.get("/api/v1/feedback", params=params, raise_for_status=False)
            if resp.status == 404:
                return scores_by_run, corrections_by_run, False
            if not (200 <= resp.status < 300):
                raise DataRefusal(f"{resp.safe_url}: HTTP {resp.status} {resp.reason}")
            fb_list = resp.json()
            if not isinstance(fb_list, list) or not fb_list:
                return scores_by_run, corrections_by_run, False
            for item in fb_list:
                if not isinstance(item, Mapping):
                    continue
                tid = str(item.get("trace_id") or item.get("run_id") or "")
                if not (tid):
                    continue
                key = item.get("key")
                if key:
                    val = score_number(item.get("score"))
                    if val is not None:
                        scores_by_run.setdefault(tid, {})[str(key)] = val
                corr = _extract_correction(item.get("correction"))
                if corr is not None:
                    corrections_by_run[tid] = corr
            if len(fb_list) < _FEEDBACK_LIMIT:
                return scores_by_run, corrections_by_run, False
            offset += len(fb_list)
        notes.append(
            (
                f"LangSmith feedback pagination reached the {self._max_pages}-page cap; some "
                "feedback entries may be truncated."
            )
        )
        return scores_by_run, corrections_by_run, True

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
            notes.append(
                f"Clamped LangSmith query start to {iso_utc(floor)} (400-day API maximum)."
            )
            min_start = iso_utc(floor)
        else:
            min_start = iso_utc(filters.start if filters.start is not None else floor)
        max_start = iso_utc(effective_end) if filters.end is not None else None
        filter_expr = _build_filter_expr(filters)

        raw_runs: list[dict[str, Any]] = []
        cursor: str | None = None
        seen: set[str] = set()
        truncated = False
        page_size = min(1000, max(100, limit * 3)) if limit is not None else 1000

        for _ in range(self._max_pages):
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
            next_c = body.get("next_cursor")
            if not next_c or not items or str(next_c) in seen:
                break
            seen.add(str(next_c))
            cursor = str(next_c)
            if limit is not None and len(raw_runs) >= limit * 3:
                break
        else:
            truncated = True
            notes.append(
                (
                    f"LangSmith runs pagination reached the {self._max_pages}-page cap; "
                    "results were truncated."
                )
            )

        scores_by_run, corr_by_run, fb_trunc = self._fetch_feedback(
            client, project_id, min_start if filters.start is not None else None, notes
        )
        truncated = truncated or fb_trunc

        mapped: list[dict[str, Any]] = []
        for raw in raw_runs:
            rec = self._to_record(raw, project_id)
            for lid in (rec["id"], str(raw.get("trace_id") or rec["id"])):
                if lid in scores_by_run:
                    rec["scores"].update(scores_by_run[lid])
                if lid in corr_by_run:
                    rec["expected_output"] = corr_by_run[lid]
            mapped.append(rec)

        records, filtered_out = self._filter_records(mapped, filters, limit)
        return ConnectorResult(
            source=f"langsmith:{client.safe_base_url}",
            records=records,
            total_fetched=len(raw_runs),
            filtered_out=filtered_out,
            notes=notes,
            truncated=truncated,
        )
