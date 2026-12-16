"""Braintrust trace connector (POST /btql SQL + x-bt-cursor pagination, Bearer auth).

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from actuator.data.connectors.base import (
    UUID_RE,
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    coerce_scores,
)
from actuator.data.connectors.filters import TraceFilters, iso_or_none, iso_utc
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.rows import DataRefusal

__all__ = ["BraintrustConnector"]

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_METADATA_KEYS = ("model", "environment", "version", "release")


def _btql_quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "''") + "'"


def _btql_in(column: str, vals: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(_btql_quote(v) for v in vals)})"


class BraintrustConnector(TraceConnector):
    """Braintrust BTQL root-span trace connector."""

    name = "braintrust"
    default_host = "https://api.braintrust.dev"

    def _client(self) -> PinnedHTTPClient:
        api_key = self.credentials.get("api_key") or self.credentials.get("token") or ""
        if not api_key:
            raise DataRefusal(
                "Braintrust requires BRAINTRUST_API_KEY (or api_key in ACTUATOR_CREDENTIAL_FILE).",
                code="refused",
            )
        return PinnedHTTPClient(
            self.host or self.default_host or "https://api.braintrust.dev",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=True,
        )

    def _resolve_project_id(self, client: PinnedHTTPClient) -> str:
        if not self.project:
            raise DataRefusal("Braintrust requires a project name or UUID (--project / BRAINTRUST_PROJECT).")
        if UUID_RE.match(self.project):
            return self.project
        body = client.get("/v1/project", params={"project_name": self.project}).json()
        objects = body.get("objects") if isinstance(body, Mapping) else None
        if not isinstance(objects, list):
            raise DataRefusal("Braintrust /v1/project response is missing 'objects' list.")
        matches = [
            obj for obj in objects if isinstance(obj, Mapping) and obj.get("name") == self.project and obj.get("id")
        ]
        if not matches:
            raise DataRefusal(f"Braintrust has no project named {self.project!r}.")
        return str(matches[0]["id"])

    def _where_clauses(self, filters: TraceFilters) -> list[str]:
        clauses: list[str] = [_btql_in("tags", (tag,)) for tag in filters.get("tags")]
        if filters.get("name"):
            clauses.append(_btql_in("span_attributes.name", filters.get("name")))
        for key in _METADATA_KEYS:
            if filters.get(key):
                clauses.append(_btql_in(f"metadata.{key}", filters.get(key)))
        for k, v in filters.metadata.items():
            if _IDENTIFIER_RE.match(k):
                clauses.append(f"metadata.{k} = {_btql_quote(v)}")
        if filters.start is not None:
            clauses.append(f"created >= {_btql_quote(iso_utc(filters.start))}")
        if filters.end is not None:
            clauses.append(f"created < {_btql_quote(iso_utc(filters.end))}")
        return clauses

    def _to_record(self, raw: Mapping[str, Any], project_id: str) -> dict[str, Any]:
        messages = coerce_messages(raw.get("input"), default_role="user")
        messages += coerce_messages(raw.get("output"), default_role="assistant")
        meta_raw = dict(raw["metadata"]) if isinstance(raw.get("metadata"), Mapping) else {}
        attrs = dict(raw["span_attributes"]) if isinstance(raw.get("span_attributes"), Mapping) else {}
        span_id = str(raw.get("id") or "")
        session = str(
            meta_raw.get("session_id")
            or meta_raw.get("thread_id")
            or raw.get("root_span_id")
            or span_id
        )
        model = meta_raw.get("model")
        meta: dict[str, Any] = {
            **meta_raw,
            "session_id": session,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": "braintrust",
            "project": self.project or project_id,
        }
        if meta_raw.get("user_id") or meta_raw.get("user"):
            meta["user_id"] = str(meta_raw.get("user_id") or meta_raw.get("user"))
        if raw.get("tags"):
            meta["tags"] = list(raw["tags"]) if isinstance(raw["tags"], list) else [str(raw["tags"])]
        if attrs.get("name"):
            meta["name"] = str(attrs["name"])

        metrics_out: dict[str, Any] = {}
        raw_metrics = raw.get("metrics")
        if isinstance(raw_metrics, Mapping):
            prefix = "" if attrs.get("type") == "llm" else "trace_"
            mapping = {
                "input_tokens": "prompt_tokens",
                "output_tokens": "completion_tokens",
                "total_tokens": "tokens",
                "cost_usd": "estimated_cost",
            }
            for dst, src in mapping.items():
                val = raw_metrics.get(src)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) and val >= 0:
                    metrics_out[f"{prefix}{dst}"] = float(val)

        rec: dict[str, Any] = {
            "id": span_id,
            "session_id": session,
            "messages": messages,
            "metadata": meta,
            "scores": coerce_scores(raw.get("scores")),
            "metrics": metrics_out,
        }
        ts = iso_or_none(raw.get("created"))
        if ts:
            rec["timestamp"] = ts
        if raw.get("expected") is not None:
            rec["expected_output"] = raw["expected"]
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
        where_clauses = self._where_clauses(filters)
        page_size = min(1000, max(100, limit * 3)) if limit is not None else 1000

        raw_rows: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        for _ in range(200):
            sql = f"SELECT * FROM project_logs({_btql_quote(project_id)}, shape => 'spans') WHERE is_root"
            for cond in where_clauses:
                sql += f" AND {cond}"
            sql += f" ORDER BY _xact_id ASC LIMIT {page_size}"
            if cursor:
                sql += f" OFFSET {_btql_quote(cursor)}"
            resp = client.post("/btql", json_body={"query": sql, "fmt": "json"})
            body = resp.json()
            if not isinstance(body, Mapping) or not isinstance(body.get("data"), list):
                raise DataRefusal("Braintrust /btql response is missing 'data' list.")
            rows = [dict(r) for r in body["data"] if isinstance(r, Mapping)]
            raw_rows.extend(rows)
            next_cursor = resp.headers.get("x-bt-cursor") or resp.headers.get("x-amz-meta-bt_cursor")
            if not rows or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            if limit is not None and len(raw_rows) >= limit * 3:
                break

        records: list[dict[str, Any]] = []
        filtered_out = 0
        for row in raw_rows:
            rec = self._to_record(row, project_id)
            if not filters.matches_all(rec):
                filtered_out += 1
                continue
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break

        return ConnectorResult(
            source=f"braintrust:{client.safe_base_url}",
            records=records,
            total_fetched=len(raw_rows),
            filtered_out=filtered_out,
        )
