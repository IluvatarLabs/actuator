"""Langfuse trace connector (v2 observations + v3 scores, HTTP Basic auth, cursor pagination).

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from typing import Any

from actuator.data.connectors.base import (
    ConnectorResult,
    TraceConnector,
    coerce_messages,
    coerce_scores,
    maybe_json,
    score_number,
)
from actuator.data.connectors.filters import TraceFilters, iso_or_none, iso_utc
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.rows import DataRefusal

__all__ = ["LangfuseConnector"]

_OBSERVATION_FIELDS = "core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context"
_SCORE_FIELDS = "details,subject,annotation"
_OPTION_COLUMNS = {"name": "traceName", "user_id": "userId", "session_id": "sessionId"}
_FILE_ALIASES = {
    "traceId": "trace_id",
    "startTime": "start_time",
    "endTime": "end_time",
    "parentObservationId": "parent_observation_id",
    "isRootObservation": "is_root_observation",
    "userId": "user_id",
    "sessionId": "session_id",
    "traceName": "trace_name",
    "model": "provided_model_name",
    "usageDetails": "usage_details",
    "costDetails": "cost_details",
    "totalCost": "total_cost",
    "dataType": "data_type",
    "createdAt": "created_at",
    "updatedAt": "updated_at",
}


def _field(raw: Mapping[str, Any], name: str) -> Any:
    if name in raw:
        return raw[name]
    alias = _FILE_ALIASES.get(name)
    return raw.get(alias) if alias else None


def _as_dict(value: Any) -> dict[str, Any]:
    val = maybe_json(value)
    if isinstance(val, Mapping):
        return dict(val)
    if isinstance(val, list):
        return {
            str(entry[0]): entry[1]
            for entry in val
            if isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[0], str)
        }
    return {}


def _nonneg_float(*values: Any) -> float | None:
    for val in values:
        if val is None or isinstance(val, bool):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(num) and num >= 0:
            return num
    return None


def _usage_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    usage = _as_dict(_field(raw, "usageDetails"))
    cost = _as_dict(_field(raw, "costDetails"))
    in_tok = _nonneg_float(raw.get("inputUsage"), usage.get("input"))
    out_tok = _nonneg_float(raw.get("outputUsage"), usage.get("output"))
    tot_tok = _nonneg_float(raw.get("totalUsage"), usage.get("total"))
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok
    tot_cost = _nonneg_float(_field(raw, "totalCost"), cost.get("total"))
    if tot_cost is None:
        in_cost = _nonneg_float(raw.get("inputCost"), cost.get("input"))
        out_cost = _nonneg_float(raw.get("outputCost"), cost.get("output"))
        if in_cost is not None and out_cost is not None:
            tot_cost = in_cost + out_cost
    out: dict[str, float] = {}
    if in_tok is not None:
        out["input_tokens"] = in_tok
    if out_tok is not None:
        out["output_tokens"] = out_tok
    if tot_tok is not None:
        out["total_tokens"] = tot_tok
    if tot_cost is not None:
        out["cost_usd"] = tot_cost
    return out


def _is_root_obs(raw: Mapping[str, Any]) -> bool:
    marker = _field(raw, "isRootObservation")
    if marker is not None:
        return bool(marker)
    return not _field(raw, "parentObservationId")


def _is_generation_obs(raw: Mapping[str, Any]) -> bool:
    kind = str(raw.get("type") or "").upper()
    return kind == "GENERATION" or (not kind and bool(_field(raw, "model") and _usage_metrics(raw)))


def _score_trace_id(raw: Mapping[str, Any]) -> str | None:
    subject = raw.get("subject")
    if isinstance(subject, Mapping):
        kind = subject.get("kind")
        if kind == "trace" and subject.get("id"):
            return str(subject["id"])
        if kind == "observation" and subject.get("traceId"):
            return str(subject["traceId"])
        return None
    tid = _field(raw, "traceId")
    return str(tid) if tid else None


def _build_filter_json(filters: TraceFilters) -> str | None:
    conditions: list[dict[str, Any]] = []
    if filters.get("tags"):
        conditions.append(
            {
                "type": "arrayOptions",
                "column": "tags",
                "operator": "all of",
                "value": list(filters.get("tags")),
            }
        )
    for key, column in _OPTION_COLUMNS.items():
        if filters.get(key):
            conditions.append(
                {
                    "type": "stringOptions",
                    "column": column,
                    "operator": "any of",
                    "value": list(filters.get(key)),
                }
            )
    return json.dumps(conditions) if conditions else None


class LangfuseConnector(TraceConnector):
    """Langfuse v2 observations + v3 scores connector."""

    name = "langfuse"
    default_host = "https://cloud.langfuse.com"
    _max_pages: int = 200

    def _auth_header(self) -> dict[str, str]:
        public_key = self.credentials.get("public_key") or ""
        secret_key = self.credentials.get("secret_key") or ""
        if not (public_key and secret_key):
            combined = self.credentials.get("secret") or self.credentials.get("api_key") or ""
            if ":" in combined:
                public_key, _, secret_key = combined.partition(":")
        if not (public_key and secret_key):
            raise DataRefusal(
                "Langfuse requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
                "(or public_key + secret_key in ACTUATOR_CREDENTIAL_FILE).",
                code="refused",
            )
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
        return {"Authorization": f"Basic {token}"}

    def _client(self) -> PinnedHTTPClient:
        return PinnedHTTPClient(
            self.host or self.default_host or "https://cloud.langfuse.com",
            headers=self._auth_header(),
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=True,
        )

    def _to_trace_record(self, root: Mapping[str, Any], children: list[Mapping[str, Any]]) -> dict[str, Any]:
        messages = coerce_messages(_field(root, "input"), default_role="user")
        messages += coerce_messages(_field(root, "output"), default_role="assistant")
        meta_raw = _as_dict(root.get("metadata"))
        trace_id = str(_field(root, "traceId") or root.get("id") or "")
        session_id = str(_field(root, "sessionId") or trace_id)
        timestamp = iso_or_none(_field(root, "startTime") or root.get("timestamp"))
        model = meta_raw.get("model") or _field(root, "model")

        all_obs = [root, *children]
        generations = [obs for obs in all_obs if _is_generation_obs(obs)]
        metrics: dict[str, Any] = {}
        if generations:
            if not model:
                for g in generations:
                    if gm := _field(g, "model"):
                        model = gm
                        break
            if not messages:
                for g in generations:
                    cand_msgs = coerce_messages(_field(g, "input"), default_role="user")
                    cand_msgs += coerce_messages(_field(g, "output"), default_role="assistant")
                    if cand_msgs:
                        messages = cand_msgs
                        break
            primary = root if root in generations else (generations[0] if len(generations) == 1 else None)
            if primary is not None:
                metrics.update(_usage_metrics(primary))
            reported = [_usage_metrics(g) for g in generations]
            for k in ("input_tokens", "output_tokens", "total_tokens", "cost_usd"):
                vals = [r[k] for r in reported if k in r]
                if vals:
                    metrics[f"trace_{k}"] = math.fsum(vals)
                    metrics.setdefault(k, math.fsum(vals))
        else:
            metrics.update(_usage_metrics(root))

        meta: dict[str, Any] = {
            **meta_raw,
            "session_id": session_id,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": "langfuse",
            "project": str(_field(root, "projectId") or self.project or "") or None,
        }
        if root.get("tags"):
            meta["tags"] = list(root["tags"]) if isinstance(root["tags"], list) else [str(root["tags"])]
        if root.get("environment"):
            meta["environment"] = str(root["environment"])
        if root.get("version"):
            meta["version"] = str(root["version"])
        if root.get("release"):
            meta["release"] = str(root["release"])
        if _field(root, "userId"):
            meta["user_id"] = str(_field(root, "userId"))
        if _field(root, "traceName") or root.get("name"):
            meta["name"] = str(_field(root, "traceName") or root.get("name"))

        rec: dict[str, Any] = {
            "id": trace_id,
            "session_id": session_id,
            "messages": messages,
            "metadata": meta,
            "scores": coerce_scores(root.get("scores")),
            "metrics": metrics,
        }
        if timestamp:
            rec["timestamp"] = timestamp
        return rec

    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        client = self._client()
        filter_json = _build_filter_json(filters)
        env_values = list(filters.get("environment")) or None
        from_time = iso_utc(filters.start) if filters.start is not None else None
        to_time = iso_utc(filters.end) if filters.end is not None else None
        expand_meta = ",".join(k for k in filters.metadata if "," not in k) or None

        observations_by_trace: dict[str, list[dict[str, Any]]] = {}
        trace_order: list[str] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        notes: list[str] = []
        truncated = False
        max_pages = self._max_pages
        page_size = min(1000, max(100, limit * 4)) if limit is not None else 1000

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "fields": _OBSERVATION_FIELDS,
                "limit": page_size,
                "fromStartTime": from_time,
                "toStartTime": to_time,
                "environment": env_values,
                "expandMetadata": expand_meta,
                "filter": filter_json,
                "cursor": cursor,
            }
            body = client.get("/api/public/v2/observations", params=params).json()
            if not isinstance(body, Mapping) or not isinstance(body.get("data"), list):
                raise DataRefusal("Langfuse /api/public/v2/observations response is missing 'data' list.")
            items = [item for item in body["data"] if isinstance(item, Mapping)]
            for obs in items:
                tid = str(_field(obs, "traceId") or obs.get("id") or "")
                if not tid:
                    continue
                if tid not in observations_by_trace:
                    observations_by_trace[tid] = []
                    trace_order.append(tid)
                observations_by_trace[tid].append(dict(obs))
            meta = body.get("meta") if isinstance(body.get("meta"), Mapping) else {}
            next_cursor = meta.get("cursor")
            if not next_cursor or not items or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
            if limit is not None and len(trace_order) >= limit * 3:
                break
        else:
            truncated = True
            notes.append(
                f"Langfuse observations pagination reached the {max_pages}-page cap; "
                "results were truncated (narrow the date window or filters to pull all traces)."
            )

        # Fetch v3 scores and attach by trace_id
        scores_by_trace: dict[str, dict[str, float]] = {}
        expected_by_trace: dict[str, Any] = {}
        score_cursor: str | None = None
        seen_score_cursors: set[str] = set()
        for _ in range(max_pages):
            score_params: dict[str, Any] = {
                "fields": _SCORE_FIELDS,
                "limit": 100,
                "fromTimestamp": from_time,
                "toTimestamp": to_time,
                "cursor": score_cursor,
            }
            score_resp = client.get("/api/public/v3/scores", params=score_params, raise_for_status=False)
            if score_resp.status == 404:
                break
            if not (200 <= score_resp.status < 300):
                raise DataRefusal(f"{score_resp.safe_url}: HTTP {score_resp.status} {score_resp.reason}")
            sbody = score_resp.json()
            if not isinstance(sbody, Mapping) or not isinstance(sbody.get("data"), list):
                break
            sitems = [item for item in sbody["data"] if isinstance(item, Mapping)]
            for sitem in sitems:
                tid = _score_trace_id(sitem)
                if not tid:
                    continue
                dtype = str(_field(sitem, "dataType") or "NUMERIC").upper()
                if dtype == "CORRECTION":
                    val = sitem.get("string_value") if "string_value" in sitem else sitem.get("value")
                    if val is not None and val != "":
                        expected_by_trace[tid] = val
                    continue
                if dtype in ("NUMERIC", "BOOLEAN"):
                    num = score_number(sitem.get("value"))
                    sname = sitem.get("name")
                    if num is not None and sname:
                        scores_by_trace.setdefault(tid, {})[str(sname)] = num
            smeta = sbody.get("meta") if isinstance(sbody.get("meta"), Mapping) else {}
            next_sc = smeta.get("cursor")
            if not next_sc or not sitems or str(next_sc) in seen_score_cursors:
                break
            seen_score_cursors.add(str(next_sc))
            score_cursor = str(next_sc)
        else:
            truncated = True
            notes.append(
                f"Langfuse v3 scores pagination reached the {max_pages}-page cap; "
                "some scores may be truncated."
            )

        records: list[dict[str, Any]] = []
        filtered_out = 0
        for tid in trace_order:
            obs_list = observations_by_trace[tid]
            roots = [o for o in obs_list if _is_root_obs(o)]
            root = roots[0] if roots else obs_list[0]
            children = [o for o in obs_list if o is not root]
            rec = self._to_trace_record(root, children)
            if tid in scores_by_trace:
                rec["scores"].update(scores_by_trace[tid])
            if tid in expected_by_trace:
                rec["expected_output"] = expected_by_trace[tid]
            if not filters.matches_all(rec):
                filtered_out += 1
                continue
            records.append(rec)
            if limit is not None and len(records) >= limit:
                break

        return ConnectorResult(
            source=f"langfuse:{client.safe_base_url}",
            records=records,
            total_fetched=len(trace_order),
            filtered_out=filtered_out,
            notes=notes,
            truncated=truncated,
        )
