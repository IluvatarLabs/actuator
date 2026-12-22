"""Langfuse trace connector (v2 observations + v3 scores, HTTP Basic auth, cursor pagination)."""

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
    nonneg_float,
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
    return raw[name] if name in raw else raw.get(_FILE_ALIASES.get(name, ""))


def _as_dict(value: Any) -> dict[str, Any]:
    val = maybe_json(value)
    if isinstance(val, Mapping):
        return dict(val)
    if isinstance(val, list):
        return {
            str(e[0]): e[1]
            for e in val
            if isinstance(e, (list, tuple)) and len(e) == 2 and isinstance(e[0], str)
        }
    return {}


def _usage_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    usage = _as_dict(_field(raw, "usageDetails"))
    cost = _as_dict(_field(raw, "costDetails"))
    in_tok = nonneg_float(raw.get("inputUsage"), usage.get("input"))
    out_tok = nonneg_float(raw.get("outputUsage"), usage.get("output"))
    tot_tok = nonneg_float(raw.get("totalUsage"), usage.get("total"))
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok
    tot_cost = nonneg_float(_field(raw, "totalCost"), cost.get("total"))
    if tot_cost is None:
        ic = nonneg_float(raw.get("inputCost"), cost.get("input"))
        oc = nonneg_float(raw.get("outputCost"), cost.get("output"))
        if ic is not None and oc is not None:
            tot_cost = ic + oc
    return {
        k: v
        for k, v in (
            ("input_tokens", in_tok),
            ("output_tokens", out_tok),
            ("total_tokens", tot_tok),
            ("cost_usd", tot_cost),
        )
        if v is not None
    }


def _is_root_obs(raw: Mapping[str, Any]) -> bool:
    marker = _field(raw, "isRootObservation")
    return bool(marker) if marker is not None else not _field(raw, "parentObservationId")


def _is_generation_obs(raw: Mapping[str, Any]) -> bool:
    kind = str(raw.get("type") or "").upper()
    return kind == "GENERATION" or (not kind and bool(_field(raw, "model") and _usage_metrics(raw)))


def _score_trace_id(raw: Mapping[str, Any]) -> str | None:
    subject = raw.get("subject")
    if isinstance(subject, Mapping):
        if subject.get("kind") == "trace" and subject.get("id"):
            return str(subject["id"])
        if subject.get("kind") == "observation" and subject.get("traceId"):
            return str(subject["traceId"])
        return None
    return str(tid) if (tid := _field(raw, "traceId")) else None


def _build_filter_json(filters: TraceFilters) -> str | None:
    conds: list[dict[str, Any]] = []
    if filters.get("tags"):
        conds.append(
            {
                "type": "arrayOptions",
                "column": "tags",
                "operator": "all of",
                "value": list(filters.get("tags")),
            }
        )
    for key, col in _OPTION_COLUMNS.items():
        if filters.get(key):
            conds.append(
                {
                    "type": "stringOptions",
                    "column": col,
                    "operator": "any of",
                    "value": list(filters.get(key)),
                }
            )
    return json.dumps(conds) if conds else None


class LangfuseConnector(TraceConnector):
    """Langfuse v2 observations + v3 scores connector."""

    name = "langfuse"
    default_host = "https://cloud.langfuse.com"
    _max_pages: int = 200

    def _client(self) -> PinnedHTTPClient:
        pub = self.credentials.get("public_key") or ""
        sec = self.credentials.get("secret_key") or ""
        if not (pub and sec):
            combined = self.credentials.get("secret") or self.credentials.get("api_key") or ""
            if ":" in combined:
                pub, _, sec = combined.partition(":")
        if not (pub and sec):
            raise DataRefusal(
                "Langfuse requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
                "(or public_key + secret_key in ACTUATOR_CREDENTIAL_FILE).",
                code="refused",
            )
        token = base64.b64encode(f"{pub}:{sec}".encode()).decode("ascii")
        return self._make_client(headers={"Authorization": f"Basic {token}"})

    def _to_trace_record(
        self, root: Mapping[str, Any], children: list[Mapping[str, Any]]
    ) -> dict[str, Any]:
        messages = coerce_messages(_field(root, "input"), default_role="user")
        messages += coerce_messages(_field(root, "output"), default_role="assistant")
        meta_raw = _as_dict(root.get("metadata"))
        trace_id = str(_field(root, "traceId") or root.get("id") or "")
        session_id = str(_field(root, "sessionId") or trace_id)
        model = meta_raw.get("model") or _field(root, "model")

        generations = [obs for obs in (root, *children) if _is_generation_obs(obs)]
        metrics: dict[str, Any] = {}
        if generations:
            if not model:
                model = next((gm for g in generations if (gm := _field(g, "model"))), None)
            if not messages:
                for g in generations:
                    cand = coerce_messages(
                        _field(g, "input"), default_role="user"
                    ) + coerce_messages(_field(g, "output"), default_role="assistant")
                    if cand:
                        messages = cand
                        break
            primary = (
                root if root in generations else (generations[0] if len(generations) == 1 else None)
            )
            if primary is not None:
                metrics.update(_usage_metrics(primary))
            reported = [_usage_metrics(g) for g in generations]
            for k in ("input_tokens", "output_tokens", "total_tokens", "cost_usd"):
                vals = [r[k] for r in reported if k in r]
                if vals:
                    total = math.fsum(vals)
                    metrics[f"trace_{k}"] = total
                    metrics.setdefault(k, total)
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
            meta["tags"] = (
                list(root["tags"]) if isinstance(root["tags"], list) else [str(root["tags"])]
            )
        for k in ("environment", "version", "release"):
            if root.get(k):
                meta[k] = str(root[k])
        uid = _field(root, "userId")
        if uid:
            meta["user_id"] = str(uid)
        tname = _field(root, "traceName") or root.get("name")
        if tname:
            meta["name"] = str(tname)

        rec: dict[str, Any] = {
            "id": trace_id,
            "session_id": session_id,
            "messages": messages,
            "metadata": meta,
            "scores": coerce_scores(root.get("scores")),
            "metrics": metrics,
        }
        ts = iso_or_none(_field(root, "startTime") or root.get("timestamp"))
        if ts:
            rec["timestamp"] = ts
        return rec

    def _fetch_scores(
        self, client: PinnedHTTPClient, from_time: str | None, to_time: str | None, notes: list[str]
    ) -> tuple[dict[str, dict[str, float]], dict[str, Any], bool]:
        scores_by_trace: dict[str, dict[str, float]] = {}
        expected_by_trace: dict[str, Any] = {}
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(self._max_pages):
            resp = client.get(
                "/api/public/v3/scores",
                params={
                    "fields": _SCORE_FIELDS,
                    "limit": 100,
                    "fromTimestamp": from_time,
                    "toTimestamp": to_time,
                    "cursor": cursor,
                },
                raise_for_status=False,
            )
            if resp.status == 404:
                return scores_by_trace, expected_by_trace, False
            if not (200 <= resp.status < 300):
                raise DataRefusal(f"{resp.safe_url}: HTTP {resp.status} {resp.reason}")
            sbody = resp.json()
            if not isinstance(sbody, Mapping) or not isinstance(sbody.get("data"), list):
                return scores_by_trace, expected_by_trace, False
            items = [it for it in sbody["data"] if isinstance(it, Mapping)]
            for sitem in items:
                tid = _score_trace_id(sitem)
                if not tid:
                    continue
                dtype = str(_field(sitem, "dataType") or "NUMERIC").upper()
                if dtype == "CORRECTION":
                    val = (
                        sitem.get("string_value") if "string_value" in sitem else sitem.get("value")
                    )
                    if val not in (None, ""):
                        expected_by_trace[tid] = val
                elif dtype in ("NUMERIC", "BOOLEAN"):
                    num = score_number(sitem.get("value"))
                    if num is not None:
                        sname = sitem.get("name")
                        if sname:
                            scores_by_trace.setdefault(tid, {})[str(sname)] = num
            next_sc = (
                (sbody.get("meta") or {}).get("cursor")
                if isinstance(sbody.get("meta"), Mapping)
                else None
            )
            if not next_sc or not items or str(next_sc) in seen:
                return scores_by_trace, expected_by_trace, False
            seen.add(str(next_sc))
            cursor = str(next_sc)
        notes.append(
            (
                f"Langfuse v3 scores pagination reached the {self._max_pages}-page cap; some "
                "scores may be truncated."
            )
        )
        return scores_by_trace, expected_by_trace, True

    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        client = self._client()
        from_time = iso_utc(filters.start) if filters.start is not None else None
        to_time = iso_utc(filters.end) if filters.end is not None else None
        obs_by_trace: dict[str, list[dict[str, Any]]] = {}
        trace_order: list[str] = []
        cursor: str | None = None
        seen: set[str] = set()
        notes: list[str] = []
        truncated = False
        page_size = min(1000, max(100, limit * 4)) if limit is not None else 1000

        for _ in range(self._max_pages):
            params = {
                "fields": _OBSERVATION_FIELDS,
                "limit": page_size,
                "fromStartTime": from_time,
                "toStartTime": to_time,
                "environment": list(filters.get("environment")) or None,
                "expandMetadata": ",".join(k for k in filters.metadata if "," not in k) or None,
                "filter": _build_filter_json(filters),
                "cursor": cursor,
            }
            body = client.get("/api/public/v2/observations", params=params).json()
            if not isinstance(body, Mapping) or not isinstance(body.get("data"), list):
                raise DataRefusal(
                    "Langfuse /api/public/v2/observations response is missing 'data' list."
                )
            items = [item for item in body["data"] if isinstance(item, Mapping)]
            for obs in items:
                tid = str(_field(obs, "traceId") or obs.get("id") or "")
                if tid:
                    if tid not in obs_by_trace:
                        obs_by_trace[tid] = []
                        trace_order.append(tid)
                    obs_by_trace[tid].append(dict(obs))
            next_c = (
                (body.get("meta") or {}).get("cursor")
                if isinstance(body.get("meta"), Mapping)
                else None
            )
            if not next_c or not items or str(next_c) in seen:
                break
            seen.add(str(next_c))
            cursor = str(next_c)
            if limit is not None and len(trace_order) >= limit * 3:
                break
        else:
            truncated = True
            notes.append(
                (
                    f"Langfuse observations pagination reached the {self._max_pages}-page "
                    "cap; results were truncated."
                )
            )

        scores_by_trace, expected_by_trace, scores_trunc = self._fetch_scores(
            client, from_time, to_time, notes
        )
        truncated = truncated or scores_trunc

        def _iter_records() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for tid in trace_order:
                obs_list = obs_by_trace[tid]
                root = next((o for o in obs_list if _is_root_obs(o)), obs_list[0])
                rec = self._to_trace_record(root, [o for o in obs_list if o is not root])
                if tid in scores_by_trace:
                    rec["scores"].update(scores_by_trace[tid])
                if tid in expected_by_trace:
                    rec["expected_output"] = expected_by_trace[tid]
                out.append(rec)
            return out

        records, filtered_out = self._filter_records(_iter_records(), filters, limit)
        return ConnectorResult(
            source=f"langfuse:{client.safe_base_url}",
            records=records,
            total_fetched=len(trace_order),
            filtered_out=filtered_out,
            notes=notes,
            truncated=truncated,
        )
