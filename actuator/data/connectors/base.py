"""Shared trace connector base class, message coercion, PII redaction, and canonical row shaping.

Pure Python standard library; zero PyTorch imports.
"""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from actuator.data.connectors.filters import TraceFilters
from actuator.data.connectors.http_pinned import PinnedHTTPClient
from actuator.data.quality import PII_CATEGORIES, strip_encrypted_reasoning_blocks
from actuator.data.rows import DataRefusal
from actuator.net.redact import mask_pii_and_secrets

__all__ = [
    "CANONICAL_SHAPES",
    "UUID_RE",
    "ConnectorResult",
    "TraceConnector",
    "coerce_messages",
    "coerce_scores",
    "maybe_json",
    "nonneg_float",
    "redact_and_strip_record",
    "score_number",
    "shape_records",
]

CANONICAL_SHAPES = ("sft", "decision", "router", "tasks")
UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)

_ROLE_MAP = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "model": "assistant",
    "gpt": "assistant",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}
_PROVIDER_PII_MAP = {
    "email": "email",
    "ssn": "ssn",
    "credit_card": "credit_card",
    "phone": "phone",
    "api_secret": "api_key",
    "api_key": "api_key",
    "private_key": "private_key",
    "bearer_token": "bearer_token",
}
_STRUCTURAL_SKIP_KEYS = frozenset({"role", "type", "provider"})


def maybe_json(value: Any) -> Any:
    """Decode a JSON string if it looks like a JSON object/array/string; otherwise return as-is."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped and stripped[0] in ("{", "[", '"'):
        try:
            return json.loads(stripped)
        except ValueError:
            return value
    return value


def nonneg_float(*values: Any) -> float | None:
    """Return the first finite non-negative float from ``values``, or ``None``."""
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


def score_number(value: Any) -> float | None:
    """Coerce a numeric or boolean score value to a finite float (or None)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "yes", "pass", "passed", "thumbs_up"):
            return 1.0
        if cleaned in ("false", "no", "fail", "failed", "thumbs_down"):
            return 0.0
        try:
            f = float(cleaned)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def coerce_scores(raw: Any) -> dict[str, float]:
    """Extract numeric-only scores dict from dicts, lists of score objects, or feedback_stats."""
    scores: dict[str, float] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(v, Mapping):
                val = score_number(
                    v.get("avg")
                    if "avg" in v
                    else v.get("value")
                    if "value" in v
                    else v.get("score")
                )
            else:
                val = score_number(v)
            if val is not None:
                scores[str(k)] = val
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name") or item.get("key")
            val = score_number(item.get("value") if "value" in item else item.get("score"))
            if name and val is not None:
                scores[str(name)] = val
    return scores


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for call in raw_calls:
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name") or "")
            args = fn.get("arguments", "{}")
        else:
            name = str(call.get("name") or "")
            args = call.get("arguments", call.get("args", call.get("input", "{}")))
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False, sort_keys=True)
        entry: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": args}}
        if call.get("id"):
            entry["id"] = str(call["id"])
        out.append(entry)
    return out


def _normalize_content_blocks(role: str, blocks: Sequence[Any]) -> list[dict[str, Any]]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    for block in blocks:
        if isinstance(block, str):
            if block.strip():
                text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype in ("text", "input_text", "output_text", ""):
            t = block.get("text") or block.get("content")
            if isinstance(t, str) and t.strip():
                text_parts.append(t)
        elif btype == "tool_use":
            args = block.get("input", {})
            args_str = (
                args
                if isinstance(args, str)
                else json.dumps(args, ensure_ascii=False, sort_keys=True)
            )
            call: dict[str, Any] = {
                "type": "function",
                "function": {"name": str(block.get("name") or ""), "arguments": args_str},
            }
            if block.get("id"):
                call["id"] = str(block["id"])
            tool_calls.append(call)
        elif btype == "tool_result":
            content = block.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(it.get("text", it)) if isinstance(it, Mapping) else str(it)
                    for it in content
                )
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            tmsg: dict[str, Any] = {"role": "tool", "content": content}
            if block.get("tool_use_id"):
                tmsg["tool_call_id"] = str(block["tool_use_id"])
            tool_results.append(tmsg)
    out: list[dict[str, Any]] = []
    if tool_results:
        out.extend(tool_results)
        if text_parts:
            out.append({"role": role, "content": "\n".join(text_parts)})
        return out
    msg: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
    if tool_calls and role == "assistant":
        msg["tool_calls"] = tool_calls
    if msg["content"].strip() or msg.get("tool_calls"):
        out.append(msg)
    return out


def _coerce_one_message(item: Any, *, default_role: str) -> list[dict[str, Any]]:
    if item is None:
        return []
    if isinstance(item, str):
        return [{"role": default_role, "content": item}] if item.strip() else []
    if not isinstance(item, Mapping):
        text = str(item).strip()
        return [{"role": default_role, "content": text}] if text else []
    if isinstance(item.get("message"), Mapping):
        return _coerce_one_message(item["message"], default_role=default_role)
    if isinstance(item.get("data"), Mapping) and isinstance(item.get("type"), str):
        role = _ROLE_MAP.get(item["type"].strip().lower(), default_role)
        inner = dict(item["data"])
        inner.setdefault("role", role)
        return _coerce_one_message(inner, default_role=role)

    raw_role = item.get("role") or item.get("from") or item.get("speaker")
    if not isinstance(raw_role, str) and isinstance(item.get("type"), str):
        candidate_type = item["type"].strip().lower()
        if candidate_type in _ROLE_MAP:
            raw_role = candidate_type
    role = (
        _ROLE_MAP.get(raw_role.strip().lower(), default_role)
        if isinstance(raw_role, str)
        else default_role
    )

    content = item.get("content")
    if content is None:
        for alt in ("text", "value", "output", "input", "prompt", "response"):
            if alt in item and item[alt] is not None:
                content = item[alt]
                break

    if isinstance(content, list):
        turns = _normalize_content_blocks(role, content)
        if (role == "assistant") and (item.get("tool_calls")):
            calls = _normalize_tool_calls(item["tool_calls"])
            if calls:
                if turns and turns[-1].get("role") == "assistant":
                    turns[-1]["tool_calls"] = calls
                else:
                    turns.append({"role": "assistant", "content": "", "tool_calls": calls})
        return turns

    text_content = (
        ""
        if content is None
        else (content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
    )
    msg: dict[str, Any] = {"role": role, "content": text_content}
    if (role == "assistant") and (item.get("tool_calls")):
        calls = _normalize_tool_calls(item["tool_calls"])
        if calls:
            msg["tool_calls"] = calls
    if role == "tool":
        if item.get("tool_call_id"):
            msg["tool_call_id"] = str(item["tool_call_id"])
        if item.get("name"):
            msg["name"] = str(item["name"])
    return [msg] if (msg["content"].strip() or msg.get("tool_calls")) else []


def coerce_messages(raw: Any, *, default_role: str = "user") -> list[dict[str, Any]]:
    """Coerce provider input/output structures into a clean list of ``{role, content, ...}`` dicts."""
    raw = maybe_json(raw)
    if raw is None or raw in ("", [], {}):
        return []
    if isinstance(raw, str):
        return [{"role": default_role, "content": raw}] if raw.strip() else []
    if isinstance(raw, Mapping):
        if isinstance(raw.get("messages"), list):
            return coerce_messages(raw["messages"], default_role=default_role)
        if isinstance(raw.get("choices"), list):
            return coerce_messages(raw["choices"], default_role="assistant")
        if any(k in raw for k in ("role", "content", "message", "text", "data")):
            return _coerce_one_message(raw, default_role=default_role)
        if len(raw) == 1:
            val = next(iter(raw.values()))
            if isinstance(val, (str, list)):
                return coerce_messages(val, default_role=default_role)
        return [{"role": default_role, "content": json.dumps(dict(raw), ensure_ascii=False)}]
    if isinstance(raw, Sequence):
        return [
            msg for entry in raw for msg in _coerce_one_message(entry, default_role=default_role)
        ]
    return [{"role": default_role, "content": str(raw)}]


def _redact_obj(value: Any, counts: dict[str, int]) -> Any:
    if isinstance(value, str):
        masked, found = mask_pii_and_secrets(value)
        for raw_key, n in found.items():
            canonical = _PROVIDER_PII_MAP.get(raw_key, raw_key)
            counts[canonical] = counts.get(canonical, 0) + n
        return masked
    if isinstance(value, Mapping):
        return {
            k: (v if k in _STRUCTURAL_SKIP_KEYS else _redact_obj(v, counts))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_obj(item, counts) for item in value]
    return value


def redact_and_strip_record(
    record: Mapping[str, Any],
    *,
    redact_pii: bool = True,
    strip_reasoning_blobs: bool = True,
) -> tuple[dict[str, Any], dict[str, int], int]:
    """Strip encrypted reasoning blocks and optionally redact PII/secrets on one record."""
    stripped = 0
    working = dict(record)
    if strip_reasoning_blobs:
        cleaned, stripped = strip_encrypted_reasoning_blocks(working)
        working = cleaned if isinstance(cleaned, dict) else dict(record)
    pii_counts: dict[str, int] = {}
    if redact_pii:
        working = _redact_obj(working, pii_counts)
    return working, pii_counts, stripped


def _clean_metrics(raw_metrics: Any) -> dict[str, Any]:
    if not isinstance(raw_metrics, Mapping):
        return {"cost_usd": None, "input_tokens": None, "output_tokens": None}
    cost = nonneg_float(raw_metrics.get("cost_usd"))
    in_tok = nonneg_float(raw_metrics.get("input_tokens"))
    out_tok = nonneg_float(raw_metrics.get("output_tokens"))
    metrics: dict[str, Any] = {
        "cost_usd": cost,
        "input_tokens": int(in_tok) if in_tok is not None else None,
        "output_tokens": int(out_tok) if out_tok is not None else None,
    }
    for extra_key in (
        "trace_cost_usd",
        "trace_input_tokens",
        "trace_output_tokens",
        "total_tokens",
        "latency_s",
    ):
        ev = raw_metrics.get(extra_key)
        if isinstance(ev, (int, float)) and not isinstance(ev, bool) and math.isfinite(float(ev)):
            metrics[extra_key] = ev
    return metrics


def _shape_decision_row(
    record: Mapping[str, Any],
    messages: list[dict[str, Any]],
    scores: dict[str, float],
    base_meta: dict[str, Any],
    meta_in: Mapping[str, Any],
) -> dict[str, Any] | None:
    state = record.get("state") if record.get("state") is not None else (messages or None)
    if state is None:
        return None
    raw_expected = record.get("expected_output")
    expected_output: dict[str, Any] = {}
    if isinstance(raw_expected, Mapping):
        for k, v in raw_expected.items():
            if (
                v is not None
                and isinstance(v, (bool, str, int, float))
                and not (isinstance(v, float) and not math.isfinite(v))
            ):
                expected_output[str(k)] = v
    elif isinstance(raw_expected, (bool, str, int, float)) and not (
        isinstance(raw_expected, float) and not math.isfinite(raw_expected)
    ):
        expected_output["answer"] = raw_expected
    if not expected_output and scores:
        expected_output = dict(scores)
    if not expected_output:
        return None
    row: dict[str, Any] = {"state": state, "expected_output": expected_output}
    if isinstance(record.get("questions"), Mapping) and record["questions"]:
        row["questions"] = dict(record["questions"])
    if base_meta["session_id"]:
        row["session_id"] = base_meta["session_id"]
    row["metadata"] = {
        **{
            k: v
            for k, v in meta_in.items()
            if k not in ("session_id", "model", "provider", "project")
        },
        **base_meta,
    }
    return row


def _shape_one_row(
    record: Mapping[str, Any], shape: str, provider_default: str
) -> dict[str, Any] | None:
    """Convert one cleaned intermediate trace record to Actuator's canonical row schema."""
    meta_in = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    session_id = str(
        record.get("session_id") or meta_in.get("session_id") or record.get("id") or ""
    )
    model_raw = meta_in.get("model") or record.get("model")
    model = str(model_raw).strip() if isinstance(model_raw, str) and model_raw.strip() else None
    provider = str(meta_in.get("provider") or record.get("provider") or provider_default)
    project_raw = meta_in.get("project") or record.get("project")
    project = (
        str(project_raw).strip() if isinstance(project_raw, str) and project_raw.strip() else None
    )
    base_meta = {"session_id": session_id, "model": model, "provider": provider, "project": project}

    scores = coerce_scores(record.get("scores"))
    metrics = _clean_metrics(record.get("metrics"))
    messages = record.get("messages") if isinstance(record.get("messages"), list) else []

    if shape == "decision":
        return _shape_decision_row(record, messages, scores, base_meta, meta_in)
    if not messages:
        return None

    has_user = any(isinstance(m, Mapping) and m.get("role") == "user" for m in messages)
    has_assistant = any(isinstance(m, Mapping) and m.get("role") == "assistant" for m in messages)

    if shape == "router":
        last_user = max(
            (
                i
                for i, m in enumerate(messages)
                if isinstance(m, Mapping) and m.get("role") == "user"
            ),
            default=-1,
        )
        if not model or last_user < 0:
            return None
        router_meta: dict[str, Any] = {
            "model": model,
            "session_id": session_id,
            "provider": provider,
        }
        if project is not None:
            router_meta["project"] = project
        group_id = meta_in.get("group_id") or record.get("group_id")
        if group_id:
            router_meta["group_id"] = str(group_id)
        return {
            "messages": list(messages[: last_user + 1]),
            "metadata": router_meta,
            "scores": scores,
            "metrics": {"cost_usd": metrics["cost_usd"]},
        }

    if shape == "tasks":
        first_user = next(
            (
                str(m.get("content") or "")
                for m in messages
                if isinstance(m, Mapping)
                and m.get("role") == "user"
                and str(m.get("content") or "").strip()
            ),
            "",
        )
        if not first_user:
            return None
        row: dict[str, Any] = {
            "prompt": first_user,
            "messages": messages,
            "metadata": base_meta,
            "scores": scores,
            "metrics": metrics,
        }
        if record.get("expected_output") is not None:
            row["expected_output"] = record["expected_output"]
        return row

    if not (has_user and has_assistant):
        return None
    sft_meta: dict[str, Any] = dict(base_meta)
    for extra in ("tags", "environment", "version", "release", "name", "user_id", "end_reason"):
        if meta_in.get(extra) is not None:
            sft_meta[extra] = meta_in[extra]
    if scores:
        sft_meta["scores"] = scores
    sft_row: dict[str, Any] = {"messages": messages, "metadata": sft_meta, "metrics": metrics}
    if record.get("expected_output") is not None:
        sft_row["expected_output"] = record["expected_output"]
    return sft_row


def shape_records(
    records: Sequence[Mapping[str, Any]],
    *,
    shape: str = "sft",
    provider_default: str = "traces",
    redact_pii: bool = True,
    strip_reasoning_blobs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Strip reasoning blobs, redact PII/secrets, and shape records into canonical JSONL rows."""
    if shape not in CANONICAL_SHAPES:
        raise DataRefusal(
            f"Unsupported corpus shape {shape!r}; expected one of {', '.join(CANONICAL_SHAPES)}."
        )
    out_rows: list[dict[str, Any]] = []
    skipped_unusable = redacted_rows = encrypted_stripped_total = 0
    pii_totals = {cat: 0 for cat in PII_CATEGORIES}

    for rec in records:
        cleaned, pii_counts, stripped = redact_and_strip_record(
            rec, redact_pii=redact_pii, strip_reasoning_blobs=strip_reasoning_blobs
        )
        shaped = _shape_one_row(cleaned, shape, provider_default)
        if shaped is None:
            skipped_unusable += 1
            continue
        encrypted_stripped_total += stripped
        if pii_counts:
            redacted_rows += 1
            for cat, count in pii_counts.items():
                pii_totals[cat] = pii_totals.get(cat, 0) + count
        out_rows.append(shaped)

    stats = {
        "shape": shape,
        "kept": len(out_rows),
        "skipped_unusable": skipped_unusable,
        "redaction": {
            "enabled": bool(redact_pii),
            "redacted_rows": redacted_rows,
            "pii_counts": pii_totals,
            "total_findings": sum(pii_totals.values()),
            "strip_reasoning_blobs": bool(strip_reasoning_blobs),
            "encrypted_reasoning_stripped": encrypted_stripped_total,
        },
    }
    return out_rows, stats


@dataclass
class ConnectorResult:
    """Intermediate records returned by a trace connector before canonical shaping."""

    source: str
    records: list[dict[str, Any]] = field(default_factory=list)
    total_fetched: int = 0
    filtered_out: int = 0
    notes: list[str] = field(default_factory=list)
    truncated: bool = False


class TraceConnector(ABC):
    """Abstract base class for pure-stdlib observability trace connectors."""

    name: ClassVar[str]
    default_host: ClassVar[str | None] = None

    def __init__(
        self,
        *,
        host: str | None = None,
        project: str | None = None,
        credentials: Mapping[str, str] | None = None,
        allow_loopback: bool = True,
        allow_private_lan: bool = False,
        allow_insecure_http: bool = False,
        timeout: float = 30.0,
    ) -> None:
        self.credentials = dict(credentials or {})
        self.host = (
            host or self.credentials.get("host") or self.default_host or ""
        ).strip() or None
        self.project = (project or self.credentials.get("project") or "").strip() or None
        self.allow_loopback = bool(allow_loopback)
        self.allow_private_lan = bool(allow_private_lan)
        self.allow_insecure_http = bool(allow_insecure_http)
        self.timeout = float(timeout)

    def _make_client(
        self,
        *,
        headers: Mapping[str, str] | None = None,
        base_url: str | None = None,
        has_credentials: bool = True,
    ) -> PinnedHTTPClient:
        return PinnedHTTPClient(
            base_url or self.host or self.default_host or "",
            headers=headers,
            timeout=self.timeout,
            allow_loopback=self.allow_loopback,
            allow_private_lan=self.allow_private_lan,
            allow_insecure_http=self.allow_insecure_http,
            has_credentials=has_credentials,
        )

    @staticmethod
    def _filter_records(
        records: Iterable[dict[str, Any]],
        filters: TraceFilters,
        limit: int | None,
    ) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        filtered_out = 0
        for rec in records:
            if not filters.matches_all(rec):
                filtered_out += 1
                continue
            kept.append(rec)
            if limit is not None and len(kept) >= limit:
                break
        return kept, filtered_out

    @abstractmethod
    def pull(
        self,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        """Pull traces and scores from the remote provider, returning filtered intermediate records."""

    def load_file(
        self,
        path: Path,
        *,
        filters: TraceFilters,
        shape: str = "sft",
        limit: int | None = None,
    ) -> ConnectorResult:
        """Optional local file loader for connector export files."""
        raise DataRefusal(
            f"{self.name} connector does not support direct local file loading for {path}"
        )
