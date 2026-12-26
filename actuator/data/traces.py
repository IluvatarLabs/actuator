"""A trace in any form a service or log writes it, as one record, a filter over records, and rows.

:func:`trace_record` is the one form every trace takes; :func:`shape_records` turns those records
into the corpus shapes after removing secrets, personal data and opaque reasoning.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from actuator.data.quality import PII_CATEGORIES, redact_row, strip_encrypted_reasoning_blocks
from actuator.harness._traces_records import iso, moment, named, read_chat
from actuator.proxy.dialects import as_map

CANONICAL_SHAPES = ("sft", "decision", "router", "tasks")
_SCORE_WORDS = {
    **dict.fromkeys(("true", "yes", "pass", "passed", "thumbs_up"), 1.0),
    **dict.fromkeys(("false", "no", "fail", "failed", "thumbs_down"), 0.0),
}
_ROW_METRICS = (
    "trace_cost_usd",
    "trace_input_tokens",
    "trace_output_tokens",
    "total_tokens",
    "latency_s",
)
_ROW_LABELS = ("tags", "environment", "version", "release", "name", "user_id", "end_reason")


def maybe_json(value: Any) -> Any:
    """The value a JSON object, list or string literal holds; anything else as it is."""
    if isinstance(value, str) and value.strip()[:1] in ("{", "[", '"'):
        with contextlib.suppress(ValueError):
            return json.loads(value)
    return value


def number(value: Any) -> float | None:
    """A score or count as a finite number; ``yes``, ``failed`` and thumbs count as 1 and 0."""
    if isinstance(value, str):
        value = _SCORE_WORDS.get(value.strip().lower(), value)
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def amount(*values: Any) -> float | None:
    return next((n for n in map(number, values) if n is not None and n >= 0), None)


def coerce_messages(raw: Any, role: str = "user") -> list[dict[str, Any]]:
    """What a provider stored as a prompt or answer, as chat turns; ``role`` where it names none."""
    raw = maybe_json(raw)
    if isinstance(raw, Mapping):
        for key, speaker in (("messages", role), ("choices", "assistant")):
            if isinstance(raw.get(key), list):
                return coerce_messages(raw[key], speaker)
        if raw and not {"role", "content", "message", "text", "data"} & raw.keys():
            only = next(iter(raw.values())) if len(raw) == 1 else None
            if isinstance(only, (str, list)):
                return coerce_messages(only, role)
            return [{"role": role, "content": json.dumps(raw, ensure_ascii=False)}]
    items = raw if isinstance(raw, list) else [raw]
    said = [turn for item in items for turn in (item if isinstance(item, list) else [item])]
    return read_chat([str(t) if isinstance(t, (int, float)) else t for t in said], speaker=role)


def coerce_scores(raw: Any) -> dict[str, float]:
    """The numeric scores of a mapping, a list of named scores, or LangSmith's feedback averages."""
    if isinstance(raw, list):
        pairs = (
            (m.get("name") or m.get("key"), m.get("value", m.get("score")))
            for m in map(as_map, raw)
        )
    else:
        pairs = (
            (k, next((v[n] for n in ("avg", "value", "score") if n in v), None))
            if isinstance(v, Mapping)
            else (k, v)
            for k, v in as_map(raw).items()
        )
    return {str(name): n for name, n in ((k, number(v)) for k, v in pairs if k) if n is not None}


def filled(**fields: Any) -> dict[str, str]:
    return {k: str(v) for k, v in fields.items() if v}


def trace_record(
    record_id: Any,
    session_id: Any,
    messages: list[dict[str, Any]],
    meta: Mapping[str, Any],
    *,
    scores: Any = None,
    metrics: Mapping[str, Any] | None = None,
    at: Any = None,
    expected: Any = None,
) -> dict[str, Any]:
    """The one form every provider's trace takes before it is filtered and shaped."""
    rid = str(record_id or "")
    sid = str(session_id or rid)
    tags = meta.get("tags")
    when = iso(moment(at))
    return {
        "id": rid,
        "session_id": sid,
        "messages": messages,
        "metadata": {
            **meta,
            "session_id": sid,
            **({"model": named(meta.get("model"))} if "model" in meta else {}),
            **({"tags": tags if isinstance(tags, list) else [str(tags)]} if tags else {}),
        },
        "scores": coerce_scores(scores),
        "metrics": dict(metrics or {}),
        **({"timestamp": when} if when else {}),
        **({"expected_output": expected} if expected is not None else {}),
    }


def local_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    """A trace exported to a file by any of these services, or by a request/response log."""
    if "state" in raw and "expected_output" in raw:
        return dict(raw)
    asked: Any = None
    said: Any = None
    if isinstance(raw.get("messages"), list):
        asked = raw["messages"]
    elif "inputs" in raw or "outputs" in raw:
        asked = as_map(raw.get("inputs")).get("messages", raw.get("inputs"))
        said = raw.get("outputs")
    elif "input" in raw or "output" in raw:
        asked = raw.get("input")
        said = raw.get("output")
    elif "$ai_input" in raw or isinstance(raw.get("properties"), Mapping):
        props = as_map(raw.get("properties")) or raw
        asked = props.get("$ai_input")
        said = props.get("$ai_output_choices") or props.get("$ai_output")
    elif isinstance(raw.get("request"), Mapping):
        reply = as_map(raw.get("response"))
        asked = raw["request"].get("messages")
        said = reply.get("choices") or reply.get("content")
    meta = dict(as_map(raw.get("metadata")))
    if raw.get("model") and not meta.get("model"):
        meta["model"] = raw["model"]
    expected = raw.get("expected_output")
    return trace_record(
        raw.get("id") or raw.get("trace_id") or raw.get("run_id"),
        raw.get("session_id") or meta.get("session_id") or raw.get("id"),
        coerce_messages(asked) + coerce_messages(said, "assistant"),
        meta,
        scores=raw.get("scores") or raw.get("feedback_stats"),
        metrics=as_map(raw.get("metrics")),
        at=raw.get("timestamp") or raw.get("created") or raw.get("start_time"),
        expected=raw.get("expected") if expected is None else expected,
    )


@dataclass(frozen=True)
class TraceFilters:
    """What to keep: applied by the service where it can, and always to the records it returns."""

    tags: tuple[str, ...] = ()
    model: str | None = None
    environment: str | None = None
    session_id: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    has_feedback: bool = False
    min_score: float | None = None
    sitrep: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, asked: Mapping[str, Any]) -> TraceFilters:
        return cls(
            tags=tuple(asked.get("tags") or ()),
            model=asked.get("model"),
            environment=asked.get("environment"),
            session_id=asked.get("session_id"),
            start=moment(asked.get("from")),
            end=moment(asked.get("to")),
            has_feedback=bool(asked.get("has_feedback")),
            min_score=asked.get("min_score"),
            sitrep={k: asked[k] for k in ("model", "tool", "end", "fb", "q", "to") if k in asked},
        )

    def keep(self, record: Mapping[str, Any], *, undated: bool = False) -> bool:
        """Whether ``record`` passes; ``undated`` keeps one with no time under a time range."""
        meta = as_map(record.get("metadata"))
        tags = meta.get("tags") or record.get("tags") or ()
        if not set(self.tags) <= {str(t) for t in ([tags] if isinstance(tags, str) else tags)}:
            return False
        for key in ("model", "environment", "session_id"):
            wanted = getattr(self, key)
            has = meta.get(key) if meta.get(key) is not None else record.get(key)
            if wanted and (str(has).lower() if isinstance(has, bool) else str(has)) != wanted:
                return False
        stamp = record.get("timestamp") or meta.get("timestamp")
        if (self.start or self.end) and (stamp or not undated):
            at = moment(stamp)
            if at is None or (self.start and at < self.start) or (self.end and at >= self.end):
                return False
        scores = coerce_scores(record.get("scores"))
        if self.has_feedback and not scores and record.get("expected_output") in (None, {}, ""):
            return False
        return self.min_score is None or (
            bool(scores) and all(v >= self.min_score for v in scores.values())
        )

    def sql(self, columns: Mapping[str, str], quote: Callable[[str], str]) -> list[str]:
        asked = ((column, getattr(self, name)) for name, column in columns.items())
        return [f"{column} IN ({quote(value)})" for column, value in asked if value]


# --- Records as training rows -------------------------------------------------------------------


def _row_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    read = amount(raw.get("input_tokens"))
    wrote = amount(raw.get("output_tokens"))
    return {
        "cost_usd": amount(raw.get("cost_usd")),
        "input_tokens": None if read is None else int(read),
        "output_tokens": None if wrote is None else int(wrote),
        **{
            k: raw[k]
            for k in _ROW_METRICS
            if isinstance(raw.get(k), (int, float)) and number(raw[k]) is not None
        },
    }


def _decision_row(
    record: Mapping[str, Any], about: dict[str, Any], scores: dict[str, float]
) -> dict[str, Any] | None:
    state = record.get("state") or record.get("messages") or None
    given = record.get("expected_output")
    answers = given if isinstance(given, Mapping) else {"answer": given}
    expected = {
        str(k): v for k, v in answers.items() if isinstance(v, str) or number(v) is not None
    }
    if state is None or not (expected or scores):
        return None
    questions = as_map(record.get("questions"))
    return {
        "state": state,
        "expected_output": expected or scores,
        "metadata": {**as_map(record.get("metadata")), **about},
        **({"questions": dict(questions)} if questions else {}),
        **filled(session_id=about["session_id"]),
    }


def _shaped(record: Mapping[str, Any], shape: str, service: str) -> dict[str, Any] | None:
    """One record as a row of ``shape``, or ``None`` where it lacks what that shape trains on."""
    meta = as_map(record.get("metadata"))
    about = {
        "session_id": str(
            record.get("session_id") or meta.get("session_id") or record.get("id") or ""
        ),
        "model": named(meta.get("model") or record.get("model")),
        "provider": str(meta.get("provider") or record.get("provider") or service),
        "project": named(meta.get("project") or record.get("project")),
    }
    scores = coerce_scores(record.get("scores"))
    if shape == "decision":
        return _decision_row(record, about, scores)
    messages = record.get("messages") or []
    asked = [i for i, turn in enumerate(messages) if turn.get("role") == "user"]
    metrics = _row_metrics(as_map(record.get("metrics")))
    if not asked or (shape == "router" and not about["model"]):
        return None
    if shape == "router":
        about = {k: v for k, v in about.items() if k != "project" or v is not None}
        return {
            "messages": messages[: asked[-1] + 1],
            "metadata": {
                **about,
                **filled(group_id=meta.get("group_id") or record.get("group_id")),
            },
            "scores": scores,
            "metrics": {"cost_usd": metrics["cost_usd"]},
        }
    known = (
        {}
        if record.get("expected_output") is None
        else {"expected_output": record["expected_output"]}
    )
    if shape == "tasks":
        prompts = (str(messages[i].get("content") or "") for i in asked)
        prompt = next((t for t in prompts if t.strip()), None)
        body = {"messages": messages, "metadata": about, "scores": scores, "metrics": metrics}
        return prompt and {"prompt": prompt, **body, **known}
    if not any(turn.get("role") == "assistant" for turn in messages):
        return None
    labels = {k: meta[k] for k in _ROW_LABELS if meta.get(k) is not None}
    about.update(labels, **({"scores": scores} if scores else {}))
    return {"messages": messages, "metadata": about, "metrics": metrics, **known}


def shape_records(
    records: Sequence[Mapping[str, Any]],
    *,
    shape: str,
    service: str,
    redact_pii: bool,
    strip_reasoning_blobs: bool,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    """Rows of ``shape`` with secrets, personal data and opaque reasoning removed first; how many
    records could not be used; and what was removed."""
    rows: list[dict[str, Any]] = []
    redacted = 0
    blobs = 0
    totals = dict.fromkeys(PII_CATEGORIES, 0)
    for record in records:
        row, removed = (
            strip_encrypted_reasoning_blocks(record) if strip_reasoning_blobs else (record, 0)
        )
        row, found = redact_row(row) if redact_pii else (row, {})
        shaped = _shaped(row, shape, service)
        if shaped is None:
            continue
        rows.append(shaped)
        blobs += removed
        redacted += bool(found)
        for category, count in found.items():
            totals[category] = totals.get(category, 0) + count
    return (
        rows,
        len(records) - len(rows),
        {
            "enabled": redact_pii,
            "redacted_rows": redacted,
            "pii_counts": totals,
            "total_findings": sum(totals.values()),
            "strip_reasoning_blobs": strip_reasoning_blobs,
            "encrypted_reasoning_stripped": blobs,
        },
    )
