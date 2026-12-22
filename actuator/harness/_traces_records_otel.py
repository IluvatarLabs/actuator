"""OpenTelemetry (OTLP / GenAI Semantic Conventions) and OpenInference trace parser."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any

_OTEL_ATTR_PREFIXES: tuple[str, ...] = (
    "gen_ai.",
    "llm.input_messages.",
    "llm.output_messages.",
    "llm.model_name",
    "openinference.",
)
_GENAI_PROMPT_RE = re.compile(r"^gen_ai\.(prompt|completion)\.(\d+)\.(.+)$")
_OI_MSG_RE = re.compile(r"^llm\.(input_messages|output_messages)\.(\d+)\.message\.(.+)$")
_OI_TC_RE = re.compile(
    r"^tool_calls\.(\d+)\.(?:tool_call\.)?(?:(id|name)|function\.(name|arguments))$"
)
_GENAI_TC_RE = re.compile(r"^tool_calls\.(\d+)\.(?:(id|name)|function\.(name|arguments))$")


def _unwrap_otlp_any_value(val: Any) -> Any:
    if not isinstance(val, Mapping):
        return val
    for key, conv in (
        ("stringValue", str),
        ("string_value", str),
        ("boolValue", bool),
        ("bool_value", bool),
        ("intValue", int),
        ("int_value", int),
        ("doubleValue", float),
        ("double_value", float),
    ):
        if key in val:
            try:
                return conv(val[key])
            except (TypeError, ValueError):
                return val[key]
    for key in ("arrayValue", "array_value"):
        if key in val and isinstance(val[key], Mapping):
            return [_unwrap_otlp_any_value(v) for v in (val[key].get("values") or ())]
    for key in ("kvlistValue", "kvlist_value"):
        if key in val and isinstance(val[key], Mapping):
            return {
                str(kv["key"]): _unwrap_otlp_any_value(kv.get("value"))
                for kv in (val[key].get("values") or ())
                if isinstance(kv, Mapping) and "key" in kv
            }
    return dict(val)


def _flatten_otel_attributes(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, Mapping):
        return {str(k): _unwrap_otlp_any_value(v) for k, v in raw_attrs.items()}
    if isinstance(raw_attrs, Sequence) and not isinstance(raw_attrs, (str, bytes)):
        return {
            str(item["key"]): _unwrap_otlp_any_value(item.get("value"))
            for item in raw_attrs
            if isinstance(item, Mapping) and item.get("key") is not None
        }
    return {}


def _is_otel_record(rec: Mapping[str, Any]) -> bool:
    if any(k in rec for k in ("resourceSpans", "resource_spans", "scopeSpans", "scope_spans")):
        return True
    if any(str(k).startswith(_OTEL_ATTR_PREFIXES) for k in rec):
        return True
    if any(
        k.startswith(_OTEL_ATTR_PREFIXES) for k in _flatten_otel_attributes(rec.get("attributes"))
    ):
        return True
    has_ids = ("spanId" in rec or "span_id" in rec) and ("traceId" in rec or "trace_id" in rec)
    return has_ids and any(
        k in rec for k in ("attributes", "events", "parentSpanId", "parent_span_id")
    )


def _iter_otel_spans(
    records: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], dict[str, Any]]]:
    spans: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for rec in records:
        res_spans = rec.get("resourceSpans") or rec.get("resource_spans")
        if isinstance(res_spans, Sequence) and not isinstance(res_spans, (str, bytes)):
            for rs in res_spans:
                if not isinstance(rs, Mapping):
                    continue
                res_obj = rs.get("resource") if isinstance(rs.get("resource"), Mapping) else {}
                res_attrs = _flatten_otel_attributes(res_obj.get("attributes"))
                for ss in rs.get("scopeSpans") or rs.get("scope_spans") or ():
                    if isinstance(ss, Mapping):
                        spans.extend(
                            (sp, res_attrs)
                            for sp in (ss.get("spans") or ())
                            if isinstance(sp, Mapping)
                        )
            continue
        scope_spans = rec.get("scopeSpans") or rec.get("scope_spans")
        if isinstance(scope_spans, Sequence) and not isinstance(scope_spans, (str, bytes)):
            for ss in scope_spans:
                if isinstance(ss, Mapping):
                    spans.extend(
                        (sp, {}) for sp in (ss.get("spans") or ()) if isinstance(sp, Mapping)
                    )
            continue
        spans.append((rec, {}))
    return spans


def _extract_otel_parts(raw_parts: Any) -> tuple[list[str], list[Any], list[tuple[str, str, str]]]:
    from actuator.harness.traces import ToolCallRecord, _extract_content_text, _normalize_arguments

    if not isinstance(raw_parts, Sequence) or isinstance(raw_parts, (str, bytes)):
        txt = _extract_content_text(raw_parts)
        return ([txt] if txt else []), [], []
    chunks = []
    calls = []
    responses = []
    for idx, part in enumerate(raw_parts):
        if isinstance(part, str):
            chunks.append(part)
        elif isinstance(part, Mapping):
            ptype = str(part.get("type") or "").strip().lower()
            if ptype in ("text", "input_text", "output_text", ""):
                txt = part.get("content", part.get("text"))
                if txt is not None and str(txt):
                    chunks.append(str(txt))
            else:
                if ptype == "tool_call" and (name := str(part.get("name") or "").strip()):
                    calls.append(
                        ToolCallRecord(
                            name=name,
                            arguments=_normalize_arguments(part.get("arguments")),
                            call_id=str(part.get("id") or f"call_{idx}"),
                        )
                    )
                elif ptype == "tool_call_response":
                    resp = part.get("response", part.get("content", part.get("result")))
                    responses.append(
                        (
                            _extract_content_text(resp) if resp is not None else "",
                            str(part.get("id") or part.get("tool_call_id") or ""),
                            str(part.get("name") or part.get("tool_name") or ""),
                        )
                    )
    return chunks, calls, responses


def _turns_from_otel_structured(raw_messages: Any) -> list[Any]:
    from actuator.harness.traces import (
        TraceTurn,
        _extract_content_text,
        _normalize_role,
        _parse_json_if_str,
        _parse_openai_tool_calls,
    )

    parsed = _parse_json_if_str(raw_messages)
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
        return []
    turns: list[TraceTurn] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            continue
        role = _normalize_role(item.get("role"))
        calls = _parse_openai_tool_calls(item.get("tool_calls"))
        item_tc_id = str(item.get("tool_call_id") or item.get("id") or "")
        item_tname = str(item.get("name") or item.get("tool_name") or "")
        if "parts" in item and isinstance(item.get("parts"), Sequence):
            chunks, part_calls, responses = _extract_otel_parts(item.get("parts"))
            calls.extend(part_calls)
            if len(responses) > 1 and not chunks and not calls:
                turns.extend(
                    TraceTurn(
                        role="tool",
                        content=rt,
                        tool_call_id=rid or item_tc_id,
                        tool_name=rn or item_tname,
                    )
                    for rt, rid, rn in responses
                )
                continue
            content = "\n".join(c for c in (*chunks, *(rt for rt, _, _ in responses if rt)) if c)
            is_tool = role == "tool" or (bool(responses) and not chunks and not calls)
            role = "tool" if (responses and not chunks and not calls) else role
            tc_id = (
                (item_tc_id or next((rid for _, rid, _ in responses if rid), "")) if is_tool else ""
            )
            tname = (
                (item_tname or next((rn for _, _, rn in responses if rn), "")) if is_tool else ""
            )
        else:
            content = _extract_content_text(item.get("content"))
            tc_id, tname = (item_tc_id, item_tname) if role == "tool" else ("", "")
        turns.append(
            TraceTurn(
                role=role,
                content=content,
                tool_calls=tuple(calls),
                tool_call_id=tc_id,
                tool_name=tname,
            )
        )
    return turns


def _turns_from_indexed_otel(
    attrs: Mapping[str, Any],
    *,
    pattern: re.Pattern[str],
    tc_pattern: re.Pattern[str],
    input_key: str,
    output_key: str,
) -> list[Any]:
    from actuator.harness.traces import (
        ToolCallRecord,
        TraceTurn,
        _extract_content_text,
        _normalize_arguments,
        _normalize_role,
        _parse_openai_tool_calls,
    )

    buckets: dict[tuple[str, int], dict[str, Any]] = {}
    tc_buckets: dict[tuple[str, int, int], dict[str, Any]] = {}
    for key, val in attrs.items():
        m = pattern.match(key)
        if not m:
            continue
        sec = m.group(1)
        idx = int(m.group(2))
        tail = m.group(3)
        tc_m = tc_pattern.match(tail)
        if tc_m:
            field_name = tc_m.group(2) or tc_m.group(3)
            if field_name:
                tc_buckets.setdefault((sec, idx, int(tc_m.group(1))), {})[field_name] = val
        else:
            buckets.setdefault((sec, idx), {})[tail] = val

    turns: list[TraceTurn] = []
    for sec in (input_key, output_key):
        idxs = sorted(
            {i for s, i in buckets if s == sec} | {i for s, i, _ in tc_buckets if s == sec}
        )
        for idx in idxs:
            f = buckets.get((sec, idx), {})
            role = _normalize_role(f.get("role", "assistant" if sec == output_key else "user"))
            content = _extract_content_text(f.get("content"))
            calls = _parse_openai_tool_calls(f.get("tool_calls"))
            for tc_i in sorted(ti for s, mi, ti in tc_buckets if s == sec and mi == idx):
                tcf = tc_buckets[(sec, idx, tc_i)]
                tc_name = str(tcf.get("name") or "").strip()
                if tc_name:
                    calls.append(
                        ToolCallRecord(
                            name=tc_name,
                            arguments=_normalize_arguments(tcf.get("arguments")),
                            call_id=str(tcf.get("id") or f"call_{tc_i}"),
                        )
                    )
            tc_id = (
                str(f.get("tool_call_id") or f.get("tool_call.id") or f.get("id") or "")
                if role == "tool"
                else ""
            )
            tname = str(f.get("name") or f.get("tool_name") or "") if role == "tool" else ""
            if content or calls or tc_id:
                turns.append(
                    TraceTurn(
                        role=role,
                        content=content,
                        tool_calls=tuple(calls),
                        tool_call_id=tc_id,
                        tool_name=tname,
                    )
                )
    return turns


def _extract_otel_event_turns(raw_events: Any) -> list[Any]:
    from actuator.harness.traces import (
        TraceTurn,
        _extract_content_text,
        _normalize_role,
        _parse_json_if_str,
        _parse_openai_tool_calls,
    )

    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        return []
    out: list[TraceTurn] = []
    for ev in raw_events:
        if not isinstance(ev, Mapping):
            continue
        name = str(ev.get("name") or "").strip().lower()
        ea = _flatten_otel_attributes(ev.get("attributes"))
        if name in ("gen_ai.system.message", "gen_ai.user.message"):
            out.append(
                TraceTurn(
                    role="system" if "system" in name else "user",
                    content=_extract_content_text(ea.get("content")),
                )
            )
        elif name in ("gen_ai.assistant.message", "gen_ai.choice"):
            msg = _parse_json_if_str(ea.get("message"))
            src = msg if isinstance(msg, Mapping) else ea
            out.append(
                TraceTurn(
                    role=_normalize_role(src.get("role", "assistant")),
                    content=_extract_content_text(src.get("content")),
                    tool_calls=tuple(_parse_openai_tool_calls(src.get("tool_calls"))),
                )
            )
        elif name == "gen_ai.tool.message":
            out.append(
                TraceTurn(
                    role="tool",
                    content=_extract_content_text(ea.get("content")),
                    tool_call_id=str(ea.get("id") or ea.get("tool_call_id") or ""),
                    tool_name=str(ea.get("name") or ""),
                )
            )
    return out


def _extract_otel_span_turns(span: Mapping[str, Any], attrs: Mapping[str, Any]) -> list[Any]:
    from actuator.harness.traces import TraceTurn, _extract_content_text, _parse_json_if_str

    turns: list[TraceTurn] = []
    sys_instr = attrs.get("gen_ai.system_instructions")
    if sys_instr is not None and str(sys_instr).strip():
        parsed_sys = _parse_json_if_str(sys_instr)
        if isinstance(parsed_sys, list):
            chunks, _, resps = _extract_otel_parts(parsed_sys)
            sys_text = "\n".join(c for c in (*chunks, *(rt for rt, _, _ in resps if rt)) if c)
        else:
            sys_text = _extract_content_text(parsed_sys)
        if sys_text.strip():
            turns.append(TraceTurn(role="system", content=sys_text))

    if "gen_ai.input.messages" in attrs or "gen_ai.output.messages" in attrs:
        return (
            turns
            + _turns_from_otel_structured(attrs.get("gen_ai.input.messages"))
            + _turns_from_otel_structured(attrs.get("gen_ai.output.messages"))
        )
    for pat, tc_pat, ik, ok in (
        (_GENAI_PROMPT_RE, _GENAI_TC_RE, "prompt", "completion"),
        (_OI_MSG_RE, _OI_TC_RE, "input_messages", "output_messages"),
    ):
        indexed = _turns_from_indexed_otel(
            attrs, pattern=pat, tc_pattern=tc_pat, input_key=ik, output_key=ok
        )
        if indexed:
            return turns + indexed
    ev_turns = _extract_otel_event_turns(span.get("events"))
    if ev_turns:
        return turns + ev_turns

    kind = str(attrs.get("openinference.span.kind") or "").strip().upper()
    in_val = attrs.get("input.value")
    out_val = attrs.get("output.value")
    if kind == "TOOL" and out_val is not None:
        tc_id = str(
            attrs.get("tool_call.id")
            or attrs.get("tool.call_id")
            or attrs.get("gen_ai.tool.call.id")
            or attrs.get("tool_call_id")
            or ""
        )
        turns.append(
            TraceTurn(
                role="tool",
                content=_extract_content_text(out_val),
                tool_call_id=tc_id,
                tool_name=str(attrs.get("tool.name") or span.get("name") or ""),
            )
        )
    else:
        if in_val is not None and str(in_val).strip():
            turns.append(TraceTurn(role="user", content=_extract_content_text(in_val)))
        if out_val is not None and str(out_val).strip():
            turns.append(TraceTurn(role="assistant", content=_extract_content_text(out_val)))
    return turns


def _otel_turns_match(left: Any, right: Any) -> bool:
    if (
        left.role != right.role
        or left.content != right.content
        or len(left.tool_calls) != len(right.tool_calls)
    ):
        return False
    for a, b in zip(left.tool_calls, right.tool_calls):
        if (
            a.name != b.name
            or a.arguments != b.arguments
            or (a.call_id and b.call_id and a.call_id != b.call_id)
        ):
            return False
    return not (
        left.tool_call_id and right.tool_call_id and left.tool_call_id != right.tool_call_id
    )


def _merge_richer_turn(existing: Any, incoming: Any) -> Any:
    tc_id = existing.tool_call_id or incoming.tool_call_id
    tname = existing.tool_name or incoming.tool_name
    calls = existing.tool_calls or incoming.tool_calls
    if (tc_id, tname, calls) == (existing.tool_call_id, existing.tool_name, existing.tool_calls):
        return existing
    return _dc_replace(existing, tool_calls=calls, tool_call_id=tc_id, tool_name=tname)


def _merge_otel_span_turns(acc: list[Any], incoming: Sequence[Any]) -> None:
    if not incoming:
        return
    if not acc:
        acc.extend(incoming)
        return
    lcp = 0
    while lcp < min(len(acc), len(incoming)) and _otel_turns_match(acc[lcp], incoming[lcp]):
        lcp += 1
    if lcp > 0:
        for i in range(lcp):
            acc[i] = _merge_richer_turn(acc[i], incoming[i])
        acc.extend(incoming[lcp:])
        return
    for k in range(min(len(acc), len(incoming)), 1, -1):
        base = len(acc) - k
        if all(_otel_turns_match(acc[base + j], incoming[j]) for j in range(k)):
            for j in range(k):
                acc[base + j] = _merge_richer_turn(acc[base + j], incoming[j])
            acc.extend(incoming[k:])
            return
    acc.extend(incoming)


def _first_str_attr(merged: Mapping[str, Any], span: Mapping[str, Any], keys: Sequence[str]) -> str:
    for k in keys:
        val = merged.get(k) or span.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _parse_otel(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        CapturedTrace,
        _as_optional_bool,
        _as_optional_float,
        _merge_acl_scopes,
        _merge_weight_eligible,
        sanitize_trace,
    )

    spans_with_res = _iter_otel_spans(records)
    if not spans_with_res:
        return []
    grouped: dict[str, list[tuple[int, Mapping[str, Any], dict[str, Any]]]] = {}
    for seq_idx, (span, res_attrs) in enumerate(spans_with_res):
        tid = (
            str(span.get("traceId") or span.get("trace_id") or f"{path.stem}_{seq_idx}").strip()
            or f"{path.stem}_{seq_idx}"
        )
        grouped.setdefault(tid, []).append((seq_idx, span, res_attrs))

    traces: list[CapturedTrace] = []
    for trace_id, items in grouped.items():
        items.sort(
            key=lambda e: (
                int(e[1].get("startTimeUnixNano") or e[1].get("start_time_unix_nano") or 0)
                if str(e[1].get("startTimeUnixNano") or e[1].get("start_time_unix_nano") or "0")
                .lstrip("-")
                .isdigit()
                else 0,
                e[0],
            )
        )
        turns: list[Any] = []
        acls = []
        eligs = []
        model_name = harness_name = task_id = ""
        explicit_passed: bool | None = None
        explicit_prio = -1
        saw_err = False
        reward = None
        for _idx, span, res_attrs in items:
            merged = {**res_attrs, **_flatten_otel_attributes(span.get("attributes"))}
            for k, v in span.items():
                if str(k).startswith(_OTEL_ATTR_PREFIXES) and str(k) not in merged:
                    merged[str(k)] = v
            model_name = model_name or _first_str_attr(
                merged,
                span,
                ("gen_ai.response.model", "gen_ai.request.model", "llm.model_name", "model"),
            )
            harness_name = harness_name or _first_str_attr(
                merged,
                span,
                (
                    "actuator.harness",
                    "gen_ai.agent.name",
                    "openinference.project.name",
                    "service.name",
                ),
            )
            task_id = task_id or _first_str_attr(
                merged, span, ("actuator.task_id", "task.id", "task_id")
            )
            acls.extend(
                merged[k] if k in merged else span[k]
                for k in ("actuator.acl_scope", "acl_scope")
                if k in merged or k in span
            )
            eligs.extend(
                merged[k] if k in merged else span[k]
                for k in ("actuator.weight_eligible", "weight_eligible")
                if k in merged or k in span
            )
            for rk in ("actuator.reward", "eval.score", "reward"):
                rv = _as_optional_float(merged.get(rk, span.get(rk)))
                if rv is not None:
                    reward = rv
                    break
            for prio, pk in (
                (4, "actuator.passed"),
                (3, "eval.passed"),
                (2, "test.passed"),
                (1, "passed"),
            ):
                pv = _as_optional_bool(merged.get(pk, span.get(pk)))
                if pv is not None:
                    if prio >= explicit_prio:
                        explicit_passed = pv
                        explicit_prio = prio
                    break
            if isinstance(span.get("status"), Mapping) and str(
                span["status"].get("code") or ""
            ).upper() in ("STATUS_CODE_ERROR", "ERROR", "2"):
                saw_err = True
            _merge_otel_span_turns(turns, _extract_otel_span_turns(span, merged))

        passed = (
            explicit_passed
            if explicit_passed is not None
            else (reward > 0.0 if reward is not None else (False if saw_err else None))
        )
        trace = CapturedTrace(
            trace_id=trace_id,
            source_format="otel",
            harness=harness_name or "otel",
            model=model_name,
            task_id=task_id,
            passed=passed,
            reward=reward,
            acl_scope=_merge_acl_scopes(acls, default_acl_scope, context=f"{path.name}:{trace_id}"),
            weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
            turns=tuple(turns),
            metadata={"span_count": len(items)},
        )
        traces.append(sanitize_trace(trace)[0])
    return traces
