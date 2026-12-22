"""Format detection and format-specific trace parsers for :mod:`actuator.harness.traces`."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness._traces_parsers_proxy import (
    _WRAPPED_TURN_KEYS as _WRAPPED_TURN_KEYS,
    _branch_entries_to_turns as _branch_entries_to_turns,
    _build_proxy_branch_traces as _build_proxy_branch_traces,
    _collect_acl_elig,
    _collect_record_sids as _collect_record_sids,
    _explicit_record_session_id as _explicit_record_session_id,
    _extract_openai_logprobs as _extract_openai_logprobs,
    _extract_proxy_tokens as _extract_proxy_tokens,
    _extract_request_messages as _extract_request_messages,
    _extract_response_turn as _extract_response_turn,
    _group_session_records,
    _mark_redacted_tail as _mark_redacted_tail,
    _merge_proxy_roundtrip_turns as _merge_proxy_roundtrip_turns,
    _parse_proxy_jsonl as _parse_proxy_jsonl,
    _parse_proxy_sqlite as _parse_proxy_sqlite,
    _parse_proxy_sqlite_row as _parse_proxy_sqlite_row,
    _proxy_jsonl_entry as _proxy_jsonl_entry,
)
from actuator.harness._traces_records import (
    _is_otel_record,
    is_sitrep_stream,
    reconstruct_sitrep_sessions,
)
from actuator.io.atomic import iter_jsonl_text_numbered
from actuator.proxy.store import _validate_idless_turns

_SQLITE_MAGIC = b"SQLite format 3\x00"
_CODEX_TYPES = frozenset(
    {
        "session_meta",
        "response_item",
        "event_msg",
        "turn_context",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
    }
)


def _is_sqlite_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(len(_SQLITE_MAGIC)) == _SQLITE_MAGIC
    except OSError:
        return False


def _read_json_records(path: Path) -> tuple[list[dict[str, Any]], bool]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ActuatorRefusal(
            f"{path}: cannot read trace file as UTF-8: {exc}", code="refused"
        ) from None
    stripped = text.strip()
    if not stripped:
        return [], path.suffix.lower() == ".jsonl"
    if path.suffix.lower() == ".json" or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return [parsed], False
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)], False
        except ValueError:
            pass
    records: list[dict[str, Any]] = []
    for line_no, raw_line in iter_jsonl_text_numbered(text):
        try:
            obj = json.loads(raw_line.strip())
        except ValueError as exc:
            raise ActuatorRefusal(
                f"{path}: line {line_no} is not valid JSON: {exc}", code="refused"
            ) from None
        if isinstance(obj, dict):
            records.append(obj)
    return records, True


def _detect_format_from_records(records: Sequence[Mapping[str, Any]], path: Path) -> str:
    from actuator.harness.traces import SUPPORTED_TRACE_FORMATS

    sample = records[:25]
    if any(
        str(r.get("schema_version") or "").upper().startswith("ATIF")
        or (
            isinstance(r.get("steps"), list)
            and r["steps"]
            and isinstance(r["steps"][0], Mapping)
            and "source" in r["steps"][0]
        )
        for r in sample
    ):
        return "atif"
    if any(
        isinstance(r.get("info"), Mapping)
        and isinstance(r.get("messages"), list)
        and (
            not r["messages"]
            or (
                isinstance(r["messages"][0], Mapping)
                and ("parts" in r["messages"][0] or "info" in r["messages"][0])
            )
        )
        for r in sample
    ):
        return "opencode"
    if any(str(r.get("type") or "") in _CODEX_TYPES for r in sample):
        return "codex"
    if is_sitrep_stream(sample) and not all(
        r.get("type") == "session" and "version" in r for r in sample
    ):
        return "sitrep"
    if any(
        str(r.get("schema") or "").lower().startswith("actuator.proxy")
        or str(r.get("source") or "").lower() in ("actuator_proxy", "actuator-proxy", "proxy")
        or "proxy_version" in r
        or "turn_id" in r
        or "parent_turn_id" in r
        or (
            isinstance(r.get("message"), Mapping)
            and (
                any(k in r for k in ("raw_redacted_count", "redacted_count", "truncated"))
                or "turn_id" in r["message"]
                or "parent_turn_id" in r["message"]
            )
        )
        for r in records
    ):
        return "proxy_jsonl"
    if any(
        str(r.get("type") or "") in ("session", "model_change", "compaction")
        or (str(r.get("type") or "") == "message" and isinstance(r.get("message"), Mapping))
        for r in sample
    ):
        return "pi_hermes"
    if any(
        str(r.get("type") or "") in ("user", "assistant", "system", "summary", "progress")
        and (
            "sessionId" in r
            or "parentUuid" in r
            or (isinstance(r.get("message"), Mapping) and "role" in r["message"])
        )
        for r in sample
    ):
        return "claude_code"
    if any(
        str(r.get("format") or "").lower() == "sitrep"
        or str(r.get("schema") or "").lower().startswith("sitrep")
        or "sitrep_version" in r
        or (
            "trajectory_id" in r
            and any(k in r for k in ("events", "trajectory", "turns", "messages"))
        )
        for r in sample
    ):
        return "sitrep"
    if any(_is_otel_record(r) for r in sample):
        return "otel"
    if any(
        ("session_id" in r and str(r.get("type") or "") not in ("session_start", "turn"))
        or (
            "trace_id" in r
            and any(
                k in r
                for k in (
                    "request",
                    "response",
                    "request_json",
                    "response_json",
                    "turns",
                    "acl_scope",
                    "weight_eligible",
                    "role",
                    "messages",
                )
            )
        )
        for r in sample
    ):
        return "proxy_jsonl"
    if any(
        str(r.get("harness") or r.get("agent") or "").lower() in ("pi", "hermes")
        or str(r.get("type") or "") in ("session_start", "turn")
        or ("role" in r and ("content" in r or "tool_calls" in r))
        for r in sample
    ):
        return "pi_hermes"
    keys = ", ".join(sorted(str(k) for k in sample[0])[:10])
    raise ActuatorRefusal(
        (
            f"{path}: unable to detect trace format from keys [{keys}]. Pass an explicit "
            f"format from {', '.join(SUPPORTED_TRACE_FORMATS[1:])}."
        ),
        code="refused",
    )


def _parse_atif(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        CapturedTrace,
        ToolCallRecord,
        TraceTurn,
        _as_float_tuple,
        _as_int_tuple,
        _as_optional_bool,
        _as_optional_float,
        _as_optional_int,
        _extract_content_text,
        _infer_exit_code,
        _merge_acl_scopes,
        _merge_weight_eligible,
        _normalize_arguments,
        _normalize_role,
        sanitize_trace,
    )

    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(records):
        steps = rec.get("steps")
        if not isinstance(steps, list):
            continue
        agent = rec.get("agent") if isinstance(rec.get("agent"), Mapping) else {}
        extra = rec.get("extra") if isinstance(rec.get("extra"), Mapping) else {}
        agent_extra = agent.get("extra") if isinstance(agent.get("extra"), Mapping) else {}
        meta = {
            **(dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {}),
            **({"schema_version": str(rec["schema_version"])} if rec.get("schema_version") else {}),
            **({"extra": dict(extra)} if extra else {}),
        }
        acls = [rec.get("acl_scope"), extra.get("acl_scope"), agent_extra.get("acl_scope")]
        eligs = [
            rec.get("weight_eligible"),
            extra.get("weight_eligible"),
            agent_extra.get("weight_eligible"),
        ]
        turns = []
        call_names = {}
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            se = step.get("extra") if isinstance(step.get("extra"), Mapping) else {}
            acls.extend((step.get("acl_scope"), se.get("acl_scope")))
            eligs.extend((step.get("weight_eligible"), se.get("weight_eligible")))
            redacted = (
                _as_optional_int(se.get("raw_redacted_count"))
                or _as_optional_int(step.get("raw_redacted_count"))
                or 0
            )
            drop = redacted > 0 or bool(
                _as_optional_bool(se.get("truncated")) or _as_optional_bool(step.get("truncated"))
            )
            metrics = step.get("metrics") if isinstance(step.get("metrics"), Mapping) else {}
            tcalls = []
            for ti, raw_tc in enumerate(step.get("tool_calls") or ()):
                if isinstance(raw_tc, Mapping):
                    name = str(raw_tc.get("function_name") or raw_tc.get("name") or "").strip()
                    if name:
                        cid = str(raw_tc.get("tool_call_id") or raw_tc.get("id") or f"call_{ti}")
                        call_names[cid] = name
                        tcalls.append(
                            ToolCallRecord(
                                name=name,
                                arguments=_normalize_arguments(raw_tc.get("arguments", {})),
                                call_id=cid,
                            )
                        )
            toks = (
                ()
                if drop
                else _as_int_tuple(
                    metrics.get("completion_token_ids")
                    or metrics.get("output_token_ids")
                    or step.get("token_ids")
                )
            )
            pids = (
                ()
                if drop
                else _as_int_tuple(metrics.get("prompt_token_ids") or step.get("prompt_token_ids"))
            )
            lps = () if drop else _as_float_tuple(metrics.get("logprobs") or step.get("logprobs"))
            turns.append(
                TraceTurn(
                    role=_normalize_role(step.get("source")),
                    content=_extract_content_text(step.get("message")),
                    tool_calls=tuple(tcalls),
                    token_ids=toks,
                    logprobs=lps,
                    prompt_token_ids=pids,
                    reasoning=str(step.get("reasoning_content") or step.get("reasoning") or ""),
                    redacted_count=redacted,
                )
            )
            obs = step.get("observation")
            if isinstance(obs, Mapping) and isinstance(obs.get("results"), list):
                for ores in obs["results"]:
                    if not isinstance(ores, Mapping):
                        continue
                    cid = str(ores.get("source_call_id") or ores.get("tool_call_id") or "")
                    otxt = _extract_content_text(ores.get("content"))
                    oexit = _as_optional_int(ores.get("exit_code"))
                    oexit = _infer_exit_code(otxt) if oexit is None else oexit
                    turns.append(
                        TraceTurn(
                            role="tool",
                            content=otxt,
                            tool_call_id=cid,
                            tool_name=str(ores.get("tool_name") or call_names.get(cid, "")),
                            exit_code=oexit,
                            is_error=bool(ores.get("is_error", False))
                            or (oexit is not None and oexit != 0),
                        )
                    )

        fm = rec.get("final_metrics") if isinstance(rec.get("final_metrics"), Mapping) else {}
        reward = _as_optional_float(rec.get("reward", fm.get("reward", extra.get("reward"))))
        passed = _as_optional_bool(rec.get("passed", fm.get("passed", extra.get("passed"))))
        passed = (reward > 0.0) if (passed is None and reward is not None) else passed
        tid = str(
            rec.get("session_id")
            or rec.get("trajectory_id")
            or rec.get("trace_id")
            or f"{path.stem}_{idx}"
        )
        trace = CapturedTrace(
            trace_id=tid,
            source_format="atif",
            harness=str(agent.get("name") or rec.get("harness") or ""),
            model=str(agent.get("model_name") or rec.get("model") or ""),
            task_id=str(rec.get("task_id") or extra.get("task_id") or meta.get("task_id") or ""),
            passed=passed,
            reward=reward,
            acl_scope=_merge_acl_scopes(acls, default_acl_scope, context=f"{path} (trace {tid})"),
            weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
            turns=tuple(turns),
            metadata=meta,
        )
        traces.append(sanitize_trace(trace)[0])
    return traces


def _parse_sitrep(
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
        _resolve_acl_scope,
        _resolve_weight_eligible,
        _turns_from_message_dicts,
        sanitize_trace,
    )

    acl_by_sid: dict[str, Any] = {}
    elig_by_sid: dict[str, Any] = {}
    source_records: Sequence[Mapping[str, Any]] = records
    if is_sitrep_stream(records):
        for raw in records:
            if raw.get("type") == "session":
                sid = str(raw.get("id") or raw.get("sessionId") or "")
                if sid:
                    if raw.get("acl_scope") is not None:
                        acl_by_sid[sid] = raw.get("acl_scope")
                    if raw.get("weight_eligible") is not None:
                        elig_by_sid[sid] = raw.get("weight_eligible")
        source_records = reconstruct_sitrep_sessions(records)
    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(source_records):
        raw_seq = next(
            (
                rec[k]
                for k in ("turns", "messages", "trajectory", "events")
                if isinstance(rec.get(k), list)
            ),
            [],
        )
        reward = _as_optional_float(rec.get("reward", rec.get("score")))
        passed = _as_optional_bool(rec.get("passed", rec.get("success", rec.get("resolved"))))
        passed = (reward > 0.0) if (passed is None and reward is not None) else passed
        meta = dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {}
        if rec.get("sitrep_version") is not None:
            meta["sitrep_version"] = str(rec["sitrep_version"])
        tid = str(
            rec.get("trajectory_id")
            or rec.get("trace_id")
            or rec.get("session_id")
            or rec.get("id")
            or f"{path.stem}_{idx}"
        )
        trace = CapturedTrace(
            trace_id=tid,
            source_format="sitrep",
            harness=str(rec.get("harness") or rec.get("agent") or meta.get("provider") or ""),
            model=str(rec.get("model") or rec.get("model_name") or meta.get("model") or ""),
            task_id=str(rec.get("task_id") or rec.get("task") or meta.get("project") or ""),
            passed=passed,
            reward=reward,
            acl_scope=_resolve_acl_scope(
                rec.get("acl_scope", acl_by_sid.get(tid)), default_acl_scope
            ),
            weight_eligible=_resolve_weight_eligible(
                rec.get("weight_eligible", elig_by_sid.get(tid)), default_weight_eligible
            ),
            turns=tuple(_turns_from_message_dicts(raw_seq)),
            metadata=meta,
        )
        traces.append(sanitize_trace(trace)[0])
    return traces


def _parse_claude_code(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        CapturedTrace,
        _resolve_acl_scope,
        _resolve_weight_eligible,
        _turns_from_message_dicts,
        sanitize_trace,
    )

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if str(rec.get("type") or "").strip().lower() in ("user", "assistant", "system"):
            grouped.setdefault(
                str(rec.get("sessionId") or rec.get("session_id") or path.stem), []
            ).append(rec)
    traces: list[CapturedTrace] = []
    for sid, items in grouped.items():
        raw_msgs: list[Mapping[str, Any]] = []
        model = cwd = task_id = ""
        for item in items:
            msg = item.get("message")
            if isinstance(msg, Mapping):
                model = model or str(msg.get("model") or "")
                raw_msgs.append({"role": msg.get("role") or item.get("type"), **dict(msg)})
            elif "content" in item:
                raw_msgs.append({"role": item.get("type"), "content": item.get("content")})
            cwd = cwd or str(item.get("cwd") or "")
            task_id = task_id or str(item.get("task_id") or "")
        trace = CapturedTrace(
            trace_id=sid,
            source_format="claude_code",
            harness="claude_code",
            model=model,
            task_id=task_id,
            acl_scope=_resolve_acl_scope(None, default_acl_scope),
            weight_eligible=_resolve_weight_eligible(None, default_weight_eligible),
            turns=tuple(_turns_from_message_dicts(raw_msgs)),
            metadata={"cwd": cwd} if cwd else {},
        )
        traces.append(sanitize_trace(trace)[0])
    return traces


def _parse_codex_tool_output(raw_output: Any) -> tuple[str, int | None]:
    from actuator.harness.traces import (
        _as_optional_int,
        _extract_content_text,
        _infer_exit_code,
        _parse_json_if_str,
    )

    parsed = _parse_json_if_str(raw_output)
    if isinstance(parsed, Mapping):
        meta = parsed.get("metadata") if isinstance(parsed.get("metadata"), Mapping) else {}
        return str(parsed.get("output") or parsed.get("stdout") or ""), _as_optional_int(
            meta.get("exit_code", parsed.get("exit_code"))
        )
    text = _extract_content_text(raw_output)
    return text, _infer_exit_code(text)


def _parse_codex(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        CapturedTrace,
        ToolCallRecord,
        TraceTurn,
        _extract_content_text,
        _normalize_arguments,
        _normalize_role,
        _resolve_acl_scope,
        _resolve_weight_eligible,
        sanitize_trace,
    )

    session_id = path.stem
    model = ""
    cwd = ""
    task_id = ""
    has_resp = any(
        str(r.get("type") or "")
        in (
            "response_item",
            "message",
            "function_call",
            "function_call_output",
            "custom_tool_call",
            "custom_tool_call_output",
        )
        for r in records
    )
    turns: list[TraceTurn] = []
    call_names: dict[str, str] = {}
    pending_r: list[str] = []

    for rec in records:
        rtype = str(rec.get("type") or "").strip().lower()
        p = rec.get("payload") if isinstance(rec.get("payload"), Mapping) else rec
        if rtype in ("session_meta", "turn_context"):
            session_id = str(p.get("id") or session_id) if rtype == "session_meta" else session_id
            model = str(p.get("model") or model)
            cwd = str(p.get("cwd") or cwd)
            task_id = str(p.get("task_id") or task_id) if rtype == "session_meta" else task_id
            continue
        itype = str(p.get("type") or rtype).strip().lower()
        if rtype == "response_item" or itype in (
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
            "custom_tool_call",
            "custom_tool_call_output",
        ):
            if itype == "reasoning":
                rtxt = _extract_content_text(
                    p["summary"]
                    if isinstance(p.get("summary"), list)
                    else (p.get("content") or p.get("text"))
                )
                if rtxt.strip():
                    pending_r.append(rtxt.strip())
            elif itype == "message":
                role = _normalize_role(p.get("role"))
                reason = "\n".join(pending_r) if (role == "assistant" and pending_r) else ""
                if role == "assistant":
                    pending_r.clear()
                turns.append(
                    TraceTurn(
                        role=role, content=_extract_content_text(p.get("content")), reasoning=reason
                    )
                )
            else:
                if itype in ("function_call", "custom_tool_call") and (
                    name := str(p.get("name") or "").strip()
                ):
                    cid = str(p.get("call_id") or p.get("id") or f"call_{len(turns)}")
                    tc = ToolCallRecord(
                        name=name,
                        arguments=_normalize_arguments(p.get("arguments", p.get("input", {}))),
                        call_id=cid,
                    )
                    call_names[cid] = name
                    extra_r = "\n".join(pending_r)
                    pending_r.clear()
                    if turns and turns[-1].role == "assistant":
                        prev = turns[-1]
                        turns[-1] = _dc_replace(
                            prev,
                            tool_calls=(*prev.tool_calls, tc),
                            reasoning=f"{prev.reasoning}\n{extra_r}".strip()
                            if extra_r
                            else prev.reasoning,
                        )
                    else:
                        turns.append(
                            TraceTurn(
                                role="assistant", content="", tool_calls=(tc,), reasoning=extra_r
                            )
                        )
                elif itype in ("function_call_output", "custom_tool_call_output"):
                    cid = str(p.get("call_id") or p.get("id") or "")
                    otxt, ec = _parse_codex_tool_output(p.get("output"))
                    turns.append(
                        TraceTurn(
                            role="tool",
                            content=otxt,
                            tool_call_id=cid,
                            tool_name=str(p.get("name") or call_names.get(cid, "")),
                            exit_code=ec,
                            is_error=bool(p.get("is_error", False)) or (ec is not None and ec != 0),
                        )
                    )
        else:
            if (rtype == "event_msg") and (not has_resp):
                ev = str(p.get("type") or "").strip().lower()
                if ev in ("user_message", "agent_message"):
                    turns.append(
                        TraceTurn(
                            role="user" if ev == "user_message" else "assistant",
                            content=_extract_content_text(p.get("message")),
                        )
                    )

    trace = CapturedTrace(
        trace_id=session_id,
        source_format="codex",
        harness="codex",
        model=model,
        task_id=task_id,
        acl_scope=_resolve_acl_scope(None, default_acl_scope),
        weight_eligible=_resolve_weight_eligible(None, default_weight_eligible),
        turns=tuple(turns),
        metadata={"cwd": cwd} if cwd else {},
    )
    return [sanitize_trace(trace)[0]]


def _parse_opencode(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        CapturedTrace,
        ToolCallRecord,
        TraceTurn,
        _as_optional_bool,
        _as_optional_float,
        _as_optional_int,
        _extract_content_text,
        _infer_exit_code,
        _normalize_arguments,
        _normalize_role,
        _resolve_acl_scope,
        _resolve_weight_eligible,
        sanitize_trace,
    )

    traces: list[CapturedTrace] = []
    for idx, rec in enumerate(records):
        messages = rec.get("messages")
        if not isinstance(messages, list):
            continue
        info = rec.get("info") if isinstance(rec.get("info"), Mapping) else {}
        model = str(info.get("modelID") or info.get("model") or "")
        turns: list[TraceTurn] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            minfo = msg.get("info") if isinstance(msg.get("info"), Mapping) else msg
            if not model and minfo.get("modelID"):
                prov = str(minfo.get("providerID") or "").strip()
                mid = str(minfo["modelID"]).strip()
                model = f"{prov}/{mid}" if prov else mid
            parts = msg.get("parts") if isinstance(msg.get("parts"), list) else []
            t_parts = (
                [_extract_content_text(msg.get("content"))]
                if (not parts and "content" in msg)
                else []
            )
            r_parts = []
            tcalls = []
            tool_turns = []
            for pi, part in enumerate(parts):
                if not isinstance(part, Mapping):
                    continue
                pt = str(part.get("type") or "").strip().lower()
                if pt == "text":
                    t_parts.append(str(part.get("text") or ""))
                else:
                    if pt in ("reasoning", "thinking") and (
                        r := str(part.get("text") or part.get("thinking") or "")
                    ):
                        r_parts.append(r)
                    elif pt in ("tool", "tool-invocation", "tool_call"):
                        st = part.get("state") if isinstance(part.get("state"), Mapping) else {}
                        tname = str(part.get("tool") or part.get("name") or "").strip()
                        cid = str(part.get("callID") or part.get("id") or f"call_{pi}")
                        sm = st.get("metadata") if isinstance(st.get("metadata"), Mapping) else {}
                        status = str(st.get("status") or "").strip().lower()
                        out = st.get("output")
                        err = st.get("error")
                        ttxt = str(out) if out is not None and str(out) != "" else str(err or "")
                        ec = _as_optional_int(
                            sm.get("exit", sm.get("exit_code", st.get("exit_code")))
                        )
                        ec = _infer_exit_code(ttxt) if ec is None else ec
                        is_err = status == "error" or bool(err) or (ec is not None and ec != 0)
                        if tname:
                            tcalls.append(
                                ToolCallRecord(
                                    name=tname,
                                    arguments=_normalize_arguments(
                                        st.get("input", part.get("input", {}))
                                    ),
                                    call_id=cid,
                                    output=ttxt or None,
                                    exit_code=ec,
                                    is_error=is_err,
                                )
                            )
                        if status in ("completed", "error") or ttxt:
                            tool_turns.append(
                                TraceTurn(
                                    role="tool",
                                    content=ttxt,
                                    tool_call_id=cid,
                                    tool_name=tname,
                                    exit_code=ec,
                                    is_error=is_err,
                                )
                            )
            turns.append(
                TraceTurn(
                    role=_normalize_role(minfo.get("role")),
                    content="\n".join(p for p in t_parts if p),
                    tool_calls=tuple(tcalls),
                    reasoning="\n".join(r for r in r_parts if r),
                )
            )
            turns.extend(tool_turns)
        meta = {
            **({"cwd": str(info["directory"])} if info.get("directory") else {}),
            **({"title": str(info["title"])} if info.get("title") else {}),
        }
        trace = CapturedTrace(
            trace_id=str(info.get("id") or rec.get("id") or f"{path.stem}_{idx}"),
            source_format="opencode",
            harness="opencode",
            model=model,
            task_id=str(rec.get("task_id") or info.get("task_id") or ""),
            passed=_as_optional_bool(rec.get("passed")),
            reward=_as_optional_float(rec.get("reward")),
            acl_scope=_resolve_acl_scope(rec.get("acl_scope"), default_acl_scope),
            weight_eligible=_resolve_weight_eligible(
                rec.get("weight_eligible"), default_weight_eligible
            ),
            turns=tuple(turns),
            metadata=meta,
        )
        traces.append(sanitize_trace(trace)[0])
    return traces


def _parse_pi_hermes_session(
    records: Sequence[Mapping[str, Any]],
    default_sid: str,
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> Any:
    from actuator.harness.traces import (
        CapturedTrace,
        _as_optional_bool,
        _as_optional_float,
        _merge_acl_scopes,
        _merge_weight_eligible,
        _turns_from_message_dicts,
        sanitize_trace,
    )

    session_id = default_sid
    harness = "pi"
    model = ""
    cwd = ""
    task_id = ""
    passed = reward = None
    acls = []
    eligs = []
    raw_msgs = []
    has_raw_role = False
    for rec in records:
        rtype = str(rec.get("type") or "").strip().lower()
        cand_h = str(rec.get("harness") or rec.get("agent") or "").strip().lower()
        if cand_h in (
            "pi",
            "hermes",
        ):
            harness = cand_h
        _collect_acl_elig(rec, acls, eligs)
        passed = _as_optional_bool(rec.get("passed")) if rec.get("passed") is not None else passed
        reward = _as_optional_float(rec.get("reward")) if rec.get("reward") is not None else reward
        task_id = task_id or str(rec.get("task_id") or "")
        if rtype in ("session", "session_start"):
            session_id = str(
                rec.get("session_id") or rec.get("trace_id") or rec.get("id") or session_id
            )
            cwd = str(rec.get("cwd") or cwd)
            model = str(rec.get("model") or rec.get("modelId") or model)
        elif rtype == "model_change":
            prov = str(rec.get("provider") or "").strip()
            mid = str(rec.get("modelId") or rec.get("model") or "").strip()
            model = (f"{prov}/{mid}" if prov else mid) if mid else model
        elif rtype in ("message", "turn") and isinstance(rec.get("message"), Mapping):
            msg = dict(rec["message"])
            for rk in ("raw_redacted_count", "redacted_count", "truncated"):
                if rec.get(rk) and not msg.get(rk):
                    msg[rk] = rec[rk]
            model = model or (str(msg["model"]) if rtype == "message" and msg.get("model") else "")
            raw_msgs.append(msg)
        elif isinstance(rec.get("messages"), list):
            harness = str(rec.get("harness") or rec.get("agent") or "hermes")
            session_id = str(rec.get("session_id") or rec.get("trace_id") or session_id)
            model = str(rec.get("model") or model)
            raw_msgs.extend(m for m in rec["messages"] if isinstance(m, Mapping))
        elif "role" in rec:
            has_raw_role = True
            if not any(r.get("type") in ("session", "model_change") for r in records[:5]):
                harness = str(rec.get("harness") or rec.get("agent") or "hermes")
            raw_msgs.append(rec)
    if has_raw_role:
        _validate_idless_turns(raw_msgs, f"{path} (session {session_id})")
    trace = CapturedTrace(
        trace_id=session_id,
        source_format="pi_hermes",
        harness=harness,
        model=model,
        task_id=task_id,
        passed=passed,
        reward=reward,
        acl_scope=_merge_acl_scopes(
            acls, default_acl_scope, context=f"{path} (session {session_id})"
        ),
        weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
        turns=tuple(_turns_from_message_dicts(raw_msgs)),
        metadata={"cwd": cwd} if cwd else {},
    )
    return sanitize_trace(trace)[0]


def _parse_pi_hermes(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    _, grouped = _group_session_records(records, path, separate_standalone=False)
    return [
        _parse_pi_hermes_session(
            items,
            sid,
            path,
            default_acl_scope=default_acl_scope,
            default_weight_eligible=default_weight_eligible,
        )
        for sid, items in grouped.items()
    ]
