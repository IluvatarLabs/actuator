"""Proxy SQLite/JSONL capture parsers and session grouping helpers for :mod:`actuator.harness.traces`."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.proxy.store import reconstruct_turn_branches

_WRAPPED_TURN_KEYS = (
    "turn_id",
    "parent_turn_id",
    "timestamp",
    "acl_scope",
    "weight_eligible",
    "redacted_count",
    "raw_redacted_count",
    "truncated",
    "tool_calls",
    "tool_call_id",
    "tool_name",
    "name",
    "exit_code",
    "is_error",
    "reasoning",
    "reasoning_content",
    "role",
    "content",
    "token_ids",
    "output_token_ids",
    "completion_token_ids",
    "logprobs",
    "output_logprobs",
    "prompt_token_ids",
)


def _extract_request_messages(req_obj: Mapping[str, Any]) -> list[Any]:
    from actuator.harness.traces import _extract_content_text, _turns_from_message_dicts

    raw_msgs: list[dict[str, Any]] = []
    sys_val = req_obj.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        raw_msgs.append({"role": "system", "content": sys_val})
    else:
        if isinstance(sys_val, list):
            sys_text = _extract_content_text(sys_val)
            if sys_text.strip():
                raw_msgs.append({"role": "system", "content": sys_text})
    if isinstance(req_obj.get("messages"), list):
        raw_msgs.extend(m for m in req_obj["messages"] if isinstance(m, Mapping))
    elif isinstance(req_obj.get("input"), list):
        raw_msgs.extend(
            dict(it) for it in req_obj["input"] if isinstance(it, Mapping) and "role" in it
        )
    elif isinstance(req_obj.get("input"), str):
        raw_msgs.append({"role": "user", "content": req_obj["input"]})
    return _turns_from_message_dicts(raw_msgs)


def _extract_openai_logprobs(raw: Any) -> tuple[float, ...]:
    from actuator.harness.traces import _as_float_tuple, _as_optional_float

    if isinstance(raw, Mapping) and isinstance(raw.get("content"), list):
        return tuple(
            val
            for e in raw["content"]
            if isinstance(e, Mapping) and (val := _as_optional_float(e.get("logprob"))) is not None
        )
    return _as_float_tuple(raw)


def _extract_response_turn(
    resp_obj: Mapping[str, Any],
    *,
    token_ids: tuple[int, ...] = (),
    logprobs: tuple[float, ...] = (),
    prompt_token_ids: tuple[int, ...] = (),
    drop_tokens: bool = False,
    redacted_count: int = 0,
) -> Any | None:
    from actuator.harness.traces import (
        TraceTurn,
        _as_float_tuple,
        _as_int_tuple,
        _turns_from_message_dicts,
    )

    choices = resp_obj.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        ch = choices[0]
        msg = ch.get("message") if isinstance(ch.get("message"), Mapping) else {}
        parsed = _turns_from_message_dicts([{"role": "assistant", **dict(msg)}])
        if parsed:
            base = parsed[0]
            toks = (
                ()
                if drop_tokens
                else (
                    token_ids
                    or _as_int_tuple(
                        ch.get("token_ids")
                        or resp_obj.get("token_ids")
                        or resp_obj.get("output_token_ids")
                    )
                )
            )
            pids = (
                ()
                if drop_tokens
                else (
                    prompt_token_ids
                    or _as_int_tuple(resp_obj.get("prompt_token_ids") or ch.get("prompt_token_ids"))
                )
            )
            lps = (
                ()
                if drop_tokens
                else (
                    logprobs
                    or _extract_openai_logprobs(ch.get("logprobs"))
                    or _as_float_tuple(resp_obj.get("logprobs"))
                )
            )
            return TraceTurn(
                role="assistant",
                content=base.content,
                tool_calls=base.tool_calls,
                reasoning=base.reasoning,
                token_ids=toks,
                logprobs=lps,
                prompt_token_ids=pids,
                redacted_count=max(base.redacted_count, redacted_count),
                metadata=base.metadata,
            )
    if resp_obj.get("role") == "assistant" or isinstance(resp_obj.get("content"), list):
        parsed = _turns_from_message_dicts(
            [{"role": "assistant", "content": resp_obj.get("content", "")}]
        )
        if parsed:
            base = parsed[0]
            return TraceTurn(
                role="assistant",
                content=base.content,
                tool_calls=base.tool_calls,
                reasoning=base.reasoning,
                token_ids=()
                if drop_tokens
                else (token_ids or _as_int_tuple(resp_obj.get("token_ids"))),
                logprobs=()
                if drop_tokens
                else (logprobs or _as_float_tuple(resp_obj.get("logprobs"))),
                prompt_token_ids=()
                if drop_tokens
                else (prompt_token_ids or _as_int_tuple(resp_obj.get("prompt_token_ids"))),
                redacted_count=max(base.redacted_count, redacted_count),
            )
    return None


def _merge_proxy_roundtrip_turns(roundtrips: Sequence[tuple[list[Any], Any | None]]) -> list[Any]:
    merged: list[Any] = []
    key = lambda t: (
        t.role,
        t.content,
        tuple((tc.name, json.dumps(tc.arguments, sort_keys=True)) for tc in t.tool_calls),
    )
    for req_turns, resp_turn in roundtrips:
        if not merged:
            merged.extend(req_turns)
        else:
            ek = [key(t) for t in merged]
            rk = [key(t) for t in req_turns]
            m = 0
            while m < min(len(ek), len(rk)) and ek[m] == rk[m]:
                m += 1
            merged.extend(req_turns[m:])
        if resp_turn is not None:
            merged.append(resp_turn)
    return merged


def _branch_entries_to_turns(branch: Sequence[Mapping[str, Any]]) -> list[Any]:
    from actuator.harness.traces import _turns_from_message_dicts

    turns: list[Any] = []
    rt_buf: list[tuple[list[Any], Any | None]] = []
    msg_buf: list[Mapping[str, Any]] = []
    for e in branch:
        if "raw_msg" in e:
            if rt_buf:
                turns.extend(_merge_proxy_roundtrip_turns(rt_buf))
                rt_buf.clear()
            msg_buf.append(e["raw_msg"])
        else:
            if msg_buf:
                turns.extend(_turns_from_message_dicts(msg_buf))
                msg_buf.clear()
            rt_buf.append((e["req"], e["resp"]))
    if msg_buf:
        turns.extend(_turns_from_message_dicts(msg_buf))
    if rt_buf:
        turns.extend(_merge_proxy_roundtrip_turns(rt_buf))
    return turns


def _build_proxy_branch_traces(
    entries: Sequence[Mapping[str, Any]],
    *,
    base_tid: str,
    source_format: str,
    context: str,
    acl_scope: str,
    weight_eligible: bool,
    defaults: Mapping[str, Any],
) -> list[Any]:
    from actuator.harness.traces import CapturedTrace, sanitize_trace

    if not entries:
        trace = CapturedTrace(
            trace_id=base_tid,
            source_format=source_format,
            harness=defaults["harness"],
            model=defaults["model"],
            task_id=defaults["task_id"],
            passed=defaults["passed"],
            reward=defaults["reward"],
            acl_scope=acl_scope,
            weight_eligible=weight_eligible,
            turns=(),
            metadata=dict(defaults["meta"]),
        )
        return [sanitize_trace(trace)[0]]
    try:
        branches = reconstruct_turn_branches(
            entries,
            get_turn_id=lambda e: e.get("turn_id"),
            get_parent_id=lambda e: e.get("parent_turn_id"),
            context=context,
        )
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None

    multi = len(branches) > 1
    out = []
    for bi, branch in enumerate(branches):
        turns = _branch_entries_to_turns(branch)
        b_meta = dict(defaults["meta"])
        b_harness = defaults["harness"]
        b_model = defaults["model"]
        b_task = defaults["task_id"]
        b_passed = defaults["passed"]
        b_reward = defaults["reward"]
        for e in branch:
            if isinstance(e.get("meta"), Mapping):
                b_meta.update(e["meta"])
            b_harness = b_harness or str(e.get("harness") or "")
            b_model = b_model or str(e.get("model") or "")
            b_task = b_task or str(e.get("task_id") or "")
            b_passed = e["passed"] if e.get("passed") is not None else b_passed
            b_reward = e["reward"] if e.get("reward") is not None else b_reward
        leaf_id = str(branch[-1].get("turn_id") or "")
        if multi:
            b_meta.update(
                source_session_id=base_tid,
                branch_leaf_turn_id=leaf_id,
                branch_index=bi + 1,
                branch_count=len(branches),
            )
        trace = CapturedTrace(
            trace_id=f"{base_tid}#{leaf_id}" if (multi and leaf_id) else base_tid,
            source_format=source_format,
            harness=b_harness,
            model=b_model,
            task_id=b_task,
            passed=b_passed,
            reward=b_reward,
            acl_scope=acl_scope,
            weight_eligible=weight_eligible,
            turns=tuple(turns),
            metadata=b_meta,
        )
        out.append(sanitize_trace(trace)[0])
    return out


def _extract_proxy_tokens(
    row: Mapping[str, Any], *, drop_tokens: bool
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    from actuator.harness.traces import _as_float_tuple, _as_int_tuple

    if drop_tokens:
        return (), (), ()
    tok_ids = _as_int_tuple(
        row.get("completion_token_ids_json")
        or row.get("completion_token_ids")
        or row.get("token_ids_json")
        or row.get("token_ids")
        or row.get("output_token_ids_json")
        or row.get("output_token_ids")
    )
    p_ids = _as_int_tuple(row.get("prompt_token_ids_json") or row.get("prompt_token_ids"))
    lps = _as_float_tuple(
        row.get("logprobs_json") or row.get("output_logprobs_json") or row.get("logprobs")
    )
    return tok_ids, p_ids, lps


def _mark_redacted_tail(req_turns: list[Any], redacted_count: int) -> None:
    if redacted_count > 0 and req_turns:
        last = req_turns[-1]
        req_turns[-1] = _dc_replace(
            last,
            token_ids=(),
            logprobs=(),
            prompt_token_ids=(),
            redacted_count=max(last.redacted_count, redacted_count),
        )


def _parse_proxy_sqlite_row(
    td: Mapping[str, Any], tmeta: dict[str, Any], entries: list[dict[str, Any]]
) -> None:
    from actuator.harness.traces import (
        TraceTurn,
        _as_optional_bool,
        _as_optional_float,
        _as_optional_int,
        _parse_json_if_str,
        _parse_openai_tool_calls,
        _turns_from_message_dicts,
    )

    redacted = (
        _as_optional_int(td.get("raw_redacted_count"))
        or _as_optional_int(td.get("redacted_count"))
        or 0
    )
    truncated = bool(_as_optional_bool(td.get("truncated")))
    drop = redacted > 0 or truncated
    common = {
        "turn_id": td.get("turn_id") if td.get("turn_id") is not None else tmeta.get("turn_id"),
        "parent_turn_id": td.get("parent_turn_id")
        if td.get("parent_turn_id") is not None
        else tmeta.get("parent_turn_id"),
        "model": str(td.get("model") or ""),
        "task_id": str(tmeta.get("task_id") or ""),
        "passed": _as_optional_bool(tmeta.get("passed"))
        if tmeta.get("passed") is not None
        else None,
        "reward": _as_optional_float(tmeta.get("reward"))
        if tmeta.get("reward") is not None
        else None,
        "meta": tmeta,
    }
    if td.get("role") is not None:
        msg: dict[str, Any] = {
            "role": td.get("role"),
            "content": td.get("content") or "",
            "tool_calls": td.get("tool_calls_json") or td.get("tool_calls"),
            "tool_call_id": td.get("tool_call_id") or "",
            "tool_name": td.get("tool_name") or td.get("name") or "",
            "exit_code": td.get("exit_code"),
            "is_error": td.get("is_error"),
            "reasoning": td.get("reasoning") or td.get("reasoning_text") or "",
            "raw_redacted_count": redacted,
            "truncated": truncated,
            "token_ids": None
            if drop
            else (
                td.get("token_ids_json")
                or td.get("token_ids")
                or td.get("output_token_ids_json")
                or td.get("output_token_ids")
                or td.get("completion_token_ids_json")
            ),
            "logprobs": None
            if drop
            else (td.get("logprobs_json") or td.get("output_logprobs_json") or td.get("logprobs")),
            "prompt_token_ids": None
            if drop
            else (td.get("prompt_token_ids_json") or td.get("prompt_token_ids")),
            **({"metadata": tmeta} if tmeta else {}),
        }
        entries.append({**common, "raw_msg": msg})
        return

    tok_ids, p_ids, lps = _extract_proxy_tokens(td, drop_tokens=drop)
    req_turns: list[Any] | None = None
    resp_turn: Any | None = None
    if any(td.get(k) is not None for k in ("messages_json", "assistant_text", "tool_calls_json")):
        raw_req = _parse_json_if_str(td.get("messages_json"))
        req_turns = (
            _turns_from_message_dicts(raw_req)
            if isinstance(raw_req, Sequence) and not isinstance(raw_req, (str, bytes))
            else []
        )
        asst_text = str(td.get("assistant_text") or "")
        asst_reason = str(td.get("reasoning_text") or td.get("reasoning") or "")
        asst_tcs = _parse_openai_tool_calls(td.get("tool_calls_json"))
        resp_turn = (
            TraceTurn(
                role="assistant",
                content=asst_text,
                tool_calls=tuple(asst_tcs),
                token_ids=tok_ids,
                logprobs=lps,
                prompt_token_ids=p_ids,
                reasoning=asst_reason,
                redacted_count=redacted,
                metadata=tmeta,
            )
            if (asst_text or asst_tcs or asst_reason or tok_ids)
            else None
        )
    else:
        req_keys = ("request_json", "request_body_json", "request_body", "request")
        resp_keys = ("response_json", "response_body_json", "response_body", "response")
        if any(td.get(k) is not None for k in (*req_keys, *resp_keys)):
            req_raw = _parse_json_if_str(
                next((td[k] for k in req_keys if td.get(k) is not None), None)
            )
            resp_raw = _parse_json_if_str(
                next((td[k] for k in resp_keys if td.get(k) is not None), None)
            )
            req_turns = _extract_request_messages(req_raw) if isinstance(req_raw, Mapping) else []
            resp_turn = (
                _extract_response_turn(
                    resp_raw,
                    token_ids=tok_ids,
                    logprobs=lps,
                    prompt_token_ids=p_ids,
                    drop_tokens=drop,
                    redacted_count=redacted,
                )
                if isinstance(resp_raw, Mapping)
                else None
            )
    if req_turns is not None:
        if resp_turn is None:
            _mark_redacted_tail(req_turns, redacted)
        entries.append({**common, "req": req_turns, "resp": resp_turn})


def _parse_proxy_sqlite(
    path: Path, *, default_acl_scope: str, default_weight_eligible: bool
) -> list[Any]:
    from actuator.harness.traces import (
        _as_optional_bool,
        _as_optional_float,
        _merge_acl_scopes,
        _merge_weight_eligible,
        _parse_json_if_str,
    )

    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    except sqlite3.Error:
        conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "sessions" not in tables or "turns" not in tables:
            raise ActuatorRefusal(
                (
                    f"{path}: SQLite database is missing required 'sessions' and 'turns' "
                    f"tables (found: {sorted(tables)})."
                ),
                code="refused",
            )
        s_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
        t_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
        sid_col = next((c for c in ("session_id", "id", "trace_id") if c in s_cols), None)
        fk_col = next((c for c in ("session_id", "trace_id") if c in t_cols), None)
        if not sid_col or not fk_col:
            raise ActuatorRefusal(
                f"{path}: cannot link 'sessions' and 'turns' tables (missing session_id column).",
                code="refused",
            )
        order_col = next(
            (c for c in ("turn_idx", "turn_index", "seq", "step_idx", "id") if c in t_cols), "rowid"
        )

        traces: list[Any] = []
        for srow in conn.execute(f"SELECT * FROM sessions ORDER BY {sid_col}").fetchall():
            sd = dict(srow)
            sid = str(sd.get(sid_col) or "")
            entries: list[dict[str, Any]] = []
            acls = [sd.get("acl_scope")]
            eligs = [sd.get("weight_eligible")]
            for trow in conn.execute(
                f"SELECT * FROM turns WHERE {fk_col} = ? ORDER BY {order_col}", (sid,)
            ).fetchall():
                td = dict(trow)
                acls.append(td.get("acl_scope"))
                eligs.append(td.get("weight_eligible"))
                tm_raw = _parse_json_if_str(td.get("metadata_json") or td.get("metadata"))
                _parse_proxy_sqlite_row(
                    td, dict(tm_raw) if isinstance(tm_raw, Mapping) else {}, entries
                )

            meta_raw = _parse_json_if_str(sd.get("metadata_json") or sd.get("metadata"))
            meta = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
            base_tid = sid or f"{path.stem}_{len(traces)}"
            ctx = f"{path} (session {sid or len(traces)})"
            defaults = {
                "harness": str(sd.get("harness") or sd.get("agent") or sd.get("client") or ""),
                "model": str(sd.get("model") or sd.get("model_name") or ""),
                "task_id": str(sd.get("task_id") or sd.get("task") or meta.get("task_id") or ""),
                "passed": next(
                    (
                        v
                        for v in (
                            _as_optional_bool(sd.get("passed")),
                            _as_optional_bool(meta.get("passed")),
                        )
                        if v is not None
                    ),
                    None,
                ),
                "reward": next(
                    (
                        v
                        for v in (
                            _as_optional_float(sd.get("reward")),
                            _as_optional_float(meta.get("reward")),
                        )
                        if v is not None
                    ),
                    None,
                ),
                "meta": meta,
            }
            traces.extend(
                _build_proxy_branch_traces(
                    entries,
                    base_tid=base_tid,
                    source_format="proxy_sqlite",
                    context=ctx,
                    acl_scope=_merge_acl_scopes(acls, default_acl_scope, context=ctx),
                    weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
                    defaults=defaults,
                )
            )
        return traces
    finally:
        conn.close()


def _proxy_jsonl_entry(item: Mapping[str, Any]) -> dict[str, Any] | None:
    from actuator.harness.traces import (
        TraceTurn,
        _as_optional_bool,
        _as_optional_float,
        _as_optional_int,
        _parse_json_if_str,
        _parse_openai_tool_calls,
        _turns_from_message_dicts,
    )

    redacted = (
        _as_optional_int(item.get("raw_redacted_count"))
        or _as_optional_int(item.get("redacted_count"))
        or 0
    )
    drop = redacted > 0 or bool(_as_optional_bool(item.get("truncated")))
    tok_ids, p_ids, lps = _extract_proxy_tokens(item, drop_tokens=drop)
    req_raw = _parse_json_if_str(item.get("request") or item.get("request_json"))
    resp_raw = _parse_json_if_str(item.get("response") or item.get("response_json"))
    common = {
        "turn_id": item.get("turn_id"),
        "parent_turn_id": item.get("parent_turn_id"),
        "harness": str(item.get("harness") or item.get("agent") or ""),
        "model": str(item.get("model") or item.get("model_name") or ""),
        "task_id": str(item.get("task_id") or item.get("task") or ""),
        "passed": _as_optional_bool(item.get("passed")) if item.get("passed") is not None else None,
        "reward": _as_optional_float(item.get("reward"))
        if item.get("reward") is not None
        else None,
        "meta": dict(item["metadata"]) if isinstance(item.get("metadata"), Mapping) else {},
    }
    if isinstance(item.get("messages"), list) and any(
        k in item for k in ("assistant_text", "turn_id", "parent_turn_id", "completion_token_ids")
    ):
        asst_txt = str(item.get("assistant_text") or "")
        asst_r = str(item.get("reasoning_text") or item.get("reasoning") or "")
        asst_tcs = _parse_openai_tool_calls(item.get("tool_calls"))
        req_t = _turns_from_message_dicts(item["messages"])
        resp_t = (
            TraceTurn(
                role="assistant",
                content=asst_txt,
                tool_calls=tuple(asst_tcs),
                token_ids=tok_ids,
                logprobs=lps,
                prompt_token_ids=p_ids,
                reasoning=asst_r,
                redacted_count=redacted,
            )
            if (asst_txt or asst_tcs or asst_r or tok_ids)
            else None
        )
        if resp_t is None:
            _mark_redacted_tail(req_t, redacted)
        return {**common, "req": req_t, "resp": resp_t}
    if isinstance(req_raw, Mapping) or isinstance(resp_raw, Mapping):
        req_t = _extract_request_messages(req_raw) if isinstance(req_raw, Mapping) else []
        resp_t = (
            _extract_response_turn(
                resp_raw,
                token_ids=tok_ids,
                logprobs=lps,
                prompt_token_ids=p_ids,
                drop_tokens=drop,
                redacted_count=redacted,
            )
            if isinstance(resp_raw, Mapping)
            else None
        )
        if resp_t is None:
            _mark_redacted_tail(req_t, redacted)
        return {**common, "req": req_t, "resp": resp_t}
    msg = item.get("message")
    if isinstance(msg, Mapping):
        merged = {k: item[k] for k in _WRAPPED_TURN_KEYS if item.get(k) is not None}
        merged.update({mk: mv for mk, mv in msg.items() if mv is not None or mk not in merged})
        if drop:
            merged.update(
                raw_redacted_count=max(
                    redacted, _as_optional_int(merged.get("raw_redacted_count")) or 0
                ),
                truncated=bool(
                    _as_optional_bool(item.get("truncated"))
                    or _as_optional_bool(msg.get("truncated"))
                ),
            )
        common["model"] = common["model"] or str(msg.get("model") or "")
        common["turn_id"] = (
            common["turn_id"] if common["turn_id"] is not None else msg.get("turn_id")
        )
        common["parent_turn_id"] = (
            common["parent_turn_id"]
            if common["parent_turn_id"] is not None
            else msg.get("parent_turn_id")
        )
        return {**common, "raw_msg": merged}
    return {**common, "raw_msg": item} if "role" in item else None


def _collect_acl_elig(item: Mapping[str, Any], acls: list[Any], eligs: list[Any]) -> None:
    acls.append(item.get("acl_scope"))
    eligs.append(item.get("weight_eligible"))
    sub_m = item.get("message")
    if isinstance(sub_m, Mapping):
        acls.append(sub_m.get("acl_scope"))
        eligs.append(sub_m.get("weight_eligible"))
    if isinstance(item.get("messages"), list):
        acls.extend(m.get("acl_scope") for m in item["messages"] if isinstance(m, Mapping))
        eligs.extend(m.get("weight_eligible") for m in item["messages"] if isinstance(m, Mapping))


def _collect_record_sids(rec: Mapping[str, Any], out: set[str]) -> None:
    sid = str(rec.get("session_id") or rec.get("trace_id") or "").strip()
    if sid:
        out.add(sid)
    msg = rec.get("message")
    if isinstance(msg, Mapping):
        _collect_record_sids(msg, out)
    for key in ("messages", "turns"):
        seq = rec.get(key)
        if isinstance(seq, list):
            for item in seq:
                if isinstance(item, Mapping):
                    _collect_record_sids(item, out)


def _explicit_record_session_id(rec: Mapping[str, Any], path: Path) -> str:
    sids: set[str] = set()
    _collect_record_sids(rec, sids)
    if len(sids) > 1:
        raise ActuatorRefusal(
            f"{path}: conflicting session_id values within record ({sorted(sids)}).", code="refused"
        )
    return next(iter(sids), "")


def _group_session_records(
    records: Sequence[Mapping[str, Any]], path: Path, *, separate_standalone: bool = True
) -> tuple[list[tuple[int, Mapping[str, Any]]], dict[str, list[Mapping[str, Any]]]]:
    standalone: list[tuple[int, Mapping[str, Any]]] = []
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    unscoped: list[Mapping[str, Any]] = []
    active_sid: str | None = None
    active_clean = unnamed_hdr = False
    for idx, rec in enumerate(records):
        explicit_sid = _explicit_record_session_id(rec, path)
        is_turn_export = isinstance(rec.get("messages"), list) and any(
            k in rec
            for k in ("assistant_text", "turn_id", "parent_turn_id", "completion_token_ids")
        )
        if (
            separate_standalone
            and not is_turn_export
            and (isinstance(rec.get("turns"), list) or isinstance(rec.get("messages"), list))
        ):
            if active_sid is not None and explicit_sid != active_sid:
                active_clean = False
            standalone.append((idx, rec))
            continue
        is_hdr = str(rec.get("type") or "").strip().lower() in ("session_start", "session")
        if is_hdr:
            hdr_sid = explicit_sid or str(rec.get("id") or "").strip()
            if not hdr_sid:
                if grouped or unscoped or unnamed_hdr:
                    raise ActuatorRefusal(
                        f"{path}: ambiguous session header missing session_id/id.", code="refused"
                    )
                hdr_sid = path.stem
                unnamed_hdr = True
            elif unnamed_hdr:
                raise ActuatorRefusal(
                    (
                        f"{path}: ambiguous session header missing session_id/id in "
                        "multi-session trace."
                    ),
                    code="refused",
                )
            active_sid = hdr_sid
            active_clean = True
            grouped.setdefault(hdr_sid, []).append(rec)
        elif explicit_sid:
            if unnamed_hdr and explicit_sid != active_sid:
                raise ActuatorRefusal(
                    (
                        f"{path}: ambiguous session header missing session_id/id in "
                        "multi-session trace."
                    ),
                    code="refused",
                )
            if active_sid is not None and explicit_sid != active_sid:
                active_clean = False
            grouped.setdefault(explicit_sid, []).append(rec)
        elif active_sid is not None:
            if not active_clean:
                raise ActuatorRefusal(
                    (
                        f"{path}: ambiguous session ownership for turn without session_id "
                        "after interleaved sessions."
                    ),
                    code="refused",
                )
            grouped[active_sid].append(rec)
        else:
            unscoped.append(rec)
    if unscoped:
        if grouped or standalone:
            raise ActuatorRefusal(
                (
                    f"{path}: ambiguous session ownership for turn(s) without session_id in "
                    "multi-session trace."
                ),
                code="refused",
            )
        grouped[path.stem] = unscoped
    return standalone, grouped


def _parse_proxy_jsonl(
    records: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    default_acl_scope: str,
    default_weight_eligible: bool,
) -> list[Any]:
    from actuator.harness.traces import (
        _as_optional_bool,
        _as_optional_float,
        _merge_acl_scopes,
        _merge_weight_eligible,
    )

    traces: list[Any] = []
    standalone, grouped = _group_session_records(records, path, separate_standalone=True)
    for idx, rec in standalone:
        raw_turns = rec["turns"] if isinstance(rec.get("turns"), list) else rec["messages"]
        acls = [rec.get("acl_scope")]
        eligs = [rec.get("weight_eligible")]
        for m in raw_turns:
            if isinstance(m, Mapping):
                _collect_acl_elig(m, acls, eligs)
        tid = str(
            rec.get("trace_id") or rec.get("session_id") or rec.get("id") or f"{path.stem}_{idx}"
        )
        ctx = f"{path} (trace {tid})"
        defaults = {
            "harness": str(rec.get("harness") or rec.get("agent") or ""),
            "model": str(rec.get("model") or rec.get("model_name") or ""),
            "task_id": str(rec.get("task_id") or rec.get("task") or ""),
            "passed": _as_optional_bool(rec.get("passed")),
            "reward": _as_optional_float(rec.get("reward")),
            "meta": dict(rec["metadata"]) if isinstance(rec.get("metadata"), Mapping) else {},
        }
        entries = [
            e
            for m in raw_turns
            if isinstance(m, Mapping) and (e := _proxy_jsonl_entry(m)) is not None
        ]
        traces.extend(
            _build_proxy_branch_traces(
                entries,
                base_tid=tid,
                source_format="proxy_jsonl",
                context=ctx,
                acl_scope=_merge_acl_scopes(acls, default_acl_scope, context=ctx),
                weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
                defaults=defaults,
            )
        )

    for sid, items in grouped.items():
        entries = []
        acls = []
        eligs = []
        defaults: dict[str, Any] = {
            "harness": "",
            "model": "",
            "task_id": "",
            "passed": None,
            "reward": None,
            "meta": {},
        }
        for item in items:
            _collect_acl_elig(item, acls, eligs)
            if str(item.get("type") or "").strip().lower() in ("session_start", "session"):
                defaults["harness"] = defaults["harness"] or str(
                    item.get("harness") or item.get("agent") or ""
                )
                defaults["model"] = defaults["model"] or str(
                    item.get("model") or item.get("modelId") or ""
                )
                defaults["task_id"] = defaults["task_id"] or str(
                    item.get("task_id") or item.get("task") or ""
                )
                defaults["passed"] = (
                    _as_optional_bool(item.get("passed"))
                    if item.get("passed") is not None
                    else defaults["passed"]
                )
                defaults["reward"] = (
                    _as_optional_float(item.get("reward"))
                    if item.get("reward") is not None
                    else defaults["reward"]
                )
                if item.get("cwd"):
                    defaults["meta"]["cwd"] = str(item["cwd"])
                continue
            entry = _proxy_jsonl_entry(item)
            if entry is not None:
                entries.append(entry)
        ctx = f"{path} (session {sid})"
        traces.extend(
            _build_proxy_branch_traces(
                entries,
                base_tid=sid or str(items[0].get("id") or path.stem),
                source_format="proxy_jsonl",
                context=ctx,
                acl_scope=_merge_acl_scopes(acls, default_acl_scope, context=ctx),
                weight_eligible=_merge_weight_eligible(eligs, default_weight_eligible),
                defaults=defaults,
            )
        )
    return traces
