"""Canonical OTEL trace parser plus SITREP stream reconstruction and data-trace importer."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.harness._traces_records_otel import (
    _GENAI_PROMPT_RE as _GENAI_PROMPT_RE,
    _GENAI_TC_RE as _GENAI_TC_RE,
    _OI_MSG_RE as _OI_MSG_RE,
    _OI_TC_RE as _OI_TC_RE,
    _OTEL_ATTR_PREFIXES as _OTEL_ATTR_PREFIXES,
    _extract_otel_event_turns as _extract_otel_event_turns,
    _extract_otel_parts as _extract_otel_parts,
    _extract_otel_span_turns as _extract_otel_span_turns,
    _first_str_attr as _first_str_attr,
    _flatten_otel_attributes as _flatten_otel_attributes,
    _is_otel_record as _is_otel_record,
    _iter_otel_spans as _iter_otel_spans,
    _merge_otel_span_turns as _merge_otel_span_turns,
    _merge_richer_turn as _merge_richer_turn,
    _otel_turns_match as _otel_turns_match,
    _parse_otel as _parse_otel,
    _turns_from_indexed_otel as _turns_from_indexed_otel,
    _turns_from_otel_structured as _turns_from_otel_structured,
    _unwrap_otlp_any_value as _unwrap_otlp_any_value,
)
from actuator.io.atomic import atomic_write_bytes, iter_jsonl_text_numbered
from actuator.net.redact import redact_text as _net_redact_text

TRACE_SCHEMA = "actuator.agent-traces/v1"

_PASS_STATUSES = frozenset({"passed", "pass", "success", "succeeded", "ok", "completed_ok"})
_FAIL_STATUSES = frozenset(
    {
        "failed",
        "fail",
        "failure",
        "error",
        "errored",
        "timeout",
        "timed_out",
        "rejected",
        "cancelled",
        "aborted",
    }
)
_ROLE_NORMALIZE = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "model": "assistant",
    "gpt": "assistant",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}
_PROVIDER_KEY_MAP = {
    "email": "email",
    "ssn": "ssn",
    "credit_card": "credit_card",
    "phone": "phone",
    "api_secret": "api_key",
    "api_key": "api_key",
    "private_key": "private_key",
    "bearer_token": "bearer_token",
}
_OUTCOME_NESTED_KEYS = (
    "verifier",
    "evaluation",
    "eval",
    "result",
    "outcome",
    "metrics",
    "result_summary",
    "metadata",
)
_SITREP_STREAM_TYPES = frozenset({"session", "row", "feedback", "issue"})
_SITREP_PASS_ENDS = frozenset({"answer", "completed", "done", "ok", "success"})
_SITREP_FAIL_ENDS = frozenset({"error", "aborted", "refusal", "failed", "timeout"})

# ---------------------------------------------------------------------------
# SITREP Stream Reconstruction & Generic Data-Trace Importer
# ---------------------------------------------------------------------------


def _load_json_file_records(file: Path, text: str) -> list[dict[str, Any]]:
    from actuator.data.rows import DataRefusal

    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise DataRefusal(f"{file}: invalid JSON: {exc}") from None
    if isinstance(parsed, list):
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, Mapping):
                raise DataRefusal(f"{file}[{idx}]: trace entry must be a JSON object")
            out.append({**dict(item), "_source_file": item.get("_source_file", file.name)})
        return out
    if isinstance(parsed, Mapping):
        turn_keys = (
            "messages",
            "trajectory",
            "request",
            "turns",
            "conversation",
            "conversations",
            "steps",
        )
        if not any(k in parsed for k in turn_keys):
            for key in ("traces", "episodes", "runs", "records", "items"):
                if isinstance(parsed.get(key), list):
                    return [
                        {**dict(it), "_source_file": it.get("_source_file", file.name)}
                        for it in parsed[key]
                        if isinstance(it, Mapping)
                    ]
        return [{**dict(parsed), "_source_file": parsed.get("_source_file", file.name)}]
    raise DataRefusal(f"{file}: expected a JSON object or array of trace objects")


def load_trace_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Read raw trace records from a JSON/JSONL/NDJSON file or directory."""
    from actuator.data.rows import DataRefusal

    path = Path(input_path).expanduser()
    if not path.exists():
        raise DataRefusal(f"{path}: trace file or directory not found")
    valid_exts = (".jsonl", ".ndjson", ".json")
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts)
        if not files:
            raise DataRefusal(f"{path}: contains no .jsonl, .ndjson, or .json trace files")
    elif path.is_file():
        if path.suffix.lower() not in valid_exts:
            raise DataRefusal(
                (
                    f"{path}: expected a .jsonl, .ndjson, or .json agent trace file, not "
                    f"{path.suffix or 'no extension'}"
                )
            )
        files = [path]
    else:
        raise DataRefusal(f"{path}: not a readable file or directory")

    records: list[dict[str, Any]] = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{file}: cannot be read as UTF-8 text: {exc}") from None
        if not text.lstrip():
            continue
        if file.suffix.lower() == ".json":
            records.extend(_load_json_file_records(file, text))
        else:
            for lineno, line in iter_jsonl_text_numbered(text):
                try:
                    parsed = json.loads(line.strip())
                except ValueError as exc:
                    raise DataRefusal(f"{file}:{lineno}: invalid JSON line: {exc}") from None
                if not isinstance(parsed, Mapping):
                    raise DataRefusal(f"{file}:{lineno}: trace line must be a JSON object")
                rec = dict(parsed)
                rec.setdefault("_source_file", file.name)
                records.append(rec)
    if not records:
        raise DataRefusal(f"{path}: contains no trace records")
    return records


def _collect_outcome_containers(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    containers: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    queue: list[tuple[Mapping[str, Any], int]] = [(record, 0)]
    while queue:
        current, depth = queue.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        containers.append(current)
        if depth < 3:
            queue.extend(
                (sub, depth + 1)
                for k in _OUTCOME_NESTED_KEYS
                if isinstance((sub := current.get(k)), Mapping)
            )
    return containers


def _extract_outcome(
    record: Mapping[str, Any], *, min_reward: float, require_pass: bool
) -> tuple[bool, float | None, str]:
    any_true = any_false = status_true = status_false = non_finite = False
    rewards: list[float] = []
    for box in _collect_outcome_containers(record):
        for k in ("passed", "success", "ok", "is_success", "solved"):
            val = box.get(k)
            if isinstance(val, bool):
                any_true = any_true or val
                any_false = any_false or not val
        for k in ("reward", "final_reward", "verifier_reward", "score"):
            val = box.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval):
                    rewards.append(fval)
                else:
                    non_finite = True
        for k in ("status", "outcome", "verdict", "result"):
            val = box.get(k)
            if isinstance(val, str):
                low = val.strip().lower()
                if low:
                    status_true = status_true or low in _PASS_STATUSES
                    status_false = status_false or low in _FAIL_STATUSES

    reward_val = min(rewards) if rewards else None
    if any_false:
        return False, reward_val, "failed_boolean_flag"
    if status_false:
        return False, reward_val, "failed_status"
    if non_finite:
        return False, reward_val, "non_finite_reward"
    if rewards and any(r < min_reward for r in rewards):
        return False, reward_val, "reward_below_threshold"
    if any_true or status_true or (rewards and all(r >= min_reward for r in rewards)):
        return True, reward_val, "passed"
    return (
        (False, reward_val, "missing_pass_signal")
        if require_pass
        else (True, reward_val, "unfiltered")
    )


def _normalize_anthropic_blocks(role: str, blocks: Sequence[Any]) -> list[dict[str, Any]]:
    text_parts = []
    tool_calls = []
    tool_results = []
    for block in blocks:
        if isinstance(block, str):
            if block.strip():
                text_parts.append(block)
            continue
        if not isinstance(block, Mapping):
            continue
        btype = str(block.get("type") or "").strip().lower()
        if btype in ("text", "output_text", "input_text"):
            val = block.get("text")
            if isinstance(val, str) and val.strip():
                text_parts.append(val)
        elif btype == "tool_use":
            raw_in = block.get("input", {})
            args_str = (
                raw_in
                if isinstance(raw_in, str)
                else json.dumps(raw_in, ensure_ascii=False, sort_keys=True)
            )
            call_obj: dict[str, Any] = {
                "type": "function",
                "function": {"name": str(block.get("name") or "").strip(), "arguments": args_str},
            }
            if block.get("id"):
                call_obj["id"] = str(block["id"])
            tool_calls.append(call_obj)
        elif btype == "tool_result":
            content = block.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(it.get("text", it)) if isinstance(it, Mapping) else str(it)
                    for it in content
                )
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            turn: dict[str, Any] = {"role": "tool", "content": content}
            if block.get("tool_use_id"):
                turn["tool_call_id"] = str(block["tool_use_id"])
            tool_results.append(turn)
    if tool_results:
        return tool_results + (
            [{"role": role, "content": "\n".join(text_parts)}] if text_parts else []
        )
    out: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
    if tool_calls and role == "assistant":
        out["tool_calls"] = tool_calls
    return [out] if (out["content"].strip() or out.get("tool_calls")) else []


def _normalize_str_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list) or not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    for call in raw_calls:
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function") if isinstance(call.get("function"), Mapping) else call
        args = fn.get("arguments", fn.get("input", "{}"))
        args_str = (
            args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, sort_keys=True)
        )
        item: dict[str, Any] = {
            "type": "function",
            "function": {"name": str(fn.get("name") or ""), "arguments": args_str},
        }
        if call.get("id"):
            item["id"] = str(call["id"])
        out.append(item)
    return out


def _normalize_turn(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_role = raw.get("role") or raw.get("from") or raw.get("speaker") or raw.get("type")
    if not isinstance(raw_role, str):
        return []
    role = _ROLE_NORMALIZE.get(raw_role.strip().lower())
    if role is None:
        return []
    content = raw.get("content", raw.get("value", raw.get("text")))
    if isinstance(content, list):
        turns = _normalize_anthropic_blocks(role, content)
        if role == "assistant":
            extra = _normalize_str_tool_calls(raw.get("tool_calls"))
            if extra:
                target = next((t for t in reversed(turns) if t.get("role") == "assistant"), None)
                if target is None:
                    turns.append({"role": "assistant", "content": "", "tool_calls": extra})
                else:
                    existing = list(target.get("tool_calls") or ())
                    seen_ids = {c.get("id") for c in existing if c.get("id")}
                    existing.extend(c for c in extra if not c.get("id") or c["id"] not in seen_ids)
                    target["tool_calls"] = existing
        if role == "tool":
            for t in turns:
                if t.get("role") == "tool":
                    if raw.get("tool_call_id") and not t.get("tool_call_id"):
                        t["tool_call_id"] = str(raw["tool_call_id"])
                    if raw.get("name") and not t.get("name"):
                        t["name"] = str(raw["name"])
        return turns
    turn: dict[str, Any] = {"role": role, "content": "" if content is None else str(content)}
    if role == "assistant":
        calls = _normalize_str_tool_calls(raw.get("tool_calls"))
        if calls:
            turn["tool_calls"] = calls
    if role == "tool":
        if raw.get("tool_call_id"):
            turn["tool_call_id"] = str(raw["tool_call_id"])
        if raw.get("name"):
            turn["name"] = str(raw["name"])
    return [turn] if (turn["content"].strip() or turn.get("tool_calls")) else []


def _extract_system_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        parts = [
            it.strip() if isinstance(it, str) else str(it.get("text") or "").strip()
            for it in value
            if isinstance(it, str)
            or (
                isinstance(it, Mapping)
                and str(it.get("type") or "text").strip().lower()
                in ("text", "input_text", "output_text")
            )
        ]
        return "\n".join(p for p in parts if p).strip() or None
    return None


def _extract_messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_turns: list[Mapping[str, Any]] = []
    req = record.get("request")
    resp = record.get("response")
    system_text = _extract_system_text(record.get("system")) or (
        _extract_system_text(req.get("system")) if isinstance(req, Mapping) else None
    )
    if isinstance(req, Mapping) and isinstance(req.get("messages"), list):
        raw_turns.extend(t for t in req["messages"] if isinstance(t, Mapping))
        if isinstance(resp, Mapping):
            choices = resp.get("choices")
            if (
                isinstance(choices, list)
                and choices
                and isinstance(choices[0], Mapping)
                and isinstance(choices[0].get("message"), Mapping)
            ):
                raw_turns.append(choices[0]["message"])
            elif isinstance(resp.get("content"), list):
                raw_turns.append({"role": "assistant", "content": resp["content"]})
    else:
        for key in ("messages", "trajectory", "turns", "conversations", "conversation", "steps"):
            val = record.get(key)
            if isinstance(val, list) and val:
                raw_turns.extend(t for t in val if isinstance(t, Mapping))
                break
        choices = record.get("choices")
        if (
            isinstance(choices, list)
            and choices
            and isinstance(choices[0], Mapping)
            and isinstance(choices[0].get("message"), Mapping)
        ):
            raw_turns.append(choices[0]["message"])
    messages = [turn for rt in raw_turns for turn in _normalize_turn(rt)]
    if system_text and (not messages or messages[0].get("role") != "system"):
        messages.insert(0, {"role": "system", "content": system_text})
    return messages


def _redact_structure(value: Any, counts: dict[str, int]) -> Any:
    if isinstance(value, str):
        masked, found = _net_redact_text(value, redact_secrets=True, redact_pii=True)
        for raw_key, n in found.items():
            canonical = _PROVIDER_KEY_MAP.get(raw_key, raw_key)
            counts[canonical] = counts.get(canonical, 0) + n
        return masked
    if isinstance(value, Mapping):
        return {
            k: (v if k in ("role", "type") else _redact_structure(v, counts))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_structure(item, counts) for item in value]
    return value


def _ms_or_iso_to_utc_iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            return None
        try:
            return datetime.fromtimestamp(f / 1000.0 if abs(f) > 1e11 else f, UTC).strftime(
                "%Y-%m-%dT%H:%M:%S.%fZ"
            )
        except (OverflowError, OSError, ValueError):
            return None
    try:
        dt = datetime.fromisoformat(str(value).strip())
        return (dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
    except ValueError:
        return None


def is_sitrep_stream(records: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if ``records`` looks like a raw SITREP NDJSON export stream."""
    if not records:
        return False
    saw_core = False
    for rec in records:
        rtype = rec.get("type")
        if rtype not in _SITREP_STREAM_TYPES:
            return False
        if rtype == "session" or (rtype == "row" and ("sessionId" in rec or "session_id" in rec)):
            saw_core = True
    return saw_core


def _build_sitrep_session_messages(
    raw_rows: list[tuple[int, Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], str | None, str | None, int, int, bool]:
    raw_rows.sort(
        key=lambda pair: (
            pair[1].get("seq") if isinstance(pair[1].get("seq"), (int, float)) else float("inf"),
            pair[1].get("t0") if isinstance(pair[1].get("t0"), (int, float)) else float("inf"),
            pair[0],
        )
    )
    messages: list[dict[str, Any]] = []
    last_end = last_model = None
    in_tok = out_tok = 0
    saw_tokens = False
    for r_idx, row in raw_rows:
        kind = str(row.get("kind") or "").strip().lower()
        tmap = row.get("text") if isinstance(row.get("text"), Mapping) else {}
        if kind == "turn":
            prompt = tmap.get("prompt")
            if isinstance(prompt, str) and prompt.strip():
                messages.append({"role": "user", "content": prompt})
            end_v = row.get("end")
            if isinstance(end_v, str) and end_v.strip():
                last_end = end_v.strip().lower()
        elif kind == "request":
            rm = row.get("model")
            if isinstance(rm, str) and rm.strip():
                last_model = rm.strip()
            toks = row.get("tokens")
            if isinstance(toks, Mapping):
                ti = toks.get("input")
                if isinstance(ti, (int, float)) and not isinstance(ti, bool):
                    in_tok = in_tok + int(ti)
                    saw_tokens = True
                to = toks.get("output")
                if isinstance(to, (int, float)) and not isinstance(to, bool):
                    out_tok = out_tok + int(to)
                    saw_tokens = True
            reply = tmap.get("message") or tmap.get("response") or tmap.get("output")
            if isinstance(reply, str) and reply.strip():
                messages.append({"role": "assistant", "content": reply})
        elif kind == "tool":
            tname = str(row.get("tool") or "tool")
            cid = str(row.get("id") or f"call_{r_idx}")
            tin = tmap.get("input")
            if tin is not None and str(tin).strip():
                args_str = (
                    tin
                    if isinstance(tin, str)
                    else json.dumps(tin, ensure_ascii=False, sort_keys=True)
                )
                call = {
                    "id": cid,
                    "type": "function",
                    "function": {"name": tname, "arguments": args_str},
                }
                if messages and messages[-1].get("role") == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(call)
                else:
                    messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            tout = tmap.get("output")
            if tout is not None and str(tout).strip():
                out_str = tout if isinstance(tout, str) else json.dumps(tout, ensure_ascii=False)
                messages.append(
                    {"role": "tool", "name": tname, "tool_call_id": cid, "content": out_str}
                )
    return messages, last_end, last_model, in_tok, out_tok, saw_tokens


def _parse_sitrep_feedback(
    entries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, float], dict[str, Any], list[str]]:
    scores: dict[str, float] = {}
    expected: dict[str, Any] = {}
    tags: list[str] = []
    for fb in entries:
        key = fb.get("key")
        if not isinstance(key, str):
            continue
        ks = key.strip()
        if not ks:
            continue
        if ks not in tags:
            tags.append(ks)
        sv = fb.get("score")
        if (isinstance(sv, (int, float))) and (not isinstance(sv, bool)):
            fs = float(sv)
            if math.isfinite(fs):
                scores[ks] = expected[ks] = fs
        val = fb.get("value")
        if isinstance(val, str):
            sv_s = val.strip()
            if not sv_s:
                continue
            val = True if sv_s.lower() == "true" else (False if sv_s.lower() == "false" else val)
        elif isinstance(val, float) and not math.isfinite(val):
            continue
        if val is not None and isinstance(val, (bool, str, int, float)):
            expected[ks] = val
    return scores, expected, tags


def reconstruct_sitrep_sessions(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct per-session conversation records from a raw SITREP NDJSON stream."""
    sessions: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    rows_by_sid: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    fb_by_sid: dict[str, list[Mapping[str, Any]]] = {}

    def _ensure(sid: str) -> dict[str, Any]:
        if sid not in sessions:
            sessions[sid] = {"id": sid}
            order.append(sid)
        return sessions[sid]

    for idx, rec in enumerate(records):
        rtype = rec.get("type")
        if rtype == "session":
            sid = str(rec.get("id") or rec.get("sessionId") or f"sitrep-{idx}")
            entry = _ensure(sid)
            entry.update(rec)
            entry["id"] = sid
        else:
            if rtype == "row" and (sid_raw := rec.get("sessionId") or rec.get("session_id")):
                sid = str(sid_raw)
                _ensure(sid)
                rows_by_sid.setdefault(sid, []).append((idx, rec))
            else:
                if rtype == "feedback":
                    sid_raw = rec.get("sessionId") or rec.get("session_id")
                    if sid_raw:
                        sid = str(sid_raw)
                        _ensure(sid)
                        fb_by_sid.setdefault(sid, []).append(rec)

    reconstructed: list[dict[str, Any]] = []
    for sid in order:
        sess = sessions[sid]
        messages, last_end, last_model, in_tok, out_tok, saw_toks = _build_sitrep_session_messages(
            rows_by_sid.get(sid, [])
        )
        fb_entries = list(fb_by_sid.get(sid, ())) or (
            [f for f in sess["feedback"] if isinstance(f, Mapping)]
            if isinstance(sess.get("feedback"), list)
            else []
        )
        scores, expected, tags = _parse_sitrep_feedback(fb_entries)
        model = sess.get("model") or last_model
        end_raw = sess.get("endReason") or last_end
        cost_raw = sess.get("costUsd")
        end_reason = (
            str(end_raw).strip().lower() if isinstance(end_raw, str) and end_raw.strip() else None
        )
        cost_usd = (
            float(cost_raw)
            if isinstance(cost_raw, (int, float))
            and not isinstance(cost_raw, bool)
            and math.isfinite(float(cost_raw))
            else None
        )
        meta: dict[str, Any] = {
            "session_id": sid,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": str(sess.get("provider") or "sitrep"),
            "project": str(sess["project"]).strip()
            if isinstance(sess.get("project"), str) and sess["project"].strip()
            else None,
            **({"name": str(sess["name"])} if sess.get("name") else {}),
            **({"machine_name": str(sess["machineName"])} if sess.get("machineName") else {}),
            **({"end_reason": end_reason} if end_reason else {}),
            **({"tags": tags} if tags else {}),
        }
        out_rec: dict[str, Any] = {
            "id": sid,
            "session_id": sid,
            "messages": messages,
            "metadata": meta,
            "scores": scores,
            "metrics": {
                "cost_usd": cost_usd,
                "input_tokens": in_tok if saw_toks else None,
                "output_tokens": out_tok if saw_toks else None,
            },
        }
        ts = _ms_or_iso_to_utc_iso(sess.get("startedAt") or sess.get("endedAt"))
        if ts:
            out_rec["timestamp"] = ts
        if expected:
            out_rec["expected_output"] = expected
        if scores:
            out_rec["reward"] = min(scores.values())
        if sess.get("_source_file"):
            out_rec["_source_file"] = sess["_source_file"]
        if end_reason in _SITREP_PASS_ENDS:
            out_rec.update({"status": "passed", "passed": True})
        elif end_reason in _SITREP_FAIL_ENDS:
            out_rec.update({"status": "failed", "passed": False})
        reconstructed.append(out_rec)
    return reconstructed


def convert_traces(
    records: Sequence[Mapping[str, Any]],
    *,
    min_reward: float = 1.0,
    redact_secrets: bool = True,
    drop_leaked: bool = False,
    require_pass: bool = True,
    strip_reasoning_blobs: bool = True,
    source: str = "traces",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter passing traces, strip encrypted reasoning blocks, scrub/drop secrets, and return ``(rows, summary)``."""
    from actuator.data.quality import (
        PII_CATEGORIES,
        detect_encrypted_reasoning_blocks,
        strip_encrypted_reasoning_blocks,
    )

    if is_sitrep_stream(records):
        records = reconstruct_sitrep_sessions(records)
    kept_rows: list[dict[str, Any]] = []
    rej_failed = rej_invalid = rej_leaked = redacted_rows = enc_rows = enc_stripped = (
        enc_detected
    ) = 0
    pii_totals = {cat: 0 for cat in PII_CATEGORIES}

    for idx, rec in enumerate(records):
        passed, reward_val, _ = _extract_outcome(
            rec, min_reward=min_reward, require_pass=require_pass
        )
        if not passed:
            rej_failed += 1
            continue
        stripped_n = 0
        if strip_reasoning_blobs:
            cleaned_rec, stripped_n = strip_encrypted_reasoning_blocks(rec)
            working: Mapping[str, Any] = cleaned_rec if isinstance(cleaned_rec, Mapping) else rec
            if stripped_n:
                enc_rows = enc_rows + 1
                enc_stripped = enc_stripped + stripped_n
                enc_detected = enc_detected + stripped_n
        else:
            working = rec
            detected = detect_encrypted_reasoning_blocks(rec)
            if detected:
                enc_rows = enc_rows + 1
                enc_detected = enc_detected + len(detected)

        messages = _extract_messages(working)
        if (
            not messages
            or not any(m.get("role") == "user" for m in messages)
            or not any(m.get("role") == "assistant" for m in messages)
        ):
            rej_invalid += 1
            continue
        leak_counts: dict[str, int] = {}
        redacted_msgs = _redact_structure(messages, leak_counts)
        had_leak = bool(leak_counts)
        if had_leak:
            for cat, n in leak_counts.items():
                pii_totals[cat] = pii_totals.get(cat, 0) + n
            if drop_leaked:
                rej_leaked += 1
                continue
            if redact_secrets:
                messages = redacted_msgs
                redacted_rows = redacted_rows + 1

        tid = (
            rec.get("episode_id")
            or rec.get("trace_id")
            or rec.get("run_id")
            or rec.get("id")
            or f"trace-{idx}"
        )
        provenance = {
            "source": str(rec.get("_source_file") or source),
            "trace_index": idx,
            "trace_id": str(tid),
            "passed": True,
            **({"reward": reward_val} if reward_val is not None else {}),
            "secrets_redacted": bool(had_leak and redact_secrets),
            "encrypted_reasoning_stripped": bool(stripped_n > 0),
        }
        kept_rows.append({"messages": messages, "provenance": provenance})

    summary = {
        "schema": TRACE_SCHEMA,
        "source": str(source),
        "total_traces": len(records),
        "kept": len(kept_rows),
        "rejected_failed": rej_failed,
        "rejected_invalid": rej_invalid,
        "rejected_leaked": rej_leaked,
        "redacted_rows": redacted_rows,
        "pii_counts": pii_totals,
        "total_pii_findings": sum(pii_totals.values()),
        "strip_reasoning_blobs": bool(strip_reasoning_blobs),
        "rows_with_encrypted_reasoning": enc_rows,
        "encrypted_reasoning_blocks_detected": enc_detected,
        "encrypted_reasoning_blocks_stripped": enc_stripped,
        "min_reward": min_reward,
        "redact_secrets": bool(redact_secrets),
        "drop_leaked": bool(drop_leaked),
    }
    return kept_rows, summary


def import_traces(
    input_path: str | Path,
    out_path: str | Path,
    *,
    min_reward: float = 1.0,
    redact_secrets: bool = True,
    drop_leaked: bool = False,
    require_pass: bool = True,
    strip_reasoning_blobs: bool = True,
) -> dict[str, Any]:
    """Import agent execution logs from ``input_path`` and write passing traces atomically to ``out_path``."""
    from actuator.data.rows import DataRefusal

    target = Path(out_path).expanduser()
    if target.is_dir():
        raise DataRefusal(
            (
                f"{target}: --out must be a file path, not an existing directory (e.g. "
                f"{target / 'traces.jsonl'})"
            )
        )
    records = load_trace_records(input_path)
    kept_rows, summary = convert_traces(
        records,
        min_reward=min_reward,
        redact_secrets=redact_secrets,
        drop_leaked=drop_leaked,
        require_pass=require_pass,
        strip_reasoning_blobs=strip_reasoning_blobs,
        source=str(input_path),
    )
    if not kept_rows:
        raise DataRefusal(
            f"{input_path}: 0 passing usable traces kept out of {len(records)} "
            f"(failed: {summary['rejected_failed']}, invalid: {summary['rejected_invalid']}, "
            f"leaked/dropped: {summary['rejected_leaked']}); no output file was written"
        )
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_rows).encode(
        "utf-8"
    )
    try:
        atomic_write_bytes(target, payload)
    except OSError as exc:
        raise DataRefusal(f"{target}: could not write trace output file: {exc}") from None
    summary["out"] = str(target)
    return summary
