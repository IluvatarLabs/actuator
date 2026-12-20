"""Import agent execution logs and traces into clean TRL-compatible conversational rows.

Supports OpenAI conversation traces, Anthropic tool-use/tool-result traces, Harbor/verifier
episode JSONL logs, and generic ``{"messages": ..., "success": bool}`` records. Keeps only
passing runs, filters or redacts secret and tool credential leakage via
:func:`actuator.eval.providers.mask_pii_and_secrets`, and emits atomic JSONL ready for
``actuator train``. Pure standard library; zero PyTorch imports.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.data.quality import (
    PII_CATEGORIES,
    detect_encrypted_reasoning_blocks,
    strip_encrypted_reasoning_blocks,
)
from actuator.data.rows import DataRefusal
from actuator.eval.providers import mask_pii_and_secrets

__all__ = [
    "SWARM_TRACE_SCHEMA",
    "TRACE_SCHEMA",
    "convert_swarm_traces",
    "convert_traces",
    "import_swarm_traces",
    "import_traces",
    "is_sitrep_stream",
    "load_trace_records",
    "reconstruct_sitrep_sessions",
]

TRACE_SCHEMA = "actuator.agent-traces/v1"
SWARM_TRACE_SCHEMA = "actuator.swarm-traces/v1"

_PASS_STATUSES = frozenset({"passed", "pass", "success", "succeeded", "ok", "completed_ok"})
_FAIL_STATUSES = frozenset(
    {"failed", "fail", "failure", "error", "errored", "timeout", "timed_out", "rejected", "cancelled", "aborted"}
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


def load_trace_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Read raw trace records from a JSON/JSONL file or a folder of JSON/JSONL files."""
    path = Path(input_path).expanduser()
    if not path.exists():
        raise DataRefusal(f"{path}: trace file or directory not found")

    files: list[Path]
    if path.is_dir():
        files = sorted(
            p
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in (".jsonl", ".ndjson", ".json")
        )
        if not files:
            raise DataRefusal(f"{path}: contains no .jsonl, .ndjson, or .json trace files")
    elif path.is_file():
        if path.suffix.lower() not in (".jsonl", ".ndjson", ".json"):
            raise DataRefusal(
                f"{path}: expected a .jsonl, .ndjson, or .json agent trace file, not {path.suffix or 'no extension'}"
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
        stripped = text.lstrip()
        if not stripped:
            continue
        if file.suffix.lower() == ".json":
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise DataRefusal(f"{file}: invalid JSON: {exc}") from None
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed):
                    if isinstance(item, Mapping):
                        rec = dict(item)
                        rec.setdefault("_source_file", file.name)
                        records.append(rec)
                    else:
                        raise DataRefusal(f"{file}[{idx}]: trace entry must be a JSON object")
            elif isinstance(parsed, Mapping):
                # Support wrapper objects like {"traces": [...]} or {"episodes": [...]},
                # but never unwrap when the object itself is already a single trace record.
                has_trace_turns = any(
                    key in parsed
                    for key in (
                        "messages",
                        "trajectory",
                        "request",
                        "turns",
                        "conversation",
                        "conversations",
                        "steps",
                    )
                )
                wrapped = None
                if not has_trace_turns:
                    for key in ("traces", "episodes", "runs", "records", "items"):
                        if isinstance(parsed.get(key), list):
                            wrapped = parsed[key]
                            break
                if wrapped is not None:
                    for item in wrapped:
                        if isinstance(item, Mapping):
                            rec = dict(item)
                            rec.setdefault("_source_file", file.name)
                            records.append(rec)
                else:
                    rec = dict(parsed)
                    rec.setdefault("_source_file", file.name)
                    records.append(rec)
            else:
                raise DataRefusal(f"{file}: expected a JSON object or array of trace objects")
        else:
            from actuator.data.jsonl import iter_jsonl_lines_numbered

            for lineno, raw_line in iter_jsonl_lines_numbered(text):
                line = raw_line.strip()
                try:
                    parsed = json.loads(line)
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


def _collect_outcome_containers(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Collect the root record and all nested outcome/verifier mapping containers."""
    containers: list[Mapping[str, Any]] = []
    seen: set[int] = set()
    queue: list[tuple[Mapping[str, Any], int]] = [(record, 0)]
    while queue:
        current, depth = queue.pop(0)
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        containers.append(current)
        if depth >= 3:
            continue
        for nested_key in _OUTCOME_NESTED_KEYS:
            sub = current.get(nested_key)
            if isinstance(sub, Mapping):
                queue.append((sub, depth + 1))
    return containers


def _extract_outcome(
    record: Mapping[str, Any], *, min_reward: float, require_pass: bool
) -> tuple[bool, float | None, str]:
    """Evaluate whether a trace record passed, returning ``(keep, reward, reason)``.

    Scans every outcome container and fails closed: any ``False`` boolean pass flag, any
    failure status string, any non-finite (NaN/inf) reward, or any reward below ``min_reward``
    in any container rejects the trace.
    """
    containers = _collect_outcome_containers(record)

    any_bool_true = False
    any_bool_false = False
    any_status_true = False
    any_status_false = False
    rewards: list[float] = []
    non_finite_reward = False

    for box in containers:
        for key in ("passed", "success", "ok", "is_success", "solved"):
            val = box.get(key)
            if isinstance(val, bool):
                if val:
                    any_bool_true = True
                else:
                    any_bool_false = True
        for key in ("reward", "final_reward", "verifier_reward", "score"):
            val = box.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if not math.isfinite(fval):
                    non_finite_reward = True
                else:
                    rewards.append(fval)
        for key in ("status", "outcome", "verdict", "result"):
            val = box.get(key)
            if isinstance(val, str) and val.strip():
                lower = val.strip().lower()
                if lower in _PASS_STATUSES:
                    any_status_true = True
                elif lower in _FAIL_STATUSES:
                    any_status_false = True

    reward_val = min(rewards) if rewards else None

    # Explicit failure signals in ANY container always reject (fail closed).
    if any_bool_false:
        return False, reward_val, "failed_boolean_flag"
    if any_status_false:
        return False, reward_val, "failed_status"
    if non_finite_reward:
        return False, reward_val, "non_finite_reward"
    if rewards and any(r < min_reward for r in rewards):
        return False, reward_val, "reward_below_threshold"

    # Explicit pass signals accept when no failure signal occurred anywhere.
    if any_bool_true or any_status_true or (rewards and all(r >= min_reward for r in rewards)):
        return True, reward_val, "passed"

    if require_pass:
        return False, reward_val, "missing_pass_signal"
    return True, reward_val, "unfiltered"


def _normalize_anthropic_blocks(role: str, blocks: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert Anthropic content block lists (including tool_use/tool_result) to TRL turns."""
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
        if btype in ("text", "output_text", "input_text"):
            val = block.get("text")
            if isinstance(val, str) and val.strip():
                text_parts.append(val)
        elif btype == "tool_use":
            name = str(block.get("name") or "").strip()
            raw_input = block.get("input", {})
            args_str = (
                raw_input
                if isinstance(raw_input, str)
                else json.dumps(raw_input, ensure_ascii=False, sort_keys=True)
            )
            call_obj: dict[str, Any] = {
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
            if block.get("id"):
                call_obj["id"] = str(block["id"])
            tool_calls.append(call_obj)
        elif btype == "tool_result":
            content = block.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(item.get("text", item)) if isinstance(item, Mapping) else str(item)
                    for item in content
                )
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            turn: dict[str, Any] = {"role": "tool", "content": content}
            if block.get("tool_use_id"):
                turn["tool_call_id"] = str(block["tool_use_id"])
            tool_results.append(turn)

    emitted: list[dict[str, Any]] = []
    if tool_results:
        emitted.extend(tool_results)
        if text_parts:
            emitted.append({"role": role, "content": "\n".join(text_parts)})
        return emitted

    turn_out: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
    if tool_calls and role == "assistant":
        turn_out["tool_calls"] = tool_calls
    if turn_out["content"].strip() or turn_out.get("tool_calls"):
        emitted.append(turn_out)
    return emitted


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize an OpenAI-style ``tool_calls`` list into canonical function call dicts."""
    if not isinstance(raw_calls, list) or not raw_calls:
        return []
    normalized_calls: list[dict[str, Any]] = []
    for call in raw_calls:
        if not isinstance(call, Mapping):
            continue
        fn = call.get("function")
        if isinstance(fn, Mapping):
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False, sort_keys=True)
            item: dict[str, Any] = {
                "type": "function",
                "function": {"name": str(fn.get("name") or ""), "arguments": args},
            }
        else:
            args = call.get("arguments", call.get("input", "{}"))
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False, sort_keys=True)
            item = {
                "type": "function",
                "function": {"name": str(call.get("name") or ""), "arguments": args},
            }
        if call.get("id"):
            item["id"] = str(call["id"])
        normalized_calls.append(item)
    return normalized_calls


def _normalize_turn(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize one raw trace turn into zero or more TRL-compatible message dicts."""
    raw_role = raw.get("role") or raw.get("from") or raw.get("speaker") or raw.get("type")
    if not isinstance(raw_role, str):
        return []
    role = _ROLE_NORMALIZE.get(raw_role.strip().lower())
    if role is None:
        return []

    content = raw.get("content")
    if content is None and "value" in raw:
        content = raw.get("value")
    if content is None and "text" in raw:
        content = raw.get("text")

    if isinstance(content, list):
        turns = _normalize_anthropic_blocks(role, content)
        if role == "assistant":
            extra_calls = _normalize_tool_calls(raw.get("tool_calls"))
            if extra_calls:
                target_turn = next(
                    (t for t in reversed(turns) if t.get("role") == "assistant"),
                    None,
                )
                if target_turn is None:
                    turns.append({"role": "assistant", "content": "", "tool_calls": extra_calls})
                else:
                    existing_calls = list(target_turn.get("tool_calls") or ())
                    seen_ids = {c.get("id") for c in existing_calls if c.get("id")}
                    for call in extra_calls:
                        call_id = call.get("id")
                        if call_id and call_id in seen_ids:
                            continue
                        existing_calls.append(call)
                        if call_id:
                            seen_ids.add(call_id)
                    target_turn["tool_calls"] = existing_calls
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
        normalized_calls = _normalize_tool_calls(raw.get("tool_calls"))
        if normalized_calls:
            turn["tool_calls"] = normalized_calls
    if role == "tool" and raw.get("tool_call_id"):
        turn["tool_call_id"] = str(raw["tool_call_id"])
    if role == "tool" and raw.get("name"):
        turn["name"] = str(raw["name"])

    if not turn["content"].strip() and not turn.get("tool_calls"):
        return []
    return [turn]


def _extract_system_text(value: Any) -> str | None:
    """Extract system prompt text from a string or Anthropic list-of-text-blocks."""
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, Mapping):
                btype = str(item.get("type") or "text").strip().lower()
                if btype in ("text", "input_text", "output_text"):
                    text_val = item.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        parts.append(text_val.strip())
        joined = "\n".join(parts).strip()
        return joined or None
    return None


def _extract_messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract and normalize a conversation turn list from OpenAI/Anthropic/Harbor/generic logs."""
    raw_turns: list[Mapping[str, Any]] = []
    system_text = _extract_system_text(record.get("system"))

    # OpenAI / Anthropic request/response wrapper shape.
    req = record.get("request")
    resp = record.get("response")
    if system_text is None and isinstance(req, Mapping):
        system_text = _extract_system_text(req.get("system"))
    if isinstance(req, Mapping) and isinstance(req.get("messages"), list):
        raw_turns.extend(t for t in req["messages"] if isinstance(t, Mapping))
        if isinstance(resp, Mapping):
            choices = resp.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, Mapping) and isinstance(first.get("message"), Mapping):
                    raw_turns.append(first["message"])
            elif isinstance(resp.get("content"), list):
                raw_turns.append({"role": "assistant", "content": resp["content"]})
    else:
        for key in ("messages", "trajectory", "turns", "conversations", "conversation", "steps"):
            val = record.get(key)
            if isinstance(val, list) and val:
                raw_turns.extend(t for t in val if isinstance(t, Mapping))
                break
        if isinstance(record.get("choices"), list) and record["choices"]:
            first = record["choices"][0]
            if isinstance(first, Mapping) and isinstance(first.get("message"), Mapping):
                raw_turns.append(first["message"])

    messages: list[dict[str, Any]] = []
    for raw_turn in raw_turns:
        messages.extend(_normalize_turn(raw_turn))

    if system_text and (not messages or messages[0].get("role") != "system"):
        messages.insert(0, {"role": "system", "content": system_text})
    return messages


def _redact_structure(value: Any, counts: dict[str, int]) -> Any:
    """Recursively mask secrets/PII in strings while leaving structural role/type keys intact."""
    if isinstance(value, str):
        masked, found = mask_pii_and_secrets(value)
        for raw_key, n in found.items():
            canonical = _PROVIDER_KEY_MAP.get(raw_key, raw_key)
            counts[canonical] = counts.get(canonical, 0) + n
        return masked
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if k in ("role", "type"):
                out[k] = v
            else:
                out[k] = _redact_structure(v, counts)
        return out
    if isinstance(value, list):
        return [_redact_structure(item, counts) for item in value]
    return value


_SITREP_STREAM_TYPES = frozenset({"session", "row", "feedback", "issue"})
_SITREP_PASS_ENDS = frozenset({"answer", "completed", "done", "ok", "success"})
_SITREP_FAIL_ENDS = frozenset({"error", "aborted", "refusal", "failed", "timeout"})


def _ms_or_iso_to_utc_iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            return None
        try:
            dt = datetime.fromtimestamp(f / 1000.0 if abs(f) > 1e11 else f, UTC)
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        except (OverflowError, OSError, ValueError):
            return None
    try:
        dt = datetime.fromisoformat(str(value).strip())
        dt = dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        return None


def is_sitrep_stream(records: Sequence[Mapping[str, Any]]) -> bool:
    """Return True if ``records`` looks like a raw SITREP NDJSON export stream
    (``{type: "session"|"row"|"feedback"|"issue"}``)."""
    if not records:
        return False
    saw_sitrep_core = False
    for rec in records:
        rtype = rec.get("type")
        if rtype is None:
            return False
        if rtype not in _SITREP_STREAM_TYPES:
            return False
        if rtype == "session" or (rtype == "row" and ("sessionId" in rec or "session_id" in rec)):
            saw_sitrep_core = True
    return saw_sitrep_core


def reconstruct_sitrep_sessions(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct per-session conversation records from a raw SITREP NDJSON stream."""
    sessions: dict[str, dict[str, Any]] = {}
    session_order: list[str] = []
    rows_by_session: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    feedback_by_session: dict[str, list[Mapping[str, Any]]] = {}

    def _ensure_session(sid: str) -> dict[str, Any]:
        if sid not in sessions:
            sessions[sid] = {"id": sid}
            session_order.append(sid)
        return sessions[sid]

    for idx, rec in enumerate(records):
        rtype = rec.get("type")
        if rtype == "session":
            sid = str(rec.get("id") or rec.get("sessionId") or f"sitrep-{idx}")
            entry = _ensure_session(sid)
            entry.update(rec)
            entry["id"] = sid
        elif rtype == "row":
            sid_raw = rec.get("sessionId") or rec.get("session_id")
            if not sid_raw:
                continue
            sid = str(sid_raw)
            _ensure_session(sid)
            rows_by_session.setdefault(sid, []).append((idx, rec))
        elif rtype == "feedback":
            sid_raw = rec.get("sessionId") or rec.get("session_id")
            if not sid_raw:
                continue
            sid = str(sid_raw)
            _ensure_session(sid)
            feedback_by_session.setdefault(sid, []).append(rec)
        # type == "issue" is fleet-level metadata; ignore when building session rows.

    reconstructed: list[dict[str, Any]] = []
    for sid in session_order:
        sess = sessions[sid]
        raw_rows = rows_by_session.get(sid, [])
        raw_rows.sort(
            key=lambda pair: (
                pair[1].get("seq") if isinstance(pair[1].get("seq"), (int, float)) else float("inf"),
                pair[1].get("t0") if isinstance(pair[1].get("t0"), (int, float)) else float("inf"),
                pair[0],
            )
        )

        messages: list[dict[str, Any]] = []
        last_turn_end: str | None = None
        last_model: str | None = None
        input_tokens = 0
        output_tokens = 0
        saw_tokens = False

        for r_idx, row in raw_rows:
            kind = str(row.get("kind") or "").strip().lower()
            text_map = row.get("text") if isinstance(row.get("text"), Mapping) else {}
            if kind == "turn":
                prompt = text_map.get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    messages.append({"role": "user", "content": prompt})
                end_val = row.get("end")
                if isinstance(end_val, str) and end_val.strip():
                    last_turn_end = end_val.strip().lower()
            elif kind == "request":
                req_model = row.get("model")
                if isinstance(req_model, str) and req_model.strip():
                    last_model = req_model.strip()
                tokens = row.get("tokens")
                if isinstance(tokens, Mapping):
                    tin = tokens.get("input")
                    tout = tokens.get("output")
                    if isinstance(tin, (int, float)) and not isinstance(tin, bool):
                        input_tokens += int(tin)
                        saw_tokens = True
                    if isinstance(tout, (int, float)) and not isinstance(tout, bool):
                        output_tokens += int(tout)
                        saw_tokens = True
                reply = text_map.get("message") or text_map.get("response") or text_map.get("output")
                if isinstance(reply, str) and reply.strip():
                    messages.append({"role": "assistant", "content": reply})
            elif kind == "tool":
                tool_name = str(row.get("tool") or "tool")
                call_id = str(row.get("id") or f"call_{r_idx}")
                tool_in = text_map.get("input")
                tool_out = text_map.get("output")
                if tool_in is not None and str(tool_in).strip():
                    args_str = (
                        tool_in
                        if isinstance(tool_in, str)
                        else json.dumps(tool_in, ensure_ascii=False, sort_keys=True)
                    )
                    call_obj = {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": args_str},
                    }
                    if messages and messages[-1].get("role") == "assistant":
                        messages[-1].setdefault("tool_calls", []).append(call_obj)
                    else:
                        messages.append({"role": "assistant", "content": "", "tool_calls": [call_obj]})
                if tool_out is not None and str(tool_out).strip():
                    out_str = (
                        tool_out
                        if isinstance(tool_out, str)
                        else json.dumps(tool_out, ensure_ascii=False)
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "name": tool_name,
                            "tool_call_id": call_id,
                            "content": out_str,
                        }
                    )

        # Merge session-header feedback and standalone feedback lines.
        fb_entries: list[Mapping[str, Any]] = list(feedback_by_session.get(sid, ()))
        if not fb_entries and isinstance(sess.get("feedback"), list):
            fb_entries = [f for f in sess["feedback"] if isinstance(f, Mapping)]

        scores: dict[str, float] = {}
        expected_output: dict[str, Any] = {}
        fb_tags: list[str] = []
        for fb in fb_entries:
            key = fb.get("key")
            if not isinstance(key, str) or not key.strip():
                continue
            key_s = key.strip()
            if key_s not in fb_tags:
                fb_tags.append(key_s)
            score_val = fb.get("score")
            if isinstance(score_val, (int, float)) and not isinstance(score_val, bool):
                fscore = float(score_val)
                if math.isfinite(fscore):
                    scores[key_s] = fscore
                    expected_output[key_s] = fscore
            val = fb.get("value")
            if val is not None and isinstance(val, (bool, str, int, float)):
                if isinstance(val, str):
                    stripped_val = val.strip()
                    if not stripped_val:
                        continue
                    low_val = stripped_val.lower()
                    if low_val == "true":
                        val = True
                    elif low_val == "false":
                        val = False
                elif isinstance(val, float) and not math.isfinite(val):
                    continue
                expected_output[key_s] = val

        model = sess.get("model") or last_model
        end_reason_raw = sess.get("endReason") or last_turn_end
        end_reason = str(end_reason_raw).strip().lower() if isinstance(end_reason_raw, str) and end_reason_raw.strip() else None
        cost_raw = sess.get("costUsd")
        cost_usd = (
            float(cost_raw)
            if isinstance(cost_raw, (int, float))
            and not isinstance(cost_raw, bool)
            and math.isfinite(float(cost_raw))
            else None
        )
        timestamp = _ms_or_iso_to_utc_iso(sess.get("startedAt") or sess.get("endedAt"))

        meta: dict[str, Any] = {
            "session_id": sid,
            "model": str(model).strip() if isinstance(model, str) and model.strip() else None,
            "provider": str(sess.get("provider") or "sitrep"),
            "project": str(sess["project"]).strip() if isinstance(sess.get("project"), str) and sess["project"].strip() else None,
        }
        if sess.get("name"):
            meta["name"] = str(sess["name"])
        if sess.get("machineName"):
            meta["machine_name"] = str(sess["machineName"])
        if end_reason:
            meta["end_reason"] = end_reason
        if fb_tags:
            meta["tags"] = fb_tags

        metrics: dict[str, Any] = {
            "cost_usd": cost_usd,
            "input_tokens": input_tokens if saw_tokens else None,
            "output_tokens": output_tokens if saw_tokens else None,
        }

        out_rec: dict[str, Any] = {
            "id": sid,
            "session_id": sid,
            "messages": messages,
            "metadata": meta,
            "scores": scores,
            "metrics": metrics,
        }
        if timestamp:
            out_rec["timestamp"] = timestamp
        if expected_output:
            out_rec["expected_output"] = expected_output
        if scores:
            out_rec["reward"] = min(scores.values())
        if sess.get("_source_file"):
            out_rec["_source_file"] = sess["_source_file"]
        if end_reason in _SITREP_PASS_ENDS:
            out_rec["status"] = "passed"
            out_rec["passed"] = True
        elif end_reason in _SITREP_FAIL_ENDS:
            out_rec["status"] = "failed"
            out_rec["passed"] = False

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
    """Filter passing agent traces, strip opaque encrypted reasoning blocks by default,
    scrub/drop secret leakage, and return ``(rows, summary)``.

    Automatically recognizes and reconstructs raw SITREP NDJSON streams
    (``{type: "session"|"row"|"feedback"|"issue"}``). Emitted rows use TRL's conversational
    format ``{"messages": [...], "provenance": {...}}``.
    """
    if is_sitrep_stream(records):
        records = reconstruct_sitrep_sessions(records)
    kept_rows: list[dict[str, Any]] = []
    rejected_failed = 0
    rejected_invalid = 0
    rejected_leaked = 0
    redacted_rows = 0
    rows_with_encrypted_reasoning = 0
    encrypted_reasoning_blocks_stripped = 0
    encrypted_reasoning_blocks_detected = 0
    pii_totals = {cat: 0 for cat in PII_CATEGORIES}

    for idx, rec in enumerate(records):
        passed, reward_val, _reason = _extract_outcome(
            rec, min_reward=min_reward, require_pass=require_pass
        )
        if not passed:
            rejected_failed += 1
            continue

        stripped_count = 0
        if strip_reasoning_blobs:
            cleaned_rec, stripped_count = strip_encrypted_reasoning_blocks(rec)
            working_rec: Mapping[str, Any] = cleaned_rec if isinstance(cleaned_rec, Mapping) else rec
            if stripped_count:
                rows_with_encrypted_reasoning += 1
                encrypted_reasoning_blocks_stripped += stripped_count
                encrypted_reasoning_blocks_detected += stripped_count
        else:
            working_rec = rec
            detected = detect_encrypted_reasoning_blocks(rec)
            if detected:
                rows_with_encrypted_reasoning += 1
                encrypted_reasoning_blocks_detected += len(detected)

        messages = _extract_messages(working_rec)
        has_user = any(m.get("role") == "user" for m in messages)
        has_assistant = any(m.get("role") == "assistant" for m in messages)
        if not messages or not has_user or not has_assistant:
            rejected_invalid += 1
            continue

        leak_counts: dict[str, int] = {}
        redacted_messages = _redact_structure(messages, leak_counts)
        had_leak = bool(leak_counts)
        if had_leak:
            for cat, n in leak_counts.items():
                pii_totals[cat] = pii_totals.get(cat, 0) + n
            if drop_leaked:
                rejected_leaked += 1
                continue
            if redact_secrets:
                messages = redacted_messages
                redacted_rows += 1

        trace_id = (
            rec.get("episode_id")
            or rec.get("trace_id")
            or rec.get("run_id")
            or rec.get("id")
            or f"trace-{idx}"
        )
        provenance: dict[str, Any] = {
            "source": str(rec.get("_source_file") or source),
            "trace_index": idx,
            "trace_id": str(trace_id),
            "passed": True,
            **({"reward": reward_val} if reward_val is not None else {}),
            "secrets_redacted": bool(had_leak and redact_secrets),
            "encrypted_reasoning_stripped": bool(stripped_count > 0),
        }
        kept_rows.append({"messages": messages, "provenance": provenance})

    summary: dict[str, Any] = {
        "schema": TRACE_SCHEMA,
        "source": str(source),
        "total_traces": len(records),
        "kept": len(kept_rows),
        "rejected_failed": rejected_failed,
        "rejected_invalid": rejected_invalid,
        "rejected_leaked": rejected_leaked,
        "redacted_rows": redacted_rows,
        "pii_counts": pii_totals,
        "total_pii_findings": sum(pii_totals.values()),
        "strip_reasoning_blobs": bool(strip_reasoning_blobs),
        "rows_with_encrypted_reasoning": rows_with_encrypted_reasoning,
        "encrypted_reasoning_blocks_detected": encrypted_reasoning_blocks_detected,
        "encrypted_reasoning_blocks_stripped": encrypted_reasoning_blocks_stripped,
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
    """Import agent execution logs from ``input_path`` and write passing traces to ``out_path``."""
    target = Path(out_path).expanduser()
    if target.is_dir():
        raise DataRefusal(
            f"{target}: --out must be a file path, not an existing directory "
            f"(e.g. {target / 'traces.jsonl'})"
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

    staged = target.with_name(target.name + ".partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_rows),
            encoding="utf-8",
        )
        staged.replace(target)
    except OSError as exc:
        staged.unlink(missing_ok=True)
        raise DataRefusal(f"{target}: could not write trace output file: {exc}") from None
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    summary["out"] = str(target)
    return summary


def _agent_passed_swarm(
    agent: Mapping[str, Any], *, min_reward: float, require_pass: bool = True
) -> tuple[bool, float, bool]:
    """Return ``(accepted, score, passed)`` for one agent record, failing closed on bad/missing scores."""
    raw_score = agent.get("score")
    score_val: float | None = None
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        fval = float(raw_score)
        if not math.isfinite(fval):
            return False, 0.0, False
        score_val = fval
    raw_passed = agent.get("passed")
    if isinstance(raw_passed, bool):
        actual_passed = raw_passed and (score_val is None or score_val >= min_reward)
        effective_score = score_val if score_val is not None else (1.0 if raw_passed else 0.0)
    elif score_val is not None:
        actual_passed = score_val >= min_reward
        effective_score = score_val
    else:
        actual_passed = False
        effective_score = 0.0

    if require_pass:
        return actual_passed, effective_score, actual_passed
    return True, effective_score, actual_passed


def _sanitize_swarm_agent_messages(
    raw_messages: Sequence[Any],
    *,
    agent_id: str,
    peer_board_texts: frozenset[str],
    peer_prefixed_lines: frozenset[str],
) -> list[dict[str, Any]]:
    """Normalize one agent's conversation so strictly ZERO teammate or tool turns have role='assistant'."""
    own_id_norm = agent_id.strip().lower()
    cleaned: list[dict[str, Any]] = []
    for raw in raw_messages:
        if not isinstance(raw, Mapping):
            continue
        speaker_raw = (
            raw.get("agent_id")
            or raw.get("author")
            or raw.get("speaker")
            or raw.get("name")
        )
        is_foreign_speaker = (
            isinstance(speaker_raw, str)
            and bool(speaker_raw.strip())
            and speaker_raw.strip().lower() not in (own_id_norm, "assistant", "user", "system", "tool")
        )
        source_tag = str(raw.get("source") or "").strip().lower()
        is_board_or_tool_source = source_tag in ("board", "peer", "teammate", "tool", "observation")

        turns = _normalize_turn(raw)
        for turn in turns:
            role = turn.get("role")
            content = str(turn.get("content") or "")
            stripped = content.strip()

            if role == "assistant":
                # Enforce strict own-turn loss masking: never leave teammate/board/tool
                # text inside an assistant turn.
                if (
                    is_foreign_speaker
                    or is_board_or_tool_source
                    or stripped.startswith("[Shared Board Updates")
                    or (stripped and stripped in peer_board_texts)
                    or (stripped and stripped in peer_prefixed_lines)
                ):
                    turn = {"role": "user", "content": content}
                else:
                    # Keep only standard TRL keys on assistant turns.
                    clean_turn: dict[str, Any] = {"role": "assistant", "content": content}
                    if turn.get("tool_calls"):
                        clean_turn["tool_calls"] = turn["tool_calls"]
                    turn = clean_turn
            elif role == "tool":
                clean_tool: dict[str, Any] = {"role": "tool", "content": content}
                if turn.get("tool_call_id"):
                    clean_tool["tool_call_id"] = turn["tool_call_id"]
                if turn.get("name"):
                    clean_tool["name"] = turn["name"]
                turn = clean_tool
            elif role in ("system", "user"):
                turn = {"role": role, "content": content}
            else:
                continue

            if turn["content"].strip() or turn.get("tool_calls"):
                if (
                    turn.get("role") == "user"
                    and cleaned
                    and cleaned[-1].get("role") == "user"
                ):
                    prev = str(cleaned[-1].get("content") or "").rstrip()
                    nxt = str(turn.get("content") or "").lstrip()
                    cleaned[-1] = {
                        "role": "user",
                        "content": f"{prev}\n\n{nxt}" if (prev and nxt) else (prev or nxt),
                    }
                else:
                    cleaned.append(turn)
    return cleaned


def convert_swarm_traces(
    records: Sequence[Mapping[str, Any]],
    *,
    min_reward: float = 1.0,
    min_active_agents: int = 2,
    min_board_messages: int = 2,
    require_pass: bool = True,
    redact_secrets: bool = True,
    drop_leaked: bool = False,
    strip_reasoning_blobs: bool = True,
    source: str = "swarm",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter collaborative winning swarm transcripts and expand per-agent own-turn masked rows.

    Every emitted row represents one participating, passing agent's view of a winning
    collaborative task:
    - Teammate board messages and tool outputs are strictly outside ``role == "assistant"``
      so TRL's ``assistant_only_loss`` computes loss only on the target agent's own turns.
    - Top-level ``task_id`` is preserved so ``actuator data split --group-by task_id`` keeps
      all agent perspectives of a task on the same side of the train/eval split.
    """
    kept_rows: list[dict[str, Any]] = []
    dropped_failed = 0
    dropped_silent = 0
    dropped_invalid = 0
    dropped_leaked = 0
    redacted_rows = 0
    rows_with_encrypted_reasoning = 0
    encrypted_reasoning_blocks_stripped = 0
    encrypted_reasoning_blocks_detected = 0
    pii_totals = {cat: 0 for cat in PII_CATEGORIES}

    for idx, rec in enumerate(records):
        raw_agents = rec.get("agents")
        if not isinstance(raw_agents, list) or not raw_agents:
            dropped_invalid += 1
            continue
        agents = [a for a in raw_agents if isinstance(a, Mapping)]
        if not agents:
            dropped_invalid += 1
            continue

        raw_board = rec.get("board")
        board_entries = (
            [b for b in raw_board if isinstance(b, Mapping) and str(b.get("text") or "").strip()]
            if isinstance(raw_board, list)
            else []
        )
        board_messages = len(board_entries)

        # Count active (non-silent) agents from both agent records and board authorship.
        board_authors = {
            str(b.get("agent_id") or "").strip()
            for b in board_entries
            if str(b.get("agent_id") or "").strip()
        }
        active_agents = 0
        passing_agents: list[tuple[Mapping[str, Any], float, int, bool]] = []
        any_passed = False
        for agent in agents:
            aid = str(agent.get("agent_id") or "").strip()
            raw_posted = agent.get("posted_count")
            if isinstance(raw_posted, int) and not isinstance(raw_posted, bool):
                posted_count = raw_posted
            else:
                posted_count = sum(
                    1 for b in board_entries if str(b.get("agent_id") or "").strip() == aid
                )
            is_silent = bool(agent.get("silent")) if "silent" in agent else (posted_count <= 0)
            if posted_count > 0 and not is_silent:
                active_agents += 1
            accepted, score_val, actual_passed = _agent_passed_swarm(
                agent, min_reward=min_reward, require_pass=require_pass
            )
            if accepted:
                any_passed = True
                if posted_count > 0 and not is_silent:
                    passing_agents.append((agent, score_val, posted_count, actual_passed))

        effective_active = max(active_agents, len(board_authors))
        if not any_passed:
            dropped_failed += 1
            continue
        if effective_active < min_active_agents or board_messages < min_board_messages:
            dropped_silent += 1
            continue
        if not passing_agents:
            dropped_silent += 1
            continue

        task_id = str(rec.get("task_id") or rec.get("id") or f"swarm-task-{idx}")
        env_name = str(rec.get("env_name") or "env:math-verify")

        for agent, score_val, posted_count, actual_passed in passing_agents:
            agent_id = str(agent.get("agent_id") or "Agent A").strip() or "Agent A"
            own_norm = agent_id.lower()
            peer_board_texts = frozenset(
                str(b.get("text") or "").strip()
                for b in board_entries
                if str(b.get("agent_id") or "").strip().lower() != own_norm
                and str(b.get("text") or "").strip()
            )
            peer_prefixed_lines = frozenset(
                f"{str(b.get('agent_id') or '').strip()}: {str(b.get('text') or '').strip()}"
                for b in board_entries
                if str(b.get("agent_id") or "").strip().lower() != own_norm
                and str(b.get("text") or "").strip()
            )

            stripped_count = 0
            if strip_reasoning_blobs:
                cleaned_agent, stripped_count = strip_encrypted_reasoning_blocks(agent)
                working_agent: Mapping[str, Any] = (
                    cleaned_agent if isinstance(cleaned_agent, Mapping) else agent
                )
                if stripped_count:
                    rows_with_encrypted_reasoning += 1
                    encrypted_reasoning_blocks_stripped += stripped_count
                    encrypted_reasoning_blocks_detected += stripped_count
            else:
                working_agent = agent
                detected = detect_encrypted_reasoning_blocks(agent)
                if detected:
                    rows_with_encrypted_reasoning += 1
                    encrypted_reasoning_blocks_detected += len(detected)

            raw_msgs = working_agent.get("messages")
            if not isinstance(raw_msgs, list) or not raw_msgs:
                dropped_invalid += 1
                continue

            messages = _sanitize_swarm_agent_messages(
                raw_msgs,
                agent_id=agent_id,
                peer_board_texts=peer_board_texts,
                peer_prefixed_lines=peer_prefixed_lines,
            )
            has_user = any(m.get("role") == "user" for m in messages)
            has_nonempty_assistant = any(
                m.get("role") == "assistant" and str(m.get("content") or "").strip()
                for m in messages
            )
            if not messages or not has_user or not has_nonempty_assistant:
                dropped_invalid += 1
                continue

            leak_counts: dict[str, int] = {}
            redacted_messages = _redact_structure(messages, leak_counts)
            had_leak = bool(leak_counts)
            if had_leak:
                for cat, n in leak_counts.items():
                    pii_totals[cat] = pii_totals.get(cat, 0) + n
                if drop_leaked:
                    dropped_leaked += 1
                    continue
                if redact_secrets:
                    messages = redacted_messages
                    redacted_rows += 1

            kept_rows.append(
                {
                    "task_id": task_id,
                    "messages": messages,
                    "provenance": {
                        "schema": SWARM_TRACE_SCHEMA,
                        "source": str(rec.get("_source_file") or source),
                        "task_id": task_id,
                        "agent_id": agent_id,
                        "env_name": env_name,
                        "score": score_val,
                        "passed": bool(actual_passed),
                        "active_agents": effective_active,
                        "board_messages": board_messages,
                        "posted_count": posted_count,
                        "secrets_redacted": bool(had_leak and redact_secrets),
                        "encrypted_reasoning_stripped": bool(stripped_count > 0),
                    },
                }
            )

    summary: dict[str, Any] = {
        "schema": SWARM_TRACE_SCHEMA,
        "source": str(source),
        "total_transcripts": len(records),
        "kept": len(kept_rows),
        "dropped_failed": dropped_failed,
        "dropped_silent": dropped_silent,
        "dropped_invalid": dropped_invalid,
        "dropped_leaked": dropped_leaked,
        "redacted_rows": redacted_rows,
        "pii_counts": pii_totals,
        "total_pii_findings": sum(pii_totals.values()),
        "min_reward": min_reward,
        "min_active_agents": min_active_agents,
        "min_board_messages": min_board_messages,
        "require_pass": bool(require_pass),
        "redact_secrets": bool(redact_secrets),
        "drop_leaked": bool(drop_leaked),
        "strip_reasoning_blobs": bool(strip_reasoning_blobs),
        "rows_with_encrypted_reasoning": rows_with_encrypted_reasoning,
        "encrypted_reasoning_blocks_detected": encrypted_reasoning_blocks_detected,
        "encrypted_reasoning_blocks_stripped": encrypted_reasoning_blocks_stripped,
    }
    return kept_rows, summary


def _load_swarm_rollout_records(input_path: str | Path) -> list[dict[str, Any]]:
    """Read swarm rollout records from ``rollouts.jsonl`` (or a directory containing it)."""
    from actuator.data.jsonl import iter_jsonl_lines

    path = Path(input_path).expanduser()
    if not path.exists():
        raise DataRefusal(f"{path}: swarm rollout file or directory not found")
    if path.is_dir():
        rollouts_file = path / "rollouts.jsonl"
        if rollouts_file.is_file():
            path = rollouts_file
        else:
            return load_trace_records(path)
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataRefusal(f"{path}: cannot read swarm rollouts as UTF-8: {exc}") from None
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(iter_jsonl_lines(text), start=1):
            try:
                parsed = json.loads(line)
            except ValueError as exc:
                raise DataRefusal(f"{path}:{idx}: invalid JSONL rollout line: {exc}") from None
            if not isinstance(parsed, Mapping):
                raise DataRefusal(f"{path}:{idx}: rollout line must be a JSON object")
            rec = dict(parsed)
            rec.setdefault("_source_file", path.name)
            records.append(rec)
        if not records:
            raise DataRefusal(f"{path}: contains no swarm rollout records")
        return records
    return load_trace_records(path)


def import_swarm_traces(
    input_path: str | Path,
    out_path: str | Path,
    *,
    min_reward: float = 1.0,
    min_active_agents: int = 2,
    min_board_messages: int = 2,
    require_pass: bool = True,
    redact_secrets: bool = True,
    drop_leaked: bool = False,
    strip_reasoning_blobs: bool = True,
) -> dict[str, Any]:
    """Import collaborative passing swarm rollouts from ``input_path`` into own-turn masked JSONL."""
    from actuator.audit.evidence import digest_file

    target = Path(out_path).expanduser()
    if target.is_dir():
        raise DataRefusal(
            f"{target}: --out must be a file path, not an existing directory "
            f"(e.g. {target / 'swarm_traces.jsonl'})"
        )

    records = _load_swarm_rollout_records(input_path)
    kept_rows, summary = convert_swarm_traces(
        records,
        min_reward=min_reward,
        min_active_agents=min_active_agents,
        min_board_messages=min_board_messages,
        require_pass=require_pass,
        redact_secrets=redact_secrets,
        drop_leaked=drop_leaked,
        strip_reasoning_blobs=strip_reasoning_blobs,
        source=str(input_path),
    )
    if not kept_rows:
        raise DataRefusal(
            f"{input_path}: 0 collaborative passing agent perspectives kept out of "
            f"{len(records)} transcripts (failed: {summary['dropped_failed']}, "
            f"silent/non-collaborative: {summary['dropped_silent']}, "
            f"invalid: {summary['dropped_invalid']}, "
            f"leaked/dropped: {summary['dropped_leaked']}); no output file was written"
        )

    staged = target.with_name(target.name + ".partial")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        staged.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_rows),
            encoding="utf-8",
        )
        staged.replace(target)
    except OSError as exc:
        staged.unlink(missing_ok=True)
        raise DataRefusal(f"{target}: could not write swarm trace output file: {exc}") from None
    except Exception:
        staged.unlink(missing_ok=True)
        raise

    summary["out"] = str(target)
    summary["sha256"] = digest_file(target)
    return summary
