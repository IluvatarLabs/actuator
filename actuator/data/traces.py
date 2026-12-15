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
    "TRACE_SCHEMA",
    "convert_traces",
    "import_traces",
    "load_trace_records",
]

TRACE_SCHEMA = "actuator.agent-traces/v1"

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
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".jsonl", ".json")
        )
        if not files:
            raise DataRefusal(f"{path}: contains no .jsonl or .json trace files")
    elif path.is_file():
        if path.suffix.lower() not in (".jsonl", ".json"):
            raise DataRefusal(
                f"{path}: expected a .jsonl or .json agent trace file, not {path.suffix or 'no extension'}"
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
            for lineno, raw_line in enumerate(text.split("\n"), start=1):
                line = raw_line.strip()
                if not line:
                    continue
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

    Emitted rows use TRL's conversational format ``{"messages": [...], "provenance": {...}}``.
    """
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
