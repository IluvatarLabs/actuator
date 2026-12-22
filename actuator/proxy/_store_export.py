"""ATIF v1.7 step assembly and export ownership verification helpers for :mod:`actuator.proxy.store`."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_CLEAN_ATIF_STEM_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _format_atif_tool_calls(tool_calls: Sequence[Any], step_id: int) -> list[dict[str, Any]]:
    return [
        {
            "tool_call_id": str(tc.get("id") or f"call_{step_id}_{i}"),
            "function_name": str(tc.get("name") or ""),
            "arguments": tc.get("arguments", {}),
        }
        for i, tc in enumerate(tool_calls)
        if isinstance(tc, Mapping)
    ]


def _flush_atif_obs(
    pending_obs: list[dict[str, Any]],
    parent_step: dict[str, Any] | None,
    steps: list[dict[str, Any]],
) -> None:
    if not pending_obs:
        return
    target = parent_step or (steps[-1] if steps and steps[-1].get("source") == "agent" else None)
    if target is not None:
        target.setdefault("observation", {"results": []})["results"].extend(pending_obs)
    pending_obs.clear()


def _append_turn_atif_steps(
    turn: Mapping[str, Any],
    model_name: str,
    steps: list[dict[str, Any]],
    step_id: int,
    emitted_len: dict[str, int],
    agent_steps: dict[str, dict[str, Any]],
) -> int:
    msgs = list(turn["messages"] or [])
    parent_id = turn["parent_turn_id"]
    start_idx, parent_step = (
        (emitted_len[parent_id], agent_steps.get(parent_id))
        if (parent_id and parent_id in emitted_len and len(msgs) >= emitted_len[parent_id])
        else (0, None)
    )
    pending_obs: list[dict[str, Any]] = []
    for msg in msgs[start_idx:]:
        role = str(msg.get("role") or "user").lower()
        if role == "tool":
            pending_obs.append(
                {
                    "source_call_id": str(msg.get("tool_call_id") or ""),
                    "content": str(msg.get("content") or ""),
                }
            )
            continue
        _flush_atif_obs(pending_obs, parent_step, steps)
        parent_step = None
        if role in ("system", "developer", "user"):
            steps.append(
                {
                    "step_id": step_id,
                    "timestamp": turn["created_at"],
                    "source": "user" if role == "user" else "system",
                    "message": str(msg.get("content") or ""),
                }
            )
            step_id += 1
        elif role == "assistant":
            hist: dict[str, Any] = {
                "step_id": step_id,
                "timestamp": turn["created_at"],
                "source": "agent",
                "model_name": turn["model"] or model_name,
                "message": str(msg.get("content") or ""),
            }
            if msg.get("tool_calls"):
                hist["tool_calls"] = _format_atif_tool_calls(msg["tool_calls"], step_id)
            steps.append(hist)
            step_id += 1
    _flush_atif_obs(pending_obs, parent_step, steps)

    usage = turn["usage"] or {}
    metrics: dict[str, Any] = {
        k: usage[k] for k in ("prompt_tokens", "completion_tokens") if k in usage
    }
    if turn["raw_redacted_count"] == 0 and not turn["truncated"]:
        metrics.update(
            {
                k: turn[k]
                for k in ("prompt_token_ids", "completion_token_ids", "logprobs")
                if turn[k] is not None
            }
        )
    extra_keys = (
        "turn_id",
        "parent_turn_id",
        "dialect",
        "endpoint",
        "status_code",
        "streamed",
        "truncated",
        "finish_reason",
        "latency_ms",
        "acl_scope",
        "weight_eligible",
        "raw_redacted_count",
    )
    agent_step: dict[str, Any] = {
        "step_id": step_id,
        "timestamp": turn["created_at"],
        "source": "agent",
        "model_name": turn["model"] or model_name,
        "message": turn["assistant_text"],
        "extra": {k: turn[k] for k in extra_keys},
    }
    if turn["reasoning_text"]:
        agent_step["reasoning_content"] = turn["reasoning_text"]
    if turn["tool_calls"]:
        agent_step["tool_calls"] = _format_atif_tool_calls(turn["tool_calls"], step_id)
    if metrics:
        agent_step["metrics"] = metrics
    steps.append(agent_step)
    emitted_len[turn["turn_id"]] = len(msgs) + 1
    agent_steps[turn["turn_id"]] = agent_step
    return step_id + 1


def _atif_filename_stem(session_id: str) -> str:
    safe = _SAFE_FILENAME_RE.sub("_", session_id).strip("._") or "session"
    return (
        safe
        if (safe == session_id and _CLEAN_ATIF_STEM_RE.fullmatch(session_id))
        else f"{safe.lower()}-{hashlib.sha256(session_id.encode('utf-8')).hexdigest()[:8]}"
    )


def _atif_record_owner(obj: Any) -> tuple[str, str] | None:
    if not isinstance(obj, Mapping):
        return None
    top_sid = obj.get("session_id")
    if (not isinstance(top_sid, str)) or (not top_sid.strip()):
        return None
    if "steps" not in obj and not str(obj.get("schema_version") or "").startswith("ATIF"):
        return None
    ex = obj.get("extra") if isinstance(obj.get("extra"), Mapping) else {}
    act_sid = ex.get("actuator_session_id") or ex.get("source_session_id")
    if act_sid is not None and (
        not isinstance(act_sid, str)
        or not act_sid.strip()
        or (top_sid != act_sid and not top_sid.startswith(f"{act_sid}#"))
    ):
        return None
    return str(act_sid or top_sid), top_sid


def _verify_existing_export_owner(
    target: Path, *, expected_sessions: set[str], fmt: str, expected_traj_id: str | None = None
) -> None:
    if not target.exists() and not target.is_symlink():
        return
    if target.is_symlink() or target.is_dir():
        raise ValueError(f"Refusing {fmt} export: {target} is not a regular file.")
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"Refusing {fmt} export: cannot read existing file {target}: {exc}"
        ) from None
    if fmt == "jsonl":
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        try:
            objs = [json.loads(ln) for ln in lines]
        except ValueError as exc:
            raise ValueError(
                f"Refusing jsonl export: existing file {target} is not valid JSONL: {exc}"
            ) from None
        if not objs or any(
            not isinstance(o, Mapping)
            or not isinstance(o.get("session_id"), str)
            or not o["session_id"].strip()
            for o in objs
        ):
            raise ValueError(
                f"Refusing jsonl export: existing file {target} lacks verifiable session ownership."
            )
        found = {str(o["session_id"]) for o in objs}
        if found != expected_sessions:
            raise ValueError(
                (
                    f"Refusing jsonl export: existing file {target} belongs to session(s) "
                    f"{sorted(found)!r}, not {sorted(expected_sessions)!r}."
                )
            )
        return
    try:
        items = (
            [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            if fmt == "atif_jsonl"
            else (
                [p]
                if isinstance(p := json.loads(raw), Mapping)
                else (p if isinstance(p, list) else [])
            )
        )
    except ValueError as exc:
        raise ValueError(
            f"Refusing ATIF export: existing file {target} is not valid JSON: {exc}"
        ) from None
    owners = [_atif_record_owner(it) for it in items]
    if not owners or any(o is None for o in owners):
        raise ValueError(
            f"Refusing ATIF export: existing file {target} is not a verifiable ATIF export."
        )
    found_s = {o[0] for o in owners if o is not None}
    found_t = {o[1] for o in owners if o is not None}
    if found_s != expected_sessions or (
        expected_traj_id is not None and found_t != {expected_traj_id}
    ):
        raise ValueError(
            (
                f"Refusing ATIF export: existing file {target} belongs to {sorted(found_t)!r}"
                f", not {sorted(expected_sessions)!r}."
            )
        )
