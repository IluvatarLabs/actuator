"""Exact-token capture for external agents, ``task.md`` loading, and the rollout stream.

:class:`ExternalAgentTitoProxy` is a loopback OpenAI-compatible HTTP proxy (no torch) over
:mod:`actuator.proxy.relay`, delegating auth to :mod:`actuator.net.auth` and loopback checks
to :mod:`actuator.net.ssrf`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.adapters.trl.rl_stability import apply_cache_salt
from actuator.net.auth import constant_time_equal, generate_token
from actuator.net.ssrf import is_loopback_host
from actuator.proxy.relay import (
    UvicornServerRunner,
    build_starlette_app,
    json_response,
    raw_response,
    read_bounded_request_body,
    validate_bind_host,
)

logger = logging.getLogger(__name__)

ROLLOUT_STREAM_SCHEMA = "benchflow.rollout-stream.v1"
ROLLOUT_STREAM_SCHEMA_VERSION = ROLLOUT_STREAM_SCHEMA
TASK_MD_FILENAME = "task.md"
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024

_SESSION_PATH_RE = re.compile(r"^/sessions/([^/]+)(/v1(?:/.*)?)$")
_TASK_SECTION_RE = re.compile(
    r"^##\s+(prompt|role:[A-Za-z0-9_.-]+|scene:[A-Za-z0-9_.-]+|user-persona)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ESCAPED_SECTION_RE = re.compile(
    r"^\\(##\s+(?:prompt|role:[A-Za-z0-9_.-]+|scene:[A-Za-z0-9_.-]+|user-persona)\s*)$",
    re.IGNORECASE | re.MULTILINE,
)

__all__ = [
    "ROLLOUT_STREAM_SCHEMA",
    "ROLLOUT_STREAM_SCHEMA_VERSION",
    "TASK_MD_FILENAME",
    "CapturedTrajectory",
    "CapturedTurn",
    "ExternalAgentTitoProxy",
    "TaskMdSpec",
    "format_rollout_stream_event",
    "load_task_md",
    "load_task_md_dir",
    "run_agent_command",
    "verify_prefix_extension",
]

EventCallback = Callable[[dict[str, Any]], None]


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _strict_int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or any(
        isinstance(x, bool) or not isinstance(x, int) for x in value
    ):
        return None
    return [int(x) for x in value]


def _strict_finite_float_list(value: Any) -> list[float] | None:
    if not isinstance(value, list):
        return None
    out: list[float] = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            return None
        out.append(float(x))
    return out


def verify_prefix_extension(
    prev_prompt_ids: Sequence[int],
    prev_completion_ids: Sequence[int],
    next_prompt_ids: Sequence[int],
) -> bool:
    """Return ``True`` iff ``next_prompt_ids`` starts with ``prev_prompt_ids + prev_completion_ids``."""
    prev_full: list[int] = []
    for seq in (prev_prompt_ids, prev_completion_ids):
        for tok in seq:
            if isinstance(tok, bool) or not isinstance(tok, int):
                return False
            prev_full.append(int(tok))
    if not prev_full or len(next_prompt_ids) < len(prev_full):
        return False
    return all(
        not isinstance(act, bool) and isinstance(act, int) and int(act) == exp
        for exp, act in zip(prev_full, next_prompt_ids[: len(prev_full)], strict=True)
    )


@dataclass
class CapturedTurn:
    turn_index: int
    session_id: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    per_token_logps: list[float]
    text: str = ""
    finish_reason: str = ""
    policy_version: int = 0
    prefix_extended: bool = True
    exact_tokens: bool = False
    timestamp: float = field(default_factory=time.time)
    provider: str = ""
    model: str = ""
    cache_salt: str | None = None
    tool_names: tuple[str, ...] = ()
    unavailable: dict[str, str] = field(default_factory=dict)

    def has_valid_exact_tokens(self) -> bool:
        return (
            self.exact_tokens
            and bool(self.prompt_token_ids)
            and bool(self.completion_token_ids)
            and len(self.completion_token_ids) == len(self.per_token_logps)
            and all(math.isfinite(lp) for lp in self.per_token_logps)
        )

    def to_event_payload(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "session_id": self.session_id,
            "prompt_token_ids": list(self.prompt_token_ids),
            "completion_token_ids": list(self.completion_token_ids),
            "per_token_logps": list(self.per_token_logps),
            "text": self.text,
            "finish_reason": self.finish_reason,
            "policy_version": self.policy_version,
            "prefix_extended": self.prefix_extended,
            "exact_tokens": self.exact_tokens,
            "timestamp": self.timestamp,
            "provider": self.provider,
            "model": self.model,
            "cache_salt": self.cache_salt,
            "tool_names": list(self.tool_names),
            "unavailable": dict(self.unavailable),
        }

    def to_call_record(self) -> dict[str, Any]:
        return {
            "index": self.turn_index,
            "provider": self.provider or None,
            "prompt_token_ids": list(self.prompt_token_ids) if self.prompt_token_ids else None,
            "completions": [
                {
                    "index": 0,
                    "token_ids": list(self.completion_token_ids)
                    if self.completion_token_ids
                    else None,
                    "logprobs": list(self.per_token_logps) if self.per_token_logps else None,
                    "text": self.text,
                    "finish_reason": self.finish_reason,
                }
            ],
            "policy_version": self.policy_version,
            "prefix_extended": self.prefix_extended,
            "exact_tokens": self.exact_tokens,
            "unavailable": dict(self.unavailable),
        }


@dataclass
class CapturedTrajectory:
    session_id: str
    turns: list[CapturedTurn] = field(default_factory=list)
    training_grade: bool = False
    prefix_breaks: int = 0
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.recompute_status()

    def recompute_status(self) -> None:
        if not self.turns:
            self.prefix_breaks = 0
            self.training_grade = False
            return
        breaks = 0
        all_exact = True
        for idx, turn in enumerate(self.turns):
            if not turn.has_valid_exact_tokens():
                all_exact = False
            if idx == 0:
                turn.prefix_extended = True
                continue
            prev = self.turns[idx - 1]
            ext = (
                verify_prefix_extension(
                    prev.prompt_token_ids, prev.completion_token_ids, turn.prompt_token_ids
                )
                if (prev.prompt_token_ids and turn.prompt_token_ids)
                else False
            )
            turn.prefix_extended = bool(turn.prefix_extended and ext)
            if not turn.prefix_extended:
                breaks += 1
        self.prefix_breaks = breaks
        self.training_grade = bool(self.turns) and all_exact and breaks == 0

    def append_turn(self, turn: CapturedTurn) -> CapturedTurn:
        if self.turns:
            prev = self.turns[-1]
            turn.prefix_extended = (
                verify_prefix_extension(
                    prev.prompt_token_ids, prev.completion_token_ids, turn.prompt_token_ids
                )
                if (prev.prompt_token_ids and turn.prompt_token_ids)
                else False
            )
        else:
            turn.prefix_extended = True
        self.turns.append(turn)
        self.recompute_status()
        return turn

    def training_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        prefix: list[int] = []
        for turn in self.turns:
            if not turn.has_valid_exact_tokens():
                current = None
                continue
            prompt = list(turn.prompt_token_ids)
            if current is None or prompt[: len(prefix)] != prefix:
                current = {
                    "prompt_ids": prompt,
                    "completion_ids": [],
                    "completion_mask": [],
                    "completion_logprobs": [],
                    "calls": [],
                    "policy_version": turn.policy_version,
                }
                rows.append(current)
            else:
                added = prompt[len(prefix) :]
                current["completion_ids"].extend(added)
                current["completion_mask"].extend([0] * len(added))
                current["completion_logprobs"].extend([0.0] * len(added))
            comp_ids = [int(t) for t in turn.completion_token_ids]
            current["completion_ids"].extend(comp_ids)
            current["completion_mask"].extend([1] * len(comp_ids))
            current["completion_logprobs"].extend(float(lp) for lp in turn.per_token_logps)
            current["calls"].append(turn.turn_index)
            current["end_policy_version"], current["text"] = turn.policy_version, turn.text
            prefix = prompt + comp_ids
        return rows

    def token_capture_summary(self) -> dict[str, Any]:
        self.recompute_status()
        unavailable: dict[str, int] = {}
        providers: set[str] = set()
        complete_calls = extends = 0
        breaks: list[int] = []
        for idx, turn in enumerate(self.turns):
            if turn.provider:
                providers.add(turn.provider)
            for fname, reason in turn.unavailable.items():
                unavailable[f"{fname}:{reason}"] = unavailable.get(f"{fname}:{reason}", 0) + 1
            complete_calls += int(turn.has_valid_exact_tokens())
            if idx > 0:
                if turn.prefix_extended:
                    extends += 1
                else:
                    breaks.append(turn.turn_index)
        return {
            "calls": len(self.turns),
            "captured_calls": len(self.turns),
            "complete_calls": complete_calls,
            "unavailable": dict(sorted(unavailable.items())),
            "prefix": {
                "pairs": max(0, len(self.turns) - 1),
                "extends_previous_call": extends,
                "breaks": breaks,
            },
            "training_grade": self.training_grade,
            "path": ",".join(sorted(providers)) or None,
        }

    def to_benchflow_rollout_record(
        self,
        *,
        job: str = "actuator",
        task: str | None = None,
        agent: str | None = None,
        group_id: str | None = None,
    ) -> dict[str, Any]:
        self.recompute_status()
        kind = "agent" if any(t.tool_names for t in self.turns) else "chat"
        sequences = [
            {
                "thread": i,
                "kind": kind,
                "calls": r["calls"],
                "prompt_ids": r["prompt_ids"],
                "completion_ids": r["completion_ids"],
                "completion_mask": r["completion_mask"],
                "completion_logprobs": r["completion_logprobs"],
            }
            for i, r in enumerate(self.training_rows())
        ]
        resolved_task = task if task is not None else self.metadata.get("task")
        scored = self.reward is not None and math.isfinite(self.reward)
        return {
            "schema": ROLLOUT_STREAM_SCHEMA,
            "schema_version": ROLLOUT_STREAM_SCHEMA,
            "job": str(self.metadata.get("job") or job),
            "rollout": self.session_id,
            "rollout_path": str(self.metadata.get("rollout_path") or self.session_id),
            "task": resolved_task,
            "agent": agent if agent is not None else self.metadata.get("agent"),
            "model": next((t.model for t in self.turns if t.model), None),
            "group_id": group_id
            if group_id is not None
            else str(self.metadata.get("group_id") or resolved_task or self.session_id),
            "group": dict(self.metadata.get("group") or {}),
            "reward": self.reward,
            "scored": scored,
            "outcome": ("pass" if float(self.reward or 0.0) > 0.0 else "fail")
            if scored
            else "unscored",
            "error": self.metadata.get("error"),
            "finished_at": _utc_iso_now(),
            "token_capture": self.token_capture_summary(),
            "calls": [t.to_call_record() for t in self.turns],
            "sequences": sequences,
            "advantage": self.metadata.get("advantage"),
            "group_complete": self.metadata.get("group_complete"),
            "replaces": None,
            "retried": False,
        }


def format_rollout_stream_event(
    event_type: str, payload: Mapping[str, Any], *, session_id: str, seq: int
) -> dict[str, Any]:
    if not str(event_type).strip():
        raise ValueError("event_type must be a non-empty string")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"seq must be a non-negative integer, got {seq!r}")
    return {
        "schema": ROLLOUT_STREAM_SCHEMA,
        "schema_version": ROLLOUT_STREAM_SCHEMA,
        "type": str(event_type),
        "event": str(event_type),
        "session_id": str(session_id),
        "seq": int(seq),
        "at": _utc_iso_now(),
        "payload": dict(payload),
    }


def _extract_tool_names(request_payload: Mapping[str, Any]) -> tuple[str, ...]:
    names = []
    for tool in request_payload.get("tools") or ():
        if isinstance(tool, Mapping):
            fn = tool.get("function")
            name = (fn.get("name") if isinstance(fn, Mapping) else None) or tool.get("name")
            if name:
                names.append(str(name))
    return tuple(sorted(names))


def _parse_token_id_str(token_str: Any) -> int | None:
    if isinstance(token_str, int) and not isinstance(token_str, bool):
        return int(token_str)
    if isinstance(token_str, str) and token_str.startswith("token_id:"):
        suffix = token_str.removeprefix("token_id:").strip()
        if suffix.lstrip("-").isdigit():
            return int(suffix)
    return None


def _parse_logprobs_block(
    choice: Mapping[str, Any], choice_meta: Any
) -> tuple[list[float], list[int], bool, bool]:
    parsed_lps = []
    lp_tids = []
    lp_block = choice.get("logprobs")
    if isinstance(lp_block, Mapping):
        clps = lp_block.get("content")
        if isinstance(clps, list) and clps:
            for e in clps:
                if not isinstance(e, Mapping):
                    return [], [], True, False
                v = e.get("logprob")
                if (
                    (isinstance(v, bool))
                    or (not isinstance(v, (int, float)))
                    or (not math.isfinite(float(v)))
                ):
                    return [], [], True, False
                parsed_lps.append(float(v))
                tid = (
                    e.get("token_id")
                    if e.get("token_id") is not None
                    else _parse_token_id_str(e.get("token"))
                )
                if isinstance(tid, int) and not isinstance(tid, bool):
                    lp_tids.append(int(tid))
            return parsed_lps, lp_tids, True, True
        tlps = lp_block.get("token_logprobs")
        if isinstance(tlps, list) and tlps:
            slps = _strict_finite_float_list(tlps)
            if slps is None:
                return [], [], True, False
            rt = lp_block.get("tokens")
            if isinstance(rt, list):
                lp_tids = [tid for tok in rt if (tid := _parse_token_id_str(tok)) is not None]
            return slps, lp_tids, True, True
    elif isinstance(choice.get("per_token_logps"), list):
        slps = _strict_finite_float_list(choice.get("per_token_logps"))
        return (slps, [], bool(slps), True) if slps is not None else ([], [], True, False)
    else:
        if isinstance(choice_meta, Mapping):
            olps = choice_meta.get("output_token_logprobs")
            if isinstance(olps, list):
                for item in olps:
                    if (not isinstance(item, (list, tuple))) or (not item):
                        return [], [], True, False
                    v = item[0]
                    if (
                        (isinstance(v, bool))
                        or (not isinstance(v, (int, float)))
                        or (not math.isfinite(float(v)))
                    ):
                        return [], [], True, False
                    parsed_lps.append(float(v))
                    if (
                        len(item) >= 2
                        and isinstance(item[1], int)
                        and not isinstance(item[1], bool)
                    ):
                        lp_tids.append(int(item[1]))
                return parsed_lps, lp_tids, True, True
    return [], [], False, True


def _extract_choice_tokens_and_logps(
    response_payload: Mapping[str, Any], request_payload: Mapping[str, Any], *, is_completions: bool
) -> tuple[list[int], list[int], list[float], str, str, bool, dict[str, str]]:
    unavailable: dict[str, str] = {}
    choices = response_payload.get("choices")
    choice: Mapping[str, Any] = (
        choices[0]
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
        else {}
    )
    meta_info = response_payload.get("meta_info")
    choice_meta = choice.get("meta_info")

    raw_prompt = response_payload.get("prompt_token_ids")
    for cand in (
        choice.get("prompt_token_ids"),
        meta_info.get("prompt_token_ids") if isinstance(meta_info, Mapping) else None,
        choice_meta.get("prompt_token_ids") if isinstance(choice_meta, Mapping) else None,
        request_payload.get("prompt")
        if (is_completions and _strict_int_list(request_payload.get("prompt")))
        else None,
    ):
        if raw_prompt is None:
            raw_prompt = cand
    prompt_ids = _strict_int_list(raw_prompt) or []
    if not prompt_ids:
        unavailable["prompt_token_ids"] = "missing"

    text = str(choice.get("text") or "")
    msg = choice.get("message")
    if isinstance(msg, Mapping) and not text:
        c = msg.get("content")
        text = (
            c
            if isinstance(c, str)
            else (
                "".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, Mapping) and p.get("type") == "text"
                )
                if isinstance(c, list)
                else ""
            )
        )
    finish_reason = str(choice.get("finish_reason") or "")

    parsed_lps, lp_tids, lp_present, lp_valid = _parse_logprobs_block(choice, choice_meta)
    if not lp_present:
        unavailable["logprobs"] = "missing"
    elif not lp_valid:
        unavailable["logprobs"], parsed_lps = "non_finite_or_malformed", []

    raw_comp = choice.get("token_ids")
    for src in (choice_meta, meta_info):
        if raw_comp is None and isinstance(src, Mapping):
            raw_comp = src.get("output_token_ids") or src.get("output_ids")
    comp_ids = _strict_int_list(raw_comp)
    if not comp_ids and lp_tids and (not parsed_lps or len(lp_tids) == len(parsed_lps)):
        comp_ids = lp_tids
    if not comp_ids:
        comp_ids, unavailable["completion_token_ids"] = [], "missing"
    if comp_ids and parsed_lps and len(comp_ids) != len(parsed_lps):
        unavailable["logprobs"] = "length_mismatch"

    exact = bool(
        prompt_ids
        and comp_ids
        and parsed_lps
        and lp_valid
        and len(comp_ids) == len(parsed_lps)
        and not unavailable
    )
    return prompt_ids, comp_ids, parsed_lps, text, finish_reason, exact, unavailable


def _strip_injected_token_fields(
    response_payload: Mapping[str, Any],
    *,
    client_asked_token_ids: bool,
    client_asked_logprobs: bool,
) -> dict[str, Any]:
    if client_asked_token_ids and client_asked_logprobs:
        return dict(response_payload)
    out = dict(response_payload)
    if not client_asked_token_ids:
        out.pop("prompt_token_ids", None)
    raw_choices = out.get("choices")
    if isinstance(raw_choices, list):
        out["choices"] = [
            {
                k: v
                for k, v in item.items()
                if not (
                    (not client_asked_token_ids and k in ("token_ids", "prompt_token_ids"))
                    or (not client_asked_logprobs and k == "logprobs")
                )
            }
            if isinstance(item, Mapping)
            else item
            for item in raw_choices
        ]
    return out


def _chat_response_to_sse_bytes(response_payload: Mapping[str, Any]) -> bytes:
    rid = str(response_payload.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created = int(response_payload.get("created") or time.time())
    model = str(response_payload.get("model") or "")
    choices = response_payload.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
    delta: dict[str, Any] = {"role": str(msg.get("role") or "assistant")}
    if msg.get("content") is not None:
        delta["content"] = msg["content"]
    if msg.get("tool_calls"):
        delta["tool_calls"] = [
            {"index": i, **dict(tc)}
            for i, tc in enumerate(msg["tool_calls"])
            if isinstance(tc, Mapping)
        ]
    c1 = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    c2: dict[str, Any] = {
        "id": rid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}
        ],
    }
    if response_payload.get("usage"):
        c2["usage"] = response_payload["usage"]
    return (
        f"data: {json.dumps(c1, separators=(',', ':'))}\n\ndata: "
        f"{json.dumps(c2, separators=(',', ':'))}\n\ndata: [DONE]\n\n"
    ).encode()


def _completion_response_to_sse_bytes(response_payload: Mapping[str, Any]) -> bytes:
    rid = str(response_payload.get("id") or f"cmpl-{uuid.uuid4().hex[:12]}")
    created = int(response_payload.get("created") or time.time())
    model = str(response_payload.get("model") or "")
    choices_out = [
        {
            "index": int(item.get("index", idx)),
            "text": str(item.get("text") or ""),
            "finish_reason": item.get("finish_reason") or "stop",
            **({"logprobs": item["logprobs"]} if "logprobs" in item else {}),
        }
        for idx, item in enumerate(response_payload.get("choices") or [])
        if isinstance(item, Mapping)
    ] or [{"index": 0, "text": "", "finish_reason": "stop"}]
    chunk: dict[str, Any] = {
        "id": rid,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices_out,
    }
    if response_payload.get("usage"):
        chunk["usage"] = response_payload["usage"]
    return f"data: {json.dumps(chunk, separators=(',', ':'))}\n\ndata: [DONE]\n\n".encode()


class ExternalAgentTitoProxy:
    """Loopback OpenAI-compatible proxy capturing exact tokens per episode over :mod:`actuator.proxy.relay`."""

    def __init__(
        self,
        upstream_base_url: str,
        *,
        model: str,
        host: str = "127.0.0.1",
        port: int = 0,
        upstream_api_key: str | None = None,
        access_key: str | None = None,
        sampling: Mapping[str, Any] | None = None,
        max_completion_tokens: int | None = None,
        max_sessions: int = 64,
        run_id: str = "run",
        policy_version_fn: Callable[[], int] | None = None,
        use_cache_salt: bool = True,
        timeout: float = 600.0,
        on_event: EventCallback | None = None,
        before_forward: Callable[[], bool] | None = None,
        after_forward: Callable[[], None] | None = None,
    ) -> None:
        self._host = validate_bind_host(
            host, allow_lan=False, has_auth_token=False, label="ExternalAgentTitoProxy"
        )
        clean_up = str(upstream_base_url).strip().rstrip("/")
        if not clean_up.startswith(("http://", "https://")):
            raise ValueError(
                f"upstream_base_url must start with http:// or https://, got {upstream_base_url!r}"
            )
        self.upstream_base_url = clean_up[: -len("/v1")] if clean_up.endswith("/v1") else clean_up
        self.model = str(model)
        self._upstream_api_key = upstream_api_key
        self.access_key = access_key or generate_token(24)
        self._sampling = {k: v for k, v in dict(sampling or {}).items() if v is not None}
        self._max_completion_tokens = int(max_completion_tokens) if max_completion_tokens else None
        self._max_sessions = max(1, int(max_sessions))
        self.run_id = str(run_id or "run")
        self._policy_version_fn = policy_version_fn
        self._use_cache_salt = bool(use_cache_salt)
        self._cache_salt_supported = True
        self.timeout = float(timeout)
        self._on_event = on_event
        self._before_forward = before_forward
        self._after_forward = after_forward
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.RLock()
        self._sessions: dict[str, CapturedTrajectory] = {}
        self._event_seq: dict[str, int] = {}
        self._runner = UvicornServerRunner(
            host=self._host,
            port=int(port),
            thread_name="actuator-agent-proxy",
            addon="proxy",
            label="ExternalAgentTitoProxy",
        )

    def set_model(self, model: str) -> None:
        with self._lock:
            self.model = str(model)

    @property
    def policy_version(self) -> int:
        return int(self._policy_version_fn()) if self._policy_version_fn is not None else 0

    @property
    def base_url(self) -> str:
        with self._lock:
            if not self._runner.is_running and self._runner.bound_port is None:
                raise RuntimeError("ExternalAgentTitoProxy is not running; call start() first")
            return self._runner.url

    def session_url(self, session_id: str) -> str:
        clean_sid = str(session_id).strip()
        if not clean_sid:
            raise ValueError("session_id must be a non-empty string")
        return f"{self.base_url}/sessions/{urllib.parse.quote(clean_sid, safe='')}/v1"

    def open_session(self, session_id: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"session {session_id!r} is already open")
            if len(self._sessions) >= self._max_sessions:
                raise RuntimeError(
                    f"The agent proxy already holds {self._max_sessions} episodes, its limit."
                )
            self._sessions[session_id] = CapturedTrajectory(
                session_id=session_id, metadata=dict(metadata or {})
            )
        return self.session_url(session_id)

    def close_session(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CapturedTrajectory | None:
        with self._lock:
            traj = self._sessions.pop(session_id, None)
            seq = self._event_seq.pop(session_id, len(traj.turns) if traj else 0)
        if traj is None:
            return None
        traj.reward = None if reward is None or not math.isfinite(reward) else float(reward)
        if metadata:
            traj.metadata.update(metadata)
        traj.recompute_status()
        if self._on_event is not None:
            self._on_event(
                format_rollout_stream_event(
                    "rollout.completed",
                    {
                        "training_grade": traj.training_grade,
                        "prefix_breaks": traj.prefix_breaks,
                        "reward": traj.reward,
                        "turns": len(traj.turns),
                        "record": traj.to_benchflow_rollout_record(),
                    },
                    session_id=session_id,
                    seq=seq,
                )
            )
        return traj

    def _check_access(self, headers: Mapping[str, str]) -> tuple[int, str] | None:
        if not self._loopback_authority(str(headers.get("host") or "")):
            return 403, "the Host header must name this computer"
        origin = headers.get("origin")
        if origin is not None and not is_loopback_host(
            urllib.parse.urlsplit(str(origin).strip()).hostname or "", strict=True
        ):
            return 403, "requests from web pages are not accepted"
        given = str(headers.get("authorization") or "")
        token = given[7:].strip() if given.lower().startswith("bearer ") else ""
        return (
            None
            if constant_time_equal(token, self.access_key)
            else (401, "missing or wrong key (OPENAI_API_KEY)")
        )

    def _build_app(self) -> Any:
        async def _dispatch(request: Any) -> Any:
            refused = self._check_access({k.lower(): v for k, v in request.headers.items()})
            if refused:
                return json_response({"error": {"message": refused[1]}}, status_code=refused[0])
            match = _SESSION_PATH_RE.match(request.url.path)
            if match is None:
                return json_response(
                    {"error": {"message": "Use /sessions/<episode>/v1 as OPENAI_BASE_URL."}},
                    status_code=404,
                )
            sid = urllib.parse.unquote(match.group(1)).strip()
            with self._lock:
                known = sid in self._sessions
            if not known:
                return json_response(
                    {"error": {"message": "unknown or closed episode session"}}, status_code=404
                )
            route = match.group(2)
            if request.method == "GET":
                return (
                    json_response(
                        {"object": "list", "data": [{"id": self.model, "object": "model"}]}
                    )
                    if route == "/v1/models"
                    else json_response(
                        {"error": {"message": f"Unknown route {route!r}"}}, status_code=404
                    )
                )
            if route not in ("/v1/chat/completions", "/v1/completions"):
                return json_response(
                    {"error": {"message": f"Unknown route {route!r}"}}, status_code=404
                )
            raw_body, body_err = await read_bounded_request_body(request, MAX_REQUEST_BODY_BYTES)
            if body_err is not None or raw_body is None:
                return json_response(
                    {"error": {"message": "request body exceeds 16 MiB limit"}},
                    status_code=body_err[0] if body_err else 413,
                )
            try:
                req_payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return json_response(
                    {"error": {"message": f"Invalid JSON body: {exc}"}}, status_code=400
                )
            if not isinstance(req_payload, dict):
                return json_response(
                    {"error": {"message": "Request body must be a JSON object"}}, status_code=400
                )
            status, ctype, resp_body = await asyncio.to_thread(
                self._handle_generation_request,
                session_id=sid,
                route=route,
                req_payload=req_payload,
            )
            return raw_response(resp_body, status_code=status, media_type=ctype)

        return build_starlette_app(
            [("/{path:path}", _dispatch, ("GET", "POST"))],
            addon="proxy",
            label="ExternalAgentTitoProxy",
        )

    def start(self) -> ExternalAgentTitoProxy:
        with self._lock:
            if not self._runner.is_running:
                self._runner.start(self._build_app, ready_timeout_s=10.0)
        return self

    def stop(self) -> None:
        self._runner.stop(timeout_s=5.0)

    def __enter__(self) -> ExternalAgentTitoProxy:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _loopback_authority(self, host_header: str) -> bool:
        parts = urllib.parse.urlsplit(f"//{host_header.strip()}")
        try:
            port = parts.port
        except ValueError:
            return False
        return (port is None or port == self._runner.bound_port) and is_loopback_host(
            parts.hostname or "", strict=True
        )

    def _next_seq_locked(self, session_id: str) -> int:
        seq = self._event_seq.get(session_id, 0)
        self._event_seq[session_id] = seq + 1
        return seq

    def _forward(self, route: str, payload: Mapping[str, Any]) -> tuple[int, dict[str, str], bytes]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._upstream_api_key:
            headers["Authorization"] = f"Bearer {self._upstream_api_key}"
        req = urllib.request.Request(
            f"{self.upstream_base_url}{route}",
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return (
                    int(getattr(resp, "status", 200)),
                    {k.lower(): v for k, v in resp.headers.items()},
                    resp.read(),
                )
        except urllib.error.HTTPError as exc:
            hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return int(exc.code), hdrs, exc.read() if hasattr(exc, "read") else b""
        except Exception as exc:
            return (
                502,
                {"content-type": "application/json"},
                json.dumps(
                    {"error": {"message": f"The model server did not answer: {exc}"}}
                ).encode("utf-8"),
            )

    def _handle_generation_request(
        self, *, session_id: str, route: str, req_payload: dict[str, Any]
    ) -> tuple[int, str, bytes]:
        is_completions = route == "/v1/completions"
        client_stream = bool(req_payload.get("stream", False))
        client_asked_tids = bool(req_payload.get("return_token_ids", False))
        client_asked_lps = req_payload.get("logprobs") not in (None, False, 0)
        if req_payload.get("n", 1) not in (None, 1):
            return (
                400,
                "application/json",
                json.dumps({"error": {"message": "one answer per call (n=1)"}}).encode("utf-8"),
            )
        with self._lock:
            traj = self._sessions.get(session_id)
            used = sum(len(t.completion_token_ids) for t in traj.turns) if traj else 0
            model = self.model
        budget = None if self._max_completion_tokens is None else self._max_completion_tokens - used
        if budget is not None and budget <= 0:
            return (
                400,
                "application/json",
                json.dumps({"error": {"message": "episode token budget exhausted"}}).encode(
                    "utf-8"
                ),
            )

        forward = {**req_payload, "model": model, **self._sampling}
        forward.pop("max_tokens", None)
        forward.pop("max_completion_tokens", None)
        asked = req_payload.get("max_completion_tokens") or req_payload.get("max_tokens")
        limits = [int(v) for v in (asked, budget) if isinstance(v, int) and v > 0]
        if limits:
            forward["max_tokens"] = min(limits)
        if client_stream:
            forward["stream"] = False
            forward.pop("stream_options", None)
        forward["return_token_ids"], forward["logprobs"] = True, (1 if is_completions else True)
        version = self.policy_version
        if self._use_cache_salt and self._cache_salt_supported and "cache_salt" not in forward:
            forward = apply_cache_salt(forward, run_id=self.run_id, policy_version=version)

        if self._before_forward is not None and not self._before_forward():
            return (
                503,
                "application/json",
                json.dumps({"error": {"message": "the run is stopping"}}).encode("utf-8"),
            )
        try:
            status, resp_headers, resp_body = self._forward(route, forward)
            if (
                status in (400, 422)
                and "cache_salt" in forward
                and not req_payload.get("cache_salt")
            ):
                with self._lock:
                    first = self._cache_salt_supported
                    self._cache_salt_supported = False
                if first:
                    logger.warning(
                        "Model server %s refused cache_salt (HTTP %d); retrying without it.",
                        self.upstream_base_url,
                        status,
                    )
                forward = {k: v for k, v in forward.items() if k != "cache_salt"}
                status, resp_headers, resp_body = self._forward(route, forward)
        finally:
            if self._after_forward is not None:
                self._after_forward()

        ctype = resp_headers.get("content-type", "application/json")
        if not (200 <= status < 300):
            return status, ctype, resp_body
        try:
            resp_payload = json.loads(resp_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return status, ctype, resp_body
        if not isinstance(resp_payload, dict):
            return status, ctype, resp_body

        prompt_ids, comp_ids, logps, text, finish_reason, exact, unavailable = (
            _extract_choice_tokens_and_logps(resp_payload, forward, is_completions=is_completions)
        )
        with self._lock:
            traj = self._sessions.get(session_id)
            if traj is None:
                return (
                    404,
                    "application/json",
                    json.dumps({"error": {"message": "unknown or closed episode session"}}).encode(
                        "utf-8"
                    ),
                )
            turn = traj.append_turn(
                CapturedTurn(
                    len(traj.turns),
                    session_id,
                    prompt_ids,
                    comp_ids,
                    logps,
                    text,
                    finish_reason,
                    version,
                    exact_tokens=exact,
                    provider="vllm",
                    model=self.model,
                    cache_salt=str(forward["cache_salt"]) if "cache_salt" in forward else None,
                    tool_names=_extract_tool_names(req_payload),
                    unavailable=unavailable,
                )
            )
            event = format_rollout_stream_event(
                "rollout.turn",
                {
                    **turn.to_event_payload(),
                    "training_grade": traj.training_grade,
                    "prefix_breaks": traj.prefix_breaks,
                },
                session_id=session_id,
                seq=self._next_seq_locked(session_id),
            )
        if self._on_event is not None:
            self._on_event(event)

        cleaned = _strip_injected_token_fields(
            resp_payload,
            client_asked_token_ids=client_asked_tids,
            client_asked_logprobs=client_asked_lps,
        )
        if client_stream:
            return (
                200,
                "text/event-stream; charset=utf-8",
                (
                    _completion_response_to_sse_bytes(cleaned)
                    if is_completions
                    else _chat_response_to_sse_bytes(cleaned)
                ),
            )
        return 200, "application/json", json.dumps(cleaned, separators=(",", ":")).encode("utf-8")


def _terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=max(0.0, grace_s))
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10.0)


def run_agent_command(
    argv: Sequence[str],
    *,
    timeout_s: float,
    env: Mapping[str, str],
    cwd: str | os.PathLike[str],
    log_path: str | os.PathLike[str],
    grace_s: float = 5.0,
) -> dict[str, Any]:
    """Run one episode subprocess in its own process group and reap all descendants on exit/timeout."""
    started = time.monotonic()
    timed_out = False
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [str(a) for a in argv],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={str(k): str(v) for k, v in env.items()},
            cwd=os.fspath(cwd),
            start_new_session=True,
        )
        try:
            proc.wait(timeout=float(timeout_s))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _terminate_process_group(proc, grace_s=grace_s if timed_out else 0.0)
    tail = Path(log_path).read_bytes()[-2000:].decode("utf-8", errors="replace")
    return {
        "ok": not timed_out and proc.returncode == 0,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "duration_s": time.monotonic() - started,
        "output_tail": tail,
    }


@dataclass(frozen=True)
class TaskMdSpec:
    task_id: str
    name: str
    instruction: str
    frontmatter: dict[str, Any] = field(default_factory=dict)
    body: str = ""
    sections: dict[str, str] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    difficulty: str | None = None
    timeout_sec: float | None = None
    sandbox: dict[str, Any] = field(default_factory=dict)
    verifier: dict[str, Any] = field(default_factory=dict)
    oracle: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None
    task_dir: Path | None = None
    verifier_dir: Path | None = None
    oracle_dir: Path | None = None

    def to_actuator_task(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "prompt": self.instruction,
            "instruction": self.instruction,
            "tags": list(self.tags),
            "difficulty": self.difficulty,
            "timeout_sec": self.timeout_sec,
            "sandbox": dict(self.sandbox),
            "verifier": dict(self.verifier),
            "oracle": dict(self.oracle),
            "sections": dict(self.sections),
            "frontmatter": dict(self.frontmatter),
            "metadata": dict(self.metadata),
            "path": str(self.path) if self.path is not None else None,
            "task_dir": str(self.task_dir) if self.task_dir is not None else None,
            "verifier_dir": str(self.verifier_dir) if self.verifier_dir is not None else None,
            "oracle_dir": str(self.oracle_dir) if self.oracle_dir is not None else None,
        }


def _split_task_md_frontmatter(text: str, *, source: str) -> tuple[dict[str, Any], str]:
    lines = text.replace("\r\n", "\n").splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{source}: task.md must begin with YAML frontmatter delimited by '---'")
    closing_idx = next((i for i, ln in enumerate(lines[1:], start=1) if ln.strip() == "---"), None)
    if (closing_idx) is None:
        raise ValueError(f"{source}: task.md frontmatter is missing closing '---'")
    raw_fm = "".join(lines[1:closing_idx])
    try:
        loaded = yaml.safe_load(raw_fm) if raw_fm.strip() else {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML frontmatter: {exc}") from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{source}: task.md frontmatter must be a YAML mapping")
    return loaded, "".join(lines[closing_idx + 1 :]).lstrip("\n")


def _extract_task_md_sections(body: str, *, source: str) -> tuple[str, dict[str, str]]:
    matches = list(_TASK_SECTION_RE.finditer(body))
    if not matches:
        return _ESCAPED_SECTION_RE.sub(r"\1", body.strip()), {}
    preamble = body[: matches[0].start()].strip()
    sections = {}
    for idx, m in enumerate(matches):
        prefix, sep, suffix = m.group(1).strip().partition(":")
        key = f"{prefix.lower()}:{suffix}" if sep else prefix.lower()
        if key in sections:
            raise ValueError(f"{source}: duplicate section '## {key}' in task.md")
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sections[key] = _ESCAPED_SECTION_RE.sub(r"\1", body[m.end() : next_start].strip())
    return sections.get("prompt", _ESCAPED_SECTION_RE.sub(r"\1", preamble)).strip(), sections


def _as_optional_float(value: Any) -> float | None:
    return (
        float(value)
        if (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value))
        )
        else None
    )


def load_task_md(path: Path | str) -> TaskMdSpec:
    """Parse a ``task.md`` file (or a task folder containing ``task.md``) into :class:`TaskMdSpec`."""
    target = Path(path)
    if target.is_dir():
        target = target / TASK_MD_FILENAME
    if not target.is_file():
        raise FileNotFoundError(f"task.md file not found: {target}")
    frontmatter, body = _split_task_md_frontmatter(
        target.read_text(encoding="utf-8"), source=str(target)
    )
    instruction, sections = _extract_task_md_sections(body, source=str(target))
    task_dir = target.parent
    pdir = task_dir / "prompts"
    if pdir.is_dir():
        for pf in sorted(pdir.glob("*.md")):
            text = pf.read_text(encoding="utf-8").strip()
            if pf.stem == "user-persona":
                sections["user-persona"] = text
            elif pf.stem.startswith(("role.", "scene.")):
                prefix, _, rest = pf.stem.partition(".")
                sections[f"{prefix}:{rest}"] = text
    meta = dict(frontmatter["metadata"]) if isinstance(frontmatter.get("metadata"), Mapping) else {}
    fallback = task_dir.name if target.name.lower() == TASK_MD_FILENAME else target.stem
    name = (
        str(
            frontmatter.get("name")
            or frontmatter.get("task_id")
            or frontmatter.get("id")
            or meta.get("name")
            or fallback
        ).strip()
        or fallback
    )
    task_id = str(frontmatter.get("task_id") or frontmatter.get("id") or name).strip() or name
    raw_tags = frontmatter.get("tags") or meta.get("tags") or ()
    tags = (
        tuple(t.strip() for t in raw_tags.split(",") if t.strip())
        if isinstance(raw_tags, str)
        else (
            tuple(str(t).strip() for t in raw_tags if str(t).strip())
            if isinstance(raw_tags, Sequence)
            else ()
        )
    )
    raw_diff = frontmatter.get("difficulty") or meta.get("difficulty")
    difficulty = str(raw_diff).strip() if raw_diff is not None and str(raw_diff).strip() else None
    agent_blk = frontmatter.get("agent") if isinstance(frontmatter.get("agent"), Mapping) else {}
    timeout_sec = (
        _as_optional_float(frontmatter.get("timeout_sec"))
        or _as_optional_float(frontmatter.get("timeout"))
        or _as_optional_float(agent_blk.get("timeout_sec"))
    )
    sandbox = (
        dict(v)
        if isinstance(v := frontmatter.get("sandbox") or frontmatter.get("environment"), Mapping)
        else {}
    )
    verifier = dict(v) if isinstance(v := frontmatter.get("verifier"), Mapping) else {}
    oracle = (
        dict(v)
        if isinstance(v := frontmatter.get("oracle") or frontmatter.get("solution"), Mapping)
        else {}
    )
    verifier_dir = next(
        (d for d in (task_dir / "verifier", task_dir / "tests") if d.is_dir()), None
    )
    oracle_dir = next((d for d in (task_dir / "oracle", task_dir / "solution") if d.is_dir()), None)
    return TaskMdSpec(
        task_id,
        name,
        instruction,
        frontmatter,
        body,
        sections,
        tags,
        difficulty,
        timeout_sec,
        sandbox,
        verifier,
        oracle,
        meta,
        target.resolve(),
        task_dir.resolve(),
        verifier_dir.resolve() if verifier_dir else None,
        oracle_dir.resolve() if oracle_dir else None,
    )


def load_task_md_dir(root: Path | str) -> list[TaskMdSpec]:
    """Recursively load every ``task.md`` under ``root`` in deterministic sorted order."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Task directory not found: {base}")
    if base.is_file():
        return [load_task_md(base)]
    return [
        load_task_md(c)
        for c in sorted(base.rglob(TASK_MD_FILENAME))
        if c.is_file() and not any(part.startswith(".") for part in c.relative_to(base).parts[:-1])
    ]
