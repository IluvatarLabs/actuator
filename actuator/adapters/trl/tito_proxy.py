"""Exact-token capture for external agents, ``task.md`` loading, and the rollout stream.

:class:`ExternalAgentTitoProxy` is a loopback OpenAI-compatible HTTP proxy (no torch) between an
external agent, run as a subprocess (:func:`run_agent_command`), and the trainer's vLLM server.
Every model call asks vLLM for the prompt and answer token ids and their log-probabilities (with
a cache salt that changes at each weight sync, ``rl_stability.apply_cache_salt``) and checks that
each call's prompt extends the previous call's prompt and answer
(:func:`verify_prefix_extension`); :meth:`CapturedTrajectory.training_rows` turns an episode into
rows ``async_grpo`` trains on, and :meth:`CapturedTrajectory.to_benchflow_rollout_record` writes it
as a ``benchflow.rollout-stream.v1`` record. :func:`load_task_md` and :func:`load_task_md_dir` read
BenchFlow ``task.md`` tasks (YAML frontmatter, a ``## prompt`` section, ``verifier/test.sh``).
"""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from actuator.adapters.trl.rl_stability import apply_cache_salt
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

ROLLOUT_STREAM_SCHEMA = "benchflow.rollout-stream.v1"
ROLLOUT_STREAM_SCHEMA_VERSION = ROLLOUT_STREAM_SCHEMA
TASK_MD_FILENAME = "task.md"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap on inbound HTTP POST bodies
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
    """Return a list of ints if ``value`` is a sequence of non-bool ints, else ``None``."""
    if not isinstance(value, list):
        return None
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(int(item))
    return out


def _strict_finite_float_list(value: Any) -> list[float] | None:
    """Return a list of finite floats if ``value`` is a sequence of finite numbers, else ``None``."""
    if not isinstance(value, list):
        return None
    out: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        val = float(item)
        if not math.isfinite(val):
            return None
        out.append(val)
    return out


# ---------------------------------------------------------------------------
# Prefix-Extension Validator & Core Trajectory Data Structures
# ---------------------------------------------------------------------------


def verify_prefix_extension(
    prev_prompt_ids: Sequence[int],
    prev_completion_ids: Sequence[int],
    next_prompt_ids: Sequence[int],
) -> bool:
    """Return ``True`` iff ``next_prompt_ids`` starts with ``prev_prompt_ids + prev_completion_ids``.

    Multi-turn exact-token RL requires strict prefix invariance: every subsequent turn's
    engine-tokenized prompt must begin with the exact previous prompt token IDs followed by
    the previous sampled completion token IDs. Any mismatch indicates the external agent
    re-tokenized or mutated conversation history (causing BPE or chat-template drift).
    """
    prev_full: list[int] = []
    for tok in prev_prompt_ids:
        if isinstance(tok, bool) or not isinstance(tok, int):
            return False
        prev_full.append(int(tok))
    for tok in prev_completion_ids:
        if isinstance(tok, bool) or not isinstance(tok, int):
            return False
        prev_full.append(int(tok))
    if not prev_full or len(next_prompt_ids) < len(prev_full):
        return False
    for expected, actual in zip(prev_full, next_prompt_ids[: len(prev_full)], strict=True):
        if isinstance(actual, bool) or not isinstance(actual, int) or int(actual) != expected:
            return False
    return True


@dataclass
class CapturedTurn:
    """One captured model turn recorded by :class:`ExternalAgentTitoProxy`."""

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
        """Return ``True`` when this turn holds non-empty, length-matched exact IDs and logps."""
        if not self.exact_tokens:
            return False
        if not self.prompt_token_ids or not self.completion_token_ids or not self.per_token_logps:
            return False
        if len(self.completion_token_ids) != len(self.per_token_logps):
            return False
        return all(math.isfinite(lp) for lp in self.per_token_logps)

    def to_event_payload(self) -> dict[str, Any]:
        """Serialize this turn as a JSON-safe event payload."""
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
        """Serialize this turn as a ``benchflow.rollout-stream.v1`` call entry."""
        return {
            "index": self.turn_index,
            "provider": self.provider or None,
            "prompt_token_ids": list(self.prompt_token_ids) if self.prompt_token_ids else None,
            "completions": [
                {
                    "index": 0,
                    "token_ids": (
                        list(self.completion_token_ids) if self.completion_token_ids else None
                    ),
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
    """Complete multi-turn session captured through :class:`ExternalAgentTitoProxy`."""

    session_id: str
    turns: list[CapturedTurn] = field(default_factory=list)
    training_grade: bool = False
    prefix_breaks: int = 0
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.recompute_status()

    def recompute_status(self) -> None:
        """Recompute ``prefix_breaks`` and ``training_grade`` strictly from ``self.turns``."""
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
                if not turn.prefix_extended:
                    turn.prefix_extended = True
                continue
            prev = self.turns[idx - 1]
            if prev.prompt_token_ids and turn.prompt_token_ids:
                extended = verify_prefix_extension(
                    prev.prompt_token_ids,
                    prev.completion_token_ids,
                    turn.prompt_token_ids,
                )
                turn.prefix_extended = bool(turn.prefix_extended and extended)
            else:
                turn.prefix_extended = False
            if not turn.prefix_extended:
                breaks += 1

        self.prefix_breaks = breaks
        self.training_grade = bool(self.turns) and all_exact and breaks == 0

    def append_turn(self, turn: CapturedTurn) -> CapturedTurn:
        """Append a turn, verify prefix extension against the prior turn, and update status."""
        if self.turns:
            prev = self.turns[-1]
            if prev.prompt_token_ids and turn.prompt_token_ids:
                turn.prefix_extended = verify_prefix_extension(
                    prev.prompt_token_ids,
                    prev.completion_token_ids,
                    turn.prompt_token_ids,
                )
            else:
                turn.prefix_extended = False
        else:
            turn.prefix_extended = True
        self.turns.append(turn)
        self.recompute_status()
        return turn

    def training_rows(self) -> list[dict[str, Any]]:
        """The episode as rows a trainer learns from, built only from the tokens vLLM sampled.

        Consecutive calls whose prompt extends the previous call's prompt and answer form one
        row: the first call's prompt, then each answer (trained) and the tokens the agent added
        between calls, such as tool output or its next message (not trained). A call that does
        not extend the one before (the agent rewrote its history) starts a new row, and a call
        without exact token ids and log-probabilities is left out, so every trained token is
        one the policy sampled, with the log-probability it was sampled with (TRL's harness
        trainer splits a rewritten history into a new row the same way).
        """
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
            current["completion_ids"].extend(int(t) for t in turn.completion_token_ids)
            current["completion_mask"].extend([1] * len(turn.completion_token_ids))
            current["completion_logprobs"].extend(float(lp) for lp in turn.per_token_logps)
            current["calls"].append(turn.turn_index)
            current["end_policy_version"] = turn.policy_version
            current["text"] = turn.text
            prefix = prompt + [int(t) for t in turn.completion_token_ids]
        return rows

    def token_capture_summary(self) -> dict[str, Any]:
        """Build a ``benchflow.rollout-stream.v1``-compatible ``token_capture`` summary."""
        self.recompute_status()
        unavailable: dict[str, int] = {}
        providers: set[str] = set()
        complete_calls = 0
        break_indices: list[int] = []
        pairs = max(0, len(self.turns) - 1)
        extends = 0
        for idx, turn in enumerate(self.turns):
            if turn.provider:
                providers.add(turn.provider)
            for field_name, reason in turn.unavailable.items():
                key = f"{field_name}:{reason}"
                unavailable[key] = unavailable.get(key, 0) + 1
            if turn.has_valid_exact_tokens():
                complete_calls += 1
            if idx > 0:
                if turn.prefix_extended:
                    extends += 1
                else:
                    break_indices.append(turn.turn_index)
        return {
            "calls": len(self.turns),
            "captured_calls": len(self.turns),
            "complete_calls": complete_calls,
            "unavailable": dict(sorted(unavailable.items())),
            "prefix": {
                "pairs": pairs,
                "extends_previous_call": extends,
                "breaks": break_indices,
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
        """Serialize this trajectory as a ``benchflow.rollout-stream.v1`` rollout record."""
        self.recompute_status()
        kind = "agent" if any(t.tool_names for t in self.turns) else "chat"
        sequences = [
            {
                "thread": thread,
                "kind": kind,
                "calls": row["calls"],
                "prompt_ids": row["prompt_ids"],
                "completion_ids": row["completion_ids"],
                "completion_mask": row["completion_mask"],
                "completion_logprobs": row["completion_logprobs"],
            }
            for thread, row in enumerate(self.training_rows())
        ]
        model_name = next((t.model for t in self.turns if t.model), None)
        resolved_task = task if task is not None else self.metadata.get("task")
        resolved_agent = agent if agent is not None else self.metadata.get("agent")
        resolved_group_id = (
            group_id
            if group_id is not None
            else str(self.metadata.get("group_id") or resolved_task or self.session_id)
        )
        scored = self.reward is not None and math.isfinite(self.reward)
        if scored:
            outcome = "pass" if float(self.reward or 0.0) > 0.0 else "fail"
        else:
            outcome = "unscored"
        return {
            "schema": ROLLOUT_STREAM_SCHEMA,
            "schema_version": ROLLOUT_STREAM_SCHEMA,
            "job": str(self.metadata.get("job") or job),
            "rollout": self.session_id,
            "rollout_path": str(self.metadata.get("rollout_path") or self.session_id),
            "task": resolved_task,
            "agent": resolved_agent,
            "model": model_name,
            "group_id": resolved_group_id,
            "group": dict(self.metadata.get("group") or {}),
            "reward": self.reward,
            "scored": scored,
            "outcome": outcome,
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


# ---------------------------------------------------------------------------
# benchflow.rollout-stream.v1 Event Formatter
# ---------------------------------------------------------------------------


def format_rollout_stream_event(
    event_type: str,
    payload: Mapping[str, Any],
    *,
    session_id: str,
    seq: int,
) -> dict[str, Any]:
    """Format one live rollout-stream event compatible with ``benchflow.rollout-stream.v1`` and SSE."""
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


# ---------------------------------------------------------------------------
# Engine Response Parsing (vLLM / SGLang / OpenAI)
# ---------------------------------------------------------------------------


def _extract_tool_names(request_payload: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for tool in request_payload.get("tools") or ():
        if not isinstance(tool, Mapping):
            continue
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


def _extract_choice_tokens_and_logps(
    response_payload: Mapping[str, Any],
    request_payload: Mapping[str, Any],
    *,
    is_completions: bool,
) -> tuple[list[int], list[int], list[float], str, str, bool, dict[str, str]]:
    """Extract engine-native prompt IDs, completion IDs, logprobs, text, and exactness flags."""
    unavailable: dict[str, str] = {}
    choices = response_payload.get("choices")
    choice: Mapping[str, Any] = (
        choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    )
    meta_info = response_payload.get("meta_info")
    choice_meta = choice.get("meta_info")

    # 1. Prompt token IDs (top-level vLLM, per-choice vLLM, SGLang meta_info, or raw int-ID completions prompt).
    raw_prompt_ids = (
        response_payload.get("prompt_token_ids")
        if response_payload.get("prompt_token_ids") is not None
        else choice.get("prompt_token_ids")
    )
    if raw_prompt_ids is None and isinstance(meta_info, Mapping):
        raw_prompt_ids = meta_info.get("prompt_token_ids")
    if raw_prompt_ids is None and isinstance(choice_meta, Mapping):
        raw_prompt_ids = choice_meta.get("prompt_token_ids")
    if raw_prompt_ids is None and is_completions:
        req_prompt = request_payload.get("prompt")
        if _strict_int_list(req_prompt):
            raw_prompt_ids = req_prompt

    prompt_ids = _strict_int_list(raw_prompt_ids)
    if not prompt_ids:
        prompt_ids = []
        unavailable["prompt_token_ids"] = "missing"

    # 2. Completion text & finish reason.
    text = str(choice.get("text") or "")
    message = choice.get("message")
    if isinstance(message, Mapping) and not text:
        content = message.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
            )
    finish_reason = str(choice.get("finish_reason") or "")

    # 3. Per-token logprobs and fallback token IDs embedded in logprobs.
    parsed_lps: list[float] = []
    lp_valid = True
    lp_present = False
    lp_token_ids: list[int] = []
    lp_block = choice.get("logprobs")

    if isinstance(lp_block, Mapping):
        content_lps = lp_block.get("content")
        token_lps = lp_block.get("token_logprobs")
        if isinstance(content_lps, list) and content_lps:
            lp_present = True
            for entry in content_lps:
                if not isinstance(entry, Mapping):
                    lp_valid = False
                    break
                lp_val = entry.get("logprob")
                if isinstance(lp_val, bool) or not isinstance(lp_val, (int, float)):
                    lp_valid = False
                    break
                lp_f = float(lp_val)
                if not math.isfinite(lp_f):
                    lp_valid = False
                    break
                parsed_lps.append(lp_f)
                tid = entry.get("token_id")
                if tid is None:
                    tid = _parse_token_id_str(entry.get("token"))
                if isinstance(tid, int) and not isinstance(tid, bool):
                    lp_token_ids.append(int(tid))
        elif isinstance(token_lps, list) and token_lps:
            lp_present = True
            for lp_val in token_lps:
                if isinstance(lp_val, bool) or not isinstance(lp_val, (int, float)):
                    lp_valid = False
                    break
                lp_f = float(lp_val)
                if not math.isfinite(lp_f):
                    lp_valid = False
                    break
                parsed_lps.append(lp_f)
            raw_tokens = lp_block.get("tokens")
            if isinstance(raw_tokens, list):
                for tok in raw_tokens:
                    tid = _parse_token_id_str(tok)
                    if tid is not None:
                        lp_token_ids.append(tid)
    elif isinstance(choice.get("per_token_logps"), list):
        strict_lps = _strict_finite_float_list(choice.get("per_token_logps"))
        if strict_lps is not None:
            lp_present = bool(strict_lps)
            parsed_lps = strict_lps
        else:
            lp_present = True
            lp_valid = False
    elif isinstance(choice_meta, Mapping) and isinstance(
        choice_meta.get("output_token_logprobs"), list
    ):
        lp_present = True
        for item in choice_meta["output_token_logprobs"]:
            if not isinstance(item, (list, tuple)) or not item:
                lp_valid = False
                break
            lp_val = item[0]
            if isinstance(lp_val, bool) or not isinstance(lp_val, (int, float)):
                lp_valid = False
                break
            lp_f = float(lp_val)
            if not math.isfinite(lp_f):
                lp_valid = False
                break
            parsed_lps.append(lp_f)
            if len(item) >= 2 and isinstance(item[1], int) and not isinstance(item[1], bool):
                lp_token_ids.append(int(item[1]))

    if not lp_present:
        unavailable["logprobs"] = "missing"
    elif not lp_valid:
        unavailable["logprobs"] = "non_finite_or_malformed"
        parsed_lps = []

    # 4. Completion token IDs (vLLM choice["token_ids"], SGLang output_ids, or token_id: logprobs).
    raw_comp_ids = choice.get("token_ids")
    if raw_comp_ids is None and isinstance(choice_meta, Mapping):
        raw_comp_ids = choice_meta.get("output_token_ids") or choice_meta.get("output_ids")
    if raw_comp_ids is None and isinstance(meta_info, Mapping):
        raw_comp_ids = meta_info.get("output_token_ids") or meta_info.get("output_ids")

    comp_ids = _strict_int_list(raw_comp_ids)
    if not comp_ids and lp_token_ids and (not parsed_lps or len(lp_token_ids) == len(parsed_lps)):
        comp_ids = lp_token_ids
    if not comp_ids:
        comp_ids = []
        unavailable["completion_token_ids"] = "missing"

    if comp_ids and parsed_lps and len(comp_ids) != len(parsed_lps):
        unavailable["logprobs"] = "length_mismatch"

    exact_tokens = (
        bool(prompt_ids)
        and bool(comp_ids)
        and bool(parsed_lps)
        and lp_valid
        and len(comp_ids) == len(parsed_lps)
        and not unavailable
    )
    return prompt_ids, comp_ids, parsed_lps, text, finish_reason, exact_tokens, unavailable


def _strip_injected_token_fields(
    response_payload: Mapping[str, Any],
    *,
    client_asked_token_ids: bool,
    client_asked_logprobs: bool,
) -> dict[str, Any]:
    """Return a clean OpenAI-compatible response preserving everything the client requested."""
    if client_asked_token_ids and client_asked_logprobs:
        return dict(response_payload)
    out = dict(response_payload)
    if not client_asked_token_ids:
        out.pop("prompt_token_ids", None)
    raw_choices = out.get("choices")
    if isinstance(raw_choices, list):
        cleaned_choices: list[Any] = []
        for item in raw_choices:
            if not isinstance(item, Mapping):
                cleaned_choices.append(item)
                continue
            c = dict(item)
            if not client_asked_token_ids:
                c.pop("token_ids", None)
                c.pop("prompt_token_ids", None)
            if not client_asked_logprobs:
                c.pop("logprobs", None)
            cleaned_choices.append(c)
        out["choices"] = cleaned_choices
    return out


def _chat_response_to_sse_bytes(response_payload: Mapping[str, Any]) -> bytes:
    """Convert a non-streaming OpenAI chat completion response into valid SSE chunks."""
    resp_id = str(response_payload.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created = int(response_payload.get("created") or time.time())
    model = str(response_payload.get("model") or "")
    choices = response_payload.get("choices") or []
    choice = choices[0] if choices and isinstance(choices[0], Mapping) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), Mapping) else {}
    finish_reason = choice.get("finish_reason") or "stop"

    chunks: list[dict[str, Any]] = []
    first_delta: dict[str, Any] = {"role": str(msg.get("role") or "assistant")}
    if msg.get("content") is not None:
        first_delta["content"] = msg["content"]
    if msg.get("tool_calls"):
        first_delta["tool_calls"] = [
            {"index": i, **dict(tc)}
            for i, tc in enumerate(msg["tool_calls"])
            if isinstance(tc, Mapping)
        ]
    chunks.append(
        {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": first_delta, "finish_reason": None}],
        }
    )
    final_chunk: dict[str, Any] = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if response_payload.get("usage"):
        final_chunk["usage"] = response_payload["usage"]
    chunks.append(final_chunk)

    lines = [f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _completion_response_to_sse_bytes(response_payload: Mapping[str, Any]) -> bytes:
    """Convert a non-streaming OpenAI text completion response into valid SSE chunks."""
    resp_id = str(response_payload.get("id") or f"cmpl-{uuid.uuid4().hex[:12]}")
    created = int(response_payload.get("created") or time.time())
    model = str(response_payload.get("model") or "")
    raw_choices = response_payload.get("choices") or []
    choices_out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_choices):
        if not isinstance(item, Mapping):
            continue
        entry: dict[str, Any] = {
            "index": int(item.get("index", idx)),
            "text": str(item.get("text") or ""),
            "finish_reason": item.get("finish_reason") or "stop",
        }
        if "logprobs" in item:
            entry["logprobs"] = item["logprobs"]
        choices_out.append(entry)
    if not choices_out:
        choices_out = [{"index": 0, "text": "", "finish_reason": "stop"}]
    chunk: dict[str, Any] = {
        "id": resp_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": choices_out,
    }
    if response_payload.get("usage"):
        chunk["usage"] = response_payload["usage"]
    return (
        f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
        "data: [DONE]\n\n"
    ).encode()


# ---------------------------------------------------------------------------
# Local Loopback OpenAI-Compatible Exact-Token Capture Proxy
# ---------------------------------------------------------------------------


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _QuietThreadingHTTPServerV6(_QuietThreadingHTTPServer):
    address_family = socket.AF_INET6


def _is_ipv6_literal(host: str) -> bool:
    try:
        return isinstance(ipaddress.ip_address(host), ipaddress.IPv6Address)
    except ValueError:
        return False


class ExternalAgentTitoProxy:
    """Loopback OpenAI-compatible proxy in front of the trainer's vLLM server that records the
    exact tokens of every model call an external agent makes.

    Each episode gets its own address, ``/sessions/<id>/v1``, opened by the trainer
    (:meth:`open_session`) and told to the agent as ``OPENAI_BASE_URL``; a call to any other
    session is refused. Every request must carry the run's key (``OPENAI_API_KEY``), a loopback
    ``Host`` (a page another site serves cannot reach it by DNS rebinding) and no foreign
    ``Origin``. The proxy forwards ``/v1/chat/completions`` and ``/v1/completions`` with the run's
    own model name and sampling settings (the trainer's importance weights assume the policy it
    sampled from), asks vLLM for the prompt and answer token ids and their log-probabilities
    (``return_token_ids``, ``logprobs``) under a cache salt that changes with each weight sync,
    caps the answer tokens an episode may write at the run's ``max_completion_length``, and
    checks that each call's prompt extends the previous call's prompt and answer (Miles's TITO
    session middleware, BenchFlow's ``token_capture``).
    """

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
        clean_host = str(host).strip()
        if clean_host not in _LOOPBACK_HOSTS:
            raise ActuatorRefusal(
                f"The agent proxy listens on this computer only (127.0.0.1, localhost or ::1), "
                f"not {host!r}.",
                code="refused",
                facts={"host": host},
            )
        clean_upstream = str(upstream_base_url).strip().rstrip("/")
        if not clean_upstream.startswith(("http://", "https://")):
            raise ValueError(
                f"upstream_base_url must start with http:// or https://, got {upstream_base_url!r}"
            )
        if clean_upstream.endswith("/v1"):
            clean_upstream = clean_upstream[: -len("/v1")]

        self.upstream_base_url = clean_upstream
        self.model = str(model)
        self._host = clean_host
        self._requested_port = int(port)
        self._upstream_api_key = upstream_api_key
        self.access_key = access_key or secrets.token_urlsafe(24)
        self._sampling = {k: v for k, v in dict(sampling or {}).items() if v is not None}
        self._max_completion_tokens = (
            int(max_completion_tokens) if max_completion_tokens else None
        )
        self._max_sessions = max(1, int(max_sessions))
        self.run_id = str(run_id or "run")
        self._policy_version_fn = policy_version_fn
        self._use_cache_salt = bool(use_cache_salt)
        self._cache_salt_supported = True
        self.timeout = float(timeout)
        self._on_event = on_event
        self._before_forward = before_forward
        self._after_forward = after_forward
        # A loopback upstream is reached directly, never through a proxy from the environment.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self._lock = threading.RLock()
        self._sessions: dict[str, CapturedTrajectory] = {}
        self._event_seq: dict[str, int] = {}
        self._server: _QuietThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_host: str | None = None
        self._bound_port: int | None = None

    def set_model(self, model: str) -> None:
        """The name later calls are forwarded under: the policy's newest adapter after each update
        on ``training.vllm_sync: adapter`` (vLLM serves an adapter as a model of its own name)."""
        with self._lock:
            self.model = str(model)

    @property
    def policy_version(self) -> int:
        return int(self._policy_version_fn()) if self._policy_version_fn is not None else 0

    @property
    def base_url(self) -> str:
        with self._lock:
            if self._bound_host is None or self._bound_port is None:
                raise RuntimeError("ExternalAgentTitoProxy is not running; call start() first")
            host = f"[{self._bound_host}]" if ":" in self._bound_host else self._bound_host
            return f"http://{host}:{self._bound_port}"

    def session_url(self, session_id: str) -> str:
        """The OpenAI base URL (``.../sessions/<id>/v1``) an agent is given for one episode."""
        clean_sid = str(session_id).strip()
        if not clean_sid:
            raise ValueError("session_id must be a non-empty string")
        quoted = urllib.parse.quote(clean_sid, safe="")
        return f"{self.base_url}/sessions/{quoted}/v1"

    def open_session(self, session_id: str, *, metadata: Mapping[str, Any] | None = None) -> str:
        """Register one episode's session; calls to an unregistered session are refused."""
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
        """End an episode's session: attach its reward, emit ``rollout.completed`` and return
        what it captured (``None`` for a session never opened). Later calls to it are refused."""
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

    def start(self) -> ExternalAgentTitoProxy:
        """Start the loopback HTTP proxy in a background daemon thread."""
        with self._lock:
            if self._server is not None:
                return self
            proxy = self

            class _Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format: str, *args: Any) -> None:
                    logger.debug("agent proxy: " + format, *args)

                def _send_bytes(
                    self,
                    status: int,
                    body: bytes,
                    *,
                    content_type: str = "application/json",
                ) -> None:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if body:
                        self.wfile.write(body)

                def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
                    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                    self._send_bytes(status, raw, content_type="application/json")

                def _refused(self) -> str | None:
                    """Why this request is refused (Host, Origin, key), or ``None``."""
                    host = str(self.headers.get("Host") or "")
                    if not proxy._loopback_authority(host):
                        return "403:the Host header must name this computer"
                    origin = self.headers.get("Origin")
                    if origin is not None and not proxy._loopback_origin(str(origin)):
                        return "403:requests from web pages are not accepted"
                    given = str(self.headers.get("Authorization") or "")
                    token = given[7:].strip() if given.lower().startswith("bearer ") else ""
                    if not hmac.compare_digest(token.encode(), proxy.access_key.encode()):
                        return "401:missing or wrong key (OPENAI_API_KEY)"
                    return None

                def _route(self) -> tuple[str, str] | None:
                    """``(session, route)`` of an open session's path, else ``None`` (answered)."""
                    refused = self._refused()
                    if refused is not None:
                        status, _, message = refused.partition(":")
                        self._send_json(int(status), {"error": {"message": message}})
                        return None
                    path = urllib.parse.urlsplit(self.path).path
                    match = _SESSION_PATH_RE.match(path)
                    if match is None:
                        message = (
                            "This run starts the agent itself on each task and gives each episode "
                            "its own address under this one, /sessions/<episode>/v1, as "
                            "OPENAI_BASE_URL."
                        )
                        self._send_json(404, {"error": {"message": message}})
                        return None
                    sid = urllib.parse.unquote(match.group(1)).strip()
                    with proxy._lock:
                        known = sid in proxy._sessions
                    if not known:
                        self._send_json(
                            404, {"error": {"message": "unknown or closed episode session"}}
                        )
                        return None
                    return sid, match.group(2)

                def do_GET(self) -> None:  # noqa: N802
                    routed = self._route()
                    if routed is None:
                        return
                    if routed[1] == "/v1/models":
                        listing = {"object": "list", "data": [{"id": proxy.model, "object": "model"}]}
                        self._send_json(200, listing)
                        return
                    self._send_json(404, {"error": {"message": f"Unknown route {routed[1]!r}"}})

                def do_POST(self) -> None:  # noqa: N802
                    routed = self._route()
                    if routed is None:
                        return
                    session_id, route = routed
                    if route not in ("/v1/chat/completions", "/v1/completions"):
                        self._send_json(404, {"error": {"message": f"Unknown route {route!r}"}})
                        return
                    length_raw = self.headers.get("Content-Length")
                    try:
                        length = int(length_raw) if length_raw is not None else -1
                    except ValueError:
                        length = -1
                    if length < 0 or length > MAX_REQUEST_BODY_BYTES:
                        self._send_json(
                            411 if length_raw is None else 413,
                            {"error": {"message": "a Content-Length up to 16 MiB is required"}},
                        )
                        return
                    raw_body = self.rfile.read(length) if length else b""
                    try:
                        req_payload = json.loads(raw_body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                        return
                    if not isinstance(req_payload, dict):
                        self._send_json(
                            400, {"error": {"message": "Request body must be a JSON object"}}
                        )
                        return
                    status, content_type, resp_body = proxy._handle_generation_request(
                        session_id=session_id, route=route, req_payload=req_payload
                    )
                    self._send_bytes(status, resp_body, content_type=content_type)

            server_cls = (
                _QuietThreadingHTTPServerV6
                if _is_ipv6_literal(self._host)
                else _QuietThreadingHTTPServer
            )
            server = server_cls((self._host, self._requested_port), _Handler)
            bound_host, bound_port = server.server_address[:2]
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.1},
                name=f"actuator-agent-proxy-{bound_port}",
                daemon=True,
            )
            self._server = server
            self._thread = thread
            self._bound_host = str(bound_host)
            self._bound_port = int(bound_port)
            thread.start()
        return self

    def stop(self) -> None:
        """Shut down the loopback HTTP proxy."""
        with self._lock:
            server, thread = self._server, self._thread
            self._server = self._thread = None
            self._bound_host = self._bound_port = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def __enter__(self) -> ExternalAgentTitoProxy:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _loopback_authority(self, host_header: str) -> bool:
        """Whether a ``Host`` header names this computer, at the proxy's own port if one is given."""
        parts = urllib.parse.urlsplit(f"//{host_header.strip()}")
        try:
            port = parts.port
        except ValueError:
            return False
        if port is not None and port != self._bound_port:
            return False
        return (parts.hostname or "").lower() in _LOOPBACK_HOSTS

    def _loopback_origin(self, origin: str) -> bool:
        parts = urllib.parse.urlsplit(origin.strip())
        return (parts.hostname or "").lower() in _LOOPBACK_HOSTS

    def _next_seq_locked(self, session_id: str) -> int:
        seq = self._event_seq.get(session_id, 0)
        self._event_seq[session_id] = seq + 1
        return seq

    def _forward(self, route: str, payload: Mapping[str, Any]) -> tuple[int, dict[str, str], bytes]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._upstream_api_key:
            headers["Authorization"] = f"Bearer {self._upstream_api_key}"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            f"{self.upstream_base_url}{route}", data=body, headers=headers, method="POST"
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return (
                    int(getattr(resp, "status", 200)),
                    {k.lower(): v for k, v in resp.headers.items()},
                    resp.read(),
                )
        except urllib.error.HTTPError as exc:
            err_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return int(exc.code), err_headers, exc.read() if hasattr(exc, "read") else b""
        except Exception as exc:  # noqa: BLE001
            err = {"error": {"message": f"The model server did not answer: {exc}"}}
            return 502, {"content-type": "application/json"}, json.dumps(err).encode("utf-8")

    def _handle_generation_request(
        self,
        *,
        session_id: str,
        route: str,
        req_payload: dict[str, Any],
    ) -> tuple[int, str, bytes]:
        is_completions = route == "/v1/completions"
        client_stream = bool(req_payload.get("stream", False))
        client_asked_token_ids = bool(req_payload.get("return_token_ids", False))
        client_asked_logprobs = req_payload.get("logprobs") not in (None, False, 0)
        if req_payload.get("n", 1) not in (None, 1):
            err = {"error": {"message": "one answer per call (n=1): each is recorded as a turn"}}
            return 400, "application/json", json.dumps(err).encode("utf-8")

        with self._lock:
            traj = self._sessions.get(session_id)
            used = sum(len(t.completion_token_ids) for t in traj.turns) if traj else 0
        budget = (
            None if self._max_completion_tokens is None else self._max_completion_tokens - used
        )
        if budget is not None and budget <= 0:
            err = {
                "error": {
                    "message": "this episode has written its token budget (max_completion_length)"
                }
            }
            return 400, "application/json", json.dumps(err).encode("utf-8")

        forward_payload = dict(req_payload)
        with self._lock:
            forward_payload["model"] = self.model
        forward_payload.update(self._sampling)
        for key in ("max_tokens", "max_completion_tokens"):
            forward_payload.pop(key, None)
        asked = req_payload.get("max_completion_tokens") or req_payload.get("max_tokens")
        limits = [int(v) for v in (asked, budget) if isinstance(v, int) and v > 0]
        if limits:
            forward_payload["max_tokens"] = min(limits)
        if client_stream:
            # Capture the exact tokens from one non-streaming reply, then stream it back as SSE.
            forward_payload["stream"] = False
            forward_payload.pop("stream_options", None)
        forward_payload["return_token_ids"] = True
        forward_payload["logprobs"] = 1 if is_completions else True
        version = self.policy_version
        if self._use_cache_salt and self._cache_salt_supported and "cache_salt" not in forward_payload:
            forward_payload = apply_cache_salt(
                forward_payload, run_id=self.run_id, policy_version=version
            )

        # Weight syncs wait for calls in flight, and calls wait for a sync to end.
        if self._before_forward is not None and not self._before_forward():
            err = {"error": {"message": "the run is stopping"}}
            return 503, "application/json", json.dumps(err).encode("utf-8")
        try:
            status, resp_headers, resp_body = self._forward(route, forward_payload)
            if status in (400, 422) and "cache_salt" in forward_payload and not req_payload.get(
                "cache_salt"
            ):
                with self._lock:
                    first = self._cache_salt_supported
                    self._cache_salt_supported = False
                if first:
                    logger.warning(
                        "The model server at %s refused cache_salt (HTTP %d); sending without it.",
                        self.upstream_base_url,
                        status,
                    )
                forward_payload = {k: v for k, v in forward_payload.items() if k != "cache_salt"}
                status, resp_headers, resp_body = self._forward(route, forward_payload)
        finally:
            if self._after_forward is not None:
                self._after_forward()

        if status < 200 or status >= 300:
            return status, resp_headers.get("content-type", "application/json"), resp_body
        try:
            resp_payload = json.loads(resp_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return status, resp_headers.get("content-type", "application/json"), resp_body
        if not isinstance(resp_payload, dict):
            return status, resp_headers.get("content-type", "application/json"), resp_body

        prompt_ids, comp_ids, logps, text, finish_reason, exact, unavailable = (
            _extract_choice_tokens_and_logps(
                resp_payload, forward_payload, is_completions=is_completions
            )
        )
        with self._lock:
            traj = self._sessions.get(session_id)
            if traj is None:  # closed while the call was in flight: nothing to record into
                err = {"error": {"message": "unknown or closed episode session"}}
                return 404, "application/json", json.dumps(err).encode("utf-8")
            turn = traj.append_turn(
                CapturedTurn(
                    turn_index=len(traj.turns),
                    session_id=session_id,
                    prompt_token_ids=prompt_ids,
                    completion_token_ids=comp_ids,
                    per_token_logps=logps,
                    text=text,
                    finish_reason=finish_reason,
                    policy_version=version,
                    exact_tokens=exact,
                    timestamp=time.time(),
                    provider="vllm",
                    model=self.model,
                    cache_salt=(
                        str(forward_payload["cache_salt"])
                        if "cache_salt" in forward_payload
                        else None
                    ),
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
            client_asked_token_ids=client_asked_token_ids,
            client_asked_logprobs=client_asked_logprobs,
        )
        if client_stream:
            sse_bytes = (
                _completion_response_to_sse_bytes(cleaned)
                if is_completions
                else _chat_response_to_sse_bytes(cleaned)
            )
            return 200, "text/event-stream; charset=utf-8", sse_bytes
        return 200, "application/json", json.dumps(cleaned, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# One agent episode in its own process group
# ---------------------------------------------------------------------------


def _terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float) -> None:
    """SIGTERM the episode's whole process group, SIGKILL it after ``grace_s``, reap the child."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=max(0.0, grace_s))
    # Always follow with SIGKILL on the group: a grandchild may ignore SIGTERM or outlive a
    # child that exited on it.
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
    """Run one episode's process, ``argv`` in ``cwd`` with exactly ``env``, its output in
    ``log_path`` (POSIX only: agent training runs on Linux).

    The process starts its own session (``start_new_session``), so at ``timeout_s`` its whole
    process group, the agent and everything it started, gets SIGTERM, then SIGKILL after
    ``grace_s``, and is reaped: a hung agent ends its own episode and never stalls training
    (Miles runs each agent episode in a subprocess for the same reason). After a normal exit the
    group is killed too, so no background process an agent left outlives its episode. Returns
    ``ok`` (exit code 0), ``returncode``, ``timed_out``, ``duration_s`` and ``output_tail``."""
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


# ---------------------------------------------------------------------------
# task.md YAML Frontmatter + Markdown Instruction Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskMdSpec:
    """Parsed ``task.md`` specification (YAML frontmatter + Markdown prompt body)."""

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
        """Convert this ``task.md`` spec into a clean Actuator task dictionary."""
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
    normalized = text.replace("\r\n", "\n")
    lines = normalized.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{source}: task.md must begin with YAML frontmatter delimited by '---'")
    closing_idx: int | None = None
    for idx, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing_idx = idx
            break
    if closing_idx is None:
        raise ValueError(f"{source}: task.md frontmatter is missing closing '---'")
    frontmatter_raw = "".join(lines[1:closing_idx])
    body = "".join(lines[closing_idx + 1 :]).lstrip("\n")
    try:
        loaded = yaml.safe_load(frontmatter_raw) if frontmatter_raw.strip() else {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML frontmatter: {exc}") from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{source}: task.md frontmatter must be a YAML mapping")
    return loaded, body


def _unescape_section_headings(text: str) -> str:
    return _ESCAPED_SECTION_RE.sub(r"\1", text)


def _extract_task_md_sections(body: str, *, source: str) -> tuple[str, dict[str, str]]:
    matches = list(_TASK_SECTION_RE.finditer(body))
    if not matches:
        return _unescape_section_headings(body.strip()), {}
    preamble = body[: matches[0].start()].strip()
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        raw_key = match.group(1).strip()
        prefix, sep, suffix = raw_key.partition(":")
        key = f"{prefix.lower()}:{suffix}" if sep else prefix.lower()
        if key in sections:
            raise ValueError(f"{source}: duplicate section '## {key}' in task.md")
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        sections[key] = _unescape_section_headings(body[match.end() : next_start].strip())
    instruction = sections.get("prompt", _unescape_section_headings(preamble)).strip()
    return instruction, sections


def _as_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _as_optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def load_task_md(path: Path | str) -> TaskMdSpec:
    """Parse a ``task.md`` file (or a task folder containing ``task.md``) into :class:`TaskMdSpec`."""
    target = Path(path)
    if target.is_dir():
        target = target / TASK_MD_FILENAME
    if not target.is_file():
        raise FileNotFoundError(f"task.md file not found: {target}")

    text = target.read_text(encoding="utf-8")
    frontmatter, body = _split_task_md_frontmatter(text, source=str(target))
    instruction, sections = _extract_task_md_sections(body, source=str(target))

    task_dir = target.parent
    prompts_dir = task_dir / "prompts"
    if prompts_dir.is_dir():
        for prompt_file in sorted(prompts_dir.glob("*.md")):
            stem = prompt_file.stem
            sidecar_text = prompt_file.read_text(encoding="utf-8").strip()
            if stem == "user-persona":
                sections["user-persona"] = sidecar_text
            elif stem.startswith("role."):
                sections[f"role:{stem.removeprefix('role.')}"] = sidecar_text
            elif stem.startswith("scene."):
                sections[f"scene:{stem.removeprefix('scene.')}"] = sidecar_text

    meta = _as_mapping(frontmatter.get("metadata"))
    fallback_name = task_dir.name if target.name.lower() == TASK_MD_FILENAME else target.stem
    raw_name = (
        frontmatter.get("name")
        or frontmatter.get("task_id")
        or frontmatter.get("id")
        or meta.get("name")
        or fallback_name
    )
    name = str(raw_name).strip() or fallback_name
    task_id = str(frontmatter.get("task_id") or frontmatter.get("id") or name).strip() or name

    raw_tags = frontmatter.get("tags") or meta.get("tags") or ()
    if isinstance(raw_tags, str):
        tags = tuple(t.strip() for t in raw_tags.split(",") if t.strip())
    elif isinstance(raw_tags, Sequence):
        tags = tuple(str(t).strip() for t in raw_tags if str(t).strip())
    else:
        tags = ()

    raw_diff = frontmatter.get("difficulty") or meta.get("difficulty")
    difficulty = str(raw_diff).strip() if raw_diff is not None and str(raw_diff).strip() else None

    agent_block = _as_mapping(frontmatter.get("agent"))
    timeout_sec = (
        _as_optional_float(frontmatter.get("timeout_sec"))
        or _as_optional_float(frontmatter.get("timeout"))
        or _as_optional_float(agent_block.get("timeout_sec"))
    )

    sandbox = _as_mapping(frontmatter.get("sandbox") or frontmatter.get("environment"))
    verifier = _as_mapping(frontmatter.get("verifier"))
    oracle = _as_mapping(frontmatter.get("oracle") or frontmatter.get("solution"))

    verifier_dir = next(
        (d for d in (task_dir / "verifier", task_dir / "tests") if d.is_dir()),
        None,
    )
    oracle_dir = next(
        (d for d in (task_dir / "oracle", task_dir / "solution") if d.is_dir()),
        None,
    )

    return TaskMdSpec(
        task_id=task_id,
        name=name,
        instruction=instruction,
        frontmatter=frontmatter,
        body=body,
        sections=sections,
        tags=tags,
        difficulty=difficulty,
        timeout_sec=timeout_sec,
        sandbox=sandbox,
        verifier=verifier,
        oracle=oracle,
        metadata=meta,
        path=target.resolve(),
        task_dir=task_dir.resolve(),
        verifier_dir=verifier_dir.resolve() if verifier_dir is not None else None,
        oracle_dir=oracle_dir.resolve() if oracle_dir is not None else None,
    )


def load_task_md_dir(root: Path | str) -> list[TaskMdSpec]:
    """Recursively load every ``task.md`` under ``root`` in deterministic sorted order."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Task directory not found: {base}")
    if base.is_file():
        return [load_task_md(base)]
    found: list[Path] = []
    for candidate in sorted(base.rglob(TASK_MD_FILENAME)):
        if not candidate.is_file():
            continue
        rel_parts = candidate.relative_to(base).parts
        if any(part.startswith(".") for part in rel_parts[:-1]):
            continue
        found.append(candidate)
    return [load_task_md(path) for path in found]
