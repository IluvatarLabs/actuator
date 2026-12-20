"""First-class LLM-as-a-judge reward and evaluator (OpenAI-compatible HTTP client).

Stdlib-only (zero third-party imports so ``actuator.probes`` remains lightweight).
Works out of the box with:

- Local vLLM servers (``judge:vllm/<model>`` or ``judge:<model>@http://localhost:8000/v1``)
- Local Ollama servers (``judge:ollama/<model>`` -> ``http://localhost:11434/v1``)
- Any OpenAI-compatible remote API using standard env vars (``ACTUATOR_JUDGE_API_KEY``,
  ``OPENAI_API_KEY``, ``ACTUATOR_JUDGE_BASE_URL``, ``OPENAI_BASE_URL``)

Features modeled on Prime Intellect's ``verifiers`` judge layer:
- Concurrent ``asyncio`` batched grading bounded by ``max_concurrency``
- Safe single-pass prompt placeholder substitution (never crashes on JSON braces or
  re-expands substituted prompt fields)
- Structured score (``0.0..1.0``) and binary (``yes``/``no``) verdict parsing
- Strict failure semantics (unparseable or failed responses return ``None`` -> ``NaN``
  in GRPO rather than poisoning gradients with fake zeros)
- Transient-error retries with exponential backoff and full token/cost accounting
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.audit.spend import (
    SpendError,
    SpendLedger,
    active_spend_ledger,
)
from actuator.eval.providers import (
    ParsedProvider,
    complete_text_with_usage,
    parse_provider_spec,
    require_capability,
)
from actuator.probes.envs.base import completion_text, extract_fenced_block, strip_think_block
from actuator.probes.envs.math_verify import extract_boxed

__all__ = [
    "DEFAULT_BINARY_RUBRIC",
    "DEFAULT_SCORE_RUBRIC",
    "JudgeAccounting",
    "JudgeConfig",
    "JudgeResult",
    "JudgeUsage",
    "LLMJudge",
    "judge_reward",
    "parse_judge_score",
    "parse_judge_spec",
    "render_rubric_prompt",
]

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

DEFAULT_SCORE_RUBRIC = (
    "You are a strict, impartial grader evaluating an assistant's response.\n"
    "Score the response on a continuous scale from 0.0 (completely wrong/unhelpful) "
    "to 1.0 (completely accurate and satisfies all instructions).\n"
    "{rubric_section}"
    "\nPrompt:\n{prompt}\n"
    "{reference_section}"
    "\nAssistant response:\n{completion}\n\n"
    'Respond with a JSON object only: {"score": <float between 0.0 and 1.0>, "reason": "<brief justification>"}.'
)

DEFAULT_BINARY_RUBRIC = (
    "You are a strict, impartial grader evaluating whether an assistant's response is correct.\n"
    "{rubric_section}"
    "\nPrompt:\n{prompt}\n"
    "{reference_section}"
    "\nAssistant response:\n{completion}\n\n"
    'Respond with a JSON object only: {"verdict": "YES" or "NO", "reason": "<brief justification>"}.'
)


@dataclass
class JudgeUsage:
    """Token and estimated USD cost usage of a single judge call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class JudgeAccounting:
    """Thread-safe cumulative token, retry, failure, and cost accounting."""

    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    parse_failed: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record(
        self,
        *,
        usage: JudgeUsage,
        ok: bool,
        parse_failed: bool = False,
        retries: int = 0,
    ) -> None:
        with self._lock:
            self.calls += 1
            if ok:
                self.succeeded += 1
            else:
                self.failed += 1
            if parse_failed:
                self.parse_failed += 1
            self.retries += retries
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            self.total_tokens += usage.total_tokens
            self.estimated_cost_usd += usage.estimated_cost_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "parse_failed": self.parse_failed,
                "retries": self.retries,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            }


@dataclass
class JudgeResult:
    """Outcome of grading one prompt/completion pair with :class:`LLMJudge`."""

    score: float | None
    raw_text: str = ""
    reasoning: str = ""
    usage: JudgeUsage = field(default_factory=JudgeUsage)
    error: str | None = None
    retries: int = 0


@dataclass
class JudgeConfig:
    """Configuration for :class:`LLMJudge`."""

    model: str
    base_url: str = DEFAULT_OPENAI_BASE_URL
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    mode: Literal["score", "binary"] = "score"
    rubric: str | None = None
    prompt_template: str | None = None
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 256
    timeout: float = 60.0
    max_retries: int = 3
    retry_backoff: float = 0.5
    max_concurrency: int = 16
    prompt_cost_per_million: float = 0.0
    completion_cost_per_million: float = 0.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    provider_kind: str = "openai_compat"
    cli_id: str | None = None
    raw_spec: str = ""
    mask_pii: bool = False

    def resolved_api_key(self) -> str:
        if self.api_key is not None:
            return self.api_key
        for env_name in ("ACTUATOR_JUDGE_API_KEY", self.api_key_env, "OPENAI_API_KEY"):
            val = os.environ.get(env_name)
            if val:
                return val
        return ""

    def resolved_base_url(self) -> str:
        return self.base_url.rstrip("/")


def parse_judge_spec(spec: str) -> JudgeConfig:
    """Parse a ``judge:<model_or_spec>`` string into a :class:`JudgeConfig`.

    Accepted forms:
    - ``judge:gpt-4o-mini``
    - ``judge:ollama/llama3.1:8b`` (or ``judge:ollama:qwen3:8b``)
    - ``judge:vllm/Qwen/Qwen2.5-7B-Instruct``
    - ``judge:my-model@http://localhost:8000/v1``
    - Any of the above with optional query params:
      ``?mode=binary&timeout=30&max_concurrency=8&base_url=...&rubric=...``
    """
    raw = spec.strip()
    if raw.startswith("judge:group:"):
        from actuator.probes.group_judge import parse_group_judge_spec

        return parse_group_judge_spec(raw)
    if raw.startswith("judge:"):
        raw = raw.removeprefix("judge:").strip()
    if not raw:
        raise ValueError(
            "judge: is followed by no model. Name one such as judge:gpt-4o-mini, "
            "judge:ollama/qwen3:8b, or judge:model@http://localhost:8000/v1"
        )

    query_params: dict[str, str] = {}
    if "?" in raw:
        target, query = raw.split("?", 1)
        for key, values in urllib.parse.parse_qs(query, keep_blank_values=False).items():
            if values:
                query_params[key.strip()] = values[-1].strip()
    else:
        target = raw

    target = target.strip()
    if not target:
        raise ValueError("judge: missing model name before '?'")

    require_capability(target, "rubric_facts", context="rubric/reward judging")

    if target.startswith(("cli:", "anthropic/", "openrouter/", "vllm://", "ollama://")):
        parsed = parse_provider_spec(target)
        provider_kind = parsed.kind
        cli_id = parsed.cli_id
        model = parsed.model or (f"cli:{parsed.cli_id}" if parsed.cli_id else "")
        base_url = parsed.base_url
        api_key: str | None = parsed.api_key or None
    else:
        provider_kind = "openai_compat"
        cli_id = None
        base_url = (
            os.environ.get("ACTUATOR_JUDGE_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        )
        api_key = None
        model = target

        if "@http://" in target or "@https://" in target:
            model_part, endpoint = target.rsplit("@", 1)
            model = model_part.strip()
            base_url = endpoint.strip()
            if not model:
                raise ValueError(f"judge: missing model name before '@{endpoint}'")
        elif target.startswith("ollama/"):
            model = target.removeprefix("ollama/").strip()
            base_url = os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
            api_key = "ollama"
            provider_kind = "ollama"
        elif target.startswith("ollama:"):
            model = target.removeprefix("ollama:").strip()
            base_url = os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
            api_key = "ollama"
            provider_kind = "ollama"
        elif target.startswith("vllm/"):
            model = target.removeprefix("vllm/").strip()
            base_url = (
                os.environ.get("ACTUATOR_JUDGE_BASE_URL")
                or os.environ.get("VLLM_BASE_URL")
                or DEFAULT_VLLM_BASE_URL
            )
            api_key = os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY"
            provider_kind = "vllm"

    if not model:
        raise ValueError(f"judge: empty model name in {spec!r}")

    if "base_url" in query_params:
        base_url = query_params["base_url"]
    if (
        provider_kind not in ("cli", "anthropic")
        and not base_url.endswith("/v1")
        and not base_url.rstrip("/").endswith("/chat/completions")
    ):
        # Keep custom paths intact when the user supplied a path segment beyond host:port.
        parsed_url = urllib.parse.urlparse(base_url)
        if parsed_url.path in ("", "/"):
            base_url = base_url.rstrip("/") + "/v1"

    mode_raw = query_params.get("mode", "score").lower()
    if mode_raw not in ("score", "binary"):
        raise ValueError(f"judge: mode must be 'score' or 'binary', got {mode_raw!r}")
    mode: Literal["score", "binary"] = "binary" if mode_raw == "binary" else "score"

    rubric = query_params.get("rubric")
    if "rubric_file" in query_params:
        from pathlib import Path

        rubric_path = Path(query_params["rubric_file"]).expanduser()
        if not rubric_path.is_file():
            raise ValueError(f"judge: rubric_file {str(rubric_path)!r} does not exist")
        rubric = rubric_path.read_text(encoding="utf-8")

    def _float_param(name: str, default: float) -> float:
        if name not in query_params:
            return default
        try:
            val = float(query_params[name])
        except ValueError as exc:
            raise ValueError(f"judge: {name} must be a number, got {query_params[name]!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"judge: {name} must be finite")
        return val

    def _int_param(name: str, default: int, minimum: int = 0) -> int:
        if name not in query_params:
            return default
        try:
            val = int(query_params[name])
        except ValueError as exc:
            raise ValueError(f"judge: {name} must be an integer, got {query_params[name]!r}") from exc
        if val < minimum:
            raise ValueError(f"judge: {name} must be >= {minimum}, got {val}")
        return val

    default_concurrency = 2 if provider_kind == "cli" else 16
    mask_pii = query_params.get("mask_pii", "").lower() in ("1", "true", "yes", "on")
    return JudgeConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        api_key_env=query_params.get("api_key_env", "OPENAI_API_KEY"),
        mode=mode,
        rubric=rubric,
        temperature=_float_param("temperature", 0.0),
        max_tokens=_int_param("max_tokens", 256, minimum=1),
        timeout=_float_param("timeout", 120.0 if provider_kind == "cli" else 60.0),
        max_retries=_int_param("max_retries", 3, minimum=0),
        max_concurrency=_int_param("max_concurrency", default_concurrency, minimum=1),
        prompt_cost_per_million=_float_param("prompt_cost", 0.0),
        completion_cost_per_million=_float_param("completion_cost", 0.0),
        provider_kind=provider_kind,
        cli_id=cli_id,
        raw_spec=target,
        mask_pii=mask_pii,
    )


def render_rubric_prompt(template: str, fields: Mapping[str, Any]) -> str:
    """Substitute documented placeholders in a single pass.

    Unlike ``str.format``, literal braces (e.g. JSON instructions) never raise and
    substituted values containing ``{answer}`` are never re-scanned.
    """
    if not fields:
        return template
    pattern = re.compile(r"\{(" + "|".join(re.escape(k) for k in fields) + r")\}")
    return pattern.sub(lambda match: str(fields[match.group(1)]), template)


def _format_prompt_text(prompt: Any) -> str:
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Sequence):
        lines: list[str] = []
        for msg in prompt:
            if isinstance(msg, Mapping):
                role = msg.get("role", "user")
                content = msg.get("content", "")
                lines.append(f"{role}: {content}")
            else:
                lines.append(str(msg))
        return "\n".join(lines)
    return str(prompt)


def _clamp_unit(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    if 0.0 <= value <= 1.0:
        return float(value)
    return None


def _parse_ratio_or_number(token: str) -> float | None:
    s = token.strip()
    if not s:
        return None
    pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
    if pct:
        val = float(pct.group(1)) / 100.0
        return max(0.0, min(1.0, val)) if math.isfinite(val) else None
    frac = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if frac:
        num, den = float(frac.group(1)), float(frac.group(2))
        if den > 0 and math.isfinite(num) and math.isfinite(den):
            return max(0.0, min(1.0, num / den))
        return None
    num_match = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    if num_match:
        val = float(s)
        return _clamp_unit(val)
    return None


_POSITIVE_WORDS = frozenset({"yes", "pass", "passed", "true", "correct", "1", "1.0"})
_NEGATIVE_WORDS = frozenset({"no", "fail", "failed", "false", "incorrect", "0", "0.0"})


def _parse_binary_token(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        if raw == 1 or raw == 1.0:
            return 1.0
        if raw == 0 or raw == 0.0:
            return 0.0
        return None
    text = str(raw).strip().lower().strip(".,:;!\"'")
    if text in _POSITIVE_WORDS:
        return 1.0
    if text in _NEGATIVE_WORDS:
        return 0.0
    return None


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    for candidate in (text, extract_fenced_block(text, languages=("json",)) or ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    # Fall back to last top-level {...} object in text (preserving nested dicts).
    decoder = json.JSONDecoder()
    last_dict: dict[str, Any] | None = None
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except ValueError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            last_dict = obj
        idx = end
    return last_dict


def parse_judge_score(
    content: str | None,
    *,
    mode: Literal["score", "binary"] = "score",
) -> tuple[float | None, str]:
    """Parse ``(score_in_0_1_or_None, reasoning)`` from a judge completion.

    Returns ``(None, "")`` when the reply is truncated (unclosed ``<think>``) or
    contains no valid score/verdict.
    """
    cleaned = strip_think_block(content or "")
    if cleaned is None or not cleaned:
        return None, ""

    # 1. Structured JSON payload first.
    obj = _extract_json_dict(cleaned)
    if obj is not None:
        reason = str(obj.get("reason") or obj.get("reasoning") or obj.get("explanation") or "")
        if mode == "binary":
            for key in ("verdict", "pass", "correct", "score", "label", "answer"):
                if key in obj:
                    parsed = _parse_binary_token(obj[key])
                    if parsed is not None:
                        return parsed, reason
                    if isinstance(obj[key], (int, float)) and 0.0 <= float(obj[key]) <= 1.0:
                        return (1.0 if float(obj[key]) >= 0.5 else 0.0), reason
            return None, reason
        for key in ("score", "rating", "reward", "verdict", "pass", "correct"):
            if key in obj:
                val = obj[key]
                if isinstance(val, bool):
                    return (1.0 if val else 0.0), reason
                if isinstance(val, (int, float)):
                    clamped = _clamp_unit(float(val))
                    if clamped is not None:
                        return clamped, reason
                if isinstance(val, str):
                    parsed = _parse_ratio_or_number(val)
                    if parsed is not None:
                        return parsed, reason
                    bval = _parse_binary_token(val)
                    if bval is not None:
                        return bval, reason
        return None, reason

    # 2. Boxed answer or explicit FINAL SCORE / SCORE / VERDICT lines.
    boxed = extract_boxed(cleaned)
    if boxed is not None:
        if mode == "binary":
            bval = _parse_binary_token(boxed)
            if bval is not None:
                return bval, cleaned
        else:
            sval = _parse_ratio_or_number(boxed) or _parse_binary_token(boxed)
            if sval is not None:
                return sval, cleaned

    if mode == "binary":
        verdict_re = re.compile(
            r"(?:^|\n)\s*(?:FINAL\s+)?(?:JUDGMENT|VERDICT|ANSWER|RESULT)\s*(?:IS\s*)?[:\-]?\s*"
            r"(YES|NO|PASS|PASSED|FAIL|FAILED|TRUE|FALSE|CORRECT|INCORRECT)\b",
            re.IGNORECASE,
        )
        matches = verdict_re.findall(cleaned)
        if matches:
            return _parse_binary_token(matches[-1]), cleaned
        # Plain single-word reply like "YES" or "NO."
        first_token = _parse_binary_token(cleaned)
        if first_token is not None:
            return first_token, cleaned
        return None, cleaned

    # Continuous score patterns: "FINAL SCORE: 0.85", "Score: 8/10", "Rating: 90%"
    score_re = re.compile(
        r"(?:^|\n)\s*(?:FINAL\s+)?(?:SCORE|RATING|REWARD|GRADE)\s*(?:IS\s*)?[:\-]?\s*"
        r"(-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?|\s*%)?)",
        re.IGNORECASE,
    )
    matches = score_re.findall(cleaned)
    if matches:
        parsed = _parse_ratio_or_number(matches[-1])
        if parsed is not None:
            return parsed, cleaned

    # Bare number/fraction/percentage reply.
    bare = _parse_ratio_or_number(cleaned)
    if bare is not None:
        return bare, cleaned
    return None, cleaned


class _HTTPErrorInfo(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _stdlib_post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = ""
        with contextlib.suppress(Exception):
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise _HTTPErrorInfo(int(exc.code), f"HTTP {exc.code}: {detail or exc.reason}") from exc


TransportFn = Callable[[str, Mapping[str, Any], Mapping[str, str], float], dict[str, Any]]


def _estimate_payload_input_tokens(payload: Mapping[str, Any]) -> int:
    """Conservative upper-bound input token estimate for pre-call spend reservation."""
    messages = payload.get("messages") or ()
    total_chars = 0
    for msg in messages:
        if isinstance(msg, Mapping):
            total_chars += len(str(msg.get("content") or ""))
    return max(1, math.ceil(total_chars / 3.0)) + 32


def _response_text_len(response: Mapping[str, Any]) -> int:
    choices = response.get("choices") or ()
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            return len(str(msg.get("content") or ""))
        if "text" in choices[0]:
            return len(str(choices[0].get("text") or ""))
    return 0


class LLMJudge:
    """Async batched OpenAI-compatible LLM-as-a-judge grader with retries and accounting."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        transport: TransportFn | None = None,
        spend_ledger: SpendLedger | None = None,
    ) -> None:
        require_capability(
            config.raw_spec or config.model, "rubric_facts", context="rubric/reward judging"
        )
        self.config = config
        self._transport: TransportFn = transport or _stdlib_post_json
        self._spend_ledger = spend_ledger
        self.accounting = JudgeAccounting()

    @classmethod
    def from_spec(
        cls,
        spec: str,
        *,
        transport: TransportFn | None = None,
        spend_ledger: SpendLedger | None = None,
    ) -> LLMJudge:
        return cls(parse_judge_spec(spec), transport=transport, spend_ledger=spend_ledger)

    def _resolve_spend_ledger(self) -> SpendLedger | None:
        return self._spend_ledger if self._spend_ledger is not None else active_spend_ledger()

    def build_messages(
        self,
        *,
        prompt: Any,
        completion: Any,
        answer: Any = None,
        rubric: str | None = None,
    ) -> list[dict[str, str]]:
        effective_rubric = rubric if rubric is not None else self.config.rubric
        template = self.config.prompt_template
        if template is None:
            template = DEFAULT_BINARY_RUBRIC if self.config.mode == "binary" else DEFAULT_SCORE_RUBRIC

        prompt_str = _format_prompt_text(prompt)
        completion_str = completion_text(completion)
        answer_str = "" if answer is None else str(answer)
        rubric_section = f"\nGrading rubric:\n{effective_rubric}\n" if effective_rubric else ""
        reference_section = f"\nReference answer:\n{answer_str}\n" if answer_str else ""

        user_content = render_rubric_prompt(
            template,
            {
                "prompt": prompt_str,
                "question": prompt_str,
                "completion": completion_str,
                "response": completion_str,
                "answer": answer_str,
                "reference": answer_str,
                "rubric": effective_rubric or "",
                "rubric_section": rubric_section,
                "reference_section": reference_section,
            },
        )
        messages: list[dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": user_content})
        return messages

    def _endpoint_url(self) -> str:
        base = self.config.resolved_base_url()
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.config.extra_headers}
        key = self.config.resolved_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _extract_usage(self, response: Mapping[str, Any]) -> JudgeUsage:
        raw = response.get("usage")
        if not isinstance(raw, Mapping):
            return JudgeUsage()
        p_tok = int(raw.get("prompt_tokens") or 0)
        c_tok = int(raw.get("completion_tokens") or 0)
        t_tok = int(raw.get("total_tokens") or (p_tok + c_tok))
        cost = (
            p_tok * self.config.prompt_cost_per_million / 1_000_000.0
            + c_tok * self.config.completion_cost_per_million / 1_000_000.0
        )
        return JudgeUsage(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=cost,
        )

    def _call_with_retries_sync(
        self,
        payload: Mapping[str, Any],
        *,
        ledger: SpendLedger | None = None,
    ) -> tuple[dict[str, Any], int]:
        active_ledger = ledger if ledger is not None else self._resolve_spend_ledger()
        reservation = None
        est_in = _estimate_payload_input_tokens(payload)
        if active_ledger is not None:
            est_out = max(1, int(payload.get("max_tokens") or self.config.max_tokens))
            in_rate = (
                self.config.prompt_cost_per_million
                if self.config.prompt_cost_per_million > 0.0
                else None
            )
            out_rate = (
                self.config.completion_cost_per_million
                if self.config.completion_cost_per_million > 0.0
                else None
            )
            if in_rate is not None and out_rate is None:
                out_rate = 0.0
            elif out_rate is not None and in_rate is None:
                in_rate = 0.0
            reservation = active_ledger.reserve(
                self.config.raw_spec or self.config.model,
                max_input_tokens=est_in,
                max_output_tokens=est_out,
                is_local=self.config.provider_kind in ("ollama", "vllm", "cli"),
                base_url=self.config.resolved_base_url(),
                input_per_1m_usd=in_rate,
                output_per_1m_usd=out_rate,
            )

        try:
            response, retries = self._dispatch_call_sync(payload)
        except Exception:
            if active_ledger is not None and reservation is not None:
                active_ledger.release(reservation)
            raise

        if active_ledger is not None and reservation is not None:
            raw_usage = response.get("usage")
            if isinstance(raw_usage, Mapping) and (
                raw_usage.get("prompt_tokens") is not None
                or raw_usage.get("completion_tokens") is not None
            ):
                act_in = int(raw_usage.get("prompt_tokens") or 0)
                act_out = int(raw_usage.get("completion_tokens") or 0)
            else:
                act_in = est_in
                act_out = max(1, math.ceil(_response_text_len(response) / 3.0))
            active_ledger.settle(
                reservation,
                actual_input_tokens=act_in,
                actual_output_tokens=act_out,
            )
        return response, retries

    def _dispatch_call_sync(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
        if self.config.provider_kind in ("cli", "anthropic") and self._transport is _stdlib_post_json:
            messages = payload.get("messages") or ()
            system_parts = [
                str(m.get("content") or "")
                for m in messages
                if isinstance(m, Mapping) and m.get("role") == "system"
            ]
            user_parts = [
                str(m.get("content") or "")
                for m in messages
                if isinstance(m, Mapping) and m.get("role") != "system"
            ]
            parsed = ParsedProvider(
                raw_spec=self.config.raw_spec or self.config.model,
                kind=self.config.provider_kind,  # type: ignore[arg-type]
                model=(
                    ""
                    if (
                        self.config.provider_kind == "cli"
                        and self.config.model == f"cli:{self.config.cli_id}"
                    )
                    else self.config.model
                ),
                cli_id=self.config.cli_id,
                base_url=self.config.base_url,
                api_key=self.config.resolved_api_key(),
                is_remote=True,
            )
            text, usage = complete_text_with_usage(
                parsed,
                "\n\n".join(user_parts),
                system_prompt="\n\n".join(system_parts) or None,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout,
                mask_pii=self.config.mask_pii,
                max_retries=self.config.max_retries,
            )
            return {"choices": [{"message": {"content": text}}], "usage": usage}, 0

        url = self._endpoint_url()
        headers = self._headers()
        attempts = self.config.max_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return self._transport(url, payload, headers, self.config.timeout), attempt
            except _HTTPErrorInfo as exc:
                last_error = exc
                if exc.status not in _RETRYABLE_STATUS or attempt + 1 >= attempts:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    raise
            delay = self.config.retry_backoff * (2**attempt) * (0.75 + 0.5 * random.random())
            time.sleep(min(delay, 30.0))
        assert last_error is not None
        raise last_error

    async def grade_one(
        self,
        *,
        prompt: Any,
        completion: Any,
        answer: Any = None,
        rubric: str | None = None,
    ) -> JudgeResult:
        """Grade a single ``(prompt, completion)`` asynchronously with retries & accounting."""
        messages = self.build_messages(
            prompt=prompt, completion=completion, answer=answer, rubric=rubric
        )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        ledger = self._resolve_spend_ledger()
        try:
            response, retries = await asyncio.to_thread(
                self._call_with_retries_sync, payload, ledger=ledger
            )
        except SpendError:
            raise
        except Exception as exc:  # noqa: BLE001
            usage = JudgeUsage()
            self.accounting.record(usage=usage, ok=False, retries=self.config.max_retries)
            return JudgeResult(
                score=None,
                error=f"{type(exc).__name__}: {exc}",
                usage=usage,
                retries=self.config.max_retries,
            )

        usage = self._extract_usage(response)
        choices = response.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping):
                raw_text = str(msg.get("content") or "")
            elif "text" in choices[0]:
                raw_text = str(choices[0].get("text") or "")

        score, reasoning = parse_judge_score(raw_text, mode=self.config.mode)
        if score is None:
            # Record billed usage even when parsing fails.
            self.accounting.record(usage=usage, ok=False, parse_failed=True, retries=retries)
            return JudgeResult(
                score=None,
                raw_text=raw_text,
                reasoning=reasoning,
                usage=usage,
                error=f"unparseable judge verdict: {raw_text[:120]!r}",
                retries=retries,
            )

        self.accounting.record(usage=usage, ok=True, retries=retries)
        return JudgeResult(
            score=score,
            raw_text=raw_text,
            reasoning=reasoning,
            usage=usage,
            retries=retries,
        )

    async def grade_batch(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        *,
        answers: Sequence[Any] | None = None,
        rubrics: Sequence[str | None] | None = None,
    ) -> list[JudgeResult]:
        """Grade a batch of completions concurrently up to ``config.max_concurrency``."""
        sem = asyncio.Semaphore(max(1, self.config.max_concurrency))

        async def _bounded(idx: int) -> JudgeResult:
            async with sem:
                return await self.grade_one(
                    prompt=prompts[idx],
                    completion=completions[idx],
                    answer=answers[idx] if answers is not None and idx < len(answers) else None,
                    rubric=rubrics[idx] if rubrics is not None and idx < len(rubrics) else None,
                )

        return list(await asyncio.gather(*(_bounded(i) for i in range(len(completions)))))

    def grade_batch_sync(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        *,
        answers: Sequence[Any] | None = None,
        rubrics: Sequence[str | None] | None = None,
    ) -> list[JudgeResult]:
        """Synchronous wrapper safe whether or not an asyncio loop is already running."""
        coro = self.grade_batch(prompts, completions, answers=answers, rubrics=rubrics)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, asyncio.run, coro).result()

    def as_reward_func(self) -> Callable[..., list[float | None]]:
        """Build a TRL-compatible reward callable backed by this :class:`LLMJudge`."""
        judge = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            **kwargs: Any,
        ) -> list[float | None]:
            prompt_list = list(prompts) if prompts is not None else [""] * len(completions)
            answers = kwargs.get("answer")
            if answers is None:
                answers = kwargs.get("solution")
            if answers is None:
                answers = kwargs.get("reference")
            rubrics = kwargs.get("rubric")
            results = judge.grade_batch_sync(
                prompt_list,
                completions,
                answers=answers if isinstance(answers, Sequence) and not isinstance(answers, str) else None,
                rubrics=rubrics if isinstance(rubrics, Sequence) and not isinstance(rubrics, str) else None,
            )
            log_metric = kwargs.get("log_metric")
            if callable(log_metric) and results:
                failed_frac = sum(1 for r in results if r.score is None) / len(results)
                log_metric("judge/failed_frac", failed_frac)
                log_metric("judge/total_tokens", float(judge.accounting.total_tokens))
            return [res.score for res in results]

        safe_model = re.sub(r"[^a-zA-Z0-9_]+", "_", self.config.model).strip("_") or "model"
        reward.__name__ = f"judge_{safe_model}"
        reward.judge = judge  # type: ignore[attr-defined]
        reward.accounting = judge.accounting  # type: ignore[attr-defined]
        return reward


def judge_reward(
    spec: str,
    *,
    transport: TransportFn | None = None,
    spend_ledger: SpendLedger | None = None,
) -> Callable[..., list[float | None]]:
    """Construct a TRL-compatible LLM-as-a-judge reward function from ``judge:<spec>``.

    Intercepts ``judge:group:<spec>`` and delegates to :func:`actuator.probes.group_judge.group_judge_reward`.
    """
    if spec.strip().startswith("judge:group:"):
        from actuator.probes.group_judge import group_judge_reward

        return group_judge_reward(spec, transport=transport, spend_ledger=spend_ledger)
    return LLMJudge.from_spec(
        spec, transport=transport, spend_ledger=spend_ledger
    ).as_reward_func()
