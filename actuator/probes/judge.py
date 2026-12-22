"""First-class LLM-as-a-judge reward and evaluator backed by :mod:`actuator.eval.providers`."""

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
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from actuator.audit.spend import SpendError, SpendLedger, active_spend_ledger, use_spend_ledger
from actuator.eval.providers import (
    _RETRYABLE_HTTP_CODES,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_VLLM_BASE_URL,
    ParsedProvider,
    ProviderAmbiguousError,
    ProviderHTTPError,
    complete_text_with_usage,
    http_post_json,
    parse_provider_spec,
    require_capability,
)
from actuator.eval.providers._complete import _parse_provider_usage, extract_reported_usage_bounds
from actuator.eval.providers._http import _AMBIGUOUS_HTTP_CODES, _PostSpendScope, _http_request_json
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
_RETRYABLE_STATUS = _RETRYABLE_HTTP_CODES
_T = TypeVar("_T")
_VALID_KINDS = frozenset({"local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"})

DEFAULT_SCORE_RUBRIC = (
    "You are a strict, impartial grader evaluating an assistant's response.\nScore the "
    "response on a continuous scale from 0.0 (completely wrong/unhelpful) to 1.0 (completely "
    "accurate and satisfies all "
    "instructions).\n{rubric_section}\nPrompt:\n{prompt}\n{reference_section}\nAssistant "
    'response:\n{completion}\n\nRespond with a JSON object only: {"score": <float between '
    '0.0 and 1.0>, "reason": "<brief justification>"}.'
)
DEFAULT_BINARY_RUBRIC = (
    "You are a strict, impartial grader evaluating whether an assistant's response is "
    "correct.\n{rubric_section}\nPrompt:\n{prompt}\n{reference_section}\nAssistant "
    'response:\n{completion}\n\nRespond with a JSON object only: {"verdict": "YES" or '
    '"NO", "reason": "<brief justification>"}.'
)
_POSITIVE_WORDS = frozenset({"yes", "pass", "passed", "true", "correct", "1", "1.0"})
_NEGATIVE_WORDS = frozenset({"no", "fail", "failed", "false", "incorrect", "0", "0.0"})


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
        self, *, usage: JudgeUsage, ok: bool, parse_failed: bool = False, retries: int = 0
    ) -> None:
        with self._lock:
            self.calls += 1
            self.succeeded += int(ok)
            self.failed += int(not ok)
            self.parse_failed += int(parse_failed)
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


def _parse_judge_target(target: str) -> tuple[str, str | None, str, str, str | None]:
    if target.startswith(("cli:", "anthropic/", "openrouter/", "vllm://", "ollama://")):
        parsed = parse_provider_spec(target)
        return (
            parsed.kind,
            parsed.cli_id,
            parsed.model or (f"cli:{parsed.cli_id}" if parsed.cli_id else ""),
            parsed.base_url,
            parsed.api_key or None,
        )
    base_url = (
        os.environ.get("ACTUATOR_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_OPENAI_BASE_URL
    )
    if "@http://" in target or "@https://" in target:
        model_part, endpoint = target.rsplit("@", 1)
        if not model_part.strip():
            raise ValueError(f"judge: missing model name before '@{endpoint}'")
        return "openai_compat", None, model_part.strip(), endpoint.strip(), None
    if target.startswith(("ollama/", "ollama:")):
        return (
            "ollama",
            None,
            target[7:].strip(),
            os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
            "ollama",
        )
    if target.startswith("vllm/"):
        vllm_url = (
            os.environ.get("ACTUATOR_JUDGE_BASE_URL")
            or os.environ.get("VLLM_BASE_URL")
            or DEFAULT_VLLM_BASE_URL
        )
        return (
            "vllm",
            None,
            target.removeprefix("vllm/").strip(),
            vllm_url,
            os.environ.get("ACTUATOR_JUDGE_API_KEY") or "EMPTY",
        )
    return "openai_compat", None, target, base_url, None


def parse_judge_spec(spec: str) -> JudgeConfig:
    """Parse a ``judge:<model_or_spec>`` string into a :class:`JudgeConfig`."""
    raw = spec.strip()
    if raw.startswith("judge:group:"):
        from actuator.probes.group_judge import parse_group_judge_spec

        return parse_group_judge_spec(raw)
    raw = raw.removeprefix("judge:").strip() if raw.startswith("judge:") else raw
    if not raw:
        raise ValueError(
            (
                "judge: is followed by no model. Name one such as judge:gpt-4o-mini, "
                "judge:ollama/qwen3:8b, or judge:model@http://localhost:8000/v1"
            )
        )

    query_params: dict[str, str] = {}
    target, query = raw.split("?", 1) if "?" in raw else (raw, "")
    for key, values in urllib.parse.parse_qs(query, keep_blank_values=False).items():
        if values:
            query_params[key.strip()] = values[-1].strip()
    target = target.strip()
    if not target:
        raise ValueError("judge: missing model name before '?'")

    require_capability(target, "rubric_facts", context="rubric/reward judging")
    provider_kind, cli_id, model, base_url, api_key = _parse_judge_target(target)
    if not model:
        raise ValueError(f"judge: empty model name in {spec!r}")
    if "base_url" in query_params:
        base_url = query_params["base_url"]
    if (
        provider_kind not in ("cli", "anthropic")
        and not base_url.endswith("/v1")
        and not base_url.rstrip("/").endswith("/chat/completions")
    ):
        if urllib.parse.urlparse(base_url).path in ("", "/"):
            base_url = base_url.rstrip("/") + "/v1"

    mode_raw = query_params.get("mode", "score").lower()
    if mode_raw not in ("score", "binary"):
        raise ValueError(f"judge: mode must be 'score' or 'binary', got {mode_raw!r}")
    rubric = query_params.get("rubric")
    if "rubric_file" in query_params:
        rpath = Path(query_params["rubric_file"]).expanduser()
        if not rpath.is_file():
            raise ValueError(f"judge: rubric_file {str(rpath)!r} does not exist")
        rubric = rpath.read_text(encoding="utf-8")

    def _num(name: str, default: Any, conv: Any, label: str, lo: int | None = None) -> Any:
        if name not in query_params:
            return default
        try:
            v = conv(query_params[name])
        except ValueError as exc:
            raise ValueError(f"judge: {name} must be {label}, got {query_params[name]!r}") from exc
        if conv is float and not math.isfinite(v):
            raise ValueError(f"judge: {name} must be finite")
        if lo is not None and v < lo:
            raise ValueError(f"judge: {name} must be >= {lo}, got {v}")
        return v

    return JudgeConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        api_key_env=query_params.get("api_key_env", "OPENAI_API_KEY"),
        mode="binary" if mode_raw == "binary" else "score",
        rubric=rubric,
        temperature=_num("temperature", 0.0, float, "a number"),
        max_tokens=_num("max_tokens", 256, int, "an integer", 1),
        timeout=_num("timeout", 120.0 if provider_kind == "cli" else 60.0, float, "a number"),
        max_retries=_num("max_retries", 3, int, "an integer", 0),
        max_concurrency=_num(
            "max_concurrency", 2 if provider_kind == "cli" else 16, int, "an integer", 1
        ),
        prompt_cost_per_million=_num("prompt_cost", 0.0, float, "a number"),
        completion_cost_per_million=_num("completion_cost", 0.0, float, "a number"),
        provider_kind=provider_kind,
        cli_id=cli_id,
        raw_spec=target,
        mask_pii=query_params.get("mask_pii", "").lower() in ("1", "true", "yes", "on"),
    )


def render_rubric_prompt(template: str, fields: Mapping[str, Any]) -> str:
    """Substitute documented placeholders in a single pass."""
    return (
        re.compile(r"\{(" + "|".join(re.escape(k) for k in fields) + r")\}").sub(
            lambda m: str(fields[m.group(1)]), template
        )
        if fields
        else template
    )


def _format_prompt_text(prompt: Any) -> str:
    if prompt is None or isinstance(prompt, str):
        return prompt or ""
    if isinstance(prompt, Sequence):
        return "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" if isinstance(m, Mapping) else str(m)
            for m in prompt
        )
    return str(prompt)


def _clamp_unit(value: float) -> float | None:
    return float(value) if (math.isfinite(value) and 0.0 <= value <= 1.0) else None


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
        num = float(frac.group(1))
        den = float(frac.group(2))
        return (
            max(0.0, min(1.0, num / den))
            if (den > 0 and math.isfinite(num) and math.isfinite(den))
            else None
        )
    return _clamp_unit(float(s)) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None


def _parse_binary_token(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return 1.0 if raw == 1 else (0.0 if raw == 0 else None)
    text = str(raw).strip().lower().strip(".,:;!\"'")
    return 1.0 if text in _POSITIVE_WORDS else (0.0 if text in _NEGATIVE_WORDS else None)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    for candidate in (text, extract_fenced_block(text, languages=("json",)) or ""):
        if candidate:
            with contextlib.suppress(ValueError):
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
    decoder = json.JSONDecoder()
    last_dict = None
    idx = 0
    while (brace := text.find("{", idx)) != -1:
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
    content: str | None, *, mode: Literal["score", "binary"] = "score"
) -> tuple[float | None, str]:
    """Parse ``(score_in_0_1_or_None, reasoning)`` from a judge completion."""
    cleaned = strip_think_block(content or "")
    if not cleaned:
        return None, ""
    obj = _extract_json_dict(cleaned)
    if obj is not None:
        reason = str(obj.get("reason") or obj.get("reasoning") or obj.get("explanation") or "")
        if mode == "binary":
            for k in ("verdict", "pass", "correct", "score", "label", "answer"):
                if k in obj:
                    p = _parse_binary_token(obj[k])
                    if p is not None:
                        return p, reason
                    if isinstance(obj[k], (int, float)) and 0.0 <= float(obj[k]) <= 1.0:
                        return (1.0 if float(obj[k]) >= 0.5 else 0.0), reason
            return None, reason
        for k in ("score", "rating", "reward", "verdict", "pass", "correct"):
            if k in obj:
                v = obj[k]
                if isinstance(v, bool):
                    return (1.0 if v else 0.0), reason
                if isinstance(v, (int, float)):
                    c = _clamp_unit(float(v))
                    if c is not None:
                        return c, reason
                if isinstance(v, str):
                    p = _parse_ratio_or_number(v) or _parse_binary_token(v)
                    if p is not None:
                        return p, reason
        return None, reason
    boxed = extract_boxed(cleaned)
    if boxed is not None:
        parsed = (
            _parse_binary_token(boxed)
            if mode == "binary"
            else (_parse_ratio_or_number(boxed) or _parse_binary_token(boxed))
        )
        if parsed is not None:
            return parsed, cleaned
    if mode == "binary":
        matches = re.findall(
            r"(?:^|\n)\s*(?:FINAL\s+)?(?:JUDGMENT|VERDICT|ANSWER|RESULT)\s*(?:IS\s*)?[:\-]?\s*(YES|NO|PASS|PASSED|FAIL|FAILED|TRUE|FALSE|CORRECT|INCORRECT)\b",
            cleaned,
            re.IGNORECASE,
        )
        return (
            _parse_binary_token(matches[-1]) if matches else _parse_binary_token(cleaned)
        ), cleaned
    matches = re.findall(
        r"(?:^|\n)\s*(?:FINAL\s+)?(?:SCORE|RATING|REWARD|GRADE)\s*(?:IS\s*)?[:\-]?\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?|\s*%)?)",
        cleaned,
        re.IGNORECASE,
    )
    return (
        (p, cleaned)
        if (matches and (p := _parse_ratio_or_number(matches[-1])) is not None)
        else (_parse_ratio_or_number(cleaned), cleaned)
    )


def _stdlib_post_json(
    url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> dict[str, Any]:
    return http_post_json(
        url, payload, headers=headers, timeout=timeout, allow_loopback=True, max_retries=0
    )


TransportFn = Callable[[str, Mapping[str, Any], Mapping[str, str], float], dict[str, Any]]


def _estimate_payload_input_tokens(payload: Mapping[str, Any]) -> int:
    return (
        max(
            1,
            math.ceil(
                sum(
                    len(str(m.get("content") or ""))
                    for m in (payload.get("messages") or ())
                    if isinstance(m, Mapping)
                )
                / 3.0
            ),
        )
        + 32
    )


def _extract_choice_text(response: Mapping[str, Any]) -> str:
    choices = response.get("choices") or ()
    if choices and isinstance(choices[0], Mapping):
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            return str(msg.get("content") or "")
        if "text" in choices[0]:
            return str(choices[0].get("text") or "")
    return ""


def _parse_usage_fields(
    response: Mapping[str, Any],
) -> tuple[int, int, int, Literal["none", "exact", "ambiguous"]]:
    return _parse_provider_usage(
        response.get("usage"),
        in_key="prompt_tokens",
        out_key="completion_tokens",
        alt_in_key="input_tokens",
        alt_out_key="output_tokens",
    )


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


class _JudgeClientMixin:
    """Shared HTTP/provider dispatch, spend accounting, and usage extraction for LLM judges."""

    config: JudgeConfig
    _transport: TransportFn
    _spend_ledger: SpendLedger | None
    accounting: JudgeAccounting

    def _resolve_spend_ledger(self) -> SpendLedger | None:
        return self._spend_ledger if self._spend_ledger is not None else active_spend_ledger()

    def _endpoint_url(self) -> str:
        base = self.config.resolved_base_url()
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.config.extra_headers}
        key = self.config.resolved_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _configured_rates(self) -> tuple[float | None, float | None]:
        in_r = (
            self.config.prompt_cost_per_million
            if self.config.prompt_cost_per_million > 0.0
            else None
        )
        out_r = (
            self.config.completion_cost_per_million
            if self.config.completion_cost_per_million > 0.0
            else None
        )
        return (
            (in_r or 0.0, out_r or 0.0)
            if (in_r is not None) != (out_r is not None)
            else (in_r, out_r)
        )

    def _extract_usage(self, response: Mapping[str, Any]) -> JudgeUsage:
        p_tok, c_tok, t_tok, _ = _parse_usage_fields(response)
        cost = (
            p_tok * self.config.prompt_cost_per_million
            + c_tok * self.config.completion_cost_per_million
        ) / 1_000_000.0
        return JudgeUsage(p_tok, c_tok, t_tok, cost)

    def _make_spend_scope(
        self, payload: Mapping[str, Any], active: SpendLedger | None
    ) -> _PostSpendScope:
        in_r, out_r = self._configured_rates()
        return _PostSpendScope(
            active,
            self.config.raw_spec or self.config.model,
            est_in=_estimate_payload_input_tokens(payload),
            est_out=max(1, int(payload.get("max_tokens") or self.config.max_tokens)),
            is_local=self.config.provider_kind in ("ollama", "vllm", "cli"),
            base_url=self.config.resolved_base_url(),
            input_per_1m_usd=in_r,
            output_per_1m_usd=out_r,
        )

    def _settle_response(
        self,
        spend: _PostSpendScope,
        response: Mapping[str, Any],
        *,
        on_response: Callable[[str], Any] | None = None,
    ) -> None:
        if not isinstance(response, Mapping):
            raise ProviderAmbiguousError(
                f"Expected JSON object from judge endpoint, got {type(response).__name__}"
            )
        spend.record_reported_usage(
            *extract_reported_usage_bounds(
                response.get("usage"), in_key="prompt_tokens", out_key="completion_tokens"
            )
        )
        choices = response.get("choices")
        if (
            not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes))
            or not choices
            or not isinstance(choices[0], Mapping)
        ):
            raise ProviderAmbiguousError("Judge endpoint returned missing or malformed choices")
        raw_text = _extract_choice_text(response)
        p_tok, c_tok, _, u_status = _parse_usage_fields(response)
        if not raw_text.strip() and u_status == "none":
            raise ProviderAmbiguousError("Judge endpoint returned empty response without usage")
        parsed = on_response(raw_text) if on_response is not None else None
        if u_status == "ambiguous" or (
            u_status == "none"
            and on_response is not None
            and isinstance(parsed, tuple)
            and parsed[0] is None
        ):
            spend.retain(reported_in=p_tok, reported_out=c_tok, raise_on_budget=True)
        elif u_status == "exact":
            spend.settle(p_tok, c_tok, len(raw_text))
        else:
            spend.settle(spend.est_in, max(1, math.ceil(len(raw_text) / 3.0)), len(raw_text))

    def _call_with_retries_sync(
        self,
        payload: Mapping[str, Any],
        *,
        ledger: SpendLedger | None = None,
        on_response: Callable[[str], Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        active = ledger if ledger is not None else self._resolve_spend_ledger()
        if (
            self.config.provider_kind in ("cli", "anthropic")
            and self._transport is _stdlib_post_json
        ):
            with use_spend_ledger(active) if active is not None else contextlib.nullcontext():
                return self._dispatch_provider_call_sync(payload, on_response=on_response), 0
        spend = self._make_spend_scope(payload, active)
        url = self._endpoint_url()
        headers = self._headers()
        if self._transport is _stdlib_post_json:
            try:
                response, retries = _http_request_json(
                    "POST",
                    url,
                    payload,
                    headers=headers,
                    timeout=self.config.timeout,
                    allow_loopback=True,
                    max_retries=self.config.max_retries,
                    retry_backoff=self.config.retry_backoff,
                    spend=spend,
                )
                self._settle_response(spend, response, on_response=on_response)
                return response, retries
            except BaseException as exc:
                spend.fail(exc)
                raise
        return self._dispatch_custom_transport_sync(
            url, payload, headers, spend, on_response=on_response
        )

    def _dispatch_provider_call_sync(
        self, payload: Mapping[str, Any], *, on_response: Callable[[str], Any] | None = None
    ) -> dict[str, Any]:
        msgs = payload.get("messages") or ()
        sys_p = [
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, Mapping) and m.get("role") == "system"
        ]
        usr_p = [
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, Mapping) and m.get("role") != "system"
        ]
        kind = cast(
            Literal["local_hf", "cli", "ollama", "vllm", "anthropic", "openai_compat"],
            self.config.provider_kind
            if self.config.provider_kind in _VALID_KINDS
            else "openai_compat",
        )
        model = (
            ""
            if (kind == "cli" and self.config.model == f"cli:{self.config.cli_id}")
            else self.config.model
        )
        parsed = ParsedProvider(
            raw_spec=self.config.raw_spec or self.config.model,
            kind=kind,
            model=model,
            cli_id=self.config.cli_id,
            base_url=self.config.base_url,
            api_key=self.config.resolved_api_key(),
            is_remote=True,
        )
        in_r, out_r = self._configured_rates()
        text, usage = complete_text_with_usage(
            parsed,
            "\n\n".join(usr_p),
            system_prompt="\n\n".join(sys_p) or None,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout,
            mask_pii=self.config.mask_pii,
            max_retries=self.config.max_retries,
            input_per_1m_usd=in_r,
            output_per_1m_usd=out_r,
            on_response=on_response,
        )
        return {"choices": [{"message": {"content": text}}], "usage": usage}

    def _dispatch_custom_transport_sync(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        spend: _PostSpendScope,
        *,
        on_response: Callable[[str], Any] | None = None,
    ) -> tuple[dict[str, Any], int]:
        attempts = self.config.max_retries + 1
        last_error = None
        for attempt in range(attempts):
            spend.reserve()
            try:
                response = self._transport(url, payload, headers, self.config.timeout)
                spend.mark_received()
                self._settle_response(spend, response, on_response=on_response)
                return response, attempt
            except ProviderHTTPError as exc:
                last_error = exc
                if exc.ambiguous or exc.status in _AMBIGUOUS_HTTP_CODES:
                    spend.retain()
                    raise
                spend.release()
                if exc.status not in _RETRYABLE_STATUS or attempt + 1 >= attempts:
                    raise
            except (TimeoutError, ValueError):
                spend.retain(
                    raise_on_budget=(
                        spend.reported_in > spend.est_in or spend.reported_out > spend.est_out
                    )
                )
                raise
            except (urllib.error.URLError, OSError) as exc:
                if (
                    spend.response_received
                    or getattr(exc, "ambiguous", False)
                    or getattr(exc, "request_sent", False)
                ):
                    spend.retain()
                    raise
                spend.release()
                last_error = exc
                if attempt + 1 >= attempts:
                    raise
            except BaseException as exc:
                spend.fail(exc)
                raise
            time.sleep(
                min(self.config.retry_backoff * (2**attempt) * (0.75 + 0.5 * random.random()), 30.0)
            )
        assert last_error is not None
        raise last_error


class LLMJudge(_JudgeClientMixin):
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

    def build_messages(
        self, *, prompt: Any, completion: Any, answer: Any = None, rubric: str | None = None
    ) -> list[dict[str, str]]:
        eff_rubric = rubric if rubric is not None else self.config.rubric
        template = self.config.prompt_template or (
            DEFAULT_BINARY_RUBRIC if self.config.mode == "binary" else DEFAULT_SCORE_RUBRIC
        )
        p_str = _format_prompt_text(prompt)
        c_str = completion_text(completion)
        a_str = "" if answer is None else str(answer)
        user_content = render_rubric_prompt(
            template,
            {
                "prompt": p_str,
                "question": p_str,
                "completion": c_str,
                "response": c_str,
                "answer": a_str,
                "reference": a_str,
                "rubric": eff_rubric or "",
                "rubric_section": f"\nGrading rubric:\n{eff_rubric}\n" if eff_rubric else "",
                "reference_section": f"\nReference answer:\n{a_str}\n" if a_str else "",
            },
        )
        return (
            [{"role": "system", "content": self.config.system_prompt}]
            if self.config.system_prompt
            else []
        ) + [{"role": "user", "content": user_content}]

    async def grade_one(
        self, *, prompt: Any, completion: Any, answer: Any = None, rubric: str | None = None
    ) -> JudgeResult:
        payload = {
            "model": self.config.model,
            "messages": self.build_messages(
                prompt=prompt, completion=completion, answer=answer, rubric=rubric
            ),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        parsed_holder: list[tuple[float | None, str]] = []

        def _parse_verdict(text: str) -> tuple[float | None, str]:
            res = parse_judge_score(text, mode=self.config.mode)
            parsed_holder[:] = [res]
            return res

        try:
            response, retries = await asyncio.to_thread(
                self._call_with_retries_sync,
                payload,
                ledger=self._resolve_spend_ledger(),
                on_response=_parse_verdict,
            )
        except SpendError:
            raise
        except Exception as exc:
            usage = JudgeUsage()
            self.accounting.record(usage=usage, ok=False, retries=self.config.max_retries)
            return JudgeResult(
                score=None,
                error=f"{type(exc).__name__}: {exc}",
                usage=usage,
                retries=self.config.max_retries,
            )

        usage = self._extract_usage(response)
        raw_text = _extract_choice_text(response)
        score, reasoning = (
            parsed_holder[0]
            if parsed_holder
            else parse_judge_score(raw_text, mode=self.config.mode)
        )
        if score is None:
            self.accounting.record(usage=usage, ok=False, parse_failed=True, retries=retries)
            return JudgeResult(
                None,
                raw_text,
                reasoning,
                usage,
                f"unparseable judge verdict: {raw_text[:120]!r}",
                retries,
            )
        self.accounting.record(usage=usage, ok=True, retries=retries)
        return JudgeResult(score, raw_text, reasoning, usage, retries=retries)

    async def grade_batch(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        *,
        answers: Sequence[Any] | None = None,
        rubrics: Sequence[str | None] | None = None,
    ) -> list[JudgeResult]:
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
        return _run_coro_sync(
            self.grade_batch(prompts, completions, answers=answers, rubrics=rubrics)
        )

    def as_reward_func(self) -> Callable[..., list[float | None]]:
        judge = self

        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **kwargs: Any
        ) -> list[float | None]:
            p_list = list(prompts) if prompts is not None else [""] * len(completions)
            ans = (
                kwargs.get("answer")
                if kwargs.get("answer") is not None
                else (
                    kwargs.get("solution")
                    if kwargs.get("solution") is not None
                    else kwargs.get("reference")
                )
            )
            rub = kwargs.get("rubric")
            results = judge.grade_batch_sync(
                p_list,
                completions,
                answers=ans if isinstance(ans, Sequence) and not isinstance(ans, str) else None,
                rubrics=rub if isinstance(rub, Sequence) and not isinstance(rub, str) else None,
            )
            log_metric = kwargs.get("log_metric")
            if callable(log_metric) and results:
                log_metric(
                    "judge/failed_frac", sum(1 for r in results if r.score is None) / len(results)
                )
                log_metric("judge/total_tokens", float(judge.accounting.total_tokens))
            return [res.score for res in results]

        reward.__name__ = (
            f"judge_{re.sub(r'[^a-zA-Z0-9_]+', '_', self.config.model).strip('_') or 'model'}"
        )
        setattr(reward, "judge", judge)
        setattr(reward, "accounting", judge.accounting)
        return reward


def judge_reward(
    spec: str, *, transport: TransportFn | None = None, spend_ledger: SpendLedger | None = None
) -> Callable[..., list[float | None]]:
    """Construct a TRL-compatible LLM-as-a-judge reward function from ``judge:<spec>``."""
    if spec.strip().startswith("judge:group:"):
        from actuator.probes.group_judge import group_judge_reward

        return group_judge_reward(spec, transport=transport, spend_ledger=spend_ledger)
    return LLMJudge.from_spec(spec, transport=transport, spend_ledger=spend_ledger).as_reward_func()
