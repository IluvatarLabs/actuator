"""Shared runtime primitives for harness refinement: budget ledger, reflection LM, dev gate, staging, execution evidence, and schedulers."""

from __future__ import annotations

import collections
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
)
from actuator.harness._refine_runtime_workspace import (
    _BACKTICK_CMD_RE as _BACKTICK_CMD_RE,
    _HEADING_RULE_RE as _HEADING_RULE_RE,
    _TEXT_SUFFIXES as _TEXT_SUFFIXES,
    _TOOL_DEF_RE as _TOOL_DEF_RE,
    _ZERO_GAIN_EPS,
    ExecutionEvidenceResult as ExecutionEvidenceResult,
    ForkBranchResult as ForkBranchResult,
    IsolatedCandidateWorkspace as IsolatedCandidateWorkspace,
    _apply_skill_edits_fallback as _apply_skill_edits_fallback,
    _apply_skill_proposal as _apply_skill_proposal,
    _atomic_promote_patch as _atomic_promote_patch,
    _build_unified_diff as _build_unified_diff,
    _build_unified_diff_from_maps as _build_unified_diff_from_maps,
    _candidate_digest as _candidate_digest,
    _collect_trace_execution_corpus as _collect_trace_execution_corpus,
    _extract_added_mechanisms as _extract_added_mechanisms,
    _extract_json_fallback as _extract_json_fallback,
    _is_clean_git_repo_root as _is_clean_git_repo_root,
    _load_allowlisted_texts as _load_allowlisted_texts,
    _load_skillopt_primitives as _load_skillopt_primitives,
    _write_token_accounting as _write_token_accounting,
    apply_forgetting_reset as apply_forgetting_reset,
    run_fork_and_flush_checkpoint as run_fork_and_flush_checkpoint,
    should_fork_at_progress as should_fork_at_progress,
    verify_candidate_execution_evidence as verify_candidate_execution_evidence,
)
from actuator.harness.contracts import QualifiedTaskSplit, SemanticFloorResult
from actuator.net.ssrf import is_loopback_host

logger = logging.getLogger(__name__)

GEPA_MERGE_MIN_BILLIONS = 8.0
DEFAULT_SKILL_MIN_TOKENS = 300
DEFAULT_SKILL_MAX_TOKENS = 2000
DEFAULT_REFLECTION_MAX_TOKENS = 16000
MAX_INFRA_FAILURE_SHARE = 0.25
_MIN_ROLLOUTS_FOR_INFRA_SHARE = 8
_UNSCORED_RETRIES = 2
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class BudgetExhaustedError(RuntimeError):
    """Raised when a hard cap on rollouts, reflection calls, or wall-clock time is reached."""


class RolloutInfraFailure(ActuatorRefusal):
    """Too many rollouts failed on this computer, not in the task, to score or select on."""


class ReflectionReplyError(ActuatorRefusal):
    """The reflection model's reply was cut off at its token limit or came back empty."""


def is_scored_rollout(result: Any) -> bool:
    """Whether a rollout counts in a score (no ``infra_error`` and finite numeric correctness)."""
    correctness = getattr(result, "correctness", math.nan)
    return bool(
        (
            getattr(result, "ok", False)
            or getattr(result, "timed_out", None) in ("agent", "verifier")
        )
        and getattr(result, "infra_error", None) is None
        and isinstance(correctness, (int, float))
        and not isinstance(correctness, bool)
        and math.isfinite(float(correctness))
    )


def _infra_cause(text: str) -> str:
    first = str(text or "").strip().splitlines()[0] if str(text or "").strip() else "unknown"
    return re.sub(r"\s+", " ", first)[:160]


def infra_failure_refusal(
    failed: int,
    total: int,
    *,
    what: str,
    causes: Mapping[str, int] | None = None,
) -> RolloutInfraFailure | None:
    """Refusal when more than :data:`MAX_INFRA_FAILURE_SHARE` of ``total`` rollouts failed locally."""
    if total <= 0 or failed <= 0 or (total < _MIN_ROLLOUTS_FOR_INFRA_SHARE and failed < total):
        return None
    if failed / total <= MAX_INFRA_FAILURE_SHARE:
        return None
    common = ""
    if causes:
        ranked = sorted(causes.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        common = (
            " Most common causes: "
            + "; ".join(f"{c} ({n} rollout{'s' if n != 1 else ''})" for c, n in ranked)
            + "."
        )
    return RolloutInfraFailure(
        f"{failed} of {total} rollouts while {what} failed on this computer (Docker, a task "
        f"container or the model server), not in the task: more than {MAX_INFRA_FAILURE_SHARE:.0%}, "
        f"so the scores they would decide on cannot be trusted and the run stopped rather than "
        f"count them as wrong answers.{common} Fix the cause and run again.",
        code="refused",
        facts={"failed": failed, "total": total, "what": what},
    )


def check_infra_failures(results: Sequence[Any], *, what: str) -> None:
    """Raise :class:`RolloutInfraFailure` when too many ``results`` failed locally."""
    failed = [r for r in results if not is_scored_rollout(r)]
    causes = collections.Counter(
        _infra_cause(getattr(r, "infra_error", None) or "no usable score") for r in failed
    )
    refusal = infra_failure_refusal(len(failed), len(results), what=what, causes=causes)
    if (refusal) is not None:
        raise refusal


@dataclass
class BudgetLedger:
    """Thread-safe shared resource ledger enforcing hard rollout, reflection, and time caps."""

    max_rollout_calls: int | None = None
    max_reflection_calls: int | None = None
    max_wall_seconds: float | None = None
    rollout_calls: int = 0
    reflection_calls: int = 0
    rollouts_returned: int = 0
    rollouts_infra_failed: int = 0
    _infra_causes: collections.Counter[str] = field(default_factory=collections.Counter, repr=False)
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self.max_rollout_calls is not None and self.max_rollout_calls < 0:
            raise ValueError("max_rollout_calls must be non-negative")
        if self.max_reflection_calls is not None and self.max_reflection_calls < 0:
            raise ValueError("max_reflection_calls must be non-negative")
        if self.max_wall_seconds is not None and self.max_wall_seconds <= 0.0:
            raise ValueError("max_wall_seconds must be positive")

    def record_outcomes(self, results: Sequence[Any], *, what: str) -> None:
        with self._lock:
            for res in results:
                self.rollouts_returned += 1
                if not is_scored_rollout(res):
                    self.rollouts_infra_failed += 1
                    self._infra_causes[
                        _infra_cause(getattr(res, "infra_error", None) or "no usable score")
                    ] += 1
            refusal = infra_failure_refusal(
                self.rollouts_infra_failed,
                self.rollouts_returned,
                what=what,
                causes=dict(self._infra_causes),
            )
        if refusal is not None:
            raise refusal

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def remaining_rollouts(self) -> int | None:
        with self._lock:
            return (
                None
                if self.max_rollout_calls is None
                else max(0, self.max_rollout_calls - self.rollout_calls)
            )

    def remaining_reflections(self) -> int | None:
        with self._lock:
            return (
                None
                if self.max_reflection_calls is None
                else max(0, self.max_reflection_calls - self.reflection_calls)
            )

    def _exhaustion_reason_unlocked(
        self, *, extra_rollouts: int = 0, extra_reflections: int = 0
    ) -> str | None:
        if (
            self.max_wall_seconds is not None
            and (time.monotonic() - self._started_at) >= self.max_wall_seconds
        ):
            return f"wall-clock cap reached ({self.max_wall_seconds:.1f}s)"
        if (
            self.max_rollout_calls is not None
            and (self.rollout_calls + extra_rollouts) > self.max_rollout_calls
        ):
            return (
                f"rollout cap exceeded ({self.rollout_calls + extra_rollouts} > "
                f"{self.max_rollout_calls})"
            )
        if (
            self.max_reflection_calls is not None
            and (self.reflection_calls + extra_reflections) > self.max_reflection_calls
        ):
            return (
                f"reflection LM cap exceeded ({self.reflection_calls + extra_reflections} > "
                f"{self.max_reflection_calls})"
            )
        return None

    def exhaustion_reason(self) -> str | None:
        with self._lock:
            if (
                self.max_wall_seconds is not None
                and (time.monotonic() - self._started_at) >= self.max_wall_seconds
            ):
                return f"wall-clock cap reached ({self.max_wall_seconds:.1f}s)"
            if self.max_rollout_calls is not None and self.rollout_calls >= self.max_rollout_calls:
                return f"rollout cap reached ({self.rollout_calls}/{self.max_rollout_calls})"
            if (
                self.max_reflection_calls is not None
                and self.reflection_calls >= self.max_reflection_calls
            ):
                return (
                    f"reflection LM cap reached ({self.reflection_calls}/"
                    f"{self.max_reflection_calls})"
                )
            return None

    def exhausted(self) -> bool:
        return self.exhaustion_reason() is not None

    def check_available(self, *, rollouts: int = 0, reflections: int = 0) -> None:
        if rollouts < 0 or reflections < 0:
            raise ValueError("budget increments must be non-negative")
        with self._lock:
            reason = self._exhaustion_reason_unlocked(
                extra_rollouts=rollouts, extra_reflections=reflections
            )
            if (reason) is not None:
                raise BudgetExhaustedError(reason)

    def consume_rollouts(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        with self._lock:
            reason = self._exhaustion_reason_unlocked(extra_rollouts=count)
            if reason is not None:
                raise BudgetExhaustedError(reason)
            self.rollout_calls += count

    def consume_reflection(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        with self._lock:
            reason = self._exhaustion_reason_unlocked(extra_reflections=count)
            if reason is not None:
                raise BudgetExhaustedError(reason)
            self.reflection_calls += count

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rollout_calls": self.rollout_calls,
                "max_rollout_calls": self.max_rollout_calls,
                "reflection_calls": self.reflection_calls,
                "max_reflection_calls": self.max_reflection_calls,
                "elapsed_seconds": round(self.elapsed_seconds(), 3),
                "max_wall_seconds": self.max_wall_seconds,
                "rollouts_returned": self.rollouts_returned,
                "rollouts_infra_failed": self.rollouts_infra_failed,
            }


@dataclass(frozen=True)
class ReflectionLMConfig:
    """Connection config for stdlib OpenAI-compatible reflection LM calls (zero ``litellm``)."""

    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    max_tokens: int = DEFAULT_REFLECTION_MAX_TOKENS
    timeout: float = 120.0
    max_retries: int = 2

    def resolved_base_url(self) -> str:
        explicit = (self.base_url or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or "").strip()
        if self.model.startswith(("ollama/", "ollama:")):
            if explicit:
                return explicit.rstrip("/")
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            return host if host.endswith("/v1") else f"{host}/v1"
        if explicit:
            return explicit.rstrip("/")
        if self.model.strip().lower().startswith("claude"):
            return "https://api.anthropic.com/v1"
        return (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def targets_anthropic(self) -> bool:
        return (
            self.model.strip().lower().startswith("claude")
            or "api.anthropic.com" in self.resolved_base_url().lower()
        )

    def resolved_model(self) -> str:
        for prefix in ("ollama/", "ollama:"):
            if self.model.startswith(prefix):
                return self.model.removeprefix(prefix)
        return self.model

    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.model.startswith(("ollama/", "ollama:")):
            return "ollama"
        override = os.environ.get("ACTUATOR_REFLECTION_API_KEY")
        if override:
            return override
        return (
            os.environ.get("ANTHROPIC_API_KEY")
            if self.targets_anthropic()
            else os.environ.get("OPENAI_API_KEY")
        ) or ""


def validate_reflection_credentials(cfg: ReflectionLMConfig) -> None:
    """Refuse pre-spend when a non-loopback reflection LM endpoint lacks an API key."""
    base_url = cfg.resolved_base_url()
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ActuatorRefusal(
            f"The reflection model {cfg.resolved_model()}'s server address {base_url!r} is not "
            "a web address: give one that starts with http:// or https:// (reflection_api_base), "
            "or leave it out. Nothing was run.",
            code="refused",
        )
    if is_loopback_host(parsed.hostname or "") or cfg.resolved_api_key().strip():
        return
    key_var = "ANTHROPIC_API_KEY" if cfg.targets_anthropic() else "OPENAI_API_KEY"
    raise ActuatorRefusal(
        f"The reflection model {cfg.resolved_model()} runs on a hosted service ({parsed.hostname}) "
        f"and needs its API key, which Actuator was not started with. Set {key_var} (or "
        "ACTUATOR_REFLECTION_API_KEY) where Actuator starts, or use a model served on this "
        "computer instead: through Ollama (for example ollama/qwen3:8b) or any OpenAI-compatible "
        "server on this computer, named with reflection_api_base, which needs no key. Nothing was run.",
        code="refused",
    )


def _normalize_chat_messages(prompt: str | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return (
        [{"role": "user", "content": prompt}]
        if isinstance(prompt, str)
        else [dict(m) for m in prompt]
    )


def _reflection_reply_text(choice: Mapping[str, Any], *, model_name: str, max_tokens: int) -> str:
    content = (choice.get("message") or {}).get("content")
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, Mapping))
    text = str(content or "")
    finish = str(choice.get("finish_reason") or "").strip().lower()
    if finish in ("length", "max_tokens"):
        raise ReflectionReplyError(
            f"The reflection model {model_name}'s reply was cut off at its limit of {max_tokens} tokens, "
            "so its proposal was incomplete and was not used. Raise reflection_max_tokens or choose "
            "a reflection model that reasons less. Nothing more was run.",
            code="refused",
            facts={"model": model_name, "max_tokens": max_tokens},
        )
    if not text.strip():
        said = f" (it stopped with {finish!r})" if finish else ""
        raise ReflectionReplyError(
            (
                f"The reflection model {model_name} returned an empty reply{said}, so there "
                "was no proposal to try. Nothing more was run."
            ),
            code="refused",
            facts={"model": model_name, "finish_reason": finish or None},
        )
    return text


def _probe_reflection_max_model_len(
    base_url: str, *, model_name: str, api_key: str = "", timeout: float = 2.0
) -> int | None:
    headers = {
        "Accept": "application/json",
        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
    }
    req = urllib.request.Request(f"{base_url.rstrip('/')}/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            if not (200 <= int(resp.status) < 300):
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        logger.debug("Reflection /models probe failed for %s: %s", base_url, exc)
        return None
    data = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)) or not data:
        return None
    for item in data:
        if isinstance(item, Mapping) and (
            str(item.get("id") or "") == model_name or len(data) == 1
        ):
            for key in ("max_model_len", "context_length"):
                val = item.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return int(val)
    return None


def _post_reflection_request(
    endpoint: str,
    payload: bytes,
    headers: dict[str, str],
    *,
    model_name: str,
    max_tokens: int,
    timeout: float,
    max_retries: int,
) -> tuple[str, Mapping[str, Any]]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") if isinstance(data, Mapping) else None
            if not choices or not isinstance(choices[0], Mapping):
                raise ReflectionReplyError(
                    (
                        f"The reflection model {model_name} at {endpoint} answered without a "
                        "reply. Nothing more was run."
                    ),
                    code="refused",
                    facts={"model": model_name},
                )
            return _reflection_reply_text(
                choices[0], model_name=model_name, max_tokens=max_tokens
            ), data
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            detail = " ".join(exc.read().decode("utf-8", errors="replace").split())[:300]
            raise ReflectionReplyError(
                (
                    f"The reflection model {model_name} at {endpoint} refused the request "
                    f"(HTTP {exc.code}: {detail or 'no detail'}). Nothing more was run."
                ),
                code="refused",
                facts={"model": model_name, "http_status": exc.code},
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(min(4.0, 0.5 * (2**attempt)))
                continue
            raise ReflectionReplyError(
                (
                    f"The reflection model {model_name} could not be reached at {endpoint} ("
                    f"{exc}). Nothing more was run."
                ),
                code="refused",
                facts={"model": model_name},
            ) from exc
    raise ReflectionReplyError(
        (
            f"The reflection model {model_name} at {endpoint} did not answer ({last_exc}). "
            "Nothing more was run."
        ),
        code="refused",
        facts={"model": model_name},
    )


def make_openai_reflection_lm(
    config: ReflectionLMConfig,
    *,
    ledger: BudgetLedger | None = None,
) -> Callable[[str | Sequence[Mapping[str, Any]]], str]:
    """Build a pure-stdlib OpenAI-compatible reflection callable (zero ``litellm``)."""
    base_url = config.resolved_base_url()
    model_name = config.resolved_model()
    api_key = config.resolved_api_key()
    endpoint = f"{base_url}/chat/completions"
    sampling = {} if config.targets_anthropic() else {"temperature": config.temperature}
    should_probe = bool(
        config.base_url.strip()
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL", "").strip()
        or is_loopback_host(urllib.parse.urlsplit(base_url).hostname or "")
    )
    probed: dict[str, Any] = {"done": False, "max_model_len": None}

    def _effective_max_tokens(messages: list[dict[str, Any]]) -> int:
        if not should_probe:
            return int(config.max_tokens)
        if not probed["done"]:
            probed["done"] = True
            probed["max_model_len"] = _probe_reflection_max_model_len(
                base_url, model_name=model_name, api_key=api_key
            )
        served = probed["max_model_len"]
        if not isinstance(served, int) or served <= 0:
            return int(config.max_tokens)
        serialized = json.dumps(messages, separators=(",", ":"), ensure_ascii=False)
        est_prompt = max(64, max(estimate_token_count(serialized), len(serialized) // 3) + 256)
        return min(int(config.max_tokens), max(256, served - est_prompt))

    def _complete(prompt: str | Sequence[Mapping[str, Any]]) -> str:
        from actuator.audit.spend import active_spend_ledger

        messages = _normalize_chat_messages(prompt)
        out_max = _effective_max_tokens(messages)
        spend_ledger = active_spend_ledger()
        est_in = max(
            1, estimate_token_count(json.dumps(messages, separators=(",", ":"), ensure_ascii=False))
        )
        reservation = (
            spend_ledger.reserve(
                model_name,
                max_input_tokens=est_in,
                max_output_tokens=max(1, out_max),
                base_url=base_url,
            )
            if spend_ledger is not None
            else None
        )
        settled = False
        try:
            if ledger is not None:
                ledger.consume_reflection(1)
            payload = json.dumps(
                {"model": model_name, "messages": messages, **sampling, "max_tokens": out_max}
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            }
            reply_text, data = _post_reflection_request(
                endpoint,
                payload,
                headers,
                model_name=model_name,
                max_tokens=out_max,
                timeout=config.timeout,
                max_retries=config.max_retries,
            )
            if spend_ledger is not None and reservation is not None:
                raw_usage = data.get("usage") if isinstance(data, Mapping) else None
                if isinstance(raw_usage, Mapping) and (
                    raw_usage.get("prompt_tokens") is not None
                    or raw_usage.get("completion_tokens") is not None
                ):
                    act_in = int(raw_usage.get("prompt_tokens") or 0)
                    act_out = int(raw_usage.get("completion_tokens") or 0)
                else:
                    act_in = est_in
                    act_out = estimate_token_count(reply_text)
                spend_ledger.settle(
                    reservation, actual_input_tokens=act_in, actual_output_tokens=act_out
                )
                settled = True
            return reply_text
        except BaseException:
            if not settled and spend_ledger is not None and reservation is not None:
                spend_ledger.release(reservation)
            raise

    return _complete


def should_enable_gepa_merge(
    model_param_billions: float | None, enable_merge: bool | None = None
) -> bool:
    if enable_merge is not None:
        return bool(enable_merge)
    return (
        False
        if model_param_billions is None
        else float(model_param_billions) > GEPA_MERGE_MIN_BILLIONS
    )


def estimate_token_count(text: str) -> int:
    stripped = text.strip()
    return len(_TOKEN_RE.findall(stripped)) if stripped else 0


def estimate_dev_noise_floor(
    repeated_dev_runs: Sequence[Mapping[str, float]], *, min_noise_floor: float = 0.0
) -> float:
    floor = max(0.0, float(min_noise_floor))
    if len(repeated_dev_runs) < 2:
        return floor
    shared = set(repeated_dev_runs[0].keys())
    for run in repeated_dev_runs[1:]:
        shared &= set(run.keys())
    shared_keys = sorted(shared)
    if not shared_keys:
        raise ValueError("repeated baseline dev runs share no scored task")
    run_means: list[float] = []
    for run in repeated_dev_runs:
        vals = [float(run[k]) for k in shared_keys]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("repeated baseline dev runs must contain finite scores")
        run_means.append(math.fsum(vals) / len(vals))
    grand_mean = math.fsum(run_means) / len(run_means)
    variance = math.fsum((m - grand_mean) ** 2 for m in run_means) / (len(run_means) - 1)
    return max(floor, max(run_means) - min(run_means), 1.96 * math.sqrt(variance / len(run_means)))


@dataclass(frozen=True)
class DevPromotionDecision:
    """Result of the unified ``dev``-split acceptance gate."""

    promoted: bool
    dev_score_before: float
    dev_score_after: float
    delta: float
    noise_floor: float
    significant_improvement: bool
    significant_regression: bool
    semantic_floor_passed: bool
    statistics: dict[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "dev_score_before": round(self.dev_score_before, 4),
            "dev_score_after": round(self.dev_score_after, 4),
            "delta": round(self.delta, 4),
            "noise_floor": round(self.noise_floor, 4),
            "significant_improvement": self.significant_improvement,
            "significant_regression": self.significant_regression,
            "semantic_floor_passed": self.semantic_floor_passed,
            "statistics": dict(self.statistics),
            "reason": self.reason,
        }


def _assert_dev_split_hygiene(
    split: QualifiedTaskSplit,
    incumbent_dev_scores: Mapping[str, float],
    candidate_dev_scores: Mapping[str, float],
) -> tuple[str, ...]:
    dev_ids = tuple(split.dev_ids)
    if not dev_ids:
        raise ValueError("split.dev_ids must be non-empty for dev promotion evaluation")
    dev_set = set(dev_ids)
    test_set = set(split.test_ids)
    overlap = dev_set & test_set
    if overlap:
        raise ValueError(
            f"split hygiene violation: dev_ids overlaps test_ids ({sorted(overlap)[:5]})"
        )
    inc_keys = set(incumbent_dev_scores.keys())
    cand_keys = set(candidate_dev_scores.keys())
    leaked = (inc_keys | cand_keys) & test_set
    if leaked:
        raise ValueError(
            f"test split task IDs must never enter evaluate_dev_promotion: {sorted(leaked)[:5]}"
        )
    for name, keys in (("incumbent_dev_scores", inc_keys), ("candidate_dev_scores", cand_keys)):
        if not keys <= dev_set:
            raise ValueError(
                f"{name} keys must be split.dev_ids (extra={sorted(keys - dev_set)[:5]})"
            )
    return tuple(tid for tid in dev_ids if tid in inc_keys and tid in cand_keys)


def evaluate_dev_promotion(
    *,
    split: QualifiedTaskSplit,
    incumbent_dev_scores: Mapping[str, float],
    candidate_dev_scores: Mapping[str, float],
    semantic_floor: SemanticFloorResult,
    noise_floor: float = 0.0,
    has_deterministic_verifier: bool = True,
    llm_judge_prefers_candidate: bool | None = None,
    alpha: float = ALPHA,
    require_statistical_significance: bool = True,
) -> DevPromotionDecision:
    """Unified ``dev``-split acceptance gate for all harness refinement engines."""
    dev_ids = _assert_dev_split_hygiene(split, incumbent_dev_scores, candidate_dev_scores)
    unscored = sorted(set(split.dev_ids) - set(dev_ids))
    eff_noise = max(0.0, float(noise_floor))
    if not dev_ids:
        return DevPromotionDecision(
            False,
            0.0,
            0.0,
            0.0,
            eff_noise,
            False,
            False,
            bool(semantic_floor.passed),
            {"n_dev_compared": 0, "dev_unscored_task_ids": unscored},
            "rejected: no dev task was scored for both the incumbent and the candidate",
        )

    ref_vec = [float(incumbent_dev_scores[tid]) for tid in dev_ids]
    cand_vec = [float(candidate_dev_scores[tid]) for tid in dev_ids]
    stats = {
        **continuous_paired_test(ref_vec, cand_vec, higher_is_better=True, alpha=alpha),
        "n_dev_compared": len(dev_ids),
        "dev_unscored_task_ids": unscored,
    }
    dev_before = math.fsum(ref_vec) / len(ref_vec)
    dev_after = (
        (math.fsum(cand_vec) / len(cand_vec))
        if all(math.isfinite(v) for v in cand_vec)
        else float("nan")
    )
    delta = float(stats["mean_delta"]) if stats.get("mean_delta") is not None else float("-inf")
    sig_reg = continuous_significant_regression(stats, alpha=alpha)
    sig_imp = continuous_significant_improvement(stats, alpha=alpha)

    def _dec(
        promoted: bool,
        reason: str,
        *,
        after: float = dev_after,
        d: float = delta,
        s_imp: bool = sig_imp,
        s_reg: bool = sig_reg,
        fl: bool = True,
    ) -> DevPromotionDecision:
        return DevPromotionDecision(
            promoted, dev_before, after, d, eff_noise, s_imp, s_reg, fl, stats, reason
        )

    if not semantic_floor.passed:
        return _dec(
            False,
            f"rejected by Behavioral Semantic Floor: {semantic_floor.reason or 'failed'}",
            after=dev_after if math.isfinite(dev_after) else 0.0,
            d=delta if math.isfinite(delta) else 0.0,
            fl=False,
        )
    if int(stats.get("non_finite_candidate") or 0) > 0:
        return _dec(
            False,
            "rejected: candidate produced non-finite dev scores",
            after=0.0,
            d=0.0,
            s_imp=False,
            s_reg=True,
        )
    if sig_reg:
        return _dec(
            False,
            f"rejected: statistically significant regression on dev (delta={delta:+.4f})",
            s_reg=True,
        )
    if not has_deterministic_verifier and llm_judge_prefers_candidate is False:
        return _dec(False, "rejected: pairwise judge did not prefer candidate", s_reg=False)
    prefix = "deterministic " if has_deterministic_verifier else ""
    if delta < max(_ZERO_GAIN_EPS, eff_noise):
        note = (
            " (LLM judge preference ignored: deterministic verifier governs promotion)"
            if (has_deterministic_verifier and llm_judge_prefers_candidate)
            else ""
        )
        return _dec(
            False,
            f"rejected: {prefix}dev delta {delta:+.4f} below noise floor {eff_noise:.4f}{note}",
            s_reg=False,
        )
    if require_statistical_significance and not sig_imp:
        note = (
            " (LLM judge preference ignored: deterministic verifier requires significant gain)"
            if (has_deterministic_verifier and llm_judge_prefers_candidate)
            else ""
        )
        return _dec(
            False,
            (
                f"rejected: {prefix}dev delta {delta:+.4f} is not statistically significant "
                f"at alpha={alpha}{note}"
            ),
            s_imp=False,
            s_reg=False,
        )
    suffix = " with 0 escaped floor violations" if has_deterministic_verifier else ""
    return _dec(
        True,
        f"promoted: {prefix}dev gain {delta:+.4f} >= noise floor {eff_noise:.4f}{suffix}",
        s_reg=False,
    )
