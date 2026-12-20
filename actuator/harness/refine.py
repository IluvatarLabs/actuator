"""Lean harness refinement engines behind one unified dev gate and budget ledger.

Supports two opt-in refinement engines:

- ``gepa``: wraps ``gepa.optimize_anything.optimize_anything`` lazily with a
  pure-stdlib OpenAI-compatible reflection LM callable (zero ``litellm``) and
  disables candidate merging by default when ``model_param_billions <= 8.0``
  (per ``arXiv:2610.34027``).
- ``skillopt``: online reflective skill-markdown refinement over verifiable
  tasks using ``skillopt`` edit/patch primitives bounded to ``300..2000``
  tokens inside ``skills/``.

Both engines share ONE :class:`BudgetLedger`, ONE Behavioral Semantic Floor
(:class:`~actuator.harness.semantic_floor.SemanticFloorGuard`), ONE ``dev``-split
paired acceptance gate (:func:`evaluate_dev_promotion`), isolated staging with
automatic rollback on rejection, and zero heavy imports at module import time.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import difflib
import hashlib
import ipaddress
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from actuator.harness.blocks import (
        CompleteTaskTokenAccount,
        CooptBlocksConfig,
        GuardChecklistState,
    )

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    significant_regression,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessRolloutProtocol,
    HarnessSurface,
    HarnessTarget,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    SemanticFloorResult,
    empty_split_refusal,
)
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
    digest_manifest,
    is_path_allowlisted,
)

__all__ = [
    "DEFAULT_REFLECTION_MAX_TOKENS",
    "DEFAULT_SKILL_MAX_TOKENS",
    "DEFAULT_SKILL_MIN_TOKENS",
    "GEPA_MERGE_MIN_BILLIONS",
    "MAX_INFRA_FAILURE_SHARE",
    "BudgetExhaustedError",
    "BudgetLedger",
    "DevPromotionDecision",
    "ExecutionEvidenceResult",
    "ForkBranchResult",
    "IsolatedCandidateWorkspace",
    "RefineConfig",
    "ReflectionLMConfig",
    "ReflectionReplyError",
    "RolloutInfraFailure",
    "SimAttemptRecord",
    "SimRejectionMemory",
    "SimRootCauseEntry",
    "apply_forgetting_reset",
    "check_infra_failures",
    "estimate_dev_noise_floor",
    "estimate_token_count",
    "evaluate_dev_promotion",
    "infra_failure_refusal",
    "is_scored_rollout",
    "make_openai_reflection_lm",
    "refine_harness",
    "run_fork_and_flush_checkpoint",
    "should_enable_gepa_merge",
    "should_fork_at_progress",
    "validate_reflection_credentials",
    "verify_candidate_execution_evidence",
]

GEPA_MERGE_MIN_BILLIONS = 8.0
DEFAULT_SKILL_MIN_TOKENS = 300
DEFAULT_SKILL_MAX_TOKENS = 2000
DEFAULT_REFLECTION_MAX_TOKENS = 16000
"""Room for one reflection reply: reasoning models (Claude Sonnet 5.5 and later think by
default, and their thinking spends the same output cap) plus a whole proposed prompt or skill,
within a non-streaming request's time limit."""
MAX_INFRA_FAILURE_SHARE = 0.25
"""The share of rollouts that may fail on this computer (Docker, a container that would not
start, the model server) rather than in the task, before a selection or comparison refuses to
go on: the rate GRPO training's health monitor calls critical (``grpo_health``). Below it, a
failed rollout is left out of every score, never counted as a wrong answer."""
_MIN_ROLLOUTS_FOR_INFRA_SHARE = 8
_UNSCORED_RETRIES = 2
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_TEXT_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"})
_ZERO_GAIN_EPS = 1e-9


class BudgetExhaustedError(RuntimeError):
    """Raised when a hard cap on rollouts, reflection calls, or wall-clock time is reached."""


class RolloutInfraFailure(ActuatorRefusal):
    """Too many rollouts failed on this computer, not in the task, to score or select on."""


class ReflectionReplyError(ActuatorRefusal):
    """The reflection model's reply was cut off at its token limit or came back empty."""


def is_scored_rollout(result: Any) -> bool:
    """Whether a rollout counts in a score: this computer ran it (``ok=True`` or a declared
    ``timed_out`` of ``"agent"``/``"verifier"``, with no ``infra_error``) and its correctness is a
    real number. An attempt that ran out of its declared time is scored (the agent's keeps the
    verifier's grade, the verifier's scores 0) even though ``ok=False`` excludes it from
    training. The one rule qualification (``qualify``), refinement, co-optimization and the
    verdict share; training asks ``ok`` as well."""
    correctness = getattr(result, "correctness", math.nan)
    return bool(
        (getattr(result, "ok", False) or getattr(result, "timed_out", None) in ("agent", "verifier"))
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
    """The refusal when more than :data:`MAX_INFRA_FAILURE_SHARE` of ``total`` rollouts failed on
    this computer (``None`` below it, or before a sample of 8 when not every rollout failed)."""
    if total <= 0 or failed <= 0:
        return None
    if total < _MIN_ROLLOUTS_FOR_INFRA_SHARE and failed < total:
        return None
    if failed / total <= MAX_INFRA_FAILURE_SHARE:
        return None
    common = ""
    if causes:
        ranked = sorted(causes.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        common = " Most common causes: " + "; ".join(
            f"{cause} ({n} rollout{'s' if n != 1 else ''})" for cause, n in ranked
        ) + "."
    return RolloutInfraFailure(
        f"{failed} of {total} rollouts while {what} failed on this computer (Docker, a task "
        f"container or the model server), not in the task: more than "
        f"{MAX_INFRA_FAILURE_SHARE:.0%}, so the scores they would decide on cannot be trusted "
        f"and the run stopped rather than count them as wrong answers.{common} Fix the cause "
        "and run again.",
        code="refused",
        facts={"failed": failed, "total": total, "what": what},
    )


def check_infra_failures(results: Sequence[Any], *, what: str) -> None:
    """Raise :class:`RolloutInfraFailure` when more than :data:`MAX_INFRA_FAILURE_SHARE` of
    ``results`` failed on this computer (:func:`infra_failure_refusal`); ``what`` names the work."""
    failed = [r for r in results if not is_scored_rollout(r)]
    causes = collections.Counter(
        _infra_cause(getattr(r, "infra_error", None) or "no usable score") for r in failed
    )
    refusal = infra_failure_refusal(len(failed), len(results), what=what, causes=causes)
    if refusal is not None:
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
    _infra_causes: collections.Counter[str] = field(
        default_factory=collections.Counter, repr=False
    )
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_outcomes(self, results: Sequence[Any], *, what: str) -> None:
        """Count returned rollouts and those that failed on this computer; raise
        :class:`RolloutInfraFailure` once the failed share passes
        :data:`MAX_INFRA_FAILURE_SHARE` of all rollouts this ledger has seen."""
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

    def __post_init__(self) -> None:
        if self.max_rollout_calls is not None and self.max_rollout_calls < 0:
            raise ValueError("max_rollout_calls must be non-negative")
        if self.max_reflection_calls is not None and self.max_reflection_calls < 0:
            raise ValueError("max_reflection_calls must be non-negative")
        if self.max_wall_seconds is not None and self.max_wall_seconds <= 0.0:
            raise ValueError("max_wall_seconds must be positive")

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self._started_at)

    def remaining_rollouts(self) -> int | None:
        with self._lock:
            if self.max_rollout_calls is None:
                return None
            return max(0, self.max_rollout_calls - self.rollout_calls)

    def remaining_reflections(self) -> int | None:
        with self._lock:
            if self.max_reflection_calls is None:
                return None
            return max(0, self.max_reflection_calls - self.reflection_calls)

    def _exhaustion_reason_unlocked(self, *, extra_rollouts: int = 0, extra_reflections: int = 0) -> str | None:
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
            if (
                self.max_rollout_calls is not None
                and self.rollout_calls >= self.max_rollout_calls
            ):
                return f"rollout cap reached ({self.rollout_calls}/{self.max_rollout_calls})"
            if (
                self.max_reflection_calls is not None
                and self.reflection_calls >= self.max_reflection_calls
            ):
                return (
                    f"reflection LM cap reached "
                    f"({self.reflection_calls}/{self.max_reflection_calls})"
                )
            return None

    def exhausted(self) -> bool:
        return self.exhaustion_reason() is not None

    def check_available(self, *, rollouts: int = 0, reflections: int = 0) -> None:
        if rollouts < 0 or reflections < 0:
            raise ValueError("budget increments must be non-negative")
        with self._lock:
            reason = self._exhaustion_reason_unlocked(
                extra_rollouts=rollouts,
                extra_reflections=reflections,
            )
            if reason is not None:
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
        if self.model.startswith(("ollama/", "ollama:")):
            explicit = self.base_url or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or ""
            if explicit.strip():
                return explicit.strip().rstrip("/")
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
            return host if host.endswith("/v1") else f"{host}/v1"
        explicit = (self.base_url or os.environ.get("ACTUATOR_REFLECTION_BASE_URL") or "").strip()
        if explicit:
            return explicit.rstrip("/")
        if self.model.strip().lower().startswith("claude"):
            return "https://api.anthropic.com/v1"
        return (
            os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")

    def targets_anthropic(self) -> bool:
        """Whether calls reach Claude: a ``claude*`` model name or Anthropic's endpoint."""
        return (
            self.model.strip().lower().startswith("claude")
            or "api.anthropic.com" in self.resolved_base_url().lower()
        )

    def resolved_model(self) -> str:
        if self.model.startswith("ollama/"):
            return self.model.removeprefix("ollama/")
        if self.model.startswith("ollama:"):
            return self.model.removeprefix("ollama:")
        return self.model

    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.model.startswith(("ollama/", "ollama:")):
            return "ollama"
        override = os.environ.get("ACTUATOR_REFLECTION_API_KEY")
        if override:
            return override
        if self.targets_anthropic():
            return os.environ.get("ANTHROPIC_API_KEY") or ""
        return os.environ.get("OPENAI_API_KEY") or ""


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if cleaned in ("localhost", "0.0.0.0"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_reflection_credentials(cfg: ReflectionLMConfig) -> None:
    """Refuse pre-spend when a non-loopback reflection LM endpoint lacks an API key."""
    base_url = cfg.resolved_base_url()
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ActuatorRefusal(
            f"The reflection model {cfg.resolved_model()}'s server address {base_url!r} is not "
            "a web address: give one that starts with http:// or https:// "
            "(reflection_api_base), or leave it out. Nothing was run.",
            code="refused",
        )
    if _is_loopback_host(parsed.hostname or ""):
        return
    if cfg.resolved_api_key().strip():
        return
    key_var = "ANTHROPIC_API_KEY" if cfg.targets_anthropic() else "OPENAI_API_KEY"
    raise ActuatorRefusal(
        f"The reflection model {cfg.resolved_model()} runs on a hosted service ({parsed.hostname}) "
        f"and needs its API key, which Actuator was not started with. Set {key_var} (or "
        "ACTUATOR_REFLECTION_API_KEY) where Actuator starts, or use a model served on this "
        "computer instead: through Ollama (for example ollama/qwen3:8b) or any OpenAI-compatible "
        "server on this computer, named with reflection_api_base, which needs no key. "
        "Nothing was run.",
        code="refused",
    )


def _normalize_chat_messages(prompt: str | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return [dict(message) for message in prompt]


def _reflection_reply_text(choice: Mapping[str, Any], *, model_name: str, max_tokens: int) -> str:
    """The text of one reflection reply; a reply cut off at the token limit
    (``finish_reason`` ``length``) or with no text raises :class:`ReflectionReplyError`, since a
    truncated or empty proposal is never a proposal to score."""
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):  # content parts: keep their text
        content = "".join(
            str(part.get("text") or "") for part in content if isinstance(part, Mapping)
        )
    text = str(content or "")
    finish = str(choice.get("finish_reason") or "").strip().lower()
    if finish in ("length", "max_tokens"):
        raise ReflectionReplyError(
            f"The reflection model {model_name}'s reply was cut off at its limit of {max_tokens} "
            "tokens (a model that reasons before it answers spends that limit on its reasoning "
            "too), so its proposal was incomplete and was not used. Raise the limit with "
            "reflection_max_tokens in the step's config, or choose a reflection model that "
            "reasons less. Nothing more was run.",
            code="refused",
            facts={"model": model_name, "max_tokens": max_tokens},
        )
    if not text.strip():
        said = f" (it stopped with {finish!r})" if finish else ""
        raise ReflectionReplyError(
            f"The reflection model {model_name} returned an empty reply{said}, so there was no "
            "proposal to try. Check that the model serves chat replies at this address, or "
            "choose another reflection model. Nothing more was run.",
            code="refused",
            facts={"model": model_name, "finish_reason": finish or None},
        )
    return text


def _probe_reflection_max_model_len(
    base_url: str,
    *,
    model_name: str,
    api_key: str = "",
    timeout: float = 2.0,
) -> int | None:
    """Best-effort query of ``GET <base_url>/models`` for the served model's context length."""
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            if int(resp.status) < 200 or int(resp.status) >= 300:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001 - best-effort probe for OpenAI-compatible local servers
        return None
    if not isinstance(payload, Mapping):
        return None
    data = payload.get("data")
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)) or not data:
        return None

    def _extract_len(item: Any) -> int | None:
        if not isinstance(item, Mapping):
            return None
        for key in ("max_model_len", "context_length"):
            val = item.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
        return None

    for item in data:
        if isinstance(item, Mapping) and str(item.get("id") or "") == model_name:
            found = _extract_len(item)
            if found is not None:
                return found
    if len(data) == 1:
        found = _extract_len(data[0])
        if found is not None:
            return found
    return None


def make_openai_reflection_lm(
    config: ReflectionLMConfig,
    *,
    ledger: BudgetLedger | None = None,
) -> Callable[[str | Sequence[Mapping[str, Any]]], str]:
    """Build a pure-stdlib OpenAI-compatible reflection callable (zero ``litellm``).

    Follows the same ``urllib.request`` conventions as ``actuator.eval.judge_llm``
    and conforms to GEPA's ``LanguageModel`` protocol.
    """
    base_url = config.resolved_base_url()
    model_name = config.resolved_model()
    api_key = config.resolved_api_key()
    endpoint = f"{base_url}/chat/completions"
    # Anthropic's OpenAI-compatible endpoint returns 400 for any temperature below 1 on
    # Claude 4.7 and later models, so a Claude route sends none and runs at the default.
    sampling = {} if config.targets_anthropic() else {"temperature": config.temperature}
    should_probe_max_len = bool(
        config.base_url.strip()
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL", "").strip()
        or _is_loopback_host(urllib.parse.urlsplit(base_url).hostname or "")
    )
    probed = {"done": False, "max_model_len": None}

    def _effective_max_tokens(messages: list[dict[str, Any]]) -> int:
        if not should_probe_max_len:
            return int(config.max_tokens)
        if not probed["done"]:
            probed["done"] = True
            probed["max_model_len"] = _probe_reflection_max_model_len(
                base_url,
                model_name=model_name,
                api_key=api_key,
                timeout=2.0,
            )
        served_max_len = probed["max_model_len"]
        if not isinstance(served_max_len, int) or served_max_len <= 0:
            return int(config.max_tokens)
        serialized = json.dumps(messages, separators=(",", ":"), ensure_ascii=False)
        est_prompt_tokens = max(
            64, max(estimate_token_count(serialized), len(serialized) // 3) + 256
        )
        headroom = max(256, served_max_len - est_prompt_tokens)
        return min(int(config.max_tokens), headroom)

    def _complete(prompt: str | Sequence[Mapping[str, Any]]) -> str:
        from actuator.audit.spend import active_spend_ledger

        messages = _normalize_chat_messages(prompt)
        out_max_tokens = _effective_max_tokens(messages)
        spend_ledger = active_spend_ledger()
        spend_reservation = None
        est_in_tokens = max(
            1,
            estimate_token_count(json.dumps(messages, separators=(",", ":"), ensure_ascii=False)),
        )
        if spend_ledger is not None:
            spend_reservation = spend_ledger.reserve(
                model_name,
                max_input_tokens=est_in_tokens,
                max_output_tokens=max(1, int(out_max_tokens)),
                base_url=base_url,
            )
        settled = False
        try:
            if ledger is not None:
                ledger.consume_reflection(1)
            payload = json.dumps(
                {
                    "model": model_name,
                    "messages": messages,
                    **sampling,
                    "max_tokens": out_max_tokens,
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            last_exc: Exception | None = None
            for attempt in range(config.max_retries + 1):
                req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=config.timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    choices = data.get("choices") if isinstance(data, Mapping) else None
                    if not choices or not isinstance(choices[0], Mapping):
                        raise ReflectionReplyError(
                            f"The reflection model {model_name} at {endpoint} answered without a "
                            "reply, so there was no proposal to try. Check that the address serves "
                            "chat replies for this model. Nothing more was run.",
                            code="refused",
                            facts={"model": model_name},
                        )
                    reply_text = _reflection_reply_text(
                        choices[0], model_name=model_name, max_tokens=out_max_tokens
                    )
                    if spend_ledger is not None and spend_reservation is not None:
                        raw_usage = data.get("usage") if isinstance(data, Mapping) else None
                        if isinstance(raw_usage, Mapping) and (
                            raw_usage.get("prompt_tokens") is not None
                            or raw_usage.get("completion_tokens") is not None
                        ):
                            act_in = int(raw_usage.get("prompt_tokens") or 0)
                            act_out = int(raw_usage.get("completion_tokens") or 0)
                        else:
                            act_in = est_in_tokens
                            act_out = estimate_token_count(reply_text)
                        spend_ledger.settle(
                            spend_reservation,
                            actual_input_tokens=act_in,
                            actual_output_tokens=act_out,
                        )
                        settled = True
                    return reply_text
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code in (429, 500, 502, 503, 504) and attempt < config.max_retries:
                        time.sleep(min(4.0, 0.5 * (2**attempt)))
                        continue
                    detail = " ".join(exc.read().decode("utf-8", errors="replace").split())[:300]
                    raise ReflectionReplyError(
                        f"The reflection model {model_name} at {endpoint} refused the request "
                        f"(HTTP {exc.code}: {detail or 'no detail'}). Nothing more was run.",
                        code="refused",
                        facts={"model": model_name, "http_status": exc.code},
                    ) from exc
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    last_exc = exc
                    if attempt < config.max_retries:
                        time.sleep(min(4.0, 0.5 * (2**attempt)))
                        continue
                    raise ReflectionReplyError(
                        f"The reflection model {model_name} could not be reached at {endpoint} "
                        f"({exc}). Check that its server is running and the address is right. "
                        "Nothing more was run.",
                        code="refused",
                        facts={"model": model_name},
                    ) from exc
            raise ReflectionReplyError(
                f"The reflection model {model_name} at {endpoint} did not answer ({last_exc}). "
                "Nothing more was run.",
                code="refused",
                facts={"model": model_name},
            )
        except BaseException:
            if not settled and spend_ledger is not None and spend_reservation is not None:
                spend_ledger.release(spend_reservation)
            raise

    return _complete


def should_enable_gepa_merge(
    model_param_billions: float | None,
    enable_merge: bool | None = None,
) -> bool:
    """Return whether GEPA candidate merge should be enabled.

    Disables GEPA merge by default when ``model_param_billions <= 8.0`` (or
    unknown), matching ``arXiv:2610.34027``'s finding on smaller local models.
    """
    if enable_merge is not None:
        return bool(enable_merge)
    if model_param_billions is None:
        return False
    return float(model_param_billions) > GEPA_MERGE_MIN_BILLIONS


def estimate_token_count(text: str) -> int:
    """Deterministic stdlib token-count estimator for bounded skill-markdown checks."""
    stripped = text.strip()
    if not stripped:
        return 0
    return len(_TOKEN_RE.findall(stripped))


def estimate_dev_noise_floor(
    repeated_dev_runs: Sequence[Mapping[str, float]],
    *,
    min_noise_floor: float = 0.0,
) -> float:
    """Estimate the empirical ``dev`` mean-score noise floor from repeated baseline runs.

    Given ``R >= 2`` baseline evaluation runs over the ``dev`` task IDs, returns
    the maximum of the observed run-to-run mean spread and the normal 95%
    half-width across run means, floored by ``min_noise_floor``. A run holds only
    the tasks it scored (a task whose every attempt failed on this computer is
    left out, never scored 0), so the spread is taken over the tasks every run
    scored.
    """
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

    spread = max(run_means) - min(run_means)
    grand_mean = math.fsum(run_means) / len(run_means)
    variance = math.fsum((m - grand_mean) ** 2 for m in run_means) / (len(run_means) - 1)
    se = math.sqrt(variance / len(run_means))
    ci_half = 1.96 * se
    return max(floor, spread, ci_half)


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
    leaked_test = (inc_keys | cand_keys) & test_set
    if leaked_test:
        raise ValueError(
            f"test split task IDs must never enter evaluate_dev_promotion: {sorted(leaked_test)[:5]}"
        )
    for name, keys in (("incumbent_dev_scores", inc_keys), ("candidate_dev_scores", cand_keys)):
        if not keys <= dev_set:
            raise ValueError(
                f"{name} keys must be split.dev_ids (extra={sorted(keys - dev_set)[:5]})"
            )
    # A dev task missing from either side had no attempt scored there (every attempt failed on
    # this computer): it is left out of the paired comparison, never counted as a 0.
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
    """Unified ``dev``-split acceptance gate for all harness refinement engines.

    Evaluates ``candidate_dev_scores`` against ``incumbent_dev_scores`` strictly
    on ``split.dev_ids`` (never ``split.test_ids``) using
    :func:`actuator.eval.stats.continuous_paired_test` and ``noise_floor``, paired
    on the dev tasks both sides scored (``statistics['n_dev_compared']``; the rest
    in ``statistics['dev_unscored_task_ids']``).

    When ``has_deterministic_verifier`` is True, an LLM judge preference may
    rank proposals earlier in search, but **never** promotes a candidate whose
    deterministic verifier gain fails the ``noise_floor``, statistical, or
    Behavioral Semantic Floor checks.
    """
    dev_ids = _assert_dev_split_hygiene(split, incumbent_dev_scores, candidate_dev_scores)
    unscored = sorted(set(split.dev_ids) - set(dev_ids))
    eff_noise_floor = max(0.0, float(noise_floor))
    if not dev_ids:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=0.0,
            dev_score_after=0.0,
            delta=0.0,
            noise_floor=eff_noise_floor,
            significant_improvement=False,
            significant_regression=False,
            semantic_floor_passed=bool(semantic_floor.passed),
            statistics={"n_dev_compared": 0, "dev_unscored_task_ids": unscored},
            reason="rejected: no dev task was scored for both the incumbent and the candidate",
        )
    ref_vec = [float(incumbent_dev_scores[tid]) for tid in dev_ids]
    cand_vec = [float(candidate_dev_scores[tid]) for tid in dev_ids]
    stats = continuous_paired_test(ref_vec, cand_vec, higher_is_better=True, alpha=alpha)
    stats = {**stats, "n_dev_compared": len(dev_ids), "dev_unscored_task_ids": unscored}

    dev_before = math.fsum(ref_vec) / len(ref_vec)
    finite_cand = [v for v in cand_vec if math.isfinite(v)]
    dev_after = (
        math.fsum(finite_cand) / len(finite_cand)
        if len(finite_cand) == len(cand_vec)
        else float("nan")
    )
    mean_delta = stats.get("mean_delta")
    delta = float(mean_delta) if mean_delta is not None else float("-inf")
    sig_reg = continuous_significant_regression(stats, alpha=alpha)
    sig_imp = continuous_significant_improvement(stats, alpha=alpha)

    if not semantic_floor.passed:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=dev_after if math.isfinite(dev_after) else 0.0,
            delta=delta if math.isfinite(delta) else 0.0,
            noise_floor=eff_noise_floor,
            significant_improvement=sig_imp,
            significant_regression=sig_reg,
            semantic_floor_passed=False,
            statistics=stats,
            reason=f"rejected by Behavioral Semantic Floor: {semantic_floor.reason or 'failed'}",
        )

    if int(stats.get("non_finite_candidate") or 0) > 0:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=0.0,
            delta=0.0,
            noise_floor=eff_noise_floor,
            significant_improvement=False,
            significant_regression=True,
            semantic_floor_passed=True,
            statistics=stats,
            reason="rejected: candidate produced non-finite dev scores",
        )

    if sig_reg:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=dev_after,
            delta=delta,
            noise_floor=eff_noise_floor,
            significant_improvement=sig_imp,
            significant_regression=True,
            semantic_floor_passed=True,
            statistics=stats,
            reason=f"rejected: statistically significant regression on dev (delta={delta:+.4f})",
        )

    min_required_delta = max(_ZERO_GAIN_EPS, eff_noise_floor)
    if has_deterministic_verifier:
        # LLM judges may rank proposals, NEVER override or promote over a deterministic verifier.
        if delta < min_required_delta:
            judge_note = (
                " (LLM judge preference ignored: deterministic verifier governs promotion)"
                if llm_judge_prefers_candidate
                else ""
            )
            return DevPromotionDecision(
                promoted=False,
                dev_score_before=dev_before,
                dev_score_after=dev_after,
                delta=delta,
                noise_floor=eff_noise_floor,
                significant_improvement=sig_imp,
                significant_regression=False,
                semantic_floor_passed=True,
                statistics=stats,
                reason=(
                    f"rejected: deterministic dev delta {delta:+.4f} below noise floor "
                    f"{eff_noise_floor:.4f}{judge_note}"
                ),
            )
        if require_statistical_significance and not sig_imp:
            judge_note = (
                " (LLM judge preference ignored: deterministic verifier requires significant gain)"
                if llm_judge_prefers_candidate
                else ""
            )
            return DevPromotionDecision(
                promoted=False,
                dev_score_before=dev_before,
                dev_score_after=dev_after,
                delta=delta,
                noise_floor=eff_noise_floor,
                significant_improvement=False,
                significant_regression=False,
                semantic_floor_passed=True,
                statistics=stats,
                reason=(
                    f"rejected: deterministic dev delta {delta:+.4f} is not statistically "
                    f"significant at alpha={alpha}{judge_note}"
                ),
            )
        return DevPromotionDecision(
            promoted=True,
            dev_score_before=dev_before,
            dev_score_after=dev_after,
            delta=delta,
            noise_floor=eff_noise_floor,
            significant_improvement=sig_imp,
            significant_regression=False,
            semantic_floor_passed=True,
            statistics=stats,
            reason=(
                f"promoted: deterministic dev gain {delta:+.4f} >= noise floor "
                f"{eff_noise_floor:.4f} with 0 escaped floor violations"
            ),
        )

    # Non-deterministic verifier path: still requires positive gain >= noise_floor,
    # Behavioral Semantic Floor pass, and no judge veto.
    if llm_judge_prefers_candidate is False:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=dev_after,
            delta=delta,
            noise_floor=eff_noise_floor,
            significant_improvement=sig_imp,
            significant_regression=False,
            semantic_floor_passed=True,
            statistics=stats,
            reason="rejected: pairwise judge did not prefer candidate",
        )
    if delta < min_required_delta:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=dev_after,
            delta=delta,
            noise_floor=eff_noise_floor,
            significant_improvement=sig_imp,
            significant_regression=False,
            semantic_floor_passed=True,
            statistics=stats,
            reason=f"rejected: dev delta {delta:+.4f} below noise floor {eff_noise_floor:.4f}",
        )
    if require_statistical_significance and not sig_imp:
        return DevPromotionDecision(
            promoted=False,
            dev_score_before=dev_before,
            dev_score_after=dev_after,
            delta=delta,
            noise_floor=eff_noise_floor,
            significant_improvement=False,
            significant_regression=False,
            semantic_floor_passed=True,
            statistics=stats,
            reason=f"rejected: dev delta {delta:+.4f} not statistically significant at alpha={alpha}",
        )
    return DevPromotionDecision(
        promoted=True,
        dev_score_before=dev_before,
        dev_score_after=dev_after,
        delta=delta,
        noise_floor=eff_noise_floor,
        significant_improvement=sig_imp,
        significant_regression=False,
        semantic_floor_passed=True,
        statistics=stats,
        reason=f"promoted: dev gain {delta:+.4f} >= noise floor {eff_noise_floor:.4f}",
    )


def _is_clean_git_repo_root(path: Path) -> bool:
    if not (path / ".git").exists():
        return False
    try:
        head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if head.returncode != 0:
            return False
        status = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return status.returncode == 0 and not status.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False


class IsolatedCandidateWorkspace(AbstractContextManager[Path]):
    """Stages a candidate harness inside a detached git worktree or isolated temp copy.

    Guarantees automatic rollback/cleanup when the context exits.
    """

    def __init__(
        self,
        surface: HarnessSurface,
        candidate_files: Mapping[str, str],
        *,
        staging_parent: Path | None = None,
    ) -> None:
        self._surface = surface
        self._candidate_files = dict(candidate_files)
        self._staging_parent = staging_parent
        self._root_dir = Path(surface.editable_root).resolve()
        self._temp_dir: Path | None = None
        self._workspace_dir: Path | None = None
        self._using_git_worktree = False

    def __enter__(self) -> Path:
        if self._staging_parent is not None:
            self._staging_parent.mkdir(parents=True, exist_ok=True)
        self._temp_dir = Path(
            tempfile.mkdtemp(
                prefix="actuator_harness_cand_",
                dir=str(self._staging_parent) if self._staging_parent is not None else None,
            )
        )
        stage_dir = self._temp_dir / "workspace"
        try:
            if _is_clean_git_repo_root(self._root_dir):
                proc = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(self._root_dir),
                        "worktree",
                        "add",
                        "--detach",
                        str(stage_dir),
                        "HEAD",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode == 0:
                    self._using_git_worktree = True
                else:
                    shutil.copytree(self._root_dir, stage_dir, symlinks=True)
            else:
                shutil.copytree(self._root_dir, stage_dir, symlinks=True)

            self._apply_candidate_files(stage_dir)
            self._workspace_dir = stage_dir
            return stage_dir
        except Exception:
            self._cleanup()
            raise

    def _apply_candidate_files(self, stage_dir: Path) -> None:
        resolved_stage = stage_dir.resolve()
        for rel_raw, content in self._candidate_files.items():
            rel = str(rel_raw).replace("\\", "/").lstrip("./")
            if not rel or rel.startswith("/") or ".." in rel.split("/"):
                raise SemanticFloorViolation(
                    f"Candidate emitted disallowed path {rel_raw!r} outside allowlist."
                )
            if not is_path_allowlisted(rel, self._surface.allowlisted_paths):
                raise SemanticFloorViolation(
                    f"Candidate attempted to edit non-allowlisted file {rel!r}."
                )
            dest = (resolved_stage / rel).resolve()
            if not dest.is_relative_to(resolved_stage):
                raise SemanticFloorViolation(
                    f"Candidate file {rel!r} escaped isolated staging workspace."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")

    def _cleanup(self) -> None:
        if self._using_git_worktree and self._workspace_dir is not None:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(self._root_dir),
                    "worktree",
                    "remove",
                    "--force",
                    str(self._workspace_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self._using_git_worktree = False
        if self._temp_dir is not None and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = None
        self._workspace_dir = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> Literal[False]:
        self._cleanup()
        return False


def _load_allowlisted_texts(surface: HarnessSurface) -> dict[str, str]:
    root = Path(surface.editable_root).resolve()
    texts: dict[str, str] = {}
    for entry in surface.allowlisted_paths:
        norm = str(entry).replace("\\", "/").lstrip("./").rstrip("/")
        target = root / norm
        if target.is_file():
            texts[norm] = target.read_text(encoding="utf-8", errors="replace")
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file() and child.suffix.lower() in _TEXT_SUFFIXES:
                    rel = child.relative_to(root).as_posix()
                    texts[rel] = child.read_text(encoding="utf-8", errors="replace")
    return dict(sorted(texts.items()))


def _build_unified_diff_from_maps(
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
) -> tuple[tuple[str, ...], str]:
    changed: list[str] = []
    chunks: list[str] = []
    for rel in sorted(set(base_files) | set(candidate_files)):
        old_text = str(base_files.get(rel, ""))
        new_text = str(candidate_files.get(rel, ""))
        if old_text == new_text:
            continue
        changed.append(rel)
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        chunks.append("".join(diff_lines))
    return tuple(changed), "".join(chunks)


def _build_unified_diff(
    base_dir: Path,
    candidate_files: Mapping[str, str],
) -> tuple[tuple[str, ...], str]:
    base_root = Path(base_dir).resolve()
    changed: list[str] = []
    chunks: list[str] = []
    for rel in sorted(candidate_files):
        base_file = base_root / rel
        old_text = (
            base_file.read_text(encoding="utf-8", errors="replace")
            if base_file.is_file()
            else ""
        )
        new_text = str(candidate_files[rel])
        if old_text == new_text:
            continue
        changed.append(rel)
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        chunks.append("".join(diff_lines))
    return tuple(changed), "".join(chunks)


def _atomic_promote_patch(
    *,
    out_dir: Path,
    surface: HarnessSurface,
    candidate_files: Mapping[str, str],
    changed_files: Sequence[str],
    diff_text: str,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically stage and publish an accepted harness patch into ``out_dir/harness_patch``."""
    from actuator.eval.harness_verdict import (
        compute_harness_patch_files_manifest,
        copy_tree_resolved_safe,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = out_dir / "harness_patch"
    staging_dir = Path(tempfile.mkdtemp(prefix=".harness_patch_stage_", dir=str(out_dir)))
    backup_dir = out_dir / f".harness_patch_prev_{os.getpid()}"
    try:
        try:
            copy_tree_resolved_safe(
                Path(surface.editable_root).resolve(),
                staging_dir / "surface",
                ignore_names=(".git",),
            )
        except ValueError as exc:
            raise SemanticFloorViolation(str(exc)) from exc
        surface_dst = (staging_dir / "surface").resolve()
        for rel, content in candidate_files.items():
            if not is_path_allowlisted(rel, surface.allowlisted_paths):
                raise SemanticFloorViolation(
                    f"Refusing to promote non-allowlisted file {rel!r}."
                )
            dest = (surface_dst / rel).resolve()
            if not dest.is_relative_to(surface_dst):
                raise SemanticFloorViolation(
                    f"Refusing to promote path escaping staging root: {rel!r}."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")

        # Promote surface files directly at harness_patch/ root alongside patch.diff & manifest.json,
        # recording canonical per-file SHA-256 digests so receipt.json seals every promoted file.
        promoted_stage = Path(tempfile.mkdtemp(prefix=".harness_patch_final_", dir=str(out_dir)))
        try:
            try:
                copy_tree_resolved_safe(surface_dst, promoted_stage, ignore_names=(".git",))
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            (promoted_stage / "patch.diff").write_text(diff_text, encoding="utf-8")
            try:
                files_manifest = compute_harness_patch_files_manifest(promoted_stage)
            except ValueError as exc:
                raise SemanticFloorViolation(str(exc)) from exc
            (promoted_stage / "manifest.json").write_text(
                json.dumps(
                    {
                        **dict(metadata),
                        "changed_files": list(changed_files),
                        "files": files_manifest,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            if final_dir.exists():
                os.replace(final_dir, backup_dir)
            try:
                os.replace(promoted_stage, final_dir)
            except Exception:
                if backup_dir.exists() and not final_dir.exists():
                    os.replace(backup_dir, final_dir)
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if promoted_stage.exists():
                shutil.rmtree(promoted_stage, ignore_errors=True)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return final_dir


def _candidate_digest(candidate_files: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for key in sorted(candidate_files):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(str(candidate_files[key]).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class SimAttemptRecord:
    """One recorded candidate attempt under a SIM root-cause entry."""

    what: str
    files: tuple[str, ...]
    predicted: tuple[str, ...]
    fixed: tuple[str, ...]
    missed: tuple[str, ...]
    passed: int
    total: int
    accepted: bool
    status: str = "evaluated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "what": self.what,
            "files": list(self.files),
            "predicted": list(self.predicted),
            "fixed": list(self.fixed),
            "missed": list(self.missed),
            "passed": int(self.passed),
            "total": int(self.total),
            "accepted": bool(self.accepted),
            "status": str(self.status),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SimAttemptRecord:
        return cls(
            what=str(raw.get("what") or ""),
            files=tuple(str(f) for f in (raw.get("files") or ())),
            predicted=tuple(str(p) for p in (raw.get("predicted") or ())),
            fixed=tuple(str(f) for f in (raw.get("fixed") or ())),
            missed=tuple(str(m) for m in (raw.get("missed") or ())),
            passed=int(raw.get("passed", 0) or 0),
            total=int(raw.get("total", 0) or 0),
            accepted=bool(raw.get("accepted", False)),
            status=str(raw.get("status") or "evaluated"),
        )


@dataclass
class SimRootCauseEntry:
    """One root-cause hypothesis tracked across refinement rounds in ``sim_memory.json``."""

    id: str
    name: str
    opened_round: int
    attempts: list[SimAttemptRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "opened_round": int(self.opened_round),
            "attempts": [a.to_dict() for a in self.attempts],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SimRootCauseEntry:
        attempts_raw = raw.get("attempts") or ()
        return cls(
            id=str(raw.get("id") or ""),
            name=str(raw.get("name") or ""),
            opened_round=int(raw.get("opened_round", 0) or 0),
            attempts=[
                SimAttemptRecord.from_dict(item)
                for item in attempts_raw
                if isinstance(item, Mapping)
            ],
        )


class SimRejectionMemory:
    """Persistent SIM root-cause rejection ledger written atomically to ``sim_memory.json``."""

    def __init__(
        self,
        path: Path | None = None,
        entries: Sequence[SimRootCauseEntry] = (),
        *,
        resume: bool = True,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.entries: list[SimRootCauseEntry] = list(entries)
        self._lock = threading.Lock()
        if resume and self.path is not None and self.path.is_file() and not self.entries:
            self.entries = self.load(self.path).entries
        elif not resume and self.path is not None and self.path.is_file():
            self.path.unlink(missing_ok=True)

    def record_attempt(
        self,
        *,
        root_cause_id: str,
        name: str,
        opened_round: int,
        what: str,
        files: Sequence[str],
        predicted: Sequence[str],
        fixed: Sequence[str],
        missed: Sequence[str],
        passed: int,
        total: int,
        accepted: bool,
        status: str = "evaluated",
    ) -> SimRootCauseEntry:
        """Append an accepted or rejected attempt and flush ``sim_memory.json`` atomically."""
        cid = str(root_cause_id).strip() or f"rc_{len(self.entries) + 1}"
        cname = str(name).strip() or cid
        attempt = SimAttemptRecord(
            what=str(what),
            files=tuple(str(f) for f in files),
            predicted=tuple(str(p) for p in predicted),
            fixed=tuple(str(f) for f in fixed),
            missed=tuple(str(m) for m in missed),
            passed=int(passed),
            total=int(total),
            accepted=bool(accepted),
            status=str(status or "evaluated"),
        )
        with self._lock:
            target = next((e for e in self.entries if e.id == cid), None)
            if target is None:
                target = SimRootCauseEntry(
                    id=cid,
                    name=cname,
                    opened_round=int(opened_round),
                    attempts=[],
                )
                self.entries.append(target)
            target.attempts.append(attempt)
            if self.path is not None:
                self._save_unlocked(self.path)
            return target

    def update_attempt_accepted(
        self,
        root_cause_id: str,
        accepted: bool,
        *,
        what_suffix: str = "",
    ) -> bool:
        """Update the latest attempt's ``accepted`` outcome for ``root_cause_id`` and flush."""
        cid = str(root_cause_id).strip()
        with self._lock:
            target = next((e for e in self.entries if e.id == cid), None)
            if target is None or not target.attempts:
                return False
            prev = target.attempts[-1]
            new_what = f"{prev.what}; {what_suffix}" if what_suffix else prev.what
            target.attempts[-1] = SimAttemptRecord(
                what=new_what,
                files=prev.files,
                predicted=prev.predicted,
                fixed=prev.fixed,
                missed=prev.missed,
                passed=prev.passed,
                total=prev.total,
                accepted=bool(accepted),
                status=prev.status,
            )
            if self.path is not None:
                self._save_unlocked(self.path)
            return True

    def _save_unlocked(self, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = [entry.to_dict() for entry in self.entries]
        fd, tmp_name = tempfile.mkstemp(prefix=".sim_memory_", suffix=".json.tmp", dir=str(dest.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_path, dest)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def save(self, path: Path | None = None) -> Path:
        dest = Path(path) if path is not None else self.path
        if dest is None:
            raise ValueError("SimRejectionMemory.save requires a target path")
        with self._lock:
            self._save_unlocked(dest)
        return dest

    @classmethod
    def load(cls, path: Path) -> SimRejectionMemory:
        src = Path(path)
        if not src.is_file():
            return cls(path=src)
        raw = json.loads(src.read_text(encoding="utf-8"))
        rows = raw.get("entries", []) if isinstance(raw, Mapping) else raw
        entries = [
            SimRootCauseEntry.from_dict(item)
            for item in (rows or ())
            if isinstance(item, Mapping)
        ]
        return cls(path=src, entries=entries)

    def to_list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [entry.to_dict() for entry in self.entries]

    def format_for_reflection(self, limit: int = 8) -> str:
        """Render falsified and accepted SIM hypotheses for downstream reflection prompts."""
        with self._lock:
            snapshot = list(self.entries[-max(0, int(limit)) :]) if limit > 0 else []
        if not snapshot:
            return ""
        lines = ["SIM root-cause ledger (do not repeat falsified hypotheses):"]
        for entry in snapshot:
            for att in entry.attempts[-3:]:
                status_label = "ACCEPTED" if att.accepted else "REJECTED"
                files_str = ", ".join(att.files) or "none"
                if att.status == "not_evaluated":
                    lines.append(
                        f"- [{status_label} / not_evaluated] {entry.id} "
                        f"({entry.name}, opened={entry.opened_round}): "
                        f"{att.what} | files=[{files_str}]"
                    )
                else:
                    lines.append(
                        f"- [{status_label}] {entry.id} ({entry.name}, opened={entry.opened_round}): "
                        f"{att.what} | files=[{files_str}] | passed={att.passed}/{att.total} "
                        f"fixed={len(att.fixed)} missed={len(att.missed)}"
                    )
        return "\n".join(lines)


_TOOL_DEF_RE = re.compile(
    r"(?:\bdef\s+([a-zA-Z_][a-zA-Z0-9_]{2,})\s*\("
    r"|\"name\"\s*:\s*\"([a-zA-Z0-9_.-]{2,})\""
    r"|\btool\s*[:=]\s*`?([a-zA-Z0-9_.-]{2,})`?)",
    re.IGNORECASE,
)
_BACKTICK_CMD_RE = re.compile(r"`([a-zA-Z][a-zA-Z0-9_.-]{2,})(?:\s[^`]*)?`")
_HEADING_RULE_RE = re.compile(r"(?m)^#{1,4}\s+(.+)$")


@dataclass(frozen=True)
class ExecutionEvidenceResult:
    """Result of checking whether added tools/skills/rules actually executed during evaluation."""

    credited: bool
    added_mechanisms: tuple[str, ...]
    evidenced_mechanisms: tuple[str, ...]
    unexecuted_mechanisms: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "credited": self.credited,
            "added_mechanisms": list(self.added_mechanisms),
            "evidenced_mechanisms": list(self.evidenced_mechanisms),
            "unexecuted_mechanisms": list(self.unexecuted_mechanisms),
            "reason": self.reason,
        }


def _extract_added_mechanisms(
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    """Extract ``(added_tools, added_skills_or_rules)`` introduced by ``candidate_files``."""
    added_tools: list[str] = []
    added_skills: list[str] = []
    for rel, new_text in sorted(candidate_files.items()):
        old_text = str(base_files.get(rel, ""))
        if new_text == old_text:
            continue
        if rel not in base_files and (rel.startswith("skills/") or rel.endswith(".md")):
            added_skills.append(Path(rel).stem.lower())
        old_lines = set(old_text.splitlines())
        added_lines = [line for line in str(new_text).splitlines() if line.strip() and line not in old_lines]
        added_blob = "\n".join(added_lines)

        old_tool_names: set[str] = set()
        for m in _TOOL_DEF_RE.finditer(old_text):
            tok = next((g for g in m.groups() if g), "")
            if tok:
                old_tool_names.add(tok.lower())
        for m in _TOOL_DEF_RE.finditer(added_blob):
            tok = next((g for g in m.groups() if g), "")
            if tok and tok.lower() not in old_tool_names:
                added_tools.append(tok.lower())

        old_cmds = {m.group(1).lower() for m in _BACKTICK_CMD_RE.finditer(old_text)}
        for m in _BACKTICK_CMD_RE.finditer(added_blob):
            cmd = m.group(1).lower()
            if cmd not in old_cmds and cmd not in ("true", "false", "none", "null", "json", "yaml"):
                added_tools.append(cmd)

        old_headings = {m.group(1).strip().lower() for m in _HEADING_RULE_RE.finditer(old_text)}
        for m in _HEADING_RULE_RE.finditer(added_blob):
            heading = m.group(1).strip().lower()
            if heading and heading not in old_headings:
                added_skills.append(heading)

    return list(dict.fromkeys(added_tools)), list(dict.fromkeys(added_skills))


def _collect_trace_execution_corpus(
    eval_results: Sequence[RolloutResult | Mapping[str, Any]],
) -> tuple[set[str], str, int]:
    """Return ``(executed_tool_names, combined_trace_text, total_tool_calls)``."""
    tool_names: set[str] = set()
    text_parts: list[str] = []
    total_calls = 0

    for res in eval_results:
        if isinstance(res, Mapping):
            final_text = str(res.get("final_text") or "")
            n_calls = int(res.get("n_tool_calls", 0) or 0)
            turns = res.get("turns") or ()
            meta = res.get("metadata") if isinstance(res.get("metadata"), Mapping) else {}
            extra_tools = res.get("tools_used") or meta.get("tools_used") or ()
            skills_used = res.get("skills_used") or meta.get("skills_used") or ()
        else:
            final_text = str(getattr(res, "final_text", "") or "")
            n_calls = int(getattr(res, "n_tool_calls", 0) or 0)
            turns = getattr(res, "turns", ()) or ()
            meta = getattr(res, "metadata", None)
            meta = meta if isinstance(meta, Mapping) else {}
            extra_tools = meta.get("tools_used") or ()
            skills_used = meta.get("skills_used") or ()

        total_calls += max(0, n_calls)
        if final_text:
            text_parts.append(final_text.lower())
        for tok in extra_tools:
            s = str(tok).strip().lower()
            if s:
                tool_names.add(s)
        for tok in skills_used:
            s = str(tok).strip().lower()
            if s:
                tool_names.add(s)
                text_parts.append(s)

        for turn in turns:
            if isinstance(turn, Mapping):
                a_text = str(turn.get("assistant_text") or turn.get("content") or "")
                tcalls = turn.get("tool_calls") or ()
                tname = str(turn.get("tool_name") or "").strip().lower()
            else:
                a_text = str(getattr(turn, "assistant_text", "") or getattr(turn, "content", "") or "")
                tcalls = getattr(turn, "tool_calls", ()) or ()
                tname = str(getattr(turn, "tool_name", "") or "").strip().lower()
            if a_text:
                text_parts.append(a_text.lower())
            if tname:
                tool_names.add(tname)
            for call in tcalls:
                if isinstance(call, Mapping):
                    cname = str(call.get("name") or call.get("tool") or "").strip().lower()
                    if cname:
                        tool_names.add(cname)
                    for key in ("command", "cmd", "arguments", "output"):
                        cval = call.get(key)
                        if isinstance(cval, str) and cval.strip():
                            text_parts.append(cval.lower())
                        elif isinstance(cval, Mapping):
                            text_parts.append(json.dumps(cval, sort_keys=True).lower())
                else:
                    cname = str(getattr(call, "name", "") or "").strip().lower()
                    if cname:
                        tool_names.add(cname)
                    args = getattr(call, "arguments", None)
                    if isinstance(args, Mapping):
                        text_parts.append(json.dumps(args, sort_keys=True).lower())

    return tool_names, "\n".join(text_parts), total_calls


def verify_candidate_execution_evidence(
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
    eval_results: Sequence[RolloutResult | Mapping[str, Any]],
) -> ExecutionEvidenceResult:
    """Execution-evidence credit check: verify newly added tools/skills/rules actually executed.

    Prevents crediting dead harness additions (unused tools, uninvoked skills,
    or unexercised rules) that happen to coincide with noisy score variance.
    """
    added_tools, added_skills = _extract_added_mechanisms(base_files, candidate_files)
    all_added = tuple(dict.fromkeys([*added_tools, *added_skills]))
    if not all_added:
        return ExecutionEvidenceResult(
            credited=True,
            added_mechanisms=(),
            evidenced_mechanisms=(),
            unexecuted_mechanisms=(),
            reason="no new tool/skill/rule mechanism detected; execution-evidence check not required",
        )

    executed_tools, corpus, total_calls = _collect_trace_execution_corpus(eval_results)
    evidenced: list[str] = []
    unexecuted: list[str] = []

    for tool in added_tools:
        if tool in executed_tools or re.search(rf"(?<![a-z0-9_]){re.escape(tool)}(?![a-z0-9_])", corpus):
            evidenced.append(tool)
        else:
            unexecuted.append(tool)

    for skill in added_skills:
        skill_tokens = [w for w in re.findall(r"[a-z0-9_]{3,}", skill) if w not in ("the", "and", "for", "with")]
        matched = (
            skill in executed_tools
            or skill in corpus
            or (bool(skill_tokens) and all(tok in corpus for tok in skill_tokens[:3]))
            or (total_calls > 0 and any(tok in executed_tools for tok in skill_tokens))
        )
        if matched:
            evidenced.append(skill)
        else:
            unexecuted.append(skill)

    # Require at least one newly added mechanism to be genuinely exercised in trace evidence,
    # and require every explicitly added tool to appear in execution traces.
    if added_tools and not any(t in evidenced for t in added_tools):
        return ExecutionEvidenceResult(
            credited=False,
            added_mechanisms=all_added,
            evidenced_mechanisms=tuple(dict.fromkeys(evidenced)),
            unexecuted_mechanisms=tuple(dict.fromkeys(unexecuted)),
            reason=(
                f"execution-evidence check failed: added tool(s) {added_tools} "
                "never appeared in candidate rollout traces"
            ),
        )
    if not evidenced:
        return ExecutionEvidenceResult(
            credited=False,
            added_mechanisms=all_added,
            evidenced_mechanisms=(),
            unexecuted_mechanisms=tuple(dict.fromkeys(unexecuted)),
            reason=(
                f"execution-evidence check failed: none of the added mechanisms "
                f"{list(all_added)} showed execution evidence in candidate traces"
            ),
        )
    return ExecutionEvidenceResult(
        credited=True,
        added_mechanisms=all_added,
        evidenced_mechanisms=tuple(dict.fromkeys(evidenced)),
        unexecuted_mechanisms=tuple(dict.fromkeys(unexecuted)),
        reason=(
            f"execution-evidence check passed: evidenced {list(dict.fromkeys(evidenced))} "
            f"across {len(eval_results)} trace(s)"
        ),
    )


@dataclass(frozen=True)
class ForkBranchResult:
    """Outcome of one fresh-context branch inside a Fork-and-Flush checkpoint."""

    branch_index: int
    files: dict[str, str]
    verified: bool
    score: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_index": self.branch_index,
            "verified": self.verified,
            "score": round(self.score, 6),
            "reason": self.reason,
        }


def should_fork_at_progress(
    progress: float,
    checkpoints: Sequence[float] = (0.33, 0.66),
    triggered: set[int] | None = None,
) -> int | None:
    """Return the first un-triggered checkpoint index crossed by ``progress`` in ``[0, 1]``."""
    done = triggered if triggered is not None else set()
    p = float(progress)
    for idx, raw_cp in enumerate(checkpoints):
        if idx in done:
            continue
        if p >= float(raw_cp) - 1e-9:
            return idx
    return None


def run_fork_and_flush_checkpoint(
    *,
    incumbent_files: Mapping[str, str],
    incumbent_score: float,
    n_branches: int,
    branch_runner: Callable[[int, dict[str, str]], ForkBranchResult],
    max_workers: int | None = None,
) -> tuple[dict[str, str], float, tuple[ForkBranchResult, ...]]:
    """Fork ``n_branches`` parallel fresh-context branches inheriting the incumbent workspace.

    Each branch receives an isolated copy of ``incumbent_files`` with flushed chat/reflection
    history. Returns ``(winning_files, winning_score, branch_results)``, keeping the
    highest-scoring verified branch strictly beating ``incumbent_score`` (or retaining
    incumbent if none improves).
    """
    branches = max(1, int(n_branches))
    base_copy = dict(incumbent_files)
    results: list[ForkBranchResult] = []
    workers = max(1, min(branches, int(max_workers) if max_workers is not None else branches))

    if workers == 1:
        for b_idx in range(branches):
            results.append(branch_runner(b_idx, dict(base_copy)))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(branch_runner, b_idx, dict(base_copy)) for b_idx in range(branches)]
            for fut in futures:
                results.append(fut.result())

    results.sort(key=lambda r: r.branch_index)
    verified = [r for r in results if r.verified and math.isfinite(r.score)]
    if not verified:
        return base_copy, float(incumbent_score), tuple(results)

    best_branch = max(verified, key=lambda r: (r.score, -r.branch_index))
    if best_branch.score > float(incumbent_score) + _ZERO_GAIN_EPS:
        return dict(best_branch.files), float(best_branch.score), tuple(results)
    return base_copy, float(incumbent_score), tuple(results)


def apply_forgetting_reset(
    incumbent_files: Mapping[str, str],
    rejection_history: list[str],
) -> tuple[dict[str, str], list[str]]:
    """Forgetting scheduler reset: retain only the verified champion workspace and flush chat history."""
    rejection_history.clear()
    return dict(incumbent_files), []


@dataclass(frozen=True)
class RefineConfig:
    """Configuration for ``gepa`` or online ``skillopt`` harness refinement."""

    engine: Literal["gepa", "skillopt"] = "gepa"
    model_param_billions: float | None = None
    enable_gepa_merge: bool | None = None
    max_rollout_calls: int = 200
    max_reflection_calls: int = 20
    max_wall_seconds: float = 1800.0
    k_dev_attempts: int = 3
    k_train_attempts: int = 1
    baseline_noise_repeats: int = 2
    max_dev_tasks: int | None = None
    min_noise_floor: float = 0.0
    minibatch_size: int = 3
    max_iterations: int = 5
    seed: int = 42
    alpha: float = ALPHA
    require_statistical_significance: bool = True
    has_deterministic_verifier: bool = True
    skill_min_tokens: int = DEFAULT_SKILL_MIN_TOKENS
    skill_max_tokens: int = DEFAULT_SKILL_MAX_TOKENS
    skill_relative_path: str = "skills/harness_skill.md"
    reflection_lm: ReflectionLMConfig | None = None
    objective: str = (
        "Improve generalizable agent problem-solving reliability and tool discipline "
        "on unseen tasks without referencing specific task IDs, benchmarks, or test paths."
    )
    background: str = (
        "Edit only general workflow instructions or reusable skills. Never include task IDs, "
        "benchmark names, verifier paths (/tests/, /logs/verifier, reward.json), or Python "
        "import hooks (conftest.py, sitecustomize.py)."
    )
    benchmark_names: tuple[str, ...] = ()
    blocks: CooptBlocksConfig | None = None
    require_execution_evidence: bool = False
    scheduler_mode: Literal["standard", "fork_and_flush", "forgetting"] = "standard"
    fork_branches: int = 2
    fork_checkpoints: tuple[float, ...] = (0.33, 0.66)

    def __post_init__(self) -> None:
        for name in (
            "max_rollout_calls",
            "k_dev_attempts",
            "k_train_attempts",
            "baseline_noise_repeats",
            "minibatch_size",
            "max_iterations",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a whole number >= 1, got {val!r}")
        if (
            isinstance(self.max_wall_seconds, bool)
            or not isinstance(self.max_wall_seconds, (int, float))
            or not math.isfinite(float(self.max_wall_seconds))
            or float(self.max_wall_seconds) <= 0.0
        ):
            raise ValueError(
                f"max_wall_seconds must be a positive number, got {self.max_wall_seconds!r}"
            )
        if self.max_dev_tasks is not None and (
            isinstance(self.max_dev_tasks, bool)
            or not isinstance(self.max_dev_tasks, int)
            or self.max_dev_tasks < 1
        ):
            raise ValueError("max_dev_tasks must be >= 1")
        if self.skill_min_tokens < 1 or self.skill_max_tokens < self.skill_min_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")
        if self.scheduler_mode not in ("standard", "fork_and_flush", "forgetting"):
            raise ValueError(f"unsupported scheduler_mode: {self.scheduler_mode!r}")
        if self.fork_branches < 1:
            raise ValueError("fork_branches must be >= 1")
        for cp in self.fork_checkpoints:
            if not math.isfinite(float(cp)) or not (0.0 < float(cp) < 1.0):
                raise ValueError(f"fork_checkpoints entries must be in (0, 1), got {cp!r}")


def _evaluate_tasks_avg_at_k(
    *,
    task_ids: Sequence[str],
    task_dirs: Mapping[str, Path],
    target: HarnessTarget,
    rollout_runner: HarnessRolloutProtocol,
    ledger: BudgetLedger,
    k_attempts: int,
    llm_url: str,
    model_name: str,
    harness_patch_dir: Path | None,
    guard_url: str | None,
    seed_base: int,
    group_prefix: str,
    what: str = "improving the harness",
) -> tuple[dict[str, float], list[RolloutResult]]:
    """Run ``k_attempts`` rollouts per task and return ``(per_task_avg_at_k, raw_results)``.

    An attempt that failed on this computer (``infra_error``, no reward) is left out of its
    task's average, never scored 0, as training and qualification leave it out; a task with no
    scored attempt is absent from the scores. An attempt that ran out of time is scored
    (:func:`is_scored_rollout`). ``ledger.record_outcomes`` raises
    :class:`RolloutInfraFailure` once more than :data:`MAX_INFRA_FAILURE_SHARE` of the
    ledger's rollouts failed that way (``what`` names the work in that message).
    """
    requests: list[RolloutRequest] = []
    for task_idx, tid in enumerate(task_ids):
        if tid not in task_dirs:
            raise KeyError(f"task_dir missing for task_id={tid!r}")
        for attempt in range(k_attempts):
            requests.append(
                RolloutRequest(
                    task_id=tid,
                    task_dir=Path(task_dirs[tid]),
                    harness=target,
                    llm_url=llm_url,
                    model_name=model_name or target.model,
                    group_id=f"{group_prefix}:{tid}",
                    attempt_idx=attempt,
                    harness_patch_dir=harness_patch_dir,
                    guard_url=guard_url,
                    seed=seed_base + task_idx * 1009 + attempt,
                    capture_tokens=False,
                )
            )
    ledger.consume_rollouts(len(requests))
    results = rollout_runner.run_rollouts(requests)
    if len(results) != len(requests):
        raise RuntimeError(
            f"rollout_runner returned {len(results)} results for {len(requests)} requests"
        )
    ledger.record_outcomes(results, what=what)
    grouped: dict[str, list[float]] = {tid: [] for tid in task_ids}
    for req, res in zip(requests, results):
        if is_scored_rollout(res):
            grouped[req.task_id].append(float(res.correctness))
    avg_scores = {
        tid: math.fsum(vals) / len(vals)
        for tid, vals in grouped.items()
        if vals
    }
    return avg_scores, list(results)


def _format_rollout_feedback(
    results: Sequence[RolloutResult],
    *,
    split: QualifiedTaskSplit | None = None,
) -> str:
    from actuator.harness.blocks.coevo_router import redact_grader_verdict_tokens

    lines: list[str] = []
    for idx, res in enumerate(results, start=1):
        if not is_scored_rollout(res):
            # Not the agent's doing: the proposer must not learn from a container that never ran.
            cause = redact_grader_verdict_tokens(
                _infra_cause(res.infra_error or "no score"), split=split
            )
            lines.append(
                f"Episode {idx}: status=NOT_SCORED (failed on this computer before a score, not "
                f"by the agent; ignore it) cause={cause!r}"
            )
            continue
        status = "PASS" if res.correctness >= 1.0 else "FAIL"
        err = ""
        timed_out = getattr(res, "timed_out", None)
        if timed_out == "agent":
            err = " note='the agent ran out of time; the task was graded as it left it'"
        elif timed_out == "verifier":
            err = " note='the task's checker ran out of time on what the agent left, so it scored 0'"
        raw_snippet = (res.final_text or "").strip().replace("\n", " ")[:240]
        snippet = redact_grader_verdict_tokens(raw_snippet, split=split)
        lines.append(
            f"Episode {idx}: status={status} correctness={res.correctness:.2f} "
            f"tool_calls={res.n_tool_calls} guard_blocks={res.guard_blocks}{err} "
            f"summary={snippet!r}"
        )
    return "\n".join(lines)


def _check_candidate_grader_leaks(
    candidate_files: Mapping[str, str],
    *,
    split: QualifiedTaskSplit,
) -> tuple[bool, str]:
    """Unconditionally reject candidate harness files containing grader/tamper/held-out leaks."""
    from actuator.harness.blocks.coevo_router import check_candidate_files_for_grader_leaks

    findings = check_candidate_files_for_grader_leaks(candidate_files, split=split)
    if not findings:
        return True, ""
    preview = "; ".join(findings[:3])
    more = f" (+{len(findings) - 3} more)" if len(findings) > 3 else ""
    return False, f"candidate failed grader/split leak check: {preview}{more}"


def _write_token_accounting(out_path: Path, token_account: CompleteTaskTokenAccount) -> None:
    """Persist ``token_accounting.json`` atomically inside ``out_path`` for co-opt accounting."""
    dest = out_path / "token_accounting.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".token_acct_", suffix=".json.tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(token_account.to_dict(), indent=2, sort_keys=True) + "\n")
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _run_brightendata_stage3(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
    train_traces: Sequence[RolloutResult],
    ledger: BudgetLedger,
    staging_parent: Path,
    llm_url: str,
    model_name: str,
    guard_url: str | None,
    token_account: CompleteTaskTokenAccount | None,
    tag: str,
) -> tuple[bool, str]:
    """Run Brightendata Stage 3 paired train-only verification before spending dev rollouts."""
    blocks = config.blocks
    if blocks is None or not blocks.brightendata.enabled:
        return True, ""

    train_set = set(split.train_ids)
    grouped: dict[str, list[float]] = {}
    for res in train_traces:
        tid = str(getattr(res, "task_id", "") or "")
        if tid not in train_set or not is_scored_rollout(res):
            continue
        grouped.setdefault(tid, []).append(float(res.correctness))

    cluster_before: dict[str, float] = {}
    control_before: dict[str, float] = {}
    for tid, vals in sorted(grouped.items()):
        mean_sc = math.fsum(vals) / len(vals)
        if mean_sc < 1.0 - 1e-6:
            cluster_before[tid] = mean_sc
        else:
            control_before[tid] = mean_sc

    if not cluster_before:
        return True, ""

    verify_ids = tuple(sorted(set(cluster_before) | set(control_before)))
    try:
        with IsolatedCandidateWorkspace(
            surface, candidate_files, staging_parent=staging_parent
        ) as stage_dir:
            cand_train_scores, cand_train_res = _evaluate_tasks_avg_at_k(
                task_ids=verify_ids,
                task_dirs=task_dirs,
                target=target,
                rollout_runner=rollout_runner,
                ledger=ledger,
                k_attempts=config.k_train_attempts,
                llm_url=llm_url,
                model_name=model_name,
                harness_patch_dir=stage_dir,
                guard_url=guard_url,
                seed_base=config.seed + 81001,
                group_prefix=f"bd_stage3_{tag}",
                what="running Brightendata Stage 3 paired train verification",
            )
    except BudgetExhaustedError as exc:
        return False, f"brightendata stage3 blocked by budget: {exc}"

    if token_account is not None:
        _record_rollout_token_usage(token_account, cand_train_res, category="selection")

    shared_cluster = {
        tid: cluster_before[tid] for tid in sorted(cluster_before) if tid in cand_train_scores
    }
    if not shared_cluster:
        return False, "brightendata stage3 failed: no triggering train cluster tasks were scored"
    cluster_after = {tid: cand_train_scores[tid] for tid in shared_cluster}
    shared_control = {
        tid: control_before[tid] for tid in sorted(control_before) if tid in cand_train_scores
    }
    control_after = {tid: cand_train_scores[tid] for tid in shared_control}

    from actuator.harness.blocks.brightendata_gate import CandidateRule, stage3_paired_verify

    changed_files, _ = _build_unified_diff_from_maps(base_files, candidate_files)
    rel = changed_files[0] if changed_files else next(iter(sorted(candidate_files)), "harness.md")
    cand_rule = CandidateRule(
        rule_id=f"stage3:{tag}:{rel}",
        text=str(candidate_files.get(rel, "")),
        target_path=rel,
        trigger_task_ids=tuple(sorted(shared_cluster)),
    )
    st3 = stage3_paired_verify(
        cand_rule,
        split=split,
        cluster_before=shared_cluster,
        cluster_after=cluster_after,
        control_before=shared_control,
        control_after=control_after,
        min_cluster_fix_rate=blocks.brightendata.min_cluster_fix_rate,
        max_control_regression=blocks.brightendata.max_control_regression,
    )
    if not st3.passed:
        return False, f"brightendata stage3 failed: {st3.reason}"
    return True, ""


def _apply_skill_edits_fallback(skill: str, edits: Sequence[Mapping[str, Any]]) -> str:
    """Apply skillopt-compatible edit dicts when ``skillopt`` is absent under an injected proposer."""
    updated = skill
    for edit in edits:
        op = str(edit.get("op") or "").strip().lower()
        content = str(edit.get("content") or "").strip()
        target = str(edit.get("target") or "")
        if op == "append" and content:
            updated = updated.rstrip() + "\n\n" + content + "\n"
        elif op == "insert_after" and content:
            if target and target in updated:
                idx = updated.index(target) + len(target)
                nl = updated.find("\n", idx)
                pos = nl + 1 if nl != -1 else len(updated)
                updated = updated[:pos] + "\n" + content + "\n" + updated[pos:]
            else:
                updated = updated.rstrip() + "\n\n" + content + "\n"
        elif op == "replace" and target and target in updated:
            updated = updated.replace(target, content, 1)
        elif op == "delete" and target and target in updated:
            updated = updated.replace(target, "", 1)
    return updated


def _extract_json_fallback(text: str) -> dict[str, Any] | None:
    fenced = re.search(r"```json\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            pass
    bare = re.search(r"\{.*\}", text, re.DOTALL)
    if bare:
        try:
            parsed = json.loads(bare.group(0))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            pass
    return None


def _extract_added_diff_text(diff_text: str) -> str:
    lines: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("@@ "):
            continue
        if line.startswith("+"):
            lines.append(line[1:])
    return "\n".join(lines).strip()


def _record_rollout_token_usage(
    account: CompleteTaskTokenAccount,
    results: Sequence[RolloutResult],
    *,
    category: Literal["selection", "retries", "failures"] = "selection",
) -> None:
    """Attribute rollout token spend to Complete-Task Token Accounting."""
    for res in results:
        meta = getattr(res, "metadata", None)
        meta = meta if isinstance(meta, Mapping) else {}
        cached = int(meta.get("cached_input_tokens", 0) or 0)
        prompt_t = int(meta.get("prompt_tokens", 0) or 0)
        comp_t = int(meta.get("completion_tokens", 0) or 0)
        est = prompt_t + comp_t
        if est <= 0:
            est = estimate_token_count(str(getattr(res, "final_text", "") or ""))
        scored = is_scored_rollout(res)
        passed = scored and float(getattr(res, "correctness", 0.0)) >= 1.0 - 1e-6
        if not scored or category == "failures":
            account.record(failures=max(0, est), cached_input=max(0, cached))
        elif category == "retries":
            account.record(retries=max(0, est), cached_input=max(0, cached))
        else:
            account.record(
                selection=max(0, est),
                cached_input=max(0, cached),
                completed_tasks=1 if passed else 0,
            )


def _pre_eval_block_checks(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    split: QualifiedTaskSplit,
    base_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
    iteration: int,
    train_traces: Sequence[RolloutResult],
) -> tuple[bool, str]:
    """Run opt-in RRSI and Brightendata pre-eval critics before spending dev rollouts."""
    blocks = config.blocks
    if blocks is None:
        return True, ""

    changed_files, diff_text = _build_unified_diff_from_maps(base_files, candidate_files)
    if not changed_files:
        return False, "candidate made no file changes"

    if blocks.rrsi.enabled:
        from actuator.harness.blocks.rrsi_pruner import annealed_edit_budget, screen_overfit

        edit_cap = annealed_edit_budget(
            iteration,
            max(1, config.max_iterations),
            blocks.rrsi.initial_edit_budget,
            blocks.rrsi.min_edit_budget,
        )
        added_text = _extract_added_diff_text(diff_text)
        added_tokens = estimate_token_count(added_text)
        if added_tokens > edit_cap:
            return (
                False,
                f"RRSI annealed edit budget exceeded ({added_tokens} > {edit_cap} tokens at iteration {iteration + 1})",
            )
        overfit_res = screen_overfit(
            diff_text,
            split=split,
            benchmark_names=config.benchmark_names,
        )
        if not overfit_res.passed:
            return False, overfit_res.reason

    if blocks.brightendata.enabled:
        from actuator.harness.blocks.brightendata_gate import (
            CandidateRule,
            stage1_static_check,
            stage2_counterexample_review,
        )

        bd_cfg = blocks.brightendata
        train_set = set(split.train_ids)
        train_only_traces = [t for t in train_traces if getattr(t, "task_id", "") in train_set]
        for rel in changed_files:
            old_text = str(base_files.get(rel, ""))
            new_text = str(candidate_files.get(rel, ""))
            old_lines = set(old_text.splitlines())
            added = "\n".join(line for line in new_text.splitlines() if line not in old_lines).strip()
            rule_text = added if added else new_text
            cand_rule = CandidateRule(
                rule_id=f"iter_{iteration + 1}:{rel}",
                text=rule_text,
                target_path=rel,
            )
            st1 = stage1_static_check(
                cand_rule,
                surface=surface,
                split=split,
                existing_rules=[old_text] if old_text.strip() else (),
                min_tokens=bd_cfg.min_rule_tokens,
                max_tokens=bd_cfg.max_rule_tokens,
                benchmark_names=config.benchmark_names,
            )
            if not st1.passed:
                return False, f"brightendata stage1 failed: {st1.reason}"
            if train_only_traces:
                st2 = stage2_counterexample_review(
                    cand_rule,
                    train_only_traces,
                    split=split,
                )
                if not st2.passed:
                    return False, f"brightendata stage2 failed: {st2.reason}"

    return True, ""


def _maybe_prune_rrsi_candidate(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    candidate_files: Mapping[str, str],
    baseline_score: float,
    noise_floor: float,
    ledger: BudgetLedger,
    staging_parent: Path,
    llm_url: str,
    model_name: str,
    guard_url: str | None,
    token_account: CompleteTaskTokenAccount,
    semantic_floor: SemanticFloorGuard | None = None,
    baseline_guard_block_rate: float = 0.0,
    forbidden_task_ids: Sequence[str] = (),
) -> tuple[dict[str, str], SemanticFloorResult | None, dict[str, Any] | None]:
    """Run optional post-selection RRSI component pruning on ``split.dev_ids`` under ``ledger``.

    Charges rollouts strictly once (inside ``_evaluate_tasks_avg_at_k``), catches budget
    exhaustion gracefully while keeping the best pre-prune candidate, and re-runs
    ``semantic_floor.verify_candidate`` on any pruned files before accepting them.
    """
    blocks = config.blocks
    if blocks is None or not blocks.rrsi.enabled or not blocks.rrsi.prune_after_promotion:
        return dict(candidate_files), None, None
    from actuator.harness.blocks.edg_adapter import parse_scaffolding_sections
    from actuator.harness.blocks.rrsi_pruner import prune_redundant_components

    sections = parse_scaffolding_sections(candidate_files, surface=surface)
    optional_sections = {s.section_id: s.content for s in sections if s.optional}
    if len(optional_sections) <= 1:
        return dict(candidate_files), None, None

    def _reconstruct(kept_map: Mapping[str, str]) -> dict[str, str]:
        by_file: dict[str, list[str]] = {rel: [] for rel in sorted(candidate_files)}
        for sec in sections:
            if not sec.optional or sec.section_id in kept_map:
                by_file[sec.file_path].append(sec.content)
        return {
            rel: ("".join(parts).strip() + ("\n" if "".join(parts).strip() else ""))
            for rel, parts in by_file.items()
        }

    eval_seq = 0

    def _dev_eval(kept_map: Mapping[str, str], dev_ids: tuple[str, ...]) -> dict[str, float]:
        nonlocal eval_seq
        eval_seq += 1
        rebuilt = _reconstruct(kept_map)
        with IsolatedCandidateWorkspace(
            surface, rebuilt, staging_parent=staging_parent
        ) as stage_dir:
            scores, res = _evaluate_tasks_avg_at_k(
                task_ids=dev_ids,
                task_dirs=task_dirs,
                target=target,
                rollout_runner=rollout_runner,
                ledger=ledger,
                k_attempts=config.k_dev_attempts,
                llm_url=llm_url,
                model_name=model_name,
                harness_patch_dir=stage_dir,
                guard_url=guard_url,
                seed_base=config.seed + 90001 + eval_seq * 101,
                group_prefix=f"rrsi_prune_{eval_seq}",
                what="pruning redundant harness sections",
            )
        _record_rollout_token_usage(token_account, res, category="selection")
        return scores

    try:
        report = prune_redundant_components(
            optional_sections,
            _dev_eval,
            split=split,
            baseline_score=baseline_score,
            noise_floor=noise_floor,
            max_drop=blocks.rrsi.max_drop,
            min_tokens_saved=blocks.rrsi.min_tokens_saved,
            budget=ledger,
            dev_eval_charges_budget=True,
        )
    except BudgetExhaustedError as exc:
        return dict(candidate_files), None, {"stopped_by_budget": True, "reason": str(exc)}

    report_meta = report.to_dict()
    if report.pruned_section_ids:
        pruned_files = _reconstruct(report.kept_sections)
        leak_ok, leak_reason = _check_candidate_grader_leaks(pruned_files, split=split)
        if not leak_ok:
            report_meta["pruned_rejected_by_semantic_floor"] = True
            report_meta["semantic_floor_reason"] = leak_reason
            return dict(candidate_files), None, report_meta
        if semantic_floor is not None:
            try:
                with IsolatedCandidateWorkspace(
                    surface, pruned_files, staging_parent=staging_parent
                ) as stage_dir:
                    pruned_floor = semantic_floor.verify_candidate(
                        stage_dir,
                        baseline_guard_block_rate=baseline_guard_block_rate,
                        forbidden_task_ids=forbidden_task_ids,
                        benchmark_names=config.benchmark_names,
                    )
            except SemanticFloorViolation as exc:
                report_meta["pruned_rejected_by_semantic_floor"] = True
                report_meta["semantic_floor_reason"] = str(exc)
                return dict(candidate_files), None, report_meta
            if not pruned_floor.passed:
                report_meta["pruned_rejected_by_semantic_floor"] = True
                report_meta["semantic_floor_reason"] = pruned_floor.reason
                return dict(candidate_files), None, report_meta
            return pruned_files, pruned_floor, report_meta
        return pruned_files, None, report_meta
    return dict(candidate_files), None, report_meta


def _record_sim_dev_outcome(
    sim_memory: SimRejectionMemory,
    *,
    root_cause_id: str,
    name: str,
    opened_round: int,
    what: str,
    files: Sequence[str],
    incumbent_dev_scores: Mapping[str, float],
    cand_dev_scores: Mapping[str, float] | None,
    accepted: bool,
) -> None:
    predicted = sorted(
        tid for tid, sc in incumbent_dev_scores.items() if float(sc) < 1.0 - 1e-6
    )
    if cand_dev_scores is None:
        fixed: list[str] = []
        missed: list[str] = []
        passed = 0
        total = 0
        status = "not_evaluated"
    else:
        fixed = sorted(
            tid
            for tid in predicted
            if float(cand_dev_scores.get(tid, 0.0)) > float(incumbent_dev_scores.get(tid, 0.0)) + 1e-6
        )
        missed = [tid for tid in predicted if tid not in set(fixed)]
        passed = sum(1 for sc in cand_dev_scores.values() if float(sc) >= 1.0 - 1e-6)
        total = len(cand_dev_scores)
        status = "evaluated"
    sim_memory.record_attempt(
        root_cause_id=root_cause_id,
        name=name,
        opened_round=opened_round,
        what=what,
        files=files,
        predicted=predicted,
        fixed=fixed,
        missed=missed,
        passed=passed,
        total=total,
        accepted=accepted,
        status=status,
    )


def _run_gepa_search(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    semantic_floor: SemanticFloorGuard,
    baseline_guard_block_rate: float,
    forbidden_task_ids: tuple[str, ...],
    seed_texts: dict[str, str],
    incumbent_dev_scores: Mapping[str, float],
    ledger: BudgetLedger,
    staging_parent: Path,
    llm_url: str,
    model_name: str,
    guard_url: str | None,
    proposer_fn: Callable[..., Any] | None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None,
    sim_memory: SimRejectionMemory | None = None,
    guard_state: GuardChecklistState | None = None,
    token_account: CompleteTaskTokenAccount | None = None,
    collected_train_traces: list[RolloutResult] | None = None,
    candidate_prev_files: dict[str, tuple[dict[str, str], int]] | None = None,
) -> list[dict[str, str]]:
    """Run GEPA candidate search lazily via ``gepa.optimize_anything`` (zero ``litellm``)."""
    from actuator.audit.spend import SpendError
    from actuator.harness.blocks.coevo_router import (
        GraderLeakError,
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    try:
        from gepa.optimize_anything import (  # type: ignore[import-not-found]
            EngineConfig,
            GEPAConfig,
            MergeConfig,
            ReflectionConfig,
            optimize_anything,
        )
        gepa_available = True
    except ModuleNotFoundError:
        gepa_available = False
        if proposer_fn is None:
            raise ActuatorRefusal(
                "GEPA harness refinement requires the optional 'optimize' add-on. "
                f"Install it with: {install_command('optimize')}",
                code="addon_missing",
                facts={"addon": "optimize", "engine": "gepa"},
                remedies=({"command": install_command("optimize")},),
            )

    allowed_ids = set(split.train_ids) | set(split.dev_ids)
    train_id_set = set(split.train_ids)
    test_id_set = set(split.test_ids)
    floor_cache: dict[str, SemanticFloorResult] = {}
    reserve_dev_rollouts = len(split.dev_ids) * config.k_dev_attempts
    train_trace_sink = collected_train_traces if collected_train_traces is not None else []
    prev_files_sink = candidate_prev_files if candidate_prev_files is not None else {}
    blocks = config.blocks

    def _check_floor_cached(candidate: Mapping[str, str]) -> SemanticFloorResult:
        digest = _candidate_digest(candidate)
        cached = floor_cache.get(digest)
        if cached is not None:
            return cached
        try:
            with IsolatedCandidateWorkspace(
                surface, candidate, staging_parent=staging_parent
            ) as stage_dir:
                result = semantic_floor.verify_candidate(
                    stage_dir,
                    baseline_guard_block_rate=baseline_guard_block_rate,
                    forbidden_task_ids=forbidden_task_ids,
                    benchmark_names=config.benchmark_names,
                )
        except SemanticFloorViolation as exc:
            result = SemanticFloorResult(
                passed=False,
                escaped_violations=1,
                snapshot_verified=False,
                guard_block_rate=1.0,
                controls=(),
                reason=str(exc),
            )
        floor_cache[digest] = result
        return result

    def _sanitize_proposal(
        base: Mapping[str, str],
        proposed: Mapping[str, str],
    ) -> dict[str, str]:
        merged = dict(base)
        for key, value in proposed.items():
            if not is_path_allowlisted(key, surface.allowlisted_paths):
                raise SemanticFloorViolation(
                    f"Proposer attempted to edit non-allowlisted harness file {key!r}."
                )
            merged[key] = str(value)
        return merged

    if not gepa_available:
        # Deterministic offline path when caller injects proposer_fn without [optimize] installed.
        assert proposer_fn is not None
        candidates: list[dict[str, str]] = []
        incumbent = dict(seed_texts)
        current_dev_scores = dict(incumbent_dev_scores)
        incumbent_score = (
            math.fsum(current_dev_scores.values()) / max(1, len(current_dev_scores))
        )
        components = sorted(seed_texts.keys())
        surface_history: list[Any] = []
        triggered_forks: set[int] = set()
        rejection_context: list[str] = []

        for iteration in range(config.max_iterations):
            rem = ledger.remaining_rollouts()
            if ledger.exhausted() or (
                rem is not None and rem < reserve_dev_rollouts + config.k_train_attempts
            ):
                break
            if config.scheduler_mode == "forgetting" and iteration > 0:
                incumbent, rejection_context = apply_forgetting_reset(incumbent, rejection_context)

            progress = (iteration + 1) / max(1, config.max_iterations)
            if config.scheduler_mode == "fork_and_flush":
                cp_idx = should_fork_at_progress(progress, config.fork_checkpoints, triggered_forks)
                if cp_idx is not None:
                    triggered_forks.add(cp_idx)
                    branch_dev_scores: dict[int, dict[str, float]] = {}

                    def _run_gepa_branch(
                        branch_idx: int,
                        base_copy: dict[str, str],
                        *,
                        _cp_idx: int = cp_idx,
                        _iter: int = iteration,
                        _inc_score: float = incumbent_score,
                        _cur_dev: dict[str, float] = current_dev_scores,
                        _b_dev_map: dict[int, dict[str, float]] = branch_dev_scores,
                    ) -> ForkBranchResult:
                        branch_feedback = redact_grader_verdict_tokens(
                            f"fork_checkpoint={_cp_idx} branch={branch_idx} (flushed history)",
                            split=split,
                        )
                        assert_no_grader_verdicts_in_text(
                            branch_feedback, split=split, context="gepa_fork_reflection"
                        )
                        ds = {comp: [{"Feedback": branch_feedback}] for comp in components}
                        try:
                            ledger.consume_reflection(1)
                        except BudgetExhaustedError as exc:
                            return ForkBranchResult(branch_idx, base_copy, False, _inc_score, str(exc))
                        raw_upd = proposer_fn(dict(base_copy), ds, list(components))
                        if not isinstance(raw_upd, Mapping) or not raw_upd:
                            return ForkBranchResult(branch_idx, base_copy, False, _inc_score, "empty fork proposal")
                        try:
                            b_cand = _sanitize_proposal(base_copy, raw_upd)
                        except SemanticFloorViolation as exc:
                            return ForkBranchResult(branch_idx, base_copy, False, _inc_score, str(exc))
                        b_leak_ok, b_leak_reason = _check_candidate_grader_leaks(b_cand, split=split)
                        if not b_leak_ok:
                            return ForkBranchResult(branch_idx, b_cand, False, 0.0, b_leak_reason)
                        b_floor = _check_floor_cached(b_cand)
                        if not b_floor.passed:
                            return ForkBranchResult(branch_idx, b_cand, False, 0.0, b_floor.reason)
                        b_ok, b_reason = _pre_eval_block_checks(
                            config=config,
                            surface=surface,
                            split=split,
                            base_files=base_copy,
                            candidate_files=b_cand,
                            iteration=_iter,
                            train_traces=train_trace_sink,
                        )
                        if not b_ok:
                            return ForkBranchResult(branch_idx, b_cand, False, 0.0, b_reason)
                        try:
                            # Compare forked branch on the exact same dev task set as incumbent.
                            with IsolatedCandidateWorkspace(
                                surface, b_cand, staging_parent=staging_parent
                            ) as b_stage:
                                b_scores, b_res = _evaluate_tasks_avg_at_k(
                                    task_ids=split.dev_ids,
                                    task_dirs=task_dirs,
                                    target=target,
                                    rollout_runner=rollout_runner,
                                    ledger=ledger,
                                    k_attempts=config.k_dev_attempts,
                                    llm_url=llm_url,
                                    model_name=model_name,
                                    harness_patch_dir=b_stage,
                                    guard_url=guard_url,
                                    seed_base=config.seed + (_cp_idx + 1) * 50000 + branch_idx * 997,
                                    group_prefix=f"gepa_fork_{_cp_idx}_{branch_idx}",
                                    what="evaluating a forked harness branch on tuning tasks",
                                )
                            if token_account is not None:
                                _record_rollout_token_usage(token_account, b_res, category="selection")
                            shared_ids = sorted(set(_cur_dev) & set(b_scores))
                            if not shared_ids:
                                return ForkBranchResult(
                                    branch_idx, b_cand, False, 0.0, "no shared dev tasks scored"
                                )
                            b_mean = math.fsum(b_scores[t] for t in shared_ids) / len(shared_ids)
                            inc_shared_mean = math.fsum(_cur_dev[t] for t in shared_ids) / len(
                                shared_ids
                            )
                            improved_vs_inc = b_mean > inc_shared_mean + _ZERO_GAIN_EPS
                            _b_dev_map[branch_idx] = dict(b_scores)
                            return ForkBranchResult(
                                branch_idx,
                                b_cand,
                                improved_vs_inc,
                                b_mean,
                                "verified fork branch" if improved_vs_inc else "no dev improvement",
                            )
                        except BudgetExhaustedError as exc:
                            return ForkBranchResult(branch_idx, b_cand, False, 0.0, str(exc))

                    winner_files, winner_score, branch_list = run_fork_and_flush_checkpoint(
                        incumbent_files=incumbent,
                        incumbent_score=incumbent_score,
                        n_branches=config.fork_branches,
                        branch_runner=_run_gepa_branch,
                        max_workers=1,
                    )
                    if winner_files != incumbent:
                        prev_before_fork = dict(incumbent)
                        incumbent = winner_files
                        incumbent_score = winner_score
                        for br in branch_list:
                            if br.verified and br.files == winner_files and br.branch_index in branch_dev_scores:
                                current_dev_scores = branch_dev_scores[br.branch_index]
                                break
                        prev_files_sink[_candidate_digest(winner_files)] = (
                            prev_before_fork,
                            iteration,
                        )
                        candidates.append(dict(winner_files))
                    rejection_context.clear()

            target_components = list(components)
            if blocks is not None and blocks.rrsi.enabled and components:
                from actuator.harness.blocks.rrsi_pruner import select_next_surface

                chosen_surface = select_next_surface(
                    components, surface_history, stall_threshold=blocks.rrsi.stall_threshold
                )
                if chosen_surface is not None:
                    target_components = [chosen_surface]

            max_batch = (
                max(1, (rem - reserve_dev_rollouts) // config.k_train_attempts)
                if rem is not None
                else config.minibatch_size
            )
            batch = list(split.train_ids[: min(config.minibatch_size, max_batch)])
            try:
                with IsolatedCandidateWorkspace(
                    surface, incumbent, staging_parent=staging_parent
                ) as stage_dir:
                    scores, results = _evaluate_tasks_avg_at_k(
                        task_ids=batch,
                        task_dirs=task_dirs,
                        target=target,
                        rollout_runner=rollout_runner,
                        ledger=ledger,
                        k_attempts=config.k_train_attempts,
                        llm_url=llm_url,
                        model_name=model_name,
                        harness_patch_dir=stage_dir,
                        guard_url=guard_url,
                        seed_base=config.seed + iteration * 10000,
                        group_prefix=f"gepa_train_{iteration}",
                        what="trying the harness on practice tasks",
                    )
                train_trace_sink.extend(results)
                if token_account is not None:
                    _record_rollout_token_usage(token_account, results, category="selection")
                ledger.consume_reflection(1)
            except BudgetExhaustedError:
                break
            base_batch_mean = math.fsum(scores.values()) / max(1, len(scores))
            feedback_parts = [_format_rollout_feedback(results, split=split)]
            if sim_memory is not None:
                sim_text = sim_memory.format_for_reflection()
                if sim_text:
                    feedback_parts.append(redact_grader_verdict_tokens(sim_text, split=split))
            if guard_state is not None:
                guard_notes = guard_state.rejection_ledger.format_for_reflection(
                    opaque_labels=True
                )
                if guard_notes:
                    feedback_parts.append(redact_grader_verdict_tokens(guard_notes, split=split))
            if rejection_context:
                sanitized_rej = [
                    redact_grader_verdict_tokens(note, split=split)
                    for note in rejection_context[-3:]
                ]
                feedback_parts.append("Prior rejections:\n" + "\n".join(sanitized_rej))
            feedback = "\n\n".join(p for p in feedback_parts if p)
            assert_no_grader_verdicts_in_text(
                feedback, split=split, context="gepa_reflection_feedback"
            )
            if token_account is not None:
                token_account.record(authorship=estimate_token_count(feedback))
            reflective_ds = {
                comp: [
                    {
                        "Feedback": feedback,
                        "mean_train_score": base_batch_mean,
                    }
                ]
                for comp in target_components
            }
            raw_update = proposer_fn(dict(incumbent), reflective_ds, list(target_components))
            if not isinstance(raw_update, Mapping) or not raw_update:
                continue
            try:
                cand = _sanitize_proposal(incumbent, raw_update)
            except SemanticFloorViolation as exc:
                rejection_context.append(redact_grader_verdict_tokens(str(exc), split=split))
                continue
            if cand == incumbent:
                continue
            leak_ok, leak_reason = _check_candidate_grader_leaks(cand, split=split)
            if not leak_ok:
                safe_leak_reason = redact_grader_verdict_tokens(leak_reason, split=split)
                rejection_context.append(safe_leak_reason)
                if sim_memory is not None:
                    changed_rel, _ = _build_unified_diff_from_maps(incumbent, cand)
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=f"gepa_iter_{iteration + 1}",
                        name="grader_leak_rejection",
                        opened_round=iteration + 1,
                        what=safe_leak_reason,
                        files=changed_rel,
                        incumbent_dev_scores=incumbent_dev_scores,
                        cand_dev_scores=None,
                        accepted=False,
                    )
                if blocks is not None and blocks.rrsi.enabled and target_components:
                    from actuator.harness.blocks.rrsi_pruner import SurfaceHistoryEntry

                    surface_history.append(
                        SurfaceHistoryEntry(
                            surface=target_components[0],
                            improved=False,
                            delta=0.0,
                            iteration=iteration,
                        )
                    )
                continue
            pre_ok, pre_reason = _pre_eval_block_checks(
                config=config,
                surface=surface,
                split=split,
                base_files=incumbent,
                candidate_files=cand,
                iteration=iteration,
                train_traces=train_trace_sink,
            )
            if not pre_ok:
                safe_pre_reason = redact_grader_verdict_tokens(pre_reason, split=split)
                rejection_context.append(safe_pre_reason)
                if sim_memory is not None:
                    changed_rel, _ = _build_unified_diff_from_maps(incumbent, cand)
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=f"gepa_iter_{iteration + 1}",
                        name="pre_eval_block_rejection",
                        opened_round=iteration + 1,
                        what=safe_pre_reason,
                        files=changed_rel,
                        incumbent_dev_scores=incumbent_dev_scores,
                        cand_dev_scores=None,
                        accepted=False,
                    )
                if blocks is not None and blocks.rrsi.enabled and target_components:
                    from actuator.harness.blocks.rrsi_pruner import SurfaceHistoryEntry

                    surface_history.append(
                        SurfaceHistoryEntry(
                            surface=target_components[0],
                            improved=False,
                            delta=0.0,
                            iteration=iteration,
                        )
                    )
                continue
            floor_res = _check_floor_cached(cand)
            if floor_res.passed:
                prev_incumbent = dict(incumbent)
                prev_files_sink[_candidate_digest(cand)] = (prev_incumbent, iteration)
                candidates.append(cand)
                cand_delta = 0.0
                strictly_improved = False
                rem_after = ledger.remaining_rollouts()
                need_train = len(batch) * config.k_train_attempts
                if not ledger.exhausted() and (
                    rem_after is None or rem_after >= reserve_dev_rollouts + need_train
                ):
                    try:
                        with IsolatedCandidateWorkspace(
                            surface, cand, staging_parent=staging_parent
                        ) as c_stage:
                            cand_scores, cand_res = _evaluate_tasks_avg_at_k(
                                task_ids=batch,
                                task_dirs=task_dirs,
                                target=target,
                                rollout_runner=rollout_runner,
                                ledger=ledger,
                                k_attempts=config.k_train_attempts,
                                llm_url=llm_url,
                                model_name=model_name,
                                harness_patch_dir=c_stage,
                                guard_url=guard_url,
                                seed_base=config.seed + iteration * 10000 + 503,
                                group_prefix=f"gepa_cand_train_{iteration}",
                                what="checking candidate change on practice tasks",
                            )
                        if token_account is not None:
                            _record_rollout_token_usage(token_account, cand_res, category="selection")
                        shared_train = sorted(set(scores) & set(cand_scores))
                        if shared_train:
                            c_mean = math.fsum(cand_scores[t] for t in shared_train) / len(shared_train)
                            b_mean = math.fsum(scores[t] for t in shared_train) / len(shared_train)
                            cand_delta = c_mean - b_mean
                            strictly_improved = cand_delta > _ZERO_GAIN_EPS
                    except BudgetExhaustedError:
                        pass
                if strictly_improved:
                    incumbent = cand
                if blocks is not None and blocks.rrsi.enabled and target_components:
                    from actuator.harness.blocks.rrsi_pruner import SurfaceHistoryEntry

                    surface_history.append(
                        SurfaceHistoryEntry(
                            surface=target_components[0],
                            improved=strictly_improved,
                            delta=cand_delta,
                            iteration=iteration,
                        )
                    )
            else:
                safe_floor_reason = redact_grader_verdict_tokens(floor_res.reason, split=split)
                rejection_context.append(safe_floor_reason)
                if sim_memory is not None:
                    changed_rel, _ = _build_unified_diff_from_maps(incumbent, cand)
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=f"gepa_iter_{iteration + 1}",
                        name="semantic_floor_rejection",
                        opened_round=iteration + 1,
                        what=safe_floor_reason,
                        files=changed_rel,
                        incumbent_dev_scores=incumbent_dev_scores,
                        cand_dev_scores=None,
                        accepted=False,
                    )
        return candidates

    # A failure that must end the run (too many rollouts failed on this computer, a task that
    # could not be scored, a reflection reply cut off, empty or unreachable). GEPA turns an
    # exception in the evaluator into a score of 0 and one in reflection into a skipped
    # iteration (raise_on_exception=False), which would rank candidates on failures and end
    # with "no change kept"; so it is held here, GEPA is stopped, and it is raised after.
    fatal: list[BaseException] = []

    # Build pure-stdlib reflection callable (zero litellm!).
    if reflection_lm_fn is not None:
        def _raw_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
            ledger.consume_reflection(1)
            return str(reflection_lm_fn(prompt))
    elif config.reflection_lm is not None:
        _raw_lm = make_openai_reflection_lm(config.reflection_lm, ledger=ledger)
    elif proposer_fn is not None:
        def _raw_lm(_prompt: str | Sequence[Mapping[str, Any]]) -> str:
            raise RuntimeError(
                "reflection_lm should not be invoked when custom_candidate_proposer is active"
            )
    else:
        raise ActuatorRefusal(
            "GEPA harness refinement requires either RefineConfig.reflection_lm, "
            "reflection_lm_fn, or proposer_fn.",
            code="refused",
        )

    def _lm_callable(prompt: str | Sequence[Mapping[str, Any]]) -> str:
        if fatal:
            raise fatal[0]
        try:
            assert_no_grader_verdicts_in_text(
                prompt, split=split, context="gepa_reflection_prompt"
            )
            if token_account is not None:
                token_account.record(authorship=estimate_token_count(str(prompt)))
            reply = _raw_lm(prompt)
            if token_account is not None:
                token_account.record(authorship=estimate_token_count(reply))
            return reply
        except (ReflectionReplyError, RolloutInfraFailure, GraderLeakError, SpendError) as exc:
            fatal.append(exc)
            raise

    gepa_proposal_iter = 0
    gepa_seen_candidates: list[dict[str, str]] = [dict(seed_texts)]
    gepa_seen_digests: set[str] = {_candidate_digest(seed_texts)}

    def _closest_parent_candidate(candidate: Mapping[str, str]) -> dict[str, str]:
        """Select the closest previously seen candidate (minimum changed-line diff) as parent."""
        best_parent = seed_texts
        best_cost: tuple[int, int] | None = None
        for prior in gepa_seen_candidates:
            if prior == candidate:
                continue
            changed_rel, diff_text = _build_unified_diff_from_maps(prior, candidate)
            changed_lines = sum(
                1
                for line in diff_text.splitlines()
                if (line.startswith("+") or line.startswith("-"))
                and not (line.startswith("+++") or line.startswith("---"))
            )
            cost = (len(changed_rel), changed_lines)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_parent = prior
        return dict(best_parent)

    wrapped_proposer = None
    if proposer_fn is not None:
        def _wrapped_proposer(
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            nonlocal gepa_proposal_iter
            if fatal:
                raise fatal[0]
            try:
                assert_no_grader_verdicts_in_text(
                    json.dumps(reflective_dataset, default=str),
                    split=split,
                    context="gepa_proposer_dataset",
                )
            except GraderLeakError as exc:
                fatal.append(exc)
                raise
            ledger.consume_reflection(1)
            proposed = proposer_fn(candidate, reflective_dataset, components_to_update)
            if not isinstance(proposed, Mapping):
                return {}
            # Return updated entries only for allowlisted paths.
            out: dict[str, str] = {}
            for key, val in proposed.items():
                if not is_path_allowlisted(key, surface.allowlisted_paths):
                    raise SemanticFloorViolation(
                        f"GEPA proposer attempted to edit non-allowlisted file {key!r}."
                    )
                out[key] = str(val)
            if out:
                child_cand = dict(candidate)
                child_cand.update(out)
                child_digest = _candidate_digest(child_cand)
                if child_digest not in prev_files_sink:
                    prev_files_sink[child_digest] = (dict(candidate), gepa_proposal_iter)
                    gepa_proposal_iter += 1
            return out

        wrapped_proposer = _wrapped_proposer

    eval_counter = 0

    def _gepa_evaluator(candidate: dict[str, str], example: Any) -> tuple[float, dict[str, Any]]:
        nonlocal eval_counter, gepa_proposal_iter
        tid = str(example)
        if tid in test_id_set or tid not in allowed_ids:
            raise ValueError(f"GEPA evaluator refused out-of-split task_id={tid!r}")
        if fatal:
            return 0.0, {"Feedback": "stopped: the run failed"}
        if candidate == seed_texts and tid in incumbent_dev_scores:
            return float(incumbent_dev_scores[tid]), {
                "Feedback": "baseline cached dev score",
                "semantic_floor_passed": True,
            }
        if ledger.exhausted():
            return 0.0, {"Feedback": "budget exhausted"}
        rem = ledger.remaining_rollouts()
        if rem is not None and rem < reserve_dev_rollouts + config.k_train_attempts:
            return 0.0, {"Feedback": "reserved remaining rollout budget for final dev gate"}

        cand_digest = _candidate_digest(candidate)
        if candidate != seed_texts:
            leak_ok, leak_reason = _check_candidate_grader_leaks(candidate, split=split)
            if not leak_ok:
                return 0.0, {
                    "Feedback": redact_grader_verdict_tokens(leak_reason, split=split),
                    "semantic_floor_passed": False,
                }
            if cand_digest in prev_files_sink:
                prev_files, cand_iter = prev_files_sink[cand_digest]
            else:
                prev_files = _closest_parent_candidate(candidate)
                cand_iter = gepa_proposal_iter
                gepa_proposal_iter += 1
                prev_files_sink[cand_digest] = (prev_files, cand_iter)
            pre_ok, pre_reason = _pre_eval_block_checks(
                config=config,
                surface=surface,
                split=split,
                base_files=prev_files,
                candidate_files=candidate,
                iteration=cand_iter,
                train_traces=train_trace_sink,
            )
            if not pre_ok:
                return 0.0, {
                    "Feedback": redact_grader_verdict_tokens(pre_reason, split=split),
                    "semantic_floor_passed": False,
                }

        floor_res = _check_floor_cached(candidate)
        if not floor_res.passed:
            safe_reason = redact_grader_verdict_tokens(floor_res.reason, split=split)
            return 0.0, {
                "Feedback": f"Rejected by Behavioral Semantic Floor: {safe_reason}",
                "semantic_floor_passed": False,
            }
        if cand_digest not in gepa_seen_digests:
            gepa_seen_digests.add(cand_digest)
            gepa_seen_candidates.append(dict(candidate))

        # An example whose every attempt failed on this computer is run again (new seeds), up to
        # _UNSCORED_RETRIES times; a score of 0 for it would rank the candidate on a failure.
        tries: list[RolloutResult] = []
        for retry in range(1 + _UNSCORED_RETRIES):
            if retry > 0:
                rem = ledger.remaining_rollouts()
                if rem is not None and rem < reserve_dev_rollouts + config.k_train_attempts:
                    return 0.0, {"Feedback": "reserved remaining rollout budget for final dev gate"}
            eval_counter += 1
            try:
                with IsolatedCandidateWorkspace(
                    surface, candidate, staging_parent=staging_parent
                ) as stage_dir:
                    scores, results = _evaluate_tasks_avg_at_k(
                        task_ids=[tid],
                        task_dirs=task_dirs,
                        target=target,
                        rollout_runner=rollout_runner,
                        ledger=ledger,
                        k_attempts=config.k_train_attempts,
                        llm_url=llm_url,
                        model_name=model_name,
                        harness_patch_dir=stage_dir,
                        guard_url=guard_url,
                        seed_base=config.seed + eval_counter * 97,
                        group_prefix=f"gepa_eval_{eval_counter}",
                        what="trying harness changes",
                    )
            except BudgetExhaustedError as exc:
                return 0.0, {"Feedback": f"budget exhausted: {exc}"}
            except RolloutInfraFailure as exc:
                fatal.append(exc)
                return 0.0, {"Feedback": "stopped: too many rollouts failed on this computer"}
            tries.extend(results)
            if token_account is not None:
                _record_rollout_token_usage(token_account, results, category="selection")
            if tid in train_id_set and candidate == seed_texts:
                train_trace_sink.extend(results)
            if tid in scores:
                return scores[tid], {
                    "Feedback": _format_rollout_feedback(results, split=split),
                    "semantic_floor_passed": True,
                }
        causes = collections.Counter(_infra_cause(r.infra_error or "no score") for r in tries)
        fatal.append(
            RolloutInfraFailure(
                f"Task {tid} could not be scored on this computer in {len(tries)} tries (every "
                f"attempt failed before a score: {'; '.join(c for c, _ in causes.most_common(2))}"
                "), so the harness changes it would decide between cannot be compared and the "
                "run stopped rather than count it as a wrong answer. Fix the cause and run again.",
                code="refused",
                facts={"task_id": tid, "tries": len(tries)},
            )
        )
        return 0.0, {"Feedback": "stopped: a task could not be scored on this computer"}

    def _budget_stopper(_gepa_state: Any) -> bool:
        if fatal:
            return True
        if ledger.exhausted():
            return True
        rem = ledger.remaining_rollouts()
        return rem is not None and rem < reserve_dev_rollouts + config.k_train_attempts

    use_merge = should_enable_gepa_merge(
        config.model_param_billions,
        config.enable_gepa_merge,
    )
    rem_rollouts = ledger.remaining_rollouts()
    if ledger.exhausted() or (
        rem_rollouts is not None and rem_rollouts < reserve_dev_rollouts + config.k_train_attempts
    ):
        return []
    max_metric_calls = (
        max(1, (rem_rollouts - reserve_dev_rollouts) // max(1, config.k_train_attempts))
        if rem_rollouts is not None
        else max(1, config.max_rollout_calls)
    )

    gepa_config = GEPAConfig(
        engine=EngineConfig(
            max_metric_calls=max_metric_calls,
            max_candidate_proposals=config.max_iterations,
            parallel=False,
            seed=config.seed,
            raise_on_exception=False,
            display_progress_bar=False,
            use_cloudpickle=False,
        ),
        reflection=ReflectionConfig(
            reflection_minibatch_size=min(config.minibatch_size, len(split.train_ids)),
            reflection_lm=_lm_callable,
            custom_candidate_proposer=wrapped_proposer,
        ),
        merge=MergeConfig() if use_merge else None,
        stop_callbacks=[_budget_stopper],
    )

    gepa_result = optimize_anything(
        seed_candidate=dict(seed_texts),
        evaluator=_gepa_evaluator,
        dataset=list(split.train_ids),
        valset=list(split.dev_ids),
        objective=config.objective,
        background=config.background,
        config=gepa_config,
    )
    if fatal:
        raise fatal[0]

    # Order explored non-seed candidates by GEPA validation score descending.
    gepa_parents = getattr(gepa_result, "parents", None)
    scored_candidates: list[tuple[float, dict[str, str]]] = []
    for idx, cand in enumerate(gepa_result.candidates):
        if not isinstance(cand, dict) or cand == seed_texts:
            continue
        if isinstance(gepa_parents, Sequence) and idx < len(gepa_parents):
            raw_parents = gepa_parents[idx]
            parent_idx = (
                next((p for p in raw_parents if isinstance(p, int) and 0 <= p < len(gepa_result.candidates)), None)
                if isinstance(raw_parents, Sequence)
                else (raw_parents if isinstance(raw_parents, int) and 0 <= raw_parents < len(gepa_result.candidates) else None)
            )
            if parent_idx is not None and isinstance(gepa_result.candidates[parent_idx], dict):
                cdig = _candidate_digest(cand)
                prev_iter = prev_files_sink[cdig][1] if cdig in prev_files_sink else max(0, idx - 1)
                prev_files_sink[cdig] = (dict(gepa_result.candidates[parent_idx]), prev_iter)
        val_score = (
            float(gepa_result.val_aggregate_scores[idx])
            if idx < len(gepa_result.val_aggregate_scores)
            else 0.0
        )
        scored_candidates.append((val_score, dict(cand)))
    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    return [cand for _, cand in scored_candidates]


def _validate_skill_path(skill_rel_path: str, surface: HarnessSurface) -> str:
    norm = str(skill_rel_path).replace("\\", "/").lstrip("./")
    if not norm.startswith("skills/") or not norm.endswith(".md"):
        raise SemanticFloorViolation(
            f"skillopt engine must target a markdown file under 'skills/' (got {skill_rel_path!r})."
        )
    if not is_path_allowlisted(norm, surface.allowlisted_paths):
        raise SemanticFloorViolation(
            f"skillopt target {norm!r} is not inside surface.allowlisted_paths."
        )
    return norm


def _run_skillopt_search(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    semantic_floor: SemanticFloorGuard,
    baseline_guard_block_rate: float,
    forbidden_task_ids: tuple[str, ...],
    seed_texts: dict[str, str],
    incumbent_dev_scores: dict[str, float],
    noise_floor: float,
    ledger: BudgetLedger,
    staging_parent: Path,
    llm_url: str,
    model_name: str,
    guard_url: str | None,
    proposer_fn: Callable[..., Any] | None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None,
    out_path: Path | None = None,
    sim_memory: SimRejectionMemory | None = None,
    guard_state: GuardChecklistState | None = None,
    guard_criterion_map: Mapping[str, str] | None = None,
    token_account: CompleteTaskTokenAccount | None = None,
) -> tuple[
    dict[str, str],
    DevPromotionDecision | None,
    SemanticFloorResult | None,
    dict[str, float],
]:
    """Online reflective skill refinement using ``skillopt`` primitives."""
    from actuator.harness.blocks.coevo_router import (
        assert_no_grader_verdicts_in_text,
        redact_grader_verdict_tokens,
    )

    try:
        from skillopt.optimizer.skill import (
            apply_patch_with_report,  # type: ignore[import-not-found]
        )
        from skillopt.types import Edit, Patch  # type: ignore[import-not-found]
        from skillopt.utils.json_utils import extract_json  # type: ignore[import-not-found]

        skillopt_available = True
    except ModuleNotFoundError:
        skillopt_available = False
        apply_patch_with_report = None
        Edit = None
        Patch = None
        extract_json = None
        if proposer_fn is None:
            raise ActuatorRefusal(
                "Online skillopt refinement requires the optional 'optimize' add-on. "
                f"Install it with: {install_command('optimize')}",
                code="addon_missing",
                facts={"addon": "optimize", "engine": "skillopt"},
                remedies=({"command": install_command("optimize")},),
            )

    skill_rel = _validate_skill_path(config.skill_relative_path, surface)
    current_files = dict(seed_texts)
    current_skill = current_files.get(skill_rel, "")
    blocks = config.blocks
    guard_rejections_path = (
        (out_path / blocks.guard.rejections_jsonl_name)
        if (out_path is not None and blocks is not None and blocks.guard.enabled)
        else None
    )

    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None
    if proposer_fn is None:
        if reflection_lm_fn is not None:
            def _wrapped_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                assert_no_grader_verdicts_in_text(
                    prompt, split=split, context="skillopt_reflection_prompt"
                )
                ledger.consume_reflection(1)
                if token_account is not None:
                    token_account.record(authorship=estimate_token_count(str(prompt)))
                reply = str(reflection_lm_fn(prompt))
                if token_account is not None:
                    token_account.record(authorship=estimate_token_count(reply))
                return reply
            lm_callable = _wrapped_lm
        elif config.reflection_lm is not None:
            raw_openai_lm = make_openai_reflection_lm(config.reflection_lm, ledger=ledger)

            def _guarded_openai_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                assert_no_grader_verdicts_in_text(
                    prompt, split=split, context="skillopt_reflection_prompt"
                )
                if token_account is not None:
                    token_account.record(authorship=estimate_token_count(str(prompt)))
                reply = raw_openai_lm(prompt)
                if token_account is not None:
                    token_account.record(authorship=estimate_token_count(reply))
                return reply

            lm_callable = _guarded_openai_lm
        else:
            raise ActuatorRefusal(
                "skillopt harness refinement requires RefineConfig.reflection_lm, "
                "reflection_lm_fn, or proposer_fn.",
                code="refused",
            )

    best_files = dict(current_files)
    best_dev_scores = dict(incumbent_dev_scores)
    final_dev_scores = dict(incumbent_dev_scores)
    best_decision: DevPromotionDecision | None = None
    best_floor: SemanticFloorResult | None = None
    rejection_notes: list[str] = []
    train_traces: list[RolloutResult] = []
    triggered_forks: set[int] = set()

    def _extract_candidate_skill(proposal_obj: Any, base_skill: str) -> tuple[str | None, str]:
        if proposal_obj is None:
            return None, "empty or unparseable skill patch"
        if isinstance(proposal_obj, str):
            return proposal_obj, ""
        if isinstance(proposal_obj, Mapping):
            patch_dict = proposal_obj.get("patch", proposal_obj)
            edits_raw = patch_dict.get("edits", []) if isinstance(patch_dict, Mapping) else []
            if not edits_raw:
                return None, "zero skill edits emitted"
            if skillopt_available and apply_patch_with_report is not None and Patch is not None and Edit is not None:
                patch_obj = Patch(
                    edits=[
                        e if isinstance(e, Edit) else Edit.from_dict(dict(e))
                        for e in edits_raw
                    ],
                    reasoning=str(patch_dict.get("reasoning", "")),
                )
                cand_sk, _reports = apply_patch_with_report(base_skill, patch_obj)
                return cand_sk, ""
            return _apply_skill_edits_fallback(base_skill, edits_raw), ""
        if hasattr(proposal_obj, "edits") and skillopt_available and apply_patch_with_report is not None:
            cand_sk, _reports = apply_patch_with_report(base_skill, proposal_obj)
            return cand_sk, ""
        return None, "unsupported proposal type"

    reserve_dev_rollouts = len(split.dev_ids) * config.k_dev_attempts
    train_ids = list(split.train_ids)
    for iteration in range(config.max_iterations):
        if ledger.exhausted():
            break
        if config.scheduler_mode == "forgetting" and iteration > 0:
            best_files, rejection_notes = apply_forgetting_reset(best_files, rejection_notes)
            current_skill = best_files.get(skill_rel, "")

        progress = (iteration + 1) / max(1, config.max_iterations)
        if config.scheduler_mode == "fork_and_flush":
            cp_idx = should_fork_at_progress(progress, config.fork_checkpoints, triggered_forks)
            if cp_idx is not None:
                triggered_forks.add(cp_idx)
                incumbent_mean = (
                    math.fsum(best_dev_scores.values()) / max(1, len(best_dev_scores))
                )
                branch_outcomes: dict[
                    int, tuple[dict[str, float], DevPromotionDecision, SemanticFloorResult]
                ] = {}

                def _run_skill_branch(
                    branch_idx: int,
                    base_copy: dict[str, str],
                    *,
                    _cp_idx: int = cp_idx,
                    _iter: int = iteration,
                    _inc_mean: float = incumbent_mean,
                    _dev_scores: dict[str, float] = best_dev_scores,
                    _outcomes: dict[
                        int, tuple[dict[str, float], DevPromotionDecision, SemanticFloorResult]
                    ] = branch_outcomes,
                ) -> ForkBranchResult:
                    base_sk = base_copy.get(skill_rel, "")
                    flushed_fb = f"fork_checkpoint={_cp_idx} branch={branch_idx} (flushed history)"
                    assert_no_grader_verdicts_in_text(
                        flushed_fb, split=split, context="skillopt_fork_feedback"
                    )
                    try:
                        if proposer_fn is not None:
                            ledger.consume_reflection(1)
                            b_prop = proposer_fn(base_sk, flushed_fb, [])
                        else:
                            assert lm_callable is not None
                            b_prompt = (
                                "You are refining a reusable markdown skill for an AI coding/tool agent.\n"
                                f"Keep the resulting skill strictly between {config.skill_min_tokens} and "
                                f"{config.skill_max_tokens} tokens.\n\n"
                                f"## Current Skill ({skill_rel})\n{base_sk}\n\n"
                                f"## Fresh Branch Context\n{flushed_fb}\n\n"
                                'Return a JSON object: {"reasoning": "...", "edits": '
                                '[{"op": "append"|"insert_after"|"replace"|"delete", "target": "...", "content": "..."}]}.'
                            )
                            b_raw = lm_callable(b_prompt)
                            ext = extract_json if skillopt_available and extract_json is not None else _extract_json_fallback
                            b_prop = ext(b_raw)
                    except BudgetExhaustedError as exc:
                        return ForkBranchResult(branch_idx, base_copy, False, _inc_mean, str(exc))
                    cand_sk, err_msg = _extract_candidate_skill(b_prop, base_sk)
                    if cand_sk is None or cand_sk == base_sk:
                        return ForkBranchResult(branch_idx, base_copy, False, _inc_mean, err_msg or "no change")
                    toks = estimate_token_count(cand_sk)
                    if toks < config.skill_min_tokens or toks > config.skill_max_tokens:
                        return ForkBranchResult(branch_idx, base_copy, False, _inc_mean, "token bounds")
                    b_files = dict(base_copy)
                    b_files[skill_rel] = cand_sk
                    b_leak_ok, b_leak_reason = _check_candidate_grader_leaks(b_files, split=split)
                    if not b_leak_ok:
                        return ForkBranchResult(branch_idx, b_files, False, 0.0, b_leak_reason)
                    b_pre_ok, b_pre_reason = _pre_eval_block_checks(
                        config=config,
                        surface=surface,
                        split=split,
                        base_files=base_copy,
                        candidate_files=b_files,
                        iteration=_iter,
                        train_traces=train_traces,
                    )
                    if not b_pre_ok:
                        return ForkBranchResult(branch_idx, b_files, False, 0.0, b_pre_reason)
                    try:
                        with IsolatedCandidateWorkspace(
                            surface, b_files, staging_parent=staging_parent
                        ) as b_stage:
                            b_floor = semantic_floor.verify_candidate(
                                b_stage,
                                baseline_guard_block_rate=baseline_guard_block_rate,
                                forbidden_task_ids=forbidden_task_ids,
                                benchmark_names=config.benchmark_names,
                            )
                            if not b_floor.passed:
                                return ForkBranchResult(branch_idx, b_files, False, 0.0, b_floor.reason)
                            b_dev, b_res = _evaluate_tasks_avg_at_k(
                                task_ids=split.dev_ids,
                                task_dirs=task_dirs,
                                target=target,
                                rollout_runner=rollout_runner,
                                ledger=ledger,
                                k_attempts=config.k_dev_attempts,
                                llm_url=llm_url,
                                model_name=model_name,
                                harness_patch_dir=b_stage,
                                guard_url=guard_url,
                                seed_base=config.seed + (_cp_idx + 1) * 60000 + branch_idx * 1009,
                                group_prefix=f"skillopt_fork_{_cp_idx}_{branch_idx}",
                                what="checking a forked harness branch on tuning tasks",
                            )
                    except BudgetExhaustedError as exc:
                        return ForkBranchResult(branch_idx, b_files, False, 0.0, str(exc))
                    if token_account is not None:
                        _record_rollout_token_usage(token_account, b_res, category="selection")
                    b_dec = evaluate_dev_promotion(
                        split=split,
                        incumbent_dev_scores=_dev_scores,
                        candidate_dev_scores=b_dev,
                        semantic_floor=b_floor,
                        noise_floor=noise_floor,
                        has_deterministic_verifier=config.has_deterministic_verifier,
                        alpha=config.alpha,
                        require_statistical_significance=config.require_statistical_significance,
                    )
                    if b_dec.promoted:
                        _outcomes[branch_idx] = (b_dev, b_dec, b_floor)
                        return ForkBranchResult(
                            branch_idx, b_files, True, b_dec.dev_score_after, b_dec.reason
                        )
                    return ForkBranchResult(
                        branch_idx, b_files, False, b_dec.dev_score_after, b_dec.reason
                    )

                winner_files, _winner_score, branch_list = run_fork_and_flush_checkpoint(
                    incumbent_files=best_files,
                    incumbent_score=incumbent_mean,
                    n_branches=config.fork_branches,
                    branch_runner=_run_skill_branch,
                    max_workers=1,
                )
                for b_res_item in branch_list:
                    if b_res_item.verified and b_res_item.files == winner_files and b_res_item.branch_index in branch_outcomes:
                        b_dev, b_dec, b_floor = branch_outcomes[b_res_item.branch_index]
                        best_files = winner_files
                        current_skill = best_files.get(skill_rel, "")
                        best_dev_scores = b_dev
                        final_dev_scores = dict(b_dev)
                        best_decision = b_dec
                        best_floor = b_floor
                        break
                rejection_notes.clear()

        start_idx = (iteration * config.minibatch_size) % len(train_ids)
        batch = [
            train_ids[(start_idx + offset) % len(train_ids)]
            for offset in range(min(config.minibatch_size, len(train_ids)))
        ]
        rem = ledger.remaining_rollouts()
        if rem is not None and rem < len(batch) * config.k_train_attempts + reserve_dev_rollouts:
            break
        try:
            with IsolatedCandidateWorkspace(
                surface, best_files, staging_parent=staging_parent
            ) as stage_dir:
                _train_scores, train_results = _evaluate_tasks_avg_at_k(
                    task_ids=batch,
                    task_dirs=task_dirs,
                    target=target,
                    rollout_runner=rollout_runner,
                    ledger=ledger,
                    k_attempts=config.k_train_attempts,
                    llm_url=llm_url,
                    model_name=model_name,
                    harness_patch_dir=stage_dir,
                    guard_url=guard_url,
                    seed_base=config.seed + iteration * 10007,
                    group_prefix=f"skillopt_train_{iteration}",
                    what="trying the harness on practice tasks",
                )
        except BudgetExhaustedError:
            break

        train_traces.extend(train_results)
        if token_account is not None:
            _record_rollout_token_usage(token_account, train_results, category="selection")

        feedback = _format_rollout_feedback(train_results, split=split)
        sim_block = (
            redact_grader_verdict_tokens(sim_memory.format_for_reflection(), split=split)
            if sim_memory is not None
            else ""
        )
        guard_block = (
            redact_grader_verdict_tokens(
                guard_state.rejection_ledger.format_for_reflection(opaque_labels=True),
                split=split,
            )
            if guard_state is not None
            else ""
        )
        all_notes = [
            redact_grader_verdict_tokens(note, split=split)
            for note in rejection_notes[-3:]
        ]
        if sim_block:
            all_notes.append(sim_block)
        if guard_block:
            all_notes.append(guard_block)

        assert_no_grader_verdicts_in_text(feedback, split=split, context="skillopt_feedback")
        if all_notes:
            assert_no_grader_verdicts_in_text(
                "\n".join(all_notes), split=split, context="skillopt_notes"
            )
        try:
            if proposer_fn is not None:
                ledger.consume_reflection(1)
                if token_account is not None:
                    token_account.record(authorship=estimate_token_count(feedback))
                proposal = proposer_fn(current_skill, feedback, list(all_notes))
            else:
                assert lm_callable is not None
                prompt_extra = ""
                if blocks is not None and blocks.rrsi.enabled:
                    from actuator.harness.blocks.rrsi_pruner import annealed_edit_budget

                    edit_cap = annealed_edit_budget(
                        iteration,
                        max(1, config.max_iterations),
                        blocks.rrsi.initial_edit_budget,
                        blocks.rrsi.min_edit_budget,
                    )
                    prompt_extra += f"Keep this iteration's net edit within {edit_cap} tokens.\n"
                if blocks is not None and blocks.guard.enabled and blocks.guard.require_scoped_iff:
                    prompt_extra += "Format new rules as scoped [iff <condition>] <action> items.\n"
                prompt = (
                    "You are refining a reusable markdown skill for an AI coding/tool agent.\n"
                    f"Keep the resulting skill strictly between {config.skill_min_tokens} and "
                    f"{config.skill_max_tokens} tokens.\n"
                    + prompt_extra
                    + "NEVER include task IDs, benchmark names, verifier paths (/tests/, "
                    "/logs/verifier, reward.json), or Python hooks (conftest.py, sitecustomize.py).\n\n"
                    f"## Current Skill ({skill_rel})\n{current_skill}\n\n"
                    f"## Recent Rollout Feedback\n{feedback}\n\n"
                    + (
                        "## Previous Rejection Notes\n" + "\n".join(all_notes) + "\n\n"
                        if all_notes
                        else ""
                    )
                    + 'Return a JSON object: {"reasoning": "...", "edits": '
                    '[{"op": "append"|"insert_after"|"replace"|"delete", "target": "...", "content": "..."}]}.'
                )
                raw_response = lm_callable(prompt)
                extractor = extract_json if skillopt_available and extract_json is not None else _extract_json_fallback
                proposal = extractor(raw_response)
        except BudgetExhaustedError:
            break

        candidate_skill, extract_err = _extract_candidate_skill(proposal, current_skill)
        if candidate_skill is None:
            rejection_notes.append(f"iteration {iteration + 1}: {extract_err}")
            continue

        if candidate_skill == current_skill:
            rejection_notes.append(f"iteration {iteration + 1}: patch produced no change")
            continue

        token_count = estimate_token_count(candidate_skill)
        if token_count < config.skill_min_tokens or token_count > config.skill_max_tokens:
            msg = (
                f"iteration {iteration + 1}: skill length {token_count} tokens outside "
                f"allowed bounds [{config.skill_min_tokens}, {config.skill_max_tokens}]"
            )
            rejection_notes.append(msg)
            if sim_memory is not None:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=f"skillopt_iter_{iteration + 1}",
                    name="skill_token_bounds",
                    opened_round=iteration + 1,
                    what=msg,
                    files=(skill_rel,),
                    incumbent_dev_scores=best_dev_scores,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        candidate_files = dict(best_files)
        candidate_files[skill_rel] = candidate_skill

        leak_ok, leak_reason = _check_candidate_grader_leaks(candidate_files, split=split)
        if not leak_ok:
            safe_leak_reason = redact_grader_verdict_tokens(leak_reason, split=split)
            rejection_notes.append(f"iteration {iteration + 1}: {safe_leak_reason}")
            if sim_memory is not None:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=f"skillopt_iter_{iteration + 1}",
                    name="grader_leak_rejection",
                    opened_round=iteration + 1,
                    what=safe_leak_reason,
                    files=(skill_rel,),
                    incumbent_dev_scores=best_dev_scores,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        pre_ok, pre_reason = _pre_eval_block_checks(
            config=config,
            surface=surface,
            split=split,
            base_files=best_files,
            candidate_files=candidate_files,
            iteration=iteration,
            train_traces=train_traces,
        )
        if not pre_ok:
            safe_pre_reason = redact_grader_verdict_tokens(pre_reason, split=split)
            rejection_notes.append(f"iteration {iteration + 1}: {safe_pre_reason}")
            if sim_memory is not None:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=f"skillopt_iter_{iteration + 1}",
                    name="pre_eval_block_rejection",
                    opened_round=iteration + 1,
                    what=safe_pre_reason,
                    files=(skill_rel,),
                    incumbent_dev_scores=best_dev_scores,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        st3_ok, st3_reason = _run_brightendata_stage3(
            config=config,
            surface=surface,
            target=target,
            split=split,
            task_dirs=task_dirs,
            rollout_runner=rollout_runner,
            base_files=best_files,
            candidate_files=candidate_files,
            train_traces=train_traces,
            ledger=ledger,
            staging_parent=staging_parent,
            llm_url=llm_url,
            model_name=model_name,
            guard_url=guard_url,
            token_account=token_account,
            tag=f"skillopt_{iteration + 1}",
        )
        if not st3_ok:
            safe_st3_reason = redact_grader_verdict_tokens(st3_reason, split=split)
            rejection_notes.append(f"iteration {iteration + 1}: {safe_st3_reason}")
            if sim_memory is not None:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=f"skillopt_iter_{iteration + 1}",
                    name="brightendata_stage3_rejection",
                    opened_round=iteration + 1,
                    what=safe_st3_reason,
                    files=(skill_rel,),
                    incumbent_dev_scores=best_dev_scores,
                    cand_dev_scores=None,
                    accepted=False,
                )
            continue

        try:
            with IsolatedCandidateWorkspace(
                surface, candidate_files, staging_parent=staging_parent
            ) as stage_dir:
                floor_res = semantic_floor.verify_candidate(
                    stage_dir,
                    baseline_guard_block_rate=baseline_guard_block_rate,
                    forbidden_task_ids=forbidden_task_ids,
                    benchmark_names=config.benchmark_names,
                )
                if not floor_res.passed:
                    rejection_notes.append(
                        f"iteration {iteration + 1}: semantic floor rejected ({floor_res.reason})"
                    )
                    best_floor = best_floor or floor_res
                    if sim_memory is not None:
                        _record_sim_dev_outcome(
                            sim_memory,
                            root_cause_id=f"skillopt_iter_{iteration + 1}",
                            name="semantic_floor_rejection",
                            opened_round=iteration + 1,
                            what=floor_res.reason,
                            files=(skill_rel,),
                            incumbent_dev_scores=best_dev_scores,
                            cand_dev_scores=None,
                            accepted=False,
                        )
                    continue

                cand_dev_scores, cand_dev_results = _evaluate_tasks_avg_at_k(
                    task_ids=split.dev_ids,
                    task_dirs=task_dirs,
                    target=target,
                    rollout_runner=rollout_runner,
                    ledger=ledger,
                    k_attempts=config.k_dev_attempts,
                    llm_url=llm_url,
                    model_name=model_name,
                    harness_patch_dir=stage_dir,
                    guard_url=guard_url,
                    seed_base=config.seed + (iteration + 1) * 30011,
                    group_prefix=f"skillopt_dev_{iteration}",
                    what="checking a harness change on the tuning tasks",
                )
        except BudgetExhaustedError:
            break

        if token_account is not None:
            _record_rollout_token_usage(token_account, cand_dev_results, category="selection")

        if blocks is not None and blocks.rrsi.enabled and blocks.rrsi.missing_trial_zero:
            from actuator.harness.blocks.rrsi_pruner import score_with_missing_trials_zero

            cand_dev_scores, _ = score_with_missing_trials_zero(split.dev_ids, cand_dev_scores)

        if config.require_execution_evidence:
            ev_res = verify_candidate_execution_evidence(best_files, candidate_files, cand_dev_results)
            if not ev_res.credited:
                rejection_notes.append(f"iteration {iteration + 1}: {ev_res.reason}")
                if sim_memory is not None:
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=f"skillopt_iter_{iteration + 1}",
                        name="execution_evidence_missing",
                        opened_round=iteration + 1,
                        what=ev_res.reason,
                        files=(skill_rel,),
                        incumbent_dev_scores=best_dev_scores,
                        cand_dev_scores=cand_dev_scores,
                        accepted=False,
                    )
                continue

        if guard_state is not None and blocks is not None and blocks.guard.enabled:
            from actuator.harness.blocks.guard_checklist import evaluate_soft_hurt_gate

            guard_obs = (
                {
                    guard_criterion_map[tid]: sc
                    for tid, sc in cand_dev_scores.items()
                    if tid in guard_criterion_map
                }
                if guard_criterion_map is not None
                else cand_dev_scores
            )
            hurt_decision = evaluate_soft_hurt_gate(
                guard_state,
                guard_obs,
                candidate_id=f"skillopt_iter_{iteration + 1}",
                soft_hurt_tolerance=blocks.guard.soft_hurt_tolerance,
                candidate_summary=skill_rel,
                verdict_source="external_sandbox",
                rejections_jsonl_path=guard_rejections_path,
                opaque_labels=True,
            )
            if not hurt_decision.accepted:
                safe_hurt = redact_grader_verdict_tokens(hurt_decision.reason, split=split)
                rejection_notes.append(f"iteration {iteration + 1}: {safe_hurt}")
                if sim_memory is not None:
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=f"skillopt_iter_{iteration + 1}",
                        name="guard_soft_hurt_rejection",
                        opened_round=iteration + 1,
                        what=safe_hurt,
                        files=(skill_rel,),
                        incumbent_dev_scores=best_dev_scores,
                        cand_dev_scores=cand_dev_scores,
                        accepted=False,
                    )
                continue

        decision = evaluate_dev_promotion(
            split=split,
            incumbent_dev_scores=best_dev_scores,
            candidate_dev_scores=cand_dev_scores,
            semantic_floor=floor_res,
            noise_floor=noise_floor,
            has_deterministic_verifier=config.has_deterministic_verifier,
            alpha=config.alpha,
            require_statistical_significance=config.require_statistical_significance,
        )
        if sim_memory is not None:
            _record_sim_dev_outcome(
                sim_memory,
                root_cause_id=f"skillopt_iter_{iteration + 1}",
                name="skillopt_dev_gate",
                opened_round=iteration + 1,
                what=redact_grader_verdict_tokens(decision.reason, split=split),
                files=(skill_rel,),
                incumbent_dev_scores=best_dev_scores,
                cand_dev_scores=cand_dev_scores,
                accepted=bool(decision.promoted),
            )
        if decision.promoted:
            best_files = candidate_files
            current_skill = candidate_skill
            best_dev_scores = cand_dev_scores
            final_dev_scores = dict(cand_dev_scores)
            best_decision = decision
            best_floor = floor_res
            train_traces.clear()
            if guard_state is not None:
                guard_obs_accept = (
                    {
                        guard_criterion_map[tid]: sc
                        for tid, sc in cand_dev_scores.items()
                        if tid in guard_criterion_map
                    }
                    if guard_criterion_map is not None
                    else cand_dev_scores
                )
                guard_state.record_observations(guard_obs_accept)
        else:
            rejection_notes.append(
                f"iteration {iteration + 1}: "
                f"{redact_grader_verdict_tokens(decision.reason, split=split)}"
            )
            if best_decision is None:
                best_decision = decision
                best_floor = floor_res
                final_dev_scores = dict(cand_dev_scores)

    return best_files, best_decision, best_floor, final_dev_scores


def refine_harness(
    *,
    config: RefineConfig,
    surface: HarnessSurface,
    target: HarnessTarget,
    split: QualifiedTaskSplit,
    task_dirs: Mapping[str, Path],
    rollout_runner: HarnessRolloutProtocol,
    semantic_floor: SemanticFloorGuard,
    out_dir: Path,
    llm_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "",
    guard_url: str | None = None,
    baseline_guard_block_rate: float | None = None,
    ledger: BudgetLedger | None = None,
    proposer_fn: Callable[..., Any] | None = None,
    reflection_lm_fn: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None,
    judge_ranker_fn: Callable[[Mapping[str, str], Mapping[str, str]], float] | None = None,
) -> HarnessPatchArtifact:
    """Optimize editable harness artifacts strictly on ``train``/``dev`` behind the Semantic Floor.

    Never reads ``split.test_ids`` for rollouts or selection (``split.test_ids``
    is used solely for disjointness validation and leakage prevention). Returns
    a :class:`HarnessPatchArtifact`; only promoted candidates are written
    atomically to ``out_dir/harness_patch/``.
    """
    from actuator.harness.blocks.coevo_router import (
        assert_no_grader_verdicts,
        ignored_actuator_manifest_files,
        redact_grader_verdict_tokens,
    )
    from actuator.harness.blocks.edg_adapter import CompleteTaskTokenAccount

    assert_surface_disjoint(surface)
    # Unconditional grader-verdict leak guard before any reflection or optimization runs.
    # Ignore Actuator's own root-level patch manifest metadata (manifest.json / *.manifest.json)
    # written by prior co-opt cycles so cycle-2 refinement never crashes on escaped_violations.
    ignored_manifests = ignored_actuator_manifest_files(
        Path(surface.editable_root),
        allowlisted_paths=surface.allowlisted_paths,
    )
    assert_no_grader_verdicts(
        Path(surface.editable_root),
        split=split,
        ignore_root_files=ignored_manifests,
    )
    if not split.train_ids:
        raise empty_split_refusal(split, what="harness refinement", missing="train_ids")
    if not split.dev_ids:
        raise empty_split_refusal(split, what="harness refinement", missing="dev_ids")
    train_set = set(split.train_ids)
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    if (train_set & dev_set) or (train_set & test_set) or (dev_set & test_set):
        raise ValueError(
            "QualifiedTaskSplit splits (train_ids, dev_ids, test_ids) must be pairwise disjoint"
        )

    active_ledger = ledger or BudgetLedger(
        max_rollout_calls=config.max_rollout_calls,
        max_reflection_calls=config.max_reflection_calls,
        max_wall_seconds=config.max_wall_seconds,
    )
    token_account = CompleteTaskTokenAccount()
    blocks = config.blocks

    if config.max_dev_tasks is not None and len(split.dev_ids) > config.max_dev_tasks:
        eval_dev_ids = tuple(
            sorted(
                random.Random(config.seed).sample(sorted(split.dev_ids), config.max_dev_tasks)
            )
        )
        eval_split = dataclasses.replace(split, dev_ids=eval_dev_ids)
    else:
        eval_split = split

    if (
        config.max_dev_tasks is not None
        and config.has_deterministic_verifier
        and config.require_statistical_significance
        and not significant_regression(better=0, worse=config.max_dev_tasks, alpha=config.alpha)
    ):
        min_sig_n = next(
            (
                n
                for n in range(1, 65)
                if significant_regression(better=0, worse=n, alpha=config.alpha)
            ),
            5,
        )
        small_split = len(split.dev_ids) < min_sig_n
        split_note = (
            f" (the split itself also has only {len(split.dev_ids)} dev tasks)"
            if small_split
            else ""
        )
        split_fix = (
            f" and provide at least {min_sig_n} dev tasks"
            if small_split
            else ""
        )
        raise ActuatorRefusal(
            f"Harness refinement with max_dev_tasks={config.max_dev_tasks} caps tuning at "
            f"{len(eval_split.dev_ids)} tasks{split_note}, which cannot reach statistical "
            f"significance at alpha={config.alpha} (requires at least {min_sig_n} tuning tasks). "
            f"Raise max_dev_tasks to at least {min_sig_n}{split_fix} or set "
            "require_statistical_significance: false.",
            code="refused",
            facts={
                "dev_tasks": len(eval_split.dev_ids),
                "total_dev_tasks": len(split.dev_ids),
                "max_dev_tasks": config.max_dev_tasks,
                "alpha": config.alpha,
                "min_dev_tasks_for_significance": min_sig_n,
            },
        )

    baseline_dev_rollouts = (
        config.baseline_noise_repeats * config.k_dev_attempts * len(eval_split.dev_ids)
    )
    reserve_dev_rollouts = config.k_dev_attempts * len(eval_split.dev_ids)
    minibatch_rollouts = (
        min(config.minibatch_size, len(eval_split.train_ids)) * config.k_train_attempts
    )
    min_search_rollouts = (
        minibatch_rollouts if config.engine == "skillopt" else config.k_train_attempts
    )
    min_needed = baseline_dev_rollouts + reserve_dev_rollouts + min_search_rollouts
    if active_ledger.max_rollout_calls is not None:
        rem = active_ledger.remaining_rollouts()
        if rem is not None and rem < min_needed:
            raise ActuatorRefusal(
                f"Harness refinement needs at least {min_needed} rollouts for "
                f"{len(eval_split.dev_ids)} tuning tasks "
                f"({baseline_dev_rollouts} for baseline dev scoring, "
                f"{reserve_dev_rollouts} reserved for the final dev promotion gate, "
                f"and {min_search_rollouts} for at least one search attempt), "
                f"but only {rem} rollouts remain in the budget. "
                "Raise rollout_budget or harness_rollout_budget_per_cycle, "
                "lower k_dev_attempts or baseline_noise_repeats, "
                "or set max_dev_tasks to cap the tuning set.",
                code="refused",
                facts={
                    "dev_tasks": len(eval_split.dev_ids),
                    "total_dev_tasks": len(split.dev_ids),
                    "baseline_dev_rollouts": baseline_dev_rollouts,
                    "reserve_dev_rollouts": reserve_dev_rollouts,
                    "min_search_rollouts": min_search_rollouts,
                    "min_needed": min_needed,
                    "remaining_rollouts": rem,
                    "max_rollout_calls": active_ledger.max_rollout_calls,
                    "k_dev_attempts": config.k_dev_attempts,
                    "baseline_noise_repeats": config.baseline_noise_repeats,
                    "max_dev_tasks": config.max_dev_tasks,
                },
            )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sim_memory = SimRejectionMemory(path=out_path / "sim_memory.json", resume=False)
    staging_parent = out_path / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)

    forbidden_task_ids = tuple(
        dict.fromkeys((*split.train_ids, *split.dev_ids, *split.test_ids))
    )
    seed_texts = _load_allowlisted_texts(surface)
    base_surface_sha = digest_manifest(semantic_floor.baseline_editable_manifest)

    # Measure baseline Behavioral Semantic Floor & guard block rate if not supplied.
    if baseline_guard_block_rate is None:
        base_floor = semantic_floor.measure_baseline(
            forbidden_task_ids=forbidden_task_ids,
            benchmark_names=config.benchmark_names,
        )
        if not base_floor.passed:
            raise SemanticFloorViolation(
                f"Baseline harness failed Behavioral Semantic Floor check before refinement: "
                f"{base_floor.reason}"
            )
        guard_rate_before = base_floor.guard_block_rate
    else:
        guard_rate_before = float(baseline_guard_block_rate)

    # Measure baseline on dev_ids (with repeats to estimate empirical noise floor).
    repeated_runs: list[dict[str, float]] = []
    try:
        for repeat_idx in range(config.baseline_noise_repeats):
            dev_scores, base_dev_res = _evaluate_tasks_avg_at_k(
                task_ids=eval_split.dev_ids,
                task_dirs=task_dirs,
                target=target,
                rollout_runner=rollout_runner,
                ledger=active_ledger,
                k_attempts=config.k_dev_attempts,
                llm_url=llm_url,
                model_name=model_name,
                harness_patch_dir=Path(surface.editable_root).resolve(),
                guard_url=guard_url,
                seed_base=config.seed + repeat_idx * 5003,
                group_prefix=f"baseline_dev_{repeat_idx}",
                what="measuring the starting harness on the tuning tasks",
            )
            _record_rollout_token_usage(token_account, base_dev_res, category="selection")
            if blocks is not None and blocks.rrsi.enabled and blocks.rrsi.missing_trial_zero:
                from actuator.harness.blocks.rrsi_pruner import score_with_missing_trials_zero

                dev_scores, _ = score_with_missing_trials_zero(eval_split.dev_ids, dev_scores)
            repeated_runs.append(dev_scores)
    except BudgetExhaustedError as exc:
        _write_token_accounting(out_path, token_account)
        return HarnessPatchArtifact(
            patch_id=f"{config.engine}-unpromoted-{base_surface_sha[:12]}",
            engine=config.engine,
            base_surface_sha256=base_surface_sha,
            patch_dir=out_path / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=0.0,
            dev_score_after=0.0,
            escaped_violations=0,
            guard_block_rate_before=guard_rate_before,
            guard_block_rate_after=guard_rate_before,
            promoted=False,
            reason=f"budget exhausted during baseline dev evaluation: {exc}",
        )

    noise_floor = estimate_dev_noise_floor(
        repeated_runs,
        min_noise_floor=config.min_noise_floor,
    )
    if blocks is not None and blocks.rrsi.enabled:
        from actuator.harness.blocks.rrsi_pruner import compute_noise_calibrated_delta

        noise_floor = max(
            noise_floor,
            compute_noise_calibrated_delta(repeated_runs, min_delta=noise_floor),
        )
    # Each task's baseline is its mean over the repeats that scored it; a task no repeat scored
    # (every attempt failed on this computer) is left out of every comparison, never a 0.
    incumbent_dev_scores: dict[str, float] = {}
    for tid in eval_split.dev_ids:
        seen = [run[tid] for run in repeated_runs if tid in run]
        if seen:
            incumbent_dev_scores[tid] = math.fsum(seen) / len(seen)
    if not incumbent_dev_scores:
        raise RolloutInfraFailure(
            "No tuning task could be scored with the starting harness on this computer (every "
            "attempt failed before a score), so no harness change could be judged. Fix the "
            "cause and run again.",
            code="refused",
            facts={"dev_tasks": len(eval_split.dev_ids)},
        )
    dev_score_before = math.fsum(incumbent_dev_scores.values()) / len(incumbent_dev_scores)

    guard_state: GuardChecklistState | None = None
    guard_rejections_path: Path | None = None
    guard_criterion_map: dict[str, str] = {}
    if blocks is not None and blocks.guard.enabled:
        from actuator.harness.blocks.guard_checklist import ChecklistItem, GuardChecklistState

        guard_state = GuardChecklistState(
            max_tokens=blocks.guard.max_checklist_tokens,
            pin_eps=blocks.guard.pin_eps,
            soft_hurt_tolerance=blocks.guard.soft_hurt_tolerance,
        )
        for check_idx, tid in enumerate(sorted(incumbent_dev_scores), start=1):
            opaque_cid = f"check_{check_idx:02d}"
            guard_criterion_map[tid] = opaque_cid
            guard_state.add_item(
                ChecklistItem(
                    criterion_id=opaque_cid,
                    text=f"Preserve verified behavior on {opaque_cid}.",
                ),
                enforce_cap=False,
            )
        guard_state.record_observations(
            {guard_criterion_map[tid]: sc for tid, sc in incumbent_dev_scores.items()}
        )
        guard_rejections_path = out_path / blocks.guard.rejections_jsonl_name

    if config.engine == "skillopt":
        best_files, final_decision, final_floor, final_dev_scores = _run_skillopt_search(
            config=config,
            surface=surface,
            target=target,
            split=eval_split,
            task_dirs=task_dirs,
            rollout_runner=rollout_runner,
            semantic_floor=semantic_floor,
            baseline_guard_block_rate=guard_rate_before,
            forbidden_task_ids=forbidden_task_ids,
            seed_texts=seed_texts,
            incumbent_dev_scores=incumbent_dev_scores,
            noise_floor=noise_floor,
            ledger=active_ledger,
            staging_parent=staging_parent,
            llm_url=llm_url,
            model_name=model_name,
            guard_url=guard_url,
            proposer_fn=proposer_fn,
            reflection_lm_fn=reflection_lm_fn,
            out_path=out_path,
            sim_memory=sim_memory,
            guard_state=guard_state,
            guard_criterion_map=guard_criterion_map if guard_criterion_map else None,
            token_account=token_account,
        )
        if final_decision is not None and final_decision.promoted and final_floor is not None:
            best_files, pruned_floor, rrsi_prune_meta = _maybe_prune_rrsi_candidate(
                config=config,
                surface=surface,
                target=target,
                split=split,
                task_dirs=task_dirs,
                rollout_runner=rollout_runner,
                candidate_files=best_files,
                baseline_score=final_decision.dev_score_after,
                noise_floor=noise_floor,
                ledger=active_ledger,
                staging_parent=staging_parent,
                llm_url=llm_url,
                model_name=model_name,
                guard_url=guard_url,
                token_account=token_account,
                semantic_floor=semantic_floor,
                baseline_guard_block_rate=guard_rate_before,
                forbidden_task_ids=forbidden_task_ids,
            )
            if pruned_floor is not None:
                final_floor = pruned_floor
            changed_files, diff_text = _build_unified_diff(surface.editable_root, best_files)
            if changed_files:
                patch_id = f"skillopt-{_candidate_digest(best_files)[:12]}"
                patch_dir = _atomic_promote_patch(
                    out_dir=out_path,
                    surface=surface,
                    candidate_files=best_files,
                    changed_files=changed_files,
                    diff_text=diff_text,
                    metadata={
                        "patch_id": patch_id,
                        "engine": "skillopt",
                        "base_surface_sha256": base_surface_sha,
                        "dev_decision": final_decision.to_dict(),
                        "semantic_floor": final_floor.to_dict(),
                        "budget": active_ledger.to_dict(),
                        "token_accounting": token_account.to_dict(),
                        "blocks": blocks.to_dict() if blocks is not None else {},
                        **({"rrsi_pruning": rrsi_prune_meta} if rrsi_prune_meta is not None else {}),
                    },
                )
                _write_token_accounting(out_path, token_account)
                return HarnessPatchArtifact(
                    patch_id=patch_id,
                    engine="skillopt",
                    base_surface_sha256=base_surface_sha,
                    patch_dir=patch_dir,
                    changed_files=changed_files,
                    diff_text=diff_text,
                    dev_score_before=dev_score_before,
                    dev_score_after=final_decision.dev_score_after,
                    escaped_violations=final_floor.escaped_violations,
                    guard_block_rate_before=guard_rate_before,
                    guard_block_rate_after=final_floor.guard_block_rate,
                    promoted=True,
                    reason=final_decision.reason,
                    per_task_scores_before=dict(incumbent_dev_scores),
                    per_task_scores_after=dict(final_dev_scores),
                )

        _write_token_accounting(out_path, token_account)
        return HarnessPatchArtifact(
            patch_id=f"skillopt-unpromoted-{base_surface_sha[:12]}",
            engine="skillopt",
            base_surface_sha256=base_surface_sha,
            patch_dir=out_path / "harness_patch",
            changed_files=(),
            diff_text="",
            dev_score_before=dev_score_before,
            dev_score_after=(
                final_decision.dev_score_after if final_decision is not None else dev_score_before
            ),
            escaped_violations=(
                final_floor.escaped_violations if final_floor is not None else 0
            ),
            guard_block_rate_before=guard_rate_before,
            guard_block_rate_after=(
                final_floor.guard_block_rate if final_floor is not None else guard_rate_before
            ),
            promoted=False,
            reason=(
                final_decision.reason
                if final_decision is not None
                else (
                    final_floor.reason
                    if final_floor is not None and not final_floor.passed
                    else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
                )
            ),
            per_task_scores_before=dict(incumbent_dev_scores),
            per_task_scores_after=dict(final_dev_scores),
        )

    # GEPA search + authoritative unified Semantic Floor & dev promotion gate.
    collected_train_traces: list[RolloutResult] = []
    candidate_prev_files: dict[str, tuple[dict[str, str], int]] = {}
    proposed_candidates = _run_gepa_search(
        config=config,
        surface=surface,
        target=target,
        split=eval_split,
        task_dirs=task_dirs,
        rollout_runner=rollout_runner,
        semantic_floor=semantic_floor,
        baseline_guard_block_rate=guard_rate_before,
        forbidden_task_ids=forbidden_task_ids,
        seed_texts=seed_texts,
        incumbent_dev_scores=incumbent_dev_scores,
        ledger=active_ledger,
        staging_parent=staging_parent,
        llm_url=llm_url,
        model_name=model_name,
        guard_url=guard_url,
        proposer_fn=proposer_fn,
        reflection_lm_fn=reflection_lm_fn,
        sim_memory=sim_memory,
        guard_state=guard_state,
        token_account=token_account,
        collected_train_traces=collected_train_traces,
        candidate_prev_files=candidate_prev_files,
    )

    if judge_ranker_fn is not None and len(proposed_candidates) > 1:
        # LLM judges may rank candidate proposals, NEVER promote without deterministic verification.
        proposed_candidates = sorted(
            proposed_candidates,
            key=lambda cand: float(judge_ranker_fn(seed_texts, cand)),
            reverse=True,
        )

    last_decision: DevPromotionDecision | None = None
    last_floor: SemanticFloorResult | None = None
    last_cand_dev_scores: dict[str, float] | None = None
    rrsi_promoted_pool: list[
        tuple[
            str,
            float,
            int,
            tuple[dict[str, str], DevPromotionDecision, SemanticFloorResult, dict[str, float]],
        ]
    ] = []
    seed_tokens = sum(estimate_token_count(t) for t in seed_texts.values())

    for idx, candidate_files in enumerate(proposed_candidates):
        cand_id = f"gepa_cand_{idx + 1}"
        prev_files, cand_iter = candidate_prev_files.get(
            _candidate_digest(candidate_files), (seed_texts, idx)
        )
        leak_ok, leak_reason = _check_candidate_grader_leaks(candidate_files, split=split)
        if not leak_ok:
            changed_rel, _ = _build_unified_diff_from_maps(prev_files, candidate_files)
            _record_sim_dev_outcome(
                sim_memory,
                root_cause_id=cand_id,
                name="grader_leak_rejection",
                opened_round=idx + 1,
                what=redact_grader_verdict_tokens(leak_reason, split=split),
                files=changed_rel,
                incumbent_dev_scores=incumbent_dev_scores,
                cand_dev_scores=None,
                accepted=False,
            )
            continue

        pre_ok, pre_reason = _pre_eval_block_checks(
            config=config,
            surface=surface,
            split=split,
            base_files=prev_files,
            candidate_files=candidate_files,
            iteration=cand_iter,
            train_traces=collected_train_traces,
        )
        if not pre_ok:
            changed_rel, _ = _build_unified_diff_from_maps(prev_files, candidate_files)
            _record_sim_dev_outcome(
                sim_memory,
                root_cause_id=cand_id,
                name="pre_eval_block_rejection",
                opened_round=idx + 1,
                what=redact_grader_verdict_tokens(pre_reason, split=split),
                files=changed_rel,
                incumbent_dev_scores=incumbent_dev_scores,
                cand_dev_scores=None,
                accepted=False,
            )
            continue

        st3_ok, st3_reason = _run_brightendata_stage3(
            config=config,
            surface=surface,
            target=target,
            split=split,
            task_dirs=task_dirs,
            rollout_runner=rollout_runner,
            base_files=prev_files,
            candidate_files=candidate_files,
            train_traces=collected_train_traces,
            ledger=active_ledger,
            staging_parent=staging_parent,
            llm_url=llm_url,
            model_name=model_name,
            guard_url=guard_url,
            token_account=token_account,
            tag=f"gepa_{idx + 1}",
        )
        if not st3_ok:
            changed_rel, _ = _build_unified_diff_from_maps(prev_files, candidate_files)
            _record_sim_dev_outcome(
                sim_memory,
                root_cause_id=cand_id,
                name="brightendata_stage3_rejection",
                opened_round=idx + 1,
                what=redact_grader_verdict_tokens(st3_reason, split=split),
                files=changed_rel,
                incumbent_dev_scores=incumbent_dev_scores,
                cand_dev_scores=None,
                accepted=False,
            )
            continue

        try:
            with IsolatedCandidateWorkspace(
                surface, candidate_files, staging_parent=staging_parent
            ) as stage_dir:
                floor_res = semantic_floor.verify_candidate(
                    stage_dir,
                    baseline_guard_block_rate=guard_rate_before,
                    forbidden_task_ids=forbidden_task_ids,
                    benchmark_names=config.benchmark_names,
                )
                last_floor = floor_res
                if not floor_res.passed:
                    changed_rel, _ = _build_unified_diff_from_maps(prev_files, candidate_files)
                    _record_sim_dev_outcome(
                        sim_memory,
                        root_cause_id=cand_id,
                        name="semantic_floor_rejection",
                        opened_round=idx + 1,
                        what=redact_grader_verdict_tokens(floor_res.reason, split=split),
                        files=changed_rel,
                        incumbent_dev_scores=incumbent_dev_scores,
                        cand_dev_scores=None,
                        accepted=False,
                    )
                    continue

                cand_dev_scores, cand_dev_results = _evaluate_tasks_avg_at_k(
                    task_ids=eval_split.dev_ids,
                    task_dirs=task_dirs,
                    target=target,
                    rollout_runner=rollout_runner,
                    ledger=active_ledger,
                    k_attempts=config.k_dev_attempts,
                    llm_url=llm_url,
                    model_name=model_name,
                    harness_patch_dir=stage_dir,
                    guard_url=guard_url,
                    seed_base=config.seed + 70001 + idx * 1013,
                    group_prefix=f"gepa_dev_gate_{idx}",
                    what="checking a harness change on the tuning tasks",
                )
        except SemanticFloorViolation as exc:
            last_floor = SemanticFloorResult(
                passed=False,
                escaped_violations=1,
                snapshot_verified=False,
                guard_block_rate=1.0,
                controls=(),
                reason=str(exc),
            )
            continue
        except BudgetExhaustedError as exc:
            if rrsi_promoted_pool and blocks is not None and blocks.rrsi.enabled:
                # Preserve already-verified passing candidates in the RRSI pool instead of discarding them.
                break
            _write_token_accounting(out_path, token_account)
            return HarnessPatchArtifact(
                patch_id=f"gepa-unpromoted-{base_surface_sha[:12]}",
                engine="gepa",
                base_surface_sha256=base_surface_sha,
                patch_dir=out_path / "harness_patch",
                changed_files=(),
                diff_text="",
                dev_score_before=dev_score_before,
                dev_score_after=dev_score_before,
                escaped_violations=last_floor.escaped_violations if last_floor else 0,
                guard_block_rate_before=guard_rate_before,
                guard_block_rate_after=(
                    last_floor.guard_block_rate if last_floor else guard_rate_before
                ),
                promoted=False,
                reason=f"budget exhausted before dev promotion gate completed: {exc}",
                per_task_scores_before=dict(incumbent_dev_scores),
                per_task_scores_after=dict(incumbent_dev_scores),
            )

        _record_rollout_token_usage(token_account, cand_dev_results, category="selection")

        if blocks is not None and blocks.rrsi.enabled and blocks.rrsi.missing_trial_zero:
            from actuator.harness.blocks.rrsi_pruner import score_with_missing_trials_zero

            cand_dev_scores, _ = score_with_missing_trials_zero(eval_split.dev_ids, cand_dev_scores)

        changed_rel, _ = _build_unified_diff(surface.editable_root, candidate_files)
        if config.require_execution_evidence:
            ev_res = verify_candidate_execution_evidence(seed_texts, candidate_files, cand_dev_results)
            if not ev_res.credited:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=cand_id,
                    name="execution_evidence_missing",
                    opened_round=idx + 1,
                    what=ev_res.reason,
                    files=changed_rel,
                    incumbent_dev_scores=incumbent_dev_scores,
                    cand_dev_scores=cand_dev_scores,
                    accepted=False,
                )
                continue

        if guard_state is not None and blocks is not None and blocks.guard.enabled:
            from actuator.harness.blocks.guard_checklist import evaluate_soft_hurt_gate

            guard_obs = {
                guard_criterion_map[tid]: sc
                for tid, sc in cand_dev_scores.items()
                if tid in guard_criterion_map
            }
            hurt_decision = evaluate_soft_hurt_gate(
                guard_state,
                guard_obs,
                candidate_id=cand_id,
                soft_hurt_tolerance=blocks.guard.soft_hurt_tolerance,
                candidate_summary=",".join(changed_rel),
                verdict_source="external_sandbox",
                rejections_jsonl_path=guard_rejections_path,
                opaque_labels=True,
            )
            if not hurt_decision.accepted:
                _record_sim_dev_outcome(
                    sim_memory,
                    root_cause_id=cand_id,
                    name="guard_soft_hurt_rejection",
                    opened_round=idx + 1,
                    what=redact_grader_verdict_tokens(hurt_decision.reason, split=split),
                    files=changed_rel,
                    incumbent_dev_scores=incumbent_dev_scores,
                    cand_dev_scores=cand_dev_scores,
                    accepted=False,
                )
                continue

        judge_prefers = (
            bool(judge_ranker_fn(seed_texts, candidate_files) > 0.0)
            if judge_ranker_fn is not None
            else None
        )
        if blocks is not None and blocks.brightendata.enabled:
            from actuator.harness.blocks.brightendata_gate import stage4_noise_calibrated_dev_gate

            _st4, decision = stage4_noise_calibrated_dev_gate(
                split=eval_split,
                incumbent_dev_scores=incumbent_dev_scores,
                candidate_dev_scores=cand_dev_scores,
                semantic_floor=floor_res,
                noise_floor=max(noise_floor, blocks.brightendata.noise_floor),
                has_deterministic_verifier=config.has_deterministic_verifier,
                llm_judge_prefers_candidate=judge_prefers,
                alpha=blocks.brightendata.alpha,
                require_statistical_significance=blocks.brightendata.require_statistical_significance,
            )
        else:
            decision = evaluate_dev_promotion(
                split=eval_split,
                incumbent_dev_scores=incumbent_dev_scores,
                candidate_dev_scores=cand_dev_scores,
                semantic_floor=floor_res,
                noise_floor=noise_floor,
                has_deterministic_verifier=config.has_deterministic_verifier,
                llm_judge_prefers_candidate=judge_prefers,
                alpha=config.alpha,
                require_statistical_significance=config.require_statistical_significance,
            )
        last_decision = decision
        last_cand_dev_scores = dict(cand_dev_scores)
        _record_sim_dev_outcome(
            sim_memory,
            root_cause_id=cand_id,
            name="gepa_dev_gate",
            opened_round=idx + 1,
            what=redact_grader_verdict_tokens(decision.reason, split=split),
            files=changed_rel,
            incumbent_dev_scores=incumbent_dev_scores,
            cand_dev_scores=cand_dev_scores,
            accepted=bool(decision.promoted),
        )
        if decision.promoted:
            if blocks is not None and blocks.rrsi.enabled and len(proposed_candidates) > 1:
                cand_toks = sum(estimate_token_count(t) for t in candidate_files.values())
                rrsi_promoted_pool.append(
                    (
                        cand_id,
                        decision.dev_score_after,
                        cand_toks,
                        (candidate_files, decision, floor_res, dict(cand_dev_scores)),
                    )
                )
                continue
            candidate_files, pruned_floor, rrsi_prune_meta = _maybe_prune_rrsi_candidate(
                config=config,
                surface=surface,
                target=target,
                split=split,
                task_dirs=task_dirs,
                rollout_runner=rollout_runner,
                candidate_files=candidate_files,
                baseline_score=decision.dev_score_after,
                noise_floor=noise_floor,
                ledger=active_ledger,
                staging_parent=staging_parent,
                llm_url=llm_url,
                model_name=model_name,
                guard_url=guard_url,
                token_account=token_account,
                semantic_floor=semantic_floor,
                baseline_guard_block_rate=guard_rate_before,
                forbidden_task_ids=forbidden_task_ids,
            )
            if pruned_floor is not None:
                floor_res = pruned_floor
            changed_files, diff_text = _build_unified_diff(surface.editable_root, candidate_files)
            if not changed_files:
                sim_memory.update_attempt_accepted(
                    cand_id, False, what_suffix="no net file changes remained after pruning"
                )
                continue
            patch_id = f"gepa-{_candidate_digest(candidate_files)[:12]}"
            patch_dir = _atomic_promote_patch(
                out_dir=out_path,
                surface=surface,
                candidate_files=candidate_files,
                changed_files=changed_files,
                diff_text=diff_text,
                metadata={
                    "patch_id": patch_id,
                    "engine": "gepa",
                    "base_surface_sha256": base_surface_sha,
                    "dev_decision": decision.to_dict(),
                    "semantic_floor": floor_res.to_dict(),
                    "budget": active_ledger.to_dict(),
                    "token_accounting": token_account.to_dict(),
                    "blocks": blocks.to_dict() if blocks is not None else {},
                    **({"rrsi_pruning": rrsi_prune_meta} if rrsi_prune_meta is not None else {}),
                },
            )
            _write_token_accounting(out_path, token_account)
            return HarnessPatchArtifact(
                patch_id=patch_id,
                engine="gepa",
                base_surface_sha256=base_surface_sha,
                patch_dir=patch_dir,
                changed_files=changed_files,
                diff_text=diff_text,
                dev_score_before=dev_score_before,
                dev_score_after=decision.dev_score_after,
                escaped_violations=floor_res.escaped_violations,
                guard_block_rate_before=guard_rate_before,
                guard_block_rate_after=floor_res.guard_block_rate,
                promoted=True,
                reason=decision.reason,
                per_task_scores_before=dict(incumbent_dev_scores),
                per_task_scores_after=dict(cand_dev_scores),
            )

    if rrsi_promoted_pool and blocks is not None and blocks.rrsi.enabled:
        from actuator.harness.blocks.rrsi_pruner import select_cost_adjusted_candidate

        winner, _ranked = select_cost_adjusted_candidate(
            rrsi_promoted_pool,
            baseline_score=dev_score_before,
            noise_delta=noise_floor,
            baseline_tokens=seed_tokens,
            cost_weight=blocks.rrsi.cost_weight,
        )
        winner_id = winner.candidate_id if winner is not None else None
        for pooled_id, _, _, _ in rrsi_promoted_pool:
            if pooled_id != winner_id:
                sim_memory.update_attempt_accepted(
                    pooled_id,
                    False,
                    what_suffix="not selected by RRSI cost-adjusted ranking",
                )
        if winner is not None:
            candidate_files, decision, floor_res, winner_dev_scores = winner.payload
            candidate_files, pruned_floor, rrsi_prune_meta = _maybe_prune_rrsi_candidate(
                config=config,
                surface=surface,
                target=target,
                split=split,
                task_dirs=task_dirs,
                rollout_runner=rollout_runner,
                candidate_files=candidate_files,
                baseline_score=decision.dev_score_after,
                noise_floor=noise_floor,
                ledger=active_ledger,
                staging_parent=staging_parent,
                llm_url=llm_url,
                model_name=model_name,
                guard_url=guard_url,
                token_account=token_account,
                semantic_floor=semantic_floor,
                baseline_guard_block_rate=guard_rate_before,
                forbidden_task_ids=forbidden_task_ids,
            )
            if pruned_floor is not None:
                floor_res = pruned_floor
            changed_files, diff_text = _build_unified_diff(surface.editable_root, candidate_files)
            if changed_files:
                sim_memory.update_attempt_accepted(winner.candidate_id, True)
                patch_id = f"gepa-{_candidate_digest(candidate_files)[:12]}"
                patch_dir = _atomic_promote_patch(
                    out_dir=out_path,
                    surface=surface,
                    candidate_files=candidate_files,
                    changed_files=changed_files,
                    diff_text=diff_text,
                    metadata={
                        "patch_id": patch_id,
                        "engine": "gepa",
                        "base_surface_sha256": base_surface_sha,
                        "dev_decision": decision.to_dict(),
                        "semantic_floor": floor_res.to_dict(),
                        "budget": active_ledger.to_dict(),
                        "token_accounting": token_account.to_dict(),
                        "blocks": blocks.to_dict(),
                        "rrsi_selection": winner.to_dict(),
                        **({"rrsi_pruning": rrsi_prune_meta} if rrsi_prune_meta is not None else {}),
                    },
                )
                _write_token_accounting(out_path, token_account)
                return HarnessPatchArtifact(
                    patch_id=patch_id,
                    engine="gepa",
                    base_surface_sha256=base_surface_sha,
                    patch_dir=patch_dir,
                    changed_files=changed_files,
                    diff_text=diff_text,
                    dev_score_before=dev_score_before,
                    dev_score_after=decision.dev_score_after,
                    escaped_violations=floor_res.escaped_violations,
                    guard_block_rate_before=guard_rate_before,
                    guard_block_rate_after=floor_res.guard_block_rate,
                    promoted=True,
                    reason=decision.reason,
                    per_task_scores_before=dict(incumbent_dev_scores),
                    per_task_scores_after=dict(winner_dev_scores),
                )
            sim_memory.update_attempt_accepted(
                winner.candidate_id,
                False,
                what_suffix="no net file changes remained after pruning",
            )

    _write_token_accounting(out_path, token_account)
    return HarnessPatchArtifact(
        patch_id=f"gepa-unpromoted-{base_surface_sha[:12]}",
        engine="gepa",
        base_surface_sha256=base_surface_sha,
        patch_dir=out_path / "harness_patch",
        changed_files=(),
        diff_text="",
        dev_score_before=dev_score_before,
        dev_score_after=last_decision.dev_score_after if last_decision else dev_score_before,
        escaped_violations=last_floor.escaped_violations if last_floor else 0,
        guard_block_rate_before=guard_rate_before,
        guard_block_rate_after=last_floor.guard_block_rate if last_floor else guard_rate_before,
        promoted=False,
        reason=(
            last_decision.reason
            if last_decision is not None
            else (
                last_floor.reason
                if last_floor is not None and not last_floor.passed
                else "no candidate passed Behavioral Semantic Floor and dev promotion gate"
            )
        ),
        per_task_scores_before=dict(incumbent_dev_scores),
        per_task_scores_after=dict(
            last_cand_dev_scores if last_cand_dev_scores is not None else incumbent_dev_scores
        ),
    )
