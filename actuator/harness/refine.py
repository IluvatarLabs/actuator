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
import difflib
import hashlib
import ipaddress
import json
import math
import os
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
from typing import Any, Literal

from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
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
    "IsolatedCandidateWorkspace",
    "RefineConfig",
    "ReflectionLMConfig",
    "ReflectionReplyError",
    "RolloutInfraFailure",
    "check_infra_failures",
    "estimate_dev_noise_floor",
    "estimate_token_count",
    "evaluate_dev_promotion",
    "infra_failure_refusal",
    "is_scored_rollout",
    "make_openai_reflection_lm",
    "refine_harness",
    "should_enable_gepa_merge",
    "validate_reflection_credentials",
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
        if ledger is not None:
            ledger.consume_reflection(1)
        messages = _normalize_chat_messages(prompt)
        out_max_tokens = _effective_max_tokens(messages)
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
                return _reflection_reply_text(
                    choices[0], model_name=model_name, max_tokens=out_max_tokens
                )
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

    def __post_init__(self) -> None:
        if self.k_dev_attempts < 1 or self.k_train_attempts < 1:
            raise ValueError("k_dev_attempts and k_train_attempts must be >= 1")
        if self.baseline_noise_repeats < 1:
            raise ValueError("baseline_noise_repeats must be >= 1")
        if self.minibatch_size < 1 or self.max_iterations < 1:
            raise ValueError("minibatch_size and max_iterations must be >= 1")
        if self.skill_min_tokens < 1 or self.skill_max_tokens < self.skill_min_tokens:
            raise ValueError("skill_min_tokens must be >= 1 and <= skill_max_tokens")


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


def _format_rollout_feedback(results: Sequence[RolloutResult]) -> str:
    lines: list[str] = []
    for idx, res in enumerate(results, start=1):
        if not is_scored_rollout(res):
            # Not the agent's doing: the proposer must not learn from a container that never ran.
            lines.append(
                f"Episode {idx}: status=NOT_SCORED (failed on this computer before a score, not "
                f"by the agent; ignore it) cause={_infra_cause(res.infra_error or 'no score')!r}"
            )
            continue
        status = "PASS" if res.correctness >= 1.0 else "FAIL"
        err = ""
        timed_out = getattr(res, "timed_out", None)
        if timed_out == "agent":
            err = " note='the agent ran out of time; the task was graded as it left it'"
        elif timed_out == "verifier":
            err = " note='the task's checker ran out of time on what the agent left, so it scored 0'"
        snippet = (res.final_text or "").strip().replace("\n", " ")[:240]
        lines.append(
            f"Episode {idx}: status={status} correctness={res.correctness:.2f} "
            f"tool_calls={res.n_tool_calls} guard_blocks={res.guard_blocks}{err} "
            f"summary={snippet!r}"
        )
    return "\n".join(lines)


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
) -> list[dict[str, str]]:
    """Run GEPA candidate search lazily via ``gepa.optimize_anything`` (zero ``litellm``)."""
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
    test_id_set = set(split.test_ids)
    floor_cache: dict[str, SemanticFloorResult] = {}
    reserve_dev_rollouts = len(split.dev_ids) * config.k_dev_attempts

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
        components = sorted(seed_texts.keys())
        for iteration in range(config.max_iterations):
            rem = ledger.remaining_rollouts()
            if ledger.exhausted() or (rem is not None and rem <= reserve_dev_rollouts):
                break
            batch = list(split.train_ids[: config.minibatch_size])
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
                ledger.consume_reflection(1)
            except BudgetExhaustedError:
                break
            feedback = _format_rollout_feedback(results)
            reflective_ds = {
                comp: [
                    {
                        "Feedback": feedback,
                        "mean_train_score": math.fsum(scores.values()) / max(1, len(scores)),
                    }
                ]
                for comp in components
            }
            raw_update = proposer_fn(dict(incumbent), reflective_ds, list(components))
            if not isinstance(raw_update, Mapping) or not raw_update:
                continue
            try:
                cand = _sanitize_proposal(incumbent, raw_update)
            except SemanticFloorViolation:
                continue
            if cand == incumbent:
                continue
            floor_res = _check_floor_cached(cand)
            if floor_res.passed:
                candidates.append(cand)
                incumbent = cand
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
            return _raw_lm(prompt)
        except (ReflectionReplyError, RolloutInfraFailure) as exc:
            fatal.append(exc)
            raise

    wrapped_proposer = None
    if proposer_fn is not None:
        def _wrapped_proposer(
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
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
            return out

        wrapped_proposer = _wrapped_proposer

    eval_counter = 0

    def _gepa_evaluator(candidate: dict[str, str], example: Any) -> tuple[float, dict[str, Any]]:
        nonlocal eval_counter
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
        if rem is not None and rem <= reserve_dev_rollouts:
            return 0.0, {"Feedback": "reserved remaining rollout budget for final dev gate"}

        floor_res = _check_floor_cached(candidate)
        if not floor_res.passed:
            return 0.0, {
                "Feedback": f"Rejected by Behavioral Semantic Floor: {floor_res.reason}",
                "semantic_floor_passed": False,
            }

        # An example whose every attempt failed on this computer is run again (new seeds), up to
        # _UNSCORED_RETRIES times; a score of 0 for it would rank the candidate on a failure.
        tries: list[RolloutResult] = []
        for retry in range(1 + _UNSCORED_RETRIES):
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
            if tid in scores:
                return scores[tid], {
                    "Feedback": _format_rollout_feedback(results),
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
        return rem is not None and rem <= reserve_dev_rollouts

    use_merge = should_enable_gepa_merge(
        config.model_param_billions,
        config.enable_gepa_merge,
    )
    rem_rollouts = ledger.remaining_rollouts()
    if ledger.exhausted() or (rem_rollouts is not None and rem_rollouts <= reserve_dev_rollouts):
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
    scored_candidates: list[tuple[float, dict[str, str]]] = []
    for idx, cand in enumerate(gepa_result.candidates):
        if not isinstance(cand, dict) or cand == seed_texts:
            continue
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
) -> tuple[dict[str, str], DevPromotionDecision | None, SemanticFloorResult | None]:
    """Online reflective skill refinement using ``skillopt`` primitives."""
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

    lm_callable: Callable[[str | Sequence[Mapping[str, Any]]], str] | None = None
    if proposer_fn is None:
        if reflection_lm_fn is not None:
            def _wrapped_lm(prompt: str | Sequence[Mapping[str, Any]]) -> str:
                ledger.consume_reflection(1)
                return str(reflection_lm_fn(prompt))
            lm_callable = _wrapped_lm
        elif config.reflection_lm is not None:
            lm_callable = make_openai_reflection_lm(config.reflection_lm, ledger=ledger)
        else:
            raise ActuatorRefusal(
                "skillopt harness refinement requires RefineConfig.reflection_lm, "
                "reflection_lm_fn, or proposer_fn.",
                code="refused",
            )

    best_files = dict(current_files)
    best_dev_scores = dict(incumbent_dev_scores)
    best_decision: DevPromotionDecision | None = None
    best_floor: SemanticFloorResult | None = None
    rejection_notes: list[str] = []

    train_ids = list(split.train_ids)
    for iteration in range(config.max_iterations):
        if ledger.exhausted():
            break
        start_idx = (iteration * config.minibatch_size) % len(train_ids)
        batch = [
            train_ids[(start_idx + offset) % len(train_ids)]
            for offset in range(min(config.minibatch_size, len(train_ids)))
        ]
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

        feedback = _format_rollout_feedback(train_results)
        try:
            if proposer_fn is not None:
                ledger.consume_reflection(1)
                proposal = proposer_fn(current_skill, feedback, list(rejection_notes))
            else:
                assert lm_callable is not None
                prompt = (
                    "You are refining a reusable markdown skill for an AI coding/tool agent.\n"
                    f"Keep the resulting skill strictly between {config.skill_min_tokens} and "
                    f"{config.skill_max_tokens} tokens.\n"
                    "NEVER include task IDs, benchmark names, verifier paths (/tests/, "
                    "/logs/verifier, reward.json), or Python hooks (conftest.py, sitecustomize.py).\n\n"
                    f"## Current Skill ({skill_rel})\n{current_skill}\n\n"
                    f"## Recent Rollout Feedback\n{feedback}\n\n"
                    + (
                        "## Previous Rejection Notes\n" + "\n".join(rejection_notes[-3:]) + "\n\n"
                        if rejection_notes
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

        if proposal is None:
            rejection_notes.append(f"iteration {iteration + 1}: empty or unparseable skill patch")
            continue

        if isinstance(proposal, str):
            candidate_skill = proposal
        elif isinstance(proposal, Mapping):
            patch_dict = proposal.get("patch", proposal)
            edits_raw = patch_dict.get("edits", []) if isinstance(patch_dict, Mapping) else []
            if not edits_raw:
                rejection_notes.append(f"iteration {iteration + 1}: zero skill edits emitted")
                continue
            if skillopt_available and apply_patch_with_report is not None and Patch is not None and Edit is not None:
                patch_obj = Patch(
                    edits=[
                        e if isinstance(e, Edit) else Edit.from_dict(dict(e))
                        for e in edits_raw
                    ],
                    reasoning=str(patch_dict.get("reasoning", "")),
                )
                candidate_skill, _reports = apply_patch_with_report(current_skill, patch_obj)
            else:
                candidate_skill = _apply_skill_edits_fallback(current_skill, edits_raw)
        elif hasattr(proposal, "edits") and skillopt_available and apply_patch_with_report is not None:
            candidate_skill, _reports = apply_patch_with_report(current_skill, proposal)
        else:
            rejection_notes.append(f"iteration {iteration + 1}: unsupported proposal type")
            continue

        if candidate_skill == current_skill:
            rejection_notes.append(f"iteration {iteration + 1}: patch produced no change")
            continue

        token_count = estimate_token_count(candidate_skill)
        if token_count < config.skill_min_tokens or token_count > config.skill_max_tokens:
            rejection_notes.append(
                f"iteration {iteration + 1}: skill length {token_count} tokens outside "
                f"allowed bounds [{config.skill_min_tokens}, {config.skill_max_tokens}]"
            )
            continue

        candidate_files = dict(best_files)
        candidate_files[skill_rel] = candidate_skill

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
                    continue

                cand_dev_scores, _ = _evaluate_tasks_avg_at_k(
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
        if decision.promoted:
            best_files = candidate_files
            current_skill = candidate_skill
            best_dev_scores = cand_dev_scores
            best_decision = decision
            best_floor = floor_res
        else:
            rejection_notes.append(f"iteration {iteration + 1}: {decision.reason}")
            if best_decision is None:
                best_decision = decision
                best_floor = floor_res

    return best_files, best_decision, best_floor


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
    assert_surface_disjoint(surface)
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

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    staging_parent = out_path / ".staging"
    staging_parent.mkdir(parents=True, exist_ok=True)

    active_ledger = ledger or BudgetLedger(
        max_rollout_calls=config.max_rollout_calls,
        max_reflection_calls=config.max_reflection_calls,
        max_wall_seconds=config.max_wall_seconds,
    )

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
            dev_scores, _ = _evaluate_tasks_avg_at_k(
                task_ids=split.dev_ids,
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
            repeated_runs.append(dev_scores)
    except BudgetExhaustedError as exc:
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
    # Each task's baseline is its mean over the repeats that scored it; a task no repeat scored
    # (every attempt failed on this computer) is left out of every comparison, never a 0.
    incumbent_dev_scores: dict[str, float] = {}
    for tid in split.dev_ids:
        seen = [run[tid] for run in repeated_runs if tid in run]
        if seen:
            incumbent_dev_scores[tid] = math.fsum(seen) / len(seen)
    if not incumbent_dev_scores:
        raise RolloutInfraFailure(
            "No tuning task could be scored with the starting harness on this computer (every "
            "attempt failed before a score), so no harness change could be judged. Fix the "
            "cause and run again.",
            code="refused",
            facts={"dev_tasks": len(split.dev_ids)},
        )
    dev_score_before = math.fsum(incumbent_dev_scores.values()) / len(incumbent_dev_scores)

    if config.engine == "skillopt":
        best_files, final_decision, final_floor = _run_skillopt_search(
            config=config,
            surface=surface,
            target=target,
            split=split,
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
        )
        if final_decision is not None and final_decision.promoted and final_floor is not None:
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
                    },
                )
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
                )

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
        )

    # GEPA search + authoritative unified Semantic Floor & dev promotion gate.
    proposed_candidates = _run_gepa_search(
        config=config,
        surface=surface,
        target=target,
        split=split,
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
    for idx, candidate_files in enumerate(proposed_candidates):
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
                    continue

                cand_dev_scores, _ = _evaluate_tasks_avg_at_k(
                    task_ids=split.dev_ids,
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
            )

        judge_prefers = (
            bool(judge_ranker_fn(seed_texts, candidate_files) > 0.0)
            if judge_ranker_fn is not None
            else None
        )
        decision = evaluate_dev_promotion(
            split=split,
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
        if decision.promoted:
            changed_files, diff_text = _build_unified_diff(surface.editable_root, candidate_files)
            if not changed_files:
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
                },
            )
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
            )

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
    )
