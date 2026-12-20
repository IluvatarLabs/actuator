"""Position-debiased relative group LLM judge (``judge:group:<model>``) for GRPO.

Pure stdlib at import time (zero ``litellm``, zero ``torch``), built directly on
:mod:`actuator.probes.judge` for HTTP transport, exponential-backoff retries, and
thread-safe token/cost accounting.

Each prompt group of ``G`` rollouts is ranked and scored simultaneously on ``[0.0, 1.0]``
across ``num_permutations >= 2`` deterministic orderings (forward, exact reverse, and
prompt-hash-seeded balanced shifts), mapping every score back to each rollout's original
index and averaging across permutations to cancel position bias. Any HTTP or JSON parsing
failure after retries returns ``None`` by default (or ``math.nan`` when ``nan_on_error=True``)
rather than fabricating fake zeros.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import hashlib
import json
import math
import random
import re
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.audit.spend import (
    SpendError,
    SpendLedger,
    active_spend_ledger,
)
from actuator.eval.providers import (
    ParsedProvider,
    complete_text_with_usage,
    mask_pii_and_secrets,
)
from actuator.probes.envs.base import completion_text, strip_think_block
from actuator.probes.judge import (
    _RETRYABLE_STATUS,
    JudgeAccounting,
    JudgeConfig,
    JudgeUsage,
    TransportFn,
    _clamp_unit,
    _estimate_payload_input_tokens,
    _extract_json_dict,
    _format_prompt_text,
    _HTTPErrorInfo,
    _parse_ratio_or_number,
    _response_text_len,
    _stdlib_post_json,
    parse_judge_spec,
    render_rubric_prompt,
)

__all__ = [
    "DEFAULT_GROUP_RUBRIC",
    "GroupJudge",
    "GroupJudgeConfig",
    "GroupJudgeResult",
    "build_group_permutations",
    "check_group_judge_compatibility",
    "group_judge_reward",
    "parse_group_judge_spec",
    "parse_group_scores",
]

DEFAULT_GROUP_MAX_TOKENS = 512

DEFAULT_GROUP_RUBRIC = (
    "You are a strict, impartial comparative grader evaluating {count} candidate responses "
    "to the same prompt.\n"
    "Compare all candidates side by side and assign each candidate a score on a continuous "
    "scale from 0.0 (completely wrong/unhelpful) to 1.0 (completely accurate and satisfies "
    "all instructions). Relative differences should reflect genuine quality differences.\n"
    "{rubric_section}"
    "\nPrompt:\n{prompt}\n"
    "{reference_section}"
    "\nCandidate responses:\n{candidates}\n\n"
    "Respond with a JSON object only, containing exactly {count} float scores in candidate "
    'order 1..{count}: {{"scores": [<float 0.0..1.0>, ...], "reason": "<brief comparative justification>"}}.'
)


@dataclass
class GroupJudgeConfig(JudgeConfig):
    """Configuration for :class:`GroupJudge` extending :class:`JudgeConfig`."""

    max_tokens: int = DEFAULT_GROUP_MAX_TOKENS
    num_permutations: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.num_permutations, bool) or self.num_permutations < 2:
            raise ValueError(
                "judge:group: permutations must be an integer >= 2 for position debiasing, "
                f"got {self.num_permutations!r}"
            )
        if self.provider_kind == "cli":
            raise ValueError(
                "judge:group: does not support local CLI providers ('cli:...'). "
                "Use an OpenAI-compatible HTTP endpoint (judge:group:gpt-4o-mini, "
                "judge:group:ollama/..., judge:group:vllm/...) or Anthropic "
                "(judge:group:anthropic/<model>)."
            )


@dataclass
class GroupJudgeResult:
    """Outcome of position-debiased relative group grading for one prompt group."""

    scores: list[float | None]
    permutations: list[tuple[int, ...]] = field(default_factory=list)
    permutation_scores: list[list[float] | None] = field(default_factory=list)
    raw_texts: list[str] = field(default_factory=list)
    reasonings: list[str] = field(default_factory=list)
    usage: JudgeUsage = field(default_factory=JudgeUsage)
    error: str | None = None
    retries: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and all(s is not None for s in self.scores)


def parse_group_judge_spec(spec: str) -> GroupJudgeConfig:
    """Parse ``judge:group:<model>[@http(s)://...][?rubric=...&permutations=...]``.

    Supports ``ollama/<model>``, ``ollama:<model>``, ``vllm/<model>``, custom
    ``@http(s)://...`` endpoints, and query parameters shared with :func:`parse_judge_spec`
    plus ``permutations`` (or ``num_permutations``), requiring ``permutations >= 2``.
    """
    raw = spec.strip()
    if not raw.startswith("judge:group:"):
        raise ValueError(
            "Group judge spec must start with 'judge:group:<model>', e.g. "
            "judge:group:gpt-4o-mini, judge:group:ollama/llama3.1:8b, or "
            f"judge:group:model@http://localhost:8000/v1?permutations=2; got {spec!r}"
        )
    inner = raw.removeprefix("judge:group:").strip()
    if not inner:
        raise ValueError(
            "judge:group: is followed by no model. Name one such as judge:group:gpt-4o-mini "
            "or judge:group:vllm/meta-llama/Llama-3.1-8B-Instruct"
        )

    num_permutations = 2
    explicit_max_tokens = False
    explicit_api_key_env = False
    if "?" in inner:
        target, query = inner.split("?", 1)
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=False)
        forwarded: list[tuple[str, str]] = []
        for raw_key, raw_val in pairs:
            key = raw_key.strip()
            val = raw_val.strip()
            if key in ("permutations", "num_permutations"):
                try:
                    num_permutations = int(val)
                except ValueError as exc:
                    raise ValueError(
                        f"judge:group: {key} must be an integer >= 2, got {val!r}"
                    ) from exc
                if num_permutations < 2:
                    raise ValueError(
                        f"judge:group: {key} must be >= 2 for position debiasing, "
                        f"got {num_permutations}"
                    )
            else:
                if key == "max_tokens":
                    explicit_max_tokens = True
                elif key == "api_key_env":
                    explicit_api_key_env = True
                forwarded.append((key, val))
        rebuilt_query = urllib.parse.urlencode(forwarded)
        delegate_spec = f"judge:{target.strip()}?{rebuilt_query}" if rebuilt_query else f"judge:{target.strip()}"
    else:
        delegate_spec = f"judge:{inner}"

    base_cfg = parse_judge_spec(delegate_spec)
    if base_cfg.provider_kind == "cli":
        raise ValueError(
            "judge:group: does not support local CLI providers ('cli:...'). "
            "Use an OpenAI-compatible HTTP endpoint (judge:group:gpt-4o-mini, "
            "judge:group:ollama/..., judge:group:vllm/...) or Anthropic "
            "(judge:group:anthropic/<model>)."
        )
    api_key_env = base_cfg.api_key_env
    if base_cfg.provider_kind == "anthropic" and not explicit_api_key_env:
        api_key_env = "ANTHROPIC_API_KEY"
    return GroupJudgeConfig(
        model=base_cfg.model,
        base_url=base_cfg.base_url,
        api_key=base_cfg.api_key,
        api_key_env=api_key_env,
        mode="score",
        rubric=base_cfg.rubric,
        prompt_template=base_cfg.prompt_template,
        system_prompt=base_cfg.system_prompt,
        temperature=base_cfg.temperature,
        max_tokens=base_cfg.max_tokens if explicit_max_tokens else DEFAULT_GROUP_MAX_TOKENS,
        timeout=base_cfg.timeout,
        max_retries=base_cfg.max_retries,
        retry_backoff=base_cfg.retry_backoff,
        max_concurrency=base_cfg.max_concurrency,
        prompt_cost_per_million=base_cfg.prompt_cost_per_million,
        completion_cost_per_million=base_cfg.completion_cost_per_million,
        extra_headers=dict(base_cfg.extra_headers),
        provider_kind=base_cfg.provider_kind,
        cli_id=base_cfg.cli_id,
        raw_spec=base_cfg.raw_spec,
        mask_pii=base_cfg.mask_pii,
        num_permutations=num_permutations,
    )


def build_group_permutations(
    group_size: int,
    num_permutations: int,
    *,
    seed_key: str = "",
) -> list[tuple[int, ...]]:
    """Generate deterministic position-debiased permutations for ``group_size`` candidates.

    Always starts with forward ``(0, ..., G-1)`` and exact reverse ``(G-1, ..., 0)`` so
    every candidate has identical mean display position ``(G - 1) / 2`` across the pair.
    Additional orderings (for ``num_permutations > 2``) add prompt-hash-seeded cyclic
    shifts paired with their reverses, followed by deterministic hash-seeded shuffles.
    """
    if group_size < 0:
        raise ValueError(f"group_size must be >= 0, got {group_size}")
    if group_size == 0:
        return []
    if group_size == 1:
        return [(0,)]
    if num_permutations < 2:
        raise ValueError(f"num_permutations must be >= 2, got {num_permutations}")

    max_unique = math.factorial(group_size) if group_size <= 8 else num_permutations
    target_count = min(num_permutations, max_unique)

    forward = tuple(range(group_size))
    reverse = tuple(reversed(forward))
    perms: list[tuple[int, ...]] = [forward, reverse]
    seen: set[tuple[int, ...]] = {forward, reverse}

    if target_count <= 2:
        return perms[:target_count]

    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "big")

    # Add hash-seeded cyclic shifts paired with their exact reverses.
    base_shift = (seed_int % (group_size - 1)) + 1
    for step in range(group_size - 1):
        if len(perms) >= target_count:
            break
        shift = ((base_shift - 1 + step) % (group_size - 1)) + 1
        shifted = tuple((i + shift) % group_size for i in range(group_size))
        if shifted not in seen:
            perms.append(shifted)
            seen.add(shifted)
        if len(perms) >= target_count:
            break
        rev_shifted = tuple(reversed(shifted))
        if rev_shifted not in seen:
            perms.append(rev_shifted)
            seen.add(rev_shifted)

    # Fill any remaining slots with deterministic local Fisher-Yates shuffles.
    rng = random.Random(seed_int)
    attempts = 0
    while len(perms) < target_count and attempts < target_count * 32:
        attempts += 1
        cand_list = list(forward)
        rng.shuffle(cand_list)
        cand = tuple(cand_list)
        if cand not in seen:
            perms.append(cand)
            seen.add(cand)
            if len(perms) < target_count:
                rev_cand = tuple(reversed(cand))
                if rev_cand not in seen:
                    perms.append(rev_cand)
                    seen.add(rev_cand)

    return perms


def _parse_unit_score(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return _clamp_unit(float(raw))
    if isinstance(raw, str):
        return _parse_ratio_or_number(raw)
    return None


def _parse_score_mapping(raw_map: Mapping[Any, Any], expected_count: int) -> list[float] | None:
    """Parse candidate-keyed score mappings (1-based, 0-based, or candidate_N labels)."""
    if len(raw_map) != expected_count:
        return None
    normalized: dict[str, Any] = {str(k).strip().lower(): v for k, v in raw_map.items()}
    key_schemes = (
        [str(i) for i in range(1, expected_count + 1)],
        [f"candidate_{i}" for i in range(1, expected_count + 1)],
        [f"candidate {i}" for i in range(1, expected_count + 1)],
        [f"response_{i}" for i in range(1, expected_count + 1)],
        [f"response {i}" for i in range(1, expected_count + 1)],
        [str(i) for i in range(expected_count)],
    )
    for keys in key_schemes:
        if all(k in normalized for k in keys):
            out: list[float] = []
            for k in keys:
                val = _parse_unit_score(normalized[k])
                if val is None:
                    return None
                out.append(val)
            return out
    return None


def _parse_candidate_objects(items: Sequence[Any], expected_count: int) -> list[float] | None:
    if len(items) != expected_count:
        return None
    indexed: dict[int, float] = {}
    for item in items:
        if not isinstance(item, Mapping):
            return None
        raw_id = item.get("id")
        if raw_id is None:
            raw_id = item.get("candidate")
        if raw_id is None:
            raw_id = item.get("index")
        if isinstance(raw_id, bool) or raw_id is None:
            return None
        try:
            cid = int(str(raw_id).strip().removeprefix("candidate_").removeprefix("response_"))
        except ValueError:
            return None
        raw_score = item.get("score")
        if raw_score is None:
            raw_score = item.get("rating")
        if raw_score is None:
            raw_score = item.get("reward")
        score = _parse_unit_score(raw_score)
        if score is None:
            return None
        indexed[cid] = score

    if set(indexed.keys()) == set(range(1, expected_count + 1)):
        return [indexed[i] for i in range(1, expected_count + 1)]
    if set(indexed.keys()) == set(range(expected_count)):
        return [indexed[i] for i in range(expected_count)]
    return None


def parse_group_scores(
    content: str | None,
    expected_count: int,
) -> tuple[list[float] | None, str]:
    """Parse exactly ``expected_count`` scores in ``[0.0, 1.0]`` from a group judge reply.

    Returns ``(None, reason)`` if the reply is truncated (unclosed ``<think>``), missing
    JSON, wrong length, or contains any invalid or out-of-range score. Never pads with zeros.
    """
    if expected_count < 1:
        raise ValueError(f"expected_count must be >= 1, got {expected_count}")
    cleaned = strip_think_block(content or "")
    if cleaned is None or not cleaned:
        return None, ""

    obj = _extract_json_dict(cleaned)
    if obj is None:
        return None, cleaned

    reason = str(obj.get("reason") or obj.get("reasoning") or obj.get("explanation") or "")

    for key in ("scores", "ratings", "rewards"):
        if key not in obj:
            continue
        raw = obj[key]
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            if len(raw) != expected_count:
                return None, reason
            parsed: list[float] = []
            for entry in raw:
                val = _parse_unit_score(entry)
                if val is None:
                    return None, reason
                parsed.append(val)
            return parsed, reason
        if isinstance(raw, Mapping):
            mapped = _parse_score_mapping(raw, expected_count)
            return mapped, reason
        return None, reason

    for list_key in ("candidates", "results", "responses"):
        raw_list = obj.get(list_key)
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
            parsed_objs = _parse_candidate_objects(raw_list, expected_count)
            return parsed_objs, reason

    return None, reason


class GroupJudge:
    """Position-debiased comparative LLM judge over prompt rollout groups.

    Reuses :mod:`actuator.probes.judge` stdlib HTTP transport, retry rules, and
    :class:`JudgeAccounting`. Averages scores across ``config.num_permutations``
    deterministic permutations mapped back to each rollout's original index.
    """

    def __init__(
        self,
        config: GroupJudgeConfig,
        *,
        transport: TransportFn | None = None,
        spend_ledger: SpendLedger | None = None,
    ) -> None:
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
    ) -> GroupJudge:
        return cls(parse_group_judge_spec(spec), transport=transport, spend_ledger=spend_ledger)

    def _resolve_spend_ledger(self) -> SpendLedger | None:
        return self._spend_ledger if self._spend_ledger is not None else active_spend_ledger()

    def build_messages(
        self,
        *,
        prompt: Any,
        ordered_completions: Sequence[Any],
        answer: Any = None,
        rubric: str | None = None,
    ) -> list[dict[str, str]]:
        effective_rubric = rubric if rubric is not None else self.config.rubric
        template = self.config.prompt_template or DEFAULT_GROUP_RUBRIC

        prompt_str = _format_prompt_text(prompt)
        answer_str = "" if answer is None else str(answer)
        rubric_section = f"\nGrading rubric:\n{effective_rubric}\n" if effective_rubric else ""
        reference_section = f"\nReference answer:\n{answer_str}\n" if answer_str else ""

        candidate_blocks = [
            f"### Candidate {slot}\n{completion_text(comp)}"
            for slot, comp in enumerate(ordered_completions, start=1)
        ]
        candidates_str = "\n\n".join(candidate_blocks)

        user_content = render_rubric_prompt(
            template,
            {
                "count": str(len(ordered_completions)),
                "prompt": prompt_str,
                "question": prompt_str,
                "candidates": candidates_str,
                "answer": answer_str,
                "reference": answer_str,
                "rubric": effective_rubric or "",
                "rubric_section": rubric_section,
                "reference_section": reference_section,
            },
        )
        messages: list[dict[str, str]] = []
        if self.config.system_prompt:
            sys_content = self.config.system_prompt
            if self.config.mask_pii:
                sys_content, _ = mask_pii_and_secrets(sys_content)
            messages.append({"role": "system", "content": sys_content})
        if self.config.mask_pii:
            user_content, _ = mask_pii_and_secrets(user_content)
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
        if self.config.provider_kind == "anthropic" and self._transport is _stdlib_post_json:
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
                raw_spec=self.config.raw_spec or f"anthropic/{self.config.model}",
                kind="anthropic",
                model=self.config.model,
                cli_id=None,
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

    async def _grade_one_permutation(
        self,
        *,
        prompt: Any,
        completions: Sequence[Any],
        perm: tuple[int, ...],
        answer: Any = None,
        rubric: str | None = None,
    ) -> tuple[list[float] | None, str, str, JudgeUsage, str | None, int]:
        ordered = [completions[idx] for idx in perm]
        messages = self.build_messages(
            prompt=prompt,
            ordered_completions=ordered,
            answer=answer,
            rubric=rubric,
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
            return None, "", "", usage, f"{type(exc).__name__}: {exc}", self.config.max_retries

        usage = self._extract_usage(response)
        choices = response.get("choices") or []
        raw_text = ""
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping):
                raw_text = str(msg.get("content") or "")
            elif "text" in choices[0]:
                raw_text = str(choices[0].get("text") or "")

        displayed_scores, reasoning = parse_group_scores(raw_text, len(perm))
        if displayed_scores is None:
            self.accounting.record(usage=usage, ok=False, parse_failed=True, retries=retries)
            return (
                None,
                raw_text,
                reasoning,
                usage,
                f"unparseable group judge scores: {raw_text[:120]!r}",
                retries,
            )

        # Unpermute scores back to each rollout's original index.
        unpermuted = [0.0] * len(perm)
        for display_slot, orig_idx in enumerate(perm):
            unpermuted[orig_idx] = displayed_scores[display_slot]

        self.accounting.record(usage=usage, ok=True, retries=retries)
        return unpermuted, raw_text, reasoning, usage, None, retries

    async def grade_group(
        self,
        *,
        prompt: Any,
        completions: Sequence[Any],
        answer: Any = None,
        rubric: str | None = None,
        _semaphore: asyncio.Semaphore | None = None,
    ) -> GroupJudgeResult:
        """Grade all ``G`` rollouts of one prompt with position-debiased permutation averaging."""
        count = len(completions)
        if count == 0:
            return GroupJudgeResult(scores=[])

        seed_key = _format_prompt_text(prompt)
        perms = build_group_permutations(
            count,
            self.config.num_permutations,
            seed_key=seed_key,
        )

        sem = _semaphore or asyncio.Semaphore(max(1, self.config.max_concurrency))

        async def _bounded(perm: tuple[int, ...]) -> tuple[list[float] | None, str, str, JudgeUsage, str | None, int]:
            async with sem:
                return await self._grade_one_permutation(
                    prompt=prompt,
                    completions=completions,
                    perm=perm,
                    answer=answer,
                    rubric=rubric,
                )

        outcomes = list(await asyncio.gather(*(_bounded(p) for p in perms)))

        perm_scores: list[list[float] | None] = []
        raw_texts: list[str] = []
        reasonings: list[str] = []
        errors: list[str] = []
        total_usage = JudgeUsage()
        total_retries = 0

        for idx, (unperm, raw_txt, reason, usage, err, retries) in enumerate(outcomes):
            perm_scores.append(unperm)
            raw_texts.append(raw_txt)
            reasonings.append(reason)
            total_usage.prompt_tokens += usage.prompt_tokens
            total_usage.completion_tokens += usage.completion_tokens
            total_usage.total_tokens += usage.total_tokens
            total_usage.estimated_cost_usd += usage.estimated_cost_usd
            total_retries += retries
            if err is not None:
                errors.append(f"perm {idx}: {err}")

        # Strict failure semantics: require every permutation to succeed so debiasing
        # is never silently degraded and missing scores are never fabricated as 0.0.
        if errors or any(ps is None for ps in perm_scores):
            return GroupJudgeResult(
                scores=[None] * count,
                permutations=perms,
                permutation_scores=perm_scores,
                raw_texts=raw_texts,
                reasonings=reasonings,
                usage=total_usage,
                error="; ".join(errors) or "group judge failed on one or more permutations",
                retries=total_retries,
            )

        valid_perm_scores = [ps for ps in perm_scores if ps is not None]
        n_perms = float(len(valid_perm_scores))
        averaged: list[float | None] = [
            sum(ps[i] for ps in valid_perm_scores) / n_perms for i in range(count)
        ]
        return GroupJudgeResult(
            scores=averaged,
            permutations=perms,
            permutation_scores=perm_scores,
            raw_texts=raw_texts,
            reasonings=reasonings,
            usage=total_usage,
            error=None,
            retries=total_retries,
        )

    def grade_group_sync(
        self,
        *,
        prompt: Any,
        completions: Sequence[Any],
        answer: Any = None,
        rubric: str | None = None,
    ) -> GroupJudgeResult:
        """Synchronous wrapper for :meth:`grade_group` safe inside or outside an event loop."""
        coro = self.grade_group(
            prompt=prompt,
            completions=completions,
            answer=answer,
            rubric=rubric,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, asyncio.run, coro).result()

    async def grade_groups(
        self,
        groups: Sequence[tuple[Any, Sequence[Any], Any, str | None]],
    ) -> list[GroupJudgeResult]:
        """Grade multiple prompt groups concurrently bounded by ``max_concurrency``."""
        sem = asyncio.Semaphore(max(1, self.config.max_concurrency))
        return list(
            await asyncio.gather(
                *(
                    self.grade_group(
                        prompt=prompt,
                        completions=completions,
                        answer=answer,
                        rubric=rubric,
                        _semaphore=sem,
                    )
                    for prompt, completions, answer, rubric in groups
                )
            )
        )

    def grade_groups_sync(
        self,
        groups: Sequence[tuple[Any, Sequence[Any], Any, str | None]],
    ) -> list[GroupJudgeResult]:
        """Synchronous wrapper for :meth:`grade_groups`."""
        coro = self.grade_groups(groups)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        ctx = contextvars.copy_context()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(ctx.run, asyncio.run, coro).result()

    def as_reward_func(
        self,
        *,
        group_size: int | None = None,
        nan_on_error: bool = False,
    ) -> Callable[..., list[float | None]]:
        """Build a GRPO-compatible group reward callable backed by this :class:`GroupJudge`.

        Partitions a flat batch of ``completions`` into prompt groups using ``group_id``
        (when passed), matching ``prompts``, or contiguous chunks of ``group_size``.
        On HTTP or JSON failure, emits ``None`` by default (or ``math.nan`` when
        ``nan_on_error=True``) for every rollout in the failed group, never fabricating ``0.0``.
        """
        if group_size is not None and (isinstance(group_size, bool) or group_size < 1):
            raise ValueError(f"group_size must be >= 1 when specified, got {group_size!r}")
        judge = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            **kwargs: Any,
        ) -> list[float | None]:
            n = len(completions)
            if n == 0:
                return []

            prompt_list = list(prompts) if prompts is not None else [""] * n
            answers = kwargs.get("answer")
            if answers is None:
                answers = kwargs.get("solution")
            if answers is None:
                answers = kwargs.get("reference")
            rubrics = kwargs.get("rubric")
            raw_group_ids = kwargs.get("group_id")
            if raw_group_ids is None:
                raw_group_ids = kwargs.get("group_ids")

            def _item_at(seq: Any, idx: int) -> Any:
                if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)) and idx < len(seq):
                    return seq[idx]
                return None

            index_groups: list[list[int]] = []
            if (
                isinstance(raw_group_ids, Sequence)
                and not isinstance(raw_group_ids, (str, bytes))
                and len(raw_group_ids) == n
            ):
                buckets: dict[Any, list[int]] = {}
                for i, gid in enumerate(raw_group_ids):
                    buckets.setdefault(gid, []).append(i)
                index_groups = list(buckets.values())
            elif prompts is not None and len(prompt_list) == n:
                p_buckets: dict[str, list[int]] = {}
                for i, p in enumerate(prompt_list):
                    key = json.dumps(p, sort_keys=True, default=str) if not isinstance(p, str) else p
                    p_buckets.setdefault(key, []).append(i)
                for idxs in p_buckets.values():
                    if group_size is not None and len(idxs) > group_size:
                        for start in range(0, len(idxs), group_size):
                            index_groups.append(idxs[start : start + group_size])
                    else:
                        index_groups.append(idxs)
            elif group_size is not None:
                for start in range(0, n, group_size):
                    index_groups.append(list(range(start, min(start + group_size, n))))
            else:
                index_groups = [list(range(n))]

            payload_groups = [
                (
                    prompt_list[idxs[0]],
                    [completions[i] for i in idxs],
                    _item_at(answers, idxs[0]),
                    _item_at(rubrics, idxs[0]),
                )
                for idxs in index_groups
            ]
            results = judge.grade_groups_sync(payload_groups)

            fallback: float | None = math.nan if nan_on_error else None
            out: list[float | None] = [fallback] * n
            failed_groups = 0
            for idxs, res in zip(index_groups, results, strict=True):
                if not res.ok:
                    failed_groups += 1
                for pos, orig_idx in enumerate(idxs):
                    val = res.scores[pos] if pos < len(res.scores) else None
                    out[orig_idx] = fallback if val is None else float(val)

            log_metric = kwargs.get("log_metric")
            if callable(log_metric) and results:
                log_metric("group_judge/failed_frac", failed_groups / len(results))
                log_metric("group_judge/total_tokens", float(judge.accounting.total_tokens))
            return out

        safe_model = re.sub(r"[^a-zA-Z0-9_]+", "_", self.config.model).strip("_") or "model"
        reward.__name__ = f"group_judge_{safe_model}"
        reward.judge = judge  # type: ignore[attr-defined]
        reward.accounting = judge.accounting  # type: ignore[attr-defined]
        return reward


def group_judge_reward(
    spec: str,
    *,
    transport: TransportFn | None = None,
    group_size: int | None = None,
    nan_on_error: bool = False,
    spend_ledger: SpendLedger | None = None,
) -> Callable[..., list[float | None]]:
    """Construct a GRPO-compatible relative group reward callable from ``judge:group:<spec>``."""
    return GroupJudge.from_spec(
        spec, transport=transport, spend_ledger=spend_ledger
    ).as_reward_func(
        group_size=group_size,
        nan_on_error=nan_on_error,
    )


def _clean_spec_for_family(spec: str) -> str:
    """Strip query strings and normalize ``ollama:`` before delegating to ``compat._model_family``."""
    text = str(spec).strip()
    if "?" in text:
        text = text.split("?", 1)[0].strip()
    lower = text.lower()
    for prefix in ("judge:group:ollama:", "judge:ollama:", "ollama:"):
        if lower.startswith(prefix):
            return prefix[:-1] + "/" + text[len(prefix) :]
    return text


def _same_model_family(spec_a: str, spec_b: str) -> tuple[bool, str]:
    from actuator.recipes.compat import _model_family

    norm_a, fam_a = _model_family(_clean_spec_for_family(spec_a))
    norm_b, fam_b = _model_family(_clean_spec_for_family(spec_b))
    if not norm_a or not norm_b:
        return False, ""
    if norm_a == norm_b or (fam_a and fam_a == fam_b):
        return True, fam_a or norm_a
    return False, ""


def check_group_judge_compatibility(
    reward_spec: str,
    *,
    efficiency_weight: float = 0.0,
    verdict_judge_model: str | None = None,
    policy_model: str | None = None,
    has_deterministic_verifier: bool = False,
) -> Any:
    """Validate ``judge:group:<model>`` compatibility rules before training spend.

    Reuses :func:`actuator.recipes.compat._model_family` (defensively stripping ``?query``
    parameters first) and returns a :class:`actuator.recipes.stages.CompatReport`:

    - ``incompatible`` if ``efficiency_weight > 0`` (correctness gate undefined for relative scores).
    - ``incompatible`` if the group judge shares a model family with ``verdict_judge_model``.
    - ``incompatible`` if the group judge shares a model family with ``policy_model``
      (prevents self-judging reward collapse).
    - ``degraded`` (overridable) advisory if ``has_deterministic_verifier=True``.
    """
    if not isinstance(reward_spec, str) or not reward_spec.strip():
        raise ValueError("reward_spec must be a non-empty judge:group:<model> string")
    if isinstance(efficiency_weight, bool) or not math.isfinite(efficiency_weight) or efficiency_weight < 0.0:
        raise ValueError(
            f"efficiency_weight must be finite and >= 0.0, got {efficiency_weight!r}"
        )

    from actuator.recipes.stages import CompatFinding, CompatReport

    findings: list[CompatFinding] = []

    if efficiency_weight > 0.0:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="efficiency_shaper_with_group_judge",
                block_a="efficiency_shaper",
                block_b="judge_group",
                message=(
                    "Efficiency reward shaping (efficiency_weight > 0) cannot combine with "
                    "judge:group: relative group rewards because absolute correctness "
                    "(c >= 1.0) is undefined."
                ),
                remedy=(
                    "Set efficiency_weight: 0 when using judge:group:, or switch to a "
                    "deterministic verifier with binary or graded correctness."
                ),
            )
        )

    if verdict_judge_model and str(verdict_judge_model).strip():
        same_verdict, fam = _same_model_family(reward_spec, verdict_judge_model)
        if same_verdict:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="judge_group_same_family_as_verdict",
                    block_a="judge_group",
                    block_b="eval_harness",
                    message=(
                        f"Training group judge {reward_spec!r} shares model family {fam!r} "
                        f"with Verdict judge {verdict_judge_model!r}, allowing policy "
                        "optimization to overfit the evaluation grader."
                    ),
                    remedy=(
                        "Use a deterministic verifier or pick a Verdict judge from a "
                        "different model family than the training group judge."
                    ),
                )
            )

    if policy_model and str(policy_model).strip():
        same_policy, fam = _same_model_family(reward_spec, policy_model)
        if same_policy:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="judge_group_same_family_as_policy",
                    block_a="judge_group",
                    block_b="policy_model",
                    message=(
                        f"Training group judge {reward_spec!r} shares model family {fam!r} "
                        f"with policy model {policy_model!r}, risking self-judging reward "
                        "collapse."
                    ),
                    remedy=(
                        "Select a group judge from a different model family than the "
                        "policy being trained."
                    ),
                )
            )

    if has_deterministic_verifier:
        findings.append(
            CompatFinding(
                level="degraded",
                code="judge_group_with_deterministic_verifier",
                block_a="judge_group",
                block_b="deterministic_verifier",
                message=(
                    "judge:group: relative LLM judging is configured alongside an existing "
                    "deterministic verifier, adding judge variance and cost."
                ),
                remedy=(
                    "Use the deterministic verifier directly for training rewards and "
                    "reserve judge:group: for unverifiable rubric tasks."
                ),
                overridable=True,
                spec_label="Degraded (Caveat)",
            )
        )

    return CompatReport(findings=tuple(findings))
