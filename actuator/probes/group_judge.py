"""Position-debiased relative group LLM judge (``judge:group:<model>``) for GRPO."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.audit.spend import SpendError, SpendLedger
from actuator.eval.providers import _same_model_family, mask_pii_and_secrets
from actuator.probes.envs.base import completion_text, strip_think_block
from actuator.probes.judge import (
    JudgeAccounting,
    JudgeConfig,
    JudgeUsage,
    TransportFn,
    _clamp_unit,
    _extract_choice_text,
    _extract_json_dict,
    _format_prompt_text,
    _JudgeClientMixin,
    _parse_ratio_or_number,
    _run_coro_sync,
    _stdlib_post_json,
    parse_judge_spec,
    render_rubric_prompt,
)

__all__ = [
    "DEFAULT_GROUP_RUBRIC",
    "GroupJudge",
    "GroupJudgeConfig",
    "GroupJudgeResult",
    "_same_model_family",
    "build_group_permutations",
    "check_group_judge_compatibility",
    "group_judge_reward",
    "parse_group_judge_spec",
    "parse_group_scores",
]

DEFAULT_GROUP_MAX_TOKENS = 512
DEFAULT_GROUP_RUBRIC = (
    "You are a strict, impartial comparative grader evaluating {count} candidate responses to the same prompt.\n"
    "Compare all candidates side by side and assign each candidate a score on a continuous scale from 0.0 "
    "(completely wrong/unhelpful) to 1.0 (completely accurate and satisfies all instructions). Relative differences "
    "should reflect genuine quality differences.\n{rubric_section}\nPrompt:\n{prompt}\n{reference_section}\n"
    "Candidate responses:\n{candidates}\n\n"
    "Respond with a JSON object only, containing exactly {count} float scores in candidate order 1..{count}: "
    '{{"scores": [<float 0.0..1.0>, ...], "reason": "<brief comparative justification>"}}.'
)


@dataclass
class GroupJudgeConfig(JudgeConfig):
    """Configuration for :class:`GroupJudge` extending :class:`JudgeConfig`."""

    max_tokens: int = DEFAULT_GROUP_MAX_TOKENS
    num_permutations: int = 2

    def __post_init__(self) -> None:
        if isinstance(self.num_permutations, bool) or self.num_permutations < 2:
            raise ValueError(
                (
                    "judge:group: permutations must be an integer >= 2 for position "
                    f"debiasing, got {self.num_permutations!r}"
                )
            )
        if self.provider_kind == "cli":
            raise ValueError(
                "judge:group: does not support local CLI providers ('cli:...'). Use an OpenAI-compatible HTTP endpoint "
                "(judge:group:gpt-4o-mini, judge:group:ollama/..., judge:group:vllm/...) or Anthropic (judge:group:anthropic/<model>)."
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
    """Parse ``judge:group:<model>[@http(s)://...][?rubric=...&permutations=...]``."""
    raw = spec.strip()
    if not raw.startswith("judge:group:"):
        raise ValueError(f"Group judge spec must start with 'judge:group:<model>'; got {spec!r}")
    inner = raw.removeprefix("judge:group:").strip()
    if not inner:
        raise ValueError(
            "judge:group: is followed by no model. Name one such as judge:group:gpt-4o-mini"
        )

    num_permutations = 2
    explicit_max_tokens = False
    explicit_api_key_env = False
    if "?" in inner:
        target, query = inner.split("?", 1)
        forwarded: list[tuple[str, str]] = []
        for raw_key, raw_val in urllib.parse.parse_qsl(query, keep_blank_values=False):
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
                        (
                            f"judge:group: {key} must be >= 2 for position debiasing, got "
                            f"{num_permutations}"
                        )
                    )
            else:
                explicit_max_tokens = explicit_max_tokens or (key == "max_tokens")
                explicit_api_key_env = explicit_api_key_env or (key == "api_key_env")
                forwarded.append((key, val))
        rebuilt = urllib.parse.urlencode(forwarded)
        delegate_spec = (
            f"judge:{target.strip()}?{rebuilt}" if rebuilt else f"judge:{target.strip()}"
        )
    else:
        delegate_spec = f"judge:{inner}"

    base_cfg = parse_judge_spec(delegate_spec)
    if base_cfg.provider_kind == "cli":
        raise ValueError("judge:group: does not support local CLI providers ('cli:...').")
    api_key_env = (
        "ANTHROPIC_API_KEY"
        if (base_cfg.provider_kind == "anthropic" and not explicit_api_key_env)
        else base_cfg.api_key_env
    )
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
    group_size: int, num_permutations: int, *, seed_key: str = ""
) -> list[tuple[int, ...]]:
    """Generate deterministic position-debiased permutations for ``group_size`` candidates."""
    if group_size < 0:
        raise ValueError(f"group_size must be >= 0, got {group_size}")
    if group_size <= 1:
        return [] if group_size == 0 else [(0,)]
    if num_permutations < 2:
        raise ValueError(f"num_permutations must be >= 2, got {num_permutations}")

    target = min(
        num_permutations, math.factorial(group_size) if group_size <= 8 else num_permutations
    )
    forward = tuple(range(group_size))
    perms: list[tuple[int, ...]] = [forward, tuple(reversed(forward))]
    seen: set[tuple[int, ...]] = set(perms)
    if target <= 2:
        return perms[:target]

    seed_int = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:8], "big")
    base_shift = (seed_int % (group_size - 1)) + 1

    def _add_pair(cand: tuple[int, ...]) -> None:
        for variant in (cand, tuple(reversed(cand))):
            if len(perms) < target and variant not in seen:
                perms.append(variant)
                seen.add(variant)

    for step in range(group_size - 1):
        if len(perms) >= target:
            break
        shift = ((base_shift - 1 + step) % (group_size - 1)) + 1
        _add_pair(tuple((i + shift) % group_size for i in range(group_size)))

    rng = random.Random(seed_int)
    for _ in range(target * 32):
        if len(perms) >= target:
            break
        cand = list(forward)
        rng.shuffle(cand)
        _add_pair(tuple(cand))
    return perms


def _parse_unit_score(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return _clamp_unit(float(raw))
    return _parse_ratio_or_number(raw) if isinstance(raw, str) else None


def _parse_score_mapping(raw_map: Mapping[Any, Any], expected_count: int) -> list[float] | None:
    if len(raw_map) != expected_count:
        return None
    norm = {str(k).strip().lower(): v for k, v in raw_map.items()}
    schemes = (
        [str(i) for i in range(1, expected_count + 1)],
        [f"candidate_{i}" for i in range(1, expected_count + 1)],
        [f"candidate {i}" for i in range(1, expected_count + 1)],
        [f"response_{i}" for i in range(1, expected_count + 1)],
        [f"response {i}" for i in range(1, expected_count + 1)],
        [str(i) for i in range(expected_count)],
    )
    for keys in schemes:
        if all(k in norm for k in keys):
            vals = [_parse_unit_score(norm[k]) for k in keys]
            return None if any(v is None for v in vals) else [v for v in vals if v is not None]
    return None


def _parse_candidate_objects(items: Sequence[Any], expected_count: int) -> list[float] | None:
    if len(items) != expected_count:
        return None
    indexed: dict[int, float] = {}
    for item in items:
        if not isinstance(item, Mapping):
            return None
        raw_id = next(
            (item[k] for k in ("id", "candidate", "index") if item.get(k) is not None), None
        )
        if isinstance(raw_id, bool) or raw_id is None:
            return None
        try:
            cid = int(str(raw_id).strip().removeprefix("candidate_").removeprefix("response_"))
        except ValueError:
            return None
        raw_score = next(
            (item[k] for k in ("score", "rating", "reward") if item.get(k) is not None), None
        )
        score = _parse_unit_score(raw_score)
        if score is None:
            return None
        indexed[cid] = score
    for start in (1, 0):
        if set(indexed) == set(range(start, start + expected_count)):
            return [indexed[i] for i in range(start, start + expected_count)]
    return None


def parse_group_scores(content: str | None, expected_count: int) -> tuple[list[float] | None, str]:
    """Parse exactly ``expected_count`` scores in ``[0.0, 1.0]`` from a group judge reply."""
    if expected_count < 1:
        raise ValueError(f"expected_count must be >= 1, got {expected_count}")
    cleaned = strip_think_block(content or "")
    if not cleaned:
        return None, ""
    obj = _extract_json_dict(cleaned)
    if obj is None:
        return None, cleaned
    reason = str(obj.get("reason") or obj.get("reasoning") or obj.get("explanation") or "")
    for key in ("scores", "ratings", "rewards"):
        if key in obj:
            raw = obj[key]
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                if len(raw) != expected_count:
                    return None, reason
                vals = [_parse_unit_score(e) for e in raw]
                return (
                    None if any(v is None for v in vals) else [v for v in vals if v is not None]
                ), reason
            return (
                _parse_score_mapping(raw, expected_count) if isinstance(raw, Mapping) else None
            ), reason
    for key in ("candidates", "results", "responses"):
        raw_list = obj.get(key)
        if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
            return _parse_candidate_objects(raw_list, expected_count), reason
    return None, reason


class GroupJudge(_JudgeClientMixin):
    """Position-debiased comparative LLM judge over prompt rollout groups."""

    config: GroupJudgeConfig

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

    def build_messages(
        self,
        *,
        prompt: Any,
        ordered_completions: Sequence[Any],
        answer: Any = None,
        rubric: str | None = None,
    ) -> list[dict[str, str]]:
        eff_rubric = rubric if rubric is not None else self.config.rubric
        p_str = _format_prompt_text(prompt)
        a_str = "" if answer is None else str(answer)
        candidates = "\n\n".join(
            f"### Candidate {slot}\n{completion_text(c)}"
            for slot, c in enumerate(ordered_completions, 1)
        )
        user_content = render_rubric_prompt(
            self.config.prompt_template or DEFAULT_GROUP_RUBRIC,
            {
                "count": str(len(ordered_completions)),
                "prompt": p_str,
                "question": p_str,
                "candidates": candidates,
                "answer": a_str,
                "reference": a_str,
                "rubric": eff_rubric or "",
                "rubric_section": f"\nGrading rubric:\n{eff_rubric}\n" if eff_rubric else "",
                "reference_section": f"\nReference answer:\n{a_str}\n" if a_str else "",
            },
        )
        msgs: list[dict[str, str]] = []
        if self.config.system_prompt:
            sys_c = (
                mask_pii_and_secrets(self.config.system_prompt)[0]
                if self.config.mask_pii
                else self.config.system_prompt
            )
            msgs.append({"role": "system", "content": sys_c})
        if self.config.mask_pii:
            user_content, _ = mask_pii_and_secrets(user_content)
        msgs.append({"role": "user", "content": user_content})
        return msgs

    async def _grade_one_permutation(
        self,
        *,
        prompt: Any,
        completions: Sequence[Any],
        perm: tuple[int, ...],
        answer: Any = None,
        rubric: str | None = None,
    ) -> tuple[list[float] | None, str, str, JudgeUsage, str | None, int]:
        payload = {
            "model": self.config.model,
            "messages": self.build_messages(
                prompt=prompt,
                ordered_completions=[completions[i] for i in perm],
                answer=answer,
                rubric=rubric,
            ),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        parsed_holder: list[tuple[list[float] | None, str]] = []

        def _parse_group_cb(text: str) -> tuple[list[float] | None, str]:
            res = parse_group_scores(text, len(perm))
            parsed_holder[:] = [res]
            return res

        try:
            response, retries = await asyncio.to_thread(
                self._call_with_retries_sync,
                payload,
                ledger=self._resolve_spend_ledger(),
                on_response=_parse_group_cb,
            )
        except SpendError:
            raise
        except Exception as exc:
            usage = JudgeUsage()
            self.accounting.record(usage=usage, ok=False, retries=self.config.max_retries)
            return None, "", "", usage, f"{type(exc).__name__}: {exc}", self.config.max_retries

        usage = self._extract_usage(response)
        raw_text = _extract_choice_text(response)
        displayed, reasoning = (
            parsed_holder[0] if parsed_holder else parse_group_scores(raw_text, len(perm))
        )
        if displayed is None:
            self.accounting.record(usage=usage, ok=False, parse_failed=True, retries=retries)
            return (
                None,
                raw_text,
                reasoning,
                usage,
                f"unparseable group judge scores: {raw_text[:120]!r}",
                retries,
            )

        unpermuted = [0.0] * len(perm)
        for slot, orig_idx in enumerate(perm):
            unpermuted[orig_idx] = displayed[slot]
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
        count = len(completions)
        if count == 0:
            return GroupJudgeResult(scores=[])
        perms = build_group_permutations(
            count, self.config.num_permutations, seed_key=_format_prompt_text(prompt)
        )
        sem = _semaphore or asyncio.Semaphore(max(1, self.config.max_concurrency))

        async def _bounded(
            perm: tuple[int, ...],
        ) -> tuple[list[float] | None, str, str, JudgeUsage, str | None, int]:
            async with sem:
                return await self._grade_one_permutation(
                    prompt=prompt, completions=completions, perm=perm, answer=answer, rubric=rubric
                )

        outcomes = list(await asyncio.gather(*(_bounded(p) for p in perms)))
        perm_scores = []
        raw_texts = []
        reasonings = []
        errors = []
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
        valid = [ps for ps in perm_scores if ps is not None]
        averaged: list[float | None] = [
            sum(ps[i] for ps in valid) / float(len(valid)) for i in range(count)
        ]
        return GroupJudgeResult(
            averaged, perms, perm_scores, raw_texts, reasonings, total_usage, None, total_retries
        )

    def grade_group_sync(
        self,
        *,
        prompt: Any,
        completions: Sequence[Any],
        answer: Any = None,
        rubric: str | None = None,
    ) -> GroupJudgeResult:
        return _run_coro_sync(
            self.grade_group(prompt=prompt, completions=completions, answer=answer, rubric=rubric)
        )

    async def grade_groups(
        self, groups: Sequence[tuple[Any, Sequence[Any], Any, str | None]]
    ) -> list[GroupJudgeResult]:
        sem = asyncio.Semaphore(max(1, self.config.max_concurrency))
        return list(
            await asyncio.gather(
                *(
                    self.grade_group(prompt=p, completions=c, answer=a, rubric=r, _semaphore=sem)
                    for p, c, a, r in groups
                )
            )
        )

    def grade_groups_sync(
        self, groups: Sequence[tuple[Any, Sequence[Any], Any, str | None]]
    ) -> list[GroupJudgeResult]:
        return _run_coro_sync(self.grade_groups(groups))

    def as_reward_func(
        self, *, group_size: int | None = None, nan_on_error: bool = False
    ) -> Callable[..., list[float | None]]:
        if group_size is not None and (isinstance(group_size, bool) or group_size < 1):
            raise ValueError(f"group_size must be >= 1 when specified, got {group_size!r}")
        judge = self

        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **kwargs: Any
        ) -> list[float | None]:
            n = len(completions)
            if n == 0:
                return []
            p_list = list(prompts) if prompts is not None else [""] * n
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
            raw_gids = (
                kwargs.get("group_id")
                if kwargs.get("group_id") is not None
                else kwargs.get("group_ids")
            )

            def _at(seq: Any, idx: int) -> Any:
                return (
                    seq[idx]
                    if (
                        isinstance(seq, Sequence)
                        and not isinstance(seq, (str, bytes))
                        and idx < len(seq)
                    )
                    else None
                )

            index_groups = _partition_group_indices(
                n, p_list if prompts is not None else None, raw_gids, group_size
            )
            results = judge.grade_groups_sync(
                [
                    (
                        p_list[idxs[0]],
                        [completions[i] for i in idxs],
                        _at(ans, idxs[0]),
                        _at(rub, idxs[0]),
                    )
                    for idxs in index_groups
                ]
            )
            fallback: float | None = math.nan if nan_on_error else None
            out: list[float | None] = [fallback] * n
            failed = 0
            for idxs, res in zip(index_groups, results, strict=True):
                failed += int(not res.ok)
                for pos, orig in enumerate(idxs):
                    val = res.scores[pos] if pos < len(res.scores) else None
                    out[orig] = fallback if val is None else float(val)
            log_metric = kwargs.get("log_metric")
            if callable(log_metric) and results:
                log_metric("group_judge/failed_frac", failed / len(results))
                log_metric("group_judge/total_tokens", float(judge.accounting.total_tokens))
            return out

        safe = re.sub(r"[^a-zA-Z0-9_]+", "_", self.config.model).strip("_") or "model"
        reward.__name__ = f"group_judge_{safe}"
        setattr(reward, "judge", judge)
        setattr(reward, "accounting", judge.accounting)
        return reward


def _partition_group_indices(
    n: int, prompts: list[Any] | None, raw_gids: Any, group_size: int | None
) -> list[list[int]]:
    if (
        isinstance(raw_gids, Sequence)
        and not isinstance(raw_gids, (str, bytes))
        and len(raw_gids) == n
    ):
        buckets: dict[Any, list[int]] = {}
        for i, gid in enumerate(raw_gids):
            buckets.setdefault(gid, []).append(i)
        return list(buckets.values())
    if prompts is not None and len(prompts) == n:
        p_buckets: dict[str, list[int]] = {}
        for i, p in enumerate(prompts):
            p_buckets.setdefault(
                p if isinstance(p, str) else json.dumps(p, sort_keys=True, default=str), []
            ).append(i)
        groups: list[list[int]] = []
        for idxs in p_buckets.values():
            if group_size is not None and len(idxs) > group_size:
                groups.extend(idxs[s : s + group_size] for s in range(0, len(idxs), group_size))
            else:
                groups.append(idxs)
        return groups
    if group_size is not None:
        return [list(range(s, min(s + group_size, n))) for s in range(0, n, group_size)]
    return [list(range(n))]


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


def check_group_judge_compatibility(
    reward_spec: str,
    *,
    efficiency_weight: float = 0.0,
    verdict_judge_model: str | None = None,
    policy_model: str | None = None,
    has_deterministic_verifier: bool = False,
) -> Any:
    """Validate ``judge:group:<model>`` compatibility rules before training spend."""
    if not isinstance(reward_spec, str) or not reward_spec.strip():
        raise ValueError("reward_spec must be a non-empty judge:group:<model> string")
    if (
        isinstance(efficiency_weight, bool)
        or not math.isfinite(efficiency_weight)
        or efficiency_weight < 0.0
    ):
        raise ValueError(f"efficiency_weight must be finite and >= 0.0, got {efficiency_weight!r}")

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
                    "judge:group: relative group rewards because absolute correctness (c >= "
                    "1.0) is undefined."
                ),
                remedy=(
                    "Set efficiency_weight: 0 when using judge:group:, or switch to a "
                    "deterministic verifier with binary or graded correctness."
                ),
            )
        )
    if verdict_judge_model and str(verdict_judge_model).strip():
        same_v, fam = _same_model_family(reward_spec, verdict_judge_model)
        if same_v:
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
        same_p, fam = _same_model_family(reward_spec, policy_model)
        if same_p:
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
                        "Select a group judge from a different model family than the policy "
                        "being trained."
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
