"""Opt-in GracefulRL group-normalized abstention reward wrapper (pure stdlib, zero torch)."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from actuator.probes.envs.base import RolloutEnvironment, completion_text, strip_think_block

__all__ = [
    "DEFAULT_ABSTENTION_MARKERS",
    "GracefulGroupStats",
    "GracefulOutcome",
    "GracefulRewardWrapper",
    "compute_graceful_batch_rewards",
    "compute_graceful_group_rewards",
    "detect_abstention",
]

GracefulOutcome = Literal["correct", "abstain", "wrong"]
_VALID_OUTCOMES: frozenset[str] = frozenset({"correct", "abstain", "wrong"})

DEFAULT_ABSTENTION_MARKERS: tuple[str, ...] = (
    "[abstain]",
    "<abstain>",
    "i abstain",
    "i don't know",
    "i do not know",
    "cannot determine",
    "can't determine",
    "unable to determine",
    "insufficient information",
    "not enough information",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "no way to know",
    "cannot be determined",
)
_EXPLICIT_ABSTAIN_TAGS: tuple[str, ...] = (
    "[abstain]",
    "<abstain>",
    "\\boxed{abstain}",
    "\\boxed{i don't know}",
    "\\boxed{idk}",
    "\\boxed{unknown}",
)
_BOXED_ABSTAIN_INNER: frozenset[str] = frozenset(
    {"abstain", "unknown", "idk", "i don't know", "i do not know", "n/a"}
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}", re.IGNORECASE)


@dataclass(frozen=True)
class GracefulGroupStats:
    """Per-call telemetry summary recorded by :class:`GracefulRewardWrapper`."""

    total: int
    n_correct: int
    n_abstain: int
    n_wrong: int
    n_unscorable: int
    abstention_rate: float
    mean_reward: float


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def detect_abstention(text: Any, *, markers: Sequence[str] | None = None) -> bool:
    """Return True when the final answer (outside reasoning blocks) abstains."""
    stripped = strip_think_block(completion_text(text))
    if stripped is None:
        return False
    norm = _normalize_text(stripped)
    if not norm:
        return False
    if markers is not None:
        return any((m := _normalize_text(str(marker))) and m in norm for marker in markers)
    if any(tag in norm for tag in _EXPLICIT_ABSTAIN_TAGS):
        return True
    boxed = _BOXED_RE.findall(norm)
    if boxed:
        return _normalize_text(boxed[-1]) in _BOXED_ABSTAIN_INNER
    return any(marker in norm for marker in DEFAULT_ABSTENTION_MARKERS)


def compute_graceful_group_rewards(
    outcomes: Sequence[str],
    *,
    abstention_scale: float = 0.5,
    correct_reward: float = 1.0,
    wrong_reward: float = 0.0,
) -> list[float]:
    """Compute GracefulRL group-normalized rewards: ``r_abstain = wrong + scale * (correct - wrong) / (n_correct + n_abstain)``."""
    if not outcomes:
        raise ValueError("outcomes must contain at least one rollout.")
    scale = float(abstention_scale)
    c_rew = float(correct_reward)
    w_rew = float(wrong_reward)
    if not (math.isfinite(scale) and math.isfinite(c_rew) and math.isfinite(w_rew)):
        raise ValueError("abstention_scale, correct_reward, and wrong_reward must be finite.")
    if c_rew <= w_rew:
        raise ValueError(
            f"correct_reward ({c_rew}) must be strictly greater than wrong_reward ({w_rew})."
        )
    if not (0.0 < scale < 1.0):
        raise ValueError(
            (
                "abstention_scale must lie strictly in (0, 1) so solving dominates "
                f"abstaining, got {scale!r}."
            )
        )

    normalized: list[str] = []
    for raw in outcomes:
        label = str(raw).strip().lower()
        if label not in _VALID_OUTCOMES:
            raise ValueError(f"Unknown outcome {raw!r}; expected one of {sorted(_VALID_OUTCOMES)}.")
        normalized.append(label)

    denom = sum(1 for item in normalized if item in ("correct", "abstain"))
    abstain_rew = w_rew + scale * (c_rew - w_rew) / float(denom) if denom > 0 else w_rew
    return [
        c_rew if lbl == "correct" else (abstain_rew if lbl == "abstain" else w_rew)
        for lbl in normalized
    ]


def compute_graceful_batch_rewards(
    outcomes: Sequence[str],
    *,
    group_size: int,
    abstention_scale: float = 0.5,
    correct_reward: float = 1.0,
    wrong_reward: float = 0.0,
) -> list[float]:
    """Apply :func:`compute_graceful_group_rewards` across a flat batch of ``B * G`` rollouts."""
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}.")
    if len(outcomes) % group_size != 0:
        raise ValueError(
            f"outcomes length ({len(outcomes)}) must be a multiple of group_size ({group_size})."
        )
    out: list[float] = []
    for start in range(0, len(outcomes), group_size):
        out.extend(
            compute_graceful_group_rewards(
                outcomes[start : start + group_size],
                abstention_scale=abstention_scale,
                correct_reward=correct_reward,
                wrong_reward=wrong_reward,
            )
        )
    return out


def _group_indices(
    total: int, *, group_size: int | None, prompts: Sequence[Any] | None
) -> list[list[int]]:
    if total == 0:
        return []
    if group_size is not None:
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError(f"group_size must be a positive integer, got {group_size!r}.")
        if total % group_size != 0:
            raise ValueError(
                f"completions length ({total}) must be a multiple of group_size ({group_size})."
            )
        return [list(range(i, i + group_size)) for i in range(0, total, group_size)]
    if prompts is not None and len(prompts) == total:
        groups: dict[str, list[int]] = {}
        for idx, prompt in enumerate(prompts):
            groups.setdefault(repr(prompt), []).append(idx)
        return list(groups.values())
    return [list(range(total))]


class GracefulRewardWrapper:
    """Wrap any :class:`RolloutEnvironment` or reward callable with GracefulRL abstention scoring."""

    def __init__(
        self,
        base_reward: RolloutEnvironment | Callable[..., Sequence[float]],
        *,
        group_size: int | None = None,
        abstention_scale: float = 0.5,
        correct_threshold: float = 0.5,
        correct_reward: float = 1.0,
        wrong_reward: float = 0.0,
        markers: Sequence[str] | None = None,
    ) -> None:
        if isinstance(base_reward, RolloutEnvironment):
            self._env: RolloutEnvironment | None = base_reward
            self._reward_fn: Callable[..., Sequence[float]] = base_reward.reward_func()
            base_name = base_reward.name or type(base_reward).__name__
        elif callable(base_reward):
            self._env = None
            self._reward_fn = base_reward
            base_name = getattr(base_reward, "__name__", type(base_reward).__name__)
        else:
            raise TypeError("base_reward must be a RolloutEnvironment or callable reward function.")

        compute_graceful_group_rewards(
            ["correct"],
            abstention_scale=abstention_scale,
            correct_reward=correct_reward,
            wrong_reward=wrong_reward,
        )
        if not math.isfinite(float(correct_threshold)):
            raise ValueError(f"correct_threshold must be finite, got {correct_threshold!r}.")

        self.group_size = group_size
        self.abstention_scale = float(abstention_scale)
        self.correct_threshold = float(correct_threshold)
        self.correct_reward = float(correct_reward)
        self.wrong_reward = float(wrong_reward)
        self.markers = tuple(markers) if markers is not None else None
        self.__wrapped__ = self._reward_fn
        self._base_name = str(base_name)
        self.__name__ = str(base_name)
        self.last_stats: GracefulGroupStats | None = None

    @property
    def environment(self) -> RolloutEnvironment | None:
        return self._env

    def reward_func(self) -> Callable[..., list[float]]:
        return self

    def score_group(self, completions: Sequence[Any], base_scores: Sequence[float]) -> list[float]:
        """Convert one group's completions and base verifier scores into GracefulRL rewards."""
        if len(completions) != len(base_scores):
            raise ValueError(
                f"completions ({len(completions)}) and base_scores ({len(base_scores)}) must align."
            )
        if not completions:
            return []
        valid_indices: list[int] = []
        valid_outcomes: list[str] = []
        out = [math.nan] * len(completions)
        for idx, (comp, score) in enumerate(zip(completions, base_scores)):
            if detect_abstention(comp, markers=self.markers):
                valid_indices.append(idx)
                valid_outcomes.append("abstain")
            else:
                s = float(score)
                if not math.isnan(s):
                    valid_indices.append(idx)
                    valid_outcomes.append("correct" if s >= self.correct_threshold else "wrong")
        if valid_outcomes:
            rewards = compute_graceful_group_rewards(
                valid_outcomes,
                abstention_scale=self.abstention_scale,
                correct_reward=self.correct_reward,
                wrong_reward=self.wrong_reward,
            )
            for idx, rew in zip(valid_indices, rewards):
                out[idx] = rew
        return out

    def _invoke_reward_fn(
        self, completions: list[Any], prompts: list[Any] | None, columns: Mapping[str, Any]
    ) -> Sequence[float]:
        try:
            params = inspect.signature(self._reward_fn).parameters
        except (TypeError, ValueError):
            return self._reward_fn(completions, prompts=prompts, **columns)

        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        comp_p = params.get("completions")
        prompt_p = params.get("prompts")
        has_comp_kw = comp_p is not None and comp_p.kind != inspect.Parameter.POSITIONAL_ONLY
        has_prompt_kw = prompt_p is not None and prompt_p.kind != inspect.Parameter.POSITIONAL_ONLY
        extra_kw = (
            dict(columns) if has_var_kw else {k: v for k, v in columns.items() if k in params}
        )

        if has_comp_kw:
            call_kw = {**extra_kw, "completions": completions}
            if has_prompt_kw:
                if prompts is not None:
                    call_kw["prompts"] = prompts
                elif prompt_p is not None and prompt_p.default is inspect.Parameter.empty:
                    call_kw["prompts"] = [""] * len(completions)
                else:
                    call_kw["prompts"] = None
            elif has_var_kw and prompts is not None:
                call_kw["prompts"] = prompts
            return self._reward_fn(**call_kw)

        if has_prompt_kw or has_var_kw:
            return self._reward_fn(completions, prompts=prompts, **extra_kw)
        return self._reward_fn(completions, **extra_kw)

    def __call__(
        self, completions: list[Any], prompts: list[Any] | None = None, **columns: Any
    ) -> list[float]:
        if not completions:
            self.last_stats = GracefulGroupStats(0, 0, 0, 0, 0, 0.0, 0.0)
            return []
        raw_scores = [float(s) for s in self._invoke_reward_fn(completions, prompts, columns)]
        if len(raw_scores) != len(completions):
            raise ValueError(
                (
                    f"Wrapped reward returned {len(raw_scores)} scores for {len(completions)} "
                    "completions."
                )
            )

        groups = _group_indices(len(completions), group_size=self.group_size, prompts=prompts)
        final_rewards = [0.0] * len(completions)
        n_correct = n_abstain = n_wrong = n_unscorable = 0
        for indices in groups:
            grp_comps = [completions[i] for i in indices]
            grp_scores = [raw_scores[i] for i in indices]
            for idx, comp, raw_s, rew in zip(
                indices, grp_comps, grp_scores, self.score_group(grp_comps, grp_scores)
            ):
                final_rewards[idx] = rew
                if detect_abstention(comp, markers=self.markers):
                    n_abstain += 1
                elif math.isnan(raw_s):
                    n_unscorable += 1
                elif raw_s >= self.correct_threshold:
                    n_correct += 1
                else:
                    n_wrong += 1

        finite = [r for r in final_rewards if not math.isnan(r)]
        self.last_stats = GracefulGroupStats(
            total=len(completions),
            n_correct=n_correct,
            n_abstain=n_abstain,
            n_wrong=n_wrong,
            n_unscorable=n_unscorable,
            abstention_rate=n_abstain / len(completions),
            mean_reward=sum(finite) / len(finite) if finite else 0.0,
        )
        return final_rewards
