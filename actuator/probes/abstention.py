"""Opt-in GracefulRL group-normalized abstention reward wrapper (pure stdlib, zero torch).

Rewards calibrated abstention over confident hallucination without letting the policy collapse
to 100% abstention:

- Each rollout in a group of size ``G`` is classified as ``"correct"``, ``"abstain"``, or
  ``"wrong"``.
- **Exact GracefulRL group-normalization invariant:** abstention credit is divided by
  ``(n_correct + n_abstain)`` in the group rather than paying a fixed constant fallback reward:

  .. code-block:: text

      r_correct = correct_reward                       (default 1.0)
      r_wrong   = wrong_reward                         (default 0.0)
      r_abstain = wrong_reward + abstention_scale * (correct_reward - wrong_reward)
                  / (n_correct + n_abstain)

  This guarantees:
  1. When uncertain (``n_correct == 0``), abstaining earns ``abstention_scale / n_abstain > 0``,
     strictly beating hallucination (``0.0``).
  2. As more rollouts abstain, per-rollout abstention reward monotonically diminishes as
     ``1 / n_abstain`` (total group abstention budget stays bounded by ``abstention_scale``),
     so collapsing to 100% abstention gets only ``abstention_scale / G`` and is strictly
     dominated by solving (``1.0``).
  3. Whenever any rollout solves the prompt, ``n_correct + n_abstain`` grows and pushes
     abstention reward further below ``correct_reward``.
"""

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


def detect_abstention(
    text: Any,
    *,
    markers: Sequence[str] | None = None,
) -> bool:
    """Return ``True`` when the final answer (outside ``<think>...</think>``) abstains.

    Internal deliberation inside ``<think>...</think>`` is stripped before checking so an
    uncertain chain of thought that still produces a final answer is not misclassified as an
    abstention. An unclosed ``<think>`` block (truncated reasoning) returns ``False``.
    """
    raw = completion_text(text)
    stripped = strip_think_block(raw)
    if stripped is None:
        return False
    norm = _normalize_text(stripped)
    if not norm:
        return False

    if markers is not None:
        for marker in markers:
            m = _normalize_text(str(marker))
            if m and m in norm:
                return True
        return False

    for tag in _EXPLICIT_ABSTAIN_TAGS:
        if tag in norm:
            return True

    # If the model explicitly boxed a concrete non-abstention answer, treat it as an attempt.
    boxed = _BOXED_RE.findall(norm)
    if boxed:
        inner = _normalize_text(boxed[-1])
        return inner in {"abstain", "unknown", "idk", "i don't know", "i do not know", "n/a"}

    return any(marker in norm for marker in DEFAULT_ABSTENTION_MARKERS)


def compute_graceful_group_rewards(
    outcomes: Sequence[str],
    *,
    abstention_scale: float = 0.5,
    correct_reward: float = 1.0,
    wrong_reward: float = 0.0,
) -> list[float]:
    """Compute GracefulRL group-normalized rewards for one rollout group of size ``G``.

    Every ``"abstain"`` rollout receives
    ``wrong_reward + abstention_scale * (correct_reward - wrong_reward) / (n_correct + n_abstain)``.
    """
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
            f"abstention_scale must lie strictly in (0, 1) so solving dominates abstaining, got {scale!r}."
        )

    normalized: list[str] = []
    for raw in outcomes:
        label = str(raw).strip().lower()
        if label not in _VALID_OUTCOMES:
            raise ValueError(
                f"Unknown outcome {raw!r}; expected one of {sorted(_VALID_OUTCOMES)}."
            )
        normalized.append(label)

    n_correct = sum(1 for item in normalized if item == "correct")
    n_abstain = sum(1 for item in normalized if item == "abstain")
    denom = n_correct + n_abstain
    abstain_rew = w_rew + scale * (c_rew - w_rew) / float(denom) if denom > 0 else w_rew

    rewards: list[float] = []
    for label in normalized:
        if label == "correct":
            rewards.append(c_rew)
        elif label == "abstain":
            rewards.append(abstain_rew)
        else:
            rewards.append(w_rew)
    return rewards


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
    total: int,
    *,
    group_size: int | None,
    prompts: Sequence[Any] | None,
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
        order: list[str] = []
        for idx, prompt in enumerate(prompts):
            key = repr(prompt)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(idx)
        return [groups[key] for key in order]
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
            raise TypeError(
                "base_reward must be a RolloutEnvironment or callable reward function."
            )

        # Validate scale/reward invariants upfront so misconfiguration fails immediately.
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
        """Return a TRL-compatible callable reward function."""
        return self

    def score_group(
        self,
        completions: Sequence[Any],
        base_scores: Sequence[float],
    ) -> list[float]:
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
            elif math.isnan(float(score)):
                continue
            elif float(score) >= self.correct_threshold:
                valid_indices.append(idx)
                valid_outcomes.append("correct")
            else:
                valid_indices.append(idx)
                valid_outcomes.append("wrong")

        if valid_outcomes:
            group_rewards = compute_graceful_group_rewards(
                valid_outcomes,
                abstention_scale=self.abstention_scale,
                correct_reward=self.correct_reward,
                wrong_reward=self.wrong_reward,
            )
            for idx, rew in zip(valid_indices, group_rewards):
                out[idx] = rew
        return out

    def _invoke_reward_fn(
        self,
        completions: list[Any],
        prompts: list[Any] | None,
        columns: Mapping[str, Any],
    ) -> Sequence[float]:
        """Invoke ``self._reward_fn`` respecting both ``(completions, **kw)`` and
        ``(prompts, completions, **kw)`` (e.g. ``rm:`` reward models) signatures."""
        try:
            sig = inspect.signature(self._reward_fn)
        except (TypeError, ValueError):
            return self._reward_fn(completions, prompts=prompts, **columns)

        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        comp_param = params.get("completions")
        prompt_param = params.get("prompts")
        has_completions_kw = (
            comp_param is not None and comp_param.kind != inspect.Parameter.POSITIONAL_ONLY
        )
        has_prompts_kw = (
            prompt_param is not None and prompt_param.kind != inspect.Parameter.POSITIONAL_ONLY
        )

        extra_kw: dict[str, Any] = (
            dict(columns) if has_var_kw else {k: v for k, v in columns.items() if k in params}
        )

        if has_completions_kw:
            call_kw = dict(extra_kw)
            call_kw["completions"] = completions
            if has_prompts_kw:
                if prompts is not None:
                    call_kw["prompts"] = prompts
                elif prompt_param is not None and prompt_param.default is inspect.Parameter.empty:
                    call_kw["prompts"] = [""] * len(completions)
                else:
                    call_kw["prompts"] = None
            elif has_var_kw and prompts is not None:
                call_kw["prompts"] = prompts
            return self._reward_fn(**call_kw)

        # Fallback for positional-only or custom-named first parameter (e.g. ``lambda comps, **_: ...``).
        if has_prompts_kw or has_var_kw:
            return self._reward_fn(completions, prompts=prompts, **extra_kw)
        return self._reward_fn(completions, **extra_kw)

    def __call__(
        self,
        completions: list[Any],
        prompts: list[Any] | None = None,
        **columns: Any,
    ) -> list[float]:
        if not completions:
            self.last_stats = GracefulGroupStats(
                total=0,
                n_correct=0,
                n_abstain=0,
                n_wrong=0,
                n_unscorable=0,
                abstention_rate=0.0,
                mean_reward=0.0,
            )
            return []

        raw_scores = [float(s) for s in self._invoke_reward_fn(completions, prompts, columns)]
        if len(raw_scores) != len(completions):
            raise ValueError(
                f"Wrapped reward returned {len(raw_scores)} scores for {len(completions)} completions."
            )

        groups = _group_indices(len(completions), group_size=self.group_size, prompts=prompts)
        final_rewards = [0.0] * len(completions)
        n_correct = 0
        n_abstain = 0
        n_wrong = 0
        n_unscorable = 0

        for indices in groups:
            grp_comps = [completions[i] for i in indices]
            grp_scores = [raw_scores[i] for i in indices]
            grp_rewards = self.score_group(grp_comps, grp_scores)
            for idx, comp, raw_s, rew in zip(indices, grp_comps, grp_scores, grp_rewards):
                final_rewards[idx] = rew
                if detect_abstention(comp, markers=self.markers):
                    n_abstain += 1
                elif math.isnan(raw_s):
                    n_unscorable += 1
                elif raw_s >= self.correct_threshold:
                    n_correct += 1
                else:
                    n_wrong += 1

        finite_rewards = [r for r in final_rewards if not math.isnan(r)]
        mean_rew = sum(finite_rewards) / len(finite_rewards) if finite_rewards else 0.0
        self.last_stats = GracefulGroupStats(
            total=len(completions),
            n_correct=n_correct,
            n_abstain=n_abstain,
            n_wrong=n_wrong,
            n_unscorable=n_unscorable,
            abstention_rate=n_abstain / len(completions),
            mean_reward=mean_rew,
        )
        return final_rewards
