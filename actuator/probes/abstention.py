"""Abstention-aware group reward wrapper (GracefulRL)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.probes.envs.base import RolloutEnvironment, completion_text, strip_think_block
from actuator.probes.group_judge import group_rows
from actuator.probes.rubrics import _call_reward_fn

_MARKERS = (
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
_BOXED = frozenset({"abstain", "unknown", "idk", "i don't know", "i do not know", "n/a"})
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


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


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def detect_abstention(completion: Any, *, markers: Sequence[str] | None = None) -> bool:
    text = _plain(strip_think_block(completion_text(completion)) or "")
    if markers is None and "[abstain]" not in text and "<abstain>" not in text:
        boxed = _BOXED_RE.findall(text)
        if boxed:
            return boxed[-1].strip() in _BOXED or any(
                w in _BOXED - {"i do not know", "n/a"} for w in boxed
            )
    return any(m in text for m in (_plain(x) for x in (markers or _MARKERS)) if m)


class GracefulRewardWrapper:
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
        if not isinstance(base_reward, RolloutEnvironment) and not callable(base_reward):
            raise TypeError("base_reward must be a RolloutEnvironment or callable reward function.")
        if not all(map(math.isfinite, (correct_threshold, correct_reward, wrong_reward))) or (
            correct_reward <= wrong_reward
        ):
            raise ValueError(
                "correct_reward must be finite and strictly greater than wrong_reward."
            )
        if not 0.0 < abstention_scale < 1.0:
            raise ValueError(f"abstention_scale must lie in (0, 1), got {abstention_scale!r}.")
        if group_size is not None and (type(group_size) is not int or group_size < 1):
            raise ValueError(f"group_size must be a positive integer, got {group_size!r}.")
        is_env = isinstance(base_reward, RolloutEnvironment)
        self._env: RolloutEnvironment | None = base_reward if is_env else None
        self._reward = base_reward.reward_func() if is_env else base_reward
        self.__wrapped__ = self._reward
        self.__name__ = (
            base_reward.name or type(base_reward).__name__
            if is_env
            else getattr(base_reward, "__name__", type(base_reward).__name__)
        )
        self.group_size = group_size
        self.abstention_scale = abstention_scale
        self.correct_threshold = correct_threshold
        self.correct_reward = correct_reward
        self.wrong_reward = wrong_reward
        self.markers = markers
        self.last_stats: GracefulGroupStats | None = None

    @property
    def environment(self) -> RolloutEnvironment | None:
        return self._env

    def reward_func(self) -> Callable[..., list[float]]:
        return self

    def _outcome(self, completion: Any, score: float) -> str | None:
        if detect_abstention(completion, markers=self.markers):
            return "abstain"
        if math.isnan(score):
            return None
        return "correct" if score >= self.correct_threshold else "wrong"

    def _pay(self, outcomes: Sequence[str | None]) -> list[float]:
        sharing = max(1, outcomes.count("correct") + outcomes.count("abstain"))
        abstain = (
            self.wrong_reward
            + self.abstention_scale * (self.correct_reward - self.wrong_reward) / sharing
        )
        table = {
            None: math.nan,
            "correct": self.correct_reward,
            "wrong": self.wrong_reward,
            "abstain": abstain,
        }
        return [table[o] for o in outcomes]

    def score_group(self, completions: Sequence[Any], base_scores: Sequence[float]) -> list[float]:
        return self._pay(
            [self._outcome(c, s) for c, s in zip(completions, base_scores, strict=True)]
        )

    def __call__(
        self, completions: list[Any], prompts: list[Any] | None = None, **columns: Any
    ) -> list[float]:
        total = len(completions)
        size = self.group_size
        if size is None:
            groups: Sequence[Sequence[int]] = group_rows(total, prompts, None)
        elif total % size:
            raise ValueError(
                f"completions length ({total}) must be a multiple of group_size ({size})."
            )
        else:
            groups = [range(start, start + size) for start in range(0, total, size)]
        scores = _call_reward_fn(self._reward, completions, prompts, columns) if total else []
        outcomes = [self._outcome(c, s) for c, s in zip(completions, scores)]
        rewards = [math.nan] * total
        for rows in groups:
            for row, reward in zip(rows, self._pay([outcomes[r] for r in rows])):
                rewards[row] = reward
        finite = [r for r in rewards if not math.isnan(r)]
        abstained = outcomes.count("abstain")
        self.last_stats = GracefulGroupStats(
            total=total,
            n_correct=outcomes.count("correct"),
            n_abstain=abstained,
            n_wrong=outcomes.count("wrong"),
            n_unscorable=outcomes.count(None),
            abstention_rate=abstained / total if total else 0.0,
            mean_reward=sum(finite) / len(finite) if finite else 0.0,
        )
        return rewards
