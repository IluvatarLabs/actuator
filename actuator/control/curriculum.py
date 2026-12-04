"""Online difficulty curriculum and zero-variance group gating for GRPO/RL.

Tracks per-prompt rolling pass rates, rejects zero-variance or dead-advantage
groups (``AdvRangeGate`` semantics), and exposes weighted sampling prioritizing
the Goldilocks difficulty band (default ``0.2 <= pass_rate <= 0.8``).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["CurriculumConfig", "GroupDecision", "OnlineDifficultyCurriculum"]


@dataclass(frozen=True)
class CurriculumConfig:
    """Configuration for online RL difficulty gating and weighted sampling."""

    goldilocks_low: float = 0.2
    goldilocks_high: float = 0.8
    goldilocks_weight: float = 3.0
    unseen_weight: float = 2.0
    hard_weight: float = 0.5
    easy_weight: float = 0.2
    ema_alpha: float = 0.3
    adv_reject_min: float = 0.0
    adv_reject_max: float = 0.0
    min_reward_std: float = 1e-8
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.goldilocks_low <= self.goldilocks_high <= 1.0):
            raise ValueError("goldilocks bounds must satisfy 0 <= low <= high <= 1")
        for name in ("goldilocks_weight", "unseen_weight", "hard_weight", "easy_weight"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        if not math.isfinite(self.ema_alpha) or not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        if self.adv_reject_min > self.adv_reject_max:
            raise ValueError("adv_reject_min must be <= adv_reject_max")
        if not math.isfinite(self.min_reward_std) or self.min_reward_std < 0.0:
            raise ValueError(f"min_reward_std must be finite and >= 0, got {self.min_reward_std}")


@dataclass(frozen=True)
class GroupDecision:
    """Admission verdict and difficulty band for one prompt rollout group."""

    prompt_id: str
    admitted: bool
    pass_rate: float
    rolling_pass_rate: float
    reward_std: float
    band: str
    reason: str


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(max(0.0, var))


class OnlineDifficultyCurriculum:
    """Zero-variance group gate plus Goldilocks-band difficulty sampler."""

    def __init__(self, config: CurriculumConfig | None = None) -> None:
        self.config = config or CurriculumConfig()
        self.rng = random.Random(self.config.seed)
        self.pass_rates: dict[str, float] = {}
        self.visit_counts: dict[str, int] = {}
        self.groups_seen: int = 0
        self.groups_admitted: int = 0
        self.groups_skipped: int = 0

    def classify_band(self, pass_rate: float) -> str:
        if pass_rate < self.config.goldilocks_low:
            return "hard"
        if pass_rate > self.config.goldilocks_high:
            return "easy"
        return "goldilocks"

    def admit_group(
        self,
        rewards: Sequence[float],
        *,
        advantages: Sequence[float] | None = None,
    ) -> tuple[bool, str, float]:
        """Return ``(admitted, reason, reward_std)`` using AdvRangeGate + std filtering."""
        finite_r = [float(r) for r in rewards if math.isfinite(float(r))]
        if not finite_r:
            return False, "empty", float("nan")

        _, reward_std = _mean_std(finite_r)
        if advantages is not None:
            finite_adv = [float(a) for a in advantages if math.isfinite(float(a))]
            lo, hi = self.config.adv_reject_min, self.config.adv_reject_max
            if finite_adv and all(lo <= a <= hi for a in finite_adv):
                return False, "adv_in_reject_range", reward_std
        if reward_std <= self.config.min_reward_std:
            return False, "zero_variance", reward_std
        return True, "ok", reward_std

    def observe_group(
        self,
        prompt_id: str,
        rewards: Sequence[float],
        *,
        advantages: Sequence[float] | None = None,
        success_threshold: float | None = None,
    ) -> GroupDecision:
        """Observe one rollout group for ``prompt_id``, update pass rate, and return verdict."""
        self.groups_seen += 1
        admitted, reason, reward_std = self.admit_group(rewards, advantages=advantages)
        if admitted:
            self.groups_admitted += 1
        else:
            self.groups_skipped += 1

        finite_r = [float(r) for r in rewards if math.isfinite(float(r))]
        if not finite_r:
            prev = self.pass_rates.get(prompt_id, 0.0)
            return GroupDecision(
                prompt_id, False, float("nan"), prev, float("nan"),
                self.classify_band(prev), "empty",
            )

        if success_threshold is not None:
            rate = sum(1.0 for r in finite_r if r >= success_threshold) / len(finite_r)
        else:
            rate = math.fsum(finite_r) / len(finite_r)

        prev = self.pass_rates.get(prompt_id)
        a = self.config.ema_alpha
        rolling = rate if prev is None else (1.0 - a) * prev + a * rate
        self.pass_rates[prompt_id] = rolling
        self.visit_counts[prompt_id] = self.visit_counts.get(prompt_id, 0) + 1
        return GroupDecision(
            prompt_id, admitted, rate, rolling, reward_std, self.classify_band(rolling), reason,
        )

    def filter_batch(
        self,
        prompt_ids: Sequence[str],
        reward_groups: Sequence[Sequence[float]],
        *,
        advantage_groups: Sequence[Sequence[float] | None] | None = None,
        success_threshold: float | None = None,
    ) -> tuple[list[int], list[GroupDecision]]:
        """Observe a batch of groups; return admitted indices and per-group decisions."""
        if len(prompt_ids) != len(reward_groups):
            raise ValueError("prompt_ids and reward_groups must have equal length")
        if advantage_groups is not None and len(advantage_groups) != len(prompt_ids):
            raise ValueError("advantage_groups must match prompt_ids length")
        admitted_idx: list[int] = []
        decisions: list[GroupDecision] = []
        for idx, (pid, rewards) in enumerate(zip(prompt_ids, reward_groups)):
            adv = None if advantage_groups is None else advantage_groups[idx]
            dec = self.observe_group(
                pid, rewards, advantages=adv, success_threshold=success_threshold
            )
            decisions.append(dec)
            if dec.admitted:
                admitted_idx.append(idx)
        return admitted_idx, decisions

    def weight_for(self, prompt_id: str) -> float:
        rate = self.pass_rates.get(prompt_id)
        if rate is None:
            return self.config.unseen_weight
        band = self.classify_band(rate)
        if band == "goldilocks":
            return self.config.goldilocks_weight
        return self.config.hard_weight if band == "hard" else self.config.easy_weight

    def sampling_weights(self, prompt_ids: Sequence[str]) -> list[float]:
        return [self.weight_for(pid) for pid in prompt_ids]

    def sample(self, prompt_ids: Sequence[str], k: int = 1) -> list[str]:
        """Sample ``k`` prompts weighted toward the Goldilocks difficulty band."""
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        weights = self.sampling_weights(prompt_ids)
        if not any(w > 0.0 for w in weights):
            return self.rng.choices(list(prompt_ids), k=k)
        return self.rng.choices(list(prompt_ids), weights=weights, k=k)

    def metrics(self, total_prompts: int | None = None) -> dict[str, float]:
        counts = {"hard": 0, "goldilocks": 0, "easy": 0}
        for rate in self.pass_rates.values():
            counts[self.classify_band(rate)] += 1
        admit_rate = (
            self.groups_admitted / self.groups_seen if self.groups_seen > 0 else float("nan")
        )
        out = {
            "curriculum/hard": float(counts["hard"]),
            "curriculum/goldilocks": float(counts["goldilocks"]),
            "curriculum/easy": float(counts["easy"]),
            "curriculum/groups_seen": float(self.groups_seen),
            "curriculum/groups_admitted": float(self.groups_admitted),
            "curriculum/groups_skipped": float(self.groups_skipped),
            "curriculum/admit_rate": float(admit_rate),
        }
        if total_prompts is not None:
            out["curriculum/unseen"] = float(max(0, total_prompts - len(self.pass_rates)))
        return out

    def state_dict(self) -> dict[str, Any]:
        version, internal, gauss_next = self.rng.getstate()
        return {
            "pass_rates": dict(self.pass_rates),
            "visit_counts": dict(self.visit_counts),
            "groups_seen": self.groups_seen,
            "groups_admitted": self.groups_admitted,
            "groups_skipped": self.groups_skipped,
            "rng_state": [version, list(internal), gauss_next],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.pass_rates = {str(k): float(v) for k, v in state.get("pass_rates", {}).items()}
        self.visit_counts = {str(k): int(v) for k, v in state.get("visit_counts", {}).items()}
        self.groups_seen = int(state.get("groups_seen", 0))
        self.groups_admitted = int(state.get("groups_admitted", 0))
        self.groups_skipped = int(state.get("groups_skipped", 0))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            version, internal, gauss_next = rng_state
            self.rng.setstate((int(version), tuple(int(x) for x in internal), gauss_next))
