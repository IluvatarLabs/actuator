"""Model-free multiplicative dual controllers for KL and entropy steering.

Uses deadband multiplicative updates (multiply by ``factor`` outside one bound,
divide by ``factor`` outside the other, clamped to ``[min_value, max_value]``).
Requires zero calibration passes and serializes cleanly to JSON for resume.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AdaptiveControllerConfig",
    "AdaptiveEntropyController",
    "AdaptiveKLController",
    "AdaptiveStep",
    "MultiplicativeDualController",
]


@dataclass(frozen=True)
class AdaptiveControllerConfig:
    """Configuration for a multiplicative dual controller."""

    target: float
    init_value: float
    min_value: float = 0.0
    max_value: float = 10.0
    factor: float = 1.5
    deadband: float = 0.2
    ema_alpha: float = 1.0
    zero_step: float = 1e-4

    def __post_init__(self) -> None:
        if not math.isfinite(self.target) or self.target < 0.0:
            raise ValueError(f"target must be finite and >= 0, got {self.target}")
        if not math.isfinite(self.min_value) or self.min_value < 0.0:
            raise ValueError(f"min_value must be finite and >= 0, got {self.min_value}")
        if not math.isfinite(self.max_value) or self.max_value < self.min_value:
            raise ValueError(f"max_value must be >= min_value, got {self.max_value}")
        if not (self.min_value <= self.init_value <= self.max_value):
            raise ValueError(
                f"init_value must lie in [{self.min_value}, {self.max_value}], "
                f"got {self.init_value}"
            )
        if not math.isfinite(self.factor) or self.factor <= 1.0:
            raise ValueError(f"factor must be finite and > 1.0, got {self.factor}")
        if not math.isfinite(self.deadband) or self.deadband < 0.0:
            raise ValueError(f"deadband must be finite and >= 0.0, got {self.deadband}")
        if not math.isfinite(self.ema_alpha) or not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        if not math.isfinite(self.zero_step) or self.zero_step <= 0.0:
            raise ValueError(f"zero_step must be finite and > 0.0, got {self.zero_step}")

    @property
    def lower_bound(self) -> float:
        return self.target * max(0.0, 1.0 - self.deadband)

    @property
    def upper_bound(self) -> float:
        return self.target * (1.0 + self.deadband)


@dataclass(frozen=True)
class AdaptiveStep:
    """Record of one controller update."""

    step: int
    metric: float
    smoothed: float
    previous_value: float
    new_value: float
    action: str


class MultiplicativeDualController:
    """Deadband multiplicative controller with explicit action polarity.

    ``direct_acting=True`` raises the coefficient above the upper deadband
    (e.g. KL penalty); ``direct_acting=False`` raises it below the lower
    deadband (e.g. entropy bonus against mode collapse).
    """

    def __init__(self, config: AdaptiveControllerConfig, *, direct_acting: bool) -> None:
        self.config = config
        self.direct_acting = bool(direct_acting)
        self.reset()

    def reset(self) -> None:
        self.value: float = float(self.config.init_value)
        self.ema: float | None = None
        self.steps: int = 0
        self.increases: int = 0
        self.decreases: int = 0
        self.holds: int = 0

    def _clamp(self, candidate: float) -> float:
        return max(self.config.min_value, min(self.config.max_value, candidate))

    def update(self, metric: float, *, step: int | None = None) -> AdaptiveStep:
        current_step = self.steps if step is None else int(step)
        prev, val = self.value, float(metric)
        if not math.isfinite(val):
            self.holds += 1
            return AdaptiveStep(
                current_step, val, float("nan") if self.ema is None else self.ema,
                prev, prev, "skip_non_finite",
            )

        self.steps += 1
        a = self.config.ema_alpha
        smoothed = val if (self.ema is None or a >= 1.0) else (1.0 - a) * self.ema + a * val
        self.ema = smoothed

        upper, lower = self.config.upper_bound, self.config.lower_bound
        need_inc = smoothed > upper if self.direct_acting else smoothed < lower
        need_dec = smoothed < lower if self.direct_acting else smoothed > upper

        if need_inc:
            cand = self.config.zero_step if self.value <= 0.0 else self.value * self.config.factor
            self.value = self._clamp(cand)
            self.increases += 1
            action = "increase"
        elif need_dec:
            self.value = self._clamp(self.value / self.config.factor)
            self.decreases += 1
            action = "decrease"
        else:
            self.holds += 1
            action = "hold"

        return AdaptiveStep(current_step, val, smoothed, prev, self.value, action)

    def apply_to(self, target_obj: Any, attr: str) -> float:
        setattr(target_obj, attr, float(self.value))
        return self.value

    def state_dict(self) -> dict[str, Any]:
        return {
            "value": self.value, "ema": self.ema, "steps": self.steps,
            "increases": self.increases, "decreases": self.decreases, "holds": self.holds,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.value = self._clamp(float(state["value"]))
        self.ema = None if state.get("ema") is None else float(state["ema"])
        self.steps = int(state.get("steps", 0))
        self.increases = int(state.get("increases", 0))
        self.decreases = int(state.get("decreases", 0))
        self.holds = int(state.get("holds", 0))


class AdaptiveKLController(MultiplicativeDualController):
    """Direct-acting multiplicative KL controller (PPO / TRL convention)."""

    def __init__(
        self,
        config: AdaptiveControllerConfig | None = None,
        *,
        target: float = 0.1,
        init_value: float = 0.05,
        min_value: float = 1e-4,
        max_value: float = 10.0,
        factor: float = 1.5,
        deadband: float = 0.2,
        ema_alpha: float = 1.0,
        zero_step: float = 1e-4,
    ) -> None:
        cfg = config or AdaptiveControllerConfig(
            target=target, init_value=init_value, min_value=min_value, max_value=max_value,
            factor=factor, deadband=deadband, ema_alpha=ema_alpha, zero_step=zero_step,
        )
        super().__init__(cfg, direct_acting=True)

    @property
    def kl_coef(self) -> float:
        return self.value


class AdaptiveEntropyController(MultiplicativeDualController):
    """Reverse-acting multiplicative entropy controller for mode-collapse defense."""

    def __init__(
        self,
        config: AdaptiveControllerConfig | None = None,
        *,
        target: float = 0.5,
        init_value: float = 0.01,
        min_value: float = 0.0,
        max_value: float = 1.0,
        factor: float = 1.5,
        deadband: float = 0.2,
        ema_alpha: float = 1.0,
        zero_step: float = 1e-4,
    ) -> None:
        cfg = config or AdaptiveControllerConfig(
            target=target, init_value=init_value, min_value=min_value, max_value=max_value,
            factor=factor, deadband=deadband, ema_alpha=ema_alpha, zero_step=zero_step,
        )
        super().__init__(cfg, direct_acting=False)

    @property
    def entropy_coef(self) -> float:
        return self.value
