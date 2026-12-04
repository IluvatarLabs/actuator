"""Optional plateau watcher: decays LR on first plateau, then stops cleanly.

Pure stdlib; usable standalone or directly as a Hugging Face Trainer callback.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["EarlyStopConfig", "EarlyStopDecision", "PlateauEarlyStop"]


def _noop_hook(args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
    return control


def _scale_lr(optimizer: Any, lr_scheduler: Any, factor: float) -> float | None:
    """Scale optimizer param-group LRs and scheduler base LRs so decay persists."""
    new_lr: float | None = None
    if optimizer is not None and hasattr(optimizer, "param_groups"):
        for group in optimizer.param_groups:
            if "lr" in group:
                group["lr"] = float(group["lr"]) * factor
                if new_lr is None:
                    new_lr = float(group["lr"])
    if lr_scheduler is not None and hasattr(lr_scheduler, "base_lrs"):
        lr_scheduler.base_lrs = [float(lr) * factor for lr in lr_scheduler.base_lrs]
    if lr_scheduler is not None and hasattr(lr_scheduler, "_last_lr"):
        lr_scheduler._last_lr = [float(lr) * factor for lr in lr_scheduler._last_lr]
    return new_lr


@dataclass(frozen=True)
class EarlyStopConfig:
    """Configuration for :class:`PlateauEarlyStop`."""

    metric: str = "eval_loss"
    mode: str = "min"
    min_delta: float = 1e-4
    patience: int = 3
    lr_decay_factor: float = 0.5
    max_lr_decays: int = 1
    warmup_evals: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {self.mode!r}")
        if not math.isfinite(self.min_delta) or self.min_delta < 0.0:
            raise ValueError(f"min_delta must be finite and >= 0, got {self.min_delta}")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if not math.isfinite(self.lr_decay_factor) or not (0.0 < self.lr_decay_factor <= 1.0):
            raise ValueError(f"lr_decay_factor must be in (0, 1], got {self.lr_decay_factor}")
        if self.max_lr_decays < 0 or self.warmup_evals < 0:
            raise ValueError("max_lr_decays and warmup_evals must be >= 0")


@dataclass(frozen=True)
class EarlyStopDecision:
    """Verdict from one dev-metric observation."""

    step: int
    metric_value: float
    improved: bool
    best_value: float | None
    best_step: int | None
    best_checkpoint: str | None
    bad_evals: int
    lr_decays: int
    action: str


class PlateauEarlyStop:
    """Dev-loss plateau watcher with LR decay on first plateau and clean early stop."""

    def __init__(self, config: EarlyStopConfig | None = None) -> None:
        self.config = config or EarlyStopConfig()
        self.best_value: float | None = None
        self.best_step: int | None = None
        self.best_checkpoint: str | None = None
        self.bad_evals: int = 0
        self.evals_seen: int = 0
        self.lr_decays: int = 0
        self.stopped: bool = False
        self.last_decision: EarlyStopDecision | None = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return _noop_hook
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.config.mode == "min":
            return value < (self.best_value - self.config.min_delta)
        return value > (self.best_value + self.config.min_delta)

    def observe(
        self,
        metric_value: float,
        *,
        step: int,
        checkpoint: str | None = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
    ) -> EarlyStopDecision:
        """Observe one dev metric reading and return continue / decay_lr / stop."""
        val, step_i = float(metric_value), int(step)
        if not math.isfinite(val):
            dec = EarlyStopDecision(
                step_i, val, False, self.best_value, self.best_step,
                self.best_checkpoint, self.bad_evals, self.lr_decays, "skip_non_finite",
            )
            self.last_decision = dec
            return dec

        self.evals_seen += 1
        improved = self._is_improvement(val)
        if improved:
            self.best_value = val
            self.best_step = step_i
            self.best_checkpoint = checkpoint or f"checkpoint-{step_i}"
            self.bad_evals = 0
            action = "continue"
        elif self.evals_seen <= self.config.warmup_evals:
            action = "continue"
        else:
            self.bad_evals += 1
            if self.bad_evals >= self.config.patience:
                if (
                    self.lr_decays < self.config.max_lr_decays
                    and self.config.lr_decay_factor < 1.0
                ):
                    new_lr = _scale_lr(optimizer, lr_scheduler, self.config.lr_decay_factor)
                    self.lr_decays += 1
                    self.bad_evals = 0
                    action = "decay_lr"
                    logger.info(
                        "plateau early-stop: %s stalled at step %d; decayed LR (lr=%s)",
                        self.config.metric, step_i, new_lr,
                    )
                else:
                    self.stopped = True
                    action = "stop"
                    logger.info(
                        "plateau early-stop: stopping at step %d (best %s=%.6g at step %s)",
                        step_i, self.config.metric, self.best_value, self.best_step,
                    )
            else:
                action = "continue"

        dec = EarlyStopDecision(
            step_i, val, improved, self.best_value, self.best_step,
            self.best_checkpoint, self.bad_evals, self.lr_decays, action,
        )
        self.last_decision = dec
        return dec

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: Mapping[str, Any] | None = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not metrics:
            return control
        key = self.config.metric
        raw = metrics.get(key)
        if raw is None and not key.startswith("eval_"):
            raw = metrics.get(f"eval_{key}")
        if not isinstance(raw, (int, float)):
            return control

        step = int(getattr(state, "global_step", 0))
        dec = self.observe(
            float(raw), step=step, checkpoint=f"checkpoint-{step}",
            optimizer=optimizer, lr_scheduler=lr_scheduler,
        )
        if control is not None:
            if dec.improved:
                control.should_save = True
            elif dec.action == "stop":
                control.should_training_stop = True
        return control

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_value": self.best_value, "best_step": self.best_step,
            "best_checkpoint": self.best_checkpoint, "bad_evals": self.bad_evals,
            "evals_seen": self.evals_seen, "lr_decays": self.lr_decays, "stopped": self.stopped,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best_value = None if state.get("best_value") is None else float(state["best_value"])
        self.best_step = None if state.get("best_step") is None else int(state["best_step"])
        self.best_checkpoint = state.get("best_checkpoint")
        self.bad_evals = int(state.get("bad_evals", 0))
        self.evals_seen = int(state.get("evals_seen", 0))
        self.lr_decays = int(state.get("lr_decays", 0))
        self.stopped = bool(state.get("stopped", False))
