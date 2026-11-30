"""Shared controller-config base + strict keyword rejection.

A ``ControllerConfig`` base, so every gain-bearing node shares one validation
path.

Constructing a controller config with an unknown keyword must fail loudly and
*name the reason*. A plain dataclass ``TypeError`` says "unexpected keyword
argument 'k_d'" and tells a reader nothing about why. This module makes it say
why.

Stdlib only.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHANNEL_ACTIONS",
    "ControllerConfig",
    "check_action",
    "strict_kwargs",
    "unknown_kwarg_message",
]

#: A channel's declared sense. ``direct``: the controller raises the knob when the PV is
#: ABOVE target (the PV is a badness measure — drift, KL, quality gap). ``reverse``: the
#: controller raises the knob when the PV is BELOW target (the PV is a goodness measure
#: held above a floor — entropy, accuracy). Both the PI law (``pi.py``) and the rollback
#: polarity table (``rollback.py``) consume this, which is why it lives here: an objective
#: sense declared in two places can disagree with itself, the same ambiguity
#: ``rollback.py`` removes from rollback polarity.
CHANNEL_ACTIONS = ("direct", "reverse")


def check_action(action: str) -> str:
    if action not in CHANNEL_ACTIONS:
        raise ValueError(
            f"action must be one of {CHANNEL_ACTIONS}, got {action!r}. "
            f"'direct' = the PV is a badness measure (raise the knob when it is too HIGH); "
            f"'reverse' = the PV is a goodness measure held above a floor (raise the knob "
            f"when it is too LOW)."
        )
    return action

#: Keys that are deliberately not config fields. Each maps to the reason it is refused
#: and what to use instead.
REFUSED_KEYS: dict[str, str] = {
    "k_d": (
        "PI, not PID — 'k_d' is not a config field. "
        "WHY: every PV here is a noisy sampled measurement, and derivative action amplifies "
        "noise; RLS identifies a FIRST-order model, so a SIMC-derived D term is "
        "decoration, not tuning; and the anti-windup (the knob is the integrator), the "
        "bumpless retarget (error_{t-1} <- error_t) and the rollback reset are written for "
        "the velocity-form PI delta = k_p*(e_t - e_{t-1}) + k_i*e_t. "
        "Escape hatch: compose a FilteredDerivativeStage graph node in series — never a "
        "k_d field."
    ),
    "fairness_gap_target": (
        "not a key here; the setpoint is a Setpoint object passed to the node "
        "(actuator.core.setpoint), not a mutable config field. The kernel is "
        "domain-neutral, so no field is named for fairness, and a mutable target is "
        "half of the double-subtraction trap. "
        "Use: PINode(config, setpoint=Setpoint.absolute(x))."
    ),
    "fairness_gap": (
        "not a key here; controllers receive a raw 'measurement'. See "
        "actuator.core.setpoint for how the target is declared."
    ),
    "gap_ema_alpha": (
        "not a key here; use 'ema_alpha' — the signal is a measurement, not a 'gap'."
    ),
    "lambda_min": (
        "not a key here; use 'output_min' — the kernel is domain-neutral; 'lambda' is one "
        "channel."
    ),
    "lambda_max": (
        "not a key here; use 'output_max' — the kernel is domain-neutral; 'lambda' is one "
        "channel."
    ),
    "alpha": (
        "not a key here; relative targets are declared as Setpoint.relative(alpha) and "
        "resolved exactly once by the runtime, not carried as a config "
        "field alongside a mutable absolute target."
    ),
    "property_gap_fn": (
        "not a key here; signal extraction is not the kernel's job. A controller receives a "
        "scalar; producing it is the sensors package's responsibility."
    ),
    "total_steps": (
        "not a key here; step math takes a StepBudget (actuator.core.budget), never a raw "
        "int."
    ),
    "integral_decay": (
        "not a key here; the default law is the textbook velocity-form PI, "
        "delta = k_p*(e_t - e_{t-1}) + k_i*e_t, whose integrator is the knob itself; a "
        "leaky-integrator retention factor has no counterpart in it. Delete the key."
    ),
    "tracking_enabled": (
        "not a key here; every selector child runs the velocity-form PI from the "
        "applied output, so a deselected child cannot wind up and there is no integral to "
        "back-calculate; tracking is a property of the law, not a switch. Delete the key."
    ),
    "lambda_reduction_on_rollback": (
        "not a key here; it is polarity-ambiguous. Declare "
        "RollbackPolicy(direction='tighten'|'relax', factor=...) instead "
        "(actuator.core.rollback)."
    ),
}


def unknown_kwarg_message(cls_name: str, unknown: Sequence[str], valid: Sequence[str]) -> str:
    lines = [f"{cls_name}() got unexpected keyword argument(s): {sorted(unknown)}."]
    for key in sorted(unknown):
        if key in REFUSED_KEYS:
            lines.append(f"  - {key!r}: {REFUSED_KEYS[key]}")
    lines.append(f"  valid fields: {sorted(valid)}")
    return "\n".join(lines)


def strict_kwargs(cls):
    """Make a dataclass reject unknown keywords with a message that says why and what to
    use instead."""
    field_names = tuple(f.name for f in dataclasses.fields(cls))
    original_init = cls.__init__

    @functools.wraps(original_init)
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        unknown = [k for k in kwargs if k not in field_names]
        if unknown:
            raise TypeError(unknown_kwarg_message(cls.__name__, unknown, field_names))
        original_init(self, *args, **kwargs)

    cls.__init__ = __init__
    return cls


def check_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


@strict_kwargs
@dataclass
class ControllerConfig:
    """Gains, bounds, slew, smoothing and history — shared by every PI-form node.

    A key that is not a field here (``k_d``, ``integral_decay``, ``alpha``,
    ``fairness_gap_target`` and the others in ``REFUSED_KEYS``) is refused with its
    reason and what to use instead.
    """

    k_p: float = 2.0
    """Proportional gain. 0 for I-only."""

    k_i: float = 0.5
    """Integral gain per tick: the law adds ``k_i*e_t`` every tick, so a PI designed
    in continuous time enters as ``K_c*h/T_i`` (``h`` the sampling period; the SIMC
    tuner installs it that way). 0 selects the P law."""

    output_min: float = 0.0
    """Lower bound of the manipulated variable."""

    output_max: float = 0.5
    """Upper bound of the manipulated variable."""

    max_decay: float = 0.0005
    """Maximum decrease in the output per tick (slew limit)."""

    max_increase: float = 0.0
    """Maximum increase in the output per tick. 0.0 => use ``max_decay``
    (symmetric limiting)."""

    max_history: int = 10000
    """History cap; on overflow, trim to the last ``max_history // 2`` entries
    (amortized O(1) append)."""

    ema_alpha: float = 0.0
    """EMA smoothing on the measurement. 0 disables.
    ``smoothed = (1 - alpha) * old + alpha * new`` (alpha weights the NEW
    observation). First observation seeds the EMA with the raw value."""

    def __post_init__(self) -> None:
        check_finite("k_p", self.k_p)
        check_finite("k_i", self.k_i)
        check_finite("output_min", self.output_min)
        check_finite("output_max", self.output_max)
        check_finite("max_decay", self.max_decay)
        check_finite("max_increase", self.max_increase)
        if not (0.0 <= self.ema_alpha <= 1.0):
            raise ValueError(
                f"ema_alpha must be in [0.0, 1.0], got {self.ema_alpha}. "
                f"0 disables EMA; values near 0 = heavy smoothing, near 1 = responsive; "
                f"1.0 = no smoothing (equivalent to disabled)."
            )
        if self.output_min > self.output_max:
            raise ValueError(
                f"output_min ({self.output_min}) must be <= output_max ({self.output_max})"
            )
        if self.max_decay < 0.0 or self.max_increase < 0.0:
            raise ValueError(
                f"slew limits must be non-negative, got max_decay={self.max_decay}, "
                f"max_increase={self.max_increase}"
            )
        if isinstance(self.max_history, bool) or not isinstance(self.max_history, int):
            raise TypeError(f"max_history must be an int, got {self.max_history!r}")
        if self.max_history < 2:
            raise ValueError(f"max_history must be >= 2, got {self.max_history}")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)
