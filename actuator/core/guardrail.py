"""GuardrailNode — one predicate -> debounce -> action -> latch machine.

Every HALT semantic is one configuration of this single machine, with its
predicate made pluggable:

======================================  ==========================================
Guard                                    Configuration
======================================  ==========================================
best-seen regression                     :class:`BestSeenDelta` predicate,
                                         ``halt_patience=3, rollback_patience=2,``
                                         ``halt_max_checks=5, auto_resume=True``
over-reference HALT latch                :class:`ConsecutiveOver` predicate,
                                         ``halt_patience=N, rollback_patience=None,``
                                         ``halt_max_checks=None, auto_resume=False,``
                                         ``latch=RECOVERABLE``
saturation tripwire                      :class:`WindowDutyCycle` predicate,
                                         ``halt_patience=1, latch=PERMANENT``;
                                         first strike emits ``derate_slew(0.5)``
drop, spike and threshold conditions     THREE predicates, one per condition:
                                         :class:`PreviousSampleDrop`,
                                         :class:`PreviousSampleSpike`,
                                         :class:`AbsoluteThreshold`; a rollback
                                         that reduces lambda is a
                                         ``RollbackPolicy`` on the channel
======================================  ==========================================

The drop and spike conditions are **previous-sample delta** tests, which
``BestSeenDelta`` cannot express (it compares against the running minimum, so a
metric degrading 5pp per step from 0.80 never breaches). The two delta predicates
below express them, and neither breaches on the first sample, which has nothing to
compare against.

State names are domain-neutral: ``IDLE / ACTIVE / PAUSED / ROLLBACK / RESUME / FROZEN``.

Two choices are deliberate:

* there is no ``lambda_reduction_on_rollback`` — it is polarity-ambiguous; the
  response is a :class:`~actuator.core.rollback.RollbackPolicy` on the actuation
  channel;
* a guardrail's reply is not only halt/rollback — actions are data (``alert``,
  ``derate_slew``, ``halt``, ``rollback``, ``freeze``), which is what lets the
  tripwire's slew-halving side effect be declared rather than reached-in.

Stdlib only.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from actuator.core.config import strict_kwargs
from actuator.core.rollback import reject_ambiguous_rollback_keys

logger = logging.getLogger(__name__)

__all__ = [
    "AbsoluteThreshold",
    "Action",
    "ActionKind",
    "BestSeenDelta",
    "ConsecutiveOver",
    "GuardState",
    "GuardrailConfig",
    "GuardrailNode",
    "GuardrailResult",
    "GuardrailSample",
    "Latch",
    "Predicate",
    "PredicateVerdict",
    "PreviousSampleDrop",
    "PreviousSampleSpike",
    "WindowDutyCycle",
    "resolve_halt_reference",
]


class GuardState(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    PAUSED = "paused"
    ROLLBACK = "rollback"
    RESUME = "resume"
    FROZEN = "frozen"


class Latch(Enum):
    NONE = "none"
    RECOVERABLE = "recoverable"
    """Cleared by :meth:`GuardrailNode.reset` after an operator/host rollback."""
    PERMANENT = "permanent"
    """Survives ``reset``; only :meth:`GuardrailNode.clear_permanent_latch`
    releases it."""


class ActionKind(Enum):
    ALERT = "alert"
    DERATE_SLEW = "derate_slew"
    HALT = "halt"
    ROLLBACK = "rollback"
    FREEZE = "freeze"


@dataclass(frozen=True)
class Action:
    """A declared guardrail response. The graph/runtime applies it."""

    kind: ActionKind
    params: tuple[tuple[str, Any], ...] = ()

    @staticmethod
    def derate_slew(factor: float) -> Action:
        return Action(ActionKind.DERATE_SLEW, (("factor", float(factor)),))

    @staticmethod
    def alert(reason: str) -> Action:
        return Action(ActionKind.ALERT, (("reason", reason),))

    @property
    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    def as_dict(self) -> dict:
        return {"kind": self.kind.value, "params": self.param_dict}


@dataclass
class GuardrailSample:
    """What a predicate sees on one tick."""

    value: float
    step: int | None
    state: GuardState
    active_index: int
    """Count of ``check()`` calls made in non-idle/non-frozen states, including
    this one (it increments before a predicate reads it)."""

    entry_active_index: int | None
    """``active_index`` at the most recent :meth:`GuardrailNode.activate`."""


@dataclass
class PredicateVerdict:
    breached: bool
    reason: str = ""
    diag: dict[str, Any] = field(default_factory=dict)
    actions: tuple[Action, ...] = ()


# ===========================================================================
# Predicates
# ===========================================================================


class Predicate:
    """Base class. Subclasses own their own state and serialize it."""

    name = "predicate"

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:  # pragma: no cover
        raise NotImplementedError

    def reset(self) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        pass


class BestSeenDelta(Predicate):
    """Breach when ``value > best_seen + delta``.

    Best-seen tracking happens **only** in
    ACTIVE/RESUME, so quality recovery during a HALT/ROLLBACK pause cannot
    ratchet the threshold artificially tight. The best-seen baseline is what
    makes this usable on metrics with a large irreducible floor.
    """

    name = "best_seen_plus_delta"

    def __init__(self, delta: float = 0.03) -> None:
        if not math.isfinite(delta) or delta < 0:
            raise ValueError(f"delta must be finite and >= 0, got {delta}")
        self.delta = float(delta)
        self._best: float = float("inf")

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:
        if sample.value < self._best and sample.state in (GuardState.ACTIVE, GuardState.RESUME):
            self._best = sample.value
        breached = sample.value > self._best + self.delta
        reason = (
            f"value={sample.value:.4f} > best={self._best:.4f}+delta={self.delta}"
            if breached
            else ""
        )
        return PredicateVerdict(
            breached=breached,
            reason=reason,
            diag={"best_seen": self._best, "delta": self.delta},
        )

    def reset(self) -> None:
        self._best = float("inf")

    def state_dict(self) -> dict[str, Any]:
        return {"delta": self.delta, "best_seen": self._best}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.delta = d.get("delta", self.delta)
        self._best = d.get("best_seen", float("inf"))


class ConsecutiveOver(Predicate):
    """Breach when ``value > multiplier * reference``.

    The consecutive
    counting itself is the machine's debounce (``halt_patience``), so this
    predicate is memoryless. A non-finite value is *not* a breach — you cannot
    judge over-threshold on NaN — and the machine's non-breach path resets the
    counter without clearing any latch.
    """

    name = "consecutive_over"

    def __init__(self, reference: float, multiplier: float = 1.5) -> None:
        if not math.isfinite(reference):
            raise ValueError(f"reference must be finite, got {reference}")
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"multiplier must be finite and > 0, got {multiplier}")
        self.reference = float(reference)
        self.multiplier = float(multiplier)

    @property
    def threshold(self) -> float:
        return self.multiplier * self.reference

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:
        if not math.isfinite(sample.value):
            return PredicateVerdict(
                breached=False,
                diag={"threshold": self.threshold, "non_finite": True},
            )
        breached = sample.value > self.multiplier * self.reference
        return PredicateVerdict(
            breached=breached,
            reason=(
                f"value={sample.value:.6f} > {self.multiplier}*ref={self.threshold:.6f}"
                if breached
                else ""
            ),
            diag={"threshold": self.threshold, "reference": self.reference},
        )

    def set_reference(self, reference: float) -> None:
        if not math.isfinite(reference):
            raise ValueError(f"reference must be finite, got {reference}")
        self.reference = float(reference)

    def state_dict(self) -> dict[str, Any]:
        return {"reference": self.reference, "multiplier": self.multiplier}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.reference = d.get("reference", self.reference)
        self.multiplier = d.get("multiplier", self.multiplier)


def resolve_halt_reference(
    *,
    mode: str,
    target: float,
    pv_hi: float | None,
    k_p: float,
    k_i: float,
) -> tuple[float, str]:
    """Which PV the HALT multiplier scales, with the zero-gain auto-flip.

    The modes and the safety default:

    * ``mode="target"`` -> the setpoint. Correct for an actively-regulating loop
      whose operating point sits near it.
    * ``mode="pv_hi"`` -> ``pv_hi``, the calibrated PV at ``lambda=lambda_max``. Under
      ``K<0`` that is the lower of the two calibration endpoints (``setpoint.py``
      refuses ``pv_lo <= pv_hi``).
    * **Auto-flip:** ``mode="target"`` with both gains zero silently becomes
      ``"pv_hi"``. A safety-rail run (``k_p == k_i == 0``) never moves its knob toward
      the setpoint, so its PV need not sit near it — a rail is not a regulator.
    * ``pv_hi`` missing while requested falls back to ``target`` rather than
      disabling HALT, and says so in the returned reason.
    """
    if mode not in ("target", "pv_hi"):
        raise ValueError(f"halt reference mode must be 'target' or 'pv_hi', got {mode!r}")
    effective = mode
    reason = mode
    if mode == "target" and k_p == 0 and k_i == 0:
        effective = "pv_hi"
        reason = "auto-flip: both gains zero, so the loop is a safety rail, not a regulator"
    if effective == "pv_hi":
        if pv_hi is None:
            return float(target), "pv_hi requested but unavailable; fell back to target"
        return float(pv_hi), reason
    return float(target), reason


class AbsoluteThreshold(Predicate):
    """Breach when the value crosses a fixed threshold in the declared direction."""

    name = "absolute_threshold"

    def __init__(self, threshold: float, direction: str = "above") -> None:
        if direction not in ("above", "below"):
            raise ValueError(f"direction must be 'above' or 'below', got {direction!r}")
        if not math.isfinite(threshold):
            raise ValueError(f"threshold must be finite, got {threshold}")
        self.threshold = float(threshold)
        self.direction = direction

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:
        if not math.isfinite(sample.value):
            return PredicateVerdict(breached=False, diag={"non_finite": True})
        breached = (
            sample.value > self.threshold
            if self.direction == "above"
            else sample.value < self.threshold
        )
        return PredicateVerdict(
            breached=breached,
            reason=(f"value={sample.value:.6f} {self.direction} {self.threshold:.6f}"
                    if breached else ""),
            diag={"threshold": self.threshold, "direction": self.direction},
        )

    def state_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "direction": self.direction}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.threshold = d.get("threshold", self.threshold)
        self.direction = d.get("direction", self.direction)


class _PreviousSampleDelta(Predicate):
    """Shared machinery for the two step-to-step regression predicates.

    The first sample is never a breach, because there is no previous one to compare
    against.
    """

    _sense = "drop"

    def __init__(self, threshold: float) -> None:
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError(f"threshold must be finite and >= 0, got {threshold}")
        self.threshold = float(threshold)
        self._previous: float | None = None

    def _breached(self, value: float, previous: float) -> bool:  # pragma: no cover
        raise NotImplementedError

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:
        if not math.isfinite(sample.value):
            # A non-finite sample is not a breach and must not become the baseline
            # for the next comparison.
            return PredicateVerdict(
                breached=False, diag={"previous": self._previous, "non_finite": True}
            )
        previous = self._previous
        self._previous = float(sample.value)
        if previous is None:
            return PredicateVerdict(
                breached=False, diag={"previous": None, "first_sample": True}
            )
        breached = self._breached(sample.value, previous)
        delta = sample.value - previous
        return PredicateVerdict(
            breached=breached,
            reason=(
                f"{self._sense} of {abs(delta):.4f} vs previous {previous:.4f} "
                f"(> {self.threshold})"
                if breached
                else ""
            ),
            diag={"previous": previous, "delta": delta, "threshold": self.threshold},
        )

    def reset(self) -> None:
        self._previous = None

    def state_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "previous": self._previous}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.threshold = d.get("threshold", self.threshold)
        self._previous = d.get("previous")


class PreviousSampleDrop(_PreviousSampleDelta):
    """Breach when a goodness metric FALLS more than ``threshold`` since last sample.

    ``value < previous - threshold``. ``BestSeenDelta`` cannot express
    this: it compares against the running *minimum*, so a monotonically degrading
    metric never breaches.
    """

    name = "previous_sample_drop"
    _sense = "drop"

    def _breached(self, value: float, previous: float) -> bool:
        return value < previous - self.threshold


class PreviousSampleSpike(_PreviousSampleDelta):
    """Breach when a badness metric RISES more than ``threshold`` since last sample.

    ``value > previous + threshold``.
    """

    name = "previous_sample_spike"
    _sense = "spike"

    def _breached(self, value: float, previous: float) -> bool:
        return value > previous + self.threshold


class WindowDutyCycle(Predicate):
    """The saturation tripwire: duty cycle of a boolean over a trailing window.

    Every gate and both strikes:

    * an unconditional ring buffer of saturation indicators over *active* steps;
    * evaluation gated by (a) a minimum-active-steps floor after activation,
      (b) a post-transition mute window, (c) a post-fire cooldown, (d) a
      cadence anchored on the activation step, (e) a full window;
    * first strike -> ``derate_slew(0.5)`` + cooldown (never a halt);
    * a second strike **within** ``second_fire_window`` -> breach (the machine
      latches it permanently); a second strike *outside* that window becomes a
      fresh first strike, re-derating and re-arming the cooldown;
    * ``advisory_only`` demotes the second strike to an alert.

    The value passed to :meth:`evaluate` is the *applied* output — the
    indicator must reflect what actually reached the plant, so this predicate
    is fed after clamping and slew limiting.
    """

    name = "window_duty_cycle"

    def __init__(
        self,
        *,
        output_max: float,
        window: int = 500,
        check_every: int = 50,
        min_active_steps: int = 500,
        sat_threshold: float = 0.30,
        sat_ratio: float = 0.95,
        post_fire_cooldown: int = 300,
        second_fire_window: int = 1000,
        post_transition_mute: int = 50,
        advisory_only: bool = False,
        derate_factor: float = 0.5,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if check_every < 1:
            raise ValueError(f"check_every must be >= 1, got {check_every}")
        if not (0.0 < sat_ratio <= 1.0):
            raise ValueError(f"sat_ratio must be in (0, 1], got {sat_ratio}")
        if not (0.0 <= sat_threshold <= 1.0):
            raise ValueError(f"sat_threshold must be in [0, 1], got {sat_threshold}")
        if not (0.0 < derate_factor <= 1.0):
            raise ValueError(f"derate_factor must be in (0, 1], got {derate_factor}")

        self.output_max = float(output_max)
        self.window = int(window)
        self.check_every = int(check_every)
        self.min_active_steps = int(min_active_steps)
        self.sat_threshold = float(sat_threshold)
        self.sat_ratio = float(sat_ratio)
        self.post_fire_cooldown = int(post_fire_cooldown)
        self.second_fire_window = int(second_fire_window)
        self.post_transition_mute = int(post_transition_mute)
        self.advisory_only = bool(advisory_only)
        self.derate_factor = float(derate_factor)

        self._sat_window: deque[int] = deque(maxlen=self.window)
        self._strike_count: int = 0
        self._first_strike_step: int | None = None
        self._post_fire_cooldown_end: int = 0
        self._post_transition_mute_end: int = 0

    # -- schedule-transition muting ----------------------------------------

    def mark_schedule_transition(self, active_index: int) -> None:
        """Mute the tripwire for ``post_transition_mute`` active steps.

        Longer-wins: clustered transitions must not shorten protection.
        """
        new_end = active_index + self.post_transition_mute
        self._post_transition_mute_end = max(self._post_transition_mute_end, new_end)

    @property
    def strike_count(self) -> int:
        return self._strike_count

    # -- evaluation ---------------------------------------------------------

    def evaluate(self, sample: GuardrailSample) -> PredicateVerdict:
        threshold_level = self.sat_ratio * self.output_max
        self._sat_window.append(1 if sample.value >= threshold_level else 0)

        active = sample.active_index

        diag: dict[str, Any] = {
            "sat_frac": None,
            "fired_this_step": False,
            "strike_count": self._strike_count,
            "advisory_only": self.advisory_only,
            "muted_by_transition": False,
            "in_cooldown": False,
            "pre_min_active": False,
        }

        if sample.entry_active_index is None:
            return PredicateVerdict(breached=False, diag=diag)

        steps_since_entry = active - sample.entry_active_index
        if steps_since_entry < self.min_active_steps:
            diag["pre_min_active"] = True
            return PredicateVerdict(breached=False, diag=diag)

        if active < self._post_transition_mute_end:
            diag["muted_by_transition"] = True
            return PredicateVerdict(breached=False, diag=diag)

        if active < self._post_fire_cooldown_end:
            diag["in_cooldown"] = True
            return PredicateVerdict(breached=False, diag=diag)

        # Cadence anchored on the activation step, not on an arbitrary offset.
        if (steps_since_entry - self.min_active_steps) % self.check_every != 0:
            return PredicateVerdict(breached=False, diag=diag)

        if len(self._sat_window) < self.window:
            return PredicateVerdict(breached=False, diag=diag)

        sat_frac = sum(self._sat_window) / float(len(self._sat_window))
        diag["sat_frac"] = sat_frac

        if sat_frac < self.sat_threshold:
            return PredicateVerdict(breached=False, diag=diag)

        diag["fired_this_step"] = True
        reason = (
            f"saturation duty cycle {sat_frac:.3f} >= {self.sat_threshold} over the last "
            f"{self.window} active steps"
        )

        if self._strike_count == 0:
            self._arm_first_strike(active)
            diag["strike_count"] = self._strike_count
            return PredicateVerdict(
                breached=False,
                reason=reason,
                diag=diag,
                actions=(Action.derate_slew(self.derate_factor), Action.alert(reason)),
            )

        steps_since_first = active - (self._first_strike_step or 0)
        if steps_since_first > self.second_fire_window:
            # Stale: this fire becomes the new first strike.
            self._first_strike_step = active
            self._post_fire_cooldown_end = active + self.post_fire_cooldown
            diag["strike_count"] = self._strike_count
            return PredicateVerdict(
                breached=False,
                reason=reason,
                diag=diag,
                actions=(Action.derate_slew(self.derate_factor), Action.alert(reason)),
            )

        self._strike_count = 2
        diag["strike_count"] = self._strike_count
        if self.advisory_only:
            return PredicateVerdict(
                breached=False, reason=reason, diag=diag, actions=(Action.alert(reason),)
            )
        return PredicateVerdict(breached=True, reason=reason, diag=diag)

    def _arm_first_strike(self, active: int) -> None:
        self._strike_count = 1
        self._first_strike_step = active
        self._post_fire_cooldown_end = active + self.post_fire_cooldown

    def reset(self) -> None:
        self._sat_window.clear()
        self._strike_count = 0
        self._first_strike_step = None
        self._post_fire_cooldown_end = 0
        self._post_transition_mute_end = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "sat_window": list(self._sat_window),
            "strike_count": self._strike_count,
            "first_strike_step": self._first_strike_step,
            "post_fire_cooldown_end": self._post_fire_cooldown_end,
            "post_transition_mute_end": self._post_transition_mute_end,
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self._sat_window = deque(d.get("sat_window", []), maxlen=self.window)
        self._strike_count = d.get("strike_count", 0)
        self._first_strike_step = d.get("first_strike_step")
        self._post_fire_cooldown_end = d.get("post_fire_cooldown_end", 0)
        self._post_transition_mute_end = d.get("post_transition_mute_end", 0)


# ===========================================================================
# The machine
# ===========================================================================


@strict_kwargs
@dataclass
class GuardrailConfig:
    """Debounce / escalation / latch parameters.

    ``lambda_reduction_on_rollback`` is not a key (see :mod:`actuator.core.rollback`).
    """

    halt_patience: int = 3
    """Consecutive breaches before pausing."""

    rollback_patience: int | None = 2
    """Consecutive pauses before rolling back. None => never roll back
    (the over-reference HALT latch in the module's table)."""

    halt_max_checks: int | None = 5
    """Breaching checks tolerated while PAUSED before auto-escalating to
    ROLLBACK, and while ROLLBACK before escalating to FROZEN. None => no
    auto-escalation."""

    auto_resume: bool = True
    """Whether a clean check resumes from PAUSED/ROLLBACK. False: the guardrail stays
    halted until the host calls reset() (the over-reference HALT latch)."""

    latch: Latch = Latch.NONE

    initial_state: str = "inactive"
    """``inactive`` (default): the machine starts in IDLE and a host must ``activate()``
    it. ``armed`` starts in ACTIVE, which is what a shipped recipe wants — guardrails
    start in guard mode by default, and a recipe that declares a guardrail and forgets
    one ``activate()`` call otherwise runs completely unprotected. The graph emits a
    wiring diagnostic when an inactive guardrail receives samples."""

    max_transitions: int = 4096
    """Cap on the retained transition log, which is serialized into every
    checkpoint. Unbounded, a long oscillating run would grow the checkpoint without
    limit. On overflow the
    log is trimmed to the most recent ``max_transitions // 2`` entries, the same
    amortized-O(1) rule ``ControllerConfig.max_history`` uses for the PI."""

    def __post_init__(self) -> None:
        if self.halt_patience < 1:
            raise ValueError(f"halt_patience must be >= 1, got {self.halt_patience}")
        if self.rollback_patience is not None and self.rollback_patience < 1:
            raise ValueError(f"rollback_patience must be >= 1 or None, got {self.rollback_patience}")
        if self.halt_max_checks is not None and self.halt_max_checks < 1:
            raise ValueError(f"halt_max_checks must be >= 1 or None, got {self.halt_max_checks}")
        if isinstance(self.latch, str):
            self.latch = Latch(self.latch)
        if not isinstance(self.latch, Latch):
            raise TypeError(f"latch must be a Latch, got {self.latch!r}")
        if self.initial_state not in ("armed", "inactive"):
            raise ValueError(
                f"initial_state must be 'armed' or 'inactive', got {self.initial_state!r}"
            )
        if self.max_transitions < 2:
            raise ValueError(f"max_transitions must be >= 2, got {self.max_transitions}")

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> GuardrailConfig:
        reject_ambiguous_rollback_keys(cfg)
        return cls(**cfg)


@dataclass
class GuardrailResult:
    """What one :meth:`GuardrailNode.check` decided."""

    should_halt: bool = False
    should_rollback: bool = False
    reason: str = ""
    oscillation_count: int = 0
    state: GuardState = GuardState.IDLE
    actions: tuple[Action, ...] = ()
    breached: bool = False
    diag: dict[str, Any] = field(default_factory=dict)
    transitions: tuple[dict[str, Any], ...] = ()

    @property
    def any_action(self) -> bool:
        return self.should_halt or self.should_rollback or bool(self.actions)


class GuardrailNode:
    """Predicate -> debounce/patience -> action -> latch."""

    id_default = "guardrail"
    version = "1.0"

    def __init__(
        self,
        predicate: Predicate,
        config: GuardrailConfig | None = None,
        *,
        node_id: str | None = None,
    ) -> None:
        self.predicate = predicate
        self.config = dataclasses.replace(config) if config is not None else GuardrailConfig()
        self.node_id = node_id or self.id_default

        self._state = (
            GuardState.ACTIVE if self.config.initial_state == "armed" else GuardState.IDLE
        )
        self._inactive_samples = 0
        """Samples that arrived while IDLE — the wiring-diagnostic counter."""
        self._consecutive_breaches = 0
        self._consecutive_halts = 0
        self._oscillations = 0
        self._had_prior_rollback = False
        self._halt_check_count = 0
        self._rollback_breach_count = 0
        self._transition_log: list[dict[str, Any]] = []
        self._active_index = 0
        self._entry_active_index: int | None = 0 if self._state is GuardState.ACTIVE else None
        self._latched = False

    # -- introspection ------------------------------------------------------

    @property
    def state(self) -> GuardState:
        return self._state

    @property
    def oscillations(self) -> int:
        return self._oscillations

    @property
    def latched(self) -> bool:
        """True when a latch is holding this guardrail tripped."""
        return self._latched

    @property
    def halted(self) -> bool:
        return self._latched or self._state in (GuardState.PAUSED, GuardState.ROLLBACK)

    @property
    def active_index(self) -> int:
        return self._active_index

    @property
    def inactive_samples(self) -> int:
        """Samples dropped because the guardrail was never armed."""
        return self._inactive_samples

    def transition_log(self) -> list[dict[str, Any]]:
        return list(self._transition_log)

    # -- lifecycle ----------------------------------------------------------

    def activate(self, step: int | None = None) -> None:
        """Arm the guardrail."""
        self._entry_active_index = self._active_index
        self._transition(GuardState.ACTIVE, reason="activated", step=step)

    def freeze(self, step: int | None = None) -> None:
        """Terminal state."""
        self._transition(GuardState.FROZEN, reason="frozen", step=step)

    def mark_schedule_transition(self) -> None:
        """Forward a schedule-transition event to a mute-aware predicate."""
        mark = getattr(self.predicate, "mark_schedule_transition", None)
        if mark is not None:
            mark(self._active_index)

    # -- one tick -----------------------------------------------------------

    def check(
        self, value: float, step: int | None = None, *, honoured: bool = True
    ) -> GuardrailResult:
        """Evaluate one sample and return the decided action.

        ``honoured=False``: this guardrail's verbs are withheld (a shadowed binding).
        A halt or rollback it decides is still returned, so the record shows what would
        have applied, but the node does not enter PAUSED or ROLLBACK nor latch: the
        plant was never halted, so the guardrail stays ACTIVE."""
        if self._state in (GuardState.IDLE, GuardState.FROZEN):
            if self._state is GuardState.IDLE:
                self._inactive_samples += 1
            return GuardrailResult(state=self._state)

        self._active_index += 1
        log_start = len(self._transition_log)

        sample = GuardrailSample(
            value=value,
            step=step,
            state=self._state,
            active_index=self._active_index,
            entry_active_index=self._entry_active_index,
        )
        verdict = self.predicate.evaluate(sample)

        result = self._advance(verdict, step, honoured)
        result.actions = tuple(verdict.actions) + result.actions
        result.diag = dict(verdict.diag)
        result.breached = verdict.breached
        result.state = self._state
        result.transitions = tuple(self._transition_log[log_start:])
        return result

    def halt_for_input_fault(
        self, reason: str, step: int | None = None, *, honoured: bool = True
    ) -> GuardrailResult:
        """Enter the declared halt state without claiming a predicate breach (as a
        record only when ``honoured`` is False, as in :meth:`check`)."""
        log_start = len(self._transition_log)
        if honoured:
            if self._state is not GuardState.PAUSED:
                self._transition(GuardState.PAUSED, reason=reason, step=step)
            self._apply_latch()
        return GuardrailResult(
            should_halt=True,
            reason=reason,
            oscillation_count=self._oscillations,
            state=self._state,
            actions=(Action(ActionKind.HALT),),
            breached=False,
            diag={"input_fault": True},
            transitions=tuple(self._transition_log[log_start:]),
        )

    def _advance(
        self, verdict: PredicateVerdict, step: int | None, honoured: bool = True
    ) -> GuardrailResult:
        cfg = self.config
        reason = verdict.reason

        if not verdict.breached:
            self._consecutive_breaches = 0
            if cfg.auto_resume:
                if self._state == GuardState.PAUSED:
                    self._halt_check_count = 0
                    self._transition(GuardState.RESUME, reason="guardrails recovered", step=step)
                    self._transition(GuardState.ACTIVE, reason="resuming", step=step)
                if self._state == GuardState.ROLLBACK:
                    self._rollback_breach_count = 0
                    self._transition(
                        GuardState.RESUME, reason="recovered after rollback", step=step
                    )
                    self._transition(GuardState.ACTIVE, reason="resuming", step=step)
            return GuardrailResult(oscillation_count=self._oscillations)

        # --- breach path ---------------------------------------------------
        # While PAUSED or in ROLLBACK only the recovery path is meaningful, but
        # a guardrail stuck in either state must not sit there forever.
        if self._state in (GuardState.PAUSED, GuardState.ROLLBACK):
            if self._state == GuardState.PAUSED and cfg.halt_max_checks is not None:
                self._halt_check_count += 1
                if self._halt_check_count >= cfg.halt_max_checks:
                    if self._had_prior_rollback:
                        self._oscillations += 1
                    self._had_prior_rollback = True
                    self._consecutive_halts = 0
                    self._halt_check_count = 0
                    self._transition(
                        GuardState.ROLLBACK,
                        reason=f"pause auto-escalation after {cfg.halt_max_checks} checks: "
                        + reason,
                        step=step,
                    )
                    return GuardrailResult(
                        should_rollback=True,
                        reason=reason,
                        oscillation_count=self._oscillations,
                    )
            elif self._state == GuardState.ROLLBACK and cfg.halt_max_checks is not None:
                self._rollback_breach_count += 1
                logger.warning(
                    "breach during ROLLBACK (%d/%d): %s",
                    self._rollback_breach_count,
                    cfg.halt_max_checks,
                    reason,
                )
                if self._rollback_breach_count >= cfg.halt_max_checks:
                    self._rollback_breach_count = 0
                    escalation = (
                        f"ROLLBACK escalated to FROZEN after {cfg.halt_max_checks} "
                        f"consecutive breaches: {reason}"
                    )
                    self._transition(GuardState.FROZEN, reason=escalation, step=step)
                    return GuardrailResult(
                        should_halt=True,
                        reason=escalation,
                        oscillation_count=self._oscillations,
                    )
            return GuardrailResult(oscillation_count=self._oscillations)

        self._consecutive_breaches += 1

        if self._consecutive_breaches < cfg.halt_patience:
            return GuardrailResult(oscillation_count=self._oscillations)

        self._consecutive_halts += 1
        self._consecutive_breaches = 0

        if cfg.rollback_patience is not None and self._consecutive_halts >= cfg.rollback_patience:
            if self._had_prior_rollback:
                self._oscillations += 1
            self._had_prior_rollback = True
            self._consecutive_halts = 0
            if honoured:
                self._transition(GuardState.ROLLBACK, reason=reason, step=step)
                self._apply_latch()
            return GuardrailResult(
                should_rollback=True,
                reason=reason,
                oscillation_count=self._oscillations,
                actions=(Action(ActionKind.ROLLBACK),),
            )

        if honoured:
            self._transition(GuardState.PAUSED, reason=reason, step=step)
            self._apply_latch()
        return GuardrailResult(
            should_halt=True,
            reason=reason,
            oscillation_count=self._oscillations,
            actions=(Action(ActionKind.HALT),),
        )

    def _apply_latch(self) -> None:
        if self.config.latch in (Latch.RECOVERABLE, Latch.PERMANENT):
            self._latched = True

    # -- latch management ---------------------------------------------------

    def reset(self, step: int | None = None) -> None:
        """Clear a recoverable latch and the debounce counters.

        A PERMANENT latch survives this call by design — only an operator-supervised
        intervention releases it.

        **It does not reset any PI integral.** A guardrail does not own a PI node, and
        reaching across to clear one would couple the two. The host owns that
        sequence — ``tests/plants/test_composition_hooks.py`` runs the reference
        ordering after a rollback (restore the checkpoint -> ``pi.reset()`` ->
        ``pi.retarget(bumpless=True)``).
        """
        if self.config.latch is Latch.PERMANENT and self._latched:
            self._consecutive_breaches = 0
            return
        self._latched = False
        self._consecutive_breaches = 0
        self._consecutive_halts = 0
        self._halt_check_count = 0
        self._rollback_breach_count = 0
        if self._state in (GuardState.PAUSED, GuardState.ROLLBACK):
            self._transition(GuardState.ACTIVE, reason="host reset", step=step)

    def clear_permanent_latch(self, step: int | None = None) -> None:
        """Release a PERMANENT latch. Strike history is kept."""
        self._latched = False
        if self._state in (GuardState.PAUSED, GuardState.ROLLBACK):
            self._transition(GuardState.ACTIVE, reason="operator cleared latch", step=step)

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "state": self._state.value,
            "consecutive_breaches": self._consecutive_breaches,
            "consecutive_halts": self._consecutive_halts,
            "oscillations": self._oscillations,
            "had_prior_rollback": self._had_prior_rollback,
            "halt_check_count": self._halt_check_count,
            "rollback_breach_count": self._rollback_breach_count,
            "transition_log": list(self._transition_log),
            "active_index": self._active_index,
            "entry_active_index": self._entry_active_index,
            "inactive_samples": self._inactive_samples,
            "latched": self._latched,
            "predicate": self.predicate.state_dict(),
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self._state = GuardState(d["state"])
        self._consecutive_breaches = d["consecutive_breaches"]
        self._consecutive_halts = d["consecutive_halts"]
        self._oscillations = d["oscillations"]
        self._had_prior_rollback = d["had_prior_rollback"]
        self._halt_check_count = d.get("halt_check_count", 0)
        self._rollback_breach_count = d.get("rollback_breach_count", 0)
        self._transition_log = list(d.get("transition_log", []))
        self._active_index = d.get("active_index", 0)
        self._entry_active_index = d.get("entry_active_index")
        self._inactive_samples = d.get("inactive_samples", 0)
        self._latched = d.get("latched", False)
        self.predicate.load_state_dict(d.get("predicate", {}))

    # -- internals ----------------------------------------------------------

    def _transition(
        self, new_state: GuardState, reason: str = "", step: int | None = None
    ) -> None:
        old_state = self._state
        self._state = new_state
        self._transition_log.append(
            {"from": old_state.value, "to": new_state.value, "reason": reason, "step": step}
        )
        cap = self.config.max_transitions
        if len(self._transition_log) > cap:
            self._transition_log = self._transition_log[-(cap // 2):]
