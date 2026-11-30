"""PINode — the textbook velocity-form PI, with conditional integration.

Control law::

    error_t  = measurement_t - setpoint                       # exactly once, here
    delta_t  = k_p*(error_t - error_{t-1}) + k_i*error_t      # velocity form
    out_t    = clip(out_{t-1} + clip(delta_t, slew), [output_min, output_max])

(Åström & Hägglund, *Advanced PID Control*, 2006, section 13.4; Seborg et al. eq.
7-28.) ``k_i`` is the per-tick integral gain, ``K_c*h/T_i`` for SIMC gains with
sampling period ``h`` — the tuner installs it that way. ``out_{t-1}`` is the
knob's present value read back from the plant, so the knob itself is the
integrator state: tracking anti-windup needs no back-calculation, and a bumpless
retarget is ``error_{t-1} <- error_t``.

**Why the velocity form.** Using the position-form PI *value* ``k_p*e + k_i*I`` as
the *increment* would make the realised controller the SIMC PI in series with one
more (leaky) integrator. On the FOPDT design model the tuner identifies (knob level
-> PV, one sample of dead time) that loop is unstable with SIMC's own gains; this
law reproduces the SIMC design (the proof is ``tests/plants/test_closed_loop.py``'s
SIMC acceptance). There is no leaky integrator, no ``integral_decay``, no integral
pre-load and no ``track()``: this law has no counterpart for any of them.

The law also has:

* conditional integration (Åström & Hägglund): at a bound with the error
  pushing further into it, the integral increment ``k_i*error_t`` is dropped;
  the caller-suppressed ``accumulate_integral=False`` drops the same term;
* asymmetric slew with the ``max_increase == 0 => use max_decay`` rule;
* EMA with first-observation seeding to avoid cold-start bias;
* the disabled-controller short circuit when both gains are zero;
* bounded history with halve-on-overflow trimming;
* ``reset_integral`` clearing the controller's memory and the EMA.

``k_i == 0`` is the **P law**: velocity form cannot express a controller without
integral action, because every clip at a bound would move its operating point.
It is computed as Åström & Hägglund's incremental P (2006, Fig. 13.11B),
``delta_t = k_p*error_t + u_b - out_{t-1}``, with the bias ``u_b`` set at
engagement so the first tick does not step (``u_b = out - k_p*error``).

Deliberately: the setpoint is a resolved
:class:`~actuator.core.setpoint.ResolvedSetpoint`, never a mutable config field;
the node receives a scalar measurement and extracts no signal itself;
``action="reverse"`` expresses reverse-acting loops; there is no ``k_d``.

Stdlib only.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from actuator.core.config import ControllerConfig, check_action, strict_kwargs
from actuator.core.setpoint import (
    ResolvedSetpoint,
    Setpoint,
    coerce_resolved,
)

logger = logging.getLogger(__name__)

__all__ = [
    "PIConfig",
    "PINode",
    "PIState",
    "ResetScope",
    "velocity_pi_terms",
]


def velocity_pi_terms(
    error: float,
    previous_error: float | None,
    *,
    k_p: float,
    k_i: float,
    integrate: bool,
) -> tuple[float, float]:
    """``(p_term, i_term)`` of the velocity-form PI increment.

    ``delta = k_p*(error - previous_error) + k_i*error``. With no previous
    error on record (the first tick, or after a reset) the proportional term is
    zero, so engaging a controller never steps the knob. ``integrate=False``
    drops the integral term (conditional integration, or the caller's
    ``accumulate_integral=False``). One implementation for the kernel node and
    the ``ifc_pi`` pack law, so a defect cannot live in two copies.
    """
    previous = error if previous_error is None else previous_error
    p_term = k_p * (error - previous)
    i_term = k_i * error if integrate else 0.0
    return p_term, i_term


class ResetScope:
    """Scopes accepted by :meth:`PINode.reset`."""

    INTEGRAL = "integral"
    HISTORY = "history"
    ALL = "all"


@strict_kwargs
@dataclass
class PIConfig(ControllerConfig):
    """Configuration for :class:`PINode`. See :class:`ControllerConfig`."""

    action: str = "direct"
    """``direct``: ``error = measurement - setpoint`` (the PV rises when the plant
    needs more control effort). ``reverse``: ``error = setpoint - measurement``, for
    loops where the PV *falls* when effort is needed (for example the entropy
    floor)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        check_action(self.action)


@dataclass
class PIState:
    """Mutable node state. Everything here is checkpointed."""

    smoothed_measurement: float = 0.0
    ema_initialized: bool = False
    error_history: list[float] = field(default_factory=list)
    output_history: list[float] = field(default_factory=list)
    last_error: float | None = None
    """``error_{t-1}``: the error the law used on the last tick (EMA-smoothed when
    enabled). ``None`` until the first tick and after a reset, which makes the
    next tick's proportional term zero."""

    bias: float | None = None
    """The P law's operating point ``u_b`` (``k_i == 0`` only). ``None`` until
    engagement; set then so the first tick does not step."""

    last_raw_measurement: float | None = None
    """Last RAW measurement, for diagnostics and the decision record."""

    last_smoothed_measurement: float | None = None
    """Last post-EMA measurement: what a bumpless retarget re-evaluates."""


class PINode:
    """Velocity-form PI controller node (see the module docstring for the law)."""

    id_default = "pi"
    version = "2.0"
    """The state-format version: the contract refuses to resume a controller from a
    checkpoint whose version does not match."""

    def __init__(
        self,
        config: PIConfig,
        setpoint: Setpoint | ResolvedSetpoint,
        *,
        node_id: str | None = None,
    ) -> None:
        if not isinstance(config, PIConfig):
            raise TypeError(f"config must be a PIConfig, got {type(config).__name__}")
        # Copy, never alias. set_gains/derate_slew/load_state_dict all mutate the config,
        # so two nodes built from one recipe template would otherwise share a SIMC retune
        # and a tripwire derate.
        self.config = dataclasses.replace(config)
        self._setpoint: ResolvedSetpoint = coerce_resolved(setpoint)
        self.state = PIState()
        self.node_id = node_id or self.id_default

    # -- introspection ------------------------------------------------------

    @property
    def setpoint(self) -> ResolvedSetpoint:
        return self._setpoint

    @property
    def enabled(self) -> bool:
        return not (self.config.k_p == 0 and self.config.k_i == 0)

    @property
    def is_p_law(self) -> bool:
        """The P law: proportional gain, no integral gain (see the module docstring)."""
        return self.config.k_i == 0 and self.config.k_p > 0

    def _error(self, measurement: float) -> float:
        e = self._setpoint.error(measurement)
        return -e if self.config.action == "reverse" else e

    # -- one tick -----------------------------------------------------------

    def update(
        self,
        measurement: float,
        output_current: float,
        accumulate_integral: bool = True,
    ) -> tuple[float, dict[str, Any]]:
        """Advance one control tick.

        Args:
            measurement: The raw process variable. Never pre-subtract the
                setpoint — subtraction happens here, exactly once.
            output_current: The knob's present value, read back from the plant.
                It is the integrator state of the velocity form.
            accumulate_integral: When False the integral increment is dropped;
                the proportional term still responds.

        Returns:
            ``(output_new, decision)``.
        """
        # EMA smoothing runs before the disabled-controller short circuit so
        # smoothed state stays live even when the node is off.
        raw_measurement = measurement
        if self.config.ema_alpha > 0:
            if not self.state.ema_initialized:
                # Seed with the actual value: 0.9*0.0 + 0.1*0.35 = 0.035 would
                # be a 10x cold-start bias.
                self.state.smoothed_measurement = measurement
                self.state.ema_initialized = True
            else:
                self.state.smoothed_measurement = (
                    (1 - self.config.ema_alpha) * self.state.smoothed_measurement
                    + self.config.ema_alpha * measurement
                )
            measurement = self.state.smoothed_measurement

        self.state.last_raw_measurement = float(raw_measurement)
        self.state.last_smoothed_measurement = float(measurement)

        smoothed_for_log = (
            float(self.state.smoothed_measurement)
            if self.config.ema_alpha > 0
            else float(raw_measurement)
        )

        error = self._error(measurement)
        previous_error = self.state.last_error

        # Disabled controller: the knob passes through untouched.
        if self.config.k_p == 0 and self.config.k_i == 0:
            self.state.last_error = float(error)
            decision = {
                "node": self.node_id,
                "raw_measurement": float(raw_measurement),
                "smoothed_measurement": smoothed_for_log,
                "setpoint": self._setpoint.display,
                "setpoint_kind": self._setpoint.kind,
            "band": [self._setpoint.lo, self._setpoint.hi] if self._setpoint.kind == "band" else None,
                "error": float(error),
                "previous_error": previous_error,
                "accumulate_integral": accumulate_integral,
                "p_term": 0.0,
                "i_term": 0.0,
                "delta": 0.0,
                "output_old": float(output_current),
                "output_new": float(output_current),
                "saturated": False,
                "enabled": False,
            }
            return output_current, decision

        # Conditional integration (Astrom & Hagglund): at a bound with the error
        # pushing further into it, the integral increment is dropped.
        at_upper = output_current >= self.config.output_max
        at_lower = output_current <= self.config.output_min
        integrate = accumulate_integral and not (
            at_upper and error > 0 or at_lower and error < 0
        )

        if self.config.k_i == 0:
            # The P law (Astrom & Hagglund 2006, Fig. 13.11B): the position-form P
            # output u_b + k_p*e, written as an increment from the applied knob.
            if self.state.bias is None:
                self.state.bias = float(output_current) - self.config.k_p * error
            p_term = self.config.k_p * error + self.state.bias - output_current
            i_term = 0.0
        else:
            p_term, i_term = velocity_pi_terms(
                error,
                previous_error,
                k_p=self.config.k_p,
                k_i=self.config.k_i,
                integrate=integrate,
            )

        # Asymmetric slew; max_increase == 0 means "symmetric".
        effective_max_increase = (
            self.config.max_increase if self.config.max_increase > 0 else self.config.max_decay
        )
        delta = p_term + i_term
        delta = max(delta, -self.config.max_decay)
        delta = min(delta, effective_max_increase)

        output_new = output_current + delta

        clipped = max(self.config.output_min, min(self.config.output_max, output_new))
        saturated = clipped != output_new
        output_new = clipped

        max_hist = self.config.max_history
        self.state.error_history.append(error)
        if len(self.state.error_history) > max_hist:
            self.state.error_history = self.state.error_history[-(max_hist // 2):]

        self.state.output_history.append(output_new)
        if len(self.state.output_history) > max_hist:
            self.state.output_history = self.state.output_history[-(max_hist // 2):]

        self.state.last_error = float(error)

        decision = {
            "node": self.node_id,
            "raw_measurement": float(raw_measurement),
            "smoothed_measurement": smoothed_for_log,
            "setpoint": self._setpoint.display,
            "setpoint_kind": self._setpoint.kind,
            "band": [self._setpoint.lo, self._setpoint.hi] if self._setpoint.kind == "band" else None,
            "error": float(error),
            "previous_error": previous_error,
            "accumulate_integral": accumulate_integral,
            "integrating": bool(integrate) and self.config.k_i != 0,
            "p_term": float(p_term),
            "i_term": float(i_term),
            "delta": float(delta),
            "output_old": float(output_current),
            "output_new": float(output_new),
            "saturated": bool(saturated),
            "enabled": True,
            "gains": {"k_p": float(self.config.k_p), "k_i": float(self.config.k_i)},
        }
        return output_new, decision

    # -- composition hooks -------------------------------------------------

    def retarget(
        self, setpoint: Setpoint | ResolvedSetpoint, *, bumpless: bool = True
    ) -> dict[str, object]:
        """Move the setpoint; bumpless by default. Returns an audit record.

        Velocity form makes the transfer a one-line memory edit: the
        error the next tick differences against is re-evaluated under the new
        setpoint at the last measurement the law used, ``error_{t-1} <- error_t``,
        so the setpoint step itself never reaches the proportional term while a
        genuine change in the measurement still does. With no measurement on record
        yet (the post-rollback ``reset() -> retarget()`` sequence) there is nothing
        to edit: the next tick has no previous error and does not step.

        The P law (``k_i == 0``) has no bumpless retarget: its bias ``u_b`` is the
        operating point fixed at engagement, not a tracking variable. Moving it by
        ``k_p*(error_old - error_new)`` would absorb the setpoint change and hold
        the output at ``u_b + k_p*(y - r_old)`` for good: the loop would keep
        regulating to the old setpoint. So the step reaches its P term, as a P
        controller's must, and the record says so.

        ``bumpless=False`` leaves the memory alone, so the setpoint step reaches
        the proportional term on the next tick — a deliberate setpoint change.
        """
        old = self._setpoint.display
        measured = self.state.last_smoothed_measurement
        error_old = None if measured is None else self._error(measured)
        self._setpoint = coerce_resolved(setpoint)
        record: dict[str, object] = {
            "node": self.node_id,
            "old": old,
            "new": self._setpoint.display,
            "bumpless": bumpless,
            "transfer": "none",
        }
        if not bumpless:
            return record
        if self.config.k_i == 0:
            record["reason"] = (
                "the P law's bias is its engagement operating point; the setpoint "
                "step reaches the proportional term"
            )
            return record
        if measured is None or error_old is None:
            record["transfer"] = "next_tick"
            record["reason"] = "no measurement on record; the next tick does not step"
            return record
        error_new = self._error(measured)
        record["transfer"] = "previous_error"
        self.state.last_error = float(error_new)
        record["previous_error"] = float(error_new)
        return record

    def reengage(self) -> None:
        """Forget ``error_{t-1}``: the next tick has no proportional term.

        The graph calls this when the node takes its knob back after a phase
        window in which another writer owned it. The stored previous error belongs
        to the trajectory before that window, and differencing against it kicks
        the knob. This is the standard bumpless switch
        for the velocity form. The P law keeps its bias, its engagement operating
        point (see :meth:`retarget`).
        """
        self.state.last_error = None

    def set_gains(self, k_p: float, k_i: float) -> None:
        """Overwrite gains (the SIMC re-tune edge). Bounds/slew are untouched.

        Velocity form makes a retune bumpless by construction: the knob carries
        the accumulated action and the new gains act only on the next
        increment. Validated **here**, at the write. A retune may not remove the
        integral gain: the P law is a different controller (it holds a bias, not
        an integrator), and a tuner that silently turned a PI node into a P node
        would change the controller behind the operator's back. The other
        direction, a tuner targeting a P-law node, is refused when the graph is
        built (``TunerStage.validate``).
        """
        for name, value in (("k_p", k_p), ("k_i", k_i)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"set_gains({name}=...) must be a real number, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"set_gains({name}=...) must be finite, got {value!r}")
            if float(value) < 0.0:
                raise ValueError(f"set_gains({name}=...) must be >= 0, got {value!r}")
        if float(k_i) <= 0.0:
            raise ValueError(
                f"set_gains(k_i={k_i!r}) would retune this node to the P law, silently "
                f"removing its integral action. Clamp the tuner instead "
                f"(SIMCTuner(k_i_min=...)), or construct the node P-only if that is "
                f"the intent."
            )
        self.config.k_p = float(k_p)
        self.config.k_i = float(k_i)

    def derate_slew(self, factor: float) -> dict[str, float]:
        """Scale both slew limits (the tripwire's first-strike action).

        A first tripwire strike halves ``max_increase`` and ``max_decay``
        (``factor=0.5``).
        """
        if not (0.0 < factor <= 1.0):
            raise ValueError(f"derate factor must be in (0, 1], got {factor}")
        self.config.max_increase = float(self.config.max_increase * factor)
        self.config.max_decay = float(self.config.max_decay * factor)
        return {"max_increase": self.config.max_increase, "max_decay": self.config.max_decay}

    def reset(self, scope: str = ResetScope.INTEGRAL) -> None:
        """Clear state. ``INTEGRAL`` clears the controller's memory — the previous
        error, the P law's bias and the EMA — so the next tick
        engages without a step and the smoothed signal re-seeds rather than
        carrying pre-rollback history."""
        if scope not in (ResetScope.INTEGRAL, ResetScope.HISTORY, ResetScope.ALL):
            raise ValueError(f"unknown reset scope {scope!r}")
        if scope in (ResetScope.INTEGRAL, ResetScope.ALL):
            self.state.smoothed_measurement = 0.0
            self.state.ema_initialized = False
            self.state.last_error = None
            self.state.bias = None
            self.state.last_raw_measurement = None
            self.state.last_smoothed_measurement = None
        if scope in (ResetScope.HISTORY, ResetScope.ALL):
            self.state.error_history = []
            self.state.output_history = []

    def reset_integral(self) -> None:
        """Alias for ``reset(ResetScope.INTEGRAL)``."""
        self.reset(ResetScope.INTEGRAL)

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "smoothed_measurement": self.state.smoothed_measurement,
            "ema_initialized": self.state.ema_initialized,
            "error_history": list(self.state.error_history),
            "output_history": list(self.state.output_history),
            "last_error": self.state.last_error,
            "bias": self.state.bias,
            "last_raw_measurement": self.state.last_raw_measurement,
            "last_smoothed_measurement": self.state.last_smoothed_measurement,
            "setpoint": self._setpoint.as_dict(),
            "gains": {"k_p": self.config.k_p, "k_i": self.config.k_i},
            "slew": {
                "max_increase": self.config.max_increase,
                "max_decay": self.config.max_decay,
            },
        }

    def load_state_dict(self, d: dict) -> None:
        self.state.smoothed_measurement = d.get("smoothed_measurement", 0.0)
        self.state.ema_initialized = d.get("ema_initialized", False)
        self.state.error_history = list(d.get("error_history", []))
        self.state.output_history = list(d.get("output_history", []))
        self.state.last_error = d.get("last_error")
        self.state.bias = d.get("bias")
        self.state.last_raw_measurement = d.get("last_raw_measurement")
        self.state.last_smoothed_measurement = d.get("last_smoothed_measurement")
        sp = d.get("setpoint")
        if sp is not None:
            self._setpoint = ResolvedSetpoint.from_dict(sp)
        gains = d.get("gains")
        if gains is not None:
            self.config.k_p = float(gains["k_p"])
            self.config.k_i = float(gains["k_i"])
        slew = d.get("slew")
        if slew is not None:
            self.config.max_increase = float(slew["max_increase"])
            self.config.max_decay = float(slew["max_decay"])
