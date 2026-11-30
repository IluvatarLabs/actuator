"""The five controller laws of the pack interface, as pure pack controllers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.core.graph import FilteredDerivativeStage
from actuator.core.pi import velocity_pi_terms
from actuator.packs.runtime import ControlAction, Controller, Measurement

__all__ = [
    "DEFAULT_LAW",
    "FilteredDerivativeStage",
    "IFCPILaw",
    "NUPILaw",
    "PositionPILaw",
    "RebalanceLaw",
    "StookePIDLaw",
    "ThresholdLaw",
    "resolve_law",
]

DEFAULT_LAW = "ifc_pi"


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _scalar(measurement: Measurement) -> float:
    if isinstance(measurement.value, tuple):
        raise TypeError(f"law requires a scalar measurement, got {measurement.value!r}")
    return _finite("measurement", measurement.value)


def _error(measurement: float, setpoint: Any, action: str) -> float:
    error = measurement - _finite("setpoint", setpoint)
    if action == "reverse":
        return -error
    if action != "direct":
        raise ValueError("action must be 'direct' or 'reverse'")
    return error


_NO_VELOCITY_P = (
    "{law} needs integral_gain > 0: a velocity-form law without integral action "
    "loses its operating point at every clip. Proportional-only control is the "
    "kernel's P law: a recipe's `law: p`, or a contract `kind: pi` controller with "
    "`k_i: 0`."
)


def _bounded_delta(current: float, requested: float, limit: float) -> float:
    return current + max(-limit, min(limit, requested - current))


@dataclass(frozen=True)
class IFCPILaw:
    """Velocity-form PI with measurement EMA, deadband and conditional integration.

    ``delta = proportional_gain*(e_t - e_{t-1}) + integral_gain*e_t``, the same
    law and the same function as the kernel's ``PINode``
    (:func:`actuator.core.pi.velocity_pi_terms`). Lowered onto one knob,
    ``state["output"]`` is the knob read back from the plant (``u_{t-1}``), so the
    knob is the integrator.
    """

    output: str
    proportional_gain: float = 2.0
    integral_gain: float = 0.5
    output_min: float = 0.0
    output_max: float = 0.5
    max_delta: float = 0.0005
    deadband: float = 0.0
    ema_alpha: float = 0.0
    action: str = "direct"
    name: str = field(default="ifc_pi", init=False)

    def __post_init__(self) -> None:
        for name in (
            "proportional_gain",
            "integral_gain",
            "output_min",
            "output_max",
            "max_delta",
            "deadband",
            "ema_alpha",
        ):
            _finite(name, getattr(self, name))
        if not 0 <= self.ema_alpha <= 1:
            raise ValueError("ema_alpha must be in [0, 1]")
        if self.integral_gain == 0:
            # The velocity form cannot hold an operating point without integral
            # action: every clip at a bound would move it. One P law exists, the
            # kernel's (PINode at k_i == 0, a bias set at engagement).
            raise ValueError(_NO_VELOCITY_P.format(law="ifc_pi"))
        if self.max_delta <= 0 or self.deadband < 0 or self.output_min > self.output_max:
            raise ValueError(
                "ifc_pi needs max_delta > 0, deadband >= 0 and output_min <= output_max"
            )
        _error(0.0, 0.0, self.action)

    def reengage(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Forget the previous error: the next tick has no proportional term."""
        return {k: v for k, v in state.items() if k != "previous_error"}

    def decide(
        self, measurement: Measurement, setpoint: Any, state: Mapping[str, Any]
    ) -> tuple[ControlAction, dict[str, Any]]:
        prior = dict(state)
        raw = _scalar(measurement)
        initialized = bool(prior.get("ema_initialized", False))
        previous_smoothed = float(prior.get("smoothed_measurement", raw))
        if self.ema_alpha > 0:
            smoothed = (
                raw
                if not initialized
                else (1 - self.ema_alpha) * previous_smoothed + self.ema_alpha * raw
            )
            initialized = True
        else:
            smoothed = raw
        error = _error(smoothed, setpoint, self.action)
        if abs(error) <= self.deadband:
            error = 0.0
        output_old = float(
            prior.get("output", max(self.output_min, min(self.output_max, 0.0)))
        )
        previous_error = prior.get("previous_error")
        pushes_upper = output_old >= self.output_max and error > 0
        pushes_lower = output_old <= self.output_min and error < 0
        p_term, i_term = velocity_pi_terms(
            error,
            None if previous_error is None else float(previous_error),
            k_p=self.proportional_gain,
            k_i=self.integral_gain,
            integrate=not (pushes_upper or pushes_lower),
        )
        requested = output_old + p_term + i_term
        slewed = _bounded_delta(output_old, requested, self.max_delta)
        output = max(self.output_min, min(self.output_max, slewed))
        new_state = {
            "previous_error": error,
            "smoothed_measurement": smoothed,
            "ema_initialized": initialized,
            "output": output,
        }
        audit = {
            "law": self.name,
            "measurement": raw,
            "smoothed_measurement": smoothed,
            "error": error,
            "previous_error": previous_error,
            "p_term": p_term,
            "i_term": i_term,
            "conditional_hold": pushes_upper or pushes_lower,
            "output_old": output_old,
            "output_new": output,
        }
        return ControlAction({self.output: output}, audit=audit), new_state


@dataclass(frozen=True)
class NUPILaw:
    """νPI: raw error on I, EMA difference on P (ICML 2024 form)."""

    output: str
    proportional_gain: float = 0.0
    integral_gain: float = 1.0
    ema_nu: float = 0.0
    step_size: float = 1.0
    output_min: float = 0.0
    output_max: float = 100.0
    max_delta: float = 1.0
    action: str = "direct"
    name: str = field(default="nupi", init=False)

    def __post_init__(self) -> None:
        for name in (
            "proportional_gain",
            "integral_gain",
            "ema_nu",
            "step_size",
            "output_min",
            "output_max",
            "max_delta",
        ):
            _finite(name, getattr(self, name))
        if not 0 <= self.ema_nu < 1:
            raise ValueError("ema_nu must be in [0, 1)")
        if self.step_size <= 0 or self.max_delta <= 0:
            raise ValueError("step_size and max_delta must be positive")
        if self.integral_gain == 0:
            raise ValueError(_NO_VELOCITY_P.format(law="nupi"))
        if self.output_min > self.output_max:
            raise ValueError("output_min exceeds output_max")
        _error(0.0, 0.0, self.action)

    def decide(
        self, measurement: Measurement, setpoint: Any, state: Mapping[str, Any]
    ) -> tuple[ControlAction, dict[str, Any]]:
        prior = dict(state)
        error = _error(_scalar(measurement), setpoint, self.action)
        p_previous = float(prior.get("p_ema", 0.0))
        p_input = self.ema_nu * p_previous + (1 - self.ema_nu) * error
        delta = self.step_size * (
            self.integral_gain * error
            + self.proportional_gain * (p_input - p_previous)
        )
        output_old = float(
            prior.get("output", max(self.output_min, min(self.output_max, 0.0)))
        )
        output = _bounded_delta(output_old, output_old + delta, self.max_delta)
        output = max(self.output_min, min(self.output_max, output))
        new_state = {"p_ema": p_input, "output": output}
        return (
            ControlAction(
                {self.output: output},
                audit={
                    "law": self.name,
                    "error": error,
                    "i_input": error,
                    "p_input": p_input,
                    "p_previous": p_previous,
                    "delta": delta,
                    "output_new": output,
                },
            ),
            new_state,
        )


@dataclass(frozen=True)
class PositionPILaw:
    """Stooke's position-form P+I component, with I projection at zero."""

    output: str
    proportional_gain: float = 0.1
    integral_gain: float = 0.01
    proportional_ema: float = 0.95
    output_min: float = 0.0
    output_max: float = 100.0
    action: str = "direct"
    name: str = field(default="stooke_pi", init=False)

    def __post_init__(self) -> None:
        for name in (
            "proportional_gain",
            "integral_gain",
            "proportional_ema",
            "output_min",
            "output_max",
        ):
            _finite(name, getattr(self, name))
        if not 0 <= self.proportional_ema < 1:
            raise ValueError("proportional_ema must be in [0, 1)")
        if self.output_min > self.output_max:
            raise ValueError("output_min exceeds output_max")
        _error(0.0, 0.0, self.action)

    def decide(
        self, measurement: Measurement, setpoint: Any, state: Mapping[str, Any]
    ) -> tuple[ControlAction, dict[str, Any]]:
        error = _error(_scalar(measurement), setpoint, self.action)
        integral = max(0.0, float(state.get("integral", 0.0)) + self.integral_gain * error)
        p_previous = float(state.get("p_ema", 0.0))
        p_ema = self.proportional_ema * p_previous + (1 - self.proportional_ema) * error
        output = max(
            self.output_min,
            min(self.output_max, self.proportional_gain * p_ema + integral),
        )
        return (
            ControlAction({self.output: output}, audit={"p": p_ema, "i": integral}),
            {"integral": integral, "p_ema": p_ema},
        )


@dataclass(frozen=True)
class _DerivativeConfig:
    """Serializable parameters for the real core.graph derivative stage."""

    gain: float
    delay: int
    ema: float
    name: str = field(default="filtered_derivative", init=False)


@dataclass(frozen=True)
class StookePIDLaw:
    """A lowering descriptor for position PI + a core graph derivative stage."""

    output: str
    proportional_gain: float = 0.1
    integral_gain: float = 0.01
    derivative_gain: float = 0.01
    derivative_delay: int = 10
    proportional_ema: float = 0.95
    derivative_ema: float = 0.95
    output_min: float = 0.0
    output_max: float = 100.0
    action: str = "direct"
    name: str = field(default="stooke_pid", init=False)
    pi: PositionPILaw = field(init=False)
    derivative: _DerivativeConfig = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "pi",
            PositionPILaw(
                output=self.output,
                proportional_gain=self.proportional_gain,
                integral_gain=self.integral_gain,
                proportional_ema=self.proportional_ema,
                output_min=self.output_min,
                output_max=self.output_max,
                action=self.action,
            ),
        )
        object.__setattr__(
            self,
            "derivative",
            _DerivativeConfig(
                gain=self.derivative_gain,
                delay=self.derivative_delay,
                ema=self.derivative_ema,
            ),
        )

    def lower_plan(
        self,
        *,
        controller_id: str,
        measurement: str,
        knob: str,
        mode: str,
        phases: Sequence[str] | None,
        subscribe: Mapping[str, Any],
        setpoint: Any,
    ) -> tuple[Mapping[str, Any], ...]:
        """Return two declared stages; neither calls the other internally."""
        pi_id = f"{controller_id}.pi"
        common = {
            "mode": mode,
            "phases": None if phases is None else list(phases),
            "subscribe": dict(subscribe),
        }
        return (
            {
                **common,
                "id": pi_id,
                "kind": "pack",
                "component": "stooke_pi",
                "measurement": measurement,
                "knob": None,
                "setpoint": setpoint,
            },
            {
                **common,
                "id": controller_id,
                "kind": "filtered_derivative",
                "measurement": measurement,
                "base": f"node:{pi_id}",
                "knob": knob,
                "gain": self.derivative.gain,
                "delay": self.derivative.delay,
                "ema": self.derivative.ema,
                "output_min": self.output_min,
                "output_max": self.output_max,
                "runs_after": [pi_id],
            },
        )


@dataclass(frozen=True)
class ThresholdLaw:
    """Scalar reflex with hysteresis and a k-of-n breach window."""

    output: str
    threshold: float
    hysteresis: float = 0.0
    k: int = 1
    n: int = 1
    active_value: float = 1.0
    direction: str = "above"
    statistic: str = "value"
    verbs: tuple[str, ...] = ()
    verb_patience: Mapping[str, int] = field(default_factory=dict)
    name: str = field(default="threshold", init=False)

    def __post_init__(self) -> None:
        _finite("threshold", self.threshold)
        _finite("hysteresis", self.hysteresis)
        _finite("active_value", self.active_value)
        if self.direction not in ("above", "below"):
            raise ValueError("direction must be 'above' or 'below'")
        if self.hysteresis < 0 or not 1 <= self.k <= self.n:
            raise ValueError("hysteresis must be nonnegative and patience needs 1 <= k <= n")
        object.__setattr__(self, "verbs", tuple(self.verbs))
        patience = {str(verb): int(ticks) for verb, ticks in self.verb_patience.items()}
        if any(ticks < 1 for ticks in patience.values()):
            raise ValueError("verb patience must be at least one active tick")
        object.__setattr__(self, "verb_patience", patience)

    def _statistic(self, measurement: Measurement) -> float:
        if self.statistic == "value":
            return _scalar(measurement)
        try:
            return _finite(self.statistic, measurement.meta[self.statistic])
        except KeyError:
            raise KeyError(
                f"measurement {measurement.name!r} has no statistic {self.statistic!r}"
            ) from None

    def decide(
        self, measurement: Measurement, setpoint: Any, state: Mapping[str, Any]
    ) -> tuple[ControlAction, dict[str, Any]]:
        del setpoint
        value = self._statistic(measurement)
        active = bool(state.get("active", False))
        if self.direction == "above":
            sample_breach = value >= self.threshold
            clear = value < self.threshold - self.hysteresis
        else:
            sample_breach = value <= self.threshold
            clear = value > self.threshold + self.hysteresis
        window = [bool(v) for v in state.get("window", ())]
        window.append(sample_breach)
        window = window[-self.n :]
        if active:
            active = not clear
        elif len(window) >= self.n and sum(window) >= self.k:
            active = True
        active_ticks = int(state.get("active_ticks", 0)) + 1 if active else 0
        new_state = {"active": active, "active_ticks": active_ticks, "window": window}
        targets = {self.output: self.active_value} if active else {}
        delayed_verbs = tuple(
            verb
            for verb, patience in sorted(self.verb_patience.items())
            if active and active_ticks >= patience
        )
        verbs = tuple(dict.fromkeys((*self.verbs, *delayed_verbs))) if active else ()
        return (
            ControlAction(
                targets,
                verbs,
                {
                    "law": self.name,
                    "statistic": self.statistic,
                    "value": value,
                    "active": active,
                    "active_ticks": active_ticks,
                    "breaches": sum(window),
                    "window": len(window),
                },
            ),
            new_state,
        )


def _softmax(values: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    scaled = [value / temperature for value in values]
    offset = max(scaled)
    exps = [math.exp(value - offset) for value in scaled]
    total = sum(exps)
    return tuple(value / total for value in exps)


@dataclass(frozen=True)
class RebalanceLaw:
    """DWA relative-rate balancing or FAMO's post-actuation two-phase update."""

    output: str
    method: str = "dwa"
    temperature: float = 2.0
    learning_rate: float = 0.025
    epsilon: float = 1e-8
    name: str = field(default="rebalance", init=False)

    def __post_init__(self) -> None:
        for name in ("temperature", "learning_rate", "epsilon"):
            _finite(name, getattr(self, name))
        if self.method not in ("dwa", "famo"):
            raise ValueError("rebalance method must be 'dwa' or 'famo'")
        if self.temperature <= 0 or self.learning_rate <= 0 or self.epsilon <= 0:
            raise ValueError("rebalance temperature, learning_rate and epsilon must be positive")

    def decide(
        self, measurement: Measurement, setpoint: Any, state: Mapping[str, Any]
    ) -> tuple[ControlAction, dict[str, Any]]:
        del setpoint
        if not isinstance(measurement.value, tuple) or not measurement.value:
            raise TypeError("rebalance requires a non-empty vector measurement")
        losses = tuple(_finite("loss", value) for value in measurement.value)
        if any(value <= 0 for value in losses):
            raise ValueError("rebalance losses must be positive")
        width = len(losses)
        previous = tuple(float(v) for v in state.get("previous_losses", ()))
        if previous and len(previous) != width:
            raise ValueError("task-loss width changed across rebalance ticks")

        if self.method == "dwa":
            older = tuple(float(v) for v in state.get("older_losses", ()))
            if previous and older:
                relative_rates = tuple(p / max(o, self.epsilon) for p, o in zip(previous, older))
                probabilities = _softmax(relative_rates, self.temperature)
            else:
                relative_rates = (1.0,) * width
                probabilities = (1.0 / width,) * width
            weights = tuple(width * p for p in probabilities)
            new_state = {
                "older_losses": list(previous) if previous else list(losses),
                "previous_losses": list(losses),
            }
        else:
            logits = [float(v) for v in state.get("logits", (0.0,) * width)]
            if len(logits) != width:
                raise ValueError("FAMO logit width does not match task losses")
            probabilities = _softmax(logits)
            if previous:
                improvements = [
                    math.log(max(old, self.epsilon)) - math.log(max(new, self.epsilon))
                    for old, new in zip(previous, losses)
                ]
                mean = sum(p * d for p, d in zip(probabilities, improvements))
                # The softmax-Jacobian gradient from FAMO's post-step update.
                logits = [
                    logit - self.learning_rate * p * (delta - mean)
                    for logit, p, delta in zip(logits, probabilities, improvements)
                ]
                probabilities = _softmax(logits)
            weights = tuple(width * p for p in probabilities)
            relative_rates = tuple(
                math.log(max(old, self.epsilon)) - math.log(max(new, self.epsilon))
                for old, new in zip(previous, losses)
            ) if previous else (0.0,) * width
            new_state = {"previous_losses": list(losses), "logits": logits}

        return (
            ControlAction(
                {self.output: weights},
                audit={
                    "law": self.name,
                    "method": self.method,
                    "relative_rates": relative_rates,
                    "weights": weights,
                    "sense_post_actuation": self.method == "famo",
                },
            ),
            new_state,
        )


_LAW_TYPES: dict[str, type[Controller]] = {
    "ifc_pi": IFCPILaw,
    "pi": IFCPILaw,
    "nupi": NUPILaw,
    "stooke_pid": StookePIDLaw,
    "threshold": ThresholdLaw,
    "rebalance": RebalanceLaw,
}


def resolve_law(name: str) -> type[Controller]:
    """Resolve a shipped law name. ``pi`` is also accepted, for ``ifc_pi``."""

    try:
        return _LAW_TYPES[name]
    except KeyError:
        raise KeyError(f"unknown controller law {name!r}; have {sorted(_LAW_TYPES)}") from None
