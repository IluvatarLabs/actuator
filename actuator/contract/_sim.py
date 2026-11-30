"""The stdlib first-order plant behind :mod:`actuator.contract.simhost`.

    y[t+1] = a1 * y[t] + b0(t) * u[t] + sigma * eps[t]

with steady-state gain ``K = b0 / (1 - a1)``. By default the plant is
reverse-acting (``b0 < 0`` => ``K < 0``): raising the knob lowers the process
variable, e.g. more anchoring lambda, less hidden-state drift.

The drifting-gain variant exists because plant gain K changes during training,
and a controller with fixed gains is tuned for exactly one point on that curve.

**Why this lives in the package and not in ``tests/``.** The reference host — the
thing every adapter is measured against by the conformance battery — is built on
it, and a conformance suite that imports from ``tests/`` cannot be run by anyone
writing an adapter outside this repo. It is private (``_sim``) and stdlib-only;
``tests/plants/fopdt.py`` re-exports it for the plant tests.

Fault injection lives here too, because the faults are properties of the *plant*
(a NaN episode, a gain excursion, a stalled trainer), not of the contract.

Stdlib only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass


class FOPDTPlant:
    """Discrete first-order plant with an optionally time-varying input gain."""

    def __init__(
        self,
        *,
        a1: float = 0.85,
        b0: float = -0.05,
        y0: float = 1.0,
        noise_sigma: float = 0.0,
        seed: int = 0,
        gain_drift: Callable[[int], float] | None = None,
        y_min: float = 0.0,
        y_max: float = float("inf"),
    ) -> None:
        if not (-1.0 < a1 < 1.0):
            raise ValueError(f"a1 must be a stable pole in (-1, 1), got {a1}")
        self.a1 = a1
        self.b0_nominal = b0
        self.y = y0
        self.noise_sigma = noise_sigma
        self._rng = random.Random(seed)
        self.gain_drift = gain_drift
        self.y_min = y_min
        self.y_max = y_max
        self.t = 0

    @property
    def b0(self) -> float:
        """Input gain at the current step."""
        if self.gain_drift is None:
            return self.b0_nominal
        return self.b0_nominal * self.gain_drift(self.t)

    @property
    def K(self) -> float:
        """Steady-state gain ``b0 / (1 - a1)``."""
        return self.b0 / (1.0 - self.a1)

    def steady_state(self, u: float) -> float:
        """PV the plant settles to for a held input."""
        return self.b0 * u / (1.0 - self.a1)

    def step(self, u: float) -> float:
        """Apply ``u`` for one sample and return the new PV."""
        noise = self._rng.gauss(0.0, self.noise_sigma) if self.noise_sigma > 0 else 0.0
        y_next = self.a1 * self.y + self.b0 * u + noise
        self.y = min(self.y_max, max(self.y_min, y_next))
        self.t += 1
        return self.y

    def reset(self, y0: float, seed: int | None = None) -> None:
        self.y = y0
        self.t = 0
        if seed is not None:
            self._rng = random.Random(seed)


def exponential_drift(total_steps: int, factor: float) -> Callable[[int], float]:
    """Gain multiplier rising smoothly from 1 to ``factor`` over the run.

    Exponential, so the gain can grow by orders of magnitude over a run rather
    than linearly.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if factor <= 0:
        raise ValueError("factor must be positive")
    log_factor = math.log(factor)

    def drift(t: int) -> float:
        frac = min(1.0, max(0.0, t / total_steps))
        return math.exp(log_factor * frac)

    return drift


def step_drift(at_step: int, factor: float) -> Callable[[int], float]:
    """A single abrupt gain change — the covariance-reset stress case."""

    def drift(t: int) -> float:
        return factor if t >= at_step else 1.0

    return drift


def integrated_absolute_error(trace: list[float], setpoint: float) -> float:
    """IAE, the standard scalar for comparing two closed-loop arms."""
    return sum(abs(y - setpoint) for y in trace)


def band_violation(trace: list[float], lo: float, hi: float) -> float:
    """Total distance outside a band — the deadband analogue of IAE."""
    total = 0.0
    for y in trace:
        if y > hi:
            total += y - hi
        elif y < lo:
            total += lo - y
    return total


# ---------------------------------------------------------------------------
# Fault injection — the conformance battery's adversary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fault:
    """Base: a scripted misbehaviour with a step window."""

    start: int
    length: int = 1

    def active(self, step: int) -> bool:
        return self.start <= step < self.start + self.length


@dataclass(frozen=True)
class NanEpisode(Fault):
    """A sensor emits NaN/Inf for a window.

    The kernel's answer is HOLD-then-escalate: the laws never see it, the
    knob keeps its value, and a run of holds becomes a ``halt`` rather than a
    frozen-but-green outage. ``tests/contract/test_faults.py`` asserts exactly that.
    """

    signal: str = "probe/drift"
    value: float = float("nan")


@dataclass(frozen=True)
class GainDrift(Fault):
    """The plant's input gain moves by ``factor`` over ``length`` steps."""

    factor: float = 10.0


@dataclass(frozen=True)
class Stall(Fault):
    """The plant stops responding to the knob — a wedged trainer.

    Distinct from a NaN: every signal stays finite and plausible, which is why a
    liveness check has to be a *predicate on movement*, not on finiteness.
    """


class FaultInjector:
    """Applies a fault script to a plant + signal dict. Deterministic in ``step``."""

    def __init__(self, faults: Callable | list | tuple = ()) -> None:
        self.faults = tuple(faults)

    def gain_multiplier(self, step: int) -> float:
        m = 1.0
        for fault in self.faults:
            if isinstance(fault, GainDrift) and step >= fault.start:
                frac = min(1.0, (step - fault.start) / max(1, fault.length))
                m *= math.exp(math.log(fault.factor) * frac)
        return m

    def stalled(self, step: int) -> bool:
        return any(isinstance(f, Stall) and f.active(step) for f in self.faults)

    def corrupt(self, step: int, signals: dict) -> dict:
        out = dict(signals)
        for fault in self.faults:
            if isinstance(fault, NanEpisode) and fault.active(step) and fault.signal in out:
                out[fault.signal] = fault.value
        return out

    def active_at(self, step: int) -> tuple:
        return tuple(type(f).__name__ for f in self.faults if f.active(step))
