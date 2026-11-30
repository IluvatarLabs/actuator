"""AHC v1 — the read surface: SignalFrame and signal registration.

Two load-bearing decisions:

* **Controllers sense a serializable frame, never the host's state object.**
  Composer hands algorithms the whole mutable ``State`` (``state.py:257+``):
  maximal power and unauditable reads. The ``SignalFrame`` is serializable by
  construction, so what a controller read is written into the audit (the
  ``sensor.trace`` row) and identified by :func:`frame_digest`.
* **Staleness is first-class.** Every signal carries ``as_of_step``, because an
  eval-derived probe is stale by the time it arrives. A controller
  declares ``max_staleness`` per input and the kernel withholds the tick rather
  than feeding it something older (``events.CadenceGate``).

Registration mirrors Interactive Training 2's accessor-bound knob registry
(``yuntian-group/interactive-training``, tag ``v2.0.2``, ``knobs.py:10-58``) on the
sensing side: ``push`` signals arrive from anywhere (eval workers, subprocesses)
with an honest ``as_of_step``; ``pull`` closures run at the control point on the
decision rank; ``host`` signals are the ones the adapter promises every frame.

Every signal declares its **reduce mode** at registration. That is a
registration-time requirement, not a runtime one: a controller reading an
unreduced per-rank loss is a rank-divergence bug that must be impossible to
express, not one to detect later.

Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from actuator.contract.events import Cadence
from actuator.errors import ActuatorRefusal

__all__ = [
    "REDUCE_MODES",
    "SignalFrame",
    "SignalMode",
    "SignalRegistry",
    "SignalSpec",
    "SignalValue",
    "UnknownSignalError",
    "frame_digest",
]

WIRE_VERSION = 1

REDUCE_MODES = ("mean", "max", "min", "sum", "rank0")


class SignalMode:
    HOST = "host"
    """The adapter promises this signal on every frame it declares it for."""

    PUSH = "push"
    """Reported asynchronously via ``session.report(name, value, step)``; surfaces
    as ``EVAL_REPORT`` plus a frame entry with an honest ``as_of_step``."""

    PULL = "pull"
    """A closure evaluated inside the control point on the decision rank."""


class UnknownSignalError(ActuatorRefusal, KeyError):
    """A value was reported for, or read from, a signal nobody declared."""


@dataclass(frozen=True)
class SignalSpec:
    name: str
    mode: str = SignalMode.HOST
    reduce: str = "mean"
    unit: str = ""
    description: str = ""
    max_period: Cadence | None = None
    """For push signals: how stale this may get before the host is misbehaving."""

    cadence: Cadence | None = None
    """For pull signals: how often the closure is evaluated."""

    fn: Callable[[Any], float] | None = None
    qualified: bool = False
    """Sensor qualification: has this signal passed the correlation gate
    against the property it stands in for? An unqualified signal may inform a
    guardrail; it may not authorize an *active* controller."""

    qualification: Mapping[str, Any] = field(default_factory=dict)
    """Evidence for ``qualified`` — rho, n, the probe it was measured against."""

    def __post_init__(self) -> None:
        if self.mode not in (SignalMode.HOST, SignalMode.PUSH, SignalMode.PULL):
            raise ValueError(f"unknown signal mode {self.mode!r}")
        if self.reduce not in REDUCE_MODES:
            raise ValueError(
                f"signal {self.name!r} declares reduce={self.reduce!r}; expected one of "
                f"{REDUCE_MODES}. Every signal must declare how it reduces across ranks "
                f"— an undeclared reduction is a rank-divergence bug waiting for a "
                f"multi-GPU run."
            )
        if self.mode == SignalMode.PULL and self.fn is None:
            raise ValueError(f"pull signal {self.name!r} needs fn=")
        if self.mode != SignalMode.PULL and self.fn is not None:
            raise ValueError(f"signal {self.name!r} declares fn= but mode={self.mode!r}")

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any]) -> SignalSpec:
        cfg = dict(cfg)
        max_period = cfg.get("max_period")
        cadence = cfg.get("cadence")
        return cls(
            name=name,
            mode=cfg.get("mode", SignalMode.HOST),
            reduce=cfg.get("reduce", "mean"),
            unit=cfg.get("unit", ""),
            description=cfg.get("description", ""),
            max_period=None if max_period is None else Cadence.parse(max_period),
            cadence=None if cadence is None else Cadence.parse(cadence),
            fn=cfg.get("fn"),
            qualified=bool(cfg.get("qualified", False)),
            qualification=dict(cfg.get("qualification", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "reduce": self.reduce,
            "unit": self.unit,
            "description": self.description,
            "max_period": None if self.max_period is None else str(self.max_period),
            "cadence": None if self.cadence is None else str(self.cadence),
            "qualified": self.qualified,
            "qualification": dict(self.qualification),
        }


@dataclass(frozen=True)
class SignalValue:
    value: float
    as_of_step: int
    reduce: str = "mean"
    as_of_counters: Mapping[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"value": self.value, "as_of_step": self.as_of_step}
        if self.reduce != "mean":
            d["reduce"] = self.reduce
        if self.as_of_counters:
            d["as_of_counters"] = dict(self.as_of_counters)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SignalValue:
        return cls(
            value=float(d["value"]),
            as_of_step=int(d["as_of_step"]),
            reduce=d.get("reduce", "mean"),
            as_of_counters=dict(d.get("as_of_counters", {})),
        )


@dataclass
class SignalFrame:
    """Everything a controller may sense, and nothing else.

    Serializable by construction (``as_dict`` round-trips through JSON). ``knobs``
    is the *readback* of applied values — what the plant actually has, not what
    the kernel last requested — which is what keeps anti-windup honest in shadow
    mode.
    """

    run_id: str
    branch_id: str
    step: int
    signals: dict[str, SignalValue] = field(default_factory=dict)
    knobs: dict[str, float] = field(default_factory=dict)
    counters: dict[str, float] = field(default_factory=dict)
    phase: str | None = None
    pending: dict[str, list] = field(default_factory=lambda: {"verbs": [], "writes": []})
    v: int = WIRE_VERSION

    # -- reads --------------------------------------------------------------

    def sig(self, name: str) -> float:
        try:
            return self.signals[name].value
        except KeyError:
            raise UnknownSignalError(
                f"signal {name!r} is not in this frame; have {sorted(self.signals)}"
            ) from None

    def as_of(self, name: str) -> int:
        return self.signals[name].as_of_step

    def staleness(self, name: str) -> int:
        return self.step - self.signals[name].as_of_step

    def knob(self, name: str) -> float:
        return self.knobs[name]

    def measurements(self) -> dict[str, float]:
        """The plain ``name -> value`` mapping the kernel graph consumes."""
        return {name: value.value for name, value in self.signals.items()}

    def non_finite(self) -> tuple[str, ...]:
        return tuple(
            sorted(name for name, v in self.signals.items() if not math.isfinite(v.value))
        )

    # -- wire ---------------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        return {
            "v": self.v,
            "run_id": self.run_id,
            "branch_id": self.branch_id,
            "step": self.step,
            "counters": dict(self.counters),
            "phase": self.phase,
            "signals": {k: v.as_dict() for k, v in self.signals.items()},
            "knobs": dict(self.knobs),
            "pending": {k: list(v) for k, v in self.pending.items()},
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SignalFrame:
        if int(d.get("v", WIRE_VERSION)) != WIRE_VERSION:
            raise ValueError(
                f"SignalFrame wire version {d.get('v')!r} != {WIRE_VERSION}; refusing "
                f"to guess at a frame from another contract version"
            )
        return cls(
            run_id=d["run_id"],
            branch_id=d["branch_id"],
            step=int(d["step"]),
            signals={k: SignalValue.from_dict(v) for k, v in d.get("signals", {}).items()},
            knobs=dict(d.get("knobs", {})),
            counters=dict(d.get("counters", {})),
            phase=d.get("phase"),
            pending={k: list(v) for k, v in d.get("pending", {}).items()}
            or {"verbs": [], "writes": []},
        )

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True)


def frame_digest(frame: SignalFrame) -> str:
    """Stable digest of a frame's *inputs*.

    It is written into the ``sensor.trace`` audit row and carried in the decision
    package, which every rank publishes on ``STEP``: the record of which observation
    a decision was made from.
    """
    payload = json.dumps(
        {
            "step": frame.step,
            "signals": {k: v.value for k, v in sorted(frame.signals.items())},
            "knobs": dict(sorted(frame.knobs.items())),
            "counters": dict(sorted(frame.counters.items())),
            "phase": frame.phase,
        },
        sort_keys=True,
        default=repr,
    )
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()[:16]


class SignalRegistry:
    """The declared read surface: what exists, how it reduces, how stale it may be."""

    def __init__(self) -> None:
        self._specs: dict[str, SignalSpec] = {}
        self._pushed: dict[str, SignalValue] = {}
        self._pull_clock: dict[str, float] = {}

    # -- declaration --------------------------------------------------------

    def register(self, spec: SignalSpec) -> SignalSpec:
        if spec.name in self._specs:
            raise ValueError(f"signal {spec.name!r} is already registered")
        self._specs[spec.name] = spec
        return spec

    def declare_many(self, specs: Mapping[str, Mapping[str, Any]]) -> None:
        for name, cfg in specs.items():
            self.register(SignalSpec.from_config(name, cfg))

    def spec(self, name: str) -> SignalSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise UnknownSignalError(
                f"signal {name!r} was never registered; the declared read surface is "
                f"{sorted(self._specs)}"
            ) from None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def catalog(self) -> list[dict[str, Any]]:
        return [self._specs[n].as_dict() for n in self.names]

    # -- push ---------------------------------------------------------------

    def report(
        self,
        name: str,
        value: float,
        step: int,
        *,
        counters: Mapping[str, float] | None = None,
    ) -> SignalValue:
        spec = self.spec(name)
        if spec.mode != SignalMode.PUSH:
            raise ValueError(
                f"signal {name!r} is mode={spec.mode!r}; only push signals are reported "
                f"out of band"
            )
        sv = SignalValue(
            value=float(value),
            as_of_step=int(step),
            reduce=spec.reduce,
            as_of_counters=dict(counters or {}),
        )
        self._pushed[name] = sv
        return sv

    # -- frame assembly -----------------------------------------------------

    def _pull_due(
        self, name: str, spec: SignalSpec, step: int, counters: Mapping[str, float]
    ) -> bool:
        """Is this pull closure due, in the unit it declared?

        A ``cadence: "30second"`` pull signal is timed by the counter its unit
        names, which is in the frame, rather than treated as *always due*.
        """
        if spec.cadence is None:
            return True
        clock = spec.cadence.value_from(step, counters)
        last = self._pull_clock.get(name)
        if last is None or (clock - last) >= spec.cadence.n:
            self._pull_clock[name] = clock
            return True
        return False

    def build_frame(
        self,
        *,
        run_id: str,
        branch_id: str,
        step: int,
        host_signals: Mapping[str, float],
        knobs: Mapping[str, float],
        counters: Mapping[str, float] | None = None,
        phase: str | None = None,
        pull_context: Any = None,
        pending: Mapping[str, list] | None = None,
    ) -> SignalFrame:
        counters = dict(counters or {})
        signals: dict[str, SignalValue] = {}

        for name, value in host_signals.items():
            spec = self.spec(name)
            if spec.mode != SignalMode.HOST:
                raise ValueError(
                    f"host supplied {name!r}, which is registered mode={spec.mode!r}"
                )
            signals[name] = SignalValue(float(value), int(step), spec.reduce, dict(counters))

        for name in self.names:
            spec = self._specs[name]
            if spec.mode == SignalMode.PULL:
                due = self._pull_due(name, spec, int(step), counters)
                if not due and name in self._pushed:
                    # Between pull ticks the last computed value stands, with its
                    # own as_of_step: a zero-order hold that is honest about its age.
                    signals[name] = self._pushed[name]
                    continue
                value = float(spec.fn(pull_context))  # type: ignore[misc]
                sv = SignalValue(value, int(step), spec.reduce, dict(counters))
                self._pushed[name] = sv
                signals[name] = sv
            elif spec.mode == SignalMode.PUSH and name in self._pushed:
                signals[name] = self._pushed[name]

        return SignalFrame(
            run_id=run_id,
            branch_id=branch_id,
            step=int(step),
            signals=signals,
            knobs=dict(knobs),
            counters=counters,
            phase=phase,
            pending=dict(pending or {"verbs": [], "writes": []}),
        )

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "pushed": {k: v.as_dict() for k, v in self._pushed.items()},
            "pull_clock": dict(self._pull_clock),
        }

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self._pushed = {
            k: SignalValue.from_dict(v) for k, v in d.get("pushed", {}).items()
        }
        self._pull_clock = {k: float(v) for k, v in dict(d.get("pull_clock", {})).items()}
