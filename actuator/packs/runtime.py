"""Stdlib-only runtime Pack declarations.

Pack objects describe sensor inputs, pure controller laws, bounded AHC write
surfaces, and default wiring. They deliberately do **not** apply anything to a
host. :mod:`actuator.contract.loader` lowers these declarations into the one
ControllerGraph/KnobRegistry/ActuatorSession path, where shadow mode,
qualification, staging, audit, checkpointing, and capability preflight live.

Pack knobs have no ``apply`` method: one with an optional commit callback could
report a write as applied when nothing committed, bypass slew on a vector's first
write, and mutate a plant before AHC's barrier. A declaration cannot make any of
those mistakes.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias, runtime_checkable

__all__ = [
    "ActuatorKnob",
    "BoundedKnob",
    "ContextSensor",
    "ControlAction",
    "Controller",
    "LoopSpec",
    "LowerableController",
    "LowerableSensor",
    "Measurement",
    "Pack",
    "Sensor",
    "VectorKnob",
    "validate_control_action",
]

RuntimeValue: TypeAlias = float | tuple[float, ...]
_CADENCE_RE = re.compile(r"^\s*([1-9]\d*)\s*(step|sample|token|second)s?\s*$")


def _wire(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _wire(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, tuple):
        return [_wire(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _wire(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_wire(item) for item in value]
    return value


def _component_declaration(value: Any) -> dict[str, Any]:
    """A generic protocol implementation's actual configuration, not its name."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        config = {
            field.name: getattr(value, field.name)
            for field in dataclasses.fields(value)
        }
    else:
        config = dict(getattr(value, "__dict__", {}))
    return {
        "type": f"{type(value).__module__}:{type(value).__qualname__}",
        "name": str(value.name),
        "config": _wire(config),
    }


@dataclass(frozen=True)
class Measurement:
    """A value with the time and distributed reduction that produced it."""

    name: str
    value: RuntimeValue
    as_of_step: int
    reduce: str = "mean"
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a measurement needs a name")
        if self.as_of_step < 0:
            raise ValueError(f"as_of_step must be >= 0, got {self.as_of_step}")
        values = self.value if isinstance(self.value, tuple) else (self.value,)
        if not values:
            raise ValueError("measurement values must be non-empty")
        # Non-finite readings are an established sensor state: warm-up and
        # diagnostic sensors emit NaN so the AHC graph records a HOLD.  Finiteness
        # belongs at the ControlAction/KnobSpec boundary, where it prevents an
        # actuation, not here where rejecting it would bypass hold semantics.
        for value in values:
            float(value)
        object.__setattr__(self, "meta", dict(self.meta))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": _wire(self.value),
            "as_of_step": self.as_of_step,
            "reduce": self.reduce,
            "meta": _wire(self.meta),
        }


@dataclass(frozen=True)
class ControlAction:
    """A law's requested targets and host verbs; never an applied result."""

    targets: Mapping[str, RuntimeValue] = field(default_factory=dict)
    verbs: tuple[str, ...] = ()
    audit: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        targets = dict(self.targets)
        for name, value in targets.items():
            values = value if isinstance(value, tuple) else (value,)
            if not name or not values or any(
                not math.isfinite(float(item)) for item in values
            ):
                raise ValueError("control targets must be named, non-empty, and finite")
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "verbs", tuple(self.verbs))
        object.__setattr__(self, "audit", dict(self.audit))

    def as_dict(self) -> dict[str, Any]:
        return {
            "targets": _wire(self.targets),
            "verbs": list(self.verbs),
            "audit": _wire(self.audit),
        }


def validate_control_action(
    action: ControlAction,
    *,
    pack_name: str,
    declared_knobs: Sequence[str],
    knob_widths: Mapping[str, int],
    declared_verbs: Sequence[str],
) -> None:
    """Refuse action output that is outside the Pack's declared AHC surface."""

    if not isinstance(action, ControlAction):
        raise TypeError(f"pack {pack_name!r} did not emit a ControlAction")
    knobs = tuple(str(name) for name in declared_knobs)
    widths = {str(name): int(width) for name, width in knob_widths.items()}
    verbs = tuple(str(kind) for kind in declared_verbs)

    unknown_targets = sorted(set(action.targets) - set(knobs))
    if unknown_targets:
        raise ValueError(
            f"pack {pack_name!r} emitted undeclared target(s) {unknown_targets}; "
            f"declared Pack knobs are {list(knobs)}"
        )
    for target, requested in action.targets.items():
        expected = widths.get(target)
        if expected is None or expected < 1:
            raise ValueError(
                f"pack {pack_name!r} target {target!r} has no non-empty declared "
                "AHC width"
            )
        values = requested if isinstance(requested, tuple) else (requested,)
        if len(values) != expected:
            raise ValueError(
                f"pack {pack_name!r} target {target!r} produced width {len(values)} "
                f"for {expected} declared AHC knobs"
            )

    unknown_verbs = sorted(set(action.verbs) - set(verbs))
    if unknown_verbs:
        raise ValueError(
            f"pack {pack_name!r} emitted undeclared verb(s) {unknown_verbs}; "
            f"declared Pack verbs are {list(verbs)}"
        )


@runtime_checkable
class Sensor(Protocol):
    """The native sensor boundary: produce a timestamped Measurement."""

    name: str
    reduce: str

    def measure(self, context: Any, step: int) -> Measurement: ...


@runtime_checkable
class LowerableSensor(Sensor, Protocol):
    """A sensor whose wire declaration is sufficient for generic Pack lowering."""

    source: str

    def signal_names(self, channels: Sequence[str] = ()) -> tuple[str, ...]: ...


@runtime_checkable
class Controller(Protocol):
    """A pure, serializable state-in/state-out decision law."""

    name: str

    def decide(
        self,
        measurement: Measurement,
        setpoint: Any,
        state: Mapping[str, Any],
    ) -> tuple[ControlAction, dict[str, Any]]: ...


@runtime_checkable
class LowerableController(Protocol):
    """A controller expressed as multiple composable graph stages."""

    name: str

    def lower_plan(self, **kwargs: Any) -> tuple[Mapping[str, Any], ...]: ...


@runtime_checkable
class ActuatorKnob(Protocol):
    """Declares AHC KnobSpec configs; it never commits directly."""

    name: str

    def configs(
        self,
        *,
        writer: str,
        channels: Sequence[str] = (),
        phases: Sequence[str] | None = None,
    ) -> Mapping[str, Mapping[str, Any]]: ...


@dataclass(frozen=True)
class ContextSensor:
    """A wire-name declaration consumed only from serializable graph inputs."""

    name: str
    source: str
    reduce: str = "mean"

    def __post_init__(self) -> None:
        if not self.name or not self.source:
            raise ValueError("a sensor needs a name and an AHC source")

    def signal_names(self, channels: Sequence[str] = ()) -> tuple[str, ...]:
        channels = tuple(str(channel) for channel in channels)
        if len(set(channels)) != len(channels) or any(not channel for channel in channels):
            raise ValueError("sensor channels must be unique, non-empty names")
        if channels:
            return tuple(f"{self.source}/{channel}" for channel in channels)
        return (self.source,)

    def measure(self, values: Mapping[str, float], step: int) -> Measurement:
        names = tuple(values)
        if not names:
            raise ValueError(f"sensor {self.name!r} received no graph inputs")
        samples = tuple(float(values[name]) for name in names)
        value: RuntimeValue = samples[0] if len(samples) == 1 else samples
        return Measurement(self.name, value, step, self.reduce)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "source": self.source, "reduce": self.reduce}


def _writers(writer: str, phases: Sequence[str] | None) -> list[dict[str, Any]]:
    row: dict[str, Any] = {"controller": writer}
    if phases is not None:
        row["phases"] = list(phases)
    return [row]


@dataclass(frozen=True)
class BoundedKnob:
    """One scalar AHC knob declaration."""

    name: str
    minimum: float
    maximum: float
    max_delta: float
    deadband: float = 0.0
    default: float = 0.0

    def __post_init__(self) -> None:
        values = (self.minimum, self.maximum, self.max_delta, self.deadband, self.default)
        if not self.name:
            raise ValueError("a knob needs a name")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("knob bounds, slew, deadband, and default must be finite")
        if self.minimum > self.maximum or not self.minimum <= self.default <= self.maximum:
            raise ValueError("invalid knob bounds or default")
        if self.max_delta <= 0 or self.deadband < 0:
            raise ValueError("every runtime knob needs positive slew and nonnegative deadband")

    def configs(
        self,
        *,
        writer: str,
        channels: Sequence[str] = (),
        phases: Sequence[str] | None = None,
    ) -> Mapping[str, Mapping[str, Any]]:
        if channels:
            raise ValueError(f"scalar knob {self.name!r} cannot declare channels")
        return {
            self.name: {
                "min": self.minimum,
                "max": self.maximum,
                "max_delta": self.max_delta,
                "deadband": self.deadband,
                "default": self.default,
                "writers": _writers(writer, phases),
            }
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": "scalar",
            "minimum": self.minimum,
            "maximum": self.maximum,
            "max_delta": self.max_delta,
            "deadband": self.deadband,
            "default": self.default,
        }


@dataclass(frozen=True)
class VectorKnob(BoundedKnob):
    """A template lowered to one ordinary scalar AHC knob per named channel."""

    max_delta: float = 1.0
    default: float = 1.0

    def configs(
        self,
        *,
        writer: str,
        channels: Sequence[str] = (),
        phases: Sequence[str] | None = None,
    ) -> Mapping[str, Mapping[str, Any]]:
        channels = tuple(str(channel) for channel in channels)
        if not channels:
            raise ValueError(f"vector knob {self.name!r} requires explicit channels")
        if len(set(channels)) != len(channels) or any(not channel for channel in channels):
            raise ValueError("vector knob channels must be unique, non-empty names")
        common = {
            "min": self.minimum,
            "max": self.maximum,
            "max_delta": self.max_delta,
            "deadband": self.deadband,
            "default": self.default,
            "writers": _writers(writer, phases),
        }
        return {f"{self.name}/{channel}": dict(common) for channel in channels}

    def as_dict(self) -> dict[str, Any]:
        return {**super().as_dict(), "kind": "vector"}


@dataclass(frozen=True)
class LoopSpec:
    """Default Pack wiring, including its AHC safety declarations."""

    sensor: str
    law: str
    knobs: tuple[str, ...]
    cadence: str
    setpoint: Any = 0.0
    alternate_laws: tuple[str, ...] = ()
    mode: str = "shadow"
    verbs: tuple[str, ...] = ()
    required_events: tuple[str, ...] = ("STEP",)
    phases: tuple[str, ...] | None = None
    requires_plant_id: bool = False
    required_on_load: bool = True
    verification_value: RuntimeValue = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "knobs", tuple(self.knobs))
        object.__setattr__(self, "alternate_laws", tuple(self.alternate_laws))
        object.__setattr__(self, "verbs", tuple(self.verbs))
        object.__setattr__(self, "required_events", tuple(self.required_events))
        if self.phases is not None:
            object.__setattr__(self, "phases", tuple(self.phases))
        if not self.sensor or not self.law or not self.knobs:
            raise ValueError("loop wiring needs a sensor, law, and knob(s)")
        if not _CADENCE_RE.match(self.cadence):
            raise ValueError(
                f"invalid AHC cadence {self.cadence!r}; use step/sample/token/second"
            )
        if self.mode not in ("off", "shadow", "guard", "active"):
            raise ValueError(f"unknown shadow-ladder mode {self.mode!r}")
        json.dumps(_wire(self.setpoint), sort_keys=True)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor,
            "law": self.law,
            "knobs": list(self.knobs),
            "cadence": self.cadence,
            "setpoint": _wire(self.setpoint),
            "alternate_laws": list(self.alternate_laws),
            "mode": self.mode,
            "verbs": list(self.verbs),
            "required_events": list(self.required_events),
            "phases": None if self.phases is None else list(self.phases),
            "requires_plant_id": self.requires_plant_id,
            "required_on_load": self.required_on_load,
            "verification_value": _wire(self.verification_value),
        }


@dataclass(frozen=True)
class Pack:
    """A named, versioned bundle lowered through AHC like any installed Pack."""

    name: str
    version: str
    sensors: Mapping[str, Sensor]
    laws: Mapping[str, Controller | LowerableController]
    knobs: Mapping[str, ActuatorKnob]
    recipe: LoopSpec
    gains: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.version:
            raise ValueError("a Pack needs a name and version")
        sensors, laws, knobs = dict(self.sensors), dict(self.laws), dict(self.knobs)
        for key, sensor in sensors.items():
            if key != sensor.name or not isinstance(sensor, Sensor):
                raise TypeError(f"pack {self.name!r} sensor {key!r} violates its protocol")
        for key, law in laws.items():
            if key != law.name or not isinstance(law, (Controller, LowerableController)):
                raise TypeError(f"pack {self.name!r} law {key!r} violates its protocol")
        for key, knob in knobs.items():
            if key != knob.name or not isinstance(knob, ActuatorKnob):
                raise TypeError(f"pack {self.name!r} knob {key!r} violates its protocol")
        if self.recipe.sensor not in sensors:
            raise ValueError(f"recipe references absent sensor {self.recipe.sensor!r}")
        if self.recipe.law not in laws:
            raise ValueError(f"recipe references absent law {self.recipe.law!r}")
        absent_alternates = sorted(set(self.recipe.alternate_laws) - set(laws))
        absent_knobs = sorted(set(self.recipe.knobs) - set(knobs))
        if absent_alternates or absent_knobs:
            raise ValueError(
                f"recipe references absent alternates={absent_alternates}, knobs={absent_knobs}"
            )
        gains = {str(key): float(value) for key, value in self.gains.items()}
        if any(not math.isfinite(value) for value in gains.values()):
            raise ValueError(f"pack {self.name!r} gains must be finite")
        object.__setattr__(self, "sensors", sensors)
        object.__setattr__(self, "laws", laws)
        object.__setattr__(self, "knobs", knobs)
        object.__setattr__(self, "gains", gains)
        problems = self.verify()
        if problems:
            raise ValueError(f"pack {self.name!r} failed runtime verification: {problems}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "sensors": {
                name: _component_declaration(sensor)
                for name, sensor in sorted(self.sensors.items())
            },
            "laws": {
                name: _component_declaration(law)
                for name, law in sorted(self.laws.items())
            },
            "knobs": {
                name: _component_declaration(knob)
                for name, knob in sorted(self.knobs.items())
            },
            "recipe": self.recipe.as_dict(),
            "gains": dict(sorted(self.gains.items())),
        }

    def verify(self) -> tuple[str, ...]:
        """Exercise every law twice and require pure, JSON-stable results."""
        problems: list[str] = []
        try:
            json.dumps(self.as_dict(), sort_keys=True, allow_nan=False)
        except Exception as exc:  # noqa: BLE001 - verifier contains third-party code
            problems.append(f"pack declaration is not JSON-serializable: {exc}")
        # The contract owns the closed verb vocabulary. Import it only while a
        # concrete Pack is being verified so importing this stdlib declaration
        # module remains lazy and does not pull the contract package into a
        # manifest-only discovery.
        from actuator.contract.verbs import VERB_SPECS

        unknown_declared_verbs = sorted(set(self.recipe.verbs) - set(VERB_SPECS))
        if unknown_declared_verbs:
            problems.append(
                f"recipe declares unknown AHC verb(s) {unknown_declared_verbs}; "
                f"known verbs are {sorted(VERB_SPECS)}"
            )
        sensor = self.sensors[self.recipe.sensor]
        if not isinstance(sensor, LowerableSensor):
            problems.append(
                f"sensor {self.recipe.sensor!r} is a valid native Sensor but does "
                "not declare source/signal_names for generic Pack lowering"
            )
            return tuple(problems)
        raw = self.recipe.verification_value
        values = raw if isinstance(raw, tuple) else (raw,)
        channels = tuple(str(i) for i in range(len(values))) if len(values) > 1 else ()
        names = sensor.signal_names(channels)
        knob_widths: dict[str, int] = {}
        try:
            for knob_name in self.recipe.knobs:
                configs = self.knobs[knob_name].configs(
                    writer="verify",
                    channels=channels,
                    phases=self.recipe.phases,
                )
                if not isinstance(configs, Mapping) or not configs:
                    raise ValueError(
                        f"knob {knob_name!r} declared no AHC scalar knobs"
                    )
                knob_widths[knob_name] = len(configs)
        except Exception as exc:  # noqa: BLE001 - verifier contains third-party code
            problems.append(
                "knob surface verification failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return tuple(problems)
        try:
            sensor_before = copy.deepcopy(getattr(sensor, "__dict__", {}))
            measurement = sensor.measure(
                dict(zip(names, values, strict=True)), step=0
            )
            repeated = sensor.measure(
                dict(zip(names, values, strict=True)), step=0
            )
            if not isinstance(measurement, Measurement):
                raise TypeError(
                    f"sensor returned {type(measurement).__name__}, not Measurement"
                )
            if repeated != measurement:
                problems.append("sensor is not deterministic for identical inputs")
            if getattr(sensor, "__dict__", {}) != sensor_before:
                problems.append("sensor mutated its instance while measuring")
            json.dumps(measurement.as_dict(), sort_keys=True, allow_nan=False)
        except Exception as exc:  # noqa: BLE001 - verifier contains third-party code
            problems.append(
                f"sensor {self.recipe.sensor!r} verification failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return tuple(problems)
        for name, law in self.laws.items():
            if isinstance(law, LowerableController) and not isinstance(law, Controller):
                try:
                    plan = law.lower_plan(
                        controller_id="verify",
                        measurement=f"signal:{sensor.source}",
                        knob=self.recipe.knobs[0],
                        mode="shadow",
                        phases=None,
                        subscribe={"cadence": self.recipe.cadence},
                        setpoint=self.recipe.setpoint,
                    )
                    json.dumps(_wire(plan), sort_keys=True, allow_nan=False)
                except Exception as exc:  # noqa: BLE001 - verifier reports every problem
                    problems.append(
                        f"law {name!r} lower plan failed: {type(exc).__name__}: {exc}"
                    )
                continue
            try:
                state: dict[str, Any] = {}
                before = copy.deepcopy(state)
                law_before = copy.deepcopy(getattr(law, "__dict__", {}))
                first = law.decide(measurement, self.recipe.setpoint, state)  # type: ignore[union-attr]
                second = law.decide(measurement, self.recipe.setpoint, state)  # type: ignore[union-attr]
                if state != before:
                    problems.append(f"law {name!r} mutated caller state")
                if getattr(law, "__dict__", {}) != law_before:
                    problems.append(f"law {name!r} mutated controller instance state")
                if first != second:
                    problems.append(f"law {name!r} is not deterministic from identical state")
                if (
                    not isinstance(first, tuple)
                    or len(first) != 2
                    or not isinstance(first[0], ControlAction)
                    or not isinstance(first[1], Mapping)
                ):
                    raise TypeError(
                        "decide must return (ControlAction, JSON-shaped mapping state)"
                    )
                validate_control_action(
                    first[0],
                    pack_name=self.name,
                    declared_knobs=self.recipe.knobs,
                    knob_widths=knob_widths,
                    declared_verbs=self.recipe.verbs,
                )
                json.dumps(
                    {"action": first[0].as_dict(), "state": _wire(first[1])},
                    sort_keys=True,
                    allow_nan=False,
                )
            except Exception as exc:  # noqa: BLE001 - verifier reports every problem
                problems.append(
                    f"law {name!r} verification failed: {type(exc).__name__}: {exc}"
                )
        return tuple(problems)
