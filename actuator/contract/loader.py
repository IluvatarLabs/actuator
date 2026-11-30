"""Recipe -> assembled, preflighted control system.

The one place a run is wired. It takes a YAML-shaped mapping (dicts, lists,
scalars — the shape ``actuator/recipes`` compiles a pydantic-validated YAML
recipe into) and returns an :class:`Assembly`: kernel graph, knob registry with
declared authority windows, signal catalogue, controller bindings, session, and a
preflight verdict.

**The loader refuses; it does not warn.** Three refusals in particular are
product decisions, not hygiene:

1. **An assembled-but-inactive guardrail is an error.** The loader refuses an
   unarmed guardrail rather than warning about it: a recipe that declares
   ``nan_halt`` and runs unprotected because nobody called ``activate()`` is worse
   than a recipe with no guardrail at all, because it has already been reviewed.
2. **The plant-ID gate tier must be wired** wherever a tuner can retune:
   gains are plant-identified, never transferred; a retune path with no declared
   evidence tier is exactly the "let the user try" the product refuses to be.
3. **Authority windows must be consistent** between the knob's declared writers
   and the controller's declared phases. Two places state one fact, so the loader
   makes them agree or stops.

Stdlib only (json for file loading; YAML recipes are parsed and validated in
``actuator/recipes``).
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.contract.events import EventBus, EventType, InputSpec, Subscription
from actuator.contract.host import (
    PATIENCE_COMPOSITION_WARN_STEPS,
    ActuatorSession,
    ControllerBinding,
    PreflightError,
    PreflightReport,
    RollbackPolicy,
    ShadowMode,
    _worst_case_response,
)
from actuator.contract.knobs import (
    ArbiterNotImplemented,
    KnobRegistry,
    KnobSpec,
    OwnershipError,
)
from actuator.contract.records import AuditLog, JsonlWriter
from actuator.contract.runscope import DEFAULT_FSYNC_EVERY, RunStateJournal
from actuator.contract.signals import SignalRegistry, SignalSpec
from actuator.contract.verbs import VerbKind
from actuator.core.budget import BudgetMismatchError, StepBudget
from actuator.core.cascade import CascadeConfig, CascadeNode
from actuator.core.config import REFUSED_KEYS
from actuator.core.excite import PRBSExciter
from actuator.core.gates import GateTier
from actuator.core.graph import (
    CascadeStage,
    ControllerGraph,
    ExciterStage,
    FeedforwardStage,
    FilteredDerivativeStage,
    GuardrailStage,
    NonFinitePolicy,
    PIStage,
    SelectorStage,
    Stage,
    StageResult,
    TunerStage,
    WiringError,
)
from actuator.core.guardrail import (
    AbsoluteThreshold,
    BestSeenDelta,
    ConsecutiveOver,
    GuardrailConfig,
    GuardrailNode,
    Latch,
    PreviousSampleDrop,
    PreviousSampleSpike,
    WindowDutyCycle,
)
from actuator.core.ident import RLSEstimator
from actuator.core.phases import BoundaryMode, PhaseSchedule
from actuator.core.pi import PIConfig, PINode
from actuator.core.rollback import AmbiguousRollbackKeyError
from actuator.core.select import OverrideSelectConfig, OverrideSelector
from actuator.core.setpoint import (
    Setpoint,
    SetpointAlreadyResolvedError,
    SetpointResolutionError,
)
from actuator.core.tuning import SIMCTuner
from actuator.errors import ActuatorRefusal
from actuator.packs.runtime import Controller, validate_control_action

logger = logging.getLogger(__name__)

_CORE_REFUSALS: tuple[type[BaseException], ...] = (
    WiringError,
    BudgetMismatchError,
    SetpointResolutionError,
    SetpointAlreadyResolvedError,
    AmbiguousRollbackKeyError,
)
"""Core exceptions this boundary converts into marked refusals **at assembly**.

``actuator/core`` may not import ``actuator.errors`` — the import wall points
inward — so these are structurally unmarkable, and an unmarked exception is a
defect by definition. One tuple, consumed by the two ``except`` clauses that cover
the whole of assembly: stage construction (where the setpoint and rollback
families fire) and graph wiring (where ``WiringError`` does).

**Scope.** This covers assembly-time raises. A core exception raised at *run*
time — ``ResolvedSetpoint`` read before resolution, a cascade re-resolving — is not
wrapped here and must not be: attaching *"the declared graph is not assemblable"*
to a failure during ``advance()`` would be a false message, which is worse than an
honest crash. See ``actuator/errors.py``."""

__all__ = [
    "Assembly",
    "RecipeError",
    "build",
    "expand_runtime_packs",
    "load_config",
    "phase_boundaries",
    "preflight_only",
]


def phase_boundaries(
    spec: Sequence[Sequence[Any]],
    total_optimizer_steps: int,
    *,
    mode: str = BoundaryMode.END_FRACTION,
) -> dict[str, int]:
    """Where each declared phase ends, without assembling anything.

    Re-deriving this arithmetic anywhere else would be a second phase machine, and
    two machines can disagree on boundary conventions: ``int(T*0.15) + int(T*0.10)``
    is not ``int(T*0.25)``. One machine answers, through the contract, so a schedule
    and a phase-scoped writer window cannot disagree about when a phase runs.
    """
    schedule = PhaseSchedule(
        [(str(name), float(fraction)) for name, fraction in spec],
        StepBudget(total_optimizer_steps=int(total_optimizer_steps)),
        boundary_mode=mode,
    )
    return dict(schedule.boundaries())


class RecipeError(ActuatorRefusal, ValueError):
    """The declared recipe cannot be assembled, and here is exactly why."""


class _PackControllerStage(Stage):
    """A pure Pack law lowered at the one permitted core assembly boundary."""

    kind = "pack"
    default_budget_free = True
    debounced_writes = False

    def __init__(
        self,
        stage_id: str,
        *,
        pack: Any,
        law_name: str,
        sensor: Any,
        signal_names: Sequence[str],
        target_knobs: Mapping[str, Sequence[str]],
        target_widths: Mapping[str, int],
        setpoint: Any,
        component: str | None = None,
        runs_after: Sequence[str] = (),
        phases: Sequence[str] | None = None,
    ) -> None:
        inputs = {
            f"measurement_{index}": f"sensor:{name}"
            for index, name in enumerate(signal_names)
        }
        flattened = tuple(
            knob for names in target_knobs.values() for knob in tuple(names)
        )
        super().__init__(
            stage_id,
            inputs=inputs,
            knob=flattened[0] if len(flattened) == 1 else None,
            runs_after=runs_after,
            phases=phases,
        )
        law = pack.laws[law_name]
        if component == "stooke_pi":
            law = getattr(law, "pi", None)
        if not isinstance(law, Controller):
            raise TypeError(
                f"pack {pack.name!r} law {law_name!r} component {component!r} "
                "is not an executable pure Controller"
            )
        self.pack = pack
        self.law_name = law_name
        self.law = law
        self.sensor = sensor
        self.signal_names = tuple(signal_names)
        self.target_knobs = {
            str(name): tuple(names) for name, names in target_knobs.items()
        }
        self.target_widths = {
            str(name): int(width) for name, width in target_widths.items()
        }
        self.setpoint = copy.deepcopy(setpoint)
        self.component = component
        self._write_knobs = flattened
        self._state: dict[str, Any] = {}

    @property
    def version(self) -> str:
        return f"{self.pack.version}:{self.law_name}"

    def write_knobs(self) -> tuple[str, ...]:
        return self._write_knobs

    def reengage(self) -> None:
        """The law's own re-engagement (``ifc_pi``: forget the previous error)."""
        reengage = getattr(self.law, "reengage", None)
        if callable(reengage):
            self._state = reengage(copy.deepcopy(self._state))

    def reset_on_promotion(self) -> bool:
        self.reengage()
        return callable(getattr(self.law, "reengage", None))

    def run(self, values: Mapping[str, float], ctx: Any) -> Any:
        ordered = {
            signal: float(values[f"measurement_{index}"])
            for index, signal in enumerate(self.signal_names)
        }
        measurement = self.sensor.measure(ordered, ctx.step)
        state = copy.deepcopy(self._state)
        if self.knob is not None:
            # The knob read back is u_{t-1} (the kernel PI's rule): the law steps from
            # what the plant applied, never from an output that shadow or slew withheld.
            state["output"] = float(ctx.knobs.get(self.knob, 0.0))
        action, state = self.law.decide(measurement, copy.deepcopy(self.setpoint), state)
        validate_control_action(
            action,
            pack_name=self.pack.name,
            declared_knobs=self.pack.recipe.knobs,
            knob_widths=self.target_widths,
            declared_verbs=self.pack.recipe.verbs,
        )
        json.dumps(
            {"action": action.as_dict(), "state": state},
            sort_keys=True,
            allow_nan=False,
        )
        writes: list[tuple[str, float]] = []
        output_values: list[float] = []
        for target, requested in action.targets.items():
            physical = self.target_knobs.get(target, ())
            values_out = requested if isinstance(requested, tuple) else (requested,)
            output_values.extend(float(value) for value in values_out)
            if not physical:
                continue
            writes.extend(
                (knob, float(value))
                for knob, value in zip(physical, values_out, strict=True)
            )
        self._state = copy.deepcopy(state)
        value = output_values[0] if len(output_values) == 1 else None
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "pack": self.pack.name,
                "pack_version": self.pack.version,
                "law": self.law_name,
                "component": self.component,
                "measurement": measurement.as_dict(),
                "emitted_verbs": list(action.verbs),
                **dict(action.audit),
            },
            value=value,
            knob_writes=tuple(writes),
            verbs=tuple(action.verbs),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "pack": self.pack.name,
            "pack_version": self.pack.version,
            "law": self.law_name,
            "component": self.component,
            "state": copy.deepcopy(self._state),
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        identity = (
            d.get("pack"),
            d.get("pack_version"),
            d.get("law"),
            d.get("component"),
        )
        expected = (self.pack.name, self.pack.version, self.law_name, self.component)
        if identity != expected:
            raise ValueError(
                f"Pack stage checkpoint identity {identity!r} != attached {expected!r}"
            )
        state = copy.deepcopy(dict(d.get("state", {})))
        json.dumps(state, sort_keys=True, allow_nan=False)
        self._state = state


SIGNAL_PREFIX = "signal:"
NODE_PREFIX = "node:"
SENSOR_PREFIX = "sensor:"

GUARDRAIL_PREDICATES = {
    "best_seen_delta": BestSeenDelta,
    "absolute_threshold": AbsoluteThreshold,
    "consecutive_over": ConsecutiveOver,
    "previous_sample_drop": PreviousSampleDrop,
    "previous_sample_spike": PreviousSampleSpike,
    "window_duty_cycle": WindowDutyCycle,
}

VERB_EMITTING_KINDS = frozenset({"guardrail"})


@dataclass
class Assembly:
    """Everything a host needs, already checked."""

    session: ActuatorSession
    graph: ControllerGraph
    knobs: KnobRegistry
    signals: SignalRegistry
    bindings: list[ControllerBinding]
    budget: StepBudget
    phases: PhaseSchedule | None
    config: Mapping[str, Any]
    nodes: dict[str, Any] = field(default_factory=dict)
    report: PreflightReport | None = None

    def node(self, controller_id: str) -> Any:
        return self.nodes[controller_id]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON recipe.

    JSON only, deliberately: this package is stdlib-only, and hand-rolling a YAML
    subset to look YAML-capable would be a worse lie than saying "JSON for now".
    YAML recipes go through ``actuator/recipes``, which validates them with pydantic
    and compiles them to this same shape.
    """
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _require(cfg: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in cfg:
        raise RecipeError(f"{where} is missing required key {key!r}")
    return cfg[key]


def _sensor_ref(ref: str, signals: SignalRegistry, where: str) -> str:
    """``signal:<name>`` -> the graph's ``sensor:<name>``; ``node:<id>`` passes through."""
    if ref.startswith(NODE_PREFIX):
        return ref
    name = ref.removeprefix(SIGNAL_PREFIX)
    if name not in signals.names:
        raise RecipeError(
            f"{where} reads signal {name!r}, which is not in the declared read surface "
            f"{list(signals.names)}. Declare it under 'signals' — an undeclared read is "
            f"how a controller ends up steering on a number nobody qualified."
        )
    return SENSOR_PREFIX + name


def _setpoint(cfg: Mapping[str, Any], where: str) -> Setpoint:
    kind = cfg.get("kind", "absolute")
    if kind == "absolute":
        return Setpoint.absolute(float(_require(cfg, "value", where)))
    if kind == "band":
        return Setpoint.band(float(_require(cfg, "lo", where)), float(_require(cfg, "hi", where)))
    if kind == "calibrated":
        return Setpoint.calibrated(dict(_require(cfg, "payload", where)))
    if kind == "relative":
        raise RecipeError(
            f"{where}: a relative setpoint is resolved from a measured reference at "
            f"run time (`actuator run` measures it before training). The "
            f"loader cannot resolve it; attach it programmatically after that measurement."
        )
    raise RecipeError(f"{where}: unknown setpoint kind {kind!r}")


def _pi_node(cfg: Mapping[str, Any], where: str, node_id: str) -> PINode:
    if "integral_decay" in cfg:
        # Refused, not ignored: a declared leak that silently did nothing would
        # leave the document describing a controller other than the one that runs.
        raise RecipeError(f"{where}: integral_decay is {REFUSED_KEYS['integral_decay']}")
    bounds = cfg.get("bounds", [0.0, 1.0])
    return PINode(
        PIConfig(
            k_p=float(cfg.get("k_p", 0.0)),
            k_i=float(cfg.get("k_i", 0.0)),
            output_min=float(bounds[0]),
            output_max=float(bounds[1]),
            max_increase=float(cfg.get("slew", 0.0)),
            max_decay=float(cfg.get("slew", 0.0)),
            ema_alpha=float(cfg.get("ema_alpha", 0.0)),
            action=cfg.get("action", "direct"),
        ),
        _setpoint(dict(cfg.get("setpoint", {"kind": "absolute", "value": 0.0})), where),
        node_id=node_id,
    )


def _guardrail(cfg: Mapping[str, Any], where: str, node_id: str) -> GuardrailNode:
    pred_cfg = dict(_require(cfg, "predicate", where))
    kind = pred_cfg.pop("kind")
    try:
        predicate_cls = GUARDRAIL_PREDICATES[kind]
    except KeyError:
        raise RecipeError(
            f"{where}: unknown guardrail predicate {kind!r}; shipped predicates are "
            f"{sorted(GUARDRAIL_PREDICATES)}"
        ) from None
    initial_state = cfg.get("initial_state", "armed")
    if initial_state != "armed":
        raise RecipeError(
            f"{where}: guardrail declares initial_state={initial_state!r}. A recipe that "
            f"assembles a guardrail and leaves it unarmed runs completely unprotected "
            f"while looking protected, so this is a refusal, not a warning. "
            f"Set initial_state='armed', or delete the guardrail from the recipe."
        )
    latch = cfg.get("latch", "none")
    return GuardrailNode(
        predicate_cls(**pred_cfg),
        GuardrailConfig(
            halt_patience=int(cfg.get("halt_patience", 3)),
            rollback_patience=cfg.get("rollback_patience", 2),
            halt_max_checks=cfg.get("halt_max_checks", 5),
            auto_resume=bool(cfg.get("auto_resume", True)),
            latch=Latch(latch) if isinstance(latch, str) else latch,
            initial_state="armed",
            max_transitions=int(cfg.get("max_transitions", 4096)),
        ),
        node_id=node_id,
    )


def _unbound_schedule(controller_id: str, name: str):
    """A feedforward edge that assembles and refuses to run. See the call site."""

    def refuse(step: int) -> float:
        raise RecipeError(
            f"controller {controller_id!r} was assembled without its schedule "
            f"{name!r} and then ticked. That assembly came from the host-less lint "
            f"path, where no schedule is supplied. "
            f"Build with a host, and pass schedules={{{name!r}: fn}}."
        )

    return refuse


def _phase_window(cfg: Mapping[str, Any]) -> tuple[str, ...] | None:
    phases = cfg.get("phases")
    return tuple(phases) if phases else None


_PACK_SELECTOR_KEYS = frozenset(
    {"name", "law", "mode", "setpoint", "phases", "channels", "subscribe"}
)


def _pack_active_refusal(pack_name: str) -> str:
    return (
        f"runtime Pack {pack_name!r} carries reference feedback gains and may "
        "not enter active mode through the generic selector. Gains are "
        "plant-identified, never transferred, and this Pack does "
        "not declare the plant-specific excitation/tuner evidence needed to "
        "authorize them. Run it in shadow/guard, or assemble the native PI + "
        "tuner path with an authorize-tier plant-ID gate."
    )


def _merge_pack_declaration(
    target: dict[str, Any], name: str, value: Mapping[str, Any], *, kind: str
) -> None:
    """Merge one lowered declaration, refusing two owners of one fact."""
    if name not in target:
        target[name] = dict(value)
        return
    existing = dict(target[name])
    # A caller may predeclare a signal solely to attach qualification evidence.
    # Its wire semantics still have to agree with the Pack.
    if kind == "signal":
        for key in ("mode", "reduce"):
            if key in existing and existing[key] != value[key]:
                raise RecipeError(
                    f"runtime Pack signal {name!r} requires {key}={value[key]!r}, "
                    f"but the recipe already declares {existing[key]!r}"
                )
        merged = dict(value)
        merged.update(existing)
        target[name] = merged
        return
    raise RecipeError(
        f"runtime Pack lowers to {kind} {name!r}, but the recipe already declares it. "
        "There is one AHC owner and no implicit override; rename one Pack instance "
        "or remove the duplicate declaration."
    )


def expand_runtime_packs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Lower top-level Pack selectors to ordinary AHC declarations.

    This changes no execution path. The returned document is consumed by the
    same signal registry, knob registry, graph, bindings, preflight, session,
    audit, broadcast, barrier, and checkpoint code as a hand-written AHC recipe.
    """
    expanded = dict(config)
    selectors = expanded.pop("packs", None)
    if selectors is None:
        return expanded
    if not isinstance(selectors, Mapping):
        raise RecipeError("recipe.packs must map controller id -> Pack selector")

    from actuator.packs.discovery import runtime_packs
    from actuator.packs.runtime import LowerableController, VectorKnob

    available = runtime_packs(verify=False)
    signals = dict(expanded.get("signals", {}))
    knobs = dict(expanded.get("knobs", {}))
    controllers = dict(expanded.get("controllers", {}))

    for controller_id, raw in selectors.items():
        controller_id = str(controller_id)
        cfg = {"name": raw} if isinstance(raw, str) else dict(raw)
        unknown = sorted(set(cfg) - _PACK_SELECTOR_KEYS)
        if unknown:
            raise RecipeError(
                f"runtime Pack selector {controller_id!r} has unknown key(s) {unknown}; "
                f"known keys are {sorted(_PACK_SELECTOR_KEYS)}"
            )
        pack_name = str(cfg.get("name", controller_id))
        try:
            pack = available[pack_name]
        except KeyError:
            raise RecipeError(
                f"runtime Pack selector {controller_id!r} names {pack_name!r}; "
                f"installed runtime Packs are {sorted(available)}"
            ) from None
        law_name = str(cfg.get("law", pack.recipe.law))
        try:
            law = pack.laws[law_name]
        except KeyError:
            raise RecipeError(
                f"runtime Pack {pack_name!r} has no law {law_name!r}; "
                f"choose from {sorted(pack.laws)}"
            ) from None
        mode = str(cfg.get("mode", pack.recipe.mode))
        phases_raw = cfg.get("phases", pack.recipe.phases)
        phases = None if phases_raw is None else tuple(str(p) for p in phases_raw)
        subscribe = dict(cfg.get("subscribe", {"cadence": pack.recipe.cadence}))
        setpoint = cfg.get("setpoint", pack.recipe.setpoint)
        if isinstance(setpoint, Mapping):
            raise RecipeError(
                f"runtime Pack {pack_name!r} setpoint is unresolved. A pack's law takes "
                "its setpoint as one number: set the pack's setpoint to that number, not "
                "to an unresolved setpoint document."
            )
        if mode == ShadowMode.ACTIVE and pack.recipe.requires_plant_id:
            raise RecipeError(_pack_active_refusal(pack_name))
        if mode not in ("off", "shadow", "guard", "active"):
            raise RecipeError(f"runtime Pack {pack_name!r} has unknown mode {mode!r}")

        channels = tuple(str(channel) for channel in cfg.get("channels", ()))
        sensor = pack.sensors[pack.recipe.sensor]
        vector = any(isinstance(pack.knobs[name], VectorKnob) for name in pack.recipe.knobs)
        if vector and not channels:
            raise RecipeError(
                f"runtime Pack {pack_name!r} writes a vector and requires explicit "
                "channels so every element becomes a named, bounded, auditable AHC "
                "scalar knob; a width inferred from the first batch would bypass "
                "preflight and first-write slew."
            )
        if channels and not vector:
            raise RecipeError(
                f"runtime Pack {pack_name!r} is scalar and does not accept channels"
            )
        signal_names = sensor.signal_names(channels)
        for signal_name in signal_names:
            _merge_pack_declaration(
                signals,
                signal_name,
                {"mode": "host", "reduce": sensor.reduce, "qualified": False},
                kind="signal",
            )

        target_knobs: dict[str, list[str]] = {}
        for logical_name in pack.recipe.knobs:
            declared = pack.knobs[logical_name].configs(
                writer=controller_id, channels=channels, phases=phases
            )
            target_knobs[logical_name] = list(declared)
            for knob_name, knob_cfg in declared.items():
                _merge_pack_declaration(
                    knobs, knob_name, knob_cfg, kind="knob"
                )
        target_widths = {
            logical_name: len(names) for logical_name, names in target_knobs.items()
        }

        if isinstance(law, LowerableController):
            plan = law.lower_plan(
                controller_id=controller_id,
                measurement=f"signal:{signal_names[0]}",
                knob=target_knobs[pack.recipe.knobs[0]][0],
                mode=mode,
                phases=phases,
                subscribe=subscribe,
                setpoint=setpoint,
            )
            for row in plan:
                row = dict(row)
                stage_id = str(row.pop("id"))
                if stage_id in controllers:
                    raise RecipeError(
                        f"runtime Pack {pack_name!r} lowers to controller {stage_id!r}, "
                        "which the recipe already declares"
                    )
                if row["kind"] == "pack":
                    row.update(
                        {
                            "pack": pack_name,
                            "law": law_name,
                            "sensor": pack.recipe.sensor,
                            "signals": list(signal_names),
                            "target_knobs": {},
                            "target_widths": target_widths,
                            "verbs": [],
                            "requires": list(pack.recipe.required_events),
                            "required_on_load": pack.recipe.required_on_load,
                        }
                    )
                if pack.recipe.requires_plant_id:
                    row["active_refusal"] = _pack_active_refusal(pack_name)
                controllers[stage_id] = row
        else:
            if controller_id in controllers:
                raise RecipeError(
                    f"runtime Pack {pack_name!r} uses controller id {controller_id!r}, "
                    "which the recipe already declares"
                )
            controllers[controller_id] = {
                "kind": "pack",
                "pack": pack_name,
                "law": law_name,
                "sensor": pack.recipe.sensor,
                "signals": list(signal_names),
                "target_knobs": target_knobs,
                "target_widths": target_widths,
                "setpoint": setpoint,
                "mode": mode,
                "phases": None if phases is None else list(phases),
                "subscribe": subscribe,
                "verbs": list(pack.recipe.verbs),
                "requires": list(pack.recipe.required_events),
                "required_on_load": pack.recipe.required_on_load,
                "active_refusal": (
                    _pack_active_refusal(pack_name)
                    if pack.recipe.requires_plant_id
                    else None
                ),
            }

    expanded["signals"] = signals
    expanded["knobs"] = knobs
    expanded["controllers"] = controllers
    return expanded


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------


def build(
    config: Mapping[str, Any],
    *,
    host: Any = None,
    audit_path: str | Path | None = None,
    strict: bool = True,
    schedules: Mapping[str, Any] | None = None,
) -> Assembly:
    """Assemble and preflight a control system from a recipe.

    ``host`` is optional: without one the assembly is still complete and
    checkable, which is what lets a recipe be linted in CI with no plant at all.
    With one, the knobs are bound to its accessors and the preflight runs against
    its declared capabilities.

    ``schedules`` maps a name a ``kind: feedforward`` controller declares onto the
    ``step -> value`` callable that drives it. **A recipe cannot carry a
    callable**, and it must not: a schedule expressed as a string the loader
    ``eval``\\ s would be ``eval()`` on text from a recipe file. So the document
    names a schedule and the caller supplies it, the same shape ``signals=``
    already has in the TRL adapter — and an unknown name is a refusal, not a
    default curve.
    """
    config = expand_runtime_packs(config)
    run_cfg = dict(config.get("run", {}))
    run_id = str(run_cfg.get("id", "run"))
    objective_leverage = run_cfg.get("objective_leverage")
    if objective_leverage not in (None, "aligned", "adversarial"):
        raise RecipeError(
            "run.objective_leverage must be 'aligned' or 'adversarial' when "
            f"declared, got {objective_leverage!r}. An unknown leverage class "
            "cannot silently bypass the active-feedback refusal."
        )

    budget = StepBudget(**dict(_require(config, "budget", "recipe")))
    phases = _build_phases(config, budget)
    phase_names = tuple(phases.names) if phases is not None else None

    signals = SignalRegistry()
    for name, cfg in dict(config.get("signals", {})).items():
        signals.register(SignalSpec.from_config(name, cfg))

    knob_specs = _build_knobs(config, phase_names)
    registry = KnobRegistry()
    for spec in knob_specs:
        registry.declare(host.declare_knob(spec) if host is not None else spec)

    try:
        stages, nodes, declared = _build_stages(
            config, signals, budget, phases, schedules=schedules, runnable=host is not None
        )
    except _CORE_REFUSALS as exc:
        # The setpoint and rollback families fire HERE, while stages are built --
        # not inside ControllerGraph below, which touches neither -- so this is the
        # wrap that names them. Listed on a wrap that could never catch them, they
        # would be an untrue claim about what is covered.
        raise RecipeError(f"a declared controller cannot be assembled: {exc}") from exc

    _check_authority_agreement(registry, declared)
    _check_gate_policy(config, declared)
    _check_reachable_phases(phases, declared)

    try:
        graph = ControllerGraph(
            stages,
            knobs={s.name: s.default for s in knob_specs},
            budget=budget,
            phases=phases,
            on_non_finite=str(
                dict(config.get("non_finite", {})).get("policy", NonFinitePolicy.HOLD)
            ),
            max_consecutive_holds=int(
                dict(config.get("non_finite", {})).get("max_consecutive_holds", 25)
            ),
        )
    except _CORE_REFUSALS as exc:
        # THE BOUNDARY WRAP (the rule is stated in actuator/errors.py). `core` may
        # not import `actuator.errors` -- the import wall points inward -- so its
        # exceptions are structurally unmarkable, and an unmarked exception is a
        # defect by definition. They are wrapped into a marked refusal at the first
        # boundary that can carry one, which is here. Without it, a resolvable
        # setpoint error reaches the CLI as "INTERNAL ERROR ... verdict UNKNOWN".
        raise RecipeError(f"the declared graph is not assemblable: {exc}") from exc

    bindings = _build_bindings(declared, graph, signals)

    audit_cfg = dict(config.get("audit", {}))
    audit_target = audit_path or audit_cfg.get("path")
    max_bytes = audit_cfg.get("max_bytes")
    writer = (
        JsonlWriter(
            audit_target,
            max_bytes=None if max_bytes is None else int(max_bytes),
            backups=int(audit_cfg.get("backups", 8)),
            archive_dir=audit_cfg.get("archive_dir"),
        )
        if audit_target
        else None
    )
    audit = AuditLog(run_id=run_id, writer=writer)
    bus = EventBus(
        run_id=run_id,
        capacity=int(audit_cfg.get("event_buffer", 10_000)),
    )
    try:
        rollback_policy = RollbackPolicy(**dict(config.get("rollback", {})))
    except TypeError as exc:
        raise RecipeError(
            f"recipe['rollback'] has an unknown key: {exc}. The run-scoped rollback "
            f"budget declares cooldown_steps and max_rollbacks."
        ) from exc
    # The journal's home comes from the run: the audit log if the recipe declares
    # one, else the host's run directory. It is not optional — see
    # `actuator.contract.runscope` and the `runscope.no_journal` refusal.
    caps = host.capabilities() if host is not None else None
    run_cfg_state = dict(config.get("run_state", {}))
    session = ActuatorSession(
        run_id=run_id,
        graph=graph,
        knobs=registry,
        signals=signals,
        bindings=bindings,
        audit=audit,
        bus=bus,
        phases=phases,
        budget=budget,
        rollback_policy=rollback_policy,
        run_journal=RunStateJournal.for_run(
            audit_path=audit_target,
            run_dir=caps.run_dir if caps is not None else None,
            fsync_every=int(run_cfg_state.get("fsync_every", DEFAULT_FSYNC_EVERY)),
        ),
        provenance_config=config,
        objective_leverage=objective_leverage,
    )

    _warn_on_composed_patience(bindings)
    _warn_on_excitation_reachability(config, registry, bindings)

    report = None
    if caps is not None:
        report = session.bind_host(caps, strict=strict)
        bind = getattr(host, "bind", None)
        if callable(bind):
            bind(session)

    return Assembly(
        session=session,
        graph=graph,
        knobs=registry,
        signals=signals,
        bindings=bindings,
        budget=budget,
        phases=phases,
        config=config,
        nodes=nodes,
        report=report,
    )


def _build_phases(config: Mapping[str, Any], budget: StepBudget) -> PhaseSchedule | None:
    cfg = config.get("phases")
    if not cfg:
        return None
    if isinstance(cfg, Sequence) and not isinstance(cfg, (str, bytes)):
        spec, mode = list(cfg), BoundaryMode.END_FRACTION
    else:
        cfg = dict(cfg)
        spec = list(_require(cfg, "spec", "recipe.phases"))
        mode = cfg.get("mode", BoundaryMode.END_FRACTION)
    return PhaseSchedule([(str(n), float(f)) for n, f in spec], budget, boundary_mode=mode)


def _build_knobs(
    config: Mapping[str, Any], phase_names: tuple[str, ...] | None
) -> list[KnobSpec]:
    specs: list[KnobSpec] = []
    for name, cfg in dict(config.get("knobs", {})).items():
        try:
            spec = KnobSpec.from_config(name, cfg)
        except ArbiterNotImplemented as exc:
            # Refused at load, not deferred: a silently-inert config that switches
            # off a safety check is the violation, and arbitration is not implemented.
            raise RecipeError(str(exc)) from exc
        if not spec.writers:
            raise RecipeError(
                f"knob {name!r} declares no writers. Every actuated scalar has an owner "
                f"or it is not actuated."
            )
        try:
            spec.validate_ownership(phase_names)
        except OwnershipError as exc:
            raise RecipeError(str(exc)) from exc
        specs.append(spec)
    return specs


@dataclass
class _Declared:
    """A controller as the recipe declared it, before it becomes a binding."""

    controller_id: str
    kind: str
    stage: Any
    mode: str
    phases: tuple[str, ...] | None
    writes: tuple[str, ...]
    verbs: tuple[str, ...]
    subscription: Subscription
    required_events: tuple[str, ...]
    required_latency: dict[str, str]
    required_on_load: bool
    gate_declared: bool
    verb_ttl_steps: int | None = None


def _check_reachable_phases(
    phases: PhaseSchedule | None, declared: Sequence[_Declared]
) -> None:
    """A stage scoped to a phase the schedule can never enter is refused.

    ``PhaseSchedule`` with two equal end fractions produces a phase whose
    ``end_step`` equals the previous phase's, so ``phase_at_step`` never returns it —
    a spec such as ``[["warm",0.25],["calibrate",0.25],["ramp",1.0]]``, a
    plausible way to express an instantaneous calibration boundary, assembles
    cleanly and never runs ``calibrate``. The stage is permanently dormant, its
    knob permanently unwritten, and nothing says so: ``_check_single_writer`` sees
    no clash and ``_check_authority_agreement`` sees no disagreement.

    The *schedule* is left alone — a tiny budget legitimately collapses phases.
    What is refused is scoping a controller to a window that cannot open.
    """
    if phases is None:
        return
    reachable = {phases.phase_at_step(0)}
    boundaries = phases.boundaries()
    for end in boundaries.values():
        if end < phases.budget.total_optimizer_steps:
            reachable.add(phases.phase_at_step(end))
    for d in declared:
        for name in d.phases or ():
            if name not in reachable:
                raise RecipeError(
                    f"controller {d.controller_id!r} is scoped to phase {name!r}, "
                    f"which is zero-width under this budget "
                    f"({boundaries}) and therefore never current. The controller "
                    f"would be permanently dormant and its knob permanently "
                    f"unwritten, silently. Widen the phase or rescope the controller."
                )


def _warn_on_composed_patience(bindings: Sequence[ControllerBinding]) -> None:
    """Three debounces in series, and a recipe that shows none of the product.

    ``GuardrailNode.halt_patience`` counts breaching *checks*, and a check only
    happens on a tick the stage runs — i.e. on offered ticks. The subscription's
    ``patience`` counts offered ticks on which the intent held. ``cadence``
    multiplies both. Worked through for four declarations, ``actual`` being the
    composed response in steps:

    ================================================================  ========  ======
    declared                                                          expected  actual
    ================================================================  ========  ======
    ``halt_patience: 2, patience: 1, cadence: 1step``                  ~2        2
    same, ``cadence: 10step``                                         ~2        **20**
    ``halt_patience: 3, patience: 3, cadence: 10step``                 ~3        **50**
    ``halt_patience: 2, rollback_patience: 2, patience: 1, 10step``    ~4        **40**
    ================================================================  ========  ======

    A guardrail written to catch a loss spike within 3 steps, attached at a 10-step
    cadence with a 3-tick contract patience, responds in 50 — and every individual
    declaration in the recipe looks reasonable. Preflight computes the product and
    says so; this is the same note on the log, for the host-less lint path.
    """
    for b in bindings:
        worst = _worst_case_response(b)
        if worst is not None and worst > PATIENCE_COMPOSITION_WARN_STEPS:
            logger.warning(
                "controller %s: worst-case first response is ~%d steps "
                "(patience %d x cadence %s, composed with the controller's own "
                "debounce). The three debounces multiply.",
                b.controller_id,
                worst,
                b.subscription.patience,
                b.subscription.cadence,
            )


def _warn_on_excitation_reachability(
    config: Mapping[str, Any], registry: KnobRegistry, bindings: Sequence[ControllerBinding]
) -> None:
    """An excitation amplitude the knob's slew limit cannot reach in one hold.

    For example ``level_hi: 3.0`` with ``min_hold_steps: 8`` against
    ``max_delta: "0.25/apply"``: reaching 3.0 from 0.0 takes 12 applications and the
    shortest hold is 8, so the plant sees a slew-limited triangle that often never
    reaches the declared amplitude — which is the persistent excitation RLS
    identifies from. The provenance records it; this warning says it.
    """
    for cid, raw in dict(config.get("controllers", {})).items():
        cfg = dict(raw)
        if cfg.get("kind") != "exciter":
            continue
        knob = cfg.get("knob")
        if knob not in registry.names:
            continue
        max_delta = registry.spec(knob).max_delta
        if max_delta is None:
            continue
        span = abs(float(cfg.get("level_hi", 0.0)) - float(cfg.get("level_lo", 0.0)))
        hold = int(cfg.get("min_hold_steps", 8))
        if max_delta * hold < span:
            logger.warning(
                "exciter %s: knob %r slews at most %g per apply, so reaching the "
                "declared amplitude %g takes %d applications while the shortest PRBS "
                "hold is %d. The plant will see a slew-limited triangle, not the "
                "declared excitation.",
                cid,
                knob,
                max_delta,
                span,
                -(-span // max_delta),
                hold,
            )


def _gate_tier(config: Mapping[str, Any]) -> str:
    """The declared evidence tier, validated once and then actually used."""
    gate_cfg = config.get("plant_id_gate")
    if not gate_cfg:
        return GateTier.RETUNE.value
    tier = str(dict(gate_cfg).get("tier", "")).lower()
    if tier not in (GateTier.RETUNE.value, GateTier.AUTHORIZE.value):
        raise RecipeError(
            f"plant_id_gate.tier must be 'retune' or 'authorize', got {tier!r}; the "
            f"tiers are {[t.value for t in GateTier]}"
        )
    return tier


def _build_stages(
    config: Mapping[str, Any],
    signals: SignalRegistry,
    budget: StepBudget,
    phases: PhaseSchedule | None,
    *,
    schedules: Mapping[str, Any] | None = None,
    runnable: bool = True,
) -> tuple[list[Any], dict[str, Any], list[_Declared]]:
    controllers = dict(config.get("controllers", {}))
    if not controllers:
        raise RecipeError("recipe declares no controllers")
    gate_tier = _gate_tier(config)

    stages: list[Any] = []
    nodes: dict[str, Any] = {}
    declared: list[_Declared] = []

    for cid, raw in controllers.items():
        cfg = dict(raw)
        where = f"controller {cid!r}"
        kind = str(_require(cfg, "kind", where))
        mode = str(cfg.get("mode", ShadowMode.SHADOW))
        if mode not in ("off", "shadow", "guard", "active"):
            raise RecipeError(f"{where}: unknown mode {mode!r}")
        window = _phase_window(cfg)
        sub = Subscription.from_config(cid, cfg.get("subscribe"))
        # ``verbs: []`` (explicitly none) and an absent ``verbs`` key are different
        # declarations and must not collapse into one value here — see the
        # guardrail branch below, where only the *absent* case takes a default.
        declared_verbs = "verbs" in cfg
        verbs: tuple[str, ...] = tuple(cfg.get("verbs", ()))
        gate_declared = False

        if kind == "pi":
            node = _pi_node(cfg, where, cid)
            nodes[cid] = node
            stage = PIStage(
                cid,
                node,
                measurement=_sensor_ref(str(_require(cfg, "measurement", where)), signals, where),
                knob=str(_require(cfg, "knob", where)),
                accumulate_integral=bool(cfg.get("accumulate_integral", True)),
                runs_after=tuple(cfg.get("runs_after", ())),
                phases=window,
            )
        elif kind == "cascade":
            cc = dict(cfg.get("cascade", cfg))
            node = CascadeNode(
                CascadeConfig(
                    enabled=True,
                    outer_setpoint_beta=float(cc.get("beta", 0.95)),
                    k_p_outer=float(cc.get("k_p_outer", 0.25)),
                    inner_setpoint_min=float(cc.get("inner_setpoint_min", 0.0)),
                    inner_setpoint_max_multiplier=float(
                        cc.get("inner_setpoint_max_multiplier", 2.0)
                    ),
                    max_adjustment=float(cc.get("max_adjustment", 0.02)),
                    update_interval=int(cc.get("update_interval", 25)),
                    warmup_measurements=int(cc.get("warmup_measurements", 5)),
                ),
                inner_setpoint_base=float(_require(cc, "inner_setpoint_base", where)),
                node_id=cid,
            )
            nodes[cid] = node
            stage = CascadeStage(
                cid,
                node,
                measurement=_sensor_ref(str(_require(cfg, "measurement", where)), signals, where),
                retargets=str(_require(cfg, "retargets", where)),
                retarget_child=cfg.get("retarget_child"),
                bumpless=bool(cfg.get("bumpless", True)),
                phases=window,
            )
        elif kind == "selector":
            if "tracking_enabled" in cfg:
                # Refused, not ignored, for the reason integral_decay is (_pi_node).
                raise RecipeError(
                    f"{where}: tracking_enabled is {REFUSED_KEYS['tracking_enabled']}"
                )
            children_cfg = dict(_require(cfg, "children", where))
            children = {}
            measurements = {}
            for child_id, child_cfg in children_cfg.items():
                child_cfg = dict(child_cfg)
                children[child_id] = _pi_node(child_cfg, f"{where}.{child_id}", child_id)
                measurements[child_id] = _sensor_ref(
                    str(_require(child_cfg, "measurement", f"{where}.{child_id}")),
                    signals,
                    where,
                )
            node = OverrideSelector(
                OverrideSelectConfig(
                    enabled=True,
                    mode=str(cfg.get("select", "max")),
                    hysteresis_band=float(cfg.get("hysteresis_band", 0.05)),
                ),
                children,
                node_id=cid,
            )
            nodes[cid] = node
            stage = SelectorStage(
                cid,
                node,
                measurements=measurements,
                knob=str(_require(cfg, "knob", where)),
                phases=window,
            )
        elif kind == "guardrail":
            node = _guardrail(cfg, where, cid)
            nodes[cid] = node
            if mode == ShadowMode.OFF:
                raise RecipeError(
                    f"{where}: a guardrail declared mode='off' is assembled but inactive. "
                    f"Declare it at 'shadow' to watch, 'guard' to act, or "
                    f"remove it."
                )
            input_fault_policy = cfg.get("on_non_finite_input")
            if input_fault_policy not in (None, NonFinitePolicy.HALT):
                raise RecipeError(
                    f"{where}: on_non_finite_input must be 'halt' when declared, got "
                    f"{input_fault_policy!r}. Omit it to retain the graph's normal "
                    f"hold/escalate policy."
                )
            stage = GuardrailStage(
                cid,
                node,
                observes=_sensor_ref(str(_require(cfg, "observes", where)), signals, where),
                derate_targets=tuple(cfg.get("derate_targets", ())),
                runs_after=tuple(cfg.get("runs_after", ())),
                phases=window,
                on_non_finite_input=input_fault_policy,
            )
            if not verbs and not declared_verbs:
                # Only an *omitted* key takes this default. ``verbs: []`` means the
                # author declared an observe-only guardrail, and overwriting it with
                # (HALT, ROLLBACK) would turn the two-tier preset's alert tier
                # (``two_tier_restart``) — whose whole design is that it cannot
                # act — into a second restart tier: the assembled binding would
                # carry both verbs, preflight would demand the ``rollback``
                # capability for it, and a supervisor-less TRL host would refuse
                # the preset *because of the tier designed never to act*.
                # An omission-default on safety-relevant authority is forbidden; this
                # keeps the default for an omitted key while making the explicit
                # empty list mean what it says.
                verbs = (VerbKind.HALT, VerbKind.ROLLBACK)
        elif kind == "exciter":
            exciter = PRBSExciter(
                level_lo=float(cfg.get("level_lo", 0.0)),
                level_hi=float(_require(cfg, "level_hi", where)),
                min_hold_steps=int(cfg.get("min_hold_steps", 8)),
                max_hold_steps=int(cfg.get("max_hold_steps", 25)),
                seed=int(cfg.get("seed", 0)),
            )
            nodes[cid] = exciter
            window_end = cfg.get("window_end_step")
            if window_end is None:
                phase_name = cfg.get("window_phase")
                if phase_name is None or phases is None:
                    raise RecipeError(
                        f"{where}: an exciter needs window_end_step, or window_phase plus "
                        f"a declared phase machine"
                    )
                window_end = phases.boundary(str(phase_name))
            stage = ExciterStage(
                cid,
                exciter,
                knob=str(_require(cfg, "knob", where)),
                window_end_step=int(window_end),
                window_frac=float(cfg.get("window_frac", 1.0)),
                idle_level=float(cfg.get("idle_level", 0.0)),
                budget=budget,
                phases=window,
            )
        elif kind == "tuner":
            rls = RLSEstimator(
                forgetting_factor=float(cfg.get("forgetting_factor", 0.97)),
                initial_covariance=float(cfg.get("initial_covariance", 1000.0)),
            )
            simc_cfg = dict(cfg.get("simc", {}))
            simc = SIMCTuner(
                tau_c_multiplier=float(simc_cfg.get("tau_c_multiplier", 2.0)),
                k_p_min=float(simc_cfg.get("k_p_min", 1e-4)),
                k_p_max=float(simc_cfg.get("k_p_max", 50.0)),
                k_i_min=float(simc_cfg.get("k_i_min", 1e-6)),
                k_i_max=float(simc_cfg.get("k_i_max", 10.0)),
            )
            nodes[cid] = (rls, simc)
            gate_cfg = cfg.get("gate", True)
            gate_on = bool(gate_cfg) if not isinstance(gate_cfg, Mapping) else True
            gate_cfg = dict(gate_cfg) if isinstance(gate_cfg, Mapping) else {}
            gate_declared = gate_on
            stage = TunerStage(
                cid,
                rls,
                simc,
                measurement=_sensor_ref(
                    str(_require(cfg, "measurement", where)), signals, where
                ),
                knob=str(_require(cfg, "knob", where)),
                targets=tuple(_require(cfg, "targets", where)),
                retune_every=int(cfg.get("retune_every", 25)),
                sampling_period=float(cfg.get("sampling_period", 1.0)),
                warmup_updates=int(cfg.get("warmup_updates", 0)),
                gate=gate_on,
                # The recipe's declared evidence tier reaches the gate. Validated
                # and then dropped, a recipe asking for AUTHORIZE (K_snr >= 3.0)
                # would silently get RETUNE (1.0) — one third of the bar it asked
                # for, while the refusal machinery would make the declaration look
                # wired.
                tier=gate_tier,
                pv_hi=gate_cfg.get("pv_hi"),
                pv_lo=gate_cfg.get("pv_lo"),
                u_max=gate_cfg.get("u_max"),
                backtest_tolerance=cfg.get("backtest_tolerance"),
                phases=window,
            )
        elif kind == "pack":
            from actuator.packs.discovery import runtime_packs

            pack_name = str(_require(cfg, "pack", where))
            law_name = str(_require(cfg, "law", where))
            available = runtime_packs(verify=False)
            try:
                pack = available[pack_name]
                sensor = pack.sensors[str(_require(cfg, "sensor", where))]
            except KeyError as exc:
                raise RecipeError(
                    f"{where}: Pack/law sensor resolution failed for {pack_name!r}: {exc}"
                ) from None
            signal_names = tuple(str(name) for name in _require(cfg, "signals", where))
            for signal_name in signal_names:
                if signal_name not in signals.names:
                    raise RecipeError(
                        f"{where}: Pack signal {signal_name!r} is absent from the "
                        f"declared AHC read surface {list(signals.names)}"
                    )
            target_knobs = {
                str(target): tuple(str(name) for name in names)
                for target, names in dict(cfg.get("target_knobs", {})).items()
            }
            target_widths = {
                str(target): int(width)
                for target, width in dict(cfg.get("target_widths", {})).items()
            }
            if not target_widths:
                target_widths = {
                    target: len(names) for target, names in target_knobs.items()
                }
            stage = _PackControllerStage(
                cid,
                pack=pack,
                law_name=law_name,
                sensor=sensor,
                signal_names=signal_names,
                target_knobs=target_knobs,
                target_widths=target_widths,
                setpoint=cfg.get("setpoint", pack.recipe.setpoint),
                component=cfg.get("component"),
                runs_after=tuple(cfg.get("runs_after", ())),
                phases=window,
            )
            nodes[cid] = stage.law
        elif kind == "filtered_derivative":
            stage = FilteredDerivativeStage(
                cid,
                measurement=_sensor_ref(
                    str(_require(cfg, "measurement", where)), signals, where
                ),
                base=str(_require(cfg, "base", where)),
                knob=str(_require(cfg, "knob", where)),
                gain=float(cfg.get("gain", 0.01)),
                delay=int(cfg.get("delay", 10)),
                ema=float(cfg.get("ema", 0.95)),
                output_min=float(cfg.get("output_min", 0.0)),
                output_max=float(cfg.get("output_max", 100.0)),
                runs_after=tuple(cfg.get("runs_after", ())),
                phases=window,
            )
            nodes[cid] = stage
        elif kind == "feedforward":
            schedule_name = str(_require(cfg, "schedule", where))
            available = dict(schedules or {})
            fn = available.get(schedule_name)
            if fn is None or not callable(fn):
                if runnable:
                    raise RecipeError(
                        f"{where}: declares schedule {schedule_name!r}, which the "
                        f"caller did not supply. Pass schedules={{{schedule_name!r}: "
                        f"fn}} to build(). Available: {sorted(available) or 'none'}. A "
                        f"recipe names a schedule and never carries one: a curve "
                        f"written as a string the loader evaluates would be `eval()` "
                        f"on text from a recipe file, and a default curve "
                        f"would be an open-loop trajectory nobody declared."
                    )
                # The lint path (no host). A schedule is a callable the caller
                # passes with a host (``schedules=``), so a host-less build, which
                # is what `actuator validate` makes, has none to bind.
                # The edge is wired with a stand-in that REFUSES to be ticked, so
                # the assembly is structurally checkable and a run on it is
                # impossible -- rather than a placeholder curve, which would be a
                # second derivation of the schedule that only lint ever sees.
                fn = _unbound_schedule(cid, schedule_name)
            nodes[cid] = fn
            stage = FeedforwardStage(
                cid,
                fn,
                knob=str(_require(cfg, "knob", where)),
                runs_after=tuple(cfg.get("runs_after", ())),
                budget=budget,
                phases=window,
            )
        else:
            raise RecipeError(
                f"{where}: unknown controller kind {kind!r}; shipped kinds are "
                "pi, cascade, selector, guardrail, exciter, tuner, feedforward, "
                "pack, filtered_derivative"
            )

        active_refusal = cfg.get("active_refusal")
        if active_refusal:
            stage.active_refusal = str(active_refusal)

        stages.append(stage)
        stage_knobs = tuple(stage.write_knobs())
        declared.append(
            _Declared(
                controller_id=cid,
                kind=kind,
                stage=stage,
                mode=mode,
                phases=window,
                writes=tuple(cfg.get("writes", ())) or stage_knobs,
                verbs=verbs,
                subscription=sub,
                required_events=tuple(cfg.get("requires", ())),
                required_latency=dict(cfg.get("latency", {})),
                required_on_load=bool(cfg.get("required_on_load", False)),
                gate_declared=gate_declared,
                verb_ttl_steps=(
                    None
                    if cfg.get("verb_ttl_steps") is None
                    else int(cfg["verb_ttl_steps"])
                ),
            )
        )
    return stages, nodes, declared


def _check_authority_agreement(
    registry: KnobRegistry, declared: Sequence[_Declared]
) -> None:
    """The knob's writer windows and the controller's phase window state one fact."""
    by_id = {d.controller_id: d for d in declared}
    for name in registry.names:
        spec = registry.spec(name)
        for writer in spec.writers:
            d = by_id.get(writer.controller)
            if d is None:
                raise RecipeError(
                    f"knob {name!r} names writer {writer.controller!r}, which is not a "
                    f"declared controller ({sorted(by_id)})"
                )
            if writer.phases is not None and d.phases is not None:
                if set(writer.phases) != set(d.phases):
                    raise RecipeError(
                        f"knob {name!r} gives {writer.controller!r} the window "
                        f"{list(writer.phases)} but the controller declares "
                        f"{list(d.phases)}. One fact, two declarations that disagree — "
                        f"state the phase window once and let the other side inherit it."
                    )
            elif writer.phases is not None and d.phases is None:
                raise RecipeError(
                    f"knob {name!r} scopes {writer.controller!r} to phases "
                    f"{list(writer.phases)} but the controller declares no phase window, "
                    f"so the graph would run it everywhere and it would write outside "
                    f"its authority. Add phases={list(writer.phases)} to the controller."
                )
    for d in declared:
        for knob in d.writes:
            if knob not in registry.names:
                raise RecipeError(
                    f"controller {d.controller_id!r} writes {knob!r}, which is not a "
                    f"declared knob ({list(registry.names)})"
                )


def _check_gate_policy(config: Mapping[str, Any], declared: Sequence[_Declared]) -> None:
    """A retune path with no declared evidence tier is refused."""
    tuners = [d for d in declared if d.kind == "tuner"]
    if not tuners:
        return
    gate_cfg = config.get("plant_id_gate")
    if not gate_cfg:
        raise RecipeError(
            "this recipe assembles a tuner but declares no 'plant_id_gate' policy. "
            "Gains are plant-identified, never transferred, and the tier "
            "that authorizes a retune is a product decision, not a default: declare "
            "plant_id_gate: {tier: retune|authorize}."
        )
    _gate_tier(config)
    ungated = [d.controller_id for d in tuners if not d.gate_declared]
    if ungated:
        raise RecipeError(
            f"tuner(s) {ungated} declare gate=false while the recipe declares a "
            f"plant_id_gate policy. An ungated retune acts on whatever RLS currently "
            f"believes, however wrong that estimate is."
        )


def _build_bindings(
    declared: Sequence[_Declared], graph: ControllerGraph, signals: SignalRegistry
) -> list[ControllerBinding]:
    bindings: list[ControllerBinding] = []
    for d in declared:
        sub = d.subscription
        if sub.deadband is not None and not getattr(d.stage, "debounced_writes", True):
            raise RecipeError(
                f"controller {d.controller_id!r} declares subscribe.deadband "
                f"{sub.deadband!r}, which a controller law's writes never honour (its "
                f"steady-state increment is k_i*e, so a deadband is an error dead zone of "
                f"deadband/k_i); declare the tolerance as a band setpoint instead"
            )
        if not sub.inputs:
            inputs = tuple(
                InputSpec(name) for name in d.stage.sensor_names()
            )
            sub = Subscription(
                controller_id=sub.controller_id,
                event=sub.event,
                cadence=sub.cadence,
                offset=sub.offset,
                align=sub.align,
                requires=sub.requires,
                patience=sub.patience,
                cooldown=sub.cooldown,
                deadband=sub.deadband,
                inputs=inputs,
            )
        bindings.append(
            ControllerBinding(
                controller_id=d.controller_id,
                stage=d.stage,
                subscription=sub,
                mode=d.mode,
                writes=d.writes,
                verbs=d.verbs,
                required_events=d.required_events or (EventType.STEP,),
                required_latency=d.required_latency,
                required_on_load=d.required_on_load,
                verb_ttl_steps=d.verb_ttl_steps,
            )
        )
    return bindings


def preflight_only(config: Mapping[str, Any], *, host: Any = None) -> PreflightReport:
    """Assemble and report without running: the preflight step ``actuator validate`` runs.

    **Without a host the report is explicitly incomplete**, and says so. Every
    capability refusal, every authority check against declared writers and the
    sensor-qualification cap are host-conditional; a clean empty report would let a
    recipe that preflight refuses — one requiring ``EPOCH_BOUNDARY`` and
    ``pause_subprocess`` from a host that offers neither — lint green. CI is the
    caller that cannot tell the difference.
    """
    try:
        assembly = build(config, host=host, strict=False)
    except RecipeError:
        raise
    except PreflightError as exc:
        return exc.report
    report = assembly.report
    if report is None:
        report = PreflightReport(complete=False)
        report.add(
            "note",
            "lint.no_host",
            "-",
            "the recipe assembles, but nothing was checked against a host: capability "
            "matching (events, verbs, verb latency), declared-writer authority and the "
            "sensor-qualification cap are all host-conditional. Pass host= for "
            "a complete verdict.",
        )
    return report
