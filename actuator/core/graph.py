"""ControllerGraph — declared wiring, topological tick, staged writes.

Controller graph, not controller classes: a composition of controller pieces is declared
wiring, not a bespoke class that wires the same pieces by hand each time.

The graph is in-process and synchronous, with no transport and no async: the host
contract (``actuator/contract``) runs it in the host's own process and carries each
decision to the host's other processes. What it does own:

* **declared wiring** — every stage names its inputs as ``sensor:<name>`` or
  ``node:<id>`` and its output knob; nothing reaches into another node undeclared;
* **single-writer authority, scoped by phase** — two stages may not own one knob
  *at the same time*. Arbitration between simultaneous loops is a
  :class:`SelectorStage`, never last-writer-wins (two simultaneous writers are a
  registration-time error). A stage may declare ``phases=(...)``, and
  two stages whose phase windows are disjoint may own the same knob: that is a
  phase handoff, where an :class:`ExciterStage` drives a knob through a ``warm``
  phase and a :class:`PIStage` takes it over in the phases after it (without the
  phase scope, that one run would need two graphs);

* **dormancy** — a stage outside its declared phase window does not run, writes
  nothing, produces no node value, and its consumers go dormant with it. Dormancy
  is *declared*, so unlike a hold it never escalates to ``halt``. The caller may
  declare additional dormant stages for one tick (``step(..., dormant=...)``);
  that hook is how ``actuator.contract`` implements cadence decimation and
  ``mode: off`` without a second copy of the execution loop — a controller that is
  not due this tick must not run its law, or its integrator accumulates N times
  too often;
* **topological execution** — setpoint and gain edges run before the node they write,
  guardrails after the node they observe; ties break on declaration order so a tick is
  deterministic;
* **staged writes and staged effects** — knob values *and* cross-stage effects are
  collected and applied at one barrier at the end of the tick (an immediate
  ``set_knob`` mid-tick is the anti-pattern).

  The one admitted exception is a mutation whose direction is a **declared edge** in
  the DAG — a cascade moving its inner node's setpoint (``runs_before``), a tuner
  writing its PI's gains (``runs_before``). Those are ordered by the topology rather
  than by declaration order, they take effect within the tick, and the DAG makes
  them deterministic. Everything else — notably a guardrail derating a peer's slew —
  is staged, because a guardrail *observes*, so nothing orders it against its target.

* **one budget** — every stage either declares a :class:`StepBudget` or explicitly
  declares itself budget-free, and the phase machine is checked too;
* **a finiteness policy at the boundary** — a non-finite measurement never reaches a
  control law: the guard lives here, once, for every law;
* **whole-graph state** — ordered ``(id, version, state)`` triples, so restore order is
  attach order.

Stdlib only.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.core.budget import StepBudget, require_same_budget
from actuator.core.cascade import CascadeNode
from actuator.core.excite import PRBSExciter
from actuator.core.guardrail import ActionKind, GuardrailNode, GuardState
from actuator.core.ident import PlantTransition, RLSEstimator, replay_backtest
from actuator.core.phases import PhaseSchedule
from actuator.core.pi import PINode
from actuator.core.select import OverrideSelector
from actuator.core.setpoint import ResolvedSetpoint
from actuator.core.tuning import SIMCTuner

logger = logging.getLogger(__name__)

__all__ = [
    "CascadeStage",
    "ControllerGraph",
    "Effect",
    "ExciterStage",
    "FeedforwardStage",
    "FilteredDerivativeStage",
    "GraphDecision",
    "GuardrailStage",
    "NonFinitePolicy",
    "PIStage",
    "SelectorStage",
    "Stage",
    "StageResult",
    "TickContext",
    "TunerStage",
    "WiringError",
]

CONTRACT_VERSION = 1

SENSOR = "sensor:"
NODE = "node:"


class WiringError(ValueError):
    """The declared graph is not executable."""


class NonFinitePolicy:
    """What the graph does when a measurement is NaN/Inf."""

    HOLD = "hold"
    """Skip the affected stages, hold their knobs, emit an event. The default."""

    HALT = "halt"
    """Everything HOLD does, plus a ``halt`` verb for the host immediately."""


@dataclass(frozen=True)
class Effect:
    """A cross-stage mutation, staged until the barrier.

    An Effect is the graph's *third* actuation channel, alongside knob writes and
    verbs: one stage reaching into another stage's node. Unpoliced, a shadowed
    guardrail would still derate a live PI's slew limits while its DecisionRecord
    said ``writes: []``. So every Effect passes a caller-supplied gate
    (:attr:`TickContext.effect_gate`) before it is applied, and it is *recorded
    either way* with the values it would have written. ``effect_gate=None`` — the
    default — allows everything, so a graph driven without a contract applies every
    effect.
    """

    kind: str
    target: str
    params: tuple[tuple[str, Any], ...] = ()
    source: str = ""

    @property
    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "source": self.source,
            "params": dict(self.params),
        }


@dataclass
class StageResult:
    """What one stage produced during a tick."""

    record: dict[str, Any] = field(default_factory=dict)
    value: float | None = None
    """The stage's scalar output, visible downstream as ``node:<id>``."""

    knob_write: tuple[str, float] | None = None
    knob_writes: tuple[tuple[str, float], ...] = ()
    """Multiple scalar writes from one declared stage.

    A multi-loss Pack is a single controller with one state transition and one
    audit record, but it writes one ordinary AHC scalar knob per named task. The
    plural form keeps that atomic without inventing a vector transport or a
    second barrier. The other stages use ``knob_write``.
    """
    verbs: tuple[str, ...] = ()
    events: tuple[dict[str, Any], ...] = ()
    effects: tuple[Effect, ...] = ()
    """Cross-stage mutations, applied by the graph at the end-of-tick barrier."""


@dataclass
class TickContext:
    step: int
    sensors: Mapping[str, float]
    knobs: Mapping[str, float]
    graph: ControllerGraph
    effect_gate: Callable[[Effect], bool] | None = None
    """Caller's authority check for cross-stage effects. ``None`` allows every
    effect; ``actuator.contract`` supplies one
    that consults the emitting controller's rung on the shadow ladder."""

    verb_gate: Callable[[str], bool] | None = None
    """Whether a stage's verbs reach the plant this tick (its rung on the ladder);
    ``None``: every stage's do. A guardrail whose verbs are withheld records what it
    would do and does not enter a halted state."""

    effects: list[dict[str, Any]] = field(default_factory=list)
    """Every effect considered this tick, applied or withheld, with provenance."""

    def allows(self, effect: Effect) -> bool:
        return True if self.effect_gate is None else bool(self.effect_gate(effect))

    def verbs_live(self, stage_id: str) -> bool:
        return True if self.verb_gate is None else bool(self.verb_gate(stage_id))

    def record_effect(
        self, effect: Effect, *, applied: bool, detail: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Log one effect's disposition. A withheld effect carries the values it
        *would* have written, so the counterfactual is in the receipt."""
        row = {
            "kind": "actuation.effect",
            "effect": effect.kind,
            "source": effect.source,
            "target": effect.target,
            "params": effect.param_dict,
            "applied": bool(applied),
            "detail": dict(detail),
        }
        self.effects.append(row)
        return row


class Stage:
    """Base class for a wired graph stage."""

    kind = "stage"

    default_budget_free = False
    """Whether this stage kind does step math. A control law does not (it is
    tick-agnostic); a schedule does. Either way the stance is declared, never
    assumed."""

    debounced_writes = True
    """Whether the knob's deadband applies to this stage's writes. It does for a
    level writer that shares the knob (the PRBS exciter, a schedule). It never does
    for a controller law: the velocity-form PI's steady-state increment is
    ``k_i*e``, so a deadband would be an undeclared error dead zone of
    ``deadband/k_i`` (an increment dropped is integral action lost); slew bounds the
    chatter, and a tolerance on the error is declared as a band setpoint. The P law
    and a selector are exempt with it, because the exemption is a property of the
    declared stage kind, not of its live gains: the contract reads it from the stage
    (``ControllerBinding.write_deadband``), so a retune never changes which writes
    are debounced, and a declared ``subscribe.deadband`` on a controller law is
    refused at build rather than accepted and ignored."""

    def __init__(
        self,
        stage_id: str,
        *,
        inputs: Mapping[str, str] | None = None,
        knob: str | None = None,
        runs_before: Sequence[str] = (),
        runs_after: Sequence[str] = (),
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.inputs: dict[str, str] = dict(inputs or {})
        self.knob = knob
        self.runs_before: tuple[str, ...] = tuple(runs_before)
        self.runs_after: tuple[str, ...] = tuple(runs_after)
        self.phases: tuple[str, ...] | None = None if phases is None else tuple(phases)
        if self.phases is not None and not self.phases:
            raise WiringError(
                f"stage {stage_id!r} declares an empty phase window; pass phases=None "
                f"for 'every phase' or name the phases it owns"
            )
        if budget is not None and budget_free is True:
            raise WiringError(
                f"stage {stage_id!r} declares both a budget and budget_free=True; pick one"
            )
        self._budget = budget
        if budget_free is None:
            budget_free = self.default_budget_free and budget is None
        self.budget_free = bool(budget_free)
        for port, src in self.inputs.items():
            if not src.startswith((SENSOR, NODE)):
                raise WiringError(
                    f"stage {stage_id!r} input {port!r} must be 'sensor:<name>' or "
                    f"'node:<id>', got {src!r}"
                )

    # -- interface ----------------------------------------------------------

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def budget(self) -> StepBudget | None:
        return self._budget

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:  # pragma: no cover
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        pass

    def reset_on_promotion(self) -> bool:
        """Reset what this stage kind forgets when promoted into ``active``; return
        whether anything was reset (the audit's ``integral_reset``).

        Declared per kind, once: a controller law's engagement memory, so
        its first active tick does not step the knob. Nothing here by default: a
        guardrail's latch and counters hold only halts its live verbs issued (with its
        verbs withheld it records what it would do and stays ACTIVE), released by the
        host's rollback sequence."""
        return False

    # -- wiring helpers -----------------------------------------------------

    def active_in(self, phase: str | None) -> bool:
        """Does this stage run — and own its knob — in ``phase``?

        ``phases=None`` (the default) means every phase, so the answer is always
        True.
        """
        if self.phases is None:
            return True
        return phase in self.phases

    def node_dependencies(self) -> tuple[str, ...]:
        deps = [src[len(NODE):] for src in self.inputs.values() if src.startswith(NODE)]
        return tuple(dict.fromkeys((*deps, *self.runs_after)))

    def sensor_names(self) -> tuple[str, ...]:
        return tuple(src[len(SENSOR):] for src in self.inputs.values() if src.startswith(SENSOR))

    def write_knobs(self) -> tuple[str, ...]:
        """Every AHC knob this stage may stage, in deterministic order."""
        return () if self.knob is None else (self.knob,)


def _require_pi(graph: ControllerGraph, stage_id: str, why: str) -> PINode:
    """Resolve a stage id to a PINode or refuse at assembly time.

    Silence here would let a cascade pointed at a non-PI stage run a whole run reporting
    ``was_active: True`` and moving nothing, and a ``derate_targets`` entry naming a
    non-PI stage drop the tripwire's first-strike response with no event.
    """
    node = getattr(graph.stage(stage_id), "node", None)
    if not isinstance(node, PINode):
        raise WiringError(
            f"{why}: stage {stage_id!r} is a {type(graph.stage(stage_id)).__name__} whose "
            f"node is {type(node).__name__}, not a PINode. Only a PI node has the gains, "
            f"slew limits and setpoint this edge writes."
        )
    return node


class PIStage(Stage):
    """A :class:`~actuator.core.pi.PINode` bound to one sensor and one knob."""

    kind = "pi"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        node: PINode,
        *,
        measurement: str,
        knob: str,
        accumulate_integral: bool = True,
        runs_after: Sequence[str] = (),
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            stage_id,
            inputs={"measurement": measurement},
            knob=knob,
            runs_after=runs_after,
            budget=budget,
            budget_free=budget_free,
            phases=phases,
        )
        self.node = node
        self.node.node_id = stage_id
        self.accumulate_integral = accumulate_integral

    @property
    def version(self) -> str:
        return self.node.version

    debounced_writes = False

    def reengage(self) -> None:
        self.node.reengage()

    def reset_on_promotion(self) -> bool:
        self.node.reset_integral()  # previous error, EMA, the P law's bias
        return True

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        current = float(ctx.knobs.get(self.knob, 0.0))
        out, decision = self.node.update(
            values["measurement"], current, self.accumulate_integral
        )
        return StageResult(
            record={"stage": self.stage_id, "kind": self.kind, **decision},
            value=out,
            knob_write=(self.knob, out) if self.knob else None,
        )

    def state_dict(self) -> dict[str, Any]:
        return self.node.state_dict()

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.node.load_state_dict(d)


class CascadeStage(Stage):
    """A :class:`~actuator.core.cascade.CascadeNode` retargeting an inner PI stage.

    The setpoint travels as a declared edge (``runs_before``), so it is applied
    within the tick; the host neither ferries the float nor edits the inner integral.
    """

    kind = "cascade"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        node: CascadeNode,
        *,
        measurement: str,
        retargets: str,
        retarget_child: str | None = None,
        bumpless: bool = True,
        epsilon: float = 1e-8,
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            stage_id,
            inputs={"measurement": measurement},
            runs_before=(retargets,),
            budget=budget,
            budget_free=budget_free,
            phases=phases,
        )
        self.node = node
        self.node.node_id = stage_id
        self.retargets = retargets
        self.retarget_child = retarget_child
        self.bumpless = bumpless
        self.epsilon = epsilon
        self._withheld_at: tuple[float, float] | None = None

    def validate(self, graph: ControllerGraph) -> None:
        """Assembly-time check that the retarget edge lands on a PI node."""
        target = graph.stage(self.retargets)
        node = getattr(target, "node", None)
        if self.retarget_child is not None:
            if not isinstance(node, OverrideSelector):
                raise WiringError(
                    f"cascade {self.stage_id!r} names retarget_child="
                    f"{self.retarget_child!r} but stage {self.retargets!r} is not a selector"
                )
            if self.retarget_child not in node.children:
                raise WiringError(
                    f"cascade {self.stage_id!r} retargets unknown selector child "
                    f"{self.retarget_child!r}; have {sorted(node.children)}"
                )
            return
        _require_pi(graph, self.retargets, f"cascade {self.stage_id!r} retarget edge")

    def _target_node(self, ctx: TickContext) -> PINode:
        node = getattr(ctx.graph.stage(self.retargets), "node", None)
        if self.retarget_child is not None:
            assert isinstance(node, OverrideSelector)  # guaranteed by validate()
            return node.children[self.retarget_child]
        assert isinstance(node, PINode)  # guaranteed by validate()
        return node

    @property
    def version(self) -> str:
        return self.node.version

    def reset_on_promotion(self) -> bool:
        self.node.reset()  # the adjustment accumulated while its retargets were withheld
        return True

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        result = self.node.update(values["measurement"])
        events: list[dict[str, Any]] = []
        if result.was_active:
            inner = self._target_node(ctx)
            new_sp: ResolvedSetpoint = self.node.to_setpoint()
            old_value = inner.setpoint.display
            if abs(new_sp.display - old_value) > self.epsilon:
                effect = Effect(
                    kind="retarget",
                    target=self.retargets,
                    params=(
                        ("setpoint", new_sp.display),
                        # The full resolved form, not just its display value: a rank
                        # that did not decide rebuilds the setpoint from this rather
                        # than guessing a kind (a band is not a point).
                        ("setpoint_spec", new_sp.as_dict()),
                        ("child", self.retarget_child),
                        ("bumpless", self.bumpless),
                    ),
                    source=self.stage_id,
                )
                # Applied *within* the tick, as the declared ``runs_before`` edge
                # says — but only if the caller's ladder authorizes it.
                if ctx.allows(effect):
                    record = inner.retarget(new_sp, bumpless=self.bumpless)
                    self._withheld_at = None
                    ctx.record_effect(effect, applied=True, detail=record)
                    events.append(
                        {
                            "kind": "setpoint.retarget",
                            "from_stage": self.stage_id,
                            "to_stage": self.retargets,
                            "child": self.retarget_child,
                            **record,
                        }
                    )
                elif self._withheld_at != (round(old_value, 12), round(new_sp.display, 12)):
                    # Proposed once per *distinct* proposal, not once per tick.
                    # Withholding leaves the inner setpoint stale, so the difference
                    # never closes and an unchanged proposal would be re-offered
                    # every tick, forever. A shadowed cascade should keep saying
                    # what it would do; it should not say the same thing every tick.
                    self._withheld_at = (round(old_value, 12), round(new_sp.display, 12))
                    ctx.record_effect(
                        effect,
                        applied=False,
                        detail={"from": old_value, "would_be": new_sp.display},
                    )
                    events.append(
                        {
                            "kind": "setpoint.retarget_withheld",
                            "from_stage": self.stage_id,
                            "to_stage": self.retargets,
                            "child": self.retarget_child,
                            "from": old_value,
                            "would_be": new_sp.display,
                        }
                    )
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "outer_measurement": result.outer_measurement,
                "outer_setpoint": result.outer_setpoint,
                "outer_error": result.outer_error,
                "p_term": result.p_term,
                "was_active": result.was_active,
                "inner_setpoint": self.node.effective_inner_setpoint(),
            },
            value=self.node.effective_inner_setpoint(),
            events=tuple(events),
        )

    def state_dict(self) -> dict[str, Any]:
        return self.node.state_dict()

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.node.load_state_dict(d)


class SelectorStage(Stage):
    """An :class:`~actuator.core.select.OverrideSelector` over N child PI nodes."""

    kind = "selector"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        node: OverrideSelector,
        *,
        measurements: Mapping[str, str],
        knob: str,
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        missing = sorted(set(node.child_names) - set(measurements))
        if missing:
            raise WiringError(f"selector {stage_id!r} has no measurement wired for {missing}")
        super().__init__(
            stage_id,
            inputs=dict(measurements),
            knob=knob,
            budget=budget,
            budget_free=budget_free,
            phases=phases,
        )
        self.node = node
        self.node.node_id = stage_id
        self._child_ports = tuple(measurements)

    @property
    def version(self) -> str:
        return self.node.version

    debounced_writes = False

    def reengage(self) -> None:
        for child in self.node.children.values():
            child.reengage()

    def reset_on_promotion(self) -> bool:
        self.node.reset_integral()  # each child's memory; calibration and selection kept
        return True

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        current = float(ctx.knobs.get(self.knob, 0.0))
        result = self.node.update({name: values[name] for name in self._child_ports}, current)
        events: list[dict[str, Any]] = []
        if result.switched:
            events.append(
                {
                    "kind": "selector.switch",
                    "stage": self.stage_id,
                    "to": result.active_child,
                }
            )
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "active_child": result.active_child,
                "child_outputs": dict(result.child_outputs),
                "child_decisions": dict(result.child_decisions),
                "output_new": result.output_selected,
            },
            value=result.output_selected,
            knob_write=(self.knob, result.output_selected),
            events=tuple(events),
        )

    def state_dict(self) -> dict[str, Any]:
        return self.node.state_dict()

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.node.load_state_dict(d)


class GuardrailStage(Stage):
    """A :class:`~actuator.core.guardrail.GuardrailNode` observing one signal.

    ``derate_targets`` names the stages a ``derate_slew`` action applies to. The
    derate is **staged**, not applied in place: a guardrail observes its target rather
    than feeding it, so nothing orders the two, and applying it mid-tick would make the
    result depend on declaration order. A ``runs_after`` edge is added for each
    target as well, so the topology is declared rather than incidental.
    """

    kind = "guardrail"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        node: GuardrailNode,
        *,
        observes: str,
        derate_targets: Sequence[str] = (),
        runs_after: Sequence[str] = (),
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
        on_non_finite_input: str | None = None,
    ) -> None:
        if on_non_finite_input not in (None, NonFinitePolicy.HALT):
            raise WiringError(
                f"guardrail {stage_id!r} on_non_finite_input must be 'halt' when "
                f"declared, got {on_non_finite_input!r}"
            )
        after = tuple(runs_after) + tuple(derate_targets)
        if observes.startswith(NODE):
            after = after + (observes[len(NODE):],)
        super().__init__(
            stage_id,
            inputs={"value": observes},
            runs_after=tuple(dict.fromkeys(after)),
            budget=budget,
            budget_free=budget_free,
            phases=phases,
        )
        self.node = node
        self.node.node_id = stage_id
        self.derate_targets = tuple(derate_targets)
        self.non_finite_input_policy = on_non_finite_input

    def validate(self, graph: ControllerGraph) -> None:
        for target in self.derate_targets:
            _require_pi(graph, target, f"guardrail {self.stage_id!r} derate target")

    @property
    def version(self) -> str:
        return self.node.version

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        result = self.node.check(
            values["value"], step=ctx.step, honoured=ctx.verbs_live(self.stage_id)
        )
        verbs: list[str] = []
        events: list[dict[str, Any]] = []
        effects: list[Effect] = []
        for action in result.actions:
            if action.kind is ActionKind.DERATE_SLEW:
                factor = action.param_dict["factor"]
                for target in self.derate_targets:
                    effects.append(
                        Effect(
                            kind="derate_slew",
                            target=target,
                            params=(("factor", factor),),
                            source=self.stage_id,
                        )
                    )
            elif action.kind is ActionKind.ALERT:
                events.append(
                    {"kind": "guardrail.alert", "guard": self.stage_id,
                     "reason": action.param_dict.get("reason", "")}
                )
        if result.should_rollback:
            verbs.append("rollback")
        elif result.should_halt:
            verbs.append("halt")
        for transition in result.transitions:
            events.append({"kind": "guardrail.transition", "guard": self.stage_id, **transition})
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "state": result.state.value,
                "breached": result.breached,
                "should_halt": result.should_halt,
                "should_rollback": result.should_rollback,
                "reason": result.reason,
                "oscillations": result.oscillation_count,
                "latched": self.node.latched,
                "diag": result.diag,
            },
            verbs=tuple(verbs),
            events=tuple(events),
            effects=tuple(effects),
        )

    def halt_for_non_finite_input(
        self, tainted_ports: Sequence[str], *, step: int | None = None, honoured: bool = True
    ) -> StageResult:
        """Own a declared input outage without pretending the predicate breached."""
        ports = tuple(tainted_ports)
        reason = f"non-finite input on {', '.join(ports)}; declared guardrail policy is halt"
        result = self.node.halt_for_input_fault(reason, step=step, honoured=honoured)
        events: list[dict[str, Any]] = [
            {
                "kind": "guardrail.non_finite_input_halt",
                "guard": self.stage_id,
                "tainted_ports": list(ports),
                "reason": reason,
            }
        ]
        for transition in result.transitions:
            events.append({"kind": "guardrail.transition", "guard": self.stage_id, **transition})
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "state": result.state.value,
                "breached": result.breached,
                "should_halt": result.should_halt,
                "should_rollback": result.should_rollback,
                "reason": result.reason,
                "oscillations": result.oscillation_count,
                "latched": self.node.latched,
                "diag": {
                    **result.diag,
                    "non_finite_input": True,
                    "tainted_ports": list(ports),
                },
            },
            verbs=("halt",),
            events=tuple(events),
        )

    def state_dict(self) -> dict[str, Any]:
        return self.node.state_dict()

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.node.load_state_dict(d)


class ExciterStage(Stage):
    """PRBS persistent excitation, windowed.

    Owns the knob while ``is_active(step, window_end, window_frac)`` holds, and writes
    ``idle_level`` outside it: excitation over a phase window, as a graph stage of its
    own rather than a phase branch inside a controller.
    """

    kind = "exciter"
    default_budget_free = False

    def __init__(
        self,
        stage_id: str,
        exciter: PRBSExciter,
        *,
        knob: str,
        window_end_step: int,
        window_frac: float = 0.2,
        idle_level: float = 0.0,
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            stage_id, knob=knob, budget=budget, budget_free=budget_free, phases=phases
        )
        self.exciter = exciter
        self.window_end_step = int(window_end_step)
        self.window_frac = float(window_frac)
        self.idle_level = float(idle_level)

    @property
    def version(self) -> str:
        return "1.0"

    def is_active(self, step: int) -> bool:
        return PRBSExciter.is_active(step, self.window_end_step, self.window_frac)

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        active = self.is_active(ctx.step)
        level = self.exciter.step() if active else self.idle_level
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "active": active,
                "flips": self.exciter.flips,
                "output_new": level,
            },
            value=level,
            knob_write=(self.knob, level) if self.knob else None,
        )

    def state_dict(self) -> dict[str, Any]:
        return self.exciter.state_dict()

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.exciter.load_state_dict(d)


class TunerStage(Stage):
    """RLS -> FOPDT -> SIMC, writing gains to a PI stage.

    The ordering is RLS first, then the re-tune check, then the PI update. That
    ordering is guaranteed here by a declared ``runs_before`` edge, which
    is why the gain write is applied within the tick rather than staged — see the
    module docstring's rule on declared edges.

    ``u_prev`` is read from the pre-barrier knob value, which is by construction the
    value applied on the previous tick.

    The re-tune is gated by the plant-ID gate at :class:`GateTier.RETUNE`.
    ``fopdt["valid"]`` says only that the estimate has a stable first-order equivalent,
    not that the data resolve it, so retuning on it alone can install gains computed
    for the wrong plant. Pass ``gate=False`` for the ungated behaviour.

    SIMC's integral gain is per unit time (``K_c/T_i``) and the PI law integrates once
    per tick, so the node receives ``K_c*h/T_i`` with ``h = sampling_period`` (the
    identity at the shipped ``h = 1``).

    **Operating rule.** A retune needs a window that identifies the
    plant, ``K`` and ``tau`` both (:func:`actuator.core.gates.compute_tau_resolution`,
    required at either tier). A loop that regulates well stops exciting its plant:
    the closed-loop estimate drifts toward an integrating model (``tau`` far too
    long) while ``K`` stays plausible, so the gate refuses and
    the gains stay where the last identified window put them. Retuning a drifting
    plant therefore takes declared excitation windows — the PRBS exciter stage in a
    phase window, as ``examples/synthetic_run.py`` declares — never dither on a
    training knob. The variance test does not catch a confidently biased estimate:
    in the steps after a window a retune can still pass with ``tau`` too long.

    **Operating point.** The first-order model has no level term, and a reading need not be
    0 at the idle knob (a loss reads nats). Where an exciter writes this tuner's knob, the
    tuner takes as its operating point the mean reading and the mean knob value over every
    tick it sees before the first excitation window on that knob opens. From then on it fits,
    and its backtest replays, the deviations of reading and knob from that point. MathWorks'
    System Identification Toolbox takes out of transient data the offsets of the equilibrium
    before the excitation ("Handling Offsets and Trends in Data", "When to Detrend Data");
    the mean is that equilibrium only where the reading had settled throughout. The
    estimator's updates wait for that point, then take every recorded transition in order,
    so a plant whose point is ``(0, 0)`` is fitted exactly as without it. With no exciter on
    the knob, or none of the tuner's ticks before its window, the readings are fitted as they
    are. The point is measured once and is not a setpoint.
    """

    kind = "tuner"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        rls: RLSEstimator,
        tuner: SIMCTuner,
        *,
        measurement: str,
        knob: str,
        targets: Sequence[str],
        retune_every: int = 25,
        sampling_period: float = 1.0,
        warmup_updates: int = 0,
        gate: bool = True,
        tier: str = "retune",
        pv_hi: float | None = None,
        pv_lo: float | None = None,
        u_max: float | None = None,
        backtest_tolerance: float | None = None,
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        if not targets:
            raise WiringError(f"tuner {stage_id!r} must name at least one target PI stage")
        if retune_every < 1:
            raise WiringError(f"tuner {stage_id!r} retune_every must be >= 1")
        super().__init__(
            stage_id,
            inputs={"measurement": measurement},
            runs_before=tuple(targets),
            budget=budget,
            budget_free=budget_free,
            phases=phases,
        )
        self.rls = rls
        self.tuner = tuner
        self.knob = None  # a tuner writes gains, never the knob
        self.readback_knob = knob
        self.targets = tuple(targets)
        self.retune_every = int(retune_every)
        self.sampling_period = float(sampling_period)
        self.warmup_updates = int(warmup_updates)
        self.gate = bool(gate)
        from actuator.core.gates import GateTier

        try:
            self.tier = tier if isinstance(tier, GateTier) else GateTier(str(tier).lower())
        except ValueError:
            raise WiringError(
                f"tuner {stage_id!r} declares evidence tier {tier!r}; the tiers are "
                f"{[t.value for t in GateTier]}"
            ) from None
        self.pv_hi = pv_hi
        self.pv_lo = pv_lo
        self.u_max = u_max
        if backtest_tolerance is not None and (
            not math.isfinite(float(backtest_tolerance)) or backtest_tolerance < 0.0
        ):
            raise WiringError(
                f"tuner {stage_id!r} backtest_tolerance must be finite and >= 0"
            )
        self.backtest_tolerance = (
            None if backtest_tolerance is None else float(backtest_tolerance)
        )
        self._pv_prev: float | None = None
        self._u_prev: float | None = None
        self._transitions: list[PlantTransition] = []
        self._backtest_certified = False
        self._ticks = 0
        self._retunes = 0
        self._refused = 0
        self._last_fopdt: dict[str, Any] = {"K": 0.0, "tau": 0.0, "theta": 0.0, "valid": False}
        # The operating point (class docstring): measured before the first excitation, once.
        self._exciters: tuple[ExciterStage, ...] = ()
        self._measuring = False
        self._idle_sum = 0.0
        self._idle_u_sum = 0.0
        self._idle_n = 0
        self._operating: tuple[float, float] | None = None

    def validate(self, graph: ControllerGraph) -> None:
        for target in self.targets:
            node = _require_pi(graph, target, f"tuner {self.stage_id!r} gain edge")
            if node.is_p_law:
                # Refused here, before any step: SIMC synthesizes PI gains, and
                # installing them would turn a P law into a PI behind the
                # operator's back.
                raise WiringError(
                    f"tuner {self.stage_id!r} targets {target!r}, a P-law node "
                    f"(k_i == 0, k_p > 0); SIMC synthesizes PI gains. Declare the "
                    f"target as a PI, or remove the tuner."
                )
        if self.gate and (self.pv_hi is None or self.pv_lo is None or self.u_max is None):
            raise WiringError(
                f"tuner {self.stage_id!r} has gate=True but no calibration endpoints; "
                f"pass pv_hi/pv_lo/u_max, or gate=False to retune ungated"
            )
        self._exciters = tuple(
            stage
            for stage in graph._stages_by_id.values()
            if isinstance(stage, ExciterStage) and stage.knob == self.readback_knob
        )
        self._measuring = bool(self._exciters)

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def retunes(self) -> int:
        return self._retunes

    @property
    def refused(self) -> int:
        return self._refused

    def _gate_ok(self, ctx: TickContext, fopdt: Mapping[str, Any]) -> tuple[bool, dict]:
        from actuator.core.gates import passes_plant_id_gate

        if not self.gate:
            return True, {"gated": False}
        assert self.pv_hi is not None and self.pv_lo is not None and self.u_max is not None
        targets = [ctx.graph.stage(t).node for t in self.targets]
        slew_active = all(
            isinstance(n, PINode) and (n.config.max_increase > 0 or n.config.max_decay > 0)
            for n in targets
        )
        clamps_active = self.tuner.k_p_max < float("inf") and self.tuner.k_i_max < float("inf")
        return passes_plant_id_gate(
            self.rls,
            fopdt,
            pv_hi=self.pv_hi,
            pv_lo=self.pv_lo,
            u_max=self.u_max,
            tier=self.tier,
            gain_clamps_active=clamps_active,
            slew_limits_active=slew_active,
        )

    def _fit(self, item: PlantTransition) -> None:
        """One estimator update, in deviations from the operating point (class docstring)."""
        y0, u0 = self._operating or (0.0, 0.0)
        self.rls.update(
            y_new=item.y_next - y0, y_prev=item.y_prev - y0, u_prev=item.u_prev - u0
        )

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        pv = values["measurement"]
        u_now = float(ctx.knobs.get(self.readback_knob, 0.0))

        if self._measuring and any(
            exciter.is_active(ctx.step) or ctx.step >= exciter.window_end_step
            for exciter in self._exciters
        ):
            # The excitation has begun: fix the operating point, then fit what waited for it.
            self._measuring = False
            if self._idle_n:
                self._operating = (self._idle_sum / self._idle_n, self._idle_u_sum / self._idle_n)
            for item in self._transitions:
                self._fit(item)

        if self._pv_prev is not None and self._u_prev is not None:
            item = PlantTransition(
                step=ctx.step,
                y_prev=float(self._pv_prev),
                u_prev=self._u_prev,
                y_next=float(pv),
            )
            self._transitions.append(item)
            if not self._measuring:
                self._fit(item)
        if self._measuring:
            self._idle_sum += float(pv)
            self._idle_u_sum += u_now
            self._idle_n += 1

        events: list[dict[str, Any]] = []
        retuned = False
        gate_diag: dict[str, Any] = {}
        backtest: dict[str, Any] = {}
        due = self._ticks >= self.warmup_updates and self._ticks % self.retune_every == 0
        if due:
            fopdt = self.rls.get_fopdt_params(self.sampling_period)
            self._last_fopdt = fopdt
            if fopdt["valid"]:
                ok, gate_diag = self._gate_ok(ctx, fopdt)
                if ok and self.backtest_tolerance is not None:
                    if not self._transitions:
                        ok = False
                        backtest = {
                            "certified": False,
                            "checked": 0,
                            "tolerance": self.backtest_tolerance,
                            "reason": "no recorded transition",
                        }
                    else:
                        a1, b0 = self.rls.theta
                        backtest = replay_backtest(
                            a1=a1,
                            b0=b0,
                            transitions=self._transitions,
                            tolerance=self.backtest_tolerance,
                            operating_point=self._operating or (0.0, 0.0),
                        ).as_dict()
                        ok = bool(backtest["certified"])
                    gate_diag = {
                        **gate_diag,
                        "backtest_passes": ok,
                        "backtest": dict(backtest),
                    }
                    if not ok:
                        previously_certified = self._backtest_certified
                        self._backtest_certified = False
                        self._refused += 1
                        events.append(
                            {
                                "kind": "gate.backtest_refused",
                                "stage": self.stage_id,
                                "reason": (
                                    "the fixed plant model failed replay certification "
                                    "over recorded transitions"
                                ),
                                "backtest": dict(backtest),
                            }
                        )
                        if previously_certified:
                            events.append(
                                {
                                    "kind": "envelope_breach",
                                    "stage": self.stage_id,
                                    "reason": (
                                        "a measurement exceeded the replay tolerance "
                                        "of the previously certified plant model"
                                    ),
                                    "backtest": dict(backtest),
                                }
                            )
                    else:
                        self._backtest_certified = True
                if ok:
                    gains = self.tuner.compute_gains(fopdt["K"], fopdt["tau"], fopdt["theta"])
                    # Per unit time -> per tick (class docstring): K_c*h/T_i.
                    gains = {**gains, "k_i": gains["k_i"] * self.sampling_period}
                    authorized = []
                    withheld = []
                    for target in self.targets:
                        effect = Effect(
                            kind="set_gains",
                            target=target,
                            params=(("k_p", gains["k_p"]), ("k_i", gains["k_i"])),
                            source=self.stage_id,
                        )
                        node = ctx.graph.stage(target).node
                        if ctx.allows(effect):
                            before = {"k_p": node.config.k_p, "k_i": node.config.k_i}
                            node.set_gains(gains["k_p"], gains["k_i"])
                            ctx.record_effect(
                                effect,
                                applied=True,
                                detail={"from": before, "to": dict(gains)},
                            )
                            authorized.append(target)
                        else:
                            ctx.record_effect(
                                effect,
                                applied=False,
                                detail={
                                    "from": {"k_p": node.config.k_p, "k_i": node.config.k_i},
                                    "would_be": dict(gains),
                                },
                            )
                            withheld.append(target)
                    if authorized:
                        self._retunes += 1
                        retuned = True
                        events.append(
                            {
                                "kind": "controller.retune",
                                "stage": self.stage_id,
                                "targets": list(authorized),
                                **gains,
                                "K": fopdt["K"],
                                "tau": fopdt["tau"],
                                "theta": fopdt["theta"],
                            }
                        )
                    if withheld:
                        events.append(
                            {
                                "kind": "controller.retune_withheld",
                                "stage": self.stage_id,
                                "targets": list(withheld),
                                "reason": "the emitting controller is not on the active rung",
                                **gains,
                            }
                        )
                elif not backtest:
                    self._refused += 1
                    events.append(
                        {
                            "kind": "gate.retune_refused",
                            "stage": self.stage_id,
                            "reason": gate_diag.get(
                                "reason", f"below the {self.tier.value.upper()} evidence tier"
                            ),
                            "tier": self.tier.value,
                            "K_snr": gate_diag.get("K_snr"),
                            "tau_t": gate_diag.get("tau_t"),
                        }
                    )

        self._pv_prev = float(pv)
        self._u_prev = u_now
        self._ticks += 1

        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "retuned": retuned,
                "retunes": self._retunes,
                "refused": self._refused,
                "fopdt": dict(self._last_fopdt),
                "tier": self.tier.value,
                "gate": gate_diag,
                "backtest": backtest,
                "operating_point": None if self._operating is None else {
                    "measurement": self._operating[0],
                    "knob": self._operating[1],
                },
            },
            events=tuple(events),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "rls": self.rls.state_dict(),
            "pv_prev": self._pv_prev,
            "u_prev": self._u_prev,
            "ticks": self._ticks,
            "retunes": self._retunes,
            "refused": self._refused,
            "last_fopdt": dict(self._last_fopdt),
            "backtest_tolerance": self.backtest_tolerance,
            "backtest_certified": self._backtest_certified,
            "measuring": self._measuring,
            "idle_sum": self._idle_sum,
            "idle_u_sum": self._idle_u_sum,
            "idle_n": self._idle_n,
            "operating_point": None if self._operating is None else list(self._operating),
            "transitions": [
                {
                    "step": item.step,
                    "y_prev": item.y_prev,
                    "u_prev": item.u_prev,
                    "y_next": item.y_next,
                }
                for item in self._transitions
            ],
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.rls.load_state_dict(d["rls"])
        self._pv_prev = d.get("pv_prev")
        self._u_prev = d.get("u_prev")
        self._ticks = d.get("ticks", 0)
        self._retunes = d.get("retunes", 0)
        self._refused = d.get("refused", 0)
        self._last_fopdt = dict(d.get("last_fopdt", self._last_fopdt))
        restored_tolerance = d.get("backtest_tolerance", self.backtest_tolerance)
        if restored_tolerance != self.backtest_tolerance:
            raise WiringError(
                f"tuner {self.stage_id!r} checkpoint backtest tolerance "
                f"{restored_tolerance!r} does not match configured "
                f"{self.backtest_tolerance!r}"
            )
        self._transitions = [
            PlantTransition(
                step=int(item["step"]),
                y_prev=float(item["y_prev"]),
                u_prev=float(item["u_prev"]),
                y_next=float(item["y_next"]),
            )
            for item in d.get("transitions", ())
        ]
        self._backtest_certified = bool(d.get("backtest_certified", False))
        # A state that does not hold these fits the readings as they are.
        self._measuring = bool(d.get("measuring", False))
        self._idle_sum = float(d.get("idle_sum", 0.0))
        self._idle_u_sum = float(d.get("idle_u_sum", 0.0))
        self._idle_n = int(d.get("idle_n", 0))
        point = d.get("operating_point")
        self._operating = None if point is None else (float(point[0]), float(point[1]))


class FeedforwardStage(Stage):
    """Schedule-driven open-loop trajectory.

    A pure ``step -> value`` function writing a knob.
    """

    kind = "feedforward"
    default_budget_free = False

    def __init__(
        self,
        stage_id: str,
        schedule: Callable[[int], float],
        *,
        knob: str,
        runs_after: Sequence[str] = (),
        budget: StepBudget | None = None,
        budget_free: bool | None = None,
        phases: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            stage_id, knob=knob, runs_after=runs_after, budget=budget,
            budget_free=budget_free, phases=phases,
        )
        self.schedule = schedule

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        value = float(self.schedule(ctx.step))
        return StageResult(
            record={"stage": self.stage_id, "kind": self.kind, "output_new": value},
            value=value,
            knob_write=(self.knob, value) if self.knob else None,
        )


class FilteredDerivativeStage(Stage):
    """Composable delayed, filtered, one-sided derivative-on-measurement.

    This is the escape hatch for derivative action: a graph stage with an explicit
    edge from a base controller, never a hidden term or a ``k_d`` field on PI. The
    ``stooke_pid`` law (Stooke et al. 2020, arXiv 2007.03964) lowers to a position-PI
    stage feeding this stage.
    """

    kind = "filtered_derivative"
    default_budget_free = True

    def __init__(
        self,
        stage_id: str,
        *,
        measurement: str,
        base: str,
        knob: str,
        gain: float = 0.01,
        delay: int = 10,
        ema: float = 0.95,
        output_min: float = 0.0,
        output_max: float = 100.0,
        runs_after: Sequence[str] = (),
        phases: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            stage_id,
            inputs={"measurement": measurement, "base": base},
            knob=knob,
            runs_after=runs_after,
            phases=phases,
        )
        values = (gain, ema, output_min, output_max)
        if not all(math.isfinite(float(value)) for value in values):
            raise WiringError("filtered derivative parameters must be finite")
        if gain < 0 or delay < 1 or not 0 <= ema < 1:
            raise WiringError("invalid filtered derivative gain, delay, or EMA")
        if output_min > output_max:
            raise WiringError("filtered derivative output_min exceeds output_max")
        self.gain = float(gain)
        self.delay = int(delay)
        self.ema = float(ema)
        self.output_min = float(output_min)
        self.output_max = float(output_max)
        self._filtered: float | None = None
        self._history: list[float] = []

    def run(self, values: Mapping[str, float], ctx: TickContext) -> StageResult:
        measurement = float(values["measurement"])
        previous = measurement if self._filtered is None else self._filtered
        filtered = self.ema * previous + (1.0 - self.ema) * measurement
        history = [*self._history, filtered][-(self.delay + 1) :]
        delayed = history[0] if len(history) > self.delay else filtered
        derivative = self.gain * max(0.0, filtered - delayed)
        base = float(values["base"])
        output = max(self.output_min, min(self.output_max, base + derivative))
        self._filtered = filtered
        self._history = history
        return StageResult(
            record={
                "stage": self.stage_id,
                "kind": self.kind,
                "measurement": measurement,
                "filtered": filtered,
                "delayed": delayed,
                "derivative": derivative,
                "base": base,
                "output_new": output,
            },
            value=output,
            knob_write=(self.knob, output),
        )

    def state_dict(self) -> dict[str, Any]:
        return {"filtered": self._filtered, "history": list(self._history)}

    def load_state_dict(self, d: dict[str, Any]) -> None:
        filtered = d.get("filtered")
        self._filtered = None if filtered is None else float(filtered)
        self._history = [float(value) for value in d.get("history", ())]


@dataclass
class GraphDecision:
    """One tick's worth of decisions."""

    step: int
    knobs: dict[str, float]
    verbs: tuple[str, ...]
    records: list[dict[str, Any]]
    events: list[dict[str, Any]]
    held_stages: tuple[str, ...] = ()
    non_finite: tuple[str, ...] = ()
    dormant_stages: tuple[str, ...] = ()
    """Stages that did not run because they were out of their phase window or stood
    down by the caller. Not an error state — see :meth:`ControllerGraph.step`."""

    phase: str | None = None
    effects: tuple[dict[str, Any], ...] = ()
    """Every cross-stage effect considered this tick, applied or withheld, with the
    values it would have written. The contract turns these into DecisionRecord
    provenance so a shadowed guardrail's derate is in its own receipt."""

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "knobs": dict(self.knobs),
            "verbs": list(self.verbs),
            "records": list(self.records),
            "events": list(self.events),
            "held_stages": list(self.held_stages),
            "non_finite": list(self.non_finite),
            "dormant_stages": list(self.dormant_stages),
            "phase": self.phase,
            "effects": [dict(e) for e in self.effects],
        }


class ControllerGraph:
    """A declared, topologically-ordered set of stages sharing one step budget."""

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        knobs: Mapping[str, float] | None = None,
        budget: StepBudget | None = None,
        phases: PhaseSchedule | None = None,
        on_non_finite: str = NonFinitePolicy.HOLD,
        max_consecutive_holds: int = 25,
    ) -> None:
        if not stages:
            raise WiringError("a graph needs at least one stage")
        if on_non_finite not in (NonFinitePolicy.HOLD, NonFinitePolicy.HALT):
            raise WiringError(f"unknown non-finite policy {on_non_finite!r}")
        by_id: dict[str, Stage] = {}
        for stage in stages:
            if stage.stage_id in by_id:
                raise WiringError(f"duplicate stage id {stage.stage_id!r}")
            by_id[stage.stage_id] = stage
        self._stages_by_id = by_id
        self._declared = tuple(s.stage_id for s in stages)
        self.phases = phases
        self.on_non_finite = on_non_finite
        if max_consecutive_holds < 1:
            raise WiringError(
                f"max_consecutive_holds must be >= 1, got {max_consecutive_holds}"
            )
        self.max_consecutive_holds = int(max_consecutive_holds)

        self._check_phase_windows(stages, phases)
        self._check_single_writer(stages, phases)
        self.budget = self._check_budgets(stages, budget, phases)

        self._order = self._topological_order()
        for stage in stages:
            validate = getattr(stage, "validate", None)
            if validate is not None:
                validate(self)

        self.knobs: dict[str, float] = dict(knobs or {})
        for stage in stages:
            for knob in stage.write_knobs():
                self.knobs.setdefault(knob, 0.0)
        self._step = 0
        self._reported_inactive: set[str] = set()
        self._hold_runs: dict[str, int] = {}
        self._escalated_holds: set[str] = set()
        self.wiring_diagnostics: list[dict[str, Any]] = self._wiring_diagnostics()

    # -- assembly-time enforcement -----------------------------------------

    @staticmethod
    def _check_phase_windows(
        stages: Sequence[Stage], phases: PhaseSchedule | None
    ) -> None:
        """A phase window must name phases that exist, and needs a machine to exist in."""
        scoped = [s for s in stages if s.phases is not None]
        if not scoped:
            return
        if phases is None:
            raise WiringError(
                f"stage(s) {sorted(s.stage_id for s in scoped)} declare a phase window "
                f"but the graph was built without a PhaseSchedule. Phase-scoped "
                f"ownership is resolved against the run's phase machine; "
                f"pass ControllerGraph(..., phases=schedule)."
            )
        known = set(phases.names)
        for stage in scoped:
            unknown = sorted(set(stage.phases or ()) - known)
            if unknown:
                raise WiringError(
                    f"stage {stage.stage_id!r} names unknown phase(s) {unknown}; the "
                    f"declared phases are {list(phases.names)}"
                )

    @staticmethod
    def _check_single_writer(
        stages: Sequence[Stage], phases: PhaseSchedule | None
    ) -> None:
        """Two stages may not own one knob *at the same time*.

        Unscoped stages own their knob in every phase, so a graph without phase
        windows is the special case where every window is the whole run. Disjoint
        windows are a phase handoff and are legal; overlapping ones are still an
        assembly error, and the message names the phase they collide in.
        """
        universe: tuple[str, ...] = tuple(phases.names) if phases is not None else ("*",)
        clashes: dict[str, dict[str, list[str]]] = {}
        for phase in universe:
            owners: dict[str, list[str]] = {}
            for stage in stages:
                if not stage.write_knobs() or not stage.active_in(
                    phase if phases is not None else None
                ):
                    continue
                for knob in stage.write_knobs():
                    owners.setdefault(knob, []).append(stage.stage_id)
            for knob, ids in owners.items():
                if len(ids) > 1:
                    clashes.setdefault(knob, {})[phase] = ids
        if clashes:
            detail = "; ".join(
                f"{knob!r} written by {ids} in phase {phase!r}"
                for knob, per_phase in sorted(clashes.items())
                for phase, ids in sorted(per_phase.items())
            )
            raise WiringError(
                f"single-writer authority violated: {detail}. Last-writer-wins would let "
                f"one controller's writes silently overwrite another's, with no record of "
                f"which law the plant actually followed. "
                f"Give the writers disjoint phase windows (Stage(phases=...)) if they take "
                f"turns, or arbitrate between simultaneous loops with a SelectorStage, "
                f"which owns the knob and steps every child from the applied value."
            )

    @staticmethod
    def _check_budgets(
        stages: Sequence[Stage],
        budget: StepBudget | None,
        phases: PhaseSchedule | None,
    ) -> StepBudget | None:
        undeclared = [
            s.stage_id for s in stages if s.budget is None and not s.budget_free
        ]
        if undeclared:
            raise WiringError(
                f"stage(s) {sorted(undeclared)} declare neither a StepBudget nor "
                f"budget_free=True. One run has one step budget; "
                f"a stage that does step math must name the budget it uses, and a "
                f"stage that does none must say so."
            )
        budgets: dict[str, StepBudget | None] = {s.stage_id: s.budget for s in stages}
        if budget is not None:
            budgets["__graph__"] = budget
        if phases is not None:
            budgets["__phases__"] = phases.budget
        return require_same_budget(budgets)

    def _wiring_diagnostics(self) -> list[dict[str, Any]]:
        diagnostics: list[dict[str, Any]] = []
        for sid in self._order:
            stage = self._stages_by_id[sid]
            node = getattr(stage, "node", None)
            if isinstance(node, GuardrailNode) and node.state is GuardState.IDLE:
                diagnostics.append(
                    {
                        "kind": "wiring.guardrail_inactive",
                        "stage": sid,
                        "detail": (
                            "guardrail is IDLE at assembly: it will drop every sample until "
                            "activate() is called. Set GuardrailConfig(initial_state='armed') "
                            "in the recipe, or activate it explicitly."
                        ),
                    }
                )
        for diagnostic in diagnostics:
            logger.warning("%s: %s", diagnostic["stage"], diagnostic["detail"])
        return diagnostics

    # -- wiring -------------------------------------------------------------

    def _topological_order(self) -> tuple[str, ...]:
        edges: dict[str, set] = {sid: set() for sid in self._declared}
        for sid, stage in self._stages_by_id.items():
            for dep in stage.node_dependencies():
                if dep not in self._stages_by_id:
                    raise WiringError(f"stage {sid!r} depends on unknown stage {dep!r}")
                edges[sid].add(dep)
            for successor in stage.runs_before:
                if successor not in self._stages_by_id:
                    raise WiringError(f"stage {sid!r} declares runs_before unknown {successor!r}")
                edges[successor].add(sid)

        ordered: list[str] = []
        placed: set = set()
        remaining = list(self._declared)
        while remaining:
            progressed = False
            for sid in list(remaining):
                if edges[sid] <= placed:
                    ordered.append(sid)
                    placed.add(sid)
                    remaining.remove(sid)
                    progressed = True
            if not progressed:
                raise WiringError(
                    f"cycle in controller graph among stages {sorted(remaining)}"
                )
        return tuple(ordered)

    @property
    def order(self) -> tuple[str, ...]:
        return self._order

    def stage(self, stage_id: str) -> Stage:
        try:
            return self._stages_by_id[stage_id]
        except KeyError:
            raise WiringError(f"unknown stage {stage_id!r}") from None

    def required_sensors(self) -> tuple[str, ...]:
        names: list[str] = []
        for sid in self._order:
            for name in self._stages_by_id[sid].sensor_names():
                if name not in names:
                    names.append(name)
        return tuple(names)

    # -- one tick -----------------------------------------------------------

    def step(
        self,
        measurements: Mapping[str, float],
        step: int | None = None,
        *,
        dormant: Sequence[str] = (),
        effect_gate: Callable[[Effect], bool] | None = None,
        verb_gate: Callable[[str], bool] | None = None,
    ) -> GraphDecision:
        """Run every stage in topological order and stage the knob writes.

        ``dormant`` names stages the *caller* is standing down for this tick — the
        hook ``actuator.contract`` uses for cadence decimation and ``mode: off``.
        A dormant stage does not run, writes nothing, produces no node value (so
        its consumers go dormant too) and, unlike a held stage, never escalates:
        being out of window is a declared state, not an outage.

        Dormancy is **neutral** to the hold-escalation counter — it neither
        increments nor clears it. Clearing it would mean a controller at
        ``cadence: 2step`` on a permanently-dead sensor could never reach
        ``max_consecutive_holds``: one dormant tick would erase arbitrarily much
        evidence and the run would finish ``completed`` with a frozen knob.

        ``effect_gate`` authorizes cross-stage effects (derate, retarget, retune).
        ``None`` allows every effect.
        """
        current_step = self._step if step is None else int(step)
        unknown_dormant = sorted(set(dormant) - set(self._stages_by_id))
        if unknown_dormant:
            raise WiringError(
                f"step(dormant=...) names unknown stage(s) {unknown_dormant}; the graph "
                f"has {sorted(self._stages_by_id)}"
            )
        current_phase = (
            self.phases.phase_at_step(current_step) if self.phases is not None else None
        )
        stood_down = set(dormant)

        missing = [s for s in self.required_sensors() if s not in measurements]
        if missing:
            raise KeyError(f"graph tick missing sensor measurement(s): {missing}")

        non_finite: list[str] = []
        for name in self.required_sensors():
            value = measurements[name]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"sensor {name!r} must be a real number, got {value!r}")
            if not math.isfinite(float(value)):
                non_finite.append(name)

        ctx = TickContext(
            step=current_step,
            sensors=measurements,
            knobs=self.knobs,
            graph=self,
            effect_gate=effect_gate,
            verb_gate=verb_gate,
        )

        node_values: dict[str, float] = {}
        staged: dict[str, float] = {}
        effects: list[Effect] = []
        records: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        verbs: list[str] = []
        held: list[str] = []
        blocked: set[str] = set()
        dormant_ids: list[str] = []
        asleep: set[str] = set()

        if non_finite:
            events.append(
                {
                    "kind": "sensor.non_finite",
                    "sensors": sorted(non_finite),
                    "policy": self.on_non_finite,
                    "step": current_step,
                }
            )
            if self.on_non_finite == NonFinitePolicy.HALT:
                verbs.append("halt")

        for sid in self._order:
            stage = self._stages_by_id[sid]

            # Dormant: out of its declared phase window, or stood down by the caller
            # for this tick. Distinct from a hold in the one way that matters — no
            # escalation, because nothing is wrong.
            upstream_asleep = sorted(
                port
                for port, src in stage.inputs.items()
                if src.startswith(NODE) and src[len(NODE):] in asleep
            )
            if not stage.active_in(current_phase) or sid in stood_down or upstream_asleep:
                asleep.add(sid)
                dormant_ids.append(sid)
                # Deliberately NOT clearing _hold_runs/_escalated_holds: consecutive
                # holds are counted over *offered* ticks, so a decimated controller
                # on a dead sensor still escalates.
                reason = (
                    "out of phase window"
                    if not stage.active_in(current_phase)
                    else "stood down by the host"
                    if sid in stood_down
                    else "upstream dormant"
                )
                records.append(
                    {
                        "stage": sid,
                        "kind": stage.kind,
                        "dormant": True,
                        "reason": reason,
                        "phase": current_phase,
                        "window": list(stage.phases) if stage.phases else None,
                    }
                )
                continue

            # Taking the knob back after a phase window in which another writer
            # owned it: the law's previous error belongs to the trajectory before
            # that window, so a PI re-engages without a proportional kick
            # (PINode.reengage); the P law keeps its bias and steps to it. Host
            # stand-downs (cadence decimation) are not a window and keep it.
            if (
                self.phases is not None
                and current_step > 0
                and not stage.active_in(self.phases.phase_at_step(current_step - 1))
            ):
                reengage = getattr(stage, "reengage", None)
                if callable(reengage):
                    reengage()

            # A stage whose inputs are unusable holds: it does not run, its knob keeps
            # its previous value, and it produces no node value, so its consumers hold
            # too. The laws never see the NaN, so a non-finite sample cannot drive the
            # knob to a rail.
            tainted = [
                port
                for port, src in stage.inputs.items()
                if (src.startswith(SENSOR) and src[len(SENSOR):] in non_finite)
                or (src.startswith(NODE) and src[len(NODE):] in blocked)
            ]
            if tainted:
                tainted = sorted(tainted)
                if (
                    isinstance(stage, GuardrailStage)
                    and stage.non_finite_input_policy == NonFinitePolicy.HALT
                ):
                    blocked.add(sid)
                    result = stage.halt_for_non_finite_input(
                        tainted, step=current_step, honoured=ctx.verbs_live(sid)
                    )
                    records.append(result.record)
                    events.extend(result.events)
                    for verb in result.verbs:
                        if verb not in verbs:
                            verbs.append(verb)
                else:
                    self._hold(
                        sid,
                        stage,
                        "non-finite input",
                        tainted,
                        current_step,
                        blocked,
                        held,
                        records,
                        events,
                        verbs,
                    )
                continue

            values: dict[str, float] = {}
            for port, src in stage.inputs.items():
                if src.startswith(SENSOR):
                    values[port] = float(measurements[src[len(SENSOR):]])
                else:
                    dep = src[len(NODE):]
                    if dep not in node_values:
                        raise WiringError(
                            f"stage {sid!r} reads node:{dep} which produced no value this tick"
                        )
                    values[port] = node_values[dep]

            node = getattr(stage, "node", None)
            if (
                isinstance(node, GuardrailNode)
                and node.state is GuardState.IDLE
                and sid not in self._reported_inactive
            ):
                self._reported_inactive.add(sid)
                events.append(
                    {
                        "kind": "wiring.guardrail_inactive",
                        "guard": sid,
                        "step": current_step,
                        "detail": "sample received while IDLE; the guardrail was never armed",
                    }
                )

            result = stage.run(values, ctx)

            # A stage may also PRODUCE a non-finite number from finite inputs — an
            # integrator that has already been poisoned, a divide that went to
            # infinity. Checking only inputs would let that reach a knob, so the
            # output is checked with the same policy.
            bad_outputs = []
            if result.value is not None and not math.isfinite(result.value):
                bad_outputs.append("value")
            if result.knob_write is not None and not math.isfinite(result.knob_write[1]):
                bad_outputs.append(f"knob:{result.knob_write[0]}")
            for knob, value in result.knob_writes:
                if not math.isfinite(value):
                    bad_outputs.append(f"knob:{knob}")
            if bad_outputs:
                self._hold(sid, stage, "non-finite output", bad_outputs,
                           current_step, blocked, held, records, events, verbs)
                continue

            self._hold_runs.pop(sid, None)
            self._escalated_holds.discard(sid)
            if result.value is not None:
                node_values[sid] = result.value
            if result.knob_write is not None:
                knob, value = result.knob_write
                staged[knob] = value
            for knob, value in result.knob_writes:
                if knob in staged:
                    raise WiringError(
                        f"stage {sid!r} produced knob {knob!r} more than once in one tick"
                    )
                staged[knob] = value
            effects.extend(result.effects)
            records.append(result.record)
            events.extend(result.events)
            for verb in result.verbs:
                if verb not in verbs:
                    verbs.append(verb)

        # Barrier: apply every staged write and every staged effect at once.
        self.knobs.update(staged)
        for effect in effects:
            events.append(self._apply_effect(effect, ctx))
        self._step = current_step + 1

        return GraphDecision(
            step=current_step,
            knobs=dict(staged),
            verbs=tuple(verbs),
            records=records,
            events=events,
            held_stages=tuple(held),
            non_finite=tuple(sorted(non_finite)),
            dormant_stages=tuple(dormant_ids),
            phase=current_phase,
            effects=tuple(ctx.effects),
        )

    def _hold(
        self,
        sid: str,
        stage: Stage,
        reason: str,
        detail: list[str],
        step: int,
        blocked: set,
        held: list[str],
        records: list[dict[str, Any]],
        events: list[dict[str, Any]],
        verbs: list[str],
    ) -> None:
        """Hold one stage for a tick, and escalate a run of holds.

        Holding is the right answer for a transient bad sample. It is the WRONG
        answer forever: a stage frozen for 500 ticks while the log repeats one
        identical WARNING is a silent outage. After
        ``max_consecutive_holds`` consecutive holds the graph emits a distinct
        escalation event and requests ``halt`` — once per run of holds, not per tick.
        """
        blocked.add(sid)
        held.append(sid)
        run = self._hold_runs.get(sid, 0) + 1
        self._hold_runs[sid] = run
        records.append(
            {
                "stage": sid,
                "kind": stage.kind,
                "held": True,
                "reason": reason,
                "tainted_ports": detail,
                "consecutive_holds": run,
            }
        )
        if run == 1:
            logger.warning(
                "graph tick %d: stage %s held (%s: %s)", step, sid, reason, detail
            )
        if run >= self.max_consecutive_holds and sid not in self._escalated_holds:
            self._escalated_holds.add(sid)
            events.append(
                {
                    "kind": "sensor.non_finite_escalated",
                    "stage": sid,
                    "step": step,
                    "consecutive_holds": run,
                    "threshold": self.max_consecutive_holds,
                    "reason": reason,
                    "detail": (
                        f"stage {sid!r} has been held for {run} consecutive ticks; a "
                        f"held stage controls nothing, so this is an outage, not a "
                        f"transient"
                    ),
                }
            )
            logger.error(
                "graph tick %d: stage %s held for %d consecutive ticks; requesting halt",
                step, sid, run,
            )
            if "halt" not in verbs:
                verbs.append("halt")

    def apply_effect_record(self, row: Mapping[str, Any]) -> bool:
        """Re-apply one recorded effect to this graph, **idempotently**.

        The rank that decided applied the effect mid-tick, where its declared edge
        says it belongs. Every *other* rank has to arrive at the same controller
        configuration without re-running the deciding, so it replays the
        effect's recorded **post-state** — absolute values, not the multiplicative
        factor — from the broadcast package. Absolute post-state is what makes this
        safe to run on the deciding rank too: setting ``max_increase`` to the number
        it already holds is a no-op, so there is exactly one code path and no
        "am I the leader?" branch to get wrong.

        Returns True when it changed something.
        """
        if not row.get("applied"):
            return False
        target = self.stage(str(row["target"]))
        node = getattr(target, "node", None)
        detail = dict(row.get("detail", {}))
        params = dict(row.get("params", {}))
        kind = row.get("effect")

        if kind == "derate_slew":
            before = (node.config.max_increase, node.config.max_decay)
            node.config.max_increase = float(detail["max_increase"])
            node.config.max_decay = float(detail["max_decay"])
            return before != (node.config.max_increase, node.config.max_decay)
        if kind == "set_gains":
            to = dict(detail["to"])
            if (node.config.k_p, node.config.k_i) == (to["k_p"], to["k_i"]):
                return False
            node.set_gains(float(to["k_p"]), float(to["k_i"]))
            return True
        if kind == "retarget":
            child = params.get("child")
            if child is not None:
                node = node.children[child]
            spec = params.get("setpoint_spec")
            resolved = ResolvedSetpoint.from_dict(spec)
            if abs(node.setpoint.display - resolved.display) <= 1e-12:
                return False
            node.retarget(resolved, bumpless=bool(params.get("bumpless", True)))
            return True
        raise WiringError(f"unknown effect kind {kind!r} in a decision package")

    def _apply_effect(self, effect: Effect, ctx: TickContext) -> dict[str, Any]:
        if effect.kind != "derate_slew":
            raise WiringError(f"unknown staged effect kind {effect.kind!r}")
        node = self.stage(effect.target).node  # type: ignore[attr-defined]
        factor = effect.param_dict["factor"]
        if not ctx.allows(effect):
            before = {
                "max_increase": node.config.max_increase,
                "max_decay": node.config.max_decay,
            }
            would = {k: v * float(factor) for k, v in before.items()}
            ctx.record_effect(
                effect, applied=False, detail={"from": before, "would_be": would}
            )
            return {
                "kind": "actuation.derate_slew_withheld",
                "guard": effect.source,
                "target": effect.target,
                "factor": factor,
                "applied": False,
                **before,
                "would_be": would,
            }
        applied = node.derate_slew(factor)
        ctx.record_effect(effect, applied=True, detail=dict(applied))
        return {
            "kind": "actuation.derate_slew",
            "guard": effect.source,
            "target": effect.target,
            "factor": factor,
            "applied": True,
            **applied,
        }

    # -- persistence --------------------------------------------------------

    def hold_state(self) -> dict[str, Any]:
        """The hold-escalation counters, separately from :meth:`state_dict`.

        These are **run-scoped**: a run of consecutive holds is evidence about the
        *run*, not about the plant's position in it. Rewinding them on a rollback,
        or dropping them on a resume, reopens the fastai ``ReduceLROnPlateau.wait``
        bug class inside the kernel — the exact failure the checkpoint contract
        exists to prevent.
        """
        return {
            "hold_runs": dict(self._hold_runs),
            "escalated_holds": sorted(self._escalated_holds),
        }

    def load_hold_state(self, d: Mapping[str, Any]) -> None:
        self._hold_runs = {str(k): int(v) for k, v in dict(d.get("hold_runs", {})).items()}
        self._escalated_holds = set(d.get("escalated_holds", ()))

    def state_dict(self) -> dict[str, Any]:
        """Ordered ``(id, version, state)`` triples — restore order is attach order."""
        return {
            "contract_v": CONTRACT_VERSION,
            "step": self._step,
            "knobs": dict(self.knobs),
            "nodes": [
                [sid, self._stages_by_id[sid].version, self._stages_by_id[sid].state_dict()]
                for sid in self._declared
            ],
        }

    def validate_state_dict(self, d: Mapping[str, Any]) -> None:
        """Every check :meth:`load_state_dict` makes, with nothing mutated.

        Separating the two is what lets a caller be atomic: a load that mutated
        ``_step`` and ``knobs`` and *then* raised mid-loop on stage k+1 would leave
        the graph half-restored.
        """
        if d.get("contract_v") != CONTRACT_VERSION:
            raise ValueError(
                f"graph state contract_v={d.get('contract_v')!r} does not match "
                f"{CONTRACT_VERSION}; refusing to load a mismatched checkpoint"
            )
        if "knobs" not in d:
            # Silently defaulting would wipe every actuator value on restore.
            raise ValueError("graph state is missing the 'knobs' block; refusing to load")
        seen: list[str] = []
        for sid, version, _state in d["nodes"]:
            stage = self.stage(sid)
            if stage.version != version:
                raise ValueError(
                    f"stage {sid!r} version mismatch: checkpoint has {version!r}, "
                    f"graph has {stage.version!r}"
                )
            seen.append(sid)
        unknown = [sid for sid in self._declared if sid not in seen]
        if unknown:
            raise ValueError(f"checkpoint is missing state for stage(s) {unknown}")

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.validate_state_dict(d)
        self._step = d.get("step", 0)
        self.knobs = dict(d["knobs"])
        for sid, _version, state in d["nodes"]:
            self.stage(sid).load_state_dict(state)
